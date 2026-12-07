"""The STOC 2D+1D+1D cube with a coast mask: the cost of the masked prototype of LF8 against the
unmasked run, at a small size, outside CI.

A tensor product [2D space, 1D time, 1D depth], array (Nc, X, Y, T, Z), non-periodic in every
block, with a 2D coast-like mask constant along time and depth (a land band on one side of the
domain with a wavy coast, as the Baie de Seine runs of STOC): one map of shape (X, Y), given to
``DataTensorProd(array, blocks, mask=mask, pbc=pbc)``. For each run (masked, unmasked) it measures
the construction of the operator, the forward pass ``operator.apply(data, norm="none").to_vector()``
(the median of the timed runs), one evaluation of the loss ||v(x) - t||^2 with its gradient, and
the peak resident memory of the process, in a process of its own per run, so that the peaks do not
mix. J per block = floor(log2 N) - 3 at least 1, L = (4, 2, 2), the low-pass filters of every
block, no standardisation, float32: the settings of the STOC runs.

PyTorch only, unlike ``bench/_estel.py``, which goes through the backend protocol: the STOC runs
are PyTorch runs, and the script reads the device's peak memory counter and builds the gradient
leaf as they do.

Usage (from the repository, with the environment of ``make check``):
    uv run python bench/stoc_mask_prototype.py                       # 32x32x32x16, CPU
    uv run python bench/stoc_mask_prototype.py --case 32x32x16 --device cuda --repeats 3
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import subprocess
import sys
import time
from typing import Any


def coast_mask(n: int) -> Any:
    """A coast-like land mask of shape (n, n), a NumPy boolean array: True on the land, a band
    on the left of the domain whose coast moves with a smooth wave, about a quarter of the
    pixels."""
    import numpy as np

    rows = np.arange(n)
    coast = (
        n / 4
        + (n / 12) * np.sin(2 * np.pi * rows / n * 1.5 + 0.7)
        + (n / 24) * np.cos(2 * np.pi * rows / n * 4.0)
    )
    columns = np.arange(n)
    return columns[None, :] < coast[:, None]


def scales(n: int) -> int:
    return max(1, n.bit_length() - 1 - 3)  # floor(log2 n) - 3


def parse_case(text: str) -> tuple[int, int, int]:
    n, t, z = (int(v) for v in text.lower().split("x"))
    return n, t, z


def peak_rss_gib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**30 if sys.platform == "darwin" else peak / 2**20


def run_case_tensor_prod(args: argparse.Namespace) -> dict[str, Any]:
    """One run of the tensor product, masked or not, in this process: its measures."""
    import numpy as np
    import torch

    import estel

    n, t, z = args.case
    device = args.device
    torch.set_num_threads(args.threads)
    estel.set_default_device(device)
    estel.set_default_dtype("float32")
    cuda = device.startswith("cuda")

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    rng = np.random.default_rng(1)
    spatial = (n, n, t, z)
    values = rng.standard_normal((1, *spatial)).astype(np.float32)
    target_values = np.random.default_rng(2).standard_normal(values.shape).astype(np.float32)
    mask = coast_mask(n) if args.masked else None
    J = [scales(n), scales(t), scales(z)]  # noqa: N806
    L = [4, 2, 2]  # noqa: N806
    blocks = [estel.Data2D, estel.Data1D, estel.Data1D]
    pbc = [False, False, False]

    def make_data(array: Any) -> Any:
        return estel.DataTensorProd(array, blocks, mask=mask, pbc=pbc)

    result = {
        "masked": bool(args.masked),
        "missing_fraction": None if mask is None else float(mask.mean()),
        "shape": list(spatial),
        "J": J,
        "L": L,
        "device": device,
    }
    start = time.perf_counter()
    data = make_data(values)
    operator = estel.STOperatorTensorProd(data, J=J, L=L, standardize=False)
    vector = operator.apply(data, norm="none").to_vector()
    sync()
    result["build_and_first_apply_s"] = time.perf_counter() - start
    result["n_floats"] = int(vector.shape[-1])
    result["finite"] = bool(torch.isfinite(vector).all())

    times = []
    for _ in range(args.repeats):
        sync()
        start = time.perf_counter()
        operator.apply(data, norm="none").to_vector()
        sync()
        times.append(time.perf_counter() - start)
    result["forward_s"] = statistics.median(times)
    result["peak_forward_gib"] = (
        torch.cuda.max_memory_allocated() / 2**30 if cuda else peak_rss_gib()
    )

    with torch.no_grad():
        target = operator.apply(make_data(target_values), norm="none").to_vector().detach()
    times = []
    for _ in range(args.repeats):
        leaf = torch.tensor(values, dtype=torch.float32, device=device, requires_grad=True)
        sync()
        start = time.perf_counter()
        v = operator.apply(make_data(leaf), norm="none").to_vector()
        loss = ((v - target) ** 2).sum()
        loss.backward()
        sync()
        times.append(time.perf_counter() - start)
        grad = leaf.grad
        assert grad is not None
        result["grad_finite"] = bool(torch.isfinite(grad).all())
        if mask is not None:
            land = torch.as_tensor(mask, device=device)
            result["grad_zero_on_land"] = bool((grad[0][land].abs().max() == 0).item())
    result["fwd_bwd_s"] = statistics.median(times)
    result["peak_fwd_bwd_gib"] = (
        torch.cuda.max_memory_allocated() / 2**30 if cuda else peak_rss_gib()
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--masked", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", type=parse_case, default=(32, 32, 16), help="NxTxZ, X = Y = N")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(run_case_tensor_prod(args)), flush=True)
        return
    rows = []
    for masked in (False, True):
        command = [
            sys.executable, __file__, "--child", "--case", "x".join(map(str, args.case)),
            "--device", args.device, "--repeats", str(args.repeats), "--threads", str(args.threads),
        ]  # fmt: skip
        if masked:
            command.append("--masked")
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
        if done.returncode or not lines:
            print(f"masked={masked}: failed\n{done.stderr[-3000:]}")
            continue
        rows.append(json.loads(lines[-1]))
    print(
        "| run | missing | floats | build + first apply (s) | forward (s) | fwd + bwd (s) | "
        "peak fwd (GiB) | peak fwd + bwd (GiB) | finite | grad finite | grad 0 on land |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        missing = "—" if r["missing_fraction"] is None else f"{100 * r['missing_fraction']:.0f} %"
        print(
            f"| {'masked' if r['masked'] else 'unmasked'} | {missing} | "
            f"{r['n_floats']} | {r['build_and_first_apply_s']:.2f} | {r['forward_s']:.3f} | "
            f"{r['fwd_bwd_s']:.3f} | {r['peak_forward_gib']:.2f} | {r['peak_fwd_bwd_gib']:.2f} | "
            f"{r['finite']} | {r['grad_finite']} | {r.get('grad_zero_on_land', '—')} |"
        )
    print(json.dumps({"case": list(args.case), "rows": rows}))


if __name__ == "__main__":
    main()
