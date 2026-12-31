"""A 2D synthesis on the GPU of a Mac against its CPU: the time, and where the losses part (LF102).

Run by hand, from the root of a checkout on a Mac, in well under a minute; it writes nothing::

    uv run --locked python -m bench.mps_synthesis          # on the CPU and on MPS
    uv run --locked python -m bench.mps_synthesis --cpu    # on the CPU alone, to try the script

One synthesis of 100 iterations at 256 x 256, in float32, from the same target and the same start:
on the CPU, on MPS, and on the CPU again with its start moved by a relative noise of 1e-7, the size
of a float32 rounding. First the loss and its gradient at the same two points on each device, the
start and the last iterate of the CPU: whether the devices compute the same function. Then the
losses by iteration: if the third run parts from the first as MPS does, rounding explains the gap.
"""

from __future__ import annotations

import sys
import time
import warnings
from typing import Any

import numpy as np
import torch

import estel
from estel.backend import _registry

SIDE = 256
ITERATIONS = 100
SHOWN = (1, 2, 5, 10, 20, 50, 100)
NOISE = 1e-7


def _wait(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def _run(field: Any, device: str, noise: float = 0.0, draw: int = 1) -> dict[str, Any]:
    """One synthesis: its losses, its time per evaluation, and the function L-BFGS minimises with
    its first and last points, read by standing in for the backend's ``lbfgs`` during the run."""
    estel.set_default_device(device)
    estel.set_default_dtype("float32")
    data = estel.Data2D(field, pbc=True)
    backend: Any = _registry.current_backend()
    kind = type(backend)
    original = kind.lbfgs
    seen: dict[str, Any] = {}

    def lbfgs(self: Any, fun: Any, x0: Any, **options: Any) -> Any:
        if noise:
            generator = torch.Generator().manual_seed(draw)
            x0 = x0 * (1 + noise * torch.randn(x0.shape, generator=generator).to(x0.device))
        result = original(self, fun, x0, **options)
        seen.update(fun=fun, first=x0.detach().cpu(), last=result.x.detach().cpu())
        return result

    estel.synthesize_from_maps(data, max_iter=1)  # the warm-up
    kind.lbfgs = lbfgs
    try:
        _wait(device)
        start = time.perf_counter()
        result = estel.synthesize_from_maps(data, max_iter=ITERATIONS)
        _wait(device)
        seconds = time.perf_counter() - start
    finally:
        kind.lbfgs = original
    seen.update(losses=np.asarray(result.losses, dtype=np.float64), n_evals=result.n_evals)
    seen.update(seconds=seconds / result.n_evals, device=device)
    return seen


def _at(run: dict[str, Any], point: Any) -> tuple[float, Any]:
    """The loss of ``run`` and its gradient at ``point``, on the CPU in float64."""
    x = point.to(run["device"])
    loss, gradient = _registry.current_backend().value_and_grad(run["fun"])(x)
    return float(loss), gradient.cpu().double()


def main() -> int:
    arguments = sys.argv[1:]
    if set(arguments) - {"--cpu"}:
        print(f"unknown arguments {arguments}: the only option is --cpu.")
        return 2
    with_mps = "--cpu" not in arguments
    if with_mps and not torch.backends.mps.is_available():
        print("PyTorch sees no MPS device here; add --cpu to try the script on the CPU.")
        return 1
    warnings.simplefilter("ignore")
    field = np.random.default_rng(0).standard_normal((SIDE, SIDE))
    print(f"PyTorch {torch.__version__}, {torch.get_num_threads()} CPU threads, float32, {SIDE}²")
    runs = {"cpu": _run(field, "cpu")}
    if with_mps:
        runs["mps"] = _run(field, "mps")
    runs["cpu, moved"] = _run(field, "cpu", NOISE)
    for name, run in runs.items():
        print(f"{name:12}{run['seconds']:8.3f} s per evaluation, {run['n_evals']} evaluations")

    cpu = runs["cpu"]
    if with_mps:
        print("\nthe same point on the two devices: relative difference of the loss, the gradient")
        for name in ("first", "last"):
            loss, gradient = _at(cpu, cpu[name])
            other, slope = _at(runs["mps"], cpu[name])
            gap = float((slope - gradient).norm() / gradient.norm())
            print(f"{name:12}loss {loss:.8g}: {abs(other - loss) / loss:.1e}, {gap:.1e}")

    names = [name for name in runs if name != "cpu"]
    print("\niteration   loss, cpu" + "".join(f"{name:>14}" for name in names))
    for i in SHOWN:
        if any(len(run["losses"]) < i for run in runs.values()):
            break
        base = cpu["losses"][i - 1]
        gaps = "".join(f"{runs[n]['losses'][i - 1] / base - 1:+14.1e}" for n in names)
        print(f"{i:9}{base:12.6g}{gaps}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
