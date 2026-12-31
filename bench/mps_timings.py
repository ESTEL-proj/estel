"""ESTEL on the GPU of a Mac against its CPU: the time and the values (card LF102).

Run by hand, from the root of a checkout on a Mac, in about a minute::

    uv run --locked python -m bench.mps_timings          # the CPU and MPS
    uv run --locked python -m bench.mps_timings --cpu    # the CPU alone, to try the script

For periodic 2D fields of a few sizes and a batch, in float32: the statistics, the statistics
with the gradient of a loss, and a short synthesis, on each device. Each time is the median of 3
runs after a warm-up (one run for the synthesis, its set-up included), and the script waits for
the GPU after every run.

``error``: the largest difference between the statistics of the device and those of the CPU in
float64, as a share of ``[mps.float32]`` of ``tests/tolerances.toml``: the tests ask
for less than 1. ``gradient``: the relative difference of the gradients, in norm. The last lines
say how each device adds one long float32 sum, as the means over the pixels of ESTEL are taken.
Nothing is written; no reference value comes from here.
"""

from __future__ import annotations

import statistics
import sys
import time
import tomllib
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

import estel

SIZES = ((1, 128), (1, 256), (1, 512), (1, 1024), (8, 256))
"""The batch and the side of the fields."""
SYNTHESES = (128, 256)
SUMS = (1024, 2048, 4096)
ITERATIONS = 10
RUNS = 3


def _wait(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def _median(run: Callable[[], Any], device: str) -> tuple[float, Any]:
    times = []
    out = run()  # the warm-up
    _wait(device)
    for _ in range(RUNS):
        start = time.perf_counter()
        out = run()
        _wait(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times), out


def _statistics(field: np.ndarray[Any, Any], device: str, dtype: Any, timed: bool) -> Any:
    """The two times, the vector of the statistics and the gradient, as float64 on the CPU."""
    estel.set_default_device(device)
    estel.set_default_dtype(dtype)
    data = estel.Data2D(field, pbc=True)
    operator = estel.STOperator(data)

    def forward() -> Any:
        return operator.apply(data).to_vector()

    def with_gradient() -> Any:
        x = data.array.clone().requires_grad_(True)
        vector = operator.apply(estel.Data2D(x, pbc=True)).to_vector()
        return vector.detach(), torch.autograd.grad((vector**2).sum(), x)[0]

    seconds = [0.0, 0.0]
    if timed:
        seconds[0], _ = _median(forward, device)
        seconds[1], found = _median(with_gradient, device)
    else:
        found = with_gradient()
    return (*seconds, *(a.cpu().double().numpy() for a in found))


def _synthesis(field: np.ndarray[Any, Any], device: str) -> tuple[float, float]:
    """The time per evaluation of the loss with its gradient, and the last loss."""
    estel.set_default_device(device)
    estel.set_default_dtype("float32")
    data = estel.Data2D(field, pbc=True)
    estel.synthesize_from_maps(data, max_iter=1)  # the warm-up
    _wait(device)
    start = time.perf_counter()
    result = estel.synthesize_from_maps(data, max_iter=ITERATIONS)
    _wait(device)
    return (time.perf_counter() - start) / result.n_evals, float(np.asarray(result.losses)[-1])


def main() -> int:
    devices = ["cpu"] if "--cpu" in sys.argv[1:] else ["cpu", "mps"]
    if "mps" in devices and not torch.backends.mps.is_available():
        print("PyTorch sees no MPS device here; add --cpu to time the CPU alone.")
        return 1
    warnings.simplefilter("ignore")
    table = Path(__file__).resolve().parents[1] / "tests" / "tolerances.toml"
    row = tomllib.loads(table.read_text())["mps"]["float32"]
    rng = np.random.default_rng(0)
    print(f"PyTorch {torch.__version__}, {torch.get_num_threads()} CPU threads, float32")
    print(f"{'2D fields':14}{'device':8}{'statistics':>12}{'+ gradient':>12}{'error':>9}  gradient")
    for batch, n in SIZES:
        field = rng.standard_normal((batch, n, n))
        *_, expected, slope = _statistics(field, "cpu", "float64", timed=False)
        for device in devices:
            forward, both, got, grad = _statistics(field, device, "float32", timed=True)
            share = np.max(np.abs(got - expected) / (row["atol"] + row["rtol"] * np.abs(expected)))
            away = np.linalg.norm(grad - slope) / np.linalg.norm(slope)
            print(
                f"{f'{batch} x {n}²':14}{device:8}{forward:10.3f} s{both:10.3f} s{share:9.3f}"
                f"  {away:.1e}",
                flush=True,
            )
    print(
        f"\n{'synthesis':14}{'device':8}{'per evaluation':>16}   loss after {ITERATIONS} iterations"
    )
    for n in SYNTHESES:
        field = rng.standard_normal((n, n))
        for device in devices:
            seconds, loss = _synthesis(field, device)
            print(f"{f'{n}²':14}{device:8}{seconds:14.3f} s   {loss:.6g}", flush=True)
    print("\nrelative error of one float32 sum of squares over the pixels")
    for n in SUMS:
        x = torch.from_numpy(rng.standard_normal((1, 1, n, n)).astype(np.float32))
        true = float((x * x).double().sum())
        errors = {d: abs(float((x * x).to(d).sum(dim=(2, 3))) - true) / true for d in devices}
        print(f"{f'{n}²':14}" + "  ".join(f"{d} {e:.1e}" for d, e in errors.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
