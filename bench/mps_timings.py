"""ESTEL on the GPU of a Mac against its CPU: the time and the values (card LF102).

Run by hand, from the root of a checkout on a Mac, in about a minute each::

    uv run --locked python -m bench.mps_timings                 # 2D fields, on the CPU and on MPS
    uv run --locked python -m bench.mps_timings --geometries    # a 1D series, HEALPix, two films

With ``--cpu``, the CPU alone, to try the script. In float32, on each device: the statistics, and
the statistics with the gradient of a loss; for 2D fields, also a short synthesis. Each time is the
median of 3 runs after a warm-up, but for the synthesis (one run, its set-up included), the film of
64 x 64 x 32 (one run after a warm-up) and that of 128 x 128 x 32 (one run, no warm-up). The script
waits for the GPU after every run.

``error``: the largest difference between the statistics of the device and those of the CPU in
float64, as a share of ``[mps.float32]`` of ``tests/tolerances.toml``: the tests ask
for less than 1. ``gradient``: the relative difference of the gradients, in norm. Those of the film
of 128 x 128 x 32 are against the CPU in float32, since float64 would take too long. ``memory``:
what the driver of the GPU holds for PyTorch after the runs, its cache included. The sums say how
each device adds one long float32 sum, as the means over the pixels of ESTEL are taken; they say
nothing of its matrix products. Nothing is written; no reference value comes from here.
"""

from __future__ import annotations

import statistics
import sys
import time
import tomllib
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch

import estel

SIZES = ((1, 128), (1, 256), (1, 512), (1, 1024), (8, 256))
"""The batch and the side of the 2D fields."""
SYNTHESES = (128, 256)
SUMS = (1024, 2048, 4096)
ITERATIONS = 10


class Row(NamedTuple):
    """One line of the tables per device."""

    name: str
    field: Any
    data: Callable[[Any], Any]
    """The data of an array."""
    runs: int = 3
    warm: bool = True
    float64: bool = True
    """Whether the values are compared with the CPU in float64, not in float32."""


def _plane(x: Any) -> Any:
    return estel.Data2D(x, pbc=True)


def _series(x: Any) -> Any:
    return estel.Data1D(x, pbc=True)


def _film(x: Any) -> Any:
    """Periodic in space, not in time."""
    return estel.DataTensorProd(x, [estel.Data2D, estel.Data1D], pbc=[True, False])


def _planes(rng: np.random.Generator) -> Iterator[Row]:
    for batch, n in SIZES:
        yield Row(f"{batch} x {n}²", rng.standard_normal((batch, n, n)), _plane)


def _geometries(rng: np.random.Generator) -> Iterator[Row]:
    yield Row("1D 65,536", rng.standard_normal(2**16), _series)
    yield Row("HEALPix depth 5", rng.standard_normal(12 * 4**5), estel.DataHealpix)
    yield Row("film 64² x 32", rng.standard_normal((64, 64, 32)), _film, runs=1)
    large = rng.standard_normal((128, 128, 32))
    yield Row("film 128² x 32", large, _film, runs=1, warm=False, float64=False)


def _wait(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def _median(run: Callable[[], Any], device: str, row: Row) -> tuple[float, Any]:
    times: list[float] = []
    out: Any = None
    if row.warm:
        run()
        _wait(device)
    for _ in range(row.runs):
        start = time.perf_counter()
        out = run()
        _wait(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times), out


def _statistics(row: Row, device: str, dtype: Any, timed: bool = True) -> Any:
    """The two times, the vector of the statistics and the gradient, as float64 on the CPU."""
    estel.set_default_device(device)
    estel.set_default_dtype(dtype)
    data = row.data(row.field)
    tensor_prod = isinstance(data, estel.DataTensorProd)
    operator: Any = (estel.STOperatorTensorProd if tensor_prod else estel.STOperator)(data)

    def forward() -> Any:
        return operator.apply(data).to_vector()

    def with_gradient() -> Any:
        x = data.array.clone().requires_grad_(True)  # already on the device
        vector = operator.apply(row.data(x)).to_vector()
        return vector.detach(), torch.autograd.grad((vector**2).sum(), x)[0]

    seconds = [0.0, 0.0]
    if timed:
        seconds[0], _ = _median(forward, device, row)
        seconds[1], found = _median(with_gradient, device, row)
    else:
        found = with_gradient()
    return (*seconds, *(a.cpu().double().numpy() for a in found))


def _table(rows: Iterator[Row], devices: list[str], rtol: float, atol: float) -> None:
    head = f"{'':16}{'device':8}{'statistics':>12}{'+ gradient':>12}{'error':>9}{'gradient':>10}"
    print(f"{head}{'memory':>10}")
    for row in rows:
        expected: Any = None
        if row.float64:
            expected = _statistics(row, "cpu", "float64", timed=False)[2:]
        for device in devices:
            line = f"{row.name:16}{device:8}"
            try:
                forward, both, *found = _statistics(row, device, "float32")
            except RuntimeError as error:
                if "out of memory" not in str(error):
                    raise
                print(f"{line}  out of memory", flush=True)
                if device == "mps":
                    torch.mps.empty_cache()
                continue
            line += f"{forward:10.3f} s{both:10.3f} s"
            if expected is None:
                expected = found  # the CPU in float32, the first device
                line += f"{'-':>9}{'-':>10}"
            else:
                away = np.abs(found[0] - expected[0]) / (atol + rtol * np.abs(expected[0]))
                slope = np.linalg.norm(found[1] - expected[1]) / np.linalg.norm(expected[1])
                line += f"{np.max(away):9.3f}{slope:10.1e}"
            if device == "mps":
                line += f"{torch.mps.driver_allocated_memory() / 2**30:6.1f} GiB"
                torch.mps.empty_cache()
            print(line, flush=True)


def _synthesis(field: np.ndarray[Any, Any], device: str) -> tuple[float, int, float]:
    """The time per evaluation of the loss with its gradient, their number, and the last loss."""
    estel.set_default_device(device)
    estel.set_default_dtype("float32")
    data = _plane(field)
    estel.synthesize_from_maps(data, max_iter=1)  # the warm-up
    _wait(device)
    start = time.perf_counter()
    result = estel.synthesize_from_maps(data, max_iter=ITERATIONS)
    _wait(device)
    seconds = (time.perf_counter() - start) / result.n_evals
    return seconds, result.n_evals, float(np.asarray(result.losses)[-1])


def _syntheses_and_sums(rng: np.random.Generator, devices: list[str]) -> None:
    print(
        f"\n{'synthesis':16}{'device':8}{'per evaluation':>16}   loss after {ITERATIONS} iterations"
    )
    for n in SYNTHESES:
        field = rng.standard_normal((n, n))
        for device in devices:
            seconds, n_evals, loss = _synthesis(field, device)
            print(
                f"{f'{n}²':16}{device:8}{seconds:14.3f} s   {loss:.6g} ({n_evals} evaluations)",
                flush=True,
            )
    print("\nrelative error of one float32 sum of squares over the pixels")
    for n in SUMS:
        x = torch.from_numpy(rng.standard_normal((1, 1, n, n)).astype(np.float32))
        true = float((x * x).double().sum())
        errors = {d: abs(float((x * x).to(d).sum(dim=(2, 3))) - true) / true for d in devices}
        print(f"{f'{n}²':16}" + "  ".join(f"{d} {e:.1e}" for d, e in errors.items()))


def main() -> int:
    arguments = sys.argv[1:]
    unknown = set(arguments) - {"--cpu", "--geometries"}
    if unknown:
        print(f"unknown arguments {sorted(unknown)}: the options are --geometries and --cpu.")
        return 2
    devices = ["cpu"] if "--cpu" in arguments else ["cpu", "mps"]
    if "mps" in devices and not torch.backends.mps.is_available():
        print("PyTorch sees no MPS device here; add --cpu to time the CPU alone.")
        return 1
    warnings.simplefilter("ignore")
    table = Path(__file__).resolve().parents[1] / "tests" / "tolerances.toml"
    tolerance = tomllib.loads(table.read_text())["mps"]["float32"]
    rng = np.random.default_rng(0)
    print(f"PyTorch {torch.__version__}, {torch.get_num_threads()} CPU threads, float32")
    rows = _geometries(rng) if "--geometries" in arguments else _planes(rng)
    _table(rows, devices, tolerance["rtol"], tolerance["atol"])
    if "--geometries" not in arguments:
        _syntheses_and_sums(rng, devices)
    return 0


if __name__ == "__main__":
    sys.exit(main())
