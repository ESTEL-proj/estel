"""Where the time goes on the GPU of a Mac, by kind of operation, against its CPU (card LF102).

Run by hand, from the root of a checkout on a Mac, in about a minute; it writes nothing::

    uv run --locked python -m bench.mps_operations          # on the CPU and on MPS
    uv run --locked python -m bench.mps_operations --cpu    # on the CPU alone, to try the script

For a 1D series, a 2D field, a HEALPix map and a film, in float32: the statistics with the gradient
of a loss, each PyTorch operation timed alone, the GPU stopped before and after it. The cost of
stopping, measured on an operation on one number, is taken off each time, so that a kind whose
operations are as short as that reads as zero; ``launches`` is that cost times the number of
operations, what is paid when nothing is computed in parallel. ``whole`` is the time without
stopping. The times of the kinds are therefore a guide to where to look, not a sum of ``whole``.
"""

from __future__ import annotations

import statistics
import sys
import time
import warnings
from collections import defaultdict
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import estel

from .mps_timings import Row, _film, _plane, _series, _wait

KINDS = {
    "convolutions": ("convolution", "convolution_backward", "_convolution", "conv2d", "conv3d"),
    "products": ("mm", "bmm", "matmul", "addmm", "baddbmm"),
    "padding, joining": ("cat", "stack", "constant_pad_nd", "slice_backward", "select_backward"),
    "gathers, sums": ("index_select", "index_add", "sum", "gather", "scatter_add", "index_copy"),
    "FFT": ("_fft_r2c", "_fft_c2r", "_fft_c2c"),
}
REST = "one pixel at a time"
VIEWS = (
    "view", "_unsafe_view", "reshape", "permute", "transpose", "t", "expand", "alias", "detach",
    "unsqueeze", "squeeze", "select", "slice", "narrow", "unbind", "split", "as_strided", "_conj",
    "view_as_real", "view_as_complex", "lift_fresh", "unfold", "movedim", "split_with_sizes",
)  # fmt: skip
"""Operations that compute nothing: they are neither timed nor counted."""


def _kind(name: str) -> str | None:
    short = name.split("::")[-1].split(".")[0]
    if short in VIEWS:
        return None
    return next((kind for kind, names in KINDS.items() if short in names), REST)


class _Timed(TorchDispatchMode):
    """Times every operation that computes, the device stopped before and after."""

    def __init__(self, device: str) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # unannotated in torch
        self.device = device
        self.times: dict[str, list[float]] = defaultdict(list)

    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        kind = _kind(func.name())
        if kind is None:
            return func(*args, **(kwargs or {}))
        _wait(self.device)
        start = time.perf_counter()
        out = func(*args, **(kwargs or {}))
        _wait(self.device)
        self.times[kind].append(time.perf_counter() - start)
        return out


def _stop(device: str) -> float:
    """The time of an operation on one number between two stops: the median of 200."""
    x = torch.ones(1, device=device)
    timed = _Timed(device)
    with timed:
        for _ in range(220):
            x = x + 1
    return statistics.median(timed.times[REST][20:])


def _rows(rng: np.random.Generator) -> Iterator[Row]:
    yield Row("1D 65,536", rng.standard_normal(2**16), _series)
    yield Row("2D 1024²", rng.standard_normal((1024, 1024)), _plane)
    yield Row("HEALPix depth 5", rng.standard_normal(12 * 4**5), estel.DataHealpix)
    yield Row("film 64² x 32", rng.standard_normal((64, 64, 32)), _film)


def _measure(row: Row, device: str, stop: float) -> None:
    estel.set_default_device(device)
    estel.set_default_dtype("float32")
    data = row.data(row.field)
    tensor_prod = isinstance(data, estel.DataTensorProd)
    operator: Any = (estel.STOperatorTensorProd if tensor_prod else estel.STOperator)(data)

    def run() -> None:
        x = data.array.clone().requires_grad_(True)
        vector = operator.apply(row.data(x)).to_vector()
        torch.autograd.grad((vector**2).sum(), x)
        _wait(device)

    run()  # the warm-up
    whole = []
    for _ in range(3):
        start = time.perf_counter()
        run()
        whole.append(time.perf_counter() - start)
    timed = _Timed(device)
    with timed:
        run()
    count = sum(len(times) for times in timed.times.values())
    print(
        f"\n{row.name}, {device}: whole {statistics.median(whole):.3f} s, {count} operations, "
        f"launches {count * stop:.3f} s"
    )
    spent = {kind: sum(max(0.0, t - stop) for t in times) for kind, times in timed.times.items()}
    for kind in sorted(spent, key=lambda k: -spent[k]):
        print(f"  {kind:22}{spent[kind]:8.3f} s{len(timed.times[kind]):8} operations", flush=True)


def main() -> int:
    arguments = sys.argv[1:]
    if set(arguments) - {"--cpu"}:
        print(f"unknown arguments {arguments}: the only option is --cpu.")
        return 2
    devices = ["cpu"] if "--cpu" in arguments else ["cpu", "mps"]
    if "mps" in devices and not torch.backends.mps.is_available():
        print("PyTorch sees no MPS device here; add --cpu to try the script on the CPU.")
        return 1
    warnings.simplefilter("ignore")
    print(f"PyTorch {torch.__version__}, {torch.get_num_threads()} CPU threads, float32")
    stops = {device: _stop(device) for device in devices}
    for device, stop in stops.items():
        print(f"{device}: {1e6 * stop:.0f} µs for an operation on one number, stops included")
    for row in _rows(np.random.default_rng(0)):
        for device in devices:
            _measure(row, device, stops[device])
    return 0


if __name__ == "__main__":
    sys.exit(main())
