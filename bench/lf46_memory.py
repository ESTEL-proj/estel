"""The peak memory and the time per iteration of a 2D synthesis, by the gradient its L-BFGS
driver takes (register card LF46). Outside CI and outside ``make bench``; one run per process,
so that the peak is that of this run only.

``--gradient`` chooses what the PyTorch driver differentiates the loss with:

* ``first_order``: ``value_and_grad_first_order``, ``torch.autograd.grad`` without
  ``create_graph`` (the driver of this branch);
* ``backward``: ``loss.backward()``, equivalent to the driver before LF46 (which ran it on the
  optimizer's iterate rather than on a detached copy: the same values and memory);
* ``value_and_grad``: the composable primitive, ``torch.func.grad_and_value``, which the
  benchmark's gradient measures (T2.14).

On the CPU the peak is the peak resident memory (``ru_maxrss``), and the memory of the run is
the peak minus the resident memory just before it; ``ru_maxrss`` is the high-water mark of the
whole process, so the memory of a run smaller than the peak of the imports is underestimated. On
CUDA the peak is ``torch.cuda.max_memory_allocated``, reset just before the run. For example::

    uv run python -m bench.lf46_memory --gradient first_order
    uv run python -m bench.lf46_memory --gradient value_and_grad --device cuda --size 512

The times are those of the whole call, the build of the operators included, divided by the
iterations or by the evaluations of the loss. The run stops on L-BFGS's budget of evaluations,
⌊5 x ``--iterations`` / 4⌋, or on its tolerances, so it can make fewer iterations than asked:
read ``iterations`` and ``evaluations`` in the output.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

import estel
from bench.worker import peak_rss_bytes, rss_bytes
from estel.backend.torch import _first_order, _optim

_Gradient = Callable[[Callable[[torch.Tensor], torch.Tensor]], Callable[[torch.Tensor], Any]]


def _backward(fun: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[torch.Tensor], Any]:
    """The evaluation of the driver before LF46: ``loss.backward()`` on the iterate."""

    def value_and_grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        leaf = x.detach().requires_grad_(True)
        with torch.enable_grad():
            loss = fun(leaf)
        loss.backward()  # type: ignore[no-untyped-call]
        assert leaf.grad is not None
        return loss.detach(), leaf.grad

    return value_and_grad


def _composable(fun: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[torch.Tensor], Any]:
    """The composable gradient, as ``value_and_grad`` takes it."""

    def value_and_grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        grad, loss = torch.func.grad_and_value(fun)(x.detach())
        return loss.detach(), grad.detach()

    return value_and_grad


GRADIENTS: dict[str, _Gradient] = {
    "first_order": _first_order.value_and_grad_first_order,
    "backward": _backward,
    "value_and_grad": _composable,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gradient", choices=sorted(GRADIENTS), default="first_order")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--J", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    args = parser.parse_args()

    estel.set_default_dtype(args.dtype)
    estel.set_default_device(args.device)
    # The name the driver calls (estel.backend.torch._optim) takes the gradient chosen; setattr,
    # since mypy refuses an assignment to a name the module does not export.
    setattr(_optim, "value_and_grad_first_order", GRADIENTS[args.gradient])  # noqa: B010
    target = np.random.default_rng(0).standard_normal((args.size, args.size)).astype(args.dtype)

    cuda = args.device == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    else:
        before = rss_bytes()
    start = time.perf_counter()
    result = estel.synthesize_from_maps(
        target, max_iter=args.iterations, st_kwargs={"J": args.J}, seed=0
    )
    if cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() if cuda else peak_rss_bytes()
    field = np.asarray(result.field.detach().cpu())
    print(
        json.dumps(
            {
                "gradient": args.gradient,
                "device": args.device,
                "size": args.size,
                "J": args.J,
                "dtype": args.dtype,
                "iterations": result.n_iter,
                "evaluations": result.n_evals,
                "peak_MB": round(peak / 2**20, 1),
                "run_MB": round((peak - before) / 2**20, 1),
                "s_per_iteration": round(elapsed / max(result.n_iter, 1), 3),
                "s_per_evaluation": round(elapsed / max(result.n_evals, 1), 3),
                "final_loss": float(result.losses[-1]),
                "field_checksum": float(np.abs(field).sum()),
            }
        )
    )


if __name__ == "__main__":
    main()
