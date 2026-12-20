"""TEMPORARY, never merged (branch debug-jax-segv): candidate minimal reproducers, with only jax and
NumPy, of the jaxlib 0.10.2 crash on AMD EPYC 7763 (YnnFusionThunk -> ynn make_transpose_impl ->
slinky::internal::can_fuse).

Round A (run 50616345717): ``(x * y).sum(axis=5)`` of two float32 arrays of shape
(2, 42, 4, 4, 1, 4, 1, 2) or (2, 42, 1, 4, 1, 4, 4, 2) crashed; the same multiply with a broadcast
4 x 4 matrix, a plain sum and rank-6 controls did not. Round B shrinks it: each candidate is
``op(x, y).sum(axis)`` on arrays of one shape and dtype.

    python debug/repro_candidates.py NAME [CALLS]
    python debug/repro_candidates.py --list
    python debug/repro_candidates.py --all [CALLS]
"""

from __future__ import annotations

import sys

import jax
import numpy as np

A = (2, 42, 4, 4, 1, 4, 1, 2)

# name: (operation, shape, axis of the sum, dtype)
CANDIDATES: dict[str, tuple[str, tuple[int, ...], int, str]] = {
    # Round C (round B, run 50617592181: product_a, _b, _70, _21, _rank7 and _axis1 crashed on
    # both EPYC 7763 runners; square, add, plain sum, float64, rank 6 and 5, no size-1
    # dimension, batch 1, 8 and 2 on dimension 1, and the sum over the last axis did not).
    "r7": ("mul", (2, 42, 4, 4, 4, 1, 2), 4, "float32"),
    "r7_21": ("mul", (2, 21, 4, 4, 4, 1, 2), 4, "float32"),
    "r7_10": ("mul", (2, 10, 4, 4, 4, 1, 2), 4, "float32"),
    "r7_2x2": ("mul", (2, 42, 2, 2, 4, 1, 2), 4, "float32"),
    "r7_last1": ("mul", (2, 42, 4, 4, 4, 1, 1), 4, "float32"),
    "r7_one_inside": ("mul", (2, 42, 4, 4, 1, 4, 2), 5, "float32"),
    "r7_one_first": ("mul", (1, 2, 42, 4, 4, 4, 2), 5, "float32"),
    "r7_axis3": ("mul", (2, 42, 4, 4, 4, 1, 2), 3, "float32"),
    "r7_axis1": ("mul", (2, 42, 4, 4, 4, 1, 2), 1, "float32"),
    "r6_one": ("mul", (2, 42, 16, 4, 1, 2), 3, "float32"),
    "r6_one_168": ("mul", (2, 168, 4, 4, 1, 2), 3, "float32"),
    "r5_one": ("mul", (84, 16, 4, 1, 2), 2, "float32"),
    "r4_one": ("mul", (1344, 4, 1, 2), 1, "float32"),
    "r7_x_times_negx": ("mul_neg", (2, 42, 4, 4, 4, 1, 2), 4, "float32"),
    "r7_sub": ("sub", (2, 42, 4, 4, 4, 1, 2), 4, "float32"),
    # Round B's.
    "product_a": ("mul", A, 5, "float32"),
    "product_b": ("mul", (2, 42, 1, 4, 1, 4, 4, 2), 5, "float32"),
    "square_a": ("square", A, 5, "float32"),
    "sum_a": ("first", A, 5, "float32"),
    "add_a": ("add", A, 5, "float32"),
    "product_a_float64": ("mul", A, 5, "float64"),
    "product_70": ("mul", (2, 70, 4, 4, 1, 4, 1, 2), 5, "float32"),
    "product_rank7": ("mul", (2, 42, 4, 4, 4, 1, 2), 4, "float32"),
    "product_rank6": ("mul", (2, 42, 4, 4, 4, 2), 4, "float32"),
    "product_rank5": ("mul", (2, 42, 16, 4, 2), 3, "float32"),
    "product_rank8_no_ones": ("mul", (2, 3, 7, 4, 2, 4, 2, 2), 5, "float32"),
    "product_batch1": ("mul", (1, 42, 4, 4, 1, 4, 1, 2), 5, "float32"),
    "product_21": ("mul", (2, 21, 4, 4, 1, 4, 1, 2), 5, "float32"),
    "product_8": ("mul", (2, 8, 4, 4, 1, 4, 1, 2), 5, "float32"),
    "product_2": ("mul", (2, 2, 4, 4, 1, 4, 1, 2), 5, "float32"),
    "product_axis7": ("mul", (2, 42, 4, 4, 1, 2, 1, 4), 7, "float32"),
    "product_axis1": ("mul", (2, 4, 42, 4, 1, 4, 1, 2), 1, "float32"),
}

OPS = {
    "mul": lambda x, y: x * y,
    "square": lambda x, y: x * x,
    "first": lambda x, y: x,
    "add": lambda x, y: x + y,
    "sub": lambda x, y: x - y,
    "mul_neg": lambda x, y: x * -x,
}


def run(name: str, calls: int) -> None:
    op, shape, axis, dtype = CANDIDATES[name]
    if dtype == "float64":
        jax.config.update("jax_enable_x64", True)
    compiled = jax.jit(lambda x, y: OPS[op](x, y).sum(axis=axis))
    rng = np.random.default_rng(0)
    x, y = (rng.standard_normal(shape).astype(dtype) for _ in range(2))
    ynn = compiled.lower(x, y).compile().as_text().count("__ynn_fusion")
    print(f"{name}: jax {jax.__version__}, {op}{shape} {dtype}, sum over axis {axis}, "
          f"YNN fusions: {ynn}", flush=True)
    for i in range(calls):
        print(f"{name}: call {i + 1}", flush=True)
        out = compiled(x, y).block_until_ready()
    print(f"{name}: ok after {calls} calls, output {out.shape}", flush=True)


def main() -> None:
    if sys.argv[1] == "--list":
        print(" ".join(CANDIDATES))
        return
    calls = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    for name in CANDIDATES if sys.argv[1] == "--all" else [sys.argv[1]]:
        run(name, calls)


if __name__ == "__main__":
    main()
