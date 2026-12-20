"""TEMPORARY, never merged (branch debug-jax-segv): candidate minimal reproducers, with only jax and
NumPy, of the jaxlib crash on AMD EPYC 7763 (YnnFusionThunk -> ynn make_transpose_impl ->
slinky::internal::can_fuse). Each candidate rebuilds one YNN fusion that XLA's CPU backend forms
in ESTEL's jitted reductions: a float32 multiply of rank 8 (often by a 4 x 4 matrix broadcast on
dimensions 3 and 5) followed by a sum over dimension 5.

    python debug/repro_candidates.py NAME [ITERATIONS]
    python debug/repro_candidates.py --list
"""

from __future__ import annotations

import sys
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

Candidate = tuple[Callable[..., jax.Array], list[tuple[int, ...]]]


def weighted_sum(x: jax.Array, w: jax.Array) -> jax.Array:
    """x of rank 8 times w (4 x 4) on its dimensions 3 and 5, summed over dimension 5."""
    return (x * w[None, None, None, :, None, :, None, None]).sum(axis=5)


def product_sum(x: jax.Array, y: jax.Array) -> jax.Array:
    """Two arrays of rank 8 multiplied, summed over dimension 5."""
    return (x * y).sum(axis=5)


def plain_sum(x: jax.Array) -> jax.Array:
    """A sum over dimension 5 of rank 8, flattened as in the program."""
    return x.sum(axis=5).reshape(x.shape[0], -1)


def scaled_transposed_sum(x: jax.Array) -> jax.Array:
    """map_000's chain: rank 7 times a scalar, brought to rank 8 by a transpose, summed."""
    y = (x * 0.5).reshape(16, 4, 2, 70, 1, 1, 1, 2)
    return y.transpose(2, 3, 4, 0, 5, 1, 6, 7).sum(axis=5).reshape(2, 2240)


def rank6_weighted_sum(x: jax.Array, w: jax.Array) -> jax.Array:
    """The same at rank 6 (control): x times w (70 x 3) on dimensions 1 and 3, summed over 3."""
    return (x * w[None, :, None, :, None, None]).sum(axis=3).reshape(2, 2240)


CANDIDATES: dict[str, Candidate] = {
    "weighted_sum_a": (weighted_sum, [(2, 70, 4, 4, 1, 4, 4, 2), (4, 4)]),
    "weighted_sum_b": (weighted_sum, [(2, 70, 1, 4, 1, 4, 16, 2), (4, 4)]),
    "weighted_sum_c": (weighted_sum, [(2, 70, 16, 4, 1, 4, 1, 2), (4, 4)]),
    "weighted_sum_d": (weighted_sum, [(2, 70, 1, 4, 1, 4, 4, 2), (4, 4)]),
    "product_sum_a": (product_sum, [(2, 42, 4, 4, 1, 4, 1, 2)] * 2),
    "product_sum_b": (product_sum, [(2, 42, 1, 4, 1, 4, 4, 2)] * 2),
    "plain_sum": (plain_sum, [(2, 70, 1, 16, 1, 4, 1, 2)]),
    "scaled_transposed_sum": (scaled_transposed_sum, [(64, 2, 70, 1, 1, 1, 2)]),
    "rank6_weighted_sum": (rank6_weighted_sum, [(2, 70, 1, 3, 16, 2), (70, 3)]),
}


def main() -> None:
    if sys.argv[1] == "--list":
        print(" ".join(CANDIDATES))
        return
    iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    for name in CANDIDATES if sys.argv[1] == "--all" else [sys.argv[1]]:
        run(name, iterations)


def run(name: str, iterations: int) -> None:
    fn, shapes = CANDIDATES[name]
    compiled = jax.jit(fn)
    rng = np.random.default_rng(0)
    print(f"{name}: jax {jax.__version__}, shapes {shapes}, {iterations} calls", flush=True)
    for _ in range(iterations):
        args = [jnp.asarray(rng.standard_normal(s, dtype=np.float32)) for s in shapes]
        out = compiled(*args)
    out.block_until_ready()
    ynn = compiled.lower(*args).compile().as_text().count("__ynn_fusion")
    print(f"{name}: ok, output {out.shape}, {ynn} YNN fusions in the compiled program", flush=True)


if __name__ == "__main__":
    main()
