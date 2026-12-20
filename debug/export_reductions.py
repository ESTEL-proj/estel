"""TEMPORARY, never merged (branch debug-jax-segv): export the jitted reductions of the test that
crashes jaxlib 0.10.2 on AMD EPYC 7763 runners (YnnFusionThunk -> ynn make_transpose_impl ->
slinky::internal::can_fuse), so that a script importing only jax and NumPy can run them.

Runs ESTEL as tests/parity/test_statistics_default_2d.py does for the case "seeded" in float32 on
JAX, and saves, for every call of the compiled map of ``STStatistics.reduce`` (``_compiled_map``),
the program exported with ``jax.export`` (its arguments flattened to arrays) and the arguments.

    uv run --locked python debug/export_reductions.py debug/exports
"""

from __future__ import annotations

import pathlib
import sys

import jax
import numpy as np
from jax import export

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from estel import _config  # noqa: E402
from estel.backend._registry import set_backend  # noqa: E402

set_backend("jax")
_config._dtype = "float32"

import estel.statistics._statistics as statistics  # noqa: E402

out = pathlib.Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
original = statistics._compiled_map
count = [0]


def compiled_map(backend_name: str, transform: object) -> object:
    fn = original(backend_name, transform)

    def call(buffer: object, tables: object) -> object:
        leaves, treedef = jax.tree.flatten((buffer, tables))

        def flat(*parts: object) -> object:
            b, t = jax.tree.unflatten(treedef, parts)
            return jax.tree.leaves(fn(b, t))

        i = count[0]
        count[0] += 1
        exported = export.export(jax.jit(flat), platforms=["cpu"])(*leaves)
        (out / f"map_{i:03d}.mlir").write_text(exported.mlir_module())
        # The module keeps only the arguments it uses, in their order.
        kept = [np.asarray(leaves[k]) for k in sorted(exported.module_kept_var_idx)]
        np.savez(out / f"map_{i:03d}_args.npz", *kept)
        shapes = ", ".join(f"{x.dtype}{x.shape}" for x in kept)
        print(f"map_{i:03d}: {len(leaves)} arguments: {shapes}", flush=True)
        return fn(buffer, tables)

    return call


statistics._compiled_map = compiled_map

from tests.parity.test_statistics_default_2d import _Run  # noqa: E402

_Run("seeded")
print(f"{count[0]} reductions exported to {out}")
