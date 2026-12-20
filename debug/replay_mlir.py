"""TEMPORARY, never merged (branch debug-jax-segv): run StableHLO programs saved by
export_reductions.py, with only jax and NumPy (no ESTEL), on XLA's CPU backend.

    python debug/replay_mlir.py debug/exports [map_000 map_003 ...] [--repeat N]

For each program, prints its name before compiling and running it (flushed, so that the last name
printed before a crash is the program that crashed), then "ok" and the shapes of its outputs.
XLA_FLAGS is read by XLA as usual; ESTEL's tests add --xla_cpu_multi_thread_eigen=false
intra_op_parallelism_threads=1, which the workflow passes too.
"""

from __future__ import annotations

import pathlib
import sys

import jax
import numpy as np
from jax._src import compiler, xla_bridge
from jax._src.interpreters import mlir
from jax._src.lib import xla_client as xc


def run(text: str, arrays: list[np.ndarray]) -> list[np.ndarray]:
    client = xla_bridge.get_backend("cpu")
    device = client.local_devices()[0]
    with mlir.make_ir_context():
        module = mlir.ir.Module.parse(text)
        options = compiler.get_compile_options(num_replicas=1, num_partitions=1)
        executable = client.compile_and_load(
            module, executable_devices=xc.DeviceList((device,)), compile_options=options
        )
    inputs = [jax.device_put(a, device) for a in arrays]
    outputs = executable.execute_sharded(inputs).disassemble_into_single_device_arrays()
    return [np.asarray(o[0]) for o in outputs]


def main() -> None:
    args = sys.argv[1:]
    repeat = 1
    if "--repeat" in args:
        k = args.index("--repeat")
        repeat = int(args[k + 1])
        del args[k : k + 2]
    folder = pathlib.Path(args[0])
    names = args[1:] or sorted(p.stem for p in folder.glob("map_*.mlir"))
    print("jax", jax.__version__, "jaxlib", jax.lib.__version__, flush=True)
    for _ in range(repeat):
        for name in names:
            text = (folder / f"{name}.mlir").read_text()
            saved = np.load(folder / f"{name}_args.npz")
            arrays = [saved[f"arr_{i}"] for i in range(len(saved.files))]
            print(f"{name}: running", flush=True)
            outputs = run(text, arrays)
            print(f"{name}: ok {[o.shape for o in outputs]}", flush=True)


if __name__ == "__main__":
    main()
