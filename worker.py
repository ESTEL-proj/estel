"""One measurement of chunk 14 in a process of its own: a batch of maps with missing pixels, on the
CPU, PyTorch, float32. Prints one JSON line.

    python worker.py cost  <maps> <distinct> <side> <what> [threads]
    python worker.py alone

``cost``: the case of the GPU measurement (part_perf.py of 30 December 2026): white noise, one
channel, J = 3, side² pixels of which ``side`` random ones are missing, not standardised, not
normalised, no spectrum. ``distinct`` = 1: one mask, shared. ``distinct`` = 0: every map apart, each
with an operator of its own. ``what``: ``forward``, ``apply(...).to_vector()``, or ``gradient``,
that of the squared norm of this vector. One warm-up call, then the median of the next ones,
in processor time of the process, on one thread: other work on the machine disturbs it little. Memory: the
peak of the tensors that a call makes, and the tensors that the operator keeps.

``alone``: each map of a batch against the same map alone, float64, 2D, 1D and HEALPix data.
"""

import json
import statistics
import sys
import time
import warnings

import numpy as np
import torch
from torch.distributed._tools.mem_tracker import MemTracker
from torch.utils._python_dispatch import TorchDispatchMode

import estel

warnings.simplefilter("ignore")


class Count(TorchDispatchMode):
    """The number of PyTorch operations that a call launches."""

    n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.n += 1
        return func(*args, **(kwargs or {}))


def peak_mib(call) -> float:
    """The largest total of the tensors alive at one time that ``call`` made."""
    tracker = MemTracker()
    with tracker:
        call()
    snapshot = tracker.get_tracker_snapshot("peak")
    return max(found["Total"] for found in snapshot.values()) / 1024**2


def arrays(value) -> dict:
    """The tensors that the filters of an operator hold, by address."""
    if isinstance(value, torch.Tensor):
        storage = value.untyped_storage()
        return {storage.data_ptr(): storage.nbytes()}
    if isinstance(value, dict) or hasattr(value, "items"):
        parts = list(value.values())
    elif isinstance(value, (tuple, list)):
        parts = list(value)
    elif hasattr(value, "__dataclass_fields__"):
        parts = [getattr(value, name) for name in value.__dataclass_fields__]
    elif hasattr(value, "__slots__") or hasattr(value, "__dict__"):
        names = [n for c in type(value).__mro__ for n in getattr(c, "__slots__", ())]
        parts = [getattr(value, n, None) for n in (*names, *getattr(value, "__dict__", {}))]
    else:
        parts = []
    found = {}
    for part in parts:
        found.update(arrays(part))
    return found


def cost(maps: int, distinct: int, side: int, what: str, threads: int) -> dict:
    torch.set_num_threads(threads)
    estel.set_default_dtype("float32")
    x = np.random.default_rng(5).standard_normal((maps, 1, side, side)).astype(np.float32)
    masks = np.zeros((maps, side, side), dtype=bool)
    for e in range(maps):
        rng = np.random.default_rng(1000 + (e % distinct if distinct else e))
        masks[e].reshape(-1)[rng.choice(side * side, side, replace=False)] = True
    options = {"standardize": False, "compute_PS": False}
    began = time.perf_counter()
    if distinct == 0:
        batches = [estel.Data2D(x[e : e + 1], mask=masks[e], pbc=True) for e in range(maps)]
    else:
        batches = [estel.Data2D(x, mask=masks[0] if distinct == 1 else masks, pbc=True)]
    operators = [estel.STOperator(data, 3, **options) for data in batches]
    build = time.perf_counter() - began

    def vector(data, op, array):
        return op.apply(data.with_array(array), norm="none").to_vector()

    def call():
        out = 0
        for data, op in zip(batches, operators):
            if what == "forward":
                out += int(vector(data, op, data.array).shape[0])
            else:
                leaf = data.array.detach().requires_grad_(True)
                (vector(data, op, leaf) ** 2).sum().backward()
                out += int(leaf.grad.shape[0])
        return out

    call()
    times = []
    stop = time.process_time() + 2.0
    while len(times) < 3 or (time.process_time() < stop and len(times) < 15):
        began = time.process_time()
        call()
        times.append(time.process_time() - began)
    peak = peak_mib(call)
    held = {}
    for op in operators:
        held.update(arrays(op.filters))
    with Count() as counted:
        call()
    plan = operators[0].plan
    sets = len({p._layout() for p in plan.elements}) or 1
    return {"seconds": statistics.median(times), "build": build, "peak_mib": peak, "filters_mib": sum(held.values()) / 1024**2,
            "operations": counted.n, "sets": sets}


def alone() -> dict:
    """The largest difference, over the largest value of the family, between a map in a batch of
    six with six masks and the same map alone."""
    torch.set_num_threads(1)
    estel.set_default_dtype("float64")
    rng = np.random.default_rng(14)
    cases = {
        "2D, 64 x 64, periodic": (estel.Data2D, (64, 64), {"pbc": True}, 4),
        "2D, 64 x 64, open": (estel.Data2D, (64, 64), {"pbc": False}, 4),
        "1D, 256, periodic": (estel.Data1D, (256,), {"pbc": True}, 5),
        "1D, 256, open": (estel.Data1D, (256,), {"pbc": False}, 5),
        "HEALPix, nside 16": (estel.DataHealpix, (3072,), {}, 3),
    }
    found = {}
    for name, (cls, shape, options, J) in cases.items():
        x = rng.standard_normal((6, 2, *shape)).cumsum(axis=-1) * 0.1 + rng.standard_normal((6, 2, *shape))
        # No missing pixel, then 1 to 20 % of scattered pixels.
        for e, share in enumerate((0.0, 0.01, 0.02, 0.05, 0.1, 0.2)):
            missing = rng.random(shape) < share
            x[e][:, missing] = np.nan
        data = cls(x, **options)
        stats = estel.STOperator(data, J).apply(data)
        worst, held, nan = {}, [], 0
        for grid in stats._grids:
            whole = np.asarray(stats.full_grid(grid.name))
            each = []
            for e in range(6):
                own = data[e]
                each.append(np.asarray(estel.STOperator(own, J).apply(own).full_grid(grid.name))[0])
            expected = np.stack(each)
            if (np.isnan(whole) != np.isnan(expected)).any():
                raise SystemExit(f"{name}, {grid.name}: the NaN are not at the same entries")
            scale = np.nanmax(np.abs(expected)) if grid.name != "mean" else 1.0
            worst[grid.name] = float(np.nanmax(np.abs(whole - expected)) / scale)
        lengths = [int(e.to_vector().shape[0]) for e in stats._elements]
        found[name] = {"worst": worst, "lengths": lengths}
    return found


if __name__ == "__main__":
    if sys.argv[1] == "cost":
        maps, distinct, side = (int(a) for a in sys.argv[2:5])
        threads = int(sys.argv[6]) if len(sys.argv) > 6 else 1
        out = cost(maps, distinct, side, sys.argv[5], threads)
        out = {"maps": maps, "distinct": distinct, "side": side, "what": sys.argv[5], **out}
    else:
        out = alone()
    print(json.dumps(out))
