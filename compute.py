"""The numbers of the figures of chunk 11 (LF63), for one tree of ESTEL.

    python compute.py waves OUT.json          # the statistics of waves
    python compute.py cost CASE OUT.json      # the cost of one case, in a fresh process

Run by make_figures.py with PYTHONPATH on the tree to measure. The orientations are the defaults of
each tree: nothing here depends on LF63.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import estel
from estel import Data1D, Data2D, DataTensorProd, STOperatorTensorProd

GEOMETRIES = {2: Data2D, 1: Data1D}
DRAWS = 8
ANGLES = tuple(range(0, 360, 45))
COST = {
    # name: (blocks, spatial shape, J)
    "2D+1D, 16x16x32, J=(2, 3)": ((2, 1), (16, 16, 32), [2, 3]),
    "1D+1D, 64x256, J=(4, 6)": ((1, 1), (64, 256), [4, 6]),
    "2D+2D, 8x8x8x8, J=(1, 1)": ((2, 2), (8, 8, 8, 8), [1, 1]),
    "2D+2D, 8x8x16x16, J=(1, 2)": ((2, 2), (8, 8, 16, 16), [1, 2]),
    "2D+2D, 8x8x8x8, J=(2, 2)": ((2, 2), (8, 8, 8, 8), [2, 2]),
}


def data_of(fields, blocks):
    """The data of ``fields``, a batch of maps of one channel."""
    geometries = [GEOMETRIES[b] for b in blocks]
    return DataTensorProd(fields[:, None], geometries, pbc=[True] * len(blocks))


def modes(shape):
    return np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij", sparse=True)


def ring(*axes):
    """The modes of a block near the peak of its finest wavelet, 0.35 cycle per pixel."""
    radius = np.sqrt(sum(f**2 for f in axes))
    return (radius > 0.28) & (radius < 0.42)


def noise_through(mask, seed):
    """A real Gaussian field, white on the modes of ``mask`` (which holds each mode with its
    opposite) and null elsewhere, of variance 1."""
    white = np.random.default_rng(seed).standard_normal(mask.shape)
    x = np.fft.ifftn(np.fft.fftn(white) * mask).real
    return x / x.std()


def phase_space(angle):
    """Waves cos(k.x + q.v) in space (x, y) and velocity (v_x, v_y), 12 pixels per axis: k in every
    direction, q at ``angle`` degrees of k, within 15 degrees."""
    kx, ky, qx, qy = modes((12,) * 4)
    between = np.angle((qx + 1j * qy) * np.conj(kx + 1j * ky) * np.exp(-1j * np.deg2rad(angle)))
    return ring(kx, ky) & ring(qx, qy) & (np.abs(between) < np.deg2rad(15))


def travelling(ndim, way):
    """Waves cos(k.x - w t) that move towards x > 0 (``way`` = 1) or x < 0 (-1), in 2D or 1D space
    and in time."""
    *k, w = modes((24,) * 3 if ndim == 2 else (96, 96))
    return ring(*k) & ring(w) & (k[0] * w * way < 0)


def s2(masks, blocks):
    """S2 at the finest wavelet scale of both blocks, by orientation, of ``DRAWS`` fields for each
    mask: ``(mask, draw, l_0, l_1)``. The same draws of the noise for every mask and every tree."""
    operator, out = None, []
    for mask in masks:
        data = data_of(np.stack([noise_through(mask, seed) for seed in range(DRAWS)]), blocks)
        if operator is None:
            operator = STOperatorTensorProd(data, [1, 1], standardize=False)
        stats = operator.apply(data, norm="none")
        out.append(np.asarray(stats.full_grid("S2"))[:, 0, 0, 0, 0].real.tolist())
    return out


def waves():
    return {
        "angles": ANGLES,
        "phase_space": s2([phase_space(angle) for angle in ANGLES], (2, 2)),
        "travelling": {
            name: s2([travelling(ndim, way) for way in (1, -1)], (ndim, 1))
            for name, ndim in (("2D+1D", 2), ("1D+1D", 1))
        },
    }


def peak_bytes(run):
    """The most memory that PyTorch holds at once during ``run``, above what it holds before."""
    with torch.profiler.profile(profile_memory=True) as profile:
        run()
    held = peak = 0
    events = [e for e in profile.profiler.kineto_results.events() if e.name() == "[memory]"]
    for event in sorted(events, key=lambda e: e.start_ns()):
        held += event.nbytes()
        peak = max(peak, held)
    return peak


def cost(name):
    torch.set_num_threads(1)
    blocks, shape, scales = COST[name]
    rng = np.random.default_rng(0)
    data = data_of(rng.standard_normal((1, *shape)).astype(np.float32), blocks)
    other = torch.from_numpy(rng.standard_normal((1, 1, *shape)).astype(np.float32))
    operator = STOperatorTensorProd(data, scales)

    def vector(x):
        return operator.apply(DataTensorProd(x, data_blocks, pbc=pbc), norm="self").to_vector()

    data_blocks, pbc = [GEOMETRIES[b] for b in blocks], [True] * len(blocks)
    x = torch.from_numpy(np.array(rng.standard_normal((1, 1, *shape)), dtype=np.float32))
    target = vector(other).detach()

    def forward():
        with torch.no_grad():
            return vector(x)

    def gradient():
        y = x.clone().requires_grad_(True)
        ((vector(y) - target) ** 2).sum().backward()
        return y.grad

    out = {"reals": int(target.numel())}
    for key, run in (("forward", forward), ("gradient", gradient)):
        run()  # the first call builds the tables
        start, times = time.process_time(), []
        while len(times) < 3 or (time.process_time() - start < 1.0 and len(times) < 20):
            before = time.process_time()
            run()
            times.append(time.process_time() - before)
        out[key] = {"seconds": min(times), "bytes": peak_bytes(run)}
    return out


if __name__ == "__main__":
    result = waves() if sys.argv[1] == "waves" else cost(sys.argv[2])
    print(estel.__file__)  # the version measured
    Path(sys.argv[-1]).write_text(json.dumps(result))
