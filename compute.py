"""The numbers of the figures of chunk 12 (LF10, LF26), for the ESTEL on PYTHONPATH.

    python compute.py spectrum BETA OUT.json   # the joint spectrum of a known process
    python compute.py films OUT.json           # iso on films, and on the same films backwards
    python compute.py cost CASE OUT.json       # the cost of the spectrum and of iso
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from estel import Data1D, Data2D, DataTensorProd, STOperatorTensorProd

warnings.simplefilter("ignore")
torch.set_num_threads(2)
GEOMETRIES = {2: Data2D, 1: Data1D}
N = 32  # pixels per axis of the films whose spectrum is taken
SPEED = 1.0  # pixels per step, along the first axis of space
F0 = 1.0 / 64  # where the spectrum flattens, in cycles per pixel
SPECTRUM_DRAWS = 64
FILMS = 48
SIZE = 24  # pixels per axis of the films of rings


def product(x, blocks=(2, 1), pbc=None, mask=None):
    geometries = [GEOMETRIES[b] for b in blocks]
    return DataTensorProd(x, geometries, mask, pbc=pbc or [True] * len(blocks))


# ---------------------------------------------------------------------- the joint spectrum


def density(shape, beta):
    """The power of each mode: an isotropic law of index ``beta`` in space and time, seen from a frame
    in which the pattern moves at SPEED: (f0^2 + kx^2 + ky^2 + (w + SPEED kx)^2)^(-beta/2)."""
    kx, ky, w = np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij", sparse=True)
    return (F0**2 + kx**2 + ky**2 + (w + SPEED * kx) ** 2) ** (-beta / 2)


def films_of(shape, beta, seeds):
    root = np.sqrt(density(shape, beta))
    noise = np.stack([np.random.default_rng(s).standard_normal(shape) for s in seeds])
    return np.fft.ifftn(np.fft.fftn(noise, axes=(1, 2, 3)) * root, axes=(1, 2, 3)).real


def windows(frequency, inside):
    """The seven bins of a block of 32 pixels (J = 3), written out from docs/maths.md, 3.13: a
    Gaussian of half height where the first bin is at half height, then six log-Gaussians."""
    edges = np.linspace(np.log(1 / (2 * np.sqrt(2)) / 4), np.log(1 / (2 * np.sqrt(2))), 7)
    delta = edges[1] - edges[0]
    half = np.exp((edges[0] + edges[1]) / 2 - np.sqrt(2 * np.log(2)) * delta)
    log_f = np.log(np.where(frequency > 0, frequency, 1.0))
    bins = [0.5 ** ((frequency / half) ** 2)]
    for low, high in zip(edges[:-1], edges[1:]):
        window = np.exp(-((log_f - (low + high) / 2) ** 2) / (2 * delta**2))
        bins.append(np.where(frequency > 0, window, 0.0))
    return np.stack(bins) * inside


def true_spectrum(shape, beta):
    """The average of the density over the joint windows, on the modes of a film of ``shape``."""
    kx, ky = np.meshgrid(np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1]), indexing="ij")
    f = np.hypot(kx, ky)
    space = windows(f, f <= 0.5 + 1e-12).reshape(7, -1)
    in_time = windows(np.abs(np.fft.fftfreq(shape[2])), 1.0)
    power = density(shape, beta).reshape(space.shape[1], -1)
    total = np.einsum("am,mt,bt->ab", space, power, in_time)
    norm = np.outer(space.sum(1), in_time.sum(1))
    total[0, 0] -= power[0, 0]  # the mean is left out of the bin that is low-pass in both
    norm[0, 0] -= 1.0
    return total / norm


def spectrum(beta):
    out = {}
    missing = np.random.default_rng(5).random((N,) * 3) < 0.05
    for name, pbc, large, mask in (
        ("periodic", [True, True], False, None),
        ("open in time", [True, False], "time", None),
        ("open in space and time", [False, False], "all", None),
        ("periodic, 5 % of the pixels missing", [True, True], False, missing),
    ):
        shape = {False: (N, N, N), "time": (N, N, 2 * N), "all": (2 * N,) * 3}[large]
        found = []
        for start in range(0, SPECTRUM_DRAWS, 8):
            x = films_of(shape, beta, range(start, start + 8))[:, None, :N, :N, :N]
            x = x if mask is None else np.where(mask, 0.0, x)
            data = product(x.astype(np.float32), pbc=pbc, mask=mask)
            # The spectrum does not depend on L: one orientation makes the rest cheap.
            operator = STOperatorTensorProd(data, [3, 3], [1, 1], standardize=False)
            stats = operator.apply(data, norm="none")
            found.append(np.asarray(stats.full_grid("PS"))[:, 0, 0].real)
        ratio = np.concatenate(found) / true_spectrum(shape, beta)
        out[name] = {"mean": ratio.mean(0).tolist(), "error": (
            ratio.std(0, ddof=1) / np.sqrt(SPECTRUM_DRAWS)).tolist()}  # fmt: skip
    centers = [np.asarray(c).tolist() for c in stats.bin_centers]
    return {"cases": out, "centers": centers}


# ---------------------------------------------------------------------- films, and backwards


def rings(seed):
    """A film of 24 x 24 pixels and 24 steps, periodic: 10 drops at random places and times, each a
    ring that expands by 0.8 pixel per step and fades in 6 steps."""
    rng = np.random.default_rng(seed)
    at = np.arange(SIZE)
    film = np.zeros((SIZE,) * 3)
    for x0, y0, t0 in rng.uniform(0, SIZE, (10, 3)):
        dx, dy = ((at - c + SIZE / 2) % SIZE - SIZE / 2 for c in (x0, y0))
        r = np.hypot(dx[:, None], dy[None, :])[:, :, None]
        age = ((at - t0) % SIZE)[None, None, :]
        film += np.exp(-age / 6) * np.exp(-((r - 0.8 * age) ** 2) / (2 * 1.2**2))
    return film


def change_over_scatter(first, second):
    """For each coefficient of the vector, the root mean square over the films of its change, over its
    standard deviation between films; its quantiles over the coefficients that vary."""
    scatter = first.std(0, ddof=1)
    kept = scatter > 1e-6 * np.abs(first).max()
    ratio = np.sqrt(((second - first) ** 2).mean(0))[kept] / scatter[kept]
    return {"coefficients": int(kept.sum()), **{
        str(q): float(np.quantile(ratio, q)) for q in (0.5, 0.9, 0.95, 1.0)}}  # fmt: skip


def films():
    x = np.stack([rings(seed) for seed in range(FILMS)])[:, None]
    versions = {"film": x, "backwards": x[..., ::-1].copy(),
                "turned": np.rot90(x, axes=(2, 3)).copy()}  # fmt: skip
    operator = STOperatorTensorProd(product(x.astype(np.float32)), [2, 2])
    vectors, s3 = {}, {}
    # S3 at the scales (space, time) of its two filters, both in the first direction of time and in
    # the same orientation of space.
    at = [(0, 0, 0, 0), (0, 0, 1, 1), (0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 1, 1)]
    for name, field in versions.items():
        stats = operator.apply(product(field.astype(np.float32)), norm="self")
        kinds = {"none": stats, "space": stats.reduce(iso=True), "both": stats.reduce(iso=(0, 1))}
        vectors[name] = {k: np.asarray(v.to_vector()).reshape(FILMS, -1).astype(np.float64)
                         for k, v in kinds.items()}  # fmt: skip
        grid = np.asarray(kinds["space"].full_grid("S3"))[:, 0, 0]
        s3[name] = [[[float(z.real), float(z.imag)] for z in grid[(slice(None), *a)][:, 0, 0, 0]]
                    for a in at]  # fmt: skip
        if name == "film":
            real = np.asarray(kinds["both"].full_grid("S3"))
            assert np.nanmax(np.abs(real.imag)) == 0.0  # no imaginary part once time is averaged too
    change = {kind: {other: change_over_scatter(vectors["film"][kind], vectors[other][kind])
                     for other in ("turned", "backwards")} for kind in ("none", "space", "both")}  # fmt: skip
    return {"scales": at, "s3": s3, "change": change}


# ---------------------------------------------------------------------- the cost

COST = {
    # name: (blocks, shape, J)
    "2D+1D, 32x32x32, J=(3, 3)": ((2, 1), (32, 32, 32), [3, 3]),
    "2D+1D, 64x64x32, J=(4, 3)": ((2, 1), (64, 64, 32), [4, 3]),
    "1D+1D, 64x256, J=(4, 6)": ((1, 1), (64, 256), [4, 6]),
    "1D+1D+1D, 32x32x32, J=(3, 3, 3)": ((1, 1, 1), (32, 32, 32), [3, 3, 3]),
}


def peak_bytes(run):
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
    x = torch.from_numpy(rng.standard_normal((1, 1, *shape)).astype(np.float32))
    pbc = [False] * len(blocks)
    out = {}
    runs = {}
    for key in ("without", "with"):
        operator = STOperatorTensorProd(product(x, blocks, pbc), scales, compute_PS=key == "with")

        def vector(y, operator=operator):
            return operator.apply(product(y, blocks, pbc), norm="self").to_vector()

        def forward(vector=vector):
            with torch.no_grad():
                return vector(x)

        def gradient(vector=vector):
            y = x.clone().requires_grad_(True)
            ((vector(y) - 1.0) ** 2).sum().backward()

        runs[key] = {"forward": forward, "gradient": gradient}
        out[key] = {"reals": int(forward().numel())}
    # The two alternate, so that both see the same load.
    for run in ("forward", "gradient"):
        times = {"without": [], "with": []}
        runs["without"][run](), runs["with"][run]()
        for _ in range(3):
            for key in times:
                start = time.process_time()
                runs[key][run]()
                times[key].append(time.process_time() - start)
        for key in times:
            out[key][run] = {"seconds": times[key], "bytes": peak_bytes(runs[key][run])}
    if 2 in blocks:
        with torch.no_grad():
            stats = operator.apply(product(x, blocks, pbc), norm="self")
            stats.reduce(iso=True)
            start = time.process_time()
            reduced = stats.reduce(iso=True)
            out["iso"] = {"seconds": time.process_time() - start,
                          "bytes": peak_bytes(lambda: stats.reduce(iso=True)),
                          "reals": int(reduced.to_vector().numel())}  # fmt: skip
    return out


if __name__ == "__main__":
    kind = sys.argv[1]
    result = {"spectrum": lambda: spectrum(float(sys.argv[2])), "films": films,
              "cost": lambda: cost(sys.argv[2])}[kind]()  # fmt: skip
    Path(sys.argv[-1]).write_text(json.dumps(result))
