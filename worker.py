"""The numbers of the figures of chunk 10, for the version of ESTEL found on PYTHONPATH.

    PYTHONPATH=<estel>/src python worker.py <output.npz>

Run by make_figures.py, once before and once after, with the same seeds: the two versions see the
same fields. Only the public API of ESTEL is used. Every field is periodic, 128 x 128 pixels, with
J = 5 and L = 4, the defaults, and is normalised by its own statistics, the default too. Each field
is turned by pi/2 and by pi with np.rot90, which moves the pixels and interpolates nothing.

- "isotropic": exp(g), g a Gaussian field of variance 1 with the spectral density f^-3, isotropic.
- "isotropic, f^-1": the same with the spectral density f^-1; for numbers.txt only.
- "directional": plumes. 200 sources at random places and of random strengths (exponential law)
  each leave a trail in one direction, 30 degrees from an axis, that decays over 12 pixels, and
  everything is smoothed by a Gaussian of 1 pixel. Turned by pi, the plumes point the other way.
"""

import sys
import warnings

import numpy as np

import estel
from estel import Data2D, STOperator

warnings.simplefilter("ignore")
estel.set_default_dtype("float64")
N, DRAWS = 128, 64
F1, F2 = np.fft.fftfreq(N)[:, None], np.fft.fftfreq(N)[None, :]


def isotropic(rng, slope=3):
    f = np.hypot(F1, F2)
    f[0, 0] = np.inf
    g = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * f ** (-slope / 2)).real
    return np.exp(g / g.std())


def directional(rng):
    sources = np.zeros((N, N))
    at = rng.integers(0, N, size=(2, 200))
    np.add.at(sources, tuple(at), rng.exponential(size=200))
    along = np.cos(np.pi / 6) * F1 + np.sin(np.pi / 6) * F2
    trail = 1 / (1 + 2j * np.pi * along * 12)  # the transform of exp(-s / 12), s > 0
    smooth = np.exp(-2 * np.pi**2 * (F1**2 + F2**2))
    return np.fft.ifft2(np.fft.fft2(sources) * trail * smooth).real


out = {"source": np.array(estel.__file__), "draws": np.array(DRAWS)}
kinds = {
    "isotropic": isotropic,
    "directional": directional,
    "isotropic, f^-1": lambda rng: isotropic(rng, 1),
}
for name, draw in kinds.items():
    rng = np.random.default_rng([10, len(name)])
    fields = np.stack([draw(rng) for _ in range(DRAWS)])
    out[f"{name}.field"] = fields[0]
    for turns in (0, 1, 2):
        data = Data2D(np.rot90(fields, turns, axes=(1, 2)).copy()[:, None], pbc=True)
        stats = STOperator(data, 5, 4, compute_PS=False).apply(data)
        chains = {"iso": {"iso": True}, "angular": {"angular_fourier": True}}
        for family in ("S3", "S4"):
            out[f"{name}.{turns}.whole.{family}"] = np.asarray(stats.full_grid(family))[:2, 0, 0]
        for chain, options in chains.items():
            reduced = stats.reduce(**options)
            for family in ("S3", "S4"):
                grid = np.asarray(reduced.full_grid(family))[:, 0, 0].reshape(DRAWS, -1)
                out[f"{name}.{turns}.{chain}.{family}"] = grid
np.savez(sys.argv[1], **out)
