"""The numbers of the figures of chunk 7, for the version of ESTEL found on PYTHONPATH.

    PYTHONPATH=<estel>/src python worker.py <output.npz>

Run by make_figures.py, once on `main` and once on the branch, with the same seeds: the two
versions see the same fields. Only the public API of ESTEL is used. A field is a Gaussian draw of
a process whose spectral density is P(f) = f^-beta, f in cycles per pixel, isotropic: the mode of
frequency f of the orthonormal Fourier transform has the variance P(f), whatever the shape of the
map. So the maps of every shape are draws of one process, seen on different grids.
"""

import sys
import warnings

import numpy as np

import estel
from estel import Data2D, STOperator

warnings.simplefilter("ignore")
estel.set_default_dtype("float64")
DRAWS = 256
GRIDS = [(64, 64), (64, 128), (32, 64)]
LARGE = 256  #the periodic map from which the maps that are not periodic are cut


def density(shape, beta):
    """P(f) = f^-beta at each mode of the full Fourier plane, 0 at f = 0."""
    f = np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :])
    return np.where(f > 0, np.where(f > 0, f, 1.0) ** -beta, 0.0)


def draw(rng, shape, beta):
    white = np.fft.fft2(rng.standard_normal(shape))
    return np.fft.ifft2(white * np.sqrt(density(shape, beta))).real


def spectrum(fields, pbc, j=None):
    """(draws, bins): the binned spectrum of ESTEL, not normalised, and the bin centres."""
    data = Data2D(np.asarray(fields)[:, None], pbc=pbc)
    stats = STOperator(data, j, 1, standardize=False).apply(data, norm="none")
    return np.asarray(stats.full_grid("PS"))[:, 0, 0].real, stats.bin_centers


out = {"source": np.array(estel.__file__), "draws": np.array(DRAWS)}
for beta in (3.0, 1.0):
    for n1, n2 in GRIDS:
        rng = np.random.default_rng([7, n1, n2, int(beta)])
        fields = [draw(rng, (n1, n2), beta) for _ in range(DRAWS)]
        ps, centres = spectrum(fields, True)
        out[f"periodic_{int(beta)}_{n1}x{n2}"] = ps
        out[f"centres_{n1}x{n2}"] = centres
for beta in (3.0, 1.0):
    rng = np.random.default_rng([7, LARGE, int(beta)])
    large = [draw(rng, (LARGE, LARGE), beta) for _ in range(DRAWS)]
    for n1, n2 in GRIDS:
        ps, _ = spectrum([x[:n1, :n2] for x in large], False)
        out[f"cut_{int(beta)}_{n1}x{n2}"] = ps

# Square maps, without noise: a field whose modes have exactly the power P(f), with random phases.
# The estimator is linear in the power of the modes, so its spectrum is the expected one.
for n, j in ((32, 3), (64, 4), (128, 5), (64, 5)):
    for beta in (0.0, 1.0, 2.0, 3.0):
        white = np.fft.fft2(np.random.default_rng(n).standard_normal((n, n)), norm="ortho")
        exact = white / np.abs(white) * np.sqrt(density((n, n), beta))
        ps, centres = spectrum([np.fft.ifft2(exact, norm="ortho").real], True, j)
        out[f"expected_{int(beta)}_{n}_{j}"] = ps[0]
        out[f"square_centres_{n}_{j}"] = centres
np.savez(sys.argv[1], **out)
