"""The figures of the pull request of chunk 15: what estel.plot draws, on a 2D map and on 1D series.

    python plots.py            (ESTEL of the branch main-15-export-plots, with matplotlib; CPU, ~10 s)

2D: a log-normal field of 64 x 64 periodic pixels, exp(0.7 g) with g Gaussian of spectrum f^-2 and
unit variance (seed 0); four syntheses of it (30 iterations of L-BFGS, J = 3, L = 4, the defaults
otherwise); and four fields with its Fourier moduli and random phases, Gaussian to a good
approximation, with the same spectrum (seed 9).
1D: eight series of 4096 periodic pixels, bursts that start at once and decay in 20 pixels, at
random times (0.02 per pixel, seeds 0 to 7), with a white noise of 2 % of their rms (which keeps the
finest scales above rounding), and the same series read backwards."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import estel

HERE = Path(__file__).parent
estel.set_default_device("cpu")
estel.set_default_dtype("float64")


def save(figure, name):
    figure.savefig(HERE / f"{name}.png", dpi=110)
    plt.close(figure)


# ---------------------------------------------------------------- 2D
n = 64
f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None, :])
f[0, 0] = 1.0
g = np.fft.ifft2(np.fft.fft2(np.random.default_rng(0).standard_normal((n, n))) / f).real
field = np.exp(0.7 * g / g.std())
white = np.fft.fft2(np.random.default_rng(9).standard_normal((4, n, n)))
phases = np.fft.ifft2(np.abs(np.fft.fft2(field)) * white / np.abs(white)).real
phases += field.mean() - phases.mean(axis=(1, 2), keepdims=True)
result = estel.synthesize_from_maps(field, n_batch=4, max_iter=30, seed=0, st_kwargs={"J": 3})
print("loss of the synthesis: first", float(result.losses[0]), "last", float(result.losses[-1]))

data = estel.Data2D(field, pbc=True)
others = {
    "synthesis": estel.Data2D(np.asarray(result.field).reshape(4, 1, n, n), pbc=True),
    "random phases": estel.Data2D(phases[:, None], pbc=True),
}
operator = estel.STOperator(data, J=3, L=4)
target = operator.apply(data)
stats = {"target": target, **{k: operator.apply(d, target, norm="ref") for k, d in others.items()}}
reduced = {k: s.reduce(iso=True) for k, s in stats.items()}
save(estel.plot.coefficients(reduced, "S3"), "2d-S3-iso")
save(estel.plot.coefficients(stats, "S1"), "2d-S1")
with plt.style.context("dark_background"):
    save(estel.plot.coefficients(reduced, "S3"), "2d-S3-iso-dark")
raw = estel.STOperator(data, J=3, standardize=False)
save(
    estel.plot.spectrum(
        {"target": raw.apply(data, norm="none"), **{k: raw.apply(d, norm="none") for k, d in others.items()}}
    ),
    "2d-spectrum",
)
save(estel.plot.coefficients(stats, "S4"), "2d-S4-not-to-show")

# ---------------------------------------------------------------- 1D
N, series = 4096, []
for seed in range(8):
    rng = np.random.default_rng(seed)
    starts = (rng.random(N) < 0.02) * rng.exponential(size=N)
    decay = np.exp(-np.arange(N) / 20)
    x = np.fft.ifft(np.fft.fft(starts) * np.fft.fft(decay)).real
    series.append(x + 0.02 * x.std() * rng.standard_normal(N))
x = np.stack(series)[:, None]
bursts, backwards = estel.Data1D(x, pbc=True), estel.Data1D(x[..., ::-1].copy(), pbc=True)
line = estel.STOperator(bursts, J=6)
both = {"bursts": line.apply(bursts), "read backwards": estel.STOperator(backwards, J=6).apply(backwards)}
save(estel.plot.coefficients(both, "S3"), "1d-S3")
plain = estel.STOperator(bursts, J=6, standardize=False)
save(
    estel.plot.spectrum(
        {"bursts": plain.apply(bursts, norm="none"), "read backwards": plain.apply(backwards, norm="none")}
    ),
    "1d-spectrum",
)
a, b = (np.asarray(s.full_grid("S3"))[:, 0, 0, :, :, 0, 0] for s in both.values())
gap = np.nanmax(np.abs(a - np.conj(b)), axis=0, where=~np.isnan(a), initial=0)
# At j2 = j3 = J the low-pass filter acts twice, and shifts a map by half a pixel each time
# (maths.md M-LOWPASS, "The half-pixel shift"): that one coefficient is not its own mirror image.
print("S3 read backwards is the conjugate: largest difference", gap.ravel()[:-1].max(), "; at (6, 6)", gap[-1, -1])
