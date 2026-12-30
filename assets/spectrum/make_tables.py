"""The table of the figure of ``make_figure.py``: how far the power spectrum of ESTEL is from the
true one, on signals whose spectrum is known.

    uv run python assets/spectrum/make_tables.py

writes ``spectrum_1d.csv`` beside it (about 20 s on a laptop, on the CPU). Run it again, then
``make_figure.py``, when the estimators of the spectrum change; the caption and the warning of the
page ``docs/user/examples/1d.md`` cite its numbers.

**The columns.** One row per bin, of centre ``frequency`` in cycles per pixel, for one true spectrum
f^-``slope`` and one kind of signal, ``case``. ``mean`` is the mean over the signals of the spectrum
given by ESTEL divided by the true one; ``standard_error`` is that of this mean; ``p16`` and ``p84``
are the percentiles of the same ratio over the signals, that is how far one signal alone falls.

**The signals.** Gaussian, of 512 pixels, 1,000 per slope and case, with no power at f = 0. Those
that are not periodic are the first pixels of periodic signals 16 times longer, given with
``pbc=False``: on steep spectra their error grows with that length. The missing pixels are 10 % of
the signal, one gap of 5 % and 5 % scattered, at 10 random places for 100 signals each; the standard
error is then that of the 10 means.

**The spectrum** is that of ``STOperator`` at its defaults, but ``standardize=False``, which keeps
the units of the true one. The true value of a bin is the law averaged over the window of the bin,
sum_k N_k W_b(k) P(k / N) / Z_b (maths.md M-PS-1D), computed here and not by ESTEL.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

import estel

HERE = Path(__file__).resolve().parent
SLOPES = (1, 2, 3)
N, DRAWS, MASKS, LONGER = 512, 1000, 10, 16
CASES = (  # the name in the table, periodic, with missing pixels
    ("periodic", True, False),
    ("not periodic", False, False),
    ("periodic + missing pixels", True, True),
    ("not periodic + missing pixels", False, True),
)


def signals(slope: int, periodic: bool, rng: np.random.Generator) -> np.ndarray:
    """``(DRAWS, N)``: signals of spectrum f^-slope."""
    size = N if periodic else LONGER * N
    f = np.fft.rfftfreq(size)
    amplitude = np.zeros_like(f)
    amplitude[1:] = f[1:] ** (-slope / 2)
    white = rng.standard_normal((DRAWS, size))
    return np.fft.irfft(np.fft.rfft(white, axis=1) * amplitude, n=size, axis=1)[:, :N]


def masks(rng: np.random.Generator) -> np.ndarray:
    """``(MASKS, N)``, True where a pixel is missing."""
    n = round(0.05 * N)
    out = np.zeros((MASKS, N), dtype=bool)
    for mask in out:
        start = rng.integers(0, N - n)
        mask[start : start + n] = True
        mask[rng.choice(np.flatnonzero(~mask), n, replace=False)] = True
    return out


def true_bins(slope: int, n_bins: int, n_scales: int) -> tuple[np.ndarray, np.ndarray]:
    """The centres of the bins, in cycles per pixel, and the law averaged over each bin; the
    number of scales of the operator, J, sets their band."""
    k = np.arange(1, N // 2 + 1)
    modes = np.where(k == N // 2, 1.0, 2.0)
    top = N / 2 / np.sqrt(2)
    edges = np.linspace(np.log(top / 2 ** (n_scales - 1)), np.log(top), n_bins + 1)
    centre, width = (edges[1:] + edges[:-1]) / 2, np.diff(edges)
    window = np.exp(-((np.log(k) - centre[:, None]) ** 2) / (2 * width[:, None] ** 2))
    law = (window * modes * (k / N) ** -float(slope)).sum(axis=1) / (window * modes).sum(axis=1)
    return np.exp(centre) / N, law


def spectrum(x: np.ndarray, periodic: bool, mask: np.ndarray | None) -> tuple:
    """The spectrum of each signal, ``(signals, bins)``, the centres of its bins, and J."""
    data = estel.Data1D(x, mask, pbc=periodic, leading_axis="batch")
    operator = estel.STOperator(data, standardize=False)
    stats = operator.apply(data, norm="none")
    return np.asarray(stats.full_grid("PS"))[:, 0, 0].real, stats.bin_centers, operator.J


def rows(slope: int, number: int) -> list[str]:
    """The rows of one slope and of the case ``number`` of ``CASES``."""
    name, periodic, missing = CASES[number]
    rng = np.random.default_rng([2026, slope, number])
    x = signals(slope, periodic, rng)
    if missing:
        parts = [
            spectrum(part, periodic, mask)
            for part, mask in zip(np.split(x, MASKS), masks(rng), strict=True)
        ]
    else:
        parts = [spectrum(x, periodic, None)]
    values = np.concatenate([part[0] for part in parts])
    _, centres, n_scales = parts[0]
    mine, law = true_bins(slope, values.shape[1], n_scales)
    np.testing.assert_allclose(mine, centres, rtol=1e-12)
    ratio = values / law
    mean = ratio.mean(axis=0)
    groups = ratio.reshape(MASKS, -1, len(mean)).mean(axis=1) if missing else ratio
    error = groups.std(axis=0, ddof=1) / np.sqrt(len(groups))
    low, high = np.percentile(ratio, [16, 84], axis=0)
    columns = zip(centres, mean, error, low, high, strict=True)
    return [f"{slope},{name}," + ",".join(f"{cell:.5g}" for cell in row) for row in columns]


def main() -> None:
    warnings.simplefilter("ignore", UserWarning)
    estel.set_default_device("cpu")
    estel.set_default_dtype("float64")
    table = ["slope,case,frequency,mean,standard_error,p16,p84"]
    for slope in SLOPES:
        for number in range(len(CASES)):
            table += rows(slope, number)
    path = HERE / "spectrum_1d.csv"
    path.write_text("\n".join(table) + "\n", encoding="utf-8")
    print(f"{path.name}: {len(table) - 1} rows")


if __name__ == "__main__":
    main()
