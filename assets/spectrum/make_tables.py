"""The tables of the figures of ``make_figure.py``: how far the power spectrum of ESTEL is from the
true one, on data whose spectrum is known.

    uv run python assets/spectrum/make_tables.py

writes ``spectrum_1d.csv`` and ``spectrum_2d.csv`` beside it (about 20 s and 3 min on a laptop, on
the CPU). Run it again, then ``make_figure.py``, when the estimators of the spectrum change; the
captions and the warnings of the pages ``docs/user/examples/1d.md`` and ``2d.md`` cite its numbers.

**The columns.** One row per bin, of centre ``frequency`` in cycles per pixel, for one true spectrum
f^-``slope`` and one kind of data, ``case``. ``mean`` is the mean over the draws of the spectrum
given by ESTEL divided by the true one; ``standard_error`` is that of this mean; ``p16`` and ``p84``
are the percentiles of the same ratio over the draws, that is how far one signal, or one map, falls
alone.

**The data** are Gaussian, isotropic in 2D, with no power at f = 0. With missing pixels, the draws
share a few masks, and the standard error is that of the means of the masks.

- In 1D, 1,000 signals of 512 pixels per slope and case. Those that are not periodic are the first
  pixels of periodic signals 16 times longer. The missing pixels are 10 % of the signal, one gap of
  5 % and 5 % scattered, at 10 random places.
- In 2D, 400 maps of 128 x 128 pixels per slope and case. Those that are not periodic are the corner
  of periodic maps 8 times wider. The missing pixels are 10 % of the map, at 20 random places: five
  square holes of 18 x 18 pixels, or as many pixels scattered one by one.

On steep spectra the error of data that are not periodic grows with the length they are cut from: in
2D at the slope -4, the largest is 26 times here, 15 from maps 4 times wider and 33 from maps 16
times wider, and 1.17 if the spectrum is (k0^2 + f^2)^-2, k0 = 1/64 cycle per pixel, which flattens
below k0. The expectation, computed once without draws, on 30 December 2026, is 24, 15, 33 and 1.17,
and 1.33 for a spectrum strictly flat below k0.

**The spectrum** is that of ``STOperator`` at its defaults, but ``standardize=False``, which keeps
the units of the true one, and ``L=1`` in 2D, which does not enter it. The true value of a bin is
the law averaged over the window of the bin, over the modes of the data (maths.md M-PS-1D, M-PS-2D,
M-PS-FREQ), computed here and not by ESTEL. It is not the law at the centre of the bin: in 2D it is
6 to 10 % below it at the slope -2, 3 to 8 % below at -3, and up to 6 % above at -4.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

import estel

HERE = Path(__file__).resolve().parent
HEADER = "slope,case,frequency,mean,standard_error,p16,p84"

N, DRAWS, MASKS, LONGER, SLOPES = 512, 1000, 10, 16, (1, 2, 3)
CASES = (  # the name in the table, periodic, with missing pixels
    ("periodic", True, False),
    ("not periodic", False, False),
    ("periodic + missing pixels", True, True),
    ("not periodic + missing pixels", False, True),
)

SIDE, DRAWS_2D, MASKS_2D, WIDER, SLOPES_2D = 128, 400, 20, 8, (1, 2, 3, 4)
HOLES, HOLE_SIDE = 5, 18
CASES_2D = (  # the name in the table, periodic, the kind of missing pixels
    ("periodic", True, ""),
    ("not periodic", False, ""),
    ("periodic + square holes", True, "holes"),
    ("periodic + scattered missing pixels", True, "scattered"),
    ("not periodic + square holes", False, "holes"),
)


def signals(slope: int, periodic: bool, rng: np.random.Generator) -> np.ndarray:
    """``(DRAWS, N)``: signals of spectrum f^-slope."""
    size = N if periodic else LONGER * N
    f = np.fft.rfftfreq(size)
    amplitude = np.zeros_like(f)
    amplitude[1:] = f[1:] ** (-slope / 2)
    white = rng.standard_normal((DRAWS, size))
    return np.fft.irfft(np.fft.rfft(white, axis=1) * amplitude, n=size, axis=1)[:, :N]


def maps(slope: int, periodic: bool, rng: np.random.Generator) -> np.ndarray:
    """``(DRAWS_2D, SIDE, SIDE)``: maps of spectrum f^-slope, drawn one by one."""
    size = SIDE if periodic else WIDER * SIDE
    f = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size))
    f[0, 0] = np.inf
    amplitude = f ** (-slope / 2)
    out = np.empty((DRAWS_2D, SIDE, SIDE))
    for field in out:
        white = np.fft.rfft2(rng.standard_normal((size, size)))
        field[:] = np.fft.irfft2(white * amplitude, s=(size, size))[:SIDE, :SIDE]
    return out


def masks(rng: np.random.Generator) -> np.ndarray:
    """``(MASKS, N)``, True where a pixel is missing."""
    n = round(0.05 * N)
    out = np.zeros((MASKS, N), dtype=bool)
    for mask in out:
        start = rng.integers(0, N - n)
        mask[start : start + n] = True
        mask[rng.choice(np.flatnonzero(~mask), n, replace=False)] = True
    return out


def masks_2d(kind: str, rng: np.random.Generator) -> np.ndarray:
    """``(MASKS_2D, SIDE, SIDE)``, True where a pixel is missing: holes that do not touch, or
    pixels scattered one by one."""
    out = np.zeros((MASKS_2D, SIDE, SIDE), dtype=bool)
    for mask in out:
        if kind == "scattered":
            mask.flat[rng.choice(mask.size, HOLES * HOLE_SIDE**2, replace=False)] = True
            continue
        while mask.sum() < HOLES * HOLE_SIDE**2:
            i, j = rng.integers(0, SIDE - HOLE_SIDE, 2)
            around = mask[max(i - 1, 0) : i + HOLE_SIDE + 1, max(j - 1, 0) : j + HOLE_SIDE + 1]
            if not around.any():
                mask[i : i + HOLE_SIDE, j : j + HOLE_SIDE] = True
    return out


def true_bins(slope: int, n_bins: int, n_scales: int) -> tuple[np.ndarray, np.ndarray]:
    """In 1D, the centres of the bins, in cycles per pixel, and the law averaged over each bin;
    the number of scales of the operator, J, sets their band."""
    k = np.arange(1, N // 2 + 1)
    modes = np.where(k == N // 2, 1.0, 2.0)
    top = N / 2 / np.sqrt(2)
    edges = np.linspace(np.log(top / 2 ** (n_scales - 1)), np.log(top), n_bins + 1)
    centre, width = (edges[1:] + edges[:-1]) / 2, np.diff(edges)
    window = np.exp(-((np.log(k) - centre[:, None]) ** 2) / (2 * width[:, None] ** 2))
    law = (window * modes * (k / N) ** -float(slope)).sum(axis=1) / (window * modes).sum(axis=1)
    return np.exp(centre) / N, law


def true_bins_2d(slope: int, n_bins: int, n_scales: int) -> tuple[np.ndarray, np.ndarray]:
    """The same in 2D: each mode at its own frequency, up to half a cycle per pixel."""
    f = np.hypot(np.fft.fftfreq(SIDE)[:, None], np.fft.fftfreq(SIDE)).ravel()
    f = f[(f > 0) & (f <= 0.5)]
    top = 1 / (2 * np.sqrt(2))
    edges = np.linspace(np.log(top / 2 ** (n_scales - 1)), np.log(top), n_bins + 1)
    centre, width = (edges[1:] + edges[:-1]) / 2, np.diff(edges)
    window = np.exp(-((np.log(f) - centre[:, None]) ** 2) / (2 * width[:, None] ** 2))
    return np.exp(centre), (window * f ** -float(slope)).sum(axis=1) / window.sum(axis=1)


def spectrum(x: np.ndarray, periodic: bool, mask: np.ndarray | None) -> tuple:
    """The spectrum of each signal or map, ``(draws, bins)``, the centres of its bins, and J."""
    if x.ndim == 2:
        data = estel.Data1D(x, mask, pbc=periodic, leading_axis="batch")
        operator = estel.STOperator(data, standardize=False)
    else:
        data = estel.Data2D(x[:, None], mask, pbc=periodic)
        operator = estel.STOperator(data, L=1, standardize=False)
    stats = operator.apply(data, norm="none")
    return np.asarray(stats.full_grid("PS"))[:, 0, 0].real, stats.bin_centers, operator.J


def rows(slope: int, name: str, x: np.ndarray, periodic: bool, missing: np.ndarray | None) -> list:
    """The rows of one slope and one case, from its data ``x`` and its masks, each shared by as
    many draws."""
    if missing is None:
        few = np.split(x, 1 if x.ndim == 2 else 8)  # maps take more memory than signals
        parts = [spectrum(part, periodic, None) for part in few]
    else:
        parts = [
            spectrum(part, periodic, mask)
            for part, mask in zip(np.split(x, len(missing)), missing, strict=True)
        ]
    values = np.concatenate([part[0] for part in parts])
    _, centres, n_scales = parts[0]
    truth = true_bins if x.ndim == 2 else true_bins_2d
    mine, law = truth(slope, values.shape[1], n_scales)
    np.testing.assert_allclose(mine, centres, rtol=1e-12)
    ratio = values / law
    mean = ratio.mean(axis=0)
    groups = ratio
    if missing is not None:
        groups = ratio.reshape(len(missing), -1, len(mean)).mean(axis=1)
    error = groups.std(axis=0, ddof=1) / np.sqrt(len(groups))
    low, high = np.percentile(ratio, [16, 84], axis=0)
    columns = zip(centres, mean, error, low, high, strict=True)
    return [f"{slope},{name}," + ",".join(f"{cell:.5g}" for cell in row) for row in columns]


def table_1d() -> list[str]:
    table = []
    for slope in SLOPES:
        for number, (name, periodic, missing) in enumerate(CASES):
            rng = np.random.default_rng([2026, slope, number])
            x = signals(slope, periodic, rng)
            table += rows(slope, name, x, periodic, masks(rng) if missing else None)
    return table


def table_2d() -> list[str]:
    table = []
    for slope in SLOPES_2D:
        for number, (name, periodic, kind) in enumerate(CASES_2D):
            rng = np.random.default_rng([2026, 2, slope, number])
            x = maps(slope, periodic, rng)
            table += rows(slope, name, x, periodic, masks_2d(kind, rng) if kind else None)
    return table


def main() -> None:
    warnings.simplefilter("ignore", UserWarning)
    estel.set_default_device("cpu")
    estel.set_default_dtype("float64")
    for name, table in (("spectrum_1d.csv", table_1d), ("spectrum_2d.csv", table_2d)):
        lines = [HEADER, *table()]
        (HERE / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{name}: {len(lines) - 1} rows")


if __name__ == "__main__":
    main()
