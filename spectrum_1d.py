"""Chunk 3, the power spectrum of 1D data (LF10, M-PS-1D): a known spectrum recovered.

    uv run --locked --with matplotlib python spectrum_1d.py [OUTPUT_DIRECTORY]

from a checkout of the branch main-03-spectra-1d of ESTEL (on `main` before it, STOperator refuses
the power spectrum of 1D data: there is nothing to compare with). About 20 s on a laptop, CPU.

Data: Gaussian fields of N = 512 pixels, spectral density P(f) = f^-a, a = 1, 2, 3, f in cycles per
pixel, no power at f = 0; 1,000 draws per panel.

- periodic: drawn on the N pixels;
- open: drawn on a periodic axis of 16 N pixels, of which the first N are kept (pbc=False);
- open, in orange: the same open fields given to the estimator of periodic data (fft), to see
  what cropping the borders brings;
- missing pixels: 10 % of them, one gap of 5 % and 5 % scattered, 10 masks drawn at random, 100 of
  the draws each. The standard error there is that of the 10 means, one per mask, since the
  draws of one mask are not independent of it; elsewhere it is that of the 1,000 draws.

The estimator is ESTEL's automatic choice, at the default J (7) and number of bins (18), through
the public API, with standardize=False. The reference of a bin is what the definition of the bin
gives on the law itself, sum_k N_k W_b(k) P(k/N) / Z_b, computed here from the formulas of M-PS-2D
and M-PS-1D and not by the library.
"""

import pathlib
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import estel

N, DRAWS, MASKS, LONG = 512, 1000, 10, 16
SLOPES = (1, 2, 3)
CASES = (
    ("periodic", True, False),
    ("open", False, False),
    ("periodic, missing pixels", True, True),
    ("open, missing pixels", False, True),
)
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"


def fields(slope: int, periodic: bool, rng: np.random.Generator) -> np.ndarray:
    """(DRAWS, N): draws whose modes have E|x_hat(k)|^2 = f^-slope (orthonormal transform)."""
    size = N if periodic else LONG * N
    f = np.fft.rfftfreq(size)
    amplitude = np.zeros_like(f)
    amplitude[1:] = f[1:] ** (-slope / 2)
    white = rng.standard_normal((DRAWS, size))
    return np.fft.irfft(np.fft.rfft(white, axis=1) * amplitude, n=size, axis=1)[:, :N]


def masks(rng: np.random.Generator) -> np.ndarray:
    """(MASKS, N), True = missing: a gap of 5 % of the pixels and 5 % scattered elsewhere."""
    n = round(0.05 * N)
    out = np.zeros((MASKS, N), dtype=bool)
    for mask in out:
        start = rng.integers(0, N - n)
        mask[start : start + n] = True
        mask[rng.choice(np.flatnonzero(~mask), n, replace=False)] = True
    return out


def binned_law(slope: int, n_bins: int, J: int) -> tuple[np.ndarray, np.ndarray]:
    """The bin centres in cycles per pixel, and the law averaged over each bin as M-PS-1D says."""
    k = np.arange(1, N // 2 + 1)
    modes = np.where(k == N // 2, 1.0, 2.0)
    top = N / 2 / np.sqrt(2)
    edges = np.linspace(np.log(top / 2 ** (J - 1)), np.log(top), n_bins + 1)
    centre, width = (edges[1:] + edges[:-1]) / 2, np.diff(edges)
    window = np.exp(-((np.log(k) - centre[:, None]) ** 2) / (2 * width[:, None] ** 2))
    law = (window * modes * (k / N) ** -float(slope)).sum(axis=1) / (window * modes).sum(axis=1)
    return np.exp(centre) / N, law


def spectrum(
    x: np.ndarray, periodic: bool, mask: np.ndarray | None, method: str = "auto"
) -> tuple:
    """(draws, bins) through STOperator, the bin centres, J and the estimator chosen."""
    data = estel.Data1D(x, mask=mask, pbc=periodic, leading_axis="batch")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        operator = estel.STOperator(data, standardize=False, spectrum_method=method)
        stats = operator.apply(data, norm="none")
    values = np.asarray(stats.full_grid("PS"))[:, 0, 0].real
    return values, np.asarray(stats.bin_centers), operator.J, operator.plan.spectrum.method


def main() -> None:
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    estel.set_default_dtype("float64")
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "text.color": INK})
    fig, axes = plt.subplots(3, 4, figsize=(11, 7.4), sharex=True, sharey="row")
    rows = ["slope,case,estimator,bin,frequency,mean_ratio,standard_error,p16,p84,law_over_centre"]
    for i, slope in enumerate(SLOPES):
        for j, (name, periodic, missing) in enumerate(CASES):
            rng = np.random.default_rng([2026, slope, j])
            x = fields(slope, periodic, rng)
            if missing:
                parts = [
                    spectrum(part, periodic, mask)
                    for part, mask in zip(np.split(x, MASKS), masks(rng), strict=True)
                ]
                values = np.concatenate([part[0] for part in parts])
                _, centres, J, method = parts[0]
            else:
                values, centres, J, method = spectrum(x, periodic, None)
            mine, law = binned_law(slope, values.shape[1], J)
            np.testing.assert_allclose(mine, centres, rtol=1e-12)
            ratio = values / law
            mean = ratio.mean(axis=0)
            groups = ratio.reshape(MASKS, -1, len(mean)).mean(axis=1) if missing else ratio
            error = groups.std(axis=0, ddof=1) / np.sqrt(len(groups))
            low, high = np.percentile(ratio, [16, 84], axis=0)
            at_centre = law / centres ** -float(slope)
            for b in range(len(mean)):
                cells = (centres[b], mean[b], error[b], low[b], high[b], at_centre[b])
                rows.append(f"{slope},{name.replace(',', ' +')},{method},{b},"
                            + ",".join(f"{c:.5g}" for c in cells))
            ax = axes[i, j]
            ax.axhline(1.0, color=MUTED, lw=0.8)
            ax.fill_between(centres, low, high, color=BLUE, alpha=0.18, lw=0,
                            label="one field: 16 to 84 % of the draws")
            ax.errorbar(centres, mean, yerr=2 * error, color=BLUE, lw=1.6, marker="o", ms=3.5,
                        elinewidth=1, label="mean of 1,000 fields (bars: 2 standard errors)")
            ax.plot(centres, at_centre, color=MUTED, lw=1.2, ls=(0, (4, 2)),
                    label="law averaged over the bin / law at its centre")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(MUTED)
            if name == "open":
                plain = spectrum(x, periodic, None, "fft")[0].mean(axis=0) / law
                ax.plot(centres, plain, color=ORANGE, lw=1.6, marker="s", ms=3,
                        label="mean, the open field read as periodic (fft)")
                rows.extend(f"{slope},open read as periodic,fft,{b},{centres[b]:.5g},{v:.5g},,,,"
                            for b, v in enumerate(plain))
            if i == 0:
                ax.set_title(f"{name}\nestimator: {method}", fontsize=9.5)
            if i == 2:
                ax.set_xlabel("frequency (cycles per pixel)")
            if j == 0:
                ax.set_ylabel(f"P(f) = f$^{{-{slope}}}$\nestimate / law", fontsize=9)
    from matplotlib.ticker import FuncFormatter, NullFormatter

    axes[0, 0].set_yticks([0.5, 0.7, 1, 1.4])
    for ax in axes[:, 0]:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0, 0].yaxis.set_minor_formatter(NullFormatter())
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "spectrum_1d.png", dpi=150, facecolor="white")
    (out / "spectrum_1d.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
