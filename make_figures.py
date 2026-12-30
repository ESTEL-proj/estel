"""The figures of chunk 7 (LF49, the 2D power spectrum binned at the true frequency of each mode).

    uv run --locked --group docs python <this folder>/make_figures.py

Run it from the root of a clone of ESTEL (its group `docs` has matplotlib). It takes the
sources of ESTEL before (BEFORE, `main`) and after (AFTER, the branch) from git, runs worker.py on
each with the same seeds, and writes rectangles.png, squares.png and numbers.txt beside itself.

The true value of a bin is the average of the true spectral density over the window of the bin in
the continuum, integral of W_b(f) P(f) f df over integral of W_b(f) f df, f up to 1/2 cycle per
pixel: it knows nothing of a grid, and is computed here, not by ESTEL. It is what the new
estimator tends to on a map without end, not P at the centre of the bin.
"""

import argparse
import io
import math
import os
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BEFORE = "c78975e"
AFTER = "98150bd"
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GRIDS = ("64x64", "64x128", "32x64")
XI0 = 1.0 / (2.0 * math.sqrt(2.0))


def run(repo, commit, folder):
    """The numbers of worker.py for the sources of `commit`."""
    source = folder / commit.replace("/", "_")
    archive = subprocess.run(
        ["git", "-C", str(repo), "archive", commit, "src"], check=True, capture_output=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(source, filter="data")
    target = source / "numbers.npz"
    environment = {**os.environ, "PYTHONPATH": str(source / "src")}
    subprocess.run([sys.executable, str(HERE / "worker.py"), str(target)], check=True, env=environment)
    with np.load(target) as stored:
        found = {k: stored[k] for k in stored.files}
    assert str(source.resolve()) in str(Path(str(found["source"])).resolve()), found["source"]
    return found


def true_bins(centres, j, beta):
    """The average of f^-beta over the window of each bin, in the continuum."""
    f = np.linspace(0, 0.5, 200_001)[1:]
    width = (j - 1) * math.log(2.0) / len(centres)
    found = []
    for c in centres:
        w = np.exp(-(np.log(f / c) ** 2) / (2 * width**2)) * f
        found.append((w * f**-beta).sum() / w.sum())
    return np.array(found)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9, which="both")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axhline(1.0, color=INK, lw=1.0, zorder=1.5)


def rectangles(before, after, plt, report):
    rows = [
        ("periodic_3", 3.0, "periodic, P ∝ f⁻³"),
        ("periodic_1", 1.0, "periodic, P ∝ f⁻¹"),
        ("cut_3", 3.0, "not periodic, P ∝ f⁻³"),
        ("cut_1", 1.0, "not periodic, P ∝ f⁻¹"),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(10.5, 10.6), sharey=True, sharex="col")
    for row, (key, beta, name) in zip(axes, rows, strict=True):
        for ax, grid in zip(row, GRIDS, strict=True):
            centres = after[f"centres_{grid}"]
            j = int(math.log2(min(int(n) for n in grid.split("x")))) - 2
            truth = true_bins(centres, j, beta)
            style(ax)
            for found, colour, marker, shift, label in (
                (before, ORANGE, "s", 0.985, "before (main)"),
                (after, BLUE, "o", 1.015, "after (this branch)"),
            ):
                ratio = found[f"{key}_{grid}"] / truth
                mean, spread = ratio.mean(axis=0), ratio.std(axis=0, ddof=1)
                ax.errorbar(
                    centres * shift, mean, yerr=spread, color=colour, marker=marker, ms=6, lw=2,
                    elinewidth=1.2, capsize=0, mec="white", mew=0.8, label=label,
                )
                error = spread / math.sqrt(len(ratio))
                report.append(
                    f"{key} {grid} J={j} {label}: "
                    + " ".join(f"{m:.3f}±{e:.3f}" for m, e in zip(mean, error, strict=True))
                    + "  (mean ± standard error of the mean)"
                )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([0.1, 0.2, 0.3], ["0.1", "0.2", "0.3"])
            ax.minorticks_off()
            ax.set_ylim(0.45, 7.0)
            ax.set_yticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
        row[0].set_ylabel(f"{name}\nestimated / true", color=INK, fontsize=10)
    for ax, grid in zip(axes[0], GRIDS, strict=True):
        ax.set_title(grid.replace("x", " × ") + " pixels", color=INK, fontsize=11)
    for ax in axes[-1]:
        ax.set_xlabel("frequency of the bin (cycles per pixel)", color=MUTED, fontsize=10)
    axes[0][0].legend(frameon=False, fontsize=9.5, loc="upper left", labelcolor=INK)
    draws = int(after["draws"])
    fig.text(
        0.01, 0.98, "Estimated 2D power spectrum over the true one: the same process on three grids",
        color=INK, fontsize=13,
    )
    fig.text(
        0.01, 0.958,
        f"Mean of {draws} Gaussian maps, at the default J; bars: ±1 standard deviation from map to map. "
        "True: the density averaged over the window of the bin.",
        color=MUTED, fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(HERE / "rectangles.png", dpi=150, facecolor="white")


def squares(before, after, plt, report):
    panels = [(32, 3, "32 × 32, J = 3 (default)"), (64, 4, "64 × 64, J = 4 (default)"),
              (64, 5, "64 × 64, J = 5")]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), sharey=True, sharex="col")
    for row, beta in zip(axes, (3.0, 1.0), strict=True):
        for ax, (n, j, title) in zip(row, panels, strict=True):
            centres = after[f"square_centres_{n}_{j}"]
            truth = true_bins(centres, j, beta)
            style(ax)
            for found, colour, marker, label in (
                (before, ORANGE, "s", "before (main)"),
                (after, BLUE, "o", "after (this branch)"),
            ):
                ratio = found[f"expected_{int(beta)}_{n}_{j}"] / truth
                ax.plot(centres, ratio, color=colour, marker=marker, ms=6, lw=2, mec="white",
                        mew=0.8, label=label)
            ax.set_xscale("log")
            ticks = [0.03, 0.1, 0.3] if j == 5 else [0.1, 0.2, 0.3]
            ax.set_xticks(ticks, [str(t) for t in ticks])
            ax.minorticks_off()
            if beta == 3.0:
                ax.set_title(title, color=INK, fontsize=11)
        row[0].set_ylabel(f"P ∝ f⁻{'³' if beta == 3 else '¹'}\nexpected / true", color=INK, fontsize=10)
    for n, j, _ in (*panels, (128, 5, "")):
        for beta in (0, 1, 2, 3):
            truth = true_bins(after[f"square_centres_{n}_{j}"], j, beta)
            old, new = (x[f"expected_{beta}_{n}_{j}"] for x in (before, after))
            report.append(f"square {n} J={j} beta={beta} after/before - 1 (%): "
                          + " ".join(f"{100 * r:+.1f}" for r in new / old - 1))
            report.append(f"square {n} J={j} beta={beta} before/true: "
                          + " ".join(f"{r:.3f}" for r in old / truth))
            report.append(f"square {n} J={j} beta={beta} after/true:  "
                          + " ".join(f"{r:.3f}" for r in new / truth))
    for ax in axes[-1]:
        ax.set_xlabel("frequency of the bin (cycles per pixel)", color=MUTED, fontsize=10)
    axes[0][0].legend(frameon=False, fontsize=9.5, loc="lower right", labelcolor=INK)
    fig.text(0.01, 0.965, "Square maps: the bias of each bin, before and after",
             color=INK, fontsize=13)
    fig.text(0.01, 0.93, "Without noise: each Fourier mode has exactly the power P(f). "
             "True: P averaged over the window of the bin.", color=MUTED, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(HERE / "squares.png", dpi=150, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--before", default=BEFORE)
    parser.add_argument("--after", default=AFTER)
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    with tempfile.TemporaryDirectory() as name:
        with ThreadPoolExecutor(2) as pool:
            before, after = pool.map(
                lambda commit: run(args.repo, commit, Path(name)), (args.before, args.after)
            )
    report = [f"before {args.before}, after {args.after}"]
    rectangles(before, after, plt, report)
    squares(before, after, plt, report)
    (HERE / "numbers.txt").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
