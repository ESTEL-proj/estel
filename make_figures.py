"""The figures of chunk 12 (LF10, LF26).

From a checkout of the branch, with its environment (`uv sync --all-extras`):

    uv run --with matplotlib python make_figures.py --compute   # the numbers, then the figures
    uv run --with matplotlib python make_figures.py             # the figures from numbers.json
"""

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
NUMBERS = HERE / "numbers.json"
BLUE, ORANGE, RED, INK, SOFT, GRID = "#257de0", "#f47230", "#dc3c3d", "#191919", "#666666", "#e7e7e7"
SLOPES = ("3", "4", "5")
COST = ("2D+1D, 32x32x32, J=(3, 3)", "2D+1D, 64x64x32, J=(4, 3)", "1D+1D, 64x256, J=(4, 6)",
        "1D+1D+1D, 32x32x32, J=(3, 3, 3)")  # fmt: skip


def compute(*arguments):
    path = HERE / "part.json"
    subprocess.run([sys.executable, str(HERE / "compute.py"), *arguments, str(path)], check=True)
    found = json.loads(path.read_text())
    path.unlink()
    return found


def bare(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=SOFT, length=0)
    ax.set_axisbelow(True)


def draw_spectrum(spectra):
    rows = ("3", "5")
    cases = list(spectra["3"]["cases"])
    colours = LinearSegmentedColormap.from_list("ratio", [BLUE, "#efefef", RED])
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.0), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.08, "wspace": 0.08})
    centers = [f"{c:.2f}" if c else "low" for c in spectra["3"]["centers"][0]]
    for line, slope in zip(axes, rows):
        for ax, case in zip(line, cases):
            ratio = np.array(spectra[slope]["cases"][case]["mean"])
            shown = ax.imshow(np.log2(ratio), cmap=colours, vmin=-1, vmax=1, origin="lower")
            for (i, j), value in np.ndenumerate(ratio):
                if abs(value - 1) >= 0.095:
                    dark = abs(np.log2(value)) > 0.75
                    ax.text(j, i, f"{value:.1f}" if value >= 1.95 else f"{value:.2f}", ha="center",
                            va="center", fontsize=7.5, color="white" if dark else INK)  # fmt: skip
            ax.set_xticks(range(7), centers, fontsize=7.5)
            ax.set_yticks(range(7), centers, fontsize=7.5)
            ax.tick_params(colors=SOFT, length=0)
            for side in ax.spines.values():
                side.set_visible(False)
        law = {"3": "P ∝ f⁻³", "5": "P ∝ f⁻⁵, steep"}[slope]
        line[0].set_ylabel(f"{law}\n\nfrequency in space (cycles per pixel)", color=INK)
    for ax, case in zip(axes[0], cases):
        ax.set_title(case, fontsize=10, color=INK, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("frequency in time (cycles per step)", color=INK)
    bar = fig.colorbar(shown, ax=axes, shrink=0.6, pad=0.015, ticks=[-1, 0, 1], extend="both")
    bar.ax.set_yticklabels(["half", "exact", "twice"], color=SOFT)
    bar.set_label("estimated spectrum over the true one", color=INK)
    bar.outline.set_visible(False)
    fig.savefig(HERE / "spectrum.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def phase(values):
    z = np.array(values)  # (scale, film, 2)
    return np.rad2deg(np.arctan2(z[..., 1], z[..., 0]))


def draw_films(films):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.3), width_ratios=(1.25, 1))
    labels = [f"({a[0]}, {a[1]}) → ({a[2]}, {a[3]})" for a in films["scales"]]
    x = np.arange(len(labels))
    for name, colour, shift, label in (
        ("film", BLUE, -0.12, "film: rings that expand"),
        ("backwards", ORANGE, 0.12, "the same film backwards"),
    ):
        angle = phase(films["s3"][name])
        left.errorbar(x + shift, angle.mean(1), angle.std(1, ddof=1), color=colour, ls="",
                      marker="o", ms=8, capsize=3, lw=1.5, label=label)  # fmt: skip
    left.plot(x, 0 * x, ls="", marker="_", ms=26, mew=2, color=SOFT,
              label="iso=(0, 1), both films")  # fmt: skip
    left.set_xticks(x, labels, fontsize=9)
    left.set_xlabel("scales (space, time) of the two filters of S3", color=INK)
    left.set_ylabel("phase of S3 after iso=True (degrees)", color=INK)
    left.set_title("The direction of time is in the imaginary parts", loc="left", fontsize=11)
    left.grid(axis="y", color=GRID, lw=0.8)
    left.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.0, -0.01))
    bare(left)

    kinds = (("none", "not reduced"), ("space", "iso=True\n(space only)"),
             ("both", "iso=(0, 1)\n(space, and time\nreversal)"))  # fmt: skip
    for i, (kind, _) in enumerate(kinds):
        for shift, other, colour, label in (
            (0.13, "turned", "#00b894", "film turned by 90° in space"),
            (-0.13, "backwards", ORANGE, "film played backwards"),
        ):
            found = films["change"][kind][other]
            middle, high = found["0.5"], found["0.95"]
            y = 2 - i + shift
            right.plot([middle, high], [y, y], color=colour, lw=2, solid_capstyle="butt")
            right.plot(middle, y, "o", ms=8, color=colour, label=label if i == 0 else None)
            right.plot(high, y, "|", ms=10, mew=2, color=colour)
    right.set_xscale("log")
    right.set_yticks([2, 1, 0], [k[1] for k in kinds], fontsize=9)
    right.set_ylim(-0.5, 2.75)
    right.set_xlabel("change of a coefficient, over its scatter between films\n"
                     "(dot: half of the coefficients below; bar: 95 % below)", color=INK)  # fmt: skip
    right.set_title("What each average forgets", loc="left", fontsize=11)
    right.grid(axis="x", color=GRID, lw=0.8)
    right.legend(frameon=False, fontsize=8.5, loc="upper left")
    bare(right)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(HERE / "films.png", dpi=170)
    plt.close(fig)


def print_cost(cost):
    for case, c in cost.items():
        print(case)
        for run in ("forward", "gradient"):
            b, a = (np.median(c[k][run]["seconds"]) for k in ("without", "with"))
            m, n = (c[k][run]["bytes"] / 2**20 for k in ("without", "with"))
            spread = [min(c["without"][run]["seconds"]), max(c["without"][run]["seconds"])]
            print(f"  {run}: {b:.3f} -> {a:.3f} s (x{a / b:.3f}; without: {spread[0]:.3f} to "
                  f"{spread[1]:.3f}), {m:.0f} -> {n:.0f} MiB (x{n / m:.3f})")  # fmt: skip
        print("  reals", c["without"]["reals"], "->", c["with"]["reals"], c.get("iso", ""))


if __name__ == "__main__":
    numbers = json.loads(NUMBERS.read_text()) if NUMBERS.exists() else {}
    if "--compute" in sys.argv:
        numbers["spectrum"] = {s: compute("spectrum", s) for s in SLOPES}
        numbers["films"] = compute("films")
        numbers["cost"] = {c: compute("cost", c) for c in COST}
        NUMBERS.write_text(json.dumps(numbers))
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    draw_spectrum(numbers["spectrum"])
    draw_films(numbers["films"])
    if "cost" in numbers:
        print_cost(numbers["cost"])
