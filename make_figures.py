"""The two figures of chunk 11 (LF63), before against after.

From a checkout of the branch, with its environment (`uv sync --all-extras`):

    uv run --with matplotlib python make_figures.py --before BEFORE --after AFTER [--waves | --cost]

BEFORE and AFTER are two source trees of ESTEL (a worktree or an export of each commit). The numbers
go to numbers.json, and are read from there when neither option asks for new ones.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
NUMBERS = HERE / "numbers.json"
BEFORE, AFTER = "#f47230", "#257de0"
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
ROUNDS = 3
CASES = (
    "2D+1D, 16x16x32, J=(2, 3)",
    "1D+1D, 64x256, J=(4, 6)",
    "2D+2D, 8x8x8x8, J=(1, 1)",
    "2D+2D, 8x8x16x16, J=(1, 2)",
    "2D+2D, 8x8x8x8, J=(2, 2)",
)


def start(tree, *arguments):
    """compute.py in a process of its own, with ESTEL read from ``tree``."""
    environment = {**os.environ, "PYTHONPATH": str(Path(tree).resolve() / "src")}
    command = [sys.executable, "-W", "ignore", str(HERE / "compute.py"), *arguments]
    return subprocess.Popen(command, env=environment, stderr=subprocess.DEVNULL)


def results(jobs):
    """Run the jobs ``{name: (tree, *arguments)}`` side by side, and read what each wrote."""
    running = {}
    for name, (tree, *arguments) in jobs.items():
        path = HERE / f"part-{name}.json"
        running[name] = (start(tree, *arguments, str(path)), path)
    out = {}
    for name, (process, path) in running.items():
        if process.wait():
            raise RuntimeError(f"{name} failed: run compute.py by hand to read why.")
        out[name] = json.loads(path.read_text())
        path.unlink()
    return out


def measure_waves(trees):
    return results({name: (tree, "waves") for name, tree in trees.items()})


def measure_cost(trees):
    """Each case ROUNDS times, the two trees side by side so that both see the same load."""
    out = {}
    for case in CASES:
        out[case] = [
            results({name: (tree, "cost", case) for name, tree in trees.items()})
            for _ in range(ROUNDS)
        ]
    return out


def bare(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=SOFT, length=0)
    ax.set_axisbelow(True)


def draw_waves(waves):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), width_ratios=(1.55, 1))
    angles = np.array(waves["after"]["angles"])
    for name, color in (("before", BEFORE), ("after", AFTER)):
        power = np.array(waves[name]["phase_space"]).sum(axis=(2, 3))  # (angle, draw)
        at = np.append(angles, 360)
        mean = np.append(power.mean(1), power[0].mean())
        spread = np.append(power.std(1, ddof=1), power[0].std(ddof=1))
        left.errorbar(at, mean, spread, color=color, lw=2, marker="o", ms=7, capsize=3, label=name)
    top = np.array(waves["after"]["phase_space"]).sum(axis=(2, 3)).mean()
    share = np.abs(1 - np.linspace(0, 360, 361) / 180)
    left.plot(share * top, color=SOFT, lw=1, ls=(0, (4, 3)), zorder=1)
    left.text(4, 0.08, "dashed: share of these waves\nwhose filter exists before", color=SOFT, fontsize=9)
    left.set_ylim(0, 0.8)
    left.set_xlim(-8, 368)
    left.set_xticks(range(0, 361, 45), [f"{a}°" for a in range(0, 361, 45)])
    left.set_xlabel("angle between k (in space) and q (in velocity)", color=INK)
    left.set_ylabel("S2 summed over the orientations,\nover the variance of the field", color=INK)
    left.set_title("2D+2D: waves cos(k·x + q·v), 12⁴ pixels", loc="left", fontsize=11, color=INK)
    left.grid(axis="y", color=GRID, lw=0.8)
    left.annotate("free streaming,\nq = −k t", (180, 0.075), (180, 0.27), ha="center", fontsize=9,
                  color=INK, arrowprops={"arrowstyle": "-", "color": SOFT, "lw": 0.8})  # fmt: skip
    left.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.02), ncols=2, fontsize=9)
    bare(left)

    # The weaker way over the stronger one, the pair of waves that differ by the sign of q or of ω.
    kinds = ("2D+1D", "1D+1D", "2D+2D")
    for i, kind in enumerate(kinds):
        for shift, (name, color) in zip((-0.19, 0.19), (("before", BEFORE), ("after", AFTER))):
            if kind == "2D+2D":
                pair = np.array(waves[name]["phase_space"])[[0, 4]]
            else:
                pair = np.array(waves[name]["travelling"][kind])
            power = pair.sum(axis=(2, 3))
            ratio = power[1] / power[0]
            right.bar(i + shift, ratio.mean(), 0.34, color=color, yerr=ratio.std(ddof=1),
                      error_kw={"ecolor": INK, "lw": 1, "capsize": 3})  # fmt: skip
            right.text(i + shift, ratio.mean() + ratio.std(ddof=1) + 0.03, f"{ratio.mean():.2f}",
                       ha="center", fontsize=9, color=INK)  # fmt: skip
    right.set_xticks(range(3), ["2D+1D\nmoving left\nover right", "1D+1D\nmoving left\nover right",
                                "2D+2D\nq along −k\nover q along k"])  # fmt: skip
    right.set_ylim(0, 1.25)
    right.set_ylabel("S2 of one wave over that of\nthe opposite one", color=INK)
    right.set_title("Are both waves measured?", loc="left", fontsize=11, color=INK)
    right.grid(axis="y", color=GRID, lw=0.8)
    bare(right)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(HERE / "waves.png", dpi=170)
    plt.close(fig)


def draw_cost(cost):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    y = np.arange(len(CASES))[::-1]
    reals = [cost[c][0]["after"]["reals"] / cost[c][0]["before"]["reals"] for c in CASES]
    axes[0].plot(reals, y, "o", ms=8, color=AFTER)
    for value, at in zip(reals, y, strict=True):
        axes[0].annotate(f"×{value:.1f}" if value != 1 else "same", (value, at), (0, 9),
                         textcoords="offset points", ha="center", fontsize=9, color=INK)  # fmt: skip
    axes[0].set_title("Numbers in the vector", loc="left", fontsize=11, color=INK)
    for ax, key, title in (
        (axes[1], "seconds", "CPU time"),
        (axes[2], "bytes", "Peak memory"),
    ):
        for run, marker, shift in (("forward", "o", 0.14), ("gradient", "s", -0.14)):
            ratios = np.array(
                [[r["after"][run][key] / r["before"][run][key] for r in cost[c]] for c in CASES]
            )
            middle = np.median(ratios, axis=1)
            ax.errorbar(middle, y + shift, xerr=[middle - ratios.min(1), ratios.max(1) - middle],
                        color=AFTER, ls="", marker=marker, ms=7, capsize=2, lw=1.2,
                        mfc=AFTER if run == "forward" else "white",
                        label="statistics" if run == "forward" else "loss and its gradient")  # fmt: skip
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper right")
    for ax in axes:
        ax.axvline(1, color=SOFT, lw=1)
        ax.set_xscale("log")
        ax.set_xlim(0.2, 9)
        ax.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["×0.25", "×0.5", "×1", "×2", "×4", "×8"])
        ax.minorticks_off()
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_xlabel("after / before", color=INK)
        bare(ax)
    axes[0].set_ylim(-0.6, len(CASES) - 0.3)
    axes[0].set_yticks(y, [c.replace(", J", "\nJ").replace("x", "×") for c in CASES], fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "cost.png", dpi=170)
    plt.close(fig)


def print_tables(numbers):
    for name in ("before", "after"):
        power = np.array(numbers["waves"][name]["phase_space"]).sum(axis=(2, 3))
        print(name, "S2 by angle:", np.round(power.mean(1), 3), "+-", np.round(power.std(1, ddof=1), 3))
    for case, rounds in numbers.get("cost", {}).items():
        print(case, "reals", rounds[0]["before"]["reals"], "->", rounds[0]["after"]["reals"])
        for run in ("forward", "gradient"):
            for key, unit in (("seconds", 1), ("bytes", 2**20)):
                b, a = (np.median([r[n][run][key] for r in rounds]) / unit for n in ("before", "after"))
                print(f"   {run} {key}: {b:.3g} -> {a:.3g} (x{a / b:.2f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--before")
    parser.add_argument("--after")
    parser.add_argument("--waves", action="store_true")
    parser.add_argument("--cost", action="store_true")
    args = parser.parse_args()
    numbers = json.loads(NUMBERS.read_text()) if NUMBERS.exists() else {}
    trees = {"before": args.before, "after": args.after}
    if args.waves:
        numbers["waves"] = measure_waves(trees)
    if args.cost:
        numbers["cost"] = measure_cost(trees)
    NUMBERS.write_text(json.dumps(numbers, indent=1))
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    draw_waves(numbers["waves"])
    if "cost" in numbers:
        draw_cost(numbers["cost"])
    print_tables(numbers)
