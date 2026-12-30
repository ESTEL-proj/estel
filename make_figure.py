"""The figure of chunk 14: what a mask per map costs (LF54).

    python make_figure.py            measure (about ten minutes), then draw
    python make_figure.py --draw     draw from numbers.json

Run it with an environment that has ESTEL of the branch and matplotlib. Each measurement is a process of
its own (worker.py); three rounds, the cases in another order at each; points are medians of the rounds,
bars their smallest and largest. CPU times are processor times on one thread, since the laptop was
shared with other work."""

import json
import os
import random
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
NUMBERS = HERE / "numbers.json"
ROUNDS, AT_ONCE, THREADS = 3, 2, 1
# Seconds measured on a V100 (32 GB, float32) by part_perf.py on 30 December 2026, on the tree
# 48435604c: the same maps, masks and J. Forward pass, then with the gradient.
GPU = {
    "shared": {16: (0.030, 0.11), 100: (0.030, 0.11)},
    "each": {16: (0.110, 0.296), 100: (0.958, 2.33)},
}


def cases():
    found = []
    for what in ("forward", "gradient"):
        for maps in (4, 16, 36, 100):
            found += [(maps, d, 64, what) for d in (1, maps, 0)]
        found += [(100, d, 64, what) for d in (2, 10, 50)]
        found += [(16, d, side, what) for side in (128, 256) for d in (1, 16)]
    return found


def measure():
    planned = []
    for round_ in range(ROUNDS):
        order = cases()
        random.Random(round_).shuffle(order)
        planned += order
    env = {**os.environ, "OMP_NUM_THREADS": str(THREADS)}

    def one(case):
        command = [sys.executable, str(HERE / "worker.py"), "cost", *map(str, case), str(THREADS)]
        out = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
        if out.returncode:
            raise SystemExit(f"{case}: {out.stderr[-800:]}")
        return json.loads(out.stdout.strip().splitlines()[-1])

    with ThreadPoolExecutor(AT_ONCE) as pool:
        rows = list(pool.map(one, planned))
    alone = subprocess.run(
        [sys.executable, str(HERE / "worker.py"), "alone"], capture_output=True, text=True, check=True
    )
    NUMBERS.write_text(json.dumps(
        {"cost": rows, "alone": json.loads(alone.stdout.strip().splitlines()[-1])}, indent=1
    ))


def draw():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads(NUMBERS.read_text())["cost"]
    ink, soft, grid = "#191919", "#666666", "#e7e7e7"
    colour = {"shared": "#257de0", "each": "#f47230", "apart": "#00b894"}
    name = {
        "shared": "one mask, shared",
        "each": "one mask per map",
        "apart": "one operator per map",
    }
    plt.rcParams.update({
        "font.size": 9.5, "text.color": ink, "axes.labelcolor": soft, "xtick.color": soft,
        "ytick.color": soft, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
        "axes.spines.right": False, "font.family": "sans-serif",
    })

    def found(key, **where):
        values = [r[key] for r in rows if all(r[k] == v for k, v in where.items())]
        return statistics.median(values), min(values), max(values)

    def line(ax, xs, points, kind, **style):
        mid = [p[0] for p in points]
        error = [[p[0] - p[1] for p in points], [p[2] - p[0] for p in points]]
        ax.errorbar(xs, mid, yerr=error, color=colour[kind], lw=2, ms=6.5, marker="o",
                    elinewidth=1.2, capsize=0, mec="white", mew=1, **style)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6), dpi=160)
    sizes = (4, 16, 36, 100)
    lines = []
    for ax, what, column, title in (
        (axes[0, 0], "forward", 0, "Statistics and their vector"),
        (axes[0, 1], "gradient", 1, "Loss and its gradient"),
    ):
        for kind, d in (("shared", 1), ("each", None), ("apart", 0)):
            line(ax, sizes, [found("seconds", maps=n, distinct=n if d is None else d, side=64, what=what)
                             for n in sizes], kind)
        for kind in ("shared", "each"):
            ax.plot(list(GPU[kind]), [v[column] for v in GPU[kind].values()], color=colour[kind],
                    ls=(0, (4, 2)), lw=1.6, marker="s", ms=7, mfc="white", mew=1.8)
        ax.set(xscale="log", yscale="log", xticks=sizes, xlabel="maps in the batch, 64 × 64 pixels",
               ylabel="time of one call (s)")
        ax.set_xticklabels([str(n) for n in sizes])
        ax.minorticks_off()
        seconds = (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2)
        ax.set_yticks(seconds, [str(s) for s in seconds])
        ax.set_ylim(0.013, 2.9)
        ax.set_title(title, loc="left", color=ink, fontsize=11)
    distinct = (1, 2, 10, 50, 100)
    for ax, key, title, label in (
        (axes[1, 0], "operations", "100 maps: operations launched", "operations of one call (thousands)"),
        (axes[1, 1], "peak_mib", "100 maps: memory", "peak of the arrays of one call (MiB)"),
    ):
        for what, style in (("forward", "-"), ("gradient", "--")):
            points = [found(key, maps=100, distinct=d, side=64, what=what) for d in distinct]
            if key == "operations":
                points = [tuple(v / 1000 for v in p) for p in points]
            line(ax, range(5), points, "each", ls=style)
            ax.annotate("statistics" if what == "forward" else "with the gradient", (4, points[-1][0]),
                        xytext=(0, 9), textcoords="offset points", ha="right", color=soft)
        ax.set(xticks=range(5), xlabel="distinct masks among the 100 maps", ylabel=label)
        ax.set_xticklabels(["1\n(shared)", "2", "10", "50", "100"])
        ax.set_ylim(0, None)
        ax.set_title(title, loc="left", color=ink, fontsize=11)
    axes[1, 0].set_ylim(0, axes[1, 0].get_ylim()[1] * 1.12)
    axes[1, 1].set_ylim(0, axes[1, 1].get_ylim()[1] * 1.1)
    for ax in axes.flat:
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=colour[k], lw=2, marker="o", ms=6.5, label=name[k] + ", laptop CPU, one thread")
               for k in ("shared", "each", "apart")]
    handles += [Line2D([], [], color=colour[k], ls=(0, (4, 2)), lw=1.6, marker="s", ms=7, mfc="white", mew=1.8,
                       label=name[k] + ", V100 GPU") for k in ("shared", "each")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, labelcolor=soft,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.925), h_pad=2.2, w_pad=2.5)
    fig.savefig(HERE / "cost.png", facecolor="white")

    text = ["maps distinct side what | seconds: median, least, most | peak MiB | filters MiB | build s | "
            "operations | sets of coefficients"]
    for case in sorted(set(cases()), key=lambda c: (c[3], c[2], c[0], c[1])):
        where = dict(zip(("maps", "distinct", "side", "what"), case, strict=True))
        s = found("seconds", **where)
        text.append(
            f"{case[0]:4d} {case[1]:4d} {case[2]:4d} {case[3]:8s} | {s[0]:.4f} {s[1]:.4f} {s[2]:.4f} | "
            f"{found('peak_mib', **where)[0]:.1f} | {found('filters_mib', **where)[0]:.2f} | "
            f"{found('build', **where)[0]:.2f} | {found('operations', **where)[0]:.0f} | "
            f"{found('sets', **where)[0]:.0f}")
    (HERE / "numbers.txt").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    if "--draw" not in sys.argv:
        measure()
    draw()
