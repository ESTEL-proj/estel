"""Figure of chunk 13: a synthesis from maps against the synthesis from the statistics of these maps.

One command, from anywhere (about 3 minutes, at most 3 processes):

    <python of a checkout of ESTEL, with matplotlib> chunk13_entries.py REPO BEFORE AFTER

REPO is a clone of ESTEL, BEFORE and AFTER two commits: chunk 9, and chunk 13 on top of it. Both entries
are called with their defaults (PyTorch, float32, 100 iterations, `mean_field=True`), `n_batch=2`, the same
seed, three seeds. The statistics are computed as a user computes them for a synthesis:

- before: `STOperator(data).apply(data, norm="self", ref_batch_mean=True)`, each map standardised alone,
  the only way there was;
- after: the same with `standardize="batch"`, as the documentation and the warning say. "after, old call"
  is the call of before, which now warns.

Targets, 64 x 64, Gaussian fields of index 2 but the last: one map; three maps of amplitudes 0.5, 1.5 and
4; three maps of amplitude 1 and means 0, 0.5 and 1; three lognormal maps of amplitudes 0.5, 1.5 and 4.
"""

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SEEDS = range(3)
CASES = {
    "one": "one map",
    "amplitudes": "three maps, amplitudes 0.5, 1.5, 4",
    "means": "three maps, means 0, 0.5, 1",
    "lognormal": "three lognormal maps, same amplitudes",
}


def targets(case, seed):
    import numpy as np

    rng, n = np.random.default_rng(3000 + seed), 64
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None, :])
    amplitude = np.where(f > 0, 1 / np.where(f > 0, f, 1.0), 0.0)
    x = np.fft.ifft2(np.fft.fft2(rng.standard_normal((3, n, n))) * amplitude).real
    x = (x - x.mean(axis=(1, 2), keepdims=True)) / x.std(axis=(1, 2), keepdims=True)
    if case == "one":
        x = x[:1]
    elif case == "means":
        x = x + np.array([0.0, 0.5, 1.0])[:, None, None]
    else:
        x = np.exp(x) if case == "lognormal" else x
        x = x * np.array([0.5, 1.5, 4.0])[:, None, None]
    return x[:, None].astype("float32")


def measure(version, case, root):
    os.environ["OMP_NUM_THREADS"] = "1"
    import numpy as np
    import torch

    import estel

    torch.set_num_threads(1)
    assert Path(estel.__file__).is_relative_to(root), estel.__file__
    out = {}
    for seed in SEEDS:
        x = targets(case, seed)
        data = estel.Data2D(x, pbc=True)
        calls = {"stats": {}} if version == "before" else {"stats": {"standardize": "batch"}, "old": {}}
        runs = {"maps": lambda s=seed: estel.synthesize_from_maps(data, n_batch=2, seed=s)}
        for name, options in calls.items():
            stats = estel.STOperator(data, **options).apply(data, norm="self", ref_batch_mean=True)
            runs[name] = lambda s=seed, stats=stats: estel.synthesize_from_stats(stats, n_batch=2, seed=s)
        for name, run in runs.items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                r = run()
            out[f"{name}-losses{seed}"] = r.losses
            out[f"{name}-field{seed}"] = np.asarray(r.field.numpy()).reshape(2, 64, 64)
            out[f"{name}-warned{seed}"] = sum("mean_field=True" in str(w.message) for w in caught)
            print(version, case, seed, name, f"{r.losses[-1]:.4g}", flush=True)
    np.savez(DATA / f"{version}-{case}.npz", **out)


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.size": 10, "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666",
        "ytick.color": "#666666", "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e7e7", "axes.axisbelow": True})
    style = {"maps": ("#257de0", "-", 3.2, "from the maps"), "stats": ("#f47230", (0, (4, 2)), 1.5, "from their statistics")}
    fig, axes = plt.subplots(2, len(CASES), figsize=(14, 6.8), sharex=True, sharey="col")
    rows = ["Median over three seeds (smallest to largest). Variance: the mean over the two fields of their variance "
            "about their own mean, over the mean of those of the targets. Distance: between the fields of the two "
            "entries, same seed, in standard deviations of the field.", "",
            "| Targets | Version | Entry | Loss after 100 | Variance, synthesis / targets | Distance to the synthesis from the maps | Warns |",
            "| --- | --- | --- | --- | --- | --- | --- |"]

    def cell(v):
        a = np.array(v, dtype=float)
        return f"{np.median(a):.3g} ({a.min():.3g} to {a.max():.3g})"

    for column, (case, title) in enumerate(CASES.items()):
        for row, version in enumerate(("before", "after")):
            z, ax = np.load(DATA / f"{version}-{case}.npz"), axes[row, column]
            for name, (colour, dash, width, label) in style.items():
                for s in SEEDS:
                    y = z[f"{name}-losses{s}"]
                    ax.plot(np.arange(1, len(y) + 1), y, color=colour, ls=dash, lw=width,
                            alpha=0.55 if name == "maps" else 1, label=label if s == 0 else None)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
            if row == 0:
                ax.set_title(title, fontsize=10, loc="left")
            else:
                ax.set_xlabel("iteration of L-BFGS")
            if column == 0:
                ax.set_ylabel(f"{version}: loss (dimensionless)")
            for name in ("maps", "stats", "old"):
                if f"{name}-losses0" not in z.files:
                    continue
                variance, distance = [], []
                for s in SEEDS:
                    t = targets(case, s).astype("float64").var(axis=(-2, -1)).mean()
                    a, b = z[f"{name}-field{s}"].astype("float64"), z[f"maps-field{s}"].astype("float64")
                    variance.append(a.var(axis=(-2, -1)).mean() / t)
                    distance.append(np.sqrt(((a - b) ** 2).mean() / b.var(axis=(-2, -1)).mean()))
                entry = {"maps": "maps", "stats": "statistics", "old": "statistics, call of before"}[name]
                rows.append(f"| {title} | {version} | {entry} | {cell([z[f'{name}-losses{s}'][-1] for s in SEEDS])} | "
                            f"{cell(variance)} | {'–' if name == 'maps' else cell(distance)} | "
                            f"{'yes' if z[f'{name}-warned0'] else 'no'} |")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False, loc="lower center")
    fig.suptitle("The same targets, given as maps and as their statistics: loss of the two syntheses, three seeds",
                 x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(HERE / "chunk13_entries.png", dpi=140, facecolor="white")
    (HERE / "chunk13_entries.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


def plot_fields():
    """The first of the two fields, seed 0, of the two cases where the entries differed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 10, "text.color": "#191919", "axes.labelcolor": "#666666"})
    fig, axes = plt.subplots(2, 6, figsize=(14, 5.8))
    for row, case in enumerate(("amplitudes", "lognormal")):
        t = targets(case, 0)[:, 0]
        before, after = (np.load(DATA / f"{v}-{case}.npz") for v in ("before", "after"))
        shown = [(f"target {i + 1}", t[i]) for i in range(3)]
        shown += [("from the maps", after["maps-field0"][0]), ("from statistics, before", before["stats-field0"][0]),
                  ("from statistics, after", after["stats-field0"][0])]
        limit = float(np.percentile(np.abs(t - np.median(t)), 98))
        for ax, (label, x) in zip(axes[row], shown, strict=True):
            ax.imshow(x, cmap="cividis", vmin=np.median(t) - limit * (case == "amplitudes"), vmax=np.median(t) + limit,
                      interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{label}, std {x.std():.2f}", fontsize=9.5, loc="left")
            for side in ax.spines.values():
                side.set_visible(False)
        axes[row, 0].set_ylabel({"amplitudes": "Gaussian", "lognormal": "lognormal"}[case], fontsize=11)
    fig.suptitle("Three targets of amplitudes 0.5, 1.5 and 4, and one synthesised field of each entry (one colour "
                 "scale per row; std: standard deviation)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "chunk13_fields.png", dpi=130, facecolor="white")


def main(repo, *commits):
    DATA.mkdir(exist_ok=True)
    jobs = []
    for version, commit in zip(("before", "after"), commits, strict=True):
        root = DATA / f"estel-{version}"
        root.mkdir(exist_ok=True)
        archive = DATA / f"{version}.tar"
        subprocess.run(["git", "-C", repo, "archive", f"--output={archive}", commit, "src"], check=True)
        subprocess.run(["tar", "-xf", str(archive), "-C", str(root)], check=True)
        env = {**os.environ, "PYTHONPATH": str(root / "src"), "OMP_NUM_THREADS": "1"}
        jobs += [([sys.executable, __file__, "measure", version, case, str(root)], env) for case in CASES]
    live = []
    while jobs or live:
        while jobs and len(live) < 3:
            command, env = jobs.pop(0)
            live.append(subprocess.Popen(command, env=env))
        if live.pop(0).wait():
            raise SystemExit("a part failed")
    plot()
    plot_fields()


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    elif sys.argv[1] == "plot":
        plot()
        plot_fields()
    else:
        main(*sys.argv[1:4])
