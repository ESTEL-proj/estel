"""Chunk 4, no duplicate coefficients (LF20, LF53; M-CANON): what `to_vector` holds, what a loss and
its gradient cost, and the check that no coefficient changes, before and after.

    uv run --locked --with matplotlib python canonical_set.py BEFORE AFTER [OUTPUT_DIRECTORY]

from a checkout of ESTEL, for its environment. BEFORE and AFTER are two checkouts of ESTEL, or two
copies of its `src`: `main` at 2b30c59 and the branch main-04-canonical-set. For example:

    git archive --format=tar --output=before.tar 2b30c59 src

extracted in an empty directory. Each measure runs in a process of its own that imports ESTEL from
one of them. About three minutes on a laptop, CPU.

Data: two-channel lognormal fields, x = exp(0.5 g), g Gaussian of unit variance whose modes have an
amplitude k^-1.5 (k^-1 on 1D data), the second channel sharing 60 % of the variance of the first.
HEALPix data: the exponential of low-pass filtered noise (the noise averaged over the 4^2 children
of each parent pixel, plus the noise). Statistics with the defaults of ESTEL (standardised data,
norm="self"), but J and L as written on the figures.

Figure 1, cost: seed 0. Left, the length of `to_vector`. Right, one evaluation of the loss
sum((vector - target vector)^2) with norm="ref" and of its gradient, on PyTorch, float32, one
thread: the CPU time, medians of the processes, the bars their smallest and largest ratios, the two
versions run in turn; the peak of the memory that PyTorch allocates, read from its profiler (it
does not depend on the machine's load).

Figure 2, check: seeds 0, 1, 2; norm="none" and norm="self"; float64 and float32. For every family,
the largest |after - before| over the full grids, divided by the largest coefficient of the family:
for the entries that the canonical set keeps, and for those it leaves out, which `full_grid`
rebuilds.
"""

import csv
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np

ROUNDS = 5
SEEDS = (0, 1, 2)
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4", "PS")
# name: geometry, spatial shape (HEALPix: depth), channels, J, L, periodic, missing pixels
COST = {
    "2D, 64², J = 4": ("2d", (64, 64), 1, 4, 4, True, False),
    "2D, 256², J = 6": ("2d", (256, 256), 1, 6, 4, True, False),
    "2D, 256², J = 6, two channels": ("2d", (256, 256), 2, 6, 4, True, False),
    "1D, 4096, J = 10": ("1d", (4096,), 1, 10, 1, True, False),
    "1D, 4096, J = 10, L = 2": ("1d", (4096,), 1, 10, 2, True, False),
    "HEALPix, nside 32, J = 4": ("healpix", 5, 1, 4, 4, True, False),
    "2D+1D, 32² × 32, J = (3, 3)": ("2d1d", (32, 32, 32), 1, [3, 3], [4, 2], True, False),
}
CHECK = {
    "2D periodic\n64², J = 4": ("2d", (64, 64), 2, 4, 4, True, False),
    "2D open, missing pixels\n64², J = 3": ("2d", (64, 64), 2, 3, 4, False, True),
    "1D, L = 2\n512, J = 6": ("1d", (512,), 2, 6, 2, True, False),
    "HEALPix\nnside 16, J = 3": ("healpix", 4, 2, 3, 4, True, False),
    "2D+1D\n16² × 16, J = (2, 2)": ("2d1d", (16, 16, 16), 2, [2, 2], [4, 2], True, False),
}
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"


# ---------------------------------------------------------------------- one version, one process


def field(case: tuple, seed: int) -> np.ndarray:
    geometry, shape, channels, *_ = case
    rng = np.random.default_rng([2026, seed])
    if geometry == "healpix":
        n = 12 * 4**shape
        noise = rng.standard_normal((2, n))
        g = noise + 4 * np.repeat(noise.reshape(2, -1, 16).mean(axis=2), 16, axis=1)
    else:
        noise = rng.standard_normal((2, *shape))
        axes = tuple(range(1, 1 + len(shape)))
        k = np.sqrt(sum(f**2 for f in np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij")))
        k.flat[0] = 1.0
        amplitude = k ** (-1.0 if geometry == "1d" else -1.5)
        amplitude.flat[0] = 0.0
        g = np.fft.ifftn(np.fft.fftn(noise, axes=axes) * amplitude, axes=axes).real
    g /= g.std(axis=tuple(range(1, g.ndim)), keepdims=True)
    g[1] = np.sqrt(0.6) * g[0] + np.sqrt(0.4) * g[1]
    return np.exp(0.5 * g[None, :channels])


def make(case: tuple, x):
    import estel

    geometry, shape, _, J, L, periodic, missing = case
    mask = None
    if missing:
        mask = np.zeros(shape, dtype=bool)
        mask[10:18, 30:42] = True
    if geometry == "healpix":
        return estel.DataHealpix(x, depth=shape)
    if geometry == "2d1d":
        return estel.DataTensorProd(x, [estel.Data2D, estel.Data1D], pbc=[periodic, periodic])
    return {"1d": estel.Data1D, "2d": estel.Data2D}[geometry](x, mask=mask, pbc=periodic)


def operator(case: tuple, data):
    import estel

    cls = estel.STOperatorTensorProd if case[0] == "2d1d" else estel.STOperator
    return cls(data, case[3], case[4])


def worker_cost(memory: bool) -> dict:
    import torch

    torch.set_num_threads(1)
    out = {}
    for name, case in COST.items():
        base = torch.as_tensor(field(case, 0), dtype=torch.float32)
        op = operator(case, make(case, base))
        target = op.apply(make(case, base), norm="self").to_vector().detach()
        start = torch.as_tensor(field(case, 1), dtype=torch.float32)

        def evaluate():
            x = start.clone().requires_grad_(True)
            vector = op.apply(make(case, x), norm="ref").to_vector()
            ((vector - target) ** 2).sum().backward()
            return x.grad

        gradient = evaluate()  # warm
        assert bool(torch.isfinite(gradient).all())
        found = {"reals": int(target.numel())}
        if memory:
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
                evaluate()
            steps = sorted(
                (e.start_ns(), e.nbytes())
                for e in prof.profiler.kineto_results.events()
                if e.name() == "[memory]"
            )
            found["bytes"] = int(np.max(np.cumsum([b for _, b in steps])))
        else:
            times = []
            while len(times) < 3 or (sum(times) < 0.8 and len(times) < 200):
                t = time.process_time()
                evaluate()
                times.append(time.process_time() - t)
            found["time"] = float(np.median(times))
        out[name] = found
    return out


def worker_grids(path: str) -> dict:
    import estel

    arrays = {}
    for dtype in ("float64", "float32"):
        estel.set_default_dtype(dtype)
        for i, case in enumerate(CHECK.values()):
            for seed in SEEDS:
                data = make(case, field(case, seed))
                op = operator(case, data)
                for norm in ("none", "self"):
                    stats = op.apply(data, norm=norm)
                    for family in FAMILIES:
                        if family == "PS" and case[0] not in ("1d", "2d"):
                            continue
                        grid = np.asarray(stats.full_grid(family))
                        arrays[f"{dtype}/{i}/{seed}/{norm}/{family}"] = grid
                        kept = np.zeros(grid.shape[1:], dtype=bool)
                        kept[tuple(stats._layout.entries(family).positions.T)] = True
                        arrays[f"kept/{dtype}/{i}/{seed}/{norm}/{family}"] = kept
    np.savez(path, **arrays)
    return {}


def run(source: pathlib.Path, *arguments: str) -> dict:
    src = source / "src" if (source / "src").is_dir() else source
    result = subprocess.run(
        [sys.executable, __file__, "--worker", str(src), *arguments],
        env={**os.environ, "PYTHONPATH": str(src), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True, text=True,
    )  # fmt: skip
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout.splitlines()[-1])


def worker(src: str, mode: str, *arguments: str) -> None:
    import estel

    assert pathlib.Path(estel.__file__).is_relative_to(pathlib.Path(src).resolve()), estel.__file__
    warnings.simplefilter("ignore")
    found = worker_grids(*arguments) if mode == "grids" else worker_cost(mode == "memory")
    print(json.dumps(found))


# ---------------------------------------------------------------------- the figures


def style(ax) -> None:
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", length=0)


def figure_cost(before: pathlib.Path, after: pathlib.Path, out: pathlib.Path) -> None:
    import matplotlib.pyplot as plt

    memory = {s: run(p, "memory") for s, p in (("before", before), ("after", after))}
    times = {"before": [], "after": []}
    for i in range(ROUNDS):  # in turn, and the first one changes from round to round
        for s in ("before", "after") if i % 2 == 0 else ("after", "before"):
            times[s].append(run(before if s == "before" else after, "time"))
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 5), sharey=True, gridspec_kw={"width_ratios": [1.45, 1]}
    )
    rows = []
    names = list(COST)
    y = np.arange(len(names))[::-1]
    for name, position in zip(names, y, strict=True):
        n0, n1 = (memory[s][name]["reals"] for s in ("before", "after"))
        t0, t1 = (np.array([r[name]["time"] for r in times[s]]) for s in ("before", "after"))
        m0, m1 = (memory[s][name]["bytes"] / 2**20 for s in ("before", "after"))
        ratio = np.median(t1) / np.median(t0)
        pairs = t1 / t0
        rows.append((name, n0, n1, np.median(t0), np.median(t1), ratio, pairs.min(), pairs.max(), m0, m1))
        left.plot([n0, n1], [position] * 2, color=GRID, lw=3, zorder=1)
        left.scatter(n0, position, s=55, color=ORANGE, zorder=3, label="before (main)")
        left.scatter(n1, position, s=55, color=BLUE, zorder=3, label="after")
        left.annotate(
            f"{n0:,} → {n1:,}  ({100 * (n1 / n0 - 1):+.0f} %)", (max(n0, n1), position),
            xytext=(9, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK,
        )  # fmt: skip
        low, high = max(ratio - pairs.min(), 0), max(pairs.max() - ratio, 0)
        right.errorbar(
            ratio, position + 0.14, xerr=[[low], [high]], color="#6a4ce2", marker="o", ms=6.5, lw=1.3,
            label="CPU time (bars: smallest and largest of 5 pairs of runs)", ls="none",
        )  # fmt: skip
        right.plot(
            m1 / m0, position - 0.14, color="#00b894", marker="s", ms=6.5, ls="none",
            label="peak memory allocated",
        )  # fmt: skip
        right.annotate(
            f"after: {1e3 * np.median(t1):,.0f} ms, {m1:,.0f} MiB", (1.0, position),
            xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points",
            va="center", fontsize=8.5, color=MUTED, annotation_clip=False,
        )  # fmt: skip
    left.set_xscale("log")
    left.set_xlim(right=4e6)
    left.set_yticks(y, names)
    left.set_ylim(-0.6, len(names) - 0.4)
    left.set_xlabel("real numbers in to_vector, one map (log scale)")
    left.set_title("Length of the vector", loc="left", fontsize=10)
    right.axvline(1.0, color=MUTED, lw=0.9)
    right.set_xlim(0, 1.6)
    right.set_xlabel("after / before")
    right.set_title("Cost of one loss and its gradient", loc="left", fontsize=10)
    for ax in (left, right):
        style(ax)
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles, strict=True))
        ax.legend(
            unique.values(), unique.keys(), loc="upper left", bbox_to_anchor=(-0.02, -0.13),
            ncol=2 if ax is left else 1, frameon=False, fontsize=8.5,
        )  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "canonical_cost.png", dpi=150, facecolor="white", bbox_inches="tight")
    header = "case,reals_before,reals_after,ms_before,ms_after,time_ratio,ratio_min,ratio_max,MiB_before,MiB_after"
    with open(out / "canonical_cost.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header.split(","))
        for name, n0, n1, a, b, r, lo, hi, m0, m1 in rows:
            writer.writerow([name, n0, n1, f"{1e3 * a:.4g}", f"{1e3 * b:.4g}", f"{r:.4g}",
                             f"{lo:.4g}", f"{hi:.4g}", f"{m0:.4g}", f"{m1:.4g}"])  # fmt: skip


def figure_check(before: pathlib.Path, after: pathlib.Path, out: pathlib.Path) -> None:
    import matplotlib.pyplot as plt

    with tempfile.TemporaryDirectory() as directory:
        paths = [pathlib.Path(directory) / f"{s}.npz" for s in ("before", "after")]
        for source, path in zip((before, after), paths, strict=True):
            run(source, "grids", str(path))
        old, new = ({k: f[k] for k in f.files} for f in map(np.load, paths))
    fig, axes = plt.subplots(2, len(CHECK), figsize=(12, 5.6), sharex="row", sharey=True)
    rows = []
    y = {family: len(FAMILIES) - 1 - i for i, family in enumerate(FAMILIES)}
    for r, dtype in enumerate(("float64", "float32")):
        eps = np.finfo(dtype).eps
        zero = eps * 1e-4  # where an exact 0 is drawn
        for i, (name, case) in enumerate(CHECK.items()):
            ax = axes[r, i]
            ax.set_xscale("log")
            ax.axvline(eps, color=MUTED, lw=0.9, ls=(0, (4, 2)))
            for family in FAMILIES:
                if family == "PS" and case[0] not in ("1d", "2d"):
                    ax.annotate("not computed", (zero, y[family]), fontsize=7.5, color=MUTED, va="center")
                    continue
                worst = {"kept": 0.0, "left out": None}
                count = {"kept": 0, "left out": 0}
                for seed in SEEDS:
                    for norm in ("none", "self"):
                        key = f"{dtype}/{i}/{seed}/{norm}/{family}"
                        a, b, kept = old[key], new[key], new[f"kept/{key}"]
                        assert np.array_equal(np.isnan(a), np.isnan(b)), key
                        exists = ~np.isnan(a)
                        scale = np.abs(a[exists]).max()
                        kept = np.broadcast_to(kept, a.shape)
                        for kind, where in (("kept", exists & kept), ("left out", exists & ~kept)):
                            count[kind] = int(where.sum())
                            if where.any():
                                gap = float(np.abs(a[where] - b[where]).max() / scale)
                                worst[kind] = max(worst[kind] or 0.0, gap)
                for kind, colour, marker, shift in (("kept", BLUE, "o", 0.16), ("left out", ORANGE, "s", -0.16)):
                    value = worst[kind]
                    rows.append((name.replace("\n", ", "), dtype, family, kind, count[kind],
                                 "" if value is None else f"{value:.3g}"))  # fmt: skip
                    if value is not None:
                        ax.plot(max(value, zero), y[family] + shift, marker=marker, ms=6, ls="none",
                                color=colour, markeredgecolor="white", markeredgewidth=0.8,
                                label=f"entries {kind}", clip_on=False)  # fmt: skip
            style(ax)
            ax.set_yticks(list(y.values()), list(y))
            ax.set_ylim(-0.6, len(FAMILIES) - 0.4)
            ax.set_xlim(zero / 2, eps * 20)
            ticks = [zero, eps * 1e-2, eps]
            ax.set_xticks(ticks, ["0", "ε/100", "ε"])
            ax.minorticks_off()
            if r == 0:
                ax.set_title(name, fontsize=9, loc="left")
            if i == 0:
                ax.set_ylabel(f"{dtype}, ε = {eps:.1e}", fontsize=9)
    fig.supxlabel("largest |after − before| over the full grid / largest coefficient of the family", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    fig.legend(
        unique.values(), ["entries kept in the canonical set", "entries left out, rebuilt by full_grid"],
        loc="upper right", ncol=2, frameon=False, fontsize=9,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "canonical_check.png", dpi=150, facecolor="white")
    with open(out / "canonical_check.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", "dtype", "family", "entries", "number", "largest_relative_difference"])
        writer.writerows(rows)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.size": 9, "font.family": "sans-serif", "text.color": INK})
    only = [a for a in sys.argv[1:] if a.startswith("--only=")]
    before, after, *rest = (pathlib.Path(a).resolve() for a in sys.argv[1:] if a not in only)
    out = rest[0] if rest else pathlib.Path(".")
    out.mkdir(parents=True, exist_ok=True)
    if only != ["--only=check"]:
        figure_cost(before, after, out)
    if only != ["--only=cost"]:
        figure_check(before, after, out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
    else:
        main()
