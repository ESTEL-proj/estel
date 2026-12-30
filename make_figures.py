"""The figures of chunk 6 (LF52): masks through linear downsamplings, before and after.

One command, from a clone of ESTEL that has fetched both commits:

    uv run --with matplotlib python make_figures.py

It extracts the sources of each commit with `git archive`, runs the public API of each in a
process of its own on the same fields and masks, and writes, beside this script, valid_pixels.png,
errors.png and numbers.json (what is drawn, and what the pull request quotes). About a minute.

Fields: the process of tests/consistency, periodic by construction: the exponential of half a
Gaussian field of spectrum 1 / (k0^2 + k^2), k0 = 1/64 cycle per pixel. 2D, 128 x 128 pixels, J = 5,
L = 4; 1D, 256 pixels, J = 5, L = 1. HEALPix (valid pixels only): nside 16, J = 3, L = 4.
Masks: 8 random masks of each kind, each with 8 fields of its own, so 64 draws (seeds in `draw`).
Error of a coefficient: masked minus complete, for the same field, over the root of the S2 of the
two maps it multiplies (the normalisation of ESTEL, M-NORM), S2 being the mean over the complete
fields. A point is the root mean square over the draws, the orientations and the scales of the
arms, on the coefficients that both rules compute under a mask.
The new rule has the threshold 0.33 in 2D and on HEALPix, and 0.5 in 1D (the maintainer's decision
of 30 December 2026). Variant, 1D only: the option not taken, 0.33 in 1D too (the class attribute
Data1D._nan_threshold of the new version); its points rest on those of these coefficients that it
computes too.
"""

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

BEFORE = "8893c7a297bb06f5dc017f3c99edf5c8d7173cce"  # main-05-relative-epsilon: main with chunk 5, which this change follows
AFTER = "f35d5ee9fc884ea1b280fe3471fbe6014ff15305"  # main-06-masks-linear
HERE = Path(__file__).resolve().parent
MASKS, FIELDS = 8, 8
FAMILIES = ("S1", "S2", "S3", "S4")
SETTINGS = {"2d": (128, 5, 4), "1d": (256, 5, 1), "healpix": (16, 3, 4)}
KINDS = {
    "2d": {
        "hole": "one hole, 40 pixels wide",
        "lines": "5 lines, 2 pixels wide",
        "2%": "2 % at random",
        "20%": "20 % at random",
    },
    "1d": {"gaps": "5 gaps of 3 to 15 pixels", "5%": "5 % at random", "20%": "20 % at random"},
    "healpix": {"20%": "20 % at random"},
}


def draw(geometry, index):
    """A seeded field: zero mean and unit variance over the draws."""
    n, _, _ = SETTINGS[geometry]
    ndim = 1 if geometry == "1d" else 2
    rng = np.random.default_rng((52, ndim, index))
    k = np.meshgrid(*[np.fft.fftfreq(n)] * ndim, indexing="ij")
    spectrum = 1.0 / ((1 / 64) ** 2 + sum(f**2 for f in k))
    g = np.fft.ifftn(np.fft.fftn(rng.standard_normal((n,) * ndim)) * np.sqrt(spectrum / spectrum.mean())).real
    return (np.exp(g / 2) - np.exp(1 / 8)) / np.sqrt((np.exp(1 / 4) - 1) * np.exp(1 / 4))


def mask_of(geometry, kind, index):
    """A seeded mask, True on the missing pixels."""
    n, _, _ = SETTINGS[geometry]
    rng = np.random.default_rng((520, len(geometry), list(KINDS[geometry]).index(kind), index))
    shape = {"1d": (n,), "2d": (n, n), "healpix": (12 * n * n,)}[geometry]
    if kind.endswith("%"):
        return rng.random(shape) < float(kind[:-1]) / 100
    if kind == "gaps":
        missing = np.zeros(n, dtype=bool)
        for length in rng.integers(3, 16, 5):
            missing[(rng.integers(n) + np.arange(length)) % n] = True
        return missing
    y, x = np.mgrid[:n, :n]
    if kind == "hole":
        cy, cx = rng.uniform(0, n, 2)
        dy, dx = ((d + n / 2) % n - n / 2 for d in (y - cy, x - cx))
        return dy**2 + dx**2 < 20**2
    missing = np.zeros((n, n), dtype=bool)
    for _ in range(5):
        angle, (cy, cx) = rng.uniform(0, np.pi), rng.uniform(0, n, 2)
        missing |= np.abs((y - cy) * np.cos(angle) - (x - cx) * np.sin(angle)) < 1
    return missing


def worker(output, variant):
    import torch

    import estel

    torch.set_num_threads(2)
    print(estel.__file__)
    estel.set_default_dtype("float64")
    warnings.simplefilter("ignore")
    if variant:
        assert abs(estel.Data1D._nan_threshold - 0.5) < 1e-6
        estel.Data1D._nan_threshold = 0.33
    out = {}

    def operator_of(geometry, x, mask):
        n, J, L = SETTINGS[geometry]
        if geometry == "healpix":
            data = estel.DataHealpix(x, mask=mask, depth=int(np.log2(n)))
        else:
            data = {"1d": estel.Data1D, "2d": estel.Data2D}[geometry](x, mask=mask, pbc=True)
        options = {"compute_PS": False} if geometry == "2d" else {}
        return data, estel.STOperator(data, J, L, standardize=False, **options)

    def statistics(geometry, x, mask):
        data, operator = operator_of(geometry, x, mask)
        found = operator.apply(data, norm="none")
        return operator, {f: np.asarray(found.full_grid(f))[:, 0, 0] for f in FAMILIES}

    def valid(geometry, operator):
        """The share of the pixels of its level that the S1 of each scale keeps."""
        n, J, _ = SETTINGS[geometry]
        share = np.zeros(J + 1)
        for j, window in operator.plan.first_layer.items():
            side = n >> window.level
            size = {"1d": side, "2d": side**2, "healpix": 12 * side**2}[geometry]
            share[j] = window.denominator / size
        return share

    for geometry, kinds in KINDS.items():
        if variant and geometry != "1d":
            continue
        n, J, _ = SETTINGS[geometry]
        if geometry != "healpix":
            fields = np.stack([draw(geometry, i) for i in range(MASKS * FIELDS)])[:, None]
            _, complete = statistics(geometry, fields, None)
            for f in FAMILIES:
                out[f"{geometry}|complete|{f}"] = complete[f]
        for kind in kinds:
            shares, errors = [], {f: [] for f in FAMILIES}
            for m in range(MASKS):
                mask = mask_of(geometry, kind, m)
                if geometry == "healpix":
                    x = np.random.default_rng(m).standard_normal((1, 1, 12 * n * n))
                    try:
                        _, operator = operator_of(geometry, x, mask)
                        shares.append(valid(geometry, operator))
                    except ValueError:  # no mean left in a whole family: the operator is refused
                        shares.append(np.zeros(J + 1))
                    continue
                part = slice(m * FIELDS, (m + 1) * FIELDS)
                try:
                    operator, masked = statistics(geometry, fields[part], mask)
                    shares.append(valid(geometry, operator))
                except ValueError as error:
                    print("refused:", geometry, kind, m, str(error)[:80])
                    shares.append(np.zeros(J + 1))
                    masked = {f: np.full_like(complete[f][part], np.nan) for f in FAMILIES}
                for f in FAMILIES:
                    errors[f].append(masked[f] - complete[f][part])
            out[f"{geometry}|{kind}|valid"] = np.array(shares)
            if geometry != "healpix":
                for f in FAMILIES:
                    out[f"{geometry}|{kind}|{f}"] = np.array(errors[f])  # (masks, fields, *grid)
    np.savez(output, **out)


def run(repo, commit, folder, variant=False):
    source = folder / (commit + "-variant" * variant)
    source.mkdir()
    archive = folder / f"{source.name}.tar"
    subprocess.run(["git", "-C", repo, "archive", "-o", archive, commit, "src"], check=True)
    with tarfile.open(archive) as tar:
        tar.extractall(source, filter="data")
    output = folder / f"{source.name}.npz"
    done = subprocess.run(
        [sys.executable, __file__, "--worker", output, "variant" if variant else ""],
        env={**os.environ, "PYTHONPATH": str(source / "src")}, check=True, capture_output=True, text=True,
    )
    assert str(source) in done.stdout, done.stdout
    print(commit[:12], done.stdout.replace(str(source), "."))
    return dict(np.load(output))


def normalised(values, geometry, family, found):
    """An error (masks, fields, *grid) over the root of the S2 of the two maps multiplied."""
    s2 = found[f"{geometry}|complete|S2"].real.mean(0)  # (J + 1, L), NaN where Φ has no orientation
    s = np.sqrt(s2)
    if family == "S1":
        return values / s
    if family == "S2":
        return values / s2
    if family == "S3":  # [j2, j3, l2, l3]
        return values / np.einsum("ab,cd->acbd", s, s)
    return values / np.einsum("ab,cd->acbd", s, s)[:, :, None, :, :, None]  # [j1, j2, j3, l1, l2, l3]


def errors_of(before, after, variant, geometry, kind, family):
    """Per scale of the mean, on the coefficients both rules compute under a mask: the RMS over all
    draws and its 68 % bootstrap interval over the masks, for each rule; then the RMS of the
    coefficients that the new rule alone computes, and the counts."""
    _, J, _ = SETTINGS[geometry]
    axis = 2 + {"S1": 0, "S2": 0, "S3": 1, "S4": 2}[family]
    versions = [before, after] + [variant] * (geometry == "1d")
    values = [normalised(v[f"{geometry}|{kind}|{family}"], geometry, family, before) for v in versions]
    old, new, *other = (np.moveaxis(v, axis, 2).reshape(MASKS, FIELDS, J + 1, -1) for v in values)
    rng = np.random.default_rng(0)
    picks = rng.integers(0, MASKS, (400, MASKS))
    rows = []
    for j in range(J + 1):
        a, b = old[:, :, j], new[:, :, j]
        both = np.isfinite(a) & np.isfinite(b)
        only_new, only_old = np.isfinite(b) & ~np.isfinite(a), np.isfinite(a) & ~np.isfinite(b)
        row = {"both": int(both[:, 0].sum()), "only after": int(only_new[:, 0].sum()), "only before": int(only_old[:, 0].sum())}
        named = [("before", a), ("after", b)] + [("variant", v[:, :, j]) for v in other]
        shared = both
        for name, v in named:
            both = shared & np.isfinite(v) if name == "variant" else shared
            if both.any():
                assert np.isfinite(v[both]).all(), (kind, family, j, name)
                square = np.where(both, np.abs(np.where(both, v, 0)) ** 2, 0).sum((1, 2))
                count = both.sum((1, 2))
                total = count[picks].sum(1)
                boot = np.sqrt(square[picks].sum(1)[total > 0] / total[total > 0])
                row[name] = [float(np.sqrt(square.sum() / count.sum())), *np.percentile(boot, [16, 84]).tolist()]
                if family in ("S1", "S2"):
                    total_of = np.where(both, np.real(np.where(both, v, 0)), 0).sum((1, 2))
                    boot = total_of[picks].sum(1)[total > 0] / total[total > 0]
                    row[f"{name} bias"] = [float(total_of.sum() / count.sum()), *np.percentile(boot, [16, 84]).tolist()]
                    row[f"{name} draws"] = int(both.any(-1).sum())
        if only_new.any():
            row["after, alone"] = float(np.sqrt((np.abs(b[only_new]) ** 2).mean()))
        if only_old.any():
            row["before, alone"] = float(np.sqrt((np.abs(a[only_old]) ** 2).mean()))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=".")
    parser.add_argument("--before", default=BEFORE)
    parser.add_argument("--after", default=AFTER)
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as name, ThreadPoolExecutor(3) as pool:
        folder = Path(name).resolve()
        commits = ((options.before, False), (options.after, False), (options.after, True))
        jobs = [pool.submit(run, options.repo, c, folder, v) for c, v in commits]
        before, after, variant = (job.result() for job in jobs)
    numbers = {"before": options.before, "after": options.after, "valid": {}, "errors": {}}
    for geometry, kinds in KINDS.items():
        for kind in kinds:
            key = f"{geometry}|{kind}"
            numbers["valid"][key] = {
                "missing": float(np.mean([mask_of(geometry, kind, m).mean() for m in range(MASKS)])),
                "before": before[f"{key}|valid"].tolist(), "after": after[f"{key}|valid"].tolist(),
            }
            if geometry == "1d":
                numbers["valid"][key]["variant"] = variant[f"{key}|valid"].tolist()
            if geometry != "healpix":
                for f in FAMILIES:
                    numbers["errors"][f"{key}|{f}"] = errors_of(before, after, variant, geometry, kind, f)
    (HERE / "numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    draw_figures(numbers)


INK, SOFT, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230", "#00b894"
VERSIONS = (("before", ORANGE, "s"), ("after", BLUE, "o"), ("variant", AQUA, "^"))


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9.5, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK, "xtick.color": SOFT,
        "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
        "axes.titlelocation": "left", "legend.frameon": False, "axes.grid": True, "grid.color": GRID,
        "axes.axisbelow": True,
    })
    return plt


def scales_axis(axes, J):
    axes.set_xticks(range(J + 1), [*map(str, range(J)), "Φ"])
    axes.set_xlim(-0.4, J + 0.4)


def draw_figures(numbers):
    plt = style()
    names = {"2d": "2D", "1d": "1D", "healpix": "HEALPix"}

    figure, axes = plt.subplots(3, 4, figsize=(12.5, 9), height_ratios=(1.15, 1, 1))
    for column, (kind, label) in enumerate(KINDS["2d"].items()):
        top = axes[0, column]
        top.imshow(mask_of("2d", kind, 0), cmap=plt.matplotlib.colors.ListedColormap(["#efefef", INK]), interpolation="nearest")
        top.set(xticks=[], yticks=[])
        top.grid(False)
        top.set_title(label)
    panels = [("2d", k) for k in KINDS["2d"]] + [("1d", k) for k in KINDS["1d"]] + [("healpix", "20%")]
    for panel, (geometry, kind) in zip(axes[1:].ravel(), panels, strict=True):
        found = numbers["valid"][f"{geometry}|{kind}"]
        J = SETTINGS[geometry][1]
        x = np.arange(J + 1)
        for (version, colour, marker), shift in zip(VERSIONS, (-0.07, 0.07, 0.0), strict=True):
            if version not in found:
                continue
            v = 100 * np.array(found[version])
            mean = v.mean(0)
            panel.errorbar(x + shift, mean, yerr=[mean - v.min(0), v.max(0) - mean], color=colour, marker=marker,
                           ms=6, mec="white", lw=2, elinewidth=1.2, label={"variant": "after, with 0.33 in 1D (not taken)"}.get(version, version))
        panel.set_ylim(-4, 105)
        scales_axis(panel, J)
        panel.set_title(f"{names[geometry]}: " + (KINDS[geometry][kind] if geometry != "2d" else f"{100 * found['missing']:.0f} % missing"))
        panel.set_xlabel("scale j (Φ: the low-pass scale)")
    for row in (1, 2):
        axes[row, 0].set_ylabel("valid pixels of the level\nthat S1 and S2 average (%)")
    axes[1, 0].legend(loc="lower left")
    axes[2, 1].legend(*[x[2:] for x in axes[2, 1].get_legend_handles_labels()], loc="lower left")
    axes[0, 0].set_ylabel("one of the 8 masks,\n128 × 128 pixels, black: missing", color=SOFT)
    figure.text(0.008, 0.008, "Before: a threshold at every downsampling, 0.33 (1D: 0.5). After: the same number, applied once, on the missing "
                "fraction carried down the levels.\nPoints: mean over 8 random masks; bars: the smallest and the largest. A scale left with a single pixel, or none, is not computed and counts as 0.",
                color=SOFT, fontsize=8.5)
    figure.tight_layout(rect=(0, 0.035, 1, 1))
    figure.savefig(HERE / "valid_pixels.png", dpi=130)

    panels = panels[:-1]
    figure, axes = plt.subplots(5, len(panels), figsize=(17, 12.8), sharey="row", sharex="col")
    for column, (geometry, kind) in enumerate(panels):
        J = SETTINGS[geometry][1]
        axes[0, column].set_title(f"{names[geometry]}: {KINDS[geometry][kind]}", fontsize=9.5)
        for row, family in enumerate(FAMILIES):
            panel, rows = axes[row, column], numbers["errors"][f"{geometry}|{kind}|{family}"]
            for (version, colour, marker), shift in zip(VERSIONS, (-0.12, 0.0, 0.13), strict=True):
                have = [(j, r[version]) for j, r in enumerate(rows) if version in r]
                if have:
                    j, v = np.array([h[0] for h in have]), np.array([h[1] for h in have])
                    panel.errorbar(j + shift, v[:, 0], yerr=[np.maximum(v[:, 0] - v[:, 1], 0), np.maximum(v[:, 2] - v[:, 0], 0)],
                                   fmt=marker, color=colour, ms=6.5, mec="white", elinewidth=1.4, label=version)
            for name, colour, shift, marker in (("before, alone", ORANGE, -0.26, "s"), ("after, alone", BLUE, 0.26, "o")):
                alone = [(j, r[name]) for j, r in enumerate(rows) if name in r]
                if alone:
                    panel.plot([a[0] + shift for a in alone], [a[1] for a in alone], marker, mfc="white", mec=colour, ms=5.5, mew=1.4)
            panel.set_yscale("log")
            scales_axis(panel, J)
            if column == 0:
                panel.set_ylabel(f"{family}: RMS error\n(normalised coefficient)")
        panel, rows = axes[4, column], numbers["errors"][f"{geometry}|{kind}|S2"]
        for (version, colour, marker), shift in zip(VERSIONS, (-0.12, 0.0, 0.13), strict=True):
            have = [(j, r[f"{version} bias"]) for j, r in enumerate(rows) if f"{version} bias" in r]
            if have:
                j, v = np.array([h[0] for h in have]), 100 * np.array([h[1] for h in have])
                panel.errorbar(j + shift, v[:, 0], yerr=[np.maximum(v[:, 0] - v[:, 1], 0), np.maximum(v[:, 2] - v[:, 0], 0)],
                               fmt=marker, color=colour, ms=6.5, mec="white", elinewidth=1.4)
        panel.axhline(0, color=SOFT, lw=0.8)
        scales_axis(panel, J)
        panel.set_xlabel("scale j (Φ: low-pass)")
        if column == 0:
            panel.set_ylabel("S2: bias (% of its value)")
    from matplotlib.lines import Line2D

    marks = [
        Line2D([], [], ls="", marker="s", color=ORANGE, mec="white", ms=8, label="before, on the coefficients both rules compute"),
        Line2D([], [], ls="", marker="o", color=BLUE, mec="white", ms=8, label="after, on the same coefficients"),
        Line2D([], [], ls="", marker="^", color=AQUA, mec="white", ms=8, label="1D, after with threshold 0.33 (not taken)"),
        Line2D([], [], ls="", marker="s", mfc="white", mec=ORANGE, ms=7, label="computed before only"),
        Line2D([], [], ls="", marker="o", mfc="white", mec=BLUE, ms=7, label="computed after only"),
    ]
    figure.legend(handles=marks, loc="lower left", ncols=5, bbox_to_anchor=(0.03, 0.03), fontsize=10)
    figure.text(0.035, 0.008, "Error: statistics of the masked field minus those of the same field without mask, 64 draws (8 random masks, 8 fields "
                "each). Bars: 68 % interval of a bootstrap over the masks.\nx: the last scale of the coefficient. Where a rule keeps no window of two pixels under some of the masks, its points rest on the others: at scale 4 of the 1D gaps, squares and circles on 56 of the 64 draws, triangles on 40.", color=SOFT, fontsize=9)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(HERE / "errors.png", dpi=110)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]), sys.argv[3] == "variant")
    elif sys.argv[1:2] == ["--draw"]:
        draw_figures(json.loads((HERE / "numbers.json").read_text()))
    else:
        main()
