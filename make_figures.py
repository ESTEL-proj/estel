"""The figures of chunk 10 (LF32): a field, the same field turned, and its reduced coefficients.

    uv run --locked --group docs python <folder>/make_figures.py

From the root of a clone of ESTEL. It takes ESTEL before (BEFORE, main with chunk 7) and after
(AFTER, the branch) from git, runs worker.py on each with the same seeds, and writes turned.png,
scatter.png and numbers.txt beside this file. About one minute on a laptop CPU.
"""

import io
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
BEFORE = "78cc7a4b3e8267fec2d880a6a1cadf9b0d06ea18"
AFTER = sys.argv[1] if len(sys.argv) > 1 else "74c77fe7d65ca277175901091d3f98a8ce150ed8"
BLUE, ORANGE, INK, SOFT = "#257de0", "#f47230", "#191919", "#666666"
KINDS = {"isotropic": "exp(Gaussian field)\nisotropic", "directional": "plumes\nall in one direction"}
EVERY = (*KINDS, "isotropic, f^-1")
TURNS = {1: "π/2", 2: "π"}
J = 5
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": SOFT, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": SOFT, "ytick.color": SOFT, "legend.frameon": False,
})


def run(commit):
    """The output of worker.py with the sources of ``commit``."""
    archive = subprocess.run(
        ["git", "archive", commit, "src"], check=True, capture_output=True
    ).stdout
    with tempfile.TemporaryDirectory() as folder:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(folder, filter="data")
        target = Path(folder) / "out.npz"
        env = {**os.environ, "PYTHONPATH": str(Path(folder) / "src")}
        subprocess.run([sys.executable, str(HERE / "worker.py"), str(target)], check=True, env=env)
        with np.load(target) as stored:
            found = {k: stored[k] for k in stored.files}
    assert Path(folder).name in str(found["source"]), found["source"]  # not the installed one
    return found


def numbers(grid, chain):
    """``(draws, n)``: the real numbers compared: the real parts, then the imaginary parts, of the
    entries of ``iso``; the moduli of the harmonics of ``angular_fourier``. Without the entries that
    are not computed, and without the parts that are 0 in every draw."""
    grid = grid[:, ~np.isnan(grid[0])]
    values = np.concatenate([grid.real, grid.imag], axis=1) if chain == "iso" else np.abs(grid)
    return values[:, np.abs(values).max(axis=0) > 1e-12]


def both(data, kind, turns, chain):
    return np.concatenate(
        [numbers(data[f"{kind}.{turns}.{chain}.{family}"], chain) for family in ("S3", "S4")], axis=1
    )


data = {"before": run(BEFORE), "after": run(AFTER)}
lines = [f"before {BEFORE}", f"after  {AFTER}", f"{int(data['after']['draws'])} draws", ""]

# The statistics that are not reduced do not move.
for key in data["before"]:
    if ".whole." in key:
        assert np.array_equal(data["before"][key], data["after"][key], equal_nan=True), key
lines.append("S3 and S4 that are not reduced: equal bit for bit before and after")


def at_lowpass(shape, n_scales):
    """S3[J; J] and S4[j1, J; J], whose two last filters are the low-pass filter: the entries whose
    two arms went through the smoothing kernel a different number of times."""
    index = np.indices(shape)
    return (index[n_scales - 1] == J) & (index[n_scales - 2] == J)


# ---------------------------------------------------------------- figure 1: one map
fig, axes = plt.subplots(2, 5, figsize=(13, 5.6), layout="constrained",
                         width_ratios=[1, 1.15, 1.15, 1.15, 1.15])
for row, (kind, title) in enumerate(KINDS.items()):
    field = data["after"][f"{kind}.field"]
    ax = axes[row, 0]
    ax.imshow(field, cmap="Blues", vmax=np.quantile(field, 0.995), interpolation="nearest")
    ax.set(xticks=[], yticks=[], xlabel="128 × 128 pixels", title=title)
    column = 1
    for turns, angle in TURNS.items():
        for version in ("before", "after"):
            ax = axes[row, column]
            column += 1
            for part, colour, marker in (("real", BLUE, "o"), ("imag", ORANGE, "s")):
                x, y = [], []
                for family in ("S3", "S4"):
                    grids = [data[version][f"{kind}.{t}.iso.{family}"][0] for t in (0, turns)]
                    held = ~np.isnan(grids[0])
                    x.append(getattr(grids[0][held], part))
                    y.append(getattr(grids[1][held], part))
                x, y = np.concatenate(x), np.concatenate(y)
                if np.abs(x).max() < 1e-12:
                    continue
                label = {"real": "real parts", "imag": "imaginary parts"}[part]
                ax.plot(x, y, marker, color=colour, ms=3.5, mec="white", mew=0.3, alpha=0.8,
                        label=label, ls="none")
            top = {"isotropic": 1.0, "directional": 1.0}[kind]
            ax.axline((0, 0), slope=1, color=SOFT, lw=0.8, zorder=0)
            ax.set_xscale("symlog", linthresh=0.01, linscale=0.6)
            ax.set_yscale("symlog", linthresh=0.01, linscale=0.6)
            ticks = [-1, -0.1, -0.01, 0, 0.01, 0.1, 1]
            ax.set_xticks(ticks, ["−1", "−0.1", "", "0", "", "0.1", "1"])
            ax.set_yticks(ticks, ["−1", "−0.1", "", "0", "", "0.1", "1"])
            ax.minorticks_off()
            ax.set(xlim=(-2 * top, 2 * top), ylim=(-2 * top, 2 * top), aspect="equal")
            if row == 0:
                ax.set_title(f"turned by {angle}, {version}", pad=8)
            if row == 1:
                ax.set_xlabel("coefficient of the map")
            if column == 2:
                ax.set_ylabel("coefficient of the map turned")
axes[0, 1].legend(loc="upper left", fontsize=7.5, handletextpad=0.1, borderpad=0)
fig.suptitle("reduce(iso=True): every S3 and S4 of one map, against those of the same map turned "
             "(normalised, no unit; grey line: unchanged)\n", fontsize=10.5)
fig.savefig(HERE / "turned.png", dpi=150)

# ---------------------------------------------------------------- figure 2: against the scatter
fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4), layout="constrained", sharex=True, sharey=True)
names = {"iso": "reduce(iso=True)\nreal and imaginary parts",
         "angular": "reduce(angular_fourier=True)\nmoduli of the harmonics"}
FLOOR = 1e-6
def change_over_scatter(version, kind, turns, chain):
    """For each number compared, the rms over the draws of its change when the maps are turned, over
    the standard deviation of the number over the draws; sorted."""
    still, turned = (both(data[version], kind, n, chain) for n in (0, turns))
    change = np.sqrt(((turned - still) ** 2).mean(axis=0)) / still.std(axis=0, ddof=1)
    return np.sort(np.maximum(change, FLOOR))


for chain in names:
    for kind in EVERY:
        for turns, angle in TURNS.items():
            for version in data:
                c = change_over_scatter(version, kind, turns, chain)
                lines.append(
                    f"{chain:8} {kind:15} turned by {angle:4} {version:6} n={c.size:5} change / scatter: "
                    f"median {np.median(c):.2g}, 90 % {np.quantile(c, 0.9):.2g}, largest {c.max():.2g}; "
                    f"share above 0.1: {np.mean(c > 0.1):.3f}, above 1: {np.mean(c > 1):.3f}"
                )
for row, chain in enumerate(names):
    for column, kind in enumerate(KINDS):
        ax = axes[row, column]
        for version, colour in (("before", ORANGE), ("after", BLUE)):
            for turns, style in ((1, "-"), (2, (0, (4, 2)))):
                change = change_over_scatter(version, kind, turns, chain)
                share = np.arange(1, change.size + 1) / change.size
                ax.step(change, share, where="post", color=colour, ls=style, lw=2,
                        label=f"{version}, turned by {TURNS[turns]}")
        ax.axvline(np.sqrt(2), color=SOFT, lw=0.8)
        ax.set(xscale="log", xlim=(FLOOR * 0.8, 50), ylim=(0, 1.02))
        ticks = [1e-6, 1e-4, 1e-2, 1]
        ax.set_xticks(ticks, ["≤ 10⁻⁶", "10⁻⁴", "10⁻²", "1"])
        ax.minorticks_off()
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        if row == 0:
            ax.set_title(KINDS[kind].replace("\n", ", "))
            ax.text(np.sqrt(2) * 1.2, 0.03, "another\ndraw", color=SOFT, fontsize=7.5)
        if column == 0:
            ax.set_ylabel(f"{names[chain]}\n\nshare of the numbers that change less")
        if row == 1:
            ax.set_xlabel("change when the map is turned / scatter over 64 draws")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=4)
fig.savefig(HERE / "scatter.png", dpi=150)

# What still moves after, apart from S3[J; J] and S4[j1, J; J].
lines.append("")
for kind in EVERY:
    for turns, angle in TURNS.items():
        for version in data:
            parts = []
            for name, family, n_scales in (("S3", "S3", 2), ("S4", "S4", 3)):
                shape = (J + 1,) * n_scales + (4,) * (n_scales - 1)
                x, y = (data[version][f"{kind}.{t}.iso.{family}"].reshape(-1, *shape) for t in (0, turns))
                for part in ("real", "imag"):
                    a, b = getattr(x, part), getattr(y, part)
                    held = ~np.isnan(a[0]) & (np.abs(a).max(axis=0) > 1e-12)
                    if not held.any():
                        continue
                    low = at_lowpass(shape, n_scales)[held]
                    a, b = a[:, held], b[:, held]
                    c = np.sqrt(((b - a) ** 2).mean(axis=0)) / a.std(axis=0, ddof=1)
                    size = np.sqrt((x.real[:, ~np.isnan(x[0])] ** 2).mean())
                    parts.append(
                        f"{name} {part}: largest change / scatter {c[~low].max():.2g}"
                        + (f" (S3[J; J], S4[j1, J; J]: {c[low].max():.2g})" if low.any() else "")
                        + f", rms over that of the real parts {np.sqrt((a**2).mean()) / size:.2g}"
                    )
            lines.append(f"iso {kind:15} turned by {angle:4} {version:6} " + "; ".join(parts))
(HERE / "numbers.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
