"""Figures of chunk 9: a synthesis before and after its new start, its new variable and its new cut.

One command, from anywhere (about 4 minutes on a laptop, at most 3 processes at a time):

    <python of a checkout of ESTEL, with matplotlib and healpy> chunk09_synthesis.py REPO BEFORE AFTER

REPO is a clone of ESTEL, BEFORE and AFTER two commits: `main` with chunk 8, and chunk 9 on top of it. The script
exports the code of both, runs every synthesis and writes the figures and `chunk09_synthesis.md`.

Every run is the default call of a user, `synthesize_from_maps(target, seed=s)`: PyTorch, float32, 100
iterations, the default J, and in 2D the spectrum in the loss. Three seeds per target. A synthetic target
is drawn again for each seed; the turbulence map and the sky are one target with three starts.

Three variants. "before": chunk 8 (white start, pre-filtered target, `var` in the loss, L-BFGS on the
field, cut at the mode number of the shorter side). "after": chunk 9. "start": chunk 9 with the variable
of LF70 switched off, to tell what the start brings from what the variable brings.

The last three targets are no power law. Two go against chunk 9: a plane wave with a weak noise, worse
than before at 100 iterations, and nothing at small scales, unfinished there. They are the targets of `chunk09_start.py`, same seeds.

The two losses are not the same function: before, the target is pre-filtered and `var` counts. So the
curves of a panel are read against their own dashed line, the loss of an independent realisation of the
process (median over 8, for each seed), and the table scores the final fields of every variant with BOTH
losses.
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
MAX_ITER = 100
VARIANTS = {"before": "before (main)", "start": "without the variable", "after": "after (chunk 9)"}
TARGETS = {
    "gauss-0": "Gaussian, index 0 (white), 64 × 64",
    "gauss-2": "Gaussian, index 2, 64 × 64",
    "gauss-4": "Gaussian, index 4, 64 × 64",
    "lognormal-3": "exp of a Gaussian, index 3, 64 × 64",
    "turbulence": "turbulence map, 64 × 64",
    "blobs": "six smooth blobs, 64 × 64",
    "rectangle-2": "Gaussian, index 2, 32 × 128",
    "sky": "lognormal sky, nside 16",
    "peak": "peak at large scale, 64 × 64",
    "nosmall": "no small scales, 64 × 64",
    "sinus": "plane wave, weak noise, 64 × 64",
}
AGAINST = {"nosmall": "Unfinished: ", "sinus": "Worse: "}
NOT_POWER_LAWS = ("peak", "nosmall")
NOT_DRAWN = ("turbulence", "sky")  # one target: no independent realisation


def gaussian(shape, index, rng):
    import numpy as np

    f = np.hypot(*np.meshgrid(*(np.fft.fftfreq(n) for n in shape), indexing="ij"))
    amplitude = np.where(f > 0, np.where(f > 0, f, 1.0) ** (-index / 2), 0.0)
    x = np.fft.ifft2(np.fft.fft2(rng.standard_normal(shape)) * amplitude).real
    return (x - x.mean()) / x.std()


def draw(name, rng):
    import numpy as np

    kind, _, index = name.partition("-")
    if kind == "gauss":
        return gaussian((64, 64), float(index), rng)
    if kind == "rectangle":
        return gaussian((32, 128), float(index), rng)
    if kind == "lognormal":
        return np.exp(gaussian((64, 64), float(index), rng))
    y, x = np.indices((64, 64))
    if name == "sinus":
        wave = np.sqrt(2.0) * np.sin(2 * np.pi * (5 * y / 64 + 3 * x / 64) + rng.uniform(0, 6.28))
        return wave + rng.standard_normal((64, 64)) / np.sqrt(70.0)
    if name in NOT_POWER_LAWS:
        f = np.hypot(*np.meshgrid(np.fft.fftfreq(64), np.fft.fftfreq(64), indexing="ij"))
        safe = np.where(f > 0, f, 1.0)
        if name == "peak":
            power = np.where(f > 0, safe**-2.0, 0.0) * np.where((f * 64 > 3.5) & (f * 64 < 4.5), 100.0, 1.0)
        else:
            power = np.where((f > 0) & (f < 0.1), 1.0, 0.0)
        return np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * np.sqrt(power)).real
    out = np.zeros((64, 64))
    for cy, cx in rng.uniform(0, 64, (6, 2)):
        dy, dx = ((d + 32) % 64 - 32 for d in (y - cy, x - cx))
        out += np.exp(-(dy**2 + dx**2) / (2 * 3.0**2))
    return out


def target_of(name, seed, root):
    import numpy as np

    if name == "turbulence":
        with np.load(root / "tests/reference/statistics_default_2d.npz") as stored:
            return stored["turbulence.input.field"].astype("float64").reshape(64, 64)
    if name == "sky":
        return np.load(DATA / "sky.npy")
    return draw(name, np.random.default_rng(1000 + seed))


def sky():
    """In a process of its own, since healpy brings an OpenMP runtime of its own."""
    import healpy
    import numpy as np

    ell = np.arange(33)
    power = np.where(ell > 0, np.maximum(ell, 1.0) ** -2.5, 0.0)
    np.random.seed(0)
    g = healpy.synfast(power, 16)
    g = healpy.reorder((g - g.mean()) / g.std(), r2n=True)
    np.save(DATA / "sky.npy", np.exp(0.8 * g))


def data_of(name, x):
    import estel

    x = x.astype("float32")
    return estel.DataHealpix(x[None, None], depth=4) if name == "sky" else estel.Data2D(x[None, None], pbc=True)


def loss_of(name, target):
    """The loss of this version of ESTEL as a function of a field in the units of the target."""
    from estel.backend import _registry
    from estel.synthesis._api import _maps_setup

    backend, data = _registry.current_backend(), data_of(name, target)
    setup = _maps_setup(backend, data, tuple(data.shape), True, name != "sky", {})
    mean, std = setup.standardized.mean, setup.standardized.std

    def loss(x):
        u = (data_of(name, x).array - mean.reshape(1, 1, *(1,) * x.ndim)) / std.reshape(1, 1, *(1,) * x.ndim)
        return float(setup.objective(data_of(name, x)._nyquist_filter(u)))

    return loss


def measure(variant, name, root):
    os.environ["OMP_NUM_THREADS"] = "1"
    warnings.simplefilter("ignore")
    import numpy as np
    import torch

    import estel
    from estel.synthesis import _api

    torch.set_num_threads(1)
    assert Path(estel.__file__).is_relative_to(root), estel.__file__
    if variant == "start":
        _api._preconditioning = lambda law: {"kind": "none"}
    out = {}
    for seed in SEEDS:
        x = target_of(name, seed, root)
        result = estel.synthesize_from_maps(data_of(name, x), seed=seed, max_iter=MAX_ITER)
        out[f"losses{seed}"], out[f"n_evals{seed}"] = result.losses, result.n_evals
        out[f"field{seed}"] = result.field.numpy().reshape(x.shape)
        if name not in NOT_DRAWN and variant != "start":
            loss, rng = loss_of(name, x), np.random.default_rng(5000 + seed)
            out[f"level{seed}"] = np.median([loss(draw(name, rng)) for _ in range(8)])
        print(variant, name, seed, f"{result.losses[-1]:.4g}", flush=True)
    np.savez(DATA / f"{variant}-{name}.npz", **out)


def score(version, root):
    """The final fields of every variant, in the loss of ``version``."""
    warnings.simplefilter("ignore")
    import numpy as np

    found = {}
    for name in TARGETS:
        for seed in SEEDS:
            loss = loss_of(name, target_of(name, seed, root))
            for variant in VARIANTS:
                with np.load(DATA / f"{variant}-{name}.npz") as z:
                    found.setdefault(f"{variant}|{name}", []).append(loss(z[f"field{seed}"].astype("float64")))
    (DATA / f"score-{version}.json").write_text(json.dumps(found))


def spectra():
    """C_l of the sky and of its syntheses, in a process without PyTorch."""
    import healpy
    import numpy as np

    def cl(x):
        return healpy.anafast(healpy.reorder(np.asarray(x, dtype="float64"), n2r=True), lmax=47)

    out = {"target": cl(np.load(DATA / "sky.npy"))}
    for variant in VARIANTS:
        with np.load(DATA / f"{variant}-sky.npz") as z:
            out[variant] = np.array([cl(z[f"field{s}"]) for s in SEEDS])
    np.savez(DATA / "sky-cl.npz", **out)


def radial(x):
    """The mean power per ring of width 1/64 cycle per pixel, up to the corners, and the centres."""
    import numpy as np

    f = np.hypot(*np.meshgrid(*(np.fft.fftfreq(n) for n in x.shape), indexing="ij"))
    ring = np.floor(f * 64 + 1e-9).astype(int)
    ring[f == 0] = -1
    p, n = np.abs(np.fft.fft2(x)) ** 2 / x.size, np.arange(1, 45)
    return (n + 0.5) / 64, np.array([p[ring == k].mean() for k in n])


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 10, "text.color": "#191919", "axes.labelcolor": "#666666",
        "xtick.color": "#666666", "ytick.color": "#666666", "axes.edgecolor": "#c2c2c2",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e7e7",
        "grid.linewidth": 0.8, "axes.axisbelow": True})
    return plt


COLOUR = {"before": "#f47230", "start": "#8f8f8f", "after": "#257de0"}


def plot_losses(plt, runs):
    import numpy as np

    fig, axes = plt.subplots(3, 4, figsize=(14, 10), sharex=True)
    for ax, (name, title) in zip(axes.flat[:11], TARGETS.items(), strict=True):
        for variant, label in VARIANTS.items():
            z = runs[variant, name]
            for s in SEEDS:
                y = z[f"losses{s}"]
                ax.plot(np.arange(1, len(y) + 1), y, color=COLOUR[variant], lw=1 if variant == "start" else 1.6,
                        alpha=0.8, label=label if s == 0 else None)
            if name not in NOT_DRAWN and variant != "start":
                ax.axhline(np.median([z[f"level{s}"] for s in SEEDS]), color=COLOUR[variant], lw=1.2, ls=(0, (4, 3)),
                           label=f"another realisation, {variant}")
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
        ax.set_title(AGAINST.get(name, "") + title, fontsize=10.5, loc="left",
                     weight="bold" if name in AGAINST else "normal")
    axes[2, 3].axis("off")
    axes[1, 3].tick_params(labelbottom=True)
    for ax in (*axes[2, :3], axes[1, 3]):
        ax.set_xlabel("iteration of L-BFGS")
    for ax in axes[:, 0]:
        ax.set_ylabel("loss (dimensionless)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[2, 3].legend(handles, labels, frameon=False, loc="center left")
    fig.suptitle("Loss of a default synthesis, three seeds per target", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(HERE / "chunk09_losses.png", dpi=140, facecolor="white")


def plot_fields(plt, runs, root):
    import numpy as np

    shown = ("gauss-0", "gauss-4", "turbulence", "rectangle-2", "sinus", "sky")
    fig = plt.figure(figsize=(18, 9.6))
    grid = fig.add_gridspec(4, len(shown), height_ratios=[1, 1, 1, 1.5], hspace=0.32, wspace=0.28)
    for column, name in enumerate(shown):
        target = target_of(name, 0, root)
        fields = {"target": target, **{v: runs[v, name]["field0"] for v in ("before", "after")}}
        low, high = np.percentile(target, [1, 99])
        for row, (label, x) in enumerate(fields.items()):
            ax = fig.add_subplot(grid[row, column])
            if name == "sky":
                x = np.load(DATA / f"sky-map-{label}.npy")
            ax.imshow(x, vmin=low, vmax=high, cmap="cividis", interpolation="nearest",
                      aspect="equal" if name != "sky" else "auto")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for side in ax.spines.values():
                side.set_visible(False)
            if row == 0:
                ax.set_title(AGAINST.get(name, "") + TARGETS[name].replace(", ", "\n", 1),
                             fontsize=10, loc="left", weight="bold" if name in AGAINST else "normal")
            if column == 0:
                ax.set_ylabel({"target": "target", "before": "before", "after": "after"}[label], fontsize=11)
        ax = fig.add_subplot(grid[3, column])
        for variant in ("before", "after"):
            if name == "sky":
                z = np.load(DATA / "sky-cl.npz")
                # The sky was drawn up to l = 32: beyond, the target has no power of its own.
                x, ratios = np.arange(2, 33), [c[2:33] / z["target"][2:33] for c in z[variant]]
            else:
                ratios = []
                for s in SEEDS:
                    x, p = radial(runs[variant, name][f"field{s}"])
                    ratios.append(p / radial(target_of(name, s, root))[1])
            for s, ratio in enumerate(ratios):
                ax.plot(x, np.maximum(ratio, 1e-9), color=COLOUR[variant], lw=1.4, alpha=0.8,
                        label=variant if s == 0 else None)
        ax.axhline(1, color="#666666", lw=1)
        ax.set_yscale("log")
        if name == "sky":
            ax.set_ylim(0.3, 3)
            ax.set_yticks([0.3, 0.5, 1, 2, 3], ["0.3", "0.5", "1", "2", "3"])
            ax.minorticks_off()
            ax.set_xlabel("multipole l")
        else:
            ax.axvspan(0.5, 0.71, color="#eeeeee", zorder=0)
            ax.set_xlim(0, 0.71)
            ax.set_ylim(1e-6, 10)
            ax.set_xlabel("frequency (cycles per pixel)")
        if column == 0:
            ax.set_ylabel("power, synthesis / target")
            ax.legend(frameon=False, loc="lower left")
    fig.suptitle("Fields after 100 iterations (first seed) and their power over the target's (three seeds)",
                 x=0.125, y=0.955, ha="left", fontsize=13)
    fig.savefig(HERE / "chunk09_fields.png", dpi=130, facecolor="white", bbox_inches="tight")


def sky_maps():
    import healpy
    import numpy as np

    theta, phi = np.meshgrid(np.linspace(0.01, np.pi - 0.01, 90), np.linspace(0, 2 * np.pi, 180), indexing="ij")
    pixel = healpy.ang2pix(16, theta, phi, nest=True)
    maps = {"target": np.load(DATA / "sky.npy")}
    for variant in ("before", "after"):
        with np.load(DATA / f"{variant}-sky.npz") as z:
            maps[variant] = z["field0"]
    for label, x in maps.items():
        np.save(DATA / f"sky-map-{label}.npy", x[pixel])


def table(runs, root):
    import numpy as np

    scores = {v: json.loads((DATA / f"score-{v}.json").read_text()) for v in ("before", "after")}
    its = (10, 30, 100)
    lines = ["Median over three seeds (smallest to largest). The two columns \"Final field\" score the field "
             "after the pre-filter of the version whose loss it is: the power that `main` leaves beyond the "
             "disc is not in them.", "",
             "| Target | Variant | " + " | ".join(f"Loss after {i}" for i in its)
             + " | Another realisation | Final field, loss of main | Final field, loss of chunk 9 "
             "| Variance inside the disc, over the target's | Variance beyond it, over the field's |",
             "| --- " * 10 + "|"]

    def cell(values):
        a = np.array(values, dtype=float)
        return f"{np.median(a):.3g} ({a.min():.3g} to {a.max():.3g})"

    for name, title in TARGETS.items():
        for variant, label in VARIANTS.items():
            z = runs[variant, name]
            losses = [cell([z[f"losses{s}"][min(i, len(z[f"losses{s}"])) - 1] for s in SEEDS]) for i in its]
            level = "–" if name in NOT_DRAWN else f"{np.median([runs['after' if variant != 'before' else variant, name][f'level{s}'] for s in SEEDS]):.3g}"
            inside, beyond = [], []
            for s in SEEDS if name != "sky" else ():
                x, t = z[f"field{s}"], target_of(name, s, root)
                f = np.hypot(*np.meshgrid(*(np.fft.fftfreq(n) for n in x.shape), indexing="ij"))
                p, q = (np.abs(np.fft.fft2(a.astype("float64"))) ** 2 for a in (x, t))
                kept = (f > 0) & (f <= 0.5)
                inside.append(p[kept].sum() / q[kept].sum())
                beyond.append(p[f > 0.5].sum() / p[f > 0].sum())
            shares = [cell(inside), cell(beyond)] if inside else ["–", "–"]
            both = [cell(scores[v][f"{variant}|{name}"]) for v in ("before", "after")]
            lines.append(f"| {title} | {label} | " + " | ".join([*losses, level, *both, *shares]) + " |")
    (HERE / "chunk09_synthesis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot(root):
    import numpy as np

    plt = style()
    runs = {(v, n): dict(np.load(DATA / f"{v}-{n}.npz")) for v in VARIANTS for n in TARGETS}
    plot_losses(plt, runs)
    plot_fields(plt, runs, root)
    table(runs, root)


def main(repo, *commits):
    DATA.mkdir(exist_ok=True)
    roots = {}
    for version, commit in zip(("before", "after"), commits, strict=True):
        roots[version] = DATA / f"estel-{version}"
        roots[version].mkdir(exist_ok=True)
        archive = DATA / f"{version}.tar"
        subprocess.run(["git", "-C", repo, "archive", f"--output={archive}", commit, "src",
                        "tests/reference/statistics_default_2d.npz"], check=True)
        subprocess.run(["tar", "-xf", str(archive), "-C", str(roots[version])], check=True)

    def job(version, *words):
        root = roots[version]
        env = {**os.environ, "PYTHONPATH": str(root / "src"), "OMP_NUM_THREADS": "1"}
        return subprocess.Popen([sys.executable, __file__, *words, str(root)], env=env)

    def run(jobs):
        jobs, live = list(jobs), []
        while jobs or live:
            while jobs and len(live) < int(os.environ.get("PROCESSES", "3")):
                live.append(job(*jobs.pop(0)))
            done = live.pop(0)
            if done.wait():
                raise SystemExit("a part failed")

    run([("after", "sky")])
    # The sky first: the longest runs.
    order = sorted(TARGETS, key=lambda n: n != "sky")
    run([("before" if v == "before" else "after", "measure", v, n) for n in order for v in VARIANTS])
    run([("before", "score", "before"), ("after", "score", "after"), ("after", "spectra")])
    run([("after", "sky_maps")])
    run([("after", "plot")])


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "measure":
        measure(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    elif part == "score":
        score(sys.argv[2], Path(sys.argv[3]))
    elif part == "plot":
        plot(Path(sys.argv[2]))
    elif part in ("sky", "spectra", "sky_maps"):
        {"sky": sky, "spectra": spectra, "sky_maps": sky_maps}[part]()
    else:
        main(*sys.argv[1:4])
