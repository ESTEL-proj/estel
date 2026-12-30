"""The figure of chunk 5 (LF28): the cross-channel S1 when a field changes units, before and after.

One command, from a clone of ESTEL that has fetched both commits:

    uv run --with matplotlib python make_figure.py

It extracts the sources of each commit with `git archive`, runs the public API of each in a
process of its own on the same fields, and writes cross_s1_units.png and cross_s1_units.json (the
numbers drawn, and those the pull request quotes) beside this script. About 20 s on a free CPU.

Fields, 2D, 64 x 64 pixels, periodic, two channels, J = 4, L = 4:
- "lognormal": the exponential of a Gaussian field of power spectrum k^-3, standardised; channel 2
  shares 60 % of the Gaussian field of channel 1; 16 draws, seeds 0 to 15;
- "white noise": Gaussian, with the same correlation; 16 draws, seeds 100 to 115;
- "turbulence": the two 64 x 64 turbulence maps of ESTEL's reference inputs, standardised; channel
  1 is the first map, channel 2 is 0.6 x the first + 0.8 x the second. One realisation.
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

BEFORE = "c78975ed984acead1461961b0e471c24ae280da7"  # origin/main, 30 December 2026
AFTER = "db634954424dd6554974f4e1aca1cfb1eacf1c42"  # main-05-relative-epsilon
HERE = Path(__file__).resolve().parent
N, J, L, DRAWS = 64, 4, 4, 16
FACTORS = np.logspace(-8, 4, 25)


def standardised(x):
    return (x - x.mean((-2, -1), keepdims=True)) / x.std((-2, -1), keepdims=True)


def gaussian(rng, slope):
    """A periodic Gaussian field of power spectrum k^-slope, unit variance."""
    k = np.hypot(np.fft.fftfreq(N)[:, None], np.fft.fftfreq(N)[None])
    k[0, 0] = 1.0
    amplitude = k ** (-slope / 2)
    amplitude[0, 0] = 0.0
    return standardised(np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * amplitude).real)


def pairs(first_seed, slope, transform):
    out = []
    for seed in range(first_seed, first_seed + DRAWS):
        rng = np.random.default_rng(seed)
        g1, g2 = gaussian(rng, slope), gaussian(rng, slope)
        out.append([transform(g1), transform(0.6 * g1 + 0.8 * g2)])
    return standardised(np.array(out))


def fields(repo):
    blob = subprocess.run(
        ["git", "-C", repo, "show", f"{BEFORE}:tests/reference/statistics_default_2d.npz"],
        capture_output=True, check=True,
    ).stdout
    with tempfile.NamedTemporaryFile(suffix=".npz") as file:
        file.write(blob)
        file.flush()
        with np.load(file.name) as stored:
            t1, t2 = (
                standardised(stored[f"turbulence.input.{k}"][0, 0]) for k in ("field", "ref_field")
            )
    return {
        "lognormal": pairs(0, 3.0, np.exp),
        "white noise": pairs(100, 0.0, lambda g: g),
        "turbulence": standardised(np.array([[t1, 0.6 * t1 + 0.8 * t2]])),
    }


def worker(inputs, output):
    """The cross S1 of one version of ESTEL, normalised by the field's own S2 (norm="self")."""
    import torch

    import estel

    torch.set_num_threads(2)
    print(estel.__file__)
    data = np.load(inputs)
    out = {}

    def cross_s1(x, dtype, standardize):
        estel.set_default_dtype(dtype)
        maps = estel.Data2D(x, pbc=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            operator = estel.STOperator(maps, J, L, standardize=standardize, compute_PS=False)
            grid = np.asarray(operator.apply(maps, norm="self").full_grid("S1"))
        return grid[:, 0, 1, :J]  # (draws, j, l), the wavelet scales

    for name in data.files:
        x = data[name]
        out[f"{name}|default"] = cross_s1(x, "float64", True)
        if name == "white noise":
            continue
        for which, scale in {"both": (1, 1), "one": (1, 0)}.items():
            grown = [
                x * np.where(np.array(scale)[None, :, None, None], a, 1.0) for a in [1.0, *FACTORS]
            ]
            for dtype in ("float64", "float32"):
                key = f"{name}|{which}|{dtype}"
                out[key] = np.array([cross_s1(y, dtype, False) for y in grown])
            if which == "both":
                key = f"{name}|{which}|standardize"
                out[key] = np.array([cross_s1(y, "float64", True) for y in grown])
    np.savez(output, **out)


def run(repo, commit, inputs, folder):
    source = folder / commit
    source.mkdir()
    archive = folder / f"{commit}.tar"
    subprocess.run(["git", "-C", repo, "archive", "-o", archive, commit, "src"], check=True)
    with tarfile.open(archive) as tar:
        tar.extractall(source, filter="data")
    output = folder / f"{commit}.npz"
    done = subprocess.run(
        [sys.executable, __file__, "--worker", inputs, output],
        env={**os.environ, "PYTHONPATH": str(source / "src")}, check=True, capture_output=True, text=True,
    )
    assert str(source.resolve()) in done.stdout or str(source) in done.stdout, done.stdout
    return dict(np.load(output))


def error(values):
    """For each factor and draw: max |S(a x) - S(x)| / max |S(x)| over scales and orientations."""
    base = values[0]
    size = np.abs(base).max((-2, -1))
    return np.abs(values[1:] - base).max((-2, -1)) / size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=".")
    parser.add_argument("--before", default=BEFORE)
    parser.add_argument("--after", default=AFTER)
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name).resolve()
        inputs = folder / "fields.npz"
        np.savez(inputs, **fields(options.repo))
        with ThreadPoolExecutor(2) as pool:  # the two versions side by side, a process each
            jobs = [
                pool.submit(run, options.repo, commit, inputs, folder)
                for commit in (options.before, options.after)
            ]
            before, after = (job.result() for job in jobs)

    numbers = {"before": options.before, "after": options.after, "factors": FACTORS.tolist()}
    for version, values in (("before", before), ("after", after)):
        for key, value in values.items():
            if value.ndim == 4:
                e = error(value)
                numbers[f"{version}|{key}"] = {
                    "median": np.median(e, 1).tolist(), "min": e.min(1).tolist(), "max": e.max(1).tolist(),
                }
    for name in ("lognormal", "white noise", "turbulence"):
        old, new = before[f"{name}|default"], after[f"{name}|default"]
        change = np.abs(new - old).max(-1) / np.abs(old).max(-1)  # (draws, j)
        numbers[f"change|{name}"] = {
            "median": np.median(change, 0).tolist(), "min": change.min(0).tolist(), "max": change.max(0).tolist(),
        }
    (HERE / "cross_s1_units.json").write_text(json.dumps(numbers, indent=1) + "\n")
    draw(numbers)


def draw(numbers):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, grid = "#191919", "#666666", "#e7e7e7"
    blue, orange, aqua = "#257de0", "#f47230", "#00b894"
    plt.rcParams.update({
        "font.size": 9.5, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": ink, "xtick.color": soft,
        "ytick.color": soft, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5,
        "axes.titlelocation": "left", "legend.frameon": False, "axes.grid": True, "grid.color": grid,
        "axes.axisbelow": True,
    })
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.7), width_ratios=(1.35, 1))
    a = np.array(numbers["factors"])
    floor = 1e-17

    def line(key, colour, label, **style):
        # a = 1 is the field itself, compared with itself: no point there.
        e = {k: np.where(a == 1, np.nan, np.maximum(v, floor)) for k, v in numbers[key].items()}
        left.plot(a, e["median"], color=colour, lw=2, label=label, **style)
        left.fill_between(a, e["min"], e["max"], color=colour, alpha=0.18, lw=0)

    line("before|lognormal|both|float64", orange, "before: ε = 10⁻⁸, float64")
    line("after|lognormal|both|float32", aqua, "after: ε relative to each map, float32")
    line("after|lognormal|both|float64", blue, "after: ε relative to each map, float64")
    line("before|lognormal|both|standardize", soft, "before, with standardize=True (the default)", ls=(0, (4, 3)))
    for version, colour in (("before", orange), ("after", blue)):
        e = np.maximum(numbers[f"{version}|turbulence|both|float64"]["median"], floor)
        kept = [i for i in range(0, len(a), 2) if a[i] != 1]
        left.plot(a[kept], e[kept], "o", mfc="white", mec=colour, ms=6, mew=1.5,
                  label="the turbulence maps, same colours" if version == "before" else None)
    left.set(xscale="log", yscale="log", ylim=(3e-17, 8), xlim=(a[0], a[-1]),
             xlabel="factor a multiplying both channels, a change of units (a = 1, unit variance: the reference)",
             ylabel="error of the normalised cross S1,\nmax |S(a x) − S(x)| / max |S(x)|")
    left.set_title("The normalised cross S1 should not depend on the units")
    left.legend(loc="upper right", fontsize=8.5, bbox_to_anchor=(1.0, 0.985))

    scales = np.arange(J)
    names = (("lognormal", blue, "o"), ("white noise", orange, "s"), ("turbulence", aqua, "D"))
    for i, (name, colour, marker) in enumerate(names):
        c = {k: np.array(v) for k, v in numbers[f"change|{name}"].items()}
        spread = np.array([c["median"] - c["min"], c["max"] - c["median"]])
        right.errorbar(scales + 0.16 * (i - 1), c["median"], yerr=spread, fmt=marker, color=colour, ms=7,
                       mec="white", elinewidth=1.5, label=name + (" (one map)" if name == "turbulence" else ""))
    right.axhline(8e-5, color=soft, lw=1)
    right.text(J - 0.55, 1.15e-4, "float32 tolerance of the reference values", ha="right", color=soft, fontsize=8.5)
    right.axhline(5e-14, color=soft, lw=1)
    right.text(J - 0.55, 7e-14, "float64 tolerance", ha="right", color=soft, fontsize=8.5)
    right.set(yscale="log", ylim=(1e-14, 1e-3), xlim=(-0.5, J - 0.5), xticks=scales,
              xlabel="scale j (0: the finest)", ylabel="change of the cross S1, before to after,\n"
              "max |ΔS| / max |S| over the orientations")
    right.set_title("On ordinary fields, default options: a tiny change")
    right.legend(loc="center left", bbox_to_anchor=(0.0, 0.36), fontsize=8.5)
    figure.text(0.008, 0.012, "2D, 64 × 64 pixels, periodic, J = 4, L = 4, two correlated channels. Lines and points: "
                "median of 16 draws; bands and bars: the smallest and the\nlargest. Left: norm=\"self\", standardize=False "
                "but for the dashed line.", color=soft, fontsize=8)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(HERE / "cross_s1_units.png", dpi=160)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main()
