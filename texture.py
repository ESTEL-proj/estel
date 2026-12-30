"""Texture of the synthesised fields of chunk 13's figure: spectral index and kurtosis, beside the targets'."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from chunk13_entries import DATA, SEEDS, targets  # noqa: E402

N = 64
F = np.hypot(np.fft.fftfreq(N)[:, None], np.fft.fftfreq(N)[None, :])
RING = np.floor(F * N + 0.5).astype(int)


def index(x):
    p = np.abs(np.fft.fft2(x - x.mean())) ** 2
    k = np.arange(2, 25)
    return -np.polyfit(np.log(k), np.log([p[RING == i].mean() for i in k]), 1)[0]


def kurtosis(x):
    c = x - x.mean()
    return (c**4).mean() / (c**2).mean() ** 2 - 3


print("| Targets | Fields | Spectral index | Excess kurtosis |\n| --- | --- | --- | --- |")
for case in ("amplitudes", "means", "lognormal"):
    groups = {"targets": np.concatenate([targets(case, s)[:, 0] for s in SEEDS])}
    for version, entry in (("before", "maps"), ("before", "stats"), ("after", "maps"), ("after", "stats"), ("after", "old")):
        z = np.load(DATA / f"{version}-{case}.npz")
        groups[f"{version}, {entry}"] = np.concatenate([z[f"{entry}-field{s}"] for s in SEEDS])
    for name, fields in groups.items():
        a, b = (np.array([g(x.astype(float)) for x in fields]) for g in (index, kurtosis))
        print(f"| {case} | {name} | {a.mean():.2f} ± {a.std(ddof=1) / len(a) ** 0.5:.2f} | {b.mean():.2f} ± {b.std(ddof=1) / len(b) ** 0.5:.2f} |")
