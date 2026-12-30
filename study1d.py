"""1D, the new rule with 0.5 (decided) against 0.33: error of a masked field against the same field
without mask, at one length N. python study1d.py N OUT.json

Three processes, periodic: the lognormal one of tests/consistency, Gaussian k^-1 and k^-2. Masks:
1, 5, 20 % of scattered pixels, and gaps of 3 to 15 pixels (5 per 256 pixels). 8 masks x 8 fields.
A cell: process, mask, family, scale (the last of the coefficient). "Clearly": the bootstrap over the
masks gives a ratio of the RMS errors above (below) 1 in 97.5 % of its draws.
"""

import json
import sys
import warnings

import numpy as np
import torch

import estel

torch.set_num_threads(2)
estel.set_default_dtype("float64")
estel.set_default_device("cpu")
warnings.simplefilter("ignore")
N, OUT = int(sys.argv[1]), sys.argv[2]
J, L, MASKS, FIELDS = 5, 1, 8, 8
FAMILIES = ("S1", "S2", "S3", "S4")
DECIDED = estel.Data1D._nan_threshold
assert abs(DECIDED - 0.5) < 1e-6


def field(process, index):
    rng = np.random.default_rng((52, 1, index))
    f = np.fft.fftfreq(N)
    if process == "lognormal":
        spectrum = 1 / ((1 / 64) ** 2 + f**2)
    else:
        spectrum = np.where(f == 0, 0, 1 / np.where(f == 0, 1, np.abs(f)) ** int(process[-1]))
    g = np.fft.ifft(np.fft.fft(rng.standard_normal(N)) * np.sqrt(spectrum / spectrum.mean())).real
    return np.exp(g / 2) if process == "lognormal" else g


def mask_of(kind, index):
    rng = np.random.default_rng((521, len(kind), int(kind.strip("%")) if "%" in kind else 0, index))
    if "%" in kind:
        return rng.random(N) < float(kind[:-1]) / 100
    missing = np.zeros(N, bool)
    for length in rng.integers(3, 16, 5 * N // 256):
        missing[(rng.integers(N) + np.arange(length)) % N] = True
    return missing


def statistics(x, mask):
    data = estel.Data1D(x, mask=mask, pbc=True)
    found = estel.STOperator(data, J, L, standardize=False).apply(data, norm="none")
    return {f: np.asarray(found.full_grid(f))[:, 0, 0] for f in FAMILIES}


def normalised(v, family, s2):
    s = np.sqrt(s2)
    if family == "S1":
        return v / s
    if family == "S2":
        return v / s2
    if family == "S3":
        return v / np.einsum("ab,cd->acbd", s, s)
    return v / np.einsum("ab,cd->acbd", s, s)[:, :, None, :, :, None]


rows = []
for process in ("lognormal", "gauss1", "gauss2"):
    x = np.stack([field(process, i) for i in range(MASKS * FIELDS)])[:, None]
    complete = statistics(x, None)
    s2 = complete["S2"].real.mean(0)
    for kind in ("1%", "5%", "20%", "gaps"):
        errors = {}
        for tau in (DECIDED, 0.33):
            estel.Data1D._nan_threshold = tau
            got = {f: [] for f in FAMILIES}
            for m in range(MASKS):
                part = slice(m * FIELDS, (m + 1) * FIELDS)
                try:
                    masked = statistics(x[part], mask_of(kind, m))
                except ValueError:
                    masked = {f: np.full_like(complete[f][part], np.nan) for f in FAMILIES}
                for f in FAMILIES:
                    got[f].append(masked[f] - complete[f][part])
            errors[tau] = {f: normalised(np.array(got[f]), f, s2) for f in FAMILIES}
        estel.Data1D._nan_threshold = DECIDED
        picks = np.random.default_rng(0).integers(0, MASKS, (1000, MASKS))
        for f in FAMILIES:
            axis = 2 + {"S1": 0, "S2": 0, "S3": 1, "S4": 2}[f]
            a, b = (np.moveaxis(errors[t][f], axis, 2).reshape(MASKS, FIELDS, J + 1, -1) for t in (DECIDED, 0.33))
            for j in range(J + 1):
                both = np.isfinite(a[:, :, j]) & np.isfinite(b[:, :, j])
                if both.sum() < 16:
                    continue
                sq = [np.where(both, np.abs(np.where(both, v[:, :, j], 0)) ** 2, 0).sum((1, 2)) for v in (a, b)]
                top, bottom = (s[picks].sum(1) for s in sq)
                ratio = np.sqrt(top[bottom > 0] / bottom[bottom > 0])
                row = {
                    "process": process, "mask": kind, "family": f, "scale": j,
                    "rms 0.5": float(np.sqrt(sq[0].sum() / both.sum())),
                    "rms 0.33": float(np.sqrt(sq[1].sum() / both.sum())),
                    "ratio": float(np.sqrt(sq[0].sum() / sq[1].sum())) if sq[1].sum() else 1.0,
                    "worse": bool(np.mean(ratio > 1) >= 0.975), "better": bool(np.mean(ratio < 1) >= 0.975),
                }
                if f in ("S1", "S2"):
                    row["bias 0.5"] = float(np.real(a[:, :, j][both]).mean())
                    row["bias 0.33"] = float(np.real(b[:, :, j][both]).mean())
                rows.append(row)
with open(OUT, "w") as out:
    json.dump(rows, out)
worse, better = [r for r in rows if r["worse"]], [r for r in rows if r["better"]]
print(f"N = {N}: {len(rows)} cells; 0.5 clearly worse in {len(worse)}, clearly better in {len(better)}")
for r in sorted(worse, key=lambda r: -r["ratio"])[:12]:
    print({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()})
print("bias of S1 and S2 at scale 1, per process and mask (0.5, 0.33):")
for r in rows:
    if r["scale"] == 1 and r["family"] in ("S1", "S2"):
        print(r["process"], r["mask"], r["family"], f"{r['bias 0.5']:+.4f} {r['bias 0.33']:+.4f}  rms {r['rms 0.5']:.4f} {r['rms 0.33']:.4f}")
