"""Slopes fitted on the default 1D spectrum of STOperator, against the true ones.

Open fields of 512 pixels cut from a periodic axis 8, 16 or 64 times longer, 300 draws; default J
and bins, standardize=True (the default), norm="none"; one least-squares line per field through
log PS against log bin_centers, every bin. Mean and standard deviation over the draws.
"""

import warnings

import numpy as np

import estel

N, DRAWS = 512, 300
warnings.simplefilter("ignore", UserWarning)


def fields(slope: float, factor: int, rng: np.random.Generator) -> np.ndarray:
    size = factor * N
    f = np.fft.rfftfreq(size)
    amplitude = np.zeros_like(f)
    amplitude[1:] = f[1:] ** (-slope / 2)
    white = np.fft.rfft(rng.standard_normal((DRAWS, size)), axis=1)
    return np.fft.irfft(white * amplitude, n=size, axis=1)[:, :N]


def mask(rng: np.random.Generator) -> np.ndarray:
    n = round(0.05 * N)
    out = np.zeros(N, dtype=bool)
    start = rng.integers(0, N - n)
    out[start : start + n] = True
    out[rng.choice(np.flatnonzero(~out), n, replace=False)] = True
    return out


def slope_of(x: np.ndarray, pbc: bool, missing: np.ndarray | None) -> tuple[np.ndarray, str]:
    data = estel.Data1D(x, mask=missing, pbc=pbc, leading_axis="batch")
    operator = estel.STOperator(data)
    stats = operator.apply(data, norm="none")
    ps = np.asarray(stats.full_grid("PS"))[:, 0, 0].real
    fitted = np.polyfit(np.log(stats.bin_centers), np.log(ps).T, 1)[0]
    return fitted, operator.plan.spectrum.method


for slope in (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
    row = [f"true {-slope:5.1f}:"]
    for name, factor, pbc, missing in (
        ("periodic", 1, True, False),
        ("open, 8 N", 8, False, False),
        ("open, 16 N", 16, False, False),
        ("open, 64 N", 64, False, False),
        ("open 16 N, read with pbc=True", 16, True, False),
        ("periodic, 10 % missing", 1, True, True),
        ("open 16 N, 10 % missing", 16, False, True),
    ):
        rng = np.random.default_rng([31, int(10 * slope), factor, int(missing)])
        x = fields(slope, factor, rng)
        if missing:
            found = np.concatenate([slope_of(part, pbc, mask(rng))[0] for part in np.split(x, 10)])
        else:
            found = slope_of(x, pbc, None)[0]
        row.append(f"{name} {found.mean():+.2f} ± {found.std(ddof=1):.2f};")
    print(" ".join(row), flush=True)
