"""The consistency test in 1D under the decided rule (0.5 + 1e-9), with the engine: the process, the
paired z and the quarter rule of tests/consistency, periodic, J = 5, L = 1 (2 on request), 64 draws,
N = 128 and 256, four masks, three seeds. Largest |z| per band; the terms beyond 6.1; the valid shares.
"""

import warnings

import numpy as np
import torch

import estel

torch.set_num_threads(4)
estel.set_default_dtype("float64")
estel.set_default_device("cpu")
warnings.simplefilter("ignore")
J, DRAWS, K0, SIGMA = 5, 64, 1 / 64, 0.5
print("tau in 1D:", repr(estel.Data1D._nan_threshold))


def draw(n, seed, i):
    rng = np.random.default_rng((seed, n, i))
    f = np.fft.fftfreq(n)
    s = 1 / (K0**2 + f**2)
    g = np.fft.ifft(np.fft.fft(rng.standard_normal(n)) * np.sqrt(s / s.mean())).real
    return (np.exp(SIGMA * g) - np.exp(SIGMA**2 / 2)) / np.sqrt((np.exp(SIGMA**2) - 1) * np.exp(SIGMA**2))


def mask_of(kind, n, seed):
    rng = np.random.default_rng((seed, n, 9))
    m = np.zeros(n, bool)
    if kind == "holes":  # five, 10 % of the pixels
        for side in (round(s * n * 0.103 / 328) for s in (112, 88, 64, 40, 24)):
            while True:
                i = int(rng.integers(0, n - side + 1))
                if not m[i : i + side].any():
                    m[i : i + side] = True
                    break
    elif kind == "strips":
        p, w = 3, 1
        while p < n - 3:
            m[p : p + w] = True
            p += 20 * w + int(rng.integers(0, 8))
            w = w % 3 + 1
    else:
        m = rng.random(n) < float(kind) / 100
    return m


for L in (1, 2):
    for n in (256, 128):
        for seed in (0, 1, 2):
            x = np.stack([draw(n, seed, i) for i in range(DRAWS)])[:, None]

            def run(mask):
                data = estel.Data1D(x, mask=mask, pbc=True)
                operator = estel.STOperator(data, J, L, standardize=False)
                found = operator.apply(data, norm="none")
                plan, keep = operator.plan, {}
                first, s3, s4 = (np.zeros((J + 1,) * a) for a in (1, 2, 3))
                for j, w in plan.first_layer.items():
                    first[j] = w.denominator / (n >> w.level)
                for k, w in plan.s3.items():
                    s3[k] = w.denominator / (n >> w.level)
                for k, w in plan.s4.items():
                    s4[k] = w.denominator / (n >> w.level)
                keep = {"S1": first, "S2": first, "S3": s3, "S4": s4}
                return {f: np.asarray(found.full_grid(f))[:, 0, 0] for f in keep}, keep

            complete, _ = run(None)
            for kind in ("holes", "strips", "20", "2"):
                got, keep = run(mask_of(kind, n, seed))
                top, beyond, count = {"wavelet": 0.0, "low-pass": 0.0}, [], 0
                for f in got:
                    kept = keep[f].reshape(keep[f].shape + (1,) * (got[f].ndim - 1 - keep[f].ndim))
                    for part in (np.real, np.imag):
                        d = part(got[f]) - part(complete[f])
                        gap, error = d.mean(0), d.std(0, ddof=1) / np.sqrt(DRAWS)
                        fine = np.broadcast_to(kept >= 0.25, gap.shape) & np.isfinite(gap) & (error > 0)
                        z = np.divide(gap, error, out=np.zeros(gap.shape), where=fine)
                        count += fine.sum()
                        for index in np.argwhere(fine):
                            index = tuple(int(i) for i in index)
                            band = "low-pass" if index[keep[f].ndim - 1] == J else "wavelet"
                            top[band] = max(top[band], abs(z[index]))
                            if abs(z[index]) > 6.1:
                                value = part(complete[f]).mean(0)[index]
                                beyond.append((f, index, round(float(z[index]), 2), f"{100 * gap[index] / value:+.0f} %"))
                shares = np.round(100 * keep["S1"], 0)
                print(f"L={L} N={n} seed={seed} {kind:>6}: wavelet {top['wavelet']:.2f} low-pass {top['low-pass']:.2f} compared {count} valid {shares} {beyond}")
