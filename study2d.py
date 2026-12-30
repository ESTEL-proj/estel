"""2D, 1.0.0's rule (before) against the new one, on smooth fields; and one-block tensor products
against their geometry. python study2d.py [smooth|product]

smooth: Gaussian fields of spectrum k^-3, 128 x 128 pixels, J = 5, L = 4, periodic, 8 masks x 4 fields:
the relative RMS error of S1 and S2 per scale, and the share of valid pixels.
product: the new version only; the statistics of a product of one block against Data1D and Data2D,
relative to the S2 (S1) of the geometry, under scattered pixels.
"""

import subprocess
import sys
import tarfile
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = "."  # run from a clone of ESTEL that has fetched both commits
BEFORE, AFTER = "8893c7a297bb06f5dc017f3c99edf5c8d7173cce", "f35d5ee9fc884ea1b280fe3471fbe6014ff15305"
N, J, L, MASKS, FIELDS = 128, 5, 4, 8, 4


def gaussian(n, ndim, slope, index):
    rng = np.random.default_rng((53, ndim, index))
    k = np.sqrt(sum(f**2 for f in np.meshgrid(*[np.fft.fftfreq(n)] * ndim, indexing="ij")))
    amplitude = np.where(k == 0, 0, np.where(k == 0, 1, k) ** (-slope / 2))
    g = np.fft.ifftn(np.fft.fftn(rng.standard_normal((n,) * ndim)) * amplitude).real
    return g / g.std()


def smooth(output):
    import torch

    import estel

    torch.set_num_threads(2)
    estel.set_default_dtype("float64")
    estel.set_default_device("cpu")
    warnings.simplefilter("ignore")
    x = np.stack([gaussian(N, 2, 3, i) for i in range(MASKS * FIELDS)])[:, None]

    def run(field, mask):
        data = estel.Data2D(field, mask=mask, pbc=True)
        operator = estel.STOperator(data, J, L, standardize=False, compute_PS=False)
        found = operator.apply(data, norm="none")
        share = np.zeros(J + 1)
        for j, window in operator.plan.first_layer.items():
            share[j] = window.denominator / (N >> window.level) ** 2
        return share, {f: np.asarray(found.full_grid(f)).real[:, 0, 0] for f in ("S1", "S2")}

    _, complete = run(x, None)
    out = {f"complete|{f}": complete[f] for f in complete}
    for percent in (2, 5, 20):
        shares, got = [], {"S1": [], "S2": []}
        for m in range(MASKS):
            mask = np.random.default_rng((530, percent, m)).random((N, N)) < percent / 100
            part = slice(m * FIELDS, (m + 1) * FIELDS)
            try:
                share, masked = run(x[part], mask)
            except ValueError:
                share, masked = np.zeros(J + 1), {f: np.full_like(complete[f][part], np.nan) for f in got}
            shares.append(share)
            for f in got:
                got[f].append(masked[f] - complete[f][part])
        out[f"{percent}|valid"] = np.array(shares)
        for f in got:
            out[f"{percent}|{f}"] = np.array(got[f])
    np.savez(output, **out)


def product():
    import torch

    import estel

    torch.set_num_threads(4)
    estel.set_default_dtype("float64")
    estel.set_default_device("cpu")
    warnings.simplefilter("ignore")
    print("threshold in 1D:", repr(estel.Data1D._nan_threshold))
    for ndim, n, big_j, l, percents in ((1, 256, 5, 1, (1, 2, 5, 20)), (2, 64, 4, 4, (1, 2, 5))):
        block = {1: estel.Data1D, 2: estel.Data2D}[ndim]
        x = np.stack([gaussian(n, ndim, ndim, i) for i in range(16)])[:, None]
        for percent in percents:
            worst = {f: np.full(big_j + 1, np.nan) for f in ("S1", "S2")}
            typical = {f: [] for f in worst}
            for m in range(8):
                mask = np.random.default_rng((531, percent, m)).random((n,) * ndim) < percent / 100
                try:
                    data = block(x, mask=mask, pbc=True)
                    one = estel.STOperator(data, big_j, l, standardize=False, **({"compute_PS": False} if ndim == 2 else {})).apply(data, norm="none")
                    data = estel.DataTensorProd(x, [block], mask=mask, pbc=[True])
                    two = estel.STOperatorTensorProd(data, [big_j], [l], standardize=False).apply(data, norm="none")
                except ValueError as error:
                    print("refused", ndim, percent, m, str(error)[:70])
                    continue
                for f in worst:
                    a = np.asarray(one.full_grid(f)).real[:, 0, 0]
                    b = np.asarray(two.full_grid(f)).real[:, 0, 0].reshape(a.shape)
                    typical[f].append(np.abs(b / a - 1))
            for f in worst:
                if not typical[f]:
                    continue
                v = np.array(typical[f])
                rms = np.sqrt(np.nanmean(v**2, axis=(0, 1, 3)))
                top = np.nanmax(v, axis=(0, 1, 3))
                print(f"{ndim}D {percent} % {f} rms per scale {np.round(100 * rms, 2)} %  largest {np.round(100 * top, 1)} %")


def main():
    with tempfile.TemporaryDirectory() as name, ThreadPoolExecutor(2) as pool:
        folder = Path(name).resolve()

        def job(ref):
            archive = folder / f"{ref}.tar"
            subprocess.run(["git", "-C", REPO, "archive", "-o", archive, ref, "src"], check=True)
            with tarfile.open(archive) as tar:
                tar.extractall(folder / ref, filter="data")
            output = folder / f"{ref}.npz"
            subprocess.run([sys.executable, __file__, "--smooth", output], check=True, env={"PYTHONPATH": str(folder / ref / "src"), "HOME": str(folder), "TMPDIR": str(folder)})
            return dict(np.load(output))

        before, after = pool.map(job, (BEFORE, AFTER))
    for percent in (2, 5, 20):
        for name, v in (("before", before), ("after", after)):
            print(f"{percent} % valid {name}: {np.round(100 * v[f'{percent}|valid'].mean(0), 1)} %")
        for f in ("S1", "S2"):
            scale = before[f"complete|{f}"].mean(0)
            a, b = (v[f"{percent}|{f}"] / scale for v in (before, after))
            both = np.isfinite(a) & np.isfinite(b)
            for name, v in (("before", a), ("after", b)):
                square = np.where(both, np.where(both, v, 0) ** 2, 0).sum((0, 1, 3))
                print(f"{percent} % {f} {name}: RMS over the value, per scale (%)", np.round(100 * np.sqrt(square / np.maximum(both.sum((0, 1, 3)), 1)), 3))


if __name__ == "__main__":
    if sys.argv[1] == "--smooth":
        smooth(sys.argv[2])
    elif sys.argv[1] == "smooth":
        main()
    else:
        product()
