"""The variance of a synthesis over that of its target, at 10, 30 and 100 iterations: would a warning at the end work?

    PYTHONPATH=<ESTEL>/src <python> chunk09_variance.py one CASE [CASE ...]      one map, one field, five seeds
    PYTHONPATH=<ESTEL>/src <python> chunk09_variance.py several                  three maps, `mean_field=True`
    <python> chunk09_variance.py table

Default call, PyTorch, float32, 64 x 64 (32 x 128 for the rectangle), one run of 100 iterations per seed, whose field is
read at each iteration in a checkpoint. "Inside": the power of the modes within 1/2 cycle per pixel but 0. "Total": every
mode but 0, `var` of the statistics. The loss per real term is read too (chunk 13, `intensive_losses`).
"""

import json
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))
AT, SEEDS = (10, 30, 100), range(5)
NAMES = {
    "gauss-0": "index 0", "gauss-2": "index 2", "gauss-4": "index 4", "lognormal-3": "exp of a Gaussian, index 3",
    "rectangle-2": "index 2, 32 × 128", "blobs": "smooth blobs", "peak": "peak", "break": "break",
    "lowband": "no small scales", "sinenoise": "sinusoid with noise",
}


def powers(x):
    f = np.hypot(*np.meshgrid(*(np.fft.fftfreq(n) for n in x.shape[-2:]), indexing="ij"))
    p = np.abs(np.fft.fft2(x)) ** 2
    return np.stack([p[..., (f > 0) & (f <= 0.5)].sum(-1), p[..., f > 0].sum(-1)], axis=-1)


def target_of(case, seed):
    import chunk09_limits as limits
    import chunk09_synthesis as synthesis

    if case in ("peak", "break", "lowband", "sinenoise"):
        return limits.target(case, seed)
    return synthesis.draw(case, np.random.default_rng(1000 + seed))


def run(maps, n_batch, seed):
    """The fields in the units of the targets at each iteration of AT, and the losses per term."""
    import estel
    from estel.synthesis import _checkpoints

    data = estel.Data2D(maps[:, None].astype("float32"), pbc=True)
    mu = maps.mean()
    sigma = np.sqrt(((maps - mu) ** 2).mean())  # one μ and one sigma for the batch (M-SYN-TARGET)
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = estel.synthesize_from_maps(data, n_batch=n_batch, seed=seed, checkpoint_every=10, checkpoint_dir=folder)
        fields = [_checkpoints.load(Path(folder) / f"checkpoint_{i:06d}.npz").field[:, 0].astype("float64") * sigma for i in AT]
    last = np.asarray(r.field, dtype="float64").reshape(fields[-1].shape)
    assert np.allclose(fields[-1], last - mu, atol=1e-3 * sigma), "a checkpoint is not the field in the units of the target"
    return fields, [float(r.intensive_losses[i - 1]) for i in AT]


def one(cases):
    for case in cases:
        rows = []
        for seed in SEEDS:
            x = target_of(case, seed)
            fields, losses = run(x[None], 1, seed)
            rows.append([[*(powers(u)[0] / powers(x)), loss] for u, loss in zip(fields, losses, strict=True)])
        (DATA / f"variance-{case}.json").write_text(json.dumps(rows))
        print(case, flush=True)


def several():
    out = {}
    for case in ("same", "amplitudes", "lognormal"):
        for n_batch in (1, 2, 8):
            singles, means = [], []
            for seed in range(3):
                kind = "lognormal-3" if case == "lognormal" else "gauss-2"
                maps = np.stack([target_of(kind, 10 * seed + i) for i in range(3)])
                maps = maps * (np.array([0.5, 1.5, 4.0])[:, None, None] if case == "amplitudes" else 1.0)
                reference = powers(maps - maps.mean(axis=(-2, -1), keepdims=True))[:, 0].mean()
                fields, _ = run(maps, n_batch, seed)
                singles.append([(powers(u)[:, 0] / reference).tolist() for u in fields])
                means.append([float(powers(u)[:, 0].mean() / reference) for u in fields])
            out[f"{case}, {n_batch} field(s)"] = (singles, means)
            print(case, n_batch, flush=True)
    (DATA / "variance-several.json").write_text(json.dumps(out))


def span(a):
    return f"{np.min(a):.2f} to {np.max(a):.2f}"


def table():
    print("| Target | " + " | ".join(f"inside, {i}" for i in AT) + " | " + " | ".join(f"total, {i}" for i in AT) + " | " + " | ".join(f"loss per term, {i}" for i in AT) + " |")
    print("| --- " * 10 + "|")
    for case, name in NAMES.items():
        a = np.array(json.loads((DATA / f"variance-{case}.json").read_text()))
        cells = [span(a[:, i, k]) for k in (0, 1) for i in range(3)] + [f"{a[:, i, 2].min():.1e} to {a[:, i, 2].max():.1e}" for i in range(3)]
        print(f"| {name} | " + " | ".join(cells) + " |")
    print("\n| Three maps | " + " | ".join(f"one field, {i}" for i in AT) + " | " + " | ".join(f"mean of the fields, {i}" for i in AT) + " |")
    print("| --- " * 7 + "|")
    for name, (singles, means) in json.loads((DATA / "variance-several.json").read_text()).items():
        print(f"| {name} | " + " | ".join(span(np.concatenate([s[i] for s in singles])) for i in range(3)) + " | " + " | ".join(span([m[i] for m in means]) for i in range(3)) + " |")


if __name__ == "__main__":
    if sys.argv[1] != "table":
        import torch

        torch.set_num_threads(1)
    {"one": lambda: one(sys.argv[2:]), "several": several, "table": table}[sys.argv[1]]()
