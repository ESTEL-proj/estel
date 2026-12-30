"""Whether the 2D target of a synthesis is pre-filtered (card LF59, "To decide"): what each choice gives.

    PYTHONPATH=<checkout with chunk 9>/src <python> chunk09_corners.py KIND [KIND ...]      one part
    <python> chunk09_corners.py table                                                       the table

Default syntheses (PyTorch, float32, 100 iterations, the spectrum in the loss) of 64 x 64 targets, six
seeds, a new target for each: Gaussian fields of spectrum f^(-index) and their exponentials. "as given":
ESTEL after chunk 9. "pre-filtered": the same call on the target without its modes beyond 1/2 cycle per
pixel, what ESTEL would do with the other answer. The power of the synthesis is divided by that of the target
as given: inside the disc, and between 3/8 and 1/2 cycle per pixel, its smallest scales. The exponential
target's skewness is read on the target limited to the disc, the only scales a synthesis has.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent / "data"
N, SEEDS = 64, range(6)
F = np.hypot(np.fft.fftfreq(N)[:, None], np.fft.fftfreq(N)[None, :])


def target(kind, seed):
    law, index = kind.split("-")
    rng = np.random.default_rng(2000 + seed)
    amplitude = np.where(F > 0, np.where(F > 0, F, 1.0) ** (-float(index) / 2), 0.0)
    x = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * amplitude).real
    x = (x - x.mean()) / x.std()
    return np.exp(x) if law == "exp" else x


def disc(x):
    return np.fft.ifft2(np.where(F <= 0.5, np.fft.fft2(x), 0)).real


def skewness(x):
    c = x - x.mean()
    return float((c**3).mean() / (c**2).mean() ** 1.5)


def measure(kind):
    import torch

    import estel

    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    out = {}
    for seed in SEEDS:
        x = target(kind, seed)
        p = np.abs(np.fft.fft2(x)) ** 2
        for choice, given in (("as given", x), ("pre-filtered", disc(x))):
            r = estel.synthesize_from_maps(given.astype("float32"), seed=seed)
            q = np.abs(np.fft.fft2(r.field.numpy().astype("float64").reshape(N, N))) ** 2
            inside, small = (F > 0) & (F <= 0.5), (F > 0.375) & (F <= 0.5)
            out.setdefault(choice, []).append(
                [q[inside].sum() / p[inside].sum(), q[small].sum() / p[small].sum(), float(r.losses[-1]),
                 skewness(r.field.numpy().reshape(N, N)) - skewness(disc(x))]
            )
        print(kind, seed, flush=True)
    HERE.mkdir(exist_ok=True)
    (HERE / f"corners-{kind}.json").write_text(json.dumps(out))


def table():
    print("| Target | Choice | Power inside the disc / target's | 3/8 to 1/2 cycle per pixel | Loss after 100 "
          "| Skewness, minus the target's |")
    print("| --- | --- | --- | --- | --- | --- |")
    for path in sorted(HERE.glob("corners-*.json")):
        for choice, rows in json.loads(path.read_text()).items():
            a = np.array(rows)
            mean, error = a.mean(axis=0), a.std(axis=0, ddof=1) / np.sqrt(len(a))
            cells = [f"{m:.3f} ± {e:.3f}" for m, e in zip(mean, error, strict=True)]
            print(f"| {path.stem[8:]} | {choice} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table()
    else:
        for name in sys.argv[1:]:
            measure(name)
