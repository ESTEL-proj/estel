"""Where chunk 9 does not help, or does worse: targets whose spectrum is not a power law.

    PYTHONPATH=<ESTEL>/src <python> chunk09_limits.py measure VERSION MAX_ITER CASE [CASE ...]
    <python> chunk09_limits.py table

VERSION is "before" (chunk 8) or "after" (chunk 9), for the ESTEL on the path. Default call, PyTorch, float32,
64 x 64, three seeds, a new target for each; periodic Gaussian fields of the spectra below (f in cycles per
pixel), of unit variance, unless said:

- peak: f^-2, plus a peak 100 times higher at 4 periods per side, 0.15 wide in ln f;
- break: flat below 0.1, f^-5 above;      - knee, knee4: f^-2, f^-4 below 0.1, flat above;
- lowband: flat below 0.1, 0 above;
- band: flat between 4 and 6 periods per side, 0 elsewhere;      - sine: a plane wave, 4 periods per side;
- sinenoise: the same with a white noise of 1/70 of its standard deviation;
- white, blue: index 0 and -2;      - expwhite: the exponential of a white field;
- the same name with "+filtered": the target without its modes beyond 1/2 cycle per pixel, cut by the caller.

"white start" (after only): `init=` a white noise, so that only the variable of LF70 acts.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent / "data"
N, SEEDS = 64, range(3)
F = np.hypot(np.fft.fftfreq(N)[:, None], np.fft.fftfreq(N)[None, :])
SAFE = np.where(F > 0, F, 1.0)
AT = (10, 30, 100, 300, 1000)


def target(case, seed):
    name, _, filtered = case.partition("+")
    rng = np.random.default_rng(7000 + seed)
    if name.startswith("sine"):
        y, x = np.indices((N, N))
        out = np.sin(2 * np.pi * 4 * x / N + rng.uniform(0, 2 * np.pi))
        out = out + (0.01 * rng.standard_normal((N, N)) if name == "sinenoise" else 0)
    else:
        power = {
            "peak": SAFE**-2.0 + 100 * (4 / N) ** -2.0 * np.exp(-0.5 * (np.log(SAFE * N / 4) / 0.15) ** 2),
            "break": np.where(SAFE < 0.1, 1.0, (SAFE / 0.1) ** -5.0),
            "knee": np.where(SAFE < 0.1, (SAFE / 0.1) ** -2.0, 1.0),
            "knee4": np.where(SAFE < 0.1, (SAFE / 0.1) ** -4.0, 1.0),
            "lowband": (SAFE < 0.1).astype(float),
            "band": ((F * N >= 4) & (F * N <= 6)).astype(float),
            "white": np.ones_like(F),
            "expwhite": np.ones_like(F),
            "blue": SAFE**2.0,
        }[name]
        out = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * np.sqrt(np.where(F > 0, power, 0.0))).real
    out = (out - out.mean()) / out.std()
    out = np.exp(out) if name == "expwhite" else out
    return np.fft.ifft2(np.where(F <= 0.5, np.fft.fft2(out), 0)).real if filtered else out


def powers(x):
    p = np.abs(np.fft.fft2(x)) ** 2
    small = (F > 0.375) & (F <= 0.5)
    return np.array([p[F > 0].sum(), p[(F > 0) & (F <= 0.5)].sum(), p[small].sum()])


def measure(version, max_iter, cases):
    import torch

    import estel

    torch.set_num_threads(1)
    for case in cases:
        whole = case.partition("+")[0]
        out = {}
        for variant in ("default", "white start") if version == "after" and max_iter <= 100 else ("default",):
            for seed in SEEDS:
                x = target(case, seed)
                noise = np.random.default_rng(9000 + seed).standard_normal((N, N)).astype("float32")
                options = {} if variant == "default" else {"init": noise}
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        r = estel.synthesize_from_maps(x.astype("float32"), seed=seed, max_iter=max_iter, **options)
                    except RuntimeError as error:
                        out.setdefault(variant, []).append({"error": str(error)})
                        print(version, case, variant, seed, "RuntimeError", error, flush=True)
                        continue
                said = r.manifest.get("start", {})
                start = None
                if said.get("kind") == "power_law":
                    inside = (F > 0) & (F <= 0.5)
                    law = np.exp(said["log_amplitude"][0][0]) * SAFE ** -said["index"][0][0]
                    start = float(law[inside].sum() / N**2)
                out.setdefault(variant, []).append({
                    "losses": [float(v) for v in r.losses], "converged": bool(r.converged), "n_iter": r.n_iter,
                    # total, inside the disc, 3/8 to 1/2: over the same of the target as given
                    "powers": (powers(np.asarray(r.field, dtype="float64").reshape(N, N)) / powers(target(whole, seed))).tolist(),
                    "index": said["index"][0][0] if start is not None else None, "start variance": start,
                    "warnings": [str(w.message)[:200] for w in caught]})
                print(version, case, variant, seed, r.n_iter, f"{r.losses[-1]:.3g}", out[variant][-1]["powers"][1], start, flush=True)
        (HERE / f"limits-{version}-{max_iter}-{case}.json").write_text(json.dumps(out))


def table():
    print("| Target | Version | max_iter | " + " | ".join(f"Loss after {i}" for i in AT)
          + " | Variance, total | inside the disc | 3/8 to 1/2 | Index, start variance | Converged, warnings |")
    print("| --- " * (len(AT) + 8) + "|")
    for path in sorted(HERE.glob("limits-*.json"), key=lambda p: p.stem.split("-", 3)[3]):
        _, version, max_iter, case = path.stem.split("-", 3)
        for variant, runs in json.loads(path.read_text()).items():
            failed = sum("error" in r for r in runs)
            runs = [r for r in runs if "error" not in r]
            if not runs:
                print(f"| {case} | {version}, {variant} | {max_iter} | " + " | ".join(["RuntimeError"] * (len(AT) + 5)) + " |")
                continue

            def span(values):
                return f"{min(values):.3g} to {max(values):.3g}"

            losses = [span([r["losses"][min(i, len(r["losses"])) - 1] for r in runs]) if i <= int(max_iter) else "–" for i in AT]
            power = [span([r["powers"][k] for r in runs]) for k in range(3)]
            law = "–" if runs[0]["index"] is None else f"{span([r['index'] for r in runs])}; {span([r['start variance'] for r in runs])}"
            print(f"| {case} | {version}, {variant} | {max_iter} | " + " | ".join([*losses, *power, law])
                  + f" | {sum(r['converged'] for r in runs)}/{len(runs)}, {sum(len(r['warnings']) for r in runs)}" + (f"; {failed} failed" if failed else "") + " |")


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table()
    else:
        measure(sys.argv[2], int(sys.argv[3]), sys.argv[4:])
