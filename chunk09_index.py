"""The index of the start and of the variable: the least-squares slope of ea1b268 against the median
of the slopes between neighbouring bins, or, from S2, between neighbouring scales; and the smaller of the two (ARMS=fit,smaller SEEDS=10-20).

The function that fits the index is replaced in this process only. SPEC = kind:N1xN2[:ps|s2[:J]]
chunk09_index.py static SPEC...      chunk09_index.py run OUT.jsonl MAX_ITER LO-HI SPEC...
"""
import json, os, shutil, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chunk09_start_common as C
import numpy as np
import estel
from estel.synthesis import _api, _checkpoints, _init

SEEDS = [int(s) for s in os.environ.get("SEEDS", "0-10").split("-")]
ARMS = os.environ.get("ARMS", "fit,median").split(",")
HERE = os.path.dirname(os.path.abspath(__file__))
FIT, FIT_S2 = _api.fit_index_2d, _api.fit_index_s2_2d


def median_ps(ps, bins):
    slopes = -np.diff(np.log(ps), axis=-1) / np.diff(bins.log_centers)
    return np.minimum(np.median(slopes, axis=-1), 4.0)


def median_s2(s2, gains):
    y, log_f = np.log(s2), np.log(gains.frequencies)
    low, high = np.full(y.shape[:-1], -4.0), np.full(y.shape[:-1], 4.0)
    for _ in range(50):
        mid = (low + high) / 2
        excess = y - np.log(np.matmul(np.exp(-mid[..., None] * log_f), gains.gains.T))
        redder = np.median(np.diff(excess, axis=-1), axis=-1) > 0
        low, high = np.where(redder, mid, low), np.where(redder, high, mid)
    return np.round((low + high) / 2, 13)


def smaller_ps(ps, bins):
    return np.minimum(FIT(ps, bins), median_ps(ps, bins))


def use(arm):
    _api.fit_index_2d = {"fit": FIT, "median": median_ps, "smaller": smaller_ps}[arm]
    _api.fit_index_s2_2d = median_s2 if arm == "median" else FIT_S2


def target(kind, seed, shape):
    if kind == "turb":
        with np.load(os.path.join(HERE, "code/tests/reference/statistics_default_2d.npz")) as z:
            return z["turbulence.input.field"][0, 0].astype(np.float64)
    return C.make_target(kind, seed, shape)


def parse(spec):
    kind, sh, *rest = spec.split(":")
    ps = not rest or rest[0] == "ps"
    return kind, tuple(int(s) for s in sh.split("x")), ps, ({"J": int(rest[1])} if len(rest) > 1 else {})


def static(specs):
    for spec in specs:
        kind, shape, ps, st = parse(spec)
        found = {"fit": [], "median": [], "smaller": []}
        for seed in ([0] if kind == "turb" else range(*SEEDS)):
            data, _ = _api._target_data(target(kind, seed, shape))
            b = C._registry.backend_named(data.backend)
            o = _api._maps_setup(b, data, (1, 1, *shape), True, ps, st).objective
            for arm in found:
                use(arm)
                found[arm].append(float(_api._power_law_2d(b, o).beta[0, 0]))
        print(spec, *(f"{a} {np.median(v):.2f} ({min(v):.2f} to {max(v):.2f})" for a, v in found.items()), sep=" | ")


def run(out, max_iter, seeds, specs):
    at = [i for i in (10, 30, 100, 300) if i <= max_iter]
    with open(out, "a") as fh:
        for spec in specs:
            kind, shape, ps, st = parse(spec)
            for seed in seeds:
                t = target(kind, seed, shape)
                vt = C.var_in_disc(C.standardise(t))
                for arm in ARMS:
                    use(arm)
                    data, _ = _api._target_data(t)
                    b = C._registry.backend_named(data.backend)
                    o = _api._maps_setup(b, data, (1, 1, *shape), True, ps, st).objective
                    beta = float(_api._power_law_2d(b, o).beta[0, 0])
                    if arm != ARMS[0] and beta == first["beta"]:  # the same start and variable
                        fh.write(json.dumps({**first, "arm": arm, "same": True}) + "\n")
                        continue
                    tmp = tempfile.mkdtemp(dir=os.path.join(HERE, "ckpt"))
                    t0 = time.time()
                    try:
                        res = estel.synthesize_from_maps(t, seed=seed, max_iter=max_iter, compute_PS=ps, st_kwargs=st,
                                                         checkpoint_every=10, checkpoint_dir=tmp)
                        losses, files = np.asarray(res.losses), sorted(os.listdir(tmp))
                        row = {"target": spec, "seed": seed, "arm": arm, "beta": res.manifest["start"]["index"][0][0],
                               "n_iter": len(losses), "time": time.time() - t0}
                        for i in at:
                            name = f"checkpoint_{i:06d}.npz"
                            u = _checkpoints.load(os.path.join(tmp, name if name in files else files[-1])).field
                            row[f"loss{i}"] = float(losses[min(i, len(losses)) - 1])
                            row[f"var{i}"] = C.var_in_disc(np.asarray(u)[0, 0].astype(np.float64)) / vt
                        first = row if arm == ARMS[0] else first
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                    finally:
                        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    if sys.argv[1] == "static":
        static(sys.argv[2:])
    else:
        lo, hi = (int(s) for s in sys.argv[4].split("-"))
        run(sys.argv[2], int(sys.argv[3]), range(lo, hi), sys.argv[5:])
        print("done")
