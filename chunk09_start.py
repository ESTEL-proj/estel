"""The start of a 2D synthesis: the lift of a5b75b1 against the rule "the target's variance, no lift".

Uses the study's common.py (copied beside this file). Nothing is changed in the package: the
amplitude of the law is replaced in this process only, so that each arm has the same white noise
and the filtered variable has the amplitude it would have if the rule were adopted.

rule.py static OUT.jsonl SPEC...                  amplitudes of the candidates, no synthesis
rule.py run OUT.jsonl MAX_ITER ARMS SEEDS SPEC... SPEC = kind:N1xN2[:nops]
"""

import json
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chunk09_start_common as C
import numpy as np

import estel
from estel.synthesis import _api, _checkpoints, _init

LAW, FIRST = _api._power_law_2d, _api._first_field
AT = (10, 30, 100, 300, 1000)
STATE = {"arm": "lift", "vt": None}


def candidates(backend, objective, law, vt):
    """ln A of each candidate, one row and one channel, for the index of ``law``."""
    data, ref = objective.template, objective.reference
    kept = _init.kept_modes_2d(backend, data)
    f = C.freq(kept.shape)
    safe = np.where(f > 0, f, 1.0)
    beta = float(law.beta[0, 0])
    unit = np.where(f > 0, safe**-beta, 0.0)
    n = kept.size

    def np64(x):
        return np.asarray(backend.to_numpy(x)).real.astype(np.float64)

    out = {"lift": float(law.log_amplitude[0, 0])}
    out["vt"] = float(np.log(vt / (unit[kept].sum() / n)))
    out["var"] = float(np.log(np64(ref.var)[0, 0] / (unit.sum() / n)))
    sigma = np64(ref.s2_sqrt)
    s2 = np.concatenate([(sigma[:, :, :-1] ** 2).mean(-1), sigma[:, :, -1:, 0] ** 2], -1)[0, 0]
    tables = objective.filters.wavelets
    kernels, smoothing = (
        np.asarray(backend.to_numpy(t)) for t in (tables._conv_tables(0), tables._down_tables(0))
    )
    g = _init.scale_gains_2d(kernels, smoothing, s2.size - 1, kept)
    m = g.gains @ g.frequencies**-beta
    out["s2sum"] = float(np.log(s2.sum() / m.sum()))
    out["s2mean"] = float(np.mean(np.log(s2 / m)))
    plan = objective.plan._spectrum_plan
    if plan is not None and ref.spectrum is not None:
        bins = plan.bins()
        ps = np64(ref.ps_sqrt)[0, 0] ** 2
        mb = _init.binned_unit_law_2d(bins, law.beta, kept)[0, 0]
        w = np.exp(2 * bins.log_centers)
        out["pssum"] = float(np.log((w * ps).sum() / (w * mb).sum()))
        out["psmean"] = float(np.mean(np.log(ps / mb)))
        out["mean"] = out["psmean"]
    else:
        out["mean"] = out["s2mean"]
    return out


def patched_law(backend, objective):
    law = LAW(backend, objective)
    arm = STATE["arm"].removesuffix("+scaled")
    if law is None or arm == "lift":
        return law
    a = candidates(backend, objective, law, STATE["vt"])[arm]
    return _init.PowerLaw(law.beta, np.full_like(law.log_amplitude, a))


def patched_first(backend, init, seed, objective, dtype):
    u, start = FIRST(backend, init, seed, objective, dtype)
    field = np.asarray(backend.to_numpy(u))[0, 0].astype(np.float64)
    STATE["v0"] = C.var_in_disc(field) / STATE["vt"]
    if STATE["arm"].endswith("+scaled"):
        u = u * float(STATE["v0"] ** -0.5)
    return u, start


_api._power_law_2d, _api._first_field = patched_law, patched_first


def parse(spec):
    kind, sh, *rest = spec.split(":")
    return kind, tuple(int(s) for s in sh.split("x")), {"compute_PS": False} if rest else {}


def static(out, specs):
    with open(out, "a") as fh:
        for spec in specs:
            kind, shape, options = parse(spec)
            for seed in range(10):
                t = C.make_target(kind, seed, shape)
                vt = C.var_in_disc(C.standardise(t))
                data, _ = _api._target_data(t)
                backend = C._registry.backend_named(data.backend)
                setup = _api._maps_setup(backend, data, (1, 1, *shape), True, not options, {})
                law = LAW(backend, setup.objective)
                c = candidates(backend, setup.objective, law, vt)
                row = {"target": spec, "seed": seed, "beta": float(law.beta[0, 0]), "vt": vt}
                fh.write(json.dumps({**row, "log_a": c}) + "\n")


def run(out, max_iter, arms, seeds, specs):
    at = [i for i in AT if i <= max_iter]
    with open(out, "a") as fh:
        for spec in specs:
            kind, shape, options = parse(spec)
            for seed in seeds:
                t = C.make_target(kind, seed, shape)
                vt = C.var_in_disc(C.standardise(t))
                for arm in arms:
                    STATE.update(arm=arm, vt=vt)
                    tmp = tempfile.mkdtemp(dir=os.path.join(C.HERE, "ckpt"))
                    t0 = time.time()
                    try:
                        res = estel.synthesize_from_maps(
                            t, seed=seed, max_iter=max_iter, checkpoint_every=10,
                            checkpoint_dir=tmp, **options,
                        )
                        losses = np.asarray(res.losses)
                        files = sorted(os.listdir(tmp))
                        row = {"target": spec, "seed": seed, "arm": arm, "v0": STATE["v0"],
                               "n_iter": len(losses), "time": time.time() - t0}
                        for it in at:
                            name = f"checkpoint_{it:06d}.npz"
                            name = name if name in files else files[-1]
                            u = np.asarray(_checkpoints.load(os.path.join(tmp, name)).field)[0, 0]
                            row[f"loss{it}"] = float(losses[min(it, len(losses)) - 1])
                            row[f"var{it}"] = C.var_in_disc(u.astype(np.float64)) / vt
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                    finally:
                        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    os.makedirs(os.path.join(C.HERE, "ckpt"), exist_ok=True)
    if sys.argv[1] == "static":
        static(sys.argv[2], sys.argv[3:])
    else:
        lo, hi = (int(s) for s in sys.argv[5].split("-"))
        run(sys.argv[2], int(sys.argv[3]), sys.argv[4].split(","), range(lo, hi), sys.argv[6:])
    print("done")
