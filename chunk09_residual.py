"""What leaves an excess on a target pre-filtered by the caller: chunk 9 with one piece undone at a time."""

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from chunk09_limits import powers, target  # noqa: E402

import torch  # noqa: E402

import estel  # noqa: E402
from estel.synthesis import _api, _loss  # noqa: E402

torch.set_num_threads(1)
warnings.simplefilter("ignore")
out_of_loss, preconditioning = _loss.weights_of, _api._preconditioning


def run(name, var, variable, white):
    weights = (lambda geometry: dict(_loss.WEIGHTS)) if var else out_of_loss
    _loss.weights_of = _api.weights_of = weights
    _api._preconditioning = preconditioning if variable else (lambda law: {"kind": "none"})
    rows = []
    for seed in range(6):
        x = target("white+filtered", seed)
        noise = np.random.default_rng(9000 + seed).standard_normal((64, 64)).astype("float32")
        r = estel.synthesize_from_maps(x.astype("float32"), seed=seed, **({"init": noise} if white else {}))
        rows.append(powers(np.asarray(r.field, dtype="float64").reshape(64, 64)) / powers(target("white", seed)))
    a = np.array(rows)
    print(f"{name}: inside the disc {a[:, 1].mean():.3f} ± {a[:, 1].std(ddof=1) / 6**0.5:.3f}, 3/8 to 1/2 {a[:, 2].mean():.3f} ± {a[:, 2].std(ddof=1) / 6**0.5:.3f}", flush=True)


run("chunk 9", False, True, False)
run("with var in the loss", True, True, False)
run("from a white start", False, True, True)
run("without the variable, white start", False, False, True)
run("with var, without the variable, white start", True, False, True)
