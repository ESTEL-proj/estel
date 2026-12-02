"""Parity case: the vanilla scattering statistics of STL `master` on 2D data with L = 2 (transfer
document, Part II, §14.2, §14.4; finding P2A-13 of the final review of step 1; maths.md M-WAV-2D,
OP-9, OP-22, OP-13).

``scattering_2d`` and ``statistics_2d`` compare ESTEL with STL at L = 4 only. With another L,
the 2D bank changes in three ways that tests at L = 4 cannot see: the steerable constant
c_L / c_4 that scales every kernel (M-WAV-2D), the angular power cos^(L-1) φ with the width
factor tuned for L = 4 alone (OP-9), and the orientations θ_l = π l / L + π / 2 (OP-22). L = 2 is
the smallest L that changes all three and still has two orientations, so that S3 and S4 keep their
orientation pairs (l2, l3) and triples (l1, l2, l3). Two configurations, the smallest that read
every coefficient: periodic, and open, where the borders of S3 and S4 are too large for the
coarsest level, 8 x 8 at J = 3, and are reduced as STL does (OP-13). One batch element and one
channel: the channel pairs do not depend on L, and ``scattering_2d`` covers them.

Runs STL's scattering operator (``ST_Operator.apply``) without normalisation and without spectrum
(``norm="vanilla"``, ``compute_PS=False``) on seeded fields, and stores, for each configuration
``<config>``:

* ``<config>_field``: the input, ``(Nb, Nc, N, N)``;
* ``<config>_<family>`` for ``mean``, ``var`` (``(Nb, Nc)``, float64) and ``S1``, ``S2``, ``S3``,
  ``S4`` (STL's full grids, complex128, NaN where STL computes no coefficient).

Runs in the parity container, with the interpreter of the `master` environment, through
`make parity-fixtures CASES=scattering_l2_2d` (tools/stl_parity/make_fixtures.py). It imports STL,
never `estel`.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

STL_ENV = "master"
PARAMETERS: dict[str, Any] = {
    "L": 2,
    "threshold": 0.33,
    "configs": {
        "periodic": {"shape": [32, 32], "J": 3, "Nb": 1, "Nc": 1, "pbc": True, "seed": 70},
        "open": {"shape": [32, 32], "J": 3, "Nb": 1, "Nc": 1, "pbc": False, "seed": 71},
    },
}
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")


def input_field(config: dict[str, Any]) -> NDArray[np.float64]:
    """A seeded Gaussian field, ``(Nb, Nc, *shape)``, with a nonzero mean."""
    rng = np.random.default_rng(config["seed"])
    noise = rng.standard_normal((config["Nb"], config["Nc"], *config["shape"]))
    field: NDArray[np.float64] = noise + 0.3
    return field


def run() -> dict[str, NDArray[Any]]:
    """Run STL's scattering operator on each configuration and return its statistics."""
    data_cls = importlib.import_module("STL_main.STL_2D_Kernel_Torch").STL_2D_Kernel_Torch
    out: dict[str, NDArray[Any]] = {}
    for name, config in PARAMETERS["configs"].items():
        field = input_field(config)
        out[f"{name}_field"] = field
        data = data_cls(array=torch.from_numpy(field.copy()), pbc=config["pbc"])
        operator = data.get_ST_op(
            J=config["J"],
            L=PARAMETERS["L"],
            norm="vanilla",
            compute_PS=False,
            downsample_nan_weight_threshold=PARAMETERS["threshold"],
        )
        stats = operator.apply(data, standardize=False)
        for family in FAMILIES:
            out[f"{name}_{family}"] = getattr(stats, family).detach().cpu().numpy()
    return out
