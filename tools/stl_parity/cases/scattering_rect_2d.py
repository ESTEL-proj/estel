"""Parity case: the vanilla scattering statistics of STL `master` on rectangular 2D data (transfer
document, Part II, §14.2, §14.4; finding P2A-13 of the final review of step 1; maths.md M-DATA-2D,
M-DOWN, M-DOWN-MASK, M-MASK, M-BORDER, OP-13).

``scattering_2d`` and ``statistics_2d`` compare ESTEL with STL on square grids only, where the
two spatial axes cannot be told apart. A grid of 32 x 64 pixels, with the J = 3 and L = 4 of the
32 x 32 square cases, has two different axes: each downsampling halves each of them, the borders
are cut on each of them, and a border too large for the coarsest level, 8 x 16 at J = 3, is
reduced from the shorter axis, ⌊(min N - 1)/2⌋, and applied to both (M-BORDER, OP-13). Two
configurations. Periodic, with the default J, read from the shorter axis, ⌊log2 32⌋ - 2 = 3
(M-DEF): ``J`` is not passed to STL. Open, with missing values in a hole that is not centred, so
that the masks of M-MASK are downsampled along both axes (M-DOWN-MASK) and the border reduction
acts too. The hole is the only missing region: with a scatter of missing pixels as in
``scattering_2d``, every mean of S3 and S4 across two scales loses its last valid pixel (OP-3)
and is compared only as NaN; here every coefficient is compared on its value. One batch element
and one channel: the channel pairs do not depend on the shape, and ``scattering_2d`` covers
them.

Runs STL's scattering operator (``ST_Operator.apply``) without normalisation and without spectrum
(``norm="vanilla"``, ``compute_PS=False``) on seeded fields, and stores, for each configuration
``<config>``:

* ``<config>_field``: the input, ``(Nb, Nc, N1, N2)``, NaN at the missing pixels;
* ``<config>_mask``: the missing pixels, ``(N1, N2)``, float64 0/1 (absent without a mask);
* ``<config>_<family>`` for ``mean``, ``var`` (``(Nb, Nc)``, float64) and ``S1``, ``S2``, ``S3``,
  ``S4`` (STL's full grids, complex128, NaN where STL computes no coefficient).

The mask is passed to STL explicitly (``mask_full_res``), as in ``scattering_2d``. Runs in the
parity container, with the interpreter of the `master` environment, through
`make parity-fixtures CASES=scattering_rect_2d` (tools/stl_parity/make_fixtures.py). It imports
STL, never `estel`.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

STL_ENV = "master"
PARAMETERS: dict[str, Any] = {
    "L": 4,
    "threshold": 0.33,
    "masks": {
        "hole": {"seed": 3, "scatter_fraction": 0.0, "hole": [[9, 16], [37, 50]]},
    },
    "configs": {
        "periodic": {"shape": [32, 64], "Nb": 1, "Nc": 1, "pbc": True, "seed": 80},
        "masked_open": {
            "shape": [32, 64], "J": 3, "Nb": 1, "Nc": 1, "pbc": False, "seed": 81,
            "mask": "hole",
        },
    },
}  # fmt: skip
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")


def input_mask(shape: list[int], spec: dict[str, Any]) -> NDArray[np.bool_]:
    """The missing pixels (True = missing): a seeded scatter plus a rectangular hole."""
    rng = np.random.default_rng(spec["seed"])
    scatter = rng.random(tuple(shape)) < spec["scatter_fraction"]
    (r0, r1), (c0, c1) = spec["hole"]
    rows = (np.arange(shape[0]) >= r0) & (np.arange(shape[0]) < r1)
    cols = (np.arange(shape[1]) >= c0) & (np.arange(shape[1]) < c1)
    missing: NDArray[np.bool_] = scatter | (rows[:, None] & cols[None, :])
    return missing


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
        kwargs: dict[str, Any] = {} if "J" not in config else {"J": config["J"]}
        if "mask" in config:
            missing = input_mask(config["shape"], PARAMETERS["masks"][config["mask"]])
            field = np.where(missing, np.nan, field)
            kwargs["mask_full_res"] = data_cls(array=torch.from_numpy(missing))
            out[f"{name}_mask"] = missing.astype(np.float64)
        out[f"{name}_field"] = field
        data = data_cls(array=torch.from_numpy(field.copy()), pbc=config["pbc"])
        operator = data.get_ST_op(
            L=PARAMETERS["L"],
            norm="vanilla",
            compute_PS=False,
            downsample_nan_weight_threshold=PARAMETERS["threshold"],
            **kwargs,
        )
        stats = operator.apply(data, standardize=False)
        for family in FAMILIES:
            out[f"{name}_{family}"] = getattr(stats, family).detach().cpu().numpy()
    return out
