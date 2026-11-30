"""Parity case: ESTEL's default call on 2D data, computed by STL `master` (Part II, §14.2, §14.4,
§14.5; task T8.1; maths.md M-DEF, M-STD, M-ORDER, M-CHAN, M-PS-2D, M-NORM, M-RED-ISO,
M-RED-ANG, M-RED-SCALE, M-FLAT; OP-30, OP-37, OP-94, OP-120).

The other 2D cases compare ESTEL with STL at STL's defaults, ``standardize=False`` among them,
and no partial ``compute_cross_matrix`` of theirs keeps every diagonal entry. ESTEL's default call,
``STOperator(data).apply(data)``, standardises each map (``standardize=True``, OP-120), computes
the power spectrum on the standardised field (``compute_PS=True`` on 2D data, M-ORDER) and
normalises by the statistics themselves (``norm="self"``). This case computes that call with STL,
every option at ESTEL's default but the channel pairs of ``seeded``:

* J, L, the kernel size, the threshold of the masked downsampling, the bins and the range of the
  spectrum and its estimator are not passed: STL's defaults at `8eaf769` are ESTEL's (M-DEF):
  J = ⌊log2 min N⌋ - 2, L = 4, K = 5, τ = 0.33, n_b = max(4, round(3 (J - 1))), J_PS = J,
  J_min = 0, and the estimator chosen from ``pbc`` and the NaN of the field (§1.9). The case
  asserts the values STL takes.
* ``compute_PS=True`` and ``norm="store_ref"`` are passed to ``get_ST_op`` although they are
  STL's defaults, so that the case does not depend on them: ``store_ref`` is ESTEL's
  ``norm="self"``, ``load_ref`` its ``norm="ref"``.
* **The one argument that differs from STL's default** is ``standardize=True``, passed to each
  ``ST_Operator.apply``: STL's default is False, ESTEL's True (OP-120). ``norm_batch_mean`` stays
  at False (STL's default and ESTEL's ``ref_batch_mean=False``).
* The reductions take their default harmonics, ``to_angular_ft()`` and ``to_scale_ft()``: all L
  angular harmonics, J scale harmonics and dj = J, as ``reduce`` by default.

With ``norm="store_ref"`` the standardisation changes ``mean``, now 0, and, through the ε of
M-S1, the cross S1, and little else: the wavelets have zero mean, and the normalisation removes the
scale of the field. The ``load_ref`` statistics of the second input, standardised by its own mean
and standard deviation and normalised by the target's reference, change in every family: they
carry most of what this case compares of the standardisation.

For each configuration ``<config>``, runs STL's scattering operator with ``norm="store_ref"`` on a
target, then with ``norm="load_ref"`` on a second input, normalised by the target's reference;
then, on copies of the ``store_ref`` statistics, the reductions of ``ST_Statistics`` in STL's
order, as ``statistics_2d``: ``to_iso``; ``to_angular_ft`` without ``iso``; ``to_iso`` then
``to_angular_ft``; ``to_iso`` then ``to_scale_ft``; the three in a row; and the flat vectors, as
``statistics_ps_2d`` and ``statistics_2d``.

It stores, for each configuration:

* ``<config>_field`` and ``<config>_ref_field``: the target and the second input,
  ``(Nb, Nc, N, N)``;
* ``<config>_ps_method``: the estimator of the spectrum, as its index in ``METHODS``, ``(1,)``;
  ``<config>_ps_bins``: [J, J_PS, J_min, n_b], ``(4,)``;
* ``<config>_store_<family>`` and ``<config>_load_<family>`` for ``mean``, ``var``, ``S1`` to
  ``S4`` and ``PS``, normalised, in STL's full-grid shapes; ``<config>_store_mean_pre_std``,
  ``<config>_store_std_pre_std``, ``<config>_load_mean_pre_std`` and
  ``<config>_load_std_pre_std``: the mean and the standard deviation each map was standardised
  with, ``(Nb, Nc)`` (M-STD);
* ``<config>_var_ref``, ``<config>_s2_ref`` and ``<config>_ps_ref``: the reference the operator
  stored (``var_ref``, ``S2_ref_sqrt_chan_diag``, ``PS_ref_sqrt_chan_diag``);
* ``<config>_<reduction>_<family>`` for the reductions ``iso`` (S1 to S4), ``angular`` (S3, S4),
  ``iso_angular`` (S3, S4), ``iso_scale`` (S3, S4) and ``iso_angular_scale`` (S3, S4);
* ``<config>_vector`` (complex, ``to_flatten()``), ``<config>_vector_real`` (real,
  ``flatten_complex=True``), ``<config>_vector_batch_mean`` (complex, ``mean_along_batch=True``),
  ``<config>_load_vector`` (complex, of the ``load_ref`` statistics) and
  ``<config>_vector_reduced`` (real, of the statistics reduced by the three reductions in a row):
  the flat vectors, PS last (M-FLAT).

Two configurations, without missing pixels:

* ``seeded``: 32 x 32 (J = 3), periodic, two batch elements, three channels built as in
  ``statistics_2d`` with other seeds, and a partial ``compute_cross_matrix`` that keeps every
  diagonal entry, with the cross pairs (0, 2) and (1, 2) and without (0, 1), so that every
  channel has its auto statistics and ESTEL normalises them (M-CHAN): every other partial matrix
  of the fixtures leaves a channel without its diagonal entry, which ESTEL refuses to normalise
  (OP-30). The spectrum uses the estimator ``fft``.
* ``turbulence``: 64 x 64 (J = 4), open, one batch element and one channel: a crop of the
  turbulence maps of STL's ``data/test/Turb_6.npy`` (20 maps of 256 x 256, float64), the field
  of STL's tutorials, whose mean is about 20 and standard deviation about 0.25: the
  standardisation removes about 80 standard deviations. The target is the top left corner, rows
  and columns 0 to 63, of map 0; the second input the same corner of map 1. The full maps are
  periodic, a crop is not: ``pbc=False``. ESTEL's ``Data2D`` has no default ``pbc`` (it is a
  required argument), and STL's default ``pbc=None`` is refused by its padding, so both pass
  ``pbc=False``. The spectrum uses the estimator ``pbc_mask``. The file is read from the
  checkout of the `master` environment of the parity container, ``/opt/stl/master``
  (tools/stl_parity/Dockerfile), and checked against its SHA-256; the fixture stores the two
  crops, as every fixture stores its inputs, and is committed by the maintainer once STL's
  authors agree to their redistribution.

Runs in the parity container, with the interpreter of the `master` environment, through
`make parity-fixtures CASES=statistics_default_2d` (tools/stl_parity/make_fixtures.py). It imports
STL, never `estel`.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

STL_ENV = "master"
NDIM = 2
METHODS = ("fft", "pbc_mask", "nan_mask", "pbc_nan_mask")
STL_CHECKOUT = Path("/opt/stl") / STL_ENV
"""The checkout of STL `master` at `8eaf769` in the parity container (Dockerfile)."""
PARAMETERS: dict[str, Any] = {
    "methods": list(METHODS),
    "turbulence_file": {
        "path": "data/test/Turb_6.npy",
        "sha256": "81c0203bcd0d7eb64f71b93f3cc3f2d2a85023bc9f32698795f9bf5f14acb00e",
        "shape": [20, 256, 256],
    },
    "configs": {
        "seeded": {
            "N": 32, "Nb": 2, "Nc": 3, "pbc": True, "seed": 100, "ref_seed": 110,
            "cross_matrix": [[True, False, True], [False, True, True], [False, False, True]],
            "auto": "fft",
        },
        "turbulence": {
            "N": 64, "Nb": 1, "Nc": 1, "pbc": False, "map": 0, "ref_map": 1,
            "corner": [0, 0], "auto": "pbc_mask",
        },
    },
}  # fmt: skip
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4", "PS")
STANDARDIZATION = ("mean_pre_std", "std_pre_std")


def input_field(config: dict[str, Any], seed: int) -> NDArray[np.float64]:
    """Seeded Gaussian fields, ``(Nb, Nc, N, N)``, each channel correlated with the previous one
    so that the cross statistics are not small."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((config["Nb"], config["Nc"]) + (config["N"],) * NDIM)
    channels = [noise[:, 0]]
    for c in range(1, config["Nc"]):
        channels.append(0.6 * channels[-1] + 0.8 * noise[:, c])
    field: NDArray[np.float64] = np.stack(channels, axis=1) + 0.3
    return field


def turbulence_maps(path: Path) -> NDArray[np.float64]:
    """STL's turbulence maps, ``(20, 256, 256)``, after checking the file against its SHA-256."""
    spec = PARAMETERS["turbulence_file"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"{path} has SHA-256 {digest}, not {spec['sha256']}: not STL's file.")
    maps: NDArray[np.float64] = np.load(path, allow_pickle=False)
    if maps.dtype != np.float64 or list(maps.shape) != spec["shape"]:
        raise ValueError(f"{path} holds {maps.dtype} {maps.shape}, not float64 {spec['shape']}.")
    return maps


def turbulence_crop(
    maps: NDArray[np.float64], config: dict[str, Any], index: int
) -> NDArray[np.float64]:
    """The ``N x N`` crop of map ``index`` at the configuration's corner, ``(1, 1, N, N)``."""
    (r0, c0), n = config["corner"], config["N"]
    crop: NDArray[np.float64] = maps[index, r0 : r0 + n, c0 : c0 + n][None, None].copy()
    return crop


def inputs(config: dict[str, Any]) -> dict[str, NDArray[np.float64]]:
    """The target (``field``) and the second input (``ref_field``) of a configuration."""
    if "map" in config:
        maps = turbulence_maps(STL_CHECKOUT / PARAMETERS["turbulence_file"]["path"])
        return {
            "field": turbulence_crop(maps, config, config["map"]),
            "ref_field": turbulence_crop(maps, config, config["ref_map"]),
        }
    return {
        "field": input_field(config, config["seed"]),
        "ref_field": input_field(config, config["ref_seed"]),
    }


def _numpy(x: Any) -> NDArray[Any]:
    array: NDArray[Any] = x.detach().cpu().numpy()
    return array


def run() -> dict[str, NDArray[Any]]:
    """Run STL on ESTEL's default path for each configuration and return the results."""
    data_cls = importlib.import_module("STL_main.STL_2D_Kernel_Torch").STL_2D_Kernel_Torch
    out: dict[str, NDArray[Any]] = {}
    for name, config in PARAMETERS["configs"].items():
        fields = inputs(config)
        out.update({f"{name}_{key}": f for key, f in fields.items()})
        target = data_cls(array=torch.from_numpy(fields["field"].copy()), pbc=config["pbc"])
        other = data_cls(array=torch.from_numpy(fields["ref_field"].copy()), pbc=config["pbc"])
        operator = target.get_ST_op(norm="store_ref", compute_PS=True)
        n_scales = int(np.log2(config["N"])) - 2  # M-DEF
        assert n_scales == operator.J, f"{name}: STL's default J is {operator.J}"
        assert operator.L == 4, f"{name}: STL's default L is {operator.L}"
        assert (operator.CS_op.J, operator.CS_op.Jmin) == (n_scales, 0)
        method = operator.CS_op.spectrum_method
        assert method == config["auto"], f"{name}: STL chose {method}, not {config['auto']}"
        out[f"{name}_ps_method"] = np.asarray([METHODS.index(method)], dtype=np.float64)
        out[f"{name}_ps_bins"] = np.asarray(
            [operator.J, operator.CS_op.J, operator.CS_op.Jmin, operator.n_bins],
            dtype=np.float64,
        )
        matrix = config.get("cross_matrix")
        apply_kwargs: dict[str, Any] = {
            "standardize": True,  # ESTEL's default, not STL's (OP-120)
            "compute_cross_matrix": None if matrix is None else torch.tensor(matrix),
        }
        stored = operator.apply(target, norm="store_ref", **apply_kwargs)
        loaded = operator.apply(other, norm="load_ref", **apply_kwargs)
        out[f"{name}_var_ref"] = _numpy(operator.var_ref)
        out[f"{name}_s2_ref"] = _numpy(operator.S2_ref_sqrt_chan_diag)
        out[f"{name}_ps_ref"] = _numpy(operator.PS_ref_sqrt_chan_diag)
        for kind, stats in (("store", stored), ("load", loaded)):
            for family in FAMILIES + STANDARDIZATION:
                out[f"{name}_{kind}_{family}"] = _numpy(getattr(stats, family))

        iso = copy.deepcopy(stored).to_iso()
        angular = copy.deepcopy(stored).to_angular_ft()
        iso_angular = copy.deepcopy(stored).to_iso().to_angular_ft()
        iso_scale = copy.deepcopy(stored).to_iso().to_scale_ft()
        full = copy.deepcopy(stored).to_iso().to_angular_ft().to_scale_ft()
        for family in ("S1", "S2", "S3", "S4"):
            out[f"{name}_iso_{family}"] = _numpy(getattr(iso, family))
        for key, reduced in (
            ("angular", angular),
            ("iso_angular", iso_angular),
            ("iso_scale", iso_scale),
            ("iso_angular_scale", full),
        ):
            for family in ("S3", "S4"):
                out[f"{name}_{key}_{family}"] = _numpy(getattr(reduced, family))

        out[f"{name}_vector"] = _numpy(copy.deepcopy(stored).to_flatten())
        out[f"{name}_vector_real"] = _numpy(copy.deepcopy(stored).to_flatten(flatten_complex=True))
        out[f"{name}_vector_batch_mean"] = _numpy(
            copy.deepcopy(stored).to_flatten(mean_along_batch=True)
        )
        out[f"{name}_load_vector"] = _numpy(copy.deepcopy(loaded).to_flatten())
        out[f"{name}_vector_reduced"] = _numpy(full.to_flatten(flatten_complex=True))
    return out
