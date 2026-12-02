"""Parity case: ESTEL's default call on 2D data, computed by STL `master` (transfer document,
Part II, §14.2, §14.4; reference, Appendix B.5; task T8.1; maths.md M-DEF, M-STD, M-ORDER, M-CHAN,
M-PS-2D, M-NORM, M-RED-ISO, M-RED-ANG, M-RED-SCALE, M-FLAT; OP-30, OP-37, OP-94, OP-120).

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

Two configurations, without missing pixels, one open and one periodic, so that each estimator
of data without missing pixels is compared:

* ``seeded``: 32 x 32 (J = 3), open (``pbc=False``), two batch elements, three channels built as
  in ``statistics_2d`` with other seeds, and a partial ``compute_cross_matrix`` that keeps every
  diagonal entry, with the cross pairs (0, 2) and (1, 2) and without (0, 1), so that every
  channel has its auto statistics and ESTEL normalises them (M-CHAN): every other partial matrix
  of the fixtures leaves a channel without its diagonal entry, which ESTEL refuses to normalise
  (OP-30). Open data bring the border crops of M-BORDER, reduced at the coarsest level, 8 x 8
  (OP-13), and the estimator ``pbc_mask``.
* ``turbulence``: 64 x 64 (J = 4), periodic (``pbc=True``), one batch element and one channel:
  maps 0 (the target) and 1 (the second input) of STL's turbulence maps ``data/test/Turb_6.npy``
  (20 periodic maps of 256 x 256, float64), the field of STL's tutorials, each averaged over
  blocks of 4 x 4 pixels. The blocks tile the torus, so the averaged map is periodic too. Its mean
  is about 20 and its standard deviation about 0.24: the standardisation removes about 80
  standard deviations. The estimator is ``fft``.

**The averaging is reproducible bit for bit, on every machine.** Each block is summed in a fixed
order, its 16 pixels by row offset then column offset (``block_average``), each sum an
element-wise addition of two float64 arrays, rounded once by IEEE 754; the division by 16, a power
of 2, is exact. NumPy's reductions (``reshape(64, 4, 64, 4).mean(axis=(1, 3))``) are not used:
their order of summation is NumPy's choice, and it gives other bytes (up to 1.1e-14 apart here),
which could change with the machine or NumPy's version. Checked: two runs, and NumPy 2.4.6 on
arm64 and NumPy 1.20.3 on x86-64, give the same bytes. The case checks the SHA-256 of the file and
of the two averaged maps (``PARAMETERS["turbulence_file"]``), and fails on any other bytes. The
file is read from the checkout of the `master` environment of the parity container,
``/opt/stl/master`` (tools/stl_parity/Dockerfile); the fixture stores the two averaged maps, as
every fixture stores its inputs. Their redistribution in ESTEL's repository needs no other
agreement, since STL's authors are ESTEL's (the maintainer, 1 December 2026; transfer document, Part
IV, §22, row of 30 November 2026, "The licence of the code ported from STL").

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
        "block": 4,
        "averaged_sha256": {
            "0": "f4bf029d759dccff925fc45b40a28030db1950b98085b75d297786db589356e5",
            "1": "97c62f72219d042d5d50a024b1e4d763577df8e1f0f18d2438d7300369cd067b",
        },
    },
    "configs": {
        "seeded": {
            "N": 32, "Nb": 2, "Nc": 3, "pbc": False, "seed": 100, "ref_seed": 110,
            "cross_matrix": [[True, False, True], [False, True, True], [False, False, True]],
            "auto": "pbc_mask",
        },
        "turbulence": {
            "N": 64, "Nb": 1, "Nc": 1, "pbc": True, "map": 0, "ref_map": 1, "auto": "fft",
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


def block_average(image: NDArray[np.float64], block: int) -> NDArray[np.float64]:
    """``image`` averaged over ``block x block`` blocks, the same bytes on every machine: the
    pixels of each block summed in a fixed order, row offset then column offset, each sum one
    element-wise IEEE 754 addition, then divided by ``block**2``, exactly for a power of 2."""
    n1, n2 = image.shape[0] // block, image.shape[1] // block
    total = np.zeros((n1, n2), dtype=np.float64)
    for row in range(block):
        for col in range(block):
            total = total + image[row::block, col::block]
    averaged: NDArray[np.float64] = total / (block * block)
    return averaged


def turbulence_field(maps: NDArray[np.float64], index: int) -> NDArray[np.float64]:
    """Map ``index`` averaged over blocks, ``(1, 1, N, N)``, after checking its SHA-256."""
    spec = PARAMETERS["turbulence_file"]
    field = block_average(maps[index], spec["block"])[None, None]
    digest = hashlib.sha256(field.astype("<f8").tobytes()).hexdigest()
    expected = spec["averaged_sha256"][str(index)]
    if digest != expected:
        raise ValueError(f"map {index} averaged has SHA-256 {digest}, not {expected}.")
    return field


def inputs(config: dict[str, Any]) -> dict[str, NDArray[np.float64]]:
    """The target (``field``) and the second input (``ref_field``) of a configuration."""
    if "map" in config:
        maps = turbulence_maps(STL_CHECKOUT / PARAMETERS["turbulence_file"]["path"])
        return {
            "field": turbulence_field(maps, config["map"]),
            "ref_field": turbulence_field(maps, config["ref_map"]),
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
