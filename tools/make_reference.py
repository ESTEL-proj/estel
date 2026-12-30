"""Write the reference values of ESTEL, ``tests/reference/<case>.npz`` and their
``MANIFEST.sha256`` (reference, §5.1 to §5.3 and Appendix B.5; task T8.1).

A maintainer runs it, never an agent (``tests/reference/AGENTS.md``): the files it writes are
protected, and a change of their values needs a bump of ``STATISTICS_REFERENCE``::

    uv run python tools/make_reference.py [--out DIR] [case ...]

Without ``--out`` it writes ``tests/reference/``; without cases, every case of ``CASES``. It
prints each file it writes, its size and the total, and rewrites the manifest from the
reference files of the directory (``check_reference_manifest.manifest_text``).

**The synthesis references** (card W2; reference, §5.1) are the exception to the oracle:
syntheses have none, so their references come from ESTEL itself, one run on each backend, on CPU,
in float64. Their cases are those of ``tools/synthesis_reference.py`` (``SYNTHESIS_CASES``
here), which says what each stores; a case is written only when it is named, to the subdirectory
``synthesis/`` of the directory, with a manifest of its own, since their counter is
``SYNTHESIS_REFERENCE``::

    uv run python tools/make_reference.py synthesis_2d synthesis_healpix

Before it, a maintainer puts noise on the new syntheses, and a configuration that it moves beyond
its tolerance takes another seed (``docs/policy/TOLERANCES.md``, "A synthesis whose path rounding
chooses"). The synthesis references are not written by default: their last bits depend on the
machine and on the versions of the dependencies, so a file written again elsewhere differs,
within the tolerances of its tests, and a changed file needs a bump of its counter. The rest of
this docstring is about the reference values of the oracle.

**Inputs.** The cases are the STL parity cases that produce statistics (``tools/stl_parity/
cases/``), listed in ``CASES``. The inputs of each are rebuilt from its definition, with its own
functions, parameters and seeds, in the order of its ``run()``; where its parity fixture exists
(``tests/parity/fixtures/``), they must equal the stored inputs bit for bit, or nothing is
written (``check_inputs``), and the reference takes the fixture's fields, those STL saw. The
inputs of ``spectrum_2d`` are built with an FFT, whose last bits depend on the platform: they
must equal the fixture's within ``FFT_ROUNDING`` (``Case.fft_inputs``). The turbulence maps of
``statistics_default_2d`` come from a file of STL that ESTEL's repository does not hold: they are
read from the parity fixture, checked against the SHA-256 the case records (``checked_field``).
The inputs are stored with the values, since the parity fixtures retire after 1.0.0 (reference,
§5.1). STL is never imported: a case imports it in ``run()`` only, never called here.

**Values.** The oracle ``estel._spec`` computes every value, in float64, never ESTEL (reference,
§4.2). Each configuration names the runs ESTEL's tests repeat (``RUNS``): ``raw``, the statistics
without normalisation (``norm="none"``); ``self`` and ``ref``, normalised by the target's own
reference and the second field by it (``norm="self"``, ``"ref"``); the five chains of reductions
of ``self``; the flat vectors (``to_vector``); ``raw_ref``, the second field without
normalisation; ``spectrum_<method>``, the power spectrum alone with one estimator.

**Normalisation (§5.2).** Each configuration has one reference, the reference of M-NORM of its
target field (``var``, ``sigma`` and, with the spectrum, ``sigma_PS``; of the auto spectra
alone for a spectrum without scattering), stored as reference values themselves. Every value is
stored normalised: divided by that reference as M-NORM divides (``normalize``), ``mean`` and the
moments removed by ``standardize`` excepted. A ``cross_matrix`` that leaves a channel without its
auto statistics has no reference (OP-30): its reference is that of the auto statistics of every
channel, computed with the diagonal alone, and its runs are ``raw`` and ``raw_ref``.

**Format.** An uncompressed ``.npz`` whose bytes depend on its arrays only: ``parameters``, the
JSON (UTF-8 bytes, uint8) of the case, its source and, per configuration, what ESTEL and the
oracle are given; per configuration ``<config>.input.<name>`` (``field``, ``ref_field``, ``mask``
as bool), ``<config>.reference.<name>``, and the values ``<config>.<run>.<family>`` packed as
the tensor-product fixtures are: the values that are not NaN in row-major order, ``<key>.shape``
(int64) and ``<key>.mask`` (the non-NaN positions packed with ``np.packbits``); ``read`` and
``unpack`` read them back.

**Adding a case.** One entry of ``CASES``: its build function, by the kind of its runs (an
existing one when the case builds its inputs as an existing case does: ``_statistics`` for a
case of ``statistics_2d``'s ``input_field(config, seed)`` and ``input_mask(N, spec)``, with
``options={"compute_PS": True}`` for the spectrum), the geometry, and its configurations; then a
maintainer generates its file. ``tests/reference/test_reference.py`` runs every configuration of
the table, in the full tier unless its ``FAST`` names it.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import sys
import time
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import NDArray

import synthesis_reference
from check_reference_manifest import DIRECTORY, MANIFEST, manifest_text
from estel._spec import cartesian, common, healpix, spectra, tensor_prod
from version_impact import COUNTERS

REPO = Path(__file__).resolve().parents[1]
CASES_DIR = REPO / "tools" / "stl_parity" / "cases"
FIXTURES = REPO / "tests" / "parity" / "fixtures"
OUT = REPO / "tests" / "reference"
SYNTHESIS_CASES = synthesis_reference.CASES
"""The cases of the synthesis references (card W2), written to ``synthesis/`` when named."""
SYNTHESIS = synthesis_reference.SUBDIRECTORY
SYNTHESIS_DIRECTORY = COUNTERS["SYNTHESIS_REFERENCE"]
"""The repository path of the synthesis references, the directory of their counter:
``DIRECTORY`` and ``SYNTHESIS`` (``tests/tools/test_make_reference.py`` checks it)."""
FORMAT = 1
FFT_ROUNDING = 1e-14
"""How far the inputs of a case built with an FFT may differ from its parity fixture, relative
to their largest value: NumPy's FFT rounds differently on another platform (1.3e-15 measured on
Apple silicon against the parity container, both NumPy 2.4.6)."""
# A fixed timestamp for every member of the archive, so that the bytes depend on the arrays only.
ZIP_DATE = (1980, 1, 1, 0, 0, 0)
NDIM = {"2d": 2, "1d": 1}
BLOCK_AXES = {"2D": 2, "1D": 1}
METHODS = spectra.METHODS_2D
FAMILIES = common.FAMILIES
STANDARDIZATION = ("mean_pre_std", "std_pre_std")
REDUCTIONS = ("iso", "angular", "iso_angular", "iso_scale", "iso_angular_scale")
REDUCED = {"iso": ("S1", "S2", "S3", "S4")} | {r: ("S3", "S4") for r in REDUCTIONS[1:]}
"""The families each chain of reductions changes, those its runs store."""
RUNS = ("raw", "raw_ref", "self", "ref", *REDUCTIONS, "vector")
"""The runs of a configuration, besides ``spectrum_<method>``; ``vector`` stores the vectors of
``self`` and, with reductions, of ``iso_angular_scale``."""
Array = NDArray[Any]
Statistics = dict[str, Any]


@dataclass
class Configuration:
    """One configuration of a reference file: what ESTEL and the oracle are given (JSON), the
    inputs (``field``, ``ref_field``, ``mask``), and the key of each field in the parity
    fixture of its case."""

    name: str
    parameters: dict[str, Any]
    inputs: dict[str, Array]
    sources: dict[str, str] = field(default_factory=dict)


@dataclass
class Built:
    """A case rebuilt: its inputs keyed as its parity fixture stores them, its parameters, and
    its configurations."""

    inputs: dict[str, Array]
    parameters: dict[str, Any]
    configurations: list[Configuration] = field(default_factory=list)


Builder = Callable[[ModuleType, "Case"], Built]


@dataclass(frozen=True)
class Case:
    """A case of the reference values: the function that rebuilds it, its geometry, the
    configurations it stores (in order), those of the parity case it leaves out and why,
    options of its kind, and whether its inputs are built with an FFT (``fft_inputs``), whose
    last bits depend on the platform (``check_inputs``)."""

    build: Builder
    geometry: str
    configs: tuple[str, ...]
    excluded: Mapping[str, str] = field(default_factory=dict)
    options: Mapping[str, Any] = field(default_factory=dict)
    fft_inputs: bool = False


# ---------------------------------------------------------------------- the cases


@functools.cache
def load_case(name: str) -> ModuleType:
    """The parity case ``name`` of ``tools/stl_parity/cases/``, imported by its path."""
    path = CASES_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"stl_parity_case_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import the case script {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _matrix(config: Mapping[str, Any]) -> list[list[bool]] | None:
    matrix = config.get("cross_matrix")
    return None if matrix is None else [[bool(v) for v in row] for row in matrix]


def has_diagonal(matrix: Any) -> bool:
    """Whether every channel of ``cross_matrix`` has its auto statistics (M-CHAN, OP-30)."""
    return matrix is None or bool(np.diag(np.asarray(matrix, dtype=bool)).all())


def _runs(matrix: Any, reductions: bool) -> list[str]:
    """The runs of a configuration of two fields: ``self`` and ``ref`` (and the reductions and
    the vectors), or ``raw`` and ``raw_ref`` where the cross_matrix has no reference."""
    if not has_diagonal(matrix):
        return ["raw", "raw_ref"]
    return ["self", "ref", *(REDUCTIONS if reductions else ()), "vector"]


def _configs(module: ModuleType, case: Case) -> dict[str, dict[str, Any]]:
    """The configurations of the parity case that the reference keeps, after checking that
    each one is kept or excluded, so that a new configuration is not left out silently."""
    configs: dict[str, dict[str, Any]] = module.PARAMETERS["configs"]
    unknown = sorted(set(case.excluded) - set(configs))
    if unknown:
        raise ValueError(f"CASES excludes {unknown}, which the parity case does not define.")
    return {name: config for name, config in configs.items() if name not in case.excluded}


def _scattering(module: ModuleType, case: Case) -> Built:
    """The vanilla scattering cases (``scattering_2d``, ``_l2_2d``, ``_rect_2d``, ``_1d``): one
    field per configuration, its mask a seeded scatter and hole, runs ``raw``."""
    parameters = module.PARAMETERS
    built = Built({}, parameters)
    for name, config in _configs(module, case).items():
        field_ = module.input_field(config)
        inputs: dict[str, Array] = {}
        if "mask" in config:
            size = config["N"] if "N" in config else config["shape"]
            missing = module.input_mask(size, parameters["masks"][config["mask"]])
            field_ = np.where(missing, np.nan, field_)
            built.inputs[f"{name}_mask"] = missing.astype(np.float64)
            inputs["mask"] = np.asarray(missing, dtype=bool)
        built.inputs[f"{name}_field"] = field_
        inputs["field"] = field_
        sources = {"field": f"{name}_field"}
        settings = {
            "geometry": case.geometry,
            "pbc": config["pbc"],
            "J": config.get("J"),
            "L": config.get("L", parameters["L"]),
            "standardize": config.get("standardize", False),
            "cross_matrix": _matrix(config),
            "compute_PS": False,
            "ref_batch_mean": False,
            "runs": ["raw"],
        }
        built.configurations.append(Configuration(name, settings, inputs, sources))
    return built


def _fields_cartesian(
    module: ModuleType, config: Mapping[str, Any]
) -> tuple[dict[str, Array], Array | None]:
    fields = {key: module.input_field(config, config[seed]) for key, seed in _SEEDS.items()}
    if "mask" not in config:
        return fields, None
    missing = module.input_mask(config["N"], module.PARAMETERS["masks"][config["mask"]])
    return {key: np.where(missing, np.nan, f) for key, f in fields.items()}, missing


def _fields_healpix(
    module: ModuleType, config: Mapping[str, Any]
) -> tuple[dict[str, Array], Array | None]:
    if module.grid(config) is not None:
        raise ValueError(
            "a partial sky is compared with the oracle only (OP-110): exclude it in CASES."
        )
    n_pix = 12 * config["nside"] ** 2
    fields = {key: module.input_field(config, n_pix, config[seed]) for key, seed in _SEEDS.items()}
    if "mask" not in config:
        return fields, None
    missing = module.input_mask(config["nside"], None, module.PARAMETERS["masks"][config["mask"]])
    return {key: np.where(missing, np.nan, f) for key, f in fields.items()}, missing


_SEEDS = {"field": "seed", "ref_field": "ref_seed"}


def _statistics(module: ModuleType, case: Case) -> Built:
    """The normalised statistics (``statistics_2d``, ``_1d``, ``_ps_2d``, ``_healpix``): a target
    and a second field per configuration, with the same mask; runs ``self``, ``ref``, the
    reductions where the configuration gives their harmonics, and the vectors."""
    parameters = module.PARAMETERS
    built = Built({}, parameters)
    fields_of = _fields_healpix if case.geometry == "healpix" else _fields_cartesian
    compute_ps = bool(case.options.get("compute_PS", False))
    for name, config in _configs(module, case).items():
        fields, missing = fields_of(module, config)
        inputs = dict(fields)
        if missing is not None:
            built.inputs[f"{name}_mask"] = missing.astype(np.float64)
            inputs["mask"] = np.asarray(missing, dtype=bool)
        built.inputs.update({f"{name}_{key}": f for key, f in fields.items()})
        sources = {key: f"{name}_{key}" for key in fields}
        matrix = _matrix(config)
        reductions = "harmonics_angle" in config
        settings: dict[str, Any] = {
            "geometry": case.geometry,
            "pbc": config.get("pbc"),
            "J": config.get("J"),
            "L": config.get("L", parameters["L"]),
            "standardize": config.get("standardize", False),
            "cross_matrix": matrix,
            "ref_batch_mean": config["norm_batch_mean"],
            "runs": _runs(matrix, reductions),
        }
        if case.geometry == "healpix":
            settings["nside"] = config["nside"]
        if case.geometry == "2d":
            settings["compute_PS"] = compute_ps
        if compute_ps:
            settings["spectrum"] = {
                "Jmin": config.get("Jmin", 0),
                "n_bins": config.get("n_bins"),
                "method": config.get("spectrum_method", "auto"),
            }
        if reductions:
            settings["reductions"] = {
                "angular_harmonics": config["harmonics_angle"],
                "scale_harmonics": config["harmonics_scale"],
                "dj": config["dj"],
            }
        built.configurations.append(Configuration(name, settings, inputs, sources))
    return built


def checked_field(
    name: str, key: str, digest: str, fixtures: Path = FIXTURES
) -> NDArray[np.float64]:
    """The input ``key`` of the parity fixture of case ``name``, after checking the SHA-256 of
    its float64 bytes against ``digest``, which the case records: an input built from a file
    that ESTEL's repository does not hold, whose fixture is then its only source."""
    path = fixtures / f"{name}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist: {key} is read from it, since its source file is not in "
            "ESTEL's repository. Ask a maintainer for the fixture (make parity-fixtures "
            f"CASES={name}), or restore it from main."
        )
    with np.load(path, allow_pickle=False) as stored:
        if key not in stored.files:
            raise ValueError(f"{path.name} holds no {key}: a maintainer regenerates the fixture.")
        array: NDArray[np.float64] = stored[key]
    found = hashlib.sha256(array.astype("<f8").tobytes()).hexdigest()
    if found != digest:
        raise ValueError(
            f"{key} of {path.name} has SHA-256 {found}, not {digest} as tools/stl_parity/cases/"
            f"{name}.py records: the fixture is not the one STL computed. Restore it from main, "
            "or ask a maintainer to regenerate it; nothing is written."
        )
    return array


def _statistics_default(module: ModuleType, case: Case) -> Built:
    """ESTEL's default call on 2D data (``statistics_default_2d``): a target and a second field
    per configuration, ``standardize=True``, the spectrum, J, L, the bins and the estimator of
    the spectrum and the harmonics of the reductions at their defaults (None, M-DEF); runs
    ``self``, ``ref``, the five chains of reductions and the vectors. A seeded configuration is
    rebuilt from its seeds; one built from STL's turbulence maps (``"map"``), a file outside
    ESTEL's repository, takes its two averaged maps from the parity fixture, checked against the
    SHA-256 the case records (``checked_field``)."""
    parameters = module.PARAMETERS
    digests = parameters["turbulence_file"]["averaged_sha256"]
    built = Built({}, parameters)
    for name, config in _configs(module, case).items():
        if "map" in config:
            maps = {"field": config["map"], "ref_field": config["ref_map"]}
            fields = {
                key: checked_field(Path(module.__file__ or "").stem, f"{name}_{key}",
                                   digests[str(index)])
                for key, index in maps.items()
            }  # fmt: skip
        else:
            fields = {k: module.input_field(config, config[seed]) for k, seed in _SEEDS.items()}
        built.inputs.update({f"{name}_{key}": f for key, f in fields.items()})
        matrix = _matrix(config)
        settings = {
            "geometry": case.geometry,
            "pbc": config["pbc"],
            "J": None,
            "L": None,
            "standardize": True,
            "cross_matrix": matrix,
            "compute_PS": True,
            "spectrum": {"Jmin": 0, "n_bins": None, "method": "auto"},
            "reductions": {"angular_harmonics": None, "scale_harmonics": None, "dj": None},
            "ref_batch_mean": False,
            "runs": _runs(matrix, True),
        }
        sources = {key: f"{name}_{key}" for key in fields}
        built.configurations.append(Configuration(name, settings, dict(fields), sources))
    return built


def _spectrum(module: ModuleType, case: Case) -> Built:
    """The power spectrum alone (``spectrum_2d``): the automatic estimator with the auto spectra,
    and each estimator that accepts the field with every pair c1 <= c2."""
    built = Built({}, module.PARAMETERS)
    for name, config in _configs(module, case).items():
        field_ = module.input_field(config)
        built.inputs[f"{name}_field"] = field_
        missing = np.isnan(field_).any(axis=(0, 1))
        inputs: dict[str, Array] = {"field": field_}
        if missing.any():
            inputs["mask"] = missing
        accepted = [m for m in METHODS if not (missing.any() and m in ("fft", "pbc_mask"))]
        settings = {
            "geometry": "2d",
            "pbc": config["pbc"],
            "J": config.get("J"),
            "L": 1,
            "standardize": False,
            "cross_matrix": None,
            "compute_PS": True,
            "spectrum": {
                "Jmin": config.get("Jmin", 0),
                "n_bins": config.get("n_bins"),
                "method": "auto",
            },
            "ref_batch_mean": False,
            "runs": ["spectrum_auto", *(f"spectrum_{m}" for m in accepted)],
        }
        sources = {"field": f"{name}_field"}
        built.configurations.append(Configuration(name, settings, inputs, sources))
    return built


def _scattering_tensor_prod(module: ModuleType, case: Case) -> Built:
    """The vanilla statistics of tensor products (``scattering_tensor_prod``): ``<config>_st``,
    every block with its low-pass filter (M-LOWPASS), for each configuration of the case kept.
    STL's parity cases also run STL without low-pass, which ESTEL no longer offers (#406)."""
    built = Built({}, module.PARAMETERS)
    for name, config in _configs(module, case).items():
        geometry = module.CASES[config["case"]]
        field_ = module.case_field(geometry, config["Nb"], config["Nc"], config["seed"])
        built.inputs[f"{name}_field"] = field_
        settings = {
            "geometry": "tensor_prod",
            "blocks": list(geometry["blocks"]),
            "pbc": list(geometry["pbc"]),
            "J": None if geometry["J"] is None else list(geometry["J"]),
            "L": None,
            "standardize": config.get("standardize", False),
            "cross_matrix": _matrix(config),
            "ref_batch_mean": False,
            "runs": ["raw"],
        }
        label = f"{name}_{module.MODES['ST']}"
        sources = {"field": f"{name}_field"}
        built.configurations.append(Configuration(label, settings, {"field": field_}, sources))
    return built


def _statistics_tensor_prod(module: ModuleType, case: Case) -> Built:
    """The normalised statistics of a tensor product (``statistics_tensor_prod``): ``C``, the
    target with ``self``, the second field with ``ref`` and the vectors; ``C_batch_mean``, the
    target with ``self`` and ``ref_batch_mean``, sharing the inputs of ``C``."""
    p = module.PARAMETERS
    shape = tuple(n for sizes in p["sizes"] for n in sizes)
    fields = {
        "field": module.input_field(shape, p["Nb"], p["Nc"], p["seed"]),
        "ref_field": module.input_field(shape, p["Nb"], p["Nc"], p["other_seed"]),
    }
    built = Built({"field": fields["field"], "other_field": fields["ref_field"]}, p)
    common_settings = {
        "geometry": "tensor_prod",
        "blocks": list(p["blocks"]),
        "pbc": list(p["pbc"]),
        "J": p["J"],
        "L": None,
        "standardize": False,
        "cross_matrix": None,
    }
    runs = {
        p["case"]: (False, ["self", "ref", "vector"]),
        f"{p['case']}_batch_mean": (True, ["self"]),
    }
    sources = {"field": "field", "ref_field": "other_field"}
    for name, (batch_mean, names) in runs.items():
        settings = {**common_settings, "ref_batch_mean": batch_mean, "runs": names}
        if batch_mean:
            settings["shares"] = {"config": p["case"], "inputs": True, "values": []}
        built.configurations.append(Configuration(name, settings, dict(fields), sources))
    return built


CASES: dict[str, Case] = {
    "scattering_2d": Case(
        _scattering,
        "2d",
        ("periodic", "open", "masked_open", "masked_periodic", "standardized", "cross_matrix",
         "deep_open"),
    ),
    "scattering_l2_2d": Case(_scattering, "2d", ("periodic", "open")),
    "scattering_rect_2d": Case(_scattering, "2d", ("periodic", "masked_open")),
    "statistics_2d": Case(
        _statistics, "2d", ("periodic", "masked_batch_mean", "cross_matrix", "deep_open")
    ),
    "scattering_1d": Case(
        _scattering,
        "1d",
        ("periodic", "open", "masked_open", "masked_periodic", "standardized", "cross_matrix",
         "conjugate", "deep_open"),
    ),
    "statistics_1d": Case(
        _statistics,
        "1d",
        ("periodic", "conjugate_batch_mean", "masked_open", "cross_matrix", "deep_open"),
    ),
    "statistics_ps_2d": Case(
        _statistics,
        "2d",
        ("periodic", "periodic_J2", "open", "open_masked", "periodic_masked", "cross_matrix",
         "spectrum_options"),
        options={"compute_PS": True},
    ),
    "spectrum_2d": Case(
        _spectrum,
        "2d",
        ("periodic", "open", "periodic_nan", "open_nan", "rect_wide", "rect_tall", "periodic_J2",
         "open_Jmin1"),
        excluded={
            "nan_per_map": "missing pixels that differ per map, outside ESTEL's data model "
            "(OP-98, LF54)",
        },
        fft_inputs=True,
    ),
    "scattering_tensor_prod": Case(
        _scattering_tensor_prod,
        "tensor_prod",
        ("B_st", "C_st", "D_st", "E_st", "F_st", "one_d_one_d_st", "A_standardized_st"),
        excluded={
            # The size of the file (the maintainer, 30 November 2026): the three largest
            # configurations but D, 1.0 to 1.3 MB each, are left out. D (1.4 MB) is kept: it is
            # the only tensor product of three blocks (2D, 1D, 1D), the form of the STOC case.
            "A": "1.3 MB; its geometry is kept by A_standardized, and two channels with every "
            "pair and a batch of two by statistics_tensor_prod",
            "G": "1.0 MB: a rectangular 2D block, open, J = 3 in each block",
            "A_cross_matrix": "1.0 MB: a cross_matrix without diagonal on three channels "
            "(OP-30), which the Cartesian references keep (scattering_2d, scattering_1d, "
            "statistics_2d)",
            # These two texts are stored in the parameters of tests/reference/
            # scattering_tensor_prod.npz: they keep the citation the file holds, so that the
            # generator still reproduces the file byte for byte.
            "single_2d": "a single block equals the Cartesian geometry of its block, which has "
            "its own references (Part I, §5.1, Invariances)",
            "single_1d": "a single block equals the Cartesian geometry of its block, which has "
            "its own references (Part I, §5.1, Invariances)",
        },
    ),
    "statistics_tensor_prod": Case(_statistics_tensor_prod, "tensor_prod", ("C", "C_batch_mean")),
    "statistics_default_2d": Case(_statistics_default, "2d", ("seeded", "turbulence")),
    "statistics_healpix": Case(
        _statistics,
        "healpix",
        ("full_8", "full_16_cross", "nan_16"),
        excluded={
            "disc_16": "a partial sky, compared with the oracle only (OP-110)",
            "disc_nan_16": "a partial sky, compared with the oracle only (OP-110)",
        },
    ),
}  # fmt: skip
"""The cases of the reference values, the STL parity cases that produce statistics (task T8.1).
A new case is one entry here; ``tests/reference/test_reference.py`` reads this table."""


def build(name: str) -> Built:
    """Case ``name`` rebuilt from its definition: its inputs and configurations, no value."""
    case = CASES[name]
    built = case.build(load_case(name), case)
    names = tuple(c.name for c in built.configurations)
    if names != case.configs:
        raise ValueError(
            f"{name}: the case defines the configurations {names}, CASES lists {case.configs}: "
            "list each one in CASES, or exclude it with its reason."
        )
    return built


def check_inputs(name: str, built: Built, fixtures: Path = FIXTURES) -> list[str]:
    """The inputs of ``built`` that differ from those of the parity fixture of ``name``, if it
    exists: every one must be stored there, with the same dtype, shape and bytes; for a case
    whose inputs are built with an FFT (``fft_inputs``), whose last bits depend on the platform,
    with the same NaN and values within ``FFT_ROUNDING`` of the largest one."""
    path = fixtures / f"{name}.npz"
    if not path.is_file():
        return []
    problems = []
    with np.load(path, allow_pickle=False) as stored:
        for key, array in built.inputs.items():
            if key not in stored.files:
                problems.append(f"{name}: {key} is not in {path.name}")
                continue
            expected = stored[key]
            if (expected.dtype, expected.shape) != (array.dtype, array.shape):
                problems.append(f"{name}: {key} has another dtype or shape than in {path.name}")
            elif expected.tobytes() == np.ascontiguousarray(array).tobytes():
                continue
            elif not CASES[name].fft_inputs:
                problems.append(f"{name}: {key} differs from {path.name}")
            elif not np.array_equal(np.isnan(array), np.isnan(expected)) or np.nanmax(
                np.abs(array - expected)
            ) > FFT_ROUNDING * np.nanmax(np.abs(expected)):
                problems.append(f"{name}: {key} differs from {path.name} beyond rounding")
    return problems


def use_fixture_inputs(name: str, built: Built, fixtures: Path = FIXTURES) -> None:
    """Give the configurations of ``built`` the fields of the parity fixture of ``name``, if it
    exists, so that the reference values are those of the inputs STL saw, bit for bit, whatever
    the platform; ``check_inputs`` has compared them first."""
    path = fixtures / f"{name}.npz"
    if not path.is_file():
        return
    with np.load(path, allow_pickle=False) as stored:
        for configuration in built.configurations:
            for key, source in configuration.sources.items():
                configuration.inputs[key] = stored[source]


# ---------------------------------------------------------------------- the oracle


def raw_statistics(
    parameters: Mapping[str, Any], array: Array, mask: Array | None, matrix: Any
) -> Statistics:
    """The statistics of ``array`` without normalisation (``norm="none"``, as the run ``raw``),
    by the oracle of its geometry, with the parameters of a configuration, ``mask`` and
    ``matrix`` as its ``cross_matrix``. The benchmark calls the oracle through it too
    (``bench/_oracle.py``)."""
    p = parameters
    if p["geometry"] in NDIM:
        spectrum: dict[str, Any] = {}
        if p.get("compute_PS"):
            spectrum = {
                "compute_PS": True,
                "Jmin": p["spectrum"]["Jmin"],
                "n_bins": p["spectrum"]["n_bins"],
                "spectrum_method": p["spectrum"]["method"],
            }
        return cartesian.spec_apply(
            array, NDIM[p["geometry"]], p["pbc"], mask, p["J"], p["L"], norm="none",
            standardize=p["standardize"], cross_matrix=matrix, **spectrum,
        )  # fmt: skip
    if p["geometry"] == "healpix":
        return healpix.spec_apply_healpix(
            array, p["nside"], None, mask, p["J"], p["L"], norm="none",
            standardize=p["standardize"], cross_matrix=matrix,
        )  # fmt: skip
    blocks = [BLOCK_AXES[b] for b in p["blocks"]]
    return tensor_prod.spec_apply_tensor_prod(
        array, blocks, p["pbc"], p["J"], p["L"], mask=mask, norm="none",
        standardize=p["standardize"], cross_matrix=matrix,
    )  # fmt: skip


def reference_of(stats: Mapping[str, Any], ref_batch_mean: bool = False) -> Statistics:
    """The reference of M-NORM of statistics without normalisation: ``common.spec_reference``,
    or, for the spectrum alone, ``sigma_PS`` of its auto spectra, as ``spec_reference`` computes
    it."""
    if "S2" in stats:
        return common.spec_reference(dict(stats), ref_batch_mean)
    ps = np.asarray(stats["PS"])
    auto = np.stack([ps[:, c, c] for c in range(ps.shape[1])], axis=1)
    if ref_batch_mean:
        auto = auto.mean(axis=0, keepdims=True)
    return {"sigma_PS": np.sqrt(auto)}


def normalize(
    stats: Mapping[str, Any], reference: Mapping[str, Any], parameters: Mapping[str, Any]
) -> Statistics:
    """``stats`` divided by ``reference`` as M-NORM divides (``common.spec_normalize``; for
    tensor products ``tensor_prod.spec_normalize_lowpass_tensor_prod``, at the scales
    ``parameters["scales"]`` and the low-pass scale of every block, M-LOWPASS; the spectrum alone
    by sigma_PS(c1) sigma_PS(c2)). ``mean`` and the moments of ``standardize`` are not
    normalised."""
    stats = dict(stats)
    if "S2" not in stats:
        sigma = np.asarray(reference["sigma_PS"])
        return {**stats, "PS": np.asarray(stats["PS"]) / (sigma[:, :, None] * sigma[:, None])}
    if parameters["geometry"] == "tensor_prod":
        return tensor_prod.spec_normalize_lowpass_tensor_prod(
            stats, dict(reference), parameters["scales"]
        )
    return common.spec_normalize(stats, dict(reference))


def families(stats: Mapping[str, Any]) -> tuple[str, ...]:
    """The families ``stats`` holds, in the order of M-FLAT, then the moments that
    ``standardize`` removed: what a run stores."""
    return tuple(f for f in (*FAMILIES, "PS", *STANDARDIZATION) if f in stats)


def reduce(
    stats: Statistics, reductions: Mapping[str, Any], rotation: bool
) -> dict[str, Statistics]:
    """The five chains of reductions of ``stats`` (M-RED-ISO, M-RED-ANG, M-RED-SCALE), consistent
    with the conjugation of the orientations across π (M-RED-CONJUGATION, LF32; ``rotation`` is True
    for 2D and HEALPix data), with the low-pass filter as the last scale J (M-LOWPASS,
    "Reductions"), as ``STStatistics.reduce`` applies them, in the order of M-ORDER."""
    h, k, dj = reductions["angular_harmonics"], reductions["scale_harmonics"], reductions["dj"]
    iso = common.spec_iso_conjugation(stats, rotation=rotation)
    iso_angular = common.spec_angular_fourier_conjugation(iso, h, True, rotation=rotation)
    return {
        "iso": iso,
        "angular": common.spec_angular_fourier_conjugation(stats, h, rotation=rotation),
        "iso_angular": iso_angular,
        "iso_scale": common.spec_scale_cosine_lowpass(iso, k, dj),
        "iso_angular_scale": common.spec_scale_cosine_lowpass(iso_angular, k, dj),
    }


def vector_of(stats: Mapping[str, Any], parameters: Mapping[str, Any]) -> Array:
    """The flat vector of statistics that are not reduced, as ``STStatistics.to_vector`` gives
    it: the canonical set (M-CANON, "The vector"), for the channel pairs of the configuration. The
    benchmark flattens the oracle's statistics through it too
    (``bench/_oracle.py``)."""
    p = parameters
    if p["geometry"] == "tensor_prod":
        # S1 is (Nb, Nc, Nc, *J', *L), J'_a = J_a + 1, each group with one axis per block.
        blocks = [BLOCK_AXES[b] for b in p["blocks"]]
        _, n_channels, _, *sizes = np.asarray(stats["S1"]).shape
        extended, n_orientations = sizes[: len(blocks)], sizes[len(blocks) :]
        sets = tensor_prod.spec_canonical_sets_tensor_prod(
            blocks, [n - 1 for n in extended], n_orientations, n_channels, p.get("cross_matrix")
        )
        return common.spec_flatten_canonical(dict(stats), sets)
    # S1 is (Nb, Nc, Nc, J + 1, L): J and L as the statistics hold them, defaults included.
    _, n_channels, _, n_scales, n_orientations = np.asarray(stats["S1"]).shape
    if p["geometry"] == "healpix":
        sets = healpix.spec_canonical_sets_healpix(
            n_scales - 1, n_orientations, n_channels, p.get("cross_matrix")
        )
        return common.spec_flatten_canonical(dict(stats), sets)
    sets = cartesian.spec_canonical_sets_cartesian(
        NDIM[p["geometry"]], n_scales - 1, n_orientations, n_channels, p.get("cross_matrix")
    )
    return common.spec_flatten_canonical(dict(stats), sets)


def reduced_vector_of(
    stats: Statistics, target: Statistics, parameters: Mapping[str, Any]
) -> Array:
    """The flat vector of ``stats``, the statistics ``target`` after the last chain of reductions
    (``iso``, ``angular_fourier`` and ``scale_cosine``), as ``STStatistics.to_vector`` gives it: the
    canonical set of reduced statistics (M-RED-CONJUGATION, "The vector")."""
    p = parameters
    _, n_channels, _, n_scales, n_orientations = np.asarray(target["S1"]).shape
    sets = common.spec_canonical_sets_reduced(
        n_scales - 1, n_orientations, p["geometry"] != "1d", n_channels, p.get("cross_matrix"),
        iso=True, angular_fourier=True, scale_cosine=True, **p["reductions"],
    )  # fmt: skip
    return common.spec_flatten_canonical(stats, sets)


def values(configuration: Configuration) -> tuple[dict[str, Array], dict[str, Array]]:
    """The oracle's values of ``configuration``, normalised, keyed ``<run>.<family>``, and its
    reference: the families of each run, those each chain of reductions of ``self`` changes
    (``REDUCED``), and the vectors of ``self`` and of its last chain (``self.vector``,
    ``iso_angular_scale.vector``)."""
    p, inputs = configuration.parameters, configuration.inputs
    mask = inputs.get("mask")
    names = p["runs"]
    raw: dict[str, Statistics] = {}
    if names[0].startswith("spectrum_"):
        for run in names:
            method = run.removeprefix("spectrum_")
            pairs = np.eye(inputs["field"].shape[1], dtype=bool) if method == "auto" else None
            spectrum = spectra.spec_spectra_frequency_2d(  # M-PS-FREQ, as spec_apply (LF49)
                inputs["field"], p["pbc"], p["J"], p["spectrum"]["Jmin"],
                p["spectrum"]["n_bins"], method, pairs,
            )  # fmt: skip
            raw[run] = {"PS": spectrum["PS"]}
        reference = reference_of(raw["spectrum_auto"])
    else:
        matrix = p["cross_matrix"]
        target = raw_statistics(p, inputs["field"], mask, matrix)
        if p["geometry"] == "tensor_prod":
            p["scales"] = [int(j) for j in target["J"]]
        on_reference = target
        if not has_diagonal(matrix):
            # The auto statistics of every channel, for the reference alone (OP-30).
            eye = np.eye(inputs["field"].shape[1], dtype=bool)
            on_reference = raw_statistics(p, inputs["field"], mask, eye)
        reference = reference_of(on_reference, p["ref_batch_mean"])
        second = None
        for run in names:
            if run in ("raw", "self"):
                raw[run] = target
            elif run in ("raw_ref", "ref"):
                if second is None:
                    second = raw_statistics(p, inputs["ref_field"], mask, matrix)
                raw[run] = second
    runs = {run: normalize(stats, reference, p) for run, stats in raw.items()}
    out: dict[str, Array] = {}
    for run, stats in runs.items():
        out.update({f"{run}.{f}": np.asarray(stats[f]) for f in families(stats)})
    chains: dict[str, Statistics] = {}
    if "self" in runs and "reductions" in p:
        chains = reduce(runs["self"], p["reductions"], rotation=p["geometry"] != "1d")
    for chain, stats in chains.items():
        out.update({f"{chain}.{f}": np.asarray(stats[f]) for f in REDUCED[chain]})
    if "vector" in names:
        out["self.vector"] = vector_of(runs["self"], p)
        if chains:
            last = chains["iso_angular_scale"]
            out["iso_angular_scale.vector"] = reduced_vector_of(last, runs["self"], p)
    return out, {k: np.asarray(v) for k, v in reference.items()}


# ---------------------------------------------------------------------- the file


def pack(key: str, array: Array) -> dict[str, Array]:
    """``array`` as its values that are not NaN in row-major order, its shape (int64) and the
    positions of those values, flattened in row-major order and packed with ``np.packbits``."""
    array = np.asarray(array)
    present = ~np.isnan(array)
    return {
        key: np.ascontiguousarray(array[present]),
        f"{key}.shape": np.asarray(array.shape, dtype=np.int64),
        f"{key}.mask": np.packbits(present.ravel()),
    }


def unpack(arrays: Mapping[str, Array], key: str) -> Array:
    """The array ``key`` of a reference file, NaN where it holds no value (``pack``)."""
    values_, shape, packed = arrays[key], arrays[f"{key}.shape"], arrays[f"{key}.mask"]
    grid_shape = tuple(int(n) for n in shape)
    size = int(np.prod(grid_shape, dtype=np.int64))
    present = np.unpackbits(packed, count=size).astype(bool).reshape(grid_shape)
    if int(present.sum()) != values_.size:
        raise ValueError(f"{key}: the file is malformed; a maintainer regenerates it.")
    grid = np.full(grid_shape, np.nan, dtype=values_.dtype)
    grid[present] = values_
    return grid


def write_npz(path: Path, arrays: Mapping[str, Array]) -> None:
    """Write ``arrays`` as an uncompressed ``.npz`` whose bytes depend on the arrays only."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(f"{name}.npy", date_time=ZIP_DATE)
            with archive.open(info, "w") as stream:
                np.lib.format.write_array(
                    stream, np.ascontiguousarray(arrays[name]), allow_pickle=False
                )


def arrays_of(name: str, built: Built) -> dict[str, Array]:
    """The arrays of the reference file of case ``name``: its parameters, and per
    configuration its inputs, its reference and its values, but those it shares with an earlier
    configuration (``"shares"`` in its parameters), checked equal bit for bit."""
    configs: dict[str, Any] = {}
    computed: dict[str, dict[str, Array]] = {}
    out: dict[str, Array] = {}
    for configuration in built.configurations:
        prefix, parameters = configuration.name, configuration.parameters
        computed[prefix], reference = values(configuration)
        configs[prefix] = parameters
        shares = parameters.get("shares", {})
        for key in shares.get("values", []):
            mine, theirs = computed[prefix].pop(key), computed[shares["config"]][key]
            if mine.shape != theirs.shape or mine.tobytes() != theirs.tobytes():
                raise ValueError(f"{name}: {prefix}.{key} is not {shares['config']}.{key}.")
        if not shares.get("inputs", False):
            out.update({f"{prefix}.input.{k}": v for k, v in configuration.inputs.items()})
        out.update({f"{prefix}.reference.{k}": v for k, v in reference.items()})
        for key, array in computed[prefix].items():
            out.update(pack(f"{prefix}.{key}", array))
    document = {
        "format": FORMAT,
        "case": name,
        "source": f"tools/stl_parity/cases/{name}.py",
        "oracle": "estel._spec, float64",
        "excluded": dict(CASES[name].excluded),
        "case_parameters": built.parameters,
        "configs": configs,
    }
    text = json.dumps(document, indent=1)
    out["parameters"] = np.frombuffer(text.encode(), dtype=np.uint8)
    return out


def read(path: Path) -> dict[str, Array]:
    """Every array of the reference file ``path``."""
    with np.load(path, allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}


def parameters_of(arrays: Mapping[str, Array]) -> dict[str, Any]:
    """The parameters of a reference file, from its arrays."""
    document: dict[str, Any] = json.loads(bytes(arrays["parameters"]).decode())
    return document


def stored_inputs(arrays: Mapping[str, Array], config: str) -> dict[str, Array]:
    """The inputs of configuration ``config`` of a reference file, or of the configuration whose
    inputs it shares."""
    shares = parameters_of(arrays)["configs"][config].get("shares", {})
    owner = shares["config"] if shares.get("inputs", False) else config
    prefix = f"{owner}.input."
    return {k.removeprefix(prefix): v for k, v in arrays.items() if k.startswith(prefix)}


def stored_reference(arrays: Mapping[str, Array], config: str) -> dict[str, Array]:
    """The reference of configuration ``config`` of a reference file."""
    prefix = f"{config}.reference."
    return {k.removeprefix(prefix): v for k, v in arrays.items() if k.startswith(prefix)}


def stored_values(arrays: Mapping[str, Array], config: str) -> dict[str, Array]:
    """The values of configuration ``config`` of a reference file, ``<run>.<family>``,
    unpacked, those it shares with another configuration included."""
    shares = parameters_of(arrays)["configs"][config].get("shares", {})
    found: dict[str, Array] = {}
    for owner, keys in ((config, None), (shares.get("config"), shares.get("values", []))):
        if owner is None:
            continue
        for member in arrays:
            parts = member.split(".")
            if len(parts) != 3 or parts[0] != owner or parts[1] in ("input", "reference"):
                continue
            key = f"{parts[1]}.{parts[2]}"
            if keys is None or key in keys:
                found[key] = unpack(arrays, member)
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT, help="directory (tests/reference/)")
    parser.add_argument(
        "cases",
        nargs="*",
        help=f"cases (default: all of the oracle's): {', '.join(CASES)}; the synthesis "
        f"references, only when named: {', '.join(SYNTHESIS_CASES)}",
    )
    args = parser.parse_args(argv)
    unknown = sorted(set(args.cases) - set(CASES) - set(SYNTHESIS_CASES))
    if unknown:
        parser.error(
            f"unknown cases {unknown}; choose among {sorted(CASES)} and, for the synthesis "
            f"references, {sorted(SYNTHESIS_CASES)}."
        )
    names = args.cases or list(CASES)
    total = 0
    written: dict[Path, str] = {}  # each directory written, and its path in the repository
    for name in names:
        start = time.perf_counter()
        if name in SYNTHESIS_CASES:
            directory, repository = args.out / SYNTHESIS, SYNTHESIS_DIRECTORY
            arrays = synthesis_reference.arrays_of(name)
        else:
            directory, repository = args.out, DIRECTORY
            built = build(name)
            problems = check_inputs(name, built)
            if problems:
                print("\n".join(problems), file=sys.stderr)
                print(
                    f"{name}: the rebuilt inputs differ from its parity fixture; nothing written.",
                    file=sys.stderr,
                )
                return 1
            use_fixture_inputs(name, built)
            arrays = arrays_of(name, built)
        directory.mkdir(parents=True, exist_ok=True)
        written[directory] = repository
        path = directory / f"{name}.npz"
        write_npz(path, arrays)
        size = path.stat().st_size
        total += size
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        print(
            f"{path}: {size / 1e6:.3f} MB, sha256 {digest}..., {time.perf_counter() - start:.1f} s"
        )
    if any(module.startswith("STL_main") for module in sys.modules):
        print("STL was imported: the reference values must not depend on it.", file=sys.stderr)
        return 1
    for directory, repository in written.items():
        (directory / MANIFEST).write_text(manifest_text(directory, repository))
        print(f"{directory / MANIFEST} written.")
    print(f"{total / 1e6:.3f} MB of reference files written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
