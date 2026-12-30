"""The reference values: ESTEL against the values of the oracle stored in ``tests/reference/``
(reference, §5.1 to §5.3; task T8.1; ``tests/reference/AGENTS.md``).

``tools/make_reference.py``, which a maintainer runs, writes one file per case of its table
``CASES``: the inputs of the STL parity cases that produce statistics, the parameters of each
configuration, and the values of the oracle ``estel._spec`` in float64, normalised by the
reference of the configuration, stored with them. Each test runs ESTEL on one configuration,
on its stored inputs and with its stored parameters, repeats the runs it names, and compares
every value with ``assert_reference``: same shape, NaN at the same positions, and elsewhere
``|actual - expected| <= atol + rtol |expected|`` (complex moduli), with the tolerances of
``tests/tolerances.toml`` for the run's dtype, the device class and the family (reference, §5.2).
The comparison itself is ``assert_within`` of ``tests/reference/_compare.py``, which the
benchmark's check against the oracle applies too, with its own row (``bench/_oracle.py``).

The comparison is on normalised coefficients (§5.2): ESTEL's statistics without normalisation
(the runs ``raw``, ``raw_ref`` and ``spectrum_<method>``) are divided by the stored reference
as M-NORM divides (``make_reference.normalize``), and the others are normalised by ESTEL itself.
The reference is a reference value too, compared with ESTEL's: the reference ESTEL holds after
``norm="self"``, or that of M-NORM of its statistics without normalisation
(``make_reference.reference_of``; with the diagonal alone where the ``cross_matrix`` of the
configuration has none, OP-30).

A missing reference file fails, and says that a maintainer generates it. Two variables of the
environment serve a maintainer: ``ESTEL_REFERENCE_DIR=<directory>`` reads the files there (a
regeneration checked before it is committed), and ``ESTEL_REFERENCE_ERRORS=<file>`` appends the
largest errors of each comparison to ``<file>``, one JSON line each, for the calibration of the
tolerances (``docs/policy/TOLERANCES.md``: the largest error of every backend, device and dtype,
x 10): the largest share of the tolerance used, ``|actual - expected| / (atol + rtol |expected|)``,
and the largest absolute and relative errors, each with its index. Set or not, a run of the full
tier ends with one line per backend, row of ``tests/tolerances.toml`` and family, starting with
``REFERENCE_ERRORS``, which gives the same maxima over the run (``tests/conftest.py``): the
calibration reads CI's maxima there, in the logs of its full tier.

Tiers (reference, §5.1 and §5.4; decision 1 of the maintainer on #340, and its correction of
5 December 2026): every configuration but three (below) runs in the fast tier, on PyTorch in
float64, so that a pull request that changes a value of any of them fails a required check.
``MARKS`` adds the float32 run of the periodic configurations of ``scattering_2d`` and
``statistics_2d`` (``dtype``), and the JAX run of the periodic 2D scattering statistics
(``jax_smoke``), in the worker of the parity case of the same shapes. Measured on 5 December
2026, on PyTorch on an Apple silicon laptop, CPU time of set-up and call: the 59 tests of the
fast tier of #346 took 4 to 5 s together, the slowest about 0.6 s; the 115 tests of the full
tier, float32 and float64, 12 to 15 s (the higher figures under load). Since the correction, the
fast tier runs 57 of them on PyTorch. Slow: the three configurations of ``SLOW``, over the budget
of a fast-tier test. ``scattering_tensor_prod`` ``D_st``, the only tensor product of three
blocks (2D + 1D + 1D), takes about 2 s of CPU for 0.9 s of wall time, as its parity case does
(``tests/parity/test_tensor_prod.py``). ``statistics_healpix`` ``nan_16`` and ``full_16_cross``,
the HEALPix configurations at nside 16, take about 0.6 s on the laptop but more on CI: ``nan_16``
1.31 and 1.30 s of CPU, ``full_16_cross`` 1.11 and 1.25 s, in two runs of a fast tier that also
ran ``tests/tools/`` (PR #345, run 47532230729 and its rerun); a test that meets the budget only
on some runners fails the fast tier at random. None of the three has stored inputs at a smaller
size; they run in the full tier only, on every merge to ``main`` and every night. The
configurations of ``FLOAT64_ONLY`` run in float64 alone, in every tier, as their parity test
(``test_values_equal_the_reference_in_float64``).

If a test fails, stop: report the configuration and the coefficients its message names in an
issue; never regenerate a reference file or loosen ``tests/tolerances.toml``.
"""

from __future__ import annotations

import functools
import json
import os
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from check_reference_manifest import MANIFEST, read_manifest, sha256
from estel import (
    Data,
    Data1D,
    Data2D,
    DataHealpix,
    DataTensorProd,
    STOperator,
    STOperatorTensorProd,
    STStatistics,
    _config,
)
from estel.backend import _registry
from estel.backend._protocol import DType
from make_reference import (
    CASES,
    REDUCED,
    STANDARDIZATION,
    has_diagonal,
    normalize,
    parameters_of,
    read,
    reference_of,
    stored_inputs,
    stored_reference,
    stored_values,
)
from tests._tolerances import reference_tolerance
from tests.reference._compare import Tolerance, assert_within

DIRECTORY = Path(__file__).resolve().parent
GEOMETRIES: dict[str, type[Data]] = {"2d": Data2D, "1d": Data1D}
BLOCKS: dict[str, type[Data]] = {"2D": Data2D, "1D": Data1D}
MARKS: dict[tuple[str, str], tuple[Any, ...]] = {
    ("scattering_2d", "periodic"): (
        pytest.mark.dtype,
        pytest.mark.jax_smoke,
        pytest.mark.xdist_group("parity_2d_periodic"),
    ),
    ("statistics_2d", "periodic"): (pytest.mark.dtype,),
}
"""The configurations that the fast tier runs beyond PyTorch in float64, and their marks; every
configuration but those of ``SLOW`` runs in the fast tier, on PyTorch in float64."""
SLOW = {
    ("scattering_tensor_prod", "D_st"),
    ("statistics_healpix", "nan_16"),
    ("statistics_healpix", "full_16_cross"),
}
"""The configurations over the budget of a fast-tier test, marked slow (see the module's
docstring)."""
FLOAT64_ONLY = {("statistics_default_2d", "turbulence")}
"""The configurations compared in float64 only, in every tier, as their parity test
(``tests/parity/test_statistics_default_2d.py``; decision of the maintainer, 1 December 2026)."""
DTYPES = ("float32", "float64")
GENERATE = (
    "a maintainer generates the reference values with python tools/make_reference.py, and the "
    "synthesis references with their cases named, python tools/make_reference.py synthesis_2d "
    "synthesis_healpix (tests/reference/AGENTS.md); an agent never writes them. If your change "
    "adds a case to "
    "tools/make_reference.py, ask a maintainer for its file in your pull request."
)
REPORT = (
    "Stop: report the configuration and these coefficients in an issue; never regenerate a "
    "reference file or loosen tests/tolerances.toml (tests/reference/AGENTS.md)."
)


@pytest.fixture(autouse=True)
def _run_dtype(monkeypatch: pytest.MonkeyPatch, dtype: DType) -> None:
    """Data and operators in the run's dtype."""
    monkeypatch.setattr(_config, "_dtype", dtype)


def _marks(case: str, config: str) -> tuple[Any, ...]:
    """The marks of a configuration: its ``MARKS``, and ``slow`` if in ``SLOW``."""
    slow = (pytest.mark.slow,) if (case, config) in SLOW else ()
    return MARKS.get((case, config), ()) + slow


def _params() -> list[Any]:
    """Every configuration of every case of ``make_reference.CASES`` but those of
    ``FLOAT64_ONLY``, with its marks."""
    return [
        pytest.param(case, config, id=f"{case}-{config}", marks=_marks(case, config))
        for case, entry in CASES.items()
        for config in entry.configs
        if (case, config) not in FLOAT64_ONLY
    ]


def _float64_params() -> list[Any]:
    """``(case, config, dtype)`` for the configurations of ``FLOAT64_ONLY``: float64 alone,
    unless ``ESTEL_TEST_DTYPE`` names float32 (then none), as in ``tests/conftest.py``; with
    their marks."""
    only = os.environ.get("ESTEL_TEST_DTYPE")
    return [
        pytest.param(case, config, dtype, id=f"{case}-{config}-{dtype}", marks=_marks(case, config))
        for case, config in sorted(FLOAT64_ONLY)
        for dtype in (DTYPES if only is None else (only,))
        if dtype == "float64"
    ]


# ---------------------------------------------------------------------- the files


def _directory() -> Path:
    """``tests/reference/``, or ``ESTEL_REFERENCE_DIR`` when it is set."""
    return Path(os.environ.get("ESTEL_REFERENCE_DIR") or DIRECTORY)


@functools.cache
def _load(directory: Path, case: str) -> dict[str, NDArray[Any]]:
    """The arrays of the reference file of ``case``, after checking it against the manifest."""
    path = directory / f"{case}.npz"
    if not path.is_file():
        pytest.fail(f"{path} does not exist: {GENERATE}", pytrace=False)
    manifest = directory / MANIFEST
    if not manifest.is_file():
        pytest.fail(f"{manifest} does not exist: {GENERATE}", pytrace=False)
    entries, problems = read_manifest(manifest.read_text())
    if problems or path.name not in entries:
        pytest.fail(f"{manifest} does not list {path.name}: {GENERATE}", pytrace=False)
    if sha256(path) != entries[path.name]:
        pytest.fail(
            f"{path} does not match its checksum in {MANIFEST}: it was changed outside "
            f"tools/make_reference.py. Restore it from main; {GENERATE}",
            pytrace=False,
        )
    return read(path)


# ---------------------------------------------------------------------- ESTEL


def _numpy(x: Any) -> NDArray[Any]:
    """``x`` as a NumPy array in float64 or complex128, whatever the run's dtype."""
    array = np.asarray(_registry.current_backend().to_numpy(x))
    return array.astype(np.complex128 if np.iscomplexobj(array) else np.float64)


def _data(p: Mapping[str, Any], array: NDArray[Any], mask: NDArray[Any] | None) -> Data:
    if p["geometry"] in GEOMETRIES:
        return GEOMETRIES[p["geometry"]](array, mask=mask, pbc=p["pbc"])
    if p["geometry"] == "healpix":
        return DataHealpix(array, mask=mask, depth=int(p["nside"]).bit_length() - 1)
    return DataTensorProd(array, [BLOCKS[b] for b in p["blocks"]], pbc=p["pbc"])


def _operator(
    p: Mapping[str, Any], data: Data, matrix: Any, method: str | None = None
) -> STOperator:
    """ESTEL's operator of the configuration, with ``matrix`` as its ``cross_matrix`` and, for
    the spectrum, the estimator ``method`` (the configuration's by default)."""
    pairs = None if matrix is None else np.array(matrix, dtype=bool)
    if p["geometry"] == "tensor_prod":
        return STOperatorTensorProd(
            data, p["J"], p["L"], standardize=p["standardize"],
            # Their stored values were made before their spectrum (LF10), on by default since.
            cross_matrix=pairs, compute_PS=p.get("compute_PS", False),
        )  # fmt: skip
    options: dict[str, Any] = {}
    if p["geometry"] in GEOMETRIES:
        # The cases of 1D data were made before their spectrum (LF10), on by default since: those
        # that do not record compute_PS have none. A 2D case must record it.
        options["compute_PS"] = (
            p.get("compute_PS", False) if p["geometry"] == "1d" else p["compute_PS"]
        )
        if options["compute_PS"]:
            spectrum = p["spectrum"]
            options.update(
                Jmin=spectrum["Jmin"],
                n_bins=spectrum["n_bins"],
                spectrum_method=method or spectrum["method"],
            )
    return STOperator(
        data, p["J"], p["L"], standardize=p["standardize"], cross_matrix=pairs, **options
    )


def _grids(stats: STStatistics, p: Mapping[str, Any]) -> dict[str, NDArray[Any]]:
    """The families of ``stats`` as full grids, and the moments ``standardize`` removed."""
    names = ["mean", "var", "S1", "S2", "S3", "S4"]
    if p["geometry"] == "2d" and p["compute_PS"]:
        names.append("PS")
    grids = {f: _numpy(stats.full_grid(f)) for f in names}
    if stats._standardization is not None:
        for key, value in zip(STANDARDIZATION, stats._standardization, strict=True):
            grids[key] = _numpy(value)
    return grids


def _chains(reductions: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The arguments of ``STStatistics.reduce`` of each chain of ``make_reference.REDUCED``."""
    angular = {"angular_fourier": True, "angular_harmonics": reductions["angular_harmonics"]}
    scale = {
        "scale_cosine": True,
        "scale_harmonics": reductions["scale_harmonics"],
        "dj": reductions["dj"],
    }
    return {
        "iso": {"iso": True},
        "angular": angular,
        "iso_angular": {"iso": True, **angular},
        "iso_scale": {"iso": True, **scale},
        "iso_angular_scale": {"iso": True, **angular, **scale},
    }


def _estel(
    p: Mapping[str, Any], inputs: Mapping[str, NDArray[Any]], stored: Mapping[str, Any]
) -> tuple[dict[str, NDArray[Any]], dict[str, NDArray[Any]]]:
    """ESTEL's values of a configuration, ``<run>.<family>``, normalised (by ``stored``, the
    stored reference, for the runs without normalisation), and ESTEL's reference."""
    mask = inputs.get("mask")
    data = _data(p, inputs["field"], mask)
    names: list[str] = p["runs"]
    out: dict[str, NDArray[Any]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, OP-13: tested elsewhere
        if names[0].startswith("spectrum_"):
            n_channels = inputs["field"].shape[1]
            spectra: dict[str, dict[str, Any]] = {}
            for run in names:
                method = run.removeprefix("spectrum_")
                pairs = np.eye(n_channels, dtype=bool) if method == "auto" else None
                stats = _operator(p, data, pairs, method).apply(data, norm="none")
                spectra[run] = {"PS": _numpy(stats.full_grid("PS"))}
                out[f"{run}.PS"] = normalize(spectra[run], stored, p)["PS"]
            return out, reference_of(spectra["spectrum_auto"])

        operator = _operator(p, data, p["cross_matrix"])
        second = _data(p, inputs["ref_field"], mask) if "ref_field" in inputs else None
        raw: dict[str, NDArray[Any]] | None = None
        normalised: STStatistics | None = None
        reference: dict[str, NDArray[Any]] | None = None
        for run in names:
            if run in ("raw", "raw_ref"):
                target = data if run == "raw" else second
                assert target is not None
                grids = _grids(operator.apply(target, norm="none"), p)
                raw = grids if run == "raw" else raw
                out.update({f"{run}.{k}": v for k, v in normalize(grids, stored, p).items()})
            elif run == "self":
                normalised = operator.apply(data, norm="self", ref_batch_mean=p["ref_batch_mean"])
                out.update({f"self.{k}": v for k, v in _grids(normalised, p).items()})
                held = normalised._reference
                assert held is not None
                reference = {"var": _numpy(held.var), "sigma": _numpy(held.s2_sqrt)}
                if "sigma_PS" in stored:
                    reference["sigma_PS"] = _numpy(held.ps_sqrt)
            elif run == "ref":
                assert second is not None
                loaded = operator.apply(second, norm="ref")
                out.update({f"ref.{k}": v for k, v in _grids(loaded, p).items()})
            elif run in REDUCED:
                assert normalised is not None
                chain = normalised.reduce(**_chains(p["reductions"])[run])
                out.update({f"{run}.{f}": _numpy(chain.full_grid(f)) for f in REDUCED[run]})
            elif run == "vector":
                assert normalised is not None
                out["self.vector"] = _numpy(normalised.to_vector())
                if "reductions" in p:
                    chain = normalised.reduce(**_chains(p["reductions"])["iso_angular_scale"])
                    out["iso_angular_scale.vector"] = _numpy(chain.to_vector())
        if reference is None:
            # The reference of M-NORM of the statistics without normalisation; of the auto
            # statistics alone where the cross_matrix has no diagonal (OP-30).
            if not has_diagonal(p["cross_matrix"]):
                eye = np.eye(inputs["field"].shape[1], dtype=bool)
                raw = _grids(_operator(p, data, eye).apply(data, norm="none"), p)
            assert raw is not None
            reference = reference_of(raw, p["ref_batch_mean"])
    return out, {k: np.asarray(v) for k, v in reference.items()}


# ---------------------------------------------------------------------- the comparison


def _device() -> str:
    """The device class of §5.2 of the run: ``cpu``, or ``gpu`` for any other device."""
    return "cpu" if str(_registry.default_device()).split(":")[0] == "cpu" else "gpu"


def _record_errors(
    label: str,
    family: str,
    dtype: str,
    tolerance: Tolerance,
    largest: dict[str, Any],
    records: list[dict[str, Any]] | None,
    table: str = "reference",
) -> None:
    """Record the largest errors of one comparison (``largest``, from
    ``tests/reference/_compare.py``: the share of the tolerance used, the measure of the
    calibration, ``docs/policy/TOLERANCES.md``, and the absolute and relative errors, each with
    its index) with the comparison, its row and the run: appended to ``records``, if given, and to
    ``ESTEL_REFERENCE_ERRORS`` as one JSON line, if it is set. ``table`` is the table of
    ``tests/tolerances.toml`` the row is of: ``reference``, or ``synthesis`` for the synthesis
    references (``tests/reference/test_synthesis.py``)."""
    record: dict[str, Any] = {
        "comparison": label,
        "table": table,
        "family": family,
        "dtype": dtype,
        "backend": _registry.current_backend().name,
        "device": _device(),
        "rtol": tolerance.rtol,
        "atol": tolerance.atol,
        **largest,
    }
    target = os.environ.get("ESTEL_REFERENCE_ERRORS")
    if target:
        with open(target, "a") as stream:
            stream.write(json.dumps(record) + "\n")
    if records is not None:
        records.append(record)


def assert_reference(
    actual: NDArray[Any],
    expected: NDArray[Any],
    label: str,
    family: str,
    dtype: str,
    records: list[dict[str, Any]] | None = None,
) -> None:
    """Assert that ``actual`` equals the reference ``expected`` within the tolerances of
    ``tests/tolerances.toml`` for ``dtype``, the device class of the run and ``family``: same
    shape, NaN at the same positions, ``|actual - expected| <= atol + rtol |expected|``
    (``assert_within`` of ``tests/reference/_compare.py``). The largest errors of the
    comparison are recorded (``_record_errors``), pass or fail."""
    device = _device()
    rtol, atol = reference_tolerance(dtype, device, family)
    tolerance = Tolerance(rtol, atol, f"{dtype}, {device}")
    assert_within(
        actual,
        expected,
        tolerance,
        label,
        against="reference",
        then=REPORT,
        record=lambda largest: _record_errors(label, family, dtype, tolerance, largest, records),
    )


def _family(key: str) -> str:
    """The family of tolerances of a value ``<run>.<name>``."""
    name = key.split(".")[-1]
    return "standardization" if name in STANDARDIZATION else name


@pytest.mark.parametrize(("case", "config"), _params())
def test_values_equal_the_reference(
    case: str, config: str, dtype: DType, record_property: Callable[[str, object], None]
) -> None:
    """ESTEL's values and reference of one configuration equal the stored ones. The largest
    errors of its comparisons go to the report, for the summary of the full tier
    (``tests/conftest.py``, ``_ReferenceErrors``)."""
    _compare_case(case, config, dtype, record_property)


@pytest.mark.parametrize(("case", "config", "dtype"), _float64_params())
def test_values_equal_the_reference_in_float64(
    case: str, config: str, dtype: DType, record_property: Callable[[str, object], None]
) -> None:
    """As ``test_values_equal_the_reference``, in float64 only, in every tier: the turbulence
    maps of ``statistics_default_2d`` have a mean of about 20 against a standard deviation of
    0.24, and float32 rounding in the standardisation leaves about 8.8e-6 on the standardised
    mean, which float32 cannot hold to its tolerance (transfer document, Part II, §14.3 sets parity
    in float64; decision of the maintainer, 1 December 2026). The test parametrises ``dtype``
    itself, which ``tests/conftest.py`` then leaves as it is, as the parity test of the case
    does."""
    _compare_case(case, config, dtype, record_property)


def _compare_case(
    case: str, config: str, dtype: DType, record_property: Callable[[str, object], None]
) -> None:
    """Run ESTEL on one configuration and compare its values and reference with the stored
    ones, recording the largest errors of each comparison."""
    records: list[dict[str, Any]] = []
    record_property("reference_errors", records)
    arrays = _load(_directory(), case)
    parameters = parameters_of(arrays)["configs"][config]
    stored = stored_reference(arrays, config)
    values, reference = _estel(parameters, stored_inputs(arrays, config), stored)
    expected = stored_values(arrays, config)
    assert sorted(values) == sorted(expected), f"{case} {config}: the runs differ. {REPORT}"
    assert sorted(reference) == sorted(stored), f"{case} {config}: the references differ."
    for key in sorted(expected):
        label = f"{case} {config} {key}"
        assert_reference(values[key], expected[key], label, _family(key), dtype, records)
    for key in sorted(stored):
        label = f"{case} {config} reference.{key}"
        assert_reference(reference[key], stored[key], label, "reference", dtype, records)
