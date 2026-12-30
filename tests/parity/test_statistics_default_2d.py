"""Parity of ESTEL's default call on 2D data with STL (task T8.1; maths.md M-DEF, M-STD, M-ORDER,
M-CHAN, M-PS-2D, M-NORM, M-RED-ISO, M-RED-ANG, M-RED-SCALE, M-FLAT; OP-30, OP-120; transfer
document, Part II, §14.3; reference, Appendix B.5).

The fixture ``statistics_default_2d`` (STL `master`; ``tools/stl_parity/cases/``) holds STL's
statistics computed as ESTEL computes them by default: standardised maps (``standardize=True``,
ESTEL's default and not STL's, OP-120), the power spectrum on the standardised field, the
default J, L, bins and estimator, ``norm="store_ref"`` on a target and ``norm="load_ref"`` on a
second input, the reductions with their default harmonics and the flat vectors. Two
configurations: ``seeded``, three channels at 32 x 32, open, with a partial ``cross_matrix``
that keeps every diagonal entry, so that its cross statistics are normalised (M-CHAN, OP-30); and
``turbulence``, two of STL's turbulence maps averaged over 4 x 4 blocks to 64 x 64, periodic.

Unlike the other parity tests, which build ESTEL with STL's ``standardize=False``, this one builds
it on its defaults: ``STOperator(data)``, with the configuration's ``cross_matrix`` only, applied
with ``norm="self"`` (the default) on the target and ``norm="ref"`` on the second input, and one
call of ``STStatistics.reduce`` per chain of STL's reductions, with no harmonics given. Every
array is compared with ``assert_parity`` (same shape, NaN at the same positions, the tolerances of
transfer document, Part II, §14.3) in the run's dtype: float64, and float32 for ``seeded``.
``mean``, zero in theory after the standardisation, takes the standard deviation of the standardised
data as its scale.

``turbulence`` is compared in float64 only, in every tier, as transfer document, Part II, §14.3 sets
parity in float64 and float32 as a secondary check (decision of the maintainer, 1 December 2026):
its maps have a mean of about 20 against a standard deviation of 0.24, and float32 rounding in the
standardisation leaves about 8.8e-6 on the standardised mean, above the float32 atol of 1e-6, and
one S3 of its angular reduction just outside the float32 tolerance. The tests parametrise ``dtype``
themselves, which ``tests/conftest.py`` then leaves as it is, as
``tests/parity/test_operator_healpix.py`` does for its float64 masks.

In ``seeded``, open, S3, S4 and the vectors, whose values LF57 changed on purpose (maths.md
M-CROP), and S1, S2 and the s2 reference, which LF33 changed (maths.md M-COV), are no longer
compared (``tests/parity/_compare.py``, ``REMOVED``); its other families, the standardisation and
the reference of var are. In both, the spectrum and its reference are no longer compared, since
LF49 bins each mode at its physical frequency (maths.md M-PS-FREQ); the vectors of ``turbulence``
are, without their spectrum. STL has no low-pass scale: the grids and
vectors are compared on the wavelet terms, every entry of STL's (LF6).

The configurations are named here rather than read from the manifest at collection, so that
before the fixture exists each test fails on ``load_fixture``'s message, which says to ask a
maintainer for it (``make parity-fixtures CASES=statistics_default_2d``), and the rest of the
suite still collects.
"""

from __future__ import annotations

import functools
import os
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data2D, STOperator, STStatistics, _config
from estel.backend import _registry
from estel.backend._protocol import DType
from estel.scattering._plan import STPlanSingleDomain
from tests.parity._compare import (
    SCALE_AXES,
    assert_parity,
    compares,
    load_fixture,
    lowpass_in_vector,
    read_manifest,
    wavelet_terms,
    without_spectrum,
)

pytestmark = pytest.mark.maths(
    "M-DEF", "M-STD", "M-ORDER", "M-CHAN", "M-PS-2D", "M-NORM", "M-RED-ISO", "M-RED-ANG",
    "M-RED-SCALE", "M-FLAT",
)  # fmt: skip
CASE = "statistics_default_2d"
CONFIGS = ("seeded", "turbulence")
"""The configurations of the case (``PARAMETERS["configs"]``)."""
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4", "PS")
ESTIMATORS = ("fft", "pbc_mask", "nan_mask", "pbc_nan_mask")
CHAINS: dict[str, dict[str, bool]] = {
    "iso": {"iso": True},
    "angular": {"angular_fourier": True},
    "iso_angular": {"iso": True, "angular_fourier": True},
    "iso_scale": {"iso": True, "scale_cosine": True},
    "iso_angular_scale": {"iso": True, "angular_fourier": True, "scale_cosine": True},
}
"""STL's chains of reductions, each one call of ``reduce`` with its default harmonics."""
REDUCED = {
    "iso": ("S1", "S2", "S3", "S4"),
    "angular": ("S3", "S4"),
    "iso_angular": ("S3", "S4"),
    "iso_scale": ("S3", "S4"),
    "iso_angular_scale": ("S3", "S4"),
}
# Tiers (reference, §5.4): every configuration in the fast tier, in float64; seeded in float32 too.
MARKS = {"seeded": (pytest.mark.dtype,)}
FLOAT64_ONLY = ("turbulence",)
"""Compared in float64 only, in every tier (module docstring; transfer document, Part II, §14.3)."""
DTYPES = ("float32", "float64")


@pytest.fixture(autouse=True)
def _run_dtype(monkeypatch: pytest.MonkeyPatch, dtype: DType) -> None:
    """Data and operators in the run's dtype."""
    monkeypatch.setattr(_config, "_dtype", dtype)


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _configs(*, whole: bool = False) -> list[Any]:
    """``(name, dtype)``: each configuration in the dtypes of the run (both, unless
    ``ESTEL_TEST_DTYPE`` names one, as in ``tests/conftest.py``), float64 only for those of
    ``FLOAT64_ONLY``; with ``whole``, only those whose flat vectors are still compared with STL,
    for a test of quantities that mix the families."""
    only = os.environ.get("ESTEL_TEST_DTYPE")
    return [
        pytest.param(name, dtype, marks=MARKS.get(name, ()), id=f"{name}-{dtype}")
        for name in CONFIGS
        for dtype in (DTYPES if only is None else (only,))
        if (dtype == "float64" or name not in FLOAT64_ONLY)
        and (not whole or compares(CASE, name, "vector"))
    ]


class _Run:
    """ESTEL on one configuration: one ``STOperator`` on its defaults, applied with
    ``norm="self"`` on the target and ``norm="ref"`` on the second input, and the reductions."""

    def __init__(self, name: str) -> None:
        self.arrays = arrays = load_fixture(CASE)
        self.config = config = read_manifest()[f"{CASE}.npz"]["parameters"]["configs"][name]
        matrix = config.get("cross_matrix")
        target = Data2D(arrays[f"{name}_field"], pbc=config["pbc"])
        other = Data2D(arrays[f"{name}_ref_field"], pbc=config["pbc"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # OP-13 on open data: tested elsewhere
            # ESTEL's defaults (M-DEF): nothing but the channel pairs of the configuration.
            self.operator = STOperator(
                target, cross_matrix=None if matrix is None else np.array(matrix, dtype=bool)
            )
        self.store = self.operator.apply(target)
        self.load = self.operator.apply(other, norm="ref")
        self.reduced: dict[str, STStatistics] = {
            key: self.store.reduce(**chain) for key, chain in CHAINS.items()
        }


@functools.cache
def _run(name: str, dtype: DType) -> _Run:
    """One run per configuration and dtype, shared by the tests below, which check different
    outputs of the same computation; ``dtype`` is the run's, which ``_run_dtype`` sets."""
    return _Run(name)


@pytest.mark.parametrize(("name", "dtype"), _configs())
def test_default_statistics_equal_stl(name: str, dtype: DType) -> None:
    """The defaults STL took, the estimator and the bins of the spectrum; ``store`` and ``load``
    of every family but those whose values changed on purpose (``compares``), the mean and the
    standard deviation each map was standardised with (M-STD), and the three references."""
    run = _run(name, dtype)
    arrays, operator = run.arrays, run.operator
    plan = operator.plan
    assert isinstance(plan, STPlanSingleDomain)
    assert plan.spectrum is not None
    assert operator.standardize
    j_scattering, j_spectrum, j_min, n_bins = (int(v) for v in arrays[f"{name}_ps_bins"])
    bins = plan.spectrum.bins()
    assert j_scattering == operator.J
    assert operator.L == 4
    assert (bins.J, bins.Jmin, bins.n_bins) == (j_spectrum, j_min, n_bins)
    assert ESTIMATORS.index(plan.spectrum.method) == int(arrays[f"{name}_ps_method"][0])
    for kind, stats in (("store", run.store), ("load", run.load)):
        # The variance of the standardised data, before normalisation, for the scale of mean.
        scale = float(np.sqrt(np.max(arrays[f"{name}_{kind}_var"] * arrays[f"{name}_var_ref"])))
        for family in (f for f in FAMILIES if compares(CASE, name, f)):
            actual, expected = _numpy(stats.full_grid(family)), arrays[f"{name}_{kind}_{family}"]
            if family in SCALE_AXES:  # STL has no low-pass scale (LF6)
                actual = wavelet_terms(actual, expected, family)
            assert_parity(actual, expected, dtype, scale=scale if family == "mean" else None)
        assert stats._standardization is not None
        for key, removed in zip(
            ("mean_pre_std", "std_pre_std"), stats._standardization, strict=True
        ):
            assert_parity(_numpy(removed), arrays[f"{name}_{kind}_{key}"], dtype)
    reference = run.store._reference
    assert reference is not None
    # The references carry the names of their families: var_ref var's, s2_ref (sigma) S2's.
    if compares(CASE, name, "var"):
        assert_parity(_numpy(reference.var), arrays[f"{name}_var_ref"], dtype)
    if compares(CASE, name, "S2"):
        s2_ref = arrays[f"{name}_s2_ref"]
        assert_parity(wavelet_terms(_numpy(reference.s2_sqrt), s2_ref, "sigma"), s2_ref, dtype)
    if compares(CASE, name, "PS"):
        assert_parity(_numpy(reference.ps_sqrt), arrays[f"{name}_ps_ref"], dtype)


@pytest.mark.parametrize(("name", "dtype"), _configs())
def test_default_reductions_equal_stl(name: str, dtype: DType) -> None:
    """``reduce`` with its default harmonics, one call per chain of STL's reductions; the reduced
    families whose values changed on purpose (``compares``) are not compared."""
    run = _run(name, dtype)
    for key, families in REDUCED.items():
        for family in (f for f in families if compares(CASE, name, f)):
            expected = run.arrays[f"{name}_{key}_{family}"]
            actual = wavelet_terms(_numpy(run.reduced[key].full_grid(family)), expected, family)
            assert_parity(actual, expected, dtype)


@pytest.mark.parametrize(("name", "dtype"), _configs(whole=True))
def test_default_vectors_equal_stl(name: str, dtype: DType) -> None:
    """The five flat vectors of the case (M-FLAT), without the terms of the low-pass scale, which
    STL does not compute (LF6), and without the spectrum, their end, which is no longer STL's
    (LF49)."""
    run = _run(name, dtype)
    reduced = run.reduced["iso_angular_scale"]
    grids = {f: _numpy(run.store.full_grid(f)) for f in FAMILIES}
    averaged = {f: grid.mean(axis=0, keepdims=True) for f, grid in grids.items()}
    of_reduced = {f: _numpy(reduced.full_grid(f)) for f in FAMILIES}
    vectors = {
        "vector": (run.store._to_complex_vector(), grids, False),
        "vector_real": (run.store.to_vector(), grids, True),
        "vector_batch_mean": (
            run.store._to_complex_vector(mean_along_batch=True),
            averaged,
            False,
        ),
        "load_vector": (run.load._to_complex_vector(), grids, False),
        "vector_reduced": (reduced.to_vector(), of_reduced, True),
    }
    for key, (vector, of_vector, flat) in vectors.items():
        lowpass = lowpass_in_vector(of_vector, FAMILIES, flatten_complex=flat)
        found, expected = _numpy(vector)[~lowpass], run.arrays[f"{name}_{key}"]
        assert found.shape == expected.shape
        assert_parity(
            without_spectrum(found, of_vector), without_spectrum(expected, of_vector), dtype
        )


def test_fixture_covers_the_default_path() -> None:
    """The configurations are useful only if they exercise what they are named for: no option
    away from ESTEL's defaults but the channel pairs; a partial ``cross_matrix`` with every
    diagonal entry, whose normalised cross statistics are finite where a pair is asked and NaN
    elsewhere; standardised maps whose mean was far from 0; and open and periodic data, with the
    two estimators of data without missing pixels."""
    arrays = load_fixture(CASE)
    configs = read_manifest()[f"{CASE}.npz"]["parameters"]["configs"]
    assert tuple(configs) == CONFIGS
    options = ("J", "L", "standardize", "norm_batch_mean", "Jmin", "n_bins", "spectrum_method")
    assert not any(key in config for config in configs.values() for key in options)
    matrix = np.array(configs["seeded"]["cross_matrix"], dtype=bool)
    assert np.diag(matrix).all()
    assert not np.triu(matrix).all()
    s2 = arrays["seeded_store_S2"][0]
    for c1, c2 in zip(*np.triu_indices(3, k=1), strict=True):
        assert np.isfinite(s2[c1, c2]).all() == matrix[c1, c2], (c1, c2)
        assert np.isnan(s2[c1, c2]).all() != matrix[c1, c2], (c1, c2)
    std = arrays["turbulence_store_std_pre_std"]
    assert (np.abs(arrays["turbulence_store_mean_pre_std"]) > 10 * std).all()
    assert (configs["seeded"]["pbc"], configs["turbulence"]["pbc"]) == (False, True)
    assert {ESTIMATORS[int(arrays[f"{n}_ps_method"][0])] for n in CONFIGS} == {"fft", "pbc_mask"}
