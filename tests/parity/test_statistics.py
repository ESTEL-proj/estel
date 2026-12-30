"""Parity of the normalised and reduced statistics with STL (task T2.5, issue #17; maths.md
M-NORM, M-RED-ISO, M-RED-ANG, M-RED-SCALE, M-FLAT; OP-3, OP-30, OP-37).

The fixtures ``statistics_2d`` (STL `master`) and ``statistics_1d`` (STL `2D+1D`) hold, for each
configuration of their case (``tools/stl_parity/cases/``): STL's statistics with
``norm="store_ref"`` on a target field and the reference its operator stored, the statistics of
a second field with ``norm="load_ref"`` and that reference, the reductions of the ``store_ref``
statistics (``iso``, ``angular_ft`` with and without ``iso``, ``iso`` then ``scale_ft``, and the
three in a row), and the flat vectors of ``to_flatten(flatten_complex=True)``, of which the one
of the reduced statistics is compared: since LF20 the vector of statistics that are not reduced
is the canonical set (maths.md M-CANON), no longer STL's. ESTEL computes the
same on the stored inputs with one ``STOperator``, built with STL's ``standardize=False``
and applied with ``norm="self"`` then ``norm="ref"`` as STL's (task T2.19), and one call
of ``STStatistics.reduce`` per chain of STL's reductions, and every array is compared with
``assert_parity``: same shape, NaN at the same positions, values within the tolerances of
transfer document, Part II, §14.3, in the run's dtype (float64 is the parity check, float32 its
secondary check). ``mean``, whose theoretical value may be zero, takes the standard deviation of the
data as its scale: atol = 0.1 x rtol x sqrt(max(var)), with the variance before normalisation
(transfer document, Part II, §14.3).

The families whose values LF57 changed on purpose (maths.md M-CROP), S3 and S4 of the
non-periodic configurations, their reductions and the vectors that hold them, and those LF33
changed (maths.md M-COV), var and its reference wherever the data mean is not zero, S1, S2 and
the s2 reference on open or masked data, are no longer compared (``tests/parity/_compare.py``,
``REMOVED``); every other family and reference of every configuration, their reductions, the
vectors of the reduced statistics where they still match, and the checks of the fixtures stay.
STL has no low-pass scale: ESTEL's grids and vectors are compared with STL's on the wavelet
terms, every entry of STL's (LF6; ``wavelet_terms``, ``lowpass_in_vector``). The cross-channel S1,
whose ε is relative to each map since LF28 (maths.md M-S1-EPS), is left out of the float64
comparisons of the grids and of the vectors, on both sides (``without_cross_s1``,
``cross_s1_in_vector``); it stays in float32, and the auto S1 in both.

Slow: the configuration ``statistics_2d`` ``deep_open`` (64 x 64 pixels, J = 4) runs in the full
tier only (``MARKS``).
"""

from __future__ import annotations

import functools
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data1D, Data2D, STOperator, STStatistics, _config
from estel.backend._protocol import DType
from tests._statistics import statistics_of
from tests.parity._compare import (
    SCALE_AXES,
    assert_parity,
    compares,
    cross_s1_in_vector,
    load_fixture,
    lowpass_in_vector,
    read_manifest,
    wavelet_terms,
    without_cross_s1,
)

CASES: dict[str, type[Data2D] | type[Data1D]] = {"statistics_2d": Data2D, "statistics_1d": Data1D}
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")
REDUCED = {
    "iso": ("S1", "S2", "S3", "S4"),
    "angular": ("S3", "S4"),
    "iso_angular": ("S3", "S4"),
    "iso_scale": ("S3", "S4"),
    "iso_angular_scale": ("S3", "S4"),
}
pytestmark = pytest.mark.maths("M-NORM", "M-RED-ISO", "M-RED-ANG", "M-RED-SCALE", "M-FLAT")
# Tiers (reference, §5.4): the 64 x 64, J = 4 configuration is large, so slow; one representative
# configuration per dimension also runs in float32. On JAX the fast tier runs one parity case, of
# the scattering statistics (tests/parity/test_scattering.py); these run in the full tier. The 2D
# periodic cases of the parity tests share one xdist worker (``--dist loadgroup``), where JAX
# compiles their operations once: they have the same shapes.
MARKS = {
    ("statistics_2d", "deep_open"): (pytest.mark.slow,),
    ("statistics_2d", "periodic"): (
        pytest.mark.dtype,
        pytest.mark.xdist_group("parity_2d_periodic"),
    ),
    ("statistics_1d", "periodic"): (pytest.mark.dtype,),
}


@pytest.fixture(autouse=True)
def _run_dtype(monkeypatch: pytest.MonkeyPatch, dtype: DType) -> None:
    """Data and operators in the run's dtype."""
    monkeypatch.setattr(_config, "_dtype", dtype)


def _parameters(case: str) -> dict[str, Any]:
    parameters: dict[str, Any] = read_manifest()[f"{case}.npz"]["parameters"]
    return parameters


def _without_a_diagonal(case: str, name: str) -> bool:
    """Whether the ``cross_matrix`` of the configuration leaves a channel without its diagonal
    entry: ESTEL refuses to normalise it (M-CHAN, OP-30), where STL gives NaN."""
    matrix = _parameters(case)["configs"][name].get("cross_matrix")
    return matrix is not None and not np.diag(np.array(matrix, dtype=bool)).all()


def _configs(without_a_diagonal: bool | None = None, *, vectors: bool = False) -> list[Any]:
    """Every configuration; with ``without_a_diagonal``, only those whose ``cross_matrix`` leaves
    a channel without its diagonal entry (True), or the others; with ``vectors``, only those
    whose flat vectors, which mix the families, are still compared with STL (``compares``)."""
    return [
        pytest.param(case, name, marks=MARKS.get((case, name), ()))
        for case in sorted(CASES)
        for name in _parameters(case)["configs"]
        if (not vectors or compares(case, name, "vector"))
        and (without_a_diagonal is None or _without_a_diagonal(case, name) == without_a_diagonal)
    ]


class _Run:
    """ESTEL on one configuration: the operators, the statistics and their reductions."""

    def __init__(self, case: str, name: str) -> None:
        parameters = _parameters(case)
        self.config = config = parameters["configs"][name]
        self.fixture = fixture = load_fixture(case)
        cls = CASES[case]
        mask = fixture[f"{name}_mask"] > 0 if f"{name}_mask" in fixture else None
        target = cls(fixture[f"{name}_field"], mask=mask, pbc=config["pbc"])
        other = cls(fixture[f"{name}_ref_field"], mask=mask, pbc=config["pbc"])
        matrix = config.get("cross_matrix")
        options: dict[str, Any] = {
            "cross_matrix": None if matrix is None else np.array(matrix, dtype=bool),
            "compute_PS": False,
            "standardize": False,  # as STL computed these cases (OP-120)
        }
        J, L = config["J"], config.get("L", parameters["L"])  # noqa: N806
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # OP-3, OP-13: tested elsewhere
            # STL's store_ref, load_ref and norm_batch_mean are ESTEL's norm="self", norm="ref"
            # and ref_batch_mean: one operator applied with each, as in STL (task T2.19).
            self.operator = STOperator(target, J, L, **options)
        if _without_a_diagonal(case, name):
            # ESTEL refuses to normalise a channel without its diagonal entry (OP-30; asserted
            # by test_normalisation_without_a_diagonal_raises), STL gives NaN: the normalisation
            # tables of such statistics, which a file written by an earlier version may hold,
            # run on the raw buffers of the two fields (statistics_of).
            plan = self.operator.plan
            self.stored = statistics_of(
                self.operator.apply(target, norm="none")._buffer,
                plan,
                norm="self",
                ref_batch_mean=config["norm_batch_mean"],
            )
            raw = self.operator.apply(other, norm="none")._buffer
            self.loaded = statistics_of(raw, plan, self.stored._reference, norm="ref")
        else:
            self.stored = self.operator.apply(
                target, norm="self", ref_batch_mean=config["norm_batch_mean"]
            )
            self.loaded = self.operator.apply(other, norm="ref")
        # STL's names map to ESTEL's: to_iso, to_angular_ft(harmonics_angle) and
        # to_scale_ft(harmonics_scale, dj) are one call of reduce, whatever the chain.
        angular: dict[str, Any] = {
            "angular_fourier": True,
            "angular_harmonics": config["harmonics_angle"],
        }
        scale: dict[str, Any] = {
            "scale_cosine": True,
            "scale_harmonics": config["harmonics_scale"],
            "dj": config["dj"],
        }
        stored = self.stored
        self.reduced: dict[str, STStatistics] = {
            "iso": stored.reduce(iso=True),
            "angular": stored.reduce(**angular),
            "iso_angular": stored.reduce(iso=True, **angular),
            "iso_scale": stored.reduce(iso=True, **scale),
            "iso_angular_scale": stored.reduce(iso=True, **angular, **scale),
        }

    def expected(self, name: str, key: str) -> NDArray[Any]:
        return self.fixture[f"{name}_{key}"]


@functools.cache
def _run(case: str, name: str, dtype: DType) -> _Run:
    """One run per configuration and dtype, shared by the three tests below, which check different
    outputs of the same computation; ``dtype`` is the run's, which ``_run_dtype`` sets."""
    return _Run(case, name)


@pytest.mark.parametrize(("case", "name"), _configs())
def test_normalized_statistics_equal_stl(case: str, name: str, dtype: DType) -> None:
    run = _run(case, name, dtype)
    reference = run.stored._reference
    assert reference is not None
    var_ref = run.expected(name, "var_ref")
    # The references carry the names of their families: var_ref var's, s2_ref (sigma) S2's.
    if compares(case, name, "var"):
        assert_parity(np.asarray(reference.var), var_ref, dtype)
    if compares(case, name, "S2"):
        s2_ref = run.expected(name, "s2_ref")
        assert_parity(wavelet_terms(reference.s2_sqrt, s2_ref, "sigma"), s2_ref, dtype)
    for kind, stats in (("store", run.stored), ("load", run.loaded)):
        # The variance before normalisation, for the scale of mean (transfer document, Part II,
        # §14.3).
        raw_var = run.expected(name, f"{kind}_var") * var_ref
        for family in (f for f in FAMILIES if compares(case, name, f)):
            scale = float(np.sqrt(np.max(raw_var))) if family == "mean" else None
            expected = run.expected(name, f"{kind}_{family}")
            actual = np.asarray(stats.full_grid(family))
            if family in SCALE_AXES:  # STL has no low-pass scale (LF6)
                actual = wavelet_terms(actual, expected, family)
            if family == "S1":  # the cross S1 is no longer STL's (LF28; M-S1-EPS)
                actual, expected = (without_cross_s1(g, dtype) for g in (actual, expected))
            assert_parity(actual, expected, dtype, scale=scale)


@pytest.mark.parametrize(("case", "name"), _configs())
def test_reduced_statistics_equal_stl(case: str, name: str, dtype: DType) -> None:
    """Each reduced family, but those of a family whose values changed on purpose
    (``compares``): a reduction of S3 or S4 reads that family only."""
    run = _run(case, name, dtype)
    for key, families in REDUCED.items():
        for family in (f for f in families if compares(case, name, f)):
            expected = run.expected(name, f"{key}_{family}")
            actual = wavelet_terms(run.reduced[key].full_grid(family), expected, family)
            if family == "S1":  # the cross S1 is no longer STL's (LF28; M-S1-EPS)
                actual, expected = (without_cross_s1(g, dtype) for g in (actual, expected))
            assert_parity(actual, expected, dtype)


@pytest.mark.parametrize(("case", "name"), _configs(vectors=True))
def test_reduced_vectors_equal_stl(case: str, name: str, dtype: DType) -> None:
    """``to_vector`` of reduced statistics is STL's ``to_flatten(flatten_complex=True)``, OP-37
    included; the coefficients it leaves out (structural, OP-3, OP-30, missing scales of
    ``scale_cosine``) are decided statically, and are exactly the NaN STL removes. The terms of the
    low-pass scale, which STL does not compute (LF6), are dropped with ``mask_st``; so is the cross
    S1, whose ε is no longer STL's (LF28; M-S1-EPS), from both vectors, in float64. The vector of
    statistics that are not reduced is the canonical set (maths.md M-CANON; LF20), no longer STL's:
    the oracle checks it (``tests/spec/test_statistics.py``)."""
    run = _run(case, name, dtype)
    stats = run.reduced["iso_angular_scale"]
    grids = {family: stats.full_grid(family) for family in FAMILIES}
    lowpass = lowpass_in_vector(grids, FAMILIES)
    cross = cross_s1_in_vector(grids, FAMILIES)
    assert cross.any()  # every configuration has a cross pair
    if dtype == "float32":  # the change of the cross S1 is below the float32 tolerance
        cross = np.zeros_like(cross)
    vector = stats.to_vector(mask_st=~(lowpass | cross))
    expected = run.expected(name, "vector_reduced")[..., ~cross[~lowpass]]
    assert_parity(np.asarray(vector), expected, dtype)


@pytest.mark.parametrize(("case", "name"), _configs(without_a_diagonal=True))
def test_normalisation_without_a_diagonal_raises(case: str, name: str) -> None:
    """A ``cross_matrix`` that leaves channel 1 without its diagonal entry: STL's normalised
    cross statistics of that channel are NaN (the fixture), ESTEL raises before computing, with
    ``norm="self"`` and with ``norm="ref"`` (a deliberate difference, OP-30), and computes them
    with ``norm="none"``."""
    parameters = _parameters(case)
    config = parameters["configs"][name]
    fixture = load_fixture(case)
    cls = CASES[case]
    target = cls(fixture[f"{name}_field"], pbc=config["pbc"])
    matrix = np.array(config["cross_matrix"], dtype=bool)
    J, L = config["J"], config.get("L", parameters["L"])  # noqa: N806
    options: dict[str, Any] = {"compute_PS": False}
    operator = STOperator(target, J, L, cross_matrix=matrix, **options)
    reference = STOperator(target, J, L, cross_matrix=matrix | np.eye(3, dtype=bool), **options)
    stats = reference.apply(target)
    message = r'norm="(self|ref)" needs the S2 of each channel alone; channel\(s\) \[1\] have no'
    with pytest.raises(ValueError, match=message):
        operator.apply(target, norm="self")
    with pytest.raises(ValueError, match=message):
        operator.apply(target, ref=stats, norm="ref")
    assert np.isfinite(np.asarray(operator.apply(target, norm="none").to_vector())).all()


def test_fixtures_cover_the_cells_of_t25() -> None:
    """The configurations are useful only if they exercise what they are named for."""
    for case in CASES:
        parameters = _parameters(case)
        configs = parameters["configs"]
        fixture = load_fixture(case)
        assert {c["norm_batch_mean"] for c in configs.values()} == {False, True}, case
        assert any("mask" in c for c in configs.values()), case
        # Truncations: fewer harmonics than L and than J, and dj below J.
        assert any(c["harmonics_angle"] < c.get("L", parameters["L"]) for c in configs.values()), (
            case
        )
        assert any(c["harmonics_scale"] < c["J"] for c in configs.values()), case
        assert any(c["dj"] < c["J"] for c in configs.values()), case
        # OP-30: channel 1 has no auto statistics, so its cross S1 are NaN after normalisation.
        matrix = np.array(configs["cross_matrix"]["cross_matrix"])
        assert not matrix[1, 1], case
        assert matrix[1, 2], case
        assert np.isnan(fixture["cross_matrix_store_S1"][0, 1, 2]).all(), case
        # OP-3: an empty mean reaches scale_cosine: a harmonic is NaN at (k, a) with k + a < J,
        # where the reparametrisation reads a scale pair of the index set.
        n_scales = configs["deep_open"]["J"]
        s3 = fixture["deep_open_iso_scale_S3"][0, 0, 0, :, :, 0]
        inside = np.add.outer(np.arange(s3.shape[0]), np.arange(s3.shape[1])) < n_scales
        assert np.isnan(s3[inside]).any(), case
