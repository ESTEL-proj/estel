"""Parity of the vanilla scattering statistics with STL (task T2.4, issue #16; maths.md M-MOM,
M-W1, M-S1 to M-S4, M-CHAN, M-MEAN; OP-3, OP-26, OP-27, OP-30; and, with finding P2A-13,
M-WAV-2D, M-DEF, M-DOWN-MASK, M-BORDER, OP-9, OP-13, OP-22).

The fixtures ``scattering_2d`` (STL `master`) and ``scattering_1d`` (STL `2D+1D`) hold STL's
statistics, without normalisation and without spectrum, for each configuration of their case
(``tools/stl_parity/cases/``): periodic and open, with and without missing values, two channels
with every pair, a custom ``cross_matrix``, standardised data, L = 2 in 1D, and a deep
open configuration where some means have no valid pixel. Two more 2D fixtures of STL `master`
(finding P2A-13 of the final review of step 1) leave the square grids at L = 4 of the others:
``scattering_l2_2d``, L = 2 (the steerable constant c_L / c_4, the angular power and the
orientations of M-WAV-2D; OP-9, OP-22), and ``scattering_rect_2d``, a 32 x 64 grid (each axis
downsampled and masked, the default J and a border too large for the coarsest level both read
from the shorter axis, one width cropped on both; M-DEF, OP-13), periodic and open, the open
rectangle with missing values. ESTEL's ``STOperator`` is
built with the same parameters on the stored input, ``standardize`` as STL's, and applied
with ``norm="none"`` (STL's ``vanilla``),
and every family of the ``STStatistics`` it returns is compared with ``assert_parity``: same
full-grid shape, NaN at the same positions (structural, channel pairs not computed, empty
means), values within the tolerances of transfer document, Part II, §14.3.

The operator runs in the run's dtype: float64 is the parity check of transfer document, Part II,
§14.3 (rtol 1e-10), float32 its secondary check (rtol 1e-5), both with atol = 0.1 x rtol x max|STL|
(issue #66). ``mean``, whose theoretical value may be zero (standardised data), takes the standard
deviation of the data as its scale instead: atol = 0.1 x rtol x sqrt(max(var)) (transfer document,
Part II, §14.3).

The families whose values LF57 changed on purpose (maths.md M-CROP), S3 and S4 of the open
configurations, and LF33 (maths.md M-COV), var where the data mean is not zero, S2 to S4 on open
or masked data and the S1 means of masked 2D data that moved, are no longer compared
(``tests/parity/_compare.py``, ``REMOVED``); every other family and S1 mean of every
configuration, and every check of the fixtures, stay. STL has no low-pass scale: ESTEL's grids are
compared with STL's on the wavelet terms, every entry of STL's (LF6; ``wavelet_terms``). The
cross-channel S1, whose ε is relative to each map since LF28 (maths.md M-S1-EPS), is left out in
every configuration in float64 (``without_cross_s1``); it stays in float32, and the auto S1 in
both.

Slow: the configuration ``scattering_2d`` ``deep_open`` (64 x 64 pixels, J = 4) runs in the full
tier only (``MARKS``).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data, Data1D, Data2D, STOperator, STStatistics, _config
from estel.backend._protocol import DType
from tests.parity._compare import (
    SCALE_AXES,
    assert_parity,
    compares,
    load_fixture,
    read_manifest,
    wavelet_terms,
    without_cross_s1,
    without_removed_means,
)

CASES: dict[str, type[Data]] = {
    "scattering_2d": Data2D,
    "scattering_1d": Data1D,
    "scattering_l2_2d": Data2D,
    "scattering_rect_2d": Data2D,
}
CASES_T24 = ("scattering_2d", "scattering_1d")
"""The fixtures of task T2.4, whose configurations cover the cells of transfer document, Part II,
§14.4 that T2.4 owns."""
FAMILIES = ("var", "S1", "S2", "S3", "S4")
pytestmark = pytest.mark.maths(
    "M-MOM", "M-W1", "M-S1", "M-S2", "M-S3", "M-S4", "M-CHAN", "M-MEAN", "M-WAV-2D", "M-DEF",
    "M-DOWN-MASK", "M-BORDER",
)  # fmt: skip
# Tiers (reference, §5.4): the 64 x 64, J = 4 configuration is large, so slow; one representative
# configuration per dimension also runs in float32, and the 2D one on JAX. The 2D periodic cases
# of the parity tests share one xdist worker (``--dist loadgroup``), where JAX compiles their
# operations once: they have the same shapes.
MARKS = {
    ("scattering_2d", "deep_open"): (pytest.mark.slow,),
    ("scattering_2d", "periodic"): (
        pytest.mark.dtype,
        pytest.mark.jax_smoke,
        pytest.mark.xdist_group("parity_2d_periodic"),
    ),
    ("scattering_1d", "periodic"): (pytest.mark.dtype,),
}


@pytest.fixture(autouse=True)
def _run_dtype(monkeypatch: pytest.MonkeyPatch, dtype: DType) -> None:
    """Data and operators in the run's dtype."""
    monkeypatch.setattr(_config, "_dtype", dtype)


def _parameters(case: str) -> dict[str, Any]:
    parameters: dict[str, Any] = read_manifest()[f"{case}.npz"]["parameters"]
    return parameters


def _configs() -> list[Any]:
    return [
        pytest.param(case, name, marks=MARKS.get((case, name), ()))
        for case in sorted(CASES)
        for name in _parameters(case)["configs"]
    ]


def _statistics(
    case: str, name: str, fixture: dict[str, NDArray[Any]]
) -> tuple[STStatistics, dict[str, Any]]:
    parameters = _parameters(case)
    config = parameters["configs"][name]
    mask = fixture[f"{name}_mask"] > 0 if f"{name}_mask" in fixture else None
    data = CASES[case](fixture[f"{name}_field"], mask=mask, pbc=config["pbc"])
    matrix = config.get("cross_matrix")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3 and OP-13, tested in tests/scattering
        operator = STOperator(
            data,
            config.get("J"),  # None: the default J (M-DEF), for a configuration without one
            config.get("L", parameters["L"]),
            standardize=config.get("standardize", False),
            cross_matrix=None if matrix is None else np.array(matrix, dtype=bool),
            compute_PS=False,
        )
    return operator.apply(data, norm="none"), config


@pytest.mark.parametrize(("case", "name"), _configs())
def test_statistics_equal_stl(case: str, name: str, dtype: DType) -> None:
    """Every family of every configuration but those whose values changed on purpose
    (``compares``)."""
    fixture = load_fixture(case)
    values, config = _statistics(case, name, fixture)
    expected_kind = {"float32": ("float32", "complex64"), "float64": ("float64", "complex128")}
    real, complex_ = expected_kind[dtype]
    # mean has the units of the data and may be zero in theory (standardised data), so its scale
    # is their standard deviation, sqrt(max(var)) (transfer document, Part II, §14.3).
    mean = np.asarray(values.full_grid("mean"))
    assert mean.dtype == np.dtype(real)
    scale = float(np.sqrt(np.max(fixture[f"{name}_var"])))
    assert_parity(mean, fixture[f"{name}_mean"], dtype, scale=scale)
    for family in FAMILIES:
        actual = np.asarray(values.full_grid(family))
        assert actual.dtype == np.dtype(real if family == "var" else complex_), family
        expected = fixture[f"{name}_{family}"]
        if family in SCALE_AXES:  # STL has no low-pass scale (LF6): its terms are the wavelets'
            actual = wavelet_terms(actual, expected, family)
        if family == "S1":
            # The S1 means removed one by one (the keys ("S1", j) of REMOVED), on both sides.
            actual = without_removed_means(actual, case, name)
            expected = without_removed_means(expected, case, name)
            # The cross S1, whose ε is no longer STL's (LF28; M-S1-EPS), on both sides.
            actual, expected = (without_cross_s1(g, dtype) for g in (actual, expected))
        if compares(case, name, family):
            assert_parity(actual, expected, dtype)
    if config.get("standardize", False):
        assert values._standardization is not None
        for key, removed in zip(
            ("mean_pre_std", "std_pre_std"), values._standardization, strict=True
        ):
            assert_parity(np.asarray(removed), fixture[f"{name}_{key}"], dtype)
    else:
        assert values._standardization is None


def test_fixtures_cover_the_cells_of_t24() -> None:
    """The configurations are useful only if they exercise what they are named for: missing
    values, empty means (NaN beyond the structural ones), the custom channel matrix."""
    for case in CASES_T24:
        configs = _parameters(case)["configs"]
        fixture = load_fixture(case)
        assert any("mask" in c and c["pbc"] for c in configs.values()), case
        assert any("mask" in c and not c["pbc"] for c in configs.values()), case
        assert any(c.get("standardize") for c in configs.values()), case
        matrix = np.array(configs["cross_matrix"]["cross_matrix"])
        assert not matrix[1, 1], case  # channel 1: cross only (OP-30)
        assert matrix[1, 2], case
        # The deep open configuration has NaN S3 within j2 <= j3, where STL divides 0 by 0.
        s3 = fixture["deep_open_S3"][0, 0, 0, :, :, 0, 0]
        upper = np.triu(np.ones(s3.shape, dtype=bool))
        assert np.isnan(s3[upper]).any(), case


def test_fixtures_of_p2a_13_leave_the_square_grids_at_l4() -> None:
    """The two fixtures of finding P2A-13 exercise what they are named for: L = 2, and a
    rectangular grid with the default J and with missing values; each open configuration has the
    coefficients whose border is reduced (OP-13), S3 and S4 at the coarsest level, finite, so that
    they are compared on their values, and the open rectangle every S3 and S4 across scales."""
    l2 = _parameters("scattering_l2_2d")
    assert l2["L"] == 2
    assert np.isfinite(load_fixture("scattering_l2_2d")["open_S3"][..., 2, 2, :, :]).all()
    rect = _parameters("scattering_rect_2d")
    fixture = load_fixture("scattering_rect_2d")
    shapes = {tuple(fixture[f"{name}_field"].shape[2:]) for name in rect["configs"]}
    assert all(n1 != n2 for n1, n2 in shapes), shapes
    assert "J" not in rect["configs"]["periodic"]
    assert "mask" in rect["configs"]["masked_open"]
    assert not rect["configs"]["masked_open"]["pbc"]
    s3, s4 = fixture["masked_open_S3"], fixture["masked_open_S4"]
    j = np.arange(s3.shape[3])
    assert np.isfinite(s3[..., j[:, None] <= j[None, :], :, :]).all()  # every j2 <= j3
    assert np.isfinite(s4[..., 0, 1, 2, :, :, :]).all()  # three scales
    assert np.isfinite(s4[..., 2, 2, 2, :, :, :]).all()  # the coarsest level
