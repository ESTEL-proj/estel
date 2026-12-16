"""The centring of the statistics of 1D and 2D data (maths.md M-COV, M-WIN; LF33).

- **The three regimes of the plan** (M-COV, "Cost"): on a periodic domain without mask every
  mean is proved zero, and the plan holds no window and the filters no table, so that S1 to S4
  keep the values and the cost of 1.0.0; on non-periodic data without mask the windows of the
  means are rectangles, at most one per width, summed over slices; only with a mask are they the
  0/1 maps of the level, one product. HEALPix data keep the moments of 1.0.0 until LF33's pull
  request for them.
- **ESTEL against the oracle** (``cartesian.spec_apply``, centred since LF33): ``mean``,
  ``var`` and S1 to S4, 2D and 1D, periodic and open, with and without a mask, one channel and
  a cross pair, with and without ``standardize``, on the smallest data that reach every regime.
- **Periodic data without mask** keep S1 to S4 of 1.0.0, those of the uncentred oracle
  (``cartesian.spec_scattering``), and ``var`` is the variance.
- **Single precision**: the corrections in float32 against float64, on a white noise of
  1024 x 1024, the field of M-COV's table, open and with a mask.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data, Data1D, Data2D, DataHealpix, STOperator, _config
from estel._spec import cartesian
from estel.backend import _registry
from estel.scattering._plan import STPlanSingleDomain
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-COV", "M-WIN")
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _hole(spatial: tuple[int, ...]) -> NDArray[np.bool_]:
    """Two holes of missing pixels: one near a side, one inside."""
    mask = np.zeros(spatial, dtype=bool)
    if len(spatial) == 2:
        mask[1:3, 9:12] = True
        mask[8, 6] = True
    else:
        mask[3:5] = True
        mask[20] = True
    return mask


def _operator(data: Data, J: int, L: int, standardize: bool = False) -> STOperator:  # noqa: N803
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, a mask with no missing pixel
        return STOperator(
            data, J, L, standardize=standardize, compute_PS=False if data.ndim == 2 else None
        )


def _plan(operator: STOperator) -> STPlanSingleDomain:
    plan = operator.plan
    assert isinstance(plan, STPlanSingleDomain)
    return plan


# ---------------------------------------------------------------------- the regimes of the plan


def test_periodic_data_without_mask_take_no_mean() -> None:
    """Periodic, no mask: every mean is proved zero, the plan holds no window for them and the
    filters no table: no product with windows and no correction, the cost of 1.0.0."""
    data = Data2D(np.zeros((1, 1, 16, 16)), pbc=True)
    operator = _operator(data, 2, 4)
    centring = _plan(operator).centring
    assert centring is not None
    assert centring.regime == "proved"
    assert not centring.corrects
    assert dict(centring.second_layer) == {}
    assert dict(operator.filters.centring) == {}  # type: ignore[attr-defined]


@pytest.mark.parametrize("geometry", [Data2D, Data1D], ids=["2d", "1d"])
def test_open_data_without_mask_take_their_means_over_rectangles(geometry: type[Data]) -> None:
    """Non-periodic, no mask: the windows of the means are rectangles, at most one per width of
    M-CROP, summed over slices; the plan holds no 0/1 map for them."""
    spatial = (16, 16) if geometry is Data2D else (32,)
    operator = _operator(
        geometry(np.zeros((1, 1, *spatial)), pbc=False), 3 if spatial == (32,) else 2, 2
    )
    plan = _plan(operator)
    centring = plan.centring
    assert centring is not None
    assert centring.regime == "slices"
    assert set(centring.second_layer) == set(plan.second_layer)
    for means in centring.second_layer.values():
        assert means.boxes
        widths = [box[0][0] for box in means.boxes]  # the width is the start of each axis
        assert len(widths) == len(set(widths))
        assert all(len(box) == len(spatial) for box in means.boxes)
        assert means.counts.shape == (len(means.boxes),) * 2


def test_masked_data_take_their_means_with_the_windows_of_the_level() -> None:
    """With a mask: the windows of the means are the 0/1 maps of the level's maps, one product
    of the zeroed maps with them; their intersections counted by the plan."""
    data = Data2D(np.zeros((1, 1, 16, 16)), mask=_hole((16, 16)), pbc=True)
    plan = _plan(_operator(data, 2, 2))
    centring = plan.centring
    assert centring is not None
    assert centring.regime == "weights"
    for j3, means in centring.second_layer.items():
        windows = plan.second_layer[j3].windows
        assert means.boxes == ()
        assert means.counts.shape == (len(windows), len(windows))
        expected = [[float((a * b).sum()) for b in windows] for a in windows]
        np.testing.assert_array_equal(means.counts, expected)


def test_healpix_data_keep_the_moments_of_1_0_0() -> None:
    """HEALPix data are not centred in this pull request (LF33's pull request for them)."""
    data = DataHealpix(np.zeros((1, 1, 192)))
    assert _plan(_operator(data, 2, 1)).centring is None


# ---------------------------------------------------------------------- ESTEL against the oracle

CASES = [
    pytest.param(Data2D, (2, 1, 16, 16), False, False, 2, 4, False, id="2d-open"),
    # J = 3: at the level of j3 = 2 the arms have two widths, 2 px for j2 = 0 and 3 px for j2 = 1
    # and 2 (M-CROP), so a pair's window differs from its maps' own.
    pytest.param(Data2D, (1, 1, 32, 32), False, False, 3, 2, False, id="2d-open-two-widths"),
    pytest.param(Data2D, (2, 1, 16, 16), True, False, 2, 4, False, id="2d-periodic"),
    pytest.param(Data2D, (1, 2, 16, 16), False, True, 2, 2, False, id="2d-open-mask-cross"),
    pytest.param(Data2D, (1, 2, 16, 16), True, True, 2, 2, True, id="2d-periodic-mask-cross-std"),
    pytest.param(Data1D, (2, 1, 32), False, False, 3, 2, True, id="1d-open-std"),
    pytest.param(Data1D, (1, 2, 32), False, True, 3, 2, False, id="1d-open-mask-cross"),
    pytest.param(Data1D, (2, 1, 32), True, False, 3, 2, False, id="1d-periodic"),
]


@pytest.mark.parametrize(("geometry", "shape", "pbc", "masked", "J", "L", "standardize"), CASES)
def test_the_statistics_equal_the_oracle(
    geometry: type[Data],
    shape: tuple[int, ...],
    pbc: bool,
    masked: bool,
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    standardize: bool,
) -> None:
    """``mean``, ``var`` and S1 to S4 of ESTEL equal those of the oracle, centred as M-COV
    says, to the rounding of ``[rounding.float64]``, the largest value of each family the
    scale of its atol (of ``mean``, the standard deviation of the field)."""
    rng = np.random.default_rng(0)
    field = rng.standard_normal(shape) + 0.7
    mask = _hole(shape[2:]) if masked else None
    if mask is not None:
        field = np.where(mask, np.nan, field)
    data = geometry(field, mask=mask, pbc=pbc)
    stats = _operator(data, J, L, standardize).apply(data, norm="none")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = cartesian.spec_apply(
            field, len(shape) - 2, pbc, mask, J, L, norm="none", standardize=standardize
        )
    rtol, atol = ROUNDING["float64"]
    for family in FAMILIES:
        got, want = _numpy(stats.full_grid(family)), np.asarray(expected[family])
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want), family)
        finite = ~np.isnan(want)
        scale = (
            float(np.sqrt(np.max(np.abs(expected["var"]))))
            if family == "mean"
            else float(np.max(np.abs(want[finite])))
        )
        np.testing.assert_allclose(
            got[finite], want[finite], rtol=rtol, atol=atol * scale, err_msg=family
        )


@pytest.mark.parametrize(
    ("geometry", "shape", "J", "L"),
    [
        pytest.param(Data2D, (2, 1, 16, 16), 2, 4, id="2d"),
        pytest.param(Data1D, (2, 1, 32), 3, 2, id="1d"),
    ],
)
def test_periodic_data_without_mask_keep_the_statistics_of_1_0_0(
    geometry: type[Data],
    shape: tuple[int, ...],
    J: int,  # noqa: N803
    L: int,  # noqa: N803
) -> None:
    """Periodic, no mask: S1 to S4 are those of 1.0.0, the uncentred oracle
    (``cartesian.spec_scattering``) on the field as given, its mean not removed: the wavelets
    sum to zero (M-COV, "Zero sums"), and no mean is corrected. ``var`` is the variance, no
    longer the second moment (OP-11)."""
    field = np.random.default_rng(1).standard_normal(shape) + 0.7
    data = geometry(field, pbc=True)
    stats = _operator(data, J, L).apply(data, norm="none")
    expected = cartesian.spec_scattering(field, len(shape) - 2, J, L, True)
    rtol, atol = ROUNDING["float64"]
    for family in ("S1", "S2", "S3", "S4"):
        want = np.asarray(expected[family])
        finite = ~np.isnan(want)
        got = _numpy(stats.full_grid(family))[finite]
        scale = float(np.max(np.abs(want[finite])))
        np.testing.assert_allclose(got, want[finite], rtol=rtol, atol=atol * scale, err_msg=family)
    axes = tuple(range(2, len(shape)))
    variance = np.mean((field - field.mean(axis=axes, keepdims=True)) ** 2, axis=axes)
    np.testing.assert_allclose(_numpy(stats.full_grid("var")), variance, rtol=rtol)


# ---------------------------------------------------------------------- single precision


@pytest.mark.slow
def test_float32_corrections_stay_within_the_float32_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The statistics in float32 against float64 on a white noise of 1024 x 1024, the field of
    M-COV's table ("Numerical stability"), open and with a mask, so that every S2, S3 and S4 is
    corrected on its coefficients: the error of each family, relative to its largest value,
    within ``[rounding.float32]``.

    Slow: two operators on 1024 x 1024 pixels with J = 5 and L = 4, in two precisions."""
    spatial = (1024, 1024)
    field = np.random.default_rng(2).standard_normal((1, 1, *spatial)) + 0.5
    mask = np.zeros(spatial, dtype=bool)
    mask[100:180, 600:700] = True
    mask[500:520, 50:90] = True
    field = np.where(mask, np.nan, field)
    found: dict[str, dict[str, NDArray[Any]]] = {}
    for dtype in ("float64", "float32"):
        monkeypatch.setattr(_config, "_dtype", dtype)
        data = Data2D(field, mask=mask, pbc=False)
        stats = _operator(data, 5, 4).apply(data, norm="none")
        found[dtype] = {f: _numpy(stats.full_grid(f)) for f in FAMILIES}
    rtol, _ = ROUNDING["float32"]
    for family in ("var", "S1", "S2", "S3", "S4"):
        want, got = found["float64"][family], found["float32"][family]
        finite = ~np.isnan(want)
        error = np.max(np.abs(got[finite] - want[finite])) / np.max(np.abs(want[finite]))
        assert error <= rtol, (family, error)
