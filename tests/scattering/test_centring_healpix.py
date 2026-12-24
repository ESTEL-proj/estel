"""The centring of the statistics of HEALPix data (maths.md M-COV, M-WIN, M-MASK-HEALPIX; LF33), as
``test_centring.py`` on 1D and 2D data.

- **The regimes of the plan** (M-COV, "Cost", "What the plan centres"): it proves no mean zero, even
  on the full sky without a mask, so that every S2, S3 and S4 is corrected. HEALPix data have no
  border: without a mask, on the full sky or a partial one, every window is the whole level, one
  plain sum per map; with a mask, the 0/1 windows of the level.
- **ESTEL against the oracle** (``healpix.spec_apply_healpix``, centred since LF33): the full sky
  and a partial sky, without and with a mask, one channel and a cross pair, raw and normalised.
- **Windows of one pixel** (M-COV, "The window"): four pixels of a partial sky leave one at the
  coarse scale, left out as in the oracle.
- **Single precision**: the corrections in float32 against float64 on a full sky, in the full tier.

The shift x → x + c: ``tests/invariance/test_invariances.py``.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import DataHealpix, STOperator, _config
from estel._spec import common, healpix
from estel.backend import _registry
from estel.scattering._plan import STPlanSingleDomain
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-COV", "M-WIN", "M-MASK-HEALPIX")
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")
PARTIAL = np.arange(40, 150)
"""A partial sky of ``nside`` 4 across the north cap and the equatorial faces."""


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _data(
    n_channels: int,
    cell_ids: NDArray[np.int64] | None = None,
    masked: bool = False,
    depth: int = 2,
) -> DataHealpix:
    """A seeded sky of nonzero mean; ``masked``, NaN at the NESTED pixel 63 of ``nside`` 4, which
    leaves 4 pixels to the map of the pair (0, 1) at the coarse level, with L = 4, on the full sky,
    where none leaves more, and on :data:`PARTIAL`."""
    pixels = np.arange(12 * 4**depth) if cell_ids is None else cell_ids
    field = np.random.default_rng(3).standard_normal((1, n_channels, pixels.size)) + 0.7
    mask = None
    if masked:
        mask = pixels == 63
        field = np.where(mask, np.nan, field)
    return DataHealpix(field, mask=mask, depth=depth, cell_ids=cell_ids)


def _operator(data: DataHealpix, L: int, standardize: bool = False) -> STOperator:  # noqa: N803
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # M-COV: tested below
        return STOperator(data, 2, L, standardize=standardize)


def _plan(operator: STOperator) -> STPlanSingleDomain:
    plan = operator.plan
    assert isinstance(plan, STPlanSingleDomain)
    return plan


# ---------------------------------------------------------------------- the regimes of the plan


@pytest.mark.parametrize("cell_ids", [None, PARTIAL], ids=["full", "partial"])
def test_a_sky_without_mask_takes_one_plain_sum_per_map(
    cell_ids: NDArray[np.int64] | None,
) -> None:
    """Without a mask, on the full sky, whose ``pbc`` is True, as on a partial one: nothing is
    proved, and every window is the whole level. The plan holds that one window per scale j3, as its
    bounds, the low-pass scale J included (maths.md M-LOWPASS), and neither the plan nor the
    filters hold a 0/1 map."""
    data = _data(1, cell_ids)
    assert data.pbc is (cell_ids is None)
    operator = _operator(data, 2)
    plan = _plan(operator)
    assert plan.centring.regime == "slices"
    assert plan.centring.corrects
    assert set(plan.centring.second_layer) == set(plan.second_layer) == {0, 1, 2}
    for j3, means in plan.centring.second_layer.items():
        (npix,) = plan.wavelets.level_shapes[plan.wavelets.level_of(j3)]
        assert means.boxes == (((0, npix),),)
        np.testing.assert_array_equal(means.counts, [[npix]])
        assert plan.second_layer[j3].windows == ()
        assert operator.filters.second_layer[j3] is None  # type: ignore[attr-defined]
        assert plan.first_layer[j3].kind == "full"


@pytest.mark.parametrize("cell_ids", [None, PARTIAL], ids=["full", "partial"])
def test_a_masked_sky_takes_its_means_with_the_windows_of_the_level(
    cell_ids: NDArray[np.int64] | None,
) -> None:
    """With a mask: the windows of the means are the distinct 0/1 maps of the level, those of the
    oracle's maps (the low-pass band at J included, maths.md M-LOWPASS), one product of the zeroed
    maps with them; their intersections counted by the plan."""
    data = _data(1, cell_ids, masked=True)
    plan = _plan(_operator(data, 2))
    assert plan.centring.regime == "weights"
    assert set(plan.centring.second_layer) == {0, 1, 2}
    zero = np.zeros((1, 1, data.shape[-1]))
    wavelet = healpix.spec_windows_centred_healpix(
        2, healpix.spec_maps_linear_healpix(zero, 4, cell_ids, 2, 2, data.mask)
    )
    lowpass = healpix.spec_windows_lowpass_healpix(
        2, healpix.spec_maps_lowpass_linear_healpix(zero, 4, cell_ids, 2, 2, data.mask)
    )
    oracle = {
        j3: [wavelet["first"][j3], *(wavelet["second"][j2, j3] for j2 in range(j3 + 1))]
        for j3 in (0, 1)
    }
    oracle[2] = list(lowpass["maps"].values())
    for j3, means in plan.centring.second_layer.items():
        windows = plan.second_layer[j3].windows
        assert len(windows) == len({w.tobytes() for w in oracle[j3]})
        assert means.boxes == ()
        expected = [[float((a * b).sum()) for b in windows] for a in windows]
        np.testing.assert_array_equal(means.counts, expected)


# ---------------------------------------------------------------------- ESTEL against the oracle


def _assert_equal(stats: Any, expected: dict[str, Any], spread: float) -> None:
    """Equal to the rounding of ``[rounding.float64]``, the largest value of each family the
    scale of its atol (of ``mean``, ``spread``, the standard deviation of the field), NaN at the
    same positions."""
    rtol, atol = ROUNDING["float64"]
    for family in FAMILIES:
        got, want = _numpy(stats.full_grid(family)), np.asarray(expected[family])
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want), family)
        finite = ~np.isnan(want)
        scale = spread if family == "mean" else float(np.max(np.abs(want[finite])))
        np.testing.assert_allclose(
            got[finite], want[finite], rtol=rtol, atol=atol * scale, err_msg=family
        )


@pytest.mark.parametrize(
    ("n_channels", "cell_ids", "masked", "L", "standardize"),
    [
        pytest.param(1, None, False, 4, False, id="full"),
        pytest.param(2, None, False, 2, True, id="full-cross-std"),
        pytest.param(1, None, True, 4, False, id="full-mask"),
        pytest.param(2, None, True, 2, False, id="full-mask-cross"),
        pytest.param(1, PARTIAL, False, 4, False, id="partial"),
        pytest.param(2, PARTIAL, False, 2, False, id="partial-cross"),
        pytest.param(1, PARTIAL, True, 4, True, id="partial-mask-std"),
        pytest.param(2, PARTIAL, True, 2, False, id="partial-mask-cross"),
    ],
)
def test_the_statistics_equal_the_oracle(
    n_channels: int,
    cell_ids: NDArray[np.int64] | None,
    masked: bool,
    L: int,  # noqa: N803
    standardize: bool,
) -> None:
    """``mean``, ``var`` and S1 to S4 of ESTEL, raw and with ``norm="self"``, equal those of the
    oracle, centred as M-COV says, at ``nside`` 4, J = 2. With one missing pixel every mean keeps
    four pixels or more, the pairs j2 < j3 included, whose window differs from that of the band
    map."""
    data = _data(n_channels, cell_ids, masked)
    operator = _operator(data, L, standardize)
    assert _plan(operator).one_pixel == _plan(operator).empty_s3_pairs == ()
    raw = healpix.spec_apply_healpix(
        _numpy(data.array), 4, cell_ids, data.mask, 2, L, norm="none", standardize=standardize
    )
    spread = float(np.sqrt(np.max(raw["var"])))
    _assert_equal(operator.apply(data, norm="none"), raw, spread)
    normalised = common.spec_normalize(raw, common.spec_reference(raw, False))
    _assert_equal(operator.apply(data, norm="self"), normalised, spread)


# ---------------------------------------------------------------------- windows of one pixel


@pytest.mark.parametrize("norm", ["none", "self"])
def test_the_means_over_one_pixel_are_left_out_as_in_the_oracle(norm: str) -> None:
    """The four pixels of depth 1 of one pixel of ``nside`` 1, J = 2: scale 1 has one pixel, and the
    low-pass scale 2 with it, at the same level (maths.md M-LOWPASS), so their S1 and S2 together,
    their S3 and their S4 are not computed (M-COV, "The window"), although the sky has no mask:
    named by the plan and by one warning, absent from the vector, NaN in the full grid exactly
    where the oracle has NaN; the other coefficients equal the oracle's, and the gradient is
    finite."""
    cell_ids = np.arange(4)
    data = _data(2, cell_ids, depth=1)
    with pytest.warns(UserWarning, match=r"^16 mean\(s\) have a single pixel left") as caught:
        operator = STOperator(data, 2, 2, standardize=False)
    assert len(caught) == 1
    assert _plan(operator).one_pixel == (
        ("S1", 1),
        ("S1", 2),
        *(("S3", j2, j3) for j3 in (1, 2) for j2 in range(j3 + 1)),
        *(("S4", j1, j2, j3) for j3 in (1, 2) for j2 in range(j3 + 1) for j1 in range(j2 + 1)),
    )
    assert _plan(operator).empty_scales == ()  # a scale over one pixel is not an empty one
    stats = operator.apply(data, norm=norm)
    assert np.isfinite(_numpy(stats.to_vector())).all()
    expected = healpix.spec_apply_healpix(
        _numpy(data.array), 2, cell_ids, None, 2, 2, norm=norm, standardize=False
    )
    _assert_equal(stats, expected, 1.0)
    for family in ("S1", "S2"):
        assert np.isnan(_numpy(stats.full_grid(family))[:, :, :, 1:]).all()

    backend = _registry.current_backend()
    other = _operator(data, 2)

    def loss(array: Any) -> Any:
        vector = other.apply(data.with_array(array), norm=norm).to_vector()
        return backend.xp.sum(vector**2)

    _, gradient = backend.value_and_grad(loss)(data.array)
    assert np.isfinite(_numpy(gradient)).all()


# ---------------------------------------------------------------------- single precision


@pytest.mark.slow
def test_float32_corrections_stay_within_the_float32_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The statistics in float32 against float64 on a white noise on the full sky at ``nside`` 32,
    without a mask, so that every S2, S3 and S4 is corrected on its coefficients (M-COV, "Numerical
    stability"): the error of each family, relative to its largest value, within
    ``[rounding.float32]``.

    Slow: two operators on 12,288 pixels with J = 4 and L = 4, in two precisions."""
    field = np.random.default_rng(2).standard_normal((1, 1, 12 * 32**2)) + 0.5
    found: dict[str, dict[str, NDArray[Any]]] = {}
    for dtype in ("float64", "float32"):
        monkeypatch.setattr(_config, "_dtype", dtype)
        data = DataHealpix(field)
        operator = STOperator(data, standardize=False)
        assert operator.J == 4
        stats = operator.apply(data, norm="none")
        found[dtype] = {f: _numpy(stats.full_grid(f)) for f in FAMILIES}
    rtol, _ = ROUNDING["float32"]
    for family in FAMILIES[1:]:
        want, got = found["float64"][family], found["float32"][family]
        finite = ~np.isnan(want)
        error = np.max(np.abs(got[finite] - want[finite])) / np.max(np.abs(want[finite]))
        assert error <= rtol, (family, error)
    # The terms of the low-pass scale J on their own, against their own largest value: they are a
    # small part of each family (maths.md M-LOWPASS).
    for family, n_scales in (("S1", 1), ("S2", 1), ("S3", 2), ("S4", 3)):
        last = 3 + n_scales - 1  # the last scale axis, that of the band
        want, got = (np.take(found[d][family], -1, axis=last) for d in ("float64", "float32"))
        finite = ~np.isnan(want)
        error = np.max(np.abs(got[finite] - want[finite])) / np.max(np.abs(want[finite]))
        assert error <= rtol, (family, "J", error)
