"""The centring of the statistics of 1D and 2D data (maths.md M-COV, M-WIN; LF33).

- **The three regimes of the plan** (M-COV, "Cost"): on a periodic domain without mask every
  mean is proved zero, and the plan holds no window and the filters no table, so that S1 to S4
  keep the values and the cost of 1.0.0; on non-periodic data without mask the windows of the
  means are rectangles, at most one per width, summed over slices; only with a mask are they the
  0/1 maps of the level, one product. HEALPix data: ``test_centring_healpix.py``.
- **ESTEL against the oracle** (``cartesian.spec_apply``, centred since LF33): ``mean``,
  ``var`` and S1 to S4, 2D and 1D, periodic and open, with and without a mask, one channel and
  a cross pair, with and without ``standardize``, on the smallest data that reach every regime.
- **Periodic data without mask** keep S1 to S4 of 1.0.0, those of the uncentred oracle
  (``cartesian.spec_scattering``, whose cross S1 takes the ε of M-S1-EPS since LF28), and ``var``
  is the variance.
- **Windows of one pixel** (M-COV, "The window"): the means left out, as in the oracle, with a
  warning of their own.
- **Single precision**: the corrections in float32 against float64, on a white noise of
  1024 x 1024, the field of M-COV's table, open and with a mask.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data, Data1D, Data2D, STOperator, _config
from estel._spec import cartesian
from estel.backend import _registry
from estel.data import _moments
from estel.scattering._loop import field_moments, means_over_maps, window_sums
from estel.scattering._plan import STPlanSingleDomain, _check_empty_means
from estel.scattering._zero_terms import InternalInconsistencyWarning
from tests._tolerances import ROUNDING
from tests.parity._compare import wavelet_terms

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
        return STOperator(data, J, L, standardize=standardize, compute_PS=False)


def _plan(operator: STOperator) -> STPlanSingleDomain:
    plan = operator.plan
    assert isinstance(plan, STPlanSingleDomain)
    return plan


# ---------------------------------------------------------------------- the regimes of the plan


def test_periodic_data_without_mask_take_no_mean() -> None:
    """Periodic, no mask: the mean of every wavelet map is proved zero, the plan holds no window
    for them and the filters no table: no product with windows and no correction, the cost of
    1.0.0. The arms of the low-pass scale J are low-pass maps of moduli: every S4 at J is
    corrected over the whole level, and no S3, the mean of X being proved zero (M-LOWPASS)."""
    data = Data2D(np.zeros((1, 1, 16, 16)), pbc=True)
    operator = _operator(data, 2, 4)
    centring = _plan(operator).centring
    assert centring.regime == "proved"
    assert not centring.corrects
    assert [centring.corrects_second(j3) for j3 in (0, 1, 2)] == [False, False, True]
    assert set(centring.second_layer) == {2}
    assert centring.second_layer[2].band_window is None
    assert centring.second_layer[2].boxes == (((0, 8), (0, 8)),)
    assert set(operator.filters.centring) <= {2}  # type: ignore[attr-defined]


@pytest.mark.parametrize("geometry", [Data2D, Data1D], ids=["2d", "1d"])
def test_open_data_without_mask_take_their_means_over_rectangles(geometry: type[Data]) -> None:
    """Non-periodic, no mask: the windows of the means are rectangles, at most one per width of
    M-CROP, or per pair of widths after a low-pass filter (M-LOWPASS, "Windows"), summed over
    slices; the plan holds no 0/1 map for them."""
    spatial = (16, 16) if geometry is Data2D else (32,)
    operator = _operator(
        geometry(np.zeros((1, 1, *spatial)), pbc=False), 3 if spatial == (32,) else 2, 2
    )
    plan = _plan(operator)
    centring = plan.centring
    assert centring.regime == "slices"
    assert set(centring.second_layer) == set(plan.second_layer)
    for j3, means in centring.second_layer.items():
        assert means.boxes
        starts = [box[0][0] for box in means.boxes]  # the width is the start of each axis
        distinct = starts if j3 < plan.J else [box[0] for box in means.boxes]
        assert len(distinct) == len(set(distinct))
        assert all(len(box) == len(spatial) for box in means.boxes)
        assert means.counts.shape == (len(means.boxes),) * 2


def test_masked_data_take_their_means_with_the_windows_of_the_level() -> None:
    """With a mask: the windows of the means are the 0/1 maps of the level's maps, one product
    of the zeroed maps with them; their intersections counted by the plan."""
    data = Data2D(np.zeros((1, 1, 16, 16)), mask=_hole((16, 16)), pbc=True)
    plan = _plan(_operator(data, 2, 2))
    centring = plan.centring
    assert centring.regime == "weights"
    for j3, means in centring.second_layer.items():
        windows = plan.second_layer[j3].windows
        assert means.boxes == ()
        assert means.counts.shape == (len(windows), len(windows))
        expected = [[float((a * b).sum()) for b in windows] for a in windows]
        np.testing.assert_array_equal(means.counts, expected)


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
    """Periodic, no mask: S1 to S4 at the wavelet scales are those of 1.0.0 (the ε of the cross S1
    apart: M-S1-EPS), the uncentred oracle (``cartesian.spec_scattering``) on the field as given,
    its mean not removed: the wavelets sum to zero (M-COV, "Zero sums"), and no mean is corrected.
    ``var`` is the variance, no longer the second moment (OP-11)."""
    field = np.random.default_rng(1).standard_normal(shape) + 0.7
    data = geometry(field, pbc=True)
    stats = _operator(data, J, L).apply(data, norm="none")
    expected = cartesian.spec_scattering(field, len(shape) - 2, J, L, True)
    rtol, atol = ROUNDING["float64"]
    for family in ("S1", "S2", "S3", "S4"):
        want = np.asarray(expected[family])
        finite = ~np.isnan(want)
        got = wavelet_terms(_numpy(stats.full_grid(family)), want, family)[finite]
        scale = float(np.max(np.abs(want[finite])))
        np.testing.assert_allclose(got, want[finite], rtol=rtol, atol=atol * scale, err_msg=family)
    axes = tuple(range(2, len(shape)))
    variance = np.mean((field - field.mean(axis=axes, keepdims=True)) ** 2, axis=axes)
    np.testing.assert_allclose(_numpy(stats.full_grid("var")), variance, rtol=rtol)


# ---------------------------------------------------------------------- windows of one pixel

ONE_PIXEL = [
    # The window of W_2 x keeps one pixel, as in TestOnePixel (tests/spec); four means keep none.
    pytest.param(
        Data1D,
        (1, 2, 32),
        ((7,), (8,), (9,)),
        3,
        (
            ("S1", 2),
            *(("S3", j2, 2) for j2 in (0, 1)),
            *(("S4", j1, j2, 2) for j1, j2 in ((0, 0), (0, 1), (1, 1))),
        ),
        (),
        id="1d-scale",
    ),
    # One pair only: its two maps keep 3 and 7 pixels.
    pytest.param(
        Data2D,
        (1, 1, 20, 20),
        ((2, 2), (2, 3), (14, 19), (17, 8)),
        2,
        (("S4", 0, 1, 1),),
        (),
        id="2d-pair",
    ),
    # Scale 1 keeps no pixel and S1 at 0 one: S3 keeps S3[J; J] alone, and no wavelet term.
    pytest.param(
        Data1D,
        (1, 1, 8),
        ((2,),),
        2,
        (("S1", 0), ("S3", 0, 2), ("S4", 0, 0, 2)),
        (1,),
        id="1d-no-wavelet-term",
    ),
]


def _with_missing(
    geometry: type[Data], shape: tuple[int, ...], missing: tuple[tuple[int, ...], ...]
) -> Data:
    """Non-periodic data of ``shape`` with the pixels ``missing`` masked."""
    mask = np.zeros(shape[2:], dtype=bool)
    mask[tuple(np.array(missing).T)] = True
    field = np.random.default_rng(3).standard_normal(shape) + 0.7
    return geometry(np.where(mask, np.nan, field), mask=mask, pbc=False)


@pytest.mark.parametrize("norm", ["none", "self"])
@pytest.mark.parametrize(
    ("geometry", "shape", "missing", "J", "one_pixel", "empty_scales"), ONE_PIXEL
)
def test_the_means_over_one_pixel_are_left_out_as_in_the_oracle(
    geometry: type[Data],
    shape: tuple[int, ...],
    missing: tuple[tuple[int, ...], ...],
    J: int,  # noqa: N803
    one_pixel: tuple[tuple[Any, ...], ...],
    empty_scales: tuple[int, ...],
    norm: str,
) -> None:
    """Over a window of one pixel (M-COV, "The window"), S1 and S2 together, S3 and S4 are not
    computed: named by the plan, absent from the vector, NaN in the full grid exactly where the
    oracle has NaN, raw and normalised, even where no wavelet term of a family is left; the
    other coefficients equal the oracle's, and the gradient of the statistics is finite."""
    data = _with_missing(geometry, shape, missing)
    operator = _operator(data, J, 2)
    assert _plan(operator).one_pixel == one_pixel
    # A scale over one pixel is not an empty one.
    assert _plan(operator).empty_scales == empty_scales
    stats = operator.apply(data, norm=norm)
    backend = _registry.current_backend()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = cartesian.spec_apply(
            _numpy(data.array), len(shape) - 2, False, data.mask, J, 2, norm=norm, standardize=False
        )
    rtol, atol = ROUNDING["float64"]
    for family in FAMILIES:
        got, want = _numpy(stats.full_grid(family)), np.asarray(expected[family])
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want), family)
        finite = ~np.isnan(want)
        scale = float(np.max(np.abs(want[finite]), initial=0.0))
        np.testing.assert_allclose(
            got[finite], want[finite], rtol=rtol, atol=atol * scale, err_msg=family
        )
    if empty_scales:  # of S3, the term of the low-pass filter alone, raw and normalised
        kept = np.argwhere(~np.isnan(_numpy(stats.full_grid("S3"))))
        np.testing.assert_array_equal(np.unique(kept[:, 3:5], axis=0), [[J, J]])
    for name, *scales in one_pixel:
        for family in ("S1", "S2") if name == "S1" else (name,):
            grid = _numpy(stats.full_grid(family))
            assert np.isnan(grid[(slice(None),) * 3 + tuple(scales)]).all(), (family, scales)

    other = _operator(data, J, 2)

    def loss(array: Any) -> Any:
        vector = other.apply(data.with_array(array), norm=norm).to_vector()
        return backend.xp.sum(vector**2)

    _, gradient = backend.value_and_grad(loss)(data.array)
    assert np.isfinite(_numpy(gradient)).all()


_ADVICE = (
    " Use a smaller J or data with fewer missing values: the mask grows at each layer, and, on 1D "
    "and 2D data and on the blocks of a tensor product that are not periodic, the border crop "
    "grows with depth (pbc=True if they are periodic)."
)


@pytest.mark.parametrize(
    ("case", "n_empty", "listed"),
    [
        pytest.param(
            0,
            4,
            "6 mean(s) have a single pixel left after the missing values and the border crop: S1 "
            "and S2 (j=2); S3 (j2=0, j3=2); S3 (j2=1, j3=2); S4 (j1=0, j2=0, j3=2); S4 (j1=0, "
            "j2=1, j3=2); S4 (j1=1, j2=1, j3=2).",
            id="1d-scale-and-empty",
        ),
        pytest.param(
            1,
            None,
            "1 mean(s) have a single pixel left after the missing values and the border crop: S4 "
            "(j1=0, j2=1, j3=1).",
            id="2d-pair",
        ),
    ],
)
def test_the_means_over_one_pixel_have_a_warning_of_their_own(
    case: int, n_empty: int | None, listed: str
) -> None:
    """One warning names the means over one pixel, apart from that of the empty windows, given
    once too when there are some; both point at the line that builds the operator."""
    geometry, shape, missing, J, *_ = ONE_PIXEL[case].values  # noqa: N806
    data = _with_missing(geometry, shape, missing)  # type: ignore[arg-type]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("error", InternalInconsistencyWarning)  # still an error here
        # L = 1 on 1D data, where L = 2 has a warning of its own (LF32); the windows are the same.
        L = 1 if geometry is Data1D else 2  # noqa: N806
        STOperator(data, J, L, compute_PS=False)  # type: ignore[arg-type]
    messages = [str(w.message) for w in caught]
    assert messages[-1] == (
        f"{listed} They are not computed, and their coefficients are NaN (maths.md M-COV, "
        '"The window"): over one pixel a covariance is 0 whatever the data, and S1 is the value '
        f"of that pixel, too noisy to be worth its cost.{_ADVICE}"
    )
    if n_empty is None:
        assert len(messages) == 1
    else:
        assert len(messages) == 2
        assert messages[0].startswith(f"{n_empty} mean(s) have no pixel left")
    assert all(w.filename == __file__ for w in caught)


def test_a_family_with_at_most_one_pixel_everywhere_is_an_error() -> None:
    """A family whose every mean has no pixel or one is refused, with "at most one pixel"; one
    whose every mean has none keeps its message (OP-3)."""
    means = ("moments", ("S1", 0), ("S1", 1), ("S3", 0, 0), ("S3", 0, 1), ("S4", 0, 0, 0))
    empty = {("S3", 0, 1)}
    with pytest.raises(ValueError, match=r"no S3 .* leave at most one pixel for any of them"):
        _check_empty_means(means, empty, 1, (("S3", 0, 0),))
    with pytest.raises(ValueError, match=r"no S3 .* leave no pixel for any of them"):
        _check_empty_means(means, {*empty, ("S3", 0, 0)}, 1, (("S1", 1),))
    # Three pixels: the mean of S3[J; J], which loses (0, 2), keeps one, the others none.
    with pytest.raises(ValueError, match=r"no S3 .* leave at most one pixel for any of them"):
        STOperator(Data1D(np.zeros((1, 1, 3)), pbc=False), 1, 1, compute_PS=False)


# ---------------------------------------------------------------------- single precision


@pytest.mark.parametrize("standardized", [False, True], ids=["raw", "standardized"])
@pytest.mark.parametrize("masked", [False, True], ids=["no-mask", "mask"])
def test_the_data_mean_left_in_single_precision_is_negligible(
    masked: bool, standardized: bool
) -> None:
    """Eight fields of 16 x 16 pixels of mean 300 and standard deviation 1, in float32: the data
    mean is removed twice (M-COV, "The data mean, first"), so that the mean left in the field is
    under 1e-6 of its standard deviation; one removal leaves up to 1e-5, the rounding of a mean
    of 300. The statistics of every geometry start from this field (``_loop.field_moments``)."""
    backend = _registry.current_backend()
    mask = _hole((16, 16)) if masked else np.zeros((16, 16), dtype=bool)
    field = np.where(mask, 0.0, np.random.default_rng(5).standard_normal((8, 1, 16, 16)) + 300.0)
    weights = backend.asarray(np.where(mask, 0.0, 1.0), "float32") if masked else None
    found = field_moments(
        backend.asarray(field, "float32"),
        weights,
        float((~mask).sum()),
        (-2, -1),
        standardized,
    )
    left = _numpy(found.x)
    assert left.dtype == np.float32
    valid = left.astype(np.float64)[..., ~mask]
    assert np.max(np.abs(valid.mean(-1)) / valid.std(-1)) < 1e-6


def test_the_window_sums_are_accumulated_in_double_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a mask and in single precision, the sums of the real and imaginary parts of the maps
    over the 0/1 windows add their blocks of pixels in double precision (M-COV, "Numerical
    stability"; ``data._moments.gram_sum``): of 10⁸, 1 and -10⁸, one pixel per block, the sum is
    1, where single precision gives 0."""
    backend = _registry.current_backend()
    monkeypatch.setattr(_moments, "GRAM_BLOCK", 1)
    row = np.array([1e8, 1.0, -1e8])
    maps = backend.asarray((row - 1j * row)[None], "complex64")  # one map of 3 pixels
    own = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    means = means_over_maps(list(own), (0,), None)
    found = _numpy(window_sums(backend, maps, means, backend.asarray(own, "float32"), 1))
    assert found.dtype == np.complex64
    np.testing.assert_array_equal(found, np.array([[1 - 1j, (1 - 1e8) * (1 - 1j)]], np.complex64))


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
