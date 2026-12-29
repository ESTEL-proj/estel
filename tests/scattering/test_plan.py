"""The ``STPlan``: index sets, levels, borders, masks and mean denominators (task T2.3,
issue #15; maths.md §1.3 to 1.5, M-MEAN).

The plan is NumPy float64 and does not depend on the backend or dtype of the run; the data are
built on the run's backend only because a Data object holds a backend array. Comparisons are
exact: weights are 0 or 1 and denominators are pixel counts. ``tests/parity/test_plan.py``
compares the same quantities with STL.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data, Data1D, Data2D
from estel.data._masks import build_mask_maps_cartesian
from estel.scattering._plan import STPlanSingleDomain, build_plan_single_domain
from estel.scattering._zero_terms import InternalInconsistencyWarning
from estel.wavelets._banks_cartesian import smoothing_kernel_cartesian
from estel.wavelets._operator import MeanWeights, border_width_cartesian

GEOMETRIES: dict[int, type[Data]] = {2: Data2D, 1: Data1D}


def _data(ndim: int, n: int, pbc: bool, mask: NDArray[np.bool_] | None = None) -> Data:
    return GEOMETRIES[ndim](np.zeros((n,) * ndim), mask=mask, pbc=pbc)


def _plan(data: Data, J: int, L: int = 4) -> STPlanSingleDomain:  # noqa: N803
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, tested on its own below
        return build_plan_single_domain(data, J, L)


def _all_means(plan: STPlanSingleDomain) -> list[MeanWeights]:
    return [plan.moments, *plan.first_layer.values(), *plan.s3.values(), *plan.s4.values()]


def _crop(shape: tuple[int, ...], border: int, end: int | None = None) -> NDArray[np.float64]:
    """The rectangle of maths.md M-CROP as weights, never reduced: empty when the width
    leaves no pixel. ``end``: the width at the end of the axes, when it is not that at their start
    (M-LOWPASS, "Windows")."""
    end = border if end is None else end
    if min(shape) <= border + end:
        return np.zeros(shape)
    return np.pad(np.ones(tuple(n - border - end for n in shape)), (border, end))


def _sparse_mask(ndim: int, n: int, seed: int = 3) -> NDArray[np.bool_]:
    """A few missing pixels, so that every mean of a small plan keeps valid pixels."""
    rng = np.random.default_rng(seed)
    mask: NDArray[np.bool_] = rng.random((n,) * ndim) < (0.002 if ndim == 2 else 0.02)
    return mask


# ---------------------------------------------------------------------- index sets and levels


@pytest.mark.parametrize("J", [1, 2, 4])
def test_index_sets_follow_stls_loops(J: int) -> None:  # noqa: N803
    """for j3: S1, S2 at j3; for j2 ≤ j3: S3 at (j2, j3); for j1 ≤ j2: S4 at (j1, j2, j3); the
    low-pass scale J, which STL does not have, last, with one orientation (M-LOWPASS)."""
    plan = _plan(_data(2, 32, pbc=True), J)
    n = J + 1
    loop_s3 = [(j2, j3) for j3 in range(n) for j2 in range(j3 + 1)]
    loop_s4 = [(j1, j2, j3) for j3 in range(n) for j2 in range(j3 + 1) for j1 in range(j2 + 1)]
    assert plan.scales == tuple(range(n))
    assert plan.has_lowpass
    assert [plan.orientations_at(j) for j in plan.scales] == [4] * J + [1]
    assert list(plan.s3_pairs) == loop_s3
    assert list(plan.s4_triples) == loop_s4
    assert len(plan.s3_pairs) == n * (n + 1) // 2
    assert len(plan.s4_triples) == math.comb(n + 2, 3)
    assert list(plan.first_layer) == list(plan.scales)
    assert list(plan.s3) == loop_s3
    assert list(plan.s4) == loop_s4


@pytest.mark.maths("M-DATA-2D", "M-DATA-1D")
@pytest.mark.parametrize("ndim", sorted(GEOMETRIES))
def test_levels_and_their_shapes(ndim: int) -> None:
    plan = _plan(_data(ndim, 32, pbc=False), 4, L=1)
    # In 1.0.0, scale j is computed at level d = j (maths.md M-NOT); the low-pass scale J is at
    # the level of the scale J - 1 (M-LOWPASS).
    assert plan.wavelets.scale_levels == (0, 1, 2, 3)
    assert plan.scale_levels == (0, 1, 2, 3, 3)
    level = plan.scale_levels
    assert plan.levels == (0, 1, 2, 3)
    assert plan.wavelets.level_shapes == tuple((32 // 2**d,) * ndim for d in range(4))
    assert (plan.J, plan.L, plan.wavelets.kernel_size, plan.ndim) == (4, 1, 5, ndim)
    assert plan.spatial_shape == (32,) * ndim
    assert plan.pbc is False
    # Every mean is taken at the level of the last convolution of its operands.
    assert plan.moments.level == 0
    assert all(w.level == level[j] for j, w in plan.first_layer.items())
    assert all(w.level == level[j3] for (_, j3), w in plan.s3.items())
    assert all(w.level == level[j3] for (_, _, j3), w in plan.s4.items())
    assert all(w.weights.shape == plan.wavelets.level_shapes[w.level] for w in _all_means(plan))


def test_lowpass_is_the_cascade_of_smoothing_kernels() -> None:
    """maths.md M-LOWPASS ("Realisation"): the low-pass filter of 2D and 1D data is the J-th
    smoothing of the cascade without its stride, at the level of the scale J - 1."""
    plan = _plan(_data(2, 32, pbc=True), 3)
    assert plan.wavelets.has_lowpass
    assert plan.wavelets.lowpass_level == 2


# ---------------------------------------------------------------------- borders


@pytest.mark.maths("M-BORDER")
def test_border_width_fully_flexible() -> None:
    """maths.md M-BORDER, written out for K = 5 (⌊K/2⌋ = 2), K = 3 and K = 7."""
    assert border_width_cartesian((), 0, 5, pbc=False) == 0
    assert border_width_cartesian((2,), 2, 5, pbc=True) == 0
    assert border_width_cartesian((1, 3), 3, 5, pbc=True) == 0
    # One convolution at j, read at level d: ⌈2^(j-d) · 2⌉.
    assert border_width_cartesian((0,), 0, 5, pbc=False) == 2
    assert border_width_cartesian((0,), 1, 5, pbc=False) == 1
    assert border_width_cartesian((0,), 2, 5, pbc=False) == 1  # ⌈0.5⌉
    assert border_width_cartesian((0,), 3, 5, pbc=False) == 1  # ⌈0.25⌉
    assert border_width_cartesian((3,), 3, 5, pbc=False) == 2
    # Two convolutions: β₁ = ⌈2^(j2-j3) · 2⌉, then ⌈2^(j3-d) · (β₁ + 2)⌉.
    assert border_width_cartesian((2, 2), 2, 5, pbc=False) == 4  # β₁ = 2
    assert border_width_cartesian((1, 2), 2, 5, pbc=False) == 3  # β₁ = 1
    assert border_width_cartesian((0, 3), 3, 5, pbc=False) == 3  # β₁ = ⌈0.25⌉ = 1
    assert border_width_cartesian((0, 1), 2, 5, pbc=False) == 2  # ⌈0.5 · (1 + 2)⌉
    assert border_width_cartesian((1,), 1, 3, pbc=False) == 1
    assert border_width_cartesian((1, 1), 1, 7, pbc=False) == 6
    assert border_width_cartesian((0, 2), 2, 7, pbc=False) == 4  # β₁ = ⌈0.25 · 3⌉ = 1
    with pytest.raises(ValueError, match="at most twice"):
        border_width_cartesian((0, 1, 2), 2, 5, pbc=False)


@pytest.mark.maths("M-CROP")
@pytest.mark.parametrize("ndim", sorted(GEOMETRIES))
def test_mean_borders_are_the_larger_of_the_operands(ndim: int) -> None:
    """The width of a mean is the larger of the widths of its maps (M-CROP, "A mean"), with
    the values of the entry for the kernels of 1.0.0: 2 px for W_j x; for ψ ⋆ U_j2 at the level
    of j3, in 2D (L = 4) 3 px when j3 - j2 ≤ 1 and 2 px otherwise, in 1D (L = 1) 3 px when
    j3 = j2 and 2 px otherwise. At the low-pass scale J (M-LOWPASS, "Windows"), the widths at the
    start and at the end are those of the operands each: (0, 1) for the low-pass map of the
    field, (0, 2) for that of its modulus, and for an arm the width of its modulus, at least 1
    at the end."""
    n, L = (64, 4) if ndim == 2 else (128, 1)  # noqa: N806
    J = 4  # noqa: N806
    plan = _plan(_data(ndim, n, pbc=False), J, L)
    width, sides = plan.wavelets.crop_width, plan.wavelets.crop_sides
    reach = 1 if ndim == 2 else 0
    assert plan.moments.border == plan.moments.border_end == 0
    assert all(width((j,), j) == 2 for j in range(J))
    assert (sides((J,), J - 1), sides((J, J), J - 1)) == ((0, 1), (0, 2))
    for j in range(J):
        beta = width((j,), J - 1)
        assert sides((j, J), J - 1) == (beta, max(beta, 1))
    for j2, j3 in (pair for pair in plan.s3 if pair[1] < J):
        assert width((j2, j3), j3) == (3 if j3 - j2 <= reach else 2)
    # Each mean, the scale of its level and its operands.
    means: list[tuple[MeanWeights, int, tuple[tuple[int, ...], ...]]] = [
        *((w, j, ((j,),)) for j, w in plan.first_layer.items()),
        *((w, j3, ((j2, j3), (j3,))) for (j2, j3), w in plan.s3.items()),
        *((w, j3, ((j1, j3), (j2, j3))) for (j1, j2, j3), w in plan.s4.items()),
    ]
    for w, j, operands in means:
        of_maps = [sides(history, plan.scale_levels[j]) for history in operands]
        assert (w.border, w.border_end) == tuple(map(max, *of_maps, (0, 0))), operands


@pytest.mark.maths("M-CROP", "M-MEAN")
@pytest.mark.parametrize("ndim", sorted(GEOMETRIES))
def test_weights_without_mask_are_the_crop(ndim: int) -> None:
    """Without missing values, the weights are the border crop and the denominators its size;
    with ``pbc`` nothing is cropped."""
    open_ = _plan(_data(ndim, 64, pbc=False), 4, L=1)
    periodic = _plan(_data(ndim, 64, pbc=True), 4, L=1)
    assert open_.wavelets.masks is None
    for w in _all_means(open_):
        expected = _crop(open_.wavelets.level_shapes[w.level], w.border, w.border_end)
        np.testing.assert_array_equal(w.weights, expected)
        assert w.denominator == expected.sum()
    for w in _all_means(periodic):
        assert w.border == w.border_end == 0
        assert np.all(w.weights == 1.0)
        assert w.denominator == w.weights.size
    assert open_.moments.denominator == 64**ndim
    assert open_.first_layer[0].denominator == 60**ndim


@pytest.mark.maths("M-CROP", "M-MEAN")
@pytest.mark.parametrize("ndim", sorted(GEOMETRIES))
def test_a_crop_too_large_leaves_the_mean_empty_with_one_warning(ndim: int) -> None:
    """M-CROP: at N = 32, J = 4, level 3 has 4 pixels per axis, too few for the widths 2 and
    3 of its means. No width is reduced (OP-13 removed): every mean of j3 = 3 is empty, NaN and
    not computed, and building the plan warns once, as for a mean with no valid pixel (OP-3).
    The low-pass scale 4, at the same level, loses less (M-LOWPASS, "Windows"): S1 and S2 keep 3
    pixels per axis, and the means with the arm of scale 3, of width 2, are empty."""
    data = _data(ndim, 32, pbc=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("error", InternalInconsistencyWarning)  # still an error here
        plan = build_plan_single_domain(data, 4, 1)
    # The means of the low-pass scale left with one pixel have a warning of their own (M-COV).
    messages = [str(w.message) for w in caught if "no pixel left" in str(w.message)]
    assert len(messages) == 1
    assert "OP-3" in messages[0]
    assert "OP-13" not in messages[0]
    wide = (2, 3) if ndim == 2 else (3,)  # the arms of width 2 at level 3, where j = 4 is too
    assert plan.empty_scales == (3,)
    assert plan.empty_s3_pairs == (*((j2, 3) for j2 in range(4)), *((j2, 4) for j2 in wide))
    assert plan.empty_s4_triples == tuple(
        t for t in plan.s4_triples if t[2] == 3 or (t[2] == 4 and {*t[:2]} & {*wide})
    )
    assert plan.first_layer[4].denominator == 3**ndim
    assert all(w.level < 3 for key, w in plan.s3.items() if key[1] < 4)
    assert all(w.level < 3 for key, w in plan.s4.items() if key[2] < 4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("error", InternalInconsistencyWarning)  # still an error here
        build_plan_single_domain(_data(ndim, 32, pbc=True), 4, 1)  # periodic: no crop
    # No crop, so no mean is empty; in 1D, level 3 is a periodic axis of 4 pixels, where the
    # terms of Φ U_J are 0 whatever the data (M-LOWPASS), with their own warning.
    zero = ["6 covariance(s) at the low-pass scale are 0 whatever the data"]
    assert [str(w.message).split(":")[0] for w in caught] == ([] if ndim == 2 else zero)


# ---------------------------------------------------------------------- masks


def _expected_invalid(
    ndim: int,
    mask: NDArray[np.bool_],
    J: int,  # noqa: N803
    pbc: bool,
) -> dict[Any, NDArray[np.bool_]]:
    """The invalid pixels of each mean, from maths.md M-MASK written out with the maps of
    ``build_mask_maps_cartesian``: the union of the operands' masks."""
    maps = build_mask_maps_cartesian(
        mask,
        tuple(range(J)),
        smoothing_kernel_cartesian(ndim),
        5,
        GEOMETRIES[ndim]._nan_threshold,
        pbc,
        lowpass=True,
    )
    expected: dict[Any, NDArray[np.bool_]] = {"moments": maps.full_res}
    for j3 in range(J):
        expected[("S1", j3)] = maps.layer1[j3]
        for j2 in range(j3 + 1):
            expected[("S3", j2, j3)] = maps.layer2[(j3, j2)] | maps.layer1[j3]
            for j1 in range(j2 + 1):
                expected[("S4", j1, j2, j3)] = maps.layer2[(j3, j1)] | maps.layer2[(j3, j2)]
    low = maps.lowpass_invalid  # M-LOWPASS, "With a mask"
    expected[("S1", J)] = low[()]
    for j2 in range(J + 1):
        expected[("S3", j2, J)] = low[(j2,)] | low[()]
        for j1 in range(j2 + 1):
            expected[("S4", j1, j2, J)] = low[(j1,)] | low[(j2,)]
    return expected


@pytest.mark.maths("M-MASK", "M-MEAN", "M-CROP")
@pytest.mark.parametrize("pbc", [False, True])
@pytest.mark.parametrize("ndim", sorted(GEOMETRIES))
def test_masked_weights_are_crop_times_valid_union(ndim: int, pbc: bool) -> None:
    n = 64 if ndim == 2 else 128
    mask = _sparse_mask(ndim, n)
    plan = _plan(_data(ndim, n, pbc, mask), 3, L=1)
    assert plan.wavelets.masks is not None
    expected = _expected_invalid(ndim, mask, 3, pbc)
    got: dict[Any, MeanWeights] = {
        "moments": plan.moments,
        **{("S1", j): w for j, w in plan.first_layer.items()},
        **{("S3", *k): w for k, w in plan.s3.items()},
        **{("S4", *k): w for k, w in plan.s4.items()},
    }
    assert set(got) == set(expected)
    for key, w in got.items():
        crop = _crop(plan.wavelets.level_shapes[w.level], w.border, w.border_end)
        np.testing.assert_array_equal(w.weights, np.where(expected[key], 0.0, crop), str(key))
        assert w.denominator == float(w.weights.sum()) > 0
        assert not w.weights.flags.writeable


@pytest.mark.maths("M-MASK", "M-MEAN", "M-CROP")
@pytest.mark.parametrize("pbc", [False, True])
@pytest.mark.parametrize("ndim", sorted(GEOMETRIES))
def test_second_layer_windows_give_the_weights_of_every_pair(ndim: int, pbc: bool) -> None:
    """maths_step2.md M-GRAM: the weights of an S3 or an S4 mean are the product of the windows
    of its two maps, so that maps set to zero outside their own windows, multiplied and
    summed, are STL's mean of that pair. And the weights are stored once per distinct level,
    border and mask."""
    n = 64 if ndim == 2 else 128
    plan = _plan(_data(ndim, n, pbc, _sparse_mask(ndim, n)), 3, L=1)
    assert sorted(plan.second_layer) == [0, 1, 2, 3]
    for j3, level in plan.second_layer.items():
        assert level.arms == tuple(range(j3 + 1))
        assert level.band_window is not None
        arm = {j2: level.windows[d] for j2, d in zip(level.arms, level.arm_windows, strict=True)}
        band = level.windows[level.band_window]
        np.testing.assert_array_equal(band, plan.first_layer[j3].weights)
        for j2 in level.arms:
            np.testing.assert_array_equal(plan.s3[(j2, j3)].weights, arm[j2] * band)
            for j1 in range(j2 + 1):
                np.testing.assert_array_equal(plan.s4[(j1, j2, j3)].weights, arm[j1] * arm[j2])
        # One array per distinct window, and no two equal.
        assert len({w.tobytes() for w in level.windows}) == len(level.windows)
    stored = {id(w.weights): w for w in _all_means(plan)}
    distinct = {(w.level, w.border, w.border_end, w.weights.tobytes()) for w in stored.values()}
    assert len(distinct) == len(stored)
    assert len(stored) < len(_all_means(plan))


def test_second_layer_has_no_window_on_periodic_data_without_missing_values() -> None:
    """Every window is the whole grid: nothing is set to zero, and the arms are every j2 ≤ j3."""
    plan = _plan(_data(2, 32, pbc=True), 3)
    for j3, level in plan.second_layer.items():
        assert level.arms == tuple(range(j3 + 1))
        assert (level.windows, level.arm_windows, level.band_window) == ((), (), None)


@pytest.mark.maths("M-MEAN", "M-CROP")
@pytest.mark.parametrize("ndim", sorted(GEOMETRIES))
def test_windows_have_a_kind(ndim: int) -> None:
    """maths.md M-WIN: a window is full on periodic data without missing values, a slice, the
    rectangle inside the border, on non-periodic data without missing values, and weights where
    pixels are missing; the rectangle is the one its weights fill. A map keeps no missing pixel at a
    coarse level where the downsampling validated them all (M-DOWN-MASK-LINEAR): its window is a
    slice again. In 2D: in 1D a missing pixel is half of the input of its coarse pixel, more than τ,
    and never validated at the next level."""
    n = 64 if ndim == 2 else 128
    assert {w.kind for w in _all_means(_plan(_data(ndim, n, pbc=True), 3, L=1))} == {"full"}
    plan = _plan(_data(ndim, n, pbc=False), 3, L=1)
    assert (plan.moments.kind, plan.first_layer[0].kind) == ("full", "slice")
    assert plan.first_layer[0].box == ((2, n - 2),) * ndim
    assert all(found.box is not None for found in _all_means(plan))
    masked = _plan(_data(ndim, n, False, _sparse_mask(ndim, n)), 3, L=1)
    assert (masked.moments.kind, masked.first_layer[0].kind) == ("weights", "weights")
    assert masked.first_layer[0].box is None
    if ndim == 2:
        # Level 1 keeps no missing pixel: the slice of the data without missing values, again.
        assert masked.first_layer[1].kind == "slice"
        assert masked.first_layer[1].box == plan.first_layer[1].box
    for found in _all_means(masked):  # weights exactly where the valid pixels are no rectangle
        valid = np.argwhere(found.weights > 0)
        rectangle = np.zeros(found.weights.shape)
        bounds = zip(valid.min(0), valid.max(0) + 1, strict=True)
        rectangle[tuple(slice(*b) for b in bounds)] = 1
        assert (found.kind == "weights") is not np.array_equal(rectangle, found.weights)
    for found in (*_all_means(plan), *_all_means(masked)):
        if found.box is not None:
            inside = np.zeros(found.weights.shape)
            inside[tuple(slice(*bounds) for bounds in found.box)] = 1
            np.testing.assert_array_equal(inside, found.weights)


@pytest.mark.maths("M-MASK")
def test_a_covariance_uses_the_union_where_neither_mask_holds_the_other() -> None:
    """maths.md M-MASK: a covariance uses the union of its operands' masks. STL takes the mask of
    one operand where it assumes that it contains the other (reported on issue #15). At level 2
    of this 1D signal the layer-2 masks of the scales 0 and 2 each have a pixel that the other
    has not, and the window of S4[0, 2; 2] is without both."""
    mask = np.zeros(64, dtype=bool)
    mask[[21, 32, 33]] = True
    plan = _plan(_data(1, 64, pbc=True, mask=mask), 3, L=1)
    assert plan.wavelets.masks is not None
    first, second = (plan.wavelets.masks.layer2[(2, j)] for j in (0, 2))
    assert np.any(first & ~second)
    assert np.any(second & ~first)
    window = plan.s4[(0, 2, 2)]
    np.testing.assert_array_equal(window.weights, np.where(first | second, 0.0, 1.0))
    assert window.denominator == float((~(first | second)).sum())


def _deep_mask(ndim: int) -> tuple[int, NDArray[np.bool_]]:
    """A mask for which some, not all, S3 and S4 means of an open plan with J = 4 have no valid
    pixel, and none of a periodic one: in 2D the mask of the parity case ``plan_2d``; in 1D a
    gap of 40 pixels in the middle: at j3 = 3 the crop and the grown mask leave some windows
    nothing, and none a single pixel."""
    if ndim == 2:
        mask = np.zeros((64, 64), dtype=bool)
        mask[30:33, 30:34] = True
        return 64, mask
    return 128, (np.arange(128) >= 42) & (np.arange(128) < 82)


@pytest.mark.maths("M-MEAN", "M-MASK", "M-CROP")
@pytest.mark.parametrize("ndim", sorted(GEOMETRIES))
def test_means_without_valid_pixel_are_listed_not_computed(ndim: int) -> None:
    """OP-3 (revised): a mean with no valid pixel is NaN, as in STL, decided by the plan. It has
    no weights, the plan lists it, and building the plan warns once, naming every such mean."""
    n, mask = _deep_mask(ndim)
    data = _data(ndim, n, pbc=False, mask=mask)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("error", InternalInconsistencyWarning)  # still an error here
        plan = build_plan_single_domain(data, 4, 1)
    expected = _expected_invalid(ndim, mask, 4, pbc=False)

    def empty(key: Any, *histories: tuple[int, ...]) -> bool:
        level = plan.scale_levels[key[-1]]
        start, end = map(max, *(plan.wavelets.crop_sides(h, level) for h in histories))
        crop = _crop(plan.wavelets.level_shapes[level], start, end)
        return not np.any(np.where(expected[key], 0.0, crop))

    empty_s3 = tuple((j2, j3) for j2, j3 in plan.s3_pairs if empty(("S3", j2, j3), (j2, j3), (j3,)))
    empty_s4 = tuple(t for t in plan.s4_triples if empty(("S4", *t), (t[0], t[2]), (t[1], t[2])))
    assert plan.empty_scales == ()
    assert plan.empty_s3_pairs == empty_s3
    assert plan.empty_s4_triples == empty_s4
    assert empty_s3
    assert empty_s4
    assert set(plan.s3) == set(plan.s3_pairs) - set(empty_s3)
    assert set(plan.s4) == set(plan.s4_triples) - set(empty_s4)
    assert all(w.denominator >= 1 for w in _all_means(plan))
    messages = [str(w.message) for w in caught if "OP-3" in str(w.message)]
    assert len(messages) == 1
    assert f"{len(empty_s3) + len(empty_s4)} mean(s)" in messages[0]
    for j2, j3 in empty_s3:
        assert f"S3 (j2={j2}, j3={j3})" in messages[0]
    for j1, j2, j3 in empty_s4:
        assert f"S4 (j1={j1}, j2={j2}, j3={j3})" in messages[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        periodic = build_plan_single_domain(_data(ndim, n, pbc=True, mask=mask), 4, 1)
    assert periodic.empty_s3_pairs == ()
    assert periodic.empty_s4_triples == ()


@pytest.mark.maths("M-MEAN")
@pytest.mark.parametrize("ndim", sorted(GEOMETRIES))
def test_a_whole_empty_family_raises(ndim: int) -> None:
    """OP-3 (revised): the plan raises only when a whole family has no computable coefficient.
    Here one line of pixels is valid: the field has a mean, but the 5-pixel wavelet footprint
    invalidates every pixel of the first layer, so S1 and S2 at the only scale are empty."""
    mask = np.ones((32,) * ndim, dtype=bool)
    mask[0] = False
    with pytest.raises(ValueError, match=r"no S1 and S2 coefficient can be computed.*OP-3"):
        _plan(_data(ndim, 32, pbc=True, mask=mask), 1, L=1)


@pytest.mark.maths("M-DOWN-MASK-LINEAR")
def test_the_chains_of_the_plan_are_those_of_the_masks() -> None:
    """The start of each chain, its level and its valid pixels, and the reweighting of its
    numerator at every level above: the field, the modulus of each scale, that of X."""
    mask = _sparse_mask(2, 64)
    wavelets = _plan(_data(2, 64, pbc=False, mask=mask), 3).wavelets
    maps = wavelets.masks
    assert maps is not None
    assert [wavelets.chain_level(h) for h in ((), (0,), (1,), (2,), (3,))] == [0, 0, 1, 2, 2]
    valid = wavelets.chain_valid()
    invalid: dict[tuple[int, ...], NDArray[np.bool_]] = {
        (): maps.full_res,
        **{(j,): maps.layer1[j] for j in range(3)},
        (3,): maps.lowpass_invalid[()],
    }
    assert valid.keys() == invalid.keys()
    for history, expected in invalid.items():
        np.testing.assert_array_equal(valid[history], ~expected)
    reweight = wavelets.chain_reweight()
    assert set(reweight) == {(1, ()), (2, ()), (1, (0,)), (2, (0,)), (2, (1,))}
    np.testing.assert_array_equal(reweight[2, ()], maps.smooth_reweight[2])
    np.testing.assert_array_equal(reweight[2, (0,)], maps.wav_reweight[(2, 0)])
    without = _plan(_data(2, 64, pbc=False), 3).wavelets
    assert not without.chain_valid()
    assert not without.chain_reweight()


@pytest.mark.maths("M-DOWN-MASK-LINEAR", "M-MASK")
@pytest.mark.parametrize(
    ("method", "args", "message"),
    [
        ("check_downsample", (2,), "levels 0"),
        ("check_downsample", (0, (1,)), "first-layer data convolved at scale j are downsampled"),
        ("check_downsample", (1, (0, 1)), r"second-layer data, convolved twice, are never"),
        ("invalid", ((0, 1), 0), r"read at the level of scale 1, 1, not at level 0"),
    ],
    ids=["level past the last", "first layer before its scale", "second layer", "invalid"],
)
def test_maps_asked_at_a_wrong_level_are_refused(
    method: str, args: tuple[Any, ...], message: str
) -> None:
    """The masks of a level are asked with the history of the data: a downsampling past the last
    level, of first-layer data before the level of their scale, or of second-layer data, and the
    invalid pixels of second-layer data away from the level of their second scale."""
    plan = _plan(_data(2, 64, pbc=False, mask=_sparse_mask(2, 64)), 3)
    with pytest.raises(ValueError, match=message):
        getattr(plan.wavelets, method)(*args)


# ---------------------------------------------------------------------- static, hashable


def test_plan_is_hashable_and_compares_by_its_inputs() -> None:
    mask = _sparse_mask(2, 64)
    a = _plan(_data(2, 64, pbc=False, mask=mask), 3)
    b = _plan(_data(2, 64, pbc=False, mask=mask.copy()), 3)
    assert a == b
    assert hash(a) == hash(b)
    assert len({a, b}) == 1
    other_mask = mask.copy()
    other_mask[0, 0] = not other_mask[0, 0]
    assert a != _plan(_data(2, 64, pbc=False, mask=other_mask), 3)
    assert a != _plan(_data(2, 64, pbc=True, mask=mask), 3)
    assert a != _plan(_data(2, 64, pbc=False, mask=mask), 2)
    assert a != _plan(_data(2, 64, pbc=False, mask=mask), 3, L=2)
    assert _plan(_data(1, 64, pbc=True), 3) != _plan(_data(2, 64, pbc=True), 3)


def test_plan_is_immutable() -> None:
    plan = _plan(_data(2, 32, pbc=False), 3)
    with pytest.raises(AttributeError, match="cannot assign to field 'n_channels'"):
        plan.n_channels = 2  # type: ignore[misc]
    with pytest.raises(AttributeError, match=r"property 'J' .* has no setter"):
        plan.J = 2  # type: ignore[misc]
    with pytest.raises(TypeError, match="does not support item assignment"):
        plan.s3[(0, 0)] = plan.s3[(0, 1)]  # type: ignore[index]
    with pytest.raises(ValueError, match="read-only"):
        plan.moments.weights[0, 0] = 0.0


# ---------------------------------------------------------------------- validation


@pytest.mark.maths("M-DATA-2D")
def test_sizes_must_be_divisible_by_two_to_the_j_minus_one() -> None:
    """OP-8: ESTEL rejects J when a size is not divisible by 2^(J-1), with the largest J."""
    data = GEOMETRIES[2](np.zeros((24, 32)), pbc=True)
    _plan(data, 4)  # 24 = 3 · 2^3
    with pytest.raises(ValueError, match=r"2\^\(J-1\) = 16.*J ≤ 4"):
        _plan(data, 5)


def test_build_plan_rejects_bad_arguments() -> None:
    data = _data(2, 32, pbc=True)
    with pytest.raises(TypeError, match="Data"):
        build_plan_single_domain(np.zeros((32, 32)), 3, 4)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="integer"):
        build_plan_single_domain(data, 2.0, 4)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="integer"):
        build_plan_single_domain(data, True, 4)
    with pytest.raises(ValueError, match="at least 1"):
        build_plan_single_domain(data, 0, 4)
    with pytest.raises(ValueError, match="at least 1"):
        build_plan_single_domain(data, 3, 0)
    with pytest.raises(ValueError, match="odd"):
        build_plan_single_domain(data, 3, 4, kernel_size=4)
