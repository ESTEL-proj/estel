"""The crop of every mean of 1D and 2D data and of tensor products, ESTEL against the oracle
(maths.md M-CROP, with M-MASK and M-MEAN; LF57, "Done when").

The plan's weights of each mean are compared, exactly, with the window of the oracle:
``spec_crop_window_cartesian`` of the level, with the widths of ``spec_crop_width_cartesian`` of
the maps of the mean (one for S1 and S2, two for S3 and S4) and the union of their masks, built
with the oracle's functions of M-DOWN-MASK and M-MASK in the order of its loop; at the low-pass
scale J, with ``spec_windows_lowpass_cartesian`` (M-LOWPASS). A window with no
pixel is an empty mean, listed by the plan and without weights (OP-3). The configurations are the
smallest that reach every case: a level where the crop leaves nothing (4 pixels at level 3 of a
32-pixel axis), a mask that empties more, an axis of 1D data with L = 1 and L = 2, a rectangle,
and periodic data, which have no crop. The statistics themselves are compared with the oracle in
``tests/spec/test_statistics.py``.

On tensor products without a mask, the plan's rectangles and per-block crops are compared with
the windows of ``spec_windows_lowpass_tensor_prod``, M-CROP along a block whose last filter is a
wavelet and M-LOWPASS, "Windows", along a block at its low-pass scale, on three small cases:
both blocks open, where some means are empty, and a periodic block with an open one, in both
orders of the blocks. With a mask, the windows are compared in
``tests/scattering/test_masks_oracle_tensor_prod.py``.
"""

from __future__ import annotations

import collections
import functools
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data, Data1D, Data2D, DataTensorProd, STOperatorTensorProd
from estel._spec import cartesian, tensor_prod
from estel.backend import _registry
from estel.scattering._plan import STPlanSingleDomain, STPlanTensorProd, build_plan_single_domain
from estel.scattering._tensor_prod import lexicographic
from estel.wavelets._operator import MeanWeights

pytestmark = pytest.mark.maths("M-CROP", "M-MASK", "M-MEAN")
Mask = NDArray[np.bool_] | None


def _hole(shape: tuple[int, ...]) -> NDArray[np.bool_]:
    """A few missing pixels: a block near a side, and one near the centre."""
    mask = np.zeros(shape, dtype=bool)
    if len(shape) == 2:
        mask[1:4, 20:23] = True
        mask[15, 14] = True
    else:
        mask[3:6] = True
        mask[30] = True
    return mask


def _union(a: Mask, b: Mask) -> Mask:
    if a is None or b is None:
        return a if b is None else b
    return a | b


def _oracle_masks(
    mask: Mask,
    ndim: int,
    J: int,  # noqa: N803
    pbc: bool,
) -> tuple[list[Mask], dict[tuple[int, int], Mask]]:
    """The invalid pixels of W_j x at level j and of ψ ⋆ D_{j2→j3} U_{j2} x at level j3, by the
    oracle (M-DOWN-MASK, M-MASK), as ``spec_scattering`` builds them."""
    if mask is None:
        return [None] * J, {(j2, j3): None for j3 in range(J) for j2 in range(j3 + 1)}

    def down(invalid: NDArray[np.bool_]) -> NDArray[np.bool_]:
        return cartesian.spec_downsample_masked(np.zeros(invalid.shape), invalid, ndim, pbc)[1]

    field = [mask]
    for _ in range(1, J):
        field.append(down(field[-1]))
    layer1 = [cartesian.spec_mask_conv(field[j], ndim, pbc) for j in range(J)]
    layer2: dict[tuple[int, int], Mask] = {}
    for j2 in range(J):
        modulus = layer1[j2]
        for j3 in range(j2, J):
            if j3 > j2:
                assert modulus is not None
                modulus = down(modulus)
            layer2[j2, j3] = cartesian.spec_mask_conv(modulus, ndim, pbc)
    return layer1, layer2


def _plan(data: Data, J: int, L: int) -> STPlanSingleDomain:  # noqa: N803
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3: the empty means, checked below
        return build_plan_single_domain(data, J, L)


CASES = [
    pytest.param(Data2D, (32, 32), 4, 4, id="2d"),
    pytest.param(Data2D, (16, 32), 2, 2, id="2d-rectangle"),
    pytest.param(Data1D, (32,), 4, 1, id="1d"),
    pytest.param(Data1D, (32,), 3, 2, id="1d-L2"),
]


@pytest.mark.parametrize("pbc", [False, True])
@pytest.mark.parametrize("masked", [False, True], ids=["no-mask", "mask"])
@pytest.mark.parametrize(("geometry", "shape", "J", "L"), CASES)
def test_the_window_of_every_mean_is_the_oracles(
    geometry: type[Data],
    shape: tuple[int, ...],
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    masked: bool,
    pbc: bool,
) -> None:
    """The weights, widths and denominator of every mean of the plan are those of the oracle's
    window, the means of the low-pass scale J included (M-LOWPASS, "Windows"; LF6); the means whose
    window is empty are exactly the plan's empty means, and those over one pixel exactly the means
    it lists as such (M-COV, "The window")."""
    ndim = len(shape)
    mask = _hole(shape) if masked else None
    plan = _plan(geometry(np.zeros(shape), mask=mask, pbc=pbc), J, L)
    layer1, layer2 = _oracle_masks(mask, ndim, J, pbc)

    def width(history: tuple[int, ...]) -> int:
        return cartesian.spec_crop_width_cartesian(shape, history, history[-1], L, pbc)

    def level_shape(j: int) -> tuple[int, ...]:
        return tuple(n // 2**j for n in shape)

    # Per mean, its window and its widths at the start and at the end of the axes, the same at
    # both ends for a wavelet mean.
    expected: dict[Any, tuple[NDArray[np.bool_], tuple[int, int]]] = {}
    widths: tuple[int, ...]
    for j3 in range(J):
        widths = (width((j3,)),)
        expected["S1", j3] = (
            cartesian.spec_crop_window_cartesian(level_shape(j3), widths, layer1[j3]),
            (max(widths),) * 2,
        )
        for j2 in range(j3 + 1):
            widths = (width((j2, j3)), width((j3,)))
            invalid = _union(layer2[j2, j3], layer1[j3])
            window = cartesian.spec_crop_window_cartesian(level_shape(j3), widths, invalid)
            expected["S3", j2, j3] = (window, (max(widths),) * 2)
            for j1 in range(j2 + 1):
                widths = (width((j1, j3)), width((j2, j3)))
                invalid = _union(layer2[j1, j3], layer2[j2, j3])
                window = cartesian.spec_crop_window_cartesian(level_shape(j3), widths, invalid)
                expected["S4", j1, j2, j3] = (window, (max(widths),) * 2)
    maps = cartesian.spec_maps_lowpass_cartesian(np.zeros((1, 1, *shape)), ndim, J, L, pbc, mask)
    lowpass = cartesian.spec_windows_lowpass_cartesian(shape, J, L, pbc, maps)
    sides = {
        key: cartesian.spec_lowpass_sides_cartesian(shape, history, L, pbc)[0]
        for key, history in cartesian.spec_lowpass_histories_cartesian(J).items()
    }

    def wider(a: Any, b: Any) -> tuple[int, int]:
        return max(sides[a][0], sides[b][0]), max(sides[a][1], sides[b][1])

    expected["S1", J] = (lowpass["S1"], sides["X"])
    for j1 in range(J + 1):
        expected["S3", j1, J] = (lowpass["S3"][j1], wider(j1, "X"))
    for (j1, j2), window in lowpass["S4"].items():
        expected["S4", j1, j2, J] = (window, wider(j1, j2))
    found: dict[Any, MeanWeights] = {
        **{("S1", j): w for j, w in plan.first_layer.items()},
        **{("S3", *k): w for k, w in plan.s3.items()},
        **{("S4", *k): w for k, w in plan.s4.items()},
    }
    empty = {key for key, (window, _) in expected.items() if not window.any()}
    one_pixel = {key for key, (window, _) in expected.items() if window.sum() == 1}
    assert set(plan.one_pixel) == one_pixel
    # The low-pass pairs 0 whatever the data are left out too (M-LOWPASS): here, in 1D, the
    # periodic axis of 4 samples at level J-1.
    zero = cartesian.spec_zero_lowpass_pairs_cartesian(shape, ndim, J, L, pbc, mask) - one_pixel
    assert set(plan.zero_terms) == zero
    assert set(found) == set(expected) - empty - one_pixel - zero
    assert empty == {
        *(("S1", j) for j in plan.empty_scales),
        *(("S3", *p) for p in plan.empty_s3_pairs),
        *(("S4", *t) for t in plan.empty_s4_triples),
    }
    for key, weights in found.items():
        window, borders = expected[key]
        np.testing.assert_array_equal(weights.weights, window.astype(np.float64), str(key))
        assert (weights.border, weights.border_end) == borders, key
        assert weights.denominator == window.sum(), key
    if not pbc and shape[-1] == 32 and J == 4:
        assert empty, "the crop leaves no pixel at level 3: the case is there to show it"
    if pbc:
        assert not any(w.border or w.border_end for w in found.values())


CASES_TENSOR_PROD = [
    pytest.param((2, 1), (16, 16, 8), (False, False), (2, 2), (4, 2), id="2d-1d-open"),
    pytest.param((2, 1), (16, 16, 16), (True, False), (2, 2), (4, 2), id="2d-periodic-1d-open"),
    pytest.param((1, 2), (8, 16, 16), (True, False), (2, 2), (2, 4), id="1d-periodic-2d-open"),
]


def _ones_on(shape: tuple[int, ...], box: Any) -> NDArray[np.float64]:
    """A 0/1 map of ``shape``, 1 on the rectangle ``box`` (bounds per axis), or everywhere."""
    out = np.zeros(shape)
    out[tuple(slice(*b) for b in box) if box else ...] = 1.0
    return out


@pytest.mark.parametrize(("blocks", "shape", "pbc", "J", "L"), CASES_TENSOR_PROD)
def test_the_window_of_every_mean_is_the_oracles_tensor_prod(
    blocks: tuple[int, ...],
    shape: tuple[int, ...],
    pbc: tuple[bool, ...],
    J: tuple[int, ...],  # noqa: N803
    L: tuple[int, ...],  # noqa: N803
) -> None:
    """Without a mask, the window of every mean of a tensor product, from the plan's rectangle of
    S1 and S2 and its per-block crops of the arms and band maps of S3 and S4, equals the
    oracle's (``spec_windows_lowpass_tensor_prod``: in each block the width of M-CROP after a
    wavelet, those of M-LOWPASS, "Windows", at its low-pass scale), and each denominator its
    number of pixels. The means whose
    window is empty are exactly the plan's empty means, named in one warning, and NaN in the
    statistics as in the oracle's (OP-3); those whose window has one pixel are its ``one_pixel``
    (M-COV, "The window"). With a mask: ``test_masks_oracle_tensor_prod.py``."""
    field = np.random.default_rng(0).standard_normal((1, 1, *shape))
    data = DataTensorProd(field, [{2: Data2D, 1: Data1D}[n] for n in blocks], pbc=list(pbc))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        operator = STOperatorTensorProd(data, list(J), list(L))
    plan = operator.plan
    assert isinstance(plan, STPlanTensorProd)
    loop = plan.loop
    # The oracle's windows with the low-pass filter of each block (M-LOWPASS, "Windows"), here
    # without a mask: no map has an invalid sample.
    no_mask: Any = collections.defaultdict(lambda: None)
    windows = tensor_prod.spec_windows_lowpass_tensor_prod(
        shape,
        blocks,
        J,
        L,
        pbc,
        tensor_prod.spec_lowpass_flags_tensor_prod(blocks),
        no_mask,
        no_mask,
    )
    sizes = [shape[sum(blocks[:a]) : sum(blocks[: a + 1])] for a in range(len(blocks))]

    def level_shape(j: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(n >> blocks_level(a, j[a]) for a in range(len(blocks)) for n in sizes[a])

    def blocks_level(a: int, j: int) -> int:
        return min(j, J[a] - 1)  # the low-pass filter at the level of the last wavelet scale

    first = {f.scale: f for f in loop.first_layer}
    empty_s1 = set()
    one_pixel: set[Any] = set()
    for j, found_window in windows["S1"].items():
        expected = found_window.astype(np.float64)
        if not expected.any():
            empty_s1.add(j)
            continue
        if expected.sum() == 1:
            one_pixel.add(("S1", j))
            continue
        np.testing.assert_array_equal(_ones_on(expected.shape, first[j].window), expected, str(j))
        assert first[j].denominator == expected.sum(), j
    assert set(plan.empty_scales) == empty_s1

    def crop(second: Any, a: int, j2: tuple[int, ...] | None) -> NDArray[np.float64]:
        """The plan's crop along block a of the arm j2, or of the band map with ``None``."""
        n = level_shape(second.j3)[sum(blocks[:a]) : sum(blocks[: a + 1])]
        stack = second.band_crops[a] if j2 is None else second.arm_crops[a]
        if stack is None:
            return np.ones(n)
        found: NDArray[np.float64] = stack if j2 is None else stack[second.arms.index(j2)]
        return found

    def product(second: Any, *maps: tuple[int, ...] | None) -> NDArray[np.float64]:
        per_block = [
            np.prod([crop(second, a, j2) for j2 in maps], axis=0) for a in range(len(blocks))
        ]
        return functools.reduce(np.multiply.outer, per_block)

    def shape_of(*scales: tuple[int, ...]) -> tuple[int, ...]:
        """The orientation shape of a chunk whose filters have these scales."""
        return tuple(n for j in scales for n in plan.orientations_at(j))

    def by_segment(found: list[tuple[tuple[int, ...], float]]) -> list[float]:
        """The denominators in the order of the layout: one segment per orientation shape, the
        largest first (``statistics._layout``)."""
        shapes = sorted({shape for shape, _ in found}, reverse=True)
        return [d for shape in shapes for s, d in found if s == shape]

    empty_s3, empty_s4 = set(), set()
    for second in loop.second_layer:
        j3 = second.j3
        heads = lexicographic(tuple(j + 1 for j in j3))
        s3: list[tuple[tuple[int, ...], float]] = []
        for j2 in heads:
            expected = windows["S3"][j2, j3].astype(np.float64)
            np.testing.assert_array_equal(product(second, j2, None), expected, str((j2, j3)))
            if expected.sum() > 1:
                s3.append((shape_of(j2, j3), float(expected.sum())))
            elif expected.any():
                one_pixel.add(("S3", j2, j3))
            else:
                empty_s3.add((j2, j3))
        np.testing.assert_array_equal(second.s3_denominators, by_segment(s3))
        s4: list[tuple[tuple[int, ...], float]] = []
        for j1 in heads:
            for j2 in (h for h in heads if all(np.less_equal(j1, h))):
                expected = windows["S4"][j1, j2, j3].astype(np.float64)
                np.testing.assert_array_equal(product(second, j1, j2), expected, str((j1, j2)))
                if expected.sum() > 1:
                    s4.append((shape_of(j1, j2, j3), float(expected.sum())))
                elif expected.any():
                    one_pixel.add(("S4", j1, j2, j3))
                else:
                    empty_s4.add((j1, j2, j3))
        np.testing.assert_array_equal(second.s4_denominators, by_segment(s4))
    assert set(plan.empty_s3_pairs) == empty_s3
    assert set(plan.empty_s4_triples) == empty_s4
    assert set(plan.one_pixel) == one_pixel

    warned = [w for w in caught if "have no pixel left" in str(w.message)]
    assert len(warned) == int(bool(empty_s1 or empty_s3 or empty_s4))
    if not all(pbc):
        stats = operator.apply(data, norm="none")
        oracle = tensor_prod.spec_apply_tensor_prod(
            field, list(blocks), list(pbc), list(J), list(L), norm="none", standardize=True
        )
        for family in ("S1", "S2", "S3", "S4"):
            found = np.asarray(_registry.current_backend().to_numpy(stats.full_grid(family)))
            np.testing.assert_array_equal(np.isnan(found), np.isnan(oracle[family]), family)
    if pbc == (False, False):  # the case is there to show empty means in every family
        assert empty_s1
        assert empty_s3
        assert empty_s4


def test_every_coefficient_of_1_0_0_keeps_a_value_at_128() -> None:
    """LF57, "Done when": at 128 x 128 with J = 5, non-periodic, every mean of 1.0.0 keeps a
    pixel (M-CROP with ε = 0.05: 3 pixels at most on the 8 x 8 level of scale 4)."""
    plan = _plan(Data2D(np.zeros((128, 128)), pbc=False), 5, 4)
    assert (plan.empty_scales, plan.empty_s3_pairs, plan.empty_s4_triples) == ((), (), ())
    assert max(w.border for w in plan.s4.values()) == 3
