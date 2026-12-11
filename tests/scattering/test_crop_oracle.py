"""The crop of every mean of 1D and 2D data, ESTEL against the oracle (maths.md M-BORDER2, with
M-MASK and M-MEAN; LF57, "Done when").

The plan's weights of each mean are compared, exactly, with the window of the oracle:
``spec_crop_window_cartesian`` of the level, with the widths of ``spec_crop_width_cartesian`` of
the maps of the mean (one for S1 and S2, two for S3 and S4) and the union of their masks, built
with the oracle's functions of M-DOWN-MASK and M-MASK in the order of its loop. A window with no
pixel is an empty mean, listed by the plan and without weights (OP-3). The configurations are the
smallest that reach every case: a level where the crop leaves nothing (4 pixels at level 3 of a
32-pixel axis), a mask that empties more, an axis of 1D data with L = 1 and L = 2, a rectangle,
and periodic data, which have no crop. The statistics themselves are compared with the oracle in
``tests/spec/test_statistics.py``.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data, Data1D, Data2D
from estel._spec import cartesian
from estel.scattering._plan import STPlanSingleDomain, build_plan_single_domain
from estel.wavelets._operator import MeanWeights

pytestmark = pytest.mark.maths("M-BORDER2", "M-MASK", "M-MEAN")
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
    """The weights, width and denominator of every mean of the plan are those of the oracle's
    window, and the means whose window is empty are exactly the plan's empty means."""
    ndim = len(shape)
    mask = _hole(shape) if masked else None
    plan = _plan(geometry(np.zeros(shape), mask=mask, pbc=pbc), J, L)
    layer1, layer2 = _oracle_masks(mask, ndim, J, pbc)

    def width(history: tuple[int, ...]) -> int:
        return cartesian.spec_crop_width_cartesian(shape, history, history[-1], L, pbc)

    def level_shape(j: int) -> tuple[int, ...]:
        return tuple(n // 2**j for n in shape)

    expected: dict[Any, tuple[NDArray[np.bool_], int]] = {}
    widths: tuple[int, ...]
    for j3 in range(J):
        widths = (width((j3,)),)
        expected["S1", j3] = (
            cartesian.spec_crop_window_cartesian(level_shape(j3), widths, layer1[j3]),
            max(widths),
        )
        for j2 in range(j3 + 1):
            widths = (width((j2, j3)), width((j3,)))
            invalid = _union(layer2[j2, j3], layer1[j3])
            window = cartesian.spec_crop_window_cartesian(level_shape(j3), widths, invalid)
            expected["S3", j2, j3] = (window, max(widths))
            for j1 in range(j2 + 1):
                widths = (width((j1, j3)), width((j2, j3)))
                invalid = _union(layer2[j1, j3], layer2[j2, j3])
                window = cartesian.spec_crop_window_cartesian(level_shape(j3), widths, invalid)
                expected["S4", j1, j2, j3] = (window, max(widths))
    found: dict[Any, MeanWeights] = {
        **{("S1", j): w for j, w in plan.first_layer.items()},
        **{("S3", *k): w for k, w in plan.s3.items()},
        **{("S4", *k): w for k, w in plan.s4.items()},
    }
    empty = {key for key, (window, _) in expected.items() if not window.any()}
    assert set(found) == set(expected) - empty
    assert empty == {
        *(("S1", j) for j in plan.empty_scales),
        *(("S3", *p) for p in plan.empty_s3_pairs),
        *(("S4", *t) for t in plan.empty_s4_triples),
    }
    for key, weights in found.items():
        window, beta = expected[key]
        np.testing.assert_array_equal(weights.weights, window.astype(np.float64), str(key))
        assert weights.border == beta, key
        assert weights.denominator == window.sum(), key
    if not pbc and shape[-1] == 32 and J == 4:
        assert empty, "the crop leaves no pixel at level 3: the case is there to show it"
    if pbc:
        assert not any(w.border for w in found.values())


def test_every_coefficient_of_1_0_0_keeps_a_value_at_128() -> None:
    """LF57, "Done when": at 128 x 128 with J = 5, non-periodic, every mean of 1.0.0 keeps a
    pixel (M-BORDER2 with ε = 0.05: 3 pixels at most on the 8 x 8 level of scale 4)."""
    plan = _plan(Data2D(np.zeros((128, 128)), pbc=False), 5, 4)
    assert (plan.empty_scales, plan.empty_s3_pairs, plan.empty_s4_triples) == ((), (), ())
    assert max(w.border for w in plan.s4.values()) == 3
