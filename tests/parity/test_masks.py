"""Parity of the static masks and reweighting maps with STL (task T2.1, issue #13).

Compares with the fixtures ``masks_2d`` (STL `master`) and ``masks_1d`` (STL `2D+1D`), for both
padding modes, the two builders of ``estel.data._masks`` (maths.md M-DOWN-MASK, M-MASK):
``MaskMapsTensorProd`` on one block, which keeps STL's rule, a threshold at every step with the
thresholds of 1.0.0, at every level; and ``build_mask_maps_cartesian``, whose missing fraction goes
down the levels with no threshold between the steps since LF52 (M-DOWN-MASK-LINEAR), where the two
rules are the same: up to one downsampling, with STL's threshold given (0.5 in 1D, where ESTEL's is
0.33). The masks must be equal; the reweighting maps equal within the float64 parity tolerances of
transfer document, Part II, §14.3, with NaN where STL marks a pixel invalid. ESTEL stores a boolean
mask and a reweighting of 0 there instead (OP-27), turned back into NaN here for the comparison.

The maps are built with ESTEL's own smoothing kernel, ``smoothing_kernel_cartesian(ndim)`` (maths.md
M-SMOOTH-2D, M-SMOOTH-1D; task T2.2, issue #14), not with the kernel STL used, stored in the
fixture as ``smooth_kernel``: ``tests/parity/test_kernels.py`` compares the two kernels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel.data._cartesian import Data1D, Data2D
from estel.data._masks import (
    NAN_THRESHOLDS_TENSOR_PROD,
    BlockMaskRulesCartesianTensorProd,
    MaskMaps,
    MaskMapsTensorProd,
    build_mask_maps_cartesian,
)
from estel.wavelets._banks_cartesian import smoothing_kernel_cartesian
from tests.parity._compare import assert_parity, load_fixture, read_manifest

CASES: dict[str, type[Data2D] | type[Data1D]] = {"masks_2d": Data2D, "masks_1d": Data1D}
MODES = {"replicate": False, "circular": True}


def _maps(case: str, pbc: bool) -> tuple[MaskMaps, dict[str, NDArray[Any]], dict[str, Any]]:
    """ESTEL's maps of the scales 0 to 2, levels 0 to 2, with STL's threshold."""
    fixture = load_fixture(case)
    parameters = read_manifest()[f"{case}.npz"]["parameters"]
    maps = build_mask_maps_cartesian(
        fixture["mask_full_res"] > 0,
        scale_levels=(0, 1, 2),
        s=smoothing_kernel_cartesian(CASES[case].ndim),
        kernel_size=parameters["K"],
        threshold=parameters["threshold"],
        pbc=pbc,
    )
    return maps, fixture, parameters


def _of_one_block(case: str, pbc: bool) -> MaskMapsTensorProd:
    """The maps of a tensor product of one block, per history, with STL's rule."""
    ndim = CASES[case].ndim
    rules = BlockMaskRulesCartesianTensorProd(
        axes=tuple(range(ndim)),
        kernel=smoothing_kernel_cartesian(ndim),
        footprint=(read_manifest()[f"{case}.npz"]["parameters"]["K"],) * ndim,
        threshold=NAN_THRESHOLDS_TENSOR_PROD[ndim],
        pbc=pbc,
    )
    return MaskMapsTensorProd(load_fixture(case)["mask_full_res"] > 0, [rules])


def _down(n: int) -> tuple[tuple[str, int], ...]:
    return (("down", 0),) * n


CONV = (("conv", 0),)
ONE_STEP = ((0, 0), (1, 0), (1, 1), (2, 1))
"""The second-layer masks ``(j3, j2)`` that follow from one downsampling at most of the mask of
the data and of the layer-1 mask of j2: there M-DOWN-MASK-LINEAR is M-DOWN-MASK, STL's rule."""


def _with_nan(invalid: NDArray[np.bool_], reweight: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.where(invalid, np.nan, reweight)


@pytest.mark.parametrize("case", sorted(CASES))
def test_threshold_is_stl_default(case: str) -> None:
    """That of the blocks of tensor products, and of 1D and 2D data; in 1D these add 10⁻⁹ to it, so
    that a fraction equal to 0.5 is valid whatever its rounding (LF52)."""
    parameters = read_manifest()[f"{case}.npz"]["parameters"]
    assert NAN_THRESHOLDS_TENSOR_PROD[CASES[case].ndim] == parameters["threshold"]
    margin = 1e-9 if CASES[case] is Data1D else 0.0
    assert CASES[case]._nan_threshold == parameters["threshold"] + margin


@pytest.mark.parametrize("case", sorted(CASES))
def test_mask_from_nan_equals_stl(case: str) -> None:
    """The mask ESTEL reads from the NaN of the data is STL's ``mask_full_res``."""
    expected = load_fixture(case)["mask_full_res"] > 0
    field = np.where(expected, np.nan, np.random.default_rng(0).standard_normal(expected.shape))
    data = CASES[case](field, pbc=False)
    assert data.mask is not None
    np.testing.assert_array_equal(data.mask, expected)


@pytest.mark.parametrize("mode", sorted(MODES))
@pytest.mark.parametrize("case", sorted(CASES))
def test_layer_masks_equal_stl(case: str, mode: str) -> None:
    maps, fixture, parameters = _maps(case, MODES[mode])
    block = _of_one_block(case, MODES[mode])
    for j in range(parameters["J"]):
        expected = fixture[f"{mode}_layer1_{j}"] > 0
        np.testing.assert_array_equal(block.invalid(_down(j) + CONV), expected)
        if j <= 1:
            np.testing.assert_array_equal(maps.layer1[j], expected, err_msg=f"layer1 j={j}")
        for j2 in range(j + 1):
            expected = fixture[f"{mode}_layer2_{j}_{j2}"] > 0
            label = f"layer2 j3={j} j2={j2}"
            history = _down(j2) + CONV + _down(j - j2) + CONV
            np.testing.assert_array_equal(block.invalid(history), expected, err_msg=label)
            if (j, j2) in ONE_STEP:
                np.testing.assert_array_equal(maps.layer2[(j, j2)], expected, err_msg=label)


@pytest.mark.parametrize("mode", sorted(MODES))
@pytest.mark.parametrize("case", sorted(CASES))
def test_reweighting_maps_equal_stl(case: str, mode: str) -> None:
    """Scale j is computed at level d = j (maths.md M-NOT): levels 0 … J-1, of which 1 … J-1 are
    reached by a downsampling step, for the field and for the scales j < d."""
    maps, fixture, parameters = _maps(case, MODES[mode])
    block = _of_one_block(case, MODES[mode])

    def of_block(before: tuple[tuple[str, int], ...]) -> NDArray[np.float64]:
        return _with_nan(block.invalid(before + _down(1)), block.step(before, 0)[1])

    for d in range(1, parameters["J"]):
        assert_parity(of_block(_down(d - 1)), fixture[f"{mode}_smooth_{d}"])
        for j in range(d):
            before = _down(j) + CONV + _down(d - 1 - j)
            assert_parity(of_block(before), fixture[f"{mode}_wav_{d}_{j}"])
    # The first step of a chain of M-DOWN-MASK-LINEAR is that of M-DOWN-MASK.
    assert sorted(maps.smooth_reweight) == [1, 2]
    assert sorted(maps.wav_reweight) == [(1, 0), (2, 0), (2, 1)]
    assert_parity(
        _with_nan(maps.smooth_invalid[1], maps.smooth_reweight[1]), fixture[f"{mode}_smooth_1"]
    )
    for d, j in ((1, 0), (2, 1)):
        found = _with_nan(maps.wav_invalid[(d, j)], maps.wav_reweight[(d, j)])
        assert_parity(found, fixture[f"{mode}_wav_{d}_{j}"])


@pytest.mark.parametrize("case", sorted(CASES))
def test_fixture_exercises_the_threshold(case: str) -> None:
    """The case is useful only if some downsampled pixels are reweighted and others dropped."""
    block = _of_one_block(case, pbc=False)
    n_levels = read_manifest()[f"{case}.npz"]["parameters"]["J"]
    maps = [(block.invalid(_down(d)), block.step(_down(d - 1), 0)[1]) for d in range(1, n_levels)]
    assert any(bool(np.any((r != 1.0) & ~i)) for i, r in maps)
    assert any(bool(np.any(i)) for i, _ in maps)
