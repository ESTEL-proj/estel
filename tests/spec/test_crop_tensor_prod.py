"""The oracle of the border crop of step 2, M-CROP (``docs/maths.md`` §1.12; register card
LF57, issue #158), for the blocks of tensor products: one width per block, from the history of
that block alone; ``spec_crop_width_tensor_prod`` gives a block at its low-pass scale the border
of M-BORDER-TENSORPROD, 0 (OP-81), where the statistics take, since LF60, the widths of
M-LOWPASS, "Windows" (``spec_windows_lowpass_tensor_prod``, ``tests/spec/test_lowpass.py``); the
window of a mean, the larger width in each block, without the invalid samples.

The widths of the blocks are those of the Cartesian oracle (``test_crop_cartesian.py``, which holds
the independent check): 2 px for a first-layer map; 3 px for a second-layer map with j3 = j2 in a
2D or 1D block, and with j3 - j2 = 1 in a 2D block, 2 px with j3 - j2 = 1 in a 1D block.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from estel._spec import cartesian, common
from estel._spec import tensor_prod as spec

pytestmark = pytest.mark.maths("M-CROP")

BLOCKS = (2, 1)
SHAPE = (16, 16, 16)
L = (4, 2)


class TestWidths:
    @pytest.mark.parametrize(
        ("histories", "levels", "expected"),
        [
            (((0,), (1,)), (0, 1), [2, 2]),
            (((0, 1), (0, 1)), (1, 1), [3, 2]),
            (((1, 1), (0, 1)), (1, 1), [3, 2]),
            (((1, 1), (1, 1)), (1, 1), [3, 3]),
            (((0, 1), (1, 1)), (1, 1), [3, 3]),
        ],
        ids=[
            "first-layer",
            "second-layer-0-1",
            "second-layer-mixed",
            "second-layer-1-1",
            "second-layer-other-mixed",
        ],
    )
    def test_each_block_takes_the_width_of_its_own_history(
        self, histories: Any, levels: tuple[int, int], expected: list[int]
    ) -> None:
        """Block 0 is a 2D block of 16 x 16, block 1 a 1D block of 16 samples; the width of
        each depends on its own history and level only, and is that of the Cartesian oracle on
        the block alone."""
        actual = spec.spec_crop_width_tensor_prod(
            SHAPE, BLOCKS, histories, levels, L, (False, False)
        )
        assert actual == expected
        alone = [
            cartesian.spec_crop_width_cartesian((16, 16), histories[0], levels[0], L[0], False),
            cartesian.spec_crop_width_cartesian((16,), histories[1], levels[1], L[1], False),
        ]
        assert actual == alone

    def test_a_block_at_its_low_pass_scale_keeps_its_border_of_1_0_0(self) -> None:
        """J = (2, 2), the scale j = (2, 0): block 0 at its low-pass scale, an empty history at
        level 2. ``spec_crop_width_tensor_prod`` gives it the border of M-BORDER-TENSORPROD, 0
        (OP-81), though the cascade of two downsamplings, were it counted, would crop it. The
        statistics no longer use this width there: since LF60 they take the widths of M-LOWPASS,
        "Windows" (``spec_windows_lowpass_tensor_prod``)."""
        actual = spec.spec_crop_width_tensor_prod(
            SHAPE, BLOCKS, ((), (0,)), (2, 0), L, (False, False)
        )
        assert actual == [0, 2]
        cascade = cartesian.spec_fraction_down_cartesian(
            cartesian.spec_fraction_down_cartesian(np.zeros((16, 16)), False), False
        )
        assert cartesian.spec_rectangle_width_cartesian(cascade) > 0

    @pytest.mark.parametrize(
        ("histories", "levels", "orientations", "pbc"),
        [
            (((0,), (0,), (0,)), (0, 0), L, (False, False)),
            (((0,), (0,)), (0, 0, 0), L, (False, False)),
            (((0,), (0,)), (0, 0), (4, 2, 2), (False, False)),
            (((0,), (0,)), (0, 0), L, (False,)),
        ],
        ids=["histories", "levels", "L", "pbc"],
    )
    def test_one_entry_per_block_is_required(
        self,
        histories: Any,
        levels: Any,
        orientations: Any,
        pbc: Any,
    ) -> None:
        with pytest.raises(ValueError, match="one pbc per block"):
            spec.spec_crop_width_tensor_prod(SHAPE, BLOCKS, histories, levels, orientations, pbc)

    @pytest.mark.parametrize(
        ("pbc", "expected"),
        [((True, False), [0, 3]), ((False, True), [3, 0]), ((True, True), [0, 0])],
        ids=["block-0-periodic", "block-1-periodic", "both-periodic"],
    )
    def test_a_periodic_block_has_no_border(
        self, pbc: tuple[bool, bool], expected: list[int]
    ) -> None:
        actual = spec.spec_crop_width_tensor_prod(SHAPE, BLOCKS, ((0, 0), (0, 0)), (0, 0), L, pbc)
        assert actual == expected


class TestWindow:
    def test_a_pair_takes_the_larger_width_in_each_block(self) -> None:
        expected = np.zeros((8, 8, 4), dtype=bool)
        expected[2:6, 2:6, 1:3] = True
        actual = spec.spec_crop_window_tensor_prod((8, 8, 4), BLOCKS, [[2, 0], [1, 1]])
        np.testing.assert_array_equal(actual, expected)

    def test_the_invalid_samples_leave_the_window(self) -> None:
        invalid = np.zeros((8, 8, 4), dtype=bool)
        invalid[3, 3, 1] = invalid[0, 0, 0] = True
        expected = np.zeros((8, 8, 4), dtype=bool)
        expected[2:6, 2:6, 1:3] = True
        expected[3, 3, 1] = False
        actual = spec.spec_crop_window_tensor_prod((8, 8, 4), BLOCKS, [[2, 1]], invalid)
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize(
        "widths", [[[2, 0, 1]], [[2]], [[2, 0], [1]]], ids=["three", "one", "pair-of-unequal"]
    )
    def test_one_width_per_block_is_required(self, widths: Any) -> None:
        with pytest.raises(ValueError, match="one width per block"):
            spec.spec_crop_window_tensor_prod((8, 8, 4), BLOCKS, widths)

    def test_an_empty_window_gives_nan(self) -> None:
        """A width of 2 on a block of 4 samples is not reduced (OP-13 removed): the window is
        empty, and the mean NaN."""
        window = spec.spec_crop_window_tensor_prod((8, 8, 4), BLOCKS, [[1, 2]])
        assert not window.any()
        actual = common.spec_window_mean(np.ones((1, 2, 8, 8, 4)), window)
        assert np.isnan(actual).all()
