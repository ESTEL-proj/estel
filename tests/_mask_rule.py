"""The rule of 1.0.0 for a downsampled mask, on the oracle of 1D and 2D data, for the tests of
tensor products of one block.

Since LF52 1D, 2D and HEALPix data follow maths.md M-DOWN-MASK-LINEAR, one threshold after linear
downsamplings; tensor products keep M-DOWN-MASK, a threshold at every step with τ = 0.33 in a 2D
block and 0.5 in a 1D block (M-MASK-TENSORPROD). A product of one block with missing values is then
its geometry (OP-82) under that rule only: these tests compare it with the oracle of its
geometry, its maps those of M-DOWN-MASK, which the oracle keeps.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from estel._spec import cartesian


def use_the_rule_of_1_0_0(monkeypatch: pytest.MonkeyPatch) -> None:
    """The statistics of ``estel._spec.cartesian`` with the maps and the masks of M-DOWN-MASK."""

    def lowpass_arm(
        y: Any, invalid: Any, ndim: int, pbc: bool, steps: int, smooth: bool = False
    ) -> Any:
        # The one chain the statistics build themselves: that of the arm Φ U_J, one step.
        assert steps == 0
        assert smooth
        value, mask = cartesian.spec_smooth_masked_cartesian(y, invalid, ndim, pbc)
        return np.nan_to_num(value), mask

    monkeypatch.setattr(cartesian, "spec_maps_linear_cartesian", cartesian.spec_maps_cartesian)
    monkeypatch.setattr(
        cartesian, "spec_maps_lowpass_linear_cartesian", cartesian.spec_maps_lowpass_cartesian
    )
    monkeypatch.setattr(cartesian, "spec_downsample_linear_cartesian", lowpass_arm)
