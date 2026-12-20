"""The windows of the means of a tensor product with a mask, as the statistics take them, from the
oracle alone: M-CROP (``docs/maths.md`` §1.12; LF57) along a block whose last filter is a wavelet,
and M-LOWPASS, "Windows" (§1.15; LF60) along a block at its low-pass scale.

``spec_masks_tensor_prod`` returns the masks of 1.0.0 and, under ``"windows"``, the windows of
M-BORDER-TENSORPROD, which the statistics no longer use since LF57 (``estel._spec.tensor_prod``,
"The crop"). The tests that compare the engine's windows with the oracle build here the windows of
``spec_windows_lowpass_tensor_prod``, with the masks of the first and second layers of
``spec_first_layer_lowpass_tensor_prod`` and ``spec_second_layer_lowpass_tensor_prod``: in each
block the widths at the start and the end of each axis from the history of that block alone; for a
pair, the intersection of the two windows. ``crop_widths_tensor_prod`` gives the widths of M-CROP
of the maps of the wavelet scales alone, from ``spec_crop_width_tensor_prod``, which gives 0 along a
block at its low-pass scale (OP-81): the statistics take there the windows above instead. The
histories and levels restate, on purpose, those of the oracle (``_crop_widths`` in
``estel._spec.tensor_prod``): a test reads the public functions of the oracle only.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from estel._spec import tensor_prod as spec

Scale = tuple[int, ...]


def crop_widths_tensor_prod(
    spatial_shape: Sequence[int],
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    lowpass: Sequence[bool],
) -> tuple[dict[Scale, list[int]], dict[tuple[Scale, Scale], list[int]]]:
    """The widths of M-CROP per block of W_j x, for every j of J_all, and of the arm (j₂, j₃)
    of every pair of S3 of the wavelet scales alone, at the level of j₃; 0 along a block at its
    low-pass scale (OP-81)."""
    sets = spec.spec_index_sets_tensor_prod(J, lowpass)
    first = {
        j: spec.spec_crop_width_tensor_prod(
            spatial_shape,
            blocks,
            [(j_a,) if j_a < J_a else () for j_a, J_a in zip(j, J, strict=True)],
            j,
            L,
            pbc,
        )
        for j in sets["all"]
    }
    second = {
        (j2, j3): spec.spec_crop_width_tensor_prod(
            spatial_shape, blocks, list(zip(j2, j3, strict=True)), j3, L, pbc
        )
        for j2, j3 in sets["S3"]
    }
    return first, second


def lowpass_windows_tensor_prod(
    invalid: NDArray[np.bool_],
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    lowpass: Sequence[bool],
) -> dict[str, Any]:
    """The window of every mean of the statistics for the mask m⁽⁰⁾ ``invalid`` and the low-pass
    flags ``lowpass`` of the blocks (``spec_windows_lowpass_tensor_prod``), as 0/1 maps of the
    product grid: ``"mean"`` (m⁽⁰⁾, no border), ``"S1"`` and ``"S2"``, ``"S3"``, ``"S4"``, the
    arms of S3 alone by (j2, j3) under ``"arms"``, and, with the low-pass filter in every block,
    ``"centre"``, the window of X, its S1, over which X is centred.

    The layers run on zeros with one orientation per block: the oracle computes each mask from
    the mask before it alone (``spec_mask_down_tensor_prod``, ``spec_mask_conv_tensor_prod``,
    ``spec_smooth_masked_tensor_prod``), never from the values or the orientations, so that these
    are the masks of every orientation of L; the windows themselves take L."""
    one = [1] * len(blocks)
    sets = spec.spec_index_sets_lowpass_tensor_prod(J, lowpass)
    x = np.zeros((1, 1, *invalid.shape))
    w, mask1, mask2 = {}, {}, {}
    for j in sets["all"]:
        w[j], mask1[j] = spec.spec_first_layer_lowpass_tensor_prod(
            x, invalid, blocks, j, J, one, pbc
        )
    for j2, j3 in sets["S3"]:
        _, mask2[j2, j3] = spec.spec_second_layer_lowpass_tensor_prod(
            np.abs(w[j2]), mask1[j2], blocks, j2, j3, J, one, pbc
        )
    found = spec.spec_windows_lowpass_tensor_prod(
        invalid.shape, blocks, J, L, pbc, lowpass, mask1, mask2
    )
    as_real = {
        family: {key: window.astype(np.float64) for key, window in found[family].items()}
        for family in ("S1", "S3", "S4", "second")
    }
    windows: dict[str, Any] = {
        "mean": (~invalid).astype(np.float64),
        "S1": as_real["S1"],
        "S2": as_real["S1"],
        "S3": as_real["S3"],
        "S4": as_real["S4"],
        "arms": as_real["second"],
    }
    if all(lowpass):
        windows["centre"] = as_real["S1"][tuple(J)]
    return windows


def crop_windows_tensor_prod(
    masks: dict[str, Any],
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
) -> dict[str, Any]:
    """The windows of ``lowpass_windows_tensor_prod`` for the mask m⁽⁰⁾ and the low-pass flags of
    ``masks`` (``spec_masks_tensor_prod``): those of the statistics when every block has its
    low-pass filter, and those of the wavelet scales alone, with the widths of M-CROP, when no
    block has it (``flags`` all False)."""
    invalid = masks["field"][(0,) * len(blocks)]
    return lowpass_windows_tensor_prod(invalid, blocks, J, L, pbc, masks["lowpass"])
