"""The windows of the means of a tensor product with a mask, by the table of M-MASK-TENSORPROD
("Windows") with the widths of M-CROP (``docs/maths.md`` §1.12; LF57), from the oracle alone.

``spec_masks_tensor_prod`` returns the masks of every map and, under ``"windows"``, the windows
of M-BORDER-TENSORPROD, which the statistics no longer use since LF57 (``estel._spec.tensor_prod``,
"The crop"). The tests that compare the engine's windows with the oracle build the windows of
M-CROP here, from the oracle's masks and its M-CROP functions (``spec_crop_width_tensor_prod``,
``spec_crop_window_tensor_prod``): one width per block, from the history of that block alone, 0
along a block at its low-pass scale (OP-81); for a pair, the larger width in each block and the
union of the two masks. The histories and levels below restate, on purpose, those of the
oracle's default path (``_crop_widths`` in ``estel._spec.tensor_prod``) and of
``spec_windows_centred_tensor_prod``: a test reads the public functions of the oracle only.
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
    of every pair of S3, at the level of j₃."""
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


def crop_windows_tensor_prod(
    masks: dict[str, Any],
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
) -> dict[str, Any]:
    """The windows of ``masks["windows"]`` (``spec_masks_tensor_prod``), 0/1 maps of the product
    grid, with those of S1 and S2 (``"S1"``, ``"S2"``), S3 and S4 taken with the widths of
    M-CROP; ``"mean"`` and ``"centre"`` have no border and are kept. Also ``"arms"[j2, j3]``,
    the window of each arm of S3 alone: its width and its layer-2 mask."""
    spatial_shape = masks["field"][(0,) * len(blocks)].shape
    lowpass = masks["lowpass"]
    layer1, layer2 = masks["layer1"], masks["layer2"]
    first, second = crop_widths_tensor_prod(spatial_shape, blocks, J, L, pbc, lowpass)
    sets = spec.spec_index_sets_tensor_prod(J, lowpass)

    def window(j3: Scale, widths: list[list[int]], invalid: NDArray[np.bool_]) -> Any:
        found = spec.spec_crop_window_tensor_prod(layer1[j3].shape, blocks, widths, invalid)
        return found.astype(np.float64)

    s1 = {j: window(j, [first[j]], layer1[j]) for j in sets["all"]}
    return {
        **masks["windows"],
        "S1": s1,
        "S2": s1,
        "arms": {(j2, j3): window(j3, [second[j2, j3]], layer2[j2, j3]) for j2, j3 in sets["S3"]},
        "S3": {
            (j2, j3): window(j3, [second[j2, j3], first[j3]], layer2[j2, j3] | layer1[j3])
            for j2, j3 in sets["S3"]
        },
        "S4": {
            (j1, j2, j3): window(
                j3, [second[j1, j3], second[j2, j3]], layer2[j1, j3] | layer2[j2, j3]
            )
            for j1, j2, j3 in sets["S4"]
        },
    }
