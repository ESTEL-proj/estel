"""The static description of the scattering loop of a tensor product (transfer document, Part II,
§12.6; maths.md M-W1-TENSORPROD, M-LP, M-IDX-TENSORPROD, M-S-TENSORPROD, M-BORDER-TENSORPROD;
maths_step2.md M-GRAM; task T3.2).

Built once, in NumPy, with the plan (:func:`build_loop_tensor_prod`, called by
``_plan.build_statistics_plan_tensor_prod``) and held by it (``STPlanTensorProd.loop``): the index
sets, crop widths and mean denominators live in the plan (AGENTS.md). Never traced. It holds
what the loop of ``_loop_tensor_prod.py`` reads besides the plan of each block:

* **the first layer**, one :class:`FirstLayerScale` per scale j of S1 and S2, in lexicographic
  order (the last block fastest), the order in which the loop reaches them: the orientation
  shape of the scale (1 along a block taken at its low-pass scale, M-LP), its window as a
  rectangle (the border of each block, M-BORDER-TENSORPROD, 0 along a block at its low-pass scale,
  OP-81), its denominator, and whether it is the centred scale with the low-pass filter in
  every block (OP-42);
* **the second layer**, one :class:`SecondLayerScale` per wavelet scale j3: the arms j2 ≤ j3
  in the order the loop stacks them, the crop of each block for each arm and for the band map,
  and, for the Gram products of the level, which of their rows are the chunks of the segments
  of S3 and S4 at j3 in the compact layout of T3.6 (``layout_tensor_prod``), with their
  denominators, each the product of per-block counts of pixels (M-BORDER-TENSORPROD);
* **the gather**: the order of the channel pairs of the S1 and S2 segments; how the S4 chunks
  are packed comes from the layout, with the filters (``_filters.build_filters_tensor_prod``).

Every table grows with the number of chunks of a segment and of orientations, never with the
number of coefficients, and nothing has the size of the full grid (decision 3 of T3.7; issue
#23, "Decisions of the maintainer for T3.2", point 4). The crops of the blocks are the only
pixel arrays, one per block, arm and level, of the shape of that block.

**Why the windows are per block.** The window of a map of a tensor product is the outer
product of the windows of its blocks (M-BORDER-TENSORPROD), and that of a pair of maps is the
product, block by block, of the larger border of the two. With every map set to zero outside its own
window, block after block, the Gram product A A^H sums each pair over the intersection of the
two windows, and the number of its pixels is the product of the per-block counts: STL's
window of each pair, exactly (maths_step2.md M-GRAM, "Windows").
"""

from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..data._static import read_only
from ..wavelets._operator import Box, window_box
from ..wavelets._operator_tensor_prod import WaveletOperatorTensorProd
from ._options import DEFAULT as DEFAULT_OPTIONS
from ._options import SecondLayerOptions, subsample_slices

ScaleTensorProd = tuple[int, ...]
"""A multi-index scale j = (j₀, …, j_{B-1}) (maths.md M-NOT-TENSORPROD)."""


class FirstLayerScale(NamedTuple):
    """One scale j of S1 and S2 (maths.md M-W1-TENSORPROD, M-LP, M-BORDER-TENSORPROD)."""

    scale: ScaleTensorProd
    """j; j_a = J_a along a block taken at its low-pass scale."""
    level: ScaleTensorProd
    """The level of W_j x, read from the plans of the blocks: the level of scale j_a, or
    ``lowpass_level`` along a block at its low-pass scale."""
    orientations: tuple[int, ...]
    """L'_a per block, in block order: L_a, or 1 along a block at its low-pass scale."""
    window: Box | None
    """The rectangle of the means of S1 and S2, the bounds on each spatial axis; ``None`` for
    every pixel."""
    denominator: float
    """Its number of pixels, the product of the per-block counts."""
    centred: bool
    """Whether j has the low-pass filter in every block: the field X there is centred,
    X - ⟨X⟩, over all its pixels (maths.md M-LP, OP-42)."""


@dataclass(frozen=True, eq=False)
class SecondLayerScale:
    """The second layer of one wavelet scale j3, at its level (maths.md M-S-TENSORPROD; M-GRAM)."""

    j3: ScaleTensorProd
    level: ScaleTensorProd
    """The level of j3, read from the plans of the blocks."""
    arms: tuple[ScaleTensorProd, ...]
    """The scales j2 ≤ j3 (componentwise), in the order the loop stacks them: sorted on the
    last block first (``_loop_tensor_prod``). The rows of the Gram matrix, with the orientations and
    channels of each arm."""
    arm_crops: tuple[NDArray[np.float64] | None, ...]
    """Per block, the crop of each arm along that block, ``(n_arms, *shape of the block at
    j3_a)``, read-only; ``None`` for a block where every crop is the whole block (periodic).
    With a strided second layer (``_options``, M-STRIDE), the shape of Γ along the block, one
    pixel in two, as for :attr:`band_crops` and the denominators."""
    band_crops: tuple[NDArray[np.float64] | None, ...]
    """Per block, the crop of the band map W_{j3} x along that block, or ``None``."""
    s3_rows: NDArray[np.int64]
    """The chunks of the segment of S3 at j3, in the order of the buffer, as rows of the
    S3 sums ``(arm, c1, c2)`` flattened: ``(arm · Nc + c1) · Nc + c2``."""
    s3_denominators: NDArray[np.float64]
    """The number of pixels of each of these chunks."""
    s4_rows: NDArray[np.int64]
    """The chunks of the segment of S4 at j3, as rows of ``(arm1, c1, arm2, c2)`` flattened."""
    s4_denominators: NDArray[np.float64]
    stride: int = 1
    """The stride of the second layer of j3 along every block (``_options``, M-STRIDE): 2 when
    the option is on and every S3 and S4 mean of j3 keeps at least the floor of points on Γ,
    else 1, the full grid."""


@dataclass(frozen=True, eq=False)
class LoopTensorProd:
    """The static description of the scattering loop of a tensor product (this module)."""

    first_layer: tuple[FirstLayerScale, ...]
    """Every scale of S1 and S2, in lexicographic order."""
    pairs: tuple[tuple[int, int], ...]
    """The channel pairs of the chunks of S1 and S2, the same at every scale, in the order of
    the buffer."""
    second_layer: tuple[SecondLayerScale, ...]
    """Every wavelet scale j3, in lexicographic order."""
    moments_denominator: float
    """The number of pixels of the field, the denominator of mean and var (no border)."""
    unstrided: tuple[tuple[ScaleTensorProd, int], ...] = ()
    """With the stride on, the wavelet scales the floor leaves on the full grid, each with the
    smallest count of points its S3 or S4 means would keep on Γ; the plan warns once with it."""

    def second(self, j3: ScaleTensorProd) -> SecondLayerScale:
        """The :class:`SecondLayerScale` of the wavelet scale ``j3``."""
        for found in self.second_layer:
            if found.j3 == j3:
                return found
        raise KeyError(f"no wavelet scale {j3} in this plan.")


def lexicographic(sizes: tuple[int, ...]) -> list[ScaleTensorProd]:
    """Every multi-index of ``sizes``, in lexicographic order, the last block fastest."""
    return [tuple(int(j) for j in index) for index in itertools.product(*(range(n) for n in sizes))]


def arm_order(j3: ScaleTensorProd) -> tuple[ScaleTensorProd, ...]:
    """The scales j2 ≤ j3 in the order the loop stacks them (``_loop_tensor_prod``): at block a, the
    arms already filtered along the blocks before a are concatenated over j2_a, so the last
    block varies slowest."""
    return tuple(sorted(lexicographic(tuple(j + 1 for j in j3)), key=lambda j: j[::-1]))


def build_loop_tensor_prod(
    wavelets: WaveletOperatorTensorProd,
    pairs_12: tuple[tuple[int, int], ...],
    pairs_34: tuple[tuple[int, int], ...],
    n_channels: int,
    options: SecondLayerOptions = DEFAULT_OPTIONS,
) -> LoopTensorProd:
    """The :class:`LoopTensorProd` of the wavelet operator ``wavelets``, bound to the data
    (the blocks and their low-pass flags in its plan), with the channel pairs of S1 and S2 and
    of S3 and S4 (M-CHAN): built once, with the plan
    (``_plan.build_statistics_plan_tensor_prod``). A border too large for a block warns, from
    the crops of the blocks (``WaveletOperatorTensorProd.block_crop``, OP-13); the caller gives
    that warning once.

    ``options``, the prototype options of the second layer (``_options``): with a stride, the
    crops of the second layer and its denominators are those of Γ along every block, one pixel
    in two (M-STRIDE), at the wavelet scales whose every S3 and S4 mean keeps at least
    ``options.min_points`` points on Γ (the product of the per-block counts); the others keep
    the full grid (``SecondLayerScale.stride`` 1) and are listed in ``unstrided``. With the S4
    diagonal dropped, the chunks with j1 = j2 = j3 as multi-indices are left out of the S4 rows
    (M-STRICT, the diagonal only), so that a wavelet scale with no S4 chunk computes no S4 Gram
    product.

    The chunks of a segment follow the order of the compact layout of T3.6
    (``layout_tensor_prod``): the channel pairs, then the scales, in lexicographic order. The
    filters check it against the layout when they are built (``build_filters_tensor_prod``)."""
    plan = wavelets.plan
    blocks = plan.blocks
    n_blocks, nc = len(blocks), n_channels
    J = plan.J  # noqa: N806 (maths.md notation)
    n_scales = tuple(b.J + int(b.has_lowpass) for b in blocks)

    @functools.cache
    def crop(a: int, level: int, border: int, stride: int = 1) -> NDArray[np.float64]:
        found = np.asarray(wavelets.block_crop(a, level, border), dtype=np.float64)
        if stride != 1:  # the second layer on Γ (M-STRIDE)
            found = np.ascontiguousarray(found[subsample_slices(found.ndim, stride)])
        found.flags.writeable = False
        return found

    @functools.cache
    def count(a: int, level: int, border: int, stride: int = 1) -> float:
        return float(crop(a, level, border, stride).sum())

    def border(a: int, history: tuple[int, ...], level: int) -> int:
        return blocks[a].border(history, level)

    def precedes(j: ScaleTensorProd, k: ScaleTensorProd) -> bool:
        return all(x <= y for x, y in zip(j, k, strict=True))

    ordered_12 = tuple(sorted(pairs_12))
    ordered_34 = tuple(sorted(pairs_34))

    # ---- first layer
    first = []
    for scale in lexicographic(n_scales):
        lowpass = tuple(j == n for j, n in zip(scale, J, strict=True))
        level = tuple(
            b.lowpass_level if lp else b.scale_levels[j]
            for b, j, lp in zip(blocks, scale, lowpass, strict=True)
        )
        widths = [0 if lowpass[a] else border(a, (scale[a],), level[a]) for a in range(n_blocks)]
        crops = [crop(a, level[a], widths[a], 1) for a in range(n_blocks)]  # never strided
        boxes = [window_box(c) for c in crops]
        box: Box = tuple(bound for b in boxes for bound in (b or ()))
        full = all(w == 0 for w in widths)
        first.append(
            FirstLayerScale(
                scale=scale,
                level=level,
                orientations=tuple(1 if lp else b.L for b, lp in zip(blocks, lowpass, strict=True)),
                window=None if full else box,
                denominator=math.prod(count(a, level[a], widths[a], 1) for a in range(n_blocks)),
                centred=all(lowpass),
            )
        )

    # ---- second layer
    second = []
    unstrided: list[tuple[ScaleTensorProd, int]] = []
    for j3 in lexicographic(J):
        level = tuple(b.scale_levels[j] for b, j in zip(blocks, j3, strict=True))
        arms = arm_order(j3)
        position = {j2: i for i, j2 in enumerate(arms)}
        n_arms = len(arms)
        heads = lexicographic(tuple(j + 1 for j in j3))  # j ≤ j3, in the order of the layout

        def arm_border(
            a: int, j2: int, level: ScaleTensorProd = level, j3: ScaleTensorProd = j3
        ) -> int:
            return border(a, (j2, j3[a]), level[a])

        def band_border(a: int, level: ScaleTensorProd = level, j3: ScaleTensorProd = j3) -> int:
            return border(a, (j3[a],), level[a])

        def points(widths: list[int], stride: int, level: ScaleTensorProd = level) -> float:
            # The points of a window of j3 whose border is ``widths[a]`` along block a.
            return math.prod(count(a, level[a], widths[a], stride) for a in range(n_blocks))

        # The floor: j3 is strided when its smallest S3 or S4 window keeps the floor on Γ.
        stride = 1
        if options.stride != 1:
            windows = [
                [max(arm_border(a, j2[a]), band_border(a)) for a in range(n_blocks)] for j2 in heads
            ] + [
                [max(arm_border(a, j1[a]), arm_border(a, j2[a])) for a in range(n_blocks)]
                for j1 in heads
                for j2 in heads
                if precedes(j1, j2) and not (options.drop_s4_diagonal and j1 == j2 == j3)
            ]
            smallest = min(points(widths, options.stride) for widths in windows)
            if smallest >= options.min_points:
                stride = options.stride
            else:
                unstrided.append((j3, int(smallest)))

        arm_crops: list[NDArray[np.float64] | None] = []
        band_crops: list[NDArray[np.float64] | None] = []
        for a in range(n_blocks):
            widths = [arm_border(a, j2[a]) for j2 in arms]
            if any(widths):
                stacked = np.stack([crop(a, level[a], w, stride) for w in widths])
                stacked.flags.writeable = False
                arm_crops.append(stacked)
            else:
                arm_crops.append(None)
            band_crops.append(crop(a, level[a], band_border(a), stride) if band_border(a) else None)

        s3_rows, s3_den = [], []
        for c1, c2 in ordered_34:
            for j2 in heads:
                s3_rows.append((position[j2] * nc + c1) * nc + c2)
                s3_den.append(
                    math.prod(
                        count(a, level[a], max(arm_border(a, j2[a]), band_border(a)), stride)
                        for a in range(n_blocks)
                    )
                )
        s4_rows, s4_den = [], []
        for c1, c2 in ordered_34:
            for j1 in heads:
                for j2 in (j for j in heads if precedes(j1, j)):
                    if options.drop_s4_diagonal and j1 == j2 == j3:
                        continue
                    s4_rows.append(((position[j1] * nc + c1) * n_arms + position[j2]) * nc + c2)
                    s4_den.append(
                        math.prod(
                            count(
                                a,
                                level[a],
                                max(arm_border(a, j1[a]), arm_border(a, j2[a])),
                                stride,
                            )
                            for a in range(n_blocks)
                        )
                    )
        second.append(
            SecondLayerScale(
                j3=j3,
                level=level,
                arms=arms,
                arm_crops=tuple(arm_crops),
                band_crops=tuple(band_crops),
                s3_rows=read_only(s3_rows, np.int64),
                s3_denominators=read_only(s3_den, np.float64),
                s4_rows=read_only(s4_rows, np.int64),
                s4_denominators=read_only(s4_den, np.float64),
                stride=stride,
            )
        )
    return LoopTensorProd(
        unstrided=tuple(unstrided),
        first_layer=tuple(first),
        pairs=ordered_12,
        second_layer=tuple(second),
        moments_denominator=float(math.prod(plan.spatial_shape)),
    )
