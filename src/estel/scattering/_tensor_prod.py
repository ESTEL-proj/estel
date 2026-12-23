"""The static description of the scattering loop of a tensor product (transfer document, Part II,
§12.6; maths.md M-W1-TENSORPROD, M-LP, M-IDX-TENSORPROD, M-S-TENSORPROD, M-CROP,
M-BORDER-TENSORPROD, M-MASK-TENSORPROD, M-COV, M-WIN; maths_step2.md M-GRAM; task T3.2).

Built once, in NumPy, with the plan (:func:`build_loop_tensor_prod`, called by
``_plan.build_statistics_plan_tensor_prod``) and held by it (``STPlanTensorProd.loop``): the index
sets, crop widths and mean denominators live in the plan (AGENTS.md). Never traced. It holds
what the loop of ``_loop_tensor_prod.py`` reads besides the plan of each block:

* **the first layer**, one :class:`FirstLayerScale` per scale j of S1 and S2, in lexicographic
  order (the last block fastest), the order in which the loop reaches them: the orientation
  shape of the scale (1 along a block taken at its low-pass scale, M-LOWPASS), its window as a
  rectangle (the widths of each block at both ends, M-CROP, those of M-LOWPASS, "Windows",
  along a block at its low-pass scale),
  its denominator, whether its map is centred first (the scale with the low-pass filter in
  every block, OP-42) and whether its S2 is corrected (M-COV);
* **the second layer**, one :class:`SecondLayerScale` per scale j3 of J', the low-pass scale of
  each block included (M-LOWPASS): the arms j2 ≤ j3, grouped by the blocks where their filter
  is the low-pass filter, each group with its own orientations,
  in the order the loop stacks them, the crop of each block for each arm and for the band map,
  and, for the Gram products of the level, which of their rows are the chunks of the segments
  of S3 and S4 at j3 in the compact layout of T3.6 (``layout_tensor_prod``), with their
  denominators, each the product of per-block counts of pixels (M-CROP); and the windows of the
  means of its maps, where its S3 and S4 are corrected (M-COV, M-WIN);
* **the centring, scale by scale** (M-COV, "What the plan centres"; LF33): the covariances of a
  scale take no correction when the plan proves the means of its maps zero, that is without
  missing values, when one block whose last filter is a wavelet is periodic, or, at the scale
  with the low-pass filter in every block, for X when every block is, and never for the arms,
  which smooth a modulus: those are centred first (M-LOWPASS). Such a scale holds no window for
  its means (:attr:`SecondLayerScale.means` ``None``): it keeps the values and the cost of 1.0.0.
  Otherwise the windows are rectangles without missing values, at most one per combination of the
  widths of the blocks, and the 0/1 windows of the level with them;
* **missing values** (maths.md M-MASK-TENSORPROD): the windows of the means as 0/1 maps of the
  product grid, the border crops of the blocks times the valid pixels of the mean, their sums
  the denominators, and the maps of every downsampling step the loop takes, per history of the
  map stepped (:attr:`LoopTensorProd.first_steps`, :attr:`LoopTensorProd.second_steps`);
* **the means with no pixel** (M-MEAN, OP-3): a mean whose window is empty is listed, by its key,
  and left out of the first layer and of the rows of the second, so that it is neither computed
  nor stored, and nothing divides by 0; so is a mean over a single pixel, listed apart (M-COV,
  "The window");
* **the gather**: the order of the channel pairs of the S1 and S2 segments; how the S4 chunks
  are packed comes from the layout, with the filters (``_filters.build_filters_tensor_prod``).

Every table grows with the number of chunks of a segment and of orientations, never with the
number of coefficients, and nothing has the size of the full grid of the statistics (decision 3
of T3.7; issue #23, "Decisions of the maintainer for T3.2", point 4). The pixel arrays are
another matter. Without missing values, the crops of the
blocks are the only pixel arrays, one per block, arm and level, of the shape of that block; with
them, the windows and the maps of the steps are maps of the product grid, since the mask may
vary along every block (no per-block storage of a separable mask: an optimisation for LF62,
decision of 25 November 2026).

**Why the windows multiply.** The window of a map of a tensor product is its border crop, the
outer product of the crops of its blocks (maths.md M-CROP: one width per block, from the
history of that block alone), without its invalid pixels; that of a pair of maps has, block by
block, the larger width of the two and the union of their masks. With every map set to zero
outside its own window, the Gram product A A^H sums each pair over the product of the two
windows, the window of their covariance; its number of pixels is the product of the per-block
counts without missing values, and the sum of that product otherwise: STL's window of each pair,
exactly (maths_step2.md M-GRAM, "Windows").
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..data._static import read_only
from ..wavelets._operator import Box, window_box
from ..wavelets._operator_tensor_prod import WaveletOperatorTensorProd
from ._loop import SecondLayerMeans, means_over_boxes, means_over_maps
from ._options import DEFAULT as DEFAULT_OPTIONS
from ._options import SecondLayerOptions, subsample_slices

ScaleTensorProd = tuple[int, ...]
"""A multi-index scale j = (j₀, …, j_{B-1}) (maths.md M-NOT-TENSORPROD)."""


class _ScaleWindows(NamedTuple):
    """The windows of the second layer of one scale j3, on the full grid of its level or on Γ
    (``_options``, maths_step2.md M-STRIDE): what :func:`build_loop_tensor_prod` computes once
    per grid, the fields of :class:`SecondLayerScale` of the same names, and the counts of the
    pixels of each pair."""

    arm_crops: list[NDArray[np.float64] | None]
    band_crops: list[NDArray[np.float64] | None]
    windows: NDArray[np.float64] | None
    arm_windows: tuple[int, ...]
    band_window: int | None
    means: SecondLayerMeans | None
    centred: tuple[tuple[Box | None, float], ...]
    s3_counts: Any
    """With missing values, the number of pixels of the window of each arm with the band map,
    ``(n_arms,)``; ``None`` without them (:attr:`s3_table`)."""
    s4_counts: Any
    """With missing values, the same for each pair of arms, ``(n_arms, n_arms)``."""
    s3_table: list[list[float]]
    """Without missing values, per block a and scale j ≤ j3_a of an arm along a, the count of
    block a for that arm with the band map: the count of a pair is the product over the blocks."""
    s4_table: list[list[list[float]]]
    """Without missing values, per block and pair of scales of two arms along it, its count."""


StepMaps = tuple[NDArray[np.bool_], NDArray[np.float64]]
"""The maps of one downsampling step with missing values (M-DOWN-MASK): the valid input pixels
and the reweighting of the output, 0 at the invalid outputs."""

SecondChainKey = tuple[ScaleTensorProd, ScaleTensorProd, tuple[bool, ...]]
"""A chain of arms of the second layer at block a: ``(prefix, tail, pattern)``, the scales of j3
along the blocks before a, the scales of the arms along the blocks after a, and the low-pass
pattern of their filters j2 (``LoopTensorProd.second_phi``)."""

SecondStepKey = tuple[ScaleTensorProd, ScaleTensorProd, tuple[bool, ...], int]
"""A downsampling step of a chain at block a: ``(prefix, tail, pattern, d)``, with the level d
of the step along block a (``LoopTensorProd.second_steps``)."""

FindZeroTensorProd = Callable[
    [Any, NDArray[np.bool_], Mapping[Any, NDArray[np.bool_]]], Collection[Any]
]
"""How the plan decides the S3 and S4 that are 0 whatever the data (maths.md M-LOWPASS): from the
mask maps of the loop (``WaveletPlanTensorProd.mask_maps``, ``None`` without missing values),
the window of X and those of the pairs whose arm is Φ U_J, by their keys, the keys it leaves
out (``_plan._zero_terms_tensor_prod``)."""


class FirstLayerScale(NamedTuple):
    """One scale j of S1 and S2 (maths.md M-W1-TENSORPROD, M-LOWPASS, M-CROP)."""

    scale: ScaleTensorProd
    """j; j_a = J_a along a block taken at its low-pass scale."""
    level: ScaleTensorProd
    """The level of W_j x, read from the plans of the blocks: the level of scale j_a, or
    ``lowpass_level``, J_a - 1, along a block at its low-pass scale (M-LOWPASS)."""
    orientations: tuple[int, ...]
    """L'_a per block, in block order: L_a, or 1 along a block at its low-pass scale."""
    window: Box | None
    """The rectangle of the means of S1 and S2, the bounds on each spatial axis, with two widths
    along a block at its low-pass scale (M-LOWPASS, "Windows"); ``None`` for every pixel, or when
    the window is not a rectangle (data with missing values, whose window is :attr:`weights`)."""
    denominator: float
    """Its number of pixels: the product of the per-block counts, or the sum of
    :attr:`weights`."""
    centred: bool
    """Whether the map is centred first, over the window of S1 and S2: X - ⟨X⟩, at the scale with
    the low-pass filter in every block alone (maths.md M-LP, OP-42), unless the plan proves its
    mean zero (M-COV)."""
    corrected: bool
    """Whether S2 is corrected for the mean of its map, the residual mean of X - ⟨X⟩ at the
    :attr:`centred` scale: wherever the plan does not prove it zero (maths.md M-COV, "What the plan
    centres"). S1 never is."""
    weights: NDArray[np.float64] | None = None
    """With missing values, the window of the means of S1 and S2 (and of the centring of the
    scale with the low-pass filter in every block), a 0/1 map of the product grid at the level,
    read-only: the border crop of every block without m₁(j) (maths.md M-MASK-TENSORPROD,
    "Windows"). ``None`` without missing values: the window is then :attr:`window`."""


@dataclass(frozen=True, eq=False)
class SecondLayerScale:
    """The second layer of one scale j3 of J', at its level (maths.md M-S-TENSORPROD, M-LOWPASS;
    M-GRAM): its filter along each block is a wavelet, or the low-pass filter Φ⁽ᵃ⁾ along a block
    at its low-pass scale."""

    j3: ScaleTensorProd
    level: ScaleTensorProd
    """The level of j3, read from the plans of the blocks: J_a - 1 along a block at its low-pass
    scale, the level of its last wavelet scale, so that up to 2^B scales share one level."""
    arms: tuple[ScaleTensorProd, ...]
    """The scales j2 ≤ j3 (componentwise), in the order the loop stacks them
    (:func:`arm_groups`): group by group, each group sorted on the last block first. The rows
    of the Gram matrix, with the orientations and channels of each arm."""
    groups: tuple[tuple[int, int], ...]
    """The groups of :attr:`arms`, as ``(start, stop)``: the arms whose filters j2 take the
    low-pass filter in the same blocks, which have the same orientation shape, so the same number
    of rows; the loop stacks each apart and concatenates their rows (``_loop_tensor_prod``)."""
    arm_shapes: tuple[tuple[int, ...], ...]
    """The orientation shape of each arm, in C order, L_a or 1 along a block where its filter j2
    is the low-pass filter (``_loop.GramRows.arms``)."""
    arm_crops: tuple[NDArray[np.float64] | None, ...]
    """Without missing values, per block, the crop of each arm along that block,
    ``(n_arms, *shape of the block at j3_a)``, read-only; ``None`` for a block where every crop
    is the whole block (periodic), and for every block with missing values (:attr:`windows`)."""
    band_crops: tuple[NDArray[np.float64] | None, ...]
    """Per block, the crop of the band map W_{j3} x along that block, or ``None``, as
    :attr:`arm_crops`."""
    s3_rows: NDArray[np.int64]
    """The chunks of the segments of S3 at j3, in the order of the buffer, as rows of the
    S3 sums ``(arm, c1, c2)`` flattened: ``(arm · Nc + c1) · Nc + c2``."""
    s3_denominators: NDArray[np.float64]
    """The number of pixels of each of these chunks."""
    s4_rows: NDArray[np.int64]
    """The chunks of the segments of S4 at j3, as rows of ``(arm1, c1, arm2, c2)`` flattened."""
    s4_denominators: NDArray[np.float64]
    s3_segments: tuple[int, ...] = ()
    """The number of chunks of each segment of S3 at j3, in the order of :attr:`s3_rows`: one per
    orientation shape of its chunks, the largest first (``statistics._layout.build_layout``)."""
    s4_segments: tuple[int, ...] = ()
    """The same for S4."""
    centred: tuple[tuple[Box | None, float], ...] = ()
    """At the scale with the low-pass filter in every block, for each arm, the window over which
    it is centred first and its number of pixels (maths.md M-COV, "Numerical stability"): its own
    window, a rectangle, or ``None`` with missing values (the arm's window is then in
    :attr:`windows`). Empty at every other scale."""
    windows: NDArray[np.float64] | None = None
    """With missing values, the distinct windows of the maps of the level, ``(D, *spatial at
    j3)``, read-only, 0/1 maps of the product grid: each the border crop of its map without its
    mask, m₂(j2, j3) for an arm, m₁(j3) for the band map W_{j3} x, whose window is that of S1 and
    S2 at j3 (maths.md M-MASK-TENSORPROD, "Layer 2", "Windows"). The Gram product of two windowed
    maps then sums over the larger border and the union of the two masks, the window of their
    covariance."""
    arm_windows: tuple[int, ...] = ()
    """With missing values, for each arm, the position of its window in :attr:`windows`."""
    band_window: int | None = None
    """With missing values, the position of the window of the band map."""
    means: SecondLayerMeans | None = None
    """The windows of the means that correct S3 and S4 (maths.md M-COV, M-WIN), or ``None`` when
    the plan proves the means of the maps of j3 zero: no mean is taken and nothing is corrected.
    Rectangles without missing values, :attr:`windows` with them."""
    stride: int = 1
    """The stride of the second layer of j3 along every block (``_options``, maths_step2.md
    M-STRIDE): 2 when the option is on and every S3 and S4 mean of j3 that is computed keeps at
    least the floor of points on Γ, else 1, the full grid. With 2, every pixel array above
    (:attr:`arm_crops`, :attr:`band_crops`, :attr:`windows`), the rectangles of :attr:`centred`
    and of :attr:`means`, their counts and the denominators are those of Γ, the even positions
    of each spatial axis of the level; :attr:`means` is ``None`` where it is on the full grid,
    the proof of the full grid carried to Γ."""


@dataclass(frozen=True, eq=False)
class LoopTensorProd:
    """The static description of the scattering loop of a tensor product (this module)."""

    first_layer: tuple[FirstLayerScale, ...]
    """Every scale of S1 and S2 that is computed, in lexicographic order: those of :attr:`empty`
    and :attr:`one_pixel` are not (M-MEAN, OP-3; M-COV)."""
    pairs: tuple[tuple[int, int], ...]
    """The channel pairs of the chunks of S1 and S2, the same at every scale, in the order of
    the buffer."""
    second_layer: tuple[SecondLayerScale, ...]
    """Every scale j3 of J', the low-pass scales included (maths.md M-LOWPASS), in lexicographic
    order; its rows leave out the chunks of
    :attr:`empty` and :attr:`one_pixel`, and a scale may have none."""
    moments_denominator: float
    """The number of pixels of the field, the denominator of mean and var (no border): the
    valid ones with a mask."""
    moments_weights: NDArray[np.float64] | None = None
    """With missing values, the 0/1 weights of mean and var, of the spatial shape, read-only:
    the valid pixels, outside m⁽⁰⁾ (M-MEAN); ``None`` otherwise."""
    means: tuple[Any, ...] = ()
    """The key of every mean of the loop, in the order of the loop: ``"moments"`` (mean and
    var), ``("S1", j)`` (S1 and S2), ``("S3", j2, j3)``, ``("S4", j1, j2, j3)``, the scales
    multi-indices; the means that ``_plan._check_empty_means`` reads."""
    empty: frozenset[Any] = frozenset()
    """The keys of :attr:`means` whose window has no pixel, after the missing values and the
    border crops: their coefficients are NaN, not computed and not stored (M-MEAN, OP-3; maths.md
    M-MASK-TENSORPROD, "Empty windows")."""
    one_pixel: frozenset[Any] = frozenset()
    """The keys of :attr:`means`, mean and var apart, whose window has a single pixel: left out
    like those of :attr:`empty`, S1 and S2 of a scale together, the scales with a low-pass filter
    included (maths.md M-COV, "The window")."""
    zero: frozenset[Any] = frozenset()
    """The keys of the S3 and S4 that are 0 whatever the data, left out like those of
    :attr:`one_pixel` (maths.md M-LOWPASS, "Terms that are 0 whatever the data"), as the plan
    found them (``_plan._zero_terms_tensor_prod``)."""
    first_phi: Mapping[ScaleTensorProd, StepMaps] = field(default_factory=dict)
    """With missing values, the maps of the low-pass filter of the first layer, by ``prefix``:
    Φ along block a = ``len(prefix)`` of the field filtered along the blocks before a at the scales
    ``prefix``, at the level of the last wavelet scale of block a (maths.md M-LOWPASS, "With a
    mask"). Empty without missing values."""
    second_phi: Mapping[SecondChainKey, StepMaps] = field(default_factory=dict)
    """With missing values, the maps of the low-pass filter of the second layer, by ``(prefix,
    tail, pattern)``: Φ along block a = ``len(prefix)`` of the chain of the arms with that tail
    and the low-pass ``pattern`` of their filters j2 along the blocks 0 … a, the last entry
    saying whether j2_a is the low-pass filter of block a, each map ``(n_arms, *spatial)``, in the
    order of the chain. Empty without missing values."""
    first_steps: Mapping[tuple[ScaleTensorProd, int], StepMaps] = field(default_factory=dict)
    """With missing values, the maps of every downsampling step of the first layer, by
    ``(prefix, d)``: the step along block a = ``len(prefix)``, from its level d, of the field
    filtered along the blocks before a at the scales ``prefix`` (a scale J_b being the low-pass
    filter of block b), of the spatial shape at the levels of the step (maths.md
    M-MASK-TENSORPROD, "Layer 1"); the low-pass filter of block a is in :attr:`first_phi`.
    Empty without missing values."""
    second_steps: Mapping[SecondStepKey, StepMaps] = field(default_factory=dict)
    """With missing values, the maps of every downsampling step of the second layer, by
    ``(prefix, tail, pattern, d)``: the step along block a = ``len(prefix)``, from its level d, of
    the arms the loop stacks there, those j2 with ``tail`` = (j2_{a+1}, …), j2_a at that level or
    before and heads ≤ ``prefix`` with the low-pass ``pattern`` along the blocks before a, filtered
    along those blocks at the scales ``prefix`` of j3 (maths.md M-MASK-TENSORPROD, "Layer 2"); each
    map ``(n_arms, *spatial)``, the arms in the order of the stack. Empty without missing
    values."""
    unstrided: tuple[tuple[ScaleTensorProd, int], ...] = ()
    """With the stride on (``_options``), the scales j3 the floor leaves on the full grid, each
    with the smallest count of points its S3 or S4 means would keep on Γ; the plan warns once
    with it. Empty without the stride."""

    def second(self, j3: ScaleTensorProd) -> SecondLayerScale:
        """The :class:`SecondLayerScale` of the scale ``j3``."""
        for found in self.second_layer:
            if found.j3 == j3:
                return found
        raise KeyError(f"no wavelet scale {j3} in this plan.")


def lexicographic(sizes: tuple[int, ...]) -> list[ScaleTensorProd]:
    """Every multi-index of ``sizes``, in lexicographic order, the last block fastest."""
    return [tuple(int(j) for j in index) for index in itertools.product(*(range(n) for n in sizes))]


def arm_order(j3: ScaleTensorProd) -> tuple[ScaleTensorProd, ...]:
    """The scales j2 ≤ j3 in the order the loop stacks them within one group
    (``_loop_tensor_prod``): at block a, the arms already filtered along the blocks before a are
    concatenated over j2_a, so the last block varies slowest."""
    return tuple(sorted(lexicographic(tuple(j + 1 for j in j3)), key=lambda j: j[::-1]))


def lowpass_pattern(j: ScaleTensorProd, J: tuple[int, ...]) -> tuple[bool, ...]:  # noqa: N803
    """Whether the filter of scale ``j`` is the low-pass filter, block by block (j_a = J_a)."""
    return tuple(j_a == J_a for j_a, J_a in zip(j, J, strict=True))


def arm_groups(
    j3: ScaleTensorProd,
    J: tuple[int, ...],  # noqa: N803
) -> tuple[tuple[tuple[bool, ...], tuple[ScaleTensorProd, ...]], ...]:
    """The arms j2 ≤ j3 of the scale ``j3``, by group, in the order the loop stacks them
    (``_loop_tensor_prod``): one group per pattern of the blocks where j2 takes the low-pass
    filter (:func:`lowpass_pattern`), the patterns in lexicographic order, ``False`` first, each
    group in the order of :func:`arm_order`. The arms of a group have one orientation shape; along
    a block where j2 takes the low-pass filter, j3 takes it too (j2 ≤ j3), and the loop filters
    these arms apart, as a stack of their own (maths.md M-LOWPASS: the arms no longer have the same
    number of orientations)."""
    every = arm_order(j3)
    patterns = sorted({lowpass_pattern(j2, J) for j2 in every})
    return tuple(
        (pattern, tuple(j2 for j2 in every if lowpass_pattern(j2, J) == pattern))
        for pattern in patterns
    )


def build_loop_tensor_prod(
    wavelets: WaveletOperatorTensorProd,
    pairs_12: tuple[tuple[int, int], ...],
    pairs_34: tuple[tuple[int, int], ...],
    n_channels: int,
    find_zero: FindZeroTensorProd | None = None,
    options: SecondLayerOptions = DEFAULT_OPTIONS,
) -> LoopTensorProd:
    """The :class:`LoopTensorProd` of the wavelet operator ``wavelets``, bound to the data
    (the blocks and their low-pass flags in its plan), with the channel pairs of S1 and S2 and
    of S3 and S4 (M-CHAN): built once, with the plan
    (``_plan.build_statistics_plan_tensor_prod``). The width of each block is that of maths.md
    M-CROP, never reduced to fit the block: a mean whose crop leaves no pixel is empty.

    The chunks of a segment follow the order of the compact layout of T3.6
    (``layout_tensor_prod``): the channel pairs, then the scales, in lexicographic order. The
    filters check it against the layout when they are built (``build_filters_tensor_prod``).

    With missing values, every mask is that of the history of its map, in the order of the
    loop (maths.md M-MASK-TENSORPROD, "Order"; ``WaveletPlanTensorProd.mask_maps``): the windows
    and the maps of the steps are built here, on the product grid. A mean whose window has no
    pixel, after the missing values and the border crops, is listed in
    :attr:`LoopTensorProd.empty` and left out of the tables, as on single-domain data (maths.md
    M-MEAN, OP-3; M-MASK-TENSORPROD, "Empty windows"): the loop does not compute it, and the
    caller, the plan, warns or raises (``_plan._check_empty_means``). A mean over a single pixel
    is left out likewise, and listed in :attr:`LoopTensorProd.one_pixel` (maths.md M-COV, "The
    window"). So are the S3 and S4 that are 0 whatever the data, those whose arm is Φ U_J,
    listed in :attr:`LoopTensorProd.zero` (maths.md M-LOWPASS, "Terms that are 0 whatever the
    data"): at the scale with the low-pass filter in every block, ``find_zero`` decides them
    from the window of X and those of the pairs that remain (``_plan._zero_terms_tensor_prod``;
    ``None``, none).

    ``options``, the prototype option of the second layer (``_options``; maths_step2.md
    M-STRIDE). With a stride, the means that are computed are decided on the full grid, as
    without it, so the layout never changes; then a scale j3 whose every S3 and S4 mean that is
    computed keeps at least ``options.min_points`` points on Γ, the even positions of each
    spatial axis of its level, has its second layer there (``SecondLayerScale.stride`` 2): its
    crops, windows, rectangles, counts and denominators are those of Γ, the crops of the blocks
    and the windows of the product grid subsampled, and its S3 and S4 are corrected for the
    means of their maps over Γ wherever they are on the full grid. The other scales keep the
    full grid, and are listed in :attr:`LoopTensorProd.unstrided` with their smallest count."""
    plan = wavelets.plan
    blocks = plan.blocks
    n_blocks, nc = len(blocks), n_channels
    J = plan.J  # noqa: N806 (maths.md notation)
    n_scales = tuple(b.J + int(b.has_lowpass) for b in blocks)
    masks = plan.mask_maps()
    means: dict[Any, None] = {}  # the keys of the means, in the order of the loop
    empty: set[Any] = set()
    one_pixel: set[Any] = set()
    zero: frozenset[Any] = frozenset()

    @functools.cache
    def crop_at(a: int, level: int, sides: tuple[int, int], stride: int) -> NDArray[np.float64]:
        found = np.asarray(wavelets.block_crop(a, level, *sides), dtype=np.float64)
        if stride != 1:  # the crop of the block on Γ (M-STRIDE)
            found = np.ascontiguousarray(found[subsample_slices(found.ndim, stride)])
        found.flags.writeable = False
        return found

    def crop(a: int, level: int, sides: tuple[int, int], stride: int = 1) -> NDArray[np.float64]:
        """The crop of block a at ``level`` without ``sides`` (M-CROP), built once per block,
        level, widths and stride, however the stride is passed; with a ``stride``, on Γ."""
        return crop_at(a, level, sides, stride)

    @functools.cache
    def count_at(a: int, level: int, sides: tuple[int, int], stride: int) -> float:
        return float(crop_at(a, level, sides, stride).sum())

    def count(a: int, level: int, sides: tuple[int, int], stride: int = 1) -> float:
        """The number of pixels of the crop of block a at ``level`` without ``sides`` (M-CROP):
        summed once per block, level and widths, for every pair that reads it; with a
        ``stride``, of its pixels on Γ."""
        return count_at(a, level, sides, stride)

    def window(crops: list[NDArray[np.float64]], invalid: NDArray[np.bool_]) -> NDArray[np.float64]:
        """The window of a mean on the product grid: the outer product of the crops of its
        blocks, without its invalid pixels (M-MASK-TENSORPROD, "Windows")."""
        inside = functools.reduce(np.multiply.outer, crops)
        return read_only(np.where(invalid, 0.0, inside), np.float64)

    def border(a: int, history: tuple[int, ...], level: int) -> tuple[int, int]:
        """The widths of block a at the start and at the end of each of its axes, from the
        history of that block alone: β_a of maths.md M-CROP twice, or, when the last filter along
        the block is its low-pass filter, those of M-LOWPASS, "Windows"
        (``WaveletPlanCartesian.crop_sides``)."""
        return blocks[a].crop_sides(history, level)

    def larger(first: tuple[int, int], second: tuple[int, int]) -> tuple[int, int]:
        """The window of a pair along a block: the larger width at each end (M-WIN)."""
        return max(first[0], second[0]), max(first[1], second[1])

    def level_of(a: int, j: int) -> int:
        """The level of block a at its scale j: that of the low-pass filter for j = J_a, the
        level of its last wavelet scale (M-LOWPASS)."""
        return blocks[a].level_of(j)

    def proved_zero(scale: ScaleTensorProd, arm: bool = False) -> bool:
        """Whether the mean of the maps whose last filters are those of ``scale`` is proved zero
        (maths.md M-COV, "What the plan centres"): never with missing values; with a wavelet in
        some block, when one such block is periodic, whatever the windows of the others; with
        the low-pass filter in every block, for Φ x (the data mean removed first) when every block
        is periodic, never for an arm (``arm``), which smooths a modulus (M-LOWPASS)."""
        if masks is not None:
            return False
        wavelet = [j < n for j, n in zip(scale, J, strict=True)]
        if any(wavelet):
            return any(w and b.pbc for w, b in zip(wavelet, blocks, strict=True))
        return not arm and all(b.pbc for b in blocks)

    def rectangle(level: ScaleTensorProd, widths: list[tuple[int, int]], stride: int = 1) -> Box:
        """The level without ``widths[a]`` pixels at the start and at the end of each axis of
        block a, as its bounds; a block left without a pixel has empty bounds. With a
        ``stride``, the bounds on Γ of the pixels of that rectangle that are on Γ."""
        found: list[tuple[int, int]] = []
        for a, sides in enumerate(widths):
            cropped = crop(a, level[a], sides, stride)
            found.extend(window_box(cropped) or ((0, 0),) * cropped.ndim)
        return tuple(found)

    def downs(a: int, n: int) -> tuple[tuple[str, int], ...]:
        return (("down", a),) * n

    def filter_step(b: int, j: int) -> tuple[str, int]:
        """The filter of scale j along block b: its convolution, or its low-pass filter Φ⁽ᵇ⁾ at
        j = J_b, a step of M-DOWN-MASK without its stride (maths.md M-LOWPASS, "With a mask")."""
        return ("conv", b) if j < J[b] else ("phi", b)

    def first_history(prefix: ScaleTensorProd) -> tuple[tuple[str, int], ...]:
        """The history of the field filtered along the blocks of ``prefix`` at its scales: along
        each, its downsamplings to the level of the scale, then its filter (maths.md
        M-MASK-TENSORPROD, "Layer 1"; M-LOWPASS)."""
        return tuple(
            step
            for b, j in enumerate(prefix)
            for step in (*downs(b, level_of(b, j)), filter_step(b, j))
        )

    def second_history(j2: ScaleTensorProd, prefix: ScaleTensorProd) -> tuple[tuple[str, int], ...]:
        """The history of the arm j2, U_{j2} x, filtered along the blocks of ``prefix`` at the
        scales of j3 there: along each, its downsamplings from the level of j2 to that of j3,
        then its filter (maths.md M-MASK-TENSORPROD, "Layer 2"; M-LOWPASS)."""
        return first_history(j2) + tuple(
            step
            for b, j in enumerate(prefix)
            for step in (*downs(b, level_of(b, j) - level_of(b, j2[b])), filter_step(b, j))
        )

    def denominator(key: Any, counts: list[float]) -> float:
        # Every mean is listed once, by its key; a mean with no pixel is in ``empty`` (M-MEAN,
        # OP-3): its chunks are left out below, and no division by 0 is ever built. So is a mean
        # over a single pixel (M-COV, "The window"), in ``one_pixel``.
        found = math.prod(counts)
        means.setdefault(key)
        if found == 0.0:
            empty.add(key)
        elif found == 1.0 and key != "moments":
            one_pixel.add(key)
        return found

    ordered_12 = tuple(sorted(pairs_12))
    ordered_34 = tuple(sorted(pairs_34))

    # ---- mean and var: every pixel, the valid ones with a mask (no border)
    mask = plan.mask
    moments_weights = None if mask is None else read_only(np.where(mask, 0.0, 1.0))
    moments_denominator = denominator(
        "moments",
        [float(math.prod(b.spatial_shape)) for b in blocks]
        if moments_weights is None
        else [float(moments_weights.sum())],
    )

    # ---- first layer
    first = []
    first_weights: dict[ScaleTensorProd, NDArray[np.float64]] = {}
    for scale in lexicographic(n_scales):
        lowpass = lowpass_pattern(scale, J)
        level = tuple(level_of(a, j) for a, j in enumerate(scale))
        widths = [border(a, (scale[a],), level[a]) for a in range(n_blocks)]
        crops = [crop(a, level[a], widths[a]) for a in range(n_blocks)]
        full = all(w == (0, 0) for w in widths)
        weights = None if masks is None else window(crops, masks.invalid(first_history(scale)))
        found = denominator(
            ("S1", scale),
            [float(c.sum()) for c in crops] if weights is None else [float(weights.sum())],
        )
        if weights is not None:
            first_weights = {**first_weights, scale: weights}
        if found <= 1.0:
            continue
        proved = proved_zero(scale)
        first.append(
            FirstLayerScale(
                scale=scale,
                level=level,
                orientations=tuple(1 if lp else b.L for b, lp in zip(blocks, lowpass, strict=True)),
                window=None if full or masks is not None else rectangle(level, widths),
                denominator=found,
                centred=all(lowpass) and not proved,
                corrected=not proved,
                weights=weights,
            )
        )

    def scale_windows(
        j3: ScaleTensorProd,
        level: ScaleTensorProd,
        arms: tuple[ScaleTensorProd, ...],
        of_maps: list[NDArray[np.float64]],
        stride: int,
    ) -> _ScaleWindows:
        """The windows of the second layer of the scale ``j3``, at ``level``, with the arms
        ``arms``: on the full grid (``stride`` 1), or on Γ, one pixel in ``stride`` along every
        spatial axis, the even positions (maths_step2.md M-STRIDE). ``of_maps`` holds, with
        missing values, the windows of the arms, then of the band map, on the product grid at
        ``level``; on Γ they are subsampled, as the crops of the blocks are without them, so that
        every window is Γ ∩ w, and every count the number of pixels of Γ in the window of its
        pair (M-WIN)."""
        n_arms = len(arms)

        def arm_border(a: int, j2: int) -> tuple[int, int]:
            return border(a, (j2, j3[a]), level[a])

        def band_border(a: int) -> tuple[int, int]:
            return border(a, (j3[a],), level[a])

        arm_crops: list[NDArray[np.float64] | None] = [None] * n_blocks
        band_crops: list[NDArray[np.float64] | None] = [None] * n_blocks
        windows = band_window = scale_means = None
        arm_windows: tuple[int, ...] = ()
        # S4 at the scale with the low-pass filter in every block is always corrected: its arms
        # smooth a modulus; its S3 only where the mean of X is not proved zero (M-COV). On Γ
        # the rule is that of the full grid, its proof carried to Γ (decision of the maintainer,
        # 23 December 2026): a scale that takes no correction on the full grid takes none there.
        band_proved = proved_zero(j3)
        arms_proved = proved_zero(j3, arm=True)
        on_grid = of_maps
        if masks is None:
            arm_crops = [
                read_only(
                    np.stack([crop(a, level[a], arm_border(a, j2[a]), stride) for j2 in arms]),
                    np.float64,
                )
                if any(arm_border(a, j2[a]) != (0, 0) for j2 in arms)
                else None
                for a in range(n_blocks)
            ]
            band_crops = [
                crop(a, level[a], band_border(a), stride) if band_border(a) != (0, 0) else None
                for a in range(n_blocks)
            ]
            if not arms_proved:
                scale_means = means_over_boxes(
                    [
                        rectangle(level, [arm_border(a, j2[a]) for a in range(n_blocks)], stride)
                        for j2 in arms
                    ],
                    None
                    if band_proved
                    else rectangle(level, [band_border(a) for a in range(n_blocks)], stride),
                )
        else:
            if stride != 1:
                on_grid = [
                    read_only(np.ascontiguousarray(w[subsample_slices(w.ndim, stride)]), np.float64)
                    for w in of_maps
                ]
            # Equal windows are one: a window depends on the history of its map only (M-WIN).
            keys = [w.tobytes() for w in on_grid]
            distinct = {key: i for i, key in enumerate(dict.fromkeys(keys))}
            windows = read_only(
                np.stack(list(dict(zip(keys, on_grid, strict=True)).values())), np.float64
            )
            *of_arms, band_window = (distinct[key] for key in keys)
            arm_windows = tuple(of_arms)
            scale_means = means_over_maps(list(windows), arm_windows, band_window)
        # The number of pixels of the window of each pair, with missing values the sums of the
        # products of the two windows (maths_step2.md M-GRAM, "Windows").
        s3_counts = s4_counts = None
        if scale_means is not None and windows is not None:
            own = np.asarray(arm_windows, dtype=np.int64)
            s3_counts = scale_means.counts[own, band_window]
            s4_counts = scale_means.counts[own][:, own]
        # Without missing values, the count of block a depends only on the scales of the arms
        # along a, j ≤ j3_a: one table per block, for the band and for every pair of arms.
        s3_table: list[list[float]] = []
        s4_table: list[list[list[float]]] = []
        if s3_counts is None:
            arm_sides = [[arm_border(a, j) for j in range(j3[a] + 1)] for a in range(n_blocks)]
            s3_table = [
                [count(a, level[a], larger(x, band_border(a)), stride) for x in sides]
                for a, sides in enumerate(arm_sides)
            ]
            s4_table = [
                [[count(a, level[a], larger(x, y), stride) for y in sides] for x in sides]
                for a, sides in enumerate(arm_sides)
            ]
        # Each arm at the scale with the low-pass filter in every block is centred first over its
        # own window, its mean in double precision (maths.md M-COV, "Numerical stability"). A window
        # with no pixel, or one, takes no pair the loop reads: its mean is then 0, never 0/0.
        centred: tuple[tuple[Box | None, float], ...] = ()
        if all(lowpass_pattern(j3, J)):
            if masks is None:
                centred = tuple(
                    (
                        rectangle(level, [arm_border(a, j2[a]) for a in range(n_blocks)], stride),
                        max(
                            1.0,
                            math.prod(
                                float(crop(a, level[a], arm_border(a, j2[a]), stride).sum())
                                for a in range(n_blocks)
                            ),
                        ),
                    )
                    for j2 in arms
                )
            else:
                centred = tuple((None, max(1.0, float(w.sum()))) for w in on_grid[:n_arms])
        return _ScaleWindows(
            arm_crops=arm_crops,
            band_crops=band_crops,
            windows=windows,
            arm_windows=arm_windows,
            band_window=band_window,
            means=scale_means,
            centred=centred,
            s3_counts=s3_counts,
            s4_counts=s4_counts,
            s3_table=s3_table,
            s4_table=s4_table,
        )

    # ---- second layer: every scale j3 of J', the low-pass filter of a block as a wavelet
    second = []
    unstrided: list[tuple[ScaleTensorProd, int]] = []
    for j3 in lexicographic(n_scales):
        level = tuple(level_of(a, j) for a, j in enumerate(j3))
        grouped = arm_groups(j3, J)
        arms = tuple(j2 for _, members in grouped for j2 in members)
        sizes = [len(members) for _, members in grouped]
        starts = list(itertools.accumulate([0, *sizes]))
        groups = tuple(itertools.pairwise(starts))
        position = {j2: i for i, j2 in enumerate(arms)}
        n_arms = len(arms)
        heads = lexicographic(tuple(j + 1 for j in j3))  # j ≤ j3, in the order of the layout
        shapes = {
            j: tuple(
                1 if low else b.L for b, low in zip(blocks, lowpass_pattern(j, J), strict=True)
            )
            for j in heads
        }
        every_lowpass = all(lowpass_pattern(j3, J))

        def arm_border(
            a: int, j2: int, level: ScaleTensorProd = level, j3: ScaleTensorProd = j3
        ) -> tuple[int, int]:
            return border(a, (j2, j3[a]), level[a])

        def band_border(
            a: int, level: ScaleTensorProd = level, j3: ScaleTensorProd = j3
        ) -> tuple[int, int]:
            return border(a, (j3[a],), level[a])

        # With missing values, the windows of the maps of the level on the product grid: each
        # arm, then the band map, whose window is that of S1 and S2 at j3.
        of_maps: list[NDArray[np.float64]] = []
        if masks is not None:
            of_maps = [
                *(
                    window(
                        [crop(a, level[a], arm_border(a, j2[a])) for a in range(n_blocks)],
                        masks.invalid(second_history(j2, j3)),
                    )
                    for j2 in arms
                ),
                first_weights[j3],
            ]
        # The windows of the full grid: they decide the means that are computed, with the
        # stride too, and are those of the loop without it.
        on_level = scale_windows(j3, level, arms, of_maps, 1)

        def s3_count(
            j2: ScaleTensorProd,
            found: _ScaleWindows = on_level,
            position: dict[ScaleTensorProd, int] = position,
        ) -> list[float]:
            if found.s3_counts is not None:
                return [float(found.s3_counts[position[j2]])]
            return [found.s3_table[a][j2[a]] for a in range(n_blocks)]

        def s4_count(
            j1: ScaleTensorProd,
            j2: ScaleTensorProd,
            found: _ScaleWindows = on_level,
            position: dict[ScaleTensorProd, int] = position,
        ) -> list[float]:
            if found.s4_counts is not None:
                return [float(found.s4_counts[position[j1], position[j2]])]
            return [found.s4_table[a][j1[a]][j2[a]] for a in range(n_blocks)]

        # The pairs whose arm is Φ U_J and that are 0 whatever the data (M-LOWPASS), from the
        # windows of X and of those pairs, both maps of the level: the windows of the loop.
        if every_lowpass and find_zero is not None and ("S1", j3) not in empty:
            if masks is None:

                def box(sides: list[tuple[int, int]], level: ScaleTensorProd = level) -> Any:
                    found = functools.reduce(
                        np.multiply.outer, [crop(a, level[a], s) for a, s in enumerate(sides)]
                    )
                    return found != 0

                x_window = box([band_border(a) for a in range(n_blocks)])
                s3_window = box(
                    [larger(arm_border(a, j3[a]), band_border(a)) for a in range(n_blocks)]
                )
                s4_windows = {
                    j1: box(
                        [
                            larger(arm_border(a, j1[a]), arm_border(a, j3[a]))
                            for a in range(n_blocks)
                        ]
                    )
                    for j1 in heads
                }
            else:
                low_arm = of_maps[position[j3]]
                x_window = first_weights[j3] != 0
                s3_window = (low_arm * first_weights[j3]) != 0
                s4_windows = {j1: (of_maps[position[j1]] * low_arm) != 0 for j1 in heads}
            candidates = {
                key: window
                for key, window in (
                    (("S3", j3, j3), s3_window),
                    *((("S4", j1, j3, j3), s4_windows[j1]) for j1 in heads),
                )
                if int(window.sum()) > 1
            }
            zero = frozenset(find_zero(masks, x_window, candidates))
        # The chunks of j3, each with the orientation shape of its filters: the layout keeps one
        # segment per shape, the largest first (``statistics._layout.build_layout``).
        s3_found: list[tuple[tuple[int, ...], int, float]] = []
        s3_scales: list[ScaleTensorProd] = []  # the arm j2 of each chunk kept, for the stride
        for c1, c2 in ordered_34:
            for j2 in heads:
                key = ("S3", j2, j3)
                found = denominator(key, s3_count(j2))
                if found > 1.0 and key not in zero:
                    row = (position[j2] * nc + c1) * nc + c2
                    s3_found.append(((*shapes[j2], *shapes[j3]), row, found))
                    s3_scales.append(j2)

        s4_found: list[tuple[tuple[int, ...], int, float]] = []
        s4_scales: list[tuple[ScaleTensorProd, ScaleTensorProd]] = []  # (j1, j2) likewise
        # The scales j2 with j1 ≤ j2 ≤ j3 of each j1, in the order of ``heads``.
        later = {
            j1: [
                tuple(index)
                for index in itertools.product(
                    *(range(x, y + 1) for x, y in zip(j1, j3, strict=True))
                )
            ]
            for j1 in heads
        }
        for c1, c2 in ordered_34:
            for j1 in heads:
                for j2 in later[j1]:
                    s4_key = ("S4", j1, j2, j3)
                    found = denominator(s4_key, s4_count(j1, j2))
                    if found > 1.0 and s4_key not in zero:
                        row = ((position[j1] * nc + c1) * n_arms + position[j2]) * nc + c2
                        s4_found.append(((*shapes[j1], *shapes[j2], *shapes[j3]), row, found))
                        s4_scales.append((j1, j2))

        # The strided second layer (``_options``, M-STRIDE). The chunks kept above are those of
        # the full grid, whatever follows: the layout does not change. j3 is strided when each of
        # them keeps at least the floor of points on Γ; its windows and its denominators are then
        # those of Γ. Otherwise it stays on the full grid, and is listed with its smallest count.
        chosen, stride = on_level, 1
        if options.stride != 1 and (s3_found or s4_found):
            on_gamma = scale_windows(j3, level, arms, of_maps, options.stride)
            s3_points = [math.prod(s3_count(j2, on_gamma)) for j2 in s3_scales]
            s4_points = [math.prod(s4_count(j1, j2, on_gamma)) for j1, j2 in s4_scales]
            smallest = min([*s3_points, *s4_points])
            if smallest >= options.min_points:
                chosen, stride = on_gamma, options.stride
                s3_found = [
                    (shape, row, points)
                    for (shape, row, _), points in zip(s3_found, s3_points, strict=True)
                ]
                s4_found = [
                    (shape, row, points)
                    for (shape, row, _), points in zip(s4_found, s4_points, strict=True)
                ]
            else:
                unstrided.append((j3, int(smallest)))

        def by_segment(
            found: list[tuple[tuple[int, ...], int, float]],
        ) -> tuple[NDArray[np.int64], NDArray[np.float64], tuple[int, ...]]:
            order = sorted({shape for shape, _, _ in found}, reverse=True)
            kept = [item for shape in order for item in found if item[0] == shape]
            return (
                read_only([row for _, row, _ in kept], np.int64),
                read_only([d for _, _, d in kept], np.float64),
                tuple(sum(1 for item in found if item[0] == shape) for shape in order),
            )

        s3_rows, s3_den, s3_segments = by_segment(s3_found)
        s4_rows, s4_den, s4_segments = by_segment(s4_found)
        second.append(
            SecondLayerScale(
                j3=j3,
                level=level,
                arms=arms,
                groups=groups,
                arm_shapes=tuple(shapes[j2] for j2 in arms),
                arm_crops=tuple(chosen.arm_crops),
                band_crops=tuple(chosen.band_crops),
                s3_rows=s3_rows,
                s3_denominators=s3_den,
                s4_rows=s4_rows,
                s4_denominators=s4_den,
                s3_segments=s3_segments,
                s4_segments=s4_segments,
                centred=chosen.centred,
                windows=chosen.windows,
                arm_windows=chosen.arm_windows,
                band_window=chosen.band_window,
                means=chosen.means,
                stride=stride,
            )
        )

    # ---- the maps of the steps, with missing values: those the loop takes, in its order
    first_steps: dict[tuple[ScaleTensorProd, int], StepMaps] = {}
    first_phi: dict[ScaleTensorProd, StepMaps] = {}
    second_steps: dict[SecondStepKey, StepMaps] = {}
    second_phi: dict[SecondChainKey, StepMaps] = {}

    def stack(found: list[StepMaps]) -> StepMaps:
        return (
            read_only(np.stack([valid for valid, _ in found]), bool),
            read_only(np.stack([w for _, w in found]), np.float64),
        )

    def heads_of(prefix: ScaleTensorProd, pattern: tuple[bool, ...]) -> list[ScaleTensorProd]:
        """The heads of the arms of a chain at the block ``len(prefix)``, in the order of the
        stack: those ≤ ``prefix`` with the low-pass ``pattern``."""
        return [h for h in arm_order(prefix) if lowpass_pattern(h, J[: len(prefix)]) == pattern]

    if masks is not None:
        for a, block in enumerate(blocks):
            last = block.scale_levels[-1]
            for prefix in lexicographic(n_scales[:a]):
                # The first layer brings the field, filtered along the blocks before a, down
                # along block a to the level of its last wavelet scale; there, the low-pass filter
                # of the block smooths it without the stride (M-LOWPASS).
                history = first_history(prefix)
                first_steps = {
                    **first_steps,
                    **{(prefix, d): masks.step(history + downs(a, d), a) for d in range(last)},
                }
                if block.has_lowpass:
                    first_phi = {
                        **first_phi,
                        prefix: masks.phi_step(history + downs(a, block.lowpass_level), a),
                    }
            # The second layer brings each chain of arms along block a from the level of a
            # wavelet scale to that of the next one, and smooths the chains of a scale j3 at the
            # low-pass filter of the block: the wavelet chain, then that of the arms whose filter
            # j2 is the low-pass filter of the block.
            for prefix in lexicographic(n_scales[:a]):
                patterns = sorted({lowpass_pattern(h, J[:a]) for h in arm_order(prefix)})
                for pattern in patterns:
                    heads = heads_of(prefix, pattern)
                    for tail in lexicographic(n_scales[a + 1 :]):
                        for d in range(last):
                            second_steps = {
                                **second_steps,
                                (prefix, tail, pattern, d): stack(
                                    [
                                        masks.step(
                                            second_history(j2, prefix)
                                            + downs(a, d - level_of(a, j2[a])),
                                            a,
                                        )
                                        for k in range(block.J)
                                        if level_of(a, k) <= d
                                        for j2 in ((*h, k, *tail) for h in heads)
                                    ]
                                ),
                            }
                        if not block.has_lowpass:
                            continue
                        for low, scales in ((False, range(block.J)), (True, (block.J,))):
                            second_phi = {
                                **second_phi,
                                (prefix, tail, (*pattern, low)): stack(
                                    [
                                        masks.phi_step(
                                            second_history(j2, prefix)
                                            + downs(a, block.lowpass_level - level_of(a, k)),
                                            a,
                                        )
                                        for k in scales
                                        for j2 in ((*h, k, *tail) for h in heads)
                                    ]
                                ),
                            }
    return LoopTensorProd(
        first_layer=tuple(first),
        pairs=ordered_12,
        second_layer=tuple(second),
        moments_denominator=moments_denominator,
        moments_weights=moments_weights,
        means=tuple(means),
        empty=frozenset(empty),
        one_pixel=frozenset(one_pixel),
        zero=frozenset(zero),
        first_steps=first_steps,
        first_phi=first_phi,
        second_steps=second_steps,
        second_phi=second_phi,
        unstrided=tuple(unstrided),
    )
