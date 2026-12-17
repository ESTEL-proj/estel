"""The scattering loop of a tensor product: STL's order, with a cache of prefixes, and the Gram
form of the second layer (transfer document, Part II, §12.6; maths.md M-W1-TENSORPROD, M-LP,
M-S-TENSORPROD, M-CROP, M-BORDER-TENSORPROD, M-COV; maths_step2.md M-GRAM; task T3.2).

:func:`values_tensor_prod` is the counterpart of ``_loop_single_domain.values_single_domain``
for a ``DataTensorProd``: the data, the plan and the filters in, the statistics without
normalisation out, in the compact buffer of ``statistics._layout.layout_tensor_prod`` (task
T3.6). It shares the code of the single-domain loop for what does not depend on the geometry
(``_loop``: the means of the field, the sums of S1 and S2 of a scale, the Gram products of a
level, the correction of the covariances for the means of their maps, the sums then the division
with the hook of distributed runs, ``_loop._global_sum``, read from its module at each call so
that a replaced hook reaches this loop too); it differs by the hooks of transfer document,
Part II, §12.6: the index sets and levels are multi-indices, and the first and the second layer
apply the block convolutions one block after the other.

**The first layer** follows STL (M-W1-TENSORPROD, "How STL reaches it"): the field is downsampled
along block 0 to the level of j₀ and filtered along block 0; the complex result is downsampled along
block 1 to the level of j₁ and filtered along block 1; and so on. The result of the blocks
0 … a is kept, and serves every scale that starts with (j₀, …, j_a): the cache of prefixes is
the recursion of :func:`_first_layer`, depth first, in lexicographic order. Along a block taken
at its low-pass scale, the map is brought to the level of the low-pass filter
(``WaveletOperatorTensorProd.lowpass``, M-LP) and nothing is filtered; at the scale with the
low-pass filter in every block, the real field X is centred, X - ⟨X⟩ (OP-42), unless the plan
proves its mean zero (M-COV).

**The second layer** follows STL too (M-S-TENSORPROD, "How STL reaches the second layer"): for each
j3, the moduli U_{j2}, j2 ≤ j3, are brought along block 0 to the level of j3₀ and filtered
along block 0, the complex results are downsampled along block 1 and filtered along block 1,
and so on; the result of the blocks 0 … a serves every j3 that starts with (j3₀, …, j3_a). At
block a, the arms that are at one level in every later block are concatenated, so that one
convolution filters them all; at the last block they form, for each band orientation l3, the
rows of the Gram matrix A of M-GRAM, and the sums of every S4 of j3 are A A^H, those of every
S3 the product of A with the band map, after each map is set to zero outside its window, block
by block (``_tensor_prod``). The rows outside M-IDX-TENSORPROD (j1 not ≤ j2) are computed and not
read.

**Centred covariances** (M-COV, M-WIN; LF33). The data mean is removed first, over every block
together. At a scale where the plan does not prove the means of the maps zero, S2, S3 and S4 are
corrected for them, each mean over the window of its pair (``_loop.first_layer_centring``,
``_loop.second_layer_sums``); S1 is not.

**Orientations.** Each block convolution puts its orientation right after the batch axis
(``WaveletOperatorTensorProd.convolve``), so that the maps of one band orientation are one
matrix without a copy; the orientations of the blocks then come in reverse block order. The
means, small arrays, are put in the C order of the blocks before they are gathered.

**Into the layout.** The step from the Gram products to the chunks of the buffer is shared
with the loop of single-domain data (``_loop.gram_chunk_sums``): the sums of S3 and S4 of j3
are read from the products, those of the chunks of their segment (``SecondLayerScale.s3_rows``,
``s4_rows``), divided by their per-chunk denominators, and the S4 chunks are packed with their
real diagonal (``_loop.compact_buffer``, ``statistics._layout.pack``); every table grows with
the chunks, never with the coefficients.
A mean with no valid pixel (M-MEAN, OP-3; ``LoopTensorProd.empty``) or with a single one (M-COV,
"The window"; ``LoopTensorProd.one_pixel``) is not computed: a scale without S1 and S2 is
skipped, but for the maps the second layer reads, and the rows of the second layer hold only the
chunks that are computed, so that no division by 0 is built.
Nothing is written in place, and nothing depends on array values.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..backend import _registry
from ..backend._protocol import Backend
from ..data._base import Data
from ..data._moments import modulus
from ..statistics._layout import gather_tensor_prod
from ..wavelets._operator_tensor_prod import WaveletOperatorTensorProd
from . import _loop
from ._filters import STFiltersTensorProd
from ._loop import (
    Fix,
    GramRows,
    ScatteringValues,
    _divide_level,
    _Sum,
    compact_buffer,
    field_moments,
    first_layer_centring,
    first_layer_floats,
    first_layer_sums,
    second_layer_sums,
)
from ._tensor_prod import FirstLayerScale, ScaleTensorProd

if TYPE_CHECKING:
    from ._plan import ChannelPairs, STPlanTensorProd

# ---------------------------------------------------------------------- the loop


def values_tensor_prod(
    data: Data, plan: STPlanTensorProd, filters: STFiltersTensorProd
) -> ScatteringValues:
    """The statistics of ``data``, a ``DataTensorProd``, without normalisation (maths.md
    M-MOM, M-S-TENSORPROD), STL's ``ST_Operator_TensorProd`` with ``norm="vanilla"`` and no
    spectrum, in the compact buffer of ``layout_tensor_prod(plan)``. Pure."""
    backend = _registry.backend_named(data.backend)
    xp = backend.xp
    loop = plan.loop
    wavelets = WaveletOperatorTensorProd.from_parts(data, plan.wavelets, filters.wavelets)
    n_spatial = len(plan.spatial_shape)
    axes = tuple(range(-n_spatial, 0))

    # The field, finite everywhere: missing pixels are 0, never read (OP-27); no border on the
    # field, so mean and var run over every pixel, the valid ones with a mask (M-MEAN).
    x = data.array
    if filters.valid is not None:
        x = xp.where(filters.valid, x, xp.zeros_like(x))
    x, sums, mean_pre_std, std_pre_std = field_moments(
        x, filters.moments, loop.moments_denominator, axes, plan.standardize, centred=True
    )
    moments = _divide_level(backend, sums, _loop._global_sum)

    # The first layer, every scale of S1 and S2 in lexicographic order: W_j x, (Nb, L'_{B-1},
    # …, L'_0, Nc, *spatial at level j), the orientations in reverse block order.
    maps = _first_layer(backend, wavelets, plan, x, filters)
    scales = {s.scale: s for s in loop.first_layer}
    s12: dict[str, list[Any]] = {"S1": [], "S2": []}
    band: dict[ScaleTensorProd, Any] = {}
    moduli: dict[ScaleTensorProd, Any] = {}
    for scale, w in maps:
        # A scale of :attr:`LoopTensorProd.empty` or ``one_pixel`` has no S1 and S2 (M-MEAN,
        # OP-3; M-COV): they are not computed, and a wavelet scale only feeds the second layer,
        # whose means with no pixel, or a single one, the plan leaves out too.
        info = scales.get(scale)
        wavelet = not any(j == n for j, n in zip(scale, plan.J, strict=True))
        if info is None and not wavelet:
            continue
        weights = filters.first_layer.get(scale)
        if info is not None and info.centred:  # X - ⟨X⟩ (M-LP, OP-42)
            # A mean of the loop: its sum goes through the hook of distributed runs too. It runs
            # over every pixel of X without a mask, over its valid pixels with one, the window
            # of its S1 and S2, Ω_J without m⁽ᴶ⁾ (M-MEAN; maths.md M-MASK-TENSORPROD,
            # "Low-pass filter"). In double precision where the backend has it (M-COV, "Numerical
            # stability"); S2 is then corrected for the residual mean.
            summed = w if weights is None else w * weights
            wide = xp.astype(summed, xp.result_type(xp.float64))
            mean = _loop._global_sum(xp.sum(wide, axis=axes)) / info.denominator
            mean = xp.astype(mean, w.dtype)
            w = w - xp.reshape(mean, (*tuple(mean.shape), *(1,) * len(axes)))
        if not wavelet and not xp.isdtype(w.dtype, "complex floating"):
            # X, real with the low-pass filter in every block: complex like the other maps.
            w = xp.astype(w, xp.result_type(w, xp.complex64))
        u = modulus(w)
        if info is not None:
            floats = _first_layer_means(backend, w, u, info, plan.pairs, loop.pairs, axes, weights)
            s12 = {name: [*s12[name], floats[name]] for name in s12}
        if wavelet:
            band = {**band, scale: w}
            moduli = {**moduli, scale: u}

    # The second layer, every wavelet scale j3 in lexicographic order: its sums, one global
    # sum (the hook of distributed runs), then the division.
    s34: dict[str, list[Any]] = {"S3": [], "S4": []}
    for sums, fix in _second_layer(backend, wavelets, plan, moduli, band, filters):
        # No sum when every S3 and S4 of j3 has no pixel (M-MEAN, OP-3) or a single one.
        divided = _divide_level(backend, sums, _loop._global_sum)
        if fix is not None:
            divided = fix(divided)  # without the means of the maps, the last sums
        for item, value in zip(sums[: len(divided)], divided, strict=True):
            s34 = {**s34, item.family: [*s34[item.family], value]}

    buffer = compact_buffer(
        backend,
        {"moments": moments, **s12, **s34},
        math.prod(plan.L),
        gather_tensor_prod(plan),
        filters.s4_pack,
    )
    return ScatteringValues(buffer=buffer, mean_pre_std=mean_pre_std, std_pre_std=std_pre_std)


# ---------------------------------------------------------------------- first layer


def _first_layer(
    backend: Backend,
    wavelets: WaveletOperatorTensorProd,
    plan: STPlanTensorProd,
    x: Any,
    filters: STFiltersTensorProd,
) -> list[tuple[ScaleTensorProd, Any]]:
    """W_j x for every scale j of S1 and S2, in lexicographic order, with STL's cache of
    prefixes (M-W1-TENSORPROD): the map filtered along the blocks 0 … a - 1 is downsampled along
    block a level by level, filtered at each wavelet scale of block a, and, when the block has a
    low-pass filter, brought to its level (M-LP). With missing values, each step takes the maps
    of the history of its map (``STFiltersTensorProd.first_steps``; maths.md M-MASK-TENSORPROD,
    "Layer 1")."""
    blocks = plan.wavelets.blocks
    n_blocks = len(blocks)
    xp = backend.xp
    steps = filters.first_steps
    masked = plan.mask is not None

    def stage(
        a: int, prefix: ScaleTensorProd, level: ScaleTensorProd, y: Any
    ) -> list[tuple[ScaleTensorProd, Any]]:
        if a == n_blocks:
            return [(prefix, y)]
        block = blocks[a]
        out: list[tuple[ScaleTensorProd, Any]] = []
        chain, current = y, level

        def maps(d: int) -> tuple[Any, Any] | None:
            # Read by their key: with a mask, a missing map fails, never gives a plain step.
            return steps[(prefix, d)] if masked else None

        for j in range(block.J):
            chain, current = _bring(wavelets, chain, current, a, block.scale_levels[j], maps)
            filtered = wavelets.convolve(chain, j, block=a, level=current)
            out.extend(stage(a + 1, (*prefix, j), current, filtered))
        if block.has_lowpass:
            target = block.lowpass_level - 1
            chain, current = _bring(wavelets, chain, current, a, target, maps)
            low = wavelets.lowpass(chain, current, block=a, maps=maps(target))
            current = _with(current, a, block.lowpass_level)
            low = xp.reshape(low, (int(low.shape[0]), 1, *tuple(low.shape[1:])))
            out.extend(stage(a + 1, (*prefix, block.J), current, low))
        return out

    return stage(0, (), (0,) * n_blocks, x)


def _first_layer_means(
    backend: Backend,
    w: Any,
    u: Any,
    info: FirstLayerScale,
    channels: ChannelPairs,
    pairs: tuple[tuple[int, int], ...],
    axes: tuple[int, ...],
    weights: Any = None,
) -> dict[str, Any]:
    """The divided S1 and S2 means of the scale ``info`` of a tensor product, as the floats of
    their segments (``_loop.first_layer_sums``, one ``_loop._global_sum``, then
    ``_loop.first_layer_floats``), S2 corrected for the mean of its map where the plan says so
    (``_loop.first_layer_centring``; M-COV). ``w`` and ``u`` are W_j x and its modulus, ``(Nb,
    *orientations reversed, Nc, *spatial)``, one orientation axis per block in reverse block
    order (``info.orientations`` in C order); the window of the means is ``info.window``, a
    rectangle or every pixel. With missing values, ``weights`` holds instead the window of the
    means as a 0/1 map of the product grid (``STFiltersTensorProd.first_layer``): the maps are set
    to zero outside it and summed over every pixel. As the weights are 0 or 1, the sums of the
    products of windowed maps are those of the products with the weights, bit for bit; only the
    modulus is windowed when neither a cross term nor the correction reads W_j x itself."""
    n_o = math.prod(info.orientations)
    spatial = tuple(int(n) for n in w.shape[len(w.shape) - len(axes) :])
    shape = (int(w.shape[0]), n_o, channels.n_channels, *spatial)
    xp = backend.xp
    window = None if info.window is None else tuple(slice(a, b) for a, b in info.window)
    if weights is not None:
        u = u * weights
        if channels.cross or info.corrected:
            w = w * weights
    w, u = xp.reshape(w, shape), xp.reshape(u, shape)
    pending = first_layer_sums(w, u, window, info.denominator, channels, axes)
    fix = None
    if info.corrected:
        pending, fix = first_layer_centring(
            backend, w, window, info.denominator, channels, axes, pending
        )
    divided = _divide_level(backend, pending, _loop._global_sum)
    if fix is not None:
        divided = fix(divided)
    return first_layer_floats(backend, divided, channels, pairs, info.orientations)


# ---------------------------------------------------------------------- second layer


def _second_layer(
    backend: Backend,
    wavelets: WaveletOperatorTensorProd,
    plan: STPlanTensorProd,
    moduli: dict[ScaleTensorProd, Any],
    band: dict[ScaleTensorProd, Any],
    filters: STFiltersTensorProd,
) -> list[tuple[list[_Sum], Fix | None]]:
    """For each wavelet scale j3, in lexicographic order, the sums of its S3 and S4 means, from
    the Gram products of its level (M-GRAM), and the fix that corrects them once divided, where
    the plan does (:func:`_leaf`).

    STL's order and cache of prefixes (M-S-TENSORPROD): at block a, with the scales j3₀ … j3_{a-1}
    fixed, the arms are grouped by their levels in the later blocks; for each j3_a, the group
    already brought to the previous scale is downsampled one more step along block a, the arms
    with j2_a = j3_a are appended, and the group is filtered along block a at once. With missing
    values, each step of a group takes the maps of each of its arms, stacked, since every arm has
    the mask of its own history (``STFiltersTensorProd.second_steps``; maths.md
    M-MASK-TENSORPROD, "Layer 2")."""
    xp = backend.xp
    blocks = plan.wavelets.blocks
    n_blocks = len(blocks)
    n_rows = math.prod(plan.L) * plan.n_channels
    steps = filters.second_steps
    masked = plan.mask is not None

    def as_arm(u: Any) -> Any:
        # (Nb, L_{B-1}, …, L_0, Nc, *spatial) -> (Nb, 1, L·Nc, *spatial): one arm.
        spatial = tuple(int(n) for n in u.shape[1 + n_blocks + 1 :])
        return xp.reshape(u, (int(u.shape[0]), 1, n_rows, *spatial))

    def level_of(prefix: ScaleTensorProd, a: int, j: int, tail: ScaleTensorProd) -> ScaleTensorProd:
        head = tuple(blocks[b].scale_levels[prefix[b]] for b in range(a))
        rest = tuple(blocks[a + 1 + i].scale_levels[t] for i, t in enumerate(tail))
        return (*head, blocks[a].scale_levels[j], *rest)

    def stage(
        a: int, prefix: ScaleTensorProd, groups: dict[ScaleTensorProd, Any]
    ) -> list[tuple[list[_Sum], Fix | None]]:
        # ``groups``: for each tail (j2_a, …, j2_{B-1}), the arms with that tail and heads
        # (j2_0 … j2_{a-1}) ≤ prefix, filtered along the blocks 0 … a - 1, stacked on the axis
        # after the a band orientations: (Nb, L3_{a-1}, …, L3_0, n_arms, L·Nc, *spatial).
        if a == n_blocks:
            (stack,) = groups.values()
            return [_leaf(backend, plan, filters, prefix, stack, band[prefix])]
        block = blocks[a]
        tails = sorted({tail[1:] for tail in groups})
        out: list[tuple[list[_Sum], Fix | None]] = []
        chains: dict[ScaleTensorProd, Any] = {}
        # The arms of a chain, along the axis 1 + a: for each j2_a = 0, 1, … in turn, the arms
        # whose scales in the earlier blocks are ≤ prefix (M-S-TENSORPROD).
        for j in range(block.J):
            filtered: dict[ScaleTensorProd, Any] = {}
            for tail in tails:
                level = level_of(prefix, a, j, tail)
                previous = chains.get(tail)
                if previous is not None:
                    before = level_of(prefix, a, j - 1, tail)

                    def maps(
                        d: int, prefix: ScaleTensorProd = prefix, tail: ScaleTensorProd = tail
                    ) -> tuple[Any, Any] | None:
                        # Read by their key: with a mask, a missing map fails.
                        return steps[(prefix, tail, d)] if masked else None

                    previous, _ = _bring(wavelets, previous, before, a, block.scale_levels[j], maps)
                new = groups[(j, *tail)]
                stacked = new if previous is None else xp.concat([previous, new], axis=1 + a)
                chains = {**chains, tail: stacked}
                filtered = {**filtered, tail: wavelets.convolve(stacked, j, block=a, level=level)}
            out.extend(stage(a + 1, (*prefix, j), filtered))
        return out

    return stage(0, (), {j2: as_arm(u) for j2, u in moduli.items()})


def _leaf(
    backend: Backend,
    plan: STPlanTensorProd,
    filters: STFiltersTensorProd,
    j3: ScaleTensorProd,
    stack: Any,
    band: Any,
) -> tuple[list[_Sum], Fix | None]:
    """The sums of S3 and S4 at j3, and the fix of their correction or ``None``
    (``_loop.second_layer_sums``): each map set to zero outside its window, block by block
    without missing values, on the product grid with them, then the Gram products. Their rows P
    are the arms j2 ≤ j3 in the order of ``SecondLayerScale.arms``, each with its orientations
    (in reverse block order) and channels; the band orientations l3 in reverse block order too.
    No sum when no mean of j3 is computed."""
    xp = backend.xp
    n_blocks = plan.n_blocks
    info = plan.loop.second(j3)
    with_s3, with_s4 = info.s3_rows.shape[0] > 0, info.s4_rows.shape[0] > 0
    if not with_s3 and not with_s4:
        return [], None
    n_spatial = len(plan.spatial_shape)
    spatial = tuple(int(n) for n in stack.shape[len(stack.shape) - n_spatial :])
    n_batch, n_arms = int(stack.shape[0]), len(info.arms)
    # (Nb, L3_{B-1}, …, L3_0, n_arms, L·Nc, *spatial) -> (Nb, L3, n_arms, L·Nc, *spatial)
    v = xp.reshape(stack, (n_batch, -1, n_arms, int(stack.shape[1 + n_blocks + 1]), *spatial))
    w = xp.reshape(band, (n_batch, -1, plan.n_channels, *spatial))
    windows = filters.windows.get(j3)
    if windows is not None:
        of_arms = xp.stack([windows[i] for i in info.arm_windows], axis=0)
        v = v * of_arms[:, None, ...]
        w = w * windows[info.band_window]
    first = 0
    for a, axes_a in enumerate(plan.wavelets.axes):
        n_axes = len(axes_a)
        before, after = first, n_spatial - first - n_axes
        crops, band_crop = filters.arm_crops[j3][a], filters.band_crops[j3][a]
        if crops is not None:
            shape = (n_arms, 1, *(1,) * before, *tuple(crops.shape[1:]), *(1,) * after)
            v = v * xp.reshape(crops, shape)
        if band_crop is not None:
            w = w * xp.reshape(band_crop, (*(1,) * before, *tuple(band_crop.shape), *(1,) * after))
        first += n_axes
    rows = GramRows(
        s3_rows=info.s3_rows,
        s3_taken=filters.s3_rows[j3],
        s3_denominators=filters.s3_denominators[j3],
        s4_corners=filters.s4_corners[j3],
        s4_offsets=filters.s4_offsets[j3],
        s4_denominators=filters.s4_denominators[j3],
    )
    return second_layer_sums(
        backend,
        v,
        w,
        rows,
        plan.L,
        with_s3,
        with_s4,
        info.means,
        # Read by its key: a missing table fails, never leaves S3 and S4 uncentred.
        None if info.means is None else filters.centring[j3],
        windows,
    )


# ---------------------------------------------------------------------- helpers


def _bring(
    wavelets: WaveletOperatorTensorProd,
    x: Any,
    level: ScaleTensorProd,
    a: int,
    target: int,
    maps: Callable[[int], tuple[Any, Any] | None],
) -> tuple[Any, ScaleTensorProd]:
    """``x`` at ``level``, downsampled along block a until d_a = ``target``; ``maps(d)`` gives
    the maps of the step from the level d of block a, or ``None`` without missing values
    (``WaveletOperatorTensorProd.downsample``)."""
    while level[a] < target:
        x = wavelets.downsample(x, level, block=a, maps=maps(level[a]))
        level = _with(level, a, level[a] + 1)
    return x, level


def _with(level: ScaleTensorProd, a: int, d: int) -> ScaleTensorProd:
    return (*level[:a], d, *level[a + 1 :])
