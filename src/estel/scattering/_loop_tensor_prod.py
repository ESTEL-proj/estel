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
at its low-pass scale, the map, at the level of the last wavelet scale of the block, is smoothed
by its low-pass filter Φ⁽ᵃ⁾ without the stride (``WaveletOperatorTensorProd.lowpass``,
M-LOWPASS); at the scale with the low-pass filter in every block, the real field X is centred
first over its window, X - ⟨X⟩ (OP-42), unless the plan proves its mean zero (M-COV).

**The second layer** follows STL too (M-S-TENSORPROD, "How STL reaches the second layer"): for each
j3, the moduli U_{j2}, j2 ≤ j3, are brought along block 0 to the level of j3₀ and filtered
along block 0, the complex results are downsampled along block 1 and filtered along block 1,
and so on; the result of the blocks 0 … a serves every j3 that starts with (j3₀, …, j3_a), the
low-pass scale of each block included (M-LOWPASS): at j3_a = J_a the arms are smoothed by Φ⁽ᵃ⁾,
and the arms whose own filter along block a is Φ⁽ᵃ⁾ join them there. At block a, the arms that
are at one level in every later block, with the same blocks where their filter is the low-pass
filter, are concatenated, so that one convolution filters them all; at the last block they
form, for each band orientation l3, the rows of the Gram matrix A of M-GRAM, group by group,
each group with the orientations of its arms (one along a block where their filter is the
low-pass filter), and the sums of every S4 of j3 are A A^H, those of every S3 the product of A
with the band map, after each map is set to zero outside its window, block by block
(``_tensor_prod``). No row of zeros pads a group. The rows outside M-IDX-TENSORPROD (j1 not
≤ j2) are computed and not read. At the scale with the low-pass filter in every block, each
arm is centred first over its own window, since it smooths a modulus (M-COV, "Numerical
stability").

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
``s4_rows``), divided by their per-chunk denominators, and packed into the floats of the
canonical set (maths.md M-CANON; ``_loop.compact_buffer``, ``statistics._layout.pack``): one float
for a real entry, none for an entry left out. S1 and S2 keep one of two conjugate orientations at a
paired scale. Every table grows with the chunks, never with the coefficients.
A mean with no valid pixel (M-MEAN, OP-3; ``LoopTensorProd.empty``) or with a single one (M-COV,
"The window"; ``LoopTensorProd.one_pixel``) is not computed: a scale without S1 and S2 is
skipped, but for the maps the second layer reads, and the rows of the second layer hold only the
chunks that are computed, so that no division by 0 is built. The power spectrum, when the plan has
it, comes last in the buffer (``spectra._tensor_prod``; M-PS-TENSORPROD).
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
from ..spectra._tensor_prod import spectrum_floats_tensor_prod
from ..statistics._grid import kept_orientations, turned_blocks
from ..statistics._layout import gather_tensor_prod
from ..wavelets._operator_tensor_prod import WaveletOperatorTensorProd
from . import _loop
from ._filters import STFiltersTensorProd, segments_tensor_prod
from ._loop import (
    Fix,
    GramRows,
    S3Chunks,
    S4Chunks,
    ScatteringValues,
    _divide_level,
    _Sum,
    centred_first,
    compact_buffer,
    field_moments,
    first_layer_centring,
    first_layer_floats,
    first_layer_sums,
    second_layer_sums,
)
from ._tensor_prod import FirstLayerScale, ScaleTensorProd

_Groups = dict[tuple[ScaleTensorProd, tuple[bool, ...]], Any]
"""The chains of arms of the second layer at a block: by the scales of their arms along the
blocks after it and the low-pass pattern of their heads, the stacked arms."""

if TYPE_CHECKING:
    from ._plan import STPlanTensorProd

# ---------------------------------------------------------------------- the loop


def values_tensor_prod(
    data: Data, plan: STPlanTensorProd, filters: STFiltersTensorProd
) -> ScatteringValues:
    """The statistics of ``data``, a ``DataTensorProd``, without normalisation (maths.md
    M-MOM, M-S-TENSORPROD, and M-PS-TENSORPROD when the plan holds the power spectrum), STL's
    ``ST_Operator_TensorProd`` with ``norm="vanilla"``, in the compact buffer of
    ``layout_tensor_prod(plan)``. Pure."""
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
    raw = x
    x, sums, mean_pre_std, std_pre_std = field_moments(
        x, filters.moments, loop.moments_denominator, axes, plan.standardize
    )
    # The field of the spectrum, as in the loop of single-domain data: after the standardisation,
    # not centred without it.
    field = x if plan.standardize else raw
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
        # OP-3; M-COV): they are not computed, but the scale still feeds the second layer, whose
        # means with no pixel, or a single one, the plan leaves out too.
        info = scales.get(scale)
        weights = filters.first_layer.get(scale)
        if info is not None and info.centred:  # X - ⟨X⟩ (M-COV, M-LOWPASS)
            # A mean of the loop: its sum goes through the hook of distributed runs too. It runs
            # over the window of S1 and S2 of X, a rectangle or every pixel without a mask, its
            # valid pixels with one (M-MEAN; maths.md M-MASK-TENSORPROD, "Low-pass filter"); S2
            # is then corrected for the residual mean.
            window = weights
            if window is None and info.window is not None:
                window = tuple(slice(start, stop) for start, stop in info.window)
            w = centred_first(backend, w, window, info.denominator, axes)
        if not xp.isdtype(w.dtype, "complex floating"):
            # X, real with the low-pass filter in every block: complex like the other maps.
            w = xp.astype(w, xp.result_type(w, xp.complex64))
        u = modulus(w)
        if info is not None:
            floats = _first_layer_means(backend, w, u, info, plan, axes, weights)
            s12 = {name: [*s12[name], floats[name]] for name in s12}
        band = {**band, scale: w}
        moduli = {**moduli, scale: u}

    # The second layer, every scale j3 of J' in lexicographic order: its sums, one global
    # sum (the hook of distributed runs), then the division.
    s34: dict[str, list[Any]] = {"S3": [], "S4": []}
    for sums, fix in _second_layer(backend, wavelets, plan, moduli, band, filters):
        # No sum when every S3 and S4 of j3 has no pixel (M-MEAN, OP-3) or a single one.
        divided = _divide_level(backend, sums, _loop._global_sum)
        if fix is not None:
            divided = fix(divided)  # without the means of the maps, the last sums
        for item, value in zip(sums[: len(divided)], divided, strict=True):
            s34 = {**s34, item.family: [*s34[item.family], value]}

    gather = gather_tensor_prod(plan)
    buffer = compact_buffer(
        backend,
        {"moments": moments, **s12, **s34},
        gather.s4_packs,
        filters.s4_pack,
        gather.s3_packs,
        filters.s3_pack,
    )
    if plan.spectrum is not None and filters.spectrum is not None:
        floats = spectrum_floats_tensor_prod(backend, field, plan.spectrum, filters.spectrum)
        buffer = xp.concat([buffer, floats], axis=1)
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
    low-pass filter, smoothed by it at the level of its last wavelet scale (M-LOWPASS). With
    missing values, each step takes the maps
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
            # Φ⁽ᵃ⁾ at the level of the last wavelet scale, without the stride (M-LOWPASS).
            chain, current = _bring(wavelets, chain, current, a, block.lowpass_level, maps)
            phi = filters.first_phi[prefix] if masked else None
            low = wavelets.lowpass(chain, current, block=a, maps=phi)
            low = xp.reshape(low, (int(low.shape[0]), 1, *tuple(low.shape[1:])))
            out.extend(stage(a + 1, (*prefix, block.J), current, low))
        return out

    return stage(0, (), (0,) * n_blocks, x)


def _first_layer_means(
    backend: Backend,
    w: Any,
    u: Any,
    info: FirstLayerScale,
    plan: STPlanTensorProd,
    axes: tuple[int, ...],
    weights: Any = None,
) -> dict[str, Any]:
    """The divided S1 and S2 means of the scale ``info`` of a tensor product, as the floats of
    their segments (``_loop.first_layer_sums``, one ``_loop._global_sum``, and one more before it
    with cross pairs, for their ε, then ``_loop.first_layer_floats``), S2 corrected for the mean
    of its map where the plan says so
    (``_loop.first_layer_centring``; M-COV). ``w`` and ``u`` are W_j x and its modulus, ``(Nb,
    *orientations reversed, Nc, *spatial)``, one orientation axis per block in reverse block
    order (``info.orientations`` in C order); the window of the means is ``info.window``, a
    rectangle or every pixel. With missing values, ``weights`` holds instead the window of the
    means as a 0/1 map of the product grid (``STFiltersTensorProd.first_layer``): the maps are set
    to zero outside it and summed over every pixel. As the weights are 0 or 1, the sums of the
    products of windowed maps are those of the products with the weights, bit for bit; only the
    modulus is windowed when neither a cross term nor the correction reads W_j x itself.

    The floats are those of the canonical set (M-CANON): of two conjugate orientations of a paired
    scale, the first; at the scale with the low-pass filter in every block, whose map is real, the
    real part alone of a cross chunk."""
    channels = plan.pairs
    wavelet = tuple(j < J for j, J in zip(info.scale, plan.J, strict=True))
    kept = kept_orientations(info.orientations, turned_blocks(wavelet, plan.paired))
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
    return first_layer_floats(
        backend, divided, channels, plan.loop.pairs, info.orientations, not any(wavelet), kept
    )


# ---------------------------------------------------------------------- second layer


def _second_layer(
    backend: Backend,
    wavelets: WaveletOperatorTensorProd,
    plan: STPlanTensorProd,
    moduli: dict[ScaleTensorProd, Any],
    band: dict[ScaleTensorProd, Any],
    filters: STFiltersTensorProd,
) -> list[tuple[list[_Sum], Fix | None]]:
    """For each scale j3 of J', in lexicographic order, the sums of its S3 and S4 means, from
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
    steps, phis = filters.second_steps, filters.second_phi
    masked = plan.mask is not None

    def as_arm(u: Any) -> Any:
        # (Nb, L'_{B-1}, …, L'_0, Nc, *spatial) -> (Nb, 1, L'·Nc, *spatial): one arm, whose rows
        # are its orientations (one along a block at its low-pass scale) and channels.
        spatial = tuple(int(n) for n in u.shape[1 + n_blocks + 1 :])
        return xp.reshape(u, (int(u.shape[0]), 1, -1, *spatial))

    def level_of(prefix: ScaleTensorProd, a: int, j: int, tail: ScaleTensorProd) -> ScaleTensorProd:
        head = tuple(blocks[b].level_of(prefix[b]) for b in range(a))
        rest = tuple(blocks[a + 1 + i].level_of(t) for i, t in enumerate(tail))
        return (*head, blocks[a].level_of(j), *rest)

    def stage(
        a: int, prefix: ScaleTensorProd, groups: _Groups
    ) -> list[tuple[list[_Sum], Fix | None]]:
        # ``groups``: for each tail (j2_a, …, j2_{B-1}) and low-pass pattern of the heads
        # (j2_0 … j2_{a-1}) ≤ prefix (``_tensor_prod.lowpass_pattern``), those arms, filtered
        # along the blocks 0 … a - 1, stacked on the axis after the a band orientations:
        # (Nb, L3_{a-1}, …, L3_0, n_arms, rows, *spatial), the rows uniform within the stack.
        if a == n_blocks:
            stacks = [groups[key] for key in sorted(groups, key=lambda key: key[1])]
            return [_leaf(backend, plan, filters, prefix, stacks, band[prefix])]
        block = blocks[a]
        keys = sorted({(tail[1:], pattern) for tail, pattern in groups})
        out: list[tuple[list[_Sum], Fix | None]] = []
        chains: _Groups = {}
        # The arms of a chain, along the axis 1 + a: for each j2_a = 0, 1, … in turn, the arms
        # whose scales in the earlier blocks are ≤ prefix (M-S-TENSORPROD).
        for j in range(block.J):
            filtered: _Groups = {}
            for tail, pattern in keys:
                chain = (tail, (*pattern, False))
                level = level_of(prefix, a, j, tail)
                previous = chains.get(chain)
                if previous is not None:
                    before = level_of(prefix, a, j - 1, tail)

                    def maps(
                        d: int,
                        prefix: ScaleTensorProd = prefix,
                        tail: ScaleTensorProd = tail,
                        pattern: tuple[bool, ...] = pattern,
                    ) -> tuple[Any, Any] | None:
                        # Read by their key: with a mask, a missing map fails.
                        return steps[(prefix, tail, pattern, d)] if masked else None

                    previous, _ = _bring(wavelets, previous, before, a, block.scale_levels[j], maps)
                new = groups.get(((j, *tail), pattern))
                parts = [p for p in (previous, new) if p is not None]
                if not parts:
                    continue
                stacked = parts[0] if len(parts) == 1 else xp.concat(parts, axis=1 + a)
                chains = {**chains, chain: stacked}
                filtered = {**filtered, chain: wavelets.convolve(stacked, j, block=a, level=level)}
            out.extend(stage(a + 1, (*prefix, j), filtered))
        if block.has_lowpass:
            # j3_a = J_a: Φ⁽ᵃ⁾ at the level of the last wavelet scale, without the stride, on the
            # chain of the wavelet arms as it stands, and apart on the arms whose filter j2_a is
            # the low-pass filter too, which have one orientation along the block (M-LOWPASS).
            filtered = {}
            for tail, pattern in keys:
                level = level_of(prefix, a, block.J, tail)
                for low in (False, True):
                    chain = (tail, (*pattern, low))
                    stacked = groups.get(((block.J, *tail), pattern)) if low else chains.get(chain)
                    if stacked is None:
                        continue
                    phi = phis[(prefix, tail, (*pattern, low))] if masked else None
                    smoothed = wavelets.lowpass(stacked, level, block=a, maps=phi)
                    filtered = {
                        **filtered,
                        chain: xp.reshape(
                            smoothed, (int(smoothed.shape[0]), 1, *tuple(smoothed.shape[1:]))
                        ),
                    }
            out.extend(stage(a + 1, (*prefix, block.J), filtered))
        return out

    return stage(0, (), {(j2, ()): as_arm(u) for j2, u in moduli.items()})


def _leaf(
    backend: Backend,
    plan: STPlanTensorProd,
    filters: STFiltersTensorProd,
    j3: ScaleTensorProd,
    stacks: list[Any],
    band: Any,
) -> tuple[list[_Sum], Fix | None]:
    """The sums of S3 and S4 at j3, and the fix of their correction or ``None``
    (``_loop.second_layer_sums``): each map set to zero outside its window, block by block
    without missing values, on the product grid with them, then the Gram products. Their rows P
    are the arms j2 ≤ j3 in the order of ``SecondLayerScale.arms``, each with its orientations
    (in reverse block order) and channels; the band orientations l3 in reverse block order too.
    ``stacks`` holds the arms group by group (``SecondLayerScale.groups``), each with its own
    number of rows: their rows are concatenated, never filled with zeros. At the scale with the
    low-pass filter in every block, each arm is centred first over its own window (maths.md M-COV,
    "Numerical stability"). No sum when no mean of j3 is computed."""
    xp = backend.xp
    n_blocks = plan.n_blocks
    info = plan.loop.second(j3)
    with_s3, with_s4 = info.s3_rows.shape[0] > 0, info.s4_rows.shape[0] > 0
    if not with_s3 and not with_s4:
        return [], None
    n_spatial = len(plan.spatial_shape)
    axes = tuple(range(-n_spatial, 0))
    spatial = tuple(int(n) for n in band.shape[len(band.shape) - n_spatial :])
    n_batch = int(band.shape[0])
    windows = filters.windows.get(j3)
    w = xp.reshape(band, (n_batch, -1, plan.n_channels, *spatial))
    if windows is not None and info.band_window is not None:
        w = w * windows[info.band_window]
    rows_of: list[Any] = []
    for stack, (start, stop) in zip(stacks, info.groups, strict=True):
        n_arms = stop - start
        # (Nb, L3_{B-1}, …, L3_0, n, rows, *spatial) -> (Nb, L3, n, rows, *spatial)
        v = xp.reshape(stack, (n_batch, -1, n_arms, int(stack.shape[1 + n_blocks + 1]), *spatial))
        if info.centred:
            v = _centred_arms(backend, v, info.centred[start:stop], windows, info, start, axes)
        if windows is not None:
            of_arms = xp.stack([windows[i] for i in info.arm_windows[start:stop]], axis=0)
            v = v * of_arms[:, None, ...]
        first = 0
        for a, axes_a in enumerate(plan.wavelets.axes):
            n_axes = len(axes_a)
            before, after = first, n_spatial - first - n_axes
            crops = filters.arm_crops[j3][a]
            if crops is not None:
                own = crops[start:stop]
                shape = (n_arms, 1, *(1,) * before, *tuple(own.shape[1:]), *(1,) * after)
                v = v * xp.reshape(own, shape)
            first += n_axes
        rows_of.append(xp.reshape(v, (n_batch, int(v.shape[1]), -1, *spatial)))
    v = rows_of[0] if len(rows_of) == 1 else xp.concat(rows_of, axis=2)
    first = 0
    for a, axes_a in enumerate(plan.wavelets.axes):
        n_axes = len(axes_a)
        before, after = first, n_spatial - first - n_axes
        band_crop = filters.band_crops[j3][a]
        if band_crop is not None:
            w = w * xp.reshape(band_crop, (*(1,) * before, *tuple(band_crop.shape), *(1,) * after))
        first += n_axes
    s3_segments = segments_tensor_prod(info.s3_rows, info.s3_denominators, info.s3_segments)
    rows = GramRows(
        arms=info.arm_shapes,
        band=plan.orientations_at(j3),
        n_channels=plan.n_channels,
        s3=tuple(
            S3Chunks(segment_rows, taken, denominators, corners, offsets)
            for (segment_rows, _), taken, denominators, corners, offsets in zip(
                s3_segments,
                filters.s3_rows[j3],
                filters.s3_denominators[j3],
                filters.s3_corners[j3],
                filters.s3_offsets[j3],
                strict=True,
            )
        ),
        s4=tuple(
            S4Chunks(*tables)
            for tables in zip(
                filters.s4_corners[j3],
                filters.s4_offsets[j3],
                filters.s4_denominators[j3],
                strict=True,
            )
        ),
    )
    return second_layer_sums(
        backend,
        v,
        w,
        rows,
        with_s3,
        with_s4,
        info.means,
        # Read by its key: a missing table fails, never leaves S3 and S4 uncentred.
        None if info.means is None else filters.centring[j3],
        windows,
    )


def _centred_arms(
    backend: Backend,
    v: Any,
    centred: tuple[tuple[Any, float], ...],
    windows: Any,
    info: Any,
    start: int,
    axes: tuple[int, ...],
) -> Any:
    """The arms ``v``, ``(Nb, 1, n, rows, *spatial)``, of the scale with the low-pass filter in
    every block, each centred first over its own window (``_loop.centred_first``), then complex
    like the other second-layer maps: their mean is never proved zero, and dominates their
    fluctuations (maths.md M-COV, "Numerical stability", "What the plan centres"). ``centred``
    holds the window of each arm, a rectangle, or ``None`` with missing values, whose windows
    are the 0/1 maps ``windows`` of the level."""
    xp = backend.xp
    arms = []
    for i, (box, denominator) in enumerate(centred):
        window = (
            windows[info.arm_windows[start + i]]
            if box is None
            else tuple(slice(lo, hi) for lo, hi in box)
        )
        arms.append(centred_first(backend, v[:, :, i], window, denominator, axes))
    found = xp.stack(arms, axis=2)
    return xp.astype(found, xp.result_type(found, xp.complex64))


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
