# AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval.
"""The oracle for tensor products: section 3 of ``docs/maths.md``.

A second implementation of the mathematics, written to be read against ``docs/maths.md`` rather
than to be fast (reference, §4.2): float64, NumPy and the standard library only, nothing from the
rest of ``estel``. The entries of sections 1 and 2 apply block by block (§3, "Source"), so this
module calls the Cartesian oracle (``cartesian.py``) along the axes of one block at a time: it
moves them to the end, applies the Cartesian function, and moves them back. The moments, the
standardisation, the reference and the flattening are those of ``common.py``.

**Conventions.**

- ``blocks`` lists the number of spatial axes of each block, in block order: 2 for a 2D block
  (section 1), 1 for a 1D block (section 2); ``(2, 1)`` is space and time. Arrays are
  ``(Nb, Nc, *N⁽⁰⁾, …, *N⁽ᴮ⁻¹⁾)``: the spatial axes of the blocks, in block order, last
  (M-DATA-TENSORPROD). Every function acts on the last ``sum(blocks)`` axes, whatever the leading
  axes are.
- A scale, an orientation and a level are tuples with one entry per block (M-NOT-TENSORPROD). The
  low-pass filter of block a is its scale J_a (M-LP).
- Without a mask, the field is brought to the level of a scale in every block first, then the
  block convolutions are applied in block order (M-W1-TENSORPROD, M-S-TENSORPROD); STL's
  interleaved order is not followed (decisions of the maintainer on issue #126).
- With a mask (M-MASK-TENSORPROD of ``docs/maths.md``; LF8), the order of that entry
  is part of the definition and is followed: block 0 first; along each block, its downsamplings,
  each a step of M-DOWN-MASK with τ_a, then its convolution, before the next block. Data and
  masks go together through each operation (``spec_first_layer_masked_tensor_prod``,
  ``spec_second_layer_masked_tensor_prod``). A mask is a boolean array of the spatial shape,
  True where a pixel is invalid, as in ``common``; a window is a 0/1 map of weights. The masked
  path holds no NaN: the missing pixels are set to 0 (OP-27), and only a mean with an empty
  window (M-MEAN, OP-3), or a window of one pixel (M-COV, "The window"), is NaN.
  ``spec_masks_tensor_prod`` returns every mask and window.
- The crop (M-CROP, since LF57; M-LOWPASS, "Windows", since LF60): the means of the statistics
  take, along a block whose last filter is a wavelet, the width of M-CROP of that block, and
  along a block at its low-pass scale the widths of M-LOWPASS, "Windows", at the start and the
  end of each axis, each from the history of that block alone
  (``spec_windows_lowpass_tensor_prod``, ``spec_map_window_lowpass_tensor_prod``).
  ``spec_crop_width_tensor_prod`` and ``spec_crop_window_tensor_prod``, and the functions of the
  wavelet scales alone in S3 and S4 that crop with them (``spec_scattering_tensor_prod``,
  ``spec_scattering_masked_tensor_prod``, ``spec_windows_centred_tensor_prod``,
  ``spec_statistics_centred_tensor_prod``), keep along a block at its low-pass scale the border
  of M-BORDER-TENSORPROD, 0 (OP-81); the statistics no longer use them.
  ``spec_border_tensor_prod`` and the functions that crop with it (``spec_crop_tensor_prod``,
  ``spec_mean_tensor_prod``, ``spec_window_tensor_prod``, the ``"windows"`` of
  ``spec_masks_tensor_prod``) keep M-BORDER-TENSORPROD and its reduction (OP-13); the
  statistics no longer use them either.
- The statistics are STL's full grids (M-S-TENSORPROD, "Shapes"), with J'_a = J_a + 1 on every
  scale axis of block a since LF6 (M-LOWPASS, "Storage"): ``mean`` and ``var`` ``(Nb, Nc)``,
  real; S1 and S2 ``(Nb, Nc, Nc, *J', *L)``, S3 ``(Nb, Nc, Nc, *J', *J', *L, *L)`` indexed
  ``[c1, c2, *j2, *j3, *l2, *l3]`` and S4 ``(Nb, Nc, Nc, *J', *J', *J', *L, *L, *L)`` indexed
  ``[c1, c2, *j1, *j2, *j3, *l1, *l2, *l3]``, one axis per block in each group, complex, NaN
  where no coefficient exists. The functions of the wavelet scales alone in S3 and S4 keep
  ``*J`` on the scale axes of S3 and S4.

Every public function lists the ``M-`` IDs it implements; ``tools/check_maths_ids.py`` checks
the mapping in both directions; the functions of the masked path cite M-MASK-TENSORPROD, an
entry of ``docs/maths.md``.
The spectrum of ``spec_apply_tensor_prod`` (``compute_PS``) is that of ``spectra.py``
(``spec_spectra_frequency_tensor_prod``; M-PS-TENSORPROD, LF10). The reductions (OP-44) are not part
of tensor products in ESTEL 1.0.0. ``iso`` is, since LF26 (M-RED-CONJUGATION); the others are
not.
"""

from __future__ import annotations

import functools
import itertools
import math
import operator
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import cartesian, common, spectra

Array = NDArray[Any]
Mask = common.Mask
Statistics = dict[str, Any]
Scale = tuple[int, ...]
Entry = tuple[int, int, tuple[Scale, ...]]
"""An entry of a reduced family at given scales: its two channels, and the orientation of each
of its filters."""

ORIENTATIONS = {2: 4, 1: 2}
"""The default L of a block in 1.0.0, per number of spatial axes (M-DATA-TENSORPROD,
M-DEF-TENSORPROD); since LF63 the first block has L = 1 when every block is 1D
(``spec_default_orientations_tensor_prod``)."""
THRESHOLDS = {2: 0.33, 1: 0.5}
"""τ_a, the threshold of a masked downsampling along a block, per number of its spatial axes: 0.33
for a 2D block (M-DOWN-MASK), 0.5 for a 1D block (M-SMOOTH-1D) (M-MASK-TENSORPROD, "Notation")."""


def _check_blocks(blocks: Sequence[int]) -> tuple[int, ...]:
    out = tuple(int(n) for n in blocks)
    if not out or any(n not in (1, 2) for n in out):
        raise ValueError(
            f"blocks={blocks!r}: pass one entry per block, 2 for a 2D block and 1 for a 1D "
            "block, for example (2, 1) (M-DATA-TENSORPROD)."
        )
    return out


def _block_sizes(spatial: Sequence[int], blocks: Sequence[int]) -> list[tuple[int, ...]]:
    """The sizes of each block, from the spatial shape."""
    sizes, start = [], 0
    for n_axes in blocks:
        sizes.append(tuple(int(n) for n in spatial[start : start + n_axes]))
        start += n_axes
    return sizes


# ---------------------------------------------------------------------- notation


def spec_along_block_tensor_prod(
    y: Array, blocks: Sequence[int], a: int, function: Callable[[Array], Array]
) -> Array:
    """``function`` applied along the axes of block ``a`` of ``y`` only. Implements M-NOT-TENSORPROD
    (the operations of one block act on its axes only).

    The axes of block a are moved to the end, ``function`` acts on the last ``blocks[a]`` axes
    (it may change their sizes), and they are moved back to their place.
    """
    n_spatial = sum(blocks)
    start = y.ndim - n_spatial + sum(blocks[:a])
    axes = list(range(start, start + blocks[a]))
    last = list(range(-blocks[a], 0))
    out: Array = np.moveaxis(function(np.moveaxis(y, axes, last)), last, axes)
    return out


def spec_level_tensor_prod(
    y: Array, blocks: Sequence[int], steps: Sequence[int], pbc: Sequence[bool]
) -> Array:
    """``y`` downsampled ``steps[a]`` times along block a, for every block. Implements
    M-NOT-TENSORPROD (x⁽ᵈ⁾, by M-DOWN along the axes of each block; M-SMOOTH-2D, M-SMOOTH-1D).

    The downsamplings of different blocks act on different axes and commute; they are applied
    block after block, in block order.
    """
    for a, n_axes in enumerate(blocks):
        for _ in range(steps[a]):
            down = functools.partial(cartesian.spec_downsample_cartesian, ndim=n_axes, pbc=pbc[a])
            y = spec_along_block_tensor_prod(y, blocks, a, down)
    return y


# ---------------------------------------------------------------------- data and defaults


def spec_defaults_tensor_prod(
    blocks: Sequence[int], spatial_shape: Sequence[int]
) -> dict[str, Any]:
    """The default parameters of a tensor product with ``blocks`` and ``spatial_shape``.
    Implements M-DEF-TENSORPROD.

    J_a = ⌊log₂ min N⁽ᵃ⁾⌋ - 2 and L_a = 4 for a 2D block, 2 for a 1D block; K = 5 in every
    block; the other parameters as in M-DEF. Every block has its low-pass filter, which no
    parameter turns off (M-LP). These L are those of 1.0.0, the defaults of ``covering=False``;
    ``spec_apply_tensor_prod`` takes those of M-ORIENT-TENSORPROD
    (``spec_default_orientations_tensor_prod``), L_a = 1 in the first block when every block is
    1D.
    """
    blocks = _check_blocks(blocks)
    sizes = _block_sizes(spatial_shape, blocks)
    return {
        "J": [math.floor(math.log2(min(block))) - 2 for block in sizes],
        "L": [ORIENTATIONS[n_axes] for n_axes in blocks],
        "K": cartesian.KERNEL_SIZE_CARTESIAN,
        "norm": "self",
        "ref_batch_mean": False,
        "standardize": True,
        "cross_matrix": "upper triangle",
    }


def spec_data_tensor_prod(
    array: Any,
    blocks: Sequence[int],
    pbc: Any,
    J: Any = None,  # noqa: N803
    L: Any = None,  # noqa: N803
    *,
    mask: Any = None,
) -> tuple[Array, list[int], list[int], list[bool]]:
    """The array promoted to ``(Nb, Nc, *spatial)`` in float64, and the J, L and ``pbc`` of each
    block. Implements M-DATA-TENSORPROD, and the refusals of M-MASK-TENSORPROD ("Data").

    An array with the spatial axes only is one map, ``(1, 1, …)``; with one more axis, its
    first axis is the channels. The data are real; ``pbc`` is one boolean per block (OP-4). J
    and L are lists with one entry per block, an entry ``None`` (or no list) giving the default
    of the block (M-DEF-TENSORPROD); they are copied, never completed in place (OP-83). Each size
    of block a must be divisible by 2^(J_a - 1) (OP-8). A 1D block takes L = 1 or 2 (M-WAV-1D).

    Missing data (M-MASK-TENSORPROD, "Data"; LF8, in place of the refusal of OP-41 and OP-80):
    ``mask`` and the NaN of the array are checked by ``spec_read_mask_tensor_prod``, which raises
    on what the entry refuses; the NaN it accepts, those of a single map or inside ``mask``, are
    left in the returned array, and ``spec_read_mask_tensor_prod`` returns the mask.
    """
    blocks = _check_blocks(blocks)
    n_spatial = sum(blocks)
    x = np.asarray(array)
    if np.iscomplexobj(x):
        raise ValueError("the data must be real (M-DATA-TENSORPROD); pass a real array.")
    if not n_spatial <= x.ndim <= n_spatial + 2:
        raise ValueError(
            f"the array has {x.ndim} axes; pass ({n_spatial} spatial axes), (Nc, ...) or "
            "(Nb, Nc, ...) (M-DATA-TENSORPROD)."
        )
    x = np.array(x, dtype=np.float64).reshape((1,) * (n_spatial + 2 - x.ndim) + x.shape)
    # Only its refusals here: the mask is not returned, so that this function returns what it did
    # before LF8; spec_apply_tensor_prod reads the mask again.
    spec_read_mask_tensor_prod(x, blocks, mask)
    sizes = _block_sizes(x.shape[2:], blocks)
    defaults = spec_defaults_tensor_prod(blocks, x.shape[2:])
    parameters = {}
    for name, given in (("J", J), ("L", L)):
        if given is None:
            given = [None] * len(blocks)
        # A Python or NumPy integer, or a string, is not a list (OP-83).
        if isinstance(given, str) or np.ndim(given) != 1 or len(given) != len(blocks):
            raise ValueError(
                f"{name}={given!r}: pass a list with one entry per block ({len(blocks)}), an "
                "entry None for the default of the block (M-DATA-TENSORPROD, OP-83)."
            )
        parameters[name] = [
            default if value is None else int(value)
            for value, default in zip(given, defaults[name], strict=True)
        ]
    n_scales, n_orient = parameters["J"], parameters["L"]
    if isinstance(pbc, bool | np.bool_) or len(pbc) != len(blocks):
        raise ValueError(
            f"pbc={pbc!r}: pass one boolean per block ({len(blocks)}) (M-DATA-TENSORPROD, OP-4)."
        )
    periodic = list(pbc)
    if not all(isinstance(p, bool | np.bool_) for p in periodic):
        raise ValueError(
            f"pbc={pbc!r}: pass True or False for each block (M-DATA-TENSORPROD, OP-4)."
        )
    for a, (n_axes, block) in enumerate(zip(blocks, sizes, strict=True)):
        if n_scales[a] < 1:
            raise ValueError(
                f"block {a} has J = {n_scales[a]}: pass J >= 1 for each block (block sizes "
                f"{block}; M-DATA-TENSORPROD, OP-83)."
            )
        if any(n % 2 ** (n_scales[a] - 1) for n in block):
            raise ValueError(
                f"the sizes {block} of block {a} are not divisible by 2^(J-1) = "
                f"{2 ** (n_scales[a] - 1)} (M-DATA-TENSORPROD, OP-8); use a smaller J or other "
                "sizes."
            )
        if n_orient[a] < 1 or (n_axes == 1 and n_orient[a] not in (1, 2)):
            raise ValueError(
                f"block {a} has L = {n_orient[a]}: a 1D block takes L = 1 or 2, a 2D block "
                "L >= 1 (M-DATA-TENSORPROD, M-WAV-1D)."
            )
    return x, n_scales, n_orient, [bool(p) for p in periodic]


def spec_read_mask_tensor_prod(x: Array, blocks: Sequence[int], mask: Any = None) -> Mask:
    """The mask m⁽⁰⁾ of the data ``x``, ``(Nb, Nc, *spatial)``, as a boolean array of the spatial
    shape, True where a pixel is missing, or ``None`` without missing data. Implements
    M-MASK-TENSORPROD ("Data"), with OP-26.

    - ``mask`` a boolean array of the spatial shape ``(*N⁽⁰⁾, …, *N⁽ᴮ⁻¹⁾)``: that map, shared by
      every batch element and channel (OP-26).
    - ``mask`` a list with one entry per block, each a boolean array of the shape of that block or
      ``None``: their union on the product grid, m⁽⁰⁾[n] = 1 if p_a[n_a] = 1 for some block a
      (a list of ``None`` only is a mask with no missing pixel).
    - With two blocks or more, a bare array of the shape of one block is refused, with a message
      that shows the list form.
    - Without ``mask``: the NaN of ``x`` are the mask for a single map only, Nb = Nc = 1, whatever
      their pattern; NaN in batched data are refused (LF54). Without NaN: ``None``.
    - NaN outside a given mask are refused.

    A mask with no missing pixel is a mask: it is returned, and goes through the masked path.
    """
    blocks = _check_blocks(blocks)
    spatial = tuple(x.shape[2:])
    sizes = _block_sizes(spatial, blocks)
    nan = np.isnan(x)
    if mask is None:
        if not nan.any():
            return None
        if x.shape[0] * x.shape[1] != 1:
            raise ValueError(
                f"the data hold NaN in a batch of {x.shape[0]} x {x.shape[1]} maps: the NaN are "
                "read as the mask of a single map only (M-MASK-TENSORPROD, OP-26; LF54). Pass "
                "the mask explicitly, one map of the spatial shape shared by every batch element "
                "and channel."
            )
        invalid: Array = nan.reshape(spatial)
        return invalid
    if isinstance(mask, list | tuple):
        if len(mask) != len(blocks):
            raise ValueError(
                f"mask is a list of length {len(mask)}; pass one entry per block "
                f"({len(blocks)}), a boolean array of the shape of that block or None "
                "(M-MASK-TENSORPROD)."
            )
        invalid = np.zeros(spatial, dtype=bool)
        start = 0
        for a, (entry, block) in enumerate(zip(mask, sizes, strict=True)):
            if entry is not None:
                mu_a = np.asarray(entry, dtype=bool)
                if mu_a.shape != block:
                    raise ValueError(
                        f"mask[{a}] has shape {mu_a.shape}; pass a boolean array of the shape "
                        f"{block} of block {a}, or None (M-MASK-TENSORPROD)."
                    )
                # p_a along the axes of block a, constant along the other blocks.
                shape = [1] * len(spatial)
                shape[start : start + blocks[a]] = block
                invalid = invalid | mu_a.reshape(shape)
            start += blocks[a]
    else:
        invalid = np.asarray(mask, dtype=bool)
        if invalid.shape != spatial:
            of_block = [a for a, block in enumerate(sizes) if invalid.shape == block]
            if len(blocks) >= 2 and of_block:
                example = ", ".join("m" if a == of_block[0] else "None" for a in range(len(blocks)))
                raise ValueError(
                    f"the mask has the shape {invalid.shape} of block {of_block[0]}, not the "
                    f"spatial shape {spatial}: pass a list with one entry per block, for example "
                    f"mask=[{example}] (M-MASK-TENSORPROD)."
                )
            raise ValueError(
                f"the mask has shape {invalid.shape}; pass a boolean array of the spatial shape "
                f"{spatial}, or a list with one entry per block (M-MASK-TENSORPROD)."
            )
    outside = int((nan & ~invalid).sum())
    if outside:
        raise ValueError(
            f"the data hold NaN outside the mask ({outside} pixels); add them to the mask, or "
            "replace them by values (M-MASK-TENSORPROD)."
        )
    return invalid


# ---------------------------------------------------------------------- low-pass filter


def spec_lowpass_tensor_prod(
    blocks: Sequence[int],
    spatial_shape: Sequence[int],
    J: Sequence[int],  # noqa: N803
) -> list[bool]:
    """Whether each block has a low-pass filter by 1.0.0's rule, which the masks of
    ``spec_masks_tensor_prod`` follow. Implements M-LP (existence; OP-34).

    Block a has one only if each of its sizes is divisible by 2^J_a. Its scale is J_a, realised
    by the cascade of the smoothing kernels: the field at level J_a along the block, with no
    further computation (``spec_first_layer_tensor_prod``). Since LF6 every block has its
    low-pass filter, whatever its sizes (``spec_lowpass_flags_tensor_prod``).
    """
    sizes = _block_sizes(spatial_shape, _check_blocks(blocks))
    return [all(n % 2**j_a == 0 for n in block) for j_a, block in zip(J, sizes, strict=True)]


# ---------------------------------------------------------------------- index sets


def spec_precedes_tensor_prod(j: Scale, j_prime: Scale) -> bool:
    """j ≤ j': j_a ≤ j'_a in every block. Implements M-IDX-TENSORPROD (the partial order)."""
    return all(a <= b for a, b in zip(j, j_prime, strict=True))


def spec_index_sets_tensor_prod(J: Sequence[int], lowpass: Sequence[bool]) -> dict[str, list[Any]]:  # noqa: N803
    """The index sets of the statistics, in lexicographic order (the last block fastest).
    Implements M-IDX-TENSORPROD.

    ``"all"``: J_all, the scales of S1 and S2, 0 ≤ j_a ≤ J'_a - 1 with J'_a = J_a + 1 when block a
    has a low-pass filter; ``"wavelet"``: J_w, 0 ≤ j_a ≤ J_a - 1; ``"S3"``: the pairs
    (j₂, j₃) of J_w with j₂ ≤ j₃; ``"S4"``: the triples (j₁, j₂, j₃) of J_w with j₁ ≤ j₂ ≤ j₃.
    """
    extended = [j_a + int(lp) for j_a, lp in zip(J, lowpass, strict=True)]
    every = list(itertools.product(*(range(n) for n in extended)))
    wavelet = list(itertools.product(*(range(n) for n in J)))
    pairs = [(j2, j3) for j3 in wavelet for j2 in wavelet if spec_precedes_tensor_prod(j2, j3)]
    triples = [
        (j1, j2, j3)
        for j3 in wavelet
        for j2 in wavelet
        if spec_precedes_tensor_prod(j2, j3)
        for j1 in wavelet
        if spec_precedes_tensor_prod(j1, j2)
    ]
    return {"all": every, "wavelet": wavelet, "S3": pairs, "S4": triples}


# ---------------------------------------------------------------------- first layer


def spec_wavelet_transform_tensor_prod(
    y: Array,
    blocks: Sequence[int],
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    wavelet: Sequence[bool],
) -> Array:
    """The block convolutions of a tensor wavelet, on ``y`` already at its level, in block
    order. Implements M-W1-TENSORPROD (without its downsampling, as M-S-TENSORPROD uses it).

    For each block a with ``wavelet[a]``, ``ψ⁽ᵃ⁾_l ⋆_a`` for l = 0 … L_a - 1, a new orientation
    axis of size L_a; for a block taken at its low-pass scale, nothing is computed and the
    orientation axis has size 1 (orientation 0, M-LP). The orientation axes are placed in block
    order in front of the spatial axes: ``(…, L₀, …, L_{B-1}, *spatial)``. The intermediate
    results are complex: no modulus is taken.
    """
    n_spatial = sum(blocks)
    for a, n_axes in enumerate(blocks):
        position = y.ndim - n_spatial
        if not wavelet[a]:
            y = np.expand_dims(y, position)
            continue
        psi = cartesian._wavelets_cartesian(n_axes, L[a], cartesian.KERNEL_SIZE_CARTESIAN)
        y = np.stack(
            [
                spec_along_block_tensor_prod(
                    y,
                    blocks,
                    a,
                    functools.partial(
                        cartesian.spec_correlate_cartesian, kernel=psi[ell], pbc=pbc[a]
                    ),
                )
                for ell in range(L[a])
            ],
            axis=position,
        )
    return y


def spec_first_layer_tensor_prod(
    x: Array,
    blocks: Sequence[int],
    j: Scale,
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
) -> Array:
    """W_{j,l} x for every orientation l of scale ``j``, ``(Nb, Nc, *L', *spatial at level j)``.
    Implements M-W1-TENSORPROD and M-LP (realisation, the centred scale).

    The field is brought to level d = j in every block (j_a = J_a for the low-pass filter of
    block a, M-LP), then the block wavelets are applied in block order
    (``spec_wavelet_transform_tensor_prod``). L'_a = L_a along a block at a wavelet scale, 1 along a
    block at its low-pass scale. At the scale with the low-pass filter in every block, the
    result is the field X at level (J₀, …, J_{B-1}) centred, X - ⟨X⟩, the mean over all its
    pixels (OP-42). The modulus U_{j,l} = |W_{j,l}| is left to the caller.
    """
    wavelet = [j_a < J_a for j_a, J_a in zip(j, J, strict=True)]
    level = spec_level_tensor_prod(x, blocks, j, pbc)
    if not any(wavelet):
        axes = tuple(range(level.ndim - sum(blocks), level.ndim))
        level = level - level.mean(axis=axes, keepdims=True)
    return spec_wavelet_transform_tensor_prod(level, blocks, L, pbc, wavelet)


# ---------------------------------------------------------------------- borders and means


def spec_border_tensor_prod(
    histories: Sequence[tuple[int, ...]], levels: Sequence[int], pbc: Sequence[bool]
) -> list[int]:
    """The border width of each block, from its own convolution history and level. Implements
    M-BORDER-TENSORPROD.

    M-BORDER (or its 1D form) block by block: 0 if the block is periodic, or without a
    convolution in it; a block taken at its low-pass scale has an empty history, since the low-
    pass filter is not a convolution in this count (OP-81).
    """
    return [
        cartesian.spec_border_cartesian(history, level, periodic)
        for history, level, periodic in zip(histories, levels, pbc, strict=True)
    ]


def spec_crop_tensor_prod(y: Array, blocks: Sequence[int], borders: Sequence[int]) -> Array:
    """``y`` without the border of each block, along the axes of that block. Implements
    M-BORDER-TENSORPROD (the crop, and the reduction of a border too large, OP-13).

    A border with 2β_a ≥ the smallest size of block a is reduced to ⌊(min N⁽ᵃ⁾ - 1) / 2⌋, as in
    M-BORDER, block by block.
    """
    n_spatial = sum(blocks)
    index: list[Any] = [slice(None)] * (y.ndim - n_spatial)
    sizes = _block_sizes(y.shape[y.ndim - n_spatial :], blocks)
    for block, border in zip(sizes, borders, strict=True):
        if border and 2 * border >= min(block):
            border = (min(block) - 1) // 2
        index += [slice(border, n - border) for n in block]
    out: Array = y[tuple(index)]
    return out


def spec_mean_tensor_prod(y: Array, blocks: Sequence[int], borders: Sequence[int]) -> Array:
    """The mean of ``y`` over the spatial axes of every block, after the crop of each block.
    Implements M-BORDER-TENSORPROD and M-MEAN, without mask; with a mask, the means are taken over
    the windows of ``spec_window_tensor_prod`` (M-MASK-TENSORPROD)."""
    kept = spec_crop_tensor_prod(y, blocks, borders)
    n_spatial = sum(blocks)
    out: Array = kept.mean(axis=tuple(range(kept.ndim - n_spatial, kept.ndim)))
    return out


# ---------------------------------------------------------------------- missing data (LF8)


def spec_mask_down_tensor_prod(
    invalid: NDArray[np.bool_], blocks: Sequence[int], a: int, pbc: Sequence[bool]
) -> tuple[NDArray[np.bool_], Array]:
    """T_a m and f: the mask part of one downsampling step along block a, from the level d to
    d + e_a. Implements M-MASK-TENSORPROD (T_a m = 1[D_a m > τ_a]), with M-DOWN-MASK,
    M-SMOOTH-1D and OP-12.

    D_a is the step of M-DOWN along the axes of block a (kernel s_a, the padding of block a),
    applied to the 0/1 map m as to the data: f = D_a m is a map of the product grid, which depends
    on the coordinates of every block. A pixel is invalid if f > τ_a, τ_a = 0.33 for a 2D block
    and 0.5 for a 1D block; a pixel with f = τ_a exactly is valid (OP-12). Returns T_a m and f.
    """
    down = functools.partial(cartesian.spec_downsample_cartesian, ndim=blocks[a], pbc=pbc[a])
    fraction = spec_along_block_tensor_prod(invalid.astype(np.float64), blocks, a, down)
    invalid_out: NDArray[np.bool_] = fraction > THRESHOLDS[blocks[a]]
    return invalid_out, fraction


def spec_mask_conv_tensor_prod(
    invalid: NDArray[np.bool_], blocks: Sequence[int], a: int, pbc: Sequence[bool]
) -> NDArray[np.bool_]:
    """Δ_a m = 1[(E_a ⋆_a m) > 0]: the mask of a convolution along block a. Implements
    M-MASK-TENSORPROD ("Convolution along block a"), with M-MASK.

    An output whose block-wavelet support touches an invalid pixel is invalid. E_a is the box of
    K = 5 ones on each axis of block a; the mask is padded along block a as the data, circular if
    ``pbc[a]``, replicate otherwise: the filtering of M-CONV of the 0/1 map by E_a.
    """
    box = np.ones((cartesian.KERNEL_SIZE_CARTESIAN,) * blocks[a])
    conv = functools.partial(cartesian.spec_correlate_cartesian, kernel=box, pbc=pbc[a])
    touched = spec_along_block_tensor_prod(invalid.astype(np.float64), blocks, a, conv)
    out: NDArray[np.bool_] = touched > 0
    return out


def spec_downsample_masked_tensor_prod(
    y: Array, invalid: NDArray[np.bool_], blocks: Sequence[int], a: int, pbc: Sequence[bool]
) -> tuple[Array, NDArray[np.bool_]]:
    """One downsampling step along block a of ``y`` with its mask m: the step and its mask m'.
    Implements M-MASK-TENSORPROD ("Downsampling along block a"), with M-DOWN-MASK and OP-27.

    ``y' = (1 - m') D_a((1 - m) y) / (1 - f)``, with f = D_a m and m' = T_a m
    (``spec_mask_down_tensor_prod``). The reweighting map 1/(1 - f), 0 on m', is a map of the
    product grid. ``y`` is ``(…, *spatial)``, real or complex (downsampled part by part), m a mask
    of the spatial shape; the pixels of m' hold 0.
    """
    invalid_out, fraction = spec_mask_down_tensor_prod(invalid, blocks, a, pbc)
    with np.errstate(divide="ignore"):  # 1 - f = 0 only on m', where the map is 0
        reweight = np.where(invalid_out, 0.0, 1.0 / (1.0 - fraction))
    down = functools.partial(cartesian.spec_downsample_cartesian, ndim=blocks[a], pbc=pbc[a])
    # (1 - m) y, written with where so that a NaN of the data on m is 0 too.
    kept = np.where(invalid, 0.0, y)
    out: Array = reweight * spec_along_block_tensor_prod(kept, blocks, a, down)
    return out, invalid_out


def spec_window_tensor_prod(
    invalid: NDArray[np.bool_], blocks: Sequence[int], borders: Sequence[int]
) -> Array:
    """The window w = C minus m of a mean, a 0/1 map of weights on the product grid at its level.
    Implements M-MASK-TENSORPROD ("Windows"), with M-BORDER-TENSORPROD and OP-13.

    C = C_0 x ⋯ x C_{B-1}, where C_a is block a without β_a pixels at both ends of each of its
    axes; a border with 2β_a ≥ the smallest size of block a is reduced to ⌊(min N⁽ᵃ⁾ - 1)/2⌋, as
    in ``spec_crop_tensor_prod``. m is the invalid set of the mean. The crop and the mask are kept
    apart: β_a depends on the history and the level only, never on m.
    """
    spatial = invalid.shape
    index: list[Any] = []
    for block, border in zip(_block_sizes(spatial, blocks), borders, strict=True):
        if border and 2 * border >= min(block):
            border = (min(block) - 1) // 2
        index += [slice(border, n - border) for n in block]
    inside = np.zeros(spatial, dtype=bool)
    inside[tuple(index)] = True
    out: Array = (inside & ~invalid).astype(np.float64)
    return out


def spec_masked_mean_tensor_prod(y: Array, window: Array) -> Array:
    """⟨y⟩_w over the spatial axes of every block, the last ``window.ndim`` axes of ``y``.
    Implements M-MASK-TENSORPROD ("Windows", "Empty windows"), with M-MEAN and OP-3.

    ``⟨y⟩_w = Σ_{n ∈ C, m[n] = 0} y[n] / #{n ∈ C : m[n] = 0}``, w = C minus m the window of
    ``spec_window_tensor_prod``; NaN for an empty window (``common.spec_valid_mean``).
    """
    return common.spec_valid_mean(y, window.ndim, window == 0)


def spec_crop_width_tensor_prod(
    spatial_shape: Sequence[int],
    blocks: Sequence[int],
    histories: Sequence[tuple[int, ...]],
    levels: Sequence[int],
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
) -> list[int]:
    """β_a, the width of the window of a map in each block. Implements M-CROP of
    ``docs/maths.md`` §1.12 (in a tensor product, one width per block), with M-BORDER-TENSORPROD
    for the low-pass scale (OP-81).

    ``spatial_shape`` is the shape of level 0; ``histories[a]`` holds the scales of the wavelet
    filterings along block a, as in ``spec_border_tensor_prod``, and ``levels[a]`` the level of
    the map along block a. The width of block a comes from the fraction along the axes of block
    a, computed from the history of that block alone (``cartesian.spec_crop_width_cartesian`` on
    the sizes of block a, with L_a and the periodicity of block a): the operations of the other
    blocks act on other axes. A block with no wavelet filtering in its history, the data or a
    block at its low-pass scale, keeps its border of M-BORDER-TENSORPROD, 0: the low-pass filter
    is not counted (OP-81). Since LF60 the statistics take there the widths of M-LOWPASS,
    "Windows", instead (``spec_windows_lowpass_tensor_prod``), and no longer use this function.
    """
    blocks = _check_blocks(blocks)
    sizes = _block_sizes(spatial_shape, blocks)
    if any(len(entry) != len(blocks) for entry in (histories, levels, L, pbc)):
        raise ValueError(
            "pass one history, one level, one L and one pbc per block "
            f"({len(blocks)} blocks: {blocks})."
        )
    widths = []
    for size, history, level, n_orient, periodic in zip(
        sizes, histories, levels, L, pbc, strict=True
    ):
        if not history:
            widths.append(cartesian.spec_border_cartesian((), level, periodic))
            continue
        widths.append(
            cartesian.spec_crop_width_cartesian(size, tuple(history), level, n_orient, periodic)
        )
    return widths


def spec_crop_window_tensor_prod(
    level_shape: Sequence[int],
    blocks: Sequence[int],
    widths: Sequence[Sequence[int]],
    invalid: Mask = None,
) -> NDArray[np.bool_]:
    """The window of a mean on the product grid at its level, True on the pixels it reads.
    Implements M-CROP of ``docs/maths.md`` §1.12 ("A mean"), with M-MASK-TENSORPROD and
    M-MEAN.

    ``widths`` holds, for each map of the mean (one, or two for a pair), its width in each block
    (``spec_crop_width_tensor_prod``). The window is C_0 x ⋯ x C_{B-1} minus the ``invalid``
    pixels, where C_a is block a without β_a pixels at both ends of each of its axes, β_a the
    largest width of the maps in block a. No width is reduced: the window may be empty.
    """
    blocks = _check_blocks(blocks)
    index: list[Any] = []
    if any(len(map_widths) != len(blocks) for map_widths in widths):
        raise ValueError(
            f"widths={widths!r}: pass, for each map of the mean, one width per block "
            f"({len(blocks)} blocks: {blocks})."
        )
    per_block = zip(*(tuple(map_widths) for map_widths in widths), strict=True)
    for block, block_widths in zip(_block_sizes(level_shape, blocks), per_block, strict=True):
        beta = max(block_widths)
        index += [slice(beta, max(n - beta, beta)) for n in block]
    window = np.zeros(tuple(level_shape), dtype=bool)
    window[tuple(index)] = True
    if invalid is not None:
        window = window & ~invalid
    return window


def _border1(j: Scale, J: Sequence[int], pbc: Sequence[bool]) -> list[int]:  # noqa: N803
    """β_a of the first layer at scale j: of j_a, 0 along a low-pass block (OP-81)."""
    histories = [(j_a,) if j_a < J_a else () for j_a, J_a in zip(j, J, strict=True)]
    return spec_border_tensor_prod(histories, j, pbc)


def _border2(j2: Scale, j3: Scale, pbc: Sequence[bool]) -> list[int]:
    """β_a of the second layer (j₂, j₃), at the level of j₃."""
    return spec_border_tensor_prod(list(zip(j2, j3, strict=True)), j3, pbc)


def _larger(first: Sequence[int], second: Sequence[int]) -> list[int]:
    """Per block, the larger of two borders (M-BORDER-TENSORPROD)."""
    return [max(b1, b2) for b1, b2 in zip(first, second, strict=True)]


def _windows(
    invalid: NDArray[np.bool_],
    layer1: dict[Scale, NDArray[np.bool_]],
    layer2: dict[tuple[Scale, Scale], NDArray[np.bool_]],
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    lowpass: Sequence[bool],
) -> dict[str, Any]:
    """The window of every mean, by the table of M-MASK-TENSORPROD ("Windows")."""
    sets = spec_index_sets_tensor_prod(J, lowpass)
    none = [0] * len(blocks)
    first = {
        j: spec_window_tensor_prod(layer1[j], blocks, _border1(j, J, pbc)) for j in sets["all"]
    }
    out: dict[str, Any] = {
        "mean": spec_window_tensor_prod(invalid, blocks, none),
        "S1": first,
        "S2": first,
        "S3": {
            (j2, j3): spec_window_tensor_prod(
                layer2[j2, j3] | layer1[j3],
                blocks,
                _larger(_border2(j2, j3, pbc), _border1(j3, J, pbc)),
            )
            for j2, j3 in sets["S3"]
        },
        "S4": {
            (j1, j2, j3): spec_window_tensor_prod(
                layer2[j1, j3] | layer2[j2, j3],
                blocks,
                _larger(_border2(j1, j3, pbc), _border2(j2, j3, pbc)),
            )
            for j1, j2, j3 in sets["S4"]
        },
    }
    if all(lowpass):
        # m₁(J) = m⁽ᴶ⁾ (M-MASK-TENSORPROD, "Layer 1"); no border (OP-81).
        out["centre"] = spec_window_tensor_prod(layer1[tuple(J)], blocks, none)
    return out


def spec_masks_tensor_prod(
    invalid: NDArray[np.bool_],
    blocks: Sequence[int],
    pbc: Sequence[bool],
    J: Sequence[int],  # noqa: N803
    *,
    flags: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Every mask and every window of M-MASK-TENSORPROD, for the mask m⁽⁰⁾ ``invalid`` (a boolean
    array of the spatial shape, True where a pixel is missing, as ``spec_read_mask_tensor_prod``
    returns it) and a configuration: ``blocks``, ``pbc`` and J per block, with the low-pass
    filters of 1.0.0's rule (``spec_lowpass_tensor_prod``, M-LP), or of ``flags``, one per block,
    when given. ``flags`` is for tests only: all False gives the masks of the wavelet scales
    alone, as those of 1D and 2D data in 1.0.0 (``tests/spec/test_mask_tensor_prod.py``, the
    tests of one block); no public name of ESTEL turns the low-pass filter off.
    Implements M-MASK-TENSORPROD, with M-MASK, M-DOWN-MASK, M-BORDER-TENSORPROD and M-LP.

    Each mask is a boolean map of the product grid at its level, True (1) where invalid, keyed by
    its indices, the multi-indices being tuples with one entry per block:

    - ``"field"[d]``, layer 0: m⁽ᵈ⁾ = T_{B-1}^(d_{B-1}) ⋯ T_0^(d_0) m⁽⁰⁾, for every level d of a
      scale of J_all (``d = (0, …, 0)`` is m⁽⁰⁾; ``d = J`` exists with the low-pass filter in
      every block);
    - ``"layer1"[j]``, for j ∈ J_all: μ_0 = m⁽⁰⁾, μ_{a+1} = Δ_a T_a^(j_a) μ_a, m₁(j) = μ_B, Δ_a
      the identity along a block at its low-pass scale;
    - ``"layer2"[j2, j3]``, for the pairs of S3: nu_0 = m₁(j₂),
      nu_{a+1} = Δ_a T_a^(j3_a - j2_a) nu_a, m₂(j₂, j₃) = nu_B.

    ``"windows"`` holds the window w = C minus m of every mean, a 0/1 map
    (``spec_window_tensor_prod``), by the table of the entry: ``"mean"`` (``mean``, ``var``, μ
    and sigma of M-STD: m⁽⁰⁾, no border); ``"S1"[j]`` and ``"S2"[j]``, the same maps (m₁(j), β_a
    of j_a, 0 along a low-pass block, OP-81); ``"centre"``, with the low-pass filter in every
    block only (⟨X⟩: m⁽ᴶ⁾, no border); ``"S3"[j2, j3]`` (m₂(j₂, j₃) union m₁(j₃)) and
    ``"S4"[j1, j2, j3]`` (m₂(j₁, j₃) union m₂(j₂, j₃)), with the larger border per block.
    ``"lowpass"`` holds the flags of M-LP.
    """
    blocks = _check_blocks(blocks)
    if flags is None:
        flags = spec_lowpass_tensor_prod(blocks, invalid.shape, J)
    flags = [bool(f) for f in flags]
    sets = spec_index_sets_tensor_prod(J, flags)

    def down(m: NDArray[np.bool_], a: int, times: int) -> NDArray[np.bool_]:
        for _ in range(times):
            m = spec_mask_down_tensor_prod(m, blocks, a, pbc)[0]
        return m

    field = {}
    for d in sets["all"]:
        m = invalid
        for a in range(len(blocks)):
            m = down(m, a, d[a])
        field[d] = m
    layer1 = {}
    for j in sets["all"]:
        mu = invalid
        for a in range(len(blocks)):
            mu = down(mu, a, j[a])
            if j[a] < J[a]:
                mu = spec_mask_conv_tensor_prod(mu, blocks, a, pbc)
        layer1[j] = mu
    layer2 = {}
    for j2, j3 in sets["S3"]:
        nu = layer1[j2]
        for a in range(len(blocks)):
            nu = spec_mask_conv_tensor_prod(down(nu, a, j3[a] - j2[a]), blocks, a, pbc)
        layer2[j2, j3] = nu
    return {
        "lowpass": flags,
        "field": field,
        "layer1": layer1,
        "layer2": layer2,
        "windows": _windows(invalid, layer1, layer2, blocks, J, pbc, flags),
    }


def _block_wavelets(
    y: Array,
    blocks: Sequence[int],
    a: int,
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    full_turn: Sequence[bool] | None = None,
) -> Array:
    """ψ⁽ᵃ⁾_l ⋆_a y for l = 0 … L_a - 1, a new orientation axis in front of the spatial axes, as
    in ``spec_wavelet_transform_tensor_prod``. A 2D block with ``full_turn[a]`` has its 2 L_a
    orientations over [0, 2π): the kernel of l + L_a, that of l turned by π, is its conjugate
    (M-ORIENT-TENSORPROD)."""
    psi = cartesian._wavelets_cartesian(blocks[a], L[a], cartesian.KERNEL_SIZE_CARTESIAN)
    if full_turn is not None and full_turn[a]:
        if blocks[a] != 2:
            raise ValueError(
                f"block {a} is a 1D block marked full_turn; it has both signs with L = 2 "
                "(M-ORIENT-TENSORPROD). Pass full_turn False for it."
            )
        psi = np.concatenate([psi, np.conj(psi)])
    filtered = [
        spec_along_block_tensor_prod(
            y,
            blocks,
            a,
            functools.partial(cartesian.spec_correlate_cartesian, kernel=kernel, pbc=pbc[a]),
        )
        for kernel in psi
    ]
    return np.stack(filtered, axis=y.ndim - sum(blocks))


def spec_first_layer_masked_tensor_prod(
    x: Array,
    invalid: NDArray[np.bool_],
    blocks: Sequence[int],
    j: Scale,
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
) -> tuple[Array, NDArray[np.bool_]]:
    """W_{j,l} x for every orientation l of scale ``j``, with the mask m⁽⁰⁾ ``invalid``, and its
    mask m₁(j). Implements M-MASK-TENSORPROD ("Order", "Layer 1", "Low-pass filter"), with
    M-W1-TENSORPROD and M-LP.

    In the order of the entry: block 0 first; along each block a, its j_a downsamplings
    (``spec_downsample_masked_tensor_prod``), then its convolution ψ⁽ᵃ⁾_l ⋆_a, l = 0 … L_a - 1,
    with its mask Δ_a, before the next block: μ_{a+1} = Δ_a T_a^(j_a) μ_a. Along a block at its
    low-pass scale, j_a = J_a, the J_a steps and no convolution (the orientation axis has size 1,
    M-LP). At the scale with the low-pass filter in every block, X - ⟨X⟩_w, w = Ω_J minus m⁽ᴶ⁾, no
    border. ``x`` is ``(Nb, Nc, *spatial)``; returns ``(Nb, Nc, *L', *spatial at level j)``, the
    intermediate results complex and no modulus taken, and m₁(j).
    """
    y, mask = x, invalid
    for a in range(len(blocks)):
        for _ in range(j[a]):
            y, mask = spec_downsample_masked_tensor_prod(y, mask, blocks, a, pbc)
        if j[a] < J[a]:
            y = _block_wavelets(y, blocks, a, L, pbc)
            mask = spec_mask_conv_tensor_prod(mask, blocks, a, pbc)
        else:
            y = np.expand_dims(y, y.ndim - sum(blocks))
    if all(j_a == J_a for j_a, J_a in zip(j, J, strict=True)):
        window = spec_window_tensor_prod(mask, blocks, [0] * len(blocks))
        centre = spec_masked_mean_tensor_prod(y, window)
        y = y - centre.reshape(*centre.shape, *(1,) * sum(blocks))
    return y, mask


def spec_second_layer_masked_tensor_prod(
    u: Array,
    invalid: NDArray[np.bool_],
    blocks: Sequence[int],
    j2: Scale,
    j3: Scale,
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
) -> tuple[Array, NDArray[np.bool_]]:
    """W_{j₃,l₃} D_{j₂→j₃} U_{j₂,l₂} x with a mask, from ``u`` = U_{j₂} x at level j₂ and its mask
    m₁(j₂) ``invalid``, and the mask m₂(j₂, j₃). Implements M-MASK-TENSORPROD ("Order",
    "Layer 2"), with M-S-TENSORPROD.

    In the order of the entry: block 0 first; along each block a, its j₃,ₐ - j₂,ₐ downsamplings,
    then its convolution, before the next block: nu_{a+1} = Δ_a T_a^(j3_a - j2_a) nu_a. ``u`` is
    ``(…, *L(l₂), *spatial)``; returns ``(…, *L(l₂), *L(l₃), *spatial at level j₃)`` and
    m₂(j₂, j₃).
    """
    y, mask = u, invalid
    for a in range(len(blocks)):
        for _ in range(j3[a] - j2[a]):
            y, mask = spec_downsample_masked_tensor_prod(y, mask, blocks, a, pbc)
        y = _block_wavelets(y, blocks, a, L, pbc)
        mask = spec_mask_conv_tensor_prod(mask, blocks, a, pbc)
    return y, mask


# ---------------------------------------------------------------------- statistics


def _crop_widths(
    spatial_shape: Sequence[int],
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    lowpass: Sequence[bool],
) -> tuple[dict[Scale, list[int]], dict[tuple[Scale, Scale], list[int]]]:
    """The widths of M-CROP per block (``spec_crop_width_tensor_prod``) of every map of the
    statistics: W_j x for j ∈ J_all, from the history (j_a,) of each block, empty along a block
    at its low-pass scale (OP-81); and the arm (j₂, j₃) of every pair of S3, from (j₂,ₐ, j₃,ₐ),
    at the level of j₃."""
    sets = spec_index_sets_tensor_prod(J, lowpass)
    first = {
        j: spec_crop_width_tensor_prod(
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
        (j2, j3): spec_crop_width_tensor_prod(
            spatial_shape, blocks, list(zip(j2, j3, strict=True)), j3, L, pbc
        )
        for j2, j3 in sets["S3"]
    }
    return first, second


def _at(*index: Any) -> tuple[Any, ...]:
    """An index of the batch axis whole and of the given entries: ``[:, *index]``."""
    return (slice(None), *index)


def _pixels(y: Array, n_spatial: int) -> Array:
    """``y`` with its spatial axes flattened into one, for the sums over pixels."""
    return y.reshape(*y.shape[: y.ndim - n_spatial], -1)


def spec_scattering_tensor_prod(
    x: Array,
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    lowpass: Sequence[bool],
    cross_matrix: Any = None,
) -> Statistics:
    """The scattering statistics S1 to S4 of ``x``, ``(Nb, Nc, *spatial)``, in STL's full
    grids. Implements M-S-TENSORPROD, with M-IDX-TENSORPROD, M-LP, M-CROP and M-CHAN, and
    M-BORDER-TENSORPROD along a block at its low-pass scale (OP-81).

    S1 and S2 (M-S1, M-S2) at every scale of J_all, on W_{j,l} of ``spec_first_layer_tensor_prod``:
    the centred field at the scale with the low-pass filter in every block, orientation 0 only along
    a block at its low-pass scale. S3 and S4 (M-S3, M-S4) on the wavelet scales only (OP-43):
    U_{j₂,l₂} at level j₂ is downsampled block by block to the level of j₃ (D_{j₂→j₃}), then the
    block convolutions of scale j₃ are applied (``spec_wavelet_transform_tensor_prod``). Every mean
    is taken at the level of its arguments, over the window of M-CROP: in each block, the larger
    of the widths of its two maps (``spec_crop_width_tensor_prod``,
    ``spec_crop_window_tensor_prod``); a window with no pixel gives NaN (OP-3). S1 and S2 are
    filled for the pairs c1 ≤ c2 of ``cross_matrix`` only; S3 and S4 for both orders of each
    pair. Everything is stored complex, and NaN where it is not computed.
    """
    blocks = _check_blocks(blocks)
    n_blocks, n_spatial = len(blocks), sum(blocks)
    nb, nc = x.shape[:2]
    pairs = common._channel_pairs(cross_matrix, nc)
    sets = spec_index_sets_tensor_prod(J, lowpass)
    extended = [j_a + int(lp) for j_a, lp in zip(J, lowpass, strict=True)]
    n_orient = math.prod(L)

    # Layer 1: W_j x at level j for every j of J_all, (Nb, Nc, *L', *spatial), and the widths
    # of M-CROP of every map.
    w = {j: spec_first_layer_tensor_prod(x, blocks, j, J, L, pbc) for j in sets["all"]}
    width1, width2 = _crop_widths(x.shape[2:], blocks, J, L, pbc, lowpass)

    def window(j: Scale, widths: list[list[int]]) -> NDArray[np.bool_]:
        """The window of a mean at the level of j, of the maps of ``widths``."""
        return spec_crop_window_tensor_prod(w[j].shape[w[j].ndim - n_spatial :], blocks, widths)

    # Layer 2: W_{j3} D_{j2→j3} U_{j2} x at level j3, (Nb, Nc, *L(l2), *L(l3), *spatial).
    every_block = [True] * n_blocks
    v: dict[tuple[Scale, Scale], Array] = {}
    for j2, j3 in sets["S3"]:
        steps = [b - a for a, b in zip(j2, j3, strict=True)]
        modulus = spec_level_tensor_prod(np.abs(w[j2]), blocks, steps, pbc)
        v[j2, j3] = spec_wavelet_transform_tensor_prod(modulus, blocks, L, pbc, every_block)

    s1 = np.full((nb, nc, nc, *extended, *L), np.nan, dtype=np.complex128)
    s2 = np.full((nb, nc, nc, *extended, *L), np.nan, dtype=np.complex128)
    s3 = np.full((nb, nc, nc, *J, *J, *L, *L), np.nan, dtype=np.complex128)
    s4 = np.full((nb, nc, nc, *J, *J, *J, *L, *L, *L), np.nan, dtype=np.complex128)

    for c1 in range(nc):
        for c2 in range(c1, nc):
            if not pairs[c1, c2]:
                continue
            orders = [(c1, c2)] if c1 == c2 else [(c1, c2), (c2, c1)]

            for j in sets["all"]:
                orientations = w[j].shape[2 : 2 + n_blocks]
                window1 = window(j, [width1[j]])
                for ell in itertools.product(*(range(n) for n in orientations)):
                    z1, z2 = w[j][_at(c1, *ell)], w[j][_at(c2, *ell)]
                    if c1 == c2:
                        first = np.abs(z1)
                        second = np.abs(z1) ** 2
                    else:
                        first = common.spec_cross_s1_summand(z1, z2, window1)  # M-S1-EPS
                        second = z1 * np.conj(z2)
                    s1[_at(c1, c2, *j, *ell)] = common.spec_window_mean(first, window1)
                    s2[_at(c1, c2, *j, *ell)] = common.spec_window_mean(second, window1)

            # S3 and S4: the sums over the pixels of the window, every orientation at once; a
            # window with no pixel leaves the mean NaN (OP-3). Orientations are flattened in
            # row-major order (block 0 slowest), then unflattened.
            for a, b in orders:
                for j2, j3 in sets["S3"]:
                    window3 = window(j3, [width2[j2, j3], width1[j3]])
                    if not window3.any():
                        continue
                    second_layer = v[j2, j3][:, a][..., window3]
                    first_layer = w[j3][:, b][..., window3]
                    second_layer = second_layer.reshape(nb, n_orient, n_orient, -1)
                    first_layer = first_layer.reshape(nb, n_orient, -1)
                    total = np.einsum("bikp,bkp->bik", second_layer, np.conj(first_layer))
                    s3[_at(a, b, *j2, *j3)] = (total / second_layer.shape[-1]).reshape(nb, *L, *L)
                for j1, j2, j3 in sets["S4"]:
                    window4 = window(j3, [width2[j1, j3], width2[j2, j3]])
                    if not window4.any():
                        continue
                    left = v[j1, j3][:, a][..., window4]
                    right = v[j2, j3][:, b][..., window4]
                    left = left.reshape(nb, n_orient, n_orient, -1)
                    right = right.reshape(nb, n_orient, n_orient, -1)
                    total = np.einsum("bikp,bjkp->bijk", left, np.conj(right))
                    s4[_at(a, b, *j1, *j2, *j3)] = (total / left.shape[-1]).reshape(nb, *L, *L, *L)
    return {"S1": s1, "S2": s2, "S3": s3, "S4": s4}


def spec_scattering_masked_tensor_prod(
    x: Array,
    invalid: NDArray[np.bool_],
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    lowpass: Sequence[bool],
    cross_matrix: Any = None,
) -> Statistics:
    """The scattering statistics S1 to S4 of ``x``, ``(Nb, Nc, *spatial)``, with the mask m⁽⁰⁾
    ``invalid``, in STL's full grids. Implements M-MASK-TENSORPROD, with M-S-TENSORPROD,
    M-IDX-TENSORPROD, M-LP, M-CROP, M-MEAN and M-CHAN, and M-BORDER-TENSORPROD along a block at
    its low-pass scale (OP-81).

    As ``spec_scattering_tensor_prod``, in the order of M-MASK-TENSORPROD: the first layer by
    ``spec_first_layer_masked_tensor_prod`` and the second by
    ``spec_second_layer_masked_tensor_prod``, data and masks together. Every mean is taken over its
    window, by the table of M-MASK-TENSORPROD ("Windows") with the widths of M-CROP
    (``spec_crop_width_tensor_prod``, ``spec_crop_window_tensor_prod``): S1 and S2 at j over
    m₁(j) with the width of W_j x; S3 over m₂(j₂, j₃) union m₁(j₃) and S4 over m₂(j₁, j₃) union
    m₂(j₂, j₃), with the larger width per block. A mean whose window is empty is NaN (M-MEAN,
    OP-3). The pixels of ``x`` on m⁽⁰⁾ are never read by a valid output (the entry,
    "Moments and standardisation").
    """
    blocks = _check_blocks(blocks)
    n_blocks = len(blocks)
    nb, nc = x.shape[:2]
    pairs = common._channel_pairs(cross_matrix, nc)
    sets = spec_index_sets_tensor_prod(J, lowpass)
    extended = [j_a + int(lp) for j_a, lp in zip(J, lowpass, strict=True)]
    ones = (1,) * n_blocks

    # Layer 1: W_j x at level j for every j of J_all, (Nb, Nc, *L', *spatial), and m₁(j).
    w, layer1 = {}, {}
    for j in sets["all"]:
        w[j], layer1[j] = spec_first_layer_masked_tensor_prod(x, invalid, blocks, j, J, L, pbc)

    # Layer 2: W_{j3} D_{j2→j3} U_{j2} x at level j3, (Nb, Nc, *L(l2), *L(l3), *spatial), m₂.
    v, layer2 = {}, {}
    for j2, j3 in sets["S3"]:
        v[j2, j3], layer2[j2, j3] = spec_second_layer_masked_tensor_prod(
            np.abs(w[j2]), layer1[j2], blocks, j2, j3, L, pbc
        )
    # The window of every mean (M-MASK-TENSORPROD, "Windows"; M-CROP, "A mean").
    width1, width2 = _crop_widths(invalid.shape, blocks, J, L, pbc, lowpass)
    windows: dict[str, dict[Any, NDArray[np.bool_]]] = {
        "S1": {
            j: spec_crop_window_tensor_prod(layer1[j].shape, blocks, [width1[j]], layer1[j])
            for j in sets["all"]
        },
        "S3": {
            (j2, j3): spec_crop_window_tensor_prod(
                layer1[j3].shape,
                blocks,
                [width2[j2, j3], width1[j3]],
                layer2[j2, j3] | layer1[j3],
            )
            for j2, j3 in sets["S3"]
        },
        "S4": {
            (j1, j2, j3): spec_crop_window_tensor_prod(
                layer1[j3].shape,
                blocks,
                [width2[j1, j3], width2[j2, j3]],
                layer2[j1, j3] | layer2[j2, j3],
            )
            for j1, j2, j3 in sets["S4"]
        },
    }

    s1 = np.full((nb, nc, nc, *extended, *L), np.nan, dtype=np.complex128)
    s2 = np.full((nb, nc, nc, *extended, *L), np.nan, dtype=np.complex128)
    s3 = np.full((nb, nc, nc, *J, *J, *L, *L), np.nan, dtype=np.complex128)
    s4 = np.full((nb, nc, nc, *J, *J, *J, *L, *L, *L), np.nan, dtype=np.complex128)

    for c1 in range(nc):
        for c2 in range(c1, nc):
            if not pairs[c1, c2]:
                continue
            orders = [(c1, c2)] if c1 == c2 else [(c1, c2), (c2, c1)]

            # S1 and S2: every orientation of a scale at once, (Nb, *L', *spatial).
            for j in sets["all"]:
                z1, z2 = w[j][:, c1], w[j][:, c2]
                window = windows["S1"][j]
                if c1 == c2:
                    first = np.abs(z1)
                    second = np.abs(z1) ** 2
                else:
                    first = common.spec_cross_s1_summand(z1, z2, window)  # M-S1-EPS
                    second = z1 * np.conj(z2)
                orientations = tuple(slice(0, n) for n in w[j].shape[2 : 2 + n_blocks])
                s1[_at(c1, c2, *j, *orientations)] = common.spec_window_mean(first, window)
                s2[_at(c1, c2, *j, *orientations)] = common.spec_window_mean(second, window)

            # S3, [b, *l2, *l3], and S4, [b, *l1, *l2, *l3]: every orientation at once.
            for a, b in orders:
                for j2, j3 in sets["S3"]:
                    right = w[j3][:, b]  # (Nb, *L(l3), *spatial)
                    right = right.reshape(nb, *ones, *right.shape[1:])
                    s3[_at(a, b, *j2, *j3)] = common.spec_window_mean(
                        v[j2, j3][:, a] * np.conj(right), windows["S3"][j2, j3]
                    )
                for j1, j2, j3 in sets["S4"]:
                    left = v[j1, j3][:, a]  # (Nb, *L(l1), *L(l3), *spatial)
                    right = v[j2, j3][:, b]  # (Nb, *L(l2), *L(l3), *spatial)
                    left = left.reshape(nb, *L, *ones, *left.shape[1 + n_blocks :])
                    right = right.reshape(nb, *ones, *right.shape[1:])
                    s4[_at(a, b, *j1, *j2, *j3)] = common.spec_window_mean(
                        left * np.conj(right), windows["S4"][j1, j2, j3]
                    )
    return {"S1": s1, "S2": s2, "S3": s3, "S4": s4}


# ---------------------------------------------------------------------- centred covariances (LF33)


def _first_layer_masked(
    x: Array,
    invalid: NDArray[np.bool_],
    blocks: Sequence[int],
    j: Scale,
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
) -> tuple[Array, NDArray[np.bool_]]:
    """W_{j,l} x and m₁(j) in the order of M-MASK-TENSORPROD, as
    ``spec_first_layer_masked_tensor_prod``, but without centring the scale with the low-pass
    filter in every block: M-COV decides that centring (``spec_statistics_centred_tensor_prod``),
    so that the maps of ``spec_maps_tensor_prod`` are never centred, with or without a mask. With
    a mask the plan proves nothing, and M-COV centres that map over the same window as 1.0.0
    (m⁽ᴶ⁾, no border): the values are those of 1.0.0, but the centring is M-COV's, in one
    place."""
    y, mask = x, invalid
    for a in range(len(blocks)):
        for _ in range(j[a]):
            y, mask = spec_downsample_masked_tensor_prod(y, mask, blocks, a, pbc)
        if j[a] < J[a]:
            y = _block_wavelets(y, blocks, a, L, pbc)
            mask = spec_mask_conv_tensor_prod(mask, blocks, a, pbc)
        else:
            y = np.expand_dims(y, y.ndim - sum(blocks))
    return y, mask


def spec_maps_tensor_prod(
    x: Array,
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    lowpass: Sequence[bool],
    invalid: NDArray[np.bool_] | None = None,
) -> dict[str, Any]:
    """The maps whose moments the statistics take, and their masks, on a tensor product:
    ``"first"[j]``, W_j x at level j for every j of J_all, ``(Nb, Nc, *L', *spatial)``, with
    ``"mask1"[j]``; ``"second"[j2, j3]`` for the pairs of S3, ``(Nb, Nc, *L(l2), *L(l3),
    *spatial)``, with ``"mask2"[j2, j3]``. Implements the maps A₁ … A_P of M-COV, with
    M-W1-TENSORPROD, M-LP, M-S-TENSORPROD and M-MASK-TENSORPROD.

    Without a mask, the field brought to the level of j in every block, then the block wavelets in
    block order; with one, the order of M-MASK-TENSORPROD, data and masks together. No map is
    centred here, the scale with the low-pass filter in every block included: M-COV decides it.
    Without a mask every mask is ``None``.
    """
    blocks = _check_blocks(blocks)
    sets = spec_index_sets_tensor_prod(J, lowpass)
    first: dict[Scale, Array] = {}
    mask1: dict[Scale, Any] = {}
    for j in sets["all"]:
        if invalid is None:
            wavelet = [j_a < J_a for j_a, J_a in zip(j, J, strict=True)]
            level = spec_level_tensor_prod(x, blocks, j, pbc)
            first[j] = spec_wavelet_transform_tensor_prod(level, blocks, L, pbc, wavelet)
            mask1[j] = None
        else:
            first[j], mask1[j] = _first_layer_masked(x, invalid, blocks, j, J, L, pbc)
    second: dict[tuple[Scale, Scale], Array] = {}
    mask2: dict[tuple[Scale, Scale], Any] = {}
    every_block = [True] * len(blocks)
    for j2, j3 in sets["S3"]:
        if invalid is None:
            steps = [b - a for a, b in zip(j2, j3, strict=True)]
            modulus = spec_level_tensor_prod(np.abs(first[j2]), blocks, steps, pbc)
            second[j2, j3] = spec_wavelet_transform_tensor_prod(
                modulus, blocks, L, pbc, every_block
            )
            mask2[j2, j3] = None
        else:
            second[j2, j3], mask2[j2, j3] = spec_second_layer_masked_tensor_prod(
                np.abs(first[j2]), mask1[j2], blocks, j2, j3, L, pbc
            )
    return {"first": first, "mask1": mask1, "second": second, "mask2": mask2}


def _lowpass_map(j: Scale, J: Sequence[int]) -> bool:  # noqa: N803
    """Whether the last filter of the first-layer map of scale j is a low-pass filter, in the
    sense of M-COV: the low-pass filter in every block (Φ x, the scale centred in 1.0.0)."""
    return all(j_a == J_a for j_a, J_a in zip(j, J, strict=True))


def spec_proved_zero_tensor_prod(
    wavelet: Sequence[bool], pbc: Sequence[bool], masked: bool
) -> bool:
    """Whether the plan proves the mean of a map zero on a tensor product, from the last filter
    of each block (``wavelet[a]``: a wavelet, or the low-pass filter), the periodicity of the
    blocks and the mask. Implements M-COV ("What the plan centres").

    A map with a wavelet in some block: proved when one block whose last filter is a wavelet is
    periodic and there is no mask, whatever the windows of the other blocks (OP-42). The map with
    the low-pass filter in every block, Φ x: proved when every block is periodic and there is no
    mask.
    """
    if masked:
        return False
    if any(wavelet):
        return any(w and p for w, p in zip(wavelet, pbc, strict=True))
    return all(pbc)


def spec_windows_centred_tensor_prod(
    spatial_shape: Sequence[int],
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    lowpass: Sequence[bool],
    maps: dict[str, Any],
) -> dict[str, Any]:
    """The window of every map and of every mean of the centred statistics on a tensor product,
    True on the pixels it reads, and whether the covariances of each scale are corrected.
    Implements M-COV ("What the plan centres", "The window") and M-WIN (one window per pair),
    with the widths of M-CROP per block (``spec_crop_width_tensor_prod``)
    and the masks of ``maps`` (``spec_maps_tensor_prod``; M-MASK-TENSORPROD).

    - ``"centred"[j]``: whether the covariances of scale j are corrected, that is whether the
      plan does not prove the mean of its maps zero (``spec_proved_zero_tensor_prod``). The maps
      of one scale share their last filters: at a wavelet scale W_j x and every ψ ⋆ D U_{j2} x
      end with a wavelet in every block, and a scale with a low-pass filter holds W_j x alone.
    - ``"first"[j]``: the window of the map W_j x, its widths per block and its mask;
      ``"second"[j2, j3]``: that of ψ ⋆ D_{j2→j3} U_{j2} x.
    - ``"S1"[j]`` and ``"S2"[j]``: the window of W_j x. S1 takes no correction and keeps its own
      window, also the one over which the map with the low-pass filter in every block is
      centred; S2 runs over the window of its map, that of S1.
    - ``"S3"[j2, j3]`` and ``"S4"[j1, j2, j3]``: the window of the pair, the intersection of the
      windows of its two maps, that is in each block the larger of their two widths, without the
      invalid pixels of either map. Its second moment and its two means run over it.
    """
    blocks = _check_blocks(blocks)
    sets = spec_index_sets_tensor_prod(J, lowpass)
    sizes = _block_sizes(spatial_shape, blocks)
    mask1, mask2 = maps["mask1"], maps["mask2"]
    masked = any(m is not None for m in mask1.values())

    def level_shape(j: Scale) -> tuple[int, ...]:
        return tuple(n >> j[a] for a, block in enumerate(sizes) for n in block)

    def widths1(j: Scale) -> list[int]:
        histories = [(j_a,) if j_a < J_a else () for j_a, J_a in zip(j, J, strict=True)]
        return spec_crop_width_tensor_prod(spatial_shape, blocks, histories, j, L, pbc)

    def widths2(j2: Scale, j3: Scale) -> list[int]:
        histories = list(zip(j2, j3, strict=True))
        return spec_crop_width_tensor_prod(spatial_shape, blocks, histories, j3, L, pbc)

    def window(j: Scale, widths: list[int], invalid: Mask) -> NDArray[np.bool_]:
        return spec_crop_window_tensor_prod(level_shape(j), blocks, [widths], invalid)

    centred, first = {}, {}
    for j in sets["all"]:
        wavelet = [j_a < J_a for j_a, J_a in zip(j, J, strict=True)]
        centred[j] = not spec_proved_zero_tensor_prod(wavelet, pbc, masked)
        first[j] = window(j, widths1(j), mask1[j])
    second = {(j2, j3): window(j3, widths2(j2, j3), mask2[j2, j3]) for j2, j3 in sets["S3"]}
    return {
        "centred": centred,
        "first": first,
        "second": second,
        "S1": dict(first),
        "S2": dict(first),
        "S3": {(j2, j3): second[j2, j3] & first[j3] for j2, j3 in sets["S3"]},
        "S4": {(j1, j2, j3): second[j1, j3] & second[j2, j3] for j1, j2, j3 in sets["S4"]},
    }


def spec_statistics_centred_tensor_prod(
    x: Array,
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    lowpass: Sequence[bool],
    invalid: NDArray[np.bool_] | None = None,
    cross_matrix: Any = None,
    standardize: bool = True,
) -> Statistics:
    """``mean``, ``var`` and S1 to S4 of a tensor-product field ``x``, ``(Nb, Nc, *spatial)``,
    with the mask m⁽⁰⁾ ``invalid``, in STL's full grids, centred as M-COV says. Implements
    M-COV, with M-WIN, M-CROP, M-LP, M-S-TENSORPROD and M-CHAN.

    1. The data mean removed first over the spatial axes of every block together, whatever
       ``standardize`` says (``common.spec_centre_data``).
    2. The maps of that field (``spec_maps_tensor_prod``) and their windows
       (``spec_windows_centred_tensor_prod``).
    3. The map with the low-pass filter in every block, X, is centred first over its own window,
       X - ⟨X⟩, unless the plan proves its mean zero; a map with a wavelet in some block is never
       centred.
    4. S1, auto and cross, the means of M-S1 over the window of its own map, never corrected. S2,
       S3 and S4 the covariances over the window of their pair (S2 over that of its map),
       ``G - m_{i|k} conj(m_{k|i})`` with the two means over that same window where the scale is
       corrected, and ``G`` alone where its means are proved zero
       (``common.spec_covariance_window``). An empty window gives NaN (OP-3); a window of one
       pixel gives NaN too, for S1 (``common.spec_first_moment_window``) as for S2, S3 and S4
       (M-COV, "The window").

    S1 and S2 are filled for the pairs c1 ≤ c2 of ``cross_matrix``, S3 and S4 for both orders of
    each pair; no normalisation.
    """
    blocks = _check_blocks(blocks)
    n_blocks, n_spatial = len(blocks), sum(blocks)
    nb, nc = x.shape[:2]
    pairs = common._channel_pairs(cross_matrix, nc)
    sets = spec_index_sets_tensor_prod(J, lowpass)
    extended = [j_a + int(lp) for j_a, lp in zip(J, lowpass, strict=True)]
    ones = (1,) * n_blocks

    field, out = common.spec_centre_data(x, n_spatial, invalid, standardize)
    maps = spec_maps_tensor_prod(field, blocks, J, L, pbc, lowpass, invalid)
    windows = spec_windows_centred_tensor_prod(x.shape[2:], blocks, J, L, pbc, lowpass, maps)
    w, v, centred = dict(maps["first"]), maps["second"], windows["centred"]
    for j in sets["all"]:
        if _lowpass_map(j, J) and centred[j]:
            mean = common.spec_window_mean(w[j], windows["S1"][j])
            w[j] = w[j] - mean.reshape(*mean.shape, *(1,) * n_spatial)

    s1 = np.full((nb, nc, nc, *extended, *L), np.nan, dtype=np.complex128)
    s2 = np.full((nb, nc, nc, *extended, *L), np.nan, dtype=np.complex128)
    s3 = np.full((nb, nc, nc, *J, *J, *L, *L), np.nan, dtype=np.complex128)
    s4 = np.full((nb, nc, nc, *J, *J, *J, *L, *L, *L), np.nan, dtype=np.complex128)
    for c1 in range(nc):
        for c2 in range(c1, nc):
            if not pairs[c1, c2]:
                continue
            orders = [(c1, c2)] if c1 == c2 else [(c1, c2), (c2, c1)]
            # S1 and S2: every orientation of a scale at once, (Nb, *L', *spatial).
            for j in sets["all"]:
                z1, z2 = w[j][:, c1], w[j][:, c2]
                if c1 == c2:
                    first = np.abs(z1)
                else:
                    first = common.spec_cross_s1_summand(z1, z2, windows["S1"][j])  # M-S1-EPS
                orientations = tuple(slice(0, n) for n in w[j].shape[2 : 2 + n_blocks])
                index = _at(c1, c2, *j, *orientations)
                s1[index] = common.spec_first_moment_window(first, windows["S1"][j])
                s2[index] = common.spec_covariance_window(z1, z2, windows["S2"][j], centred[j])
            # S3, [b, *l2, *l3], and S4, [b, *l1, *l2, *l3]: every orientation at once.
            for a, b in orders:
                for j2, j3 in sets["S3"]:
                    right = w[j3][:, b]  # (Nb, *L(l3), *spatial)
                    right = right.reshape(nb, *ones, *right.shape[1:])
                    s3[_at(a, b, *j2, *j3)] = common.spec_covariance_window(
                        v[j2, j3][:, a], right, windows["S3"][j2, j3], centred[j3]
                    )
                for j1, j2, j3 in sets["S4"]:
                    left = v[j1, j3][:, a]  # (Nb, *L(l1), *L(l3), *spatial)
                    right = v[j2, j3][:, b]  # (Nb, *L(l2), *L(l3), *spatial)
                    left = left.reshape(nb, *L, *ones, *left.shape[1 + n_blocks :])
                    right = right.reshape(nb, *ones, *right.shape[1:])
                    s4[_at(a, b, *j1, *j2, *j3)] = common.spec_covariance_window(
                        left, right, windows["S4"][j1, j2, j3], centred[j3]
                    )
    return {**out, "S1": s1, "S2": s2, "S3": s3, "S4": s4}


# ---------------------------------------------------------------------- normalisation


def spec_normalize_tensor_prod(
    stats: Statistics,
    reference: Statistics,
    J: Sequence[int],  # noqa: N803
) -> Statistics:
    """The statistics divided by the reference, as M-NORM with multi-indices. Implements
    M-NORM-TENSORPROD.

    The reference is that of M-NORM (``common.spec_reference``): ``sigma``, ``(Nr, Nc, *J',
    *L)``, the square root of the channel diagonal of S2, low-pass scales included. ``mean`` is
    not normalised; ``var`` is divided by ``var_ref``; S1 and S2 at every scale of J_all, by
    √(sigma_{c1} sigma_{c2}) and sigma_{c1} sigma_{c2} at the same scale and orientation; S3 by
    sigma_{c1}(j₂, l₂) sigma_{c2}(j₃, l₃) and S4 by sigma_{c1}(j₁, l₁) sigma_{c2}(j₂, l₂), with
    the wavelet scales of the reference only. A reference of one batch element applies to every
    batch element.
    """
    sigma = reference["sigma"]
    n_blocks = len(J)
    nr, nc = sigma.shape[:2]
    orientations = sigma.shape[2 + n_blocks :]
    ones = (1,) * n_blocks
    wavelet = list(itertools.product(*(range(n) for n in J)))
    s1, s2, s3, s4 = (np.array(stats[k]) for k in common.SCATTERING)
    with np.errstate(invalid="ignore"):  # NaN where no coefficient or no sigma exists
        for c1 in range(nc):
            for c2 in range(nc):
                divisor = sigma[:, c1] * sigma[:, c2]  # (Nr, *J', *L)
                s1[:, c1, c2] = s1[:, c1, c2] / np.sqrt(divisor)
                s2[:, c1, c2] = s2[:, c1, c2] / divisor
                for j2, j3 in itertools.product(wavelet, wavelet):
                    # [b, *l2, *l3]
                    outer = sigma[_at(c1, *j2)].reshape(nr, *orientations, *ones) * sigma[
                        _at(c2, *j3)
                    ].reshape(nr, *ones, *orientations)
                    index = _at(c1, c2, *j2, *j3)
                    s3[index] = s3[index] / outer
                for j1, j2 in itertools.product(wavelet, wavelet):
                    # Every j3 and l3 at once: [b, *j3, *l1, *l2, *l3].
                    outer = sigma[_at(c1, *j1)].reshape(nr, *ones, *orientations, *ones, *ones)
                    outer = outer * sigma[_at(c2, *j2)].reshape(
                        nr, *ones, *ones, *orientations, *ones
                    )
                    index = _at(c1, c2, *j1, *j2)
                    s4[index] = s4[index] / outer
    return {
        **stats,
        "var": stats["var"] / reference["var"],
        "S1": s1,
        "S2": s2,
        "S3": s3,
        "S4": s4,
    }


# ---------------------------------------------------------------------- the low-pass filter (LF6)


def _level_lowpass(j_a: int, J_a: int) -> int:  # noqa: N803
    """The level of block a at scale j_a: j_a for a wavelet, J_a - 1 for the low-pass filter
    (M-LOWPASS, "Tensor products")."""
    return min(j_a, J_a - 1)


def spec_index_sets_lowpass_tensor_prod(
    J: Sequence[int],  # noqa: N803
    lowpass: Sequence[bool],
) -> dict[str, list[Any]]:
    """The index sets with the low-pass filter in S3 and S4, in lexicographic order. Implements
    M-LOWPASS ("Which combinations": M-IDX-TENSORPROD with j₃ ∈ J_all in
    place of J_w).

    ``"all"``: J_all, 0 ≤ j_a ≤ J'_a - 1, J'_a = J_a + 1 when block a has its low-pass filter;
    ``"S3"``: the pairs (j₂, j₃) of J_all with j₂ ≤ j₃; ``"S4"``: the triples (j₁, j₂, j₃) of
    J_all with j₁ ≤ j₂ ≤ j₃.
    """
    extended = [j_a + int(lp) for j_a, lp in zip(J, lowpass, strict=True)]
    every = list(itertools.product(*(range(n) for n in extended)))
    pairs = [(j2, j3) for j3 in every for j2 in every if spec_precedes_tensor_prod(j2, j3)]
    triples = [
        (j1, j2, j3) for j2, j3 in pairs for j1 in every if spec_precedes_tensor_prod(j1, j2)
    ]
    return {"all": every, "S3": pairs, "S4": triples}


def spec_smooth_masked_tensor_prod(
    y: Array, invalid: Mask, blocks: Sequence[int], a: int, pbc: Sequence[bool]
) -> tuple[Array, Mask]:
    """Φ⁽ᵃ⁾ y along block a, with the mask m of y: the smoothed array and its mask. Implements
    M-LOWPASS ("Tensor products", "With a mask"), with M-MASK-TENSORPROD
    and M-DOWN-MASK.

    Without a mask, the smoothing of block a at its level with no stride
    (``cartesian.spec_smooth_cartesian`` along the axes of block a). With one, a step of
    M-DOWN-MASK without the stride, as ``spec_downsample_masked_tensor_prod`` does it with the
    stride: f = Φ_a m, m' = 1[f > τ_a], ``y' = (1 - m') Φ_a((1 - m) y) / (1 - f)``, the pixels of
    m' holding 0. ``y`` is real or complex (smoothed part by part).
    """
    smooth = functools.partial(cartesian.spec_smooth_cartesian, ndim=blocks[a], pbc=pbc[a])
    if invalid is None:
        return spec_along_block_tensor_prod(y, blocks, a, smooth), None
    fraction = spec_along_block_tensor_prod(invalid.astype(np.float64), blocks, a, smooth)
    invalid_out: NDArray[np.bool_] = fraction > THRESHOLDS[blocks[a]]
    with np.errstate(divide="ignore"):  # 1 - f = 0 only on m', where the map is 0
        reweight = np.where(invalid_out, 0.0, 1.0 / (1.0 - fraction))
    kept = np.where(invalid, 0.0, y)
    out: Array = reweight * spec_along_block_tensor_prod(kept, blocks, a, smooth)
    return out, invalid_out


def _down_block(
    y: Array, invalid: Mask, blocks: Sequence[int], a: int, pbc: Sequence[bool]
) -> tuple[Array, Mask]:
    """One downsampling along block a: M-DOWN, or M-DOWN-MASK with a mask."""
    if invalid is None:
        down = functools.partial(cartesian.spec_downsample_cartesian, ndim=blocks[a], pbc=pbc[a])
        return spec_along_block_tensor_prod(y, blocks, a, down), None
    return spec_downsample_masked_tensor_prod(y, invalid, blocks, a, pbc)


def _filter_block(
    y: Array,
    invalid: Mask,
    blocks: Sequence[int],
    a: int,
    wavelet: bool,
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    full_turn: Sequence[bool] | None = None,
) -> tuple[Array, Mask]:
    """The filter of block a: its wavelets, a new orientation axis of size L_a (2 L_a with
    ``full_turn[a]``), with the mask Δ_a; or Φ⁽ᵃ⁾, an orientation axis of size 1 (orientation 0),
    with the mask of its masked step."""
    if wavelet:
        y = _block_wavelets(y, blocks, a, L, pbc, full_turn)
        if invalid is not None:
            invalid = spec_mask_conv_tensor_prod(invalid, blocks, a, pbc)
        return y, invalid
    y, invalid = spec_smooth_masked_tensor_prod(y, invalid, blocks, a, pbc)
    return np.expand_dims(y, y.ndim - sum(blocks)), invalid


def spec_first_layer_lowpass_tensor_prod(
    x: Array,
    invalid: Mask,
    blocks: Sequence[int],
    j: Scale,
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    full_turn: Sequence[bool] | None = None,
) -> tuple[Array, Mask]:
    """W_{j,l} x for every orientation l of scale ``j``, with the mask m⁽⁰⁾ ``invalid`` (or
    ``None``), and its mask. Implements M-LOWPASS ("Tensor products",
    "With a mask"), with M-W1-TENSORPROD and M-MASK-TENSORPROD ("Order", "Layer 1").

    Block 0 first; along each block a, its downsamplings to the level of j_a (j_a for a wavelet,
    J_a - 1 for its low-pass filter), then its filter, ψ⁽ᵃ⁾_l for l = 0 … L_a - 1 or Φ⁽ᵃ⁾, before
    the next block: a scale with low-pass filters in some blocks smooths the complex result of the
    earlier blocks. ``x`` is ``(Nb, Nc, *spatial)``; returns ``(Nb, Nc, *L', *spatial at the
    level of j)``, L'_a = 1 along a low-pass block, and no map is centred here (M-COV decides).
    ``full_turn`` is that of ``spec_statistics_lowpass_tensor_prod``.
    """
    y, mask = x, invalid
    for a in range(len(blocks)):
        for _ in range(_level_lowpass(j[a], J[a])):
            y, mask = _down_block(y, mask, blocks, a, pbc)
        y, mask = _filter_block(y, mask, blocks, a, j[a] < J[a], L, pbc, full_turn)
    return y, mask


def spec_second_layer_lowpass_tensor_prod(
    u: Array,
    invalid: Mask,
    blocks: Sequence[int],
    j2: Scale,
    j3: Scale,
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    full_turn: Sequence[bool] | None = None,
) -> tuple[Array, Mask]:
    """The arm W_{j₃,l₃} D_{j₂→j₃} U_{j₂,l₂} x, from ``u`` = U_{j₂} x at the level of j₂ and its
    mask, and the arm's mask. Implements M-LOWPASS ("Statistics", in a
    tensor product block by block), with M-S-TENSORPROD and M-MASK-TENSORPROD ("Layer 2").

    Block 0 first; along each block a, the downsamplings from the level of j₂,ₐ to that of j₃,ₐ
    (J_a - 1 at its low-pass scale), then the filter of j₃,ₐ, ψ⁽ᵃ⁾ or Φ⁽ᵃ⁾. ``u`` is
    ``(…, *L(l₂), *spatial)``; returns ``(…, *L(l₂), *L(l₃), *spatial)``. ``full_turn`` is that
    of ``spec_statistics_lowpass_tensor_prod``.
    """
    y, mask = u, invalid
    for a in range(len(blocks)):
        steps = _level_lowpass(j3[a], J[a]) - _level_lowpass(j2[a], J[a])
        for _ in range(steps):
            y, mask = _down_block(y, mask, blocks, a, pbc)
        y, mask = _filter_block(y, mask, blocks, a, j3[a] < J[a], L, pbc, full_turn)
    return y, mask


def spec_histories_lowpass_tensor_prod(
    j2: Scale | None,
    j3: Scale,
    J: Sequence[int],  # noqa: N803
) -> list[tuple[str, ...]]:
    """The history of a map along each block, the steps of ``cartesian.STEPS`` from the field at
    level 0: the first-layer map W_{j₃} x (``j2`` ``None``), or the arm
    W_{j₃} D_{j₂→j₃} U_{j₂} x. Implements M-LOWPASS ("Windows": each
    block from its own history, as M-CROP)."""
    histories = []
    for a, J_a in enumerate(J):  # noqa: N806
        steps: tuple[str, ...] = ()
        level = 0
        for j_a in ([] if j2 is None else [j2[a]]) + [j3[a]]:
            target = _level_lowpass(j_a, J_a)
            steps += ("down",) * (target - level) + (("psi",) if j_a < J_a else ("phi",))
            level = target
        histories.append(steps)
    return histories


def spec_map_window_lowpass_tensor_prod(
    spatial_shape: Sequence[int],
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    j2: Scale | None,
    j3: Scale,
    invalid: Mask,
) -> NDArray[np.bool_]:
    """The window of one map, the first-layer map W_{j₃} x (``j2`` ``None``) or the arm
    W_{j₃} D_{j₂→j₃} U_{j₂} x, with its mask ``invalid``. Implements M-LOWPASS
    ("Windows"), with M-CROP (in a tensor product, one width per block)
    and M-WIN.

    In each block the widths at the start and the end of each axis of
    ``cartesian.spec_lowpass_sides_cartesian`` on the history of that block alone
    (``spec_histories_lowpass_tensor_prod``), with its L_a and periodicity: a block whose last
    filter is a wavelet keeps its width of M-CROP. Then without the invalid pixels of the map.
    """
    blocks = _check_blocks(blocks)
    sizes = _block_sizes(spatial_shape, blocks)
    shape: list[int] = []
    sides: list[tuple[int, int]] = []
    for a, history in enumerate(spec_histories_lowpass_tensor_prod(j2, j3, J)):
        level = _level_lowpass(j3[a], J[a])
        shape += [n >> level for n in sizes[a]]
        sides += cartesian.spec_lowpass_sides_cartesian(sizes[a], history, L[a], pbc[a])
    return cartesian.spec_window_sides_cartesian(tuple(shape), tuple(sides), invalid)


def spec_windows_lowpass_tensor_prod(
    spatial_shape: Sequence[int],
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    lowpass: Sequence[bool],
    mask1: dict[Scale, Mask],
    mask2: dict[tuple[Scale, Scale], Mask],
) -> dict[str, Any]:
    """The window of every map and of every mean on a tensor product with the low-pass filter in
    S3 and S4, True on the pixels it reads. Implements M-LOWPASS
    ("Windows"), M-WIN (one window per pair) and M-CROP, with the masks ``mask1`` and ``mask2`` of
    the first-layer maps and of the arms.

    - ``"first"[j]`` and ``"second"[j2, j3]``: the window of each map, in each block the widths of
      ``cartesian.spec_lowpass_sides_cartesian`` on the history of that block alone
      (``spec_histories_lowpass_tensor_prod``): a block whose last filter is a wavelet keeps its
      width of M-CROP, as in LF57; then without the map's invalid pixels.
    - ``"S1"[j]`` and ``"S2"[j]``: the window of W_j x; ``"S3"[j2, j3]``: the pair (arm, W_{j₃}
      x); ``"S4"[j1, j2, j3]``: the pair of the two arms; each the intersection of its two maps'
      windows.
    """
    blocks = _check_blocks(blocks)
    sets = spec_index_sets_lowpass_tensor_prod(J, lowpass)

    def window(j2: Scale | None, j3: Scale, invalid: Mask) -> NDArray[np.bool_]:
        return spec_map_window_lowpass_tensor_prod(
            spatial_shape, blocks, J, L, pbc, j2, j3, invalid
        )

    first = {j: window(None, j, mask1[j]) for j in sets["all"]}
    second = {(j2, j3): window(j2, j3, mask2[j2, j3]) for j2, j3 in sets["S3"]}
    return {
        "first": first,
        "second": second,
        "S1": dict(first),
        "S2": dict(first),
        "S3": {(j2, j3): second[j2, j3] & first[j3] for j2, j3 in sets["S3"]},
        "S4": {(j1, j2, j3): second[j1, j3] & second[j2, j3] for j1, j2, j3 in sets["S4"]},
    }


def spec_proved_zero_lowpass_tensor_prod(
    wavelet: Sequence[bool], pbc: Sequence[bool], masked: bool, field: bool
) -> bool:
    """Whether the plan proves the mean of a map zero, from the last filter of each block
    (``wavelet[a]``), the periodicity, the mask, and whether the map is a first-layer map of the
    field (``field``) or an arm. Implements M-COV ("What the plan centres"), with M-LOWPASS.

    A map with a wavelet in some block: proved when one such block is periodic and there is no
    mask (``spec_proved_zero_tensor_prod``). With the low-pass filter in every block: proved for
    the low-pass map of the field, Φ x, when every block is periodic and there is no mask; never
    for an arm Φ D U, the low-pass filter of a modulus.
    """
    if not any(wavelet) and not field:
        return False
    return spec_proved_zero_tensor_prod(wavelet, pbc, masked)


def spec_lowpass_flags_tensor_prod(blocks: Sequence[int]) -> list[bool]:
    """Whether each block has its low-pass filter, with the low-pass filter of M-LOWPASS. Implements
    M-LOWPASS ("Index": in a tensor product each block has the scale j_a = J_a; "Tensor
    products": OP-34 removed), with M-LP (no option turns it off).

    Every block has its low-pass filter, whatever its sizes: its level J_a - 1 needs them
    divisible by 2^(J_a - 1) only, as its wavelets do. 1.0.0's rule, which drops it with a
    warning when a size is not divisible by 2^J_a, is ``spec_lowpass_tensor_prod``.
    """
    return [True] * len(_check_blocks(blocks))


ZERO_TERMS_SEED = 1217
"""The seed of the oracle's own random fields in ``spec_zero_lowpass_pairs_tensor_prod``."""

ZERO_TERMS_THRESHOLD = 1e-10
"""A covariance is 0 whatever the data when it is below this share of its operands, on every
random field (M-LOWPASS, "Terms that are 0 whatever the data")."""

ZERO_TERMS_DRAWS = 64
"""The number of random fields of ``spec_zero_lowpass_pairs_tensor_prod``: a covariance can vanish
for a share of the inputs without vanishing for all, as in
``cartesian.spec_zero_lowpass_pairs_cartesian``."""


def _relative_covariance(a: Array, b: Array, window: NDArray[np.bool_]) -> Array:
    """|Cov(a, b)| / √(⟨|a|²⟩⟨|b|²⟩) over ``window``, for each field and each orientation of
    ``a``, ``(Nb, n, *spatial)``, with ``b``, ``(Nb, *spatial)``; 0 where an operand is 0 over
    the window, since the covariance is 0 as well."""
    first, second = a[..., window], b[..., window][:, None]
    covariance = (first * np.conj(second)).mean(-1) - first.mean(-1) * np.conj(second.mean(-1))
    scale = np.sqrt((np.abs(first) ** 2).mean(-1) * (np.abs(second) ** 2).mean(-1))
    safe = np.where(scale > 0, scale, 1.0)
    out: Array = np.where(scale > 0, np.abs(covariance) / safe, 0.0)
    return out


def spec_zero_lowpass_pairs_tensor_prod(
    spatial_shape: Sequence[int],
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    invalid: Mask = None,
    full_turn: Sequence[bool] | None = None,
) -> set[tuple[Any, ...]]:
    """The pairs that hold the arm Φ U_J, ``("S3", J, J)`` and ``("S4", j1, J, J)`` for every
    j₁ of J_all, each scale a tuple of one index per block and J that of the low-pass filter in
    every block, whose covariance is 0 whatever the data, on a tensor product with the mask m⁽⁰⁾
    ``invalid``. Implements M-LOWPASS ("Terms that are 0 whatever the data", "Tensor products").

    As ``cartesian.spec_zero_lowpass_pairs_cartesian``: :data:`ZERO_TERMS_DRAWS` random fields,
    from :data:`ZERO_TERMS_SEED`, give X, centred over its own window unless the plan proves its
    mean zero, the arms Φ D U_{j₁} and Φ U_J, and the windows of their pairs, as
    ``spec_statistics_lowpass_tensor_prod`` builds them. A pair is 0 whatever the data where its
    covariance over its window, divided by the square root of the product of the mean squares of
    its operands there, is below :data:`ZERO_TERMS_THRESHOLD` for every field and every
    orientation. The first field is tried alone, then the others on the pairs it leaves: the same
    fields as drawn together. A window of fewer than two pixels is left to M-COV ("The
    window"). ``full_turn`` is that of ``spec_statistics_lowpass_tensor_prod``.
    """
    blocks = _check_blocks(blocks)
    n_blocks, n_spatial = len(blocks), sum(blocks)
    sets = spec_index_sets_lowpass_tensor_prod(J, spec_lowpass_flags_tensor_prod(blocks))
    top = tuple(J)
    # Only the pairs of the index sets, as the statistics read them.
    candidates = {("S3", j2, j3) for j2, j3 in sets["S3"] if j2 == j3 == top} | {
        ("S4", j1, j2, j3) for j1, j2, j3 in sets["S4"] if j2 == j3 == top
    }
    if not candidates:
        return set()
    masked = invalid is not None
    centred = not spec_proved_zero_lowpass_tensor_prod([False] * n_blocks, pbc, masked, True)
    rng = np.random.default_rng(ZERO_TERMS_SEED)
    left = candidates
    for n_fields in (1, ZERO_TERMS_DRAWS - 1):
        x = rng.standard_normal((n_fields, 1, *spatial_shape))
        if invalid is not None:
            x = np.where(invalid, 0.0, x)
        field, _ = common.spec_centre_data(x, n_spatial, invalid, False)
        # The scales of the arms of the pairs left, and J.
        scales = {top} | {key[1] for key in left if key[0] == "S4"}
        w: dict[Scale, Array] = {}
        mask1: dict[Scale, Mask] = {}
        for j in scales:
            w[j], mask1[j] = spec_first_layer_lowpass_tensor_prod(
                field, invalid, blocks, j, J, L, pbc, full_turn
            )
        own = spec_map_window_lowpass_tensor_prod(
            spatial_shape, blocks, J, L, pbc, None, top, mask1[top]
        )
        if centred:
            # X, centred over its own window, that of S1 (M-COV, "What the plan centres").
            centre = common.spec_window_mean(w[top], own)
            w[top] = w[top] - centre.reshape(*centre.shape, *(1,) * n_spatial)
        arms: dict[Scale, Array] = {}
        windows: dict[Scale, NDArray[np.bool_]] = {}
        for j1 in scales:
            arm, mask = spec_second_layer_lowpass_tensor_prod(
                np.abs(w[j1]), mask1[j1], blocks, j1, top, J, L, pbc, full_turn
            )
            # (fields, orientations of j₁, *spatial), the orientations of J being of size 1.
            arms[j1] = np.nan_to_num(arm[:, 0]).reshape(n_fields, -1, *arm.shape[-n_spatial:])
            windows[j1] = spec_map_window_lowpass_tensor_prod(
                spatial_shape, blocks, J, L, pbc, j1, top, mask
            )
        lowpass = np.nan_to_num(w[top][:, 0]).reshape(n_fields, *w[top].shape[-n_spatial:])
        pairs: dict[tuple[Any, ...], tuple[Array, Array, NDArray[np.bool_]]] = {
            ("S3", top, top): (arms[top], lowpass, windows[top] & own),
            **{
                ("S4", key[1], top, top): (
                    arms[key[1]],
                    arms[top][:, 0],
                    windows[key[1]] & windows[top],
                )
                for key in left
                if key[0] == "S4"
            },
        }
        left = {
            key
            for key in left
            if (window := pairs[key][2]).sum() >= 2
            and float(np.max(_relative_covariance(pairs[key][0], pairs[key][1], window)))
            < ZERO_TERMS_THRESHOLD
        }
        if not left:
            break
    return left


def spec_statistics_lowpass_tensor_prod(
    x: Array,
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    pbc: Sequence[bool],
    invalid: Mask = None,
    cross_matrix: Any = None,
    standardize: bool = True,
    full_turn: Sequence[bool] | None = None,
) -> Statistics:
    """``mean``, ``var`` and S1 to S4 of a tensor-product field ``x``, ``(Nb, Nc, *spatial)``,
    with the mask m⁽⁰⁾ ``invalid``, with the low-pass filter of each block at level J_a - 1 and in
    S3 and S4, all combinations, in full grids, centred as M-COV says. Implements M-LOWPASS
    ("Index", "Tensor products", "Statistics", "Which combinations",
    "Storage", "Windows"), with M-COV, M-WIN, M-S-TENSORPROD and M-CHAN.

    1. The data mean removed first (``common.spec_centre_data``).
    2. The first-layer maps of every scale of J_all (``spec_first_layer_lowpass_tensor_prod``),
       their windows (``spec_windows_lowpass_tensor_prod``); the map with the low-pass filter in
       every block, X, centred first over its own window unless the plan proves its mean zero;
       U_j = |W_j x|, U_J = |X - ⟨X⟩|; then the arms of every pair of S3, j₃ ∈ J_all
       (``spec_second_layer_lowpass_tensor_prod``).
    3. S1, auto and cross, over the window of its own map, never corrected. S2, S3 and S4 the
       covariances of M-S-TENSORPROD over the window of their pair, G and both means alike,
       with no correction where the plan proves the mean of one of the two maps zero
       (``spec_proved_zero_lowpass_tensor_prod``), corrected otherwise. An empty window gives NaN
       (OP-3); a window of one pixel gives NaN too, for S1 (``common.spec_first_moment_window``)
       as for S2, S3 and S4 (M-COV, "The window").
    4. The pairs whose covariance is 0 whatever the data give NaN too
       (``spec_zero_lowpass_pairs_tensor_prod``; M-LOWPASS, "Terms that are 0 whatever the
       data").

    Every block has its low-pass filter, whatever its sizes (``spec_lowpass_flags_tensor_prod``;
    OP-34 removed; M-LP). The shapes: S1 and S2 ``(Nb, Nc, Nc, *J', *L)``, S3
    ``(…, *J', *J', *L, *L)``, S4 ``(…, *J', *J', *J', *L, *L, *L)``, J'_a = J_a + 1; NaN at the
    other orientations of a low-pass block. No normalisation.

    ``full_turn`` says which 2D blocks have their 2 L_a orientations over [0, 2π)
    (``spec_full_turn_blocks_tensor_prod``); their orientation axes then have 2 L_a entries in
    place of L_a. ``None``, the default, is none of them: the orientations of
    M-W1-TENSORPROD. Their windows are those of L_a: a kernel and its conjugate have the same
    moduli (M-CROP).
    """
    blocks = _check_blocks(blocks)
    n_blocks, n_spatial = len(blocks), sum(blocks)
    nb, nc = x.shape[:2]
    pairs = common._channel_pairs(cross_matrix, nc)
    flags = spec_lowpass_flags_tensor_prod(blocks)
    sets = spec_index_sets_lowpass_tensor_prod(J, flags)
    extended = [j_a + int(lp) for j_a, lp in zip(J, flags, strict=True)]
    ones = (1,) * n_blocks
    masked = invalid is not None

    def wavelets(j: Scale) -> list[bool]:
        return [j_a < J_a for j_a, J_a in zip(j, J, strict=True)]

    def proved(j: Scale, field: bool) -> bool:
        return spec_proved_zero_lowpass_tensor_prod(wavelets(j), pbc, masked, field)

    field, out = common.spec_centre_data(x, n_spatial, invalid, standardize)
    w: dict[Scale, Array] = {}
    mask1: dict[Scale, Mask] = {}
    for j in sets["all"]:
        w[j], mask1[j] = spec_first_layer_lowpass_tensor_prod(
            field, invalid, blocks, j, J, L, pbc, full_turn
        )
    for j in sets["all"]:
        if not any(wavelets(j)) and not proved(j, True):
            # X, centred over its own window, that of S1 (M-COV, "What the plan centres").
            own = spec_map_window_lowpass_tensor_prod(
                x.shape[2:], blocks, J, L, pbc, None, j, mask1[j]
            )
            centre = common.spec_window_mean(w[j], own)
            w[j] = w[j] - centre.reshape(*centre.shape, *(1,) * n_spatial)
    v: dict[tuple[Scale, Scale], Array] = {}
    mask2: dict[tuple[Scale, Scale], Mask] = {}
    for j2, j3 in sets["S3"]:
        v[j2, j3], mask2[j2, j3] = spec_second_layer_lowpass_tensor_prod(
            np.abs(w[j2]), mask1[j2], blocks, j2, j3, J, L, pbc, full_turn
        )
    windows = spec_windows_lowpass_tensor_prod(x.shape[2:], blocks, J, L, pbc, flags, mask1, mask2)

    axes = spec_orientation_axes_tensor_prod(L, full_turn)
    s1 = np.full((nb, nc, nc, *extended, *axes), np.nan, dtype=np.complex128)
    s2 = np.full((nb, nc, nc, *extended, *axes), np.nan, dtype=np.complex128)
    s3 = np.full((nb, nc, nc, *extended, *extended, *axes * 2), np.nan, dtype=np.complex128)
    s4 = np.full(
        (nb, nc, nc, *extended, *extended, *extended, *axes * 3), np.nan, dtype=np.complex128
    )
    for c1 in range(nc):
        for c2 in range(c1, nc):
            if not pairs[c1, c2]:
                continue
            orders = [(c1, c2)] if c1 == c2 else [(c1, c2), (c2, c1)]
            for j in sets["all"]:
                z1, z2 = w[j][:, c1], w[j][:, c2]
                if c1 == c2:
                    first = np.abs(z1)
                else:
                    first = common.spec_cross_s1_summand(z1, z2, windows["S1"][j])  # M-S1-EPS
                orientations = tuple(slice(0, n) for n in w[j].shape[2 : 2 + n_blocks])
                index = _at(c1, c2, *j, *orientations)
                s1[index] = common.spec_first_moment_window(first, windows["S1"][j])
                s2[index] = common.spec_covariance_window(
                    z1, z2, windows["S2"][j], not proved(j, True)
                )
            for a, b in orders:
                for j2, j3 in sets["S3"]:
                    right = w[j3][:, b]  # (Nb, *L'(l3), *spatial)
                    right = right.reshape(nb, *ones, *right.shape[1:])
                    left = v[j2, j3][:, a]  # (Nb, *L'(l2), *L'(l3), *spatial)
                    o2 = left.shape[1 : 1 + n_blocks]
                    o3 = left.shape[1 + n_blocks : 1 + 2 * n_blocks]
                    index = _at(a, b, *j2, *j3, *(slice(0, n) for n in o2 + o3))
                    # No correction where the mean of the arm or of W_{j3} x is proved zero.
                    correct = not (proved(j3, False) or proved(j3, True))
                    s3[index] = common.spec_covariance_window(
                        left, right, windows["S3"][j2, j3], correct
                    )
                for j1, j2, j3 in sets["S4"]:
                    left = v[j1, j3][:, a]  # (Nb, *L'(l1), *L'(l3), *spatial)
                    right = v[j2, j3][:, b]  # (Nb, *L'(l2), *L'(l3), *spatial)
                    o1 = left.shape[1 : 1 + n_blocks]
                    o2 = right.shape[1 : 1 + n_blocks]
                    o3 = left.shape[1 + n_blocks : 1 + 2 * n_blocks]
                    left = left.reshape(nb, *o1, *ones, *left.shape[1 + n_blocks :])
                    right = right.reshape(nb, *ones, *right.shape[1:])
                    index = _at(a, b, *j1, *j2, *j3, *(slice(0, n) for n in o1 + o2 + o3))
                    s4[index] = common.spec_covariance_window(
                        left, right, windows["S4"][j1, j2, j3], not proved(j3, False)
                    )
    # The pairs 0 whatever the data are left out, NaN (M-LOWPASS).
    for family, *scales in spec_zero_lowpass_pairs_tensor_prod(
        x.shape[2:], blocks, J, L, pbc, invalid, full_turn
    ):
        index = _at(slice(None), slice(None), *(i for j in scales for i in j))
        (s3 if family == "S3" else s4)[index] = np.nan
    return {**out, "S1": s1, "S2": s2, "S3": s3, "S4": s4}


def spec_normalize_lowpass_tensor_prod(
    stats: Statistics,
    reference: Statistics,
    J: Sequence[int],  # noqa: N803
) -> Statistics:
    """The statistics with the low-pass filter in S3 and S4 divided by the reference. Implements
    M-LOWPASS ("Normalisation": in a tensor product the low-pass scales
    of the reference serve S3 and S4 too), with M-NORM-TENSORPROD.

    The division of ``spec_normalize_tensor_prod`` over every scale of J_all, the low-pass
    scales of the reference included: S3 by sigma_{c1}(j₂, l₂) sigma_{c2}(j₃, l₃) and S4 by
    sigma_{c1}(j₁, l₁) sigma_{c2}(j₂, l₂), with j ∈ J_all, J'_a = J_a + 1 in every block, as
    in ``spec_statistics_lowpass_tensor_prod``.
    """
    extended = [j_a + 1 for j_a in J]
    return spec_normalize_tensor_prod(stats, reference, extended)


# ---------------------------------------------------------------------- orientations of the blocks


def spec_full_turn_blocks_tensor_prod(blocks: Sequence[int]) -> list[bool]:
    """For each block, whether it is a 2D block with its orientations over [0, 2π), 2 L_a of
    them: every 2D block after the first. Implements M-ORIENT-TENSORPROD ("The convention").

    The first 2D block keeps its L_a orientations over [0, π), one sign of its frequencies; a 1D
    block has both signs with L_a = 2, and is never marked.
    """
    blocks = _check_blocks(blocks)
    return [n_axes == 2 and 2 in blocks[:a] for a, n_axes in enumerate(blocks)]


def spec_default_orientations_tensor_prod(blocks: Sequence[int]) -> list[int]:
    """The default L of each block. Implements M-ORIENT-TENSORPROD ("The convention").

    L_a = 4 for a 2D block, the number of its orientations over [0, π) whether they cover it or
    [0, 2π); L_a = 2 for a 1D block; but L = 1 in the first block when every block is 1D: that
    block then carries the single sign.
    """
    blocks = _check_blocks(blocks)
    default = [ORIENTATIONS[n_axes] for n_axes in blocks]
    if 2 not in blocks:
        default[0] = 1
    return default


def spec_orientation_axes_tensor_prod(
    L: Sequence[int],  # noqa: N803
    full_turn: Sequence[bool] | None = None,
) -> list[int]:
    """The length of the orientation axis of each block in the full grids: 2 L_a for a block with
    ``full_turn``, L_a for any other. Implements M-ORIENT-TENSORPROD ("Orientation axes")."""
    turns = [False] * len(L) if full_turn is None else list(full_turn)
    return [2 * int(n) if turn else int(n) for n, turn in zip(L, turns, strict=True)]


# ---------------------------------------------------------------------- apply


def spec_apply_tensor_prod(
    array: Any,
    blocks: Sequence[int],
    pbc: Any,
    J: Any = None,  # noqa: N803
    L: Any = None,  # noqa: N803
    *,
    mask: Any = None,
    norm: str = "self",
    ref: Statistics | None = None,
    ref_batch_mean: bool = False,
    standardize: bool = True,
    cross_matrix: Any = None,
    compute_PS: bool = False,  # noqa: N803 (STL's name)
    n_bins: Any = None,
    Jmin: Any = 0,  # noqa: N803
    spectrum_method: str = "auto",
    flatten: bool = False,
    covering: bool = True,
) -> Statistics:
    """The statistics of a tensor-product field: the whole of ``apply``, in its order (M-ORDER).
    Implements M-DATA-TENSORPROD, M-DEF-TENSORPROD, M-S-TENSORPROD, M-NORM-TENSORPROD, M-COV,
    M-PS-TENSORPROD ("In the scattering operator"), and M-MOM, M-STD and M-FLAT over the spatial
    axes of every block together.

    1. promotion to ``(Nb, Nc, …)``, J and L per block, and channel pairs (M-DATA-TENSORPROD,
    M-DEF-TENSORPROD,
       M-CHAN); the low-pass filters, of every block (``spec_lowpass_flags_tensor_prod``;
       M-LOWPASS, since LF6; M-LP);
    2. to 4. ``spec_statistics_lowpass_tensor_prod`` (M-COV, M-WIN; M-LOWPASS, since LF6): the
       data mean removed first over the spatial axes of every block, the standardisation if
       asked (M-STD), ``mean`` and ``var`` over the same axes, without border (M-MOM, ``var``
       the variance), and the scattering statistics S1 to S4 (M-S-TENSORPROD), the low-pass
       filter of each block in S3 and S4, centred where the plan cannot prove a zero mean;
    5. normalisation (``spec_normalize_lowpass_tensor_prod``; M-NORM-TENSORPROD over every scale
       of J'): ``norm="self"`` by the statistics themselves,
    ``norm="ref"``
       by ``ref``, the ``"reference"`` of other statistics, ``norm="none"`` not at all;
    6. the flattening, if asked, under ``"vector"``: the canonical set as one real vector
       (M-CANON, "The vector"; ``common.spec_flatten_canonical`` on the sets of
       ``spec_canonical_sets_tensor_prod``).

    Returns the families, the ``"reference"`` used (``None`` with ``norm="none"``), the
    ``"J"``, ``"L"`` and ``"lowpass"`` flags of the blocks and, with ``standardize``,
    ``"mean_pre_std"`` and ``"std_pre_std"``. ``norm`` is ``"self"`` by default and ``standardize``
    is True by default (M-DEF-TENSORPROD, OP-120).

    With ``compute_PS`` (False by default, as in ``cartesian.spec_apply``), the result also holds
    the power spectrum under ``"PS"``, ``(Nb, Nc, Nc, n'_0, …)``: that of
    ``spectra.spec_spectra_frequency_tensor_prod`` on the field at full resolution after the
    standardisation, its missing pixels NaN, with the J of the operator, the pairs of
    ``cross_matrix``, ``Jmin``, ``n_bins`` and ``spectrum_method``. It is divided by
    σᴾˢ_{c1}(b) σᴾˢ_{c2}(b), σᴾˢ_c(b) = √PS_ref[c, c, b] at each joint bin b (M-NORM), and comes
    last in the vector, its joint bins in row-major order (M-CANON, "The vector").

    With missing data, ``mask`` or the NaN of a single map (``spec_read_mask_tensor_prod``), the
    statistics are those of M-MASK-TENSORPROD (also implemented): the missing pixels are set to 0
    before anything else, x ← (1 - m⁽⁰⁾) x (OP-27); steps 2 and 3 are taken over Ω_0 minus m⁽⁰⁾,
    population normalisation; step 4 follows the order of M-MASK-TENSORPROD; steps 5 and 6 are
    unchanged, a coefficient with an empty window, or a window of one pixel, being NaN and left
    out of the vector (M-MEAN, OP-3; M-COV). A mask with no missing pixel goes through this path.

    The orientations are those of M-ORIENT-TENSORPROD (LF63): every 2D block after the first has
    its 2 L_a orientations over [0, 2π) (``spec_full_turn_blocks_tensor_prod``), and L, or an
    entry ``None`` of it, defaults to ``spec_default_orientations_tensor_prod``. The result holds
    ``"full_turn"``, the flags of the blocks. ``covering=False`` takes those of 1.0.0, every 2D
    block over [0, π) and L = 2 in every 1D block by default, for the comparisons of the tests.
    """
    if norm not in ("self", "ref", "none"):
        raise ValueError(f'norm={norm!r}: pass "self", "ref" or "none" (M-NORM).')
    if norm == "self" and ref is not None:
        raise ValueError('norm="self" takes no reference (M-NORM).')
    if norm == "ref" and ref is None:
        raise ValueError('norm="ref" needs a reference (M-NORM).')
    common._check_normalization(cross_matrix, norm, bool(compute_PS))
    if not compute_PS and (n_bins is not None or Jmin != 0 or spectrum_method != "auto"):
        raise ValueError(
            "n_bins, Jmin and spectrum_method act only with compute_PS=True (M-PS-2D); pass "
            "compute_PS=True or leave them at their defaults."
        )

    full_turn = None
    if covering:
        full_turn = spec_full_turn_blocks_tensor_prod(blocks)
        default = spec_default_orientations_tensor_prod(blocks)
        if L is None:
            L = default  # noqa: N806
        elif not isinstance(L, str) and np.ndim(L) == 1 and len(L) == len(default):
            # An entry None is the default of its block, as no list at all (M-DATA-TENSORPROD);
            # any other L is left to spec_data_tensor_prod, which refuses it.
            L = [d if n is None else n for n, d in zip(L, default, strict=True)]  # noqa: N806
    x, n_scales, n_orient, periodic = spec_data_tensor_prod(  # 1
        array, blocks, pbc, J, L, mask=mask
    )
    invalid = spec_read_mask_tensor_prod(x, blocks, mask)
    flags = spec_lowpass_flags_tensor_prod(blocks)
    out: Statistics = {"J": n_scales, "L": n_orient, "lowpass": flags}
    if invalid is not None:
        # x ← (1 - m⁽⁰⁾) x before anything else (OP-27), with where: a NaN read as the mask is 0.
        x = np.where(invalid, 0.0, x)
    # 2 to 4: the data mean removed first, the standardisation, mean and var, and S1 to S4,
    # centred where the plan cannot prove a zero mean (M-COV, M-WIN; LF33), with the low-pass
    # filter of each block in S3 and S4 (M-LOWPASS; LF6).
    out.update(
        spec_statistics_lowpass_tensor_prod(
            x,
            blocks,
            n_scales,
            n_orient,
            periodic,
            invalid,
            cross_matrix,
            standardize,
            full_turn,
        )
    )
    if full_turn is not None:
        out["full_turn"] = full_turn
    if compute_PS:  # on the field after the standardisation, as cartesian.spec_apply
        field = common.spec_standardize(x, sum(blocks), invalid)[0] if standardize else x
        if invalid is not None:
            field = np.where(invalid, np.nan, field)
        out["PS"] = spectra.spec_spectra_frequency_tensor_prod(
            field, blocks, periodic, n_scales, Jmin, n_bins, spectrum_method, cross_matrix
        )["PS"]
    out["reference"] = None
    if norm != "none":  # 5
        # ref is None exactly with norm="self", checked above (M-NORM).
        reference = common.spec_reference(out, ref_batch_mean) if ref is None else ref
        normalized = spec_normalize_lowpass_tensor_prod(out, reference, n_scales)
        if compute_PS:
            normalized["PS"] = _normalize_spectrum(out["PS"], reference["sigma_PS"])
        out = {**normalized, "reference": reference}
    if flatten:  # 6
        sets = spec_canonical_sets_tensor_prod(
            blocks, n_scales, n_orient, x.shape[1], cross_matrix, full_turn
        )
        out["vector"] = common.spec_flatten_canonical(out, sets)
    return out


def _normalize_spectrum(ps: Array, sigma_ps: Array) -> Array:
    """PS[c1, c2, b] / (σᴾˢ_{c1}(b) σᴾˢ_{c2}(b)) at every joint bin b: the row PS of M-NORM.
    ``ps`` is ``(Nb, Nc, Nc, n'_0, …)`` and ``sigma_ps`` ``(Nr, Nc, n'_0, …)``, Nr = Nb or 1."""
    if sigma_ps.shape[1:] != (ps.shape[1], *ps.shape[3:]):
        raise ValueError(
            f"the reference's sigma_PS has shape {sigma_ps.shape}, but the statistics have "
            f"{ps.shape[1]} channel(s) and the joint bins {ps.shape[3:]} (M-NORM, "
            "M-PS-TENSORPROD); pass the reference of statistics with the same channels and bins."
        )
    out = np.array(ps)
    with np.errstate(invalid="ignore"):  # NaN where no pair or no sigma_PS exists
        for c1 in range(ps.shape[1]):
            for c2 in range(ps.shape[1]):
                out[:, c1, c2] = ps[:, c1, c2] / (sigma_ps[:, c1] * sigma_ps[:, c2])
    return out


# ---------------------------------------------------------------------- canonical set


def spec_conjugate_blocks_tensor_prod(blocks: Sequence[int], L: Sequence[int]) -> list[bool]:  # noqa: N803
    """For each block, whether its two orientations are a filter and its conjugate: a 1D block
    with L_a = 2 (M-WAV-1D, M-W1-TENSORPROD, "Why L = 2 in 1D blocks"), and no other. Implements
    M-CANON ("Conjugate orientations")."""
    blocks = _check_blocks(blocks)
    return [ndim == 1 and int(n) == 2 for ndim, n in zip(blocks, L, strict=True)]


def spec_canonical_sets_tensor_prod(
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    n_channels: int = 1,
    cross_matrix: Any = None,
    full_turn: Sequence[bool] | None = None,
) -> dict[str, dict[str, Array]]:
    """The canonical set of S1 to S4 of a tensor product, on their full grids with J_a + 1
    scales along each block. Implements M-CANON ("Tensor products").

    ``common.spec_canonical_sets`` with the blocks of ``spec_conjugate_blocks_tensor_prod``. A
    filter whose wavelets are all in 1D blocks with L_a = 2, the other blocks at their low-pass
    scale, has its conjugate among the filters: of the two, the one whose first wavelet block
    has l_a = 0 is kept. So it is, in a product of 1D blocks with L_a = 2, at every scale but
    the one with the low-pass filter in every block, and, in a product with a 2D block, at the
    scales that take every 2D block at its low-pass scale. ``spec_apply_tensor_prod`` returns
    the full grids of M-CHAN, and flattens this set (M-CANON, "The vector").

    With ``full_turn`` (``spec_full_turn_blocks_tensor_prod``), the set of the statistics of
    ``covering=True``, on grids with 2 L_a orientations along those blocks (M-ORIENT-TENSORPROD,
    "Canonical set"): such a block holds each filter and its conjugate, as a 1D block with
    L_a = 2 does.
    """
    conjugate = spec_conjugate_blocks_tensor_prod(blocks, L)
    return common.spec_canonical_sets(J, L, conjugate, n_channels, cross_matrix, full_turn)


# ---------------------------------------------------------------------- iso
#
# M-RED-CONJUGATION, "Tensor products (LF26)" (docs/maths.md, §1.20). Nothing above calls these
# functions, ``spec_apply_tensor_prod`` having no reductions, and
# no reference value comes from them.


def spec_iso_blocks_tensor_prod(blocks: Sequence[int], iso: bool | Sequence[int]) -> list[int]:
    """The blocks that ``iso`` averages over, in increasing order. Implements M-RED-CONJUGATION
    ("Tensor products", "The blocks averaged").

    ``True`` names every 2D block and no 1D block, ``False`` none, and a sequence the blocks at
    these positions, in any order: a 2D block is averaged over its rotations, a 1D block over
    time reversal.
    """
    blocks = _check_blocks(blocks)
    if isinstance(iso, (bool, np.bool_)):
        return [a for a, n_axes in enumerate(blocks) if n_axes == 2] if iso else []
    if any(isinstance(a, (bool, np.bool_)) for a in iso):
        raise ValueError(
            f"iso={iso!r} holds a boolean: a sequence names the positions of the blocks to "
            "average, for example (0, 1), not one flag per block (M-RED-CONJUGATION)."
        )
    named = [operator.index(a) for a in iso]
    if len(set(named)) != len(named) or not all(0 <= a < len(blocks) for a in named):
        raise ValueError(
            f"iso={iso!r}: pass True, False, or the positions of the blocks to average, each once "
            f"and between 0 and {len(blocks) - 1} (M-RED-CONJUGATION)."
        )
    return sorted(named)


def _of_one_block(blocks: tuple[int, ...], iso: bool | Sequence[int]) -> bool:
    """Whether ``iso`` is that of one 2D or 1D block alone (``common.spec_iso_conjugation``): a 2D
    block averaged, or a 1D block with ``iso=True``. Time reversal, asked by the position of a 1D
    block, is not the ``iso`` of 1D data."""
    if blocks == (2,):
        return bool(spec_iso_blocks_tensor_prod(blocks, iso))
    return blocks == (1,) and isinstance(iso, (bool, np.bool_)) and bool(iso)


def _turns(
    blocks: Sequence[int],
    L: Sequence[int],  # noqa: N803
    full_turn: Sequence[bool] | None,
    averaged: Sequence[int],
) -> tuple[list[int], list[int]]:
    """For each block, n_a, the length of its orientation axis, and N_a, the number of its
    orientations with both signs of frequency: 2 L_a rotations over [0, 2π) for a 2D block, 2 for
    a 1D block (M-RED-CONJUGATION, "Orientations over the full turn"). A block with
    n_a = N_a / 2 carries one sign. Raises when the average over ``averaged`` needs filters that are
    not computed."""
    n_orient = spec_orientation_axes_tensor_prod(L, full_turn)
    turn = [2 * int(n) if n_axes == 2 else 2 for n_axes, n in zip(blocks, L, strict=True)]
    one_sign = [a for a in range(len(turn)) if n_orient[a] < turn[a]]
    if len(one_sign) > 1 and set(one_sign) & set(averaged):
        advice = (
            "Pass L = 2 in every 1D block, and compute the statistics with covering=True."
            if 2 in blocks
            else "Pass L = 2 in every 1D block but one."
        )
        raise ValueError(
            f"iso over the blocks {list(averaged)} needs filters that are not computed: the blocks "
            f"{one_sign} each carry one sign of frequency only (M-RED-CONJUGATION, "
            "M-ORIENT-TENSORPROD). " + advice
        )
    return n_orient, turn


def _conjugate_filter(
    j: Scale,
    m: Scale,
    J: Sequence[int],  # noqa: N803
    turn: Sequence[int],
) -> Scale:
    """The orientation of the conjugate of the filter (j, m): half a turn in every block that j
    takes at a wavelet scale (M-RED-CONJUGATION, "Orientations over the full turn")."""
    return tuple(
        (m_a + n // 2) % n if j_a < J_a else m_a
        for j_a, m_a, J_a, n in zip(j, m, J, turn, strict=True)
    )


def _computed_filter(
    j: Scale,
    m: Scale,
    J: Sequence[int],  # noqa: N803
    n_orient: Sequence[int],
    turn: Sequence[int],
) -> tuple[Scale, bool]:
    """The orientation, on the axes of the full grids, of the filter (j, m) or of its conjugate,
    whichever is computed, and whether it is the conjugate."""
    if all(m_a < n for m_a, n in zip(m, n_orient, strict=True)):
        return m, False
    other = _conjugate_filter(j, m, J, turn)
    if not all(m_a < n for m_a, n in zip(other, n_orient, strict=True)):
        raise AssertionError(f"neither the filter {m} of the scale {j} nor its conjugate exists.")
    return other, True


def _scale_groups(family: str, J: Sequence[int]) -> list[tuple[Scale, ...]]:  # noqa: N803
    """The scales of the filters of each entry of a family, the last filter last: every scale up
    to J_a in each block, j₂ ≤ j₃ and j₁ ≤ j₂ ≤ j₃ (M-IDX-TENSORPROD, M-LOWPASS)."""
    scales = list(np.ndindex(*(n + 1 for n in J)))
    groups: list[tuple[Scale, ...]] = [(j,) for j in scales]
    for _ in range(common.N_SCALE_AXES[family] - 1):  # one coarser filter at a time
        groups = [
            (*group, j)
            for group in groups
            for j in scales
            if spec_precedes_tensor_prod(group[-1], j)
        ]
    return groups


def _reduced_orientations(
    group: tuple[Scale, ...],
    J: Sequence[int],  # noqa: N803
    n_orient: Sequence[int],
    averaged: Sequence[int],
) -> list[tuple[tuple[int, ...], tuple[Scale, ...]]]:
    """The orientation entries of a reduced family at one group of scales: each its index on the
    reduced axes, and one orientation of each filter that it stands for, that of the first filter
    being 0 in the averaged blocks (M-RED-CONJUGATION, "Layout"). A block at its low-pass scale
    has the index 0 alone."""
    # Every axis of every filter: those of the first filter in the averaged blocks are dropped.
    sizes = [
        1 if (i == 0 and a in averaged) or j[a] == J[a] else n_orient[a]
        for i, j in enumerate(group)
        for a in range(len(J))
    ]
    n_blocks = len(J)
    entries = []
    for m in np.ndindex(*sizes):
        filters = tuple(m[start : start + n_blocks] for start in range(0, len(m), n_blocks))
        first = tuple(m[a] for a in range(n_blocks) if a not in averaged)
        entries.append(((*first, *m[n_blocks:]), filters))
    return entries


def _iso_average(stats: Statistics, blocks: Sequence[int], averaged: Sequence[int]) -> Statistics:
    """``iso`` over the blocks ``averaged``, whatever their number: the sum of M-RED-CONJUGATION
    ("Tensor products", "The average"), term by term."""
    J, L = stats["J"], stats["L"]  # noqa: N806
    n_orient, turn = _turns(blocks, L, stats.get("full_turn"), averaged)
    n_blocks = len(blocks)
    kept_axes = [n_orient[a] for a in range(n_blocks) if a not in averaged]
    out = dict(stats)
    for family, n_filters in common.N_SCALE_AXES.items():
        x = np.asarray(stats[family])
        scale_shape = x.shape[3 : 3 + n_filters * n_blocks]
        shape = (*x.shape[:3], *scale_shape, *kept_axes, *n_orient * (n_filters - 1))
        reduced = np.full(shape, np.nan, dtype=complex)
        for group in _scale_groups(family, J):
            at: tuple[Any, ...] = (*(slice(None),) * 3, *itertools.chain(*group))
            # One element per combination of turns of the averaged blocks; none in a block where
            # no filter is a wavelet, that is where the first filter is at its low-pass scale.
            turns = [
                range(turn[a]) if a in averaged and group[0][a] < J[a] else range(1)
                for a in range(n_blocks)
            ]
            n_terms = math.prod(len(steps) for steps in turns)
            for index, filters in _reduced_orientations(group, J, n_orient, averaged):
                total = np.zeros(x.shape[:3], dtype=complex)
                for step in itertools.product(*turns):
                    orientations: list[int] = []
                    conjugated = False
                    for j, m in zip(group, filters, strict=True):
                        turned = tuple(
                            (m[a] + step[a]) % turn[a] if j[a] < J[a] else m[a]
                            for a in range(n_blocks)
                        )
                        # A first filter enters through its modulus, that of its conjugate; the
                        # flag of the last filter is the one that remains.
                        ell, conjugated = _computed_filter(j, turned, J, n_orient, turn)
                        orientations.extend(ell)
                    term = x[(*at, *orientations)]
                    total += np.conj(term) if conjugated else term
                reduced[(*at, *index)] = total / n_terms
        # With every block averaged, each term comes with its conjugate.
        out[family] = reduced.real if len(averaged) == n_blocks else reduced
    return out


def spec_iso_tensor_prod(
    stats: Statistics, blocks: Sequence[int], iso: bool | Sequence[int] = True
) -> Statistics:
    """The statistics of a tensor product averaged over the rotations of its 2D blocks, and over
    time reversal in its 1D blocks where asked. Implements M-RED-CONJUGATION ("Tensor products").

    ``stats`` is the result of ``spec_apply_tensor_prod``, normalised or not, with its ``"J"``,
    ``"L"`` and, with ``covering=True``, ``"full_turn"``; ``iso`` is read by
    ``spec_iso_blocks_tensor_prod``.

    Write the orientation of each filter over the full turn: m_a in 0 … 2 L_a - 1 for a 2D
    block, 0 or 1 for a 1D block. Half a turn in every block at a wavelet scale gives the
    conjugate filter: the conjugate coefficient for the last filter, the same one for a first
    filter. So every orientation over the full turn is read on the full grids, though one block
    holds only half of its own. The reduced value is the mean over every combination of turns of
    the averaged blocks, a turn acting on all the filters of the coefficient at once.

    The averaged blocks lose the orientation axis of the first filter; the axes of the other
    filters hold there their difference with it. S1 and S2 have the axes of the other blocks
    alone; S3 is ``[c1, c2, *j2, *j3, *l2, *l3]`` and S4
    ``[c1, c2, *j1, *j2, *j3, *l1, *l2, *l3]``, with l2 of S3 and l1 of S4 in the other blocks
    alone. A filter at the low-pass scale of a block has the index 0 there. The arrays are real
    when every block is averaged, complex otherwise.

    A product of one block has the ``iso`` of its geometry (``common.spec_iso_conjugation``): the
    real parts in 2D, the statistics of L = 1 in 1D.
    """
    blocks = _check_blocks(blocks)
    averaged = spec_iso_blocks_tensor_prod(blocks, iso)
    if _of_one_block(blocks, iso):
        return common.spec_iso_conjugation(stats, rotation=blocks == (2,))
    if not averaged:
        return dict(stats)
    return _iso_average(stats, blocks, averaged)


def spec_canonical_sets_iso_tensor_prod(
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    iso: bool | Sequence[int] = True,
    n_channels: int = 1,
    cross_matrix: Any = None,
    full_turn: Sequence[bool] | None = None,
) -> dict[str, dict[str, Array]]:
    """The canonical set of the statistics that ``spec_iso_tensor_prod`` returns, entry by entry,
    without the batch axis. Implements M-RED-CONJUGATION ("Tensor products", "Canonical set").

    For each family, the arrays ``"exists"``, ``"kept"``, ``"source"``, ``"conjugated"`` and
    ``"real"`` of ``common.spec_canonical_sets``, on the reduced grid. Two entries are in one
    group when a chain of these identities links them:

    1. half a turn of one filter in every block where it is a wavelet: a copy for a first
       filter, a conjugate for the last one;
    2. S4 at j₁ = j₂ is Hermitian: its two channels and its two first filters exchanged give the
       conjugate;
    3. a last filter with no wavelet is real: the entry is its own conjugate; so is an auto S1
       or S2.

    After each, the averaged blocks are turned back so that the first filter is at 0, which
    changes no reduced value. A group keeps its first entry in the row-major order; an entry that
    is its own conjugate is real. A product of one block has the set of its geometry
    (``common.spec_canonical_sets_reduced``), with its two more arrays, ``"negated"`` and
    ``"imaginary"``, False everywhere after ``iso``.
    """
    blocks = _check_blocks(blocks)
    averaged = spec_iso_blocks_tensor_prod(blocks, iso)
    if _of_one_block(blocks, iso):
        return common.spec_canonical_sets_reduced(
            int(J[0]), int(L[0]), blocks == (2,), n_channels, cross_matrix, iso=True
        )
    return _iso_sets(blocks, J, L, averaged, n_channels, cross_matrix, full_turn)


def _iso_sets(
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    averaged: Sequence[int],
    n_channels: int,
    cross_matrix: Any,
    full_turn: Sequence[bool] | None,
) -> dict[str, dict[str, Array]]:
    """``spec_canonical_sets_iso_tensor_prod`` for the blocks ``averaged``, whatever their
    number."""
    n_orient, turn = _turns(blocks, L, full_turn, averaged)
    n_blocks = len(blocks)
    pairs = common._channel_pairs(cross_matrix, n_channels)
    kept_axes = [n_orient[a] for a in range(n_blocks) if a not in averaged]

    def turned_back(
        group: tuple[Scale, ...], filters: list[Scale], conjugated: bool
    ) -> tuple[tuple[Scale, ...], bool]:
        # The entry of the reduced grid that equals the one of these orientations, and whether it
        # is its conjugate.
        m = list(filters)
        others = [0 if a in averaged else m[0][a] for a in range(n_blocks)]
        if not all(m_a < n for m_a, n in zip(others, n_orient, strict=True)):
            m[0] = _conjugate_filter(group[0], m[0], J, turn)
            conjugated ^= len(m) == 1
        origin = [m[0][a] if a in averaged else 0 for a in range(n_blocks)]
        for i, j in enumerate(group):
            m[i] = tuple(
                (m[i][a] - origin[a]) % turn[a] if j[a] < J[a] else m[i][a] for a in range(n_blocks)
            )
            if i > 0:
                m[i], other = _computed_filter(j, m[i], J, n_orient, turn)
                conjugated ^= other and i == len(m) - 1
        return tuple(m), conjugated

    def partners(family: str, group: tuple[Scale, ...], entry: Entry) -> list[tuple[Entry, bool]]:
        c1, c2, filters = entry
        last = len(filters) - 1
        found = []
        for i, j in enumerate(group):
            m = list(filters)
            m[i] = _conjugate_filter(j, m[i], J, turn)
            back, conjugated = turned_back(group, m, i == last)
            found.append(((c1, c2, back), conjugated))
        if family == "S4" and group[0] == group[1]:
            back, conjugated = turned_back(group, [filters[1], filters[0], filters[2]], True)
            found.append(((c2, c1, back), conjugated))
        # A last filter with no wavelet is its own conjugate: the loop above gives it.
        if last == 0 and c1 == c2:
            found.append((entry, True))
        return found

    sets: dict[str, dict[str, Array]] = {}
    for family, n_filters in common.N_SCALE_AXES.items():
        shape = (
            *(n_channels,) * 2,
            *[n + 1 for n in J] * n_filters,
            *kept_axes,
            *n_orient * (n_filters - 1),
        )
        out = {key: np.zeros(shape, dtype=bool) for key in ("exists", "kept", "conjugated", "real")}
        out["source"] = np.full(shape, -1, dtype=np.int64)
        channels = [
            (c1, c2)
            for c1, c2 in np.ndindex(n_channels, n_channels)
            if pairs[min(c1, c2), max(c1, c2)] and (c1 <= c2 or n_filters > 1)  # M-CHAN
        ]
        for group in _scale_groups(family, J):
            position = {
                (c1, c2, filters): (c1, c2, *itertools.chain(*group), *index)
                for c1, c2 in channels
                for index, filters in _reduced_orientations(group, J, n_orient, averaged)
            }
            seen: set[Entry] = set()
            for start in position:  # the row-major order of the reduced grid
                if start in seen:
                    continue
                # For each entry of the group, whether it is a copy of ``start``, its conjugate,
                # or both.
                ways: dict[Entry, set[bool]] = {start: {False}}
                queue = [(start, False)]
                while queue:
                    entry, conjugated = queue.pop()
                    for other, conj in partners(family, group, entry):
                        if conjugated ^ conj not in ways.setdefault(other, set()):
                            ways[other].add(conjugated ^ conj)
                            queue.append((other, conjugated ^ conj))
                seen.update(ways)
                for entry, how in ways.items():
                    at = position[entry]
                    out["exists"][at] = True
                    out["kept"][at] = entry == start
                    out["source"][at] = np.ravel_multi_index(position[start], shape)
                    out["real"][at] = len(how) == 2
                    out["conjugated"][at] = how == {True}
        sets[family] = out
    return sets


def spec_canonical_counts_iso_tensor_prod(
    blocks: Sequence[int],
    J: Sequence[int],  # noqa: N803
    L: Sequence[int],  # noqa: N803
    iso: bool | Sequence[int] = True,
    full_turn: Sequence[bool] | None = None,
) -> dict[str, dict[str, dict[str, int]]]:
    """The numbers of canonical entries of S1 to S4 after ``iso``, and of the reals they give to
    the vector, from the closed forms, without building a grid. Implements M-RED-CONJUGATION
    ("Tensor products", "Counts").

    ``counts[pair][family]`` with ``"kept"`` and ``"floats"``, for ``pair`` ``"auto"`` (one
    channel) or ``"cross"`` (one pair c₁ < c₂, both channel orders together), as
    ``common.spec_canonical_counts``. ``mean`` and ``var`` add one real each per channel.
    """
    blocks = _check_blocks(blocks)
    averaged = set(spec_iso_blocks_tensor_prod(blocks, iso))
    n_orient, turn = _turns(blocks, L, full_turn, sorted(averaged))
    counts = {
        pair: {family: {"kept": 0, "floats": 0} for family in common.SCATTERING}
        for pair in ("auto", "cross")
    }

    def wavelets(j: Scale) -> set[int]:
        return {a for a in range(len(blocks)) if j[a] < J[a]}

    def r(j: Scale) -> int:  # the filters of the scale j, a filter and its conjugate being one
        blocks_j = wavelets(j)
        paired = bool(blocks_j) and all(n_orient[a] == turn[a] for a in blocks_j)
        return math.prod(n_orient[a] for a in blocks_j) // (2 if paired else 1)

    def add(pair: str, family: str, kept: int, floats: int) -> None:
        counts[pair][family]["kept"] += kept
        counts[pair][family]["floats"] += floats

    for family in common.SCATTERING:
        for group in _scale_groups(family, J):
            first, last = wavelets(group[0]), wavelets(group[-1])
            n_turns = math.prod(turn[a] for a in averaged & first)
            all_averaged = first <= averaged
            real = all_averaged or not last
            product = math.prod(r(j) for j in group)
            # Half a turn in every block changes no entry when all the wavelets are averaged.
            n = product * (2 if all_averaged and first else 1) // n_turns
            floats = n if real else 2 * n
            if family in ("S1", "S2"):
                add("auto", family, n, n)
                add("cross", family, n, floats)
            elif family == "S3" or group[0] != group[1]:
                add("auto", family, n, floats)
                add("cross", family, 2 * n, 2 * floats)
            else:
                add("cross", family, n, floats)
                # The turns g for which exchanging the first filters, then turning by g, leaves
                # some entries unchanged: r(j₁) r(j₃) of them for each.
                half = 2 ** len((averaged & first) - last)  # 0 or half a turn in each block
                conjugating = half if last and last <= averaged else 0
                n_fixing = half + conjugating
                if first and not last and all_averaged and all(turn[a] % 4 == 0 for a in first):
                    n_fixing += 2 ** len(first)  # a quarter of a turn, or three, in each block
                fixed = r(group[0]) * r(group[-1])
                kept = (n + fixed * n_fixing // n_turns) // 2
                if not real:
                    floats = (product + fixed * conjugating) // n_turns
                add("auto", family, kept, kept if real else floats)
    return counts
