"""Static masks and reweighting maps (maths.md M-DOWN-MASK-LINEAR, M-MASK; M-MASK-HEALPIX for
HEALPix; M-DOWN-MASK on tensor products).

Built once, in NumPy float64, when an operator is built, from the full-resolution mask of the
data; never traced, never differentiated (tag N of reference, §9.4). The static part of the
wavelet operator (``estel.wavelets._operator``), which the ``STPlan`` holds, keeps the result
and casts it to the operator's dtype; nothing else reads this module (reference, §2.3, §2.4).

1D, 2D and HEALPix data (:class:`MaskMaps`; LF52): the missing fraction of a map goes down the
levels with no threshold between the steps, and one threshold, applied once, 0.33 in 2D and on
HEALPix data and 0.5 in 1D, decides the invalid pixels of a level (M-DOWN-MASK-LINEAR). STL's
``_build_reweighting_maps_and_scattering_layer_masks`` (`master` ``8eaf769`` for 2D, `2D+1D`
``8f51143`` for 1D), which 1.0.0 reproduced, thresholds the mask at every step: the two agree at
level 0 and after one step (``tests/parity/test_masks.py``). ESTEL builds the maps of the
data's ``pbc`` only, where STL builds those of both padding modes; and where STL stores NaN in a
reweighting map to mark an invalid pixel, ESTEL stores a boolean mask and a reweighting of 0
there (maths.md OP-27).

Each downsampling step correlates with the smoothing kernel ``s``, the anti-aliasing filter of the
downsampling (maths.md M-SMOOTH-2D, M-SMOOTH-1D), passed in; the wavelet footprint E is a box
of the kernel size K on every spatial axis.

A tensor product (:class:`MaskMapsTensorProd`; maths.md M-MASK-TENSORPROD) keeps the rule of
1.0.0, a threshold at every step (M-DOWN-MASK) with τ = 0.33 for a 2D block and 0.5 for a 1D block
(:data:`NAN_THRESHOLDS_TENSOR_PROD`), until LF92 settles its own. Its steps act
along the axes of one block at a time, on the product grid: the mask of a map depends on the
whole sequence of downsamplings and convolutions it went through, block after block, so its maps
are built per history, on demand, by the plan of the loop.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

BoolMap = NDArray[np.bool_]
RealMap = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class MaskMaps:
    """The static maps of one mask, for the levels of the scales given and one padding mode.

    Named as in maths.md M-NOT: ``d`` is a resolution level (the field downsampled ``d``
    times), ``j`` the scale of a first convolution, ``j2 ≤ j3`` the scales of the two
    convolutions of the second layer. The convolution at scale ``j`` happens at the level of
    that scale, ``scale_levels[j]`` (d = j in 1.0.0). Invalid pixels are True. With one mask per
    batch element, every map has the batch axis first (:func:`stack_mask_maps`).
    """

    pbc: bool
    """Cartesian data: the padding mode of the maps, periodic or not. HEALPix: no padding is
    involved; whether the data are a full sky, ``DataHealpix.pbc``."""
    full_res: BoolMap
    """m⁽⁰⁾, the full-resolution mask."""
    smooth_invalid: Mapping[int, BoolMap]
    """For ``d`` in 1 … max(scale_levels): the invalid pixels of the field downsampled to level
    ``d`` (layer 0 of M-MASK)."""
    smooth_reweight: Mapping[int, RealMap]
    """For the same ``d``: 1 / (1 - f), f the missing fraction of the field at level ``d``, by
    which its numerator there is multiplied (M-DOWN-MASK-LINEAR), 0 at invalid pixels."""
    wav_invalid: Mapping[tuple[int, int], BoolMap]
    """For ``(d, j)``, ``d`` above the level of scale ``j``: the invalid pixels of first-layer
    data convolved at scale ``j``, then downsampled to level ``d``."""
    wav_reweight: Mapping[tuple[int, int], RealMap]
    """For ``(d, j)``, ``d`` above the level of scale ``j``: 1 / (1 - f) at level ``d`` of
    first-layer data convolved at scale ``j``, f the fraction of the chain that starts from its
    layer-1 mask, 0 at invalid pixels."""
    layer1: Mapping[int, BoolMap]
    """For each scale ``j``: the invalid pixels of data convolved once at scale ``j``, at the
    level of that scale (layer 1 of M-MASK)."""
    layer2: Mapping[tuple[int, int], BoolMap]
    """For ``(j3, j2)``, ``j2 ≤ j3``: the invalid pixels of data convolved at scale ``j2``,
    brought to the level of scale ``j3`` and convolved again at ``j3`` (layer 2 of M-MASK)."""
    lowpass_invalid: Mapping[tuple[int, ...], BoolMap] = field(default_factory=dict)
    """The invalid outputs of the low-pass filter Φ (M-LOWPASS, "With a mask"), at its level, for
    each map it is applied to, keyed by what was applied to that map before: ``()``, the field;
    ``(j,)``, j < J, the modulus of scale ``j`` brought to that level; ``(J,)``, the modulus of the
    low-pass map, whose invalid pixels are those of ``()``. Empty for data without the low-pass
    scale."""
    lowpass_reweight: Mapping[tuple[int, ...], RealMap] = field(default_factory=dict)
    """For the same keys: 1 / (1 - f) after Φ, the last step of the chain of that map, 0 at
    invalid pixels."""


def _pad(a: RealMap, widths: Sequence[tuple[int, int]], pbc: bool) -> RealMap:
    """Pad every axis of ``a``: circular if ``pbc``, replicate otherwise (M-CONV)."""
    if pbc:
        for (before, after), n in zip(widths, a.shape, strict=True):
            if max(before, after) > n:
                raise ValueError(
                    f"circular padding by {(before, after)} wraps more than once around an axis "
                    f"of length {n}: the data are too small for this number of levels. Use "
                    "fewer levels (a smaller J) or larger data."
                )
    return np.pad(a, list(widths), mode="wrap" if pbc else "edge")


def _correlate(
    a: RealMap, kernel: RealMap, stride: int, axes: Sequence[int] | None = None
) -> RealMap:
    """Valid correlation of ``a`` with ``kernel`` along ``axes`` (every axis by default), at
    ``stride`` along them (M-CONV); the other axes are carried through."""
    along = tuple(range(a.ndim)) if axes is None else tuple(axes)
    windows = np.lib.stride_tricks.sliding_window_view(a, kernel.shape, axis=along)
    steps = tuple(slice(None, None, stride if i in along else 1) for i in range(a.ndim))
    tail = tuple(range(a.ndim, a.ndim + len(along)))
    return np.tensordot(windows[steps], kernel, axes=(tail, tuple(range(kernel.ndim))))


def _widths(
    shape: Sequence[int], axes: Sequence[int] | None, per_axis: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    """The padding of every axis of a map of shape ``shape``: ``per_axis`` along ``axes`` (every
    axis by default), none along the others."""
    along = tuple(range(len(shape))) if axes is None else tuple(axes)
    found = dict(zip(along, per_axis, strict=True))
    return [found.get(i, (0, 0)) for i in range(len(shape))]


def downsample_step_cartesian(
    a: RealMap,
    s: RealMap,
    pbc: bool,
    axes: Sequence[int] | None = None,
    *,
    decimate: bool = True,
) -> RealMap:
    """One downsampling step (M-DOWN) along ``axes`` (every axis by default; the axes of one
    block of a tensor product, M-NOT-TENSORPROD): pad by ``(K-1)//2`` before and ``K//2`` after
    each of them, correlate with ``s``, keep one pixel in two, or every pixel with
    ``decimate=False`` (the low-pass filter Φ, M-LOWPASS). ``s`` has one axis per axis of
    ``axes``."""
    along = tuple(range(a.ndim)) if axes is None else tuple(axes)
    if s.ndim != len(along):
        raise ValueError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            f"the smoothing kernel has {s.ndim} axes but the map has {len(along)} along which "
            "it is downsampled: pass the smoothing kernel of the geometry, "
            "smoothing_kernel_cartesian(ndim) (maths.md M-SMOOTH-2D, M-SMOOTH-1D)."
        )
    odd = [a.shape[i] for i in along if a.shape[i] % 2]
    if decimate and odd:
        raise ValueError(
            f"cannot downsample a map of shape {a.shape}: every axis must be even at each "
            "level, so the sizes must be divisible by 2^(J-1) (maths.md M-DATA-2D, OP-8)."
        )
    widths = _widths(a.shape, along, [((k - 1) // 2, k // 2) for k in s.shape])
    return _correlate(_pad(a, widths, pbc), s, stride=2 if decimate else 1, axes=along)


def propagate_mask_conv_cartesian(
    mask: BoolMap, footprint: Sequence[int], pbc: bool, axes: Sequence[int] | None = None
) -> BoolMap:
    """The invalid outputs of a convolution (M-MASK) along ``axes`` (every axis by default; the
    axes of one block of a tensor product, the Δ_a of M-MASK-TENSORPROD): an output is invalid
    when the kernel footprint, a box of shape ``footprint`` along those axes centred on it,
    touches an invalid input.

    The mask is padded by ``⌊K/2⌋`` on each side of those axes like the data (circular if
    ``pbc``, replicate otherwise), then correlated with the box: (E ⋆ m) > 0.
    """
    box = np.ones(tuple(footprint), dtype=np.float64)
    widths = _widths(mask.shape, axes, [(k // 2, k // 2) for k in footprint])
    padded = _pad(mask.astype(np.float64), widths, pbc)
    return _correlate(padded, box, stride=1, axes=axes) > 0.0


REWEIGHT_FLOOR = 1e-8
"""The floor of 1 - f in the reweighting maps (maths.md M-MASK-HEALPIX). It never acts: a valid
pixel has f ≤ τ < 1, so 1 - f ≥ 1 - τ (0.5 or more for every geometry of 1.0.0); it is kept so
that the rule of M-MASK-HEALPIX is written once, and it changes no Cartesian or HEALPix value."""

SUPPORT_THRESHOLD_HEALPIX = 1e-12
"""Above it, the support of a HEALPix pixel touches an invalid pixel (maths.md M-MASK-HEALPIX); and
an interpolation weight below it counts as absent in the stencils of a partial sky (M-CONV-HEALPIX,
OP-110; ``estel.wavelets._tables_healpix``): one threshold, defined here."""


def _threshold(fraction: RealMap, threshold: float) -> tuple[BoolMap, RealMap]:
    """The invalid pixels (f > τ, as STL's ``f <= τ`` test fails) and the reweighting
    1 / (1 - f), 1 - f floored at :data:`REWEIGHT_FLOOR`, 0 at invalid pixels (M-DOWN-MASK,
    M-DOWN-MASK-LINEAR, M-MASK-HEALPIX)."""
    invalid = ~(fraction <= threshold)
    kept = np.maximum(1.0 - np.where(invalid, 0.0, fraction), REWEIGHT_FLOOR)
    return invalid, np.where(invalid, 0.0, 1.0 / kept)


def _as_real(mask: BoolMap) -> RealMap:
    """A mask as a 0/1 float64 map."""
    return mask.astype(np.float64)


def build_mask_maps_cartesian(
    mask: BoolMap,
    scale_levels: Sequence[int],
    s: RealMap,
    kernel_size: int,
    threshold: float,
    pbc: bool,
    lowpass: bool = False,
) -> MaskMaps:
    """The static maps of ``mask`` for the scales of ``scale_levels`` (M-DOWN-MASK-LINEAR, M-MASK),
    on Cartesian data: :func:`build_mask_maps_with` with the box footprint of the wavelets and the
    smoothing step; with ``lowpass``, those of the low-pass filter too (M-LOWPASS).

    ``mask`` is the full-resolution mask (True = missing), with one axis per spatial axis;
    ``scale_levels`` gives, for each scale ``j``, the level at which it is computed, the
    ``scale_levels`` of the wavelet plan (``(0, 1, …, J-1)`` in 1.0.0), and the maps cover the
    levels 0 … ``max(scale_levels)``; ``s`` the smoothing kernel of the geometry, summing to 1;
    ``kernel_size`` the wavelet support K; ``threshold`` τ, that of the geometry
    (``Data._nan_threshold``; M-DOWN-MASK-LINEAR); ``pbc`` the padding mode.
    """
    s = np.asarray(s, dtype=np.float64)
    if not np.isclose(s.sum(), 1.0):
        raise ValueError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            f"the smoothing kernel sums to {s.sum()}, not 1: pass the smoothing kernel of the "
            "geometry, smoothing_kernel_cartesian(ndim) (maths.md M-SMOOTH-2D, M-SMOOTH-1D)."
        )
    footprint = (kernel_size,) * np.ndim(mask)
    return build_mask_maps_with(
        mask,
        scale_levels,
        support=lambda d, invalid: propagate_mask_conv_cartesian(invalid, footprint, pbc),
        decimate=lambda d, values: downsample_step_cartesian(values, s, pbc),
        threshold=threshold,
        pbc=pbc,
        phi=(lambda values: downsample_step_cartesian(values, s, pbc, decimate=False))
        if lowpass
        else None,
    )


def build_mask_maps_with(
    mask: BoolMap,
    scale_levels: Sequence[int],
    support: Callable[[int, BoolMap], BoolMap],
    decimate: Callable[[int, RealMap], RealMap],
    threshold: float,
    pbc: bool,
    phi: Callable[[RealMap], RealMap] | None = None,
) -> MaskMaps:
    """The static maps of ``mask`` for the scales of ``scale_levels`` (M-DOWN-MASK-LINEAR, M-MASK,
    M-MASK-HEALPIX), each map on the pixels of its level, for any geometry.

    ``support(d, invalid)``: the invalid outputs of a convolution at level ``d`` of data whose
    invalid pixels are ``invalid`` (Cartesian: the box footprint touches one, M-MASK; HEALPix: the
    support test of M-MASK-HEALPIX); ``decimate(d, a)``: one downsampling step of the map ``a`` from
    level ``d`` to ``d + 1`` (M-DOWN, M-DOWN-HEALPIX), applied to a missing fraction: that of a
    chain starts as a 0/1 map, the mask of the data or a layer-1 mask, and goes down the levels as
    it is, with no threshold between the steps (M-DOWN-MASK-LINEAR). A pixel of a level is invalid
    where the fraction there exceeds ``threshold``. ``phi(a)``, for the data with the low-pass
    scale: Φ of the map ``a`` at the level of the last scale (M-LOWPASS), one more step of each
    chain. ``pbc`` goes to :attr:`MaskMaps.pbc`. The maps are computed level by level, every
    convolution of a level together, so that a geometry whose tables are large needs those of one
    level at a time.
    """
    m0 = np.asarray(mask, dtype=bool)
    scale_levels = tuple(int(d) for d in scale_levels)
    if not scale_levels:
        raise ValueError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            "scale_levels=(): there is at least one scale, so at least one level (J ≥ 1). Pass "
            "the scale_levels of the wavelet plan, the level of each scale: (0, 1, …, J-1) for "
            "J scales in 1.0.0."
        )
    n_scale_levels = max(scale_levels) + 1

    # Layer 0: the missing fraction of the field at each level, the 0/1 mask of the data brought
    # down with no threshold between the steps (M-DOWN-MASK-LINEAR), and the invalid pixels there.
    fractions = [_as_real(m0)]
    for d in range(1, n_scale_levels):
        fractions.append(decimate(d - 1, fractions[-1]))
    smooth = [(m0, np.ones(m0.shape)), *(_threshold(f, threshold) for f in fractions[1:])]

    layer1: dict[int, BoolMap] = {}
    # The missing fractions of first-layer data at the current level, per scale: a chain that
    # starts from the layer-1 mask of the scale, 0 or 1.
    chains: dict[int, RealMap] = {}
    wav: dict[tuple[int, int], tuple[BoolMap, RealMap]] = {}
    layer2: dict[tuple[int, int], BoolMap] = {}
    for d in range(n_scale_levels):
        # First-layer data of the scales of earlier levels, brought one step down to level d.
        chains = {j: decimate(d - 1, fraction) for j, fraction in chains.items()}
        wav = {**wav, **{(d, j): _threshold(f, threshold) for j, f in chains.items()}}
        # Every convolution at level d: layer 1 of its scales, then layer 2 of the scales j3
        # there, of data convolved at j2 ≤ j3 and brought to level d.
        layer1 = {
            **layer1,
            **{j: support(d, smooth[d][0]) for j, level in enumerate(scale_levels) if level == d},
        }
        layer2 = {
            **layer2,
            **{
                (j3, j2): support(d, layer1[j2] if scale_levels[j2] == d else wav[(d, j2)][0])
                for j3, level3 in enumerate(scale_levels)
                if level3 == d
                for j2 in range(j3 + 1)
            },
        }
        chains = {
            **chains,
            **{j: _as_real(layer1[j]) for j, level in enumerate(scale_levels) if level == d},
        }

    # The low-pass filter at the level of the last scale, one more step of each chain with one
    # threshold after it: on the field and on the modulus of every scale; then on the modulus of
    # the low-pass map itself, a new chain from its invalid pixels.
    lowpass: dict[tuple[int, ...], tuple[BoolMap, RealMap]] = {}
    if phi is not None:
        before: dict[tuple[int, ...], RealMap] = {
            (): fractions[-1],
            **{(j,): fraction for j, fraction in chains.items()},
        }
        lowpass = {h: _threshold(phi(f), threshold) for h, f in before.items()}
        of_lowpass = _as_real(lowpass[()][0])
        lowpass = {**lowpass, (len(scale_levels),): _threshold(phi(of_lowpass), threshold)}

    return MaskMaps(
        pbc=pbc,
        full_res=m0,
        smooth_invalid={d: smooth[d][0] for d in range(1, n_scale_levels)},
        smooth_reweight={d: smooth[d][1] for d in range(1, n_scale_levels)},
        wav_invalid={key: value[0] for key, value in wav.items()},
        wav_reweight={key: value[1] for key, value in wav.items()},
        layer1=layer1,
        layer2=layer2,
        lowpass_invalid={history: value[0] for history, value in lowpass.items()},
        lowpass_reweight={history: value[1] for history, value in lowpass.items()},
    )


def stack_mask_maps(maps: Sequence[MaskMaps]) -> MaskMaps:
    """The maps of a batch with one mask per element (maths.md M-MASK-BATCH) from those of each
    element, which are for the same levels, scales and padding: each map ``(Nb, *level)``, the
    batch axis first."""
    first = maps[0]

    def stacked(name: str) -> dict[Any, NDArray[Any]]:
        return {
            key: np.stack([getattr(m, name)[key] for m in maps]) for key in getattr(first, name)
        }

    return MaskMaps(
        pbc=first.pbc,
        full_res=np.stack([m.full_res for m in maps]),
        smooth_invalid=stacked("smooth_invalid"),
        smooth_reweight=stacked("smooth_reweight"),
        wav_invalid=stacked("wav_invalid"),
        wav_reweight=stacked("wav_reweight"),
        layer1=stacked("layer1"),
        layer2=stacked("layer2"),
        lowpass_invalid=stacked("lowpass_invalid"),
        lowpass_reweight=stacked("lowpass_reweight"),
    )


# ---------------------------------------------------------------------- tensor products

NAN_THRESHOLDS_TENSOR_PROD = {2: 0.33, 1: 0.5}
"""τ_a of a block of a tensor product, by its number of axes (maths.md M-DOWN-MASK, M-SMOOTH-1D,
M-MASK-TENSORPROD): the thresholds of 1.0.0, applied at every step, where 1D, 2D and HEALPix data
apply theirs once (M-DOWN-MASK-LINEAR). No margin is needed at 0.5: every step starts from a 0/1
map, on which a tie is exact in every order of the additions."""

HistoryTensorProd = tuple[tuple[str, int], ...]
"""The history of a map of a tensor product: the steps it went through, in order, each
``("down", a)``, one downsampling along block a, ``("phi", a)``, the low-pass filter of block a,
a downsampling without its stride (maths.md M-LOWPASS), or ``("conv", a)``, one convolution along
block a (maths.md M-MASK-TENSORPROD, "Order"); ``()`` for the field."""


@dataclass(frozen=True, eq=False)
class BlockMaskRulesCartesianTensorProd:
    """What the masks of a tensor product read of one of its Cartesian blocks (maths.md
    M-MASK-TENSORPROD, "Notation"): its axes in the spatial shape, its smoothing kernel s_a, the
    footprint E_a of its wavelets, its threshold τ_a and its padding."""

    axes: tuple[int, ...]
    """The axes of the block in the spatial shape (0 for the first spatial axis)."""
    kernel: RealMap
    """s_a, the smoothing kernel of the block, one axis per axis of the block."""
    footprint: tuple[int, ...]
    """E_a, the box of K ones on each axis of the block."""
    threshold: float
    """τ_a: 0.33 for a 2D block, 0.5 for a 1D block (M-DOWN-MASK, M-SMOOTH-1D)."""
    pbc: bool
    """Whether the block is periodic: circular padding, else replicate."""


class MaskMapsTensorProd:
    """The static masks and reweighting maps of the product grid of a tensor product (maths.md
    M-MASK-TENSORPROD), built on demand for the histories the loop asks for, once each, in NumPy
    float64, when the plan of the loop is built.

    - :meth:`invalid`: the mask of a map with a given history, a boolean map of the product grid
      at its level, True where invalid: m⁽⁰⁾ for the field, then, step by step, T_a m, true
      where D_a m > τ_a, for a downsampling along block a (a pixel with D_a m = τ_a is valid,
      OP-12), and Δ_a m, true where E_a ⋆_a m > 0, for a convolution along block a, the mask
      padded along block a as the data.
    - :meth:`step`: the maps of one downsampling along block a of a map with a given history:
      its valid input pixels and the reweighting 1/(1 - f), f = D_a m, of its output, 0 at the
      invalid outputs (M-DOWN-MASK).

    A step along a block depends on the coordinates of every block, so every map has the spatial
    shape of its level. Without the order of the blocks, which the history holds, the thresholds
    would not define the masks (the entry, "Order")."""

    def __init__(self, mask: BoolMap, blocks: Sequence[BlockMaskRulesCartesianTensorProd]) -> None:
        self._mask = np.asarray(mask, dtype=bool)
        self._blocks = tuple(blocks)
        self.invalid: Callable[[HistoryTensorProd], BoolMap] = functools.cache(self._invalid)
        self._down: Callable[[HistoryTensorProd, int], tuple[BoolMap, RealMap]] = functools.cache(
            self._down_of
        )
        self._phi: Callable[[HistoryTensorProd, int], tuple[BoolMap, RealMap]] = functools.cache(
            self._phi_of
        )

    def step(self, history: HistoryTensorProd, block: int) -> tuple[BoolMap, RealMap]:
        """The valid input pixels of one downsampling along ``block`` of a map with the history
        ``history``, of the spatial shape of its level, and the reweighting of its output, of
        the spatial shape of the next level along that block (M-DOWN-MASK)."""
        return ~self.invalid(history), self._down(history, block)[1]

    def phi_step(self, history: HistoryTensorProd, block: int) -> tuple[BoolMap, RealMap]:
        """The maps of the low-pass filter Φ⁽ᵃ⁾ along ``block`` of a map with the history
        ``history``, as :meth:`step` gives them for a downsampling: a step of M-DOWN-MASK without
        its stride, whose output keeps the spatial shape of its level (maths.md M-LOWPASS, "With
        a mask")."""
        return ~self.invalid(history), self._phi(history, block)[1]

    def _invalid(self, history: HistoryTensorProd) -> BoolMap:
        if not history:
            return self._mask
        kind, a = history[-1]
        before = history[:-1]
        if kind == "down":
            return self._down(before, a)[0]
        if kind == "phi":
            return self._phi(before, a)[0]
        if kind == "conv":
            rules = self._blocks[a]
            return propagate_mask_conv_cartesian(
                self.invalid(before), rules.footprint, rules.pbc, rules.axes
            )
        raise ValueError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            f"a step of the history of a map of a tensor product is {history[-1]!r}: pass "
            '("down", a), ("phi", a) or ("conv", a) (maths.md M-MASK-TENSORPROD).'
        )

    def _down_of(self, history: HistoryTensorProd, a: int) -> tuple[BoolMap, RealMap]:
        rules = self._blocks[a]
        fraction = downsample_step_cartesian(
            _as_real(self.invalid(history)), rules.kernel, rules.pbc, rules.axes
        )
        return _threshold(fraction, rules.threshold)

    def _phi_of(self, history: HistoryTensorProd, a: int) -> tuple[BoolMap, RealMap]:
        rules = self._blocks[a]
        fraction = downsample_step_cartesian(
            _as_real(self.invalid(history)), rules.kernel, rules.pbc, rules.axes, decimate=False
        )
        return _threshold(fraction, rules.threshold)
