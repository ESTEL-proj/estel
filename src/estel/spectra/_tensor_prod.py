"""The bricks of the power spectrum of a tensor product of Cartesian blocks: its plan, the bins of
its blocks, its filters and the four estimators (maths.md §3.13, M-PS-TENSORPROD; §1.19, M-PS-FREQ;
task LF10).

**The bins** are read per block: block a has those of its own geometry on its own sizes
(``_bins.log_gaussian_bins_cartesian``), and, in a product of two blocks or more, one more, the
low-pass bin W_φ, at index 0 (:class:`SpectrumBlockTensorProd`). A joint bin b = (b_0, …, b_{B-1})
has the window W_b(**k**) = ∏_a W⁽ᵃ⁾_{b_a}(f_a), but at the zero mode, which is left out.

**Nothing is built per joint bin.** The windows are products over the blocks, so every sum over the
modes or the pixels is taken block by block, and no table holds every joint bin at every mode:

* ``fft`` (:func:`estimate_fft_tensor_prod`): the periodogram of each pair is multiplied by the
  windows of one block after the other, one matrix product per block;
* the band estimators (:func:`estimate_bands_tensor_prod`): the field is filtered along block 0,
  then along block 1, and so on, each result kept for the joint bins that start with the same
  bins, as the scattering loop of a tensor product does. The bins of the last block are computed
  together. An inverse FFT along the last block closes the real FFT over every spatial axis.

The zero mode is set to 0 in the Fourier transform of the field, once: it has the weight 0 in every
joint bin, by the low-pass bin of every block for b = (0, …, 0), and by the window of a bin that is
not a low-pass one, null there, for any other.

Written on the L0 primitives, functional and out of place, differentiable to the second order;
every table is static, built in NumPy with the plan.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from .._config import FloatDType
from ..backend._protocol import Backend
from ..data._base import Data
from ..data._static import read_only
from ._bins import SpectrumBinsCartesian, borders_cartesian, log_gaussian_bins_cartesian
from ._estimators import (
    _COMPLEX,
    _axes_cartesian,
    _filled_cartesian,
    build_spectrum_plan_cartesian,
    choose_estimator,
)

LOWPASS_HALF_MAX_TENSOR_PROD = math.sqrt(2.0 * math.log(2.0))
"""h, with exp(-h²/2) = 1/2: the low-pass bin of a block is 1/2 where its first bin is 1/2 on its
low-frequency side (maths.md §3.13, "The low-pass bin of a block")."""

_CROPPING = ("pbc_mask", "pbc_nan_mask")
"""The estimators that crop the borders of the blocks."""


# ---------------------------------------------------------------------- the bins of a block


@dataclass(frozen=True, eq=False)
class SpectrumBlockTensorProd:
    """The bins of one block of a tensor product, its low-pass bin first where it has one
    (maths.md §3.13, "Bins of a block", "The low-pass bin of a block"): n'_a bins, n_b + 1 or n_b.
    Built by :func:`block_bins_tensor_prod`, cached; float64, read-only."""

    bins: SpectrumBinsCartesian
    """The n_b bins of the geometry of the block, on its sizes."""
    log_sigma: float | None
    """ln sigma, the width of the low-pass bin in cycles per pixel, or ``None`` without one."""
    norm_nonzero: NDArray[np.float64]
    """``(n'_a,)``: the sum of the window of each bin over the modes of the block but the zero
    mode: Z_φ - 1 for the low-pass bin, Z_b for the others, whose window is null at 0."""
    centers: NDArray[np.float64]
    """``(n'_a,)``: the centres in cycles per pixel, 0 for the low-pass bin."""
    borders: NDArray[np.int64]
    """``(n'_a,)``: the border of each bin in pixels, by the rule of the block."""

    @property
    def n_bins(self) -> int:
        """n'_a."""
        return int(self.centers.shape[0])

    @property
    def norm(self) -> NDArray[np.float64]:
        """``(n'_a,)``: Z_b, the sum of each window over every mode of the block."""
        if self.log_sigma is None:
            return self.norm_nonzero
        first = np.arange(self.n_bins) == 0  # W_φ(0) = 1
        found: NDArray[np.float64] = self.norm_nonzero + first
        return found

    def windows(self) -> NDArray[np.float64]:
        """``(n'_a, *half)``: the window of each bin at each mode of the half plane of the block
        (``SpectrumBinsCartesian.mode_windows``)."""
        found = self.bins.mode_windows()
        if self.log_sigma is None:
            return found
        kept = self.bins.mode_weights > 0.0
        window = _lowpass_window(self.bins.log_frequency, self.log_sigma)
        return np.concatenate([np.where(kept, window, 0.0)[None], found])

    def full_windows(self) -> NDArray[np.float64]:
        """``(n'_a, *sizes)``: :meth:`windows` at every mode of the block, in the order of the
        FFT: a mode beyond the half plane has the window of its mirror along the last axis, at
        the same frequency."""
        last = self.bins.spatial_shape[-1]
        k = np.arange(last)
        found: NDArray[np.float64] = self.windows()[..., np.minimum(k, last - k)]
        return found

    def hard_masks(self) -> NDArray[np.float64]:
        """``(n'_a, *sizes)``: the hard border mask of each bin on the pixels of the block."""
        return self.bins.hard_masks(self.borders)


def _lowpass_window(log_f: NDArray[np.float64], log_sigma: float) -> NDArray[np.float64]:
    """W_φ(f) = exp(-f² / (2 sigma²)) at each ln f, 1 at f = 0, where ln f = -inf (§3.13)."""
    found: NDArray[np.float64] = np.exp(-0.5 * np.exp(2.0 * (log_f - log_sigma)))
    return found


@functools.lru_cache(maxsize=32)
def block_bins_tensor_prod(
    geometry: type[Data],
    spatial_shape: tuple[int, ...],
    J: int,  # noqa: N803 (maths.md notation)
    Jmin: int,  # noqa: N803
    n_bins: int,
    lowpass: bool,
) -> SpectrumBlockTensorProd:
    """The :class:`SpectrumBlockTensorProd` of a block of the class ``geometry`` and of the sizes
    ``spatial_shape``: the bins of its geometry, after its low-pass bin with ``lowpass`` (maths.md
    §3.13). With c_0 the centre of its first bin and Δ the width of its bins in ln f, W_φ is the
    Gaussian of sigma = c_0 e^(-hΔ) / h; its border is the rule of the block on W_φ read at the
    frequencies k / (2 N_max), as those of the other bins."""
    # A class is hashable; mypy reads the __hash__ of its instances.
    bins = log_gaussian_bins_cartesian(
        geometry,  # type: ignore[arg-type]
        spatial_shape,
        J,
        Jmin,
        n_bins,
    )
    if not lowpass:
        return SpectrumBlockTensorProd(bins, None, bins.norm, read_only(bins.centers), bins.borders)
    h = LOWPASS_HALF_MAX_TENSOR_PROD
    log_sigma = float(bins.log_centers[0]) - h * float(bins.widths[0]) - math.log(h)
    window = _lowpass_window(bins.log_frequency, log_sigma)
    nonzero = np.where(np.isfinite(bins.log_frequency), bins.mode_weights * window, 0.0).sum()
    border = borders_cartesian(
        lambda log_f: _lowpass_window(log_f, log_sigma)[None], bins.n_max, len(spatial_shape)
    )
    return SpectrumBlockTensorProd(
        bins=bins,
        log_sigma=log_sigma,
        norm_nonzero=read_only(np.concatenate([[nonzero], bins.norm])),
        centers=read_only(np.concatenate([[0.0], bins.centers])),
        borders=read_only(np.concatenate([border, bins.borders])),
    )


# ---------------------------------------------------------------------- the plan


@dataclass(frozen=True)
class SpectrumEstimatorPlanTensorProd:
    """The static description of the power spectrum of a tensor product (maths.md §3.13): per
    block, its number of bins, its J and its J_min, and the one estimator of the product. The
    counterpart of ``SpectrumEstimatorPlanCartesian``, held by the plan of
    ``STOperatorTensorProd``. Hashable."""

    n_bins: tuple[int, ...]
    """n_b of each block, its low-pass bin not counted (:attr:`shape` counts it)."""
    J: tuple[int, ...]
    """J_a of each block, those of the operator."""
    Jmin: tuple[int, ...]
    """J_min of each block, with 0 ≤ J_min ≤ J_a - 2 (OP-93)."""
    method: str
    """The estimator, one of ``ESTIMATORS``: one for the product."""
    block_shapes: tuple[tuple[int, ...], ...]
    """The sizes of each block."""
    n_valid: int
    """The number of valid pixels of the product, all of them without missing pixels."""
    geometries: tuple[type[Data], ...]
    """The class of each block."""
    cropped: tuple[int, ...]
    """The blocks whose borders the estimator crops: the non-periodic ones, every block when all
    are periodic and the estimator was asked for by name; none for ``fft`` and ``nan_mask``
    (maths.md §3.13, "Estimators")."""

    @property
    def lowpass(self) -> bool:
        """Whether the blocks have their low-pass bin: in a product of two blocks or more."""
        return len(self.block_shapes) >= 2

    @property
    def shape(self) -> tuple[int, ...]:
        """(n'_0, …, n'_{B-1}), the number of bins of each block, the low-pass one included."""
        return joint_shape_tensor_prod(self.n_bins)

    @property
    def spatial_shape(self) -> tuple[int, ...]:
        """The spatial shape of the product, the axes of every block in order."""
        return tuple(itertools.chain.from_iterable(self.block_shapes))

    def content(self) -> dict[str, Any]:
        """The parameters of the spectrum for ``estel.io``."""
        return {
            "n_bins": list(self.n_bins),
            "J": list(self.J),
            "Jmin": list(self.Jmin),
            "method": self.method,
        }

    def blocks(self) -> tuple[SpectrumBlockTensorProd, ...]:
        """The bins of each block, built once in NumPy."""
        per_block = zip(
            self.geometries, self.block_shapes, self.J, self.Jmin, self.n_bins, strict=True
        )
        # A class is hashable; mypy reads the __hash__ of its instances.
        return tuple(
            block_bins_tensor_prod(geometry, sizes, J, Jmin, n, self.lowpass)  # type: ignore[arg-type]
            for geometry, sizes, J, Jmin, n in per_block
        )


def joint_shape_tensor_prod(n_bins: Sequence[int]) -> tuple[int, ...]:
    """The number of bins of each block, its low-pass bin included, from its n_b: n_b + 1 in a
    product of two blocks or more, n_b in a product of one (maths.md §3.13, "One block")."""
    return tuple(int(n) + int(len(n_bins) >= 2) for n in n_bins)


def _per_block(value: object, n_blocks: int, name: str) -> list[Any]:
    """The option ``name`` of each block: a sequence with one entry per block, or one value for
    every block. The entries are checked by the plan of each block."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, list | tuple):
        return [value] * n_blocks
    if len(value) != n_blocks:
        raise ValueError(
            f"{name}={value!r}: pass one entry per block ({n_blocks}), or one value for every "
            "block (maths.md §3.13)."
        )
    return list(value)


def given_or_default_tensor_prod(
    value: object, default: object, n_blocks: int, name: str
) -> object:
    """The option ``name`` as it was given, an array as a list, or ``default`` when it is that of
    every block, given one per block: what tells whether statistics without the spectrum were
    asked for an option of it."""
    entries = _per_block(value, n_blocks, name)
    if all(entry is default or entry == default for entry in entries):
        return default
    return entries if isinstance(value, np.ndarray) else value


def build_spectrum_plan_tensor_prod(
    block_shapes: Sequence[tuple[int, ...]],
    geometries: Sequence[type[Data]],
    J: Sequence[int],  # noqa: N803 (maths.md notation)
    n_bins: object = None,
    Jmin: object = 0,  # noqa: N803 (STL's name)
    method: object = "auto",
    pbc: Sequence[bool] = (),
    mask: NDArray[np.bool_] | None = None,
) -> SpectrumEstimatorPlanTensorProd:
    """The :class:`SpectrumEstimatorPlanTensorProd` of a product of blocks of the classes
    ``geometries`` and the sizes ``block_shapes`` (maths.md §3.13): ``J`` holds the J of each block
    of the operator; ``n_bins`` and ``Jmin`` are one value for every block or one entry per block
    (``None`` for the default number of bins); ``method`` is one estimator for the product, or
    ``"auto"``, the choice of §1.9 with the data periodic when every block is, from ``pbc``, one
    boolean per block, and the missing pixels of ``mask``, on the product grid.

    Raises as ``build_spectrum_plan_cartesian``, with the block named: when J_min is not between 0
    and J_a - 2, on a number of bins that is not a positive integer, on an unknown ``method`` or
    one that does not accept missing pixels, on a border that covers a cropped block, and on a
    joint bin without an observed pixel inside its borders (``pbc_nan_mask``)."""
    n_blocks = len(geometries)
    of_blocks = []
    options = zip(
        geometries,
        block_shapes,
        J,
        _per_block(n_bins, n_blocks, "n_bins"),
        _per_block(Jmin, n_blocks, "Jmin"),
        strict=True,
    )
    for a, (geometry, sizes, j, n, j_min) in enumerate(options):
        try:
            of_blocks.append(build_spectrum_plan_cartesian(tuple(sizes), geometry, j, n, j_min))
        except (TypeError, ValueError) as error:
            raise type(error)(
                f"the power spectrum of block {a} ({geometry.__name__}, {tuple(sizes)}): {error}"
            ) from error
    flags = tuple(bool(p) for p in pbc)
    estimator = choose_estimator(method, all(flags), mask is not None and bool(mask.any()))
    cropped: tuple[int, ...] = ()
    if estimator in _CROPPING:
        cropped = tuple(a for a, p in enumerate(flags) if not p) or tuple(range(n_blocks))
    n_pix = math.prod(math.prod(sizes) for sizes in block_shapes)
    plan = SpectrumEstimatorPlanTensorProd(
        n_bins=tuple(p.n_bins for p in of_blocks),
        J=tuple(p.J for p in of_blocks),
        Jmin=tuple(p.Jmin for p in of_blocks),
        method=estimator,
        block_shapes=tuple(p.spatial_shape for p in of_blocks),
        n_valid=n_pix if mask is None else int((~mask).sum()),
        geometries=tuple(geometries),
        cropped=cropped,
    )
    _check_borders_tensor_prod(plan, None if mask is None else ~mask)
    return plan


def _check_borders_tensor_prod(
    plan: SpectrumEstimatorPlanTensorProd, valid: NDArray[np.bool_] | None
) -> None:
    """Raise, at construction, when a joint bin has no pixel to average (maths.md §3.13,
    "Errors"): a border that covers a cropped block, 2 β ≥ its smallest size, or, with missing
    pixels, no observed pixel inside the borders. Each message says how to leave the spectrum
    out."""
    if plan.method not in _CROPPING:
        return
    missing = valid is not None and not valid.all()
    other = 'spectrum_method="nan_mask", ' if missing else ""
    blocks = plan.blocks()
    for a in plan.cropped:
        covered = np.flatnonzero(2 * blocks[a].borders >= min(plan.block_shapes[a]))
        if covered.size:
            raise ValueError(
                f"spectrum estimator {plan.method!r}: the border of bin(s) {covered.tolist()} of "
                f"block {a}, of sizes {plan.block_shapes[a]}, covers the whole block, so they have "
                "no pixel to average (maths.md §3.13): use a larger block, fewer bins (n_bins), "
                f"{other}or pass compute_PS=False."
            )
    if missing:
        empty = np.argwhere(_pixels_per_bin(plan, valid) == 0.0)
        if empty.shape[0]:
            raise ValueError(
                f"spectrum estimator {plan.method!r}: {empty.shape[0]} joint bin(s), the first "
                f"{tuple(int(b) for b in empty[0])}, have no observed pixel inside their borders, "
                "so there is nothing to average (maths.md §3.13): use larger data, fewer missing "
                f"pixels, {other}or pass compute_PS=False."
            )


def _pixels_per_bin(
    plan: SpectrumEstimatorPlanTensorProd, valid: NDArray[np.bool_] | None
) -> NDArray[np.float64]:
    """``plan.shape``: Σ_n of the weight of the pixels of each joint bin, the hard masks of the
    cropped blocks times the valid pixels, summed block by block."""
    sizes = [math.prod(s) for s in plan.block_shapes]
    blocks = plan.blocks()
    if valid is None or valid.all():
        found = np.ones(())
        for a, block in enumerate(blocks):
            pixels = np.full(block.n_bins, float(sizes[a]))
            if a in plan.cropped:
                pixels = block.hard_masks().reshape(block.n_bins, -1).sum(axis=1)
            found = np.multiply.outer(found, pixels)
        return np.asarray(found, dtype=np.float64)
    left = valid.reshape(sizes).astype(np.float64)
    for a in range(len(blocks)):
        if a in plan.cropped:
            masks = blocks[a].hard_masks().reshape(blocks[a].n_bins, -1)
            left = np.moveaxis(np.tensordot(masks, left, axes=(1, a)), 0, a)
        else:
            left = left.sum(axis=a, keepdims=True)
    return np.array(np.broadcast_to(left, plan.shape))


def _norms_tensor_prod(plan: SpectrumEstimatorPlanTensorProd) -> NDArray[np.float64]:
    """``plan.shape``: Z_b of each joint bin, the sum of its window over the modes: ∏_a Z⁽ᵃ⁾_{b_a},
    and ∏_a Z⁽ᵃ⁾_φ - 1 for b = (0, …, 0), which leaves the mean out (maths.md §3.13), written
    exp(Σ_a ln(1 + (Z⁽ᵃ⁾_φ - 1))) - 1 so that it loses nothing where every Z_φ is close to 1."""
    blocks = plan.blocks()
    norms = functools.reduce(np.multiply.outer, (block.norm for block in blocks))
    found = np.asarray(norms, dtype=np.float64)
    if not plan.lowpass:
        return found
    first = math.expm1(sum(math.log1p(float(b.norm_nonzero[0])) for b in blocks))
    return np.concatenate([[first], found.reshape(-1)[1:]]).reshape(found.shape)


# ---------------------------------------------------------------------- the filters


class SpectrumEstimatorFiltersTensorProd(NamedTuple):
    """The static arrays of the spectrum of a tensor product on the backend, in the operator's
    dtype: built once by :func:`build_spectrum_filters_tensor_prod`. A named tuple, so a pytree
    whose leaves are the arrays. Its tables are those of one block, but :attr:`not_zero`,
    :attr:`valid` and :attr:`observed`, one map of the product each, and :attr:`prefactors`."""

    windows: tuple[Any, ...]
    """Per block, the windows of its bins at its modes: those of the half plane for the last
    block, of the whole plane for the others. ``fft``: ``(n'_a, n_modes)``, real, that of the
    last block times the number of modes each one stands for. Otherwise their square roots,
    ``(n'_a, *modes)``, complex."""
    not_zero: Any
    """``(*spatial of the leading axes, ⌊N/2⌋ + 1)``: False at the zero mode of the half plane of
    the product (bool); ``None`` in a product of one block, whose windows are null there."""
    prefactors: Any
    """``(n_joint,)``, the joint bins in row-major order: 1 / Z_b for ``fft``, otherwise
    N_pix / (Σ_n weight · Z_b)."""
    crops: tuple[Any, ...]
    """The band estimators: per block, the hard masks of its bins, ``(n'_a, *sizes)``, or ``None``
    for a block that is not cropped; empty for ``fft``."""
    valid: Any
    """With missing pixels, the valid ones, ``(*spatial,)`` (bool), for the filling; ``None``
    otherwise."""
    observed: Any
    """With missing pixels, the same in the operator's dtype, 0 or 1: the weight O of the pixels."""
    first: Any
    """``fft``: ``(n_pairs,)`` int32, the channel c₁ of each pair, in the order of the chunks of
    ``"PS"``; ``None`` otherwise."""
    second: Any
    """``fft``: the channel c₂ of each pair likewise."""
    entries: Any
    """The band estimators: ``(n_pairs,)`` int32, the entry c₁ Nc + c₂ of each pair in the
    flattened Gram matrix; ``None`` for ``fft``."""


def build_spectrum_filters_tensor_prod(
    spectrum: SpectrumEstimatorPlanTensorProd,
    mask: NDArray[np.bool_] | None,
    pairs: tuple[tuple[int, int], ...],
    n_channels: int,
    backend: Backend,
    dtype: FloatDType,
    device: Any,
) -> SpectrumEstimatorFiltersTensorProd:
    """The :class:`SpectrumEstimatorFiltersTensorProd` of the plan ``spectrum``, for data with the
    missing pixels ``mask`` (True = missing, or ``None``) and ``n_channels`` channels, whose
    spectrum is that of the channel pairs ``pairs``, on ``backend`` in ``dtype`` on ``device``: cast
    once (reference, §3.1, rules 4 and 7)."""
    blocks = spectrum.blocks()
    last = len(blocks) - 1
    fft = spectrum.method == "fft"
    valid = None
    if spectrum.method in ("nan_mask", "pbc_nan_mask") and mask is not None and mask.any():
        valid = ~np.asarray(mask, dtype=bool)

    def real(a: NDArray[Any]) -> Any:
        return backend.asarray(np.asarray(a, np.float64), dtype, device)

    def index(a: Sequence[int]) -> Any:
        return backend.asarray(np.asarray(a, dtype=np.int32), "int32", device)

    def window(a: int, block: SpectrumBlockTensorProd) -> Any:
        table = block.windows() if a == last else block.full_windows()
        if not fft:
            return backend.asarray(np.sqrt(table), _COMPLEX[dtype], device)
        # The number of modes that each one of the half plane stands for is that of the last
        # axis of the product, applied once (maths.md §3.13, "On the half plane").
        table = table * block.bins.mode_weights if a == last else table
        return real(table.reshape(block.n_bins, -1))

    not_zero = None
    if spectrum.lowpass:
        *leading, size = spectrum.spatial_shape
        half = (*leading, size // 2 + 1)
        not_zero = backend.asarray(np.arange(math.prod(half)).reshape(half) > 0, "bool", device)
    prefactors = 1.0 / _norms_tensor_prod(spectrum)
    if not fft:
        n_pix = math.prod(spectrum.spatial_shape)
        prefactors = prefactors * n_pix / _pixels_per_bin(spectrum, valid)
    return SpectrumEstimatorFiltersTensorProd(
        windows=tuple(window(a, block) for a, block in enumerate(blocks)),
        not_zero=not_zero,
        prefactors=real(prefactors.reshape(-1)),
        crops=()
        if fft
        else tuple(
            real(block.hard_masks()) if a in spectrum.cropped else None
            for a, block in enumerate(blocks)
        ),
        valid=None if valid is None else backend.asarray(valid, "bool", device),
        observed=None if valid is None else real(valid),
        first=index([c1 for c1, _ in pairs]) if fft else None,
        second=index([c2 for _, c2 in pairs]) if fft else None,
        entries=None if fft else index([c1 * n_channels + c2 for c1, c2 in pairs]),
    )


# ---------------------------------------------------------------------- the estimators


def _modes_tensor_prod(
    backend: Backend, x: Any, filters: SpectrumEstimatorFiltersTensorProd
) -> Any:
    """x̂ on the half plane of the product, ``(Nb, Nc, *half)``, 0 at the zero mode in a product
    of two blocks or more."""
    xp = backend.xp
    modes = xp.fft.rfftn(x, axes=_axes_cartesian(x), norm="ortho")
    if filters.not_zero is None:
        return modes
    return xp.where(filters.not_zero, modes, xp.zeros_like(modes))


def estimate_fft_tensor_prod(
    backend: Backend, x: Any, filters: SpectrumEstimatorFiltersTensorProd
) -> Any:
    """``fft`` (every block periodic, no missing pixel): ``(Nb, n_pairs, n_joint)``, PS_b =
    (1/Z_b) Σ_**k** W_b(**k**) Re(x̂_{c₁}(**k**) conj(x̂_{c₂}(**k**))) of the field ``x``
    ``(Nb, Nc, *spatial)``, summed over the modes of one block after the other, the last first."""
    xp = backend.xp
    modes = _modes_tensor_prod(backend, x, filters)
    a = xp.take(modes, filters.first, axis=1)
    b = xp.take(modes, filters.second, axis=1)
    left = xp.real(a) * xp.real(b) + xp.imag(a) * xp.imag(b)  # Re(a conj(b))
    n_batch, n_pairs = int(left.shape[0]), int(left.shape[1])
    summed = 1  # the joint bins of the blocks already summed
    for window in reversed(filters.windows):
        n_bins, n_modes = int(window.shape[0]), int(window.shape[1])
        rows = xp.reshape(left, (n_batch, n_pairs, -1, n_modes, summed))
        rows = xp.permute_dims(rows, (0, 1, 2, 4, 3))
        found = backend.matmul(rows, xp.permute_dims(window, (1, 0)))
        left = xp.permute_dims(found, (0, 1, 2, 4, 3))  # the bins of this block before the others
        summed = summed * n_bins
    return xp.reshape(left, (n_batch, n_pairs, summed)) * filters.prefactors


def estimate_bands_tensor_prod(
    backend: Backend,
    x: Any,
    spectrum: SpectrumEstimatorPlanTensorProd,
    filters: SpectrumEstimatorFiltersTensorProd,
) -> Any:
    """``pbc_mask``, ``nan_mask`` and ``pbc_nan_mask``: ``(Nb, n_pairs, n_joint)``, PS_b =
    N_pix / Σ_n w[n] · (1/Z_b) Σ_n w[n] f_{b,c₁}[n] f_{b,c₂}[n], w the hard masks of the cropped
    blocks times the observed pixels, f_b = FFT⁻¹(x̂ √W_b) of each map, its missing pixels filled
    with the mean of its valid ones (maths.md §3.13, "Estimators").

    Depth first over the bins of the blocks but the last, whose bins are computed together: the
    map filtered along the blocks 0 … a serves every joint bin that starts with the same bins. One
    Gram product per joint bin gives every channel pair."""
    xp = backend.xp
    x = _filled_cartesian(backend, x, filters.valid, spectrum.n_valid)
    n_batch, n_channels = int(x.shape[0]), int(x.shape[1])
    shapes = spectrum.block_shapes
    n_spatial = len(spectrum.spatial_shape)
    last = len(shapes) - 1

    def axes_of(a: int) -> tuple[int, ...]:
        start = sum(len(s) for s in shapes[:a]) - n_spatial
        return tuple(range(start, start + len(shapes[a])))

    def of_block(table: Any, a: int, b: int | None = None) -> Any:
        """The table of block ``a``, that of its bin ``b``, or of every bin as the axis 1, with
        an axis of size 1 for each axis of the other blocks."""
        n_axes = sum(len(s) for s in shapes[a + 1 :])
        if b is None:
            before = (1, int(table.shape[0]), *(1,) * (1 + sum(len(s) for s in shapes[:a])))
            return xp.reshape(table, (*before, *tuple(table.shape[1:]), *(1,) * n_axes))
        return xp.reshape(table[b], (*tuple(table.shape[1:]), *(1,) * n_axes))

    def leaf(y: Any, crops: tuple[Any, ...]) -> Any:
        """The Gram sums of the bins of the last block: ``(Nb, n_pairs, n'_{B-1})``."""
        bands = y[:, None] * of_block(filters.windows[last], last)  # (Nb, n', Nc, *modes)
        bands = xp.fft.irfftn(bands, s=shapes[last], axes=axes_of(last), norm="ortho")
        weighted = bands
        for crop in crops:
            weighted = weighted * crop
        if filters.crops[last] is not None:
            weighted = weighted * of_block(filters.crops[last], last)
        if filters.observed is not None:
            weighted = weighted * filters.observed
        rows = (n_batch, int(bands.shape[1]), n_channels, -1)
        gram = backend.matmul(
            xp.reshape(weighted, rows), xp.permute_dims(xp.reshape(bands, rows), (0, 1, 3, 2))
        )
        pairs = xp.take(xp.reshape(gram, (n_batch, rows[1], -1)), filters.entries, axis=2)
        return xp.permute_dims(pairs, (0, 2, 1))

    def stage(a: int, y: Any, crops: tuple[Any, ...]) -> list[Any]:
        if a == last:
            return [leaf(y, crops)]
        found: list[Any] = []
        for b in range(int(filters.windows[a].shape[0])):
            filtered = xp.fft.ifftn(
                y * of_block(filters.windows[a], a, b), axes=axes_of(a), norm="ortho"
            )
            crop = () if filters.crops[a] is None else (of_block(filters.crops[a], a, b),)
            found = [*found, *stage(a + 1, filtered, (*crops, *crop))]
        return found

    sums = stage(0, _modes_tensor_prod(backend, x, filters), ())
    return xp.concat(sums, axis=2) * filters.prefactors


def spectrum_floats_tensor_prod(
    backend: Backend,
    x: Any,
    spectrum: SpectrumEstimatorPlanTensorProd,
    filters: SpectrumEstimatorFiltersTensorProd,
) -> Any:
    """The floats of the family ``"PS"`` of a tensor product in a buffer, ``(Nb, n_pairs ·
    n_joint)``: the spectrum of each channel pair of the filters, in this order, each followed by
    its joint bins in row-major order, one float each. ``x`` is the field ``(Nb, Nc, *spatial)``,
    its missing pixels never read."""
    if spectrum.method == "fft":
        found = estimate_fft_tensor_prod(backend, x, filters)
    else:
        found = estimate_bands_tensor_prod(backend, x, spectrum, filters)
    return backend.xp.reshape(found, (int(found.shape[0]), -1))
