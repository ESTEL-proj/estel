"""``STFilters``: the numerical arrays of a scattering transform (transfer document, Part II, §12.6;
task T2.5).

The arrays of the wavelet operator (``wavelets``, a ``WaveletFilters``; reference, §2.3): the
wavelet bank, the smoothing kernel and the maps of each downsampling (maths.md M-WAV-2D,
M-WAV-1D, M-SMOOTH-2D, M-SMOOTH-1D, M-DOWN-MASK); and everything derived from the plan to apply
them: the valid pixels, the weights of the means of the field and of the first layer and the
windows of the second-layer maps, with their border crops, where the data have missing values
(M-MEAN, M-BORDER, M-MASK; maths_step2.md M-GRAM, M-WIN), and the gather from the sums of the
loop to the compact buffer (reference, §10.5.9). They are backend arrays in the operator's dtype,
built once from the plan (:func:`build_filters_single_domain`) and passed to the computation as an
argument rather than baked in (reference, §3.1, rules 4 and 7).

``STFilters`` is public as a name only (transfer document, Part II, §12.6): users get it from an
operator's ``filters`` and pass it to ``estel.functional.scattering``. It is the base class of the
filters of each geometry: :class:`STFiltersSingleDomain`, whose fields are those of the private base
class ``_FilterFieldsSingleDomain``, and :class:`STFiltersTensorProd` (task T3.2). Each is a frozen
dataclass registered as a pytree (:func:`_register_filters`) whose leaves are the arrays, in the
order of its fields, and whose static part is the key of the plan it was built from
(``STPlan._key``): ``estel.functional.scattering`` refuses filters built from another plan.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from .._config import FloatDType
from ..backend import _registry
from ..spectra._estimators import SpectrumEstimatorFilters2D, build_spectrum_filters_2d
from ..statistics._layout import (
    ChunkTables,
    gather_single_domain,
    gather_tensor_prod,
    spectrum_pairs,
)
from ..wavelets._operator import MeanWeights, WaveletFilters
from ..wavelets._operator_tensor_prod import build_wavelet_filters_tensor_prod
from ._loop import gram_corners
from ._tensor_prod import ScaleTensorProd

if TYPE_CHECKING:
    from ._plan import STPlanSingleDomain, STPlanTensorProd


@dataclass(frozen=True, eq=False)
class _FilterFieldsSingleDomain:
    """The fields of :class:`STFilters`, internal to ESTEL."""

    wavelets: WaveletFilters
    """The arrays of the wavelet operator: the wavelet bank, the smoothing kernel and the maps
    of each downsampling step (``plan.wavelets``)."""
    valid: Any
    """The valid pixels of the full-resolution field (bool), or ``None`` without missing
    values."""
    moments: Any
    """The weights of ``mean`` and ``var`` (``plan.moments``), or ``None`` when their window
    needs none: only a window of kind ``weights``, that of data with missing values, has an
    array (maths_step2.md M-WIN); the loop reads the other kinds from the plan
    (:func:`window_single_domain`)."""
    first_layer: Mapping[int, Any]
    """The weights of S1 and S2, per scale of ``plan.first_layer``, or ``None`` likewise."""
    second_layer: Mapping[int, Any]
    """The windows of the second-layer maps and of the band map, per scale j3 of
    ``plan.second_layer``: the distinct windows of these maps stacked, ``(D, *spatial)`` at
    the level of j3, or
    ``None`` when every window is the whole grid (maths_step2.md M-GRAM). S3 and S4 need no
    other weights: each mean is a Gram product of windowed maps, divided by the denominator
    of the plan."""
    s3_denominators: Mapping[int, Any]
    """Per scale j3 of ``plan.second_layer``, the denominators of the chunks of its S3
    segment, in the order of the buffer, in the operator's dtype (their rows, static, are read
    from ``statistics._layout.gather_single_domain``; reference, §10.5.3, §10.5.9; task T3.7)."""
    s4_corners: Mapping[int, Any]
    """Per j3, the corners of the chunks of its S4 segment in its Gram product, and
    :attr:`s4_offsets` the offsets of their orientations (int32; ``scattering._loop.gram_corners``,
    from the rows of ``statistics._layout.gather_single_domain``)."""
    s4_offsets: Mapping[int, Any]
    s4_denominators: Mapping[int, Any]
    """Per j3, their denominators."""
    s4_pack: ChunkTables
    """The tables of the packing of S4 into its floats (``statistics._layout.pack``)."""
    spectrum: SpectrumEstimatorFilters2D | None = None
    """The static arrays of the 2D power spectrum (maths.md §1.9; task T4.1), or ``None``
    without it."""


class STFilters:
    """The filters of a scattering transform and the arrays derived to apply them: an opaque
    object.

    Get it from ``STOperator.filters`` or ``STOperatorTensorProd.filters`` and pass it, with the
    operator's plan, to ``estel.functional.scattering``. Its arrays are on the operator's
    backend, dtype and device; it has no public field.
    """

    # The filters of each geometry are a subclass, internal to ESTEL, and a frozen dataclass
    # registered as a pytree, whose static part is the key of the plan they were built from:
    # STFiltersSingleDomain for single-domain data, STFiltersTensorProd for tensor products
    # (transfer document, Part II, §12.6). Its one hook, _any_array, gives their backend and dtype;
    # the plan builds them (STPlan._build_filters; issue #144).

    __slots__ = ()
    _plan_key: tuple[Any, ...]
    """The key of the plan the filters were built from (``STPlan._key``): static, never a leaf."""

    @property
    def _any_array(self) -> Any:
        """An array of the filters, which gives their backend and dtype: the smoothing kernel
        (of the first block of a tensor product)."""
        raise NotImplementedError


@dataclass(frozen=True, eq=False)
class STFiltersSingleDomain(_FilterFieldsSingleDomain, STFilters):
    """The :class:`STFilters` of single-domain data, 1D, 2D and HEALPix (``STOperator.filters``),
    built by :func:`build_filters_single_domain`; its fields are those of
    ``_FilterFieldsSingleDomain``, and the key of its plan."""

    _plan_key: tuple[Any, ...] = field(kw_only=True, repr=False)

    @property
    def _any_array(self) -> Any:
        return self.wavelets._any_array


# ---------------------------------------------------------------------- windows


def window_single_domain(weights: MeanWeights, array: Any) -> Any:
    """The window of a mean as the sums take it (``sum_valid``; maths_step2.md M-WIN):
    ``None`` for a full window, a tuple of slices for a rectangle, both read from the plan, and
    ``array``, the weights of the filters, otherwise."""
    if weights.box is None:
        return array
    if weights.kind == "full":
        return None
    return tuple(slice(start, stop) for start, stop in weights.box)


# ---------------------------------------------------------------------- construction


def build_filters_single_domain(
    plan: STPlanSingleDomain, backend_name: str, dtype: FloatDType, device: Any, tables: Any = None
) -> STFiltersSingleDomain:
    """The filters of ``plan`` on the backend ``backend_name``, cast once to ``dtype`` on
    ``device`` (reference, §3.1, rules 4 and 7); ``tables``, those the plan was built with
    (``build_plan_with_tables_single_domain``), go to the filters of its wavelets."""
    backend = _registry.backend_named(backend_name)

    def real(a: NDArray[Any]) -> Any:
        return backend.asarray(np.asarray(a, dtype=np.float64), dtype, device)

    def weights(found: MeanWeights) -> Any:
        return real(found.weights) if found.box is None else None

    def boolean(a: NDArray[Any]) -> Any:
        return backend.asarray(np.asarray(a, dtype=bool), "bool", device)

    def index(a: NDArray[Any]) -> Any:
        return backend.asarray(np.asarray(a).astype(np.int32), "int32", device)

    gather = gather_single_domain(plan)
    corners = {
        j3: gram_corners(rows, (plan.L,), len(plan.second_layer[j3].arms), plan.n_channels)
        for j3, rows in gather.s4_rows.items()
    }
    return STFiltersSingleDomain(
        wavelets=plan.wavelets._build_filters(backend_name, dtype, device, tables),
        valid=None if plan.mask is None else boolean(~plan.mask),
        moments=weights(plan.moments),
        first_layer={j: weights(w) for j, w in plan.first_layer.items()},
        second_layer={
            j3: real(np.stack(maps.windows)) if maps.windows else None
            for j3, maps in plan.second_layer.items()
        },
        s3_denominators={j3: real(d) for j3, d in gather.s3_denominators.items()},
        s4_corners={j3: index(corners[j3][0]) for j3 in corners},
        s4_offsets={j3: index(corners[j3][1]) for j3 in corners},
        s4_denominators={j3: real(d) for j3, d in gather.s4_denominators.items()},
        s4_pack=(index(gather.s4.within), index(gather.s4.kinds), index(gather.s4.starts)),
        spectrum=None
        if plan.spectrum is None
        else build_spectrum_filters_2d(
            plan.spectrum,
            plan.mask,
            spectrum_pairs(plan._layout()),
            plan.n_channels,
            backend,
            dtype,
            device,
        ),
        _plan_key=plan._key,
    )


# ---------------------------------------------------------------------- tensor products


@dataclass(frozen=True, eq=False)
class _FilterFieldsTensorProd:
    """The fields of :class:`STFiltersTensorProd`, internal to ESTEL."""

    wavelets: tuple[WaveletFilters, ...]
    """The arrays of the wavelet operator of each block: its bank and smoothing kernel."""
    arm_crops: dict[ScaleTensorProd, tuple[Any, ...]]
    """Per wavelet scale j3, per block, the crops of the arms along that block,
    ``(n_arms, *shape of the block)``, or ``None`` (``SecondLayerScale.arm_crops``)."""
    band_crops: dict[ScaleTensorProd, tuple[Any, ...]]
    """Per wavelet scale j3, per block, the crop of the band map, or ``None``."""
    s3_rows: dict[ScaleTensorProd, Any]
    """Per j3, the rows of the S3 sums that are the chunks of its segment (int32)."""
    s3_denominators: dict[ScaleTensorProd, Any]
    """Per j3, their denominators, in the operator's dtype."""
    s4_corners: dict[ScaleTensorProd, Any]
    """Per j3, the corners of the chunks of its S4 segment in its Gram product, and
    :attr:`s4_offsets` the offsets of their orientations (int32;
    ``scattering._loop.gram_corners``, from ``SecondLayerScale.s4_rows``)."""
    s4_offsets: dict[ScaleTensorProd, Any]
    s4_denominators: dict[ScaleTensorProd, Any]
    s4_pack: ChunkTables
    """The tables of the packing of S4 into its floats (``statistics._layout.pack``)."""
    valid: Any = None
    """With missing values, the valid pixels of the masked block at full resolution (bool), of
    the shape of that block with an axis of 1 for every other spatial axis, so that it
    broadcasts over the field ``(Nb, Nc, *spatial)``; ``None`` otherwise (LF8, the first case)."""
    moments: Any = None
    """With missing values, the 0/1 weights of mean and var (``LoopTensorProd.moments_weights``),
    shaped like :attr:`valid`, in the operator's dtype; ``None`` otherwise."""
    first_layer: dict[ScaleTensorProd, tuple[Any, ...]] = field(default_factory=dict)
    """With missing values, per scale of S1 and S2 and per block, the 0/1 weights of its means
    along that block (``FirstLayerScale.block_weights``), each of the shape of its block at the
    level with an axis of 1 for every other spatial axis, or ``None`` for a block where every
    pixel enters; empty without missing values."""


@dataclass(frozen=True, eq=False)
class STFiltersTensorProd(_FilterFieldsTensorProd, STFilters):
    """The :class:`STFilters` of a tensor product (transfer document, Part II, §12.6; task T3.2):
    what ``STOperatorTensorProd.filters`` gives. Backend arrays in the operator's dtype, built once
    from the plan (:func:`build_filters_tensor_prod`); a pytree whose leaves are the arrays and
    whose static part is the key of its plan (:func:`_register_filters`). Its tables grow with
    the chunks of the segments and with the pixels of one block, never with the coefficients."""

    _plan_key: tuple[Any, ...] = field(kw_only=True, repr=False)

    @property
    def _any_array(self) -> Any:
        return self.wavelets[0]._any_array


def build_filters_tensor_prod(
    plan: STPlanTensorProd, backend_name: str, dtype: FloatDType, device: Any
) -> STFiltersTensorProd:
    """The filters of the tensor-product plan ``plan`` on the backend ``backend_name``, cast
    once to ``dtype`` on ``device`` (reference, §3.1, rules 4 and 7)."""
    backend = _registry.backend_named(backend_name)
    loop = plan.loop

    def real(a: NDArray[Any] | None) -> Any:
        if a is None:
            return None
        return backend.asarray(np.asarray(a, dtype=np.float64), dtype, device)

    def index(a: NDArray[Any]) -> Any:
        return backend.asarray(np.asarray(a).astype(np.int32), "int32", device)

    def along(a: int, found: NDArray[Any] | None) -> NDArray[Any] | None:
        # A map of block a, with an axis of 1 for every other spatial axis: it broadcasts over
        # a map (…, *spatial) at the level, whatever its leading axes.
        if found is None:
            return None
        return block_broadcast_tensor_prod(found, plan.wavelets.axes, a)

    masked = plan.wavelets.mask_block
    second = loop.second_layer
    corners = {
        s.j3: gram_corners(s.s4_rows, tuple(plan.L), len(s.arms), plan.n_channels) for s in second
    }
    pack = gather_tensor_prod(plan)
    valid = None if masked is None else along(masked, ~cast(Any, plan.wavelets.mask_map))
    return STFiltersTensorProd(
        wavelets=build_wavelet_filters_tensor_prod(plan.wavelets, backend_name, dtype, device),
        arm_crops={s.j3: tuple(real(c) for c in s.arm_crops) for s in second},
        band_crops={s.j3: tuple(real(c) for c in s.band_crops) for s in second},
        s3_rows={s.j3: index(s.s3_rows) for s in second},
        s3_denominators={s.j3: real(s.s3_denominators) for s in second},
        s4_corners={s.j3: index(corners[s.j3][0]) for s in second},
        s4_offsets={s.j3: index(corners[s.j3][1]) for s in second},
        s4_denominators={s.j3: real(s.s4_denominators) for s in second},
        s4_pack=(index(pack.within), index(pack.kinds), index(pack.starts)),
        valid=None if valid is None else backend.asarray(valid, "bool", device),
        moments=None if masked is None else real(along(masked, loop.moments_weights)),
        first_layer={
            f.scale: tuple(real(along(a, w)) for a, w in enumerate(f.block_weights))
            for f in loop.first_layer
            if f.block_weights is not None
        },
        _plan_key=plan._key,
    )


def block_broadcast_tensor_prod(
    found: NDArray[Any], axes: tuple[tuple[int, ...], ...], block: int
) -> NDArray[Any]:
    """A map of block ``block`` of a tensor product, of the shape of that block, reshaped with an
    axis of 1 for every spatial axis of the other blocks (``axes``, those of each block in the
    array ``(Nb, Nc, *spatial)``): it then broadcasts over a map ``(…, *spatial)`` of the same
    level, whatever its leading axes. NumPy, static."""
    before = sum(len(axes[b]) for b in range(block))
    after = sum(len(axes[b]) for b in range(block + 1, len(axes)))
    return np.reshape(found, (*(1,) * before, *found.shape, *(1,) * after))


# ---------------------------------------------------------------------- pytrees


def _register_filters(cls: type[STFiltersSingleDomain] | type[STFiltersTensorProd]) -> None:
    """Register the filters ``cls`` as a pytree on every backend: its arrays the children, in
    the order of its fields; the key of its plan the static part, compared, never traced."""
    names = tuple(f.name for f in fields(cls) if f.name != "_plan_key")

    def flatten(filters: Any) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        return tuple(getattr(filters, name) for name in names), filters._plan_key

    def unflatten(aux: tuple[Any, ...], children: tuple[Any, ...]) -> Any:
        return cls(*children, _plan_key=aux)

    _registry.register_pytree(cls, flatten, unflatten)


_register_filters(STFiltersSingleDomain)
_register_filters(STFiltersTensorProd)
