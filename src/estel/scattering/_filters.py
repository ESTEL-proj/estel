"""``STFilters``: the numerical arrays of a scattering transform (transfer document, Part II, §12.6;
task T2.5).

The arrays of the wavelet operator (``wavelets``, a ``WaveletFilters``; reference, §2.3): the
wavelet bank, the smoothing kernel and the maps of the missing values at each level (maths.md
M-WAV-2D, M-WAV-1D, M-SMOOTH-2D, M-SMOOTH-1D, M-DOWN-MASK-LINEAR); and everything derived from the
plan to apply them: the valid pixels, the weights of the means of the field and of the first layer
and the windows of the second-layer maps, with their border crops, where the data have missing
values (M-MEAN, M-CROP, M-MASK, M-WIN; maths_step2.md M-GRAM), the tables of the means of the
centring (M-COV), and the gather from the sums of the loop to the compact buffer (reference,
§10.5.9). They are backend arrays in the operator's dtype, built once from the plan
(:func:`build_filters_single_domain`) and passed to the computation as an argument rather than baked
in (reference, §3.1, rules 4 and 7).

``STFilters`` is public as a name only (transfer document, Part II, §12.6): users get it from an
operator's ``filters`` and pass it to ``estel.functional.scattering``. It is the base class of the
filters of each geometry: :class:`STFiltersSingleDomain`, whose fields are those of the private base
class ``_FilterFieldsSingleDomain``, and :class:`STFiltersTensorProd` (task T3.2). Each is a frozen
dataclass registered as a pytree (:func:`_register_filters`) whose leaves are the arrays, in the
order of its fields, and whose static part is the key of the plan it was built from
(``STPlan._key``): ``estel.functional.scattering`` refuses filters built from another plan.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from numpy.typing import NDArray

from .._config import FloatDType
from ..backend import _registry
from ..spectra._estimators import (
    SpectrumEstimatorFiltersCartesian,
    build_spectrum_filters_cartesian,
)
from ..spectra._tensor_prod import (
    SpectrumEstimatorFiltersTensorProd,
    build_spectrum_filters_tensor_prod,
)
from ..statistics._layout import (
    ChunkTables,
    Pack,
    gather_single_domain,
    gather_tensor_prod,
    spectrum_pairs,
)
from ..wavelets._operator import MeanWeights, WaveletFilters
from ..wavelets._operator_tensor_prod import build_wavelet_filters_tensor_prod
from ._loop import SecondLayerMeans, gram_corners, gram_s3_corners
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
    array (maths.md M-WIN); the loop reads the other kinds from the plan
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
    s3_denominators: Mapping[int, tuple[Any, ...]]
    """Per scale j3 of ``plan.second_layer``, the denominators of the chunks of each of its S3
    segments, in the order of the buffer, in the operator's dtype (their rows, static, are read
    from ``statistics._layout.gather_single_domain``; reference, §10.5.3, §10.5.9; task T3.7)."""
    s4_corners: Mapping[int, tuple[Any, ...]]
    """Per j3, the corners of the chunks of each of its S4 segments in its Gram product, and
    :attr:`s4_offsets` the offsets of their orientations (int32; ``scattering._loop.gram_corners``,
    from the rows of ``statistics._layout.gather_single_domain``)."""
    s4_offsets: Mapping[int, tuple[Any, ...]]
    s4_denominators: Mapping[int, tuple[Any, ...]]
    """Per j3, their denominators."""
    s4_pack: tuple[ChunkTables, ...]
    """The tables of the packing of S4 into its floats, one set per run of chunks of one
    orientation shape (``statistics._layout.pack_runs``)."""
    s3_pack: tuple[ChunkTables, ...]
    """The same for S3 (maths.md M-CANON; ``GatherSingleDomain.s3_packs``)."""
    spectrum: SpectrumEstimatorFiltersCartesian | None = None
    """The static arrays of the power spectrum (maths.md §1.9, §2.7; task T4.1), or ``None``
    without it."""
    centring: Mapping[int, tuple[Any, Any, Any]] = field(default_factory=dict)
    """Per scale j3 of ``plan.centring.second_layer`` (maths.md M-COV; LF33), the tables of the
    means of its maps over the windows of their pairs (:func:`centring_tables`). Empty when
    nothing is corrected."""
    counts: Mapping[Any, Any] = field(default_factory=dict)
    """With one mask per batch element (maths.md M-MASK-BATCH; LF54), the denominators of the
    means that the loop divides by itself, ``(Nb,)``, by key: ``("moments",)``, ``("S1", j)`` and,
    for the arms of the low-pass scale, ``("S4", j2, j2, J)``. The windows above then have the
    axis of the elements: ``(Nb, 1, *spatial)`` for :attr:`valid`, ``(Nb, *spatial)`` for
    :attr:`moments` and :attr:`first_layer`, ``(D, Nb, *spatial)`` for :attr:`second_layer`.
    Empty with one mask for the batch, or none: the plan holds the denominators."""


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

    def _with_plan_key(self, key: tuple[Any, ...]) -> Self:
        """The same arrays, as the filters of the plan of ``key``, which differs from the plan they
        were built from by its ``standardize`` only (``STOperator._not_standardizing``)."""
        found: Self = replace(self, _plan_key=key)  # type: ignore[type-var]
        return found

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
    """The window of a mean as the sums take it (``sum_valid``; maths.md M-WIN):
    ``None`` for a full window, a tuple of slices for a rectangle, both read from the plan, and
    ``array``, the weights of the filters, otherwise."""
    if weights.box is None:
        return array
    if weights.kind == "full":
        return None
    return tuple(slice(start, stop) for start, stop in weights.box)


# ---------------------------------------------------------------------- construction


def centring_tables(
    means: SecondLayerMeans,
    rows_per_arm: int | Sequence[int],
    real: Callable[[NDArray[Any]], Any],
    index: Callable[[NDArray[Any]], Any],
) -> tuple[Any, Any, Any]:
    """The tables of the means of one scale j3 that ``_loop.second_layer_sums`` reads, cast by
    ``real`` and ``index``; the rows of the Gram product are ``(arm, l2, c)`` flattened, with
    ``rows_per_arm`` rows per arm (one number for all, or one per arm), each with the window of its
    arm. The window of each row, ``(P,)``
    int32; the number of pixels each row shares with each window of the level, ``(P, D)``, 1
    where it is 0 (no pair the loop reads); and the same for the band map, ``(D,)``, or ``None``
    when S3 takes no correction. With one mask per batch element (maths.md M-MASK-BATCH), whose
    counts are ``(Nb, D, D)``, the last two are ``(Nb, 1, P, D)`` and ``(Nb, 1, 1, D)``. Shared by
    the two geometries."""
    counts = np.where(means.counts > 0, means.counts, 1.0)
    own = np.repeat(np.asarray(means.arm_windows, dtype=np.int64), rows_per_arm)
    band = means.band_window
    if counts.ndim == 3:
        of_elements = None if band is None else real(counts[:, None, None, band])
        return index(own), real(counts[:, None, own]), of_elements
    of_band = None if band is None else real(counts[band])
    return index(own), real(counts[own]), of_band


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

    def valid() -> Any:
        if plan.mask is None:
            return None
        # One map per batch element broadcasts over the channels.
        return boolean(~(plan.mask[:, None] if plan.elements else plan.mask))

    def counts() -> dict[Any, Any]:
        if not plan.elements:
            return {}
        lowpass = [key for key in plan.s4 if key[0] == key[1] and key[2] == plan.J]
        found: dict[Any, MeanWeights] = {
            ("moments",): plan.moments,
            **{("S1", j): w for j, w in plan.first_layer.items()},
            **{("S4", *key): plan.s4[key] for key in lowpass},
        }
        return {key: real(np.asarray(w.divisor)) for key, w in found.items()}

    gather = gather_single_domain(plan)
    corners = {
        j3: tuple(gram_corners(s.rows, plan.arms_at(j3), plan.n_channels) for s in segments)
        for j3, segments in gather.s4.items()
    }

    return STFiltersSingleDomain(
        wavelets=plan.wavelets._build_filters(backend_name, dtype, device, tables),
        valid=valid(),
        moments=weights(plan.moments),
        first_layer={j: weights(w) for j, w in plan.first_layer.items()},
        second_layer={
            j3: real(np.stack(maps.windows)) if maps.windows else None
            for j3, maps in plan.second_layer.items()
        },
        s3_denominators={j3: tuple(real(s.denominators) for s in g) for j3, g in gather.s3.items()},
        s4_corners={j3: tuple(index(c) for c, _ in found) for j3, found in corners.items()},
        s4_offsets={j3: tuple(index(o) for _, o in found) for j3, found in corners.items()},
        s4_denominators={j3: tuple(real(s.denominators) for s in g) for j3, g in gather.s4.items()},
        s4_pack=tuple((index(p.within), index(p.kinds), index(p.starts)) for p in gather.s4_packs),
        s3_pack=tuple((index(p.within), index(p.kinds), index(p.starts)) for p in gather.s3_packs),
        spectrum=None
        if plan.spectrum is None
        else build_spectrum_filters_cartesian(
            plan.spectrum,
            plan.mask,
            spectrum_pairs(plan._layout()),
            plan.n_channels,
            backend,
            dtype,
            device,
        ),
        centring={
            j3: centring_tables(
                means, [n_l * plan.n_channels for (n_l,) in plan.arms_at(j3)], real, index
            )
            for j3, means in plan.centring.second_layer.items()
        },
        counts=counts(),
        _plan_key=plan._key,
    )


# ---------------------------------------------------------------------- tensor products


@dataclass(frozen=True, eq=False)
class _FilterFieldsTensorProd:
    """The fields of :class:`STFiltersTensorProd`, internal to ESTEL."""

    wavelets: tuple[WaveletFilters, ...]
    """The arrays of the wavelet operator of each block: its bank and smoothing kernel."""
    arm_crops: dict[ScaleTensorProd, tuple[Any, ...]]
    """Per scale j3, per block, the crops of the arms along that block,
    ``(n_arms, *shape of the block)``, or ``None`` (``SecondLayerScale.arm_crops``)."""
    band_crops: dict[ScaleTensorProd, tuple[Any, ...]]
    """Per scale j3, per block, the crop of the band map, or ``None``."""
    s3_rows: dict[ScaleTensorProd, tuple[Any, ...]]
    """Per j3, per segment of S3 (``SecondLayerScale.s3_segments``), the rows of the S3 sums that
    are its chunks (int32), when the arms of j3 have one orientation shape; ``None`` otherwise."""
    s3_corners: dict[ScaleTensorProd, tuple[Any, ...]]
    """Per j3, per segment, when the arms have uneven numbers of orientations, the corners of its
    chunks in the product of the arms with the band map, and :attr:`s3_offsets` the offsets of
    their orientations (int32; ``scattering._loop.gram_s3_corners``); ``None`` otherwise."""
    s3_offsets: dict[ScaleTensorProd, tuple[Any, ...]]
    s3_denominators: dict[ScaleTensorProd, tuple[Any, ...]]
    """Per j3, per segment, the denominators of its chunks, in the operator's dtype."""
    s4_corners: dict[ScaleTensorProd, tuple[Any, ...]]
    """Per j3, per segment of S4, the corners of its chunks in the Gram product, and
    :attr:`s4_offsets` the offsets of their orientations (int32;
    ``scattering._loop.gram_corners``, from ``SecondLayerScale.s4_rows``)."""
    s4_offsets: dict[ScaleTensorProd, tuple[Any, ...]]
    s4_denominators: dict[ScaleTensorProd, tuple[Any, ...]]
    s4_pack: tuple[ChunkTables, ...]
    """The tables of the packing of S4 into its floats (``statistics._layout.pack``), one per run
    of segments of one orientation shape (``statistics._layout.pack_runs``)."""
    s3_pack: tuple[ChunkTables, ...]
    """The same for S3 (``statistics._layout.GatherTensorProd``)."""
    valid: Any = None
    """With missing values, the valid pixels of the field at full resolution (bool), of the
    spatial shape, which broadcasts over the field ``(Nb, Nc, *spatial)``; ``None`` otherwise."""
    moments: Any = None
    """With missing values, the 0/1 weights of mean and var (``LoopTensorProd.moments_weights``),
    of the spatial shape, in the operator's dtype; ``None`` otherwise."""
    first_layer: dict[ScaleTensorProd, Any] = field(default_factory=dict)
    """With missing values, per scale of S1 and S2 with a pixel, the window of its means
    (``FirstLayerScale.weights``), of the spatial shape at its level; empty without missing
    values."""
    windows: dict[ScaleTensorProd, Any] = field(default_factory=dict)
    """With missing values, per scale j3 of J', the distinct windows of the maps of its level
    (``SecondLayerScale.windows``), ``(D, *spatial at j3)``; empty without missing values."""
    centring: dict[ScaleTensorProd, tuple[Any, Any, Any]] = field(default_factory=dict)
    """Per scale j3 of J' whose S3 and S4 are corrected (``SecondLayerScale.means``; maths.md
    M-COV), the tables of the means of its maps (:func:`centring_tables`)."""
    first_steps: dict[tuple[ScaleTensorProd, int], tuple[Any, Any]] = field(default_factory=dict)
    """With missing values, the maps of the steps of the first layer
    (``LoopTensorProd.first_steps``), the valid pixels (bool) and the reweighting, of the spatial
    shape; empty without missing values."""
    first_phi: dict[ScaleTensorProd, tuple[Any, Any]] = field(default_factory=dict)
    """With missing values, the maps of the low-pass filter of the first layer
    (``LoopTensorProd.first_phi``), as :attr:`first_steps`."""
    second_steps: dict[Any, tuple[Any, Any]] = field(default_factory=dict)
    """With missing values, the maps of the steps of the second layer
    (``LoopTensorProd.second_steps``), ``(n_arms, 1, *spatial)`` each, which broadcasts over the
    stack of the arms ``(…, n_arms, rows, *spatial)``; empty without missing values."""
    second_phi: dict[Any, tuple[Any, Any]] = field(default_factory=dict)
    """With missing values, the maps of the low-pass filter of the second layer
    (``LoopTensorProd.second_phi``), as :attr:`second_steps`."""
    spectrum: SpectrumEstimatorFiltersTensorProd | None = None
    """The static arrays of the power spectrum (maths.md §3.13), or ``None`` without it."""


@dataclass(frozen=True, eq=False)
class STFiltersTensorProd(_FilterFieldsTensorProd, STFilters):
    """The :class:`STFilters` of a tensor product (transfer document, Part II, §12.6; task T3.2):
    what ``STOperatorTensorProd.filters`` gives. Backend arrays in the operator's dtype, built once
    from the plan (:func:`build_filters_tensor_prod`); a pytree whose leaves are the arrays and
    whose static part is the key of its plan (:func:`_register_filters`). Its tables grow with
    the chunks of the segments, never with the coefficients; its pixel arrays are maps of one
    block without missing values, and maps of the product grid with them (maths.md
    M-MASK-TENSORPROD)."""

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

    def boolean(a: NDArray[Any]) -> Any:
        return backend.asarray(np.asarray(a, dtype=bool), "bool", device)

    def stacked(a: NDArray[Any]) -> NDArray[Any]:
        # (n_arms, *spatial) -> (n_arms, 1, *spatial): it broadcasts over a stack of arms.
        return np.reshape(a, (a.shape[0], 1, *a.shape[1:]))

    mask = plan.mask
    second = loop.second_layer
    nc = plan.n_channels
    s3 = {s.j3: segments_tensor_prod(s.s3_rows, s.s3_denominators, s.s3_segments) for s in second}
    s4 = {s.j3: segments_tensor_prod(s.s4_rows, s.s4_denominators, s.s4_segments) for s in second}
    uniform = {s.j3: len(set(s.arm_shapes)) == 1 for s in second}
    s3_corners = {
        s.j3: tuple(
            None if uniform[s.j3] else gram_s3_corners(rows, s.arm_shapes, nc)
            for rows, _ in s3[s.j3]
        )
        for s in second
    }
    s4_corners = {
        s.j3: tuple(gram_corners(rows, s.arm_shapes, nc) for rows, _ in s4[s.j3]) for s in second
    }
    gather = gather_tensor_prod(plan)
    # The runs of a family with equal tables share one array (``_layout.pack_runs``), and so one
    # array of the backend.
    within = {id(p.within): index(p.within) for p in (*gather.s3_packs, *gather.s4_packs)}

    def packing(packs: tuple[Pack, ...]) -> tuple[ChunkTables, ...]:
        return tuple((within[id(p.within)], index(p.kinds), index(p.starts)) for p in packs)

    return STFiltersTensorProd(
        wavelets=build_wavelet_filters_tensor_prod(plan.wavelets, backend_name, dtype, device),
        arm_crops={s.j3: tuple(real(c) for c in s.arm_crops) for s in second},
        band_crops={s.j3: tuple(real(c) for c in s.band_crops) for s in second},
        s3_rows={
            j3: tuple(index(rows) if uniform[j3] else None for rows, _ in found)
            for j3, found in s3.items()
        },
        s3_corners={
            j3: tuple(None if c is None else index(c[0]) for c in found)
            for j3, found in s3_corners.items()
        },
        s3_offsets={
            j3: tuple(None if c is None else index(c[1]) for c in found)
            for j3, found in s3_corners.items()
        },
        s3_denominators={j3: tuple(real(d) for _, d in found) for j3, found in s3.items()},
        s4_corners={j3: tuple(index(c) for c, _ in found) for j3, found in s4_corners.items()},
        s4_offsets={j3: tuple(index(o) for _, o in found) for j3, found in s4_corners.items()},
        s4_denominators={j3: tuple(real(d) for _, d in found) for j3, found in s4.items()},
        s4_pack=packing(gather.s4_packs),
        s3_pack=packing(gather.s3_packs),
        valid=None if mask is None else boolean(~mask),
        moments=real(loop.moments_weights),
        first_layer={f.scale: real(f.weights) for f in loop.first_layer if f.weights is not None},
        windows={s.j3: real(s.windows) for s in second if s.windows is not None},
        centring={
            s.j3: centring_tables(
                s.means, [math.prod(shape) * nc for shape in s.arm_shapes], real, index
            )
            for s in second
            if s.means is not None
        },
        first_steps={key: (boolean(v), real(w)) for key, (v, w) in loop.first_steps.items()},
        first_phi={key: (boolean(v), real(w)) for key, (v, w) in loop.first_phi.items()},
        second_steps={
            key: (boolean(stacked(valid)), real(stacked(reweight)))
            for key, (valid, reweight) in loop.second_steps.items()
        },
        second_phi={
            key: (boolean(stacked(valid)), real(stacked(reweight)))
            for key, (valid, reweight) in loop.second_phi.items()
        },
        spectrum=None
        if plan.spectrum is None
        else build_spectrum_filters_tensor_prod(
            plan.spectrum, mask, spectrum_pairs(plan._layout()), nc, backend, dtype, device
        ),
        _plan_key=plan._key,
    )


def segments_tensor_prod(
    rows: NDArray[np.int64], denominators: NDArray[np.float64], sizes: tuple[int, ...]
) -> tuple[tuple[NDArray[np.int64], NDArray[np.float64]], ...]:
    """The rows and denominators of the chunks of one scale j3 of a tensor product
    (``SecondLayerScale.s3_rows``, ``s4_rows``), cut into its segments, one per orientation shape
    (``SecondLayerScale.s3_segments``, ``s4_segments``), in NumPy: the loop reads each segment
    apart (``_loop.gram_chunk_sums``)."""
    stops = np.cumsum(np.asarray(sizes, dtype=np.int64))
    starts = stops - np.asarray(sizes, dtype=np.int64)
    return tuple(
        (rows[int(a) : int(b)], denominators[int(a) : int(b)])
        for a, b in zip(starts, stops, strict=True)
    )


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
