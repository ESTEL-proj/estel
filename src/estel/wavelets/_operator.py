"""``WaveletOperator``: the only way to the wavelets and to the levels of the pyramid
(reference, §2.3; transfer document, Part II, §12.5; task T2.10).

Internal: ESTEL computes scattering statistics, and STL's ``data.get_wavelet_op()`` has no public
counterpart (transfer document, Part IV, §22, "Wavelet operator, internal"). ``STOperator``, its
plan and its loop go through this module for everything that depends on the wavelets and on the
geometry: level by level, the convolution by the wavelets, the downsampling, the level of each scale
and the shape of each level, the border rule (maths.md M-CROP, on 1D and 2D data and on each block
of a tensor product), the mask rules (M-MASK, M-DOWN-MASK-LINEAR; M-DOWN-MASK on a tensor product),
and the defaults of J and L (M-DEF, M-DEF-1D). They see scales, levels, maps and weights only.

Like ``STOperator``, the wavelet operator is a static part plus arrays, applied by pure
functions:

* :class:`WaveletPlanSingleDomain`, the static part, held by the ``STPlan``: built once, in NumPy
  float64, never traced (tag N of reference, §9.4); immutable and hashable. It holds the level at
  which each scale is computed, the levels and their shapes, how the low-pass filter is realised,
  the masks and reweighting maps of the data (``estel.data._masks``), and the rules of borders and
  masks.
* :class:`WaveletFilters`, the arrays, held by the ``STFilters``: the wavelet bank, or the tables
  of the level, the smoothing kernel, or the tables of the decimation, and the maps of the
  missing values at each level, on the operator's backend and dtype.
* :class:`WaveletOperator`, which binds the two to data, read for their geometry and backend
  only: :meth:`WaveletOperator.apply` and :meth:`WaveletOperator.downsample` are the pure
  functions the loop calls, on maps, scales and levels; on single-domain data,
  :meth:`WaveletOperatorSingleDomain.mean_weights` gives the plan the weights of its means, and
  on a tensor product ``WaveletOperatorTensorProd.block_crop`` the crop of each block, of the
  width :meth:`WaveletPlanSingleDomain.crop_width` of that block (M-CROP).

The plans and the filters follow the tree of geometries (reference, §2.3.1). :class:`WaveletPlan`,
abstract, is the root of the plans: :class:`WaveletPlanSingleDomain`, abstract, with its leaves
:class:`WaveletPlanCartesian` and ``_operator_healpix.WaveletPlanHealpix``, and
``_operator_tensor_prod.WaveletPlanTensorProd``, which holds the plans of its blocks.
:class:`WaveletFilters`, abstract, is the root of the filters of every single-domain geometry,
:class:`WaveletFiltersCartesian` and ``_operator_healpix.WaveletFiltersHealpix``; a tensor product
holds one per block. :class:`WaveletOperator`, abstract, is the root of the operators:
:class:`WaveletOperatorSingleDomain`, for 1D, 2D and HEALPix data, and
``_operator_tensor_prod.WaveletOperatorTensorProd``, which composes the operators of its
blocks. Code that takes any plan, any filters or any operator names the root, and reads the
filters only through their hooks; an abstract class cannot be built.

The code proper to each geometry stays in the hooks of its ``Data`` subclass and in the NumPy
functions that build its tables. Only this module calls the hooks of filtering and
downsampling, ``_conv(x, tables, level)``, ``_downsample(x, weights, level)`` and
``_crop_weights(level, border, end)``, and only this module reads the banks of ``estel.wavelets``
and the mask builders of ``estel.data``: CI checks it (reference, §2.4). A tensor product composes
the plans and arrays of its blocks in ``_operator_tensor_prod.py``, whose operator calls the hooks
of ``DataTensorProd`` block by block. The low-pass filter is described here, the smoothing of a
downsampling step without its stride at the level of the last scale (maths.md M-LOWPASS):
:meth:`WaveletOperatorSingleDomain.lowpass` on 1D, 2D and HEALPix data,
``WaveletOperatorTensorProd.lowpass`` on tensor products.

**Scales and levels** (maths.md M-NOT; transfer document, Part III, §19.12, point 5): a scale ``j``
indexes a wavelet, a level ``d`` a resolution, the data downsampled ``d`` times. The plan holds the
level at which each scale is computed, :attr:`WaveletPlanSingleDomain.scale_levels`, and everything
else reads it there: in 1.0.0 scale ``j`` is computed at level d = j (STL's ``j_to_dg``), and
:func:`build_wavelet_plan_single_domain` is the one place that says so.
"""

from __future__ import annotations

import functools
import math
from abc import ABC, abstractmethod
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType
from typing import Any, ClassVar, Literal, NamedTuple, Self, TypeVar, cast

import numpy as np
from numpy.typing import NDArray

from .._config import FloatDType, default_device, default_dtype
from ..backend import _registry
from ..backend._protocol import DType
from ..data._base import Data, DownsampleWeights, _StaticMask
from ..data._healpix import DataHealpix
from ..data._masks import (
    BoolMap,
    MaskMaps,
    RealMap,
    build_mask_maps_cartesian,
    downsample_step_cartesian,
    stack_mask_maps,
)
from ..data._static import read_only
from ..data._tensor_prod import DataTensorProd
from ._banks_cartesian import (
    KERNEL_SIZE_CARTESIAN,
    WAVELETS_CARTESIAN,
    _check_size_cartesian,
    smoothing_kernel_cartesian,
    wavelet_bank_cartesian,
)
from ._banks_healpix import KERNEL_SIZE_HEALPIX
from ._checks import _check_n_orientations, _is_int

History = tuple[int, ...]
"""The scales (not levels) of the convolutions applied to an operand, in order: ``()`` for the
field, ``(j,)`` for first-layer data, ``(j2, j3)`` for second-layer data (STL's
``conv_history``). On data with the low-pass scale, the scale J is that of the low-pass filter Φ
(maths.md M-LOWPASS): ``(J,)`` the low-pass map of the field, ``(j1, J)`` that of the modulus of
scale j1, ``(J, J)`` that of the modulus of the low-pass map."""

Level = tuple[int, ...]
"""A level of any geometry, as a tuple: ``(d,)`` for single-domain data, the multi-index
d = (d₀, …, d_{B-1}) of a tensor product, the field downsampled d_a times along block a
(maths.md M-NOT, M-NOT-TENSORPROD; the segments of ``statistics._layout``)."""

Box = tuple[tuple[int, int], ...]
"""A rectangle of pixels of a level: its bounds ``(start, stop)`` on each spatial axis."""

WindowKind = Literal["full", "slice", "weights"]
"""The kinds of the window of a mean (maths.md M-WIN)."""

COMPLEX: dict[FloatDType, DType] = {"float32": "complex64", "float64": "complex128"}

_K = TypeVar("_K", bound=Hashable)


# ---------------------------------------------------------------------- rules


def border_width_cartesian(history: History, level: int, kernel_size: int, pbc: bool) -> int:
    """The border β of maths.md M-BORDER ("fully flexible"), in pixels at ``level``, of data
    convolved at the scales ``history`` (STL ``_get_crop_border_size_fully_flexible``). Since
    LF57 no mean of ESTEL takes it (M-CROP, :meth:`WaveletPlanSingleDomain.crop_width`): it stays
    as STL's rule, which the parity fixtures of the plan record. As in
    M-BORDER, ``j``, ``j2`` and ``j3`` below are scales and ``d`` is ``level``: the exponents
    are differences of levels written with scales, exact while scale j is computed at level
    d = j (maths.md OP-62).

    * no convolution, or ``pbc``: 0;
    * one convolution at ``j``: ⌈2^(j-d) · ⌊K/2⌋⌉;
    * two convolutions at ``j2`` then ``j3``: β₁ = ⌈2^(j2-j3) · ⌊K/2⌋⌉, then
      ⌈2^(j3-d) · (β₁ + ⌊K/2⌋)⌉.
    """
    half = kernel_size // 2
    if pbc or not history:
        return 0
    if len(history) == 1:
        return math.ceil(2.0 ** (history[0] - level) * half)
    if len(history) == 2:
        first = math.ceil(2.0 ** (history[0] - history[1]) * half)
        return math.ceil(2.0 ** (history[1] - level) * (first + half))
    raise ValueError(
        f"history={history}: the scattering transform convolves at most twice, so a history "
        "has 0, 1 or 2 scales (maths.md M-BORDER)."
    )


CROP_EPSILON_CARTESIAN = 0.05
"""ε of maths.md M-CROP: a pixel leaves the window of a map where the padding carries more
than this share of its value. A constant of ESTEL, not an option."""


def _fraction_step_cartesian(
    f: NDArray[np.float64], moduli: NDArray[np.float64], before: int, after: int, stride: int
) -> NDArray[np.float64]:
    """One operation of maths.md M-CROP on the padded fractions ``f``, ``(lead, *spatial)``,
    of a non-periodic map: the correlation of that operation with the moduli of its taps,
    ``moduli``, over their sum, on ``f`` padded by ``before`` and ``after`` pixels of 1 on each
    spatial axis, keeping one pixel in ``stride``. A wavelet (M-CONV): ⌊K/2⌋ on each side,
    stride 1; a downsampling (M-DOWN): 2 before, 3 after, stride 2. A loop over the taps of one
    kernel, in NumPy, when a plan is built."""
    ndim = moduli.ndim
    lead = f.ndim - ndim
    spatial = f.shape[lead:]
    padded = np.pad(f, [(0, 0)] * lead + [(before, after)] * ndim, constant_values=1.0)
    total = np.zeros((*f.shape[:lead], *(-(-n // stride) for n in spatial)))
    for tap in np.ndindex(moduli.shape):
        window: tuple[Any, ...] = (
            ...,
            *(slice(t, t + n, stride) for t, n in zip(tap, spatial, strict=True)),
        )
        total = total + float(moduli[tap]) * padded[window]
    out: NDArray[np.float64] = total / moduli.sum()
    return out


def _rectangle_width_cartesian(fraction: NDArray[np.float64]) -> int:
    """β of maths.md M-CROP ("The crop"): the smallest width such that the fraction is at most
    ε on the level without β pixels at both ends of each axis. A pixel n with f > ε needs
    β > its distance to the nearest end of any axis, min over i of min(n_i, N_i - 1 - n_i), so β
    is the largest of these distances plus 1, 0 when no pixel exceeds ε. When every pixel
    needs it, β reaches ⌈min N / 2⌉ and the window is empty: the width is not reduced (OP-13
    is removed)."""
    distance = np.full(fraction.shape, min(fraction.shape), dtype=np.int64)
    for axis, n in enumerate(fraction.shape):
        index = np.arange(n)
        shape = [n if a == axis else 1 for a in range(fraction.ndim)]
        distance = np.minimum(distance, np.minimum(index, n - 1 - index).reshape(shape))
    exceeding = distance[fraction > CROP_EPSILON_CARTESIAN]
    return int(np.max(exceeding)) + 1 if exceeding.size else 0


@functools.lru_cache(maxsize=32)
def crop_widths_cartesian(
    spatial: tuple[int, ...],
    n_orientations: int,
    kernel_size: int,
    scale_levels: tuple[int, ...],
) -> Mapping[tuple[History, int], int]:
    """The widths β of maths.md M-CROP of the maps of non-periodic 1D or 2D data of
    full-resolution shape ``spatial``: for each history ``(j,)`` and ``(j2, j3)``, j2 ≤ j3, the
    width of the window of the map at the level of its last scale, where its means are taken
    (M-S1 to M-S4), keyed ``(history, level)``; and for each ``(j,)`` at the level of the last
    scale too, the width β of the modulus of scale j that the low-pass filter smooths there
    (M-LOWPASS, "Windows").

    The padded fraction f starts at 0 on the field at level 0; a downsampling, from one level to
    the next, and a wavelet ψ_l at the level of its scale apply :func:`_fraction_step_cartesian`
    with the moduli of the smoothing kernel (M-SMOOTH-2D, M-SMOOTH-1D) or of ψ_l (M-WAV-2D,
    M-WAV-1D); the modulus leaves f unchanged. f is computed for every orientation index, l for
    one filtering and (l2, l3) for two, and the largest is kept, pixel by pixel: one fraction
    per map, and one width per map from :func:`_rectangle_width_cartesian`. The low-pass filter
    (:meth:`WaveletPlanCartesian.crop_sides`) and the mask are not counted (M-CROP). NumPy
    float64, once per configuration: the
    fractions of a first filtering are shared by every second filtering of it.
    """
    ndim = len(spatial)
    smoothing = np.abs(smoothing_kernel_cartesian(ndim))
    wavelets = np.abs(wavelet_bank_cartesian(ndim, n_orientations, kernel_size))
    half = kernel_size // 2

    def down(f: NDArray[np.float64]) -> NDArray[np.float64]:
        return _fraction_step_cartesian(f, smoothing, 2, 3, 2)

    def filtered(f: NDArray[np.float64]) -> NDArray[np.float64]:
        """The fractions after each ψ_l, on a new axis before the spatial ones."""
        steps = [_fraction_step_cartesian(f, k, half, half, 1) for k in wavelets]
        return np.stack(steps, axis=-1 - ndim)

    def record(history: History, f: NDArray[np.float64], level: int) -> None:
        """The width of ``history`` at ``level``, f its fractions there, one per orientation
        index: the largest of them, pixel by pixel, gives the window."""
        peak = f.reshape(-1, *f.shape[f.ndim - ndim :]).max(axis=0)
        widths.append(((history, level), _rectangle_width_cartesian(peak)))

    widths: list[tuple[tuple[History, int], int]] = []
    fields = [np.zeros(spatial)]  # the field at each level, f = 0 at level 0
    for _ in range(max(scale_levels)):
        fields.append(down(fields[-1]))
    for j2, level2 in enumerate(scale_levels):
        first = filtered(fields[level2])
        record((j2,), first, level2)
        current = level2  # the level of ``first``, downsampled towards that of j3
        for j3 in range(j2, len(scale_levels)):
            for _ in range(current, scale_levels[j3]):
                first = down(first)
            current = scale_levels[j3]
            record((j2, j3), filtered(first), current)
        record((j2,), first, current)
    return MappingProxyType(dict(widths))


def default_scales_cartesian(data: Data) -> int:
    """J = ⌊log₂ min N⌋ - 2 (maths.md M-DEF, M-DEF-1D), at least 1."""
    return default_scales_of_cartesian(data.shape[2:])


def default_scales_of_cartesian(
    spatial: tuple[int, ...],
    name: str = "J",
    what: str = "the data",
    *,
    tensor_prod: bool = False,
) -> int:
    """J = ⌊log₂ min N⌋ - 2 on a grid of full-resolution shape ``spatial``, at least 1: the
    default of Cartesian data (maths.md M-DEF, M-DEF-1D) and of each block of a tensor product
    (M-DATA-TENSORPROD, M-DEF-TENSORPROD), one rule. ``name`` (J, or J_a for block a) and ``what``
    name the number of scales and the grid in the message; ``tensor_prod`` makes it cite
    M-DEF-TENSORPROD instead of M-DEF."""
    smallest = min(spatial)
    n = math.floor(math.log2(smallest)) - 2
    if n < 1:
        raise ValueError(
            f"the default {name} = ⌊log2 {smallest}⌋ - 2 = {n} is below 1: {what} is too small "
            f"for the default (maths.md {_rules_cartesian(tensor_prod)[0]}). Pass {name} "
            "explicitly, or use larger data."
        )
    return n


def default_orientations_cartesian(data: Data) -> int:
    """L = 4 in 2D, 1 in 1D (maths.md M-DEF, M-DEF-1D)."""
    return 4 if data._geometry == "2d" else 1


@dataclass(frozen=True, eq=False)
class MeanWeights:
    """The static weights of one mean (maths.md M-MEAN, M-CROP, M-MASK).

    The mean of an array ``a`` at ``level`` is ``sum(weights · a) / denominator`` over the
    spatial axes (reference, §3.1.1), which is STL's ``maskmean`` of the cropped array.
    """

    level: int
    """The resolution level of the mean."""
    border: int
    """The width of the crop at the start of each axis, in pixels at ``level`` (M-CROP; 0 on
    HEALPix): the larger of the widths of the operands, never reduced to fit the grid."""
    border_end: int
    """The same at the end of each axis: :attr:`border`, but for the means of low-pass maps
    (M-LOWPASS, "Windows")."""
    weights: RealMap
    """1 on the pixels that enter the mean, 0 on the border crop and on invalid pixels; a
    read-only float64 array of the spatial shape at ``level``. The means of one call to
    ``WaveletOperatorSingleDomain.mean_weights`` with the same level, borders and invalid pixels
    share one array: the weights are stored once per distinct level, borders and mask."""
    denominator: float
    """The number of pixels that enter the mean, ``weights.sum()``, at least 1: a mean with
    no valid pixel has no ``MeanWeights`` (OP-3)."""
    box: Box | None = None
    """When the window is a rectangle, its bounds ``(start, stop)`` on each spatial axis:
    ``weights`` is 1 inside and 0 outside, and the mean is a sum over a slice, or over the
    whole grid, with no weights (maths.md M-WIN). ``None`` when it is not: data with
    missing values."""
    counts: NDArray[np.float64] | None = None
    """With one mask per batch element (maths.md M-MASK-BATCH), ``(Nb,)``: the number of pixels
    that enter the mean of each element, 1 for an element that does not have it, whose window is
    empty; :attr:`weights` is then ``(Nb, *level)`` and :attr:`denominator` the largest of
    them. ``None`` otherwise."""

    @property
    def divisor(self) -> float | NDArray[np.float64]:
        """What divides the sum: :attr:`denominator`, or :attr:`counts`, one per element."""
        return self.denominator if self.counts is None else self.counts

    @property
    def kind(self) -> WindowKind:
        """The kind of the window (maths.md M-WIN; transfer document, Part III, §19.12, point 1):
        ``"full"``, every pixel of the level; ``"slice"``, a rectangle; ``"weights"``, a 0/1
        map."""
        if self.box is None:
            return "weights"
        whole = all(b == (0, n) for b, n in zip(self.box, self.weights.shape, strict=True))
        return "full" if whole else "slice"


# ---------------------------------------------------------------------- the abstract classes


def _refuse_abstract(cls: type, family: str) -> None:
    """Raise when ``cls`` is one of the abstract classes of the wavelets: those that set
    ``_abstract`` in their own body (reference, §2.3.1)."""
    if cls.__dict__.get("_abstract", False):
        raise TypeError(
            f"{cls.__name__} is an abstract class of the {family} (reference, §2.3.1) and cannot "
            "be "
            "built: build an operator, estel.STOperator(data, ...) or "
            "estel.STOperatorTensorProd(data, ...), which builds those of the geometry of its "
            "data."
        )


class WaveletPlan(ABC):
    """The static part of a wavelet operator, of any geometry, held by the ``STPlan``
    (reference, §2.3.1): abstract, the root of the wavelet plans. Its children are
    :class:`WaveletPlanSingleDomain`, abstract, and ``_operator_tensor_prod.WaveletPlanTensorProd``,
    which holds the plans of its blocks. Every plan is NumPy only, frozen and hashable; two
    plans are equal, and hash equal, when they are of one class and their ``_key`` are."""

    __slots__ = ()

    _abstract: ClassVar[bool] = True
    _key: tuple[Any, ...]

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        _refuse_abstract(cls, "wavelet plans")
        return super().__new__(cls)

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WaveletPlan):
            return NotImplemented
        return type(self) is type(other) and self._key == other._key


# ---------------------------------------------------------------------- the static part


@dataclass(frozen=True, eq=False)
class WaveletPlanSingleDomain(WaveletPlan):
    """The static part of a wavelet operator of single-domain data, held by the ``STPlan``
    (transfer document, Part II, §12.6; reference, §2.3.1): abstract, the fields and the rules
    shared by every single-domain plan, the low-pass filter included (LF6). Its leaves are
    :class:`WaveletPlanCartesian`, for 1D and 2D data, and
    ``_operator_healpix.WaveletPlanHealpix``.

    Never built itself: the builders build its leaves, :func:`build_wavelet_plan_single_domain` a
    :class:`WaveletPlanCartesian` or a ``WaveletPlanHealpix``. NumPy only, immutable and
    hashable. Two wavelet plans are equal, and hash equal, when they were built from the same
    parameters and the same static metadata of the data (geometry, spatial shape, ``pbc``,
    mask).
    """

    _abstract: ClassVar[bool] = True

    geometry: type[Data]
    """The geometry of the data, the Data subclass the plan was built for."""
    J: int
    """The number of scales."""
    L: int
    """The number of orientations."""
    kernel_size: int
    """K, the size of the wavelet kernels on every spatial axis."""
    ndim: int
    """The number of spatial axes of the geometry."""
    spatial_shape: tuple[int, ...]
    """The spatial shape of the data at full resolution."""
    pbc: bool
    """Whether the boundary conditions are periodic."""
    mask: NDArray[np.bool_] | None
    """The missing values of the data (True = missing), read-only, or ``None``; ``(Nb, *spatial)``
    with one mask per batch element (maths.md M-MASK-BATCH), as every map of :attr:`masks`."""
    nan_threshold: float
    """τ, 0.33 in every geometry (M-DOWN-MASK-LINEAR, OP-12). The plan of a block of a tensor
    product holds it too, but no mask: the masks of the product have thresholds of their own
    (``_masks.NAN_THRESHOLDS_TENSOR_PROD``)."""
    scale_levels: tuple[int, ...]
    """For each scale ``j`` of 0 … J-1, the resolution level at which it is computed: the
    level of the data its wavelet convolves, and of the maps that convolution gives. In 1.0.0,
    level d = j (STL's ``j_to_dg``); voices (LF41) change this field only. The low-pass scale J
    has its own, :attr:`lowpass_level`; :meth:`level_of` gives that of any scale."""
    levels: tuple[int, ...]
    """The resolution levels the loop goes through, in order: 0 … the largest of
    :attr:`scale_levels` (0 … J-1 in 1.0.0)."""
    level_shapes: tuple[tuple[int, ...], ...]
    """The spatial shape at each level of :attr:`levels`."""
    lowpass_level: int
    """The level at which the low-pass filter is read: that of the last wavelet scale, J-1, where
    the smoothing of the next downsampling step is applied without its stride (maths.md
    M-LOWPASS), on 1D, 2D and HEALPix data and along every block of a tensor product. A plan
    built without it (``_wavelet_plan_cartesian(..., lowpass=False)``, which only tests do) has
    a ``lowpass_level`` of J, one past its :attr:`levels`."""
    masks: MaskMaps | None
    """The static masks and reweighting maps of the data (M-DOWN-MASK-LINEAR, M-MASK), or ``None``
    when no value is missing."""
    _key: tuple[Any, ...] = field(repr=False)

    @property
    def has_lowpass(self) -> bool:
        """Whether the plan goes down to :attr:`lowpass_level`, so that the low-pass filter is
        computed: always on 1D, 2D and HEALPix data and on every block of a tensor product
        (maths.md M-LOWPASS, M-LP)."""
        return self.lowpass_level in self.levels

    def level_of(self, j: int) -> int:
        """The level of scale ``j``: that of a wavelet scale, j < J, or of the low-pass filter,
        j = J (:attr:`scale_levels`, :attr:`lowpass_level`)."""
        return self.lowpass_level if j == self.J else self.scale_levels[j]

    @property
    def wavelet_levels(self) -> tuple[int, ...]:
        """The levels of the wavelet scales and those between them: 0 … the level of the last
        wavelet scale, without the level of the low-pass filter."""
        return tuple(d for d in self.levels if d <= max(self.scale_levels))

    @abstractmethod
    def bank(self) -> NDArray[np.complex128]:
        """The wavelet bank of the geometry, NumPy complex128. Raises a ``ValueError`` when the
        geometry has no bank with ``L`` orientations."""

    @abstractmethod
    def _build_filters(
        self, backend_name: str, dtype: FloatDType, device: Any, tables: Any = None
    ) -> WaveletFilters:
        """The arrays of this plan on the backend ``backend_name``, cast once to ``dtype`` on
        ``device``: a hook, so that the operator and the ``STPlan`` build the filters of every
        geometry with one call (Cartesian: :func:`build_wavelet_filters_cartesian`; HEALPix:
        ``_operator_healpix.build_wavelet_filters_healpix``). ``tables``: those
        :func:`build_wavelet_plan_with_tables_single_domain` returned with this plan, or
        ``None``."""

    @abstractmethod
    def crop_width(self, history: History, level: int) -> int:
        """The width β of the window of a map of single-domain data, or of a block of a tensor
        product along that block, in pixels at ``level``, convolved at the scales ``history``
        (M-CROP on 1D and 2D data and blocks, 0 on HEALPix)."""

    def crop_sides(self, history: History, level: int) -> tuple[int, int]:
        """The widths of the window of a map of single-domain data at the start and at the end of
        each axis, in pixels at ``level``: :meth:`crop_width` twice, but for a low-pass map on
        non-periodic 1D and 2D data (:meth:`WaveletPlanCartesian.crop_sides`)."""
        width = self.crop_width(history, level)
        return width, width

    @property
    @abstractmethod
    def proves_zero_mean(self) -> bool:
        """Whether every wavelet map of this plan is proved to have a zero mean over its window,
        so that no covariance of such maps is corrected (maths.md M-COV, "What the plan
        centres"): periodic Cartesian data without a mask; never on HEALPix. The low-pass map of
        the field, Φ x, is proved to have one under the same condition; the low-pass map of a
        modulus never."""

    def invalid(self, history: History, level: int) -> BoolMap | None:
        """The invalid pixels at ``level`` of data convolved at the scales ``history``
        (M-MASK; STL ``_find_mask``), or ``None`` when no value is missing."""
        if self.masks is None:
            return None
        return _invalid(self.masks, self.scale_levels, history, level)

    def check_downsample(self, level: object, history: object = ()) -> None:
        """Raise unless a downsampling step from ``level`` exists for a map with the
        ``history`` given: ``()`` for the field, ``(j,)`` for first-layer data convolved at
        scale ``j``, computed at ``level`` or before. Second-layer data, a history of two
        scales, are never downsampled."""
        steps = self.wavelet_levels[:-1]
        if not _is_int(level) or level not in steps:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"downsample(level={level!r}): the loop downsamples from the levels "
                f"{self.levels[0]} … {steps[-1] if steps else -1} (J = {self.J}); the step to "
                "the level of the low-pass filter is the low-pass filter (maths.md M-LP)."
            )
        if not isinstance(history, tuple) or not all(_is_int(j) for j in history):
            raise TypeError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"downsample(level={level}, history={history!r}): a history is the tuple of the "
                "scales of the convolutions applied to the map: () for the field, (j,) for "
                "first-layer data convolved at scale j (maths.md M-DOWN-MASK-LINEAR)."
            )
        if len(history) >= 2:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"downsample(level={level}, history={history!r}): second-layer data, convolved "
                "twice, are never downsampled: their means are taken at the level of the scale of "
                "the second convolution (maths.md M-S3, M-S4). Pass () for the field, or (j,) for "
                "first-layer data convolved at scale j."
            )
        before = tuple(j for j, d in enumerate(self.scale_levels) if d <= level)
        if history and history[0] not in before:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"downsample(level={level}, history={history!r}): first-layer data convolved "
                f"at scale j are downsampled from the level of scale j on, so pass () (the "
                f"field) or (j,) with a scale j computed at level {level} or before: one of "
                f"{before}."
            )

    # A chain of M-DOWN-MASK-LINEAR: a map and its invalid pixels, 0 or 1, brought down the levels
    # with no threshold between the steps. The field starts one at level 0, the modulus of a scale
    # one at the level of that scale, from its layer-1 mask or, for the low-pass scale, from the
    # invalid pixels of the low-pass map. What goes down is the numerator, the map with its
    # invalid pixels set to 0; the value at a level is the numerator times 1 / (1 - f) there.

    def chain_level(self, history: History) -> int:
        """The level where the chain of the maps of ``history`` starts: 0 for the field, ``()``,
        the level of scale ``j`` for its modulus, ``(j,)``."""
        return self.level_of(history[0]) if history else 0

    def chain_valid(self) -> dict[History, BoolMap]:
        """The valid pixels of the map that each chain starts from, by its history: ``()``, the
        field; ``(j,)``, the modulus of scale j < J; ``(J,)``, that of the low-pass map (maths.md
        M-DOWN-MASK-LINEAR, "Which maps"). Empty when no value is missing."""
        if self.masks is None:
            return {}
        histories = [(), *((j,) for j in range(self.J + int(self.has_lowpass)))]
        masks = self.masks
        return {h: ~_invalid(masks, self.scale_levels, h, self.chain_level(h)) for h in histories}

    def chain_reweight(self) -> dict[tuple[int, History], RealMap]:
        """Per ``(d, history)``, d a level above the start of the chain of ``history``: 1 / (1 - f)
        there, 0 at the invalid pixels (maths.md M-DOWN-MASK-LINEAR). Empty when no value is
        missing."""
        if self.masks is None:
            return {}
        return {
            **{(d, ()): reweight for d, reweight in self.masks.smooth_reweight.items()},
            **{(d, (j,)): reweight for (d, j), reweight in self.masks.wav_reweight.items()},
        }

    def lowpass_static(self, maps: RealMap, history: History, tables: Any = None) -> RealMap:
        """Φ in NumPy float64, on ``maps`` ``(n, *level_shape)`` at :attr:`lowpass_level`, as the
        loop applies it to a map of ``history`` (maths.md M-LOWPASS, "Realisation", "With a mask";
        M-DOWN-MASK-LINEAR), for the checks of the plan when the operator is built: the invalid
        pixels of the map set to 0 where its chain starts there, Φ, the reweighting. ``tables``:
        those :func:`build_wavelet_plan_with_tables_single_domain` returned with this plan, or
        ``None``."""
        out = self._phi_static(self._started(maps, history, self.lowpass_level), tables)
        reweight = None if self.masks is None else self.masks.lowpass_reweight[history]
        return out if reweight is None else np.asarray(out * reweight, dtype=np.float64)

    def field_static(self, maps: RealMap, tables: Any = None) -> RealMap:
        """The field ``maps`` ``(n, *spatial_shape)`` brought from level 0 to
        :attr:`lowpass_level` in NumPy float64, as the loop does: its numerator there, with its
        missing pixels set to 0 (maths.md M-DOWN-MASK-LINEAR). ``tables`` as for
        :meth:`lowpass_static`."""
        out = self._started(maps, (), 0)
        for level in range(self.lowpass_level):
            out = self._down_static(out, level, tables)
        return out

    def field_reads(self, window: BoolMap, tables: Any = None) -> BoolMap:
        """The pixels of the field at level 0 that its map at :attr:`lowpass_level` reads on
        ``window``; ``tables`` as for :meth:`lowpass_static`."""
        found = window
        for level in reversed(range(self.lowpass_level)):
            found = self._down_reads(found, level, tables)
        return found

    def _started(self, maps: RealMap, history: History, level: int) -> RealMap:
        """``maps`` with their invalid pixels set to 0 where the chain of ``history`` starts at
        ``level``; as they are, a numerator, elsewhere and without a mask."""
        if self.masks is None or self.chain_level(history) != level:
            return maps
        invalid = _invalid(self.masks, self.scale_levels, history, level)
        return np.asarray(np.where(invalid, 0.0, maps), dtype=np.float64)

    @abstractmethod
    def _down_static(self, maps: RealMap, level: int, tables: Any) -> RealMap:
        """The plain downsampling step of ``maps`` ``(n, *level_shape)`` from ``level`` to
        ``level + 1``, in NumPy float64 (maths.md M-DOWN, M-DOWN-HEALPIX)."""

    @abstractmethod
    def _down_reads(self, window: BoolMap, level: int, tables: Any) -> BoolMap:
        """The pixels at ``level`` that this step reads to give its outputs on ``window``."""

    @abstractmethod
    def _phi_static(self, maps: RealMap, tables: Any) -> RealMap:
        """Φ of ``maps`` at :attr:`lowpass_level`, without a mask, in NumPy float64."""

    @abstractmethod
    def lowpass_reads(self, window: BoolMap, tables: Any = None) -> BoolMap:
        """The pixels at :attr:`lowpass_level` that Φ reads to give its outputs on ``window``;
        ``tables`` as for :meth:`lowpass_static`."""


@dataclass(frozen=True, eq=False)
class WaveletPlanCartesian(WaveletPlanSingleDomain):
    """The static part of the wavelet operator of 1D and 2D data, and of the Cartesian blocks
    of a tensor product (reference, §2.3.1): a :class:`WaveletPlanSingleDomain` with the
    bump-steerable bank, the border rule of a regular grid and its filters,
    :class:`WaveletFiltersCartesian`. Built by :func:`build_wavelet_plan_single_domain`."""

    full_turn: bool = False
    """Whether the orientations cover [0, 2π) instead of [0, π): the 2D blocks of a tensor product
    after the first (maths.md M-ORIENT-TENSORPROD), never 1D or 2D data. ``L`` stays the number of
    orientations over [0, π), which sets the kernels and their windows."""

    @property
    def n_orientations(self) -> int:
        """The length of the orientation axis: L, or 2 L with :attr:`full_turn`."""
        return 2 * self.L if self.full_turn else self.L

    def bank(self) -> NDArray[np.complex128]:
        """The wavelet bank, ``(n_orientations, *kernel)``, NumPy complex128 (M-WAV-2D, M-WAV-1D);
        with :attr:`full_turn`, the L kernels, then their conjugates, the kernels turned by π
        (M-ORIENT-TENSORPROD). Raises a ``ValueError`` when the geometry has no bank with ``L``
        orientations."""
        half = wavelet_bank_cartesian(self.ndim, self.L, self.kernel_size)
        return np.concatenate([half, np.conj(half)]) if self.full_turn else half

    def smoothing_kernel(self) -> NDArray[np.float64]:
        """The smoothing kernel of one downsampling step, NumPy float64 (M-SMOOTH-2D,
        M-SMOOTH-1D), for the diagnostics."""
        return smoothing_kernel_cartesian(self.ndim)

    def _build_filters(
        self, backend_name: str, dtype: FloatDType, device: Any, tables: Any = None
    ) -> WaveletFiltersCartesian:
        """:func:`build_wavelet_filters_cartesian`; 1D and 2D plans have no ``tables``."""
        return build_wavelet_filters_cartesian(self, backend_name, dtype, device)

    # 1D and 2D plans have no tables: the smoothing step, with and without its stride.

    def _down_static(self, maps: RealMap, level: int, tables: Any) -> RealMap:
        axes = tuple(range(maps.ndim - self.ndim, maps.ndim))
        return downsample_step_cartesian(
            maps, smoothing_kernel_cartesian(self.ndim), self.pbc, axes
        )

    def _phi_static(self, maps: RealMap, tables: Any) -> RealMap:
        axes = tuple(range(maps.ndim - self.ndim, maps.ndim))
        s = smoothing_kernel_cartesian(self.ndim)
        return downsample_step_cartesian(maps, s, self.pbc, axes, decimate=False)

    def _down_reads(self, window: BoolMap, level: int, tables: Any) -> BoolMap:
        """The output n of the step is that of the smoothing without its stride at 2n
        (M-DOWN)."""
        first = np.indices((2,) * self.ndim).sum(axis=0) == 0  # of the 2 pixels per axis
        return self.lowpass_reads(np.kron(window, first))

    def lowpass_reads(self, window: BoolMap, tables: Any = None) -> BoolMap:
        """Cartesian :meth:`WaveletPlanSingleDomain.lowpass_reads`: each output reads the
        pixels under the nonzero taps of the smoothing kernel, after a padding of ``(K-1)//2``
        before the first, circular if periodic, the nearest edge otherwise (M-DOWN). Every tap
        of the kernel is nonzero, so the taps fill a box and the pixels read are found one axis
        after the other, in a time linear in the size of the level."""
        s = smoothing_kernel_cartesian(self.ndim)
        if not bool(np.all(s != 0)):
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                "lowpass_reads: the smoothing kernel has a zero tap, so its taps do not fill a box "
                "(maths.md M-SMOOTH-2D, M-SMOOTH-1D)."
            )
        found = np.asarray(window, dtype=bool)
        for axis, size in enumerate(s.shape):
            lo = -((size - 1) // 2)
            found = _reads_along(found, axis, lo, lo + size - 1, self.pbc)
        return found

    def crop_width(self, history: History, level: int) -> int:
        """The width β of maths.md M-CROP, in pixels at ``level``, of the map convolved at the
        scales ``history``: 0 for the field and with ``pbc``, otherwise from the padded
        fraction of the map (:func:`crop_widths_cartesian`)."""
        if self.pbc or not history:
            return 0
        widths = crop_widths_cartesian(
            self.spatial_shape, self.L, self.kernel_size, self.scale_levels
        )
        if (history, level) not in widths:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"crop_width(history={history!r}, level={level!r}): a history is (j,) or "
                f"(j2, j3) with 0 ≤ j2 ≤ j3 < J = {self.J}, taken at the level of its last "
                "scale, where its means are (maths.md M-CROP, M-S1 to M-S4)."
            )
        return widths[(history, level)]

    def crop_sides(self, history: History, level: int) -> tuple[int, int]:
        """The widths of maths.md M-CROP on both sides, :meth:`crop_width`; for a map whose last
        filter is the low-pass filter Φ, the scale J, those of M-LOWPASS ("Windows"): β at the
        start and max(β, q) at the end, with β the width of M-CROP of the map without its Φ, 0
        when no wavelet has filtered it, and q the number of times Φ was applied. Both 0 with
        ``pbc``."""
        if self.pbc or not history or history[-1] != self.J:
            return super().crop_sides(history, level)
        beta = self.crop_width(tuple(j for j in history if j < self.J), level)
        return beta, max(beta, history.count(self.J))

    @property
    def proves_zero_mean(self) -> bool:
        """On a periodic domain without a mask: the window of a map is its whole level, where a
        convolution by a wavelet, whose taps sum to zero, has a zero sum (maths.md M-COV). The
        plan of a block of a tensor product holds no mask: that of the product is read apart
        (``scattering._tensor_prod``)."""
        return self.pbc and self.mask is None


def build_wavelet_plan_single_domain(
    data: Data,
    J: int | None = None,  # noqa: N803 (maths.md notation)
    L: int | None = None,  # noqa: N803
    wavelet: str | None = None,
    *,
    kernel_size: int | None = None,
) -> WaveletPlanSingleDomain:
    """The plan of :func:`build_wavelet_plan_with_tables_single_domain`, without its tables."""
    return build_wavelet_plan_with_tables_single_domain(
        data, J, L, wavelet, kernel_size=kernel_size
    )[0]


def build_wavelet_plan_with_tables_single_domain(
    data: Data,
    J: int | None = None,  # noqa: N803 (maths.md notation)
    L: int | None = None,  # noqa: N803
    wavelet: str | None = None,
    *,
    kernel_size: int | None = None,
    tables: Any = None,
) -> tuple[WaveletPlanSingleDomain, Any]:
    """The :class:`WaveletPlanSingleDomain` of wavelets with ``J`` scales and ``L`` orientations
    on data with the geometry, spatial shape, ``pbc`` and mask of ``data``; its values are not
    read.

    By default J = ⌊log₂ min N⌋ - 2, and L = 4 in 2D, 1 in 1D (M-DEF, M-DEF-1D). Raises when J
    is not an integer ≥ 1, the sizes are not divisible by 2^(J-1) (M-DATA-2D, OP-8) or, with
    ``pbc``, do not exceed 2^J (M-DATA-2D, "Size"), and when
    L is not an integer ≥ 1, as STL accepts (transfer document, Part II, §12.5);
    :meth:`WaveletPlanSingleDomain.bank` checks L against the bank of the geometry. ``kernel_size``
    is K; ``None`` (the default) means K of the geometry, ``KERNEL_SIZE_CARTESIAN`` for 1D and 2D
    data and ``KERNEL_SIZE_HEALPIX`` for ``DataHealpix``, 5 for both.

    ``None`` (the default) means the wavelet of the geometry: ``"bump_steerable"`` for 1D
    and 2D data (M-WAV-2D, M-WAV-1D), ``"healpix"`` for ``DataHealpix`` (M-WAV-HEALPIX). Each
    geometry accepts ``None`` and its own name only: 1D and 2D data ``"bump_steerable"``,
    ``DataHealpix`` ``"healpix"``; another name raises a ``ValueError`` that lists them.

    HEALPix data get a ``WaveletPlanHealpix`` (``_operator_healpix``), with their own defaults
    and rules (maths.md M-DEF-HEALPIX, M-MASK-HEALPIX): the plan of each geometry is chosen here,
    once, and everything after it goes through the hooks of the plan and of its filters.

    Beside the plan, the NumPy tables built with it, a value that only its own
    :meth:`WaveletPlanSingleDomain._build_filters` reads (``tables=``), so that the operator
    builds them once (task T5.7): the tables of a HEALPix plan (its low-pass filter, and with
    missing values those of its masks), ``None`` for 1D and 2D data. ``tables``: those returned
    for the same data with another mask, read instead of built again (one mask per batch
    element, maths.md M-MASK-BATCH), or ``None``.
    """
    if not isinstance(data, Data):
        raise TypeError(
            f"the wavelets are built for a Data object, such as estel.Data2D, got "
            f"{type(data).__name__}."
        )
    if isinstance(data, DataHealpix):
        # Imported here: the HEALPix plan subclasses WaveletPlanSingleDomain, defined in this
        # module.
        from ._operator_healpix import build_wavelet_plan_with_tables_healpix

        size = KERNEL_SIZE_HEALPIX if kernel_size is None else kernel_size
        return build_wavelet_plan_with_tables_healpix(
            data, J, L, wavelet, kernel_size=size, tables=tables
        )
    if isinstance(data, DataTensorProd):
        raise TypeError(
            "STOperator takes single-domain data, not a DataTensorProd: the scattering operator of "
            "a tensor product is STOperatorTensorProd, with one J and one L per block (maths.md "
            "§3)."
        )
    _check_wavelet_cartesian(wavelet)
    size = _check_size_cartesian(KERNEL_SIZE_CARTESIAN if kernel_size is None else kernel_size)
    pbc = cast(bool, data.pbc)  # one boolean: a tensor product raised above
    n_scales = _check_scales_cartesian(J, data.shape[2:], pbc=pbc, kernel_size=size)
    n_orientations = _check_n_orientations(default_orientations_cartesian(data) if L is None else L)
    plan = _wavelet_plan_cartesian(
        type(data),
        data.shape[2:],
        pbc,
        data.mask,
        n_scales,
        n_orientations,
        wavelet or WAVELETS_CARTESIAN[0],
        size,
        lowpass=True,
    )
    return plan, None


def _check_wavelet_cartesian(wavelet: object) -> None:
    if wavelet is not None and wavelet not in WAVELETS_CARTESIAN:
        raise ValueError(
            f"wavelet={wavelet!r}: 1D and 2D data accept wavelet=None (the default, their "
            'wavelet) or "bump_steerable", the only wavelets of ESTEL 1.0.0 for them (maths.md '
            'M-WAV-2D, M-WAV-1D); "healpix" is for DataHealpix. Pass None or "bump_steerable".'
        )


def _wavelet_plan_cartesian(
    geometry: type[Data],
    spatial: tuple[int, ...],
    pbc: bool,
    mask: NDArray[np.bool_] | None,
    n_scales: int,
    n_orientations: int,
    wavelet: str,
    size: int,
    *,
    lowpass: bool,
    full_turn: bool = False,
) -> WaveletPlanCartesian:
    """The :class:`WaveletPlanCartesian` of a Cartesian ``geometry`` with the static metadata
    given, and J, L and K already validated: of data (:func:`build_wavelet_plan_single_domain`),
    or of one block of a tensor product (``estel.wavelets._operator_tensor_prod``).

    ``lowpass`` says whether it has its low-pass filter, at the level of the last wavelet scale
    (maths.md M-LOWPASS): True for 1D and 2D data and for every block of a tensor product
    (M-LP), as every caller of ESTEL passes it. False is kept for the tests that need the index
    sets without the low-pass scale; there is no default, so that no caller drops the filter
    by omission. ``full_turn`` is :attr:`WaveletPlanCartesian.full_turn`, for the blocks of a
    tensor product."""
    ndim = cast(int, geometry.ndim)  # the class constant of a Cartesian geometry
    scale_levels, lowpass_level, levels = _levels_cartesian(n_scales, lowpass)
    # The blocks of a tensor product hold no mask: the masks of the product grid are those of
    # its own plan (``_operator_tensor_prod``, maths.md M-MASK-TENSORPROD).
    masks = (
        None
        if mask is None
        else build_mask_maps_cartesian(
            mask,
            scale_levels,
            s=smoothing_kernel_cartesian(ndim),
            kernel_size=size,
            threshold=geometry._nan_threshold,
            pbc=pbc,
            lowpass=lowpass,
        )
    )
    static_mask = None if mask is None else _StaticMask(mask)
    return WaveletPlanCartesian(
        geometry=geometry,
        J=n_scales,
        L=n_orientations,
        kernel_size=size,
        ndim=ndim,
        spatial_shape=spatial,
        pbc=pbc,
        mask=None if mask is None else read_only(mask),
        nan_threshold=geometry._nan_threshold,
        scale_levels=scale_levels,
        levels=levels,
        level_shapes=tuple(tuple(n // 2**d for n in spatial) for d in levels),
        lowpass_level=lowpass_level,
        masks=masks,
        _key=(
            geometry,
            n_scales,
            n_orientations,
            size,
            spatial,
            pbc,
            geometry._nan_threshold,
            static_mask,
            wavelet,
            scale_levels,
            levels,
            lowpass_level,
            full_turn,
        ),
        full_turn=full_turn,
    )


def batch_wavelet_plan_single_domain(
    plans: Sequence[WaveletPlanSingleDomain], mask: BoolMap
) -> WaveletPlanSingleDomain:
    """The wavelet plan of a batch with one mask per element, ``mask`` ``(Nb, *spatial)``, from
    that of each element alone, ``plans``, which differ by their mask only (maths.md
    M-MASK-BATCH): the same rules, with the masks and the reweighting maps of every element, the
    batch axis first."""
    static_mask = _StaticMask(mask)
    return replace(
        plans[0],
        mask=read_only(mask),
        masks=stack_mask_maps([cast(MaskMaps, plan.masks) for plan in plans]),
        _key=tuple(static_mask if isinstance(k, _StaticMask) else k for k in plans[0]._key),
    )


def _levels_cartesian(n_scales: int, lowpass: bool) -> tuple[tuple[int, ...], int, tuple[int, ...]]:
    """The levels of a Cartesian plan with ``n_scales`` scales: the level of each scale, that of
    the low-pass filter, and those the loop goes through
    (:attr:`WaveletPlanSingleDomain.scale_levels`, ``lowpass_level``, ``levels``). One function
    for the plan and for the check of its periodic axes (:func:`_periodic_overrun_cartesian`)."""
    # The level of each scale: in 1.0.0, scale j at level d = j (maths.md M-NOT).
    scale_levels = tuple(range(n_scales))
    # The low-pass filter φ_J is read at the level of the last wavelet scale (M-LOWPASS); a plan
    # without it has its lowpass_level one past its levels.
    last = max(scale_levels)
    return scale_levels, last if lowpass else last + 1, tuple(range(last + 1))


# ---------------------------------------------------------------------- the arrays


class WaveletFilters(ABC):
    """The arrays of a wavelet operator of one single-domain geometry, held by the ``STFilters``
    (transfer document, Part II, §12.6; reference, §2.3.1): abstract, the root of the wavelet
    filters, :class:`WaveletFiltersCartesian` and ``_operator_healpix.WaveletFiltersHealpix``; a
    tensor product holds a tuple of them, one per block. The operators read them only through the
    hooks below, and the maps of each downsampling step. Each leaf is a frozen dataclass, a
    pytree whose leaves are its arrays (:func:`_register_filters`)."""

    __slots__ = ()

    _abstract: ClassVar[bool] = True

    chain_valid: Mapping[History, Any]
    """Per history, the valid pixels of the map that its chain starts from, or no entry without
    missing values (``WaveletPlanSingleDomain.chain_valid``; maths.md M-DOWN-MASK-LINEAR)."""
    chain_reweight: Mapping[tuple[int, History], Any]
    """Per level and history, the reweighting 1 / (1 - f) of the numerator there, or no entry
    without missing values (``WaveletPlanSingleDomain.chain_reweight``)."""
    lowpass_reweight: Mapping[History, Any]
    """Per history of a map the low-pass filter is applied to, the reweighting of its output, or
    no entry without missing values (``MaskMaps.lowpass_reweight``)."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        _refuse_abstract(cls, "wavelet filters")
        return super().__new__(cls)

    @abstractmethod
    def _conv_tables(self, level: int) -> Any:
        """The tables of ``Data._conv`` at ``level``."""

    @abstractmethod
    def _down_tables(self, level: int) -> Any:
        """The tables of the downsampling step from ``level`` to ``level + 1``."""

    @abstractmethod
    def _lowpass_tables(self, level: int) -> Any:
        """The tables of the low-pass filter Φ at ``level``, the level of the low-pass filter: the
        smoothing of the downsampling step from ``level`` without its stride (maths.md
        M-LOWPASS), passed to ``Data._downsample`` with ``decimate=False``."""

    @property
    @abstractmethod
    def _any_array(self) -> Any:
        """An array of the operator's dtype, which gives the filters' backend and dtype."""


@dataclass(frozen=True, eq=False)
class WaveletFiltersCartesian(WaveletFilters):
    """The arrays of the wavelet operator of 1D and 2D data, and of the Cartesian blocks of a
    tensor product, held by the ``STFilters`` (transfer document, Part II, §12.6): backend arrays in
    the operator's dtype, built once by :func:`build_wavelet_filters_cartesian`. A pytree whose
    leaves are its arrays, in the order of its fields (:func:`_register_filters`)."""

    kernels: Any
    """The tables of ``_conv``: for Cartesian data the complex wavelet bank, ``(L, *kernel)``, the
    same at every level (M-WAV-2D, M-WAV-1D)."""
    smoothing: Any
    """The real smoothing kernel of the downsampling (M-SMOOTH-2D, M-SMOOTH-1D)."""
    chain_valid: Mapping[History, Any]
    """As ``WaveletFilters.chain_valid``."""
    chain_reweight: Mapping[tuple[int, History], Any]
    """As ``WaveletFilters.chain_reweight``."""
    lowpass_reweight: Mapping[History, Any] = field(default_factory=dict)
    """As ``WaveletFilters.lowpass_reweight``."""

    # The hooks of WaveletFilters: the same tables at every level.

    def _conv_tables(self, level: int) -> Any:
        """The tables of ``Data._conv`` at ``level``: the bank, the same at every level."""
        return self.kernels

    def _down_tables(self, level: int) -> Any:
        """The kernel of the downsampling step from ``level``: the smoothing kernel."""
        return self.smoothing

    def _lowpass_tables(self, level: int) -> Any:
        """The kernel of the low-pass filter: the smoothing kernel, without the stride."""
        return self.smoothing

    @property
    def _any_array(self) -> Any:
        """A real array of the operator's dtype, which gives the filters' backend and dtype."""
        return self.smoothing


def _register_filters(cls: type) -> None:
    """Register the filters ``cls``, a frozen dataclass, as a pytree on every backend, its
    fields the children in their order and nothing static: the leaves and their order of the
    named tuple it replaces (task T7.5), so that JAX traces it as before."""
    names = tuple(f.name for f in fields(cls))

    def flatten(filters: Any) -> tuple[tuple[Any, ...], tuple[()]]:
        return tuple(getattr(filters, name) for name in names), ()

    def unflatten(aux: tuple[()], children: tuple[Any, ...]) -> Any:
        return cls(*children)

    _registry.register_pytree(cls, flatten, unflatten)


_register_filters(WaveletFiltersCartesian)


def build_wavelet_filters_cartesian(
    plan: WaveletPlanCartesian, backend_name: str, dtype: FloatDType, device: Any
) -> WaveletFiltersCartesian:
    """The arrays of ``plan`` on the backend ``backend_name``, cast once to ``dtype`` on
    ``device`` (reference, §3.1, rules 4 and 7)."""
    backend = _registry.backend_named(backend_name)
    chains = chain_maps_of(plan, backend_name, dtype, device)
    return WaveletFiltersCartesian(
        kernels=backend.asarray(plan.bank(), COMPLEX[dtype], device),
        smoothing=backend.asarray(smoothing_kernel_cartesian(plan.ndim), dtype, device),
        chain_valid=chains.valid,
        chain_reweight=chains.reweight,
        lowpass_reweight=chains.lowpass_reweight,
    )


class ChainMaps(NamedTuple):
    """What :func:`chain_maps_of` returns: the fields of :class:`WaveletFilters` for missing
    values."""

    valid: dict[History, Any]
    reweight: dict[tuple[int, History], Any]
    lowpass_reweight: dict[History, Any]


def chain_maps_of(
    plan: WaveletPlanSingleDomain, backend_name: str, dtype: FloatDType, device: Any
) -> ChainMaps:
    """The maps of the chains of ``plan`` (maths.md M-DOWN-MASK-LINEAR) on the backend: the valid
    pixels each starts from, the reweighting of its numerator at every level above, and that
    after the low-pass filter, computed in float64 by the plan and cast once to ``dtype``. Empty
    without missing values. With one mask per batch element (maths.md M-MASK-BATCH) a map is
    ``(Nb, 1, *level)``, which broadcasts over the channels. Shared by the filters of every
    geometry."""
    backend = _registry.backend_named(backend_name)
    after_lowpass = {} if plan.masks is None else plan.masks.lowpass_reweight

    def over_channels(a: NDArray[Any]) -> NDArray[Any]:
        return a[:, None] if a.ndim > plan.ndim else a

    def cast(reweight: RealMap) -> Any:
        found = over_channels(np.asarray(reweight, dtype=np.float64))
        return backend.asarray(found, dtype, device)

    return ChainMaps(
        valid={
            history: backend.asarray(over_channels(np.asarray(valid, dtype=bool)), "bool", device)
            for history, valid in plan.chain_valid().items()
        },
        reweight={key: cast(reweight) for key, reweight in plan.chain_reweight().items()},
        lowpass_reweight={h: cast(reweight) for h, reweight in after_lowpass.items()},
    )


# ---------------------------------------------------------------------- the operator


class WaveletOperator(ABC):
    """The wavelets of any geometry, level by level, bound to data: internal (transfer document,
    Part II, §12.5; reference, §2.3.1). Abstract, the root of the wavelet operators, and the only
    way to the wavelets and to the levels of the pyramid (reference, §2.3). Its children are
    :class:`WaveletOperatorSingleDomain`, for 1D, 2D and HEALPix data, and
    ``_operator_tensor_prod.WaveletOperatorTensorProd``, which composes the operators of its
    blocks, with multi-index levels.

    It declares what generic code calls on any wavelet operator: its static part and its arrays,
    the levels and their shapes, the convolution by the wavelets, the downsampling and the
    low-pass filter. A level is an int for single-domain data and a tuple of
    ints, one per block, for a tensor product (maths.md M-NOT, M-NOT-TENSORPROD); the arguments
    after a level say where an operation acts: none for single-domain data, the block for a tensor
    product. Every operator is immutable, bound to its data, its static part and its arrays
    (:meth:`_bind`); the pure functions modify nothing and depend on no array value.
    """

    __slots__ = ()

    _abstract: ClassVar[bool] = True

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        _refuse_abstract(cls, "wavelet operators")
        return super().__new__(cls)

    def _bind(
        self,
        data: Data,
        plan: WaveletPlan,
        filters: WaveletFilters | tuple[WaveletFilters, ...] | None,
    ) -> None:
        """Set the data, the static part and the arrays, once, when the operator is built."""
        object.__setattr__(self, "_data", data)
        object.__setattr__(self, "_plan", plan)
        object.__setattr__(self, "_filters", filters)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            f"{type(self).__name__} is immutable: build a new one instead."
        )

    @classmethod
    @abstractmethod
    def from_parts(cls, data: Data, *args: Any, **kwargs: Any) -> WaveletOperator:
        """The operator of a static part and its arrays, bound to ``data``: no validation and no
        conversion, so that it works inside traced code."""

    @property
    @abstractmethod
    def plan(self) -> WaveletPlan:
        """The static part."""

    @property
    @abstractmethod
    def filters(self) -> WaveletFilters | tuple[WaveletFilters, ...] | None:
        """The arrays: the filters of a single-domain geometry, those of each block of a tensor
        product, or ``None`` for an operator bound to its static part only."""

    @property
    @abstractmethod
    def levels(self) -> tuple[Any, ...]:
        """The resolution levels the operator goes through."""

    @abstractmethod
    def level_shape(self, level: Any) -> tuple[int, ...]:
        """The spatial shape of a map at ``level``."""

    @abstractmethod
    def apply(self, x: Any, j: Any, *args: Any, **kwargs: Any) -> Any:
        """ψ_j ⋆ x, the convolution by the wavelets at scale ``j`` (maths.md M-W1, M-W1-TENSORPROD):
        complex, with the orientations of the wavelets. Pure."""

    @abstractmethod
    def downsample(self, x: Any, level: Any, *args: Any, **kwargs: Any) -> Any:
        """One downsampling step of ``x``, from ``level`` to the next level (maths.md M-DOWN;
        with missing values M-DOWN-MASK-LINEAR, M-DOWN-MASK on a tensor product). Pure."""

    @abstractmethod
    def lowpass(self, x: Any, level: Any, *args: Any, **kwargs: Any) -> Any:
        """The last step of the low-pass filter φ, from ``level`` (maths.md M-LP, M-LOWPASS). Pure.
        An operator whose geometry does not compute it raises."""


class WaveletOperatorSingleDomain(WaveletOperator):
    """The wavelets of 1D, 2D and HEALPix data, level by level: internal (transfer document, Part
    II, §12.5), a :class:`WaveletOperator`.

    ``WaveletOperatorSingleDomain(data, J, L)`` builds the static part and, on the backend of
    ``data`` in the default dtype, the arrays. ``STOperator`` holds the two apart, in its plan and
    its filters, and the loop binds them to the data it computes on with :meth:`from_parts`; the
    functions are the same.

    Parameters
    ----------
    data:
        An example of the data: its geometry, spatial shape, ``pbc``, mask and backend fix the
        operator; its values are not read.
    J:
        The number of scales; by default ⌊log₂ min N⌋ - 2 (M-DEF, M-DEF-1D), max(1, depth - 1)
        on HEALPix (M-DEF-HEALPIX).
    L:
        The number of orientations; by default 4 in 2D, 1 in 1D, 4 gauges on HEALPix.
    wavelet:
        ``None`` (the default), the wavelet of the geometry: ``"bump_steerable"`` for 1D and 2D
        data (M-WAV-2D, M-WAV-1D), ``"healpix"`` for ``DataHealpix`` (M-WAV-HEALPIX). 1D and 2D
        data accept ``None`` or ``"bump_steerable"``, ``DataHealpix`` ``None`` or
        ``"healpix"``; another name raises a ``ValueError`` that lists them.
    """

    __slots__ = ("_data", "_filters", "_plan")

    _data: Data
    _plan: WaveletPlanSingleDomain
    _filters: WaveletFilters | None

    def __init__(
        self,
        data: Data,
        J: int | None = None,  # noqa: N803 (maths.md notation)
        L: int | None = None,  # noqa: N803
        wavelet: str | None = None,
        *,
        kernel_size: int | None = None,
    ) -> None:
        plan, tables = build_wavelet_plan_with_tables_single_domain(
            data, J, L, wavelet, kernel_size=kernel_size
        )
        filters = plan._build_filters(data.backend, default_dtype(), default_device(), tables)
        self._bind(data, plan, filters)

    @classmethod
    def from_parts(
        cls,
        data: Data,
        plan: WaveletPlanSingleDomain,
        filters: WaveletFilters | None = None,
    ) -> WaveletOperatorSingleDomain:
        """The operator of a static part and its arrays, bound to ``data``, which must have
        the static metadata ``plan`` was built from: no validation and no conversion, so that
        it works inside traced code. Without ``filters``, the static rules only."""
        new = cls.__new__(cls)
        new._bind(data, plan, filters)
        return new

    @property
    def plan(self) -> WaveletPlanSingleDomain:
        """The static part."""
        return self._plan

    @property
    def filters(self) -> WaveletFilters | None:
        """The arrays, or ``None`` for an operator bound to its static part only."""
        return self._filters

    @property
    def levels(self) -> tuple[int, ...]:
        """The resolution levels the loop goes through, those of the plan."""
        return self._plan.levels

    def level_shape(self, level: int) -> tuple[int, ...]:
        """The spatial shape at ``level``, one of :attr:`levels`."""
        if not _is_int(level) or level not in self._plan.levels:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"level_shape(level={level!r}): the levels are {self._plan.levels[0]} … "
                f"{self._plan.levels[-1]} (J = {self._plan.J})."
            )
        return self._plan.level_shapes[self._plan.levels.index(level)]

    # ------------------------------------------------------------------ static rules

    def mean_weights(
        self, means: Mapping[_K, tuple[Sequence[History], int]]
    ) -> dict[_K, MeanWeights | None]:
        """The weights of the means ``means``: for each key, the histories of the operands of
        a (co)variance (the scales of their convolutions) and the level it is taken at
        (M-MEAN, M-CROP, M-MASK).

        The window of a mean is that of its map, or, for a pair, the intersection of the two
        windows, the larger of their widths at each end of the axes (M-CROP, "A mean";
        :meth:`WaveletPlanSingleDomain.crop_sides`); the geometry turns the widths into crop
        weights (``Data._crop_weights``), never reduced
        to fit the grid (the reduction of OP-13 is removed). Its invalid pixels are the union of
        its operands' masks (M-MASK, "Covariances"), apart from the crop. A mean with no pixel
        left has ``None``: the plan leaves it out, NaN with one warning (M-MEAN, OP-3). Means
        with the same level, widths and invalid pixels share one weights array, so that the
        weights are stored once per distinct level, widths and mask. NumPy only: called once,
        when a plan is built.
        """
        plan = self._plan

        def widest(histories: Sequence[History], level: int) -> tuple[int, int]:
            sides = [plan.crop_sides(h, level) for h in histories]
            return max(start for start, _ in sides), max(end for _, end in sides)

        borders = {key: widest(histories, level) for key, (histories, level) in means.items()}
        needed = sorted({(level, *borders[key]) for key, (_, level) in means.items()})
        crops = {found: self._data._crop_weights(*found) for found in needed}
        masks = plan.masks
        invalid = {
            key: None
            if masks is None
            else np.any([_invalid(masks, plan.scale_levels, h, level) for h in histories], axis=0)
            for key, (histories, level) in means.items()
        }
        # Level, borders and invalid pixels: the means that share them share their weights.
        signature = {
            key: (means[key][1], borders[key], b"" if found is None else found.tobytes())
            for key, found in invalid.items()
        }
        first = {signature[key]: key for key in reversed(list(means))}
        distinct = {
            (level, sides, mask): self._mean_weights(
                level, sides, crops[(level, *sides)], invalid[key]
            )
            for (level, sides, mask), key in first.items()
        }
        return {key: distinct[signature[key]] for key in means}

    @staticmethod
    def _mean_weights(
        level: int, sides: tuple[int, int], crop: RealMap, invalid: BoolMap | None
    ) -> MeanWeights | None:
        """The crop of the widths ``sides`` times the valid pixels, those outside ``invalid``, the
        union of the operands' masks; ``None`` when no pixel is left (OP-3)."""
        if invalid is None:
            weights = np.array(crop, dtype=np.float64)
        else:
            weights = np.where(invalid, 0.0, crop)
        denominator = float(weights.sum())
        if denominator == 0.0:
            return None
        weights.flags.writeable = False
        return MeanWeights(
            level=level,
            border=sides[0],
            border_end=sides[1],
            weights=weights,
            denominator=denominator,
            box=window_box(weights),
        )

    # ------------------------------------------------------------------ pure functions

    def apply(self, x: Any, j: int) -> Any:
        """ψ_j ⋆ x, the convolution at scale ``j``, on a map at the level of that scale, read
        from the plan (``scale_levels``; maths.md M-W1): complex, L orientations.

        ``x`` is an array of the data's backend, ``(Nb, Nc, *O, *spatial)`` with the spatial
        shape of the level of scale ``j`` and any axes ``O`` in between (the orientations of a first
        convolution), real or complex; the result is ``(Nb, L, Nc, *O, *spatial)``: the
        orientation of this convolution right after the batch axis, for the first and the
        second layer alike, so that the second-layer maps of one band orientation form a
        matrix without a copy (transfer document, Part III, §19.12, point 2; maths_step2.md M-GRAM).
        Calls the hook ``_conv`` with the tables and the level of the scale. Pure: nothing is
        modified, nothing depends on array values.
        """
        plan, filters = self._plan, self._arrays("apply")
        if not _is_int(j) or not 0 <= j < plan.J:
            raise ValueError(
                f"apply(j={j!r}): the wavelets have the scales 0 … {plan.J - 1} (J = {plan.J})."
            )
        level = plan.scale_levels[j]
        lead, spatial = self._split(x, level, "apply")
        xp = _registry.backend_named(self._data.backend).xp
        flat = xp.reshape(x, (lead[0], -1, *spatial))
        out = self._data._conv(flat, filters._conv_tables(level), level)
        return xp.reshape(out, (lead[0], plan.L, *lead[1:], *spatial))

    def downsample(self, x: Any, level: int, history: History = ()) -> Any:
        """One downsampling step of ``x``, from ``level`` to ``level + 1`` (maths.md M-DOWN), with
        missing values the step of a chain (M-DOWN-MASK-LINEAR): the result is the numerator at
        ``level + 1``, which goes down as it is, and :meth:`reweight` gives its values.

        ``x`` is ``(Nb, Nc, *O, *spatial)`` at ``level``; the result has the spatial shape of
        ``level + 1``. ``history`` holds the scales of the convolutions applied to ``x``: ``()``
        for the field, ``(j,)`` for first-layer data convolved at scale ``j``, computed at
        ``level`` or before. Where the chain of ``history`` starts at ``level``, the invalid
        pixels of ``x`` are set to 0; above, ``x`` is the numerator that the step before
        returned. Second-layer data are never downsampled. Calls the hook ``_downsample`` with
        the weights of the step. Pure.
        """
        plan, filters = self._plan, self._arrays("downsample")
        plan.check_downsample(level, history)
        lead, spatial = self._split(x, level, "downsample")
        xp = _registry.backend_named(self._data.backend).xp
        flat = xp.reshape(x, (lead[0], -1, *spatial))
        valid = self._start_of(history, level)
        weights = DownsampleWeights(filters._down_tables(level), valid)
        out = self._data._downsample(flat, weights, level)
        return xp.reshape(out, (*lead, *tuple(out.shape[2:])))

    def reweight(self, x: Any, level: int, history: History = ()) -> Any:
        """The values at ``level`` of the map of ``history`` whose numerator there is ``x``, as
        :meth:`downsample` returns it: ``x`` times 1 / (1 - f), 0 at the invalid pixels (maths.md
        M-DOWN-MASK-LINEAR). ``x`` itself without missing values, and at the level where its chain
        starts. ``x`` is ``(Nb, ..., *spatial)``. Pure."""
        found = self._arrays("reweight").chain_reweight.get((level, history))
        if found is None:
            return x
        extra = len(x.shape) - len(found.shape)
        if len(found.shape) > self._plan.ndim and extra:
            # One mask per batch element, (Nb, 1, *level), over the axes between the batch and
            # the spatial ones.
            xp = _registry.backend_named(self._data.backend).xp
            shape = tuple(int(n) for n in found.shape)
            found = xp.reshape(found, (shape[0], *(1,) * extra, *shape[1:]))
        return x * found

    def _start_of(self, history: History, level: int) -> Any:
        """The valid pixels of the map of ``history`` at ``level`` if its chain starts there,
        ``None`` otherwise and without missing values."""
        if self._plan.chain_level(history) != level:
            return None
        return self._arrays("downsample").chain_valid.get(history)

    def lowpass(self, x: Any, level: int, history: History = ()) -> Any:
        """Φ x, the low-pass filter (maths.md M-LOWPASS): the smoothing of one downsampling step
        without its stride. With missing values it is the last step of the chain of the map, the
        reweighting included (M-DOWN-MASK-LINEAR): the values, where :meth:`downsample` returns a
        numerator. A plan without the low-pass scale (built with
        ``_wavelet_plan_cartesian(..., lowpass=False)``, by tests only) has none, and this
        raises.

        ``x`` is ``(Nb, Nc, *O, *spatial)`` at ``level``, the level of the low-pass filter
        (``lowpass_level``), and the result has its shape. ``history`` says what was applied to
        ``x`` before, as for :meth:`downsample`: ``()`` for the field, ``(j,)`` for the modulus of
        scale j < J, ``(J,)`` for that of the low-pass map; ``x`` is the numerator that
        :meth:`downsample` returned, or the map itself where its chain starts. Pure."""
        plan, filters = self._plan, self._arrays("lowpass")
        if not plan.has_lowpass:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                "lowpass: this plan has no low-pass filter, which every plan of 1D, 2D and "
                "HEALPix data and of a block of a tensor product has (maths.md M-LOWPASS, M-LP)."
            )
        if level != plan.lowpass_level or len(history) > 1:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"lowpass(level={level!r}, history={history!r}): the low-pass filter is applied at "
                f"level {plan.lowpass_level} to the field, (), or to the modulus of one scale, "
                "(j,) (maths.md M-LOWPASS)."
            )
        lead, spatial = self._split(x, level, "lowpass")
        valid = self._start_of(history, level)
        reweight = None if plan.masks is None else filters.lowpass_reweight[history]
        xp = _registry.backend_named(self._data.backend).xp
        flat = xp.reshape(x, (lead[0], -1, *spatial))
        weights = DownsampleWeights(filters._lowpass_tables(level), valid, reweight)
        out = self._data._downsample(flat, weights, level, decimate=False)
        return xp.reshape(out, (*lead, *spatial))

    def _arrays(self, function: str) -> WaveletFilters:
        if self._filters is None:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"WaveletOperatorSingleDomain.{function}: this operator holds its static part "
                "only. Bind the arrays too: WaveletOperatorSingleDomain.from_parts(data, plan, "
                "filters), with filters = plan._build_filters(backend, dtype, device)."
            )
        return self._filters

    def _split(self, x: Any, level: int, function: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The leading and the spatial shape of ``x``, a map ``(Nb, Nc, *O, *spatial)`` at
        ``level``; shapes are static, so the check works in traced code."""
        ndim = self._plan.ndim
        shape = tuple(int(n) for n in x.shape)
        expected = self._plan.level_shapes[level]
        if len(shape) < 2 + ndim or shape[-ndim:] != expected:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback, "
                "the shape of the data, J and L. "
                f"WaveletOperatorSingleDomain.{function}: the array has shape {shape}, but a map "
                f"at level {level} is (Nb, Nc, ..., {', '.join(str(n) for n in expected)}). Bring "
                f"it to level {level} first, one downsample step per level."
            )
        return shape[:-ndim], shape[-ndim:]

    def __repr__(self) -> str:
        plan = self._plan
        return (
            f"WaveletOperatorSingleDomain(J={plan.J}, L={plan.L}, "
            f"geometry={plan.geometry.__name__}, spatial_shape={plan.spatial_shape}, "
            f"pbc={plan.pbc})"
        )


# ---------------------------------------------------------------------- helpers


def _reads_along(found: BoolMap, axis: int, lo: int, hi: int, pbc: bool) -> BoolMap:
    """The pixels along ``axis`` that outputs on ``found`` read through the offsets ``lo`` …
    ``hi``: output o reads o + d, wrapped if ``pbc``, clipped to the nearest edge otherwise.
    Without wrap, pixel r is read by the outputs o of [r - hi, r - lo], and by every output whose
    offsets clip onto it at an edge: o ≤ -lo for the first pixel, o ≥ n - 1 - hi for the last."""
    n = found.shape[axis]
    if pbc:
        return np.asarray(
            np.any([np.roll(found, d, axis=axis) for d in range(lo, hi + 1)], axis=0),
            dtype=np.bool_,
        )
    r = np.arange(n)
    start = np.where(r == 0, 0, np.maximum(0, r - hi))
    stop = np.where(r == n - 1, n - 1, np.minimum(n - 1, r - lo))
    zero = np.zeros_like(np.take(found, [0], axis=axis), dtype=np.int64)
    counts = np.concatenate([zero, np.cumsum(found, axis=axis, dtype=np.int64)], axis=axis)
    inside = np.take(counts, stop + 1, axis=axis) - np.take(counts, start, axis=axis)
    shape = tuple(n if a == axis else 1 for a in range(found.ndim))
    return np.asarray((inside > 0) & (start <= stop).reshape(shape), dtype=bool)


def window_box(weights: RealMap) -> Box | None:
    """The rectangle a 0/1 window is, as its bounds on each axis, or ``None`` when the window
    is not a rectangle (or is empty): the smallest rectangle that holds its pixels, when it
    holds nothing else."""
    inside = weights != 0
    if not inside.any():
        return None
    bounds = []
    for axis in range(weights.ndim):
        others = tuple(a for a in range(weights.ndim) if a != axis)
        along = np.flatnonzero(inside.any(axis=others))
        bounds.append((int(along[0]), int(along[-1]) + 1))
    filled = math.prod(stop - start for start, stop in bounds) == int(inside.sum())
    return tuple(bounds) if filled and bool((weights[inside] == 1).all()) else None


def _invalid(
    masks: MaskMaps, scale_levels: tuple[int, ...], history: History, level: int
) -> BoolMap:
    """The invalid pixels at ``level`` of data convolved at the scales ``history``, each scale
    ``j`` at its level ``scale_levels[j]`` (M-MASK; STL ``_find_mask``); when the last is J, the
    low-pass filter, those of its output (M-LOWPASS, "With a mask")."""
    if not history:
        return masks.full_res if level == 0 else masks.smooth_invalid[level]
    if history[-1] == len(scale_levels):
        return masks.lowpass_invalid[history[:-1]]
    if len(history) == 1:
        (j,) = history
        return masks.layer1[j] if level == scale_levels[j] else masks.wav_invalid[(level, j)]
    j2, j3 = history
    if level != scale_levels[j3]:
        raise ValueError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            f"second-layer data convolved at the scales {history} are read at the level of "
            f"scale {j3}, {scale_levels[j3]}, not at level {level}: pass level="
            f"{scale_levels[j3]}, the level of the scale of the second convolution "
            f"(scale_levels[{j3}] of the plan; maths.md M-MASK)."
        )
    return masks.layer2[(j3, j2)]


def _check_scales_cartesian(
    value: object,
    spatial: tuple[int, ...],
    name: str = "J",
    label: str = "J",
    what: str = "the data",
    *,
    tensor_prod: bool = False,
    pbc: bool = False,
    kernel_size: int = KERNEL_SIZE_CARTESIAN,
    pbc_label: str = "pbc",
) -> int:
    """J as an int, :func:`default_scales_of_cartesian` if ``value`` is None: at least 1, every
    size of the grid of full-resolution shape ``spatial`` divisible by 2^(J-1), and, with ``pbc``,
    no step of the loop that pads a periodic axis by more than it holds
    (:func:`_check_periodic_cartesian`). One rule for Cartesian data (maths.md M-DATA-2D,
    M-DATA-1D, OP-8) and for each block of a tensor product (M-DATA-TENSORPROD, OP-8, OP-83).
    ``name`` is J, or J_a for block a; ``label`` the argument as the caller wrote it, J or J[a];
    ``what`` the grid; ``tensor_prod`` makes the messages cite the rules of tensor products
    (M-DEF-TENSORPROD, M-DATA-TENSORPROD) instead of those of Cartesian data. ``kernel_size`` is
    K, already validated; ``pbc_label`` the argument that makes the grid periodic, as the caller
    wrote it, pbc or pbc[a]. The grid has its low-pass filter: 1D and 2D data and every block of
    a tensor product always have it (maths.md M-LOWPASS, M-LP)."""
    default_rule, size_rule = _rules_cartesian(tensor_prod)
    if value is None:
        n = default_scales_of_cartesian(spatial, name, what, tensor_prod=tensor_prod)
        source = f"the default {name} = {n}"
    else:
        if not _is_int(value):
            raise TypeError(
                f"{label}={value!r}: the number of scales of {what} is an integer ≥ 1, such as "
                f"{label}=2, or None for its default (maths.md {default_rule})."
            )
        n = int(value)
        if n < 1:
            raise ValueError(f"{label}={n}: the number of scales of {what} is at least 1.")
        source = f"{label}={n}"
    if any(size % 2 ** (n - 1) for size in spatial):
        largest = min((size & -size).bit_length() for size in spatial)
        raise ValueError(
            f"{source} needs every size of {what} divisible by 2^({name}-1) = {2 ** (n - 1)}, "
            f"since it is downsampled {name}-1 times, but its shape is {tuple(spatial)} "
            f"(maths.md {size_rule}, OP-8). Use {name} ≤ {largest}, or crop or pad the data "
            "first."
        )
    if pbc:
        _check_periodic_cartesian(
            n, spatial, kernel_size, source, label, what, size_rule, pbc_label
        )
    return n


def _periodic_overrun_cartesian(
    spatial: tuple[int, ...],
    n_scales: int,
    kernel_size: int,
    lowpass: bool,
) -> tuple[int, int, int, str] | None:
    """The first step of the loop of a Cartesian plan that pads a periodic axis by more than the
    axis holds, which circular padding cannot give in one wrap: ``(level, size, width, step)``,
    the level and the smallest size there, the width of the padding and the step,
    ``"convolution"``, ``"downsampling"`` or ``"lowpass"``; ``None`` when every step fits.

    Read from the levels of the plan (:func:`_levels_cartesian`): each level of a wavelet scale
    convolves, padding each axis by ⌊K/2⌋ (maths.md M-CONV), and each level but the last
    downsamples, padding it by 2 before and 3 after, the smoothing kernel (M-DOWN); with
    ``lowpass``, the smoothing from the level of the last scale is the low-pass filter
    (M-LOWPASS), with the same padding."""
    scale_levels, _, levels = _levels_cartesian(n_scales, lowpass)
    smoothing = smoothing_kernel_cartesian(len(spatial)).shape
    down = max(max((k - 1) // 2, k // 2) for k in smoothing)
    for d in levels:
        size = min(n // 2**d for n in spatial)
        steps: list[tuple[str, int]] = []
        if d <= max(scale_levels):
            steps.append(("convolution", kernel_size // 2))
        if d < max(scale_levels):
            steps.append(("downsampling", down))
        elif d == max(scale_levels) and lowpass:
            steps.append(("lowpass", down))
        for step, width in steps:
            if width > size:
                return d, size, width, step
    return None


def _check_periodic_cartesian(
    n_scales: int,
    spatial: tuple[int, ...],
    kernel_size: int,
    source: str,
    label: str,
    what: str,
    size_rule: str,
    pbc_label: str,
) -> None:
    """Raise when a step of the loop would pad a periodic axis of the grid of full-resolution
    shape ``spatial`` by more than it holds (:func:`_periodic_overrun_cartesian`): on 1D and 2D
    data, and along every block of a tensor product, a periodic axis must hold more than 2^J
    pixels, the low-pass filter included (maths.md M-DATA-2D, "Size"; M-LOWPASS). The message
    gives the smallest size that fits and the largest J that fits these sizes. The arguments are
    those of :func:`_check_scales_cartesian`, ``source`` the J it checks, as the message names
    it."""
    overrun = _periodic_overrun_cartesian(spatial, n_scales, kernel_size, True)
    if overrun is None:
        return
    level, size, width, step = overrun

    def fits(m: int) -> bool:
        divisible = all(s % 2 ** (m - 1) == 0 for s in spatial)
        return divisible and _periodic_overrun_cartesian(spatial, m, kernel_size, True) is None

    unit = 2 ** (n_scales - 1)
    least = unit
    while _periodic_overrun_cartesian((least,), n_scales, kernel_size, True) is not None:
        least += unit
    largest = max((m for m in range(1, n_scales) if fits(m)), default=None)
    remedies = [f"{label} ≤ {largest}"] if largest is not None else []
    pixels = f"{size} pixel{'s' if size != 1 else ''}"
    held = (
        f"an axis holds {pixels}"
        if level == 0
        else f"after {level} downsampling{'s' if level > 1 else ''} an axis holds {pixels}"
    )
    the_step = {
        "convolution": "the convolution",
        "downsampling": "the next downsampling",
        "lowpass": "the smoothing of the low-pass filter",
    }[step]
    rules = ", ".join(
        [size_rule, "M-CONV" if step == "convolution" else "M-DOWN"]
        + (["M-LOWPASS"] if step == "lowpass" else [])
    )
    use = ", ".join([*remedies, "or larger data"]) if remedies else "larger data"
    raise ValueError(
        f"{source} with {pbc_label}=True needs every axis of {what} to hold at least "
        f"{least} pixels, but its shape is "
        f"{tuple(spatial)}: {held}, and {the_step} pads it by {width}, more than a periodic "
        f"axis gives in one wrap (maths.md {rules}). Use {use}."
    )


def _rules_cartesian(tensor_prod: bool) -> tuple[str, str]:
    """The maths IDs of the default J and of the sizes, for Cartesian data or for a block of a
    tensor product, cited by the messages of :func:`_check_scales_cartesian`."""
    return ("M-DEF-TENSORPROD", "M-DATA-TENSORPROD") if tensor_prod else ("M-DEF", "M-DATA-2D")
