"""The ``STPlan``: the static description of a scattering transform (transfer document, Part II,
§12.6; reference, §2.3, §3.1.1; task T2.3).

Built once, in NumPy float64, when an operator is built, from the data's static metadata
(spatial shape, ``pbc``, mask) and the operator's parameters; never traced, never
differentiated (tag N of reference, §9.4). It is immutable and hashable, so that JAX can take it
as a static argument. Its arrays are NumPy: the operator casts them to its backend and dtype
once, and passes them to the computation as arguments (reference, §3.1, rules 4 and 7).

What it holds, for STL's loop structure (maths.md §1.6 to 1.7; STL ``ST_Operator.apply`` at
`master` ``8eaf769``, ``_compute_ST_loop`` at `2D+1D` ``8f51143``):

* **Index sets**, in the order of STL's loops: the scales ``j`` of S1 and S2, the pairs
  ``(j2, j3)``, ``j2 ≤ j3``, of S3 (for j3, then j2), and the triples ``(j1, j2, j3)``,
  ``j1 ≤ j2 ≤ j3``, of S4 (for j3, then j2, then j1).
* **Scales and levels** (maths.md M-NOT; transfer document, Part III, §19.12, point 5): a scale
  ``j`` indexes a wavelet, a level ``d`` a resolution. The plan holds the level at which each scale
  is computed, ``scale_levels`` (from the wavelet plan), and the levels the loop goes through,
  ``levels``; in 1.0.0 scale ``j`` is computed at level d = j (STL's ``j_to_dg``), so the
  levels are 0 … J-1. Every mean is taken at the level of the scale of the last convolution
  of its operands, read from ``scale_levels``.
* **The low-pass scale** (maths.md M-LOWPASS; LF6): on single-domain data the index sets hold one
  more scale, j = J, whose filter is the low-pass filter Φ, with one orientation, at the level of
  the scale J-1. That level therefore holds two bands, that of the last wavelet scale and that
  of Φ.
* **The static part of the wavelet operator** (``wavelets``, a ``WaveletPlanSingleDomain``;
  reference, §2.3): the shape of each level, how the low-pass filter is realised and at which level,
  the masks and reweighting maps of the data and of each downsampling step (M-DOWN-MASK, M-MASK),
  and the rules of borders and masks. Everything that depends on the wavelets and on the geometry
  comes from it: this module holds no geometry formula.
* **The weights and denominator of every mean** (``MeanWeights``; M-MEAN, M-CROP): 1 on
  the pixels that enter the mean, 0 elsewhere, and their sum; and the means that have no
  valid pixel, or a single one, whose coefficients are NaN (OP-3; M-COV, "The window").

* **The windows of the second layer** (``second_layer``, one :class:`SecondLayerWindowsSingleDomain`
  per scale j3 of the second convolution; maths_step2.md M-GRAM): the scales j2 whose second-layer
  maps ψ_{j3} ⋆ U_{j2} are computed, and the window of each of these maps and of the band map, the
  weights of a mean of that map alone. The loop sets each map to zero outside its own window, takes
  one Gram product, and divides each mean by its denominator, which is the number of pixels of the
  two windows' intersection: the weights of S3 and S4 above are the products of two windows, and
  STL's windows are reproduced exactly. Weights are stored once per distinct level, border and mask:
  the means that have the same three share one array.

* **Windows have a kind** (``MeanWeights.kind``; maths.md M-WIN; transfer document, Part III,
  §19.12, point 1; task T2.13): ``full``, every pixel of the level (periodic and HEALPix data
  without missing values); ``slice``, a rectangle (data with a border, without missing values);
  ``weights``, a 0/1 map (data with missing values). For the means of the field and of the
  first layer, the loop multiplies by the weights only for the third: a full window is a plain
  sum, a slice a sum over a slice. In the second layer a full window sets nothing to zero, and
  the other two multiply each map by its 0/1 window: summing the nested rectangles of a level
  on slices, one product per shell between two of them, was measured slower with the gradient
  than this product (issue #91). The windows of the pairs are those of M-WIN (one per pair).

* **The centring** (``centring``, a :class:`CentringSingleDomain`; M-COV, M-WIN; LF33): whether
  the wavelet plan proves the means of the maps zero (``proves_zero_mean``), and otherwise the
  windows over which the loop takes them, the windows of the pairs: no mean on a periodic 1D or
  2D domain without mask; without mask, rectangles on non-periodic 1D and 2D data, and the whole
  level on HEALPix data, which have no border; the 0/1 windows of the level with a mask. The
  low-pass maps of the moduli never have a proved zero mean, so S4 at j3 = J is corrected on
  periodic data too.

Each mean of the loop is a (co)variance of operands described by their convolution history,
the scales of the convolutions applied, which in ESTEL is plan data rather than data state
(reference, §2.3):

* ``mean`` and ``var``: the field, history ``()``, at level 0 (STL ``mean``, ``cov``);
* S1 and S2 at ``j``: ``(j,)``, at the level of scale ``j`` (``mean``, ``square_mean``,
  ``cov``);
* S3 at ``(j2, j3)``: ``(j2, j3)`` and ``(j3,)``, at the level of scale ``j3``;
* S4 at ``(j1, j2, j3)``: ``(j1, j3)`` and ``(j2, j3)``, at the level of scale ``j3``.

The plan lists these means, and the wavelet operator gives their weights
(``WaveletOperatorSingleDomain.mean_weights``). The window of a mean is the rectangle of its
map, or for a pair the intersection of the two, the larger of their widths (M-CROP, since
LF57: the widths come from the padded fraction of each map, computed from the kernels); the
geometry turns it into weights, never reduced to fit the grid, so that a mean whose crop leaves
no pixel is empty (OP-3; the reduction of OP-13 is removed). The invalid pixels of a mean are
the union of its operands' masks (M-MASK, "Covariances"). STL takes the mask of the operand
with more convolutions instead, assuming that it contains the other one; where it does not
(masked 1D data), STL's S3 is NaN, and the union gives a value (OP-35). Without missing values
every pixel is valid.

**Channels and options.** The plan also fixes what STL decides at each call: the number of
channels and the channel pairs of ``cross_matrix`` (:class:`ChannelPairs`; M-CHAN) and the
standardisation of the data (M-STD). They are part of its identity. The normalisation
(``norm``, ``ref_batch_mean``; M-NORM) is not: it is chosen at each call of
``estel.functional.scattering`` and ``STOperator.apply``, and the statistics record it (task
T2.19).

**Public and opaque.** ``STPlan`` is public as a name only (transfer document, Part II, §12.6):
users get it from an operator's ``plan`` and pass it to ``estel.functional.scattering``, and it has
no public field. It is the base class of the plan of each geometry: :class:`STPlanSingleDomain`,
whose fields are those of the private base class ``_PlanFieldsSingleDomain``, and
:class:`STPlanTensorProd` (task T3.2), both read by ESTEL only.

A mean with no pixel left is where STL divides by zero, and its coefficient is NaN (M-MEAN,
OP-3). The plan knows these means statically: it leaves them out of ``first_layer``, ``s3``
and ``s4``, lists them in ``empty_scales``, ``empty_s3_pairs`` and ``empty_s4_triples``, and
warns once, naming them. It leaves out the means over a single pixel likewise, listed in
``one_pixel``, with a warning of their own (M-COV, "The window"). The computation does not
compute them, the full grid holds NaN there, like the structural NaN, with no division 0/0 and so
no NaN in gradients, and ``to_vector`` leaves them out (tasks T2.4, T2.5).
Building the plan raises an error only when a whole family (mean and var, S1 and S2, S3, S4) has
no computable coefficient. The plan of a tensor product does the same with multi-indices: its
loop lists these means (``LoopTensorProd.empty``, ``LoopTensorProd.one_pixel``) and leaves them out
of its tables, and the one function of every geometry, ``_check_empty_means``, warns or raises
(maths.md M-MASK-TENSORPROD, "Empty windows").
"""

from __future__ import annotations

import warnings
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import numpy as np
from numpy.typing import NDArray

from .._config import FloatDType
from ..backend._protocol import Backend
from ..data._base import Data
from ..spectra._estimators import (
    SpectrumEstimatorPlan2D,
    build_spectrum_plan_2d,
    spectrum_only_2d,
)
from ..statistics._grid import (
    auto_scales_single_domain,
    auto_scales_tensor_prod,
    orientations_at_single_domain,
    orientations_at_tensor_prod,
)
from ..statistics._layout import Layout, layout_single_domain, layout_tensor_prod
from ..statistics._normalization import (
    _NormReference,
    blocks_tensor_prod,
    check_reference_single_domain,
    check_reference_tensor_prod,
    self_reference,
    spectrum_reference_of,
)
from ..wavelets._operator import (
    Box,
    History,
    MeanWeights,
    WaveletOperatorSingleDomain,
    WaveletPlanSingleDomain,
    build_wavelet_plan_with_tables_single_domain,
    window_box,
)
from ..wavelets._operator_tensor_prod import (
    WaveletOperatorTensorProd,
    WaveletPlanTensorProd,
    build_wavelet_plan_tensor_prod,
)
from ._filters import (
    STFilters,
    STFiltersSingleDomain,
    STFiltersTensorProd,
    build_filters_single_domain,
    build_filters_tensor_prod,
)
from ._loop import ScatteringValues, SecondLayerMeans, means_over_boxes, means_over_maps
from ._loop_single_domain import values_single_domain
from ._loop_tensor_prod import values_tensor_prod
from ._options import DEFAULT as DEFAULT_OPTIONS
from ._options import SecondLayerOptions, subsample_slices
from ._tensor_prod import (
    FindZeroTensorProd,
    LoopTensorProd,
    ScaleTensorProd,
    build_loop_tensor_prod,
)
from ._zero_terms import (
    InternalInconsistencyWarning,
    zero_lowpass_pairs_single_domain,
    zero_lowpass_pairs_static_single_domain,
    zero_lowpass_pairs_static_windows_single_domain,
    zero_lowpass_pairs_tensor_prod,
)

ChannelPair = tuple[int, int]


@dataclass(frozen=True)
class ChannelPairs:
    """The channel pairs of each family, from ``cross_matrix`` (STL's ``compute_cross_matrix``;
    maths.md M-CHAN).

    Built by :func:`channel_pairs`; static and hashable.
    """

    n_channels: int
    """Nc."""
    auto: tuple[int, ...]
    """The channels with auto statistics: the True diagonal entries."""
    cross: tuple[ChannelPair, ...]
    """The pairs ``(c1, c2)``, c1 < c2, of the cross S1 and S2: stored at ``[c1, c2]`` only,
    ``[c2, c1]`` stays NaN (OP-14)."""
    ordered: tuple[ChannelPair, ...]
    """The pairs of S3 and S4, in STL's order: ``(c, c)`` for each True diagonal entry, and
    ``(c1, c2)`` then ``(c2, c1)`` for each True entry above the diagonal (OP-14)."""


def channel_pairs(matrix: NDArray[np.bool_]) -> ChannelPairs:
    """The :class:`ChannelPairs` of a boolean ``(Nc, Nc)`` matrix; its entries below the
    diagonal are ignored, as in STL."""
    n = int(matrix.shape[0])
    auto = tuple(c for c in range(n) if matrix[c, c])
    cross = tuple((c1, c2) for c1 in range(n) for c2 in range(c1 + 1, n) if matrix[c1, c2])
    ordered = tuple(
        pair
        for c1 in range(n)
        for c2 in range(c1, n)
        if matrix[c1, c2]
        for pair in (((c1, c2),) if c1 == c2 else ((c1, c2), (c2, c1)))
    )
    return ChannelPairs(n_channels=n, auto=auto, cross=cross, ordered=ordered)


@dataclass(frozen=True, eq=False)
class SecondLayerWindowsSingleDomain:
    """The second-layer maps of one scale j3 of the second convolution and their windows, for the
    Gram form (maths_step2.md M-GRAM; reference, §10.5.3); they are computed at the level of j3.

    The window of a map is the weights of a mean of that map alone: the crop of its own width
    (M-CROP) times its own valid pixels (M-MASK). The window of a pair of maps is the
    intersection of their windows, the larger of their widths and the union of their masks,
    which is the weights of their mean in the plan (``s3``, ``s4``).
    """

    arms: tuple[int, ...]
    """The scales j2 ≤ j3 whose maps ψ_{j3} ⋆ U_{j2} enter a mean that is computed, in
    increasing order: the rows of the Gram matrix, with the channels and the orientations."""
    windows: tuple[NDArray[np.float64], ...]
    """The distinct windows of these maps, each 1 on the pixels of the window and 0 elsewhere,
    read-only, of the spatial shape of the level of j3; empty when every window is the whole grid
    (periodic and HEALPix data without missing values), and nothing is set to zero."""
    arm_windows: tuple[int, ...]
    """For each scale of :attr:`arms`, the position of its window in :attr:`windows`; empty
    when :attr:`windows` is."""
    band_window: int | None
    """The position in :attr:`windows` of the window of the band map W_{j3} x, the other
    operand of S3; ``None`` when :attr:`windows` is empty or j3 has no S3."""


CentringRegime = Literal["proved", "slices", "weights"]
"""How the plan takes the means of the centring (maths.md M-COV, "Cost"; M-WIN)."""


@dataclass(frozen=True, eq=False)
class CentringSingleDomain:
    """How the plan centres the statistics of single-domain data, 1D, 2D and HEALPix (maths.md
    M-COV, M-WIN; reference, §10.7.11, rules 1, 2, 4, 5 and 7; LF33).

    The data mean is removed first, always (rule 7). S1 takes no correction. S2, S3 and S4 are
    the covariances ``G - m conj(m')`` of their maps, each mean over the window of its pair,
    unless the plan proves the means zero (rule 2). The wavelet plan says whether the mean of a
    map that ends with a wavelet, and that of the low-pass map of the field, are proved zero
    (``WaveletPlanSingleDomain.proves_zero_mean``, one condition for both). The low-pass map of a
    modulus, an arm of the low-pass scale J, never has a proved zero mean: every S4 at j3 = J is
    corrected, and its S3 when the mean of the low-pass map of the field is not proved zero.

    At the scale J the maps are also centred first, each over its own window, before their means
    are taken for the correction (maths.md M-COV, "Numerical stability"): the low-pass map of the
    field where :attr:`corrects`, the arms always.
    """

    regime: CentringRegime
    """How the means of the wavelet maps, and of the low-pass map of the field, are taken.
    ``"proved"``: they are proved zero (periodic 1D and 2D data without mask): none is
    taken and nothing is corrected, the values and the cost of 1.0.0. ``"slices"``: no mask; the
    windows are rectangles, one per width on non-periodic 1D and 2D data, and the whole level on
    HEALPix data, which have no border: one plain sum per map. ``"weights"``: data with missing
    values; the windows are 0/1 maps, and the means of a level are one product of its zeroed maps
    with its windows."""
    second_layer: Mapping[int, SecondLayerMeans]
    """Per scale j3 of the plan's ``second_layer`` whose S3 or S4 is corrected
    (:meth:`corrects_second`), its windows for the means: every scale, but with ``"proved"`` the
    low-pass scale alone, whose windows are then the whole level, and whose S3 is not corrected
    (``band_window`` ``None``)."""
    lowpass: int | None = None
    """The low-pass scale J, or ``None`` when the plan has none."""
    strided: frozenset[int] = frozenset()
    """The band scales whose second layer is on Γ (``_options``, maths_step2.md M-STRIDE): their
    S3 and S4 are always corrected, since the plan proves no mean zero on Γ, and their windows in
    :attr:`second_layer` are those of Γ, that of the band map included. Empty without the
    stride."""

    @property
    def corrects(self) -> bool:
        """Whether S2 takes the correction, at every scale, and S3 and S4 at the wavelet scales:
        not where the means of the band maps are proved zero."""
        return self.regime != "proved"

    def corrects_second(self, j3: int) -> bool:
        """Whether S4 at the scale j3 takes the correction: at the low-pass scale always, and at
        a strided band scale."""
        return self.corrects or j3 == self.lowpass or j3 in self.strided


class _SharedFields:
    """The fields every plan has, read by the code shared by the operators (the data checks,
    the normalisation, the files): declared here, set by each subclass of :class:`STPlan`.
    Private, so that the public, opaque ``STPlan`` has no public field."""

    __slots__ = ()

    if TYPE_CHECKING:  # read-only here: each subclass declares its own type, int or tuple

        @property
        def geometry(self) -> type[Data]:
            """The geometry of the data, the Data subclass the plan was built for."""

        @property
        def J(self) -> int | tuple[int, ...]:  # noqa: N802 (maths.md notation)
            """The number of scales: an int for single-domain data, one per block for a
            tensor product."""

        @property
        def L(self) -> int | tuple[int, ...]:  # noqa: N802
            """The number of orientations: an int for single-domain data, one per block for
            a tensor product."""

    n_channels: int
    """Nc, fixed when the plan is built."""
    cross_matrix: NDArray[np.bool_]
    """``cross_matrix``, read-only, ``(Nc, Nc)``, upper triangle (M-CHAN)."""
    pairs: ChannelPairs
    """The channel pairs of each family (M-CHAN)."""
    standardize: bool
    """Whether each map is standardised before the transform (M-STD)."""


class STPlan(_SharedFields):
    """The static description of a scattering transform: an opaque object.

    Get it from ``STOperator.plan`` or ``STOperatorTensorProd.plan`` and pass it, with the
    operator's filters, to ``estel.functional.scattering``. It is immutable and hashable, so
    that JAX can take it as a static argument; it has no public field. Two plans are equal, and
    hash equal, when they were built for the same kind of data, from the same parameters and the
    same static metadata of the data (geometry, spatial shape, ``pbc``, mask, number of
    channels; on HEALPix, ``depth`` and ``cell_ids``; for a tensor product, its blocks), so that
    they hold the same values.
    """

    # The plan of each geometry is a subclass, internal to ESTEL: STPlanSingleDomain for
    # single-domain data (1D, 2D and HEALPix), STPlanTensorProd for tensor products (task T3.2).
    #
    # Hooks (reference, §2.3; transfer document, Part II, §12.6; issue #144). What depends on the
    # geometry goes through a small, fixed set of internal hooks, declared here and implemented by
    # each subclass, so that the operator, estel.functional.scattering and STStatistics make one
    # call where they would branch on the class of the plan: _operator_name, a constant of the
    # class; _check_data, _build_filters and _values, for the computation; _layout,
    # _check_reference and _self_reference, for the normalisation; _content, for the files;
    # _spectrum_plan and the constants _full_grid_limit, _select_axes and _reducible, for the
    # accessors of STStatistics. Each implementation calls the function of its geometry.

    __slots__ = ()
    _key: tuple[Any, ...]

    _operator_name: ClassVar[str]
    """The name of the operator of this geometry, for the messages: ``"STOperator"`` or
    ``"STOperatorTensorProd"``."""
    _full_grid_limit: ClassVar[int | None]
    """The largest full-grid view ``STStatistics.full_grid`` builds, in bytes, batch included,
    in the dtype of the statistics, or ``None`` for no limit. A tensor product has one (transfer
    document, Part IV, §22, "No role for the full grid in tensor products"), internal and temporary:
    removed after 1.0.0 (LF65)."""
    _select_axes: ClassVar[tuple[str, ...] | None]
    """The axes ``STStatistics.select`` takes, with ``family`` and the shorthand ``channel``, or
    ``None`` for every axis of each family. On a tensor product, the channels only: naming the
    scale and orientation axes of the blocks is LF44."""
    _reducible: ClassVar[bool]
    """Whether ``STStatistics.reduce`` is defined: not on a tensor product (maths.md
    M-NORM-TENSORPROD, OP-44; LF26)."""

    @property
    def _spectrum_plan(self) -> SpectrumEstimatorPlan2D | None:
        """The plan of the 2D power spectrum of the statistics, or ``None`` without it (maths.md
        M-PS-2D)."""
        raise NotImplementedError

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, STPlan):
            return NotImplemented
        return type(self) is type(other) and self._key == other._key

    def _check_normalization(self, norm: str) -> None:
        """Raise unless the statistics of this plan can be normalised by ``norm``: ``"self"``
        and ``"ref"`` divide every coefficient by the scales of its channels, the auto S2 (and,
        with the spectrum, the auto spectrum) of each channel alone (maths.md M-NORM, M-CHAN),
        so every channel needs its diagonal entry in ``cross_matrix``. ``"none"`` needs none.
        One check for every geometry, before the values, unlike STL, whose cross coefficients
        of such a channel come out NaN (OP-30)."""
        if norm == "none":
            return
        missing = [c for c in range(self.n_channels) if c not in self.pairs.auto]
        if missing:
            spectrum = " and the power spectrum" if self._spectrum_plan is not None else ""
            raise ValueError(
                f'norm="{norm}" needs the S2{spectrum} of each channel alone; channel(s) '
                f"{missing} have no diagonal entry in cross_matrix (maths.md M-NORM, M-CHAN, "
                "OP-30). Set their diagonal entries, cross_matrix[c, c] = True, or pass "
                'norm="none".'
            )

    def _check_data(self, data: Data, filters: STFilters) -> None:
        """Raise unless ``filters`` are those of a plan of this geometry and ``data`` the data
        this plan was built for: its geometry, spatial shape and ``pbc``, and its mask or its
        blocks. The number of channels, the backend and the dtype are checked by the caller
        (``functional._scattering.check_data``)."""
        raise NotImplementedError

    def _build_filters(
        self, backend_name: str, dtype: FloatDType, device: Any, tables: Any = None
    ) -> STFilters:
        """The filters of this plan on the backend ``backend_name``, cast once to ``dtype`` on
        ``device`` (reference, §3.1, rules 4 and 7). ``tables``: those the plan was built with
        (:func:`build_plan_with_tables_single_domain`), read instead of built again, or ``None``."""
        raise NotImplementedError

    def _values(self, data: Data, filters: STFilters) -> ScatteringValues:
        """The scattering loop of this geometry: the statistics of ``data`` without
        normalisation, in the buffer of :meth:`_layout`. ``data`` and ``filters`` were checked
        by :meth:`_check_data`. Pure."""
        raise NotImplementedError

    def _layout(self) -> Layout:
        """The layout of the raw buffer of the loop (``statistics._layout``)."""
        raise NotImplementedError

    def _check_reference(self, reference: _NormReference, n_batch: int, dtype: Any) -> None:
        """Raise unless ``reference`` can normalise the statistics of this plan, for a batch of
        ``n_batch`` in ``dtype`` (maths.md M-NORM, M-NORM-TENSORPROD)."""
        raise NotImplementedError

    def _self_reference(
        self, backend: Backend, buffer: Any, layout: Layout, ref_batch_mean: bool
    ) -> _NormReference:
        """The reference of ``norm="self"``, from the raw ``buffer`` of the loop in ``layout``
        (M-NORM, M-NORM-TENSORPROD), averaged over the batch with ``ref_batch_mean``: the scales of
        sigma, the orientations its diagonal averages, and the blocks of a tensor product, read
        from this plan."""
        raise NotImplementedError

    def _content(self) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
        """The parameters of this plan for ``estel.io``, from which ``STStatistics.load``
        builds it again, and its arrays other than ``cross_matrix``, by name."""
        raise NotImplementedError


@dataclass(frozen=True, eq=False)
class _PlanFieldsSingleDomain:
    """The fields of :class:`STPlan`, internal to ESTEL (the plan is public and
    opaque)."""

    n_channels: int
    """Nc, fixed when the plan is built."""
    cross_matrix: NDArray[np.bool_]
    """``cross_matrix``, read-only, ``(Nc, Nc)``, upper triangle (M-CHAN)."""
    pairs: ChannelPairs
    """The channel pairs of each family (M-CHAN)."""
    standardize: bool
    """Whether each map is standardised before the transform (M-STD)."""
    wavelets: WaveletPlanSingleDomain
    """The static part of the wavelet operator (reference, §2.3): the levels and their shapes, the
    low-pass filter and how it is realised, the masks and reweighting maps, and the rules of
    borders and masks."""
    scales: tuple[int, ...]
    """The index set of S1 and S2: the wavelet scales 0 … J-1, then the low-pass scale J
    (M-LOWPASS)."""
    s3_pairs: tuple[tuple[int, int], ...]
    """The index set of S3: ``(j2, j3)``, j2 ≤ j3, in STL's loop order (M-S3)."""
    s4_triples: tuple[tuple[int, int, int], ...]
    """The index set of S4: ``(j1, j2, j3)``, j1 ≤ j2 ≤ j3, in STL's loop order (M-S4)."""
    moments: MeanWeights
    """The weights of ``mean`` and ``var``, at level 0 (M-MOM)."""
    first_layer: Mapping[int, MeanWeights]
    """For each scale ``j`` of :attr:`scales` not in :attr:`empty_scales` nor :attr:`one_pixel`:
    the weights of S1 and S2 at ``j`` (M-S1, M-S2), at the level of scale ``j``."""
    s3: Mapping[tuple[int, int], MeanWeights]
    """For each pair of :attr:`s3_pairs` not in :attr:`empty_s3_pairs` nor :attr:`one_pixel`:
    the weights of S3, at the level of scale ``j3`` (M-S3)."""
    s4: Mapping[tuple[int, int, int], MeanWeights]
    """For each triple of :attr:`s4_triples` not in :attr:`empty_s4_triples` nor
    :attr:`one_pixel`: the weights of S4, at the level of scale ``j3`` (M-S4)."""
    second_layer: Mapping[int, SecondLayerWindowsSingleDomain]
    """For each scale j3 with an S3 or an S4 mean: its second-layer maps and their windows
    (M-GRAM)."""
    empty_scales: tuple[int, ...]
    """The scales whose S1 and S2 have no valid pixel: NaN coefficients, not computed (M-MEAN,
    OP-3). Empty without missing values, as for the next two."""
    empty_s3_pairs: tuple[tuple[int, int], ...]
    """The pairs of :attr:`s3_pairs` whose S3 has no valid pixel (OP-3)."""
    empty_s4_triples: tuple[tuple[int, int, int], ...]
    """The triples of :attr:`s4_triples` whose S4 has no valid pixel (OP-3)."""
    meta: tuple[Any, ...]
    """The static metadata of the data beyond the mask and ``pbc``, ``Data._meta()`` of the
    example: ``()`` for 1D and 2D data, ``(depth, cell_ids)`` for ``DataHealpix``. The data
    given to the plan must have the same (:meth:`STPlanSingleDomain._check_data`), and the
    files store it (``Data._meta_content``). The equality and the hash of plans rest on the
    wavelet plan (``wavelets._key``, in ``_key``), which holds the same metadata; ``meta`` is
    what ``_check_data`` and the files read."""
    centring: CentringSingleDomain
    """How the plan centres (M-COV, M-WIN; LF33)."""
    _key: tuple[Any, ...] = field(repr=False)
    spectrum: SpectrumEstimatorPlan2D | None = None
    """The power spectrum of the statistics (maths.md §1.9), or ``None`` when they do not hold
    it (``compute_PS=False``, or data that are not 2D). The loop computes it with the estimators
    of ``spectra._estimators`` on the field after the standardisation, and
    writes it after the values of the loop, the last floats of the buffer (task T4.1). It reads
    the field as in 1.0.0: not centred when ``standardize=False`` (maths.md M-COV)."""
    one_pixel: tuple[tuple[Any, ...], ...] = ()
    """The means whose window has one pixel: ``("S1", j)``, S1 and S2, ``("S3", j2, j3)`` and
    ``("S4", j1, j2, j3)``. They are left out as the empty ones are: NaN coefficients, not
    computed (maths.md M-COV, "The window"). Empty on periodic data without mask, whose levels
    have at least 2 pixels per axis, and 12 on a full HEALPix sky."""
    zero_terms: tuple[tuple[Any, ...], ...] = ()
    """The means of the low-pass pairs whose covariance is 0 whatever the data, ``("S3", J,
    J)`` and ``("S4", j1, J, J)``, apart from those of :attr:`one_pixel`: left out as those are
    (maths.md M-LOWPASS, "Terms that are 0 whatever the data"; ``_zero_terms``). In 1D only, in
    the configurations measured."""
    options: SecondLayerOptions = DEFAULT_OPTIONS
    """The prototype option of the second layer (``_options``), off by default: with the stride,
    the weights and denominators of :attr:`s3` and :attr:`s4`, the windows of
    :attr:`second_layer` and those of :attr:`centring` are those of Γ at the scales of
    :attr:`strided_scales` (maths_step2.md M-STRIDE)."""
    strided_scales: tuple[int, ...] = ()
    """The band scales j3 whose second layer is on Γ: those whose smallest S3 or S4 window keeps
    at least ``options.min_points`` points there; empty without the stride."""

    def stride_of(self, j3: int) -> int:
        """The stride of the second layer at the band scale ``j3``: 2 on Γ, else 1."""
        return self.options.stride if j3 in self.strided_scales else 1


class STPlanSingleDomain(_PlanFieldsSingleDomain, STPlan):
    """The :class:`STPlan` of single-domain data, 1D, 2D and HEALPix (``STOperator.plan``),
    built by :func:`build_plan_single_domain`; its fields are those of
    ``_PlanFieldsSingleDomain``."""

    _operator_name: ClassVar[str] = "STOperator"
    _full_grid_limit: ClassVar[int | None] = None
    _select_axes: ClassVar[tuple[str, ...] | None] = None
    _reducible: ClassVar[bool] = True

    # What the code reads of the wavelet plan through this plan, read there: the plan holds no
    # copy of the fields of its ``wavelets``.

    @property
    def geometry(self) -> type[Data]:
        """The geometry of the data, the Data subclass the plan was built for."""
        return self.wavelets.geometry

    @property
    def J(self) -> int:  # noqa: N802 (maths.md notation)
        """The number of scales."""
        return self.wavelets.J

    @property
    def L(self) -> int:  # noqa: N802
        """The number of orientations."""
        return self.wavelets.L

    @property
    def has_lowpass(self) -> bool:
        """Whether the statistics have the low-pass scale J (M-LOWPASS): always, on 1D, 2D and
        HEALPix data."""
        return self.wavelets.has_lowpass

    def orientations_at(self, j: int) -> int:
        """The number of orientations of the filter of scale ``j``: L for a wavelet, 1 for the
        low-pass filter (M-LOWPASS, "Index")."""
        return orientations_at_single_domain(j, self.J, self.L)

    def arms_at(self, j3: int) -> tuple[tuple[int], ...]:
        """The orientations of each arm of the scale ``j3`` of :attr:`second_layer`, as the rows
        of its Gram products hold them (``_loop.GramRows.arms``)."""
        return tuple((self.orientations_at(j2),) for j2 in self.second_layer[j3].arms)

    @property
    def ndim(self) -> int:
        """The number of spatial axes of the geometry."""
        return self.wavelets.ndim

    @property
    def spatial_shape(self) -> tuple[int, ...]:
        """The spatial shape of the data at full resolution."""
        return self.wavelets.spatial_shape

    @property
    def pbc(self) -> bool:
        """Whether the boundary conditions are periodic."""
        return self.wavelets.pbc

    @property
    def mask(self) -> NDArray[np.bool_] | None:
        """The missing values of the data (True = missing), read-only, or ``None``."""
        return self.wavelets.mask

    @property
    def nan_threshold(self) -> float:
        """τ of the geometry (M-DOWN-MASK, OP-12)."""
        return self.wavelets.nan_threshold

    @property
    def scale_levels(self) -> tuple[int, ...]:
        """For each scale ``j`` of :attr:`scales`, the resolution level at which it is computed
        (``wavelets.level_of``): level d = j in 1.0.0, and J-1 for the low-pass scale J. The loop
        and the wavelet operator read it here; nothing derives a level from a scale otherwise."""
        return tuple(self.wavelets.level_of(j) for j in self.scales)

    @property
    def levels(self) -> tuple[int, ...]:
        """The resolution levels of the loop, in execution order: 0 … the largest of
        :attr:`scale_levels` (0 … J-1 in 1.0.0)."""
        return self.wavelets.levels

    @property
    def _spectrum_plan(self) -> SpectrumEstimatorPlan2D | None:
        return self.spectrum

    def _check_data(self, data: Data, filters: STFilters) -> None:
        if not isinstance(filters, STFiltersSingleDomain):
            raise TypeError(_OTHER_OPERATORS)
        if data.mask is None or self.mask is None:
            same_mask = data.mask is None and self.mask is None
        else:
            same_mask = bool(np.array_equal(data.mask, self.mask))
        if not (
            isinstance(data, self.geometry)
            and tuple(data.shape[2:]) == self.spatial_shape
            and data.pbc == self.pbc
            and same_mask
        ):
            raise ValueError(
                f"the data ({type(data).__name__}, spatial shape {tuple(data.shape[2:])}, "
                f"pbc={data.pbc}) differ from those the plan was built for "
                f"({self.geometry.__name__}, spatial shape {self.spatial_shape}, pbc={self.pbc}, "
                "and the same mask of missing values). The plan is static: build a new "
                "STOperator for these data."
            )
        if data._meta() != self.meta:
            content, arrays = type(data)._meta_content(data._meta())
            raise ValueError(
                f"the data ({type(data).__name__}, spatial shape {tuple(data.shape[2:])}) lie on "
                f"other pixels than those the plan was built for: their "
                f"{', '.join([*content, *arrays])} differ. The plan is static: build a new "
                "STOperator for these data."
            )

    def _build_filters(
        self, backend_name: str, dtype: FloatDType, device: Any, tables: Any = None
    ) -> STFiltersSingleDomain:
        return build_filters_single_domain(self, backend_name, dtype, device, tables)

    def _values(self, data: Data, filters: STFilters) -> ScatteringValues:
        # The cast holds by _check_data.
        return values_single_domain(data, self, cast(STFiltersSingleDomain, filters))

    def _layout(self) -> Layout:
        return layout_single_domain(self)

    def _check_reference(self, reference: _NormReference, n_batch: int, dtype: Any) -> None:
        check_reference_single_domain(reference, self, n_batch, dtype)

    def _self_reference(
        self, backend: Backend, buffer: Any, layout: Layout, ref_batch_mean: bool
    ) -> _NormReference:
        return self_reference(
            backend,
            buffer,
            layout,
            auto_scales_single_domain(self),
            self.L,
            ref_batch_mean,
            spectrum=None
            if self.spectrum is None
            else spectrum_reference_of(self.spectrum, self.pairs),
            lowpass=self.has_lowpass,
        )

    def _content(self) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
        _check_saveable(self.options)
        content = {
            "geometry": self.geometry._geometry,
            "J": self.J,
            "L": self.L,
            "lowpass": self.has_lowpass,
            "kernel_size": self.wavelets.kernel_size,
            "spatial_shape": list(self.spatial_shape),
            "pbc": self.pbc,
            "nan_threshold": self.nan_threshold,
            "n_channels": self.n_channels,
            "standardize": self.standardize,
            "spectrum": None if self.spectrum is None else self.spectrum.content(),
        }
        meta_content, meta_arrays = self.geometry._meta_content(self.meta)
        arrays = {} if self.mask is None else {"mask": np.asarray(self.mask)}
        return {**content, "meta": meta_content}, {**arrays, **meta_arrays}


_OTHER_OPERATORS = (
    "the plan and the filters come from different operators: pass op.plan and op.filters of "
    "one operator."
)


def build_plan_single_domain(
    data: Data,
    J: int | None = None,  # noqa: N803 (maths.md notation)
    L: int | None = None,  # noqa: N803
    *,
    kernel_size: int | None = None,
    cross_matrix: Any = None,
    standardize: bool = False,
    compute_PS: bool | None = False,  # noqa: N803 (STL's name)
    n_bins: int | None = None,
    Jmin: int = 0,  # noqa: N803 (STL's name)
    spectrum_method: str = "auto",
    stacklevel: int = 1,
    options: SecondLayerOptions | None = None,
) -> STPlanSingleDomain:
    """The plan of :func:`build_plan_with_tables_single_domain`, without the tables of its
    wavelets."""
    return build_plan_with_tables_single_domain(
        data,
        J,
        L,
        kernel_size=kernel_size,
        cross_matrix=cross_matrix,
        standardize=standardize,
        compute_PS=compute_PS,
        n_bins=n_bins,
        Jmin=Jmin,
        spectrum_method=spectrum_method,
        stacklevel=stacklevel + 1,
        options=options,
    )[0]


def build_plan_with_tables_single_domain(
    data: Data,
    J: int | None = None,  # noqa: N803 (maths.md notation)
    L: int | None = None,  # noqa: N803
    *,
    kernel_size: int | None = None,
    cross_matrix: Any = None,
    standardize: bool = False,
    compute_PS: bool | None = False,  # noqa: N803 (STL's name)
    n_bins: int | None = None,
    Jmin: int = 0,  # noqa: N803 (STL's name)
    spectrum_method: str = "auto",
    stacklevel: int = 1,
    options: SecondLayerOptions | None = None,
) -> tuple[STPlanSingleDomain, Any]:
    """The :class:`STPlanSingleDomain` of a scattering transform with ``J`` scales and ``L``
    orientations on data with the geometry, spatial shape, ``pbc``, mask and number of channels
    of ``data``; by default J and L are those of the geometry (M-DEF, M-DEF-1D) and the kernel
    size that of the wavelets of the geometry (``kernel_size=None``).

    ``cross_matrix`` is STL's ``compute_cross_matrix``, a boolean ``(Nc, Nc)`` array, or
    ``None`` for every pair c1 ≤ c2, the upper triangle (M-CHAN, M-DEF); ``standardize`` is the
    operator's option (M-STD). The
    values of ``data.array`` are not read. Raises a ``ValueError`` when the sizes are not
    divisible by 2^(J-1) (maths.md M-DATA-2D, OP-8), and when no mean of a whole family of
    statistics can be computed (M-MEAN, OP-3). Warns once when some means have no valid pixel,
    listing them (their coefficients are NaN, OP-3): the missing values, or a crop of M-CROP
    that leaves no pixel, never reduced to fit the grid; and once when some have a single
    pixel (M-COV, "The window"). ``stacklevel`` places the warnings, as for ``warnings.warn``,
    from the caller of this function: 1 for that caller, 2 for its caller.

    With ``compute_PS``, the statistics also hold the 2D power spectrum (``None``: on 2D data
    only, the default of ``STOperator``), with ``n_bins`` bins,
    J_min ``Jmin`` and the estimator ``spectrum_method`` (maths.md §1.9;
    :func:`build_spectrum_plan_2d`); without it, ``n_bins``, ``Jmin`` and ``spectrum_method`` keep
    their defaults (decision on #148).

    Beside the plan, the NumPy tables its wavelets were built with
    (:func:`build_wavelet_plan_with_tables_single_domain`), for
    :meth:`STPlanSingleDomain._build_filters` of the same operator (``tables=``; task T5.7): a
    value, not part of the plan.

    ``options``, the prototype option of the second layer (``_options``; ``None``: the default,
    the computation without it): with a stride of 2, the S3 and S4 means of the band scales
    above the floor run over Γ ∩ w, one pixel in two along every axis of the level of j3
    (maths_step2.md M-STRIDE), so their weights, their denominators, the windows of the second
    layer and those of the centring are those of Γ; 1D and 2D data only. The means left out, and
    so the layout, are those of the full grid. Warns once, naming the band scales the floor
    leaves on the full grid.
    """
    if not isinstance(data, Data):
        raise TypeError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            "build_plan_single_domain takes a Data object, such as estel.Data2D, "
            f"got {type(data).__name__}."
        )
    wavelets, tables = build_wavelet_plan_with_tables_single_domain(
        data, J, L, kernel_size=kernel_size
    )
    matrix = _cross_matrix(cross_matrix, data.n_channels)
    _check_standardize(standardize)
    found_options = DEFAULT_OPTIONS if options is None else options
    if found_options.stride != 1 and wavelets.geometry._geometry not in ("1d", "2d"):
        raise NotImplementedError(
            "the strided second layer (maths_step2.md M-STRIDE) is a prototype of Cartesian "
            f"data, 1D and 2D; {wavelets.geometry.__name__} has no stride. Build the operator "
            "with the stride 1: unset ESTEL_SECOND_LAYER_STRIDE."
        )
    pairs = channel_pairs(matrix)
    spectrum = _spectrum_single_domain(wavelets, J, compute_PS, n_bins, Jmin, spectrum_method)
    # The wavelet scales, then the low-pass scale J (M-LOWPASS).
    scales = tuple(range(wavelets.J + int(wavelets.has_lowpass)))
    scale_levels = tuple(wavelets.level_of(j) for j in scales)
    s3_pairs = tuple((j2, j3) for j3 in scales for j2 in range(j3 + 1))
    s4_triples = tuple(
        (j1, j2, j3) for j3 in scales for j2 in range(j3 + 1) for j1 in range(j2 + 1)
    )

    # The means of STL's loop, by their keys (``_label_of_mean``): the operands' histories (their
    # scales), the level of the mean (that of the scale of the last convolution).
    means: dict[Any, tuple[tuple[History, ...], int]] = {
        "moments": (((),), 0),
        **{("S1", j): (((j,),), scale_levels[j]) for j in scales},
        **{("S3", j2, j3): (((j2, j3), (j3,)), scale_levels[j3]) for j2, j3 in s3_pairs},
        **{
            ("S4", j1, j2, j3): (tuple(dict.fromkeys(((j1, j3), (j2, j3)))), scale_levels[j3])
            for j1, j2, j3 in s4_triples
        },
    }
    candidates = WaveletOperatorSingleDomain.from_parts(data, wavelets).mean_weights(means)
    empty = frozenset(key for key, w in candidates.items() if w is None)
    one_pixel = tuple(
        key
        for key, w in candidates.items()
        if key != "moments" and w is not None and w.denominator == 1
    )
    zero = _zero_terms_single_domain(wavelets, candidates, one_pixel, stacklevel + 1, tables)
    _check_empty_means(tuple(means), empty, stacklevel + 1, one_pixel, zero)
    # The means that are computed.
    left_out = {*one_pixel, *zero}
    weights = {k: w for k, w in candidates.items() if w is not None and k not in left_out}
    if wavelets.has_lowpass:
        _check_lowpass_arm_single_domain(weights, wavelets.J)
    # The strided second layer (``_options``, M-STRIDE): the means of the band scales above the
    # floor run over Γ, and the window of their band map is read there too. The keys of
    # ``weights``, and so the means that are computed, do not change.
    bands: dict[int, MeanWeights] = {}
    strided_scales: tuple[int, ...] = ()
    if found_options.stride != 1:
        weights, strided_scales, bands, below = _apply_stride_single_domain(
            weights, scales, found_options, wavelets.ndim
        )
        _warn_unstrided(
            [(f"j3={j3}", n) for j3, n in below], found_options.min_points, stacklevel + 1
        )
    s3 = {(j2, j3): weights[("S3", j2, j3)] for j2, j3 in s3_pairs if ("S3", j2, j3) in weights}
    s4 = {t: weights[("S4", *t)] for t in s4_triples if ("S4", *t) in weights}
    second_layer = {
        j3: maps
        for j3 in scales
        if (maps := _second_layer_windows_single_domain(j3, weights, s3, s4, bands.get(j3)))
        is not None
    }

    plan = STPlanSingleDomain(
        n_channels=data.n_channels,
        cross_matrix=matrix,
        pairs=pairs,
        standardize=bool(standardize),
        wavelets=wavelets,
        scales=scales,
        s3_pairs=s3_pairs,
        s4_triples=s4_triples,
        moments=weights["moments"],
        first_layer=MappingProxyType(
            {j: weights[("S1", j)] for j in scales if ("S1", j) in weights}
        ),
        s3=MappingProxyType(s3),
        s4=MappingProxyType(s4),
        second_layer=MappingProxyType(second_layer),
        empty_scales=tuple(j for j in scales if ("S1", j) in empty),
        empty_s3_pairs=tuple(p for p in s3_pairs if ("S3", *p) in empty),
        empty_s4_triples=tuple(t for t in s4_triples if ("S4", *t) in empty),
        meta=data._meta(),
        centring=_centring_single_domain(
            wavelets, weights, s3, second_layer, frozenset(strided_scales), bands
        ),
        _key=(
            wavelets,
            data.n_channels,
            matrix.tobytes(),
            bool(standardize),
            spectrum,
            # With the stride, a different plan; without it, the key holds nothing of the option.
            *(() if found_options.default else (found_options._key(),)),
        ),
        spectrum=spectrum,
        one_pixel=one_pixel,
        zero_terms=zero,
        options=found_options,
        strided_scales=strided_scales,
    )
    return plan, tables


def _zero_terms_single_domain(
    wavelets: WaveletPlanSingleDomain,
    candidates: Mapping[Any, MeanWeights | None],
    one_pixel: Collection[Any],
    stacklevel: int,
    tables: Any = None,
) -> tuple[Any, ...]:
    """The means of the low-pass pairs whose covariance is 0 whatever the data, left out of the
    plan (maths.md M-LOWPASS, "Terms that are 0 whatever the data"), but those already left out
    over one pixel: as :func:`zero_lowpass_pairs_single_domain` finds them, on 1D, 2D and
    HEALPix data alike, with the ``tables`` the wavelet plan was built with. Its check by the
    static patterns, :func:`zero_lowpass_pairs_static_single_domain`, temporary, warns with an
    :class:`InternalInconsistencyWarning` where it disagrees, placed by ``stacklevel`` as for
    ``warnings.warn``."""
    seeded = [
        k
        for k in zero_lowpass_pairs_single_domain(wavelets, candidates, tables)
        if k not in one_pixel
    ]
    static = [
        k
        for k in zero_lowpass_pairs_static_single_domain(wavelets, candidates, tables)
        if k not in one_pixel
    ]
    if set(seeded) != set(static):
        warnings.warn(
            "an internal inconsistency of ESTEL: report it as a bug, with the shape of the data, "
            "their mask, pbc, J and L. The low-pass terms that are 0 whatever the data differ "
            f"between the plan's two checks (maths.md M-LOWPASS): from random maps {seeded}, "
            f"from the patterns {static}, on {wavelets.geometry.__name__} data of shape "
            f"{wavelets.spatial_shape}, pbc={wavelets.pbc}, J={wavelets.J}, L={wavelets.L}, "
            f"{'no mask' if wavelets.mask is None else f'{int(wavelets.mask.sum())} missing'}. "
            "The plan keeps those from random maps.",
            InternalInconsistencyWarning,
            stacklevel=stacklevel + 1,
        )
    return tuple(seeded)


def _zero_terms_tensor_prod(wavelets: WaveletPlanTensorProd, stacklevel: int) -> FindZeroTensorProd:
    """How the loop of a tensor product decides its S3 and S4 that are 0 whatever the data
    (maths.md M-LOWPASS, "Terms that are 0 whatever the data";
    ``_tensor_prod.FindZeroTensorProd``): as :func:`zero_lowpass_pairs_tensor_prod` finds them.
    A product of one block is 1D or 2D data, where the static patterns of
    :func:`zero_lowpass_pairs_static_single_domain` are defined: there they check it, with the
    warning of :func:`_zero_terms_single_domain` where they disagree, placed by ``stacklevel`` as
    for ``warnings.warn``. On two blocks or more no pattern is defined, and the random maps
    decide alone: such terms are rare there (none in 1,500 random products measured when LF6
    was written), but they exist, for example on 1D x 1D data whose mask leaves X 3 pixels."""

    def find(
        masks: Any, x_window: NDArray[np.bool_], pairs: Mapping[Any, NDArray[np.bool_]]
    ) -> tuple[Any, ...]:
        seeded = zero_lowpass_pairs_tensor_prod(wavelets, masks, x_window, pairs)
        if len(wavelets.blocks) != 1:
            return seeded
        # The keys of 1D and 2D data, ints, for the patterns: ("S3", (J,), (J,)) is ("S3", J, J).
        cartesian = {(key[0], *(j for (j,) in key[1:])): key for key in pairs}
        block = wavelets.block_plan_cartesian()
        found = zero_lowpass_pairs_static_windows_single_domain(
            block, x_window, {key: pairs[mine] for key, mine in cartesian.items()}
        )
        static = [cartesian[key] for key in found]
        if set(seeded) != set(static):
            warnings.warn(
                "an internal inconsistency of ESTEL: report it as a bug, with the shape of the "
                "data, their mask, pbc, J and L. The low-pass terms that are 0 whatever the data "
                f"differ between the plan's two checks (maths.md M-LOWPASS): from random maps "
                f"{list(seeded)}, from the patterns {static}, on a tensor product of one "
                f"{block.geometry.__name__} block of shape {block.spatial_shape}, "
                f"pbc={block.pbc}, J={block.J}, L={block.L}, "
                f"{'no mask' if block.mask is None else f'{int(block.mask.sum())} missing'}. "
                "The plan keeps those from random maps.",
                InternalInconsistencyWarning,
                stacklevel=stacklevel + 2,
            )
        return seeded

    return find


def resolve_compute_ps(compute_ps: object, geometry: type[Data]) -> bool:
    """Whether an operator on data of the class ``geometry`` computes the power spectrum, from
    its ``compute_PS``: ``None`` (the default) means the spectrum on 2D data and none on other
    data, where ESTEL 1.0.0 has none (transfer document, Part II, §12.6); True on other data raises
    :func:`spectrum_only_2d`. The one rule of ``STOperator`` and of the syntheses (M-SYN-OPS)."""
    if compute_ps is not None and not isinstance(compute_ps, bool | np.bool_):
        raise TypeError(f"compute_PS={compute_ps!r}: pass True, False or None (the default).")
    two_d = geometry._geometry == "2d"
    if compute_ps and not two_d:
        raise ValueError(
            "compute_PS=True: "
            + spectrum_only_2d(geometry.__name__, "Pass compute_PS=False, or leave it to None.")
        )
    return two_d if compute_ps is None else bool(compute_ps)


def _spectrum_single_domain(
    wavelets: WaveletPlanSingleDomain,
    J: int | None,  # noqa: N803 (maths.md notation)
    compute_ps: object,
    n_bins: object,
    jmin: object,
    method: object = "auto",
) -> SpectrumEstimatorPlan2D | None:
    """The :class:`SpectrumEstimatorPlan2D` of :func:`build_plan_single_domain`, or ``None`` without
    ``compute_PS``, whose options must then keep their defaults (decision on #148).
    ``compute_PS=None`` means the default: the spectrum on 2D data, none on other data, where ESTEL
    1.0.0 has none (transfer document, Part II, §12.6), and where ``compute_PS=True`` or a spectrum
    option raises :func:`spectrum_only_2d`."""
    two_d = wavelets.geometry._geometry == "2d"
    if not resolve_compute_ps(compute_ps, wavelets.geometry):
        changed = [
            f"{name}={value!r}"
            for name, value, default in (
                ("n_bins", n_bins, None),
                ("Jmin", jmin, 0),
                ("spectrum_method", method, "auto"),
            )
            if value is not default and value != default
        ]
        if changed and not two_d:
            raise ValueError(
                f"{', '.join(changed)}: "
                + spectrum_only_2d(
                    wavelets.geometry.__name__,
                    "These options act only on the power spectrum, with compute_PS=True; leave "
                    "them to their defaults.",
                )
            )
        if changed:
            raise ValueError(
                f"{', '.join(changed)}: these options act only on the power spectrum, with "
                "compute_PS=True; leave them to their defaults otherwise (maths.md §1.9)."
            )
        return None
    return build_spectrum_plan_2d(
        wavelets.spatial_shape,
        wavelets.geometry,
        J,
        n_bins,
        jmin,
        method,
        wavelets.pbc,
        wavelets.mask,
    )


# ---------------------------------------------------------------------- tensor products


@dataclass(frozen=True, eq=False)
class STPlanTensorProd(STPlan):
    """The static description of the statistics of a tensor product (maths.md M-NOT-TENSORPROD,
    M-LP, M-IDX-TENSORPROD, M-CHAN; transfer document, Part II, §12.6; task T3.6): what the compact
    layout, the normalisation and the files need, and the static description of the loop of task
    T3.2 (:attr:`loop`).

    Built by :func:`build_statistics_plan_tensor_prod` from the plan of the wavelet operator of
    the tensor product (``WaveletPlanTensorProd``, task T3.1); NumPy only, immutable and
    hashable. Its index sets are those of each block (M-IDX-TENSORPROD): the index set of the tensor
    product is their Cartesian product, which the layout enumerates chunk by chunk, never as a
    table the size of the full grid.
    """

    _operator_name: ClassVar[str] = "STOperatorTensorProd"
    _full_grid_limit: ClassVar[int | None] = 2 * 1024**3
    _select_axes: ClassVar[tuple[str, ...] | None] = ("c", "c1", "c2")
    _reducible: ClassVar[bool] = False

    @property
    def _spectrum_plan(self) -> SpectrumEstimatorPlan2D | None:
        return None  # ESTEL 1.0.0 has no spectrum of a tensor product

    geometry: type[Data]
    """``DataTensorProd``."""
    wavelets: WaveletPlanTensorProd
    """The plans of the blocks, in block order (task T3.1)."""
    block_geometries: tuple[type[Data], ...]
    """The geometry of each block, ``Data2D`` or ``Data1D``."""
    pbc: tuple[bool, ...]
    """Whether each block is periodic."""
    J: tuple[int, ...]
    """J_a, the number of wavelet scales of each block."""
    L: tuple[int, ...]
    """L_a, the number of orientations of each block."""
    kernel_size: int
    """K, the size of the wavelet kernels, the same in every block (M-W1-TENSORPROD)."""
    spatial_shape: tuple[int, ...]
    """The spatial shape of the data at full resolution, the axes of every block in order."""
    n_channels: int
    """Nc, fixed when the plan is built."""
    cross_matrix: NDArray[np.bool_]
    """``cross_matrix``, read-only, ``(Nc, Nc)``, upper triangle (M-CHAN)."""
    pairs: ChannelPairs
    """The channel pairs of each family (M-CHAN)."""
    standardize: bool
    """Whether each map is standardised before the transform (M-MOM, M-STD)."""
    loop: LoopTensorProd
    """The static description of the loop (``_tensor_prod``; task T3.2): per scale, the
    windows and denominators of S1 and S2; per scale j3 of J', the arms, the crops of the
    blocks, and the rows and denominators of the chunks of S3 and S4. Determined by the other
    fields, so not part of the identity of the plan."""
    first_layer: tuple[tuple[int, ...], ...]
    """For each block, its scales of S1 and S2: 0 … J'_a - 1, with J'_a = J_a + 1 when the
    block has a low-pass filter, whose scale is J_a (M-IDX-TENSORPROD, M-LP)."""
    s3: tuple[tuple[tuple[int, int], ...], ...]
    """For each block, its pairs ``(j2, j3)`` of S3, j2 ≤ j3 < J'_a, its low-pass scale
    included (M-IDX-TENSORPROD, M-LOWPASS)."""
    s4: tuple[tuple[tuple[int, int, int], ...], ...]
    """For each block, its triples ``(j1, j2, j3)`` of S4, j1 ≤ j2 ≤ j3 < J'_a, its low-pass
    scale included (M-IDX-TENSORPROD, M-LOWPASS)."""
    _key: tuple[Any, ...] = field(repr=False)
    options: SecondLayerOptions = DEFAULT_OPTIONS
    """The prototype option of the second layer (``_options``), off by default; the loop
    (:attr:`loop`) is built with it."""

    @property
    def strided_scales(self) -> tuple[ScaleTensorProd, ...]:
        """The scales j3 whose second layer is on Γ (``SecondLayerScale.stride``): those whose
        smallest S3 or S4 window keeps at least ``options.min_points`` points there; empty
        without the stride."""
        return tuple(s.j3 for s in self.loop.second_layer if s.stride != 1)

    @property
    def n_blocks(self) -> int:
        return len(self.J)

    @property
    def lowpass_blocks(self) -> tuple[bool, ...]:
        """Whether each block has a low-pass filter: every block, whatever its sizes (maths.md
        M-LOWPASS, "Tensor products"; OP-34 removed), read from the plans of the blocks. The
        flags are kept for the normalisation and the saved files, which record them per block
        (``blocks_tensor_prod``)."""
        return tuple(block.has_lowpass for block in self.wavelets.blocks)

    @property
    def n_scales(self) -> tuple[int, ...]:
        """J'_a, the number of scales of S1 and S2 in each block, the low-pass scale included."""
        return tuple(len(scales) for scales in self.first_layer)

    @property
    def empty_scales(self) -> tuple[tuple[int, ...], ...]:
        """The scales whose S1 and S2 have no valid pixel: NaN coefficients, not computed and
        not stored (M-MEAN, OP-3), in lexicographic order (``LoopTensorProd.empty``, as for the
        next two)."""
        return tuple(j for (j,) in self._empty("S1"))

    @property
    def empty_s3_pairs(self) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
        """The pairs (j2, j3) whose S3 has no valid pixel (OP-3), in the order of the loop."""
        return tuple((j2, j3) for j2, j3 in self._empty("S3"))

    @property
    def empty_s4_triples(self) -> tuple[tuple[tuple[int, ...], ...], ...]:
        """The triples (j1, j2, j3) whose S4 has no valid pixel (OP-3), in the order of the
        loop."""
        return tuple(self._empty("S4"))

    @property
    def one_pixel(self) -> tuple[tuple[Any, ...], ...]:
        """The keys of the means whose window has a single pixel, ``("S1", j)`` (S1 and S2),
        ``("S3", j2, j3)`` and ``("S4", j1, j2, j3)``, in the order of the loop: NaN coefficients,
        not computed and not stored (M-COV, "The window"), as on single-domain data. They are not
        in the three above, which have none."""
        return tuple(key for key in self.loop.means if key in self.loop.one_pixel)

    def _left_out(self, family: str) -> frozenset[tuple[tuple[int, ...], ...]]:
        """The scales of the means of ``family`` that are not computed: those with no valid pixel
        and those with a single one."""
        loop = self.loop
        left_out = loop.empty | loop.one_pixel | loop.zero
        return frozenset(key[1:] for key in left_out if key[0] == family)

    def _empty(self, family: str) -> list[tuple[tuple[int, ...], ...]]:
        """The scales of the means of ``family`` in ``loop.empty``, in the order of the loop."""
        loop = self.loop
        return [key[1:] for key in loop.means if key in loop.empty and key[0] == family]

    def orientations_at(self, scale: tuple[int, ...]) -> tuple[int, ...]:
        """The orientation shape of the chunks of S1 and S2 at the multi-index ``scale``
        (``statistics._grid.orientations_at_tensor_prod``)."""
        return orientations_at_tensor_prod(scale, self.J, self.L)

    @property
    def mask(self) -> NDArray[np.bool_] | None:
        """The missing values on the product grid, m⁽⁰⁾ of maths.md M-MASK-TENSORPROD, of the
        spatial shape (True = missing), read-only, or ``None``."""
        return self.wavelets.mask

    def _check_data(self, data: Data, filters: STFilters) -> None:
        if not isinstance(filters, STFiltersTensorProd):
            raise TypeError(_OTHER_OPERATORS)
        # The public mask of the data, of the spatial shape, against that of the plan.
        found, mine = data.mask, self.mask
        if found is None or mine is None:
            same_mask = found is None and mine is None
        else:
            same_mask = bool(np.array_equal(found, mine))
        # A DataTensorProd (isinstance), whose blocks L2 reads without importing its class
        # (reference, §2.4).
        if not (
            isinstance(data, self.geometry)
            and tuple(cast(Any, data).blocks) == self.block_geometries
            and tuple(data.shape[2:]) == self.spatial_shape
            and data.pbc == self.pbc
            and same_mask
        ):
            names = ", ".join(g.__name__ for g in self.block_geometries)
            raise ValueError(
                f"the data ({type(data).__name__}, spatial shape {tuple(data.shape[2:])}, "
                f"pbc={data.pbc}) differ from those the plan was built for (DataTensorProd with "
                f"the blocks [{names}], spatial shape {self.spatial_shape}, "
                f"pbc={list(self.pbc)}, and the same mask of missing values). The plan is "
                "static: build a new STOperatorTensorProd for these data."
            )

    def _build_filters(
        self, backend_name: str, dtype: FloatDType, device: Any, tables: Any = None
    ) -> STFiltersTensorProd:
        # A tensor product builds no tables with its plan: ``tables`` is None.
        return build_filters_tensor_prod(self, backend_name, dtype, device)

    def _values(self, data: Data, filters: STFilters) -> ScatteringValues:
        return values_tensor_prod(data, self, cast(STFiltersTensorProd, filters))  # by _check_data

    def _layout(self) -> Layout:
        return layout_tensor_prod(self)

    def _check_reference(self, reference: _NormReference, n_batch: int, dtype: Any) -> None:
        check_reference_tensor_prod(reference, self, n_batch, dtype)

    def _self_reference(
        self, backend: Backend, buffer: Any, layout: Layout, ref_batch_mean: bool
    ) -> _NormReference:
        return self_reference(
            backend,
            buffer,
            layout,
            auto_scales_tensor_prod(self),
            int(np.prod(self.L, dtype=np.int64)),
            ref_batch_mean,
            blocks_tensor_prod(self),
        )

    def _content(self) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
        """The content of a saved file, in the schema of ``estel.io``."""
        _check_saveable(self.options)
        content = {
            "geometry": self.geometry._geometry,
            "blocks": [g._geometry for g in self.block_geometries],
            "J": list(self.J),
            "L": list(self.L),
            # The format of the files is kept: "ST", the only low-pass filter of the blocks since
            # 19 December 2026 (maths.md M-LP); a file with another value is refused on loading.
            "lowpass": "ST",
            "kernel_size": self.kernel_size,
            "spatial_shape": list(self.spatial_shape),
            "pbc": list(self.pbc),
            "n_channels": self.n_channels,
            "standardize": self.standardize,
        }
        arrays = {} if self.mask is None else {"mask": np.asarray(self.mask)}
        return content, arrays


def build_statistics_plan_tensor_prod(
    data: Data,
    J: Any = None,  # noqa: N803 (maths.md notation)
    L: Any = None,  # noqa: N803
    *,
    kernel_size: int | None = None,
    cross_matrix: Any = None,
    standardize: bool = False,
    stacklevel: int = 1,
    options: SecondLayerOptions | None = None,
) -> STPlanTensorProd:
    """The :class:`STPlanTensorProd` of a ``DataTensorProd``, with one J and one L per block
    (M-DATA-TENSORPROD, M-DEF-TENSORPROD: a list, an entry ``None`` giving the default of the
    block). The values of ``data`` are not read. ``cross_matrix`` and ``standardize`` are those
    of :func:`build_plan_single_domain`. The static description of the loop, its index tables,
    crop widths and mean denominators, is built here too (:attr:`STPlanTensorProd.loop`).

    Every block has its low-pass filter, whatever its sizes (maths.md M-LOWPASS, "Tensor
    products": OP-34 removed; M-LP). Warns once when some means have no valid pixel, after the
    missing values and the crop of maths.md M-CROP, never reduced to fit a block, listing them:
    their coefficients are NaN, not computed and not stored, as on single-domain data (M-MEAN,
    OP-3; maths.md M-MASK-TENSORPROD, "Empty windows"); once when
    some have a single pixel, left out likewise (M-COV, "The window"); and once when some S3 or
    S4 are 0 whatever the data, left out likewise (M-LOWPASS, "Terms that are 0 whatever the
    data"). Raises a ``ValueError`` when no mean of a whole
    family can be computed. ``stacklevel`` places the warnings, as for
    ``warnings.warn``, from the caller of this function: 1 for that caller, 2 for its caller.
    ``options`` is the prototype option of the second layer (``_options``; ``None``: the
    default), applied along every block by the loop (``_tensor_prod.build_loop_tensor_prod``);
    with the stride, one more warning names the scales the floor leaves on the full grid."""
    if not isinstance(data, Data) or data._geometry != "tensor_prod":
        raise TypeError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            f"the statistics of a tensor product take a DataTensorProd, got "
            f"{type(data).__name__}; for 1D, 2D and HEALPix data, use build_plan_single_domain."
        )
    _check_standardize(standardize)
    # The low-pass filter of every block (M-LOWPASS) comes with their plans.
    wavelets = build_wavelet_plan_tensor_prod(cast(Any, data), J, L, kernel_size=kernel_size)
    matrix = _cross_matrix(cross_matrix, data.n_channels)
    pairs = channel_pairs(matrix)
    found_options = DEFAULT_OPTIONS if options is None else options
    # The crops come from the data's hook, through the wavelet operator bound to them; since
    # LF57 they are never reduced (M-CROP), so they give no warning (OP-13 removed).
    loop = build_loop_tensor_prod(
        WaveletOperatorTensorProd.from_parts(data, wavelets),
        tuple({(c, c) for c in pairs.auto} | set(pairs.cross)),
        pairs.ordered,
        data.n_channels,
        _zero_terms_tensor_prod(wavelets, stacklevel + 1),
        found_options,
    )
    # The means with no pixel left, or a single one, and the terms 0 whatever the data: the check
    # of single-domain data (M-MEAN, OP-3; M-COV, "The window"; M-LOWPASS).
    _check_empty_means(loop.means, loop.empty, stacklevel + 1, loop.one_pixel, loop.zero)
    _warn_unstrided(
        [(f"j3={j3}", n) for j3, n in loop.unstrided], found_options.min_points, stacklevel + 1
    )
    _check_lowpass_arm_tensor_prod(loop, wavelets.J)
    # S1 to S4 at every scale of J', the low-pass scale of each block included (M-LOWPASS).
    scales = tuple(range(block.J + 1) for block in wavelets.blocks)
    return STPlanTensorProd(
        geometry=type(data),
        wavelets=wavelets,
        block_geometries=tuple(b.geometry for b in wavelets.blocks),
        pbc=tuple(b.pbc for b in wavelets.blocks),
        J=wavelets.J,
        L=wavelets.L,
        kernel_size=wavelets.blocks[0].kernel_size,
        spatial_shape=wavelets.spatial_shape,
        n_channels=data.n_channels,
        cross_matrix=matrix,
        pairs=pairs,
        standardize=bool(standardize),
        loop=loop,
        first_layer=tuple(tuple(js) for js in scales),
        s3=tuple(tuple((j2, j3) for j3 in js for j2 in range(j3 + 1)) for js in scales),
        s4=tuple(
            tuple((j1, j2, j3) for j3 in js for j2 in range(j3 + 1) for j1 in range(j2 + 1))
            for js in scales
        ),
        _key=(
            wavelets,
            data.n_channels,
            matrix.tobytes(),
            bool(standardize),
            # With the stride, a different plan; without it, the key holds nothing of the option.
            *(() if found_options.default else (found_options._key(),)),
        ),
        options=found_options,
    )


# ---------------------------------------------------------------------- helpers


def _second_layer_windows_single_domain(
    j3: int,
    weights: Mapping[Any, MeanWeights],
    s3: Mapping[tuple[int, int], MeanWeights],
    s4: Mapping[tuple[int, int, int], MeanWeights],
    band: MeanWeights | None = None,
) -> SecondLayerWindowsSingleDomain | None:
    """The second-layer maps of scale ``j3`` and their windows, or ``None`` when ``j3`` has no
    S3 and no S4 mean.

    The window of the map ψ_{j3} ⋆ U_{j2} is the weights of S4 at (j2, j2, j3), a mean of that
    map alone, and the window of the band map W_{j3} x those of S1 at j3: a map that enters a
    mean that is computed keeps at least the pixels of that mean, so both exist. At a strided
    band scale (``_options``, M-STRIDE) the weights of S4 are those of Γ already, and ``band``
    holds the window of the band map on Γ (:func:`_apply_stride_single_domain`), which shares its
    array with the arms that have its window, as on the full grid.
    """
    arms = tuple(
        j2
        for j2 in range(j3 + 1)
        if (j2, j3) in s3 or any(j2 in key[:2] and key[2] == j3 for key in s4)
    )
    if not arms:
        return None
    of_arms = [weights[("S4", j2, j2, j3)] for j2 in arms]
    of_band = None
    if any(key[1] == j3 for key in s3):
        of_band = weights[("S1", j3)] if band is None else band
    used = [*of_arms, *([] if of_band is None else [of_band])]
    if all(w.denominator == w.weights.size for w in used):
        return SecondLayerWindowsSingleDomain(
            arms=arms, windows=(), arm_windows=(), band_window=None
        )
    # The weights of one level, border and mask are one object (``mean_weights``).
    distinct = list({id(w.weights): w.weights for w in used}.values())
    position = {id(window): i for i, window in enumerate(distinct)}
    return SecondLayerWindowsSingleDomain(
        arms=arms,
        windows=tuple(distinct),
        arm_windows=tuple(position[id(w.weights)] for w in of_arms),
        band_window=None if of_band is None else position[id(of_band.weights)],
    )


def _check_lowpass_arm_tensor_prod(loop: LoopTensorProd, n_scales: tuple[int, ...]) -> None:
    """Raise when X, the map with the low-pass filter in every block, keeps at most one pixel
    while an arm made from it, Φ U_J, keeps two or more: ESTEL relies on there being none
    (measured on 5,759 random masks, on 1D x 1D and 2D x 1D products), since the loop does not
    centre X then (maths.md M-COV, "The window")."""
    low = tuple(n_scales)
    left_out = loop.empty | loop.one_pixel
    if ("S1", low) not in left_out:
        return
    # The covariances whose arm is Φ U_J: S3[J; J] and S4[j1, J; J], j1 ≤ J.
    of_x = [key for key in loop.means if key[0] in ("S3", "S4") and key[-2:] == (low, low)]
    if any(key not in left_out for key in of_x):
        raise RuntimeError(
            "an internal inconsistency of ESTEL: report it as a bug, with the shape of the "
            "data, J, L and its mask. The map with the low-pass filter in every block keeps "
            "at most one pixel, but a covariance of its scale keeps two or more (maths.md "
            'M-COV, "The window"; M-LOWPASS).'
        )


def _check_lowpass_arm_single_domain(weights: Mapping[Any, MeanWeights], n_scales: int) -> None:
    """Raise if the plan computes a mean of Φ U_J, the low-pass map of the modulus of the
    low-pass map X, while the window of X, over which X is centred before its modulus is taken
    (maths.md M-LOWPASS, "Maps"), has at most one pixel. No data give such a plan: Φ U_J is valid
    where enough of X is, and it loses one more pixel at the end of a non-periodic axis."""
    if ("S1", n_scales) in weights:
        return
    of_arm = [k for k in weights if k != "moments" and k[0] == "S4" and k[2] == n_scales]
    if of_arm:
        raise RuntimeError(
            "an internal inconsistency of ESTEL: report it as a bug, with the shape of the data, "
            f"their mask and J. {_label_of_mean(of_arm[0])} has more than one pixel, but "
            f"{_label_of_mean(('S1', n_scales))} has not (maths.md M-LOWPASS)."
        )


def _centring_single_domain(
    wavelets: WaveletPlanSingleDomain,
    weights: Mapping[Any, MeanWeights],
    s3: Mapping[tuple[int, int], MeanWeights],
    second_layer: Mapping[int, SecondLayerWindowsSingleDomain],
    strided: frozenset[int] = frozenset(),
    bands: Mapping[int, MeanWeights] = MappingProxyType({}),
) -> CentringSingleDomain:
    """The :class:`CentringSingleDomain` of a plan (maths.md M-COV, "Cost", "What the plan
    centres"; M-WIN), from its wavelet plan and the weights of its means.

    Where the wavelet plan proves the mean of every wavelet map zero, the low-pass scale alone
    keeps windows, for its arms. Otherwise, per scale j3,
    the windows of the maps of its level, the window of each arm (that of S4 at (j2, j2, j3), a
    mean of that map alone) and of the band map (that of S1 at j3), with the number of pixels of
    each intersection: rectangles without mask, at most one per width, and the 0/1 maps of
    ``second_layer`` with a mask.

    A band scale of ``strided`` (``_options``, maths_step2.md M-STRIDE) always keeps its windows,
    those of Γ, that of its band map (``bands``) included: on Γ no mean is proved zero, so its S3
    and S4 are corrected whatever the regime."""
    proved = wavelets.proves_zero_mean
    regime: CentringRegime = (
        "proved" if proved else "slices" if wavelets.mask is None else "weights"
    )
    lowpass = wavelets.J if wavelets.has_lowpass else None
    means = {
        # With "proved", the band map of the low-pass scale, Φ x, has a zero mean: no window.
        j3: _second_layer_means_single_domain(
            j3, maps, regime, weights, {} if proved and j3 not in strided else s3, bands.get(j3)
        )
        for j3, maps in second_layer.items()
        if not proved or j3 == lowpass or j3 in strided
    }
    return CentringSingleDomain(
        regime=regime, second_layer=MappingProxyType(means), lowpass=lowpass, strided=strided
    )


def _second_layer_means_single_domain(
    j3: int,
    maps: SecondLayerWindowsSingleDomain,
    regime: CentringRegime,
    weights: Mapping[Any, MeanWeights],
    s3: Mapping[tuple[int, int], MeanWeights],
    band_on_gamma: MeanWeights | None = None,
) -> SecondLayerMeans:
    """The :class:`SecondLayerMeans` of the scale ``j3``: the windows of the arms
    (those of S4 at (j2, j2, j3)) and of the band map (that of S1 at j3, when ``s3`` has a mean of
    j3 to correct), as rectangles when there
    are no 0/1 maps (without mask, or a mask with no missing pixel, whose windows are the whole
    level), and the number of pixels of each intersection. At a strided band scale the weights of
    S4 are those of Γ, and ``band_on_gamma`` the window of the band map there."""
    own = [weights[("S4", j2, j2, j3)] for j2 in maps.arms]
    band = None
    if any((j2, j3) in s3 for j2 in maps.arms):
        band = weights[("S1", j3)] if band_on_gamma is None else band_on_gamma
    if regime == "weights" and maps.windows:
        return means_over_maps(maps.windows, maps.arm_windows, maps.band_window)
    used = [*own, *([] if band is None else [band])]
    if any(w.box is None for w in used):
        raise RuntimeError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            "A window of data without missing values is not a rectangle."
        )
    return means_over_boxes(
        [cast(Box, w.box) for w in own], None if band is None else cast(Box, band.box)
    )


def _apply_stride_single_domain(
    weights: Mapping[Any, MeanWeights],
    scales: tuple[int, ...],
    options: SecondLayerOptions,
    ndim: int,
) -> tuple[dict[Any, MeanWeights], tuple[int, ...], dict[int, MeanWeights], list[tuple[int, int]]]:
    """The stride of the second layer in the plan of single-domain data (``_options``;
    maths_step2.md M-STRIDE): ``weights``, the means that are computed, with the S3 and S4 means
    of the band scales above the floor taken over Γ ∩ w; these band scales; for each that has an
    S3 mean, the window of its band map on Γ; and the band scales left on the full grid, each
    with the smallest count its S3 or S4 means would keep on Γ.

    Γ is one pixel in ``options.stride`` along each of the ``ndim`` spatial axes of the level, the
    even positions. A mean on Γ keeps the pixels of its window that are on Γ: its weights are
    those of the full grid, subsampled; its denominator their number; its rectangle, when it is
    one, that of the subsampled weights (M-WIN). The means that share their weights on the full
    grid share them on Γ. A band scale j3 is strided when every S3 and S4 mean of j3 that is
    computed keeps at least ``options.min_points`` points on Γ (the floor, at least 2): the keys
    of ``weights`` never change, so the layout is that of the full grid. The means of the field
    and of the first layer are unchanged. NumPy only, when a plan is built."""
    slices = subsample_slices(ndim, options.stride)

    def subsampled(found: MeanWeights) -> MeanWeights | None:
        array = np.ascontiguousarray(found.weights[slices])
        array.flags.writeable = False
        denominator = float(array.sum())
        if denominator == 0.0:
            return None
        return MeanWeights(
            level=found.level,
            border=found.border,
            border_end=found.border_end,
            weights=array,
            denominator=denominator,
            box=window_box(array),
        )

    # One mean on Γ per distinct weights of the full grid: the means that share theirs still do.
    distinct = {id(w.weights): w for key, w in weights.items() if key != "moments"}
    on_gamma = {found: subsampled(w) for found, w in distinct.items()}

    def of_second_layer(key: Any) -> bool:
        return key != "moments" and key[0] in ("S3", "S4")

    def points(key: Any) -> float:
        found = on_gamma[id(weights[key].weights)]
        return 0.0 if found is None else found.denominator

    counts = {
        j3: min(points(key) for key in keys)
        for j3 in scales
        if (keys := [key for key in weights if of_second_layer(key) and key[-1] == j3])
    }
    strided = tuple(j3 for j3, n in counts.items() if n >= options.min_points)
    below = [(j3, int(n)) for j3, n in counts.items() if n < options.min_points]

    def kept(key: Any) -> MeanWeights:
        # A mean of a strided band scale keeps at least the floor of points on Γ, and its band
        # map at least those of its S3: a breach fails here, not as a shape error in the loop.
        found = on_gamma[id(weights[key].weights)] if key in weights else None
        if found is None:
            raise RuntimeError(
                "an internal inconsistency of ESTEL: report it as a bug, with the shape of the "
                f"data, their mask, pbc, J and ESTEL_STRIDE_MIN_POINTS. {_label_of_mean(key)} "
                "belongs to a strided band scale but keeps no pixel on the strided grid "
                "(maths_step2.md M-STRIDE)."
            )
        return found

    chosen = {
        key: kept(key) if of_second_layer(key) and key[-1] in strided else found
        for key, found in weights.items()
    }
    # The window of the band map on Γ, for the band scales that have an S3 mean.
    bands = {
        j3: kept(("S1", j3))
        for j3 in strided
        if any(key != "moments" and key[0] == "S3" and key[-1] == j3 for key in weights)
    }
    return chosen, strided, bands, below


def _warn_unstrided(below: list[tuple[str, int]], floor: int, stacklevel: int) -> None:
    """One ``UserWarning`` naming the band scales the floor of the stride leaves on the full
    grid, with the smallest count of points their means would keep on Γ; nothing when ``below``
    is empty. ``stacklevel`` places it from the caller of this function."""
    if not below:
        return
    listed = ", ".join(f"{label} ({n} points)" for label, n in below)
    warnings.warn(
        f"the strided second layer (ESTEL_SECOND_LAYER_STRIDE=2) leaves {len(below)} band "
        f"scale(s) on the full grid, whose smallest S3 or S4 window would keep fewer than {floor} "
        f"points on the strided grid (the floor, ESTEL_STRIDE_MIN_POINTS): {listed}. The other "
        "band scales are strided; lower the floor to stride these too.",
        UserWarning,
        stacklevel=stacklevel + 1,
    )


def _check_saveable(options: SecondLayerOptions) -> None:
    """Raise unless the plan has the default option: the statistics of the strided second
    layer are not saved (``_options``)."""
    if not options.default:
        raise NotImplementedError(
            "these statistics were computed with the prototype option of the second layer "
            f"(stride {options.stride}; register card LF38), which files do not record: compute "
            "them with the default option (unset ESTEL_SECOND_LAYER_STRIDE) to save them."
        )


def _cross_matrix(matrix: Any, n_channels: int) -> NDArray[np.bool_]:
    """``cross_matrix`` as a read-only NumPy boolean array, upper triangle; ``None`` is
    every pair c1 ≤ c2. Every channel must appear in a pair (maths.md M-CHAN, M-DEF, OP-30)."""
    if matrix is None:
        upper = np.triu(np.ones((n_channels, n_channels), dtype=bool))
        upper.flags.writeable = False
        return upper
    found = np.asarray(matrix)
    if found.dtype != np.bool_ or found.ndim != 2 or found.shape[0] != found.shape[1]:
        raise TypeError(
            f"cross_matrix: pass a square boolean array (Nc, Nc); got dtype "
            f"{found.dtype} and shape {found.shape}."
        )
    if found.shape[0] != n_channels:
        raise ValueError(
            f"cross_matrix is {found.shape}, but the data have {n_channels} channel(s): "
            f"pass a ({n_channels}, {n_channels}) matrix, or None for every pair."
        )
    upper = np.triu(found)
    for c in range(n_channels):
        if not (upper[c, :].any() or upper[:, c].any()):
            raise ValueError(
                f"cross_matrix: channel {c} has no auto statistics and appears in no "
                "cross pair (maths.md M-CHAN, OP-30). Set its diagonal entry, or an entry of one "
                "of its pairs above the diagonal, or remove the channel."
            )
    upper.flags.writeable = False
    return upper


def _check_standardize(standardize: object) -> None:
    if not isinstance(standardize, bool | np.bool_):
        raise TypeError(f"standardize={standardize!r}: pass True or False.")


_MEAN_FAMILIES = {"moments": "mean and var", "S1": "S1 and S2", "S3": "S3", "S4": "S4"}
"""The families of means, by the first item of their keys in :func:`_check_empty_means`."""


_SCALE_NAMES = {"S1": ("j",), "S3": ("j2", "j3"), "S4": ("j1", "j2", "j3")}
"""The names of the scales of each family of means, in the order of their keys, for
:func:`_label_of_mean`."""


def _family_of_mean(key: Any) -> str:
    return "moments" if key == "moments" else str(key[0])


def _label_of_mean(key: Any) -> str:
    """The name of the mean ``key`` in messages: "mean and var", "S1 and S2 (j=…)",
    "S3 (j2=…, j3=…)" or "S4 (j1=…, j2=…, j3=…)", a scale an int on single-domain data and a
    multi-index in a tensor product."""
    family = _family_of_mean(key)
    if family == "moments":
        return _MEAN_FAMILIES[family]
    scales = ", ".join(
        f"{name}={scale}" for name, scale in zip(_SCALE_NAMES[family], key[1:], strict=True)
    )
    return f"{_MEAN_FAMILIES[family]} ({scales})"


def _check_empty_means(
    means: Sequence[Any],
    empty: Collection[Any],
    stacklevel: int,
    one_pixel: Collection[Any] = (),
    zero: Collection[Any] = (),
) -> None:
    """Raise if no mean of a whole family can be computed; otherwise warn once, listing the
    means of ``empty``, which have no valid pixel and whose coefficients are NaN (M-MEAN, OP-3),
    once more, listing those of ``one_pixel``, which have a single one and are left out too
    (M-COV, "The window"), and once more, listing those of ``zero``, the low-pass pairs whose
    covariance is 0 whatever the data, left out as well (M-LOWPASS, "Terms that are 0 whatever
    the data"); each list family by family, each in the order of ``means``.
    ``stacklevel`` places the warnings from the caller of
    this function. ``means`` holds the key of every mean of the plan: ``"moments"``, or a tuple
    whose first item is its family, ``"S1"`` (S1 and S2), ``"S3"`` or ``"S4"``, then its scales,
    ints on single-domain data, multi-indices in a tensor product (maths.md M-MASK-TENSORPROD,
    "Empty windows"). One function and one advice for every geometry (the amendment to decision
    2 on #167)."""
    if not empty and not one_pixel and not zero:
        return
    advice = (
        "Use a smaller J or data with fewer missing values: the mask grows at each layer, and, on "
        "1D and 2D data and on the blocks of a tensor product that are not periodic, the border "
        "crop grows with depth (pbc=True if they are periodic)."
    )
    for family, name in _MEAN_FAMILIES.items():
        members = [key for key in means if _family_of_mean(key) == family]
        if members and all(key in empty or key in one_pixel or key in zero for key in members):
            left, rule = "no pixel", "M-MEAN, OP-3"
            if any(key in one_pixel for key in members):
                left, rule = "at most one pixel", 'M-MEAN, OP-3; M-COV, "The window"'
            if any(key in zero for key in members):
                left = f"{left}, or covariances that are 0 whatever the data,"
                rule = f'{rule}; §1.15, "Terms that are 0 whatever the data"'
            raise ValueError(
                f"no {name} coefficient can be computed: the missing values and the border crops "
                f"leave {left} for any of them (maths.md {rule}). {advice}"
            )

    def listed(keys: Collection[Any]) -> str:
        return "; ".join(
            _label_of_mean(key)
            for family in _MEAN_FAMILIES
            for key in means
            if key in keys and _family_of_mean(key) == family
        )

    if empty:
        warnings.warn(
            f"{len(empty)} mean(s) have no pixel left after the missing values and the border "
            "crop, so their coefficients are NaN and are not computed (maths.md M-MEAN, OP-3): "
            f"{listed(empty)}. {advice}",
            UserWarning,
            stacklevel=stacklevel + 1,
        )
    if one_pixel:
        warnings.warn(
            f"{len(one_pixel)} mean(s) have a single pixel left after the missing values and the "
            f"border crop: {listed(one_pixel)}. They are not computed, and their coefficients are "
            'NaN (maths.md M-COV, "The window"): over one pixel a covariance is 0 whatever the '
            "data, and S1 is the value of that pixel, too noisy to be worth its cost. "
            f"{advice}",
            UserWarning,
            stacklevel=stacklevel + 1,
        )
    if zero:
        warnings.warn(
            f"{len(zero)} covariance(s) at the low-pass scale are 0 whatever the data: "
            f"{listed(zero)}. They are not computed, and their coefficients are NaN (maths.md "
            '§1.15, "Terms that are 0 whatever the data"): the arm Φ U_J of their pair is '
            "constant over its window for every input. Use a smaller J or larger data: these "
            "terms come from the last level, J-1, when a periodic axis has only 4 pixels there, "
            "or when the missing values, the border crop or the edge of a partial sky leave it "
            "very few valid pixels.",
            UserWarning,
            stacklevel=stacklevel + 1,
        )
