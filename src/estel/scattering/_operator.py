"""``STOperator``: the scattering operator of one domain, 1D, 2D or HEALPix (transfer document, Part
II, §12.6; tasks T2.4, T2.5, T5.6).

An operator is a frozen plan plus a pure function (reference, §2.3): ``STOperator(data, ...)``
builds the static plan (``build_plan_single_domain``) and the filters
(``build_filters_single_domain``), cast once to the default dtype, and
``apply(data, ref=None, *, norm="self", ref_batch_mean=False)`` calls
``estel.functional.scattering``. Every option is set in one place only (review rule A6): the
normalisation, ``norm`` and ``ref_batch_mean``, at each call of ``apply``, so that one operator
serves every normalisation, as in STL (task T2.19); the rest at construction, the number of channels
and ``cross_matrix`` too, read from the example data (issue #17). The operator records its backend,
dtype and the static metadata of the data it was built for (geometry, spatial shape, ``pbc``, mask,
number of channels), and refuses other data.

**The reference.** As in STL (maths.md M-NORM), each call of ``apply`` with ``norm="self"``
stores the reference of the statistics it computes in the operator, replacing the one it held
with a ``UserWarning``. The reference is internal (``_NormReference``). A call with
``norm="ref"`` normalises by the reference of the ``STStatistics`` passed to
``apply(data, ref=...)``, computed with ``norm="self"``, or else by the one the operator holds,
stored by an earlier call or by :meth:`STOperator.from_statistics`. With ``norm="self"`` the
reference is part of the computation and gradients flow through it; with ``norm="ref"`` it is a
constant (LF21, closed; OP-18). Operators share no state: each holds its own reference.

**Engines.** ``engine=`` is reserved (reference, §9.2): the operator checks the name and the
capabilities of the engine in the engine registry, which in 1.0.0 holds only ``"python"``.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Sequence
from typing import Any, ClassVar, Self, TypeVar

from .._config import FloatDType, default_device, default_dtype
from ..backend import _registry
from ..data._base import Data
from ..engines import _registry as _engines
from ..functional._scattering import apply_operator
from ..statistics._arrays import dtype_name
from ..statistics._normalization import _NormReference
from ..statistics._statistics import STStatistics
from ._filters import STFilters
from ._plan import (
    STPlan,
    STPlanSingleDomain,
    STPlanTensorProd,
    build_plan_with_tables_single_domain,
    build_statistics_plan_tensor_prod,
)

_FLOAT64_DTYPES = ("float64", "complex128")


class STOperator:
    """The scattering operator of single-domain data, 1D, 2D and HEALPix: the scattering
    statistics mean, var and S1 to S4 (maths.md §1.6 to 1.8, §2.3 to 2.4, §4).

    Parameters
    ----------
    data : Data
        An example of the data, ``estel.Data1D``, ``estel.Data2D`` or ``estel.DataHealpix``: its
        geometry, spatial shape, ``pbc``, mask and number of channels fix the operator, and on
        HEALPix its ``depth`` and ``cell_ids``; its values are not read.
    J : int or None
        The number of scales of the wavelets, 0 to J - 1; by default ⌊log₂ min N⌋ - 2 (M-DEF,
        M-DEF-1D). On 1D, 2D and HEALPix data, S1 to S4 have one more, the scale J of the
        low-pass filter, with one orientation (M-LOWPASS). The spatial sizes must be divisible by
        2^(J-1) (OP-8), and exceed 2^J with ``pbc=True``: at least 3 · 2^(J-1) (M-DATA-2D,
        "Size"). On HEALPix,
        max(1, depth - 1), with 1 ≤ J ≤ depth + 1 (M-DEF-HEALPIX).
    L : int or None
        The number of orientations; by default 4 in 2D and 1 in 1D. In 1D, L is 1 or 2 (the
        second filter is the conjugate of the first, M-WAV-1D): L = 2 gives the statistics of
        L = 1, and warns (OP-40). On HEALPix, the number of gauges,
        4 by default (M-DEF-HEALPIX).
    standardize : bool or "batch"
        Remove the mean and divide by the standard deviation of each map before the transform
        (M-STD), True by default (OP-120); both values are kept with the statistics. A map of
        zero variance then has NaN statistics. ``standardize=False`` does not divide; the mean,
        kept as the statistic ``mean``, is still removed first (M-COV). ``standardize="batch"``
        takes the maps of a batch as draws of one process: one mean and one standard deviation per
        channel for the whole batch, sigma² being the mean over the batch and the pixels of the
        squared deviations from that mean, so the maps keep their differences of mean and of
        amplitude. The statistics of a map then depend on the others. It is what a synthesis from
        statistics with ``mean_field=True`` needs (:func:`estel.synthesize_from_stats`; LF58).
    cross_matrix : array_like or None
        A boolean ``(Nc, Nc)`` array: the diagonal entry of a channel asks for its auto
        statistics, the entry ``[c1, c2]``, c1 < c2, for the cross statistics of the pair; the
        entries below the diagonal are ignored. By default every pair, the upper
        triangle (M-CHAN, M-DEF). Every channel must appear in at least one pair, and
        ``norm="self"`` and ``norm="ref"`` need the diagonal entry of every channel (OP-30).
    compute_PS : bool or None
        Whether the statistics hold the power spectrum, the family ``"PS"`` (maths.md §1.9,
        §2.7): by default (``None``) True for 1D and 2D data; HEALPix data have none yet (LF24):
        ``None`` leaves it out and True raises. It is computed on the field after the
        standardisation, with the channel pairs of ``cross_matrix``, over the band of the
        operator's J, given or by default: the centres of its scales 0 to J - 1 (maths.md §1.9,
        "Range"). It needs J ≥ 2 + Jmin (OP-93), so at least 16 pixels along each axis at the
        default J: pass ``compute_PS=False`` on smaller data or with ``J=1``. The spectrum itself
        takes even and odd sizes (LF61), but the scattering statistics computed with it need sizes
        divisible by 2^(J-1) (OP-8), so even sizes here, since J ≥ 2 (OP-97).
    n_bins : int or None
        The number of bins of the spectrum: by default max(4, round(3 (J - 1 - Jmin))).
    Jmin : int
        J_min of the spectrum, 0 by default, with 0 ≤ Jmin ≤ J - 2.
    spectrum_method : str
        The estimator of the spectrum: ``"auto"`` (the default) chooses it from ``pbc`` and the
        missing pixels of ``data``; or ``"fft"``, ``"pbc_mask"``, ``"nan_mask"`` or
        ``"pbc_nan_mask"`` (maths.md §1.9). ``n_bins``,
        ``Jmin`` and ``spectrum_method`` act only with the spectrum: another value than their
        default without it raises, naming LF24 on HEALPix data, which have no spectrum.
    engine : str
        The engine that runs the computation: ``"python"``, the only engine of 1.0.0; the
        argument is reserved for the engines of later versions.
    """

    _plan: STPlan
    _filters: STFilters
    _backend: str
    _dtype: FloatDType
    _device: Any
    _engine: str
    _reference: _NormReference | None
    _plan_type: ClassVar[type[STPlan]] = STPlanSingleDomain
    """The plan of the operator's geometry, which :meth:`from_statistics` takes."""
    _other_statistics: ClassVar[str] = (
        "these are the statistics of a tensor product, which STOperator does not compute: use "
        "STOperatorTensorProd.from_statistics(stats)."
    )

    def __init__(
        self,
        data: Data,
        J: int | None = None,  # noqa: N803 (maths.md notation)
        L: int | None = None,  # noqa: N803
        *,
        standardize: bool | str = True,
        cross_matrix: Any = None,
        compute_PS: bool | None = None,  # noqa: N803 (STL's name)
        n_bins: int | None = None,
        Jmin: int = 0,  # noqa: N803 (STL's name)
        spectrum_method: str = "auto",
        engine: str = "python",
    ) -> None:
        if not isinstance(data, Data):
            raise TypeError(
                f"STOperator takes a Data object, such as estel.Data2D, got {type(data).__name__}."
            )
        plan, tables = build_plan_with_tables_single_domain(
            data,
            J,
            L,
            cross_matrix=_as_numpy(cross_matrix),
            standardize=standardize,
            compute_PS=compute_PS,  # None: the default of the geometry, resolved by the plan
            n_bins=n_bins,
            Jmin=Jmin,
            spectrum_method=spectrum_method,
            stacklevel=2,  # OP-3 at the line that builds the operator
        )
        plan.wavelets.bank()  # validates L for the geometry (M-WAV-1D)
        if plan.paired:
            warnings.warn(_TWO_ORIENTATIONS_1D, UserWarning, stacklevel=2)
        self._setup(plan, data.backend, default_dtype(), default_device(), engine, None, tables)

    @classmethod
    def from_statistics(cls, stats: STStatistics) -> STOperator:
        """The operator that computed ``stats``: the same plan (geometry, mask or blocks, J, L,
        channels, standardisation), on the current backend and default device, in the dtype of
        ``stats``, holding the reference ``stats`` were normalised with: their own with
        ``norm="self"``, which ``apply(data, norm="ref")`` then uses (M-NORM).

        Parameters
        ----------
        stats : STStatistics
            The statistics; called on ``STOperatorTensorProd``, those of a tensor product.
        """
        name = cls.__name__
        if not isinstance(stats, STStatistics):
            raise TypeError(
                f"{name}.from_statistics takes STStatistics, got {type(stats).__name__}."
            )
        plan = stats._plan
        if not isinstance(plan, cls._plan_type):
            raise ValueError(f"{name}.from_statistics: {cls._other_statistics}")
        operator = cls.__new__(cls)
        wide = dtype_name(stats._buffer) in _FLOAT64_DTYPES
        dtype: FloatDType = "float64" if wide else "float32"
        operator._setup(plan, stats._backend, dtype, default_device(), "python", stats._reference)
        return operator

    def _setup(
        self,
        plan: STPlan,
        backend: str,
        dtype: FloatDType,
        device: Any,
        engine: str,
        reference: _NormReference | None,
        tables: Any = None,
    ) -> None:
        """The state of an operator: its plan, its filters built once on ``backend`` in
        ``dtype`` by the plan (``STPlan._build_filters``), its engine checked in the registry
        (reference, §9.2), and its reference. ``tables``: the tables the plan was built with
        (``build_plan_with_tables_single_domain``), passed to the filters once and not kept (task
        T5.7).

        The convolutions and matrix products of ESTEL run with the filters of an operator
        (``apply``, ``estel.functional.scattering``, the syntheses), so this is where the backend
        is asked for the full precision of ``dtype`` on ``device``: on PyTorch, TF32 is switched
        off for float32 on CUDA, once per process (``_registry.ensure_full_precision``).
        """
        capabilities = _engines.resolve(engine)
        capabilities.check(geometry=plan.geometry._geometry, dtype=dtype)
        self._plan = plan
        self._backend = backend
        self._dtype = dtype
        self._device = device
        self._engine = engine
        self._filters = plan._build_filters(backend, dtype, device, tables)
        self._reference = reference
        _registry.ensure_full_precision(backend, device, dtype)

    # ------------------------------------------------------------------ accessors

    @property
    def plan(self) -> STPlan:
        """The static plan of the transform, for ``estel.functional.scattering``."""
        return self._plan

    @property
    def filters(self) -> STFilters:
        """The filters and the arrays derived to apply them, for
        ``estel.functional.scattering``."""
        return self._filters

    @property
    def J(self) -> int | tuple[int, ...]:  # noqa: N802 (maths.md notation)
        """The number of scales: an int for single-domain data, one per block for a tensor
        product."""
        return self._plan.J

    @property
    def L(self) -> int | tuple[int, ...]:  # noqa: N802
        """The number of orientations: an int for single-domain data, one per block for a
        tensor product, over [0, π) for a 2D block: a 2D block after the first has twice as
        many, over [0, 2π), along its orientation axes (maths.md M-ORIENT-TENSORPROD)."""
        return self._plan.L

    @property
    def standardize(self) -> bool | str:
        """Whether each map is standardised before the transform: True, False, or ``"batch"``, one
        mean and one standard deviation per channel for the batch (M-STD)."""
        return self._plan.standardize

    def _not_standardizing(self) -> STOperator:
        """This operator with ``standardize=False``: the same plan but for that field, and the same
        filters, which do not depend on it, so that nothing is built again. The syntheses
        compute the statistics of the target with one and those of the running field with the
        other (maths.md M-SYN-OPS)."""
        plan = self._plan._with_standardize(False)
        new = type(self).__new__(type(self))
        new._plan, new._filters = plan, self._filters._with_plan_key(plan._key)
        new._backend, new._dtype, new._device = self._backend, self._dtype, self._device
        new._engine, new._reference = self._engine, None
        return new

    # ------------------------------------------------------------------ apply

    def apply(
        self,
        data: Data,
        ref: STStatistics | None = None,
        *,
        norm: str = "self",
        ref_batch_mean: bool = False,
    ) -> STStatistics:
        """The statistics of ``data`` (maths.md §1.6 to 1.8, §3), as ``STStatistics``, normalised
        as chosen at this call (M-NORM).

        A channel of ``cross_matrix`` without auto statistics has no normalisation scale:
        ``norm="self"`` and ``norm="ref"`` raise, and ``norm="none"`` computes its cross
        statistics (M-CHAN, OP-30).

        Parameters
        ----------
        data : Data
            Data with the geometry, spatial shape, ``pbc``, mask and number of channels of the
            example the operator was built from (on HEALPix, its ``depth`` and ``cell_ids``; for
            a tensor product, its blocks, their sizes and ``pbc``), its backend, and its dtype;
            the batch size may differ.
        ref : STStatistics or None
            Statistics of the same geometry computed with ``norm="self"``, whose reference
            ``norm="ref"`` uses. Taken with ``norm="ref"`` only.
        norm : {"self", "ref", "none"}
            ``"self"`` (the default) normalises the statistics by themselves; the operator
            stores their reference, replacing the one it held with a ``UserWarning``, and
            gradients flow through it. ``"ref"`` normalises them by the reference of ``ref``,
            or else by the one the operator holds, from an earlier ``norm="self"`` call or
            :meth:`from_statistics`; no gradient flows through it. ``"none"`` does not
            normalise.
        ref_batch_mean : bool
            ``True`` averages the ``norm="self"`` reference over the batch. Taken with
            ``norm="self"`` only.
        """
        name = type(self).__name__
        stats, self._reference = apply_operator(
            name,
            data,
            self._plan,
            self._filters,
            ref,
            self._reference,
            norm,
            ref_batch_mean,
        )
        return stats

    def __repr__(self) -> str:
        plan = _plan_of(self, STPlanSingleDomain)
        return (
            f"STOperator(J={plan.J}, L={plan.L}, compute_PS={plan.spectrum is not None}, "
            f"standardize={plan.standardize!r}, "
            f"spatial_shape={plan.spatial_shape}, n_channels={plan.n_channels}, "
            f"pbc={plan.pbc}, backend={self._backend!r}, dtype={self._dtype!r})"
        )


_TWO_ORIENTATIONS_1D = (
    "L = 2 on real 1D data gives the statistics of L = 1 (\N{SCRIPT SMALL L} = 1 is the "
    "conjugate filter); use "
    "L = 1. L = 2 is for the 1D blocks of tensor products."
)
"""The warning of an operator built on 1D data with L = 2 (maths.md M-RED-CONJUGATION; LF32,
question 2)."""

_NO_LOWPASS = (
    "STOperatorTensorProd takes no lowpass since 19 December 2026: every block of a tensor "
    "product always has its low-pass filter, as 1D, 2D and HEALPix data with STOperator, and "
    'its statistics are those of the former default, lowpass="ST"; those of lowpass=None are '
    "its wavelet scales, j_a < J_a in every block (maths.md M-LP, M-LOWPASS; "
    "docs/register/decisions.md). Remove the argument lowpass."
)
"""The message of a ``lowpass`` passed to :class:`STOperatorTensorProd`, which names the
decision that removed it."""


class STOperatorTensorProd(STOperator):
    """The scattering operator of a tensor product of Cartesian geometries: the scattering
    statistics mean, var and S1 to S4 with multi-index scales (maths.md §3, M-S-TENSORPROD).

    A subclass of :class:`STOperator`: it redefines its construction (J and L per block),
    ``__repr__`` and the plan that :meth:`from_statistics` takes, and inherits the rest,
    ``apply`` (and with it the normalisation chosen at each call), ``from_statistics``, ``plan``,
    ``filters``, ``J``, ``L`` and ``standardize``. Its plan and filters, subclasses of
    ``STPlan`` and ``STFilters``, carry what its loop needs: the index sets, the levels and the
    two layers. Its statistics are stored in the compact layout of tensor products; their full
    grid is a view built on demand, for small cases only.

    Parameters
    ----------
    data : Data
        An example of the data, an ``estel.DataTensorProd``: its blocks, their sizes and
        ``pbc``, its mask and its number of channels fix the operator; its values are not
        read. A mean with no valid pixel after the mask and the border crops, or with a single
        one, is NaN in the full grid and left out of ``to_vector``, with one warning for each of
        the two kinds, listing such means; so is an S3 or S4 that is 0 whatever the data, with a
        warning of its own; a family where no mean is left raises (M-MEAN, OP-3; M-COV, "The
        window"; M-LOWPASS, "Terms that are 0 whatever the data").
    J : sequence or None
        One number of scales per block, as a list, for example ``[4, 3]``; an entry ``None``,
        or ``J=None``, gives the default of the block, ⌊log₂ min N⁽ᵃ⁾⌋ - 2 (M-DEF-TENSORPROD). The
        sizes of block a must be divisible by 2^(J_a - 1) (OP-8), and, if the block is periodic,
        more than 2^J_a pixels (M-DATA-2D, "Size"). Every block has its low-pass filter Φ⁽ᵃ⁾,
        whatever its sizes, at the level J_a - 1 of its last wavelet scale; its scale J_a, with
        one orientation, enters S1 to S4, so each scale axis of a family has J_a + 1 entries
        (maths.md M-LOWPASS, "Tensor products"; M-LP).
    L : sequence or None
        One number of orientations per block, as a list, an entry ``None`` giving the default
        of the block (M-DATA-TENSORPROD). By default exactly one block carries one sign of
        frequency and every other block both, so that each distinct product filter of a real
        field is computed once (M-ORIENT-TENSORPROD):

        - the first 2D block has L_a orientations over [0, π), 4 by default;
        - every other 2D block has 2 L_a orientations over [0, 2π), L_a being 4 by default: the
          second half are the conjugates of the first, and its orientation axes have 2 L_a
          entries;
        - a 1D block takes 1 or 2, the analytic wavelet and its conjugate, 2 by default; but when
          every block is 1D, the first has 1 by default.

        For example, 2D + 1D has by default 4 and 2 orientations, 2D + 2D 4 and 8, and
        1D + 1D 1 and 2: these are the lengths of the orientation axes of ``full_grid``. A given
        L = 1 in a 1D block beside a 2D block, or in two 1D blocks, leaves product filters out:
        with 1D blocks alone, pass 1 in one block at most (``[2, 1]``, not ``[None, 1]``, whose
        first entry is 1 too).
    standardize, cross_matrix
        As for :class:`STOperator` (M-STD, M-CHAN): ``standardize`` True by default (OP-120).
    compute_PS : bool or None
        Whether the statistics hold the power spectrum, the family ``"PS"`` (maths.md §3.13): True
        by default (``None``), as on 1D and 2D data. Its bins are joint bins, one bin of each
        block, on one axis per block; with two blocks or more, the bin 0 of each block is its
        low-pass bin, which holds the frequencies below its band. It needs J_a ≥ 2 + Jmin in every
        block (OP-93), so blocks of at least 16 pixels along each axis at the default J: pass
        ``compute_PS=False`` with a shorter block or with ``J_a = 1``.
    n_bins, Jmin : int, sequence or None
        As for :class:`STOperator`, one value for every block or a list with one entry per block:
        the number of bins of each block, its low-pass bin not counted, by default
        max(4, round(3 (J_a - 1 - Jmin))), and its J_min, 0 by default.
    spectrum_method : str
        The estimator of the spectrum, one for the product: ``"auto"``, the default, chooses it as
        :class:`STOperator` does, the data periodic when every block is; or one of its four names.
        The borders are cropped along the non-periodic blocks only.
    engine : str
        The engine that runs the computation: ``"python"``, the only engine of 1.0.0; the
        argument is reserved for the engines of later versions.

    Raises
    ------
    TypeError
        Given ``lowpass``, whatever its value: there is no such argument since 19 December
        2026, every block having its low-pass filter (maths.md M-LP); remove it.
    """

    _plan_type = STPlanTensorProd
    _other_statistics = (
        "these are the statistics of single-domain data: use STOperator.from_statistics(stats)."
    )

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        """Refuse ``lowpass`` with a ``TypeError`` that names the decision which removed it
        (:data:`_NO_LOWPASS`), rather than Python's message on an unexpected argument; here, not
        in a wrapper of ``__init__``, so that the warnings of the construction keep pointing at
        the caller's line. The signature of the class stays that of ``__init__``
        (``__signature__``, for ``inspect`` and ``help``), which has no ``lowpass``."""
        if "lowpass" in kwargs:
            raise TypeError(_NO_LOWPASS)
        return super().__new__(cls)

    def __init__(
        self,
        data: Data,
        J: Sequence[int | None] | None = None,  # noqa: N803 (maths.md notation)
        L: Sequence[int | None] | None = None,  # noqa: N803
        *,
        standardize: bool | str = True,
        cross_matrix: Any = None,
        compute_PS: bool | None = None,  # noqa: N803 (STL's name)
        n_bins: int | Sequence[int | None] | None = None,
        Jmin: int | Sequence[int] = 0,  # noqa: N803 (STL's name)
        spectrum_method: str = "auto",
        engine: str = "python",
    ) -> None:
        if not isinstance(data, Data) or data._geometry != "tensor_prod":
            raise TypeError(
                f"STOperatorTensorProd takes an estel.DataTensorProd, got {type(data).__name__}; "
                "for 1D and 2D data, use STOperator."
            )
        plan = build_statistics_plan_tensor_prod(
            data,
            J,
            L,
            cross_matrix=_as_numpy(cross_matrix),
            standardize=standardize,
            compute_PS=compute_PS,  # None: the default of the geometry, resolved by the plan
            n_bins=n_bins,
            Jmin=Jmin,
            spectrum_method=spectrum_method,
            stacklevel=2,  # OP-3 at the line that builds the operator
        )
        for block in plan.wavelets.blocks:
            block.bank()  # validates L for the geometry of the block (M-WAV-1D)
        self._setup(plan, data.backend, default_dtype(), default_device(), engine, None)

    # The signature of ``__init__`` without ``self``, which ``inspect.signature`` would otherwise
    # take from ``__new__``, ``(*args, **kwargs)``.
    __signature__ = inspect.signature(__init__).replace(
        parameters=list(inspect.signature(__init__).parameters.values())[1:]
    )

    def __repr__(self) -> str:
        plan = _plan_of(self, STPlanTensorProd)
        names = ", ".join(g.__name__ for g in plan.block_geometries)
        return (
            f"STOperatorTensorProd(J={list(plan.J)}, L={list(plan.L)}, "
            f"compute_PS={plan.spectrum is not None}, standardize={plan.standardize!r}, "
            f"blocks=[{names}], spatial_shape={plan.spatial_shape}, "
            f"n_channels={plan.n_channels}, pbc={list(plan.pbc)}, backend={self._backend!r}, "
            f"dtype={self._dtype!r})"
        )


_P = TypeVar("_P", STPlanSingleDomain, STPlanTensorProd)


def _plan_of(operator: STOperator, kind: type[_P]) -> _P:
    """The plan of ``operator``, which must be a ``kind``, the plan of its geometry; a check
    that holds under ``python -O`` (rule B4), unlike an ``assert``."""
    plan = operator._plan
    if not isinstance(plan, kind):
        name = type(operator).__name__
        raise TypeError(
            f"{name} holds a {type(plan).__name__}, not the {kind.__name__} of its geometry: "
            f"build it with {name}(data, ...) or {name}.from_statistics(stats), which set its "
            "plan, and do not replace the plan of an operator."
        )
    return plan


# ---------------------------------------------------------------------- validation


def _as_numpy(matrix: Any) -> Any:
    """``cross_matrix`` as NumPy when it is an array of a backend."""
    name = _registry.backend_of(matrix)
    return matrix if name is None else _registry.backend_named(name).to_numpy(matrix)
