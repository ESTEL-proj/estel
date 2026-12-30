"""``STStatistics``: the scattering statistics and their accessors (transfer document, Part II,
§12.7; maths.md §1.8; reference, §10.5; tasks T2.5, T2.15).

An ``STStatistics`` holds the statistics in the compact layout (reference, §10.5.2, §10.5.4;
``_layout.py``): one real buffer ``(Nb, n_floats)``, every coefficient that exists and only
those, real entries as one float and complex entries as (re, im), with its static
:class:`_layout.Layout` (for each family its named axes, its coordinates, and the position of
every entry). The normalisation they were computed with (``norm`` and ``ref_batch_mean``, chosen
at the call of ``apply``; task T2.19), its reference (``_normalization._NormReference``) and,
with ``standardize``, the mean and standard deviation removed from the data are kept with it.
It is immutable: every method returns a new object.

The accessors do not depend on this storage (transfer document, Part II, §12.7;
``docs/agents/storage.md``): ``full_grid`` builds STL's full-grid view on demand, ``select``
restricts the statistics (a static gather on the buffer), ``to_vector`` flattens them for losses,
and ``reduce`` applies the reductions ``iso``, ``angular_fourier`` and ``scale_cosine``, static
linear maps on the buffer (reference, §10.5.6).

It is a pytree on every backend (reference, §3.1, rule 9; T2.9): the buffer is its leaf, with the
arrays of the reference and of the standardisation; the layout, the plan, the normalisation and
the reductions applied are static.
"""

from __future__ import annotations

import functools
import math
import os
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from ..backend import _registry
from ..backend._protocol import Backend
from ..data._base import LEADING_AXES, geometry_class
from ..io import _schema
from ..scattering._plan import (
    STPlan,
    STPlanSingleDomain,
    STPlanTensorProd,
    build_plan_single_domain,
    build_statistics_plan_tensor_prod,
)
from ..spectra._tensor_prod import SpectrumEstimatorPlanTensorProd
from ..wavelets._checks import _is_int
from . import _layout as compact
from ._arrays import constant, device_of, dtype_name
from ._grid import (
    CONJUGATED,
    N_FILTERS,
    NEGATED,
    OTHER_ORDER,
    FamilyGrid,
)
from ._iso_tensor_prod import IsoBlocksTensorProd
from ._layout import Chunked, Copy, FamilyChunks, Layout, Pack, Take, Unpack
from ._normalization import (
    NORMS,
    BlocksTensorProd,
    SpectrumParameters,
    SpectrumReference,
    _NormReference,
    as_constant,
    normalize,
)
from ._reduced_set import Reduction
from ._reductions import ORIENTATION_AXES, SCALE_AXES, SCALES
from ._reductions import angular_fourier as reduce_angular_fourier
from ._reductions import iso as reduce_iso
from ._reductions import iso_tensor_prod as reduce_iso_tensor_prod
from ._reductions import scale_cosine as reduce_scale_cosine
from ._xarray import to_dataset

if TYPE_CHECKING:
    import xarray


class _Reductions(NamedTuple):
    """The reductions applied by ``reduce``, in the order of M-NORM ("Order of operations")."""

    iso: bool | tuple[int, ...] = False
    """Whether ``iso`` was applied; on a tensor product, True or the blocks it was given."""
    angular_fourier: int | None = None
    """The harmonics kept by ``angular_fourier``, or ``None``."""
    scale_cosine: tuple[int, int] | None = None
    """``(harmonics, dj)`` of ``scale_cosine``, or ``None``."""


_NO_REDUCTION = _Reductions()


class STStatistics:
    """Scattering statistics: what ``STOperator.apply`` and ``estel.functional.scattering``
    return.

    The families are ``"mean"``, ``"var"``, ``"S1"``, ``"S2"``, ``"S3"`` and ``"S4"`` (maths.md
    M-MOM, M-S1 to M-S4), and ``"PS"``, the power spectrum, when the operator computes it
    (maths.md §1.9), each with the batch as its first axis. Read them with
    :meth:`full_grid` and :meth:`select`, flatten them with :meth:`to_vector`, reduce them with
    :meth:`reduce`, and store them with :meth:`save` and :meth:`load`. Every method returns a
    new object; nothing is modified.

    The named axes, after the batch axis, are ``(c,)`` for mean and var, ``(c1, c2, j, l)`` for
    S1 and S2, ``(c1, c2, j2, j3, l2, l3)`` for S3, ``(c1, c2, j1, j2, j3, l1, l2, l3)`` for
    S4 and ``(c1, c2, bin)`` for PS. On 1D, 2D and HEALPix data, the last index of a scale axis is
    the scale J of the low-pass filter, whose one orientation is at index 0 (maths.md
    M-LOWPASS); the full grids hold NaN at the others. ``iso`` turns the orientations of S3 into
    ``dl`` and those of S4 into ``dl2, dl3``; ``angular_fourier`` prefixes the orientation axes it
    transforms with ``h``; ``scale_cosine`` turns the scales of S3 into ``(k, a)`` and those of
    S4 into ``(k, a, b)``.
    """

    __slots__ = (
        "_backend",
        "_buffer",
        "_layout",
        "_leading",
        "_norm",
        "_plan",
        "_reductions",
        "_ref_batch_mean",
        "_reference",
        "_standardization",
    )

    _backend: str
    _buffer: Any
    _layout: Layout
    _plan: STPlan
    _norm: str
    """The normalisation the statistics were computed with, one of ``NORMS`` (M-NORM)."""
    _ref_batch_mean: bool
    """Whether their ``norm="self"`` reference was averaged over the batch (M-NORM)."""
    _reductions: _Reductions
    _reference: _NormReference | None
    _standardization: tuple[Any, Any] | None
    _leading: tuple[str, ...]
    """The leading axes the data were given with (``Data._leading``)."""

    def __init__(self) -> None:
        raise TypeError(
            "STStatistics are computed, not built: use STOperator(data, ...).apply(data), "
            "estel.functional.scattering(data, plan, filters), or STStatistics.load(path)."
        )

    @classmethod
    def _create(
        cls,
        buffer: Any,
        layout: Layout,
        plan: STPlan,
        backend: str,
        *,
        norm: str,
        ref_batch_mean: bool,
        reductions: _Reductions = _NO_REDUCTION,
        reference: _NormReference | None = None,
        standardization: tuple[Any, Any] | None = None,
        leading: tuple[str, ...] = LEADING_AXES,
    ) -> STStatistics:
        """A new object from parts already validated: no conversion, so that it works inside
        traced code."""
        new = cls.__new__(cls)
        for name, value in (
            ("_buffer", buffer),
            ("_layout", layout),
            ("_plan", plan),
            ("_backend", backend),
            ("_norm", norm),
            ("_ref_batch_mean", ref_batch_mean),
            ("_reductions", reductions),
            ("_reference", reference),
            ("_standardization", standardization),
            ("_leading", leading),
        ):
            object.__setattr__(new, name, value)
        return new

    def _replace(self, buffer: Any, layout: Layout, **changes: Any) -> STStatistics:
        parts: dict[str, Any] = {
            "norm": self._norm,
            "ref_batch_mean": self._ref_batch_mean,
            "reductions": self._reductions,
            "reference": self._reference,
            "standardization": self._standardization,
            "leading": self._leading,
        }
        return STStatistics._create(
            buffer, layout, self._plan, self._backend, **{**parts, **changes}
        )

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(
            "STStatistics are immutable: every method returns new statistics (select, reduce)."
        )

    def __delattr__(self, name: str) -> None:
        raise AttributeError("STStatistics are immutable: their attributes stay set.")

    @property
    def _grids(self) -> tuple[FamilyGrid, ...]:
        """The full-grid view of each family (named axes, coordinates, where coefficients
        exist), in order: static, from the layout."""
        return self._layout.grids

    # ------------------------------------------------------------------ reading

    def full_grid(self, family: str) -> Any:
        """The tensor of ``family`` in its full grid shape, NaN where no coefficient exists.

        Without reduction or selection the shapes are: ``(Nb, Nc)`` for mean and var,
        ``(Nb, Nc, Nc, J', L)`` for S1 and S2, ``(Nb, Nc, Nc, J', J', L, L)`` for S3,
        ``(Nb, Nc, Nc, J', J', J', L, L, L)`` for S4 and ``(Nb, Nc, Nc, n_bins)`` for PS; mean and
        var are real, S1 to S4 and PS complex, with an imaginary part 0 for the auto S1 and S2
        and the diagonal of S4. J' is J + 1 on 1D, 2D and HEALPix data: the J wavelet scales, then
        the low-pass scale J, whose filter has orientation 0 only, NaN at the others (M-LOWPASS).
        The view is built on demand from the compact storage, which is the canonical set
        (M-CANON): the view rebuilds the coefficients it leaves out, each from the coefficient it
        equals or is the conjugate of, and the terms whose last filter is the low-pass filter have
        an imaginary part 0. So is the view of reduced statistics: after ``iso`` on 2D and
        HEALPix data every imaginary part is 0, and a coefficient that is 0 whatever the data, or
        whose real part is, holds that 0 (M-RED-CONJUGATION).

        On the statistics of a tensor product, each scale and orientation axis is one axis per
        block (maths.md M-S-TENSORPROD), and a view over 2 GiB, batch included, is refused: read the
        statistics with ``to_vector``, or ``select`` a family and channels first.

        Parameters
        ----------
        family : str
            ``"mean"``, ``"var"``, ``"S1"`` … ``"S4"`` or ``"PS"``.
        """
        grid = self._grid(family)
        limit = self._plan._full_grid_limit
        if limit is not None:
            n_batch = int(self._buffer.shape[0])
            itemsize = int(np.dtype(dtype_name(self._buffer)).itemsize)
            size = compact.full_grid_bytes(self._layout, grid.name, n_batch, itemsize)
            if size > limit:
                raise ValueError(
                    f"full_grid({family!r}): the full-grid view of this tensor product would take "
                    f"{size / 1024**3:.2f} GiB ({n_batch} batch element(s), shape "
                    f"{grid.shape}), more than the "
                    f"{limit / 1024**3:.0f} GiB that "
                    "full_grid builds for a tensor product. Use to_vector(), which holds the "
                    "coefficients alone, or select(family=..., channel=(a, b)) to reduce the "
                    "view first (LF65)."
                )
        return compact.full_grid(self._backend_object(), self._buffer, self._layout, grid.name)

    @property
    def bin_centers(self) -> NDArray[np.float64] | tuple[NDArray[np.float64], ...]:
        """The centres of the bins of the power spectrum ``"PS"``, the coordinate of its axis
        ``bin``, in cycles per pixel: c_b (maths.md §1.19, M-PS-FREQ; §2.7, M-PS-1D). At equal J,
        J_min and number of bins they do not depend on the size of the map. A read-only NumPy
        float64 array: one entry per position of the axis ``bin``, those kept by ``select``.
        On a tensor product, a tuple of such arrays, one per block, the coordinates of its axes
        ``bin[0]``, ``bin[1]`` …; with two blocks or more, the first centre of each is 0, that of
        the low-pass bin (maths.md §3.13, M-PS-TENSORPROD).
        Statistics without the spectrum raise, and so do those whose axis ``bin`` an integer
        dropped (``select(bin=b)``): select ``bin=[b]`` to keep the axis."""
        spectrum = self._plan._spectrum_plan
        if spectrum is None or "PS" not in self._layout.names:
            hint = (
                "compute them with compute_PS=True (1D and 2D data and their tensor products)"
                if spectrum is None
                else "select the family PS as well"
            )
            raise ValueError(
                f"bin_centers: these statistics hold no power spectrum (PS); {hint} "
                "(maths.md §1.9)."
            )
        if isinstance(spectrum, SpectrumEstimatorPlanTensorProd):
            # ``select`` takes the channels of a tensor product only, never its bins (LF44).
            return tuple(block.centers for block in spectrum.blocks())
        grid = self._grid("PS")
        if "bin" not in grid.axes:
            raise ValueError(
                "bin_centers: the axis bin was dropped by select(bin=b); select it with a list, "
                "select(bin=[b]), to keep the axis and its centre."
            )
        positions = np.asarray(grid.coords[grid.axis("bin")], dtype=np.int64)
        centers: NDArray[np.float64] = spectrum.bins().centers[positions]
        centers.flags.writeable = False
        return centers

    def select(self, family: str | Sequence[str] | None = None, **index: Any) -> STStatistics:
        """The statistics restricted to ``family`` and along the named axes of ``index``.

        A family that does not have every named axis is left out of the result:
        ``select(j3=2)`` returns S3 and S4 restricted to j3 = 2, without mean, var, S1, S2 or
        PS, and ``select(bin=0)`` the power spectrum alone. An axis that no selected family has
        raises an error listing the valid names.

        The statistics store the canonical set (maths.md M-CANON), and a selection keeps it
        where it can: along the scales, and for one channel pair
        ``channel=(a, b)`` with a ≤ b. A selection along the orientations stores every
        coefficient selected, and one that selects the order c1 > c2 of a cross S4 at j1 = j2
        stores it, at the orientations that the other order stores, each rebuilt from the
        coefficient it equals or is the conjugate of: ``to_vector`` of such a selection then holds
        coefficients that the canonical set leaves out.

        Parameters
        ----------
        family : str, sequence of str or None
            A family name (``"S3"``) or a sequence of names; ``None`` keeps every family.
        **index : int, slice or sequence of int
            Each keyword is an axis name with an integer, which drops the axis, or a slice or a
            sequence of integers, which keeps it; the integers are positions along the axis as
            it is now. ``channel=(a, b)`` is shorthand for ``c1=a, c2=b``: it returns every
            family of that pair, the power spectrum included.
        """
        names = self._family_names(family)
        index = _expand_channel(index)
        selectable = self._plan._select_axes
        if selectable is not None:
            others = sorted(a for a in index if a not in selectable)
            if others:
                raise ValueError(
                    f"select({', '.join(f'{a}=...' for a in others)}): on the statistics of a "
                    "tensor product, select takes family and the channels only (c1, c2, "
                    "channel=(a, b), and c for mean and var); naming the scale and orientation "
                    "axes of the blocks comes later (LF44). Until then, use full_grid on a small "
                    "case: one scale axis and one orientation axis per block, in block order "
                    "(maths.md M-S-TENSORPROD), or to_vector."
                )

        def named(grid: FamilyGrid) -> tuple[str, ...]:
            """The axes of ``grid`` that select names: on a tensor product, its channels only,
            the axes of the blocks having no public name yet (LF44)."""
            if selectable is None:
                return grid.axes
            return tuple(a for a in grid.axes if a in selectable)

        chosen = [g for g in self._grids if g.name in names]
        valid = sorted({a for g in chosen for a in named(g)})
        blocks = (
            "; on a tensor product, the scale and orientation axes of the blocks have no name "
            "yet, LF44"
            if selectable is not None
            else ""
        )
        for axis in index:
            if axis not in valid:
                raise ValueError(
                    f"select({axis}=...): no selected family ({', '.join(names)}) has an axis "
                    f"{axis!r}; valid axis names: {', '.join(valid)} (channel=(a, b) stands for "
                    f"c1, c2{blocks})."
                )
        kept = [g for g in chosen if all(a in g.axes for a in index)]
        if not kept:
            raise ValueError(
                f"select: no selected family has every axis of {sorted(index)}: "
                + "; ".join(f"{g.name} has {', '.join(named(g))}" for g in chosen)
                + "."
            )
        reduced = self._reductions != _NO_REDUCTION
        specs = [_select_family(self._layout, g.name, index, reduced) for g in kept]
        transform = compact.make_map(self._layout, specs)
        return self._replace(*_mapped(self._backend_object(), self._buffer, transform))

    def to_vector(self, mask_st: Any = None) -> Any:
        """The statistics as one flat real vector, for losses (maths.md M-FLAT, M-CANON).

        Families in the order mean, var, S1, S2, S3, S4, then PS when they hold it; within each,
        every batch element in turn, then the coefficients in the order of the full grid,
        without the positions where no coefficient exists.

        The vector holds the canonical set (maths.md M-CANON): the coefficients that are stored,
        without those that equal another one or its conjugate (in S4 at j1 = j2, l1 > l2 of an
        auto term and the order c1 > c2 of a cross pair; on 1D data with L = 2, the orientation 1;
        in a tensor product, one of two conjugate orientations at the scales whose blocks at a
        wavelet scale are all 1D blocks with L = 2 or 2D blocks after the first, whose
        orientations cover [0, 2π)). A coefficient real by construction gives one
        value: mean, var, the auto S1 and S2, PS, the diagonal of S4, and every term whose last
        filter is the low-pass filter (in every block of a tensor product). Any other gives two,
        its real part then its imaginary part, the cross-channel S1 and S2 included. The squared
        norm of the vector is the sum of the squared moduli of these coefficients. After
        ``select``, the vector holds the coefficients that the selection stores: the canonical
        ones, with those it had to rebuild (see ``select``).

        After a reduction, the vector is the canonical set of the reduced statistics (maths.md
        M-RED-CONJUGATION), by the same rule: one coefficient of each group of coefficients that
        equal one another, their conjugates or their opposites, whatever the data; one value for a
        coefficient whose imaginary part is null by construction, or whose real part is, and two for
        any other. After ``iso`` on 2D and HEALPix data every coefficient gives one value.

        Parameters
        ----------
        mask_st : array_like or None
            An optional boolean array of the length of this vector: True keeps a coefficient.
            It drops coefficients found unreliable by a boolean test; in a synthesis it is
            computed once on the target and reused at every iteration.
        """
        backend = self._backend_object()
        xp = backend.xp
        tables = _vector_tables(backend, _vector_specs(self._layout), self._buffer)
        vector = _vector_function(backend.name, self._layout)(self._buffer, tables)
        if mask_st is None:
            return vector
        keep = _mask_positions(mask_st, int(vector.shape[0]))
        return xp.take(vector, constant(backend, keep, vector, "int32"), axis=0)

    def to_xarray(self) -> xarray.Dataset:
        """The statistics as an xarray ``Dataset``, to inspect them with its tools.

        One variable per family, named as it: its :meth:`full_grid` in NumPy, NaN where no
        coefficient exists, complex for S1 to S4 and PS. The first axis is ``batch``; the others
        have the names of :meth:`select`, those of the reduced statistics after :meth:`reduce`.
        On a tensor product each scale and orientation axis is one axis per block, ``j[0]``,
        ``j[1]``, … (their names are not final: LF44).

        Each named axis has its original positions as coordinate, so that a selection keeps its
        indices: the last scale is the low-pass scale J, and c1 = 1, c2 = 0 is a channel pair. The
        power spectrum has a second coordinate along ``bin``, :attr:`bin_centers` (on a tensor
        product one per block, ``bin_centers[0]`` along ``bin[0]``, …), in cycles per
        pixel. The attributes give the geometry, the operator's J, L and ``standardize`` (as a
        string, ``"True"``, ``"False"`` or ``"batch"``), ``norm``, the reductions (on a tensor
        product with the blocks averaged) and the ``STATISTICS_REFERENCE`` of the ESTEL that
        exports, not that of a file the statistics were loaded from. L is over [0, π) for a 2D
        block, whose axis is twice as long after the first one. The normalisation reference and
        the moments removed by ``standardize`` are not exported: :meth:`save` keeps them.

        The values are copied to the memory of the host, without gradient. The full grids are
        dense: on a tensor product, families that would take together over 2 GiB are refused;
        :meth:`select` some of them, or a channel pair, first. NetCDF 3 files take no complex
        variable: write the real and the imaginary parts, or use :meth:`save`.

        It needs xarray, an optional dependency: ``pip install 'estel[xarray]'``.
        """
        return to_dataset(self, _applied(self._reductions, self._plan))

    def _to_loss_vector(
        self,
        *,
        keep_batch_dim: bool = False,
        mean_along_batch: bool = False,
        weights: dict[str, float] | None = None,
    ) -> Any:
        """The vector of the synthesis loss (M-SYN-LOSS; M-CANON, "The vector"; transfer document,
        Part IV, §22, "The vector of the synthesis loss").

        Internal. It is the real vector of :meth:`to_vector`, with options, so that the loss, the
        squared distance of two such vectors, is the sum of the squared moduli of the differences
        of the canonical coefficients (OP-39); the syntheses take no reduced statistics.
        ``mean_along_batch`` first averages every family over the
        batch (one row); ``keep_batch_dim`` returns ``(Nb, n)`` (``(1, n)`` with
        ``mean_along_batch``) instead of one flat vector, in which each family holds every batch
        element in turn. ``weights`` multiplies the families it names (STL's ``reweight``:
        ``{"S3": 3.5, "S4": 12.25}``) before the flattening.
        """
        backend = self._backend_object()
        xp = backend.xp
        weights = {} if weights is None else weights
        unknown = sorted(set(weights) - {g.name for g in self._grids})
        if unknown:
            raise ValueError(
                f"weights names {unknown}, which these statistics do not hold; name families "
                f"among {[g.name for g in self._grids]}."
            )
        n_batch = int(self._buffer.shape[0])
        parts: list[Any] = []
        specs = _vector_specs(self._layout)
        tables = _vector_tables(backend, specs, self._buffer)
        for grid, spec, found in zip(self._grids, specs, tables, strict=True):
            floats = _family_floats(backend, self._buffer, spec, found)
            x = xp.reshape(floats, (n_batch, -1))
            if grid.name in weights:
                x = x * weights[grid.name]
            if mean_along_batch:
                x = xp.mean(x, axis=0, keepdims=True)
            parts.append(x if keep_batch_dim else xp.reshape(x, (-1,)))
        return xp.concat(parts, axis=1 if keep_batch_dim else 0)

    # ------------------------------------------------------------------ reductions

    def reduce(
        self,
        *,
        iso: bool | Sequence[int] = False,
        angular_fourier: bool = False,
        angular_harmonics: int | None = None,
        scale_cosine: bool = False,
        scale_harmonics: int | None = None,
        dj: int | None = None,
    ) -> STStatistics:
        """The statistics reduced by the selected reductions, applied in the order of maths.md
        M-NORM: ``iso``, then ``angular_fourier``, then ``scale_cosine``. Returns new statistics.

        The power spectrum passes through every reduction unchanged (maths.md §1.9,
        "Reductions"): statistics that hold it alone come back as they are. Reduce once, with
        every reduction wanted: reduced statistics are not reduced again.
        On the statistics of a tensor product, ``iso`` alone is defined (M-RED-CONJUGATION,
        "Tensor products"); ``angular_fourier`` and ``scale_cosine`` raise (OP-44).

        The orientations of 2D data and the gauges of HEALPix data cover [0, π), and a filter
        turned by π gives the conjugate coefficient; ``iso`` and ``angular_fourier`` count it
        (M-RED-CONJUGATION). On 1D data the orientations are no rotations: with L = 2 the second
        filter is the conjugate of the first, and both reductions give the statistics of L = 1;
        with L = 1 they change no value.

        Parameters
        ----------
        iso : bool or sequence of int
            M-RED-ISO: S1 and S2 averaged over the orientations, S3 and S4 averaged over the
            first orientation at fixed orientation differences modulo L, and the real part taken:
            the average over the 2 L orientations of the last filter over [0, 2π), unchanged
            when every orientation turns by π / L. A filter at the low-pass
            scale J has one orientation: a term is averaged over those of its
            wavelets only, its difference along the axis of that filter being 0 (M-LOWPASS).
            On a tensor product, ``True`` averages over the rotations of every 2D block, over
            [0, 2π), each block turned independently of the others, and over nothing in the 1D
            blocks: space-time statistics keep the direction of propagation, in their imaginary
            parts. A sequence of block positions, for example ``(0, 1)``, averages over exactly
            those blocks: a 2D block over its rotations, a 1D block over time reversal, with a
            ``UserWarning``. The first filter loses the orientation axes of the averaged blocks, and
            the others hold there their difference with it. An empty sequence averages over no
            block. An average that needs filters which the
            operator does not compute raises.
        angular_fourier : bool
            M-RED-ANG: an orthonormal DFT over the orientation axes of S3 and S4, keeping the
            first ``angular_harmonics`` harmonics. After ``iso`` it is over the L orientation
            differences. Without it, it is over the L orientations of each first filter and the
            2 L orientations of the last one over [0, 2π), whose even harmonics carry the real
            parts of the coefficients and whose odd harmonics their imaginary parts: turning every
            orientation by π / L multiplies each harmonic by a phase. Along the axis of a filter
            at J, only the harmonic 0 exists, equal to the term.
        angular_harmonics : int or None
            The harmonics ``angular_fourier`` keeps along each axis, those of an axis that has
            fewer being all kept: between 1 and L, or 2 L without ``iso`` on 2D and HEALPix data;
            by default all of them (OP-17).
        scale_cosine : bool
            M-RED-SCALE, which needs ``iso``: the scales of S3 and S4 reparametrised as
            ``(j1, a, b)`` with ``j2 = j1 + a``, ``j3 = j1 + b`` and ``0 ≤ a ≤ b < dj``, an
            orthonormal DCT-II along j1, the first ``scale_harmonics`` harmonics kept. It runs
            over the wavelet scales. On 1D, 2D and HEALPix data, the terms whose last filter is at
            the low-pass scale J are kept as they are at one more entry of the axis ``k``, the last,
            for 0 ≤ a ≤ b ≤ dj: the axes ``a`` and ``b`` have dj + 1 entries (M-LOWPASS).
        scale_harmonics, dj : int or None
            Between 1 and J, and J by default.
        """
        product = isinstance(self._plan, STPlanTensorProd)
        if product and (angular_fourier or scale_cosine):
            raise ValueError(
                "reduce(): angular_fourier and scale_cosine are written for one scale and one "
                "orientation axis per layer, and are not defined on the statistics of a tensor "
                "product (maths.md M-NORM-TENSORPROD, OP-44); their definition on products is "
                "LF68. Use reduce(iso=True), or the statistics as they are, with to_vector or "
                "select."
            )
        state = self._reductions
        if state != _NO_REDUCTION:
            raise ValueError(
                f"reduce(): these statistics were already reduced ({_applied(state, self._plan)}); "
                "call reduce once, on statistics that were not reduced, "
                + (
                    "with every block to average, for example reduce(iso=True)."
                    if product
                    else "with every reduction wanted, for example reduce(iso=True, "
                    "angular_fourier=True, scale_cosine=True)."
                )
            )
        if product and not isinstance(iso, bool | np.bool_):
            n_blocks = len(cast(STPlanTensorProd, self._plan).block_geometries)
            iso = _block_positions_tensor_prod(iso, n_blocks)
        for name, flag in (
            ("iso", iso if not product else bool(iso)),
            ("angular_fourier", angular_fourier),
            ("scale_cosine", scale_cosine),
        ):
            if not isinstance(flag, bool | np.bool_):
                blocks = (
                    "; a sequence names blocks of a tensor product, which these data are not"
                    if name == "iso"
                    else ""
                )
                raise TypeError(f"reduce({name}={flag!r}): pass True or False{blocks}.")
        for name, value, reduction, selected in (
            ("angular_harmonics", angular_harmonics, "angular_fourier", angular_fourier),
            ("scale_harmonics", scale_harmonics, "scale_cosine", scale_cosine),
            ("dj", dj, "scale_cosine", scale_cosine),
        ):
            if value is not None and not selected:
                raise ValueError(
                    f"reduce({name}={value!r}) without {reduction}=True: pass {reduction}=True "
                    f"as well, or leave {name} out."
                )
        if isinstance(iso, tuple) and not iso:  # over no block of a tensor product
            return self
        if not (iso or angular_fourier or scale_cosine):
            raise ValueError(
                "reduce(): no reduction selected; pass iso=True, angular_fourier=True or "
                "scale_cosine=True (with iso=True), or use the statistics as they are."
            )
        if scale_cosine and not iso:
            raise ValueError(
                "reduce(scale_cosine=True) without iso=True: the scale cosine transform is "
                "defined on isotropic statistics (maths.md M-RED-SCALE); pass iso=True as well."
            )
        if self._layout.names == ("PS",):
            # The power spectrum alone (select("PS")): every reduction
            # leaves it unchanged (maths.md §1.9, "Reductions").
            return self
        if product:
            return self._iso_tensor_prod(iso if isinstance(iso, tuple) else True)
        plan = cast(STPlanSingleDomain, self._plan)
        L, J = plan.L, plan.J  # noqa: N806
        n_scales = len(plan.scales)  # the wavelet scales, and the low-pass scale (M-LOWPASS)
        rotating = plan.rotating
        # Without iso, the last filter has 2 L harmonics (M-RED-CONJUGATION).
        full_turn = rotating and not iso
        n_angular = _check_count(
            "angular_harmonics",
            angular_harmonics,
            2 * L if full_turn else L,
            "2 L" if full_turn else "L",
        )
        n_scale = _check_count("scale_harmonics", scale_harmonics, J, "J")
        width = _check_count("dj", dj, J, "J")
        if iso:
            self._check_complete(ORIENTATION_AXES, L, "iso", "orientation")
        elif angular_fourier:
            # On 1D data with L = 2, S1 and S2 keep one orientation too.
            transformed = tuple(ORIENTATION_AXES) if plan.paired else ("S3", "S4")
            self._check_complete(
                {k: v for k, v in ORIENTATION_AXES.items() if k in transformed},
                L,
                "angular_fourier",
                "orientation",
            )
        if scale_cosine:
            scales = {k: v[0] for k, v in SCALE_AXES.items()}
            self._check_complete(scales, n_scales, "scale_cosine", "scale")

        backend = self._backend_object()
        buffer, layout = self._buffer, self._layout
        if iso:
            buffer, layout = _reduced(backend, buffer, reduce_iso(layout, L, J, rotating))
        if angular_fourier:
            transform = reduce_angular_fourier(layout, n_angular, iso, L, J, rotating)
            buffer, layout = _reduced(backend, buffer, transform)
        if scale_cosine:
            how = Reduction(bool(iso), n_angular if angular_fourier else None, L, rotating)
            transform = reduce_scale_cosine(layout, J, n_scale, width, how, plan.has_lowpass)
            buffer, layout = _reduced(backend, buffer, transform)
        reductions = _Reductions(
            iso=bool(iso),
            angular_fourier=n_angular if angular_fourier else None,
            scale_cosine=(n_scale, width) if scale_cosine else None,
        )
        return self._replace(buffer, layout, reductions=reductions)

    def _iso_tensor_prod(self, iso: bool | tuple[int, ...]) -> STStatistics:
        """:meth:`reduce` with ``iso`` alone, True or the positions of the blocks averaged, on the
        statistics of a tensor product (maths.md M-RED-CONJUGATION, "Tensor products"; LF26)."""
        plan = cast(STPlanTensorProd, self._plan)
        flat = tuple(g._geometry == "2d" for g in plan.block_geometries)
        averaged = _averaged_blocks_tensor_prod(iso, plan)
        lengths = tuple(int(n) for n in plan.orientations)
        periods = tuple(2 * n if two else 2 for n, two in zip(plan.L, flat, strict=True))
        one_sign = [a for a, (n, N) in enumerate(zip(lengths, periods, strict=True)) if n < N]
        if len(flat) > 1 and len(one_sign) > 1 and set(one_sign) & set(averaged):
            raise ValueError(
                f"reduce(iso={iso!r}): the average over the blocks {list(averaged)} needs filters "
                f"that are not computed, since the blocks {one_sign} each carry one sign of "
                "frequency only (maths.md M-RED-CONJUGATION, M-ORIENT-TENSORPROD). Build the "
                "operator with L = 2 in every 1D block"
                + (", its default" if any(flat) else " but one")
                + ", or average over other blocks."
            )
        for a in averaged:
            if not flat[a]:
                warnings.warn(
                    f"averaging block {a} over time reversal drops the direction of propagation; "
                    "its imaginary parts are lost.",
                    UserWarning,
                    stacklevel=3,
                )
        reductions = _Reductions(iso=iso)
        if len(flat) == 1 and (flat[0] or iso is True):
            # One block has the iso of its geometry; the time reversal of a 1D block is not it.
            transform = reduce_iso(self._layout, plan.L[0], plan.J[0], flat[0], "[0]")
        elif averaged:
            blocks = IsoBlocksTensorProd(averaged, lengths, periods)
            transform = reduce_iso_tensor_prod(self._layout, blocks, tuple(plan.J))
        else:  # 1D blocks alone, with iso=True: nothing to average over
            return self._replace(self._buffer, self._layout, reductions=reductions)
        buffer, layout = _reduced(self._backend_object(), self._buffer, transform)
        return self._replace(buffer, layout, reductions=reductions)

    # ------------------------------------------------------------------ storage

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the statistics to ``path``, an ``.npz`` archive in the versioned format of
        ``estel.io``: the arrays, and a JSON document with the schema version, the reference
        counters, the plan's parameters, the layout and the reductions applied. Read it back
        with :meth:`STStatistics.load`.

        Parameters
        ----------
        path : str or os.PathLike
            The file to write.
        """
        arrays, content = self._payload()
        _schema.write(path, _schema.STATISTICS_FORMAT, arrays, content)

    @staticmethod
    def load(path: str | os.PathLike[str]) -> STStatistics:
        """Read statistics written by :meth:`save`, on the current backend, in the dtype they
        were saved in. The plan is rebuilt from the saved parameters.

        On PyTorch, the arrays go on the default device (``estel.set_default_device``), where
        operators and data go, whatever device the statistics were computed on: an operator
        built with :meth:`STOperator.from_statistics` then finds its reference there. On the
        experimental JAX backend, they go on JAX's own default device.

        Parameters
        ----------
        path : str or os.PathLike
            The file to read.
        """
        arrays, content = _schema.read(path, _schema.STATISTICS_FORMAT)
        _check_lowpass_scale(path, content.get("plan"))
        on_backend = _arrays_on_backend(arrays)
        try:
            plan = _plan_from_payload(arrays, content["plan"])
            if "elements" in content:
                # Imported here: it subclasses STStatistics (one mask per batch element, LF54).
                from ._batch_statistics import batch_from_payload

                statistics: STStatistics = batch_from_payload(arrays, on_backend, content, plan)
            else:
                statistics = _from_payload(arrays, on_backend, content, plan)
        except (
            AttributeError,
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            NotImplementedError,
        ) as error:
            raise ValueError(
                f"the file {path} is damaged or was not written by ESTEL: compute the statistics "
                "again and save them with STStatistics.save."
            ) from error
        _check_plan_unchanged(statistics, content["plan"])
        return statistics

    # ------------------------------------------------------------------ internals

    def _backend_object(self) -> Backend:
        return _registry.backend_named(self._backend)

    def _family_names(self, family: str | Sequence[str] | None) -> tuple[str, ...]:
        present = tuple(g.name for g in self._grids)
        if family is None:
            return present
        wanted = (family,) if isinstance(family, str) else tuple(family)
        for name in wanted:
            if name not in present:
                raise ValueError(
                    f"family {name!r}: these statistics hold {', '.join(present)}; pass one of "
                    "those, or a sequence of them."
                )
        return wanted

    def _grid(self, family: str) -> FamilyGrid:
        for grid in self._grids:
            if grid.name == family:
                return grid
        present = ", ".join(g.name for g in self._grids)
        raise ValueError(f"family {family!r}: these statistics hold {present}; pass one of those.")

    def _check_complete(
        self, axes: dict[str, tuple[str, ...]], size: int, method: str, kind: str
    ) -> None:
        for grid in self._grids:
            if grid.name in axes and not grid.is_complete(axes[grid.name], size):
                raise ValueError(
                    f"reduce({method}=True): {grid.name} lacks some of its {kind} axes "
                    f"{', '.join(axes[grid.name])} after select; apply the reductions before "
                    "selecting along those axes."
                )

    def _payload(self) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
        backend = self._backend_object()
        plan = self._plan
        layout_arrays, layout_content = compact.payload(self._layout)
        plan_content, plan_arrays = plan._content()
        arrays: dict[str, NDArray[Any]] = {
            "buffer": np.asarray(backend.to_numpy(self._buffer)),
            **{f"layout__{k}": v for k, v in layout_arrays.items()},
            "plan__cross_matrix": np.asarray(plan.cross_matrix),
            **{f"plan__{k}": v for k, v in plan_arrays.items()},
        }
        if self._reference is not None:
            ref = self._reference
            arrays = {
                **arrays,
                "reference__var": np.asarray(backend.to_numpy(ref.var)),
                "reference__sigma": np.asarray(backend.to_numpy(ref.sigma)),
                "reference__present": np.asarray(ref.present),
            }
            if ref.spectrum is not None:
                arrays = {
                    **arrays,
                    "reference__sigma_ps": np.asarray(backend.to_numpy(ref.sigma_ps)),
                    "reference__sigma_ps_present": np.asarray(ref.spectrum.present),
                }
        if self._standardization is not None:
            mean, std = self._standardization
            arrays = {
                **arrays,
                "standardization__mean": np.asarray(backend.to_numpy(mean)),
                "standardization__std": np.asarray(backend.to_numpy(std)),
            }
        state = self._reductions
        content = {
            "plan": plan_content,
            "normalization": {"norm": self._norm, "ref_batch_mean": self._ref_batch_mean},
            "leading_axes": list(self._leading),
            "layout": layout_content,
            "reductions": {
                "iso": list(state.iso) if isinstance(state.iso, tuple) else state.iso,
                "angular_fourier": state.angular_fourier,
                "scale_cosine": None if state.scale_cosine is None else list(state.scale_cosine),
            },
            "reference": None
            if self._reference is None
            else {
                "ref_batch_mean": self._reference.ref_batch_mean,
                "n_orientations": self._reference.n_orientations,
                "lowpass": self._reference.lowpass,
                **(
                    {}
                    if self._reference.blocks is None
                    else {"blocks": _blocks_content_tensor_prod(self._reference.blocks)}
                ),
                **(
                    {}
                    if self._reference.spectrum is None
                    else {"spectrum": {"parameters": self._reference.spectrum.parameters._asdict()}}
                ),
            },
        }
        return arrays, content

    def _tree_flatten(self) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        reference = self._reference
        children = (
            self._buffer,
            None
            if reference is None
            # σᴾˢ only with the power spectrum: without it the leaves are those of before T4.4.
            else (reference.var, reference.sigma)
            + (() if reference.sigma_ps is None else (reference.sigma_ps,)),
            self._standardization,
        )
        aux = (
            self._layout,
            self._plan,
            self._backend,
            self._norm,
            self._ref_batch_mean,
            self._reductions,
            None if reference is None else reference.static(),
            self._leading,
        )
        return children, aux

    @classmethod
    def _tree_unflatten(cls, aux: tuple[Any, ...], children: tuple[Any, ...]) -> STStatistics:
        layout, plan, backend, norm, ref_batch_mean, reductions, reference_static, leading = aux
        buffer, reference_arrays, standardization = children
        reference = (
            None
            if reference_static is None
            else _NormReference.from_static(reference_static, *reference_arrays)
        )
        return cls._create(
            buffer,
            layout,
            plan,
            backend,
            norm=norm,
            ref_batch_mean=ref_batch_mean,
            reductions=reductions,
            reference=reference,
            standardization=None if standardization is None else tuple(standardization),
            leading=leading,
        )

    def __repr__(self) -> str:
        n_batch = int(self._buffer.shape[0])
        shapes = ", ".join(f"{g.name}{(n_batch, *g.shape)}" for g in self._grids)
        state = self._reductions
        return (
            f"STStatistics({shapes}; norm={self._norm!r}"
            + (f", reductions={_applied(state, self._plan)}" if state != _NO_REDUCTION else "")
            + f", backend={self._backend!r})"
        )


_registry.register_pytree(STStatistics, STStatistics._tree_flatten, STStatistics._tree_unflatten)


# ---------------------------------------------------------------------- static tables


def _mapped(backend: Backend, buffer: Any, transform: compact.FloatMap) -> tuple[Any, Layout]:
    """The buffer mapped by ``transform``, and its new layout."""
    return compact.apply(backend, buffer, transform), transform.layout


def _reduced(backend: Backend, buffer: Any, transform: compact.FloatMap) -> tuple[Any, Layout]:
    """:func:`_mapped` for a map of the reductions, which are cached: compiled once per map
    where the backend compiles (``Backend.jit``; the identity on PyTorch), so that its many
    small operations on the chunks are not compiled one by one, as JAX does outside a
    compiled function. The tables of its chunks are arguments, not constants: the index the
    size of the coefficients is built inside the computation."""
    tables = compact.map_tables(backend, transform, buffer)
    return _compiled_map(backend.name, transform)(buffer, tables), transform.layout


@functools.lru_cache(maxsize=64)
def _compiled_map(backend_name: str, transform: compact.FloatMap) -> Any:
    backend = _registry.backend_named(backend_name)

    def mapped(buffer: Any, tables: compact.MapTables) -> Any:
        return compact.apply(backend, buffer, transform, tables=tables)

    return backend.jit(mapped)


VectorSpec = Unpack | tuple[tuple[Unpack, Pack], ...]
"""How :meth:`STStatistics.to_vector` reads one family: its chunks in the order of its full
grid, read as one dense array (:class:`_layout.Unpack`), or, for a family whose chunks have
several orientation shapes (tensor products), one group of chunks of one shape at a time,
each written at its place in the vector of the family (a :class:`_layout.Pack` whose floats
are the vector's)."""


def _canonical_spec(layout: Layout, grid: FamilyGrid) -> VectorSpec:
    """The :data:`VectorSpec` of the complex family ``grid`` on the canonical set (maths.md
    M-CANON, "The vector"; M-RED-CONJUGATION for a reduced family): the entries that its chunks
    store, in the order of its full grid, one float for an entry real by construction, or whose
    real part is null, two for any other: the floats of the chunks, moved
    from the order of the buffer to that of the grid, one orientation shape at a time."""
    order = compact.grid_order(grid)
    sizes = grid.floats_per_kind[grid.kinds[order]]
    order, sizes = order[sizes > 0], sizes[sizes > 0]
    starts = (np.cumsum(sizes) - sizes).astype(np.int64)
    n_floats = int(sizes.sum())
    groups = []
    for shape, rows in grid.shape_groups(order):
        used, kinds = compact._own_kinds(grid, order[rows])
        write = Pack(
            kinds=kinds,
            within=compact._within_kinds(grid, shape, used),
            starts=starts[rows],
            n_floats=n_floats,
            whole=False,
        )
        groups.append((compact.unpack_spec(layout, grid.name, order[rows], 2), write))
    return tuple(groups)


@functools.lru_cache(maxsize=64)
def _vector_specs(layout: Layout) -> tuple[VectorSpec, ...]:
    """For each family, how :meth:`STStatistics.to_vector` reads it: the canonical set (M-CANON,
    "The vector"; :func:`_canonical_spec`), in the order of its full grid; mean and var, whose
    chunks are of one kind and hold real entries alone, are one gather. Tables of one row per
    chunk."""
    return tuple(
        _canonical_spec(layout, grid)
        if grid.is_complex
        else compact.unpack_spec(layout, grid.name, compact.grid_order(grid), 1)
        for grid in layout.grids
    )


def _vector_tables(backend: Backend, specs: Sequence[VectorSpec], like: Any) -> tuple[Any, ...]:
    """The tables of the chunks of ``specs`` (``_layout.ChunkTables``), arguments of the
    compiled flattening."""

    def tables(spec: Unpack | Pack) -> compact.ChunkTables:
        return compact.chunk_tables(backend, spec.within, spec.kinds, spec.starts, like)

    return tuple(
        tables(spec)
        if isinstance(spec, Unpack)
        else tuple((tables(read), tables(write)) for read, write in spec)
        for spec in specs
    )


def _family_floats(backend: Backend, buffer: Any, spec: VectorSpec, tables: Any) -> Any:
    """The floats ``(Nb, m)`` of one family in the order of its vector (:data:`VectorSpec`):
    one gather, or, one orientation shape at a time, a gather written at its places in the
    vector, the groups summed (each float receives one value)."""
    xp = backend.xp
    if isinstance(spec, Unpack):
        dense = compact.unpack(backend, buffer, spec, tables)
        return xp.reshape(dense, (int(buffer.shape[0]), -1))
    total = None
    for (read, write), (read_tables, write_tables) in zip(spec, tables, strict=True):
        dense = compact.unpack(backend, buffer, read, read_tables)
        found = compact.pack(backend, dense, write, write_tables)
        total = found if total is None else total + found
    if total is None:
        return xp.zeros((int(buffer.shape[0]), 0), dtype=buffer.dtype, device=device_of(buffer))
    return total


@functools.lru_cache(maxsize=64)
def _vector_function(backend_name: str, layout: Layout) -> Any:
    """The flattening of :meth:`STStatistics.to_vector` for ``layout``, a function of the
    buffer and of the tables of the chunks (``_layout.ChunkTables``, one per family), compiled
    once per layout where the backend compiles (``Backend.jit``; the identity on PyTorch)."""
    backend = _registry.backend_named(backend_name)
    specs = _vector_specs(layout)

    def vector(buffer: Any, tables: tuple[Any, ...]) -> Any:
        xp = backend.xp
        return xp.concat(
            [
                xp.reshape(_family_floats(backend, buffer, spec, found), (-1,))
                for spec, found in zip(specs, tables, strict=True)
            ],
            axis=0,
        )

    return backend.jit(vector)


# ---------------------------------------------------------------------- helpers


def _averaged_blocks_tensor_prod(
    iso: bool | tuple[int, ...], plan: STPlanTensorProd
) -> tuple[int, ...]:
    """The positions of the blocks that ``iso`` averages over on a tensor product: those it was
    given, or with ``True`` every 2D block (M-RED-CONJUGATION, "Tensor products")."""
    if isinstance(iso, tuple):
        return iso
    return tuple(a for a, g in enumerate(plan.block_geometries) if g._geometry == "2d")


def _iso_name(iso: bool | tuple[int, ...], plan: STPlan) -> str:
    """The name of ``iso`` as it was applied: on a tensor product, with the blocks averaged, but
    for ``iso=True`` on a product of one block, which is the ``iso`` of its geometry."""
    if not isinstance(plan, STPlanTensorProd):
        return "iso"
    if len(plan.block_geometries) == 1 and not isinstance(iso, tuple):
        return "iso"
    averaged = _averaged_blocks_tensor_prod(iso, plan)
    if not averaged:
        return "iso over no block"
    return f"iso over block{'s' if len(averaged) > 1 else ''} {', '.join(map(str, averaged))}"


def _applied(state: _Reductions, plan: STPlan) -> str:
    """The reductions of ``state``, applied to statistics of ``plan``, joined by ``+``, for
    messages, ``repr`` and the attributes of the export."""
    applied = (
        (_iso_name(state.iso, plan), state.iso),
        ("angular_fourier", state.angular_fourier is not None),
        ("scale_cosine", state.scale_cosine is not None),
    )
    return "+".join(name for name, on in applied if on)


def _block_positions_tensor_prod(iso: Any, n_blocks: int) -> tuple[int, ...]:
    """The positions of the blocks of a sequence given as ``iso``, in increasing order."""
    if isinstance(iso, str) or not isinstance(iso, Sequence | np.ndarray):
        raise TypeError(f"reduce(iso={iso!r}): pass True, False or a sequence of block positions.")
    positions = list(iso)
    if not all(_is_int(a) for a in positions):
        raise TypeError(
            f"reduce(iso={iso!r}): a sequence names the positions of the blocks to average, for "
            "example (0, 1), not one flag per block."
        )
    found = sorted(int(a) for a in positions)
    if len(set(found)) != len(found) or not all(0 <= a < n_blocks for a in found):
        raise ValueError(
            f"reduce(iso={iso!r}): pass the positions of the blocks to average, each once and "
            f"between 0 and {n_blocks - 1}."
        )
    return tuple(found)


def _check_count(name: str, value: object, largest: int, symbol: str) -> int:
    if value is None:
        return largest
    if not _is_int(value) or not 1 <= int(cast(int, value)) <= largest:
        raise ValueError(
            f"reduce({name}={value!r}): pass an integer between 1 and {symbol} = {largest}, or "
            f"None for {symbol}."
        )
    return int(cast(int, value))


def _expand_channel(index: dict[str, Any]) -> dict[str, Any]:
    if "channel" not in index:
        return index
    pair = index["channel"]
    if "c1" in index or "c2" in index:
        raise ValueError("select: pass either channel=(a, b) or c1 and c2, not both.")
    if isinstance(pair, str) or not isinstance(pair, Sequence) or len(pair) != 2:
        raise ValueError(f"select(channel={pair!r}): pass a pair of channels, channel=(a, b).")
    rest = {k: v for k, v in index.items() if k != "channel"}
    return {**rest, "c1": pair[0], "c2": pair[1]}


def _positions(axis: str, value: Any, size: int) -> int | NDArray[np.int64]:
    """An integer position, or the positions of a slice or a sequence, along an axis of
    ``size``."""
    if _is_int(value):
        position = int(value)
        if not 0 <= position < size:
            raise IndexError(f"select({axis}={position}): the axis has {size} position(s).")
        return position
    if isinstance(value, slice):
        return np.arange(size)[value]
    found = np.asarray(value)
    if found.ndim != 1 or not (found.size == 0 or np.issubdtype(found.dtype, np.integer)):
        raise TypeError(
            f"select({axis}={value!r}): pass an integer, a slice or a sequence of integers."
        )
    if found.size and (found.min() < 0 or found.max() >= size):
        raise IndexError(f"select({axis}={value!r}): the axis has {size} position(s).")
    return found.astype(np.int64)


def _fixed(
    grid: FamilyGrid, chosen: dict[str, int | NDArray[np.int64]]
) -> tuple[tuple[str, int], ...]:
    """``FamilyGrid.fixed`` of a selection of ``grid``: the channels and the scales that it, or an
    earlier one, dropped with an integer. Once both channels are dropped, a reduction reads
    whether they are equal, nothing more: they are written (0, 0) or (0, 1), so that the
    selections of two auto pairs keep equal layouts, and trees that ``tree_map`` takes together."""
    dropped = {
        axis: grid.coords[grid.axis(axis)][where]
        for axis, where in chosen.items()
        if isinstance(where, int) and axis in ("c1", "c2", *SCALES)
    }
    found = {**dict(grid.fixed), **dropped}
    if "c1" in found and "c2" in found:
        found = {**found, "c1": 0, "c2": int(found["c1"] != found["c2"])}
    return tuple(sorted(found.items()))


def _select_family(
    layout: Layout, name: str, index: dict[str, Any], reduced: bool
) -> Copy | Chunked:
    """The selection of one family as a static map (reference, §10.5.6): which chunk of the family
    each chunk of the result is, then the positions kept along its orientation axes, with the
    new axes and coordinates. ``reduced`` says statistics already reduced, which no reduction
    reads again: their selection does not record what it dropped (:func:`_fixed`). Computed on the
    chunks, with tables their size, never the size of the coefficients or of the full grid."""
    if not index:
        return Copy(name)
    grid = layout.grid(name)
    k = grid.n_chunk_axes
    chosen = {axis: _positions(axis, index[axis], grid.shape[grid.axis(axis)]) for axis in index}
    positions = grid.chunks.astype(np.int64)
    sources = np.arange(grid.n_chunks, dtype=np.int64)
    coords = list(grid.coords)
    turned: dict[int, int | NDArray[np.int64]] = {}  # the orientation axes selected, from 0
    for axis, where in chosen.items():
        column = grid.axis(axis)
        if column >= k:
            turned = {**turned, column - k: where}
            if not isinstance(where, int):
                coords = [
                    *coords[:column],
                    tuple(grid.coords[column][int(i)] for i in where),
                    *coords[column + 1 :],
                ]
            continue
        if isinstance(where, int):
            kept = positions[:, column] == where
            positions, sources = positions[kept], sources[kept]
            continue
        # Each chunk at position p along the axis goes to every k with where[k] == p.
        order = np.argsort(where, kind="stable")
        ordered = where[order]
        low = np.searchsorted(ordered, positions[:, column], side="left")
        counts = np.searchsorted(ordered, positions[:, column], side="right") - low
        taken = np.repeat(np.arange(positions.shape[0]), counts)
        within = np.arange(taken.shape[0]) - np.repeat(np.cumsum(counts) - counts, counts)
        new_column = order[np.repeat(low, counts) + within].astype(np.int64)
        positions = np.concatenate(
            [positions[taken, :column], new_column[:, None], positions[taken, column + 1 :]],
            axis=1,
        )
        sources = sources[taken]
        coords = [
            *coords[:column],
            tuple(grid.coords[column][int(i)] for i in where),
            *coords[column + 1 :],
        ]
    dropped = {grid.axis(a) for a, w in chosen.items() if isinstance(w, int)}
    keep = [i for i in range(len(grid.axes)) if i not in dropped]
    chunk_axes = [i for i in range(k) if i not in dropped]
    found = [_select_orientations(grid, kind, turned) for kind in range(grid.real.shape[0])]
    # A chunk of the low-pass scale has no coefficient at the orientations it does not hold.
    inside = np.array([f is not None for f in found], dtype=bool)[grid.kinds[sources]]
    positions, sources = positions[inside], sources[inside]

    def selected(table: NDArray[np.bool_]) -> NDArray[np.bool_]:
        """A table of one entry per kind and orientation, at the orientations selected."""
        chosen_of = table.reshape(-1, *grid.orientations)
        for a, where in sorted(turned.items(), reverse=True):  # the last axis first
            chosen_of = np.take(chosen_of, where, axis=1 + a)
        return chosen_of.reshape(table.shape[0], -1)

    full = tuple(len(coords[i]) for i in keep if i >= k)
    held = [_Held(full, None, ()) if f is None else f for f in found]
    partial = tuple(
        next((h.held[a] for h in held if h.held and h.shape[a] < n), tuple(range(n)))
        for a, n in enumerate(full)
    )
    new_grid = grid.replace(
        axes=tuple(grid.axes[i] for i in keep),
        coords=tuple(coords[i] for i in keep),
        n_chunk_axes=len(chunk_axes),
        chunks=positions[:, chunk_axes],
        kinds=grid.kinds[sources],
        real=selected(grid.real),
        imaginary=None if grid.imaginary is None else selected(grid.imaginary),
        fixed=() if reduced else _fixed(grid, chosen),
        shapes=None
        if all(h.shape == full for h in held)
        else np.array([h.shape for h in held], dtype=np.int32),
        partial=None if all(p == tuple(range(len(p))) for p in partial) else partial,
        **_selected_sources(grid, bool(turned), bool({"c1", "c2"} & set(chosen))),
    )
    levels, level_ids = layout.levels(name)
    family = FamilyChunks(new_grid, levels, level_ids[sources])
    steps = {grid.kind_shape(i): f.steps for i, f in enumerate(found) if f is not None}
    return Chunked(family, sources[:, None], None, steps)


def _selected_sources(grid: FamilyGrid, orientations: bool, channels: bool) -> dict[str, Any]:
    """The fields of a selection of ``grid`` that say which entries it stores, ``turned`` and
    ``exchanged``, or ``sources`` and ``links`` for a reduced family, to replace its own:
    what the selection keeps of the canonical set (maths.md M-CANON, "Selections"). An entry left
    out of a chunk is read from an entry of the same chunk, so a selection that takes whole chunks
    keeps them as they are. Two cases store more:

    * along the ``orientations``, an entry may be selected without the entry it is read from: the
      selection stores every entry selected;
    * along the ``channels``, a chunk of the order c1 > c2 of a cross S4 at j1 = j2 may be
      selected without the chunk of the other order, which it is read from: the selection stores
      the entries of these chunks, as the chunk of the other order stores its own.

    Nothing to replace for a family that leaves no entry out."""
    if grid.sources is not None and grid.links is not None:
        if orientations:
            return {"sources": None, "links": None}
        return _own_sources(grid.sources, grid.links) if channels else {}
    if grid.exchanged is None:
        return {}
    if orientations:
        return {"turned": None, "exchanged": None}
    if not channels:
        return {}
    return {"exchanged": np.where(grid.exchanged == 2, 0, grid.exchanged)}


def _own_sources(sources: NDArray[np.int32], links: NDArray[np.uint8]) -> dict[str, Any]:
    """``sources`` and ``links`` of a reduced family (``FamilyGrid``), each entry read from the
    chunk of the other channel order being read from its own chunk: of the entries that share a
    source there, the first is stored, and the others are read from it, by the way from the one to
    the source, then from the source to the other."""
    n_kinds, size = sources.shape
    own = np.arange(size, dtype=np.int64)
    kinds = np.arange(n_kinds)[:, None]
    other = (links & OTHER_ORDER) != 0
    # The first entry of each group of entries that share a source in the other chunk.
    same = (sources[:, :, None] == sources[:, None, :]) & other[:, :, None] & other[:, None, :]
    first = np.where(other, np.argmax(same, axis=2), own)
    way = links & (CONJUGATED | NEGATED)
    return {
        "sources": np.where(other, first, sources),
        "links": np.where(other, way ^ way[kinds, first], links),
    }


class _Held(NamedTuple):
    """What ``select`` keeps of the orientations of the chunks of one kind."""

    shape: tuple[int, ...]
    """Their new orientation shape."""
    held: tuple[tuple[int, ...], ...] | None
    """The positions they hold along each new orientation axis (``FamilyGrid.positions_in``)."""
    steps: tuple[Take, ...]
    """The steps from the old chunk to the new one."""


def _select_orientations(
    grid: FamilyGrid, kind: int, turned: dict[int, int | NDArray[np.int64]]
) -> _Held | None:
    """The :class:`_Held` of the chunks of ``kind`` of ``grid`` once the orientation axes
    ``turned`` are selected, each by an integer, which drops it, or by a list of positions;
    ``None`` when nothing of such a chunk is selected. A chunk of the low-pass scale holds
    orientation 0 only along the axis of its filter: it is kept where the selection has it."""
    old = grid.positions_in(grid.kind_shape(kind))
    steps: list[Take] = []
    new: list[tuple[int, ...]] = []
    for axis, held in enumerate(old):
        at = len(new)  # the position of the axis once those dropped before it are gone
        where = turned.get(axis)
        if where is None:
            new.append(held)
            continue
        wanted = [where] if isinstance(where, int) else [int(p) for p in where]
        kept = tuple(i for i, p in enumerate(wanted) if p in held)
        if wanted and not kept:
            return None
        taken = np.array([held.index(wanted[i]) for i in kept], dtype=np.int64)
        steps.append(Take(at, taken, isinstance(where, int)))
        if not isinstance(where, int):
            new.append(kept)
    return _Held(tuple(len(p) for p in new), tuple(new), tuple(steps))


def _mask_positions(mask_st: Any, length: int) -> NDArray[np.int64]:
    name = _registry.backend_of(mask_st)
    found = (
        np.asarray(_registry.backend_named(name).to_numpy(mask_st))
        if name is not None
        else np.asarray(mask_st)
    )
    if found.dtype != np.bool_ or found.ndim != 1:
        raise TypeError(
            f"to_vector(mask_st=...): pass a 1D boolean array, True to keep a coefficient; got "
            f"dtype {found.dtype} and shape {found.shape}."
        )
    if found.shape[0] != length:
        raise ValueError(
            f"to_vector(mask_st=...): mask_st has {found.shape[0]} entries, but the vector has "
            f"{length}: compute mask_st on statistics of the same operator, after the same "
            "reductions and selection."
        )
    return np.flatnonzero(found)


def _blocks_content_tensor_prod(blocks: BlocksTensorProd) -> dict[str, Any]:
    return {
        "geometries": list(blocks.geometries),
        "J": list(blocks.J),
        "L": list(blocks.L),
        "lowpass": list(blocks.lowpass),
    }


def _plan_tensor_prod(
    spec: dict[str, Any], cross_matrix: NDArray[np.bool_], mask: NDArray[np.bool_] | None = None
) -> STPlanTensorProd:
    """The plan of a tensor product rebuilt from the parameters of a file: the data example
    takes the signature of ``DataTensorProd`` (blocks, the mask of the spatial shape when the
    plan has one, ``plan__mask``, one ``pbc`` per block)."""
    cls = geometry_class(spec["geometry"])
    blocks = [geometry_class(name) for name in spec["blocks"]]
    with warnings.catch_warnings():
        # OP-3, the terms 0 whatever the data, and a mask with no missing pixel, were shown
        # when computed.
        warnings.simplefilter("ignore", UserWarning)
        # A file written before the spectrum of tensor products (LF10) records none.
        spectrum = spec.get("spectrum")
        example = cast(Any, cls)(
            np.zeros((1, spec["n_channels"], *spec["spatial_shape"])),
            blocks,
            mask=mask,
            pbc=[bool(flag) for flag in spec["pbc"]],
        )
        plan = build_statistics_plan_tensor_prod(
            example,
            list(spec["J"]),
            list(spec["L"]),
            kernel_size=spec["kernel_size"],
            cross_matrix=cross_matrix,
            standardize=spec["standardize"],
            compute_PS=spectrum is not None,
            **({} if spectrum is None else _spectrum_options(spectrum)),
        )
    return plan


def _spectrum_options(spectrum: dict[str, Any]) -> dict[str, Any]:
    """The options of the power spectrum of the plan of a file, for the builders of the plans."""
    return {
        "n_bins": spectrum["n_bins"],
        "Jmin": spectrum["Jmin"],
        "spectrum_method": spectrum["method"],
    }


_SAVED_DTYPES = ("float32", "float64", "complex64", "complex128")
"""The dtypes of the floating arrays :meth:`STStatistics.save` writes."""


def _arrays_on_backend(arrays: dict[str, NDArray[Any]]) -> dict[str, Any]:
    """The arrays of a file outside its plan and its layout, in a dtype
    :meth:`STStatistics.save` writes (the buffer, the reference, the standardization), on the
    current backend and on its loading device (``_registry.loading_device``: the default
    device on PyTorch, JAX's own default device on JAX).
    Converted before the file is read further, so that an error of the backend (JAX's 64-bit
    mode off for float64 statistics) reaches the user as the backend gives it. An array of
    another dtype is left out: its absence makes the file damaged in ``load``."""
    backend = _registry.backend_named(_registry.get_backend())
    device = _registry.loading_device()
    return {
        name: backend.asarray(array, str(array.dtype), device)  # type: ignore[arg-type]
        for name, array in arrays.items()
        if str(array.dtype) in _SAVED_DTYPES and not name.startswith(("plan__", "layout__"))
    }


def _check_lowpass_scale(path: str | os.PathLike[str], spec: Any) -> None:
    """Raise when the file at ``path``, whose plan has the parameters ``spec``, holds statistics of
    1D, 2D or HEALPix data without the low-pass scale (maths.md M-LOWPASS; LF6): they lack
    coefficients, and must not be read as if they were complete. Checked before the file is read
    further, so that these statistics are recomputed rather than reported as damaged. It reads
    the parameters of the file, not the plan rebuilt from them, as :func:`_check_plan_unchanged`
    does: the limit on J of LF6 refuses some of those parameters (4 periodic pixels at J = 2), so
    the plan of an older file may not be rebuilt at all.

    A tensor product saved before LF6's pull request for them is refused likewise: it records
    the low-pass flag of each block (``lowpass_blocks``), which no file has written since, every
    block having its low-pass filter and S3 and S4 their low-pass scales (maths.md M-LOWPASS,
    "Tensor products"). So is one saved with ``lowpass=None``, which records ``"lowpass": null``:
    since 19 December 2026 every block always has its low-pass filter, and the files record
    ``"ST"`` (maths.md M-LP)."""
    if isinstance(spec, dict) and "blocks" in spec and "lowpass_blocks" in spec:
        raise ValueError(
            f"the file {os.fspath(path)} holds the statistics of a tensor product written by a "
            "version of ESTEL before LF6 for tensor products, whose low-pass filters and S3 and "
            'S4 differ from those of this version (maths.md §1.15, "Tensor products"). Compute '
            "the statistics again and save them with STStatistics.save."
        )
    if isinstance(spec, dict) and "blocks" in spec and spec.get("lowpass") != "ST":
        recorded = (
            f"records lowpass={spec['lowpass']!r}" if "lowpass" in spec else "records no lowpass"
        )
        raise ValueError(
            f"the file {os.fspath(path)} holds the statistics of a tensor product whose plan "
            f"{recorded}, not the low-pass filters of its blocks that this version always "
            "computes (maths.md M-LP, M-LOWPASS): they are not the statistics of this version. "
            "Compute the statistics again and save them with STStatistics.save."
        )
    if not isinstance(spec, dict) or "blocks" in spec:
        return
    if not spec.get("lowpass"):
        geometry = {"1d": "1D", "2d": "2D", "healpix": "HEALPix"}.get(
            str(spec.get("geometry")), "single-domain"
        )
        raise ValueError(
            f"the file {os.fspath(path)} holds the statistics of {geometry} data "
            "without their low-pass scale J, written by a version of ESTEL that did not compute it "
            "(maths.md §1.15): they have fewer coefficients than those of this version. Compute "
            "the statistics again and save them with STStatistics.save."
        )


def _check_plan_unchanged(statistics: STStatistics, spec: dict[str, Any]) -> None:
    """The plan rebuilt from the parameters of a file gives what the file records: the NaN
    threshold of single-domain data, the orientations of the blocks of a tensor product. Checked
    once the file has been read, so that statistics of another version of ESTEL are recomputed
    rather than reported as damaged."""
    plan: Any = statistics._plan
    if "blocks" in spec:
        # The orientation axes of the first filter of each family of S1 to S4 that the file holds,
        # whole since ``select`` takes the channels only; none in a selection of mean or var, whose
        # reference still has the orientations of sigma. After ``iso``, the first filter has lost
        # some of its axes: the layout records those of the blocks; a product of one block, whose
        # orientations never changed, does not.
        expected, reference = plan.orientations, statistics._reference
        axes = {
            grid.orientations[: len(expected)] if grid.turns is None else grid.turns.lengths
            for grid in statistics._layout.grids
            if grid.name in N_FILTERS and len(expected) > 1
        }
        if axes - {expected} or (
            reference is not None and reference.n_orientations != math.prod(expected)
        ):
            raise ValueError(
                "the file holds the statistics of a tensor product with other orientations than "
                f"those of this version, {list(expected)} in its blocks: a 2D block after the "
                "first now covers [0, 2π) (maths.md M-ORIENT-TENSORPROD). Compute the statistics "
                "again and save them with STStatistics.save."
            )
        return
    if plan.nan_threshold != spec.get("nan_threshold"):
        raise ValueError(
            f"the file was computed with a NaN threshold {spec.get('nan_threshold')}, but "
            f"{geometry_class(spec['geometry']).__name__} now uses {plan.nan_threshold}: "
            "recompute the statistics."
        )


def _plan_from_payload(arrays: dict[str, NDArray[Any]], spec: dict[str, Any]) -> Any:
    """The plan of a file, built again from its parameters, ``spec``, and its arrays."""
    cls = geometry_class(spec["geometry"])
    plan: Any
    if "blocks" in spec:
        plan = _plan_tensor_prod(
            spec,
            arrays["plan__cross_matrix"].astype(bool),
            arrays["plan__mask"].astype(bool) if "plan__mask" in arrays else None,
        )
    else:
        prefix = "plan__"
        example = cls._example_from_content(
            spec["n_channels"],
            tuple(spec["spatial_shape"]),
            bool(spec["pbc"]),
            spec["meta"],
            {k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # OP-3 and OP-13 were shown when computed
            spectrum = spec["spectrum"]
            plan = build_plan_single_domain(
                example,
                spec["J"],
                spec["L"],
                kernel_size=spec["kernel_size"],
                cross_matrix=arrays["plan__cross_matrix"].astype(bool),
                standardize=spec["standardize"],
                compute_PS=spectrum is not None,
                **({} if spectrum is None else _spectrum_options(spectrum)),
            )
    return plan


def _from_payload(
    arrays: dict[str, NDArray[Any]],
    on_backend: dict[str, Any],
    content: dict[str, Any],
    plan: Any,
) -> STStatistics:
    """Statistics from the arrays and the content of a file, ``on_backend`` holding its floating
    arrays already on the backend (:func:`_arrays_on_backend`), and its plan, rebuilt by
    :func:`_plan_from_payload`; :func:`_check_plan_unchanged` is left to the caller."""
    backend_name = _registry.get_backend()
    prefix = "layout__"
    layout = compact.from_payload(
        {k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)},
        content["layout"],
    )
    buffer = on_backend["buffer"]
    reference = None
    if content["reference"] is not None:
        present = arrays["reference__present"].astype(bool)
        present.flags.writeable = False
        blocks = content["reference"].get("blocks")
        stored = content["reference"].get("spectrum")
        spectrum = None
        if stored is not None:
            channels = arrays["reference__sigma_ps_present"].astype(bool)
            channels.flags.writeable = False
            # One number each, or, for a tensor product, one per block.
            parameters = SpectrumParameters(
                **{
                    k: tuple(int(n) for n in v) if isinstance(v, list) else int(v)
                    for k, v in stored["parameters"].items()
                }
            )
            spectrum = SpectrumReference(channels, parameters)
        reference = _NormReference(
            var=on_backend["reference__var"],
            sigma=on_backend["reference__sigma"],
            present=present,
            n_orientations=int(content["reference"]["n_orientations"]),
            ref_batch_mean=bool(content["reference"]["ref_batch_mean"]),
            blocks=None
            if blocks is None
            else BlocksTensorProd(
                geometries=tuple(blocks["geometries"]),
                J=tuple(int(n) for n in blocks["J"]),
                L=tuple(int(n) for n in blocks["L"]),
                lowpass=tuple(bool(f) for f in blocks["lowpass"]),
            ),
            sigma_ps=None if spectrum is None else on_backend["reference__sigma_ps"],
            spectrum=spectrum,
            lowpass=bool(content["reference"].get("lowpass", False)),
        )
    standardization = None
    if "standardization__mean" in arrays:
        standardization = (
            on_backend["standardization__mean"],
            on_backend["standardization__std"],
        )
    state = content["reductions"]
    reductions = _Reductions(
        iso=tuple(int(a) for a in state["iso"])
        if isinstance(state["iso"], list)
        else bool(state["iso"]),
        angular_fourier=state["angular_fourier"],
        scale_cosine=None if state["scale_cosine"] is None else tuple(state["scale_cosine"]),
    )
    normalization = content["normalization"]
    return STStatistics._create(
        buffer,
        layout,
        plan,
        backend_name,
        norm=str(normalization["norm"]),
        ref_batch_mean=bool(normalization["ref_batch_mean"]),
        reductions=reductions,
        reference=reference,
        standardization=standardization,
        leading=_leading_from_content(content),
    )


def _leading_from_content(content: dict[str, Any]) -> tuple[str, ...]:
    """The leading axes the data of a file were given with (``Data._leading``): both for a file
    written before LF58, which names none."""
    names = tuple(content.get("leading_axes", LEADING_AXES))
    if names not in ((), *((axis,) for axis in LEADING_AXES), LEADING_AXES):
        raise ValueError(
            f"this file of statistics names the leading axes {names}, where ESTEL writes some of "
            f"{LEADING_AXES}, in this order: the file is damaged. Compute the statistics again."
        )
    return names


# ---------------------------------------------------------------------- after the loop


def finish(
    buffer: Any,
    plan: STPlan,
    reference: _NormReference | None,
    standardization: tuple[Any, Any] | None,
    norm: str,
    ref_batch_mean: bool,
    leading: tuple[str, ...] = LEADING_AXES,
) -> STStatistics:
    """The one path after the loop, for single-domain data and for tensor products (issue #23,
    "Decisions of the maintainer for T3.2", point 4): the statistics of the raw buffer of the
    loop of ``plan``, normalised by ``norm`` (M-NORM, M-NORM-TENSORPROD), which they record with
    ``ref_batch_mean``. With ``norm="self"`` the reference is computed from the buffer, averaged
    over the batch with ``ref_batch_mean``, and gradients flow through it; with ``norm="ref"``,
    ``reference``, already checked against the plan (``STPlan._check_reference``), is made a
    constant. ``leading`` names the leading axes the data were given with. Nothing is checked
    here: the caller has."""
    backend_name = _registry.backend_of(buffer) or ""
    backend = _registry.backend_named(backend_name)
    layout = plan._layout()
    if norm == "self":
        reference = plan._self_reference(backend, buffer, layout, ref_batch_mean)
    elif norm == "ref" and reference is not None:
        reference = as_constant(backend, reference)
    else:
        reference = None
    if reference is not None:
        buffer, layout = normalize(backend, buffer, layout, reference)
    return STStatistics._create(
        buffer,
        layout,
        plan,
        backend_name,
        norm=norm,
        ref_batch_mean=ref_batch_mean,
        reference=reference,
        standardization=standardization,
        leading=leading,
    )


def check_normalization(norm: object, ref_batch_mean: object) -> None:
    """Raise unless ``norm`` and ``ref_batch_mean`` are a normalisation of M-NORM: ``norm`` one
    of ``NORMS``, ``ref_batch_mean`` a boolean, True only with ``norm="self"``, the one
    normalisation whose reference it averages."""
    if not isinstance(norm, str) or norm not in NORMS:
        raise ValueError(
            f"norm={norm!r}: pass one of {', '.join(repr(n) for n in NORMS)} (maths.md M-NORM): "
            '"self" normalises the statistics by themselves, "ref" by a reference, "none" not '
            "at all."
        )
    if not isinstance(ref_batch_mean, bool | np.bool_):
        raise TypeError(f"ref_batch_mean={ref_batch_mean!r}: pass True or False.")
    if ref_batch_mean and norm != "self":
        raise ValueError(
            f'ref_batch_mean=True with norm="{norm}": ref_batch_mean averages the reference of '
            'norm="self" over the batch, and has no effect otherwise. Pass it with norm="self", '
            "or leave it False (maths.md M-NORM)."
        )
