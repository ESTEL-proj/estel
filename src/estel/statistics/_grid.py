"""The full-grid view of the statistics: named axes and the positions where a coefficient
exists (transfer document, Part II, §12.7; reference, §10.5.5; maths.md M-CHAN, M-MEAN, M-FLAT;
tasks T2.5, T2.15).

The statistics are stored in the compact layout (``_layout.py``); their full-grid views are
STL's full-grid tensors, NaN where no coefficient exists: the structural NaN (j1 ≤ j2 ≤ j3,
the channel pairs not computed, M-CHAN), the means with no valid pixel (OP-3) or a single one
(M-COV, "The window"), the cross statistics of a channel without auto statistics after
normalisation (OP-30: ``apply`` refuses to normalise them, so only statistics normalised by an
earlier version and read from a file hold them), and the harmonics of ``scale_cosine`` built from
missing scales (M-RED-SCALE).
Every one of them is known when the operator is built, from the plan alone, and depends on
the channels and the scales only: :class:`FamilyGrid` records them by chunks, one row per
channel pair and scale combination where coefficients exist, each holding the dense array of
its orientations (reference, §10.5.4; task T3.7). Nothing absent is stored, so no NaN reaches a
reduction or a gradient (reference, §3.1, rule 3).

The axes have names, used by ``STStatistics.select`` (transfer document, Part II, §12.7):

* ``mean``, ``var``: ``(c,)``;
* ``S1``, ``S2``: ``(c1, c2, j, l)``;
* ``S3``: ``(c1, c2, j2, j3, l2, l3)`` (maths.md M-S3, OP-15);
* ``S4``: ``(c1, c2, j1, j2, j3, l1, l2, l3)``;
* ``PS``: ``(c1, c2, bin)``, the power spectrum (maths.md §1.9, §2.7), when the plan has it: one
  chunk per channel pair, holding the dense array of its bins (the axis ``bin`` plays the role
  of the orientations of the other families), every entry real (task T4.4).

On 1D, 2D and HEALPix data every scale axis holds the J wavelet scales, then the low-pass scale J,
whose filter has orientation 0 only (maths.md M-LOWPASS): the full grid is NaN at its other
orientations.

``iso`` replaces the orientations of S1 and S2 by nothing, those of S3 by ``dl`` (l3 - l2 mod
L) and those of S4 by ``dl2``, ``dl3`` (l2 - l1, l3 - l1 mod L); ``angular_fourier`` prefixes
each orientation axis it transforms with ``h`` (``hl2``, ``hdl``, …); ``scale_cosine`` replaces
the scales of S3 by ``(k, a)`` and those of S4 by ``(k, a, b)`` (M-RED-ISO, M-RED-ANG,
M-RED-SCALE). The batch axis comes first in every array and is not named.

In a tensor product (:func:`grids_tensor_prod`; task T3.6) each scale and orientation axis is
one axis per block, ``j[0]``, ``j[1]`` … (maths.md M-S-TENSORPROD), and so does the axis of the
bins of ``PS``, ``bin[0]``, ``bin[1]`` … (M-PS-TENSORPROD); ``select`` takes the channels only,
naming the blocks being LF44.
There ``iso`` drops the axes of the first filter in the blocks it averages over, and replaces
those of the others by ``dl[a]`` in S3, ``dl2[a]`` and ``dl3[a]`` in S4 (M-RED-CONJUGATION,
"Tensor products").
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..data._static import digest, read_only
from ._iso_tensor_prod import IsoBlocksTensorProd, read_row_tensor_prod

if TYPE_CHECKING:
    from ..scattering._plan import STPlanSingleDomain, STPlanTensorProd

FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4", "PS")
"""The families of ESTEL 1.0.0, in STL's order (``to_flatten``, M-FLAT): PS last, held only when
the plan has the power spectrum (maths.md §1.9; task T4.4)."""

N_FILTERS = {"S1": 1, "S2": 1, "S3": 2, "S4": 3}
"""The number of filters of a coefficient of each family of scattering statistics, each with its
scale and its orientation, the last filter last (maths.md M-S1 to M-S4)."""

CONJUGATED, NEGATED, OTHER_ORDER = 1, 2, 4
"""The bits of ``FamilyGrid.links``: how an entry of a reduced family is read from its source."""


class Reads(NamedTuple):
    """Where the value of each entry of some kinds of chunks is held, each table ``(n, m)`` for n
    kinds and m orientations (:meth:`FamilyGrid.reads_in`)."""

    source: NDArray[np.int64]
    """The entry, among the orientations in C order, whose floats hold the value: itself for an
    entry that the chunk stores, and for one that is 0 whatever the data."""
    conjugate: NDArray[np.bool_]
    """Whether the entry is the conjugate of its source."""
    negated: NDArray[np.bool_]
    """Whether the entry has the opposite sign."""
    other: NDArray[np.bool_]
    """Whether the source is in the chunk with the two channels exchanged."""


def orientations_at_single_domain(j: int, J: int, L: int) -> int:  # noqa: N803 (maths.md notation)
    """The number of orientations of the filter of scale ``j`` on single-domain data with ``J``
    wavelet scales and ``L`` orientations: L, or 1 for the low-pass scale J, which has orientation
    0 only (maths.md M-LOWPASS, "Index"). The chunks of S1 and S2, the orientation axes of S3 and
    S4 and the rows of the normalisation scales sigma have these sizes."""
    return 1 if j == J else L


def orientations_at_tensor_prod(
    scale: tuple[int, ...],
    J: tuple[int, ...],  # noqa: N803 (maths.md notation)
    L: tuple[int, ...],  # noqa: N803
) -> tuple[int, ...]:
    """The orientation shape of a tensor product at the multi-index ``scale``, for the blocks
    of ``J`` wavelet scales and ``L`` orientations, the lengths of their orientation axes
    (``STPlanTensorProd.orientations``): L_a, or 1 along a block taken at its low-pass scale J_a,
    which has orientation 0 only (maths.md M-LOWPASS). The chunks of S1 and
    S2, each filter of the chunks of S3 and S4, and the rows of the normalisation scales sigma
    have this shape."""
    return tuple(1 if j == n else size for j, n, size in zip(scale, J, L, strict=True))


@dataclass(frozen=True, eq=False)
class FamilyGrid:
    """The static layout of one family: its named axes, the original index of each position
    along them, and its chunks (reference, §10.5.4; task T3.7). Hashable, so that it can be static
    data of a pytree.

    The leading :attr:`n_chunk_axes` axes are the chunk axes: the channels and the scales (and
    the axes that replace the scales after ``scale_cosine``); the others are the orientation
    axes. A coefficient exists for one position of the chunk axes at every orientation or at
    none (OP-3 and M-CHAN depend on the channels and the scales only), so the family is stored
    by chunks, one per position of the chunk axes where its coefficients exist, each holding
    the dense array of its orientations: one row per chunk, never a table per coefficient. A
    filter at the low-pass scale has orientation 0 only (maths.md M-LOWPASS): along its
    orientation axis, its chunks hold a smaller dense array, the corner of the orientations at
    index 0, and their kind says so (:attr:`shapes`). In
    tensor products (T3.6) each scale becomes one chunk axis per block, and the orientations
    one axis per block and orientation index; a chunk whose filter takes a block at its
    low-pass scale holds orientation 0 only along that block for that filter, in S1 to S4
    (M-LOWPASS), likewise.
    """

    name: str
    """``"mean"``, ``"var"``, ``"S1"`` … ``"S4"``, ``"PS"``."""
    axes: tuple[str, ...]
    """The names of the axes after the batch axis: the chunk axes, then the orientation axes."""
    coords: tuple[tuple[int, ...], ...]
    """For each axis, the original index of each of its positions (changed by ``select``)."""
    is_complex: bool
    """Whether the family is stored complex (S1 to S4, PS) or real (mean, var)."""
    n_chunk_axes: int
    """The number of chunk axes, the leading axes."""
    chunks: NDArray[np.int32]
    """``(n_chunks, n_chunk_axes)``: the position of each chunk along the chunk axes, distinct;
    in a layout, in the order of the buffer. Read-only."""
    kinds: NDArray[np.int32]
    """``(n_chunks,)``: the kind of each chunk, a row of :attr:`real`. Read-only."""
    real: NDArray[np.bool_]
    """``(n_kinds, n_orientations)``: for each kind of chunk, which of its entries (the
    orientations flattened in C order) take one float, the others taking two (re, im): the auto
    terms, the diagonal of S4, and what the reductions make of them; every entry in a real
    family. Read-only. In a family with :attr:`shapes`, the entries are those of the full
    orientations, False outside the orientations of the kind."""
    shapes: NDArray[np.int32] | None = None
    """``(n_kinds, n_orientation_axes)``: the dense shape of the orientations of the chunks of
    each kind, a corner of :attr:`orientations` (the positions from 0 along each axis; those of
    :attr:`partial` after ``select``), or
    ``None`` when every kind holds every orientation (the families without a low-pass scale).
    Read-only."""
    partial: tuple[tuple[int, ...], ...] | None = None
    """For each orientation axis, the positions held by the kinds whose shape is smaller than the
    family's along it: those of the low-pass filter, one set per axis. ``None`` when they are the
    first ones, ``(0,)`` for the low-pass filter, as the loops and the reductions make them;
    ``select`` with a list of orientations may move them."""
    turned: NDArray[np.bool_] | None = None
    """``(n_kinds, n_orientation_axes)``: the axes of the filters whose scale is paired, along the
    blocks at a wavelet scale (maths.md M-CANON, "Conjugate orientations"): such a filter keeps, of
    two conjugate orientations, the one in the first half of the first of these axes, and its
    other orientations are read half an axis away along each of them (:func:`_half_turn`): at 1 - l
    along a 1D block with L = 2, at l ± L_a along a 2D block with its orientations over [0, 2π)
    (M-ORIENT-TENSORPROD). ``None``, with :attr:`exchanged`, when every chunk stores every entry it
    holds. Read-only."""
    exchanged: NDArray[np.int32] | None = None
    """``(n_kinds,)``: for S4 at j1 = j2, what the Hermitian symmetry leaves out (M-CANON): 1 for an
    auto term, whose entries with l1 after l2 are read with l1 and l2 exchanged; 2 for the order
    c1 > c2 of a cross pair, whose chunks store nothing, every entry read from the chunk with the
    two channels exchanged; 0 for any other chunk. ``None`` with :attr:`turned`, but set with
    :attr:`turns`. Read-only.

    These two tables hold a few numbers per kind; which entry each one is read from, a table the
    size of the orientations, is derived from them on demand (:meth:`reads_in`)."""
    sources: NDArray[np.int32] | None = None
    """``(n_kinds, n_orientations)``: in a reduced family, the entry each entry is read from
    (maths.md M-RED-CONJUGATION, "The canonical set of reduced statistics"): the table that
    :attr:`turned` and :attr:`exchanged` stand for in a family that is not reduced, held as it is,
    a reduced family having few kinds and few orientations. ``None``, with :attr:`links`, when every
    entry is its own source. Read-only."""
    links: NDArray[np.uint8] | None = None
    """``(n_kinds, n_orientations)``: how each entry is read from its source, a sum of
    :data:`CONJUGATED`, :data:`NEGATED` and :data:`OTHER_ORDER`. Read-only."""
    imaginary: NDArray[np.bool_] | None = None
    """``(n_kinds, n_orientations)``: the entries of a reduced family whose real part is null by
    construction: they take one float, their imaginary part. An entry marked here and in
    :attr:`real` is 0 whatever the data, and takes none. ``None`` when there is no such entry.
    Read-only."""
    turns: IsoBlocksTensorProd | None = None
    """In a family of a tensor product after ``iso``, the blocks and those averaged
    (``_iso_tensor_prod.IsoBlocksTensorProd``): with :attr:`patterns` and :attr:`exchanged`, the
    rule from which the source of each entry is derived on demand, in place of :attr:`turned`."""
    patterns: NDArray[np.bool_] | None = None
    """``(n_kinds, n_filters · B)``, with :attr:`turns`: the blocks that each filter takes at a
    wavelet scale, filter by filter. Read-only."""
    fixed: tuple[tuple[str, int], ...] = ()
    """The channels and the scales that ``select`` dropped with an integer, each with the original
    index taken, once both channels are dropped (0, 0) for an auto pair and (0, 1) for a cross
    pair: what a reduction needs to know of them (:meth:`original`)."""

    def __post_init__(self) -> None:
        if len(self.axes) != len(self.coords):
            raise ValueError(f"{self.name}: {len(self.axes)} axes, {len(self.coords)} coords.")
        if not 0 <= self.n_chunk_axes <= len(self.axes):
            raise ValueError(f"{self.name}: {self.n_chunk_axes} chunk axes of {len(self.axes)}.")
        kinds = read_only(self.kinds, np.int32).reshape(-1)
        chunks = read_only(self.chunks, np.int32).reshape(kinds.shape[0], self.n_chunk_axes)
        real = read_only(self.real, bool).reshape(-1, self.n_orientations)
        if kinds.shape[0] != chunks.shape[0]:
            raise ValueError(f"{self.name}: {chunks.shape[0]} chunks, {kinds.shape[0]} kinds.")
        if kinds.shape[0] and (kinds.min() < 0 or kinds.max() >= real.shape[0]):
            raise ValueError(f"{self.name}: a chunk has a kind without its row of real entries.")
        if not self.is_complex and not real.all():
            raise ValueError(f"{self.name}: every entry of a real family takes one float.")
        shapes = None
        if self.shapes is not None:
            full = np.array(self.orientations, dtype=np.int32)
            shapes = read_only(self.shapes, np.int32).reshape(real.shape[0], full.shape[0])
            if ((shapes < 1) | (shapes > full)).any():
                raise ValueError(f"{self.name}: a kind has orientations outside the family's.")
            if self.partial is not None:
                held = np.array([len(p) for p in self.partial], dtype=np.int32)
                if ((shapes != full) & (shapes != held)).any():
                    raise ValueError(f"{self.name}: a kind holds another number of orientations.")
            if (shapes == full).all():
                shapes = None
            else:
                outside = real & ~_corners(shapes, self.orientations, self.partial)
                if outside.any():
                    real = read_only(real & ~outside, bool)
        object.__setattr__(self, "chunks", chunks)
        object.__setattr__(self, "kinds", kinds)
        object.__setattr__(self, "real", real)
        object.__setattr__(self, "shapes", shapes)
        if shapes is None:
            object.__setattr__(self, "partial", None)
        self._set_sources(real.shape[0])
        self._set_reduced(real.shape[0])

    def _set_reduced(self, n_kinds: int) -> None:
        """:attr:`sources`, :attr:`links` and :attr:`imaginary`, checked and read-only, each
        ``None`` when it says nothing."""
        size = self.n_orientations
        own = np.arange(size, dtype=np.int32)
        exists = self.exists
        if (self.sources is None) != (self.links is None):
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the calls of select "
                f"and reduce, J and L. {self.name}: sources is given without links, or the reverse."
            )
        if self.sources is not None and self.links is not None:
            sources = np.asarray(self.sources, dtype=np.int32).reshape(n_kinds, size)
            links = np.asarray(self.links, dtype=np.uint8).reshape(n_kinds, size)
            sources, links = np.where(exists, sources, own), np.where(exists, links, 0)
            if (
                self.turned is not None
                or not np.take_along_axis(exists, sources, axis=1)[exists].all()
            ):
                raise ValueError(
                    "an internal inconsistency of ESTEL: report it as a bug, with the calls of "
                    f"select and reduce, J and L. {self.name}: an entry left out of the canonical "
                    "set of the reduced statistics is read from an entry that its chunk does not "
                    "hold."
                )
            plain = bool((sources == own).all()) and not links.any()
            object.__setattr__(self, "sources", None if plain else read_only(sources, np.int32))
            object.__setattr__(self, "links", None if plain else read_only(links, np.uint8))
        if self.imaginary is not None:
            imaginary = np.asarray(self.imaginary, dtype=bool).reshape(n_kinds, size) & exists
            found = read_only(imaginary, bool) if imaginary.any() else None
            object.__setattr__(self, "imaginary", found)

    def _set_sources(self, n_kinds: int) -> None:
        """:attr:`turned` and :attr:`exchanged`, checked and read-only: both or none, ``None``
        when every chunk stores every entry it holds."""
        n_axes = len(self.orientations)
        if self.turns is not None and self.patterns is not None:
            n_of_filters = N_FILTERS[self.name] * len(self.turns.lengths)
            patterns = np.asarray(self.patterns, dtype=bool).reshape(n_kinds, n_of_filters)
            exchanged = np.asarray(self.exchanged, dtype=np.int32).reshape(n_kinds)
            object.__setattr__(self, "patterns", read_only(patterns, bool))
            object.__setattr__(self, "exchanged", read_only(exchanged, np.int32))
            return
        turned = np.zeros((n_kinds, n_axes), dtype=bool)
        if self.turned is not None:
            turned = np.asarray(self.turned, dtype=bool).reshape(n_kinds, n_axes)
        exchanged = np.zeros(n_kinds, dtype=np.int32)
        if self.exchanged is not None:
            exchanged = np.asarray(self.exchanged, dtype=np.int32).reshape(n_kinds)
        if not turned.any() and not exchanged.any():
            object.__setattr__(self, "turned", None)
            object.__setattr__(self, "exchanged", None)
            return
        n_filters = N_FILTERS.get(self.name, 0)
        shapes = np.broadcast_to(np.array(self.orientations, dtype=np.int32), turned.shape)
        if self.shapes is not None:
            shapes = self.shapes
        size = n_axes // n_filters if n_filters else 0
        first, second = shapes[:, :size], shapes[:, size : 2 * size]
        swapped = exchanged != 0
        if (
            not n_filters
            or n_axes % n_filters
            or self.partial is not None
            or (turned & (shapes % 2 != 0)).any()
            or not np.isin(exchanged, (0, 1, 2)).all()
            or (swapped.any() and (n_filters != 3 or (first[swapped] != second[swapped]).any()))
        ):
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the method called, "
                f"J, L and cross_matrix. {self.name}: an entry left out of the canonical set is "
                "read from an entry that its chunk does not hold."
            )
        channels = self.axes[:2] == ("c1", "c2") and self.n_chunk_axes >= 2
        if (exchanged == 2).any() and not (channels and self.coords[0] == self.coords[1]):
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the method called, "
                f"J, L and cross_matrix. {self.name}: chunks read from the other channel order "
                "need both channel axes, whole."
            )
        object.__setattr__(self, "turned", read_only(turned, bool))
        object.__setattr__(self, "exchanged", read_only(exchanged, np.int32))

    @property
    def leaves_out(self) -> bool:
        """Whether a chunk leaves out an entry it holds, read from another one (M-CANON), or holds
        one whose real part is null (:attr:`imaginary`)."""
        return not (self.exchanged is None and self.sources is None and self.imaginary is None)

    def _reads(self, kinds: NDArray[np.int64]) -> Reads | None:
        """The :class:`Reads` of the kinds ``kinds``, on all the orientations of the family: the
        source of an entry is itself where the chunk stores it, another one where the canonical set
        leaves it out (maths.md M-CANON, "Rebuilding an entry left out"), of its own chunk or, for a
        :attr:`mirrored` kind, of the chunk of the other channel order. ``None`` when every chunk
        stores every entry it holds. In a family that is not reduced it is derived from
        :attr:`turned`, :attr:`exchanged` and :attr:`shapes` (:func:`_read_row`, cached), never held
        by the layout; after ``iso`` on a tensor product, likewise from :attr:`turns`,
        :attr:`patterns` and :attr:`exchanged`; in another reduced family, :attr:`sources` and
        :attr:`links`."""
        if self.sources is not None and self.links is not None:
            links = self.links[kinds]
            return Reads(
                self.sources[kinds].astype(np.int64),
                (links & CONJUGATED) != 0,
                (links & NEGATED) != 0,
                (links & OTHER_ORDER) != 0,
            )
        if self.turns is not None and self.patterns is not None and self.exchanged is not None:
            found = [
                read_row_tensor_prod(self.turns, tuple(pattern), kind)
                for pattern, kind in zip(
                    self.patterns[kinds].tolist(), self.exchanged[kinds].tolist(), strict=True
                )
            ]
            shape = (kinds.shape[0], self.n_orientations)
            source = np.array([row[0] for row in found], dtype=np.int64).reshape(shape)
            conjugate = np.array([row[1] for row in found], dtype=bool).reshape(shape)
            other = np.broadcast_to((self.exchanged[kinds] == 2)[:, None], shape)
            return Reads(source, conjugate & ~self.real[kinds], np.zeros(shape, dtype=bool), other)
        if self.turned is None or self.exchanged is None:
            return None
        n_kinds = int(kinds.shape[0])
        orientations = self.orientations
        rows = [
            _read_row(
                orientations,
                N_FILTERS[self.name],
                self.kind_shape(kind),
                tuple(bool(v) for v in self.turned[kind]),
                int(self.exchanged[kind]),
            )
            for kind in kinds.tolist()
        ]
        size = self.n_orientations
        source = np.array([row[0] for row in rows], dtype=np.int64).reshape(n_kinds, size)
        conjugate = np.array([row[1] for row in rows], dtype=bool).reshape(n_kinds, size)
        other = np.broadcast_to((self.exchanged[kinds] == 2)[:, None], source.shape)
        return Reads(source, conjugate & ~self.real[kinds], np.zeros(source.shape, bool), other)

    @property
    def mirrored(self) -> NDArray[np.bool_] | None:
        """``(n_kinds,)``: whether the chunks of the kind store nothing, their entries read from
        the chunk with the two channels exchanged (:attr:`exchanged` 2); ``None`` with
        :attr:`exchanged`."""
        if self.exchanged is None:
            return None
        found: NDArray[np.bool_] = np.asarray(self.exchanged == 2, dtype=bool)
        return found

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(c) for c in self.coords)

    @property
    def chunk_shape(self) -> tuple[int, ...]:
        """The shape of the chunk axes."""
        return self.shape[: self.n_chunk_axes]

    @property
    def orientations(self) -> tuple[int, ...]:
        """The dense shape of the orientations of every chunk."""
        return self.shape[self.n_chunk_axes :]

    @property
    def n_orientations(self) -> int:
        return int(np.prod(self.orientations, dtype=np.int64))

    @property
    def n_chunks(self) -> int:
        return int(self.chunks.shape[0])

    @property
    def floats_per_kind(self) -> NDArray[np.int64]:
        """``(n_kinds,)``: the floats of a chunk of each kind."""
        if self.shapes is None and not self.leaves_out:
            counts: NDArray[np.int64] = self.n_orientations + np.count_nonzero(~self.real, axis=1)
            return counts.astype(np.int64)
        stored = self.stored
        two = stored & ~self.real
        if self.imaginary is not None:
            two = two & ~self.imaginary
        found: NDArray[np.int64] = np.asarray(
            np.count_nonzero(stored, axis=1) + np.count_nonzero(two, axis=1), dtype=np.int64
        )
        return found

    @property
    def stored(self) -> NDArray[np.bool_]:
        """``(n_kinds, n_orientations)``: the entries whose floats the chunks of each kind hold:
        those of :attr:`exists`, but the entries read from another one (:meth:`reads_in`;
        maths.md M-CANON) and those that are 0 whatever the data (:attr:`imaginary`)."""
        return self._stored(np.arange(self.real.shape[0], dtype=np.int64))

    def _stored(self, kinds: NDArray[np.int64]) -> NDArray[np.bool_]:
        """:attr:`stored` for the kinds ``kinds``."""
        if self.shapes is None:
            exists = np.ones((kinds.shape[0], self.n_orientations), dtype=bool)
        else:
            exists = _corners(self.shapes[kinds], self.orientations, self.partial)
        if self.imaginary is not None:
            exists = exists & ~(self.real[kinds] & self.imaginary[kinds])
        reads = self._reads(kinds)
        if reads is None:
            return exists
        own = np.arange(self.n_orientations, dtype=np.int64)
        found: NDArray[np.bool_] = exists & (reads.source == own) & ~reads.other
        return found

    def stored_in(self, shape: tuple[int, ...], kinds: NDArray[np.int64]) -> NDArray[np.bool_]:
        """``(len(kinds), prod(shape))``: :attr:`stored` for the kinds ``kinds``, at the
        orientations of the corner ``shape``, in its C order."""
        stored = self._stored(kinds)
        if shape == self.orientations:
            return stored
        found: NDArray[np.bool_] = stored[:, corner(shape, self.orientations, self.partial)]
        return found

    def reads_in(self, shape: tuple[int, ...], kinds: NDArray[np.int64]) -> Reads | None:
        """The :class:`Reads` of the kinds ``kinds``, at the orientations of the corner ``shape``,
        which these kinds hold, each table ``(len(kinds), prod(shape))``, the sources as positions
        in the C order of the corner; ``None`` when every chunk stores every entry it holds."""
        found = self._reads(kinds)
        if found is None:
            return None
        at = corner(shape, self.orientations, self.partial)
        # The position in the corner of each source, which is in it.
        order = np.argsort(at, kind="stable")
        position = order[np.searchsorted(at[order], found.source[:, at])].astype(np.int64)
        return Reads(position, found.conjugate[:, at], found.negated[:, at], found.other[:, at])

    def imaginary_in(
        self, shape: tuple[int, ...], kinds: NDArray[np.int64]
    ) -> NDArray[np.bool_] | None:
        """``(len(kinds), prod(shape))``: :attr:`imaginary` for the kinds ``kinds``, at the
        orientations of the corner ``shape``, in its C order; ``None`` when there is none."""
        if self.imaginary is None:
            return None
        found: NDArray[np.bool_] = self.imaginary[kinds]
        if shape == self.orientations:
            return found
        return found[:, corner(shape, self.orientations, self.partial)]

    def original(self, name: str) -> NDArray[np.int64]:
        """``(n_chunks,)``: the original index of each chunk along the channel or scale axis
        ``name``, also when ``select`` restricted that axis or dropped it (:attr:`fixed`)."""
        if name in self.axes:
            at = self.axis(name)
            coords = np.asarray(self.coords[at], dtype=np.int64)
            return coords[self.chunks[:, at]]
        return np.full(self.n_chunks, dict(self.fixed)[name], dtype=np.int64)

    @property
    def exists(self) -> NDArray[np.bool_]:
        """``(n_kinds, n_orientations)``: which of the orientations of the family the chunks of
        each kind hold (the corner of their :attr:`shapes`)."""
        if self.shapes is None:
            return np.ones(self.real.shape, dtype=bool)
        return _corners(self.shapes, self.orientations, self.partial)

    def positions_in(self, shape: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
        """Along each orientation axis, the positions that a chunk of orientation shape ``shape``
        holds: all of them, or those of :attr:`partial`."""
        return _held(shape, self.orientations, self.partial)

    def kind_shape(self, kind: int) -> tuple[int, ...]:
        """The dense shape of the orientations of the chunks of ``kind``."""
        if self.shapes is None:
            return self.orientations
        return tuple(int(n) for n in self.shapes[kind])

    def real_in(self, shape: tuple[int, ...]) -> NDArray[np.bool_]:
        """``(n_kinds, prod(shape))``: :attr:`real` at the orientations of the corner ``shape``,
        in its C order: the real entries of a chunk of that shape."""
        if shape == self.orientations:
            return self.real
        found: NDArray[np.bool_] = self.real[:, corner(shape, self.orientations, self.partial)]
        return found

    def shape_groups(
        self, rows: NDArray[np.int64]
    ) -> list[tuple[tuple[int, ...], NDArray[np.int64]]]:
        """The positions of ``rows`` (positions among the chunks) grouped by the orientation
        shape of their chunks, each group in the order of ``rows``, the groups in the order of
        their first chunk: what the maps of a family with several shapes act on, one group at
        a time (task T3.6)."""
        rows = np.asarray(rows, dtype=np.int64)
        if self.shapes is None:
            return [(self.orientations, np.arange(rows.shape[0], dtype=np.int64))]
        kinds = self.kinds[rows]
        rows_shapes = self.shapes[kinds] if rows.shape[0] else self.shapes[:0]
        if rows_shapes.shape[0] == 0:
            return []
        distinct, first, inverse = np.unique(
            rows_shapes, axis=0, return_index=True, return_inverse=True
        )
        inverse = inverse.reshape(-1)
        return [
            (tuple(int(n) for n in distinct[g]), np.flatnonzero(inverse == g).astype(np.int64))
            for g in np.argsort(first, kind="stable")
        ]

    def _key(self) -> tuple[Any, ...]:
        return (
            self.name,
            self.axes,
            self.coords,
            self.is_complex,
            self.n_chunk_axes,
            digest(self.chunks),
            digest(self.kinds),
            digest(self.real),
            None if self.shapes is None else digest(self.shapes),
            self.partial,
            None if self.turned is None else digest(self.turned),
            None if self.exchanged is None else digest(self.exchanged),
            None if self.sources is None else digest(self.sources),
            None if self.links is None else digest(self.links),
            None if self.imaginary is None else digest(self.imaginary),
            self.turns,
            None if self.patterns is None else digest(self.patterns),
            self.fixed,
        )

    def __hash__(self) -> int:
        return hash(self._key())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FamilyGrid):
            return NotImplemented
        return self is other or self._key() == other._key()

    def replace(self, **changes: Any) -> FamilyGrid:
        fields = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        return FamilyGrid(**{**fields, **changes})

    def axis(self, name: str) -> int:
        """The position of the axis ``name`` among :attr:`axes`."""
        return self.axes.index(name)

    def is_complete(self, names: Sequence[str], size: int) -> bool:
        """Whether every axis of ``names`` is still an axis, ``select`` with an int having
        dropped none, and holds all of its ``size`` original positions, in order: what a
        reduction along them needs."""
        return all(
            n in self.axes and self.coords[self.axis(n)] == tuple(range(size)) for n in names
        )


def _held(
    shape: tuple[int, ...],
    orientations: tuple[int, ...],
    partial: tuple[tuple[int, ...], ...] | None,
) -> tuple[tuple[int, ...], ...]:
    """Along each axis of ``orientations``, the positions a chunk of shape ``shape`` holds: all of
    them when its size is that of the axis, otherwise those of ``partial``, the first ones
    without it."""
    return tuple(
        tuple(range(n)) if partial is None or n == full else partial[i]
        for i, (n, full) in enumerate(zip(shape, orientations, strict=True))
    )


def corner(
    shape: tuple[int, ...],
    orientations: tuple[int, ...],
    partial: tuple[tuple[int, ...], ...] | None = None,
) -> NDArray[np.int64]:
    """The positions, flattened in the C order of ``orientations``, of the corner ``shape``
    (the positions from 0 along each axis, or those of ``partial``: ``FamilyGrid.partial``), in
    its own C order."""
    if not orientations:
        return np.zeros(1, dtype=np.int64)
    grid = np.meshgrid(*_held(shape, orientations, partial), indexing="ij")
    flat = tuple(np.asarray(g, dtype=np.int64).reshape(-1) for g in grid)
    found: NDArray[np.int64] = np.asarray(np.ravel_multi_index(flat, orientations), dtype=np.int64)
    return found


@functools.cache
def _corner_row(
    shape: tuple[int, ...],
    orientations: tuple[int, ...],
    partial: tuple[tuple[int, ...], ...] | None,
) -> NDArray[np.bool_]:
    """``(prod(orientations),)``, read-only: True on the corner ``shape``. Cached: since LF6 a
    family holds many kinds of a few orientation shapes, and :attr:`FamilyGrid.exists` is read
    for each of its maps."""
    size = int(np.prod(orientations, dtype=np.int64))
    return read_only(np.isin(np.arange(size), corner(shape, orientations, partial)), bool)


def _corners(
    shapes: NDArray[np.int32],
    orientations: tuple[int, ...],
    partial: tuple[tuple[int, ...], ...] | None = None,
) -> NDArray[np.bool_]:
    """``(n_kinds, prod(orientations))``: the corner of each row of ``shapes``."""
    size = int(np.prod(orientations, dtype=np.int64))
    rows = [_corner_row(tuple(int(n) for n in row), orientations, partial) for row in shapes]
    found: NDArray[np.bool_] = (
        np.stack(rows).reshape(-1, size) if rows else np.zeros((0, size), dtype=bool)
    )
    return found


def _family(
    name: str,
    axes: tuple[str, ...],
    chunk_present: NDArray[np.bool_],
    orientations: tuple[int, ...],
    is_complex: bool,
) -> FamilyGrid:
    """The family ``name``, mean, var or PS, with a chunk at every True of ``chunk_present``: one
    kind of chunk, every entry real."""
    chunks = np.argwhere(chunk_present).astype(np.int32)
    shape = (*chunk_present.shape, *orientations)
    return FamilyGrid(
        name=name,
        axes=axes,
        coords=tuple(tuple(range(n)) for n in shape),
        is_complex=is_complex,
        n_chunk_axes=chunk_present.ndim,
        chunks=chunks,
        kinds=np.zeros(chunks.shape[0], dtype=np.int32),
        real=np.ones((1, int(np.prod(orientations, dtype=np.int64))), dtype=bool),
    )


# ---------------------------------------------------------------------- the canonical set


@functools.lru_cache(maxsize=512)
def _read_row(
    orientations: tuple[int, ...],
    n_filters: int,
    shape: tuple[int, ...],
    turned: tuple[bool, ...],
    exchanged: int,
) -> tuple[NDArray[np.int32], NDArray[np.bool_]]:
    """One row of each table of ``FamilyGrid._reads``, read-only, for a kind of chunks with the
    orientation shape ``shape`` and the rule ``turned``, ``exchanged`` (the
    fields of the same names): each entry left out replaced by the entry it is read from, in the
    order of M-CANON ("Rebuilding an entry left out"). An orientation of a pair of conjugate filters
    that is not kept is replaced by the other one, with a conjugation for the last filter; then the
    Hermitian symmetry of S4 exchanges (l1, l2), with a conjugation."""
    n_blocks = len(orientations) // n_filters
    size = int(np.prod(orientations, dtype=np.int64))
    ell = np.indices(orientations).reshape(n_filters, n_blocks, size)
    exists = (ell < np.array(shape).reshape(n_filters, n_blocks, 1)).all(axis=(0, 1))
    pairs = np.array(turned, dtype=bool).reshape(n_filters, n_blocks)
    kept: list[NDArray[np.int64]] = []
    conjugate = np.zeros(size, dtype=bool)
    lengths = np.array(orientations[:n_blocks], dtype=np.int64)[:, None]
    for of_filter, axes in zip(ell, pairs, strict=True):
        # The orientation left out: in the second half of the first paired axis.
        first = int(np.argmax(axes))
        conjugate = (
            2 * of_filter[first] >= orientations[first] if axes.any() else np.zeros(size, bool)
        )
        turned_too = conjugate[None, :] & axes[:, None]
        kept.append(np.where(turned_too, _half_turn(of_filter, lengths), of_filter))
    if exchanged:
        block = orientations[:n_blocks]
        first, second = (np.ravel_multi_index(tuple(k), block) for k in kept[:2])
        other = first > second if exchanged == 1 else np.ones(size, dtype=bool)
        kept = [np.where(other, kept[1], kept[0]), np.where(other, kept[0], kept[1]), *kept[2:]]
        conjugate = conjugate ^ other
    source = np.ravel_multi_index(tuple(np.concatenate(kept)), orientations)
    own = np.arange(size, dtype=np.int64)
    return (
        read_only(np.where(exists, source, own), np.int32),
        read_only(conjugate & exists, bool),
    )


def _half_turn(ell: NDArray[np.int64], length: NDArray[np.int64]) -> NDArray[np.int64]:
    """The orientation of the conjugate filter along an axis of ``length`` orientations that holds
    each filter and its conjugate: half the axis away (maths.md M-ORIENT-TENSORPROD, "Canonical
    set"), the other one of the two of a 1D block."""
    found: NDArray[np.int64] = (ell + length // 2) % length
    return found


def turned_blocks(wavelet: Sequence[bool], paired: Sequence[bool]) -> tuple[bool, ...]:
    """The blocks whose orientation the conjugate filter of a scale exchanges (maths.md M-CANON,
    "Conjugate orientations"): for a paired scale, one that takes a wavelet scale in some blocks
    (``wavelet``) and whose blocks there all hold each filter and its conjugate (``paired``: a 1D
    block with L = 2, a 2D block with its orientations over [0, 2π)), these blocks; none for any
    other scale."""
    found = tuple(bool(w) for w in wavelet)
    if any(found) and all(p for p, w in zip(paired, found, strict=True) if w):
        return found
    return (False,) * len(found)


def kept_orientations(shape: tuple[int, ...], turned: tuple[bool, ...]) -> tuple[int, ...] | None:
    """The orientations of a filter of the orientation shape ``shape`` that the canonical set
    keeps, flattened in C order, given its :func:`turned_blocks`: those in the first half of the
    first of them, 0 along a 1D block; ``None`` for all."""
    if not any(turned):
        return None
    ell = np.indices(shape).reshape(len(shape), -1)
    first = turned.index(True)
    return tuple(int(i) for i in np.flatnonzero(2 * ell[first] < shape[first]))


def canonical_row(
    wavelet: NDArray[np.bool_],
    L: tuple[int, ...],  # noqa: N803 (maths.md notation)
    paired: tuple[bool, ...],
    exchanged: int,
    auto: bool,
) -> tuple[tuple[int, ...], NDArray[np.bool_], tuple[bool, ...]]:
    """One kind of chunk of the canonical set (maths.md M-CANON, "The set", "Real entries"): its
    orientation shape; for each position of the orientations of its family, flattened in C order,
    whether the entry is real by construction; and its row of ``FamilyGrid.turned``.

    ``wavelet`` ``(n_filters, B)`` says which blocks each filter of the chunk takes at a wavelet
    scale; ``L`` holds the length of the orientation axis of each block, and ``paired`` whether it
    holds each filter and its conjugate (:func:`turned_blocks`). ``exchanged`` is that of
    ``FamilyGrid``; ``auto`` says an auto S1 or S2, real."""
    n_filters = int(wavelet.shape[0])
    full = tuple(L) * n_filters
    size = int(np.prod(full, dtype=np.int64))
    n_o = int(np.prod(L, dtype=np.int64))
    shape = tuple(int(n) for n in np.where(wavelet, np.asarray(L, dtype=np.int64), 1).reshape(-1))
    turned = tuple(t for of_filter in wavelet for t in turned_blocks(of_filter, paired))
    real = np.full(size, auto or not wavelet[-1].any())
    if exchanged == 1:
        # The diagonal: l1 = l2, once each is read at the orientation kept.
        source, _ = _read_row(full, n_filters, shape, turned, 0)
        first, second, _ = np.unravel_index(source, (n_o, n_o, size // n_o**2))
        real = real | (first == second)
    return shape, real & _corner_row(shape, full, None), turned


def canonical_kinds(
    rows: NDArray[np.int32],
    n_filters: int,
    J: tuple[int, ...],  # noqa: N803 (maths.md notation)
    L: tuple[int, ...],  # noqa: N803
    paired: tuple[bool, ...],
) -> dict[str, NDArray[Any]]:
    """The kinds of the chunks ``rows`` of S1 or S2 (``n_filters`` 1), S3 (2) or S4 (3) in the
    canonical set (maths.md M-CANON), as the fields of a :class:`FamilyGrid`: ``kinds``, and one
    row per kind of ``real``, ``shapes``, ``turned`` and ``exchanged``
    (:func:`canonical_row`). ``rows`` holds the two channels, then the scales filter by filter,
    one per block; ``J``, ``L`` and ``paired`` have one entry per block. A kind is a set of blocks
    at a wavelet scale for each filter, with, for S1 and S2, whether the pair is an auto pair,
    and, for S4 at j1 = j2, whether c1 = c2, c1 < c2 or c1 > c2."""
    n_blocks = len(J)
    scales = rows[:, 2:].reshape(-1, n_filters, n_blocks)
    wavelet = scales < np.asarray(J, dtype=np.int32)
    auto = rows[:, 0] == rows[:, 1]
    flag = np.zeros(rows.shape[0], dtype=np.int64)
    if n_filters == 1:
        flag = auto.astype(np.int64)
    elif n_filters == 3:
        same = (scales[:, 0] == scales[:, 1]).all(axis=1)
        flag = np.where(same, np.where(auto, 1, np.where(rows[:, 0] > rows[:, 1], 2, 0)), 0)
    keys = np.concatenate(
        [flag.reshape(-1, 1), wavelet.reshape(-1, n_filters * n_blocks).astype(np.int64)], axis=1
    )
    if keys.shape[0] == 0:
        keys = np.array([[0, *(1,) * (n_filters * n_blocks)]], dtype=np.int64)
        kinds = np.zeros(0, dtype=np.int64)
        distinct = keys
    else:
        distinct, kinds = np.unique(keys, axis=0, return_inverse=True)
    found = [
        canonical_row(
            key[1:].reshape(n_filters, n_blocks).astype(bool),
            L,
            paired,
            int(key[0]) if n_filters == 3 else 0,
            n_filters == 1 and bool(key[0]),
        )
        for key in distinct
    ]
    return {
        "kinds": kinds.reshape(-1).astype(np.int32),
        "real": np.stack([f[1] for f in found]),
        "shapes": np.array([f[0] for f in found], dtype=np.int32),
        "turned": np.array([f[2] for f in found], dtype=bool),
        "exchanged": (distinct[:, 0] * (n_filters == 3)).astype(np.int32),
    }


def _canonical_family(
    name: str,
    axes: tuple[str, ...],
    chunk_shape: tuple[int, ...],
    chunks: NDArray[np.int32],
    J: tuple[int, ...],  # noqa: N803 (maths.md notation)
    L: tuple[int, ...],  # noqa: N803
    paired: tuple[bool, ...],
) -> FamilyGrid:
    """The family ``name``, S1 to S4, in the canonical set (M-CANON), with the chunks ``chunks``
    along the chunk axes of shape ``chunk_shape``: the order c1 > c2 of a cross S4 at j1 = j2
    keeps its chunks, which store nothing. ``J``, ``L`` and ``paired`` have one entry per block,
    one for single-domain data (:func:`canonical_kinds`)."""
    n_filters = N_FILTERS[name]
    tables = canonical_kinds(chunks, n_filters, J, L, paired)
    return FamilyGrid(
        name=name,
        axes=axes,
        coords=tuple(tuple(range(n)) for n in (*chunk_shape, *tuple(L) * n_filters)),
        is_complex=True,
        n_chunk_axes=len(chunk_shape),
        chunks=chunks,
        kinds=tables["kinds"],
        real=tables["real"],
        shapes=tables["shapes"],
        turned=tables["turned"],
        exchanged=tables["exchanged"],
    )


def grids_single_domain(plan: STPlanSingleDomain) -> tuple[FamilyGrid, ...]:
    """The layout of the statistics without normalisation (maths.md M-MOM, M-S1 to M-S4,
    M-CHAN, OP-3, M-LOWPASS): what the scattering loop computes, from the plan alone, by chunks.
    The statistics are the canonical set (M-CANON; :func:`canonical_kinds`): the kinds of the
    chunks say which entries are stored, which are read from another one, and which are real: mean,
    var, the auto S1 and S2, the diagonal of S4 (c1 = c2, j1 = j2, l1 = l2) and every entry whose
    last filter is at the low-pass scale J, whose orientation axes have size 1."""
    nc = plan.n_channels
    n_scales = len(plan.scales)
    pairs = plan.pairs
    computed_12 = {(c, c) for c in pairs.auto} | set(pairs.cross)
    first = np.array(
        [[(c1, c2) in computed_12 for c2 in range(nc)] for c1 in range(nc)], dtype=bool
    ).reshape(nc, nc)
    ordered = np.array(
        [[(c1, c2) in pairs.ordered for c2 in range(nc)] for c1 in range(nc)], dtype=bool
    ).reshape(nc, nc)
    js = range(n_scales)
    scales = np.array([j in plan.first_layer for j in js], dtype=bool)
    s3 = np.array([[(j2, j3) in plan.s3 for j3 in js] for j2 in js], dtype=bool)
    s4 = np.array(
        [[[(j1, j2, j3) in plan.s4 for j3 in js] for j2 in js] for j1 in js], dtype=bool
    ).reshape(n_scales, n_scales, n_scales)

    def moments(name: str) -> FamilyGrid:
        return _family(name, ("c",), np.ones(nc, dtype=bool), (), False)

    def family(name: str, axes: tuple[str, ...], present: NDArray[np.bool_]) -> FamilyGrid:
        chunks = np.argwhere(present).astype(np.int32)
        blocks = (plan.J,), (plan.L,), (plan.paired,)
        return _canonical_family(name, axes, present.shape, chunks, *blocks)

    s12 = first[:, :, None] & scales
    # The spectrum has the channel pairs of S1 and S2: one matrix for both (decision on #148).
    spectrum = () if plan.spectrum is None else (spectrum_grid(plan.spectrum.n_bins, first),)
    return (
        moments("mean"),
        moments("var"),
        family("S1", ("c1", "c2", "j", "l"), s12),
        family("S2", ("c1", "c2", "j", "l"), s12),
        family("S3", ("c1", "c2", "j2", "j3", "l2", "l3"), ordered[:, :, None, None] & s3),
        family(
            "S4",
            ("c1", "c2", "j1", "j2", "j3", "l1", "l2", "l3"),
            ordered[:, :, None, None, None] & s4,
        ),
        *spectrum,
    )


PS_AXES = ("c1", "c2", "bin")
"""The axes of the power spectrum (task T4.4; decision of the maintainer on #151: the axis of
the bins is named ``bin``, to be thought again with the notation, W5, #71)."""


def spectrum_grid(n_bins: int, pairs: NDArray[np.bool_]) -> FamilyGrid:
    """The family ``"PS"`` of the power spectrum with ``n_bins`` bins (maths.md §1.9, "Channel
    pairs and layout"; M-CHAN): one chunk per True of ``pairs`` ``(Nc, Nc)``, the pairs c1 ≤ c2
    of ``cross_matrix``, holding the dense array of its bins; one kind, every entry real (one
    float), as the auto S1 and S2, the full grid complex with an imaginary part 0."""
    return _family("PS", PS_AXES, pairs, (n_bins,), True)


def auto_scales_single_domain(plan: STPlanSingleDomain) -> NDArray[np.bool_]:
    """``(Nc, J)``, or ``(Nc, J + 1)`` with the low-pass scale: where the auto S2 exists, so where
    the normalisation scale sigma_c(j, l) of
    M-NORM is defined: the channels with auto statistics, at the scales whose S2 is computed."""
    present = np.array(
        [
            [c in plan.pairs.auto and j in plan.first_layer for j in plan.scales]
            for c in range(plan.n_channels)
        ],
        dtype=bool,
    ).reshape(plan.n_channels, len(plan.scales))
    present.flags.writeable = False
    return present


# ---------------------------------------------------------------------- tensor products


def block_axes_tensor_prod(prefix: str, n_blocks: int) -> tuple[str, ...]:
    """The names of the axes of one multi-index of a tensor product, one per block:
    ``j[0]``, ``j[1]`` … for ``prefix`` ``"j"``. Internal: naming the blocks is LF44, and
    ``select`` does not take these axes."""
    return tuple(f"{prefix}[{a}]" for a in range(n_blocks))


def _product_rows_tensor_prod(
    pairs: Sequence[tuple[int, int]],
    per_block: Sequence[Sequence[tuple[int, ...]]],
    absent: Collection[tuple[tuple[int, ...], ...]] = (),
) -> NDArray[np.int32]:
    """``(n, 2 + k · B)``: the channel pairs crossed with the Cartesian product of the index
    sets of the blocks (M-IDX-TENSORPROD), each a tuple of k scales, but the scales of
    ``absent``, the means that are not computed, each a tuple of k multi-indices;
    the scales of a chunk are written filter by filter, each with one axis per block. One row
    per chunk: never a table the size of the full grid."""
    n_blocks = len(per_block)
    k = len(per_block[0][0]) if per_block and per_block[0] else 0
    sizes = tuple(len(scales) for scales in per_block)
    # The chunks in the order of itertools.product(*per_block), the last block fastest: (n, k, B).
    index = np.indices(sizes).reshape(n_blocks, -1)
    tables = [np.array(scales, dtype=np.int64).reshape(len(scales), k) for scales in per_block]
    combos = np.stack([table[i] for table, i in zip(tables, index, strict=True)], axis=2)
    # The chunks of ``absent``, found by the position of their tuple of k scales in each block
    # (an index set: each tuple once); -1 where the block has no such tuple.
    positions = [{tuple(scale): i for i, scale in enumerate(scales)} for scales in per_block]
    where = (
        [positions[a].get(tuple(multi[a] for multi in key), -1) for a in range(n_blocks)]
        for key in absent
    )
    dropped = [np.ravel_multi_index(found, sizes) for found in where if min(found) >= 0]
    keep = ~np.isin(np.arange(combos.shape[0]), np.asarray(dropped, dtype=np.int64))
    scales = combos.reshape(combos.shape[0], k * n_blocks)[keep]
    rows = [
        np.concatenate([np.tile(np.array([c1, c2], dtype=np.int64), (len(scales), 1)), scales], 1)
        for c1, c2 in pairs
    ]
    found_rows = np.concatenate(rows) if rows else np.zeros((0, 2 + k * n_blocks), np.int64)
    return found_rows.astype(np.int32).reshape(-1, 2 + k * n_blocks)


def grids_tensor_prod(plan: STPlanTensorProd) -> tuple[FamilyGrid, ...]:
    """The layout of the statistics of a tensor product without normalisation (maths.md
    M-S-TENSORPROD, M-IDX-TENSORPROD, M-LP, M-CHAN), from the plan alone, by chunks (reference,
    §10.5.4; task T3.6): the chunks are the channel pairs crossed with the Cartesian product of the
    index sets of the blocks, never read from an array the size of the full grid.

    The axes are those of STL's full grid (M-S-TENSORPROD), with one scale and one orientation axis
    per block: ``(c1, c2, j[0] … , l[0] …)`` for S1 and S2, ``(c1, c2, j2[0] …, j3[0] …, l2[0] …,
    l3[0] …)`` for S3, and likewise ``j1``, ``j2``, ``j3``, ``l1``, ``l2``, ``l3`` for S4. A filter
    at the low-pass scale of a block holds orientation 0 only along that block (M-LOWPASS). The
    means with no valid pixel have no chunk
    (``STPlanTensorProd.empty_scales``, ``empty_s3_pairs``, ``empty_s4_triples``; M-MEAN, OP-3), nor
    have those with a single one (``one_pixel``; M-COV, "The window"): NaN in the full grid, as on
    single-domain data.

    The statistics are the canonical set (M-CANON, "Tensor products"; :func:`canonical_kinds`), as
    on 1D and 2D data: S4 at j1 = j2 keeps l1 ≤ l2, in the order of the grid, of an auto term and
    the order c1 < c2 of a cross pair; a scale whose blocks at a wavelet scale are all 1D blocks
    with L_a = 2 or 2D blocks with their orientations over [0, 2π) (M-ORIENT-TENSORPROD) keeps one
    of two conjugate orientations; real entries are mean, var, the auto S1
    and S2, the diagonal of S4 and every entry whose last filter is the low-pass filter in every
    block."""
    nc, n_blocks = plan.n_channels, plan.n_blocks
    pairs = plan.pairs
    pairs_12 = sorted({(c, c) for c in pairs.auto} | set(pairs.cross))
    # The spectrum has the channel pairs of S1 and S2, as on single-domain data.
    first = np.array([[(c1, c2) in pairs_12 for c2 in range(nc)] for c1 in range(nc)], dtype=bool)
    channels = np.ones(nc, dtype=bool)

    def moments(name: str) -> FamilyGrid:
        return _family(name, ("c",), channels, (), False)

    def family(name: str, scales: tuple[str, ...], rows: NDArray[np.int32]) -> FamilyGrid:
        orientations = tuple(p.replace("j", "l") for p in scales)
        names = [n for p in (*scales, *orientations) for n in block_axes_tensor_prod(p, n_blocks)]
        shape = (nc, nc, *tuple(plan.n_scales) * len(scales))
        return _canonical_family(
            name, ("c1", "c2", *names), shape, rows, plan.J, plan.orientations, plan.paired
        )

    rows_12 = _product_rows_tensor_prod(
        pairs_12, [[(j,) for j in js] for js in plan.first_layer], plan._left_out("S1")
    )
    rows_3 = _product_rows_tensor_prod(pairs.ordered, plan.s3, plan._left_out("S3"))
    rows_4 = _product_rows_tensor_prod(pairs.ordered, plan.s4, plan._left_out("S4"))
    return (
        moments("mean"),
        moments("var"),
        family("S1", ("j",), rows_12),
        family("S2", ("j",), rows_12),
        family("S3", ("j2", "j3"), rows_3),
        family("S4", ("j1", "j2", "j3"), rows_4),
        *(
            ()
            if plan.spectrum is None
            else (spectrum_grid_tensor_prod(plan.spectrum.shape, first),)
        ),
    )


def spectrum_grid_tensor_prod(shape: tuple[int, ...], pairs: NDArray[np.bool_]) -> FamilyGrid:
    """The family ``"PS"`` of the power spectrum of a tensor product (maths.md M-PS-TENSORPROD,
    "Shape and pairs"): as :func:`spectrum_grid`, with one bin axis per block, of the numbers of
    bins ``shape``: a chunk holds the dense array of the joint bins of its channel pair."""
    axes = ("c1", "c2", *block_axes_tensor_prod("bin", len(shape)))
    return _family("PS", axes, pairs, shape, True)


def auto_scales_tensor_prod(plan: STPlanTensorProd) -> NDArray[np.bool_]:
    """``(Nc, J'_0, …, J'_{B-1})``: where the normalisation scale sigma_c(j, l) of M-NORM-TENSORPROD
    is defined: the channels with auto statistics, at every scale whose S1 and S2 are computed,
    the low-pass scales included, as :func:`auto_scales_single_domain`. Its size is that of the
    channels and the scales, not of the full grid."""
    auto = np.isin(np.arange(plan.n_channels), plan.pairs.auto)
    absent = plan._left_out("S1")
    scales = np.array(
        [(s,) not in absent for s in itertools.product(*(range(n) for n in plan.n_scales))],
        dtype=bool,
    ).reshape(plan.n_scales)
    present = np.array(auto.reshape(-1, *(1,) * plan.n_blocks) & scales)
    present.flags.writeable = False
    return present
