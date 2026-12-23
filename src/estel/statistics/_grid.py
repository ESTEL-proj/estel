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
* ``PS``: ``(c1, c2, bin)``, the 2D power spectrum (maths.md §1.9), when the plan has it: one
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
one axis per block, ``j[0]``, ``j[1]`` … (maths.md M-S-TENSORPROD); ``select`` takes the channels
only, naming the blocks being LF44.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ..data._static import digest, read_only

if TYPE_CHECKING:
    from ..scattering._plan import STPlanSingleDomain, STPlanTensorProd

FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4", "PS")
"""The families of ESTEL 1.0.0, in STL's order (``to_flatten``, M-FLAT): PS last, held only when
the plan has the power spectrum (maths.md §1.9; task T4.4)."""

REAL_PART_ONLY = ("S1", "S2", "PS")
"""The families whose imaginary part ``to_vector`` drops in the form of M-FLAT, as STL's
``to_flatten`` (OP-37): that of reduced statistics, and of the statistics that are not the
canonical set (M-CANON, "The vector")."""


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
    of ``J`` wavelet scales and ``L`` orientations: L_a, or 1 along a block taken at its
    low-pass scale J_a, which has orientation 0 only (maths.md M-LOWPASS). The chunks of S1 and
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
    source: NDArray[np.int32] | None = None
    """``(n_kinds, n_orientations)``: for each kind of chunk and each of its entries, the entry
    (among the orientations flattened in C order) whose floats hold its value: itself for an entry
    that the chunk stores, another one for an entry that the canonical set leaves out (maths.md
    M-CANON, "Rebuilding an entry left out"). ``None`` when every chunk stores every entry it
    holds. Read-only."""
    conjugate: NDArray[np.bool_] | None = None
    """``(n_kinds, n_orientations)``: whether the entry is the conjugate of its :attr:`source`, and
    not its copy; ``None`` with :attr:`source`. Read-only."""
    mirrored: NDArray[np.bool_] | None = None
    """``(n_kinds,)``: whether the chunks of the kind store nothing, their :attr:`source` being
    entries of the chunk with the two channels exchanged (the order c1 > c2 of a cross S4 at
    j1 = j2, M-CANON); ``None`` with :attr:`source`. Read-only."""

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

    def _set_sources(self, n_kinds: int) -> None:
        """:attr:`source`, :attr:`conjugate` and :attr:`mirrored`, checked and read-only: all three
        or none, ``None`` when every chunk stores every entry it holds."""
        given = (self.source, self.conjugate, self.mirrored)
        if all(table is None for table in given):
            return
        n_o = self.n_orientations
        own = np.arange(n_o, dtype=np.int32)
        exists = self.exists
        source = np.broadcast_to(own, (n_kinds, n_o))
        if self.source is not None:
            source = np.asarray(self.source, dtype=np.int32).reshape(n_kinds, n_o)
        conjugate = np.zeros((n_kinds, n_o), dtype=bool)
        if self.conjugate is not None:
            conjugate = np.asarray(self.conjugate, dtype=bool).reshape(n_kinds, n_o)
        mirrored = np.zeros(n_kinds, dtype=bool)
        if self.mirrored is not None:
            mirrored = np.asarray(self.mirrored, dtype=bool).reshape(n_kinds)
        # Outside the orientations of a kind, nothing is read.
        source = np.where(exists, source, own)
        conjugate = conjugate & exists
        inside = bool(((source >= 0) & (source < n_o)).all())
        own_kinds = ~mirrored
        stored = source == own
        again = np.take_along_axis(source, np.clip(source, 0, n_o - 1), axis=1)
        if (
            not inside
            or not np.take_along_axis(exists, source, axis=1)[exists].all()
            or (again != source)[own_kinds].any()
            or (conjugate & stored)[own_kinds].any()
            or self.partial is not None
        ):
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the method called, "
                f"J, L and cross_matrix. {self.name}: an entry left out of the canonical set is "
                "read from an entry that its chunk does not store."
            )
        channels = self.axes[:2] == ("c1", "c2") and self.n_chunk_axes >= 2
        if mirrored.any() and not (channels and self.coords[0] == self.coords[1]):
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the method called, "
                f"J, L and cross_matrix. {self.name}: chunks read from the other channel order "
                "need both channel axes, whole."
            )
        if not mirrored.any() and stored.all() and not conjugate.any():
            source_, conjugate_, mirrored_ = None, None, None
        else:
            source_ = read_only(source, np.int32)
            conjugate_ = read_only(conjugate, bool)
            mirrored_ = read_only(mirrored, bool)
        object.__setattr__(self, "source", source_)
        object.__setattr__(self, "conjugate", conjugate_)
        object.__setattr__(self, "mirrored", mirrored_)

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
        if self.shapes is None and self.source is None:
            counts: NDArray[np.int64] = self.n_orientations + np.count_nonzero(~self.real, axis=1)
            return counts.astype(np.int64)
        stored = self.stored
        found: NDArray[np.int64] = np.asarray(
            np.count_nonzero(stored, axis=1) + np.count_nonzero(stored & ~self.real, axis=1),
            dtype=np.int64,
        )
        return found

    @property
    def stored(self) -> NDArray[np.bool_]:
        """``(n_kinds, n_orientations)``: the entries whose floats the chunks of each kind hold:
        those of :attr:`exists`, but the entries read from another one (:attr:`source`; maths.md
        M-CANON)."""
        exists = self.exists
        if self.source is None or self.mirrored is None:
            return exists
        own = np.arange(self.n_orientations, dtype=np.int32)
        found: NDArray[np.bool_] = exists & (self.source == own) & ~self.mirrored[:, None]
        return found

    def stored_in(self, shape: tuple[int, ...]) -> NDArray[np.bool_]:
        """``(n_kinds, prod(shape))``: :attr:`stored` at the orientations of the corner ``shape``,
        in its C order."""
        stored = self.stored
        if shape == self.orientations:
            return stored
        found: NDArray[np.bool_] = stored[:, corner(shape, self.orientations, self.partial)]
        return found

    def reads_in(
        self, shape: tuple[int, ...]
    ) -> tuple[NDArray[np.int64], NDArray[np.bool_]] | None:
        """:attr:`source` and :attr:`conjugate` at the orientations of the corner ``shape``, each
        ``(n_kinds, prod(shape))``, the sources as positions in the C order of the corner; ``None``
        when every chunk stores every entry it holds."""
        if self.source is None or self.conjugate is None:
            return None
        at = corner(shape, self.orientations, self.partial)
        # The position in the corner of each source, which is in it.
        order = np.argsort(at, kind="stable")
        position = order[np.searchsorted(at[order], self.source[:, at])].astype(np.int64)
        return position, self.conjugate[:, at]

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
            None if self.source is None else digest(self.source),
            None if self.conjugate is None else digest(self.conjugate),
            None if self.mirrored is None else digest(self.mirrored),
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
    kind_of: Any,
    real: NDArray[np.bool_],
    shapes: NDArray[np.int32] | None = None,
) -> FamilyGrid:
    """The family ``name`` with a chunk at every True of ``chunk_present``, whose kind
    ``kind_of(chunks)`` gives (a row of ``real``, and of ``shapes``)."""
    chunks = np.argwhere(chunk_present).astype(np.int32)
    shape = (*chunk_present.shape, *orientations)
    return FamilyGrid(
        name=name,
        axes=axes,
        coords=tuple(tuple(range(n)) for n in shape),
        is_complex=is_complex,
        n_chunk_axes=chunk_present.ndim,
        chunks=chunks,
        kinds=np.asarray(kind_of(chunks), dtype=np.int32).reshape(-1),
        real=real,
        shapes=shapes,
    )


# ---------------------------------------------------------------------- the canonical set


def canonical_rows(
    wavelet: NDArray[np.bool_],
    L: tuple[int, ...],  # noqa: N803 (maths.md notation)
    paired: tuple[bool, ...],
    hermitian: int,
    auto: bool,
) -> tuple[tuple[int, ...], NDArray[np.bool_], NDArray[np.int64], NDArray[np.bool_]]:
    """The entries of one kind of chunk in the canonical set (maths.md M-CANON, "The set",
    "Rebuilding an entry left out", "Real entries"): its orientation shape, and, for each
    position of the orientations of its family, flattened in C order, whether the entry is real by
    construction, the entry whose floats hold its value, and whether it is its conjugate
    (``FamilyGrid.real``, ``source``, ``conjugate``).

    ``wavelet`` ``(n_filters, B)`` says which blocks each filter of the chunk takes at a wavelet
    scale; ``L`` holds the orientations of each block, and ``paired`` whether its two orientations
    are a filter and its conjugate (a 1D block with L = 2). ``hermitian`` is 1 for an auto S4 at
    j1 = j2, which keeps l1 ≤ l2 in the order of the grid, 2 for the order c1 > c2 of a cross S4
    at j1 = j2, read whole from the chunk of the other order, 0 for any other chunk; ``auto`` says
    an auto S1 or S2, real. The rules, in the order of M-CANON: an orientation of a pair of
    conjugate filters is replaced by the one with l_a = 0 in the first block at a wavelet scale,
    with a conjugation for the last filter; then the Hermitian symmetry of S4."""
    n_filters, n_blocks = (int(n) for n in wavelet.shape)
    full = tuple(L) * n_filters
    size = int(np.prod(full, dtype=np.int64))
    ell = np.indices(full).reshape(n_filters, n_blocks, size)
    sizes = np.where(wavelet, np.asarray(L, dtype=np.int64), 1)
    exists = (ell < sizes[:, :, None]).all(axis=(0, 1))
    kept: list[NDArray[np.int64]] = []
    other = np.zeros(size, dtype=bool)
    for f in range(n_filters):
        blocks = [a for a in range(n_blocks) if wavelet[f, a]]
        other = np.zeros(size, dtype=bool)
        if blocks and all(paired[a] for a in blocks):
            other = ell[f, blocks[0]] == 1
        turned = other[None, :] & wavelet[f][:, None]
        kept.append(np.where(turned, 1 - ell[f], ell[f]))
    conjugate = other  # that of the last filter
    real = np.full(size, auto or not wavelet[-1].any())
    if hermitian:
        first = np.ravel_multi_index(tuple(kept[0]), tuple(L))
        second = np.ravel_multi_index(tuple(kept[1]), tuple(L))
        swap = first > second if hermitian == 1 else np.ones(size, dtype=bool)
        kept = [np.where(swap, kept[1], kept[0]), np.where(swap, kept[0], kept[1]), *kept[2:]]
        conjugate = conjugate ^ swap
        if hermitian == 1:
            real = real | (first == second)
    source = np.ravel_multi_index(tuple(np.concatenate(kept)), full)
    own = np.arange(size, dtype=np.int64)
    return (
        tuple(int(n) for n in sizes.reshape(-1)),
        real & exists,
        np.where(exists, source, own).astype(np.int64),
        conjugate & ~real & exists,
    )


def canonical_kinds(
    rows: NDArray[np.int32],
    n_filters: int,
    J: tuple[int, ...],  # noqa: N803 (maths.md notation)
    L: tuple[int, ...],  # noqa: N803
    paired: tuple[bool, ...],
) -> dict[str, NDArray[Any]]:
    """The kinds of the chunks ``rows`` of S1 or S2 (``n_filters`` 1), S3 (2) or S4 (3) in the
    canonical set (maths.md M-CANON), as the fields of a :class:`FamilyGrid`: ``kinds``, and one
    row per kind of ``real``, ``shapes``, ``source``, ``conjugate`` and ``mirrored``
    (:func:`canonical_rows`). ``rows`` holds the two channels, then the scales filter by filter,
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
        canonical_rows(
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
        "source": np.stack([f[2] for f in found]).astype(np.int32),
        "conjugate": np.stack([f[3] for f in found]),
        "mirrored": (distinct[:, 0] == 2) & (n_filters == 3),
    }


def _canonical_family_single_domain(
    name: str,
    axes: tuple[str, ...],
    chunk_present: NDArray[np.bool_],
    n_filters: int,
    plan: STPlanSingleDomain,
) -> FamilyGrid:
    """The family ``name``, S1 to S4, of single-domain data in the canonical set (M-CANON), with
    a chunk at every True of ``chunk_present``: the order c1 > c2 of a cross S4 at j1 = j2 keeps
    its chunks, which store nothing."""
    chunks = np.argwhere(chunk_present).astype(np.int32)
    shape = (*chunk_present.shape, *(plan.L,) * n_filters)
    tables = canonical_kinds(chunks, n_filters, (plan.J,), (plan.L,), (plan.paired,))
    return FamilyGrid(
        name=name,
        axes=axes,
        coords=tuple(tuple(range(n)) for n in shape),
        is_complex=True,
        n_chunk_axes=chunk_present.ndim,
        chunks=chunks,
        kinds=tables["kinds"],
        real=tables["real"],
        shapes=tables["shapes"],
        source=tables["source"],
        conjugate=tables["conjugate"],
        mirrored=tables["mirrored"],
    )


def grids_single_domain(plan: STPlanSingleDomain) -> tuple[FamilyGrid, ...]:
    """The layout of the statistics without normalisation (maths.md M-MOM, M-S1 to M-S4,
    M-CHAN, OP-3, M-LOWPASS): what the scattering loop computes, from the plan alone, by chunks.
    Real entries are mean, var, the auto S1 and S2, and the diagonal of S4 (c1 = c2, j1 = j2,
    l1 = l2): two kinds of chunks in S1, S2 and S4, auto (or diagonal) and cross; as many again
    for each number of filters at the low-pass scale J, whose orientation axes have size 1: the
    last one, the last two, or all three, since j1 ≤ j2 ≤ j3 ≤ J.

    On 1D and 2D data (``plan._canonical``) the statistics are the canonical set (M-CANON;
    :func:`canonical_kinds`): the same chunks, whose kinds say which entries are stored, which
    are read from another one, and which are real, those whose last filter is at J included."""
    nc, L = plan.n_channels, plan.L  # noqa: N806
    n_scales, lowpass = len(plan.scales), plan.J  # the scale J, beyond the axes without it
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
    l1, l2 = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    diagonal = np.broadcast_to((l1 == l2)[:, :, None], (L, L, L)).reshape(-1)

    def kinds_of(
        n_filters: int, *real: NDArray[np.bool_]
    ) -> tuple[NDArray[np.bool_], NDArray[np.int32] | None]:
        """The kinds of a family of ``n_filters`` orientation axes whose chunks have the real
        entries ``real``, one row each: as many for each number n of filters at J, in the order
        of n, with their orientation shapes (``None`` without the low-pass scale)."""
        if not plan.has_lowpass:
            return np.stack(real), None
        shapes = [(L,) * (n_filters - n) + (1,) * n for n in range(n_filters + 1) for _ in real]
        return np.stack(real * (n_filters + 1)), np.array(shapes, dtype=np.int32)

    def at_lowpass(chunks: NDArray[np.int32]) -> NDArray[np.int64]:
        """The number of filters at J of each chunk, from its scales, its columns after the two
        channels."""
        return np.asarray(np.count_nonzero(chunks[:, 2:] == lowpass, axis=1), dtype=np.int64)

    def cross(chunks: NDArray[np.int32]) -> NDArray[np.int64]:
        return np.asarray(2 * at_lowpass(chunks) + (chunks[:, 0] != chunks[:, 1]), dtype=np.int64)

    def off_diagonal(chunks: NDArray[np.int32]) -> NDArray[np.int64]:
        diagonal = (chunks[:, 0] == chunks[:, 1]) & (chunks[:, 2] == chunks[:, 3])
        return np.asarray(2 * at_lowpass(chunks) + ~diagonal, dtype=np.int64)

    def single(chunks: NDArray[np.int32]) -> NDArray[np.int64]:
        return np.zeros(chunks.shape[0], dtype=np.int64)

    real_12, shapes_12 = kinds_of(1, np.ones(L, dtype=bool), np.zeros(L, dtype=bool))
    real_3, shapes_3 = kinds_of(2, np.zeros(L * L, dtype=bool))
    real_4, shapes_4 = kinds_of(3, diagonal, np.zeros(L**3, dtype=bool))

    channels = np.ones(nc, dtype=bool)
    s12 = first[:, :, None] & scales
    # The spectrum has the channel pairs of S1 and S2: one matrix for both (decision on #148).
    spectrum = () if plan.spectrum is None else (spectrum_grid(plan.spectrum.n_bins, first),)
    if plan._canonical:
        # The canonical set (M-CANON): the entries left out are read from those kept.
        present = {
            "S1": (("c1", "c2", "j", "l"), s12, 1),
            "S2": (("c1", "c2", "j", "l"), s12, 1),
            "S3": (("c1", "c2", "j2", "j3", "l2", "l3"), ordered[:, :, None, None] & s3, 2),
            "S4": (
                ("c1", "c2", "j1", "j2", "j3", "l1", "l2", "l3"),
                ordered[:, :, None, None, None] & s4,
                3,
            ),
        }
        return (
            _family("mean", ("c",), channels, (), False, single, np.ones((1, 1), dtype=bool)),
            _family("var", ("c",), channels, (), False, single, np.ones((1, 1), dtype=bool)),
            *(
                _canonical_family_single_domain(name, axes, chunks, n_filters, plan)
                for name, (axes, chunks, n_filters) in present.items()
            ),
            *spectrum,
        )
    return (
        _family("mean", ("c",), channels, (), False, single, np.ones((1, 1), dtype=bool)),
        _family("var", ("c",), channels, (), False, single, np.ones((1, 1), dtype=bool)),
        _family("S1", ("c1", "c2", "j", "l"), s12, (L,), True, cross, real_12, shapes_12),
        _family("S2", ("c1", "c2", "j", "l"), s12, (L,), True, cross, real_12, shapes_12),
        _family(
            "S3",
            ("c1", "c2", "j2", "j3", "l2", "l3"),
            ordered[:, :, None, None] & s3,
            (L, L),
            True,
            at_lowpass,
            real_3,
            shapes_3,
        ),
        _family(
            "S4",
            ("c1", "c2", "j1", "j2", "j3", "l1", "l2", "l3"),
            ordered[:, :, None, None, None] & s4,
            (L, L, L),
            True,
            off_diagonal,
            real_4,
            shapes_4,
        ),
        *spectrum,
    )


PS_AXES = ("c1", "c2", "bin")
"""The axes of the power spectrum (task T4.4; decision of the maintainer on #151: the axis of
the bins is named ``bin``, to be thought again with the notation, W5, #71)."""


def spectrum_grid(n_bins: int, pairs: NDArray[np.bool_]) -> FamilyGrid:
    """The family ``"PS"`` of the 2D power spectrum with ``n_bins`` bins (maths.md §1.9, "Channel
    pairs and layout"; M-CHAN): one chunk per True of ``pairs`` ``(Nc, Nc)``, the pairs c1 ≤ c2
    of ``cross_matrix``, holding the dense array of its bins; one kind, every entry real (one
    float), as the auto S1 and S2, the full grid complex with an imaginary part 0."""
    return _family(
        "PS",
        PS_AXES,
        pairs,
        (n_bins,),
        True,
        lambda chunks: np.zeros(chunks.shape[0], dtype=np.int64),
        np.ones((1, n_bins), dtype=bool),
    )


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


def _from_rows_tensor_prod(
    name: str,
    axes: tuple[str, ...],
    chunk_shape: tuple[int, ...],
    orientations: tuple[int, ...],
    chunks: NDArray[np.int32],
    kinds: NDArray[np.int64],
    real: NDArray[np.bool_],
    shapes: NDArray[np.int32] | None = None,
) -> FamilyGrid:
    shape = (*chunk_shape, *orientations)
    return FamilyGrid(
        name=name,
        axes=axes,
        coords=tuple(tuple(range(n)) for n in shape),
        is_complex=True,
        n_chunk_axes=len(chunk_shape),
        chunks=chunks,
        kinds=kinds.astype(np.int32),
        real=real,
        shapes=shapes,
    )


def grids_tensor_prod(plan: STPlanTensorProd) -> tuple[FamilyGrid, ...]:
    """The layout of the statistics of a tensor product without normalisation (maths.md
    M-S-TENSORPROD, M-IDX-TENSORPROD, M-LP, M-CHAN), from the plan alone, by chunks (reference,
    §10.5.4; task T3.6): the chunks are the channel pairs crossed with the Cartesian product of the
    index sets of the blocks, never read from an array the size of the full grid.

    The axes are those of STL's full grid (M-S-TENSORPROD), with one scale and one orientation axis
    per block: ``(c1, c2, j[0] … , l[0] …)`` for S1 and S2, ``(c1, c2, j2[0] …, j3[0] …, l2[0] …,
    l3[0] …)`` for S3, and likewise ``j1``, ``j2``, ``j3``, ``l1``, ``l2``, ``l3`` for S4. A chunk
    of S1 or S2 at a scale with the low-pass filter of a block holds orientation 0 only along
    that block (M-LP). Real entries are mean, var, the auto S1 and S2, and the diagonal of S4
    (c1 = c2, j1 = j2, l1 = l2 in every block). The means with no valid pixel have no chunk
    (``STPlanTensorProd.empty_scales``, ``empty_s3_pairs``, ``empty_s4_triples``; M-MEAN, OP-3), nor
    have those with a single one (``one_pixel``; M-COV, "The window"): NaN in the full grid, as on
    single-domain data."""
    nc, n_blocks = plan.n_channels, plan.n_blocks
    J, L = plan.J, plan.L  # noqa: N806
    n_o = int(np.prod(L, dtype=np.int64))
    pairs = plan.pairs
    pairs_12 = sorted({(c, c) for c in pairs.auto} | set(pairs.cross))
    channels = np.arange(nc, dtype=np.int32).reshape(nc, 1)
    single = np.zeros(nc, dtype=np.int64)

    def moments(name: str) -> FamilyGrid:
        return FamilyGrid(
            name=name,
            axes=("c",),
            coords=(tuple(range(nc)),),
            is_complex=False,
            n_chunk_axes=1,
            chunks=channels,
            kinds=single.astype(np.int32),
            real=np.ones((1, 1), dtype=bool),
        )

    # S1 and S2: two kinds (auto, cross) per orientation shape.
    rows_12 = _product_rows_tensor_prod(
        pairs_12,
        [[(j,) for j in js] for js in plan.first_layer],
        plan._left_out("S1"),
    )
    scale_12 = rows_12[:, 2:]
    chunk_shapes = np.array(
        [plan.orientations_at(tuple(int(j) for j in row)) for row in scale_12], dtype=np.int32
    ).reshape(-1, n_blocks)
    cross = (rows_12[:, 0] != rows_12[:, 1]).astype(np.int32)
    keys = np.concatenate([cross[:, None], chunk_shapes], axis=1)
    distinct, kinds_12 = np.unique(keys, axis=0, return_inverse=True)
    shapes_12 = distinct[:, 1:].astype(np.int32)
    real_12 = _corners(shapes_12, L) & (distinct[:, :1] == 0)
    axes_12 = (
        "c1",
        "c2",
        *block_axes_tensor_prod("j", n_blocks),
        *block_axes_tensor_prod("l", n_blocks),
    )
    shape_12 = (nc, nc, *plan.n_scales)

    def kinds_by_shape(
        rows: NDArray[np.int32], n_filters: int, flags: NDArray[np.int32]
    ) -> tuple[NDArray[np.int64], NDArray[np.int32], NDArray[np.int32]]:
        """The kind of each chunk, from ``flags`` (0 or 1 per chunk) and the orientation shape of
        its ``n_filters`` filters (L_a, or 1 along a block at its low-pass scale, M-LOWPASS);
        the distinct keys, ``(flag, *shape)``, sorted. One kind of the full shape when there is
        no chunk."""
        scales = rows[:, 2:].reshape(-1, n_filters, n_blocks)
        shapes = np.where(scales == np.asarray(J, dtype=np.int32), 1, np.asarray(L, dtype=np.int32))
        keys = np.concatenate([flags.reshape(-1, 1), shapes.reshape(-1, n_filters * n_blocks)], 1)
        if keys.shape[0] == 0:
            keys = np.array([[0, *(tuple(L) * n_filters)]], dtype=np.int32)
            return np.zeros(0, dtype=np.int64), keys[:, :1], keys[:, 1:]
        distinct, inverse = np.unique(keys, axis=0, return_inverse=True)
        return inverse.reshape(-1).astype(np.int64), distinct[:, :1], distinct[:, 1:]

    # S3: every entry complex; one kind per orientation shape (M-LOWPASS).
    rows_3 = _product_rows_tensor_prod(pairs.ordered, plan.s3, plan._left_out("S3"))
    kinds_3, _, shapes_3 = kinds_by_shape(rows_3, 2, np.zeros(rows_3.shape[0], dtype=np.int32))
    axes_3 = (
        "c1",
        "c2",
        *(name for p in ("j2", "j3") for name in block_axes_tensor_prod(p, n_blocks)),
        *(name for p in ("l2", "l3") for name in block_axes_tensor_prod(p, n_blocks)),
    )

    # S4: the diagonal kind (c1 = c2, j1 = j2), real where l1 = l2 in every block, and the rest,
    # each per orientation shape.
    rows_4 = _product_rows_tensor_prod(pairs.ordered, plan.s4, plan._left_out("S4"))
    j1, j2 = rows_4[:, 2 : 2 + n_blocks], rows_4[:, 2 + n_blocks : 2 + 2 * n_blocks]
    off_diagonal = ~((rows_4[:, 0] == rows_4[:, 1]) & (j1 == j2).all(axis=1))
    kinds_4, flags_4, shapes_4 = kinds_by_shape(rows_4, 3, off_diagonal.astype(np.int32))
    l1, l2 = np.meshgrid(np.arange(n_o), np.arange(n_o), indexing="ij")
    diagonal = np.broadcast_to((l1 == l2)[:, :, None], (n_o, n_o, n_o)).reshape(-1)
    real_4 = _corners(shapes_4, (*L, *L, *L)) & diagonal[None, :] & (flags_4 == 0)
    axes_4 = (
        "c1",
        "c2",
        *(name for p in ("j1", "j2", "j3") for name in block_axes_tensor_prod(p, n_blocks)),
        *(name for p in ("l1", "l2", "l3") for name in block_axes_tensor_prod(p, n_blocks)),
    )
    return (
        moments("mean"),
        moments("var"),
        *(
            _from_rows_tensor_prod(
                name,
                axes_12,
                shape_12,
                L,
                rows_12,
                kinds_12.reshape(-1),
                real_12,
                shapes_12,
            )
            for name in ("S1", "S2")
        ),
        _from_rows_tensor_prod(
            "S3",
            axes_3,
            (nc, nc, *plan.n_scales, *plan.n_scales),
            (*L, *L),
            rows_3,
            kinds_3,
            np.zeros((shapes_3.shape[0], n_o * n_o), dtype=bool),
            shapes_3,
        ),
        _from_rows_tensor_prod(
            "S4",
            axes_4,
            (nc, nc, *plan.n_scales, *plan.n_scales, *plan.n_scales),
            (*L, *L, *L),
            rows_4,
            kinds_4,
            real_4,
            shapes_4,
        ),
    )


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
