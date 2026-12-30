"""The compact coefficient layout (reference, §10.5.2, §10.5.4 to §10.5.6, §10.5.9; transfer
document, Part IV, §22, "Storage of the compact layout" and "The compact layout stored by chunks";
tasks T2.15, T3.7).

The statistics are stored in one real buffer ``(Nb, n_floats)``: every coefficient STL computes,
those of the low-pass scale on 1D, 2D and HEALPix data (maths.md M-LOWPASS), and no other, each
real entry as one float (mean, var, the auto S1 and S2, the diagonal of S4, every entry of PS),
each complex entry as two consecutive floats, (re, im). The buffer holds the canonical set
(maths.md M-CANON; LF20): one entry of each group of coefficients that equal one another or their
conjugates, the others being read from it (``FamilyGrid.turned``, ``exchanged``;
:func:`unpack`), and the entries whose last filter is the low-pass filter as one float. Nothing is
NaN: absent coefficients are not stored.

:class:`Layout` describes the buffer, statically, by chunks (T3.7): for each family its full-grid
view (``_grid.FamilyGrid``: named axes, coordinates, and its chunks, one per channel pair and
scale combination, each holding the dense array of its orientations, with the kind of each
chunk saying which of its entries take one float), and its :class:`Segment` s, one per family
and level (the output resolution of the loop), each a range of the family's chunks; on 1D and 2D
data, whose level J-1 holds the band of the last wavelet scale and that of the low-pass scale
J (maths.md M-LOWPASS), one per band and orientation shape too. The families
follow one another in the order mean, var, S1 … S4; within a family the segments follow the
levels, and within a segment the entries follow the order of the full grid: the chunks in the
order of their axes, then their orientations. The power spectrum (task T4.4), when the plan has
it, comes last, after S4 (maths.md M-FLAT): one segment at level 0, a chunk per channel pair
holding the dense array of its bins, every entry one float. The layout keeps one small row per
chunk, never a table per coefficient; the coordinates of an entry are computed on demand
(:meth:`Layout.entries`).
A layout is hashable: it is static data of the pytree of ``STStatistics`` and a static argument
of JAX.

Everything that moves values between two representations is a static map built here, in NumPy,
from layouts and the plan (reference, §10.5.6, §10.5.9), applied with a few generic primitives
(``take``, ``gather_weighted``, ``segment_sum``, ``concat``) of the L0 protocol, so that it is
differentiable to any order on every backend. Each acts chunk by chunk, with tables that grow
with the number of chunks and of orientations, never with the number of coefficients:

* :func:`gather_single_domain` and :func:`gather_tensor_prod`: from the sums of the scattering
  loops to the buffer of their layout: the rows of the Gram products of each scale j3 that are
  the chunks of its S3 and S4 segments (read by ``scattering._loop.gram_chunk_sums``: S4 by one
  ``take`` per scale, S3 by one slice per arm for single-domain data and by one ``take`` per
  scale for tensor products), and the packing of the dense S4 chunks into their floats
  (:func:`pack`);
* :class:`FloatMap`: from one buffer to another, family by family: a copy, or the chunks of a
  family read as dense arrays ``(Nb, n_chunks, n_orientations, 2)`` (re, im; :func:`unpack`),
  gathered or combined across chunks, transformed on their orientations, and written back
  (:func:`pack`). ``select``, the normalisation and the reductions are such maps.

The full-grid views (``scatter_to_grid``) are built only for :meth:`STStatistics.full_grid`,
never inside the computation (review rule X5; reference, §10.5.5).
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..backend._protocol import Backend
from ..io._schema import SCHEMA_VERSION
from ..wavelets._operator import Level
from ._arrays import constant, device_of, dtype_name
from ._grid import OTHER_ORDER, FamilyGrid, Reads, grids_single_domain, grids_tensor_prod
from ._iso_tensor_prod import IsoBlocksTensorProd

if TYPE_CHECKING:
    from ..scattering._plan import STPlanSingleDomain, STPlanTensorProd


@dataclass(frozen=True, eq=False)
class Segment:
    """The chunks of one family at one level, of one band and one orientation shape, in one
    contiguous range of the buffer (reference, §10.5.4). On single-domain data the level J-1 holds
    two bands, that of the last wavelet scale and that of the low-pass scale J (maths.md
    M-LOWPASS): they are apart, as segments with the same :attr:`level`, the wavelet band first;
    and the S3 and S4 of the low-pass band are one segment per number of filters at J, since the
    orientation axes of these filters have size 1."""

    family: str
    """``"mean"``, ``"var"``, ``"S1"`` … ``"S4"``, ``"PS"``."""
    level: Level
    """The output level of its entries: ``(d,)`` for single-domain data, a multi-index in tensor
    products (T3.6); ``()`` when they come from several levels (after ``scale_cosine``)."""
    index_names: tuple[str, ...]
    """The axes of the family's full grid: the columns of :attr:`chunks`, then the
    orientations."""
    chunks: NDArray[np.int32]
    """``(n_chunks, n_chunk_axes)``: the channel pair and scales of each chunk, a read-only view
    of the rows ``first_chunk`` … of the family's ``FamilyGrid.chunks``."""
    orientations: tuple[int, ...]
    """The dense shape of the orientations of every chunk."""
    offset: int
    """The first float of the segment in the buffer."""
    n_floats: int
    """The number of floats of the segment."""
    first_chunk: int
    """The position of its first chunk among the chunks of its family."""

    @property
    def n_chunks(self) -> int:
        return int(self.chunks.shape[0])

    def _key(self) -> tuple[Any, ...]:
        return (
            self.family,
            self.level,
            self.index_names,
            self.first_chunk,
            self.n_chunks,
            self.orientations,
            self.offset,
            self.n_floats,
        )


class FamilyChunks(NamedTuple):
    """The chunks of one family, in any order, from which :func:`build_layout` makes its
    segments."""

    grid: FamilyGrid
    """The family: axes, coordinates, chunks, their kinds."""
    levels: tuple[Level, ...]
    """The levels :attr:`level_ids` refers to, one per band: two bands at one level are two
    equal entries, whose chunks :func:`build_layout` keeps in two segments."""
    level_ids: NDArray[np.int64]
    """``(n_chunks,)``: the level of each chunk, as a position in :attr:`levels`."""


class FamilyEntries(NamedTuple):
    """The entries of one family of a layout, in the order of the buffer, computed on demand
    from its chunks (:meth:`Layout.entries`): tables the size of the coefficients, for the
    tests and the plots, never held by a layout nor used by the maps."""

    grid: FamilyGrid
    positions: NDArray[np.int64]
    """``(n, n_axes)``."""
    is_complex: NDArray[np.bool_]
    """``(n,)``: whether the entry takes two floats."""
    first: NDArray[np.int64]
    """``(n,)``: the float of each entry's real part in the buffer (its imaginary part, if it
    has one, follows), or that of its imaginary part where its real part is null."""
    imaginary: NDArray[np.bool_]
    """``(n,)``: whether its real part is null by construction, its one float being its imaginary
    part (``FamilyGrid.imaginary``)."""
    start: int
    """The first float of the family."""
    stop: int
    """One past its last float."""

    @property
    def n_entries(self) -> int:
        return int(self.first.shape[0])


def flat_positions(positions: NDArray[np.int64], shape: tuple[int, ...]) -> NDArray[np.int64]:
    """The positions ``(n, len(shape))`` flattened in C order."""
    if not shape:
        return np.zeros(positions.shape[0], dtype=np.int64)
    if positions.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    flat: NDArray[np.int64] = np.ravel_multi_index(tuple(positions.T), shape).astype(np.int64)
    return flat


class EntryIndex(NamedTuple):
    """Distinct flat positions, sorted, to find them with ``searchsorted``: tables the size of
    what is indexed (chunks), never of the full grid."""

    keys: NDArray[np.int64]
    """The flat positions, sorted."""
    ids: NDArray[np.int64]
    """``ids[i]``: the position of ``keys[i]`` among the flat positions indexed."""

    def find(self, flat: NDArray[np.int64]) -> NDArray[np.int64]:
        """The position among the indexed values of each value of ``flat``, -1 where none."""
        query = np.asarray(flat, dtype=np.int64)
        if self.keys.shape[0] == 0:
            return np.full(query.shape, -1, dtype=np.int64)
        at = np.minimum(np.searchsorted(self.keys, query), self.keys.shape[0] - 1)
        found: NDArray[np.int64] = np.where(self.keys[at] == query, self.ids[at], -1)
        return found.astype(np.int64)


def entry_index(flat: NDArray[np.int64]) -> EntryIndex:
    """The :class:`EntryIndex` of ``flat``, whose values are distinct."""
    order = np.argsort(flat, kind="stable").astype(np.int64)
    return EntryIndex(np.asarray(flat, dtype=np.int64)[order], order)


def chunk_index(grid: FamilyGrid) -> EntryIndex:
    """The chunks of ``grid`` by their flat position along the chunk axes."""
    return entry_index(flat_positions(grid.chunks.astype(np.int64), grid.chunk_shape))


def orientation_positions(orientations: tuple[int, ...]) -> NDArray[np.int64]:
    """``(prod(orientations), len(orientations))``: every position of the orientations of a
    chunk, in C order."""
    n = int(np.prod(orientations, dtype=np.int64))
    if not orientations:
        return np.zeros((1, 0), dtype=np.int64)
    found: NDArray[np.int64] = np.stack(
        np.unravel_index(np.arange(n), orientations), axis=1
    ).astype(np.int64)
    return found


def within_chunk(
    real: NDArray[np.bool_],
    stored: NDArray[np.bool_] | None = None,
    imaginary: NDArray[np.bool_] | None = None,
) -> NDArray[np.int64]:
    """``(n_kinds, n_orientations, 2)``: for each kind of chunk, the float of the real and of
    the imaginary part of each entry within the chunk, -1 for the imaginary part of a real
    entry, for the real part of an entry whose real part is null (``imaginary``,
    ``FamilyGrid.imaginary``: none by default), and for both parts of an entry that the chunk does
    not store (``stored``, ``FamilyGrid.stored``: every entry by default)."""
    held = np.ones(real.shape, dtype=bool) if stored is None else stored
    has_real = np.ones(real.shape, dtype=bool) if imaginary is None else ~imaginary
    counts = held * (has_real.astype(np.int64) + (~real).astype(np.int64))
    first = np.cumsum(counts, axis=1) - counts
    found: NDArray[np.int64] = np.stack(
        [np.where(held & has_real, first, -1), np.where(held & ~real, first + has_real, -1)],
        axis=-1,
    )
    return found.astype(np.int64)


def _within_kinds(
    grid: FamilyGrid, shape: tuple[int, ...], kinds: NDArray[np.int64]
) -> NDArray[np.int64]:
    """:func:`within_chunk` of the kinds ``kinds`` of ``grid``, whose chunks have the orientation
    shape ``shape``, with the entries they store."""
    return within_chunk(
        grid.real_in(shape)[kinds], grid.stored_in(shape, kinds), grid.imaginary_in(shape, kinds)
    )


def conjugate_code(floats: NDArray[np.int64]) -> NDArray[np.int64]:
    """The floats ``floats`` (≥ 0) marked as read with their sign changed, in a table of
    :func:`within_chunk`: the imaginary part of an entry that is the conjugate of the entry it is
    read from (maths.md M-CANON), or a part of an entry of a reduced family read with the opposite
    sign (M-RED-CONJUGATION). Its own inverse; -1, a part that is not stored, is left."""
    found: NDArray[np.int64] = np.where(floats == -1, -1, -floats - 2)
    return found


def mirror_chunks(grid: FamilyGrid, chunks: NDArray[np.int64]) -> NDArray[np.int64]:
    """For the chunks ``chunks`` of ``grid`` (positions among its chunks), the chunk with the two
    channels exchanged, that the entries of a chunk of a mirrored kind are read from
    (``FamilyGrid.mirrored``; M-CANON); -1 where the family has no such chunk."""
    positions = grid.chunks[chunks].astype(np.int64)
    exchanged = np.concatenate([positions[:, 1:2], positions[:, 0:1], positions[:, 2:]], axis=1)
    return chunk_index(grid).find(flat_positions(exchanged, grid.chunk_shape))


@dataclass(frozen=True, eq=False)
class Layout:
    """The compact layout of a buffer of statistics (reference, §10.5.4): hashable, so that it
    is static data of a pytree and a static argument of JAX."""

    grids: tuple[FamilyGrid, ...]
    """The full-grid view of each family, with its chunks in the order of the buffer."""
    segments: tuple[Segment, ...]
    """The segments, in the order of the buffer."""
    n_floats: int
    """The length of the buffer."""
    schema_version: int = SCHEMA_VERSION
    """The version of the schema of ``estel.io`` that describes this layout."""

    def __post_init__(self) -> None:
        names = [g.name for g in self.grids]
        order = [names.index(s.family) for s in self.segments]
        if order != sorted(order):
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. The "
                "segments of a layout follow its families, one after the other."
            )
        offset = 0
        for grid in self.grids:
            floats = grid.floats_per_kind[grid.kinds]
            chunk = 0
            for segment in (s for s in self.segments if s.family == grid.name):
                if segment.offset != offset or segment.first_chunk != chunk:
                    raise ValueError(
                        "an internal inconsistency of ESTEL: report it as a bug, with the "
                        f"traceback. {grid.name}: segments must be contiguous from float 0."
                    )
                stop = chunk + segment.n_chunks
                shapes = {grid.kind_shape(int(k)) for k in np.unique(grid.kinds[chunk:stop])}
                if shapes - {segment.orientations} or (
                    len(segment.orientations) != len(grid.orientations)
                ):
                    raise ValueError(
                        "an internal inconsistency of ESTEL: report it as a bug, with the "
                        f"traceback. {grid.name}: the orientations of a segment are not those of "
                        "its chunks."
                    )
                if segment.n_floats != int(floats[chunk:stop].sum()):
                    raise ValueError(
                        "an internal inconsistency of ESTEL: report it as a bug, with the "
                        f"traceback. {grid.name}: a segment of the layout counts another number "
                        "of floats than its chunks hold."
                    )
                offset += segment.n_floats
                chunk = stop
            flat = flat_positions(grid.chunks.astype(np.int64), grid.chunk_shape)
            inside = grid.n_chunks == 0 or bool(
                (grid.chunks >= 0).all() and (grid.chunks < np.array(grid.chunk_shape)).all()
            )
            if chunk != grid.n_chunks or not inside or np.unique(flat).shape[0] != flat.shape[0]:
                raise ValueError(
                    "an internal inconsistency of ESTEL: report it as a bug, with the "
                    f"traceback. {grid.name}: the segments do not match the chunks."
                )
        if offset != self.n_floats:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. The "
                f"segments hold {offset} floats, not {self.n_floats}."
            )

    @cached_property
    def _hash_key(self) -> tuple[Any, ...]:
        return (
            tuple(g._key() for g in self.grids),
            tuple(s._key() for s in self.segments),
            self.n_floats,
            self.schema_version,
        )

    def __hash__(self) -> int:
        return hash(self._hash_key)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Layout):
            return NotImplemented
        return self is other or self._hash_key == other._hash_key

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(g.name for g in self.grids)

    def grid(self, name: str) -> FamilyGrid:
        return self.grids[self.names.index(name)]

    def full_grid_shape(self, name: str) -> tuple[int, ...]:
        """The shape of the full-grid view of ``name``, after the batch axis (STL's shape)."""
        return self.grid(name).shape

    def span(self, name: str) -> tuple[int, int]:
        """The first float of family ``name`` and one past its last."""
        return self._spans[name]

    def chunk_starts(self, name: str) -> NDArray[np.int64]:
        """``(n_chunks,)``: the first float of each chunk of ``name`` in the buffer."""
        return self._starts[name]

    def levels(self, name: str) -> tuple[tuple[Level, ...], NDArray[np.int64]]:
        """The levels of the segments of ``name``, and the level of each of its chunks as a
        position among them."""
        segments = [s for s in self.segments if s.family == name]
        ids = np.repeat(np.arange(len(segments), dtype=np.int64), [s.n_chunks for s in segments])
        return tuple(s.level for s in segments), ids

    def chunked(self, name: str) -> FamilyChunks:
        """Family ``name`` as :func:`build_layout` takes it."""
        levels, ids = self.levels(name)
        return FamilyChunks(self.grid(name), levels, ids)

    @cached_property
    def _spans(self) -> dict[str, tuple[int, int]]:
        found: dict[str, tuple[int, int]] = {}
        start = 0
        for grid in self.grids:
            stop = start + int(grid.floats_per_kind[grid.kinds].sum())
            found = {**found, grid.name: (start, stop)}
            start = stop
        return found

    @cached_property
    def _starts(self) -> dict[str, NDArray[np.int64]]:
        found: dict[str, NDArray[np.int64]] = {}
        for grid in self.grids:
            sizes = grid.floats_per_kind[grid.kinds]
            starts = self._spans[grid.name][0] + np.cumsum(sizes) - sizes
            starts.flags.writeable = False
            found = {**found, grid.name: starts.astype(np.int64)}
        return found

    def entries(self, name: str) -> FamilyEntries:
        """The entries of family ``name``, in the order of the buffer, computed on demand from
        its chunks: for the tests and the plots, not for the maps."""
        grid = self.grid(name)
        if grid.shapes is None and not grid.leaves_out:
            n_o = grid.n_orientations
            tail = orientation_positions(grid.orientations)
            positions = np.concatenate(
                [
                    np.repeat(grid.chunks.astype(np.int64), n_o, axis=0),
                    np.tile(tail, (grid.n_chunks, 1)),
                ],
                axis=1,
            )
            is_complex = ~grid.real[grid.kinds].reshape(-1)
            imaginary = np.zeros(is_complex.shape, dtype=bool)
        else:
            # The entries that each kind of chunk stores (M-LOWPASS, M-CANON).
            kinds = [int(k) for k in grid.kinds]
            shapes = [grid.kind_shape(k) for k in range(grid.real.shape[0])]
            held = [grid.stored_in(s, np.array([k]))[0] for k, s in enumerate(shapes)]
            tails = [
                np.array(list(itertools.product(*grid.positions_in(s))), dtype=np.int64).reshape(
                    -1, len(s)
                )[held[k]]
                if s
                else np.zeros((1, 0), dtype=np.int64)[held[k]]
                for k, s in enumerate(shapes)
            ]
            sizes = np.array([tails[k].shape[0] for k in kinds], dtype=np.int64)
            positions = np.concatenate(
                [
                    np.repeat(grid.chunks.astype(np.int64), sizes, axis=0),
                    np.concatenate([tails[k] for k in kinds]),
                ],
                axis=1,
            )
            reals = [grid.real_in(shape)[k][held[k]] for k, shape in enumerate(shapes)]
            nulls = [grid.imaginary_in(shape, np.array([k])) for k, shape in enumerate(shapes)]
            of_kind = [
                np.zeros(real.shape, dtype=bool) if null is None else null[0][held[k]]
                for k, (null, real) in enumerate(zip(nulls, reals, strict=True))
            ]
            imaginary = np.concatenate([of_kind[k] for k in kinds]).astype(bool)
            is_complex = ~np.concatenate([reals[k] for k in kinds]).astype(bool) & ~imaginary
        sizes = 1 + is_complex.astype(np.int64)
        start, stop = self.span(name)
        first = start + np.cumsum(sizes) - sizes
        firsts = first.astype(np.int64)
        return FamilyEntries(grid, positions, is_complex, firsts, imaginary, start, stop)


KIND_TABLES = (
    "real",
    "shapes",
    "turned",
    "exchanged",
    "patterns",
    "sources",
    "links",
    "imaginary",
)
"""The fields of a ``FamilyGrid`` with one row per kind of chunk."""


def _renumbered_kinds(
    kinds: NDArray[np.int32], tables: Mapping[str, NDArray[Any] | None]
) -> tuple[NDArray[np.int32], dict[str, NDArray[Any] | None]]:
    """The kinds renumbered in the order of their first chunk, equal rows of ``tables`` (the
    fields :data:`KIND_TABLES` of a grid, ``None`` for those it does not have) merged and unused
    rows dropped, so that equal families have equal tables."""
    given = {name: table for name, table in tables.items() if table is not None}
    if kinds.shape[0] == 0:
        empty = {name: table[:0] for name, table in given.items()}
        return kinds.astype(np.int32), {**dict.fromkeys(tables), **empty}
    first_of_row, row_of_kind = _unique_rows(tuple(given.values()))
    merged = row_of_kind[kinds]
    used, first = np.unique(merged, return_index=True)
    rank = np.argsort(np.argsort(first))
    renumbered = rank[np.searchsorted(used, merged)]
    kept = first_of_row[used[np.argsort(first)]]
    found = {name: table[kept].astype(table.dtype) for name, table in given.items()}
    return renumbered.astype(np.int32), {**dict.fromkeys(tables), **found}


def _unique_rows(tables: Sequence[NDArray[Any]]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The distinct rows of ``tables``, read side by side (a row is equal to another when it is
    in every table), each by the position of its first appearance, in that order, and the
    distinct row of each row: ``np.unique`` along axis 0 up to the order of the rows, without
    its structured dtype of one field per column (a few hundred bytes per column, which a row of
    the orientations of S4 of a tensor product makes megabytes), and without widening the tables
    to one dtype (a boolean row of S4 made 8 bytes an entry)."""
    contiguous = [np.ascontiguousarray(t) for t in tables]
    found: dict[tuple[bytes, ...], int] = {}
    ids = np.array(
        [
            found.setdefault(tuple(t[i].tobytes() for t in contiguous), len(found))
            for i in range(contiguous[0].shape[0])
        ],
        dtype=np.int64,
    )
    return _first_positions(ids, len(found)), ids


def _first_positions(ids: NDArray[np.int64], n: int) -> NDArray[np.int64]:
    """For each id 0 … n-1, the position of its first appearance in ``ids``."""
    order = np.argsort(ids, kind="stable")
    starts = np.searchsorted(ids[order], np.arange(n))
    found: NDArray[np.int64] = order[starts].astype(np.int64)
    return found


def build_layout(
    families: Sequence[FamilyChunks],
) -> tuple[Layout, tuple[NDArray[np.int64], ...]]:
    """The layout of ``families``, in this order, and for each family the order of its chunks
    in the buffer (``order[i]``: the position in ``grid.chunks`` of its i-th chunk). Within a
    family the chunks are sorted by level, then by the entry of ``FamilyChunks.levels`` they name
    (two bands may be at one level), then by orientation shape, the largest first, then in the
    order of the full grid: one segment per level, band and shape."""
    segments: list[Segment] = []
    grids: list[FamilyGrid] = []
    orders: list[NDArray[np.int64]] = []
    offset = 0
    for family in families:
        grid = family.grid
        flat = flat_positions(grid.chunks.astype(np.int64), grid.chunk_shape)
        if np.unique(flat).shape[0] != flat.shape[0]:
            raise ValueError(f"{grid.name}: two chunks at one position of the full grid.")
        # The segment of each chunk: its level and band, then its orientation shape.
        levels = family.levels
        bands = sorted(range(len(levels)), key=lambda i: (levels[i], i))
        shape_of_kind = [grid.kind_shape(k) for k in range(grid.real.shape[0])]
        in_order = sorted(set(shape_of_kind), reverse=True)
        band_rank = np.argsort(np.array(bands, dtype=np.int64))
        shape_rank = np.array([in_order.index(s) for s in shape_of_kind], dtype=np.int64)
        keys = band_rank[family.level_ids] * max(len(in_order), 1) + shape_rank[grid.kinds]
        used, chunk_rank = np.unique(keys, return_inverse=True)
        order = np.lexsort((flat, chunk_rank)).astype(np.int64)
        kinds, tables = _renumbered_kinds(
            grid.kinds[order], {name: getattr(grid, name) for name in KIND_TABLES}
        )
        built = grid.replace(chunks=grid.chunks[order], kinds=kinds, **tables)
        kept = ((built.chunks, grid.chunks), (kinds, grid.kinds), (built.real, grid.real))
        held = [
            (getattr(built, name), getattr(grid, name)) for name in KIND_TABLES if name != "real"
        ]
        same_sources = all(
            (a is None and b is None) or (a is not None and b is not None and np.array_equal(a, b))
            for a, b in held
        )
        if same_sources and all(np.array_equal(a, b) for a, b in kept):
            built = grid  # a family that a map leaves as it is keeps its arrays, once in memory
        sizes = built.floats_per_kind[built.kinds]
        ranks = chunk_rank[order]
        for r, key in enumerate(used.tolist()):
            band, shape = divmod(key, len(in_order))
            a, b = (int(i) for i in np.searchsorted(ranks, [r, r + 1]))
            n_floats = int(sizes[a:b].sum())
            segments.append(
                Segment(
                    family=grid.name,
                    level=tuple(int(d) for d in levels[bands[band]]),
                    index_names=grid.axes,
                    chunks=built.chunks[a:b],
                    orientations=in_order[shape],
                    offset=offset,
                    n_floats=n_floats,
                    first_chunk=a,
                )
            )
            offset += n_floats
        grids.append(built)
        orders.append(order)
    return Layout(grids=tuple(grids), segments=tuple(segments), n_floats=offset), tuple(orders)


# ---------------------------------------------------------------------- the base layout


def layout_single_domain(plan: STPlanSingleDomain) -> Layout:
    """The layout of :func:`build_layout_single_domain`, built once and kept by ``plan``: a cache
    keyed by the plan would keep it alive, with its masks and windows, after its operator (one
    operator per batch of masks is the use of maths.md M-MASK-BATCH)."""
    return plan._kept_layout


def build_layout_single_domain(plan: STPlanSingleDomain) -> Layout:
    """The layout of the statistics the scattering loop computes, from the plan alone
    (``_grid.grids_single_domain``): every chunk is at the level of the scale of its last
    convolution (the level of j, or of j3), in the band of that scale. With the power spectrum
    (maths.md §1.9; task T4.4),
    its family ``"PS"`` is one segment at level 0, after S4, the last floats of the buffer: the
    loop writes the floats before it (:func:`gather_single_domain`), the estimators of the
    spectrum those of PS."""
    # One band per scale, at its level: the scale J-1 and the low-pass scale J share theirs.
    levels = tuple((int(d),) for d in plan.scale_levels)
    last_scale = {"S1": 2, "S2": 2, "S3": 3, "S4": 4}
    families: list[FamilyChunks] = []
    for grid in grids_single_domain(plan):
        level_ids = np.zeros(grid.n_chunks, dtype=np.int64)  # level 0, that of the first scale
        if grid.name in last_scale:
            level_ids = grid.chunks[:, last_scale[grid.name]].astype(np.int64)
        families.append(FamilyChunks(grid, levels, level_ids))
    layout, _ = build_layout(families)
    return layout


def spectrum_pairs(layout: Layout) -> tuple[tuple[int, int], ...]:
    """The channel pairs (c1, c2) of the chunks of ``"PS"`` in ``layout``, in the order of the
    buffer: the order in which the estimators of the spectrum write them (task T4.1)."""
    return tuple((int(c1), int(c2)) for c1, c2 in layout.grid("PS").chunks.tolist())


@functools.lru_cache(maxsize=64)
def layout_tensor_prod(plan: STPlanTensorProd) -> Layout:
    """The layout of the statistics of a tensor product without normalisation, from the plan
    alone (``_grid.grids_tensor_prod``; task T3.6): one segment per family and multi-index
    level, S1 and S2 at the level of their scale (the low-pass scale J_a of a block is at the
    level J_a - 1 of its last wavelet scale), S3 and S4 at the level of j3, at every scale of J'
    (M-LOWPASS, M-S-TENSORPROD): one segment per scale j3 and orientation shape, the largest
    first, since up to 2^B scales share a level. mean and var at level 0, and the power spectrum
    too, the last floats of the buffer, when the plan has it (:func:`layout_single_domain`). Every
    table grows with the number of chunks, never with the full grid."""
    n_blocks = plan.n_blocks
    origin = (0,) * n_blocks
    families: list[FamilyChunks] = []
    for grid in grids_tensor_prod(plan):
        if grid.name in ("mean", "var", "PS"):
            families.append(FamilyChunks(grid, (origin,), np.zeros(grid.n_chunks, dtype=np.int64)))
            continue
        first = {"S1": 2, "S2": 2, "S3": 2 + n_blocks, "S4": 2 + 2 * n_blocks}[grid.name]
        scales = grid.chunks[:, first : first + n_blocks]
        distinct, ids = np.unique(scales, axis=0, return_inverse=True)
        levels = tuple(tuple(int(d) for d in row) for row in distinct)
        families.append(FamilyChunks(grid, levels, ids.reshape(-1).astype(np.int64)))
    layout, _ = build_layout(families)
    return layout


class GramSegmentSingleDomain(NamedTuple):
    """The chunks of one segment of S3 or S4, as the loop of single-domain data reads them from
    the Gram products of their scale j3 (``scattering._loop.gram_chunk_sums``), in the order of
    the buffer."""

    rows: NDArray[np.int64]
    """Their rows in the product: ``(arm · Nc + c1) · Nc + c2`` for S3, and
    ``((arm1 · Nc + c1) · n_arms + arm2) · Nc + c2`` for S4, each arm by its position among the
    arms of j3."""
    denominators: NDArray[np.float64]
    """Their denominators, ``(n,)``; with one mask per batch element (maths.md M-MASK-BATCH),
    those of each element, ``(Nb, n)``."""
    orientations: tuple[int, ...]
    """The orientation shape of every chunk, (l2, l3) or (l1, l2, l3)."""


class GatherSingleDomain(NamedTuple):
    """How the loop of single-domain data writes the buffer of :func:`layout_single_domain`
    (reference, §10.5.3, §10.5.9), chunk by chunk, built by :func:`gather_single_domain`."""

    first_pairs: tuple[tuple[int, int], ...]
    """The channel pairs of the S1 and S2 chunks of one scale, in the order of the buffer."""
    s3: Mapping[int, tuple[GramSegmentSingleDomain, ...]]
    """Per scale j3 of the second layer, its S3 segments: one, or, at the low-pass scale J, one per
    orientation shape."""
    s4: Mapping[int, tuple[GramSegmentSingleDomain, ...]]
    """Per j3, its S4 segments likewise."""
    s4_packs: tuple[Pack, ...]
    """How the dense S4 chunks, ``(Nb, n, n_orientations, 2)`` in the order of the buffer, are
    packed into the floats of S4, without the imaginary part of the diagonal (:func:`pack_runs`):
    one per orientation shape."""
    s3_packs: tuple[Pack, ...]
    """The same for the dense S3 chunks (maths.md M-CANON): their entries with j3 at the low-pass
    scale are real, and 1D data with L = 2 keep one orientation of two."""


def gather_single_domain(plan: STPlanSingleDomain) -> GatherSingleDomain:
    """The tables of :func:`build_gather_single_domain`, built once and kept by ``plan``, as its
    layout (:func:`layout_single_domain`)."""
    return plan._kept_gather


def build_gather_single_domain(plan: STPlanSingleDomain) -> GatherSingleDomain:
    """The :class:`GatherSingleDomain` of ``plan``: the counterpart of
    :func:`gather_tensor_prod` for single-domain data. The loop writes mean and var, then, scale
    by scale in the order of its levels, the S1 and S2 chunks of the pairs
    :attr:`~GatherSingleDomain.first_pairs`, the S3 and S4 chunks of the rows of the Gram
    products of each j3, and concatenates them by family; the power spectrum, when the plan has
    it, comes after. Every table grows with the chunks, never with the coefficients (T3.7).

    Checks that the chunks the loop computes, in its order, are those of
    :func:`layout_single_domain`, and raises otherwise: the two are built apart, from the same
    index sets."""
    layout = layout_single_domain(plan)
    pairs, nc = plan.pairs, plan.n_channels
    order = [j for level in plan.levels for j in plan.scales if plan.scale_levels[j] == level]
    first_pairs = tuple(sorted({(c, c) for c in pairs.auto} | set(pairs.cross)))
    ordered = tuple(sorted(pairs.ordered))
    second = [j for j in order if j in plan.second_layer]
    position = {j3: {j2: i for i, j2 in enumerate(plan.second_layer[j3].arms)} for j3 in second}

    def segments(
        j3: int, chunks: list[tuple[int, ...]]
    ) -> list[tuple[tuple[int, ...], list[tuple[int, ...]]]]:
        """The chunks of j3, ``(c1, c2, *scales but j3)``, grouped by orientation shape, the
        largest first, each group in the order of ``chunks``: the segments of
        :func:`build_layout`."""
        of_chunk = [tuple(plan.orientations_at(j) for j in (*c[2:], j3)) for c in chunks]
        return [
            (shape, [c for c, s in zip(chunks, of_chunk, strict=True) if s == shape])
            for shape in sorted(set(of_chunk), reverse=True)
        ]

    # The chunks of each j3, segment by segment, in the order of the buffer: (c1, c2, j2) and
    # (c1, c2, j1, j2).
    s3_chunks = {
        j3: segments(
            j3,
            [
                (c1, c2, j2)
                for c1, c2 in ordered
                for j2 in sorted(position[j3])
                if (j2, j3) in plan.s3
            ],
        )
        for j3 in second
    }
    s4_chunks = {
        j3: segments(
            j3,
            [
                (c1, c2, j1, j2)
                for c1, c2 in ordered
                for j1 in sorted(position[j3])
                for j2 in sorted(position[j3])
                if j1 <= j2
                and (j1, j2, j3) in plan.s4
                # The order c1 > c2 of a cross S4 at j1 = j2 is not computed (M-CANON).
                and not (j1 == j2 and c1 > c2)
            ],
        )
        for j3 in second
    }

    def s3_row(j3: int, c1: int, c2: int, j2: int) -> tuple[int, Any]:
        return (position[j3][j2] * nc + c1) * nc + c2, plan.s3[(j2, j3)].divisor

    def s4_row(j3: int, c1: int, c2: int, j1: int, j2: int) -> tuple[int, Any]:
        arms = position[j3]
        row = ((arms[j1] * nc + c1) * len(arms) + arms[j2]) * nc + c2
        return row, plan.s4[(j1, j2, j3)].divisor

    s12: list[tuple[int, ...]] = [
        (c1, c2, j) for j in order if j in plan.first_layer for c1, c2 in first_pairs
    ]
    found: dict[str, list[tuple[int, ...]]] = {
        "mean": [(c,) for c in range(nc)],
        "var": [(c,) for c in range(nc)],
        "S1": s12,
        "S2": s12,
        "S3": [(*chunk, j3) for j3 in second for _, group in s3_chunks[j3] for chunk in group],
        "S4": [(*chunk, j3) for j3 in second for _, group in s4_chunks[j3] for chunk in group],
    }
    for name, chunks in found.items():
        grid = layout.grid(name)
        stores = np.ones(grid.n_chunks, dtype=bool)
        mirrored = grid.mirrored
        if mirrored is not None:
            stores = ~mirrored[grid.kinds]
        expected = [tuple(int(v) for v in r) for r in grid.chunks[stores].tolist()]
        if chunks != expected:
            raise RuntimeError(
                "an internal inconsistency of ESTEL: report it as a bug, with the shape of the "
                f"data, J, L and cross_matrix. {name}: the scattering loop of estel.STOperator "
                f"computes {len(chunks)} chunks, and its statistics hold {len(expected)}, or in "
                "another order."
            )

    def table(found: list[Any], dtype: Any) -> NDArray[Any]:
        out = np.array(found, dtype=dtype)
        out = np.ascontiguousarray(out.T) if out.ndim == 2 else out.reshape(-1)  # (Nb, n)
        out.flags.writeable = False
        return out

    def tables(
        row_of: Callable[..., tuple[int, Any]],
        chunks: dict[int, list[tuple[tuple[int, ...], list[tuple[int, ...]]]]],
    ) -> dict[int, tuple[GramSegmentSingleDomain, ...]]:
        return {
            j3: tuple(
                GramSegmentSingleDomain(
                    rows=table([row_of(j3, *c)[0] for c in group], np.int64),
                    denominators=table([row_of(j3, *c)[1] for c in group], np.float64),
                    orientations=shape,
                )
                for shape, group in found
            )
            for j3, found in chunks.items()
        }

    return GatherSingleDomain(
        first_pairs=first_pairs,
        s3=tables(s3_row, s3_chunks),
        s4=tables(s4_row, s4_chunks),
        s4_packs=pack_runs(layout, "S4"),
        s3_packs=pack_runs(layout, "S3"),
    )


class GatherTensorProd(NamedTuple):
    """How the loop of a tensor product writes the buffer of :func:`layout_tensor_prod`, built by
    :func:`gather_tensor_prod`."""

    s3_packs: tuple[Pack, ...]
    """How the dense S3 chunks, ``(Nb, n, n_orientations, 2)`` in the order of the buffer, are
    packed into the floats of S3 (:func:`pack`): one per run of segments of one orientation shape
    (:func:`pack_runs`; maths.md M-LOWPASS). In the canonical set (M-CANON) the entries with j3 at
    the low-pass scale of every block are real, and a paired scale keeps one orientation of two."""
    s4_packs: tuple[Pack, ...]
    """The same for S4, whose diagonal is real too."""


@functools.lru_cache(maxsize=64)
def gather_tensor_prod(plan: STPlanTensorProd) -> GatherTensorProd:
    """The :class:`GatherTensorProd` of ``plan``: the counterpart of :func:`gather_single_domain`
    for a tensor product (task T3.2). S1 and S2 need no table: their chunks are concatenated in
    the order of the buffer.

    Checks that the chunks the plan's loop computes (``STPlanTensorProd.loop``: the channel pairs
    of S1 and S2, the rows of S3 and S4 per segment) are those of :func:`layout_tensor_prod`, in
    its order, and raises otherwise: the two are built apart, from the same index sets."""
    layout = layout_tensor_prod(plan)
    loop = plan.loop
    n_blocks, nc = plan.n_blocks, plan.n_channels

    def s3_chunk(arms: tuple[Level, ...], j3: Level, row: int) -> tuple[int, ...]:
        arm, c1, c2 = row // (nc * nc), (row // nc) % nc, row % nc
        return (c1, c2, *arms[arm], *j3)

    def s4_chunk(arms: tuple[Level, ...], j3: Level, row: int) -> tuple[int, ...]:
        c2, rest = row % nc, row // nc
        arm2, rest = rest % len(arms), rest // len(arms)
        c1, arm1 = rest % nc, rest // nc
        return (c1, c2, *arms[arm1], *arms[arm2], *j3)

    found = {
        "S1": [(c1, c2, *f.scale) for f in loop.first_layer for c1, c2 in loop.pairs],
        "S3": [
            s3_chunk(s.arms, s.j3, row) for s in loop.second_layer for row in s.s3_rows.tolist()
        ],
        "S4": [
            s4_chunk(s.arms, s.j3, row) for s in loop.second_layer for row in s.s4_rows.tolist()
        ],
    }
    for name, rows in found.items():
        grid = layout.grid(name)
        mirrored = grid.mirrored
        # The order c1 > c2 of a cross S4 at j1 = j2 is not computed (M-CANON).
        stored = grid.chunks if mirrored is None else grid.chunks[~mirrored[grid.kinds]]
        expected = [tuple(int(v) for v in r) for r in stored.tolist()]
        if rows != expected:
            raise RuntimeError(
                "an internal inconsistency of ESTEL: report it as a bug, with the blocks, the "
                f"shape of the data, J, L and cross_matrix. {name}: the scattering loop of "
                f"estel.STOperatorTensorProd computes {len(rows)} chunks, and its statistics hold "
                f"{len(expected)}, or in another order ({n_blocks} block(s))."
            )
    return GatherTensorProd(s3_packs=pack_runs(layout, "S3"), s4_packs=pack_runs(layout, "S4"))


# ---------------------------------------------------------------------- dense chunks


def _shape_of(grid: FamilyGrid, chunks: NDArray[np.int64]) -> tuple[int, ...]:
    """The orientation shape shared by the chunks ``chunks`` of ``grid``; raises when they
    have several (a map acts on one shape at a time; task T3.6)."""
    if grid.shapes is None:
        return grid.orientations
    shapes = {grid.kind_shape(int(k)) for k in np.unique(grid.kinds[np.asarray(chunks)])}
    if len(shapes) > 1:
        raise ValueError(
            "an internal inconsistency of ESTEL: report it as a bug, with the method called and "
            f"the blocks, J and L of the data. {grid.name}: one step on these statistics reads "
            "chunks of several orientation shapes."
        )
    return shapes.pop() if shapes else grid.orientations


class Unpack(NamedTuple):
    """How some chunks of one family of a buffer are read as a dense array
    ``(Nb, n, n_orientations, parts)`` (:func:`unpack`)."""

    starts: NDArray[np.int64]
    """``(n,)``: the first float of each chunk read."""
    kinds: NDArray[np.int64]
    """``(n,)``: its kind, a row of ``within``."""
    within: NDArray[np.int64]
    """``(n_kinds, n_orientations, parts)``: :func:`within_chunk` of the kinds of these chunks
    (:func:`_own_kinds`), the parts kept."""
    view: tuple[int, int] | None
    """When the chunks are consecutive in the buffer and of one kind whose entries are all
    complex (``parts`` 2) or all real: the floats they span, read as a view."""


def unpack_spec(layout: Layout, name: str, chunks: NDArray[np.int64], parts: int = 2) -> Unpack:
    """The :class:`Unpack` of the chunks ``chunks`` (positions among the chunks of ``name``,
    in the order wanted) of ``layout``; ``parts`` is 2 for (re, im), 1 for the real part. The
    chunks share one orientation shape (``FamilyGrid.shape_groups``)."""
    grid = layout.grid(name)
    if grid.leaves_out:
        return _unpack_rebuilt(layout, name, np.asarray(chunks, dtype=np.int64), parts)
    used, kinds = _own_kinds(grid, chunks)
    real = grid.real_in(_shape_of(grid, chunks))[used]
    within = within_chunk(real)[:, :, :parts]
    starts = layout.chunk_starts(name)[chunks]
    view = None
    if starts.shape[0] and (np.diff(chunks) == 1).all() and used.shape[0] == 1:
        row = real[0]
        if row.all() or (not row.any() and parts == 2):
            start = int(starts[0])
            view = (start, start + starts.shape[0] * int(grid.floats_per_kind[used[0]]))
    return Unpack(starts, kinds, within, view)


def _unpack_rebuilt(layout: Layout, name: str, chunks: NDArray[np.int64], parts: int) -> Unpack:
    """:func:`unpack_spec` for a family that leaves entries out (``FamilyGrid.reads_in``; maths.md
    M-CANON, "Rebuilding an entry left out"; M-RED-CONJUGATION): each entry is read from the floats
    of its source, in its own chunk or, for an entry of the other channel order, in the chunk with
    the channels exchanged, each part with its sign changed as the source says
    (:func:`conjugate_code`): the imaginary part of a conjugate, both parts of an opposite. The
    kinds of the table are the pairs of a kind of chunk and the kind of the chunk it is read from.
    A chunk that reads both itself and the other has a row of its own, since the row holds how many
    floats it starts after the other: the chunks of the order c1 > c2 of a cross S4 at j1 = j2,
    after ``iso`` and ``angular_fourier`` with ``angular_harmonics`` below L, which leave some of
    their sources out. There alone the table grows with these chunks, J (J + 1) / 2 per pair of
    channels, of fewer than L² orientations each."""
    grid = layout.grid(name)
    shape = _shape_of(grid, chunks)
    from_both = np.zeros(grid.real.shape[0], dtype=bool)
    from_other = from_both if grid.mirrored is None else grid.mirrored
    if grid.links is not None:  # a reduced family: a table of a few kinds and orientations
        from_other = ((grid.links & OTHER_ORDER) != 0).any(axis=1)
        from_both = from_other & grid.stored.any(axis=1)
    read = chunks
    exchanged = from_other[grid.kinds[chunks]]
    if exchanged.any():
        read = np.where(exchanged, mirror_chunks(grid, chunks), chunks)
    own_starts = layout.chunk_starts(name)
    after = np.where(from_both[grid.kinds[chunks]], own_starts[chunks] - own_starts[read], 0)
    if (read < 0).any() or (after < 0).any():
        raise ValueError(
            "an internal inconsistency of ESTEL: report it as a bug, with the method called, J, L "
            f"and cross_matrix. {name}: a chunk read from the other channel order has no such "
            "chunk."
        )
    # The tables of the kinds of these chunks and of those they are read from, no other.
    of_chunks, n = grid.kinds[np.concatenate([chunks, read])].astype(np.int64), chunks.shape[0]
    held_kinds = np.unique(of_chunks) if n else np.arange(grid.real.shape[0], dtype=np.int64)
    position = np.searchsorted(held_kinds, of_chunks)
    real, stored = grid.real_in(shape)[held_kinds], grid.stored_in(shape, held_kinds)
    null = np.zeros(real.shape, dtype=bool)
    imaginary_in = grid.imaginary_in(shape, held_kinds)
    if imaginary_in is not None:
        null = real & imaginary_in
    own = _within_kinds(grid, shape, held_kinds)
    n_o = int(real.shape[1])
    found = grid.reads_in(shape, held_kinds)
    if found is None:  # entries whose real part is null, and none left out
        itself = np.broadcast_to(np.arange(n_o, dtype=np.int64), real.shape)
        never = np.zeros(real.shape, dtype=bool)
        found = Reads(itself, never, never, never)
    if not n:
        return Unpack(own_starts[read], np.zeros(0, dtype=np.int64), own[:, :, :parts], None)
    keys = np.stack([position[:n], position[n:], after], axis=1)
    used, index = np.unique(keys, axis=0, return_inverse=True)
    rows = []
    for kind, held, later in used.tolist():
        source, other = found.source[kind], found.other[kind][:, None]
        mine = own[kind][source]
        row = np.where(other, own[held][source], np.where(mine >= 0, mine + later, mine))
        if (row[~null[kind]].max(axis=1, initial=-1) < 0).any():
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the method called, "
                f"J, L and cross_matrix. {name}: an entry left out of the canonical set is read "
                "from an entry that is not stored."
            )
        opposite = np.stack(
            [found.negated[kind], found.negated[kind] ^ found.conjugate[kind]], axis=-1
        )
        rows.append(np.where(opposite, conjugate_code(row), row))
    within = np.stack(rows)[:, :, :parts]
    starts = own_starts[read]
    view = None
    if starts.shape[0] and (np.diff(chunks) == 1).all() and used.shape[0] == 1:
        row, whole = real[position[0]], bool(stored[position[0]].all()) and imaginary_in is None
        if whole and (row.all() or (not row.any() and parts == 2)):
            start = int(starts[0])
            n_floats = row.shape[0] + int(np.count_nonzero(~row))
            view = (start, start + starts.shape[0] * n_floats)
    return Unpack(starts, index.reshape(-1).astype(np.int64), within, view)


def _own_kinds(
    grid: FamilyGrid, chunks: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The kinds of the chunks ``chunks`` of ``grid``, in increasing order, and the position of
    that of each chunk among them, so that a map of some chunks holds the table of their kinds
    only; every kind of ``grid`` when there is no chunk."""
    kinds = grid.kinds[chunks].astype(np.int64)
    if not kinds.shape[0]:
        return np.arange(grid.real.shape[0], dtype=np.int64), kinds
    used = np.unique(kinds)
    return used, np.searchsorted(used, kinds).astype(np.int64)


ChunkTables = tuple[Any, Any, Any]
"""The tables of some chunks as integer arrays of the backend, ``(within, kinds, starts)``: the
floats within a chunk of each kind ``(n_kinds, n_orientations, parts)``, and the kind and first
float of each chunk ``(n,)``. Passed as arguments to the compiled maps, never as constants."""


def chunk_tables(
    backend: Backend,
    within: NDArray[np.int64],
    kinds: NDArray[np.int64],
    starts: NDArray[np.int64],
    like: Any,
) -> ChunkTables:
    """:data:`ChunkTables` on the backend and device of ``like``."""
    return (
        constant(backend, within, like, "int32"),
        constant(backend, kinds, like, "int32"),
        constant(backend, starts, like, "int32"),
    )


def _floats(backend: Backend, tables: ChunkTables, missing: int, rebuilt: bool = False) -> Any:
    """The float of each entry and part of the chunks of ``tables``, ``missing`` for the
    imaginary part of a real entry: built inside the computation from the tables of the
    chunks, so that no array the size of the coefficients is a static table or a constant of a
    compiled program. With ``rebuilt``, the table holds parts read with their sign changed
    (:func:`conjugate_code`): their floats."""
    xp = backend.xp
    within, kinds, starts = tables
    table = xp.take(within, kinds, axis=0)
    first = xp.reshape(starts, (-1, 1, 1))
    absent = xp.full_like(table, missing)
    if rebuilt:
        absent = xp.where(table <= -2, first - table - 2, absent)
    found = xp.where(table >= 0, table + first, absent)
    return xp.reshape(found, (-1,))


def _needs_index(within: NDArray[np.int64], kinds: NDArray[np.int64]) -> bool:
    """Whether chunks of these kinds have a real entry, whose imaginary part is read as 0."""
    return bool((within[np.unique(kinds)] == -1).any())


def _conjugates(within: NDArray[np.int64]) -> bool:
    """Whether a table of :func:`within_chunk` holds parts read with their sign changed
    (:func:`conjugate_code`)."""
    return bool((within <= -2).any())


def unpack(backend: Backend, buffer: Any, spec: Unpack, tables: ChunkTables | None = None) -> Any:
    """The chunks of ``spec`` read from ``buffer`` ``(Nb, n_floats)`` as a dense array
    ``(Nb, n, n_orientations, parts)``, with 0 for the imaginary part of a real entry: a view,
    or one ``take`` whose index is built inside the computation from ``tables``, the
    :data:`ChunkTables` of ``spec`` (made here when not given)."""
    xp = backend.xp
    n_batch = int(buffer.shape[0])
    n, n_o, parts = int(spec.starts.shape[0]), int(spec.within.shape[1]), int(spec.within.shape[2])
    if spec.view is not None:
        start, stop = spec.view
        if stop - start == n * n_o * parts:
            return xp.reshape(buffer[:, start:stop], (n_batch, n, n_o, parts))
        real = xp.reshape(buffer[:, start:stop], (n_batch, n, n_o, 1))
        return xp.concat([real, xp.zeros_like(real)], axis=3) if parts == 2 else real
    if n == 0:
        return xp.zeros((n_batch, 0, n_o, parts), dtype=buffer.dtype, device=device_of(buffer))
    if tables is None:
        tables = chunk_tables(backend, spec.within, spec.kinds, spec.starts, buffer)
    source = with_zero(backend, buffer) if _needs_index(spec.within, spec.kinds) else buffer
    rebuilt = _conjugates(spec.within)
    values = xp.take(source, _floats(backend, tables, int(buffer.shape[1]), rebuilt), axis=1)
    dense = xp.reshape(values, (n_batch, n, n_o, parts))
    if not rebuilt:
        return dense
    # The parts read with their sign changed: the imaginary part of an entry that is the conjugate
    # of the entry read (M-CANON), and in reduced families any part (M-RED-CONJUGATION).
    opposite = xp.take(tables[0], tables[1], axis=0) <= -2
    signed = (spec.within <= -2).any(axis=(0, 1))
    return xp.stack(
        [
            xp.where(opposite[None, ..., p], -dense[..., p], dense[..., p])
            if signed[p]
            else dense[..., p]
            for p in range(parts)
        ],
        axis=-1,
    )


class Pack(NamedTuple):
    """How a dense array ``(Nb, n, n_orientations, 2)`` is written as the floats of a family
    (:func:`pack`)."""

    kinds: NDArray[np.int64]
    """``(n,)``: the kind of each chunk."""
    within: NDArray[np.int64]
    """``(n_kinds, n_orientations, 2)``: :func:`within_chunk`."""
    starts: NDArray[np.int64]
    """``(n,)``: the first float of each chunk, from the first float of the family."""
    n_floats: int
    """The floats of the family."""
    whole: bool = True
    """Whether the chunks are every chunk whose floats are written, in the order of the buffer:
    those of the family, or of a run of it (:func:`pack_runs`), with :attr:`starts` and
    :attr:`n_floats` those of the run; otherwise
    (one orientation shape of a family that has several), the floats of the others are 0."""


def pack_spec(layout: Layout, name: str, rows: NDArray[np.int64] | None = None) -> Pack:
    """The :class:`Pack` of family ``name`` of ``layout``, its chunks in the order of the
    buffer, or of its chunks ``rows`` only, which share one orientation shape."""
    grid = layout.grid(name)
    start, stop = layout.span(name)
    if rows is None:
        return Pack(
            kinds=grid.kinds.astype(np.int64),
            within=within_chunk(grid.real, grid.stored, grid.imaginary),
            starts=layout.chunk_starts(name) - start,
            n_floats=stop - start,
        )
    used, kinds = _own_kinds(grid, rows)
    shape = _shape_of(grid, rows)
    return Pack(
        kinds=kinds,
        within=_within_kinds(grid, shape, used),
        starts=layout.chunk_starts(name)[rows] - start,
        n_floats=stop - start,
        whole=False,
    )


def pack_runs(layout: Layout, name: str) -> tuple[Pack, ...]:
    """The :class:`Pack` of each run of consecutive chunks of family ``name`` of ``layout`` that
    share one orientation shape, in the order of the buffer: the floats of the runs, one after the
    other, are those of the family. One run for a family of one shape, :func:`pack_spec`.

    Runs whose tables of the floats within a chunk are equal share one array (:attr:`Pack.within`,
    the same object), so that the tables grow with the kinds of chunks, not with the runs: a
    tensor product has one run per scale j3 and orientation shape (M-LOWPASS), most of them
    with the same kinds."""
    grid = layout.grid(name)
    mirrored = grid.mirrored
    if grid.shapes is None and mirrored is None:
        return (pack_spec(layout, name),)
    # The chunks that store floats: not those read from the other channel order (M-CANON).
    held = np.arange(grid.n_chunks, dtype=np.int64)
    if mirrored is not None:
        held = np.flatnonzero(~mirrored[grid.kinds]).astype(np.int64)
    if not held.shape[0]:
        return ()
    bounds = [0, int(held.shape[0])]
    if grid.shapes is not None:
        change = np.any(np.diff(grid.shapes[grid.kinds[held]], axis=0) != 0, axis=1)
        bounds = [0, *(np.flatnonzero(change) + 1).tolist(), int(held.shape[0])]
    runs = [_pack_run(layout, name, held[a:b]) for a, b in itertools.pairwise(bounds)]
    shared: dict[tuple[tuple[int, ...], bytes], NDArray[np.int64]] = {}
    return tuple(
        run._replace(within=shared.setdefault((run.within.shape, run.within.tobytes()), run.within))
        for run in runs
    )


def _pack_run(layout: Layout, name: str, rows: NDArray[np.int64]) -> Pack:
    """The :class:`Pack` of the chunks ``rows`` of family ``name`` of ``layout``, in the order of
    the buffer, which share one orientation shape, into their own floats: the chunks between
    them, if any, store nothing (``FamilyGrid.mirrored``)."""
    grid = layout.grid(name)
    found = pack_spec(layout, name, rows)
    return found._replace(
        starts=found.starts - found.starts[:1],
        n_floats=int(grid.floats_per_kind[grid.kinds[rows]].sum()),
        whole=True,
    )


def _single_kind(spec: Pack) -> int | None:
    """The kind of every chunk of ``spec`` when they share one and are the whole family, else
    ``None``."""
    kinds = np.unique(spec.kinds)
    return int(kinds[0]) if kinds.shape[0] == 1 and spec.whole else None


def pack(backend: Backend, dense: Any, spec: Pack, tables: ChunkTables | None = None) -> Any:
    """The floats ``(Nb, n_floats)`` of a family from its dense array ``(Nb, n, n_o, 2)``,
    without the imaginary part of its real entries: a reshape when the chunks are of one kind
    whose entries are all complex or all real, a ``take`` on the orientations when they are of
    one kind, a ``segment_sum`` otherwise (each float receives one value), whose ids are built
    inside the computation from ``tables``, the :data:`ChunkTables` of ``spec`` (made here when
    not given)."""
    xp = backend.xp
    n_batch = int(dense.shape[0])
    n, n_o = int(dense.shape[1]), int(dense.shape[2])
    if n == 0 or spec.n_floats == 0:
        return xp.zeros((n_batch, 0), dtype=dense.dtype, device=device_of(dense))
    kind = _single_kind(spec)
    if kind is not None:
        within = spec.within[kind]
        if (within >= 0).all():
            return xp.reshape(dense, (n_batch, n * n_o * 2))
        if (within[:, 0] >= 0).all() and (within[:, 1] < 0).all():
            return xp.reshape(dense[..., 0], (n_batch, n * n_o))
        keep = np.flatnonzero(within.reshape(-1) >= 0)
        flat = xp.reshape(dense, (n_batch, n, n_o * 2))
        taken = xp.take(flat, constant(backend, keep, dense, "int32"), axis=2)
        return xp.reshape(taken, (n_batch, n * int(keep.shape[0])))
    if tables is None:
        tables = chunk_tables(backend, spec.within, spec.kinds, spec.starts, dense)
    summed = backend.segment_sum(
        xp.reshape(dense, (n_batch, n * n_o * int(dense.shape[3]))),
        1,
        _floats(backend, tables, spec.n_floats),
        spec.n_floats + 1,
    )
    return summed[:, : spec.n_floats]


# ---------------------------------------------------------------------- maps between buffers


class Take(NamedTuple):
    """Positions of one orientation axis, in order, possibly repeated (``select``)."""

    axis: int
    """The axis, among the orientation axes as they are when the step applies."""
    positions: NDArray[np.int64]
    """The positions kept."""
    drop: bool
    """Whether the axis is dropped (one position, given as an integer)."""


class OnOrientations(NamedTuple):
    """A complex linear map on a group of consecutive orientation axes of every chunk (the
    reductions ``iso`` and ``angular_fourier``), in padded CSR form: output position ``p`` of
    the group receives ``Σ_m (real[p, m] + i imaginary[p, m]) x[columns[p, m]]``, the group
    flattened in C order. Rows with fewer entries are padded with weight 0 on their first
    column."""

    axis: int
    """The first axis of the group, among the orientation axes."""
    n_axes: int
    """The number of axes of the group."""
    shape: tuple[int, ...]
    """The shape of the axes that replace the group (``()`` to remove it)."""
    columns: NDArray[np.int64]
    """``(P, M)``."""
    real: NDArray[np.float64]
    """``(P, M)``."""
    imaginary: NDArray[np.float64] | None
    """``(P, M)``, or ``None`` when every weight is real."""


class WithConjugates(NamedTuple):
    """An orientation axis made twice as long: its entries, then their conjugates. On the axis of
    the last filter of 2D and HEALPix data, the 2 L orientations of [0, 2π), the filter turned by
    π giving the conjugate coefficient (maths.md M-RED-CONJUGATION)."""

    axis: int
    """The axis, among the orientation axes as they are when the step applies."""


class MeanOverTurnsTensorProd(NamedTuple):
    """The mean of ``iso`` over the turns of the averaged blocks of a tensor product (maths.md
    M-RED-CONJUGATION, "Tensor products"), on all the orientations of a chunk: output entry p is the
    mean over m of the entries ``columns[p, m]``, conjugated where ``conjugated[p, m]``."""

    shape: tuple[int, ...]
    """The orientation shape of the output."""
    columns: NDArray[np.int64]
    """``(P, M)``: positions among the orientations of the chunk, in C order."""
    conjugated: NDArray[np.bool_]
    """``(P, M)``."""


Step = Take | OnOrientations | WithConjugates | MeanOverTurnsTensorProd


class _Slice(NamedTuple):
    """A family of the output of a :class:`FloatMap` copied from the input: a slice."""

    name: str
    start: int
    stop: int


class _Part(NamedTuple):
    """A family of the output of a :class:`FloatMap` made from chunks of an input family, or
    those of its chunks read from the chunks of one orientation shape (:class:`_Grouped`):
    unpacked, combined across chunks (``mix``), transformed on their orientations
    (``steps``), and packed."""

    name: str
    unpack: Unpack
    mix: tuple[NDArray[np.int64], NDArray[np.float64]] | None
    """``(index, weights)``, each ``(n_out, M)``: output chunk ``i`` is
    ``Σ_m weights[i, m] · unpacked[index[i, m]]``."""
    steps: tuple[Step, ...]
    orientations: tuple[int, ...]
    """The orientation shape of the chunks read, before the steps."""
    pack: Pack
    rows: NDArray[np.int64] | None = None
    """The positions of these chunks among the chunks of the output family, or ``None`` for all
    of them."""


class _Grouped(NamedTuple):
    """A family of the output of a :class:`FloatMap` made from chunks of an input family that
    have several orientation shapes: one shape at a time (tensor products, task T3.6; the
    low-pass scale of single-domain data, maths.md M-LOWPASS)."""

    name: str
    groups: tuple[_Part, ...]
    runs: bool
    """Whether the groups are consecutive runs of the chunks of the output family, so that
    their floats follow one another; otherwise each group is packed into the floats of the
    family, those of the other groups left 0, and the groups are summed, each float receiving one
    value."""


@dataclass(frozen=True, eq=False)
class FloatMap:
    """A static linear map from a buffer of one layout to a buffer of :attr:`layout` (reference,
    §10.5.6), one part per output family."""

    layout: Layout
    parts: tuple[_Slice | _Part | _Grouped, ...]


class Copy(NamedTuple):
    """A family kept as it is."""

    name: str


class Chunked(NamedTuple):
    """A family made from the chunks of the input family of the same name: output chunk ``i``
    (row ``i`` of ``chunks.grid``) is ``Σ_m weights[i, m] · input chunk sources[i, m]`` (a
    plain gather when ``weights`` is ``None``), then ``steps`` act on its orientations. The
    builder gives the kinds of the output chunks and their levels in ``chunks``."""

    chunks: FamilyChunks
    sources: NDArray[np.int64]
    """``(n, M)``: the input chunks of one output chunk share one orientation shape."""
    weights: NDArray[np.float64] | None
    """``(n, M)``, or ``None`` with ``M`` = 1."""
    steps: Mapping[tuple[int, ...], tuple[Step, ...]] = MappingProxyType({})
    """The steps, for each orientation shape of the input chunks; none for a shape without an
    entry."""
    labels: NDArray[np.int64] | None = None
    """``(n,)``: where the orientation shape does not say which steps a chunk takes, the position of
    its steps in ``labelled``, in place of ``steps``: with one orientation along an axis, a chunk
    of the low-pass scale has the orientation shape of the others."""
    labelled: tuple[tuple[Step, ...], ...] = ()
    """The steps of each label."""


def make_map(layout: Layout, specs: Sequence[Copy | Chunked]) -> FloatMap:
    """The :class:`FloatMap` from a buffer of ``layout`` that makes the families of ``specs``,
    in this order."""
    families = [
        layout.chunked(spec.name) if isinstance(spec, Copy) else spec.chunks for spec in specs
    ]
    out_layout, orders = build_layout(families)
    parts: list[_Slice | _Part | _Grouped] = []
    for spec, order in zip(specs, orders, strict=True):
        if isinstance(spec, Copy):
            if not np.array_equal(order, np.arange(order.shape[0])):
                raise ValueError(f"{spec.name}: a copied family keeps its order.")
            parts.append(_Slice(spec.name, *layout.span(spec.name)))
            continue
        name = spec.chunks.grid.name
        sources = spec.sources[order]
        if layout.grid(name).shapes is not None or spec.labels is not None:
            weights = None if spec.weights is None else spec.weights[order]
            labels = None if spec.labels is None else spec.labels[order]
            parts.append(_grouped(layout, out_layout, name, spec, sources, weights, labels))
            continue
        if spec.weights is None:
            read = unpack_spec(layout, name, sources[:, 0])
            mix = None
        else:
            read = unpack_spec(layout, name, np.arange(layout.grid(name).n_chunks))
            mix = (sources, spec.weights[order])
        orientations = layout.grid(name).orientations
        steps = spec.steps.get(orientations, ())
        parts.append(_Part(name, read, mix, steps, orientations, pack_spec(out_layout, name)))
    return FloatMap(layout=out_layout, parts=tuple(parts))


def _grouped(
    layout: Layout,
    out_layout: Layout,
    name: str,
    spec: Chunked,
    sources: NDArray[np.int64],
    weights: NDArray[np.float64] | None,
    labels: NDArray[np.int64] | None = None,
) -> _Grouped:
    """The :class:`_Grouped` part of a family with several orientation shapes, its output chunks
    grouped by the shape of the chunks they read, and by ``labels`` when they are given:
    ``sources``, ``weights`` and ``labels`` are those of ``spec`` in the order of the output."""
    by_shape = [
        (shape, rows, spec.steps.get(shape, ()))
        for shape, rows in layout.grid(name).shape_groups(sources[:, 0])
    ]
    if labels is not None:
        by_shape = _by_label(layout.grid(name), sources[:, 0], labels, spec.labelled)
    rows_in_order = np.concatenate([np.zeros(0, dtype=np.int64), *(g[1] for g in by_shape)])
    runs = np.array_equal(rows_in_order, np.arange(sources.shape[0]))
    groups: list[_Part] = []
    for shape, rows, steps in by_shape:
        if weights is None:
            read, mix = unpack_spec(layout, name, sources[rows, 0]), None
        else:
            chunks, index = np.unique(sources[rows], return_inverse=True)
            read = unpack_spec(layout, name, chunks)
            mix = (index.reshape(rows.shape[0], -1).astype(np.int64), weights[rows])
        groups.append(
            _Part(
                name=name,
                unpack=read,
                mix=mix,
                steps=steps,
                orientations=shape,
                pack=_pack_run(
                    out_layout, name, np.arange(int(rows[0]), int(rows[-1]) + 1, dtype=np.int64)
                )
                if runs
                else pack_spec(out_layout, name, rows),
                rows=rows,
            )
        )
    return _Grouped(name, tuple(groups), runs)


def _by_label(
    grid: FamilyGrid,
    sources: NDArray[np.int64],
    labels: NDArray[np.int64],
    labelled: Sequence[tuple[Step, ...]],
) -> list[tuple[tuple[int, ...], NDArray[np.int64], tuple[Step, ...]]]:
    """The output chunks grouped by ``labels``, which decide the shape of the chunks they read: the
    shape, the output chunks and the steps of each group. The groups are the consecutive runs of
    one label, in the order of the buffer, so that a map reads and writes one scale j3 at a time
    and never holds the dense chunks of all of them (a tensor product of three blocks). Where the
    labels alternate, so that a run holds fewer than 8 chunks on average, each label is one group:
    a map of many tiny parts would cost more than the memory it saves, that of a small family."""
    bounds = [0, *(np.flatnonzero(np.diff(labels)) + 1).tolist(), int(labels.shape[0])]
    runs = [np.arange(a, b, dtype=np.int64) for a, b in itertools.pairwise(bounds) if b > a]
    distinct = np.unique(labels).tolist()
    if 8 * len(runs) > labels.shape[0]:
        runs = [np.flatnonzero(labels == label).astype(np.int64) for label in distinct]
    return [
        (grid.kind_shape(int(grid.kinds[sources[rows[0]]])), rows, labelled[int(labels[rows[0]])])
        for rows in runs
    ]


def group_sizes(shape: tuple[int, ...], axis: int, n_axes: int) -> tuple[int, int, int]:
    """The sizes of the axes of ``shape`` before the group ``axis`` … ``axis + n_axes - 1``, of
    the group, and after it: ``shape`` read as three axes, the group in the middle."""
    return (
        int(np.prod(shape[:axis], dtype=np.int64)),
        int(np.prod(shape[axis : axis + n_axes], dtype=np.int64)),
        int(np.prod(shape[axis + n_axes :], dtype=np.int64)),
    )


def _apply_on_orientations(
    backend: Backend, dense: Any, step: OnOrientations, shape: tuple[int, ...]
) -> Any:
    """``step`` applied to ``dense`` ``(Nb, n, *shape, 2)``."""
    xp = backend.xp
    n_batch, n = int(dense.shape[0]), int(dense.shape[1])
    before, group, after = group_sizes(shape, step.axis, step.n_axes)
    x = xp.reshape(dense, (n_batch, n, before, group, after, 2))
    rows, width = step.columns.shape
    index = constant(backend, step.columns.reshape(rows, 1, width), dense, "int32")

    def weighted(w: NDArray[np.float64]) -> Any:
        weight = constant(backend, w.reshape(rows, 1, width), dense, dtype_name(dense))
        return xp.reshape(
            backend.gather_weighted(x, 3, index, weight), (n_batch, n, before, rows, after, 2)
        )

    a = weighted(step.real)
    if step.imaginary is not None:
        b = weighted(step.imaginary)
        a = xp.stack([a[..., 0] - b[..., 1], b[..., 0] + a[..., 1]], axis=-1)
    new = (*shape[: step.axis], *step.shape, *shape[step.axis + step.n_axes :])
    return xp.reshape(a, (n_batch, n, *new, 2))


def _apply_mean_tensor_prod(backend: Backend, dense: Any, step: MeanOverTurnsTensorProd) -> Any:
    """``step`` applied to ``dense`` ``(Nb, n, …, 2)``: the real and the imaginary parts apart, the
    second with a weight of the opposite sign where an entry is read as its conjugate."""
    xp = backend.xp
    n_batch, n = int(dense.shape[0]), int(dense.shape[1])
    rows, width = step.columns.shape
    x = xp.reshape(dense, (n_batch, n, -1, 1, 2))
    index = constant(backend, step.columns.reshape(rows, 1, width), dense, "int32")
    parts = []
    for part, weights in enumerate(
        (np.full(step.columns.shape, 1.0 / width), np.where(step.conjugated, -1.0, 1.0) / width)
    ):
        weight = constant(backend, weights.reshape(rows, 1, width), dense, dtype_name(dense))
        parts.append(backend.gather_weighted(x[..., part], 2, index, weight))
    return xp.reshape(xp.stack(parts, axis=-1), (n_batch, n, *step.shape, 2))


MapTables = tuple[Any, ...]
"""For each part of a :class:`FloatMap`, the :data:`ChunkTables` of its unpacking and of its
packing (``None`` for a slice; one such pair per group for a family with several orientation
shapes): the arguments of a compiled map (:func:`map_tables`)."""


def _pair(backend: Backend, read: Unpack, write: Pack, like: Any) -> tuple[Any, Any]:
    return (
        chunk_tables(backend, read.within, read.kinds, read.starts, like),
        chunk_tables(backend, write.within, write.kinds, write.starts, like),
    )


def map_tables(backend: Backend, transform: FloatMap, like: Any) -> MapTables:
    """The :data:`MapTables` of ``transform`` on the backend and device of ``like``: tables of
    one row per chunk, made when the map is applied and passed to it as arguments."""
    return tuple(
        None
        if isinstance(part, _Slice)
        else tuple(_pair(backend, g.unpack, g.pack, like) for g in part.groups)
        if isinstance(part, _Grouped)
        else _pair(backend, part.unpack, part.pack, like)
        for part in transform.parts
    )


def apply(
    backend: Backend,
    buffer: Any,
    transform: FloatMap,
    scale: Mapping[str, Callable[..., Any]] | None = None,
    tables: MapTables | None = None,
) -> Any:
    """The buffer ``(Nb, n)`` mapped by ``transform``: ``(Nb, transform.layout.n_floats)``.
    ``scale`` may give, for a family made from chunks, a function applied to its dense array
    ``(Nb, n, n_orientations, 2)`` before it is packed (the divisors of the normalisation),
    called with that array and the position of its group of chunks (0 for a family of one
    orientation shape; ``_Grouped``). ``tables`` are the
    :func:`map_tables` of ``transform``, made here when not given."""
    xp = backend.xp
    scale = {} if scale is None else scale
    found = map_tables(backend, transform, buffer) if tables is None else tables
    pieces: list[Any] = []
    for part, part_tables in zip(transform.parts, found, strict=True):
        if isinstance(part, _Slice):
            pieces.append(buffer[:, part.start : part.stop])
            continue
        if part_tables is None:
            raise ValueError(f"{part.name}: the tables of a map made from chunks are missing.")
        if isinstance(part, _Grouped):
            pieces.append(_apply_groups(backend, buffer, transform, part, scale, part_tables))
            continue
        pieces.append(_apply_part(backend, buffer, part, scale, part_tables, 0))
    return pieces[0] if len(pieces) == 1 else xp.concat(pieces, axis=1)


def _apply_part(
    backend: Backend,
    buffer: Any,
    part: _Part,
    scale: Mapping[str, Callable[..., Any]],
    tables: Any,
    group: int,
) -> Any:
    """The floats of ``part``: its chunks unpacked, combined, transformed on their orientations,
    scaled by the function of its family (called with ``group``, its position among the groups of
    the family), and packed."""
    xp = backend.xp
    read_tables, write_tables = tables
    dense = unpack(backend, buffer, part.unpack, read_tables)
    if part.mix is not None:
        index, weights = part.mix
        rows, width = index.shape
        n_batch, n_o = int(dense.shape[0]), int(dense.shape[2])
        dense = xp.reshape(
            backend.gather_weighted(
                dense,
                1,
                constant(backend, index.reshape(rows, 1, width), buffer, "int32"),
                constant(backend, weights.reshape(rows, 1, width), buffer, dtype_name(buffer)),
            ),
            (n_batch, rows, n_o, 2),
        )
    if part.steps:
        dense = _apply_steps(backend, dense, part.steps, part.orientations)
    if part.name in scale:
        dense = scale[part.name](dense, group)
    n_batch, n, n_o = int(dense.shape[0]), int(dense.shape[1]), int(part.pack.within.shape[1])
    return pack(backend, xp.reshape(dense, (n_batch, n, n_o, 2)), part.pack, write_tables)


def _apply_groups(
    backend: Backend,
    buffer: Any,
    transform: FloatMap,
    part: _Grouped,
    scale: Mapping[str, Callable[..., Any]],
    tables: Any,
) -> Any:
    """The floats of a family with several orientation shapes, one group at a time
    (:func:`_apply_part`): one after the other, or summed (``_Grouped.runs``)."""
    xp = backend.xp
    if not part.groups:
        start, stop = transform.layout.span(part.name)
        shape = (int(buffer.shape[0]), stop - start)
        return xp.zeros(shape, dtype=buffer.dtype, device=device_of(buffer))
    found = [
        _apply_part(backend, buffer, group, scale, of_group, i)
        for i, (group, of_group) in enumerate(zip(part.groups, tables, strict=True))
    ]
    if part.runs:
        return xp.concat(found, axis=1)
    total = found[0]
    for packed in found[1:]:
        total = total + packed
    return total


def _apply_steps(
    backend: Backend, dense: Any, steps: Sequence[Step], shape: tuple[int, ...]
) -> Any:
    """``steps`` applied in order to ``dense`` ``(Nb, n, n_o, 2)``, whose orientations have
    the shape ``shape``."""
    xp = backend.xp
    n_batch, n = int(dense.shape[0]), int(dense.shape[1])
    x = xp.reshape(dense, (n_batch, n, *shape, 2))
    for step in steps:
        if isinstance(step, Take):
            x = xp.take(x, constant(backend, step.positions, dense, "int32"), axis=2 + step.axis)
            if step.drop:
                shape = (*shape[: step.axis], *shape[step.axis + 1 :])
                x = xp.reshape(x, (n_batch, n, *shape, 2))
            else:
                shape = (*shape[: step.axis], int(step.positions.shape[0]), *shape[step.axis + 1 :])
        elif isinstance(step, MeanOverTurnsTensorProd):
            x = _apply_mean_tensor_prod(backend, x, step)
            shape = step.shape
        elif isinstance(step, WithConjugates):
            conjugates = xp.stack([x[..., 0], -x[..., 1]], axis=-1)
            x = xp.concat([x, conjugates], axis=2 + step.axis)
            shape = (*shape[: step.axis], 2 * shape[step.axis], *shape[step.axis + 1 :])
        else:
            x = _apply_on_orientations(backend, x, step, shape)
            shape = (*shape[: step.axis], *step.shape, *shape[step.axis + step.n_axes :])
    return x


# ---------------------------------------------------------------------- reading the buffer


def with_zero(backend: Backend, buffer: Any) -> Any:
    """The buffer with one more float, 0, at position ``n_floats``: the imaginary part read for
    a real entry."""
    xp = backend.xp
    return xp.concat([buffer, xp.zeros_like(buffer[:, :1])], axis=1)


def grid_order(grid: FamilyGrid) -> NDArray[np.int64]:
    """The chunks of ``grid`` in the order of its full grid (C order of the chunk axes)."""
    order: NDArray[np.int64] = np.argsort(
        flat_positions(grid.chunks.astype(np.int64), grid.chunk_shape), kind="stable"
    ).astype(np.int64)
    return order


def full_grid(backend: Backend, buffer: Any, layout: Layout, name: str) -> Any:
    """The full-grid view of family ``name`` (reference, §10.5.5): STL's shape, NaN where no
    coefficient exists, complex for S1 to S4 with imaginary part 0 for the real entries. The
    chunks are placed in the grid of the chunk axes with ``scatter_to_grid``, their
    orientations carried along; for :meth:`STStatistics.full_grid` only."""
    xp = backend.xp
    grid = layout.grid(name)
    n_batch = int(buffer.shape[0])
    parts = 2 if grid.is_complex else 1
    if grid.n_chunks == 0:
        nan_shape = (n_batch, *grid.shape, parts)
        nan = xp.full(nan_shape, float("nan"), dtype=buffer.dtype, device=device_of(buffer))
        return backend.real_pairs_to_complex(nan) if grid.is_complex else nan[..., 0]
    k, n_axes = grid.n_chunk_axes, len(grid.orientations)
    chunks = grid.chunks
    if grid.shapes is None:
        dense = unpack(backend, buffer, unpack_spec(layout, name, np.arange(grid.n_chunks), parts))
    else:
        # One orientation shape at a time, padded with NaN to the orientations of the family.
        groups = grid.shape_groups(np.arange(grid.n_chunks))
        pieces = []
        for shape, rows in groups:
            found = unpack(backend, buffer, unpack_spec(layout, name, rows, parts))
            found = xp.reshape(found, (n_batch, int(rows.shape[0]), *shape, parts))
            pieces.append(
                xp.reshape(
                    pad_nan(backend, found, grid.orientations, grid.positions_in(shape)),
                    (n_batch, int(rows.shape[0]), grid.n_orientations, parts),
                )
            )
        dense = xp.concat(pieces, axis=1)
        chunks = grid.chunks[np.concatenate([rows for _, rows in groups])]
    if k == 0:
        placed = xp.reshape(dense, (n_batch, *grid.orientations, parts))
    else:
        # The real and imaginary parts are scattered apart, so that both are NaN outside.
        carried = xp.reshape(
            xp.permute_dims(dense, (0, 2, 3, 1)),
            (n_batch, *grid.orientations, parts, grid.n_chunks),
        )
        index = [constant(backend, column, buffer, "int32") for column in chunks.T]
        scattered = backend.scatter_to_grid(carried, index, grid.chunk_shape)
        order = (0, *range(2 + n_axes, 2 + n_axes + k), *range(1, 1 + n_axes), 1 + n_axes)
        placed = xp.permute_dims(scattered, order)
    return backend.real_pairs_to_complex(placed) if grid.is_complex else placed[..., 0]


def pad_nan(
    backend: Backend,
    x: Any,
    orientations: tuple[int, ...],
    held: tuple[tuple[int, ...], ...] | None = None,
) -> Any:
    """``x`` ``(Nb, n, *shape, parts)``, ``shape`` a corner of ``orientations``, padded with NaN
    to ``(Nb, n, *orientations, parts)``, on the device of ``x``. ``held`` gives the positions of
    the entries of ``x`` along each axis (``FamilyGrid.positions_in``), the first ones by
    default."""
    xp = backend.xp
    device = device_of(x)
    for axis, size in enumerate(orientations):
        found = int(x.shape[2 + axis])
        if found < size:
            pad_shape = (*x.shape[: 2 + axis], size - found, *x.shape[3 + axis :])
            nan = xp.full(pad_shape, float("nan"), dtype=x.dtype, device=device)
            x = xp.concat([x, nan], axis=2 + axis)
            if held is not None and held[axis] != tuple(range(found)):
                # Position p reads its entry of x, or, where x has none, the first NaN.
                at = {p: i for i, p in enumerate(held[axis])}
                index = np.array([at.get(p, found) for p in range(size)], dtype=np.int64)
                x = xp.take(x, constant(backend, index, x, "int32"), axis=2 + axis)
    return x


def full_grid_bytes(layout: Layout, name: str, n_batch: int, itemsize: int) -> int:
    """The bytes of the full-grid view of family ``name`` for ``n_batch`` batch elements, in a
    real dtype of ``itemsize`` bytes (twice that for a complex family): what ``full_grid``
    would allocate, computed from the shape alone."""
    grid = layout.grid(name)
    size = n_batch * int(np.prod(grid.shape, dtype=np.int64)) * itemsize
    return size * (2 if grid.is_complex else 1)


# ---------------------------------------------------------------------- storage


def payload(layout: Layout) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """The arrays and the JSON description of ``layout``, for ``estel.io``: its chunks."""
    arrays: dict[str, NDArray[Any]] = {}
    for i, grid in enumerate(layout.grids):
        arrays = {
            **arrays,
            f"family__{i}__chunks": np.asarray(grid.chunks),
            f"family__{i}__kinds": np.asarray(grid.kinds),
            f"family__{i}__real": np.asarray(grid.real),
            **{
                f"family__{i}__{name}": np.asarray(getattr(grid, name))
                for name in KIND_TABLES[1:]
                if getattr(grid, name) is not None
            },
        }
    content = {
        "families": [
            {
                "name": g.name,
                "axes": list(g.axes),
                "coords": [list(c) for c in g.coords],
                "is_complex": g.is_complex,
                "n_chunk_axes": g.n_chunk_axes,
                **({} if g.partial is None else {"partial": [list(p) for p in g.partial]}),
                **({"fixed": [list(f) for f in g.fixed]} if g.fixed else {}),
                **(
                    {}
                    if g.turns is None
                    else {"turns": {k: list(v) for k, v in g.turns._asdict().items()}}
                ),
            }
            for g in layout.grids
        ],
        "segments": [
            {
                "family": s.family,
                "level": list(s.level),
                "index_names": list(s.index_names),
                "first_chunk": s.first_chunk,
                "n_chunks": s.n_chunks,
                "orientations": list(s.orientations),
                "offset": s.offset,
                "n_floats": s.n_floats,
            }
            for s in layout.segments
        ],
        "n_floats": layout.n_floats,
    }
    return arrays, content


def from_payload(arrays: dict[str, NDArray[Any]], content: dict[str, Any]) -> Layout:
    """The layout written by :func:`payload`."""
    grids = tuple(
        FamilyGrid(
            name=family["name"],
            axes=tuple(family["axes"]),
            coords=tuple(tuple(int(i) for i in c) for c in family["coords"]),
            is_complex=bool(family["is_complex"]),
            n_chunk_axes=int(family["n_chunk_axes"]),
            chunks=arrays[f"family__{i}__chunks"],
            kinds=arrays[f"family__{i}__kinds"],
            real=arrays[f"family__{i}__real"].astype(bool),
            shapes=arrays.get(f"family__{i}__shapes"),
            partial=tuple(tuple(int(p) for p in held) for held in family["partial"])
            if "partial" in family
            else None,
            turned=arrays.get(f"family__{i}__turned"),
            exchanged=arrays.get(f"family__{i}__exchanged"),
            sources=arrays.get(f"family__{i}__sources"),
            links=arrays.get(f"family__{i}__links"),
            imaginary=arrays.get(f"family__{i}__imaginary"),
            fixed=tuple((str(axis), int(at)) for axis, at in family.get("fixed", [])),
            patterns=arrays.get(f"family__{i}__patterns"),
            turns=IsoBlocksTensorProd(
                **{k: tuple(int(n) for n in v) for k, v in family["turns"].items()}
            )
            if "turns" in family
            else None,
        )
        for i, family in enumerate(content["families"])
    )
    by_name = {g.name: g for g in grids}
    segments = tuple(
        Segment(
            family=s["family"],
            level=tuple(int(d) for d in s["level"]),
            index_names=tuple(s["index_names"]),
            chunks=by_name[s["family"]].chunks[
                int(s["first_chunk"]) : int(s["first_chunk"]) + int(s["n_chunks"])
            ],
            orientations=tuple(int(n) for n in s["orientations"]),
            offset=int(s["offset"]),
            n_floats=int(s["n_floats"]),
            first_chunk=int(s["first_chunk"]),
        )
        for s in content["segments"]
    )
    return Layout(grids=grids, segments=segments, n_floats=int(content["n_floats"]))
