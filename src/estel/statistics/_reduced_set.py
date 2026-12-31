"""The canonical set of the reduced statistics of 1D, 2D and HEALPix data (maths.md
M-RED-CONJUGATION, "The canonical set of reduced statistics"; register card LF32): which entries of
a reduced family are stored, which are read from another one, conjugated or with the opposite sign,
and which parts are null by construction.

After a reduction, two symmetries at most link the entries of a family, each its own inverse, and
they commute, so that an entry has at most four forms, all written here (:func:`_forms`):

* A, within one channel pair and one combination of scales: the real part that ``iso`` keeps; the
  harmonics h and -h, taken along every axis at once, of a real sequence after ``iso``, or of
  coefficients conjugated across π without it, where an odd harmonic of the last filter carries an
  imaginary part and changes sign; an entry real before the reduction;
* B, the Hermitian symmetry of S4 at j1 = j2 (M-CANON), which exchanges the two channels and the two
  first filters.

A group keeps its first entry in the order of the reduced grid, among those that
``angular_harmonics`` leaves. The rule depends on the kind of a chunk only: whether it is an auto
term, whether j1 = j2, and which of its filters are at the low-pass scale. The tables have one row
per kind (``FamilyGrid.real``, ``sources``, ``links``, ``imaginary``).
"""

from __future__ import annotations

import functools
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ._grid import CONJUGATED, N_FILTERS, NEGATED, OTHER_ORDER, FamilyGrid
from ._layout import mirror_chunks

Shape = tuple[int, ...]


class Reduction(NamedTuple):
    """What was applied to the orientations of a family, on which data."""

    iso: bool
    """Whether ``iso`` was applied."""
    harmonics: int | None
    """The harmonics that ``angular_fourier`` keeps along each axis (all of an axis that has
    fewer), or ``None`` without it."""
    n_orientations: int
    """L."""
    rotating: bool
    """Whether the orientations are rotations of one filter that cover [0, π), those of 2D and
    HEALPix data; False for 1D data, where the orientation 0 alone is left."""

    def periods(self, name: str) -> Shape:
        """The number of entries of each orientation axis of the reduced family ``name`` before
        ``harmonics`` truncates it: L for the orientations of a first filter and for the differences
        of orientations, 2 L for the harmonics of the last filter without ``iso``, 1 in 1D."""
        if name in ("S1", "S2"):
            return () if self.iso else (self.n_orientations if self.rotating else 1,)
        n = self.n_orientations if self.rotating else 1
        n_axes = N_FILTERS[name] - int(self.iso)
        last = 2 * n if self.rotating and not self.iso else n
        return (n,) * (n_axes - 1) + (last,)

    def sizes(self, name: str) -> Shape:
        """The number of entries kept along each orientation axis of the reduced family ``name``."""
        periods = self.periods(name)
        if self.harmonics is None or name in ("S1", "S2"):
            return periods
        return tuple(min(n, self.harmonics) for n in periods)


class _Kind(NamedTuple):
    """What the symmetries of a chunk of a reduced family depend on."""

    auto: bool
    """Whether c1 = c2."""
    second: bool
    """Whether the chunk is the second of its two channel orders in the grid, the first one being
    there too: at j1 = j2 its entries are read from that chunk, where it holds them."""
    same: bool
    """Whether j1 = j2, in S4."""
    lowpass: tuple[bool, ...]
    """Whether each filter is at the low-pass scale, the last filter last."""


class _Form(NamedTuple):
    """An entry that each entry of a chunk is equal to, up to a conjugation and a sign, whatever
    the real data."""

    angles: NDArray[np.int64]
    """``(n_axes, m)``: its position along each orientation axis."""
    conjugated: bool
    negated: NDArray[np.bool_]
    """``(m,)``."""
    exchanged: bool
    """Whether it is in the chunk of the other channel order."""


def _forms(
    name: str, how: Reduction, kind: _Kind, periods: Shape, angles: NDArray[np.int64]
) -> list[_Form]:
    """The forms of the entries at ``angles`` ``(n_axes, m)`` of a chunk of ``kind``: each itself,
    then by A, by B and by both (the module's docstring). ``periods`` is the number of entries of
    each axis of this chunk, 1 along that of a filter at the low-pass scale, -0 being 0."""
    m = int(angles.shape[1])
    no = np.zeros(m, dtype=bool)
    itself = _Form(angles, False, no, False)
    periods_of = np.array(periods, dtype=np.int64).reshape(-1, 1)
    # An odd harmonic of the last filter over [0, 2π) is that of the imaginary parts.
    alone = how.rotating and how.harmonics is not None and not how.iso
    first_layer = name in ("S1", "S2")
    odd = angles[-1] % 2 == 1 if alone and not first_layer else no

    def by_a(form: _Form) -> _Form | None:
        if first_layer:
            real = kind.auto or kind.lowpass[-1] or (how.rotating and how.iso)
            return form._replace(conjugated=not form.conjugated) if real else None
        if not how.rotating:
            real = kind.lowpass[-1]
            return form._replace(conjugated=not form.conjugated) if real else None
        opposite = form.angles if how.harmonics is None else -form.angles % periods_of
        return _Form(opposite, not form.conjugated, form.negated ^ odd, form.exchanged)

    def by_b(form: _Form) -> _Form | None:
        if not (kind.same and (kind.auto or kind.second)):
            return None
        exchanged = form.exchanged != (not kind.auto)
        if not how.rotating:
            return form._replace(conjugated=not form.conjugated, exchanged=exchanged)
        first, *_, last = form.angles
        if how.iso and how.harmonics is None:  # (d2, d3) and (-d2, d3 - d2)
            turned = np.stack([-first, last - first]) % periods_of
            return form._replace(angles=turned, exchanged=exchanged)
        if how.iso:  # (h2, h3) and (-h2 - h3, h3)
            turned = np.stack([-first - last, last]) % periods_of
            return form._replace(angles=turned, exchanged=exchanged)
        turned = form.angles[[1, 0, 2]]  # (h1, h2, h3) and (h2, h1, h3)
        return _Form(turned, form.conjugated, form.negated ^ odd, exchanged)

    a, b = by_a(itself), by_b(itself)
    both = None if a is None else by_b(a)
    return [form for form in (itself, a, b, both) if form is not None]


Row = tuple[Shape, NDArray[np.bool_], NDArray[np.int32], NDArray[np.uint8], NDArray[np.bool_]]


@functools.lru_cache(maxsize=512)
def _row(name: str, how: Reduction, kind: _Kind) -> Row:
    """One row of each table of ``FamilyGrid`` for the chunks of ``kind``: their orientation shape,
    then ``real``, ``sources``, ``links`` and ``imaginary``, over the orientations of the family."""
    sizes = how.sizes(name)
    # The filter of each axis: the last ones of the family (those after the first with iso).
    lowpass = kind.lowpass[len(kind.lowpass) - len(sizes) :]
    periods = tuple(1 if low else n for low, n in zip(lowpass, how.periods(name), strict=True))
    shape = tuple(min(n, size) for n, size in zip(periods, sizes, strict=True))
    n = int(np.prod(sizes, dtype=np.int64))
    angles = np.indices(sizes).reshape(len(sizes), n).astype(np.int64)
    limits = np.array(shape, dtype=np.int64).reshape(-1, 1)
    exists = (angles < limits).all(axis=0)
    own = np.arange(n, dtype=np.int64)
    forms = _forms(name, how, kind, periods, angles)
    # For each form: whether the harmonics kept leave it, its position, and its rank in the order of
    # the grid, the chunk of the other channel order coming first; at one position, a copy before a
    # conjugate, and the same sign before the opposite one.
    left = [(form.angles < limits).all(axis=0) for form in forms]
    at = [
        np.where(ok, _flat(np.where(ok, form.angles, 0), sizes), own)
        for ok, form in zip(left, forms, strict=True)
    ]
    ranks = np.stack(
        [
            np.where(
                ok, 4 * (p + (0 if f.exchanged else n)) + 2 * int(f.conjugated) + f.negated, 8 * n
            )
            for ok, p, f in zip(left, at, forms, strict=True)
        ]
    )
    best = np.argmin(ranks, axis=0)
    links = np.stack(
        [
            CONJUGATED * int(f.conjugated) + NEGATED * f.negated + OTHER_ORDER * int(f.exchanged)
            for f in forms
        ]
    )
    # How an entry is itself: with a conjugation it is real; with a conjugation and the opposite
    # sign its real part is null; with the opposite sign alone it is 0.
    ways = [
        (ok & (p == own) & (not f.exchanged), f) for ok, p, f in zip(left, at, forms, strict=True)
    ]
    none = np.zeros(n, dtype=bool)
    real = functools.reduce(np.logical_or, (w & ~f.negated for w, f in ways if f.conjugated), none)
    imaginary = functools.reduce(
        np.logical_or, (w & f.negated for w, f in ways if f.conjugated), none
    )
    null = functools.reduce(
        np.logical_or, (w & f.negated for w, f in ways if not f.conjugated), none
    ) | (real & imaginary)
    keeps = null | ~exists
    return (
        shape,
        (real | null) & exists,
        np.where(keeps, own, np.stack(at)[best, own]).astype(np.int32),
        np.where(keeps, 0, links[best, own]).astype(np.uint8),
        (imaginary | null) & exists,
    )


def _flat(angles: NDArray[np.int64], sizes: Shape) -> NDArray[np.int64]:
    """The positions ``angles`` ``(n_axes, m)`` flattened in the C order of ``sizes``."""
    if not sizes:
        return np.zeros(angles.shape[1], dtype=np.int64)
    found: NDArray[np.int64] = np.ravel_multi_index(tuple(angles), sizes).astype(np.int64)
    return found


def reduced_family(
    family: FamilyGrid,
    how: Reduction,
    lowpass: NDArray[np.bool_],
    same: NDArray[np.bool_],
    *,
    axes: tuple[str, ...],
    coords: tuple[tuple[int, ...], ...],
    chunks: NDArray[Any],
) -> FamilyGrid:
    """``family`` once reduced by ``how``, with the axes ``axes``, their coordinates ``coords`` and
    the chunks ``chunks``: the kinds of its chunks and their tables (:func:`_row`).

    ``lowpass`` ``(n_chunks, n_filters)`` says which filters of each chunk are at the low-pass
    scale, and ``same`` ``(n_chunks,)`` where j1 = j2 in S4: ``scale_cosine`` writes them another
    way."""
    n_o = int(np.prod([len(c) for c in coords[family.n_chunk_axes :]], dtype=np.int64))
    grid = family.replace(
        axes=axes,
        coords=coords,
        chunks=chunks,
        kinds=np.zeros(chunks.shape[0], dtype=np.int32),
        real=np.zeros((1, n_o), dtype=bool),
        **dict.fromkeys(
            ("shapes", "partial", "turned", "exchanged", "sources", "links", "imaginary")
        ),
    )
    c1, c2 = grid.original("c1"), grid.original("c2")
    auto = c1 == c2
    second = np.zeros(grid.n_chunks, dtype=bool)
    # Both channel orders, as the axes hold them: not after a selection that restricts them, whose
    # chunks store their own entries (M-CANON, "Selections").
    if grid.axes[:2] == ("c1", "c2") and grid.coords[0] == grid.coords[1]:
        both = mirror_chunks(grid, np.arange(grid.n_chunks, dtype=np.int64)) >= 0
        second = both & ~auto & same & (grid.chunks[:, 0] > grid.chunks[:, 1])
    keys = np.concatenate([np.stack([auto, second, same], axis=1), lowpass], axis=1)
    distinct = np.zeros((0, keys.shape[1]), dtype=bool)
    kinds = np.zeros(0, dtype=np.int64)
    if grid.n_chunks:
        distinct, kinds = np.unique(keys, axis=0, return_inverse=True)
    rows = [
        _row(grid.name, how, _Kind(key[0], key[1], key[2], tuple(key[3:])))
        for key in distinct.tolist()
    ]
    n, n_axes = grid.n_orientations, len(grid.orientations)
    return grid.replace(
        kinds=kinds.reshape(-1).astype(np.int32),
        real=np.array([r[1] for r in rows], dtype=bool).reshape(len(rows), n),
        shapes=np.array([r[0] for r in rows], dtype=np.int32).reshape(len(rows), n_axes),
        sources=np.array([r[2] for r in rows], dtype=np.int32).reshape(len(rows), n),
        links=np.array([r[3] for r in rows], dtype=np.uint8).reshape(len(rows), n),
        imaginary=np.array([r[4] for r in rows], dtype=bool).reshape(len(rows), n),
    )
