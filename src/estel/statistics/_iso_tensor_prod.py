"""The rule of ``iso`` on tensor products (maths.md M-RED-CONJUGATION, "Tensor products"; register
card LF26): the average over the turns of the averaged blocks, and the canonical set of the result.

The orientation of a filter over the full turn is one m_a per block, 0 ≤ m_a < N_a: the 2 L_a
rotations of a 2D block, the two signs of a 1D block. Half a turn in every block that the filter
takes at a wavelet scale gives the conjugate filter: the same coefficient for a first filter, whose
modulus is the same, the conjugate for the last one. The grids hold the axis of block a over
n_a entries, N_a or N_a / 2, so every orientation is read on them, itself or through its conjugate.

Everything here is a function of the blocks (:class:`IsoBlocksTensorProd`) and of the pattern of a
chunk, the blocks that each of its filters takes at a wavelet scale. A family of a product of three
blocks has up to 90 kinds of chunks of 1,024 orientations after ``iso`` (2D+1D+1D, L = (4, 2, 2)): a layout
holds the pattern of each kind, a few booleans, and the entry that each entry is read from is
derived on demand (:func:`read_row_tensor_prod`, cached), as for the statistics that are not reduced
(``_grid._read_row``). NumPy only; it knows neither the layout nor the backend.
"""

from __future__ import annotations

import functools
import itertools
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]


class IsoBlocksTensorProd(NamedTuple):
    """The blocks of a tensor product, and those that ``iso`` averages over."""

    averaged: tuple[int, ...]
    """The positions of the averaged blocks, in increasing order."""
    lengths: tuple[int, ...]
    """n_a, the length of the orientation axis of each block (``STPlanTensorProd.orientations``)."""
    periods: tuple[int, ...]
    """N_a, the orientations of each block over the full turn: 2 L_a for a 2D block, 2 for a 1D
    block."""

    @property
    def others(self) -> tuple[int, ...]:
        """The positions of the blocks that are not averaged."""
        return tuple(a for a in range(len(self.lengths)) if a not in self.averaged)

    def sizes(self, n_filters: int) -> tuple[int, ...]:
        """The orientation shape of a reduced family of ``n_filters`` filters: the first filter
        keeps the axes of the blocks that are not averaged, the others keep every axis."""
        first = tuple(self.lengths[a] for a in self.others)
        return first + self.lengths * (n_filters - 1)

    def shape(self, wavelet: Bools) -> tuple[int, ...]:
        """The orientation shape of the chunks of the pattern ``wavelet`` ``(n_filters, B)`` in the
        reduced family: size 1 along a block at its low-pass scale."""
        full = np.where(wavelet, np.array(self.lengths), 1)
        kept = [int(full[0, a]) for a in self.others]
        return (*kept, *(int(n) for n in full[1:].reshape(-1)))


def _filters(blocks: IsoBlocksTensorProd, angles: Ints, n_filters: int) -> Ints:
    """``(n_filters, B, m)``: the orientation of each filter of the entries at ``angles``
    ``(n_axes, m)`` of a reduced family, that of the first filter being 0 in the averaged blocks."""
    n_blocks, m = len(blocks.lengths), int(angles.shape[1])
    others = blocks.others
    zero = np.zeros(m, dtype=np.int64)
    first = [
        angles[others.index(a)] if a in others else zero  # the axes of the first filter come first
        for a in range(n_blocks)
    ]
    rest = angles[len(others) :].reshape(n_filters - 1, n_blocks, m)
    return np.concatenate([np.stack(first)[None], rest])


def _conjugate(blocks: IsoBlocksTensorProd, ell: Ints, wavelet: Bools) -> Ints:
    """The orientation ``(B, m)`` of the conjugate of the filters ``ell``: half a turn in the blocks
    at a wavelet scale."""
    periods = np.array(blocks.periods, dtype=np.int64)[:, None]
    found: Ints = np.where(wavelet[:, None], (ell + periods // 2) % periods, ell)
    return found


def _computed(blocks: IsoBlocksTensorProd, ell: Ints, wavelet: Bools) -> tuple[Ints, Bools]:
    """The orientation of the filters ``ell`` or of their conjugates, whichever the grids hold, and
    whether it is that of the conjugate."""
    held = (ell < np.array(blocks.lengths, dtype=np.int64)[:, None]).all(axis=0)
    return np.where(held, ell, _conjugate(blocks, ell, wavelet)), ~held


def _turned_back(blocks: IsoBlocksTensorProd, filters: Ints, wavelet: Bools) -> tuple[Ints, Bools]:
    """The orientations ``filters`` ``(n_filters, B, m)`` turned, in the averaged blocks, until the
    first filter is at 0, which changes no reduced coefficient, each filter then replaced by its
    conjugate where the grids hold that one; and whether the coefficient is conjugated by it."""
    n_filters = int(filters.shape[0])
    lengths = np.array(blocks.lengths, dtype=np.int64)[:, None]
    periods = np.array(blocks.periods, dtype=np.int64)[:, None]
    averaged = np.isin(np.arange(len(blocks.lengths)), blocks.averaged)[:, None]
    held = ((filters[0] < lengths) | averaged).all(axis=0)
    first = np.where(held, filters[0], _conjugate(blocks, filters[0], wavelet[0]))
    conjugated = ~held if n_filters == 1 else np.zeros(held.shape, dtype=bool)
    origin = np.where(averaged, first, 0)
    found = [np.where(averaged, 0, first)]
    for i in range(1, n_filters):
        turned = np.where(wavelet[i][:, None], (filters[i] - origin) % periods, filters[i])
        ell, other = _computed(blocks, turned, wavelet[i])
        found.append(ell)
        if i == n_filters - 1:
            conjugated = conjugated ^ other
    return np.stack(found), conjugated


def _position(blocks: IsoBlocksTensorProd, filters: Ints) -> Ints:
    """The position, in the C order of the reduced family, of entries whose first filter is at 0 in
    the averaged blocks."""
    n_filters, n_blocks, m = filters.shape
    angles = np.concatenate(
        [filters[0][list(blocks.others)], filters[1:].reshape((n_filters - 1) * n_blocks, m)]
    )
    if not angles.shape[0]:
        return np.zeros(m, dtype=np.int64)
    found: Ints = np.ravel_multi_index(tuple(angles), blocks.sizes(n_filters)).astype(np.int64)
    return found


@functools.lru_cache(maxsize=512)
def read_row_tensor_prod(
    blocks: IsoBlocksTensorProd, pattern: tuple[bool, ...], exchanged: int
) -> tuple[NDArray[np.int32], Bools, Bools]:
    """For one kind of chunk of a reduced family, over its orientations in C order: the entry each
    entry is read from, whether it is the conjugate of it, and whether it is real by construction,
    read-only.

    ``pattern`` is ``wavelet`` ``(n_filters, B)`` flattened. ``exchanged`` is that of
    ``FamilyGrid``: 1 for an auto S4 at j1 = j2, 2 for the second channel order of a cross one, read
    from the first. The identities are those of M-RED-CONJUGATION ("Canonical set"): half a turn of
    one filter, a copy for a first filter and a conjugate for the last; the exchange of the two
    first filters of S4, a conjugate. They generate a group of at most 16 elements, the exchange or
    not, then half a turn or not of each filter: every image of every entry is computed, and the
    first one in the order of the grid is kept."""
    n_blocks = len(blocks.lengths)
    n_filters = len(pattern) // n_blocks
    wavelet = np.array(pattern, dtype=bool).reshape(n_filters, n_blocks)
    sizes = blocks.sizes(n_filters)
    size = int(np.prod(sizes, dtype=np.int64))
    angles = np.indices(sizes).reshape(len(sizes), size).astype(np.int64)
    shape = np.array(blocks.shape(wavelet), dtype=np.int64)[:, None]
    exists = (angles < shape).all(axis=0)
    own = np.arange(size, dtype=np.int64)
    filters = _filters(blocks, np.where(exists, angles, 0), n_filters)
    best = np.full(size, 2 * size, dtype=np.int64)  # 2 · position + 1 for a conjugate
    real = np.zeros(size, dtype=bool)
    for swap in (False, True) if exchanged else (False,):
        start = filters[[1, 0, 2]] if swap else filters
        in_grid = swap == (exchanged == 2)  # the chunk that the entry is read from
        for half in itertools.product((False, True), repeat=n_filters):
            image = np.stack(
                [
                    _conjugate(blocks, ell, w) if turn else ell
                    for ell, w, turn in zip(start, wavelet, half, strict=True)
                ]
            )
            back, other = _turned_back(blocks, image, wavelet)
            at = _position(blocks, back)
            conjugated = other ^ (swap != half[-1])
            if in_grid or exchanged == 1:
                best = np.minimum(best, 2 * at + conjugated)
            if not swap or exchanged == 1:
                real = real | (conjugated & (at == own))
    source = np.where(exists, best // 2, own).astype(np.int32)
    conjugate = exists & (best % 2 == 1)
    real = real & exists
    for array in (source, conjugate, real):
        array.flags.writeable = False
    return source, conjugate, real


def mean_columns_tensor_prod(blocks: IsoBlocksTensorProd, wavelet: Bools) -> tuple[Ints, Bools]:
    """The average of M-RED-CONJUGATION ("The average") for the chunks of the pattern ``wavelet``
    ``(n_filters, B)``: for each entry of a reduced chunk, in C order, the M entries of the chunk of
    the statistics that it is the mean of, ``(P, M)``, each among the orientations of that chunk in
    C order, and whether each is read as its conjugate. M is the number of combinations of turns of
    the averaged blocks, one alone where the first filter takes the block at its low-pass scale."""
    n_filters = int(wavelet.shape[0])
    out = blocks.shape(wavelet)
    n_out = int(np.prod(out, dtype=np.int64))
    angles = np.indices(out).reshape(len(out), n_out).astype(np.int64)
    filters = _filters(blocks, angles, n_filters)
    periods = np.array(blocks.periods, dtype=np.int64)[:, None]
    held = np.where(wavelet, np.array(blocks.lengths), 1).reshape(-1)
    steps = [
        range(blocks.periods[a]) if a in blocks.averaged and wavelet[0, a] else range(1)
        for a in range(len(blocks.lengths))
    ]
    columns: list[Ints] = []
    conjugated: list[Bools] = []
    for turn in itertools.product(*steps):
        by = np.array(turn, dtype=np.int64)[:, None]
        read = []
        other = np.zeros(n_out, dtype=bool)
        for ell, w in zip(filters, wavelet, strict=True):
            turned = np.where(w[:, None], (ell + by) % periods, ell)
            found, other = _computed(blocks, turned, w)  # that of the last filter remains
            read.append(found)
        columns.append(
            np.ravel_multi_index(tuple(np.concatenate(read)), tuple(int(n) for n in held))
        )
        conjugated.append(other)
    return np.stack(columns, axis=1).astype(np.int64), np.stack(conjugated, axis=1)
