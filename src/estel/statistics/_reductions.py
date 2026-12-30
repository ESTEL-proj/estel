"""The reductions of the statistics: ``iso``, ``angular_fourier`` and ``scale_cosine``
(maths.md M-RED-ISO, M-RED-ANG, M-RED-SCALE, M-RED-CONJUGATION, OP-5, OP-17, OP-40; STL ``to_iso``,
``to_angular_ft``, ``to_scale_ft``; reference, §10.5.6; tasks T2.5, T2.15, T3.7; register card
LF32), which ``STStatistics.reduce`` applies in this order.

In ESTEL "reduction" means these three operations only. Each is linear in the real and imaginary
parts of the coefficients, and on the compact buffer it is a static linear map (reference, §10.5.6)
that acts chunk by chunk (``_layout.make_map``): ``iso`` and ``angular_fourier`` are small matrices
on the dense orientations of every chunk, ``angular_fourier`` one orientation axis at a time;
``scale_cosine`` combines chunks, with real weights, at the same orientations. Their tables grow
with the number of chunks and of orientations, never with the number of coefficients. Each function
takes a layout and returns the :class:`_layout.FloatMap` to the reduced layout; nothing is
modified. A step reads at most L entries per output entry (``iso``, or on a tensor product one per
combination of turns of the averaged blocks; ``angular_fourier``, 2 L along
the last filter without ``iso``) or J (``scale_cosine``).

The orientations of 2D and HEALPix data cover [0, π), and a filter turned by π gives the conjugate
coefficient: ``iso`` keeps the real part of its average, and ``angular_fourier`` without ``iso``
transforms the last filter over [0, 2π) (M-RED-CONJUGATION). On 1D data the orientation 1, if any,
is the conjugate filter, which the canonical set leaves out: both keep the orientation 0.

A reduced family stores its canonical set, whose rule is in ``_reduced_set.py``. A map reads an
entry that the canonical set leaves out through the entry kept (``_layout.unpack``) and writes the
entries it keeps (``_layout.pack``).

Where no coefficient exists the result is NaN in STL, and not stored here; the layout says
which, statically: ``iso`` and ``angular_fourier`` keep the chunks of their inputs, since a
coefficient exists for every orientation or for none; ``scale_cosine`` reads missing chunks as
0 and keeps the output chunks at the positions where STL puts NaN back, as STL does.
"""

from __future__ import annotations

import functools

import numpy as np
from numpy.typing import NDArray

from ._grid import FamilyGrid
from ._iso_tensor_prod import IsoBlocksTensorProd, mean_columns_tensor_prod, read_row_tensor_prod
from ._layout import (
    Chunked,
    Copy,
    FamilyChunks,
    FloatMap,
    Layout,
    MeanOverTurnsTensorProd,
    OnOrientations,
    Step,
    WithConjugates,
    entry_index,
    make_map,
    mirror_chunks,
)
from ._reduced_set import Reduction, reduced_family

ORIENTATION_AXES = {
    "S1": ("l",),
    "S2": ("l",),
    "S3": ("l2", "l3"),
    "S4": ("l1", "l2", "l3"),
}
"""The orientation axes of each family before any reduction: the last axes of its grid."""

ISO_AXES = {"S3": ("dl",), "S4": ("dl2", "dl3")}
"""The orientation axes of S3 and S4 after ``iso``: differences modulo L (M-RED-ISO)."""

SCALE_AXES = {"S3": (("j2", "j3"), ("k", "a")), "S4": (("j1", "j2", "j3"), ("k", "a", "b"))}
"""The scale axes of S3 and S4 before ``scale_cosine``, and after it (M-RED-SCALE)."""

FILTER_SCALES = {"S1": ("j",), "S2": ("j",), "S3": ("j2", "j3"), "S4": ("j1", "j2", "j3")}
"""The scale of each filter of a family, the last filter last."""

SCALES = tuple(dict.fromkeys(axis for axes in FILTER_SCALES.values() for axis in axes))
"""The names of the scale axes of the families, before ``scale_cosine``."""


def _check_orientation_axes(grid: FamilyGrid, names: tuple[str, ...]) -> None:
    """Raise unless the orientation axes of ``grid`` are ``names``."""
    if grid.axes[grid.n_chunk_axes :] != names:
        raise ValueError(
            "an internal inconsistency of ESTEL: report it as a bug, with the calls of select "
            f"and reduce, J and L. {grid.name}: the orientation axes {names} must be the last "
            "axes."
        )


def _padded(
    matrix: NDArray[np.complex128],
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64] | None]:
    """The nonzero entries of ``matrix`` ``(P, Q)`` in padded CSR form: columns, real parts and
    imaginary parts (``None`` if all are 0), each ``(P, M)``; a row's padding repeats its first
    column with weight 0."""
    nonzero = matrix != 0
    counts = nonzero.sum(axis=1)
    width = max(int(counts.max(initial=0)), 1)
    order = np.argsort(~nonzero, axis=1, kind="stable")[:, :width]
    kept = np.take_along_axis(nonzero, order, axis=1)
    columns = np.where(kept, order, order[:, :1]).astype(np.int64)
    weights = np.where(kept, np.take_along_axis(matrix, order, axis=1), 0)
    imaginary = weights.imag.astype(np.float64)
    return columns, weights.real.astype(np.float64), imaginary if imaginary.any() else None


def _at_lowpass(grid: FamilyGrid, n_scales: int, block: str = "") -> NDArray[np.bool_]:
    """``(n_chunks, n_filters)``: which filters of each chunk of ``grid`` are at the low-pass scale
    J = ``n_scales`` (M-LOWPASS), before ``scale_cosine``; ``block`` ends the names of the scale
    axes of one block of a tensor product, ``"[0]"``."""
    scales = [grid.original(name + block) for name in FILTER_SCALES[grid.name]]
    found: NDArray[np.bool_] = np.stack(scales, axis=1) == n_scales
    return found


def _on_orientations(
    layout: Layout,
    grid: FamilyGrid,
    names: tuple[str, ...],
    how: Reduction,
    n_scales: int,
    steps: dict[tuple[int, ...], tuple[Step, ...]],
    plain: NDArray[np.bool_] | None = None,
    block: str = "",
) -> Chunked:
    """The family ``grid`` of ``layout`` reduced by ``how`` on its orientations, chunk by chunk:
    ``steps`` for each orientation shape of the chunks (``_layout.Chunked``), but for the chunks of
    ``plain``, left as they are, when it is given; ``block`` as for :func:`_at_lowpass`; and
    ``names`` the orientation axes of the result."""
    levels, level_ids = layout.levels(grid.name)
    k = grid.n_chunk_axes
    same = np.zeros(grid.n_chunks, dtype=bool)
    if grid.name == "S4":
        same = grid.original("j1" + block) == grid.original("j2" + block)
    built = reduced_family(
        grid,
        how,
        _at_lowpass(grid, n_scales, block),
        same,
        axes=grid.axes[:k] + names,
        coords=grid.coords[:k] + tuple(tuple(range(n)) for n in how.sizes(grid.name)),
        chunks=grid.chunks,
    )
    sources = np.arange(grid.n_chunks, dtype=np.int64)[:, None]
    family = FamilyChunks(built, levels, level_ids)
    if plain is None:
        return Chunked(family, sources, None, steps)
    transformed = next(iter(steps.values()), ())  # one orientation shape, L = 1, or no chunk
    return Chunked(family, sources, None, {}, plain.astype(np.int64), (transformed, ()))


def _shapes_of(grid: FamilyGrid) -> list[tuple[int, ...]]:
    """The orientation shapes of the chunks of ``grid``."""
    return sorted({grid.kind_shape(kind) for kind in range(grid.real.shape[0])})


def _first_orientation_1d(shape: tuple[int, ...], n_axes: int) -> tuple[Step, ...]:
    """The step from the orientations ``shape`` of a chunk of 1D data to ``n_axes`` axes of size 1:
    the orientation 0 of every filter, those of L = 1 (M-RED-CONJUGATION, "1D data")."""
    size = int(np.prod(shape, dtype=np.int64))
    matrix = (np.arange(size) == 0).astype(np.complex128)[None, :]
    return (OnOrientations(0, len(shape), (1,) * n_axes, *_padded(matrix)),)


# ---------------------------------------------------------------------- iso


def _iso_matrix(shape: tuple[int, ...]) -> tuple[tuple[int, ...], NDArray[np.complex128]]:
    """The mean of ``iso`` over the first orientation l1, for orientation axes of sizes ``shape``:
    ``(d2, …)`` reads ``(l1, l1 + d2, …)``, each modulo the size of its axis (``(d,)`` reads
    ``(l1, l1 + d)`` for S3, and ``()`` every l1 for S1 and S2). With
    an axis of size 1, that of a filter at the low-pass scale, the mean is over the
    orientations of the wavelets only, and the difference is 0 (maths.md M-LOWPASS). Returns the
    shape of the axes that replace them, and the matrix ``(P, Q)`` from their Q positions to the P
    new ones, both in C order."""
    n, rest = shape[0], shape[1:]
    grid = np.indices((n, *rest))
    read = [grid[0], *((grid[0] + d) % size for d, size in zip(grid[1:], rest, strict=True))]
    columns = np.ravel_multi_index(tuple(r.reshape(n, -1) for r in read), shape)
    n_out = int(np.prod(rest, dtype=np.int64))
    size = n * n_out
    flat = np.arange(n_out) * size + columns
    counts = np.bincount(flat.ravel(), minlength=n_out * size).reshape(n_out, size)
    return rest, counts.astype(np.complex128) / n


@functools.lru_cache(maxsize=64)
def iso(
    layout: Layout, n_orientations: int, n_scales: int, rotating: bool, block: str = ""
) -> FloatMap:
    """Isotropy (M-RED-ISO, M-RED-CONJUGATION; STL ``to_iso``), for ``n_orientations`` L and
    ``n_scales`` J. With ``rotating``, 2D and HEALPix data: S1 and S2 averaged over l; S3 and S4
    averaged over the first orientation at fixed differences modulo L, ``(1/L) Σ_{l1} S3[.., l1,
    l1 + d]`` and ``(1/L) Σ_{l1} S4[.., l1, l1 + d2, l1 + d3]``; and of each the real part, which is
    the average over the 2 L orientations of the last filter over [0, 2π) (OP-5). A filter at the
    low-pass scale has no orientation to average: a term is averaged over those of its wavelets, at
    the difference 0 along its own (M-LOWPASS, "Reductions"). Otherwise, 1D data: the
    orientation 0, whatever L (OP-40). ``block`` ends the names of the axes of the one block of a
    tensor product of one block, ``"[0]"``, which has the ``iso`` of its geometry."""
    how = Reduction(True, None, n_orientations, rotating)
    specs: list[Copy | Chunked] = []
    for grid in layout.grids:
        if grid.name not in ORIENTATION_AXES:
            specs.append(Copy(grid.name))
            continue
        _check_orientation_axes(grid, tuple(n + block for n in ORIENTATION_AXES[grid.name]))
        names = tuple(n + block for n in ISO_AXES.get(grid.name, ()))
        steps: dict[tuple[int, ...], tuple[Step, ...]] = {}
        for shape in _shapes_of(grid):
            if rotating:
                new, matrix = _iso_matrix(shape)
                found: tuple[Step, ...] = (OnOrientations(0, len(shape), new, *_padded(matrix)),)
            else:
                found = _first_orientation_1d(shape, len(names))
            steps = {**steps, shape: found}
        specs.append(_on_orientations(layout, grid, names, how, n_scales, steps, block=block))
    return make_map(layout, specs)


@functools.lru_cache(maxsize=16)
def iso_tensor_prod(
    layout: Layout, blocks: IsoBlocksTensorProd, n_scales: tuple[int, ...]
) -> FloatMap:
    """``iso`` on the statistics of a tensor product (M-RED-CONJUGATION, "Tensor products"; LF26):
    the mean of S1 to S4 over every combination of turns of the blocks ``blocks.averaged``, the
    rotations of a 2D block over [0, 2π), the two directions of a 1D block, a turn acting on all the
    filters of a coefficient at once. ``n_scales`` holds J_a for each block.

    The first filter of a family loses the orientation axes of the averaged blocks, and those of
    the other filters hold there the difference with it: ``dl[a]`` in S3, ``dl2[a]`` and ``dl3[a]``
    in S4. One gather per pattern of a chunk, the blocks that its filters take at a wavelet scale,
    and scale j3, each output entry reading one entry per combination of turns."""
    n_blocks = len(blocks.lengths)
    specs: list[Copy | Chunked] = []
    for grid in layout.grids:
        if grid.name not in ORIENTATION_AXES:
            specs.append(Copy(grid.name))
            continue
        per_filter = ORIENTATION_AXES[grid.name]
        every = tuple(f"{name}[{a}]" for name in per_filter for a in range(n_blocks))
        _check_orientation_axes(grid, every)
        names = tuple(f"{per_filter[0]}[{a}]" for a in blocks.others) + tuple(
            f"{difference if a in blocks.averaged else name}[{a}]"
            for name, difference in zip(per_filter[1:], ISO_AXES.get(grid.name, ()), strict=True)
            for a in range(n_blocks)
        )
        scales = np.stack(
            [grid.original(f"{j}[{a}]") for j in FILTER_SCALES[grid.name] for a in range(n_blocks)],
            axis=1,
        )
        n_filters = len(per_filter)
        wavelet = scales < np.tile(np.array(n_scales), n_filters)
        # What the Hermitian symmetry leaves out, as in the statistics (``FamilyGrid.exchanged``).
        auto = grid.original("c1") == grid.original("c2")
        exchanged = np.zeros(grid.n_chunks, dtype=np.int64)
        if n_filters == 3:
            same = (scales[:, :n_blocks] == scales[:, n_blocks : 2 * n_blocks]).all(axis=1)
            exchanged = (auto & same).astype(np.int64)
            if grid.axes[:2] == ("c1", "c2") and grid.coords[0] == grid.coords[1]:
                both = mirror_chunks(grid, np.arange(grid.n_chunks, dtype=np.int64)) >= 0
                second = grid.chunks[:, 0] > grid.chunks[:, 1]
                exchanged = np.where(both & same & ~auto & second, 2, exchanged)
        real_first = auto & (n_filters == 1)
        keys = np.concatenate([np.stack([exchanged, real_first], axis=1), wavelet], axis=1)
        distinct, kinds = np.zeros((0, keys.shape[1]), np.int64), np.zeros(0, np.int64)
        labels, labelled = np.zeros(0, np.int64), np.zeros((0, wavelet.shape[1]), dtype=bool)
        if grid.n_chunks:
            distinct, kinds = np.unique(keys.astype(np.int64), axis=0, return_inverse=True)
            labelled, labels = np.unique(wavelet, axis=0, return_inverse=True)
        n = int(np.prod(blocks.sizes(n_filters), dtype=np.int64))
        real = [
            read_row_tensor_prod(blocks, tuple(bool(v) for v in key[2:]), int(key[0]))[2]
            | bool(key[1])
            for key in distinct
        ]
        built = grid.replace(
            axes=grid.axes[: grid.n_chunk_axes] + names,
            coords=grid.coords[: grid.n_chunk_axes]
            + tuple(tuple(range(size)) for size in blocks.sizes(n_filters)),
            kinds=kinds.reshape(-1).astype(np.int32),
            real=np.array(real, dtype=bool).reshape(len(real), n),
            shapes=np.array(
                [blocks.shape(key[2:].reshape(n_filters, n_blocks) != 0) for key in distinct],
                dtype=np.int32,
            ).reshape(len(real), len(names)),
            turned=None,
            exchanged=distinct[:, 0].astype(np.int32),
            turns=blocks,
            patterns=distinct[:, 2:] != 0,
        )
        steps = tuple(
            (_mean_over_turns_tensor_prod(blocks, row.reshape(n_filters, n_blocks)),)
            for row in labelled
        )
        levels, level_ids = layout.levels(grid.name)
        family = FamilyChunks(built, levels, level_ids)
        sources = np.arange(grid.n_chunks, dtype=np.int64)[:, None]
        specs.append(Chunked(family, sources, None, {}, labels.reshape(-1).astype(np.int64), steps))
    return make_map(layout, specs)


def _mean_over_turns_tensor_prod(
    blocks: IsoBlocksTensorProd, wavelet: NDArray[np.bool_]
) -> MeanOverTurnsTensorProd:
    """The step of :func:`iso_tensor_prod` for the chunks of the pattern ``wavelet``."""
    return MeanOverTurnsTensorProd(
        blocks.shape(wavelet), *mean_columns_tensor_prod(blocks, wavelet)
    )


# ---------------------------------------------------------------------- angular_fourier


def _dft(n_orientations: int, harmonics: int) -> NDArray[np.complex128]:
    """The first ``harmonics`` rows of the orthonormal DFT of size ``n_orientations``
    (``norm="ortho"``), its entries that are 0, ±1 or ±i exactly so."""
    L = n_orientations  # noqa: N806
    turns = (np.arange(harmonics)[:, None] * np.arange(L)[None, :]) % L
    angle = -2.0 * np.pi * turns / L
    re, im = np.cos(angle), np.sin(angle)
    re = np.where(np.abs(re) < 1e-12, 0.0, re)
    im = np.where(np.abs(im) < 1e-12, 0.0, im)
    dft: NDArray[np.complex128] = (re + 1j * im) / np.sqrt(L)
    return dft


def _harmonic_steps(
    shape: tuple[int, ...], sizes: tuple[int, ...], over_full_turn: bool
) -> tuple[Step, ...]:
    """The transform of the orientations ``shape`` of a chunk, one axis at a time, the last filter
    first, keeping at most ``sizes`` harmonics along each axis. An axis of size 1 is left as it is:
    that of a filter at the low-pass scale, whose harmonic 0 is the term (M-LOWPASS), or of
    L = 1. With ``over_full_turn`` the last axis is first extended by the conjugates of its
    entries, to the 2 L orientations of [0, 2π), before any other axis is transformed."""
    steps: tuple[Step, ...] = ()
    for axis in reversed(range(len(shape))):
        n = shape[axis]
        if over_full_turn and axis == len(shape) - 1:
            steps = (*steps, WithConjugates(axis))
            n = 2 * n
        if n > 1:
            matrix = _dft(n, min(n, sizes[axis]))
            steps = (*steps, OnOrientations(axis, 1, (matrix.shape[0],), *_padded(matrix)))
    return steps


@functools.lru_cache(maxsize=64)
def angular_fourier(
    layout: Layout,
    harmonics: int,
    after_iso: bool,
    n_orientations: int,
    n_scales: int,
    rotating: bool,
) -> FloatMap:
    """The angular Fourier transform (M-RED-ANG, M-RED-CONJUGATION; STL ``to_angular_ft``), for
    ``n_orientations`` L and ``n_scales`` J: an orthonormal DFT over the orientation axes of S3 and
    S4 (``norm="ortho"``), keeping the first ``harmonics`` harmonics along each, all of an axis that
    has fewer. After ``iso`` it acts on the L differences of orientations. Without it, with
    ``rotating`` (2D and HEALPix data), it acts on the L orientations of each first filter, and on
    the 2 L orientations of the last one over [0, 2π), the second half being the conjugates of the
    first: an even harmonic carries the real parts, an odd one the imaginary parts. On 1D data
    nothing is transformed: the orientation 0 of every family is kept (OP-40). Each axis name gets
    the prefix ``h``. Along the axis of a filter at the low-pass scale, its harmonic 0, which equals
    the term (M-LOWPASS, "Reductions").

    The DFT is separable, so it is applied one orientation axis at a time (reference, §10.5.6):
    one step per axis, each reading at most 2 L entries per output entry. A single matrix
    over all the axes would be their Kronecker product, whose size grows as L to the power of
    twice the number of axes."""
    how = Reduction(after_iso, harmonics, n_orientations, rotating)
    specs: list[Copy | Chunked] = []
    for grid in layout.grids:
        reduced = grid.name in ISO_AXES
        # S1 and S2 are not transformed; on 1D data with L = 2 their orientation 0 is kept.
        halved = grid.name in ORIENTATION_AXES and not (rotating or after_iso)
        if not (reduced or (halved and n_orientations > 1)):
            specs.append(Copy(grid.name))
            continue
        names = (ISO_AXES if after_iso else ORIENTATION_AXES)[grid.name]
        _check_orientation_axes(grid, names)
        prefixed = tuple(f"h{name}" for name in names) if reduced else names
        steps: dict[tuple[int, ...], tuple[Step, ...]] = {}
        sizes = how.sizes(grid.name)
        for shape in _shapes_of(grid):
            if not rotating:
                found = _first_orientation_1d(shape, len(names))
            else:
                # The last filter is at the low-pass scale where its axis has size 1: with L = 1
                # the shape does not say it, and ``plain`` does.
                turned = not after_iso and (shape[-1] > 1 or n_orientations == 1)
                found = _harmonic_steps(shape, sizes, turned)
            steps = {**steps, shape: found}
        plain = None
        if rotating and not after_iso and n_orientations == 1:
            plain = _at_lowpass(grid, n_scales)[:, -1]
        specs.append(_on_orientations(layout, grid, prefixed, how, n_scales, steps, plain))
    return make_map(layout, specs)


# ---------------------------------------------------------------------- scale_cosine


def cosine_basis(n: int) -> NDArray[np.float64]:
    """The orthonormal DCT-II basis ``F[k, j] = alpha_k cos(kπ (j + 1/2) / n)``,
    ``alpha_0 = √(1/n)``, ``alpha_k = √(2/n)`` (M-RED-SCALE; STL ``cosinus1``)."""
    j = np.arange(n, dtype=np.float64)
    k = np.arange(n, dtype=np.float64)
    alpha = np.concatenate(([np.sqrt(1.0 / n)], np.full(n - 1, np.sqrt(2.0 / n))))
    basis: NDArray[np.float64] = np.outer(alpha, np.ones(n)) * np.cos(
        np.pi * np.outer(k, j + 0.5) / n
    )
    return basis


def _scale_table(
    n_scales: int, dj: int, n_axes: int
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """The reparametrisation of M-RED-SCALE: for S3 (``n_axes = 2``) ``(j1, a)`` reads
    ``(j1, j1 + a)``; for S4 (``n_axes = 3``) ``(j1, a, b)`` reads ``(j1, j1 + a, j1 + b)``,
    with ``0 ≤ a ≤ b < min(dj, J - j1)`` (STL ``to_scale_ft``). Returns the flat positions in
    the ``J^n_axes`` scale grid (0 where nothing is read) and where something is read."""
    J = n_scales  # noqa: N806
    j1 = np.arange(J)[:, None, None]
    a = np.arange(dj)[None, :, None]
    b = np.arange(dj)[None, None, :]
    limit = np.minimum(dj, J - j1)
    if n_axes == 2:
        valid = (a < limit)[:, :, 0]
        index = np.where(valid, (j1 * J + j1 + a)[:, :, 0], 0)
    else:
        valid = (a <= b) & (b < limit)
        index = np.where(valid, j1 * J * J + (j1 + a) * J + (j1 + b), 0)
    return index.astype(np.int64), valid


def _scale_kinds(
    name: str, k: NDArray[np.int64], differences: NDArray[np.int64], harmonics: int
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """For the output chunks of ``scale_cosine`` at the harmonics ``k`` ``(n,)`` and the differences
    of scales ``differences`` ``(n, 1)`` or ``(n, 2)``, which filters are at the low-pass scale,
    ``(n, n_filters)``, and whether the two first scales of S4 are equal, ``(n,)``. A harmonic of
    the wavelet scales has no filter at J; at the last entry of the axis ``k`` stand the terms
    (J - a; J) of S3 and (J - b, J - b + a; J) of S4 (M-LOWPASS, "Reductions")."""
    of_lowpass = k == harmonics
    a, last = differences[:, 0], differences[:, -1]
    if name == "S3":
        return np.stack([of_lowpass & (a == 0), of_lowpass], axis=1), np.zeros(k.shape, dtype=bool)
    filters = [of_lowpass & (last == 0), of_lowpass & (a == last), of_lowpass]
    return np.stack(filters, axis=1), a == 0


def _key(
    rows: NDArray[np.int64], scales: NDArray[np.int64], at: int, shape: tuple[int, ...]
) -> NDArray[np.int64]:
    """The flat position in ``shape`` of chunks whose other chunk axes are ``rows`` ``(..., m)``
    and whose scales, flattened, are ``scales`` ``(...)``, inserted at ``at``."""
    columns = [
        *(rows[..., i] for i in range(at)),
        np.asarray(scales),
        *(rows[..., i] for i in range(at, rows.shape[-1])),
    ]
    flat: NDArray[np.int64] = np.ravel_multi_index(tuple(columns), shape).astype(np.int64)
    return flat


@functools.lru_cache(maxsize=64)
def scale_cosine(
    layout: Layout, n_scales: int, harmonics: int, dj: int, how: Reduction, lowpass: bool = False
) -> FloatMap:
    """The scale cosine transform (M-RED-SCALE; STL ``to_scale_ft``), after ``iso``: the scales
    of S3 and S4 reparametrised as ``(j1, a)`` and ``(j1, a, b)``, an orthonormal DCT-II along
    j1 at fixed differences, the first ``harmonics`` harmonics kept; the axis j1 becomes ``k``.
    Missing inputs count as 0; an output exists where its input at j1 = k does, as STL puts
    NaN back at the same positions. Each output chunk combines at most J input chunks, at the
    same orientations.

    ``how`` says which reductions were applied to the orientations: the symmetries of a family
    hold at every j1, and so for its transform (M-RED-CONJUGATION). ``n_scales`` is J, the number of
    wavelet scales, which the transform runs over. With
    ``lowpass`` the scale axes hold the low-pass scale J too, whose terms are kept as they are, at
    one more entry of the axis ``k``, the last, in the same reparametrisation, and the axes ``a``
    and ``b`` have one more entry, the difference ``dj`` (maths.md M-LOWPASS, "Reductions")."""
    J, extra = n_scales, int(lowpass)  # noqa: N806
    basis = cosine_basis(J)
    specs: list[Copy | Chunked] = []
    for grid in layout.grids:
        if grid.name not in SCALE_AXES:
            specs.append(Copy(grid.name))
            continue
        before, after = SCALE_AXES[grid.name]
        n = len(before)
        first = grid.axis(before[0])
        if tuple(grid.axis(name) for name in before) != tuple(range(first, first + n)):
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the calls of select "
                f"and reduce, J and L. {grid.name}: the scale axes {before} must be consecutive."
            )
        if first + n > grid.n_chunk_axes:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the calls of select "
                f"and reduce, J and L. {grid.name}: the scale axes {before} must be chunk axes."
            )
        table, valid = _scale_table(J, dj, n)  # (j1, *differences)
        n_differences = dj ** (n - 1)
        table = table.reshape(J, n_differences)
        valid = valid.reshape(J, n_differences)
        # The terms whose last filter is a wavelet, which the transform reads.
        of_wavelets = np.flatnonzero(grid.chunks[:, first + n - 1] < J)
        chunks = grid.chunks[of_wavelets].astype(np.int64)
        lead_shape, rest_shape = grid.chunk_shape[:first], grid.chunk_shape[first + n :]
        key_shape = (*lead_shape, J**n, *rest_shape)
        scales = np.ravel_multi_index(tuple(chunks[:, first : first + n].T), (J,) * n)
        outer = np.concatenate([chunks[:, :first], chunks[:, first + n :]], axis=1)

        index = entry_index(_key(outer, scales, first, key_shape))
        groups = np.unique(outer, axis=0)
        g, k, d = (
            a.reshape(-1)
            for a in np.meshgrid(
                np.arange(groups.shape[0]),
                np.arange(harmonics),
                np.arange(n_differences),
                indexing="ij",
            )
        )
        exists = valid[k, d] & (index.find(_key(groups[g], table[k, d], first, key_shape)) >= 0)
        g, k, d = g[exists], k[exists], d[exists]
        # Every j1 at the same differences: the input chunks read, and their weights.
        j1 = np.arange(J)[None, :]
        rows = np.repeat(groups[g][:, None, :], J, axis=1)
        sources = index.find(_key(rows, table[j1, d[:, None]], first, key_shape))
        weights = basis[k[:, None], j1]
        used = valid[j1, d[:, None]] & (sources >= 0) & (weights != 0)
        width = max(int(used.sum(axis=1).max(initial=0)), 1)
        order = np.argsort(~used, axis=1, kind="stable")[:, :width]
        used = np.take_along_axis(used, order, axis=1)
        sources = np.take_along_axis(sources, order, axis=1)
        own = np.where(used[:, :1], sources[:, :1], 0)  # the padding reads the row's first
        sources = of_wavelets[np.where(used, sources, own)].astype(np.int64)
        weights = np.where(used, np.take_along_axis(weights, order, axis=1), 0.0)

        levels, level_ids = layout.levels(grid.name)
        theirs = np.where(used, level_ids[sources], -1)
        low = np.where(used, theirs, np.iinfo(np.int64).max).min(axis=1)
        high = theirs.max(axis=1)
        mixed = len(levels)  # the level () of chunks from several levels
        out_levels = np.where(low == high, low, mixed).astype(np.int64)

        differences = np.stack(np.unravel_index(d, (dj,) * (n - 1)), axis=1)
        out_chunks = np.concatenate(
            [groups[g][:, :first], k[:, None], differences, groups[g][:, first:]], axis=1
        )
        # The terms whose last filter is at J, untransformed: (J - b, …, J) at (harmonics, …, b).
        of_lowpass = np.flatnonzero(
            (grid.chunks[:, first + n - 1] == J) & (J - grid.chunks[:, first] <= dj)
        )
        read = grid.chunks[of_lowpass].astype(np.int64)
        smallest = read[:, first : first + 1]
        out_lowpass = np.concatenate(
            [
                read[:, :first],
                np.full_like(smallest, harmonics),
                read[:, first + 1 : first + n] - smallest,
                read[:, first + n :],
            ],
            axis=1,
        )
        itself = np.broadcast_to(of_lowpass[:, None], (of_lowpass.shape[0], width))
        once = np.broadcast_to(np.arange(width) == 0, itself.shape)

        sizes = (harmonics + extra, *(dj + extra,) * (n - 1))
        chunks_out = np.concatenate([out_chunks, out_lowpass])
        scales_out = chunks_out[:, first : first + n].astype(np.int64)
        out_grid = reduced_family(
            grid,
            how,
            *_scale_kinds(grid.name, scales_out[:, 0], scales_out[:, 1:], harmonics),
            axes=grid.axes[:first] + after + grid.axes[first + n :],
            coords=grid.coords[:first]
            + tuple(tuple(range(s)) for s in sizes)
            + grid.coords[first + n :],
            chunks=chunks_out,
        )
        family = FamilyChunks(
            out_grid, (*levels, ()), np.concatenate([out_levels, level_ids[of_lowpass]])
        )
        sources = np.concatenate([sources, itself]).astype(np.int64)
        weights = np.concatenate([weights, once]).astype(np.float64)
        specs.append(Chunked(family, sources, weights))
    return make_map(layout, specs)
