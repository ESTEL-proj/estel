"""What the scattering loops share: the hook of distributed runs, the means of the field, the
sums of S1 and S2 of a scale, the Gram products of a level, the step from these products to the
chunks of the buffer, the correction of the covariances for the means of their maps (maths.md
M-COV, M-WIN; LF33), the division of the sums of a level, and the assembly of the buffer
(reference, §3.1.1, §9.2, §10.5.3, §10.5.9; transfer document, Part II, §12.6; maths.md §1.6 to
1.7; tasks T2.4, T2.5).

The loop of single-domain data is ``_loop_single_domain.values_single_domain``, the loop of
tensor products ``_loop_tensor_prod.values_tensor_prod``; both return
:class:`ScatteringValues`, the statistics without normalisation in the compact buffer (reference,
§10.5.2), to which ``estel.functional.scattering`` adds the normalisation.

**Sums, then division.** Every mean is a weighted sum over the pixels divided by a denominator
of the plan (M-MEAN). A loop takes the sums of a level (single-domain data) or of a scale
(tensor products), stacks them, passes them to :func:`_global_sum`, then divides
(:func:`_divide_level`); :func:`_global_sum` says when each loop calls it, and on what. In 1.0.0
it is the identity; in step 2 it adds the partial sums of the partitions of the data across MPI
ranks (reference, §10.4.3), between the sum and the division, so that the statistics are global.
Both loops read it from this module at each call (``_loop._global_sum``), never as a name
imported from it, so that a replaced hook reaches both.

**The correction of M-COV**, where the plan does not prove the means of the maps zero:
:func:`first_layer_centring` for S2, :func:`second_layer_sums` for S3 and S4. Each adds the sums
of the means of the maps to the sums of the level or scale, and gives a :data:`Fix` that corrects
the covariances once they are all divided. The windows of the means are those of the plan
(:class:`SecondLayerMeans`), whatever the geometry.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..backend._protocol import Backend
from ..backend._registry import backend_object_of
from ..data._moments import (
    Standardization,
    cov_sum_valid,
    crop,
    divide,
    gram_sum,
    remove_mean,
    standardize,
    standardize_batch,
    sum_valid,
)
from ..statistics._arrays import constant
from ..statistics._layout import Pack, pack

if TYPE_CHECKING:
    from ..wavelets._operator import Box
    from ._plan import ChannelPairs

S1_ETA = 1e-8
"""η of the cross S1 terms, ``z / (|z| + ε)^(1/2)`` with ``ε = η ⟨|z|⟩``, the mean modulus of
the same map over the window of its S1 (maths.md M-S1-EPS; LF28). One value for float32 and
float64."""


def _global_sum(partial_sums: Any) -> Any:
    """The sum, over the partitions of the data, of weighted pixel sums of the means: the hook
    of distributed runs (reference, §9.2, §10.4.3).

    ``partial_sums`` holds weighted sums over the pixels, before their division by the
    denominators of the plan, the batch axis first. The loop of single-domain data calls it once
    per level that has means, on every sum of that level stacked as one real ``(Nb, n)`` array.
    The loop of tensor products calls it once for the mean and var of the field, once per scale
    of the first layer and once per wavelet scale of the second, each time on the sums of that
    scale stacked as one real ``(Nb, n)`` array. Both loops call it too for each map that ends
    with a low-pass filter and that they centre first (:func:`centred_first`), on its sum alone,
    real, in double precision where the backend has it, unstacked: the field at the scale with
    the low-pass filter in every block of a tensor product, ``(Nb, 1, …, 1, Nc)``, one axis per
    block (M-LP, OP-42); on single-domain data, the low-pass map of the field, ``(Nb, 1, Nc)``, and
    each arm of the low-pass scale, ``(Nb, L, Nc)`` or ``(Nb, 1, Nc)`` (M-LOWPASS). Both loops
    call it once more per scale that has cross pairs of channels, on the sums of the moduli of
    that scale alone, real ``(Nb, L, Nc)``, the orientations of a tensor product flattened into
    L: the ε of the cross S1 is relative to the global mean modulus of each map, which its
    summand needs before the sums of the scale are formed (:func:`first_layer_sums`; maths.md
    M-S1-EPS, "Partitioned sums"). Before all this, both loops call it twice for the data mean,
    which they remove twice (maths.md M-COV, "The data mean, first"), and once for the standard
    deviation with ``standardize``, each time on a real ``(Nb, Nc)`` array. It must therefore add
    element by element, whatever the shape, as an Allreduce does.

    In 1.0.0 the data are never partitioned, and this is the identity. In step 2, each MPI rank
    holds a partition of the data (``DataHealpix(partition=…)``), and this is an MPI Allreduce
    with a sum, so that every rank divides the global sums by the global denominators and
    holds the global statistics.
    """
    return partial_sums


class ScatteringValues(NamedTuple):
    """The statistics without normalisation, in the compact buffer of
    ``statistics._layout.layout_single_domain(plan)`` (reference, §10.5.2, §10.5.4; maths.md M-MOM,
    M-S1 to M-S4, M-CHAN): every coefficient that exists, and only those, real entries as one
    float, complex entries as (re, im). ``estel.functional.scattering`` stores them in
    ``STStatistics``."""

    buffer: Any
    """``(Nb, n_floats)``, real."""
    mean_pre_std: Any = None
    """With ``standardize``, the mean removed from each map, ``(Nb, Nc)``, or from the maps of the
    batch, ``(1, Nc)`` with ``"batch"``; otherwise ``None``."""
    std_pre_std: Any = None
    """With ``standardize``, the standard deviation the maps were divided by, of the shape of
    ``mean_pre_std``; otherwise ``None``."""


class _Sum(NamedTuple):
    """A weighted sum of the loop, waiting for its level's :func:`_global_sum`."""

    family: str
    value: Any
    denominator: Any
    """A float, or the denominators of the chunks of ``value``, ``(Nb, n, …)``: an array
    ``(n,)`` in the operator's dtype (:func:`gram_chunk_sums`). With one mask per batch element
    (maths.md M-MASK-BATCH), an array of the backend with the axis of the elements first: one per
    element, ``(Nb, 1)`` or ``(Nb, 1, 1)``, or one per element and chunk, ``(Nb, n)``."""


class FieldMoments(NamedTuple):
    """The field after its standardisation, and the sums of its mean and var
    (:func:`field_moments`)."""

    x: Any
    field: Any
    """The field after its standardisation, not centred where that leaves a mean: that of the
    power spectrum (maths.md M-COV, "The data mean, first")."""
    sums: list[_Sum]
    mean_pre_std: Any
    std_pre_std: Any


def field_moments(
    x: Any,
    weights: Any,
    denominator: float,
    axes: tuple[int, ...],
    standardized: Standardization,
) -> FieldMoments:
    """The field standardised when ``standardized`` (STL's ``apply(standardize=True)``, M-MOM,
    M-STD), with the mean and the standard deviation removed, and the sums of its ``mean`` and
    ``var`` over the window ``weights`` (``window_single_domain``), waiting for their division
    (M-MOM). Shared by the loops of single-domain data and of tensor products; every sum goes
    through :func:`_global_sum`.

    The mean μ of each map over its valid pixels is removed first, whatever ``standardized``
    says, and twice (maths.md M-COV, "The data mean, first"; reference, §10.7.11, rule 7;
    ``data._moments.remove_mean``): without the standardisation, ``mean`` is μ and ``var`` the
    variance of the field; with it, the standardisation has removed μ already, and both are those
    of 1.0.0. With ``standardized="batch"`` (LF58) one μ and one sigma per channel serve the whole
    batch, ``(1, Nc)``; each map keeps a mean of its own, and what follows is what follows
    without the standardisation."""
    mean_pre_std = std_pre_std = None
    if standardized == "batch":
        x, mean_pre_std, std_pre_std = standardize_batch(
            x, weights, denominator, axes, global_sum=_global_sum
        )
    if standardized is True:
        x, mean_pre_std, std_pre_std = standardize(
            x, weights, denominator, axes, global_sum=_global_sum
        )
        field = x
        sum_x = sum_valid(x, weights, axes)
    else:
        field = x
        x, _, sum_x = remove_mean(x, weights, denominator, axes, _global_sum)
    sums = [
        _Sum("mean", sum_x, denominator),
        _Sum("var", cov_sum_valid(x, x, weights, axes), denominator),
    ]
    return FieldMoments(x, field, sums, mean_pre_std, std_pre_std)


def first_layer_sums(
    w: Any, u: Any, weights: Any, denominator: float, pairs: ChannelPairs, axes: tuple[int, ...]
) -> list[_Sum]:
    """The sums of the S1 and S2 means of one scale (M-S1, M-S1-EPS, M-S2, M-CHAN), in the order
    :func:`first_layer_floats` reads them: S1 of the auto channels, channel by channel, then of
    the cross pairs, pair by pair; then S2 alike. ``w`` is the first-layer map W_j x and ``u`` its
    modulus,
    ``(Nb, L, Nc, *spatial)``, ``weights`` the window of the means (``window_single_domain``).
    Shared by the loops of single-domain data and of tensor products, whose orientations are
    flattened into L.

    The cross S1 divides each map by the root of its modulus plus ε_c = η ⟨|z_c|⟩, the mean of
    that modulus over ``weights``, for each map of the batch, orientation and channel
    (M-S1-EPS): the sum of the moduli, which is that of the auto S1, computed for a channel
    without auto statistics too (OP-30), goes through :func:`_global_sum` on its own before the
    cross sums are formed, since their summand depends on it. ε_c is differentiated with the
    rest."""
    auto_s1 = sum_valid(u, weights, axes)  # (Nb, L, Nc)
    auto_s2 = cov_sum_valid(u, u, weights, axes)
    sums = [_Sum("S1", auto_s1[:, :, c], denominator) for c in pairs.auto]
    of_pair = _without_channels(weights, axes)
    if pairs.cross:
        xp = backend_object_of(w).xp
        epsilon = S1_ETA * (_global_sum(auto_s1) / denominator)  # (Nb, L, Nc), M-S1-EPS
        epsilon = xp.reshape(epsilon, (*tuple(epsilon.shape), *(1,) * len(axes)))
        rooted = divide(w, u, epsilon, 0.5)  # z / (|z| + ε_c)^(1/2), 0 for a null map
        sums.extend(
            _Sum(
                "S1", cov_sum_valid(rooted[:, :, c1], rooted[:, :, c2], of_pair, axes), denominator
            )
            for c1, c2 in pairs.cross
        )
    sums.extend(_Sum("S2", auto_s2[:, :, c], denominator) for c in pairs.auto)
    sums.extend(
        _Sum("S2", cov_sum_valid(w[:, :, c1], w[:, :, c2], of_pair, axes), denominator)
        for c1, c2 in pairs.cross
    )
    return sums


def _without_channels(weights: Any, axes: tuple[int, ...]) -> Any:
    """The window ``weights`` of the maps ``(Nb, L, Nc, *spatial)`` for those of one channel,
    ``(Nb, L, *spatial)``: the same, but for one mask per batch element (maths.md M-MASK-BATCH),
    whose window, ``(Nb, 1, 1, *spatial)``, loses its channel axis."""
    if weights is None or isinstance(weights, tuple) or len(weights.shape) == len(axes):
        return weights
    return weights[:, :, 0]


def gram_sums(v: Any, band: Any, with_s3: bool, with_s4: bool) -> tuple[Any, Any]:
    """The sums of every S3 and S4 mean of one level, as two Gram products (maths_step2.md
    M-GRAM): ``v`` holds the second-layer maps, ``(Nb, L3, P, *spatial)``, the band
    orientation leading, then the rows, those of every arm (its orientations and channels),
    and ``band`` the band map W_{j3} x, ``(Nb, L3, Nc, *spatial)``, both already zero outside
    their windows. Returns the products with the band map, ``(Nb, L3, P, Nc)``, and the Gram
    matrix, ``(Nb, L3, P, P)``, each ``None`` when not asked. Shared by the
    loops of single-domain data and of tensor products."""
    xp = backend_object_of(v).xp
    n_batch, n_band = int(v.shape[0]), int(v.shape[1])
    rows = xp.reshape(v, (n_batch, n_band, int(v.shape[2]), -1))
    cross = gram = None
    if with_s3:
        cross = gram_sum(rows, xp.reshape(band, (n_batch, n_band, int(band.shape[2]), -1)))
    if with_s4:
        gram = gram_sum(rows)
    return cross, gram


def _divide_level(backend: Backend, pending: Sequence[_Sum], total: Any) -> list[Any]:
    """The means of one level: its weighted sums, stacked as one real ``(Nb, n)`` array, passed
    once to ``total`` (:func:`_global_sum`), split back, then divided by their denominators,
    in their order, each as a real ``(Nb, m)`` array (complex values as (re, im) pairs, the
    axes in C order; a sum of chunks divided chunk by chunk). The stacking is exact: it only
    moves values."""
    if not pending:
        return []
    xp = backend.xp
    flat: list[Any] = []
    for item in pending:
        is_complex = bool(xp.isdtype(item.value.dtype, "complex floating"))
        real = backend.complex_to_real_pairs(item.value) if is_complex else item.value
        flat.append(xp.reshape(real, (real.shape[0], -1)))
    summed = total(xp.concat(flat, axis=1))
    out: list[Any] = []
    offset = 0
    for item, part in zip(pending, flat, strict=True):
        n_batch, size = int(part.shape[0]), int(part.shape[1])
        found = summed[:, offset : offset + size]
        if isinstance(item.denominator, numbers.Real):
            out.append(found / item.denominator)
        else:
            n = int(item.value.shape[1])
            # One row for the batch, or one per element (M-MASK-BATCH).
            shape = (1, -1, 1) if len(item.denominator.shape) == 1 else (n_batch, -1, 1)
            per_chunk = xp.reshape(found, (n_batch, n, -1)) / xp.reshape(item.denominator, shape)
            out.append(xp.reshape(per_chunk, (n_batch, size)))
        offset += size
    return out


def first_layer_floats(
    backend: Backend,
    divided: Sequence[Any],
    channels: ChannelPairs,
    pairs: tuple[tuple[int, int], ...],
    orientations: tuple[int, ...],
    real: bool = False,
    kept: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """The floats of the S1 and S2 segments of one scale from its divided means, in the order
    of :func:`first_layer_sums`: the chunks of the channel pairs ``pairs`` (in the order of the
    buffer), the orientations of each chunk in C order, an auto chunk real, a cross chunk
    complex as (re, im). The orientations of the loop are in reverse block order (one axis for
    single-domain data), ``orientations`` in C order. Shared by the two loops.

    In the canonical set (maths.md M-CANON): with ``real``, the filter of the scale is real, and
    a cross chunk gives its real part alone; ``kept`` holds the orientations that are stored, in C
    order, when the scale keeps one of two conjugate orientations (all of them by default)."""
    xp = backend.xp
    n_blocks = len(orientations)
    reverse = orientations[::-1]
    order = [
        *(("S1", (c, c)) for c in channels.auto),
        *(("S1", p) for p in channels.cross),
        *(("S2", (c, c)) for c in channels.auto),
        *(("S2", p) for p in channels.cross),
    ]
    found = dict(zip(order, divided, strict=True))
    # From the reverse block order of the loop to the C order of the blocks.
    to_c = tuple(range(n_blocks - 1, -1, -1))

    def ordered(value: Any, is_complex: bool) -> Any:
        n_batch = int(value.shape[0])
        parts = (2,) if is_complex else ()
        grid = xp.reshape(value, (n_batch, *reverse, *parts))
        tail = tuple(1 + n_blocks + i for i in range(len(parts)))
        moved = xp.permute_dims(grid, (0, *(1 + a for a in to_c), *tail))
        if kept is None and not (real and is_complex):
            return xp.reshape(moved, (n_batch, -1))
        entries = xp.reshape(moved, (n_batch, -1, *parts))
        if kept is not None:
            where = constant(backend, np.asarray(kept, dtype=np.int64), value, "int32")
            entries = xp.take(entries, where, axis=1)
        if real and is_complex:
            entries = entries[..., 0]
        return xp.reshape(entries, (n_batch, -1))

    return {
        name: xp.concat(
            [ordered(found[(name, pair)], pair[0] != pair[1]) for pair in pairs], axis=1
        )
        for name in ("S1", "S2")
    }


class S3Chunks(NamedTuple):
    """The chunks of one S3 segment of a scale j3, as :func:`gram_chunk_sums` reads them."""

    rows: NDArray[np.int64]
    """Their rows in the product, ``(arm · Nc + c1) · Nc + c2``, static: NumPy."""
    taken: Any
    """The same rows as an int32 array of the backend, read by ``take`` (tensor products), or
    ``None`` (single-domain data, read by one slice per arm)."""
    denominators: Any
    """Their denominators, in the operator's dtype."""
    corners: Any = None
    """In a tensor product whose arms have uneven numbers of orientations (maths.md M-LOWPASS),
    for each chunk the position of its entry l2 = 0 among the entries of a band orientation of the
    product, and :attr:`offsets` the positions of its orientations from there, int32
    (:func:`gram_s3_corners`): the entries are read where they are, as S4's; ``None`` otherwise."""
    offsets: Any = None


class S4Chunks(NamedTuple):
    """The chunks of one S4 segment of a scale j3 (:func:`gram_corners`)."""

    corners: Any
    """For each chunk, the position of its entry (l1, l2) = (0, 0) among the entries of a
    band orientation of the Gram product, int32."""
    offsets: Any
    """For each (l1, l2), in C order, its position from the corner of a chunk, int32."""
    denominators: Any
    """Their denominators, in the operator's dtype."""


class GramRows(NamedTuple):
    """The rows of the Gram products of one scale j3, and the tables of :func:`gram_chunk_sums`,
    built in NumPy with the plan: for S3 and S4, the chunks of the segments of j3 in the order of
    the buffer, and their denominators. They grow with the chunks and the orientations, never with
    the coefficients (T3.7). Each family has one segment, or, at the low-pass scale of 1D and 2D
    data, one per orientation shape of its chunks (maths.md M-LOWPASS)."""

    arms: tuple[tuple[int, ...], ...]
    """The orientations of each arm, in C order (one axis per block of a tensor product): those of
    its filter j2, L, or 1 for the low-pass filter. An arm has as many rows as it has orientations,
    times the channels."""
    band: tuple[int, ...]
    """The orientations of the band map and of the last filter of the arms, j3, likewise."""
    n_channels: int
    """Nc."""
    s3: tuple[S3Chunks, ...]
    s4: tuple[S4Chunks, ...]


def gram_corners(
    s4_rows: NDArray[np.int64], arms: Sequence[tuple[int, ...]], n_channels: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The tables of :class:`S4Chunks`, in NumPy: the corners of the chunks of the rows
    ``s4_rows`` of one segment, ``((arm1 · Nc + c1) · n_arms + arm2) · Nc + c2``, and the offsets of
    their orientations, in the entries of one band orientation of the Gram product, laid out as
    ``(arm1, l1, c1, arm2, l2, c2)``, each l held in reverse block order (``arms``, the
    orientations of each arm, in C order: those of the first arms of the chunks are one shape, and
    those of the second arms)."""
    nc, n_arms = n_channels, len(arms)
    sizes = np.array([math.prod(shape) * nc for shape in arms], dtype=np.int64)
    starts, n_rows = np.cumsum(sizes) - sizes, int(sizes.sum())  # the first row of each arm, P
    rows = np.asarray(s4_rows, dtype=np.int64)
    c2, rest = rows % nc, rows // nc
    arm2, rest = rest % n_arms, rest // n_arms
    c1, arm1 = rest % nc, rest // nc
    corners = (starts[arm1] + c1) * n_rows + starts[arm2] + c2

    def reverse(of_arm: NDArray[np.int64]) -> NDArray[np.int64]:
        """For each orientation in C order, its position in reverse block order."""
        shape = arms[int(of_arm[0])] if of_arm.shape[0] else arms[0]
        strides = np.cumprod((1, *shape[:-1]))
        found = (strides[:, None] * np.indices(shape).reshape(len(shape), -1)).sum(0)
        return np.asarray(found, dtype=np.int64)

    offsets = (reverse(arm1)[:, None] * nc * n_rows + reverse(arm2)[None, :] * nc).reshape(-1)
    return corners.astype(np.int64), offsets.astype(np.int64)


def gram_s3_corners(
    s3_rows: NDArray[np.int64], arms: Sequence[tuple[int, ...]], n_channels: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The tables of :attr:`S3Chunks.corners` and :attr:`S3Chunks.offsets`, in NumPy: the corners
    of the chunks of the rows ``s3_rows`` of one segment, ``(arm · Nc + c1) · Nc + c2``, and the
    offsets of their orientations l2, in the entries of one band orientation of the product of the
    arms with the band map, laid out as ``(arm, l2, c1, c2)``, l2 held in reverse block order
    (``arms``, the orientations of each arm, in C order; the arms of the chunks of a segment have
    one shape). For the arms of a tensor product with uneven numbers of orientations."""
    nc = n_channels
    sizes = np.array([math.prod(shape) * nc for shape in arms], dtype=np.int64)
    starts = np.cumsum(sizes) - sizes  # the first row of each arm
    rows = np.asarray(s3_rows, dtype=np.int64)
    c2, rest = rows % nc, rows // nc
    c1, arm = rest % nc, rest // nc
    corners = (starts[arm] + c1) * nc + c2
    shape = arms[int(arm[0])] if arm.shape[0] else arms[0]
    strides = np.cumprod((1, *shape[:-1]))
    reverse = (strides[:, None] * np.indices(shape).reshape(len(shape), -1)).sum(0)
    offsets = np.asarray(reverse, dtype=np.int64) * nc * nc
    return corners.astype(np.int64), offsets.astype(np.int64)


def gram_chunk_sums(backend: Backend, cross: Any, gram: Any, rows: GramRows) -> list[_Sum]:
    """The step from the Gram products of one scale j3 (:func:`gram_sums`) to the chunks of
    its S3 and S4 segments, shared by the two loops (reference, §10.5.3): the sums of S3, complex
    ``(Nb, n3, n_o2 · n_o3)``, when ``cross`` is given, then those of S4,
    ``(Nb, n4, n_o1 · n_o2 · n_o3)``, when ``gram`` is, one item per segment,
    each with its per-chunk denominators, waiting for :func:`_divide_level`. The
    chunks are in the order of the buffer, the orientations of each chunk in C order (l1, l2,
    l3, each with one axis per block of a tensor product).

    The rows P of the products are the arms, each with its orientations (``rows.arms``, held in
    reverse block order) and channels; the band orientations l3 lead, in reverse
    block order too. S4 is read where it is, never transposed whole: one ``take`` of the entries
    of its chunks, at the corners of the chunks plus the offsets of their orientations; only the
    small result is put in the order of the buffer. S3, a smaller product, is read by one slice
    per arm, every channel pair at once (single-domain data, ``S3Chunks.taken`` ``None``), or
    transposed whole, then one ``take`` of its rows (tensor products): the same values either
    way, and each the read with which JAX compiles the gradient of its loop as before this step
    was shared, bit for bit (XLA contracts products and sums differently after another read)."""
    xp = backend.xp
    nc, b = rows.n_channels, len(rows.band)
    n_batch = int(cross.shape[0] if cross is not None else gram.shape[0])
    n_band, n_arms = math.prod(rows.band), len(rows.arms)

    def c_order(first: int) -> tuple[int, ...]:
        # The axes first … first + B - 1 hold one orientation per block, in reverse order.
        return tuple(first + b - 1 - i for i in range(b))

    sums: list[_Sum] = []
    for s3 in rows.s3 if cross is not None else ():
        if s3.rows.shape[0] == 0:
            continue
        # The arms of the segment, those of one orientation shape: consecutive rows of the product.
        shape = rows.arms[int(s3.rows[0]) // (nc * nc)]
        n_o = math.prod(shape)
        if s3.corners is not None:
            # Arms with uneven numbers of orientations (a tensor product, M-LOWPASS):
            # [Nb, l3, (arm, l2, c1, c2)], the entries of each chunk at its corner plus the
            # offsets of l2; then [Nb, chunk, l2, l3], each in C order, as S4 below.
            n_l2 = int(s3.offsets.shape[0])
            positions = xp.reshape(
                xp.reshape(s3.corners, (-1, 1)) + xp.reshape(s3.offsets, (1, -1)), (-1,)
            )
            flat = xp.reshape(cross, (n_batch, n_band, -1))
            taken = xp.reshape(
                xp.take(flat, positions, axis=2), (n_batch, *rows.band[::-1], -1, n_l2)
            )
            chunks = xp.permute_dims(taken, (0, b + 1, b + 2, *c_order(1)))
        elif s3.taken is None:
            first = rows.arms.index(shape)
            n_same = rows.arms.count(shape)
            start = nc * sum(math.prod(s) for s in rows.arms[:first])
            own = cross if n_same == n_arms else cross[:, :, start : start + n_same * n_o * nc]
            # The arms and the channel pairs of the chunks: rows = (pair, arm), pairs outer.
            table = np.asarray(s3.rows, dtype=np.int64) - first * nc * nc
            arms = tuple(int(a) for a in dict.fromkeys((table // (nc * nc)).tolist()))
            pairs = np.unique(table % (nc * nc))
            if not np.array_equal(table, (pairs[:, None] + np.array(arms) * nc * nc).ravel()):
                raise RuntimeError(
                    "an internal inconsistency of ESTEL: report it as a bug, with the shape of "
                    "the data, J, L and cross_matrix. The S3 chunks of a scale of the scattering "
                    "loop are not every arm for every channel pair."
                )
            # [Nb, l3, arm, l2, c1, c2]: one arm at a time, each moved to [Nb, c1, c2, l2, l3]
            # before the arms are stacked, [Nb, c1, c2, arm, l2, l3], then the pairs kept.
            grid = xp.reshape(own, (n_batch, n_band, n_same, n_o, nc * nc))
            moved = xp.stack([xp.permute_dims(grid[:, :, a], (0, 3, 2, 1)) for a in arms], axis=2)
            chunks = _c_order(xp, moved, (shape, rows.band))
            if pairs.shape[0] < nc * nc:
                chunks = xp.take(chunks, constant(backend, pairs, chunks, "int32"), axis=1)
        else:
            # [Nb, l3 (B, reversed), arm, l2 (B, reversed), c1, c2] -> [Nb, arm, c1, c2, l2, l3]
            grid = xp.reshape(cross, (n_batch, *rows.band[::-1], n_arms, *shape[::-1], nc, nc))
            moved = xp.permute_dims(
                grid, (0, b + 1, 2 * b + 2, 2 * b + 3, *c_order(b + 2), *c_order(1))
            )
            flat = xp.reshape(moved, (n_batch, n_arms * nc * nc, n_o * n_band))
            chunks = xp.take(flat, s3.taken, axis=1)
        value = xp.reshape(chunks, (n_batch, -1, n_o * n_band))
        sums.append(_Sum("S3", value, s3.denominators))
    for s4 in rows.s4 if gram is not None else ():
        if int(s4.corners.shape[0]) == 0:
            continue
        # [Nb, l3, (arm1, l1, c1, arm2, l2, c2)]: the entries of each chunk, at its corner plus
        # the offsets of (l1, l2); then [Nb, chunk, (l1, l2), l3], l3 in C order.
        n_l12 = int(s4.offsets.shape[0])
        positions = xp.reshape(
            xp.reshape(s4.corners, (-1, 1)) + xp.reshape(s4.offsets, (1, -1)), (-1,)
        )
        flat = xp.reshape(gram, (n_batch, n_band, -1))
        taken = xp.reshape(xp.take(flat, positions, axis=2), (n_batch, *rows.band[::-1], -1, n_l12))
        moved = xp.permute_dims(taken, (0, b + 1, b + 2, *c_order(1)))
        sums.append(_Sum("S4", xp.reshape(moved, (n_batch, -1, n_l12 * n_band)), s4.denominators))
    return sums


# ---------------------------------------------------------------------- the correction of M-COV

Fix = Callable[[list[Any]], list[Any]]
"""Corrects the divided means of a level or a scale (M-COV): takes them with the means of the
maps last, returns the corrected means, the maps' means removed."""


def centred_first(
    backend: Backend, x: Any, window: Any, denominator: float, axes: tuple[int, ...]
) -> Any:
    """``x``, a real map that ends with a low-pass filter, minus its mean over its window, taken in
    double precision where the backend has it (maths.md M-COV, "Numerical stability"): the mean
    of such a map can dominate its fluctuations, so that correcting its covariances alone would
    lose digits in single precision. They are then corrected for the residual mean. ``window``
    is the window as ``sum_valid`` takes it, and ``denominator`` its number of pixels; the sum
    goes through :func:`_global_sum`. Shared by the two loops."""
    xp = backend.xp
    wide = xp.astype(x, xp.result_type(xp.float64))
    mean = _global_sum(sum_valid(wide, window, axes)) / denominator
    mean = xp.astype(mean, x.dtype)
    return x - xp.reshape(mean, (*tuple(mean.shape), *(1,) * len(axes)))


@dataclass(frozen=True, eq=False)
class SecondLayerMeans:
    """The windows over which the loop takes the means of the second-layer maps and of the band
    map of one scale j3, for the correction of M-COV (``C_ik = G_ik - m_{i|k} conj(m_{k|i})``,
    each mean over the window of its pair; M-WIN). Static: part of the plan of every geometry.

    A map's window depends on its history only (M-WIN, "Few windows per level"): the level has
    the window of the band map and one per arm scale j2. The window of a pair is the intersection
    of its two maps' windows; a map is already zero outside its own window, so its mean over the
    pair's window is its sum over its partner's window, divided by :attr:`counts`. Built by
    :func:`means_over_boxes` or :func:`means_over_maps`."""

    boxes: tuple[Box, ...]
    """Without missing values, the distinct windows of the maps, rectangles, at most one per
    width of M-CROP, or per combination of the widths of the blocks of a tensor product (one, the
    whole level, on HEALPix data), each as its bounds per spatial axis; the sums are sums over
    slices, without weights (maths.md M-COV, "Cost"). Empty with missing values,
    whose windows are the 0/1 maps of the level."""
    arm_windows: tuple[int, ...]
    """For each arm, the position of its window among the windows of the means (:attr:`boxes`, or
    the 0/1 maps of the level)."""
    band_window: int | None
    """The position of the window of the band map, ``None`` when j3 has no S3, or an S3 that takes
    no correction since the mean of the band map is proved zero: that of the low-pass scale on
    periodic data without mask (maths.md M-LOWPASS), whose S4 is corrected."""
    counts: NDArray[np.float64]
    """``(D, D)``, read-only: the number of pixels of the intersection of the windows ``a`` and
    ``b``, the denominator of the mean over a pair's window; ``(Nb, D, D)`` with one mask per
    batch element (maths.md M-MASK-BATCH)."""


def means_over_boxes(arms: Sequence[Box], band: Box | None) -> SecondLayerMeans:
    """The :class:`SecondLayerMeans` of maps whose windows are rectangles: that of each arm, and
    that of the band map (``None`` without S3); equal rectangles are one window."""
    boxes = tuple(dict.fromkeys([*arms, *([] if band is None else [band])]))
    position = {box: i for i, box in enumerate(boxes)}

    def overlap(a: Box, b: Box) -> float:
        sides = (min(s, t) - max(p, q) for (p, s), (q, t) in zip(a, b, strict=True))
        return float(math.prod(max(0, side) for side in sides))

    counts = np.array([[overlap(a, b) for b in boxes] for a in boxes], dtype=np.float64)
    counts.flags.writeable = False
    return SecondLayerMeans(
        boxes=boxes,
        arm_windows=tuple(position[box] for box in arms),
        band_window=None if band is None else position[band],
        counts=counts,
    )


def means_over_maps(
    windows: Sequence[NDArray[np.float64]],
    arm_windows: tuple[int, ...],
    band_window: int | None,
    per_element: bool = False,
) -> SecondLayerMeans:
    """The :class:`SecondLayerMeans` of maps whose windows are the 0/1 maps ``windows`` of the
    level: ``arm_windows`` and ``band_window`` are their positions. With one mask per batch
    element (maths.md M-MASK-BATCH), given as ``per_element``, a window is ``(Nb, *spatial)``."""
    if per_element:
        flat = np.stack([np.reshape(w, (w.shape[0], -1)) for w in windows], axis=1)
    else:
        flat = np.stack([np.reshape(w, -1) for w in windows])
    counts = np.matmul(flat, np.swapaxes(flat, -1, -2))
    counts.flags.writeable = False
    return SecondLayerMeans(
        boxes=(), arm_windows=arm_windows, band_window=band_window, counts=counts
    )


def first_layer_centring(
    backend: Backend,
    w: Any,
    weights: Any,
    denominator: float,
    pairs: ChannelPairs,
    axes: tuple[int, ...],
    found: list[_Sum],
) -> tuple[list[_Sum], Fix]:
    """The sums of the S1 and S2 means of one scale, ``found`` (:func:`first_layer_sums`),
    with that of the mean m of the map W_j x, ``(Nb, L, Nc)``, over the window of S1 and
    S2, and the fix that corrects S2 once divided (maths.md M-COV; M-WIN: S2 over the window of
    its map, that of S1): ``|m|²`` off the auto S2, ``m(c1) conj(m(c2))`` off the cross S2. S1
    is not corrected. Shared by the two loops, the orientations of a tensor product flattened."""
    xp = backend.xp
    n_batch, n_orient, n_channels = (int(n) for n in w.shape[:3])
    n_s1 = len(pairs.auto) + len(pairs.cross)
    sums = [*found, _Sum("mean", sum_valid(w, weights, axes), denominator)]

    def fix(parts: list[Any]) -> list[Any]:
        *kept, flat = parts
        m = backend.real_pairs_to_complex(xp.reshape(flat, (n_batch, n_orient, n_channels, 2)))

        def auto(part: Any, c: int) -> Any:
            return part - xp.real(m[:, :, c] * xp.conj(m[:, :, c]))

        def cross(part: Any, c1: int, c2: int) -> Any:
            second = backend.real_pairs_to_complex(xp.reshape(part, (n_batch, n_orient, 2)))
            corrected = second - m[:, :, c1] * xp.conj(m[:, :, c2])
            return xp.reshape(backend.complex_to_real_pairs(corrected), (n_batch, -1))

        first_cross = n_s1 + len(pairs.auto)
        return [
            *kept[:n_s1],
            *(auto(kept[n_s1 + i], c) for i, c in enumerate(pairs.auto)),
            *(cross(kept[first_cross + i], *p) for i, p in enumerate(pairs.cross)),
        ]

    return sums, fix


def second_layer_sums(
    backend: Backend,
    v: Any,
    band: Any,
    rows: GramRows,
    with_s3: bool,
    with_s4: bool,
    means: SecondLayerMeans | None,
    tables: Any,
    windows: Any,
) -> tuple[list[_Sum], Fix | None]:
    """The sums of the S3 and S4 means of one scale j3, from two Gram products
    (:func:`gram_sums`), the chunks of its segments in the order of the buffer
    (:func:`gram_chunk_sums`); and, where the plan corrects j3 (``means``; maths.md M-COV, "What
    the plan centres"), the sums of the means of the maps over the windows of the level, with the
    fix that corrects S3 and S4 once they are divided. Shared by the two loops.

    ``v`` holds the second-layer maps, ``(Nb, L3, P, *spatial)``, P the rows of the products, each
    arm with its orientations and channels (``rows.arms``), and ``band`` the
    band map, ``(Nb, L3, Nc, *spatial)``, both already zero outside their own windows.
    ``tables`` are the three tables of ``means``
    (``_filters.centring_tables``), ``None`` without ``means``, and ``windows`` the 0/1 windows of
    the level, ``(D, *spatial)``, with missing values. S3 is not corrected when ``means`` has no
    window for the band map."""
    cross, gram = gram_sums(v, band, with_s3, with_s4)
    found = gram_chunk_sums(backend, cross, gram, rows)
    if means is None:
        return found, None

    # The sum of a map over each window k of the level is its sum over the intersection of its
    # own window with k. Divided by the number of pixels of that intersection, it is m_{p|q},
    # the mean of the map p over the window of its pair with any map q of window k.
    xp = backend.xp
    ndim = len(v.shape) - 3
    n_batch, n_band, n_rows = (int(n) for n in v.shape[:3])
    own, row_counts, band_counts = tables
    band_window = means.band_window
    fix_s3 = with_s3 and band_window is not None
    arm_sums = window_sums(backend, v, means, windows, ndim)  # (Nb, L3, P, D)
    sums = [*found, _Sum("mean", arm_sums, 1.0)]
    if fix_s3:
        sums.append(_Sum("mean", window_sums(backend, band, means, windows, ndim), 1.0))
    n_found, n_windows = len(found), int(arm_sums.shape[-1])
    # The items that take no correction, the S3 of a band map whose mean is proved zero, first.
    n_exact = 0 if fix_s3 else sum(item.family == "S3" for item in found)

    def as_complex(flat: Any, shape: tuple[int, ...]) -> Any:
        return backend.real_pairs_to_complex(xp.reshape(flat, (*shape, 2)))

    def fix(parts: list[Any]) -> list[Any]:
        kept = parts[:n_found]
        of_rows = as_complex(parts[n_found], (n_batch, n_band, n_rows, n_windows)) / row_counts
        of_pairs = of_cross = None
        if with_s4:
            pair_means = xp.take(of_rows, own, axis=-1)  # m_{p|q}, (Nb, L3, P, P)
            of_pairs = pair_means * xp.conj(xp.matrix_transpose(pair_means))
        if fix_s3:
            shape = (n_batch, n_band, rows.n_channels, n_windows)
            of_band = as_complex(parts[n_found + 1], shape)
            band_on_rows = xp.take(of_band / band_counts, own, axis=-1)  # m_{band c|p}
            of_cross = of_rows[..., band_window][..., None] * xp.conj(
                xp.matrix_transpose(band_on_rows)
            )
        corrections = gram_chunk_sums(backend, of_cross, of_pairs, rows)
        return [
            *kept[:n_exact],
            *(
                part - xp.reshape(backend.complex_to_real_pairs(item.value), (n_batch, -1))
                for part, item in zip(kept[n_exact:], corrections, strict=True)
            ),
        ]

    return sums, fix


def window_sums(
    backend: Backend, maps: Any, means: SecondLayerMeans, windows: Any, ndim: int
) -> Any:
    """The sums of ``maps``, ``(..., *spatial)``, already zero outside their own windows, over
    each window of the level (maths.md M-COV, "Cost"), ``(..., D)``: over slices, without
    weights, for rectangles (data without mask); with a mask, one real product of
    the real and the imaginary parts of the maps, as rows, with the 0/1 windows ``windows``,
    ``(D, *spatial)``, or ``(D, Nb, *spatial)`` with one mask per batch element (maths.md
    M-MASK-BATCH) (``data._moments.gram_sum``): half the work of a complex product, whose
    windows would have a zero imaginary part."""
    xp = backend.xp
    spatial = tuple(range(-ndim, 0))
    if means.boxes:
        return xp.stack(
            [
                xp.sum(crop(maps, tuple(slice(start, stop) for start, stop in box)), axis=spatial)
                for box in means.boxes
            ],
            axis=-1,
        )
    lead = tuple(int(n) for n in maps.shape[: len(maps.shape) - ndim])
    flat = xp.reshape(maps, (*lead, -1))
    parts = xp.concat([xp.real(flat), xp.imag(flat)], axis=-2)  # (..., 2P, n)
    rows = xp.reshape(windows, (*tuple(windows.shape[: len(windows.shape) - ndim]), -1))
    if len(rows.shape) == 3:  # one mask per batch element: (D, Nb, n) -> (Nb, 1, D, n)
        rows = xp.permute_dims(rows, (1, 0, 2))[:, None]
    sums = gram_sum(parts, rows)  # (..., 2P, D)
    re, im = sums[..., : lead[-1], :], sums[..., lead[-1] :, :]
    return backend.real_pairs_to_complex(xp.stack([re, im], axis=-1))


# ---------------------------------------------------------------------- the buffer


def _c_order(xp: Any, value: Any, groups: tuple[tuple[int, ...], ...]) -> Any:
    """``value``, ``(Nb, n, …)`` with its last axes, one per entry of ``groups``, the orientations
    of one filter each, held in reverse block order, with each of them in C order (``groups``
    holds the orientations of each, in C order): nothing to do for one block."""
    if all(len(shape) == 1 for shape in groups):
        return value
    head = tuple(int(n) for n in value.shape[: len(value.shape) - len(groups)])
    grid = xp.reshape(value, (*head, *(n for shape in groups for n in shape[::-1])))
    b = len(groups[0])
    first = len(head)
    order = tuple(first + g * b + b - 1 - i for g in range(len(groups)) for i in range(b))
    moved = xp.permute_dims(grid, (*range(first), *order))
    return xp.reshape(moved, (*head, *(math.prod(shape) for shape in groups)))


def compact_buffer(
    backend: Backend,
    families: Mapping[str, Sequence[Any]],
    s4_packs: Sequence[Pack],
    s4_tables: Sequence[Any],
    s3_packs: Sequence[Pack],
    s3_tables: Sequence[Any],
) -> Any:
    """The compact buffer ``(Nb, n_floats)`` of a loop from its divided means, by family in
    the order of the buffer: ``families`` holds, for mean and var, S1 and S2, real ``(Nb, m)``
    arrays whose concatenation is the floats of the family, and for S3 and S4 the divided sums of
    :func:`gram_chunk_sums`, segment by segment, their chunks packed into the floats of the
    canonical set (maths.md M-CANON; ``statistics._layout.pack``), by ``s3_packs`` and
    ``s4_packs`` and their tables ``s3_tables`` and ``s4_tables``, one per run of segments of one
    orientation shape (``statistics._layout.pack_runs``). Shared by the two loops."""
    xp = backend.xp

    def packed(values: list[Any], packs: Sequence[Pack], tables: Sequence[Any]) -> list[Any]:
        found: list[Any] = []
        for spec, of_spec in zip(packs, tables, strict=True):
            n_o = int(spec.within.shape[1])
            run: list[Any] = []
            while sum(int(v.shape[1]) for v in run) < int(spec.kinds.shape[0]):
                value, values = values[0], values[1:]
                run = [*run, xp.reshape(value, (int(value.shape[0]), -1, n_o, 2))]
            found.append(pack(backend, xp.concat(run, axis=1), spec, of_spec))
        return found

    s3 = list(families["S3"])
    if s3:
        s3 = packed(s3, s3_packs, s3_tables)
    parts = [*families["moments"], *families["S1"], *families["S2"], *s3]
    values = list(families["S4"])
    if not values:
        return xp.concat(parts, axis=1)
    return xp.concat([*parts, *packed(values, s4_packs, s4_tables)], axis=1)
