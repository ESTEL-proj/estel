"""The scattering loop of single-domain data (1D, 2D and HEALPix): STL's loop structure, in
functional style (reference, §3.1.1; transfer document, Part II, §12.6; maths.md §1.6 to 1.7; tasks
T2.4, T2.5).

:func:`values_single_domain` is the pure function at the core of
``estel.functional.scattering`` for single-domain data: it takes the data, the static plan and
the filters, and returns the statistics without normalisation, in the compact buffer
(``_loop.ScatteringValues``; reference, §10.5.2). The normalisation and the ``STStatistics``
object are added by ``estel.functional.scattering``. What it shares with the loop of tensor
products (``_loop_tensor_prod``) is in ``_loop``.

It follows STL's loop over the levels (``ST_Operator.apply`` at `master` ``8eaf769``,
``_compute_ST_loop`` at `2D+1D` ``8f51143``): for each level d, and for each scale j3 computed
at d, read from the plan (``plan.scale_levels``; in 1.0.0 the scale j3 = d alone, maths.md
M-NOT), the first layer W_{j3} x and U_{j3} = |W_{j3} x| at level d, the S1 and S2 means; the
second layer ψ_{l3} ⋆ U_{j2} at level d for every j2 ≤ j3 at once, and the S3 and S4 means of
j3; then the means of the level are divided, and the field and every U_{j2} go down one
level.

**The second layer is a Gram product** (maths_step2.md M-GRAM; reference, §10.5.3; task T2.12).
Where STL loops over j2 and j1 and takes one mean of a product array per pair of scales, the
second-layer maps of a level are computed by one convolution, with the band orientation l3 as
their leading axis, ``(Nb, L3, j2, L2, Nc, *spatial)``: for one l3, the maps of every scale,
channel and orientation are the rows of a matrix A, with no copy. Each map is set to zero
outside its own window (its border crop and its valid pixels), and the sums of every S4 of the
level are the matrix A A^H, those of every S3 the product of A with the windowed band map
W_{j3} x: one matrix product each, for all the band orientations (:func:`gram_sum`, by blocks
of pixels added in double precision when the data are in single precision). The sum of a pair
then runs over the intersection of its two windows, the larger of the two borders and the
union of the two masks, which is STL's window for that pair, and it is divided by the number
of pixels of that intersection, the denominator of the plan. The product also holds the pairs
STL does not compute (j1 > j2, about half of it): they are not read. Every value is STL's up
to the order of the sums. The convolutions and the downsamplings are those of the wavelet operator
(``WaveletOperatorSingleDomain.apply``, ``downsample``; reference, §2.3): the loop sees levels, maps
and weights, and does not depend on the geometry. Nothing is written in place (reference, §3.1,
rule 1): every step returns a new array. The step from the Gram products to the chunks of the
buffer is the one of tensor products (``_loop.gram_chunk_sums``): the S3 and S4 chunks of j3
are read from the products by one slice per arm and one ``take``, with the rows of its chunks,
built in NumPy with the plan (``statistics._layout.gather_single_domain``); the S1 and S2 chunks
of a scale are put in the order of the buffer (``_loop.first_layer_floats``); and the families
are concatenated at the end, S4 packed with its real diagonal (``_loop.compact_buffer``; reference,
§10.5.3, §10.5.9): no full-grid tensor is written in the computation (review rule X5). The
loops run over scales, levels and channel pairs, as STL's, never over pixels or orientations.

**The low-pass scale** (maths.md M-LOWPASS; LF6). On 1D, 2D and HEALPix data the last level holds
one more scale, j = J, after the wavelet scale J-1: its filter is the low-pass filter Φ, with one
orientation. The band map is X = Φ x (:func:`_lowpass_map`), the arms are the low-pass maps Φ
U_{j2} of every modulus and of that of X itself (:func:`_lowpass_arms`), and their means go the
way of those of the other scales, S3 and S4 being one Gram product of J L + 1 rows per channel.

**Sums, then division.** Every mean is a weighted sum over the pixels divided by a denominator
of the plan (M-MEAN). The loop takes the sums of a level, stacks them, passes them once to the
hook ``_loop._global_sum``, read from its module at each call, then divides (``_loop``). A scale
with cross pairs of channels passes the sums of its moduli first, for the ε of the cross S1
(M-S1-EPS).

Missing values are weights (reference, §3.1.1; maths.md OP-27): the field is set to 0 at its
missing pixels before anything else, so that every intermediate array is finite, and every mean
reads only the pixels its weights keep (M-MEAN, M-MASK, M-CROP). The field and the moduli go down
the levels as numerators, the map with its missing pixels set to 0, with no threshold between
the steps, and each filter reads them divided by one minus the missing fraction at its level
(M-DOWN-MASK-LINEAR; ``WaveletOperatorSingleDomain.reweight``). The means the plan lists as
empty (OP-3), or as having one pixel (M-COV, "The window"), are not computed: they are absent
from the buffer, and NaN in the full-grid view, like the structural NaN (M-CHAN).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from ..backend import _registry
from ..backend._protocol import Backend
from ..data._base import Data
from ..data._moments import modulus
from ..spectra._estimators import spectrum_floats_cartesian
from ..statistics._layout import GatherSingleDomain, gather_single_domain
from ..wavelets._operator import MeanWeights, WaveletOperatorSingleDomain
from . import _loop
from ._filters import STFiltersSingleDomain, window_single_domain
from ._loop import (
    Fix,
    GramRows,
    S3Chunks,
    S4Chunks,
    ScatteringValues,
    _divide_level,
    _Sum,
    centred_first,
    compact_buffer,
    field_moments,
    first_layer_centring,
    first_layer_floats,
    first_layer_sums,
    second_layer_sums,
)

if TYPE_CHECKING:
    from ._plan import STPlanSingleDomain


def values_single_domain(
    data: Data, plan: STPlanSingleDomain, filters: STFiltersSingleDomain
) -> ScatteringValues:
    """The statistics of ``data`` without normalisation (maths.md M-MOM, M-W1, M-S1 to M-S4, and
    M-PS-2D or M-PS-1D, and M-PS-FREQ, when the plan holds the power spectrum), STL's
    ``ST_Operator`` with ``norm="vanilla"``.

    ``data`` has the static metadata ``plan`` was built from (geometry, spatial shape, ``pbc``,
    mask, number of channels); ``filters`` are those of the plan, on the data's backend and
    dtype. With ``plan.standardize``, each map is first standardised (STL's
    ``apply(standardize=True)``, M-MOM), and the mean and standard deviation removed are
    returned with the statistics. Pure: nothing is modified, nothing depends on array values.
    """
    backend = _registry.backend_named(data.backend)
    xp = backend.xp
    axes = tuple(range(-data.ndim, 0))
    pairs = plan.pairs
    wavelets = WaveletOperatorSingleDomain.from_parts(data, plan.wavelets, filters.wavelets)

    def total(x: Any) -> Any:
        return _loop._global_sum(x)

    # The field, finite everywhere: missing pixels are 0, never read (OP-27).
    x = data.array
    if filters.valid is not None:
        x = xp.where(filters.valid, x, xp.zeros_like(x))
    window, count = _window(xp, filters, ("moments",), plan.moments, filters.moments, 2)
    raw = x
    x, pending, mean_pre_std, std_pre_std = field_moments(
        x,
        window,
        count,
        axes,
        plan.standardize,
    )
    # The field of the spectrum, at full resolution, as in 1.0.0: after the standardisation, not
    # centred without it (maths.md M-COV, "The data mean, first").
    field = x if plan.standardize else raw
    gather = gather_single_domain(plan)
    families: dict[str, list[Any]] = {"moments": [], "S1": [], "S2": [], "S3": [], "S4": []}
    # What pending holds, in order, and how to correct each piece once divided (M-COV).
    pieces = [_Piece("moments", len(pending), None)]

    # x and the moduli U_{j2} x of every scale computed so far, at the current level. With missing
    # values they are numerators once downsampled, and wavelets.reweight gives their values
    # (maths.md M-DOWN-MASK-LINEAR): an invalid pixel, 0 in the values, still feeds the next level.
    moduli: dict[int, Any] = {}
    for level in plan.levels:
        # The scales computed at this level, from the plan: in 1.0.0, the scale j3 = level; at
        # the last level, the low-pass scale J too, after the wavelet scale J-1 (M-LOWPASS).
        for j3 in (j for j in plan.scales if plan.scale_levels[j] == level):
            if plan.has_lowpass and j3 == plan.J:
                w, u = _lowpass_map(backend, wavelets, plan, filters, x)  # X, (Nb, 1, Nc, …)
            else:
                w = wavelets.apply(wavelets.reweight(x, level), j3)  # W_{j3} x: (Nb, L, Nc, …)
                u = modulus(w)  # U_{j3} x
            moduli = {**moduli, j3: u}

            if j3 in plan.first_layer:
                weights, denominator = _window(
                    xp, filters, ("S1", j3), plan.first_layer[j3], filters.first_layer[j3], 3
                )
                found = first_layer_sums(w, u, weights, denominator, pairs, axes)
                fix = None
                if plan.centring.corrects:
                    found, fix = first_layer_centring(
                        backend, w, weights, denominator, pairs, axes, found
                    )
                # In the canonical set (M-CANON): the filter of the low-pass scale is real, and
                # 1D data with L = 2 keep the first of their two conjugate orientations.
                lowpass = plan.has_lowpass and j3 == plan.J
                kept = (0,) if plan.paired and not lowpass else None
                piece = _Piece("first", len(found), fix, plan.orientations_at(j3), lowpass, kept)
                pending, pieces = [*pending, *found], [*pieces, piece]

            if j3 in plan.second_layer:
                found, fix = _second_layer(backend, wavelets, plan, filters, j3, moduli, w)
                pending = [*pending, *found]
                pieces = [*pieces, _Piece("second", len(found), fix)]

        families = _collect(backend, plan, gather, families, pieces, pending, total)
        pending, pieces = [], []

        if level < plan.levels[-1]:
            x = wavelets.downsample(x, level)
            moduli = {j2: wavelets.downsample(u2, level, (j2,)) for j2, u2 in moduli.items()}

    # The families concatenated in the order of the buffer (reference, §10.5.3, §10.5.9), the S4
    # chunks packed with their real diagonal: no full-grid tensor inside the computation (review
    # rule X5).
    buffer = compact_buffer(
        backend, families, gather.s4_packs, filters.s4_pack, gather.s3_packs, filters.s3_pack
    )
    if plan.spectrum is not None and filters.spectrum is not None:
        # The power spectrum, the last floats of the buffer (maths.md §1.9, M-FLAT; task T4.1),
        # with the estimators of spectra._estimators, on the field after the standardisation.
        floats = spectrum_floats_cartesian(backend, field, plan.spectrum, filters.spectrum)
        buffer = xp.concat([buffer, floats], axis=1)
    return ScatteringValues(
        buffer=buffer,
        mean_pre_std=mean_pre_std,
        std_pre_std=std_pre_std,
    )


def _window(
    xp: Any, filters: STFiltersSingleDomain, key: Any, weights: MeanWeights, array: Any, lead: int
) -> tuple[Any, Any]:
    """The window of the mean ``key`` as the sums take it (``_filters.window_single_domain``) and
    its denominator. With one mask per batch element (maths.md M-MASK-BATCH), the window of every
    element and its number of pixels, with axes of length 1 for the ``lead - 1`` axes that the
    maps have between the batch and the pixels: ``(Nb, 1, …, *spatial)`` and ``(Nb, 1, …)``."""
    window = window_single_domain(weights, array)
    if key not in filters.counts:
        return window, weights.denominator
    ones = (1,) * (lead - 1)
    n_batch, *spatial = (int(n) for n in window.shape)
    count = xp.reshape(filters.counts[key], (n_batch, *ones))
    return xp.reshape(window, (n_batch, *ones, *spatial)), count


class _Piece(NamedTuple):
    """Consecutive sums of a level that belong together: the mean and var, the S1 and S2 of a
    scale, or the S3 and S4 of a scale j3."""

    kind: str
    """``"moments"``, ``"first"`` or ``"second"``."""
    n: int
    """Their number, with the sums of the means of the maps, the last, when they are corrected."""
    fix: Fix | None
    """What corrects them once they are divided (M-COV)."""
    orientations: int = 0
    """For S1 and S2, the orientations of the scale (``STPlanSingleDomain.orientations_at``)."""
    real: bool = False
    """For S1 and S2, whether the filter of the scale is real, a cross chunk then giving its real
    part alone (maths.md M-CANON, "Real filters")."""
    kept: tuple[int, ...] | None = None
    """For S1 and S2, the orientations stored, when the scale keeps one of two conjugate
    orientations (M-CANON); ``None`` for all."""


def _collect(
    backend: Backend,
    plan: STPlanSingleDomain,
    gather: GatherSingleDomain,
    families: dict[str, list[Any]],
    pieces: list[_Piece],
    pending: list[_Sum],
    total: Any,
) -> dict[str, list[Any]]:
    """``families`` with the means of one level added: its sums ``pending`` divided once
    (``_loop._divide_level``, one global sum), then read piece by piece (``pieces``: mean and
    var, the S1 and S2 of a scale, the S3 and S4 of a scale j3), each into its family. A piece
    with a fix holds the sums of the means of its maps last: the fix takes them, corrects the
    others (M-COV) and returns them, in their order."""
    divided = _divide_level(backend, pending, total)
    offset = 0
    for kind, n, fix, n_orient, real, kept in pieces:
        part, items = divided[offset : offset + n], pending[offset : offset + n]
        offset += n
        if fix is not None:
            part = fix(part)
            items = items[: len(part)]
        if kind == "moments":
            families = {**families, "moments": [*families["moments"], *part]}
        elif kind == "first":
            floats = first_layer_floats(
                backend, part, plan.pairs, gather.first_pairs, (n_orient,), real, kept
            )
            families = {
                name: [*v, floats[name]] if name in floats else v for name, v in families.items()
            }
        else:
            for item, value in zip(items, part, strict=True):
                families = {**families, item.family: [*families[item.family], value]}
    return families


def _second_layer(
    backend: Backend,
    wavelets: WaveletOperatorSingleDomain,
    plan: STPlanSingleDomain,
    filters: STFiltersSingleDomain,
    j3: int,
    moduli: dict[int, Any],
    w: Any,
) -> tuple[list[_Sum], Fix | None]:
    """The sums of the S3 and S4 means of scale ``j3``, at the level of ``j3``, from two Gram
    products (M-GRAM), the chunks of the segments of j3 in the order of the buffer
    (``_loop.gram_chunk_sums``); and, where the plan corrects them (maths.md M-COV), the sums
    of the means of the maps over the windows of the level, with the fix that subtracts the
    correction once they are divided (``_loop.second_layer_sums``).

    ``moduli`` holds U_{j2} at the level of j3, ``(Nb, L, Nc, *spatial)``, for every j2 ≤ j3 (its
    numerator, with missing values, where j2 is of a level below), and ``w`` is the band map
    W_{j3} x, ``(Nb, L, Nc, *spatial)``: every map has the orientation of its last convolution
    right after the batch axis. At the low-pass scale J, the last filter
    is Φ, of one orientation (maths.md M-LOWPASS): the arms are those of :func:`_lowpass_arms`,
    and ``w`` is the low-pass map X, ``(Nb, 1, Nc, *spatial)``.
    """
    xp = backend.xp
    maps = plan.second_layer[j3]
    windows = filters.second_layer[j3]
    n_band = plan.orientations_at(j3)
    if plan.has_lowpass and j3 == plan.J:
        v = _lowpass_arms(backend, wavelets, plan, filters, moduli, windows)
    else:
        # The moduli of the scales j2 ≤ j3, stacked (real, 1/(2L) of the second layer), then one
        # convolution: ψ_{l3} ⋆ U_{j2} x, (Nb, L3, j2, L2, Nc, *spatial), l3 leading.
        level = plan.scale_levels[j3]
        arms = xp.stack([wavelets.reweight(moduli[j2], level, (j2,)) for j2 in maps.arms], axis=1)
        v = wavelets.apply(arms, j3)
        if windows is not None:
            # Each map is zero outside its own window: a pair is then summed over the
            # intersection of its two windows, STL's window for that pair.
            of_arms = xp.stack([windows[i] for i in maps.arm_windows], axis=0)
            if plan.elements:  # (j2, Nb, *spatial) -> (Nb, 1, j2, 1, 1, *spatial)
                order = (1, 0, *range(2, 2 + plan.ndim))
                v = v * xp.permute_dims(of_arms, order)[:, None, :, None, None]
            else:
                v = v * of_arms[(slice(None), None, None, *([slice(None)] * plan.ndim))]
        spatial = tuple(int(n) for n in v.shape[5:])
        v = xp.reshape(v, (int(v.shape[0]), n_band, -1, *spatial))
    band = w  # (Nb, L3, Nc, *spatial)
    with_s3 = any((j2, j3) in plan.s3 for j2 in maps.arms)
    with_s4 = any(key[2] == j3 for key in plan.s4)
    if windows is not None and with_s3 and maps.band_window is not None:
        of_band = windows[maps.band_window]
        band = band * (of_band[:, None, None] if plan.elements else of_band)
    gather = gather_single_domain(plan)
    rows = GramRows(
        arms=plan.arms_at(j3),
        band=(n_band,),
        n_channels=plan.n_channels,
        s3=tuple(
            S3Chunks(segment.rows, None, denominators)
            for segment, denominators in zip(
                gather.s3[j3], filters.s3_denominators[j3], strict=True
            )
        ),
        s4=tuple(
            S4Chunks(*tables)
            for tables in zip(
                filters.s4_corners[j3],
                filters.s4_offsets[j3],
                filters.s4_denominators[j3],
                strict=True,
            )
        ),
    )
    centring = plan.centring
    # Read by their keys: missing windows or tables fail, never leave S3 and S4 uncentred.
    means = centring.second_layer[j3] if centring.corrects_second(j3) else None
    return second_layer_sums(
        backend,
        v,
        band,
        rows,
        with_s3,
        with_s4,
        means,
        None if means is None else filters.centring[j3],
        windows,
    )


# ---------------------------------------------------------------------- the low-pass scale


def _lowpass_map(
    backend: Backend,
    wavelets: WaveletOperatorSingleDomain,
    plan: STPlanSingleDomain,
    filters: STFiltersSingleDomain,
    x: Any,
) -> tuple[Any, Any]:
    """The low-pass map X = Φ x of the field ``x`` at the level of the last scale, and its modulus
    U_J = |X - ⟨X⟩| (maths.md M-LOWPASS, "Maps"), ``(Nb, 1, Nc, *spatial)``: one orientation,
    right after the batch axis as that of a wavelet map, and X complex like the other maps. X is
    centred first over its window, that of S1 and S2 at J, unless the plan proves its mean
    zero, ``_loop.centred_first``; a window of at most one pixel has no such mean, and no
    statistic reads X then."""
    xp = backend.xp
    lowpass = wavelets.lowpass(x, plan.wavelets.lowpass_level)
    if plan.centring.corrects and plan.J in plan.first_layer:
        weights = plan.first_layer[plan.J]
        array = filters.first_layer[plan.J]
        window, count = _window(xp, filters, ("S1", plan.J), weights, array, 2)
        axes = tuple(range(-plan.ndim, 0))
        lowpass = centred_first(backend, lowpass, window, count, axes)
    lowpass = lowpass[:, None, ...]
    return xp.astype(lowpass, xp.result_type(lowpass, xp.complex64)), modulus(lowpass)


def _lowpass_arms(
    backend: Backend,
    wavelets: WaveletOperatorSingleDomain,
    plan: STPlanSingleDomain,
    filters: STFiltersSingleDomain,
    moduli: dict[int, Any],
    windows: Any,
) -> Any:
    """The arms of the low-pass scale J, Φ U_{j2} for every j2 ≤ J (maths.md M-LOWPASS, "Maps"):
    ``(Nb, 1, P, *spatial)``, the rows of every arm one after the other, its orientations (one for
    j2 = J) and channels, complex like the other second-layer maps. Their mean is never proved
    zero, and dominates their fluctuations: each is centred first over its own window
    (``_loop.centred_first``), then set to zero outside it. ``windows`` are the distinct
    windows of the level, ``None`` when every window is the whole level."""
    xp = backend.xp
    maps = plan.second_layer[plan.J]
    axes = tuple(range(-plan.ndim, 0))
    rows = []
    for i, j2 in enumerate(maps.arms):
        arm = wavelets.lowpass(moduli[j2], plan.wavelets.lowpass_level, (j2,))
        own = None if windows is None else windows[maps.arm_windows[i]]
        weights = plan.s4[(j2, j2, plan.J)]
        window, count = _window(xp, filters, ("S4", j2, j2, plan.J), weights, own, 3)
        arm = centred_first(backend, arm, window, count, axes)
        if own is not None:
            arm = arm * (window if plan.elements else own)
        rows.append(xp.reshape(arm, (int(arm.shape[0]), 1, -1, *tuple(arm.shape[3:]))))
    v = xp.concat(rows, axis=2)
    return xp.astype(v, xp.result_type(v, xp.complex64))
