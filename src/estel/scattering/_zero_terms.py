"""The low-pass terms that are 0 whatever the data (maths.md M-LOWPASS, "Terms that are 0 whatever
the data"; decided 17 December 2026).

S3[J; J], S4[j₁, ℓ₁, J; J] and S4[J, J; J] share the arm Φ U_J. Where Φ U_J is constant over the
window of a pair whatever the data, the covariance of that pair is 0 whatever the data: the plan
leaves it out, NaN and not computed, as a window of one pixel (M-COV, "The window").

- :func:`zero_lowpass_pairs_single_domain` decides, when the operator is built, without the data:
  Φ U_J = Φ|X - ⟨X⟩| from :data:`ZERO_TERMS_MAPS` random maps of level J-1, or fields of level 0
  with missing values, drawn from a seed of the plan (:data:`ZERO_TERMS_SEED`), in NumPy
  float64; a pair is left out where Φ U_J varies over its window by less than
  :data:`ZERO_TERMS_TOLERANCE` of its largest absolute value there, for every map. On 1D, 2D and
  HEALPix data, through the hooks of their wavelet plans (``lowpass_static``,
  ``field_static``, ``lowpass_reads``, ``field_reads``).
- :func:`zero_lowpass_pairs_static_single_domain` checks it, from two patterns, measured on 1,407
  configurations of 1D and 2D data before LF52, and on 9,500 since: X - ⟨X⟩ spanning a single
  direction over the pixels that Φ reads on the window of the pair, which does not depend on the
  geometry, and a periodic 1D axis of 4 pixels at level J-1 where the reweighting after Φ is the
  same at every pixel (without missing value, or with missing pixels half a period apart), which
  HEALPix data never have. With missing values the first is met in 1D, where the mask leaves X two
  valid pixels, and on partial HEALPix skies. **Temporary**: at the release that ships the group
  LF57, LF33, LF6, LF60, it leaves the plan for the tests (the maintainer's decision of 17 December
  2026). Where the two disagree, the plan keeps the first and warns with
  :class:`InternalInconsistencyWarning`, an error in the tests.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..wavelets._operator import MeanWeights, WaveletPlanSingleDomain
from ..wavelets._operator_tensor_prod import WaveletPlanTensorProd

ZERO_TERMS_SEED = 20261217
"""The seed of the random maps of :func:`zero_lowpass_pairs_single_domain`: fixed, so that the
same data always give the same plan."""

ZERO_TERMS_MAPS = 64
"""The number of random maps of :func:`zero_lowpass_pairs_single_domain` (decided, 18 December
2026).
Φ U_J = Φ|X - ⟨X⟩| is linear piece by piece, so it could be constant for a part of the inputs
only: with a part of 3/4, 64 maps all fall in it about once in 10⁸, 2 maps 56 % of the time."""

ZERO_TERMS_TOLERANCE = 1e-6
"""Φ U_J is constant over a window when it varies there by less than this share of its largest
absolute value. Measured: 5.5e-14 where it is constant, 5e-2 at least where it is not."""

_RANK_TOLERANCE = 1e-10
"""A singular value below this share of the largest counts as 0, for the rank of
:func:`zero_lowpass_pairs_static_single_domain`."""

_COLUMNS = 3
"""The columns of the map to X computed at a time by :func:`_single_direction`: few, since it
stops at rank 2, and each costs Φ on a whole map of level J-1, and with missing values the
downsamplings of a whole field."""

_FIELDS = 9
"""The fields :func:`zero_lowpass_pairs_single_domain` brings down from level 0 at a time after
the first, on data with missing values: it bounds the memory they take."""


class InternalInconsistencyWarning(Warning):
    """Two independent computations of ESTEL disagree: a bug to report. Not a ``UserWarning``,
    so that the filters of a user on those do not hide it; the tests turn it into an error."""


Key = tuple[Any, ...]


def lowpass_pair_keys(J: int) -> tuple[Key, ...]:  # noqa: N803 (maths.md notation)
    """The keys of the means of the pairs that hold the arm Φ U_J: S3[J; J], then S4[j₁, J; J]
    for j₁ = 0 … J, as ``_label_of_mean`` names them."""
    return (("S3", J, J), *(("S4", j1, J, J) for j1 in range(J + 1)))


def _phi(
    wavelets: WaveletPlanSingleDomain, history: tuple[int, ...], tables: Any
) -> Callable[[Any], Any]:
    """Φ of the plan in NumPy float64, on maps ``(n, *level_shape)`` at the level J-1, as the
    loop applies it to a map of ``history`` (``WaveletPlanSingleDomain.lowpass_static``), with the
    ``tables`` the plan was built with."""
    return lambda maps: wavelets.lowpass_static(maps, history, tables)


def _centred(maps: NDArray[np.float64], window: NDArray[np.bool_]) -> NDArray[np.float64]:
    """``maps`` ``(n, *shape)`` less their means over ``window``."""
    mean = maps[:, window].mean(axis=1)
    return np.asarray(maps - mean.reshape(-1, *(1,) * (maps.ndim - 1)), dtype=np.float64)


def _constant(maps: NDArray[np.float64], window: NDArray[np.bool_]) -> bool:
    """Whether every map of ``maps`` ``(n, *shape)`` is constant over ``window``: it varies there
    by less than :data:`ZERO_TERMS_TOLERANCE` of its largest absolute value there, or is 0
    there."""
    inside = maps[:, window]
    spread = inside.max(axis=1) - inside.min(axis=1)
    largest = np.abs(inside).max(axis=1)
    return bool(((spread < ZERO_TERMS_TOLERANCE * largest) | (largest == 0)).all())


def _windows(
    wavelets: WaveletPlanSingleDomain, candidates: Mapping[Any, MeanWeights | None]
) -> tuple[NDArray[np.bool_] | None, dict[Key, NDArray[np.bool_]]]:
    """The window of X, that of S1[J], and those of the pairs of :func:`lowpass_pair_keys` that
    have one (``None`` for X without a window)."""
    J = wavelets.J  # noqa: N806
    x_window = candidates.get(("S1", J))
    pairs = {
        key: weights.weights != 0
        for key in lowpass_pair_keys(J)
        if (weights := candidates.get(key)) is not None
    }
    return (None if x_window is None else x_window.weights != 0), pairs


def zero_lowpass_pairs_single_domain(
    wavelets: WaveletPlanSingleDomain,
    candidates: Mapping[Any, MeanWeights | None],
    tables: Any = None,
) -> tuple[Key, ...]:
    """The pairs of :func:`lowpass_pair_keys` whose covariance is 0 whatever the data (maths.md
    M-LOWPASS, "Terms that are 0 whatever the data"): those over whose window Φ U_J is constant
    for every one of :data:`ZERO_TERMS_MAPS` random maps drawn from :data:`ZERO_TERMS_SEED`.
    Without missing values, maps of level J-1, which may take any values there. With missing
    values, what goes down to level J-1 is a numerator (M-DOWN-MASK-LINEAR), which few valid pixels
    may leave with fewer directions than it has pixels: the maps are fields, drawn at level 0
    and brought down as the loop does (``WaveletPlanSingleDomain.field_static``),
    :data:`_FIELDS` at a time. A pair left out is 0 for every input; at worst a pair kept is 0
    for every input. ``candidates`` holds the weights of every mean of the plan, keyed as
    ``_label_of_mean`` names them; ``tables`` those the plan was built with
    (``build_wavelet_plan_with_tables_single_domain``), or ``None``."""
    if not wavelets.has_lowpass:
        return ()
    x_window, pairs = _windows(wavelets, candidates)
    if x_window is None or not pairs:
        return ()
    masked = wavelets.masks is not None
    shape = wavelets.level_shapes[0 if masked else wavelets.lowpass_level]
    rng = np.random.default_rng(ZERO_TERMS_SEED)
    # The first map, then the others for the pairs it leaves: the same maps as drawn together.
    others = ZERO_TERMS_MAPS - 1
    sizes = [_FIELDS] * (others // _FIELDS) + [others % _FIELDS] if masked else [others]
    left = dict(pairs)
    for n_maps in (1, *sizes):
        drawn = rng.standard_normal((n_maps, *shape))
        before = wavelets.field_static(drawn, tables) if masked else drawn
        x = _centred(_phi(wavelets, (), tables)(before), x_window)
        arm = _phi(wavelets, (wavelets.J,), tables)(np.abs(x))
        left = {key: window for key, window in left.items() if _constant(arm, window)}
        if not left:
            break
    return tuple(left)


def zero_lowpass_pairs_static_single_domain(
    wavelets: WaveletPlanSingleDomain,
    candidates: Mapping[Any, MeanWeights | None],
    tables: Any = None,
) -> tuple[Key, ...]:
    """The pairs of :func:`zero_lowpass_pairs_single_domain` found from the two patterns where
    they occur (maths.md M-LOWPASS, "Terms that are 0 whatever the data"), without random maps:

    - X - ⟨X⟩ spans a single direction v, whatever the data, over the pixels that Φ reads on the
      window of the pair, the valid pixels of X under the taps of Φ there
      (``WaveletPlanSingleDomain.lowpass_reads``): the centred linear map to them, from the
      pixels of x⁽ᴶ⁻¹⁾ or, with missing values, from the valid pixels of the field, has rank at
      most 1. Then Φ U_J = |c| Φ|v| on that window, and the pair is left out where Φ|v| is
      constant there;
    - a periodic 1D axis of 4 pixels at level J-1 where the reweighting after Φ is the same at
      every pixel (:func:`_flat_reweighting`): Φ removes the Nyquist mode, so X is a constant
      plus a single frequency, |X - ⟨X⟩| has period 2, and Φ|X - ⟨X⟩| is constant: every pair is
      left out. HEALPix data never have it: a level of the sphere has 12 · 4^d pixels, or those
      of a partial sky, which is not periodic.

    ``tables`` as for :func:`zero_lowpass_pairs_single_domain`. Temporary: a check of
    :func:`zero_lowpass_pairs_single_domain` in the plan until the release that ships the group
    LF57, LF33, LF6, LF60, then in the tests only."""
    if not wavelets.has_lowpass:
        return ()
    x_window, pairs = _windows(wavelets, candidates)
    if x_window is None or not pairs:
        return ()
    return zero_lowpass_pairs_static_windows_single_domain(wavelets, x_window, pairs, tables)


def zero_lowpass_pairs_static_windows_single_domain(
    wavelets: WaveletPlanSingleDomain,
    x_window: NDArray[np.bool_],
    pairs: Mapping[Key, NDArray[np.bool_]],
    tables: Any = None,
) -> tuple[Key, ...]:
    """:func:`zero_lowpass_pairs_static_single_domain` from the windows themselves: that of X,
    ``x_window``, and those of the pairs, ``pairs``, by their keys. For a tensor product of one
    block, whose keys and windows its loop holds (``_plan._zero_terms_tensor_prod``)."""
    shape = wavelets.level_shapes[wavelets.lowpass_level]
    mask = wavelets.mask
    four_pixels = wavelets.ndim == 1 and wavelets.pbc and shape == (4,)
    if four_pixels and _flat_reweighting(wavelets):
        return tuple(pairs)
    rows_valid = wavelets.chain_valid().get((wavelets.J,), np.ones(shape, dtype=bool))
    # Shared by the pairs: the pixels X is a linear map of, those of them that Φ reads on the
    # window of X, and the columns already computed, by their pixels. Without a mask, the pixels
    # of x⁽ᴶ⁻¹⁾, which take any values; with one, the valid pixels of the field at level 0, since
    # the numerator at level J-1 may not (M-DOWN-MASK-LINEAR).
    inputs = np.ones(shape, dtype=bool) if mask is None else ~mask
    shared = _Shared(inputs, _reads(wavelets, x_window, tables), {}, tables)
    found = []
    for key, window in pairs.items():
        rows = wavelets.lowpass_reads(window, tables) & rows_valid
        direction = _single_direction(wavelets, x_window, shape, rows, shared)
        if direction is None:
            continue
        arm = _phi(wavelets, (wavelets.J,), tables)(np.abs(direction)[None])
        if _constant(arm, window):
            found.append(key)
    return tuple(found)


def zero_lowpass_pairs_tensor_prod(
    wavelets: WaveletPlanTensorProd,
    masks: Any,
    x_window: NDArray[np.bool_],
    pairs: Mapping[Key, NDArray[np.bool_]],
) -> tuple[Key, ...]:
    """:func:`zero_lowpass_pairs_single_domain` on a tensor product whose blocks all have their
    low-pass filter (maths.md M-LOWPASS, "Terms that are 0 whatever the data", "Tensor products"):
    the pairs of ``pairs``, keyed as the loop names them, over whose windows Φ U_J = Φ|X - ⟨X⟩| is
    constant for every one of :data:`ZERO_TERMS_MAPS` random maps, drawn from
    :data:`ZERO_TERMS_SEED`; Φ is the low-pass filter of every block, X that of the field centred
    over its window ``x_window``. The maps are drawn where the first low-pass filter acts, at the
    level J₀ - 1 of block 0 and at full resolution along the others, and the steps of the loop
    follow, with their masks (``masks``, those of ``WaveletPlanTensorProd.mask_maps``, ``None``
    without missing values): the downsamplings of each next block interleave with the filters, so
    the masks of a level J - 1 of every block would not be those of the loop. With one block and no
    missing value, these are the maps and the steps of :func:`zero_lowpass_pairs_single_domain`."""
    if not pairs:
        return ()
    n_blocks = len(wavelets.blocks)
    levels = [block.lowpass_level for block in wavelets.blocks]
    first = (("down", 0),) * levels[0]
    to_x = (
        ("phi", 0),
        *(step for b in range(1, n_blocks) for step in (*(("down", b),) * levels[b], ("phi", b))),
    )
    to_arm = tuple(("phi", b) for b in range(n_blocks))
    shape = wavelets.level_shape((levels[0], *(0,) * (n_blocks - 1)))
    rng = np.random.default_rng(ZERO_TERMS_SEED)
    # The first map, then the others for the pairs it leaves: the same maps as drawn together.
    left = dict(pairs)
    for n_maps in (1, ZERO_TERMS_MAPS - 1):
        drawn = rng.standard_normal((n_maps, *shape))
        x = _centred(wavelets.steps_static(drawn, first, to_x, masks), x_window)
        arm = wavelets.steps_static(np.abs(x), first + to_x, to_arm, masks)
        left = {key: window for key, window in left.items() if _constant(arm, window)}
        if not left:
            break
    return tuple(left)


def _flat_reweighting(wavelets: WaveletPlanSingleDomain) -> bool:
    """Whether X is Φ of its numerator up to one factor: no mask, or a reweighting after Φ that is
    the same at every pixel of the level, none invalid (M-DOWN-MASK-LINEAR)."""
    if wavelets.masks is None:
        return True
    reweight = wavelets.masks.lowpass_reweight[()]
    smallest, largest = float(np.min(reweight)), float(np.max(reweight))
    return smallest > 0 and largest - smallest <= _RANK_TOLERANCE * largest


def _reads(
    wavelets: WaveletPlanSingleDomain, window: NDArray[np.bool_], tables: Any
) -> NDArray[np.bool_]:
    """The pixels that X reads on ``window``: of x⁽ᴶ⁻¹⁾ without a mask, of the field at level 0
    with one."""
    found = wavelets.lowpass_reads(window, tables)
    return found if wavelets.mask is None else wavelets.field_reads(found, tables)


@dataclass(frozen=True)
class _Shared:
    """What the pairs of :func:`zero_lowpass_pairs_static_single_domain` share: the pixels X is a
    linear map of (those of x⁽ᴶ⁻¹⁾, or with a mask the valid pixels of the field at level 0),
    those of them that X reads on its window, the centred columns already computed,
    keyed by their pixels (a cache filled as the pairs need it), and the tables the plan was
    built with."""

    inputs: NDArray[np.bool_]
    read_by_x: NDArray[np.bool_]
    columns: dict[tuple[int, ...], NDArray[np.float64]]
    tables: Any = None


def _single_direction(
    wavelets: WaveletPlanSingleDomain,
    x_window: NDArray[np.bool_],
    shape: tuple[int, ...],
    rows: NDArray[np.bool_],
    shared: _Shared,
) -> NDArray[np.float64] | None:
    """The direction v that X - ⟨X⟩ spans on the pixels ``rows`` (0 elsewhere, and 0 when it is
    0 for every input), or ``None`` when the centred map to those pixels, from the pixels of
    ``shared.inputs``, has rank 2 or more. Its columns, one per input pixel, are computed
    :data:`_COLUMNS` at a time, and the rank of those found so far bounds that of the map from
    below: the search stops at the first chunk that reaches 2. The rank is at most the number of
    ``rows``, less one where they hold the window of X, over which every column has a zero mean:
    where that bound is 1, the first column that is not 0 gives the direction.

    Only the pixels that Φ reads on ``rows`` need their own column: on ``rows``, that of any
    other pixel k is -⟨Φ e_k⟩ over the window of X, a constant. Those far pixels add the
    constant vector, through the first whose column is not 0, or nothing. ``shared`` holds what
    the pairs share, the columns computed included."""
    if not rows.any():
        return np.zeros(shape)
    near = shared.inputs & _reads(wavelets, rows, shared.tables)
    far = shared.inputs & ~near & shared.read_by_x
    phi = _phi(wavelets, (), shared.tables)
    size = shared.inputs.size
    at_most_one = int(rows.sum()) - int(not (x_window & ~rows).any()) <= 1

    def columns(chunk: NDArray[np.int64]) -> NDArray[np.float64]:
        key = tuple(int(k) for k in chunk)
        if key not in shared.columns:
            basis = (chunk[:, None] == np.arange(size)[None, :]).astype(np.float64)
            maps = basis.reshape(chunk.size, *shared.inputs.shape)
            if wavelets.mask is not None:
                maps = wavelets.field_static(maps, shared.tables)
            centred = _centred(phi(maps), x_window)
            shared.columns.update({key: centred})
        return shared.columns[key][:, rows].T

    found = np.zeros((int(rows.sum()), 0))
    u = np.zeros((int(rows.sum()), 1))
    for pixels, far_pixels in ((np.flatnonzero(near), False), (np.flatnonzero(far), True)):
        for start in range(0, pixels.size, _COLUMNS):
            chunk = columns(pixels[start : start + _COLUMNS])
            if far_pixels and not np.abs(chunk).max() > 0:
                continue
            found = np.concatenate([found, chunk], axis=1)
            u, sigma, _ = np.linalg.svd(found, full_matrices=False)
            rank = int((sigma > _RANK_TOLERANCE * np.max(sigma)).sum()) if np.max(sigma) > 0 else 0
            if rank >= 2 and not at_most_one:
                return None
            if far_pixels or (at_most_one and np.max(sigma) > 0):
                break  # the constant vector is in; the other far pixels add nothing
        if at_most_one and found.size and np.abs(found).max() > 0:
            break
    if not found.size or np.abs(found).max() == 0:
        return np.zeros(shape)  # rank 0: X - ⟨X⟩ is 0 there for every input
    # Rank 1: the direction of every column, placed on ``rows``.
    rank_of = np.cumsum(rows.ravel()) - 1
    placed = np.where(rows.ravel(), u[np.maximum(rank_of, 0), 0], 0.0)
    return np.asarray(placed.reshape(shape), dtype=np.float64)
