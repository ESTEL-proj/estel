"""The low-pass terms that are 0 whatever the data (maths.md M-LOWPASS, "Terms that are 0 whatever
the data"; decided 17 December 2026).

S3[J; J], S4[j₁, ℓ₁, J; J] and S4[J, J; J] share the arm Φ U_J. Where Φ U_J is constant over the
window of a pair whatever the data, the covariance of that pair is 0 whatever the data: the plan
leaves it out, NaN and not computed, as a window of one pixel (M-COV, "The window").

- :func:`zero_lowpass_pairs_cartesian` decides, when the operator is built, without the data:
  Φ U_J = Φ|X - ⟨X⟩| from :data:`ZERO_TERMS_MAPS` random maps of level J-1, drawn from a seed
  of the plan (:data:`ZERO_TERMS_SEED`), in NumPy float64; a pair is left out where Φ U_J varies
  over its window by less than :data:`ZERO_TERMS_TOLERANCE` of its largest absolute value
  there, for every map.
- :func:`zero_lowpass_pairs_static_cartesian` checks it, from the two patterns measured on 1,407
  configurations: X - ⟨X⟩ spanning a single direction over the pixels that Φ reads on the window
  of the pair, and a periodic
  1D axis of 4 samples at level J-1 without invalid sample. **Temporary**: at the release that
  ships the group LF57, LF33, LF6, LF60, it leaves the plan for the tests (the maintainer's
  decision of 17 December 2026). Where the two disagree, the plan keeps the first and warns
  with :class:`InternalInconsistencyWarning`, an error in the tests.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..wavelets._operator import MeanWeights, WaveletPlanSingleDomain

ZERO_TERMS_SEED = 20261217
"""The seed of the random maps of :func:`zero_lowpass_pairs_cartesian`: fixed, so that the same
data always give the same plan."""

ZERO_TERMS_MAPS = 64
"""The number of random maps of :func:`zero_lowpass_pairs_cartesian` (decided, 18 December 2026).
Φ U_J = Φ|X - ⟨X⟩| is linear piece by piece, so it could be constant for a part of the inputs
only: with a part of 3/4, 64 maps all fall in it about once in 10⁸, 2 maps 56 % of the time."""

ZERO_TERMS_TOLERANCE = 1e-6
"""Φ U_J is constant over a window when it varies there by less than this share of its largest
absolute value. Measured: 5.5e-14 where it is constant, 5e-2 at least where it is not."""

_RANK_TOLERANCE = 1e-10
"""A singular value below this share of the largest counts as 0, for the rank of
:func:`zero_lowpass_pairs_static_cartesian`."""

_COLUMNS = 64
"""The columns of the map to X computed at a time by :func:`_single_direction`."""


class InternalInconsistencyWarning(Warning):
    """Two independent computations of ESTEL disagree: a bug to report. Not a ``UserWarning``,
    so that the filters of a user on those do not hide it; the tests turn it into an error."""


Key = tuple[Any, ...]


def lowpass_pair_keys(J: int) -> tuple[Key, ...]:  # noqa: N803 (maths.md notation)
    """The keys of the means of the pairs that hold the arm Φ U_J: S3[J; J], then S4[j₁, J; J]
    for j₁ = 0 … J, as ``_label_of_mean`` names them."""
    return (("S3", J, J), *(("S4", j1, J, J) for j1 in range(J + 1)))


def _phi(wavelets: WaveletPlanSingleDomain, history: tuple[int, ...]) -> Callable[[Any], Any]:
    """Φ of the plan in NumPy float64, on maps ``(n, *level_shape)`` at the level J-1, as the
    loop applies it to a map of ``history`` (``WaveletPlanSingleDomain.lowpass_static``)."""
    return lambda maps: wavelets.lowpass_static(maps, history)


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


def zero_lowpass_pairs_cartesian(
    wavelets: WaveletPlanSingleDomain, candidates: Mapping[Any, MeanWeights | None]
) -> tuple[Key, ...]:
    """The pairs of :func:`lowpass_pair_keys` whose covariance is 0 whatever the data (maths.md
    M-LOWPASS, "Terms that are 0 whatever the data"): those over whose window Φ U_J is constant
    for every one of :data:`ZERO_TERMS_MAPS` random maps of level J-1, drawn from
    :data:`ZERO_TERMS_SEED` on the valid samples of x⁽ᴶ⁻¹⁾. A map of that level may take any
    values there, so a pair left out is 0 for every input; at worst a pair kept is 0 for every
    input. ``candidates`` holds the weights of every
    mean of the plan, keyed as ``_label_of_mean`` names them."""
    if not wavelets.has_lowpass:
        return ()
    x_window, pairs = _windows(wavelets, candidates)
    if x_window is None or not pairs:
        return ()
    shape = wavelets.level_shapes[wavelets.lowpass_level]
    y = np.random.default_rng(ZERO_TERMS_SEED).standard_normal((ZERO_TERMS_MAPS, *shape))
    x = _centred(_phi(wavelets, ())(y), x_window)
    arm = _phi(wavelets, (wavelets.J,))(np.abs(x))
    return tuple(key for key, window in pairs.items() if _constant(arm, window))


def zero_lowpass_pairs_static_cartesian(
    wavelets: WaveletPlanSingleDomain, candidates: Mapping[Any, MeanWeights | None]
) -> tuple[Key, ...]:
    """The pairs of :func:`zero_lowpass_pairs_cartesian` found from the two patterns where they
    occur (maths.md M-LOWPASS, "Terms that are 0 whatever the data"), without random maps:

    - X - ⟨X⟩ spans a single direction v, whatever x⁽ᴶ⁻¹⁾, over the pixels that Φ reads on the
      window of the pair, the valid pixels of X under the taps of Φ there (:func:`_read_by`):
      the centred linear map from the valid pixels of x⁽ᴶ⁻¹⁾ to them has rank at most 1. Then
      Φ U_J = |c| Φ|v| on that window, and the pair is left out where Φ|v| is constant there;
    - a periodic 1D axis of 4 samples at level J-1 where x⁽ᴶ⁻¹⁾ has no invalid sample, so that
      Φ acts there without its mask: Φ removes the Nyquist mode, so X is a single frequency, |X|
      has period 2, and Φ|X| is constant: every pair is left out.

    Temporary: a check of :func:`zero_lowpass_pairs_cartesian` in the plan until the release
    that ships the group LF57, LF33, LF6, LF60, then in the tests only."""
    if not wavelets.has_lowpass:
        return ()
    x_window, pairs = _windows(wavelets, candidates)
    if x_window is None or not pairs:
        return ()
    shape = wavelets.level_shapes[wavelets.lowpass_level]
    maps = wavelets.lowpass_maps()
    unmasked = () not in maps or bool(maps[()][0].all())  # x⁽ᴶ⁻¹⁾ without invalid sample
    if wavelets.ndim == 1 and wavelets.pbc and unmasked and shape == (4,):
        return tuple(pairs)
    rows_valid = maps[(wavelets.J,)][0] if (wavelets.J,) in maps else np.ones(shape, dtype=bool)
    found = []
    for key, window in pairs.items():
        rows = _read_by(wavelets, window) & rows_valid
        direction = _single_direction(wavelets, x_window, shape, rows)
        if direction is None:
            continue
        arm = _phi(wavelets, (wavelets.J,))(np.abs(direction)[None])
        if _constant(arm, window):
            found.append(key)
    return tuple(found)


def _read_by(wavelets: WaveletPlanSingleDomain, window: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """The samples Φ reads to give its outputs on ``window``
    (``WaveletPlanSingleDomain.lowpass_reads``)."""
    return wavelets.lowpass_reads(window)


def _single_direction(
    wavelets: WaveletPlanSingleDomain,
    x_window: NDArray[np.bool_],
    shape: tuple[int, ...],
    rows: NDArray[np.bool_],
) -> NDArray[np.float64] | None:
    """The direction v that X - ⟨X⟩ spans on the samples ``rows`` (0 elsewhere, and 0 when it is
    0 for every input), or ``None`` when the centred map from the valid samples of x⁽ᴶ⁻¹⁾ to
    those samples has rank 2 or more. Its columns, one per valid sample, are computed
    :data:`_COLUMNS` at a time, and the rank of those found so far bounds that of the map from
    below: the search stops at the first chunk that reaches 2."""
    maps = wavelets.lowpass_maps()
    inputs = maps[()][0] if () in maps else np.ones(shape, dtype=bool)
    phi = _phi(wavelets, ())
    samples = np.flatnonzero(inputs)
    found = np.zeros((int(rows.sum()), 0))
    u = np.zeros((int(rows.sum()), 1))
    if not rows.any():
        return np.zeros(shape)
    for start in range(0, samples.size, _COLUMNS):
        chunk = samples[start : start + _COLUMNS]
        basis = (chunk[:, None] == np.arange(int(np.prod(shape)))[None, :]).astype(np.float64)
        columns = _centred(phi(basis.reshape(chunk.size, *shape)), x_window)[:, rows]
        found = np.concatenate([found, columns.T], axis=1)
        u, sigma, _ = np.linalg.svd(found, full_matrices=False)
        rank = int((sigma > _RANK_TOLERANCE * sigma.max()).sum()) if sigma.max() > 0 else 0
        if rank >= 2:
            return None
    if not found.size or np.abs(found).max() == 0:
        return np.zeros(shape)  # rank 0: X - ⟨X⟩ is 0 there for every input
    # Rank 1: the direction of every column, placed on ``rows``.
    rank_of = np.cumsum(rows.ravel()) - 1
    placed = np.where(rows.ravel(), u[np.maximum(rank_of, 0), 0], 0.0)
    return np.asarray(placed.reshape(shape), dtype=np.float64)
