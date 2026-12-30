# AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval.
"""The oracle of what every geometry shares: the means, the moments, the standardisation, the
channel pairs, the normalisation, the reductions and the flattening of ``docs/maths.md``.

A second implementation of the mathematics, written to be read against ``docs/maths.md`` rather
than to be fast (reference, §4.2): float64, NumPy and the standard library only, nothing from the
rest of ``estel``. The loops over scales, orientations and channels are explicit, as the
formulas are written; only the sums over pixels are NumPy operations. The oracle of each
geometry calls these functions: ``cartesian`` (1D and 2D grids), ``healpix`` and
``tensor_prod``.

**Conventions.**

- ``ndim`` is the number of spatial axes, always the last ``ndim`` axes of the array; every
  function acts on them whatever the leading axes are.
- A mask is a boolean array of the spatial shape, True where a pixel is invalid (M-NOT), or
  ``None`` when no value is missing. Invalid pixels hold NaN (STL's ``replace_nan_value``,
  M-DOWN-MASK): no mean ever reads them, so a NaN in a result is a mean with no valid pixel
  (M-MEAN) or a coefficient that is not computed (M-CHAN).
- The statistics are STL's full grids (M-CHAN, §2.4): ``mean`` and ``var`` are ``(Nb, Nc)``,
  real; S1 and S2 ``(Nb, Nc, Nc, J, L)``, S3 ``(Nb, Nc, Nc, J, J, L, L)`` indexed
  ``[c1, c2, j2, j3, l2, l3]`` and S4 ``(Nb, Nc, Nc, J, J, J, L, L, L)`` indexed
  ``[c1, c2, j1, j2, j3, l1, l2, l3]``, complex, NaN where no coefficient exists; on 1D, 2D
  and HEALPix data with J + 1 scales, the last one that of the low-pass filter (M-LOWPASS),
  and on a tensor product with J'_a = J_a + 1 scales along each block a, one scale axis per
  block in each group (M-LOWPASS, "Storage").

Every public function lists the ``M-`` IDs it implements; ``tools/check_maths_ids.py`` checks
the mapping in both directions.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]
Mask = NDArray[np.bool_] | None
Statistics = dict[str, Any]

S1_ETA = 1e-8
"""η of the relative ε of the cross-channel S1, ε_c = η ⟨|z_c|⟩ (M-S1-EPS)."""
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")
"""The families, in the order of the flattening (M-FLAT)."""
SCATTERING = ("S1", "S2", "S3", "S4")
N_ORIENTATION_AXES = {"S1": 1, "S2": 1, "S3": 2, "S4": 3}
N_SCALE_AXES = {"S1": 1, "S2": 1, "S3": 2, "S4": 3}
MASK_THRESHOLD = 0.33
"""τ of M-DOWN-MASK-LINEAR: a pixel of a downsampled level is invalid where its missing fraction is
above it, on 1D, 2D and HEALPix data."""


# ---------------------------------------------------------------------- masks and means


def _union(a: Mask, b: Mask) -> Mask:
    """The union of the masks of the two arguments of a covariance (M-MASK, OP-35)."""
    if a is None or b is None:
        return None if a is None and b is None else (a if b is None else b)
    return a | b


def spec_valid_mean(a: Array, ndim: int, invalid: Mask = None, border: int = 0) -> Array:
    """The mean of ``a`` over its valid pixels, after the border crop: ``⟨a⟩_m``, over the last
    ``ndim`` axes. Implements M-NOT (the valid-pixel mean, M1) and M-MEAN, with the crop of
    M-BORDER.

    ``border`` pixels are removed at both ends of each axis; a border too large for the array
    (2β ≥ min N) is reduced to ⌊(min N - 1)/2⌋ (OP-13). The sum over the valid pixels is
    divided by their number; with no valid pixel the result is NaN (OP-3).
    """
    spatial = a.shape[a.ndim - ndim :]
    if border and 2 * border >= min(spatial):
        border = (min(spatial) - 1) // 2
    crop: tuple[Any, ...] = (..., *(slice(border, n - border) for n in spatial))
    kept = a[crop]
    valid = np.ones(kept.shape[kept.ndim - ndim :], dtype=bool)
    if invalid is not None:
        valid = ~invalid[crop]
    count = int(valid.sum())
    if count == 0:
        return np.full(kept.shape[: kept.ndim - ndim], np.nan, dtype=kept.dtype)
    axes = tuple(range(kept.ndim - ndim, kept.ndim))
    total: Array = np.where(valid, kept, 0.0).sum(axis=axes)
    return total / count


def spec_window_mean(a: Array, window: NDArray[np.bool_]) -> Array:
    """The mean of ``a`` over a window, over the last ``window.ndim`` axes: ``⟨a⟩_w = Σ_{n ∈ w}
    a[n] / |w|``. Implements M-CROP of ``docs/maths.md`` §1.12 ("A mean"), with M-MEAN.

    ``window`` is True on the pixels the mean reads: the rectangle of the crop, without the
    invalid pixels. A window with no pixel leaves the mean empty: the result is NaN (OP-3).
    """
    ndim = window.ndim
    lead = a.shape[: a.ndim - ndim]
    count = int(window.sum())
    if count == 0:
        return np.full(lead, np.nan, dtype=np.result_type(a.dtype, np.float64))
    axes = tuple(range(a.ndim - ndim, a.ndim))
    total: Array = np.where(window, a, 0.0).sum(axis=axes)
    return total / count


def spec_covariance_window(a: Array, b: Array, window: NDArray[np.bool_], correct: bool) -> Array:
    """The covariance of ``a`` and ``b`` over a window: ``C = G - m_a conj(m_b)``, with
    ``G = ⟨a conj(b)⟩_w``, ``m_a = ⟨a⟩_w`` and ``m_b = ⟨b⟩_w``, or ``G`` alone where the plan
    proves a zero mean (``correct=False``). Implements M-COV (the formulas, "What the plan
    centres"), with M-MEAN.

    ``a`` and ``b`` broadcast against each other; the means run over the last ``window.ndim``
    axes, the second moment and both means over the same window ("The window"). An empty window
    gives NaN (OP-3), and so does a window of one pixel, whatever ``correct`` says: each mean is
    the pixel itself, so the covariance would be 0 whatever the data. Where the plan proves a zero
    mean, ``G`` alone would be 0 too, so there is no exception: one pixel is then the whole level,
    or, on a tensor product, its periodic block has one pixel while the level is larger, and the
    map holds 0 there, the sum of its wavelet along that block.
    """
    second = spec_window_mean(a * np.conj(b), window)
    if int(window.sum()) == 1:
        return np.full_like(second, np.nan)
    if not correct:
        return second
    out: Array = second - spec_window_mean(a, window) * np.conj(spec_window_mean(b, window))
    return out


def spec_first_moment_window(first: Array, window: NDArray[np.bool_]) -> Array:
    """The S1 of a map over its window: the mean of ``first``, the modulus of the map (auto) or
    its cross form (M-S1), over ``window``. Implements M-COV ("The window"), with M-MEAN.

    NaN over an empty window (OP-3) and over a window of one pixel, where S1 would be the value of
    a single pixel: S1 and S2, which share the window of their map, are left out together, whatever
    the last filter of the map.
    """
    mean = spec_window_mean(first, window)
    if int(window.sum()) == 1:
        return np.full_like(mean, np.nan)
    return mean


def spec_cross_s1_summand(
    z1: Array, z2: Array, window: NDArray[np.bool_], eta: float = S1_ETA
) -> Array:
    """The summand of the cross S1 of two maps, with an ε relative to each map:
    ``r_1 conj(r_2)``, where ``r_c = z_c / sqrt(|z_c| + ε_c)`` and ``ε_c = η ⟨|z_c|⟩_w``.
    Implements M-S1-EPS (register card LF28), with M-S1: the cross S1 of every statistics
    function of the oracle, in every geometry, is the mean of this summand, in place of the
    ε = 10⁻⁸ of 1.0.0.

    ``z1`` and ``z2`` are the maps of the two channels whose modulus the auto S1 averages at one
    scale: ``W_{j,l} x_c`` at a wavelet scale, the map as M-COV and M-LOWPASS centre it where its
    last filter is a low-pass filter. They have the same shape; ``window`` is the window of that
    S1, True on the pixels its mean reads (the crop without the invalid pixels, M-WIN), over
    their last ``window.ndim`` axes. The cross S1 is the mean of the result over that same
    window, as M-S1 takes it (``spec_first_moment_window``).

    - ``ε_c`` is η times the mean of ``|z_c|`` over the window (``spec_window_mean``), that is η
      times the auto S1 of the map before any normalisation. It is taken for each index of the
      leading axes, the maps of the batch and, where ``z`` holds them, the orientations: never
      over the batch. ``eta`` is η, 10⁻⁸ in M-S1-EPS (``S1_ETA``); another value serves the
      tests, and ``eta=0`` is the limit η → 0, the safe division alone.
    - The safe division, as M-S1-EPS writes it: with ``p = (|z_c| + ε_c > 0)``,
      ``r_c = where(p, z_c / sqrt(where(p, |z_c| + ε_c, 1)), 0 · z_c)``. For a map that is finite
      over its window and with η > 0, ``p`` fails at a pixel of the window only where the map is
      null over the whole window; there ``r_c = 0``, and the cross S1 is 0. With ``eta=0`` it
      fails at every pixel where ``z_c = 0``. ``0 · z_c`` keeps a NaN of ``z_c``.
    - A NaN of the map inside the window makes ``ε_c`` NaN: ``p`` then fails at every pixel, the
      result is 0 at the finite pixels and NaN at that one, and its mean NaN, as for the auto S1.
    - A pixel outside the window may hold NaN (an invalid pixel): it enters neither ``ε_c`` nor
      the mean, and the result is NaN there. Over an empty window ``ε_c`` is NaN, the result
      ``0 · z_1 conj(0 · z_2)``, and its mean NaN (OP-3).

    The result is complex where a map is, real for two real maps.
    """
    if z1.shape != z2.shape:
        raise ValueError(
            f"z1 and z2 must have the same shape, got {z1.shape} and {z2.shape}: they are the "
            "maps of two channels at one scale (M-S1-EPS)."
        )
    expand = (..., *(None,) * window.ndim)

    def ratio(z: Array) -> Array:
        modulus = np.abs(z)
        epsilon = eta * spec_window_mean(modulus, window)
        total = modulus + epsilon[expand]
        positive = total > 0
        with np.errstate(invalid="ignore"):  # NaN at the invalid pixels
            out: Array = np.where(positive, z / np.sqrt(np.where(positive, total, 1.0)), 0.0 * z)
        return out

    with np.errstate(invalid="ignore"):  # NaN at the invalid pixels
        summand: Array = ratio(z1) * np.conj(ratio(z2))
    return summand


def spec_centre_data(
    x: Array, ndim: int, invalid: Mask = None, standardize: bool = True
) -> tuple[Array, Statistics]:
    """The field with the mean of each map removed first, and its ``mean`` and ``var``.
    Implements M-COV ("The data mean, first"), with M-MEAN and M-STD.

    ``μ = ⟨x⟩`` over the valid pixels is removed whatever ``standardize`` says, and removed
    twice: μ is rounded at the scale of the data, so the mean of ``x - μ`` over the valid pixels,
    zero in exact arithmetic, is removed in turn, and is not counted in μ. Both removals come
    before the standardisation and before ``mean`` and ``var`` are taken. Without
    ``standardize``, μ is kept as ``mean``. With ``standardize``, the centred field x_c is also
    divided by sigma, ``sigma² = ⟨x_c²⟩``, μ and sigma are kept as ``mean_pre_std`` and
    ``std_pre_std``, and ``mean`` is that of the standardised field over its valid pixels, 0 up
    to rounding, as M-STD and M-ORDER say: ``mean`` keeps its values of 1.0.0. ``var`` is the
    variance of the field over its valid pixels, ``⟨x'²⟩`` with x' the field returned (OP-11).
    The invalid pixels of the field returned hold 0: no mean reads them.
    """
    expand = (..., *(None,) * ndim)
    mu = spec_valid_mean(x, ndim, invalid)
    field = x - mu[expand]
    field = field - spec_valid_mean(field, ndim, invalid)[expand]
    out: Statistics = {}
    if standardize:
        sigma = np.sqrt(spec_valid_mean(field * field, ndim, invalid))
        field = field / sigma[expand]
        out["mean_pre_std"], out["std_pre_std"] = mu, sigma
    if invalid is not None:
        field = np.where(invalid, 0.0, field)
    out["mean"] = spec_valid_mean(field, ndim, invalid) if standardize else mu
    out["var"] = spec_valid_mean(field * field, ndim, invalid)
    return field, out


def spec_moments(x: Array, ndim: int, invalid: Mask = None) -> tuple[Array, Array]:
    """``mean`` and ``var`` of each map, ``(Nb, Nc)`` each. Implements M-MOM.

    ``mean = ⟨x⟩`` and ``var = ⟨x²⟩``: the second moment, not centred (OP-11).
    """
    return spec_valid_mean(x, ndim, invalid), spec_valid_mean(x * x, ndim, invalid)


def spec_standardize(x: Array, ndim: int, invalid: Mask = None) -> tuple[Array, Array, Array]:
    """The standardised field, with the mean μ and the standard deviation sigma removed from each
    map, ``(Nb, Nc)`` each. Implements M-STD.

    ``μ = ⟨x⟩``, ``sigma² = ⟨(x - μ)²⟩`` over the valid pixels, divided by their number, and
    ``x' = (x - μ) / sigma``.
    """
    expand = (..., *(None,) * ndim)
    mu = spec_valid_mean(x, ndim, invalid)
    centred = x - mu[expand]
    sigma = np.sqrt(spec_valid_mean(centred * centred, ndim, invalid))
    return centred / sigma[expand], mu, sigma


# ---------------------------------------------------------------------- a mask per batch element
#
# M-MASK-BATCH (docs/maths_step2.md, §6.20; LF54), ahead of its engine: the mask of the data, the
# batch standardisation and the mean over the batch. The statistics are in ``cartesian`` and
# ``healpix`` (``spec_apply_batch_cartesian``, ``spec_apply_batch_healpix``).


def spec_mask_batch(x: Array, ndim: int, mask: Any = None) -> Mask:
    """The missing pixels of ``x``, ``(Nb, Nc, *spatial)``: ``None``, one map ``(*spatial)`` shared
    by the batch, or one map per batch element, ``(Nb, *spatial)``. Implements M-MASK-BATCH
    ("The mask").

    ``mask`` is one map of the spatial shape or one per batch element; without it, the NaN of
    ``x`` are the missing pixels, element by element. The channels of an element share its mask:
    NaN that differ between them, or a mask with a channel axis, raise an error (LF42), and so do
    NaN outside the mask given. Masks per element that are all equal are the one shared map.
    """
    spatial = x.shape[2:]
    if len(spatial) != ndim:
        raise ValueError(f"x has shape {x.shape}; pass (Nb, Nc, and {ndim} spatial axes).")
    nan = np.isnan(x)
    if mask is None:
        if not nan.any():
            return None
        found = nan[:, 0]
        differ = [e for e in range(x.shape[0]) if (nan[e] != nan[e, :1]).any()]
        if differ:
            raise ValueError(
                f"the NaN of batch element(s) {differ} differ between their channels: the "
                "channels of an element share one mask (M-MASK-BATCH); masks per channel are LF42. "
                "Pass mask=, the union of the missing pixels of the channels."
            )
    else:
        found = np.asarray(mask, dtype=bool)
        per_element = (x.shape[0], *spatial)
        if found.ndim == x.ndim or (found.shape == x.shape[1:] and found.shape != per_element):
            raise ValueError(
                f"the mask has shape {found.shape}, with a channel axis: masks per channel are "
                f"LF42 (M-MASK-BATCH). Pass one map per batch element, {per_element}, the union "
                "over its channels."
            )
        if found.shape not in (spatial, per_element):
            raise ValueError(
                f"the mask has shape {found.shape}; pass one map {spatial}, shared by the batch, "
                f"or one per batch element, {per_element} (M-MASK-BATCH)."
            )
        covered = found if found.shape == spatial else found[:, None]
        if (nan & ~covered).any():
            raise ValueError(
                "the array has NaN outside the mask given (M-MASK-BATCH): add these pixels to it."
            )
        if found.shape == spatial:
            return found
    return found[0] if (found == found[0]).all() else found


def spec_standardize_batch(x: Array, ndim: int, invalid: Mask = None) -> tuple[Array, Array, Array]:
    """The field standardised over the batch, with μ and sigma, ``(1, Nc)`` each. Implements
    M-MASK-BATCH ("Means over the batch"), with M-STD ("Over the batch").

    ``μ_c`` is the mean over the batch of the means of the maps, and ``sigma_c²`` that of
    ``⟨(x - μ_c)²⟩``, each over the valid pixels of its map: every element has the same weight,
    whatever the number of its valid pixels. ``invalid`` is a mask of ``spec_mask_batch``.
    """
    expand = (..., *(None,) * ndim)
    masks = [
        invalid if invalid is None or invalid.ndim == ndim else invalid[e]
        for e in range(x.shape[0])
    ]

    def of_batch(y: Array) -> Array:
        means = [spec_valid_mean(y[e], ndim, own) for e, own in enumerate(masks)]
        out: Array = np.mean(means, axis=0, keepdims=True)
        return out

    mu = of_batch(x)
    centred = x - mu[expand]
    sigma = np.sqrt(of_batch(centred * centred))
    return centred / sigma[expand], mu, sigma


def spec_mean_batch(values: Array, present: NDArray[np.bool_]) -> Array:
    """The mean over the batch of a family of statistics, ``(1, *grid)``, each coefficient over the
    elements that have it. Implements M-MASK-BATCH ("Means over the batch").

    ``values`` and ``present`` are ``(Nb, *grid)``; ``present`` says which elements have the
    coefficient, whatever the data (``spec_stack_batch``). The elements have the same weight. A
    coefficient that no element has is NaN; a NaN of a coefficient that is present is kept.
    """
    count = present.sum(axis=0, keepdims=True)
    total = np.where(present, values, 0.0).sum(axis=0, keepdims=True)
    out: Array = np.where(count > 0, total / np.where(count > 0, count, 1), np.nan)
    return out


PRESENT_SEED = 54
"""The seed of the random fields that say which coefficients the masks leave in each batch element
(``spec_stack_batch``)."""


def spec_stack_batch(
    x: Array,
    element: Callable[..., Statistics],
    spectrum: dict[str, Any],
    reductions: dict[str, Any],
    *,
    norm: str,
    ref: Statistics | None,
    ref_batch_mean: bool,
    standardize: bool,
) -> Statistics:
    """The statistics of the batch ``x``, ``(Nb, Nc, *spatial)``, from those of each element alone.
    Implements M-MASK-BATCH ("Statistics", "Which elements have a coefficient", "Means over the
    batch"), for every geometry.

    ``element(e, field, **options)`` gives the statistics of the element ``e`` of ``field`` under
    its own mask; ``spectrum`` and ``reductions`` are the options of its power spectrum and of its
    reductions, empty without them.

    A coefficient is ``"present"`` in an element, before the reductions, when two things hold.
    Its value without normalisation is not NaN for a random field, not standardised: the masks
    alone decide. And, once normalised, the row of the reference that divides it has the sigma it
    needs: the row of the element itself with ``norm="self"``, that of the batch with
    ``ref_batch_mean``, that of ``ref`` with ``norm="ref"``. A sigma of ``ref`` that is NaN counts
    as missing, also when the data made it NaN (a constant map, standardised): a reference of the
    oracle does not say which.
    """
    n_batch = x.shape[0]
    if norm not in ("self", "ref", "none"):
        raise ValueError(f'norm={norm!r}: pass "self", "ref" or "none" (M-NORM).')
    if norm == "self" and ref is not None:
        raise ValueError('norm="self" takes no reference (M-NORM).')
    if norm == "ref" and ref is None:
        raise ValueError('norm="ref" needs a reference (M-NORM).')
    ref = ref if norm == "ref" else None  # norm="none" reads none, as spec_apply
    if ref is not None and ref["var"].shape[0] not in (1, n_batch):
        raise ValueError(
            f"the reference has {ref['var'].shape[0]} rows for {n_batch} batch elements; pass one "
            "row, or one per element (M-NORM)."
        )
    if reductions.get("scale_cosine") and not reductions.get("iso"):
        raise ValueError("scale_cosine is defined after iso only (M-RED-SCALE).")
    noise = np.random.default_rng(PRESENT_SEED).standard_normal(x.shape)
    structure = [element(e, noise, norm="none", standardize=False) for e in range(n_batch)]
    present = {f: np.concatenate([~np.isnan(s[f]) for s in structure]) for f in FAMILIES}
    for family, found in present.items():
        without = [e for e in range(n_batch) if not found[e].any()]
        if without:
            raise ValueError(
                f"batch element(s) {without} have no coefficient of {family}: under their masks "
                "none of its means is computed (M-MASK-BATCH; M-MEAN, OP-3; M-COV, 'The window'). "
                "Leave these elements out of the batch, or use a smaller J."
            )
    reference = ref
    if norm == "self" and ref_batch_mean:
        each = [
            element(e, x, norm="none", standardize=standardize, **spectrum) for e in range(n_batch)
        ]
        means = {
            f: spec_mean_batch(np.concatenate([s[f] for s in each]), present[f])
            for f in ("var", "S2")
        }
        if "PS" in each[0]:  # every bin has an observed pixel in every element, or raised
            means["PS"] = np.concatenate([s["PS"] for s in each]).mean(axis=0, keepdims=True)
        reference = spec_reference(means)

    def of_element(e: int) -> Statistics | None:
        """The reference of the element ``e``: its own row, or the one row of all."""
        if reference is None:
            return None
        return {k: v if v.shape[0] == 1 else v[e : e + 1] for k, v in reference.items()}

    chosen = "ref" if reference is not None else norm
    found_each = [
        element(
            e, x, norm=chosen, ref=of_element(e), standardize=standardize, **spectrum, **reductions
        )
        for e in range(n_batch)
    ]
    out: Statistics = {
        k: np.concatenate([s[k] for s in found_each]) for k in found_each[0] if k != "reference"
    }
    if norm == "none":
        out["reference"] = None
    elif reference is not None:
        out["reference"] = reference
    else:
        out["reference"] = {
            k: np.concatenate([s["reference"][k] for s in found_each])
            for k in found_each[0]["reference"]
        }
    if norm != "none":
        # The sigma of each row: from the masks, or, given, those that ref holds.
        own = np.stack([present["S2"][:, c, c] for c in range(x.shape[1])], axis=1)
        if ref is not None:
            has_sigma = ~np.isnan(ref["sigma"])
        else:
            has_sigma = own.any(axis=0, keepdims=True) if ref_batch_mean else own
        # M-NORM on ones, NaN where a coefficient or a sigma does not exist.
        ones = {f: np.where(found, 1.0, np.nan) for f, found in present.items()}
        divisors = {"var": np.ones((1, x.shape[1])), "sigma": np.where(has_sigma, 1.0, np.nan)}
        divided = spec_normalize(ones, divisors)
        present = {f: ~np.isnan(divided[f]) for f in FAMILIES}
    return {**out, "present": present}


def spec_statistics_mean_batch(stats: Statistics) -> Statistics:
    """The families of ``stats`` averaged over the batch, one row each, every coefficient over the
    elements that have it. Implements M-MASK-BATCH ("Means over the batch").

    ``stats`` come from ``spec_apply_batch_cartesian`` or ``spec_apply_batch_healpix``, not
    reduced. This is the mean that a synthesis with ``mean_field`` compares, then
    flattened by ``spec_flatten_canonical`` as statistics of one element; the option
    ``mean_along_batch`` of that function is for a batch that shares its mask. Every element has
    every bin of the spectrum.
    """
    present = stats.get("present")
    out: Statistics = {}
    for family in FAMILIES + (("PS",) if "PS" in stats else ()):
        values = stats[family]
        if present is None or family == "PS":
            out[family] = values.mean(axis=0, keepdims=True)
            continue
        if present[family].shape != values.shape:
            raise ValueError(
                f"{family} has shape {values.shape} and its table of present coefficients "
                f"{present[family].shape}: average the statistics before their reductions "
                "(M-MASK-BATCH)."
            )
        out[family] = spec_mean_batch(values, present[family])
    return out


# ---------------------------------------------------------------------- channel pairs


def _channel_pairs(cross_matrix: Any, n_channels: int) -> NDArray[np.bool_]:
    """The boolean ``(Nc, Nc)`` matrix of the pairs c1 ≤ c2 to compute (M-CHAN): by default the
    upper triangle; the entries below the diagonal are ignored."""
    if cross_matrix is None:
        return np.triu(np.ones((n_channels, n_channels), dtype=bool))
    matrix = np.triu(np.asarray(cross_matrix, dtype=bool))
    if matrix.shape != (n_channels, n_channels):
        raise ValueError(f"cross_matrix must have shape ({n_channels}, {n_channels}) (M-CHAN).")
    in_no_pair = [c for c in range(n_channels) if not (matrix[c].any() or matrix[:, c].any())]
    if in_no_pair:
        raise ValueError(f"channel(s) {in_no_pair} are in no pair of cross_matrix (M-CHAN).")
    return matrix


def _check_normalization(cross_matrix: Any, norm: str, spectrum: bool = False) -> None:
    """Raise unless ``norm`` can normalise the statistics of ``cross_matrix`` (M-NORM, M-CHAN):
    ``"self"`` and ``"ref"`` divide by the auto S2 (and, with the ``spectrum``, the auto
    spectrum) of each channel alone, so every channel needs its diagonal entry; ``"none"``
    needs none. The error of the library, word for word (OP-30)."""
    if norm == "none" or cross_matrix is None:
        return
    missing = [int(c) for c in np.flatnonzero(~np.diag(np.asarray(cross_matrix, dtype=bool)))]
    if missing:
        alone = " and the power spectrum" if spectrum else ""
        raise ValueError(
            f'norm="{norm}" needs the S2{alone} of each channel alone; channel(s) {missing} '
            "have no diagonal entry in cross_matrix (maths.md M-NORM, M-CHAN, OP-30). Set their "
            'diagonal entries, cross_matrix[c, c] = True, or pass norm="none".'
        )


# ---------------------------------------------------------------------- normalisation


def spec_reference(stats: Statistics, ref_batch_mean: bool = False) -> Statistics:
    """The normalisation reference of statistics computed without normalisation: ``var``,
    ``(Nr, Nc)``, and ``sigma``, ``(Nr, Nc, J, L)``, with ``sigma_c(j, l) = √S2[c, c, j, l]``.
    Implements M-NORM (the reference of ``norm="self"``).

    With ``ref_batch_mean`` the variance and the auto S2 are first averaged over the batch, and
    Nr = 1; otherwise Nr = Nb. A channel without auto statistics has sigma = NaN (OP-30).

    With the spectrum (a family ``PS`` in ``stats``), the reference also holds ``sigma_PS``,
    ``(Nr, Nc, n_b)``, one bin axis per block in a tensor product (M-PS-TENSORPROD), with
    ``sigma_PS_c(b) = √PS[c, c, b]``, of the batch mean of the auto
    spectra with ``ref_batch_mean`` (M-PS-2D, "In the scattering operator"); a channel without
    auto spectrum has sigma_PS = NaN (OP-30).
    """
    var, s2 = stats["var"], stats["S2"]
    nc = s2.shape[1]
    diagonal = np.stack([s2[:, c, c] for c in range(nc)], axis=1)
    if ref_batch_mean:
        var = var.mean(axis=0, keepdims=True)
        diagonal = diagonal.mean(axis=0, keepdims=True)
    reference = {"var": var, "sigma": np.sqrt(diagonal)}
    if "PS" in stats:
        ps = stats["PS"]
        auto = np.stack([ps[:, c, c] for c in range(nc)], axis=1)
        if ref_batch_mean:
            auto = auto.mean(axis=0, keepdims=True)
        reference["sigma_PS"] = np.sqrt(auto)
    return reference


def spec_normalize(stats: Statistics, reference: Statistics) -> Statistics:
    """The statistics divided by the reference, as in the table of M-NORM. Implements M-NORM.

    ``mean`` is not normalised; ``var`` is divided by ``var_ref``; S1 by
    √(sigma_{c1}(j, l) sigma_{c2}(j, l)); S2 by sigma_{c1}(j, l) sigma_{c2}(j, l); S3 by
    sigma_{c1}(j2, l2) sigma_{c2}(j3, l3); S4 by sigma_{c1}(j1, l1) sigma_{c2}(j2, l2); PS, when
    the statistics hold it, by sigma_PS_{c1}(b) sigma_PS_{c2}(b) (M-PS-2D). A reference of one
    batch element applies to every batch element.
    """
    normalized: Statistics = {}
    if "PS" in stats:
        if "sigma_PS" not in reference:
            raise ValueError(
                "the statistics hold the spectrum but the reference has no sigma_PS (M-NORM, "
                "M-PS-2D); pass the reference of statistics computed with compute_PS=True."
            )
        sigma_ps = reference["sigma_PS"]
        ps = np.array(stats["PS"])
        if sigma_ps.shape[1:] != (ps.shape[1], ps.shape[3]):
            raise ValueError(
                f"the reference's sigma_PS has shape {sigma_ps.shape}, but the statistics have "
                f"{ps.shape[1]} channel(s) and {ps.shape[3]} bins (M-NORM, M-PS-2D); pass the "
                "reference of statistics with the same channels and the same bins (J, Jmin, "
                "n_bins)."
            )
        with np.errstate(invalid="ignore"):  # NaN where no pair or no sigma_PS exists
            for c1 in range(ps.shape[1]):
                for c2 in range(ps.shape[2]):
                    for b in range(ps.shape[3]):
                        divisor = sigma_ps[:, c1, b] * sigma_ps[:, c2, b]
                        ps[:, c1, c2, b] = ps[:, c1, c2, b] / divisor
        normalized["PS"] = ps
    sigma = reference["sigma"]
    nc, n_scales, n_orient = sigma.shape[1:]
    s1, s2, s3, s4 = (np.array(stats[k]) for k in SCATTERING)
    with np.errstate(invalid="ignore"):  # NaN where no coefficient or no sigma exists
        for c1 in range(nc):
            for c2 in range(nc):
                for j in range(n_scales):
                    for ell in range(n_orient):
                        divisor = sigma[:, c1, j, ell] * sigma[:, c2, j, ell]
                        s1[:, c1, c2, j, ell] = s1[:, c1, c2, j, ell] / np.sqrt(divisor)
                        s2[:, c1, c2, j, ell] = s2[:, c1, c2, j, ell] / divisor
                for j2, j3, l2, l3 in np.ndindex(n_scales, n_scales, n_orient, n_orient):
                    divisor = sigma[:, c1, j2, l2] * sigma[:, c2, j3, l3]
                    s3[:, c1, c2, j2, j3, l2, l3] = s3[:, c1, c2, j2, j3, l2, l3] / divisor
                for j1, j2, l1, l2 in np.ndindex(n_scales, n_scales, n_orient, n_orient):
                    divisor = sigma[:, c1, j1, l1] * sigma[:, c2, j2, l2]
                    # Every j3 and l3 at once: [b, j3, l3].
                    s4[:, c1, c2, j1, j2, :, l1, l2, :] = (
                        s4[:, c1, c2, j1, j2, :, l1, l2, :] / divisor[:, None, None]
                    )
    return {
        **stats,
        "var": stats["var"] / reference["var"],
        "S1": s1,
        "S2": s2,
        "S3": s3,
        "S4": s4,
        **normalized,
    }


# ---------------------------------------------------------------------- reductions


def spec_iso(stats: Statistics) -> Statistics:
    """The isotropic statistics. Implements M-RED-ISO.

    S1 and S2 are averaged over l. S3 becomes ``[.., δ]`` with
    ``(1/L) Σ_{l2} S3[.., l2, l2 + δ]``, and S4 ``[.., δ2, δ3]`` with
    ``(1/L) Σ_{l1} S4[.., l1, l1 + δ2, l1 + δ3]``, the orientations taken modulo L (OP-5).
    """
    s1, s2, s3, s4 = (stats[k] for k in SCATTERING)
    n_orient = s1.shape[-1]
    iso3 = np.zeros(s3.shape[:-1], dtype=s3.dtype)
    iso4 = np.zeros(s4.shape[:-1], dtype=s4.dtype)
    for delta in range(n_orient):
        for l2 in range(n_orient):
            iso3[..., delta] += s3[..., l2, (l2 + delta) % n_orient] / n_orient
    for d2 in range(n_orient):
        for d3 in range(n_orient):
            for l1 in range(n_orient):
                iso4[..., d2, d3] += (
                    s4[..., l1, (l1 + d2) % n_orient, (l1 + d3) % n_orient] / n_orient
                )
    return {**stats, "S1": s1.mean(axis=-1), "S2": s2.mean(axis=-1), "S3": iso3, "S4": iso4}


def spec_angular_fourier(
    stats: Statistics, harmonics: int | None = None, after_iso: bool = False
) -> Statistics:
    """The angular Fourier transform of S3 and S4. Implements M-RED-ANG.

    An orthonormal discrete Fourier transform, ``L^(-1/2) Σ_l x[l] exp(-2πi h l / L)``, along
    each orientation axis of S3 and S4 (their last 2 and 3 axes; 1 and 2 after ``iso``), keeping
    the harmonics h < ``harmonics``: all L by default (OP-17).
    """
    out = dict(stats)
    for family in ("S3", "S4"):
        x = stats[family]
        n_orient = x.shape[-1]
        kept = n_orient if harmonics is None else harmonics
        h, ell = np.arange(kept), np.arange(n_orient)
        basis = np.exp(-2j * np.pi * np.outer(h, ell) / n_orient) / math.sqrt(n_orient)  # [h, l]
        n_axes = N_ORIENTATION_AXES[family] - (1 if after_iso else 0)
        for axis in range(-n_axes, 0):
            # The sum over l along this axis; tensordot puts the new axis h last: move it back.
            x = np.moveaxis(np.tensordot(x, basis, axes=([axis], [1])), -1, axis)
        out[family] = x
    return out


def spec_scale_cosine(
    stats: Statistics, harmonics: int | None = None, dj: int | None = None
) -> Statistics:
    """The scale cosine transform of S3 and S4, after ``iso``. Implements M-RED-SCALE.

    The scales are reparametrised: S3 as ``(j1, a)`` reading the scales ``(j1, j1 + a)``, S4 as
    ``(j1, a, b)`` reading ``(j1, j1 + a, j1 + b)``, with 0 ≤ a ≤ b < ``dj`` (J by default). The
    missing entries are set to 0, the orthonormal DCT-II
    ``F[k, j] = alpha_k cos(kπ (j + 1/2) / J)`` is applied along j1, the missing entries are set
    back to NaN at their positions, and the harmonics k < ``harmonics`` (J by default) are kept.
    """
    out = dict(stats)
    for family in ("S3", "S4"):
        x = stats[family]  # (Nb, Nc, Nc, J, .., J, *orientations)
        n_scales = x.shape[3]
        width = n_scales if dj is None else dj
        kept = n_scales if harmonics is None else harmonics
        n_axes = N_SCALE_AXES[family]
        rest = x.shape[3 + n_axes :]
        reparam = np.full(
            (*x.shape[:3], n_scales, *(width,) * (n_axes - 1), *rest), np.nan, x.dtype
        )
        for j1 in range(n_scales):
            for b in range(min(width, n_scales - j1)):
                if family == "S3":
                    reparam[:, :, :, j1, b] = x[:, :, :, j1, j1 + b]
                else:
                    for a in range(b + 1):
                        reparam[:, :, :, j1, a, b] = x[:, :, :, j1, j1 + a, j1 + b]
        missing = np.isnan(reparam)
        filled = np.where(missing, 0.0, reparam)
        transformed = np.zeros_like(filled)
        for k in range(n_scales):
            alpha = math.sqrt((1.0 if k == 0 else 2.0) / n_scales)
            for j in range(n_scales):
                weight = alpha * math.cos(k * math.pi * (j + 0.5) / n_scales)
                transformed[:, :, :, k] += weight * filled[:, :, :, j]
        out[family] = np.where(missing, np.nan, transformed)[:, :, :, :kept]
    return out


# ---------------------------------------------------------------------- reductions with J (LF6)


def spec_iso_lowpass(stats: Statistics) -> Statistics:
    """The isotropic statistics of full grids with the low-pass filter as their last scale J.
    Implements M-LOWPASS ("Reductions": ``iso``), with M-RED-ISO.

    The wavelet terms as ``spec_iso``. A filter at J has no orientation to reduce: a term is
    averaged over the orientations of its wavelets only, at fixed differences between them, the
    reduced value stored at the difference 0 along every axis of a filter at J:

    - S1[J] and S2[J]: their value at orientation 0, unchanged;
    - S3[j₂; J], j₂ < J: (1/L) Σ_{l2} S3[j₂, J, l2, 0] at δ = 0; S3[J; J] unchanged at δ = 0;
    - S4[j₁, j₂; J], j₂ < J: (1/L) Σ_{l1} S4[j₁, j₂, J, l1, l1 + δ₂, 0] at (δ₂, 0);
      S4[j₁, J; J], j₁ < J: (1/L) Σ_{l1} S4[j₁, J, J, l1, 0, 0] at (0, 0); S4[J, J; J] unchanged
      at (0, 0).

    The orientations are taken modulo L (OP-5); the other entries are NaN.
    """
    s1, s2, s3, s4 = (stats[k] for k in SCATTERING)
    n_scales, n_orient = s1.shape[3], s1.shape[-1]
    top = n_scales - 1  # J
    iso1 = np.concatenate([s1[..., :top, :].mean(axis=-1), s1[..., top:, 0]], axis=-1)
    iso2 = np.concatenate([s2[..., :top, :].mean(axis=-1), s2[..., top:, 0]], axis=-1)
    iso3 = np.full(s3.shape[:-1], np.nan, dtype=s3.dtype)
    iso4 = np.full(s4.shape[:-1], np.nan, dtype=s4.dtype)
    for j2, j3 in np.ndindex(n_scales, n_scales):
        term = s3[:, :, :, j2, j3]  # (Nb, Nc, Nc, l2, l3)
        if j3 < top:
            for delta in range(n_orient):
                total = sum(term[..., l2, (l2 + delta) % n_orient] for l2 in range(n_orient))
                iso3[:, :, :, j2, j3, delta] = total / n_orient
        elif j2 < top:
            iso3[:, :, :, j2, j3, 0] = term[..., :, 0].mean(axis=-1)
        else:
            iso3[:, :, :, j2, j3, 0] = term[..., 0, 0]
    for j1, j2, j3 in np.ndindex(n_scales, n_scales, n_scales):
        term = s4[:, :, :, j1, j2, j3]  # (Nb, Nc, Nc, l1, l2, l3)
        if j3 < top:
            for d2, d3 in np.ndindex(n_orient, n_orient):
                total = sum(
                    term[..., l1, (l1 + d2) % n_orient, (l1 + d3) % n_orient]
                    for l1 in range(n_orient)
                )
                iso4[:, :, :, j1, j2, j3, d2, d3] = total / n_orient
        elif j2 < top:
            for d2 in range(n_orient):
                total = sum(term[..., l1, (l1 + d2) % n_orient, 0] for l1 in range(n_orient))
                iso4[:, :, :, j1, j2, j3, d2, 0] = total / n_orient
        elif j1 < top:
            iso4[:, :, :, j1, j2, j3, 0, 0] = term[..., :, 0, 0].mean(axis=-1)
        else:
            iso4[:, :, :, j1, j2, j3, 0, 0] = term[..., 0, 0, 0]
    return {**stats, "S1": iso1, "S2": iso2, "S3": iso3, "S4": iso4}


def spec_angular_fourier_lowpass(
    stats: Statistics, harmonics: int | None = None, after_iso: bool = False
) -> Statistics:
    """The angular Fourier transform of S3 and S4 of full grids with the low-pass filter as their
    last scale J. Implements M-LOWPASS ("Reductions":
    ``angular_fourier``), with M-RED-ANG.

    Along each orientation axis of a wavelet, the transform of ``spec_angular_fourier``: an
    orthonormal DFT, ``L^(-1/2) Σ_l x[l] exp(-2πi h l / L)``, the harmonics h < ``harmonics`` kept
    (all L by default, OP-17). Along the orientation axis of a filter at J, its harmonic 0, which
    equals the term at orientation 0 (or at the difference 0 after ``iso``), the other harmonics
    NaN. The axes are l₂, l₃ for S3 and l₁, l₂, l₃ for S4, their filters at the scales j₂, j₃ and
    j₁, j₂, j₃; after ``iso``, δ for S3 and δ₂, δ₃ for S4, at the scales j₃ and j₂, j₃.
    """
    out = dict(stats)
    for family in ("S3", "S4"):
        x = stats[family]
        n_orient = x.shape[-1]
        kept = n_orient if harmonics is None else harmonics
        h, ell = np.arange(kept), np.arange(n_orient)
        basis = np.exp(-2j * np.pi * np.outer(h, ell) / n_orient) / math.sqrt(n_orient)  # [h, l]
        n_scale_axes = N_SCALE_AXES[family]
        n_axes = N_ORIENTATION_AXES[family] - (1 if after_iso else 0)
        scale_shape = x.shape[3 : 3 + n_scale_axes]
        top = scale_shape[0] - 1  # J
        transformed = np.full((*x.shape[:3], *scale_shape, *(kept,) * n_axes), np.nan, complex)
        for scales in np.ndindex(*scale_shape):
            term = x[(slice(None),) * 3 + scales]  # (Nb, Nc, Nc, *orientations)
            # The scale of the filter of each orientation axis: the last n_axes of the scales.
            for axis, scale in zip(range(-n_axes, 0), scales[-n_axes:], strict=True):
                if scale == top:
                    harmonic0 = np.take(term, [0], axis=axis)
                    rest = np.full_like(np.take(term, [0] * (kept - 1), axis=axis), np.nan)
                    term = np.concatenate([harmonic0, rest], axis=axis)
                else:
                    term = np.moveaxis(np.tensordot(term, basis, axes=([axis], [1])), -1, axis)
            transformed[(slice(None),) * 3 + scales] = term
        out[family] = transformed
    return out


def spec_scale_cosine_lowpass(
    stats: Statistics, harmonics: int | None = None, dj: int | None = None
) -> Statistics:
    """The scale cosine transform of S3 and S4 of full grids with the low-pass filter as their
    last scale J, after ``iso`` (``spec_iso_lowpass``). Implements M-LOWPASS
    ("Reductions": ``scale_cosine``), with M-RED-SCALE; the layout is the
    maintainer's decision of 15 December 2026 (option (i)).

    - The wavelet terms, j₃ < J: the transform of ``spec_scale_cosine`` over the wavelet scales,
      computed without the terms at J, its harmonics k < ``harmonics`` (J by default) at the
      indices 0 … harmonics - 1 of the harmonic axis, and its reparametrisation a, b < ``dj`` (J
      by default).
    - The terms whose last filter is at J, untransformed, at one more entry of the harmonic axis,
      the index ``harmonics``, in the same reparametrisation: S3[…, harmonics, a] = S3[J - a, J]
      and S4[…, harmonics, a, b] = S4[J - b, J - b + a, J], for 0 ≤ a ≤ b ≤ dj.

    The reparametrisation axes run to dj (dj + 1 entries), the last of which no wavelet term
    reaches; every other entry is NaN. NaN in no harmonic: the terms at J do not enter the
    transform.
    """
    out = dict(stats)
    top = stats["S3"].shape[3] - 1  # J
    width = top if dj is None else dj
    kept = top if harmonics is None else harmonics
    wavelet = {
        family: stats[family][(slice(None),) * 3 + (slice(top),) * N_SCALE_AXES[family]]
        for family in ("S3", "S4")
    }
    transformed = spec_scale_cosine(wavelet, harmonics, dj)
    for family in ("S3", "S4"):
        x = stats[family]
        n_axes = N_SCALE_AXES[family]
        rest = x.shape[3 + n_axes :]
        result = np.full(
            (*x.shape[:3], kept + 1, *(width + 1,) * (n_axes - 1), *rest), np.nan, x.dtype
        )
        wavelet_entries = (slice(None),) * 3 + (slice(kept),) + (slice(width),) * (n_axes - 1)
        result[wavelet_entries] = transformed[family]
        for b in range(min(width, top) + 1):
            if family == "S3":
                result[:, :, :, kept, b] = x[:, :, :, top - b, top]
            else:
                for a in range(b + 1):
                    result[:, :, :, kept, a, b] = x[:, :, :, top - b, top - b + a, top]
        out[family] = result
    return out


# ---------------------------------------------------------------------- flattening


def spec_flatten(
    stats: Statistics,
    flatten_complex: bool = False,
    keep_batch_dim: bool = False,
    mean_along_batch: bool = False,
    mask_st: Any = None,
) -> Array:
    """The statistics as one vector. Implements M-FLAT.

    The families in the order ``mean``, ``var``, S1, S2, S3, S4, then PS when the statistics hold
    it (M-PS-2D), each in the row-major order of its array, without its NaN entries. With
    ``flatten_complex=False`` the vector is complex; with ``flatten_complex=True`` it is real:
    each complex coefficient gives its real and imaginary parts, except those of S1, S2 and PS,
    which give their real part only (OP-37), and
    ``mean`` and ``var`` give one value each. The batch axis is flattened with the rest, unless
    ``keep_batch_dim``, which gives ``(Nb, n)``; ``mean_along_batch`` first averages every
    family over the batch. ``mask_st`` is a boolean array over the vector: True keeps a
    coefficient.
    """
    rows = []
    for family in FAMILIES + (("PS",) if "PS" in stats else ()):
        x = np.asarray(stats[family])
        if mean_along_batch:
            x = x.mean(axis=0, keepdims=True)
        x = x.reshape(x.shape[0], -1)
        present = ~np.isnan(x)
        if keep_batch_dim:
            if not (present == present[0]).all():
                raise ValueError("keep_batch_dim: the NaN differ between batch elements (M-FLAT).")
            kept = x[:, present[0]]
        else:
            kept = x[present][None, :]
        if not flatten_complex:
            rows.append(kept.astype(np.complex128))
        elif family in ("mean", "var", "S1", "S2", "PS"):
            rows.append(kept.real.astype(np.float64))
        else:
            parts = np.stack([kept.real, kept.imag], axis=-1)
            rows.append(parts.reshape(kept.shape[0], -1))
    vector = np.concatenate(rows, axis=1)
    if mask_st is not None:
        keep = np.asarray(mask_st, dtype=bool)
        if keep.shape != (vector.shape[1],):
            raise ValueError(
                f"mask_st has shape {keep.shape}; its length must be the vector's, "
                f"{vector.shape[1]} (M-FLAT)."
            )
        vector = vector[:, keep]
    out: Array = vector if keep_batch_dim else vector.reshape(-1)
    return out


# ---------------------------------------------------------------------- canonical set
#
# M-CANON (docs/maths.md, §1.16; LF20).
# The engine holds the canonical set: the three ``spec_apply`` flatten it, and the vectors of the
# references come from these functions. A geometry is described here by its
# blocks, as a tensor product is: 1D, 2D and HEALPix data are one block, whose full grids have the
# same axes (M-IDX-TENSORPROD, "One block").


def _wavelet_blocks(j: Any, J: Any) -> list[int]:  # noqa: N803
    """The blocks that the scale j takes at a wavelet scale, j_a < J_a; the others are at their
    low-pass scale j_a = J_a, whose filter is real and has one orientation (M-LOWPASS)."""
    return [a for a, (j_a, n_a) in enumerate(zip(j, J, strict=True)) if j_a < n_a]


def _canonical_blocks(
    J: Any,  # noqa: N803
    L: Any,  # noqa: N803
    conjugate: Any,
    full_turn: Any = None,
) -> tuple[list[int], list[int], list[bool]]:
    """J, the number of orientations and whether the orientations hold each filter and its
    conjugate, as lists with one entry per block, checked. A block marked ``conjugate`` holds a
    filter and its conjugate, so it has L_a = 2 (M-WAV-1D, M-CANON); a block marked ``full_turn``
    has 2 L_a orientations over [0, 2π), each with its conjugate (M-ORIENT-TENSORPROD)."""
    n_scales = [int(n) for n in J]
    n_orient = [int(n) for n in L]
    flags = [bool(c) for c in conjugate]
    n_blocks = len(n_scales)
    turns = [False] * n_blocks if full_turn is None else [bool(t) for t in full_turn]
    if len(turns) != n_blocks:
        raise ValueError(
            f"full_turn must have one entry per block; got {len(turns)} entries for {n_blocks} "
            "blocks (M-ORIENT-TENSORPROD). Pass one entry per block."
        )
    if len(n_orient) != n_blocks or len(flags) != n_blocks:
        raise ValueError(
            f"J, L and conjugate must have one entry per block; got {len(n_scales)}, "
            f"{len(n_orient)} and {len(flags)} entries (M-CANON). Pass one entry per block in "
            "each."
        )
    wrong = [a for a in range(n_blocks) if flags[a] and n_orient[a] != 2]
    if wrong:
        raise ValueError(
            f"block(s) {wrong} are marked conjugate with L_a != 2; only a 1D block with L_a = 2 "
            "holds a filter and its conjugate (M-WAV-1D, M-CANON). Pass conjugate False for them."
        )
    n_orient = [2 * n if turn else n for n, turn in zip(n_orient, turns, strict=True)]
    flags = [flag or turn for flag, turn in zip(flags, turns, strict=True)]
    return n_scales, n_orient, flags


def spec_canonical_orientation(
    j: Any,
    ell: Any,
    J: Any,  # noqa: N803
    conjugate: Any,
    n_orient: Any = None,
) -> tuple[tuple[int, ...], bool]:
    """The orientation kept for the filter of scale ``j`` and orientation ``ell``, and whether
    ``ell`` is the other orientation of its pair. Implements M-CANON ("Conjugate orientations").

    ``j`` and ``ell`` have one entry per block, ``J`` the number of wavelet scales of each block,
    and ``conjugate`` says, block by block, whether its orientations hold each filter and its
    conjugate: a 1D block with L_a = 2 (M-WAV-1D), a 2D block with its orientations over [0, 2π)
    (M-ORIENT-TENSORPROD), and no other. ``n_orient`` is the number n_a of orientations of each
    block, the length of its axis, 2 in every block by default. When every block that ``j`` takes
    at a wavelet scale is such a block, and there is at least one, turning the orientation of
    each of them, l_a to l_a + n_a / 2 modulo n_a, gives the conjugate filter, on real data the
    conjugate map and the same modulus: the pair keeps the orientation whose first such block has
    l_a < n_a / 2, l_a = 0 in a 1D block. Any other filter keeps its orientation: a wavelet of a
    2D block over [0, π), of a HEALPix block or of a 1D block with L_a = 1 has no conjugate among
    the filters, and a filter with no wavelet is real.
    """
    if not len(j) == len(ell) == len(J) == len(conjugate):
        raise ValueError(
            f"j, ell, J and conjugate must have one entry per block; got {len(j)}, {len(ell)}, "
            f"{len(J)} and {len(conjugate)} entries (M-CANON). Pass one entry per block in each."
        )
    wavelet = _wavelet_blocks(j, J)
    kept = tuple(int(i) for i in ell)
    sizes = [2] * len(kept) if n_orient is None else [int(n) for n in n_orient]
    if len(sizes) != len(kept):
        raise ValueError(
            f"n_orient must have one entry per block; got {len(sizes)} entries for {len(kept)} "
            "blocks (M-CANON). Pass one entry per block."
        )
    if not wavelet or not all(conjugate[a] for a in wavelet):
        return kept, False
    if kept[wavelet[0]] < sizes[wavelet[0]] // 2:
        return kept, False
    turned = list(kept)
    for a in wavelet:
        turned[a] = (kept[a] + sizes[a] // 2) % sizes[a]
    return tuple(turned), True


def spec_canonical_sets(
    J: Any,  # noqa: N803
    L: Any,  # noqa: N803
    conjugate: Any,
    n_channels: int = 1,
    cross_matrix: Any = None,
    full_turn: Any = None,
) -> dict[str, dict[str, Array]]:
    """The canonical set of S1 to S4, entry by entry, on their full grids without the batch
    axis. Implements M-CANON ("The set", "Conjugate orientations", "Real entries").

    ``J``, ``L`` and ``conjugate`` have one entry per block (``spec_canonical_orientation``); the
    grids are those of M-LOWPASS, "Storage": S1 and S2 ``(Nc, Nc, *J', *L)``, S3
    ``(Nc, Nc, *J', *J', *L, *L)`` and S4 ``(Nc, Nc, *J', *J', *J', *L, *L, *L)``, with
    J'_a = J_a + 1. For each family, five arrays of the shape of its grid:

    - ``"exists"``: the entries that ESTEL computes since LF6 (M-CHAN, M-LOWPASS, "Which
      combinations", M-IDX-TENSORPROD), for the pairs of ``cross_matrix``;
    - ``"kept"``: those of the canonical set;
    - ``"source"``: for an entry that exists, the position in the flattened grid (row-major) of
      the kept entry it equals, its own if it is kept; -1 elsewhere;
    - ``"conjugated"``: whether it is the conjugate of its source, and not its copy;
    - ``"real"``: whether it is real by construction.

    The rules, each applied to an entry in this order:

    1. an orientation of a pair of conjugate filters is replaced by the kept one
       (``spec_canonical_orientation``): for a first filter (l₁, l₂ of S4, l₂ of S3) the entry is
       a copy, the modulus being the same; for the last filter (l of S1 and S2, l₃ of S3 and S4)
       it is the conjugate;
    2. S4 at j₁ = j₂ is Hermitian in (c₁, l₁) and (c₂, l₂): the entry with c₁ > c₂, or with
       c₁ = c₂ and l₁ after l₂ in the order of the grid, is the conjugate of the one with the two
       exchanged.

    Real by construction: the auto S1 and S2; the diagonal of S4 (c₁ = c₂, j₁ = j₂, l₁ = l₂);
    every entry whose last filter is the low-pass filter in every block. For a real entry
    ``"conjugated"`` is False: a conjugate of a real number is a copy. ``mean``, ``var`` and PS
    are not listed: each of their entries is kept and real.

    ``full_turn``, one entry per block, none by default, marks the 2D blocks with their
    orientations over [0, 2π) (M-ORIENT-TENSORPROD): their orientation axes have 2 L_a entries,
    each filter with its conjugate.
    """
    n_scales, n_orient, flags = _canonical_blocks(J, L, conjugate, full_turn)
    n_blocks = len(n_scales)
    pairs = _channel_pairs(cross_matrix, n_channels)
    extended = tuple(n + 1 for n in n_scales)
    scales = list(np.ndindex(*extended))

    def orientations(j: tuple[int, ...]) -> list[tuple[int, ...]]:
        # Every orientation of a block at a wavelet scale, orientation 0 alone at its low-pass
        # scale (M-LOWPASS, "Index").
        sizes = [n_orient[a] if j[a] < n_scales[a] else 1 for a in range(n_blocks)]
        return list(np.ndindex(*sizes))

    def below(j: tuple[int, ...], k: tuple[int, ...]) -> bool:
        return all(j_a <= k_a for j_a, k_a in zip(j, k, strict=True))  # M-IDX-TENSORPROD

    def kept(j: tuple[int, ...], ell: tuple[int, ...]) -> tuple[tuple[int, ...], bool]:
        return spec_canonical_orientation(j, ell, n_scales, flags, n_orient)

    def real_filter(j: tuple[int, ...]) -> bool:
        return not _wavelet_blocks(j, n_scales)

    first_layer = (n_channels, n_channels, *extended, *n_orient)
    shapes = {
        "S1": first_layer,
        "S2": first_layer,
        "S3": (n_channels, n_channels, *extended, *extended, *n_orient, *n_orient),
        "S4": (n_channels, n_channels, *extended, *extended, *extended, *n_orient * 3),
    }
    sets: dict[str, dict[str, Array]] = {
        family: {
            "exists": np.zeros(shape, dtype=bool),
            "kept": np.zeros(shape, dtype=bool),
            "source": np.full(shape, -1, dtype=np.int64),
            "conjugated": np.zeros(shape, dtype=bool),
            "real": np.zeros(shape, dtype=bool),
        }
        for family, shape in shapes.items()
    }

    def record(
        family: str, index: tuple[int, ...], source: tuple[int, ...], conjugated: bool, real: bool
    ) -> None:
        entry = sets[family]
        entry["exists"][index] = True
        entry["kept"][index] = index == source
        entry["source"][index] = np.ravel_multi_index(source, shapes[family])
        entry["conjugated"][index] = conjugated and not real
        entry["real"][index] = real

    for c1 in range(n_channels):
        for c2 in range(c1, n_channels):
            if not pairs[c1, c2]:
                continue
            for j in scales:
                for ell in orientations(j):
                    ell_kept, other = kept(j, ell)
                    real = c1 == c2 or real_filter(j)
                    for family in ("S1", "S2"):
                        record(family, (c1, c2, *j, *ell), (c1, c2, *j, *ell_kept), other, real)
            # Both channel orders of S3 and S4 exist (M-CHAN).
            for a, b in [(c1, c2)] if c1 == c2 else [(c1, c2), (c2, c1)]:
                for j3 in scales:
                    for j2 in (j for j in scales if below(j, j3)):
                        for l2 in orientations(j2):
                            l2_kept, _ = kept(j2, l2)
                            for l3 in orientations(j3):
                                l3_kept, other = kept(j3, l3)
                                record(
                                    "S3",
                                    (a, b, *j2, *j3, *l2, *l3),
                                    (a, b, *j2, *j3, *l2_kept, *l3_kept),
                                    other,
                                    real_filter(j3),
                                )
                        for j1 in (j for j in scales if below(j, j2)):
                            for l1 in orientations(j1):
                                for l2 in orientations(j2):
                                    for l3 in orientations(j3):
                                        l3_kept, conjugated = kept(j3, l3)
                                        left = (a, kept(j1, l1)[0])
                                        right = (b, kept(j2, l2)[0])
                                        # The Hermitian symmetry at j₁ = j₂: the channel first,
                                        # then the orientation in the order of the grid.
                                        if j1 == j2 and left > right:
                                            left, right = right, left
                                            conjugated = not conjugated
                                        orientations_kept = (*left[1], *right[1], *l3_kept)
                                        record(
                                            "S4",
                                            (a, b, *j1, *j2, *j3, *l1, *l2, *l3),
                                            (left[0], right[0], *j1, *j2, *j3, *orientations_kept),
                                            conjugated,
                                            real_filter(j3) or (j1 == j2 and left == right),
                                        )
    return sets


def spec_canonical_counts(
    J: Any,  # noqa: N803
    L: Any,  # noqa: N803
    conjugate: Any,
    full_turn: Any = None,
) -> dict[str, dict[str, dict[str, int]]]:
    """The numbers of entries of S1 to S4, from the closed forms of M-CANON, without building a
    grid. Implements M-CANON ("Counts").

    Returns ``counts[pair][family]`` with ``pair`` ``"auto"`` (one channel, c₁ = c₂) or
    ``"cross"`` (one pair c₁ < c₂, both channel orders of S3 and S4 together), and in each the
    numbers ``"full"`` (the entries that exist), ``"kept"`` (those of the canonical set) and
    ``"floats"`` (the reals they give to the vector: one for an entry real by construction, two
    for any other). Scale by scale, with n(j) the number of orientations of the scale j, the
    product of L_a over the blocks that j takes at a wavelet scale, and r(j) the number kept:
    n(j) / 2 when its orientations go by pairs of conjugate filters
    (``spec_canonical_orientation``), n(j) otherwise:

    - S1 and S2 at j: n(j) entries, r(j) kept;
    - S3 at j₂ ≤ j₃: n(j₂) n(j₃) entries, r(j₂) r(j₃) kept, in each channel order;
    - S4 at j₁ ≤ j₂ ≤ j₃: n(j₁) n(j₂) n(j₃) entries in each channel order; kept, at j₁ ≠ j₂,
      r(j₁) r(j₂) r(j₃) in each channel order; at j₁ = j₂, r(j₁) (r(j₁) + 1) / 2 · r(j₃) for an
      auto term, r(j₁)² r(j₃) for a cross pair, in one channel order only.

    A kept entry is one real when its last filter has no wavelet, for the auto S1 and S2, and
    for the r(j₁) r(j₃) diagonal entries of an auto S4 at j₁ = j₂; two reals otherwise. ``mean``
    and ``var`` add one real each per channel. ``full_turn`` is that of ``spec_canonical_sets``.
    """
    n_scales, n_orient, flags = _canonical_blocks(J, L, conjugate, full_turn)
    scales = list(np.ndindex(*(n + 1 for n in n_scales)))

    def below(j: tuple[int, ...], k: tuple[int, ...]) -> bool:
        return all(j_a <= k_a for j_a, k_a in zip(j, k, strict=True))

    n: dict[tuple[int, ...], int] = {}
    r: dict[tuple[int, ...], int] = {}
    real: dict[tuple[int, ...], bool] = {}
    for j in scales:
        wavelet = _wavelet_blocks(j, n_scales)
        n[j] = math.prod(n_orient[a] for a in wavelet)
        paired = bool(wavelet) and all(flags[a] for a in wavelet)
        r[j] = n[j] // 2 if paired else n[j]
        real[j] = not wavelet

    families = ("S1", "S2", "S3", "S4")
    counts = {
        pair: {family: {"full": 0, "kept": 0, "floats": 0} for family in families}
        for pair in ("auto", "cross")
    }

    def add(pair: str, family: str, full: int, n_kept: int, floats: int) -> None:
        counts[pair][family]["full"] += full
        counts[pair][family]["kept"] += n_kept
        counts[pair][family]["floats"] += floats

    for j3 in scales:
        parts = 1 if real[j3] else 2
        for family in ("S1", "S2"):
            add("auto", family, n[j3], r[j3], r[j3])
            add("cross", family, n[j3], r[j3], parts * r[j3])
        for j2 in (j for j in scales if below(j, j3)):
            add("auto", "S3", n[j2] * n[j3], r[j2] * r[j3], parts * r[j2] * r[j3])
            add("cross", "S3", 2 * n[j2] * n[j3], 2 * r[j2] * r[j3], 2 * parts * r[j2] * r[j3])
            for j1 in (j for j in scales if below(j, j2)):
                full = n[j1] * n[j2] * n[j3]
                if j1 != j2:
                    n_kept = r[j1] * r[j2] * r[j3]
                    add("auto", "S4", full, n_kept, parts * n_kept)
                    add("cross", "S4", 2 * full, 2 * n_kept, 2 * parts * n_kept)
                else:
                    n_kept = r[j1] * (r[j1] + 1) // 2 * r[j3]
                    diagonal = r[j1] * r[j3]
                    add("auto", "S4", full, n_kept, parts * n_kept - (parts - 1) * diagonal)
                    n_kept = r[j1] ** 2 * r[j3]
                    add("cross", "S4", 2 * full, n_kept, parts * n_kept)
    return counts


def spec_flatten_canonical(
    stats: Statistics,
    sets: dict[str, dict[str, Array]],
    keep_batch_dim: bool = False,
    mean_along_batch: bool = False,
    mask_st: Any = None,
) -> Array:
    """The canonical set as one real vector. Implements M-CANON ("The vector").

    The families in the order of M-FLAT, ``mean``, ``var``, S1, S2, S3, S4, then PS when the
    statistics hold it, each in the row-major order of its full grid; of S1 to S4, the kept
    entries of ``sets`` (``spec_canonical_sets``) only; without the NaN entries. An entry real by
    construction gives one real, its real part; any other gives two, its real part then its
    imaginary part: so do the cross-channel S1 and S2, whose imaginary part M-FLAT's real form
    leaves out (M-CANON, "Cross-channel S1 and S2 (LF53)"), but at the scale with the low-pass
    filter in every block, where they are real. Every entry of ``mean``, ``var`` and PS is kept
    and gives one real, a cross PS included: averaged over a radial frequency it is real. The
    batch axis, ``keep_batch_dim``, ``mean_along_batch`` and ``mask_st`` are those of
    ``spec_flatten`` (M-FLAT). The statistics are normalised or not.

    Reduced statistics (M-RED-CONJUGATION, "The vector"), with the sets of
    ``spec_canonical_sets_reduced``: the same vector, where a kept entry whose real part is null
    by construction, marked ``"imaginary"`` in its set, gives one real, its imaginary part.

    The squared Euclidean norm of the vector is the sum of the squared moduli of the kept
    entries, so the squared distance of two such vectors is the loss of the syntheses on the
    canonical set (M-CANON, "The vector").
    """
    pieces: list[list[Array]] = []  # for each family, the reals of each batch element
    for family in FAMILIES + (("PS",) if "PS" in stats else ()):
        x = np.asarray(stats[family])
        if mean_along_batch:
            x = x.mean(axis=0, keepdims=True)
        if family in sets:
            kept, real = sets[family]["kept"], sets[family]["real"]
            if kept.shape != x.shape[1:]:
                raise ValueError(
                    f"{family} has shape {x.shape[1:]} after its batch axis, but its canonical "
                    f"set has shape {kept.shape} (M-CANON); build the sets with the channels, J "
                    "and L of the statistics."
                )
            kept, real = kept.reshape(-1), real.reshape(-1)
            # Only a reduced family has entries with a null real part (M-RED-CONJUGATION).
            imaginary = sets[family].get("imaginary", np.zeros_like(kept)).reshape(-1)
        else:
            kept = np.ones(x[0].size, dtype=bool)
            real = np.ones(x[0].size, dtype=bool)
            imaginary = np.zeros(x[0].size, dtype=bool)
        x = x.reshape(x.shape[0], -1)
        present = ~np.isnan(x) & kept
        if keep_batch_dim and not (present == present[0]).all():
            raise ValueError(
                f"keep_batch_dim: the NaN of {family} differ between batch elements (M-FLAT). "
                "Pass keep_batch_dim=False, or flatten each batch element apart."
            )
        reals = []
        for b in range(x.shape[0]):
            values = x[b, present[b]]
            parts = np.stack([values.real, values.imag], axis=-1)
            # One real for an entry real by construction, two for any other (M-CANON); the
            # imaginary part alone where the real part is null by construction (M-RED-CONJUGATION).
            two = np.stack([~imaginary[present[b]], ~real[present[b]]], axis=-1)
            reals.append(parts[two].astype(np.float64))
        pieces.append(reals)
    if keep_batch_dim:
        n_batch = len(pieces[0])
        flat = np.stack([np.concatenate([reals[b] for reals in pieces]) for b in range(n_batch)])
    else:
        # The batch axis flattened with the rest: family by family, as M-FLAT.
        flat = np.concatenate([part for reals in pieces for part in reals])[None, :]
    if mask_st is not None:
        keep = np.asarray(mask_st, dtype=bool)
        if keep.shape != (flat.shape[1],):
            raise ValueError(
                f"mask_st has shape {keep.shape}; its length must be the vector's, "
                f"{flat.shape[1]} (M-FLAT)."
            )
        flat = flat[:, keep]
    canonical: Array = flat if keep_batch_dim else flat.reshape(-1)
    return canonical


# ---------------------------------------------------------------------- reductions and conjugation
#
# M-RED-CONJUGATION (docs/maths.md, §1.20; LF32). ``spec_apply`` and ``spec_apply_healpix`` reduce
# with these functions, and the references come from them. ``spec_iso_lowpass`` and
# ``spec_angular_fourier_lowpass``, the definitions of STL, stay: the tests compare them with STL's
# fixtures, and ``spec_iso_conjugation`` takes its averages from the first. They are for 2D, 1D and
# HEALPix data, one block; ``iso`` on tensor products is
# ``tensor_prod.spec_iso_tensor_prod``, ahead of its engine (LF26).


def _check_not_rotation(stats: Statistics) -> None:
    """Raise unless the orientations of ``stats`` can be those of 1D data: L = 1 or 2."""
    n_orient = stats["S1"].shape[-1]
    if n_orient not in (1, 2):
        raise ValueError(
            f"rotation=False with L = {n_orient}: 1D data have L = 1 or 2 (M-WAV-1D). Pass "
            "rotation=True for 2D and HEALPix data (M-RED-CONJUGATION)."
        )


def spec_iso_conjugation(stats: Statistics, *, rotation: bool) -> Statistics:
    """The isotropic statistics, consistent with the conjugation of the orientations across π.
    Implements M-RED-CONJUGATION ("iso"), with M-RED-ISO and M-LOWPASS ("Reductions": ``iso``).

    ``stats`` holds the full grids with the low-pass filter as their last scale J. ``rotation``
    says what the L orientations are:

    - True, 2D and HEALPix data: rotations of one filter, covering [0, π). The filter turned by π
      gives the conjugate response, so the average over the 2L orientations of the last filter
      over [0, 2π), at fixed differences of orientations, is the real part of the average over
      [0, π) that ``spec_iso_lowpass`` computes. S1 to S4 are real arrays, in the layout of
      ``spec_iso_lowpass``: the cross-channel S1 and S2 give their real parts too, and a term
      whose last filter is at J, real already, is averaged over the orientations of its first
      filters.
    - False, 1D data: no rotation. With L = 2, l = 1 is the conjugate filter, and its entries
      are conjugates or copies of those of l = 0 (M-CANON, "1D"): the result is the statistics
      of l = 0, those of L = 1, in the layout of ``spec_iso_lowpass`` with one orientation,
      complex as they are.
    """
    if not rotation:
        _check_not_rotation(stats)
        first = {
            family: stats[family][(..., *(slice(0, 1),) * N_ORIENTATION_AXES[family])]
            for family in SCATTERING
        }
        return spec_iso_lowpass({**stats, **first})
    reduced = spec_iso_lowpass(stats)
    return {**reduced, **{family: np.real(reduced[family]) for family in SCATTERING}}


def spec_angular_fourier_conjugation(
    stats: Statistics,
    harmonics: int | None = None,
    after_iso: bool = False,
    *,
    rotation: bool,
) -> Statistics:
    """The angular Fourier transform of S3 and S4, consistent with the conjugation of the
    orientations across π. Implements M-RED-CONJUGATION ("angular_fourier"), with M-RED-ANG and
    M-LOWPASS ("Reductions": ``angular_fourier``).

    Along each orientation axis, an orthonormal discrete Fourier transform over its n
    orientations, ``n^(-1/2) Σ_l x[l] exp(-2πi h l / n)``, the harmonics h < ``harmonics`` kept
    (all n by default, OP-17):

    - after ``iso`` (``spec_iso_conjugation``): over the L differences of orientations, δ for S3
      and δ₂, δ₃ for S4, n = L;
    - without ``iso``, with ``rotation`` (2D and HEALPix data): over the L orientations of a
      first filter (l₂ of S3; l₁, l₂ of S4), n = L, a modulus being unchanged by a turn of π;
      over the 2L orientations of [0, 2π) of the last filter (l₃), n = 2L, the entries of
      l₃ + L being the conjugates of those of l₃. Its even harmonics carry the real parts of the
      coefficients and its odd harmonics their imaginary parts;
    - without ``iso`` nor ``rotation`` (1D data): nothing is transformed. The result is the
      statistics of l = 0, those of L = 1, S1 and S2 included (M-CANON, "1D").

    Along the orientation axis of a filter at J, which has no orientation, the harmonic 0 holds
    the term, and the other harmonics are NaN (M-LOWPASS).
    """
    out = dict(stats)
    if not after_iso and not rotation:
        _check_not_rotation(stats)
        for family in SCATTERING:
            out[family] = stats[family][(..., *(slice(0, 1),) * N_ORIENTATION_AXES[family])]
        return out
    for family in ("S3", "S4"):
        x = stats[family]
        n_scale_axes = N_SCALE_AXES[family]
        n_axes = N_ORIENTATION_AXES[family] - (1 if after_iso else 0)
        scale_shape = x.shape[3 : 3 + n_scale_axes]
        top = scale_shape[0] - 1  # J
        # The number of orientations of each axis: 2L for the last filter without iso.
        sizes = [x.shape[-1]] * n_axes
        if not after_iso:
            sizes[-1] = 2 * x.shape[-1]
        kept = [size if harmonics is None else min(size, harmonics) for size in sizes]
        transformed = np.full((*x.shape[:3], *scale_shape, *kept), np.nan, complex)
        for scales in np.ndindex(*scale_shape):
            term = x[(slice(None),) * 3 + scales]  # (Nb, Nc, Nc, *orientations)
            if not after_iso and scales[-1] != top:
                # The orientations of [π, 2π) of the last filter, before any transform: the
                # conjugates of the coefficients.
                term = np.concatenate([term, np.conj(term)], axis=-1)
            # The scale of the filter of each orientation axis: the last n_axes of the scales.
            for position, scale in enumerate(scales[-n_axes:]):
                axis = position - n_axes
                if scale == top:
                    harmonic0 = np.take(term, [0], axis=axis)
                    rest = np.take(term, [0] * (kept[position] - 1), axis=axis)
                    term = np.concatenate([harmonic0, np.full_like(rest, np.nan)], axis=axis)
                    continue
                n = sizes[position]
                h, ell = np.arange(kept[position]), np.arange(n)
                basis = np.exp(-2j * np.pi * np.outer(h, ell) / n) / math.sqrt(n)  # [h, l]
                term = np.moveaxis(np.tensordot(term, basis, axes=([axis], [1])), -1, axis)
            transformed[(slice(None),) * 3 + scales] = term
        out[family] = transformed
    return out


def _reduced_partners(
    family: str,
    index: tuple[int, ...],
    n_scales: int,
    n_orient: int,
    rotation: bool,
    iso: bool,
    angular_fourier: bool,
    n_scale_harmonics: int | None,
) -> list[tuple[tuple[int, ...], bool, bool]]:
    """The symmetries of M-RED-CONJUGATION ("The canonical set of reduced statistics") at one entry
    of a reduced grid: each ``(other, conjugated, negated)`` says that the entry is the entry
    ``other``, conjugated and with the opposite sign as the flags say, whatever the real data.

    ``index`` is ``(c1, c2, *scales, *angles)`` without the batch axis; ``n_scale_harmonics`` is
    the number of harmonics kept by ``scale_cosine``, ``None`` without it.
    """
    c1, c2 = index[:2]
    n_axes = N_SCALE_AXES[family]
    scales, angles = index[2 : 2 + n_axes], index[2 + n_axes :]
    # Whether each filter is at J, the last filter last, and whether the two first filters of S4
    # have the same scale, j₁ = j₂.
    if family in ("S1", "S2") or n_scale_harmonics is None:
        top = [j == n_scales for j in scales]
        same = family == "S4" and scales[0] == scales[1]
    elif scales[0] < n_scale_harmonics:  # a harmonic of the wavelet scales (M-RED-SCALE)
        top = [False] * n_axes
        same = family == "S4" and scales[1] == 0  # a = 0
    elif family == "S3":  # S3[J - a; J] (M-LOWPASS, "Reductions")
        top = [scales[1] == 0, True]
        same = False
    else:  # S4[J - b, J - b + a; J]
        top = [scales[2] == 0, scales[1] == scales[2], True]
        same = scales[1] == 0
    if family in ("S1", "S2"):
        # Real: an auto term, the scale of the low-pass filter, the real part that iso keeps.
        real = c1 == c2 or top[0] or (rotation and iso)
        return [(index, True, False)] if real else []
    partners: list[tuple[tuple[int, ...], bool, bool]] = []
    if not rotation:
        # 1D: the symmetries of M-CANON for one orientation.
        if top[-1]:
            partners.append((index, True, False))
        if same:
            partners.append(((c2, c1, *scales, *angles), True, False))
        return partners
    # The number of entries of each angular axis: one for a filter at J.
    if iso:
        moduli = [1 if at_top else n_orient for at_top in top[1:]]
    else:
        moduli = [1 if at_top else n_orient for at_top in top[:-1]]
        moduli.append(1 if top[-1] else 2 * n_orient)
    opposite = tuple((-h) % m for h, m in zip(angles, moduli, strict=True))
    if iso and not angular_fourier:
        partners.append((index, True, False))  # the real part
        if same:  # the Hermitian symmetry of S4 at j₁ = j₂, averaged: (δ₂, δ₃) and (-δ₂, δ₃ - δ₂)
            d2, d3 = angles
            turned = (opposite[0], (d3 - d2) % moduli[1])
            partners.append(((c2, c1, *scales, *turned), False, False))
    elif iso:
        partners.append(((c1, c2, *scales, *opposite), True, False))  # a real sequence
        if same:  # the same symmetry between the harmonics: (h₂, h₃) and (-h₂ - h₃, h₃)
            h2, h3 = angles
            partners.append(((c2, c1, *scales, (-h2 - h3) % moduli[0], h3), False, False))
    else:
        odd = angles[-1] % 2 == 1  # an odd harmonic of the last filter: an imaginary part
        partners.append(((c1, c2, *scales, *opposite), True, odd))
        if same:  # the Hermitian symmetry of S4 at j₁ = j₂: (h₁, h₂) and (h₂, h₁)
            h1, h2, h3 = angles
            partners.append(((c2, c1, *scales, h2, h1, h3), False, odd))
    return partners


def spec_canonical_sets_reduced(
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    rotation: bool,
    n_channels: int = 1,
    cross_matrix: Any = None,
    iso: bool = False,
    angular_fourier: bool = False,
    angular_harmonics: int | None = None,
    scale_cosine: bool = False,
    scale_harmonics: int | None = None,
    dj: int | None = None,
) -> dict[str, dict[str, Array]]:
    """The canonical set of the reduced S1 to S4 of 2D, 1D or HEALPix data, entry by entry, on
    their reduced grids without the batch axis. Implements M-RED-CONJUGATION ("The canonical set of
    reduced statistics"), with M-CANON.

    The grids are those of ``spec_iso_conjugation``, ``spec_angular_fourier_conjugation`` and
    ``spec_scale_cosine_lowpass``, applied in this order as asked, with ``rotation`` True for 2D
    and HEALPix data and False for 1D data. For each family, seven arrays of the shape of its
    grid:

    - ``"exists"``: the entries that the reductions give, from those ESTEL computes since LF6;
    - ``"kept"``: those of the canonical set;
    - ``"source"``: for an entry that exists and is not null by construction, the position in
      the flattened grid (row-major) of the kept entry that gives it, its own if it is kept; -1
      elsewhere;
    - ``"conjugated"`` and ``"negated"``: whether it is its source conjugated, and with the
      opposite sign;
    - ``"real"`` and ``"imaginary"``: whether its imaginary part, and its real part, is null by
      construction. Both for an entry null by construction, which is not kept.

    Two entries are in one group when a chain of these symmetries links them, each an identity on
    real data:

    1. ``iso`` with ``rotation`` gives real parts: every entry is real;
    2. the transform of a real sequence: after ``iso``, the harmonics h and -h, taken along
       every axis at once, are conjugates;
    3. without ``iso``, the last filter being conjugated across π: the harmonics h and -h are
       conjugates, with the opposite sign for an odd harmonic of the last filter;
    4. S4 at j₁ = j₂ is Hermitian (M-CANON), which exchanges the two channels and, after
       ``iso``, (δ₂, δ₃) and (-δ₂, δ₃ - δ₂), copies since they are real; after ``iso`` and
       ``angular_fourier``, (h₂, h₃) and (-h₂ - h₃, h₃), copies; with ``angular_fourier`` alone,
       (h₁, h₂) and (h₂, h₁), copies with the opposite sign for an odd harmonic of the last
       filter; in 1D, a conjugation;
    5. S1 and S2 as in M-CANON: real for an auto term and at the scale J; in 1D, every entry
       whose last filter is at J is real.

    ``scale_cosine`` acts along the first scale and keeps them: j₁ = j₂ is a = 0 of its layout.
    The group of an entry keeps its first entry in the row-major order of the grid, among those
    that the harmonics kept leave. An entry that a chain links to itself with a conjugation is
    real; with a conjugation and the opposite sign, its real part is null; with the opposite
    sign alone, it is null. ``mean``, ``var`` and PS are not listed: each of their entries is
    kept and real.
    """
    if not (iso or angular_fourier):
        raise ValueError(
            "no reduction is asked: pass iso=True or angular_fourier=True, or call "
            "spec_canonical_sets for statistics that are not reduced (M-RED-CONJUGATION, M-CANON)."
        )
    if scale_cosine and not iso:
        raise ValueError("scale_cosine is defined after iso only (M-RED-SCALE); pass iso=True.")
    if angular_harmonics is not None and not angular_fourier:
        raise ValueError(
            "angular_harmonics acts only with angular_fourier=True (M-RED-CONJUGATION); pass it or "
            "leave angular_harmonics out."
        )
    if (scale_harmonics is not None or dj is not None) and not scale_cosine:
        raise ValueError(
            "scale_harmonics and dj act only with scale_cosine=True (M-RED-SCALE); pass it or "
            "leave them out."
        )
    full = spec_canonical_sets([J], [L], [not rotation and L == 2], n_channels, cross_matrix)

    def reduced_exists(harmonics: int | None) -> dict[str, Array]:
        # The reductions of grids that hold 1 where an entry is computed and NaN elsewhere: an
        # entry of a reduced grid exists where the result is not NaN.
        stats: Statistics = {
            family: np.where(full[family]["exists"], 1.0 + 0.0j, np.nan)[None]
            for family in SCATTERING
        }
        if iso:
            stats = spec_iso_conjugation(stats, rotation=rotation)
        if angular_fourier:
            stats = spec_angular_fourier_conjugation(stats, harmonics, iso, rotation=rotation)
        if scale_cosine:
            stats = spec_scale_cosine_lowpass(stats, scale_harmonics, dj)
        return {family: ~np.isnan(stats[family][0]) for family in SCATTERING}

    # The symmetries act on the grids with every angular harmonic; the harmonics kept come after.
    every = reduced_exists(None)
    exists = reduced_exists(angular_harmonics)
    n_scale_harmonics = (
        (J if scale_harmonics is None else scale_harmonics) if scale_cosine else None
    )
    sets: dict[str, dict[str, Array]] = {}
    for family in SCATTERING:
        shape = exists[family].shape
        entry = {
            "exists": exists[family],
            "kept": np.zeros(shape, dtype=bool),
            "source": np.full(shape, -1, dtype=np.int64),
            "conjugated": np.zeros(shape, dtype=bool),
            "negated": np.zeros(shape, dtype=bool),
            "real": np.zeros(shape, dtype=bool),
            "imaginary": np.zeros(shape, dtype=bool),
        }
        seen = np.zeros(every[family].shape, dtype=bool)
        for start in np.ndindex(*every[family].shape):
            if seen[start] or not every[family][start]:
                continue
            # The group of ``start``: for each of its entries, the ways (conjugated, negated)
            # in which the entry ``start`` is that entry.
            ways: dict[tuple[int, ...], set[tuple[bool, bool]]] = {start: {(False, False)}}
            queue = [(start, False, False)]
            while queue:
                index, conjugated, negated = queue.pop()
                for other, conj, neg in _reduced_partners(
                    family, index, J, L, rotation, iso, angular_fourier, n_scale_harmonics
                ):
                    if not every[family][other]:
                        raise AssertionError(
                            f"{family}{other} is given as equal to {family}{index} and does not "
                            "exist (M-RED-CONJUGATION): a symmetry of the reduced grids is wrong; "
                            "report it."
                        )
                    way = (conjugated ^ conj, negated ^ neg)
                    if way not in ways.setdefault(other, set()):
                        ways[other].add(way)
                        queue.append((other, *way))
            for index in ways:
                seen[index] = True
            # The entries that the harmonics kept leave, in the row-major order of the grid.
            present = sorted(i for i in ways if all(a < n for a, n in zip(i, shape, strict=True)))
            for index in present:
                # The ways in which the entry is itself: with a conjugation it is real, with
                # a conjugation and the opposite sign its real part is null.
                own = {(a ^ c, b ^ d) for a, b in ways[index] for c, d in ways[index]}
                null = (False, True) in own
                entry["real"][index] = null or (True, False) in own
                entry["imaginary"][index] = null or (True, True) in own
                if null:
                    continue
                first = present[0]
                relative = {(a ^ c, b ^ d) for a, b in ways[index] for c, d in ways[first]}
                # A copy rather than a conjugate, and the same sign rather than the opposite.
                conjugated, negated = min(relative)
                entry["kept"][index] = index == first
                entry["source"][index] = np.ravel_multi_index(first, shape)
                entry["conjugated"][index] = conjugated
                entry["negated"][index] = negated
        sets[family] = entry
    return sets
