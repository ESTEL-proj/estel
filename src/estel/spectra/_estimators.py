"""The bricks of the 2D power spectrum: its plan, its filters, the four estimators of STL v1.6.0
and the automatic choice (maths.md §1.9, "Estimators", "Choice of estimator"; transfer document,
Part II, §12.8; tasks T4.1, T7.9).

The plan (:class:`SpectrumEstimatorPlan2D`, :func:`build_spectrum_plan_2d`) is the static
description of the spectrum that the plan of ``STOperator`` holds; it moved here from
``scattering/_plan.py`` with T7.9, so that the bricks of the spectrum live together.

Written on the L0 primitives (the ``fft`` extension of ``xp``, on the half plane of the real FFT
as in STL), functional and out of place, in float32 and float64, on every backend, and
differentiable to the second order: nothing depends on the values of the arrays, every table
is static, built in NumPy with the plan (``_bins.py``) and passed in the filters
(:class:`SpectrumEstimatorFilters2D`).

With x̂ = ``rfft2(x, norm="ortho")`` and the pairs (c₁, c₂), c₁ ≤ c₂, of the chunks of ``"PS"``:

* :func:`estimate_fft_2d`: PS_b = Σ_m w(m) W_b(round(|m|)) Re(x̂_{c₁}(m) conj(x̂_{c₂}(m))) / Z_b,
  over the modes m = (k₁, k₂) of the half plane, which is Σ_k N_k W_b(k) P(k) / Z_b with the
  radial average P(k) of §1.9, the sum over the modes of each radial frequency taken once;
* :func:`estimate_bands_2d`: the band maps f_b = ``irfft2(x̂ √W_b)``, given the sizes of the data,
  even or odd (LF61), and the weighted sums of their products, the weights told apart by the
  estimator: the hard border mask M_b (``pbc_mask``), the observed pixels O, after the missing
  pixels of each map are filled with the mean of its valid pixels (``nan_mask``), and M_b O,
  after the same filling (``pbc_nan_mask``); each weight carries its prefactor
  N_pix / (Σ_n weight · Z_b).

Only the real part of the cross spectra is computed (OP-19). The missing pixels are static,
those of the mask of the data, one map shared by every batch element and channel, read when
the operator is built, as for ``STOperator`` (OP-98).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from .._config import FloatDType
from ..backend._protocol import Backend, DType
from ..data._base import Data
from ..wavelets._checks import _is_int
from ._bins import SpectrumBins2D, log_gaussian_bins_2d

ESTIMATORS = ("fft", "pbc_mask", "nan_mask", "pbc_nan_mask")
"""The estimators of maths.md §1.9."""
METHODS = ("auto", *ESTIMATORS)
"""The values of ``spectrum_method`` of ``STOperator`` (maths.md §1.9)."""


def choose_estimator(method: object, pbc: bool, has_missing: bool) -> str:
    """The estimator of ``method`` for data with the periodicity ``pbc`` and, or not, missing
    pixels (maths.md §1.9, "Choice of estimator"). ``"auto"``: ``pbc_nan_mask`` with missing
    pixels and ``pbc=False``, ``nan_mask`` with missing pixels otherwise, ``pbc_mask`` without
    and ``pbc=False``, ``fft`` otherwise. A forced ``fft`` or ``pbc_mask`` on data with missing
    pixels raises, at construction, where STL raises at ``apply`` (OP-98)."""
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError(
            f"spectrum_method={method!r}: pass one of {', '.join(repr(m) for m in METHODS)}, or "
            "pass compute_PS=False (maths.md §1.9)."
        )
    if method == "auto":
        if has_missing:
            return "nan_mask" if pbc else "pbc_nan_mask"
        return "fft" if pbc else "pbc_mask"
    if method in ("fft", "pbc_mask") and has_missing:
        raise ValueError(
            f"the spectrum estimator {method!r} does not accept missing pixels, and these data "
            'have some (maths.md §1.9): pass spectrum_method="nan_mask", "pbc_nan_mask" or '
            '"auto", or pass compute_PS=False.'
        )
    return method


# ---------------------------------------------------------------------- the plan


@dataclass(frozen=True)
class SpectrumEstimatorPlan2D:
    """The static description of the 2D power spectrum (maths.md §1.9, "Range", "Number of
    bins", "Choice of estimator"; tasks T4.4, T4.1): how many bins, J, J_min, the estimator
    chosen at construction, and the spatial shape whose bins, windows and borders it reads
    (:meth:`bins`, ``spectra._bins.log_gaussian_bins_2d``, built once in NumPy). Hashable. In the
    plan of ``STOperator`` its channel pairs are those of the plan
    (``STPlanSingleDomain.pairs``): the pairs c1 ≤ c2 of S1 and S2, one matrix for the
    scattering statistics and the spectrum (M-CHAN; decision on #148); σᴾˢ exists for the
    channels of ``pairs.auto`` (M-NORM, OP-30)."""

    n_bins: int
    """n_b, the number of bins: given, or max(4, round(3 (J - 1 - J_min)))."""
    J: int
    """J, the J of the operator: the J given to it, or ⌊log₂ N_max⌋ - 1, equal to the default J
    of the scattering statistics (M-DEF)."""
    Jmin: int
    """J_min, with 0 ≤ J_min ≤ J - 2 (OP-93)."""
    method: str
    """The estimator, one of :data:`ESTIMATORS`, chosen at construction from ``pbc`` and the
    missing pixels of the example, or given (maths.md §1.9)."""
    spatial_shape: tuple[int, ...]
    """(N₁, N₂), even or odd (LF61)."""
    n_valid: int
    """The number of valid pixels of the data, N₁ N₂ without missing pixels: the denominator of
    the mean that fills the missing pixels of each map (``nan_mask``, ``pbc_nan_mask``)."""

    def content(self) -> dict[str, Any]:
        """The parameters of the spectrum for ``estel.io``."""
        return {"n_bins": self.n_bins, "J": self.J, "Jmin": self.Jmin, "method": self.method}

    def bins(self) -> SpectrumBins2D:
        """The bins, windows, normalisations and borders of the spectrum (maths.md §1.9)."""
        n1, n2 = self.spatial_shape
        return log_gaussian_bins_2d((int(n1), int(n2)), self.J, self.Jmin, self.n_bins)


def spectrum_only_2d(received: str, advice: str) -> str:
    """The one message that refuses the power spectrum of data that are not 2D, the same for
    every geometry (transfer document, Part II, §12.6; the amendment to decision 2 on #167):
    ``received`` is the name of the class of the data, for display only, and ``advice`` what to do
    next (golden rule 8)."""
    return (
        f"the data are a {received}, which has no power spectrum in ESTEL 1.0.0: it computes "
        "power spectra of 2D data only; those of 1D data and of tensor products come later "
        f"(LF23), and those of HEALPix data too (LF24). {advice}"
    )


def build_spectrum_plan_2d(
    spatial_shape: tuple[int, ...],
    geometry: type[Data],
    J: int | None,  # noqa: N803 (maths.md notation)
    n_bins: object,
    Jmin: object,  # noqa: N803 (STL's name)
    method: object = "auto",
    pbc: bool = True,
    mask: NDArray[np.bool_] | None = None,
) -> SpectrumEstimatorPlan2D:
    """The :class:`SpectrumEstimatorPlan2D` of 2D data of ``spatial_shape`` (maths.md §1.9),
    ``geometry`` the Data subclass of the data, whose declared tag (``Data._geometry``) must be 2D:
    the J of the spectrum is ``J``, the J given to the operator, or ⌊log₂ N_max⌋ - 1 with N_max =
    ⌊min(N₁, N₂)/2⌋ when it is ``None``; the estimator is ``method``, or with ``"auto"`` the choice
    of §1.9 from ``pbc`` and the missing pixels of ``mask``. The sizes are even or odd, for every
    estimator (LF61; OP-20, closed). Raises a clear error on data that are not 2D (LF23, LF24),
    when J_min is not between 0 and J - 2 (OP-93; on an odd size the message says to crop or pad
    to even sizes, since a larger J is then refused by the scattering statistics, OP-8), on a
    number of bins that is not a positive integer (a ``TypeError`` when ``Jmin`` or ``n_bins`` is
    not an integer, a ``ValueError`` when it is out of range), on an unknown ``method``, on ``fft``
    or ``pbc_mask`` with missing pixels, on a bin whose border covers the image (``pbc_mask``,
    ``pbc_nan_mask``), and on a bin without an observed pixel inside its border (``pbc_nan_mask``;
    :func:`check_bins_2d`). The errors that the data or the options cause say how to leave the
    spectrum out (``compute_PS=False``, golden rule 8)."""
    if geometry._geometry != "2d":
        raise ValueError(spectrum_only_2d(geometry.__name__, "pass compute_PS=False."))
    n_max = min(spatial_shape) // 2
    j_ps = int(np.floor(np.log2(n_max))) - 1 if J is None else int(J)
    if not _is_int(Jmin):
        raise TypeError(
            f"Jmin={Jmin!r}: pass an integer, 0 by default, or pass compute_PS=False (maths.md "
            "§1.9)."
        )
    if not 0 <= int(Jmin) <= j_ps - 2:
        if any(n % 2 for n in spatial_shape):
            # Through STOperator an odd size comes here at J = 1 only (OP-8), and a larger J is
            # no way out: the advice is not that of an even size.
            raise ValueError(
                f"Jmin={Jmin} with J = {j_ps}: the power spectrum needs 0 ≤ Jmin ≤ J - 2 "
                f"(maths.md §1.9, OP-93), and the data have an odd size, {tuple(spatial_shape)}, "
                "on which the scattering statistics take J = 1 only (M-DATA-2D, OP-8): with the "
                "spectrum, STOperator needs even sizes (OP-97). Pass compute_PS=False, or crop or "
                "pad the data to even sizes, with J ≥ Jmin + 2."
            )
        raise ValueError(
            f"Jmin={Jmin} with J = {j_ps}: the power spectrum needs 0 ≤ Jmin ≤ J - 2 (maths.md "
            "§1.9, OP-93). Pass compute_PS=False, a smaller Jmin, or use a larger image (a larger "
            "J)."
        )
    bins_advice = (
        "pass a positive integer, None for max(4, round(3 (J - 1 - Jmin))) bins, about three per "
        "octave, or compute_PS=False (maths.md §1.9)."
    )
    if n_bins is None:
        found = max(4, round(3 * (j_ps - 1 - int(Jmin))))
    elif not _is_int(n_bins):
        raise TypeError(f"n_bins={n_bins!r}: {bins_advice}")
    elif n_bins < 1:
        raise ValueError(f"n_bins={n_bins!r}: {bins_advice}")
    else:
        found = int(n_bins)
    estimator = choose_estimator(method, bool(pbc), mask is not None and bool(mask.any()))
    plan = SpectrumEstimatorPlan2D(
        n_bins=found,
        J=j_ps,
        Jmin=int(Jmin),
        method=estimator,
        spatial_shape=tuple(int(n) for n in spatial_shape),
        n_valid=int(np.prod(spatial_shape)) if mask is None else int((~mask).sum()),
    )
    if estimator != "fft":
        check_bins_2d(estimator, plan.bins(), None if mask is None else ~mask)
    return plan


# ---------------------------------------------------------------------- the filters


class SpectrumEstimatorFilters2D(NamedTuple):
    """The static arrays of the spectrum on the backend, in the operator's dtype, or its complex
    dtype for the table that multiplies the Fourier modes of the band estimators (maths.md §1.9):
    built once by :func:`build_spectrum_filters_2d`. A named tuple, so a pytree whose leaves are
    the arrays."""

    modes: Any
    """``fft``: ``(n_b, N₁ · (⌊N₂/2⌋ + 1))``, w(m) W_b(round(|m|)) / Z_b at each mode m = (k₁, k₂).
    Otherwise: ``(n_b, N₁, ⌊N₂/2⌋ + 1)``, √W_b(round(|m|)), 0 beyond N_max, complex (zero imaginary
    part), so that its product with the Fourier modes of the field casts nothing at each call."""
    pixels: Any
    """The band estimators: ``(n_b, N₁, N₂)``, the weight of each pixel with its prefactor,
    M_b N_pix / (Σ_n M_b · Z_b), or with O in place of (or times) M_b; ``None`` for ``fft``."""
    valid: Any
    """``nan_mask`` and ``pbc_nan_mask`` on data with missing pixels: ``(N₁, N₂)``, the valid
    pixels (bool); ``None`` otherwise. The denominator of the filling mean, their number, is in
    the plan (``SpectrumEstimatorPlan2D.n_valid``)."""
    first: Any
    """``fft``: ``(n_pairs,)`` int32, the channel c₁ of each pair (c₁, c₂) of the spectrum, in
    the order of the chunks of ``"PS"``; ``None`` otherwise."""
    second: Any
    """``fft``: ``(n_pairs,)`` int32, the channel c₂ of each pair, in the same order; ``None``
    otherwise."""
    entries: Any
    """The band estimators: ``(n_pairs,)`` int32, the entry c₁ Nc + c₂ of each pair in the
    flattened Gram matrix ``(Nc, Nc)`` of :func:`estimate_bands_2d`, in the same order; ``None``
    for ``fft``."""


def check_bins_2d(estimator: str, bins: SpectrumBins2D, valid: NDArray[np.bool_] | None) -> None:
    """Raise, at construction, when a bin of the band estimator ``estimator`` has no pixel to
    average (maths.md §1.9): its border β_b covers the whole image, 2 β_b ≥ min(N₁, N₂), so that
    its hard mask M_b is null (``pbc_mask``, ``pbc_nan_mask``; where STL divides 0 by 0), or no
    pixel inside it is observed (``pbc_nan_mask``; where STL raises at ``apply``). ``valid`` is
    the valid pixels, ``None`` without missing pixels. ``nan_mask`` has no border, and its data
    have an observed pixel (``Data`` refuses a mask without one). Each message says how to leave
    the spectrum out; with missing pixels, it names ``nan_mask``, which uses no border. No hard
    mask is built: the borders, and with missing pixels the rows and columns of each mask,
    suffice."""
    if estimator not in ("pbc_mask", "pbc_nan_mask"):
        return
    missing = valid is not None and not valid.all()
    other = 'spectrum_method="nan_mask", ' if missing else ""
    covered = np.flatnonzero(2 * bins.borders >= min(bins.spatial_shape))
    if covered.size:
        raise ValueError(
            f"spectrum estimator {estimator!r}: the border of bin(s) {covered.tolist()} covers the "
            "whole image, so they have no pixel to average (maths.md §1.9): use a larger image, "
            f"fewer bins (n_bins), {other}or pass compute_PS=False."
        )
    if estimator != "pbc_nan_mask" or valid is None:
        return
    # The observed pixels inside each M_b, from its rows and columns: no (n_b, N₁, N₂) table,
    # which the filters build once.
    rows, cols = bins.hard_mask_sides()
    observed = (np.matmul(rows.astype(np.float64), valid.astype(np.float64)) * cols).sum(axis=1)
    empty = np.flatnonzero(observed == 0.0)
    if empty.size:
        raise ValueError(
            f"spectrum estimator {estimator!r}: bin(s) {empty.tolist()} have no observed pixel "
            "inside their border, so there is nothing to average (maths.md §1.9): use larger "
            f"data, fewer missing pixels, {other}or pass compute_PS=False."
        )


def static_tables_2d(
    estimator: str, bins: SpectrumBins2D, valid: NDArray[np.bool_] | None
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """The two float tables of :class:`SpectrumEstimatorFilters2D` for ``estimator`` on the bins
    ``bins``, in NumPy float64; ``valid`` is the valid pixels (``None`` without missing pixels).
    The hard masks M_b are built here only, for ``pbc_mask`` and ``pbc_nan_mask``. Every bin has
    a pixel to average: the plan checked it (:func:`check_bins_2d`)."""
    modes = bins.mode_windows()  # W_b at each mode of the half plane
    n_bins = int(modes.shape[0])
    if estimator == "fft":
        found = bins.mode_weights[None] * modes / bins.norm[:, None, None]
        return found.reshape(n_bins, -1), None
    if estimator in ("pbc_mask", "pbc_nan_mask"):
        weights = bins.hard_masks()
    else:
        weights = np.ones((n_bins, *bins.spatial_shape))
    if estimator in ("nan_mask", "pbc_nan_mask") and valid is not None:
        weights = weights * valid.astype(np.float64)[None]
    totals = weights.sum(axis=(1, 2))
    n_pix = float(weights.shape[1] * weights.shape[2])
    pixels = weights * (n_pix / (totals * bins.norm))[:, None, None]
    return np.sqrt(modes), pixels


_COMPLEX: dict[str, DType] = {"float32": "complex64", "float64": "complex128"}
"""The complex dtype of each real dtype of the operator."""


def build_spectrum_filters_2d(
    spectrum: SpectrumEstimatorPlan2D,
    mask: NDArray[np.bool_] | None,
    pairs: tuple[tuple[int, int], ...],
    n_channels: int,
    backend: Backend,
    dtype: FloatDType,
    device: Any,
) -> SpectrumEstimatorFilters2D:
    """The :class:`SpectrumEstimatorFilters2D` of the plan of the spectrum ``spectrum`` for data
    with the missing pixels ``mask`` (True = missing, or ``None``) and ``n_channels`` channels,
    whose spectrum is that of the channel pairs ``pairs`` (in the order of the chunks of
    ``"PS"``), on ``backend`` in ``dtype`` on ``device``: cast once (reference, §3.1, rules 4
    and 7)."""
    estimator = spectrum.method
    valid = None if mask is None else ~np.asarray(mask, dtype=bool)
    modes, pixels = static_tables_2d(estimator, spectrum.bins(), valid)
    first = np.array([c1 for c1, _ in pairs], dtype=np.int32)
    second = np.array([c2 for _, c2 in pairs], dtype=np.int32)

    def real(a: NDArray[Any] | None) -> Any:
        return None if a is None else backend.asarray(np.asarray(a, np.float64), dtype, device)

    def complex_(a: NDArray[Any]) -> Any:
        # The real float64 table cast to the complex dtype in one copy: a complex128 temporary
        # would double the peak memory of the build.
        return backend.asarray(np.asarray(a, np.float64), _COMPLEX[dtype], device)

    def index(a: NDArray[np.int32]) -> Any:
        return backend.asarray(a, "int32", device)

    filling = estimator in ("nan_mask", "pbc_nan_mask") and valid is not None
    if estimator == "fft":
        return SpectrumEstimatorFilters2D(
            modes=real(modes),
            pixels=None,
            valid=None,
            first=index(first),
            second=index(second),
            entries=None,
        )
    return SpectrumEstimatorFilters2D(
        modes=complex_(modes),
        pixels=real(pixels),
        valid=backend.asarray(valid, "bool", device) if filling else None,
        first=None,
        second=None,
        entries=index(first * n_channels + second),
    )


# ---------------------------------------------------------------------- the estimators


def estimate_fft_2d(backend: Backend, x: Any, filters: SpectrumEstimatorFilters2D) -> Any:
    """``fft`` (periodic, no missing pixel): ``(Nb, n_pairs, n_b)``, the spectrum of each pair
    (``filters.first``, ``filters.second``) of the field ``x`` ``(Nb, Nc, N₁, N₂)``."""
    xp = backend.xp
    spectrum = xp.fft.rfft2(x, norm="ortho")  # (Nb, Nc, N1, K2)
    a = xp.take(spectrum, filters.first, axis=1)
    b = xp.take(spectrum, filters.second, axis=1)
    product = xp.real(a) * xp.real(b) + xp.imag(a) * xp.imag(b)  # Re(a conj(b))
    n_batch, n_pairs = int(product.shape[0]), int(product.shape[1])
    rows = xp.reshape(product, (n_batch, n_pairs, -1))
    return backend.matmul(rows, xp.permute_dims(filters.modes, (1, 0)))


def _bands_2d(
    backend: Backend, x: Any, filters: SpectrumEstimatorFilters2D, shape: tuple[int, int]
) -> Any:
    """The band maps f_b of every map: ``(Nb, n_b, Nc, N₁, N₂)``, the bin before the channel, so
    that the Gram product of :func:`estimate_bands_2d` needs no copy. The inverse FFT is given
    ``shape``, the sizes (N₁, N₂) of the data: the half plane alone does not tell an odd N₂ from
    N₂ - 1 (maths.md §1.9, "Band maps"; LF61)."""
    xp = backend.xp
    spectrum = xp.fft.rfft2(x, norm="ortho")
    return xp.fft.irfft2(spectrum[:, None] * filters.modes[:, None], s=shape, norm="ortho")


def _filled_2d(backend: Backend, x: Any, filters: SpectrumEstimatorFilters2D, n_valid: int) -> Any:
    """Each map with its missing pixels set to the mean of its ``n_valid`` valid pixels (maths.md
    §1.9, ``nan_mask``), with ``where``: the values at the missing pixels are never read."""
    xp = backend.xp
    valid = filters.valid
    if valid is None:  # no missing pixel: nothing to fill
        return x
    kept = xp.where(valid, x, xp.zeros_like(x))
    mean = xp.sum(kept, axis=(-2, -1), keepdims=True) / n_valid
    return xp.where(valid, kept, xp.broadcast_to(mean, x.shape))


def estimate_bands_2d(
    backend: Backend, x: Any, filters: SpectrumEstimatorFilters2D, n_valid: int
) -> Any:
    """``pbc_mask``, ``nan_mask`` and ``pbc_nan_mask``, told apart by their filters (the
    weights of the pixels, the valid pixels) and the plan's ``n_valid``: ``(Nb, n_pairs, n_b)``,
    Σ_n P_b(n) f_{b,c₁}(n) f_{b,c₂}(n) for each pair (``filters.entries``), P_b the weights of
    the pixels (``filters.pixels``). With missing pixels (``filters.valid``), each map is first
    filled with the mean of its ``n_valid`` valid pixels. In the Gram form, as the second layer
    (reference, §10.5.3): per batch element and bin, one matrix product of the weighted band maps
    of every channel with the band maps, ``(Nc, Nc)``, then the entries of the pairs; no copy of
    the band maps per pair."""
    xp = backend.xp
    x = _filled_2d(backend, x, filters, n_valid)
    n1, n2 = int(x.shape[-2]), int(x.shape[-1])
    n_batch, n_channels = int(x.shape[0]), int(x.shape[1])
    n_bins = int(filters.pixels.shape[0])
    bands = _bands_2d(backend, x, filters, (n1, n2))  # (Nb, n_b, Nc, N1, N2)
    weighted = xp.reshape(bands * filters.pixels[:, None], (n_batch, n_bins, n_channels, -1))
    rows = xp.reshape(bands, (n_batch, n_bins, n_channels, -1))
    gram = backend.matmul(weighted, xp.permute_dims(rows, (0, 1, 3, 2)))  # (Nb, n_b, Nc, Nc)
    found = xp.take(xp.reshape(gram, (n_batch, n_bins, -1)), filters.entries, axis=2)
    return xp.permute_dims(found, (0, 2, 1))  # (Nb, n_pairs, n_b)


def spectrum_floats_2d(
    backend: Backend, x: Any, spectrum: SpectrumEstimatorPlan2D, filters: SpectrumEstimatorFilters2D
) -> Any:
    """The floats of the family ``"PS"`` in a buffer, ``(Nb, n_pairs · n_b)``: the spectrum of
    each channel pair of the filters, in this order (that of the chunks of ``"PS"`` in the
    layout), each followed by its n_b bins, one float each. ``x`` is the field
    ``(Nb, Nc, N₁, N₂)``, its missing pixels never read; ``spectrum`` is the plan of the
    spectrum: its estimator and the denominator of the filling mean."""
    if spectrum.method == "fft":
        found = estimate_fft_2d(backend, x, filters)
    else:
        found = estimate_bands_2d(backend, x, filters, spectrum.n_valid)
    return backend.xp.reshape(found, (int(found.shape[0]), -1))
