"""The bricks of the power spectrum of a Cartesian grid, 1D or 2D: its plan, its filters, the
four estimators of STL v1.6.0 and the automatic choice (maths.md §1.9, "Estimators", "Choice of
estimator"; §1.19, M-PS-FREQ; §2.7, M-PS-1D; transfer document, Part II, §12.8; tasks T4.1, T7.9,
LF10 and LF49).

The plan (:class:`SpectrumEstimatorPlanCartesian`, :func:`build_spectrum_plan_cartesian`) is the
static description of the spectrum that the plan of ``STOperator`` holds; it moved here from
``scattering/_plan.py`` with T7.9, so that the bricks of the spectrum live together. The bricks are
written once for every number of axes; what depends on the geometry, the frequencies of the modes
and the data that have a spectrum, comes from the data class (``Data._spectrum_grids``,
``Data._has_spectrum``).

Written on the L0 primitives (the ``fft`` extension of ``xp``, on the half plane of the real FFT
as in STL), functional and out of place, in float32 and float64, on every backend, and
differentiable to the second order: nothing depends on the values of the arrays, every table
is static, built in NumPy with the plan (``_bins.py``) and passed in the filters
(:class:`SpectrumEstimatorFiltersCartesian`).

With x̂ = ``rfftn(x, norm="ortho")`` over the spatial axes and the pairs (c₁, c₂), c₁ ≤ c₂, of the
chunks of ``"PS"``:

* :func:`estimate_fft_cartesian`: PS_b = Σ_m w(m) W_b(m) Re(x̂_{c₁}(m) conj(x̂_{c₂}(m))) / Z_b,
  over the modes m of the half plane, W_b(m) the window at the frequency of m in cycles per
  pixel (maths.md §1.19), w(m) the number of modes of the full plane it stands for;
* :func:`estimate_bands_cartesian`: the band maps f_b = ``irfftn(x̂ √W_b)``, given the sizes of the
  data, even or odd (LF61), and the weighted sums of their products, the weights told apart by
  the estimator: the hard border mask M_b (``pbc_mask``), the observed pixels O, after the
  missing pixels of each map are filled with the mean of its valid pixels (``nan_mask``), and
  M_b O, after the same filling (``pbc_nan_mask``); each weight carries its prefactor
  N_pix / (Σ_n weight · Z_b).

Only the real part of the cross spectra is computed (OP-19). The missing pixels are static,
those of the mask of the data, one map for the batch or one per element (M-MASK-BATCH), read when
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
from ._bins import SpectrumBinsCartesian, log_gaussian_bins_cartesian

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
class SpectrumEstimatorPlanCartesian:
    """The static description of the power spectrum of 1D or 2D data (maths.md §1.9, "Range",
    "Number of bins", "Choice of estimator"; §2.7; tasks T4.4, T4.1, LF10): how many bins, J,
    J_min, the estimator chosen at construction, and the geometry and spatial shape whose
    bins, windows and borders it reads (:meth:`bins`,
    ``spectra._bins.log_gaussian_bins_cartesian``, built once in NumPy). Hashable. In the plan of
    ``STOperator`` its channel pairs are those of the plan (``STPlanSingleDomain.pairs``): the pairs
    c1 ≤ c2 of S1 and S2, one matrix for the scattering statistics and the spectrum (M-CHAN;
    decision on #148); σᴾˢ exists for the channels of ``pairs.auto`` (M-NORM, OP-30)."""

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
    """(N₁, N₂) or (N,), even or odd (LF61)."""
    n_valid: int
    """The number of valid pixels of the data, N_pix without missing pixels: the denominator of
    the mean that fills the missing pixels of each map (``nan_mask``, ``pbc_nan_mask``). With one
    mask per batch element, that of one element, not read: the filters hold those of all."""
    geometry: type[Data]
    """The class of the data, which gives the frequencies of the modes
    (``Data._spectrum_grids``)."""

    def content(self) -> dict[str, Any]:
        """The parameters of the spectrum for ``estel.io``."""
        return {"n_bins": self.n_bins, "J": self.J, "Jmin": self.Jmin, "method": self.method}

    def bins(self) -> SpectrumBinsCartesian:
        """The bins, windows, normalisations and borders of the spectrum (maths.md §1.9, §2.7)."""
        # A class is hashable; mypy reads the __hash__ of its instances.
        return log_gaussian_bins_cartesian(
            self.geometry,  # type: ignore[arg-type]
            self.spatial_shape,
            self.J,
            self.Jmin,
            self.n_bins,
        )


def spectrum_only_cartesian(received: str, advice: str) -> str:
    """The one message that refuses the power spectrum of data that are neither 1D nor 2D, the same
    for every geometry without one (``Data._has_spectrum``; transfer document, Part II, §12.6; the
    amendment to decision 2 on #167): ``received`` is the name of the class of the data, for
    display only, and ``advice`` what to do next (golden rule 8)."""
    return (
        f"the data are a {received}, which has no power spectrum in this version of ESTEL: it "
        "computes those of 1D and 2D data only; those of tensor products come later (LF10), and "
        f"those of HEALPix data too (LF24). {advice}"
    )


def build_spectrum_plan_cartesian(
    spatial_shape: tuple[int, ...],
    geometry: type[Data],
    J: int | None,  # noqa: N803 (maths.md notation)
    n_bins: object,
    Jmin: object,  # noqa: N803 (STL's name)
    method: object = "auto",
    pbc: bool = True,
    mask: NDArray[np.bool_] | None = None,
) -> SpectrumEstimatorPlanCartesian:
    """The :class:`SpectrumEstimatorPlanCartesian` of 1D or 2D data of ``spatial_shape`` (maths.md
    §1.9, §2.7), ``geometry`` the Data subclass of the data, which must declare a spectrum
    (``Data._has_spectrum``): the J of the spectrum is ``J``, the J given to the operator, or
    ⌊log₂ N_max⌋ - 1 with N_max half the smallest size, rounded down, when it is ``None``; the
    estimator is ``method``, or with ``"auto"`` the choice of §1.9 from ``pbc`` and the missing
    pixels of ``mask``. The sizes are even or odd, for every estimator (LF61; OP-20, closed).
    Raises a clear error on data without a spectrum (tensor products, LF10; HEALPix, LF24),
    when J_min is not between 0 and J - 2 (OP-93; on an odd size the message says to crop or pad
    to even sizes, since a larger J is then refused by the scattering statistics, OP-8), on a
    number of bins that is not a positive integer (a ``TypeError`` when ``Jmin`` or ``n_bins`` is
    not an integer, a ``ValueError`` when it is out of range), on an unknown ``method``, on ``fft``
    or ``pbc_mask`` with missing pixels, on a bin whose border covers the data (``pbc_mask``,
    ``pbc_nan_mask``), and on a bin without an observed pixel inside its border (``pbc_nan_mask``;
    :func:`check_bins_cartesian`). The errors that the data or the options cause say how to leave
    the spectrum out (``compute_PS=False``, golden rule 8)."""
    if not geometry._has_spectrum:
        raise ValueError(spectrum_only_cartesian(geometry.__name__, "pass compute_PS=False."))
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
                f"(maths.md §1.9, §2.7, OP-93), and the data have an odd size, "
                f"{tuple(spatial_shape)}, "
                "on which the scattering statistics take J = 1 only (M-DATA-2D, M-DATA-1D, OP-8): "
                "with the spectrum, STOperator needs even sizes (OP-97). Pass compute_PS=False, or "
                "crop or pad the data to even sizes, with J ≥ Jmin + 2."
            )
        if int(Jmin) < 0:
            advice = "Use Jmin=0, its default, or more"
        else:
            smaller = ", or a smaller Jmin" if int(Jmin) > 0 else ""
            advice = f"Use J ≥ {int(Jmin) + 2}, on larger data if these do not allow it{smaller}"
        raise ValueError(
            f"Jmin={Jmin} with J = {j_ps}: the power spectrum needs 0 ≤ Jmin ≤ J - 2 (maths.md "
            f"§1.9, §2.7, OP-93). {advice}, or pass compute_PS=False."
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
    plan = SpectrumEstimatorPlanCartesian(
        n_bins=found,
        J=j_ps,
        Jmin=int(Jmin),
        method=estimator,
        spatial_shape=tuple(int(n) for n in spatial_shape),
        n_valid=int(np.prod(spatial_shape)) if mask is None else int((~mask).sum()),
        geometry=geometry,
    )
    if estimator != "fft":
        check_bins_cartesian(estimator, plan.bins(), None if mask is None else ~mask)
    return plan


# ---------------------------------------------------------------------- the filters


class SpectrumEstimatorFiltersCartesian(NamedTuple):
    """The static arrays of the spectrum on the backend, in the operator's dtype, or its complex
    dtype for the table that multiplies the Fourier modes of the band estimators (maths.md §1.9):
    built once by :func:`build_spectrum_filters_cartesian`. A named tuple, so a pytree whose leaves
    are the arrays."""

    modes: Any
    """With ``*half`` the shape of the half plane of the real FFT (``SpectrumBinsCartesian``),
    ``fft``: ``(n_b, n_modes)``, w(m) W_b(m) / Z_b at each mode m of the half plane, flattened.
    Otherwise: ``(n_b, *half)``, √W_b(m), 0 beyond 1/2 cycle per pixel, complex (zero imaginary
    part), so that its product with the Fourier modes of the field casts nothing at each call."""
    pixels: Any
    """The band estimators: ``(n_b, *spatial)``, the weight of each pixel with its prefactor,
    M_b N_pix / (Σ_n M_b · Z_b), or with O in place of (or times) M_b; ``None`` for ``fft``."""
    valid: Any
    """``nan_mask`` and ``pbc_nan_mask`` on data with missing pixels: ``(*spatial,)``, the valid
    pixels (bool); ``None`` otherwise. The denominator of the filling mean, their number, is in
    the plan (``SpectrumEstimatorPlanCartesian.n_valid``)."""
    first: Any
    """``fft``: ``(n_pairs,)`` int32, the channel c₁ of each pair (c₁, c₂) of the spectrum, in
    the order of the chunks of ``"PS"``; ``None`` otherwise."""
    second: Any
    """``fft``: ``(n_pairs,)`` int32, the channel c₂ of each pair, in the same order; ``None``
    otherwise."""
    entries: Any
    """The band estimators: ``(n_pairs,)`` int32, the entry c₁ Nc + c₂ of each pair in the
    flattened Gram matrix ``(Nc, Nc)`` of :func:`estimate_bands_cartesian`, in the same order;
    ``None`` for ``fft``."""
    elements: ElementPixelsCartesian | None = None
    """With one mask per batch element (maths.md M-MASK-BATCH), what depends on the element;
    :attr:`pixels` then holds the border masks M_b alone, ``(n_b, *spatial)``, or is ``None`` for
    ``nan_mask``, which has no border, and :attr:`valid` is ``(Nb, 1, *spatial)``."""


class ElementPixelsCartesian(NamedTuple):
    """The part of the weights of the pixels that depends on the batch element, with one mask per
    element (maths.md M-MASK-BATCH, "The spectrum"): the table M_b O_e N_pix / (Σ M_b O_e · Z_b)
    of one mask, split, so that it does not grow with the bins times the elements."""

    observed: Any
    """O_e, ``(Nb, 1, 1, *spatial)``: 1 at the valid pixels of the element, 0 elsewhere."""
    prefactors: Any
    """N_pix / (Σ_n M_b O_e · Z_b), ``(Nb, n_b, 1, 1)``."""
    n_valid: Any
    """The number of valid pixels of the element, ``(Nb, 1, …)``, one axis per axis of the field:
    the denominator of its filling mean."""


def check_bins_cartesian(
    estimator: str, bins: SpectrumBinsCartesian, valid: NDArray[np.bool_] | None
) -> None:
    """Raise, at construction, when a bin of the band estimator ``estimator`` has no pixel to
    average (maths.md §1.9): its border β_b covers the data, 2 β_b ≥ min(N₁, N₂) or N, so that
    its hard mask M_b is null (``pbc_mask``, ``pbc_nan_mask``; where STL divides 0 by 0), or no
    pixel inside it is observed (``pbc_nan_mask``; where STL raises at ``apply``). ``valid`` is
    the valid pixels, ``None`` without missing pixels. ``nan_mask`` has no border, and its data
    have an observed pixel (``Data`` refuses a mask without one). Each message says how to leave
    the spectrum out; with missing pixels, it names ``nan_mask``, which uses no border. No hard
    mask is built: the borders, and with missing pixels the sides of each mask along each
    axis, suffice."""
    if estimator not in ("pbc_mask", "pbc_nan_mask"):
        return
    missing = valid is not None and not valid.all()
    other = 'spectrum_method="nan_mask", ' if missing else ""
    covered = np.flatnonzero(2 * bins.borders >= min(bins.spatial_shape))
    if covered.size:
        raise ValueError(
            f"spectrum estimator {estimator!r}: the border of bin(s) {covered.tolist()} covers the "
            "whole field, so they have no pixel to average (maths.md §1.9, §2.7): use a larger "
            "field, "
            f"fewer bins (n_bins), {other}or pass compute_PS=False."
        )
    if estimator != "pbc_nan_mask" or valid is None:
        return
    # The observed pixels inside each M_b, from its sides: no (n_b, *spatial) table, which the
    # filters build once. In 2D, the rows summed first, then the columns; in 1D, one sum.
    first, *others = bins.hard_mask_sides()
    observed = np.matmul(first.astype(np.float64), valid.reshape(first.shape[1], -1).astype(float))
    for side in others:
        observed = observed * side
    observed = observed.sum(axis=1)
    empty = np.flatnonzero(observed == 0.0)
    if empty.size:
        raise ValueError(
            f"spectrum estimator {estimator!r}: bin(s) {empty.tolist()} have no observed pixel "
            "inside their border, so there is nothing to average (maths.md §1.9, §2.7): use larger "
            f"data, fewer missing pixels, {other}or pass compute_PS=False."
        )


def static_tables_cartesian(
    estimator: str,
    bins: SpectrumBinsCartesian,
    valid: NDArray[np.bool_] | None,
    per_element: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """The two float tables of :class:`SpectrumEstimatorFiltersCartesian` for ``estimator`` on the
    bins ``bins``, in NumPy float64; ``valid`` is the valid pixels (``None`` without missing
    pixels). The hard masks M_b are built here only, for ``pbc_mask`` and ``pbc_nan_mask``. Every
    bin has a pixel to average: the plan checked it (:func:`check_bins_cartesian`). With
    ``per_element``, one mask per batch element, the second table is the hard masks alone, or
    ``None`` for ``nan_mask`` (:class:`ElementPixelsCartesian`)."""
    modes = bins.mode_windows()  # W_b at each mode of the half plane
    n_bins = int(modes.shape[0])
    if estimator == "fft":
        found = (bins.mode_weights[None] * modes).reshape(n_bins, -1) / bins.norm[:, None]
        return found, None
    if per_element:
        return np.sqrt(modes), bins.hard_masks() if estimator == "pbc_nan_mask" else None
    if estimator in ("pbc_mask", "pbc_nan_mask"):
        weights = bins.hard_masks()
    else:
        weights = np.ones((n_bins, *bins.spatial_shape))
    if estimator in ("nan_mask", "pbc_nan_mask") and valid is not None:
        weights = weights * valid.astype(np.float64)[None]
    totals = weights.reshape(n_bins, -1).sum(axis=1)
    n_pix = float(np.prod(bins.spatial_shape))
    prefactors = n_pix / (totals * bins.norm)
    pixels = weights * prefactors.reshape(-1, *([1] * len(bins.spatial_shape)))
    return np.sqrt(modes), pixels


def _element_pixels_cartesian(
    spectrum: SpectrumEstimatorPlanCartesian,
    valid: NDArray[np.bool_],
    borders: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The three arrays of :class:`ElementPixelsCartesian`, in NumPy float64, from the valid pixels
    of each element, ``valid`` ``(Nb, *spatial)``, and the hard masks ``borders``, ``None`` for
    ``nan_mask``. Every bin of every element has a pixel to average: its own plan checked it."""
    bins = spectrum.bins()
    ndim, n_batch = len(spectrum.spatial_shape), int(valid.shape[0])
    observed = valid.astype(np.float64)
    flat = observed.reshape(n_batch, -1)
    counts = flat.sum(axis=1)
    totals = (
        np.repeat(counts[:, None], spectrum.n_bins, axis=1)
        if borders is None
        else np.matmul(flat, borders.reshape(borders.shape[0], -1).T)
    )
    prefactors = float(np.prod(spectrum.spatial_shape)) / (totals * bins.norm)
    return (
        observed[:, None, None],
        prefactors[:, :, None, None],
        counts.reshape(n_batch, *(1,) * (1 + ndim)),
    )


_COMPLEX: dict[str, DType] = {"float32": "complex64", "float64": "complex128"}
"""The complex dtype of each real dtype of the operator."""


def build_spectrum_filters_cartesian(
    spectrum: SpectrumEstimatorPlanCartesian,
    mask: NDArray[np.bool_] | None,
    pairs: tuple[tuple[int, int], ...],
    n_channels: int,
    backend: Backend,
    dtype: FloatDType,
    device: Any,
) -> SpectrumEstimatorFiltersCartesian:
    """The :class:`SpectrumEstimatorFiltersCartesian` of the plan of the spectrum ``spectrum`` for
    data with the missing pixels ``mask`` (True = missing, or ``None``) and ``n_channels`` channels,
    whose spectrum is that of the channel pairs ``pairs`` (in the order of the chunks of
    ``"PS"``), on ``backend`` in ``dtype`` on ``device``: cast once (reference, §3.1, rules 4
    and 7)."""
    estimator = spectrum.method
    valid = None if mask is None else ~np.asarray(mask, dtype=bool)
    per_element = valid is not None and valid.ndim > len(spectrum.spatial_shape)
    # With one mask per batch element, the tables of the border masks, common to the batch.
    common = None if per_element else valid
    modes, pixels = static_tables_cartesian(estimator, spectrum.bins(), common, per_element)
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

    if per_element and valid is not None:
        elements = _element_pixels_cartesian(spectrum, valid, pixels)
        return SpectrumEstimatorFiltersCartesian(
            modes=complex_(modes),
            pixels=real(pixels),
            valid=backend.asarray(valid[:, None], "bool", device),
            first=None,
            second=None,
            entries=index(first * n_channels + second),
            elements=ElementPixelsCartesian(*(real(a) for a in elements)),
        )
    filling = estimator in ("nan_mask", "pbc_nan_mask") and valid is not None
    if estimator == "fft":
        return SpectrumEstimatorFiltersCartesian(
            modes=real(modes),
            pixels=None,
            valid=None,
            first=index(first),
            second=index(second),
            entries=None,
        )
    return SpectrumEstimatorFiltersCartesian(
        modes=complex_(modes),
        pixels=real(pixels),
        valid=backend.asarray(valid, "bool", device) if filling else None,
        first=None,
        second=None,
        entries=index(first * n_channels + second),
    )


# ---------------------------------------------------------------------- the estimators


def _axes_cartesian(x: Any) -> tuple[int, ...]:
    """The spatial axes of a field ``(Nb, Nc, *spatial)``, counted from the end."""
    return tuple(range(2 - len(x.shape), 0))


def estimate_fft_cartesian(
    backend: Backend, x: Any, filters: SpectrumEstimatorFiltersCartesian
) -> Any:
    """``fft`` (periodic, no missing pixel): ``(Nb, n_pairs, n_b)``, the spectrum of each pair
    (``filters.first``, ``filters.second``) of the field ``x`` ``(Nb, Nc, *spatial)``."""
    xp = backend.xp
    spectrum = xp.fft.rfftn(x, axes=_axes_cartesian(x), norm="ortho")  # (Nb, Nc, *half)
    a = xp.take(spectrum, filters.first, axis=1)
    b = xp.take(spectrum, filters.second, axis=1)
    product = xp.real(a) * xp.real(b) + xp.imag(a) * xp.imag(b)  # Re(a conj(b))
    n_batch, n_pairs = int(product.shape[0]), int(product.shape[1])
    rows = xp.reshape(product, (n_batch, n_pairs, -1))
    return backend.matmul(rows, xp.permute_dims(filters.modes, (1, 0)))


def _bands_cartesian(backend: Backend, x: Any, filters: SpectrumEstimatorFiltersCartesian) -> Any:
    """The band maps f_b of every map: ``(Nb, n_b, Nc, *spatial)``, the bin before the channel, so
    that the Gram product of :func:`estimate_bands_cartesian` needs no copy. The inverse FFT is
    given the spatial sizes of the data: the half plane alone does not tell an odd last size N
    from N - 1 (maths.md §1.9, "Band maps"; LF61)."""
    xp = backend.xp
    axes = _axes_cartesian(x)
    spectrum = xp.fft.rfftn(x, axes=axes, norm="ortho")
    sizes = tuple(int(n) for n in x.shape[2:])
    bands = spectrum[:, None] * filters.modes[:, None]
    return xp.fft.irfftn(bands, s=sizes, axes=axes, norm="ortho")


def _filled_cartesian(
    backend: Backend, x: Any, filters: SpectrumEstimatorFiltersCartesian, n_valid: Any
) -> Any:
    """Each map with its missing pixels set to the mean of its ``n_valid`` valid pixels (maths.md
    §1.9, ``nan_mask``), with ``where``: the values at the missing pixels are never read."""
    xp = backend.xp
    valid = filters.valid
    if valid is None:  # no missing pixel: nothing to fill
        return x
    kept = xp.where(valid, x, xp.zeros_like(x))
    mean = xp.sum(kept, axis=_axes_cartesian(x), keepdims=True) / n_valid
    return xp.where(valid, kept, xp.broadcast_to(mean, x.shape))


def estimate_bands_cartesian(
    backend: Backend, x: Any, filters: SpectrumEstimatorFiltersCartesian, n_valid: int
) -> Any:
    """``pbc_mask``, ``nan_mask`` and ``pbc_nan_mask``, told apart by their filters (the
    weights of the pixels, the valid pixels) and the plan's ``n_valid``: ``(Nb, n_pairs, n_b)``,
    Σ_n P_b(n) f_{b,c₁}(n) f_{b,c₂}(n) for each pair (``filters.entries``), P_b the weights of
    the pixels (``filters.pixels``). With missing pixels (``filters.valid``), each map is first
    filled with the mean of its ``n_valid`` valid pixels. In the Gram form, as the second layer
    (reference, §10.5.3): per batch element and bin, one matrix product of the weighted band maps
    of every channel with the band maps, ``(Nc, Nc)``, then the entries of the pairs; no copy of
    the band maps per pair. With one mask per batch element (maths.md M-MASK-BATCH), the weights
    are those of the filters times the observed pixels and the prefactors of each element."""
    xp = backend.xp
    elements = filters.elements
    count = n_valid if elements is None else elements.n_valid
    x = _filled_cartesian(backend, x, filters, count)
    n_batch, n_channels = int(x.shape[0]), int(x.shape[1])
    n_bins = int(filters.modes.shape[0])
    bands = _bands_cartesian(backend, x, filters)  # (Nb, n_b, Nc, *spatial)
    kept = bands if filters.pixels is None else bands * filters.pixels[:, None]
    if elements is not None:
        kept = kept * elements.observed
    weighted = xp.reshape(kept, (n_batch, n_bins, n_channels, -1))
    rows = xp.reshape(bands, (n_batch, n_bins, n_channels, -1))
    gram = backend.matmul(weighted, xp.permute_dims(rows, (0, 1, 3, 2)))  # (Nb, n_b, Nc, Nc)
    if elements is not None:
        gram = gram * elements.prefactors
    found = xp.take(xp.reshape(gram, (n_batch, n_bins, -1)), filters.entries, axis=2)
    return xp.permute_dims(found, (0, 2, 1))  # (Nb, n_pairs, n_b)


def spectrum_floats_cartesian(
    backend: Backend,
    x: Any,
    spectrum: SpectrumEstimatorPlanCartesian,
    filters: SpectrumEstimatorFiltersCartesian,
) -> Any:
    """The floats of the family ``"PS"`` in a buffer, ``(Nb, n_pairs · n_b)``: the spectrum of
    each channel pair of the filters, in this order (that of the chunks of ``"PS"`` in the
    layout), each followed by its n_b bins, one float each. ``x`` is the field
    ``(Nb, Nc, *spatial)``, its missing pixels never read; ``spectrum`` is the plan of the
    spectrum: its estimator and the denominator of the filling mean."""
    if spectrum.method == "fft":
        found = estimate_fft_cartesian(backend, x, filters)
    else:
        found = estimate_bands_cartesian(backend, x, filters, spectrum.n_valid)
    return backend.xp.reshape(found, (int(found.shape[0]), -1))
