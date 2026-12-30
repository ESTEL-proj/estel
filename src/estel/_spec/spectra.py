# AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval.
"""The oracle of the power spectrum: sections 1.9 (2D, M-PS-2D), 1.19 (2D and 1D, M-PS-FREQ) and
2.7 (1D, M-PS-1D) of ``docs/maths.md``.

A second implementation of the mathematics, written to be read against ``docs/maths.md`` rather
than to be fast (reference, §4.2): float64, NumPy and the standard library only, nothing from the
rest of ``estel``, nothing shared with the library or with STL. The loops over bins, radial
frequencies, radii and channel pairs are explicit, as the formulas are written; only the sums
over pixels and Fourier modes are NumPy operations.

**Conventions.**

- Every frequency is in mode units (§1.9): a Fourier mode is the vector of integers
  **k** = (k₁, k₂), its radial frequency the integer k = round(|**k**|), and the radial
  frequencies run from 0 to N_max = ⌊min(N₁, N₂)/2⌋. STL's frequencies in cycles per pixel are
  k / (2 N_max).
- The transforms use the **full complex plane** (``np.fft.fft2``, ``np.fft.ifft2``, orthonormal),
  not the half plane of the real FFT that STL and the library use: for a real field the full
  plane holds every mode of the half plane with its weight w_**k** (2, or 1 on the zero and Nyquist
  columns), so the sums are those of §1.9.
- Arrays are ``(Nb, Nc, N1, N2)``, real, NaN at the missing pixels; the spectrum is
  ``(Nb, Nc, Nc, n_b)``, complex with a null imaginary part, NaN where no pair is computed
  (c₁ > c₂, or a pair that ``cross_matrix`` leaves out; M-CHAN).
- Sizes are even or odd (OP-20, closed by LF61): on the full plane an odd size needs nothing of
  its own, since N_k counts the modes of the full plane and the band maps have the shape of the
  data. ``pbc`` is a boolean (OP-4).

The spectrum within the scattering statistics (its reference, its normalisation and its place in
the flattened vectors) is in ``cartesian`` (``spec_apply``, which calls
``spec_spectra_frequency_2d`` on 2D data and ``spec_spectra_frequency_1d`` on 1D data) and
``common`` (``spec_reference``, ``spec_normalize``, ``spec_flatten``).

**1D data and tensor products** (LF10), after the 2D functions: the spectrum of 1D data, M-PS-1D
(``spec_spectrum_bins_1d``, ``spec_borders_1d``, ``spec_spectra_1d``), as it was before LF49; and
that of tensor products, M-PS-TENSORPROD (``spec_spectrum_bins_tensor_prod``,
``spec_lowpass_window_tensor_prod``, ``spec_spectrum_method_tensor_prod``,
``spec_spectra_tensor_prod``), with the frequencies of M-PS-2D and M-PS-1D in the blocks, as LF10
first defined it: the library never computed it so, and nothing in the reference path calls it but
``spec_spectrum_method_tensor_prod``.

**The physical frequency of each mode** (LF49), last: M-PS-FREQ (§1.19), the spectrum of 2D and 1D
data that the library computes (``spec_mode_frequencies_2d``, ``spec_spectrum_bins_frequency_2d``,
``spec_spectra_frequency_2d``; ``spec_spectrum_bins_frequency_1d``, ``spec_spectra_frequency_1d``).
Its frequencies are in cycles per pixel. The 2D functions of M-PS-2D, the rule of 1.0.0 and of STL,
stay beside them, compared with STL's fixtures, and so do the 1D functions of M-PS-1D, which give
the same values on an even size. Then its tensor products
(``spec_lowpass_window_frequency_tensor_prod``, ``spec_spectrum_bins_frequency_tensor_prod``,
``spec_spectra_frequency_tensor_prod``), those of the library too (M-PS-TENSORPROD, §3.13), which
``tensor_prod.spec_apply_tensor_prod`` calls; for a product of one 1D block the last one gives the
spectrum of ``spec_spectra_frequency_1d``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .common import _channel_pairs

Array = NDArray[Any]

METHODS_2D = ("fft", "pbc_mask", "nan_mask", "pbc_nan_mask")
"""The four estimators of §1.9, in the order of the fixtures of T4.3."""
ENERGY_FRACTION_2D = 0.60
"""The fraction of the energy of g_b within the border β_b (§1.9; OP-21: not an option)."""


# ---------------------------------------------------------------------- the Bessel function J₀


def spec_bessel_j0(x: Any) -> Array:
    """The Bessel function of the first kind of order 0, element by element, in float64.
    Implements the Bessel function J₀ that the border of M-PS-2D needs.

    From Bessel's integral ``J₀(x) = (1/2π) ∫₀^{2π} cos(x sin θ) dθ``, by the trapezoidal rule on
    M equally spaced points, which is exact for a periodic integrand up to its aliases:
    ``(1/M) Σ_m cos(x sin(2πm/M)) = J₀(x) + 2 Σ_{q≥1} J_{qM}(x)`` for even M. With
    M ≥ |x| + 20 |x|^(1/3) + 32, the first alias, 2 J_M(x), is far below 1e-15 (J_nu(x) decays
    faster than exponentially once nu - x exceeds a few x^(1/3)). The rounding of each term,
    that of θ_m = 2πm/M included, averages out over the M terms. Measured against references
    summed with 40 significant digits: an absolute error of at most 8.1e-15 on a grid of 20 001
    points over [0, 256 π], and of 7.0e-15 on every argument π rho k / N_max of the borders at
    N = 512. The 1e-12 that §1.9 requires on [0, π N_max] holds with a margin of about 100.
    """
    x = np.abs(np.asarray(x, dtype=np.float64))
    largest = float(x.max()) if x.size else 0.0
    n_points = 2 * math.ceil((largest + 20.0 * largest ** (1.0 / 3.0) + 32.0) / 2.0)
    total = np.zeros_like(x)
    for m in range(n_points):
        total = total + np.cos(x * math.sin(2.0 * math.pi * m / n_points))
    out: Array = total / n_points
    return out


# ---------------------------------------------------------------------- frequencies and bins


def _check_shape_2d(spatial_shape: tuple[int, ...]) -> tuple[int, int]:
    if len(spatial_shape) != 2:
        raise ValueError(
            f"the spatial shape {spatial_shape} is not 2D: the power spectrum is defined on 2D "
            "data only (M-PS-2D); pass (N1, N2)."
        )
    n1, n2 = (int(n) for n in spatial_shape)
    return n1, n2


def _radial_index_2d(n1: int, n2: int) -> NDArray[np.int64]:
    """``(N1, N2)``: the radial frequency k = round(|**k**|) of each mode of the full plane, in the
    layout of ``np.fft.fft2`` (k₁ = 0, 1, …, ⌈N₁/2⌉ - 1, -⌊N₁/2⌋, …, -1, and likewise k₂; an odd
    size has no Nyquist mode). No tie occurs: a sum of two squares of integers is never the square
    of a half-integer."""
    k1 = np.rint(np.fft.fftfreq(n1) * n1)
    k2 = np.rint(np.fft.fftfreq(n2) * n2)
    out: NDArray[np.int64] = np.rint(np.hypot(k1[:, None], k2[None, :])).astype(np.int64)
    return out


def spec_spectrum_bins_2d(
    spatial_shape: tuple[int, ...],
    J: int | None = None,  # noqa: N803 (maths.md notation)
    Jmin: int = 0,  # noqa: N803
    n_bins: int | None = None,
) -> dict[str, Any]:
    """The bins of the spectrum of data of ``spatial_shape`` = (N1, N2), even or odd. Implements
    M-PS-2D ("Frequencies and bins", and the border β_b of ``pbc_mask``).

    ``J`` is the J of the operator, by default ⌊log₂ N_max⌋ - 1; ``Jmin`` is J_min, with
    0 ≤ J_min ≤ J - 2; ``n_bins`` is n_b, by default max(4, round(3 (J - 1 - J_min))). In mode
    units: k_min = N_max / (√2 2^(J - 1)), k_max = N_max / (√2 2^J_min); the edges e_0 … e_{n_b}
    evenly spaced in ln k from ln k_min to ln k_max; ln c_b = (e_b + e_{b+1}) / 2 and
    Δ = e_{b+1} - e_b; W_b(k) = exp(-(ln k - ln c_b)² / (2Δ²)) for k ≥ 1, W_b(0) = 0;
    N_k the number of modes of the full plane with round(|**k**|) = k; Z_b = Σ_k N_k W_b(k).

    Returns ``J``, ``Jmin``, ``n_bins``, ``N_max``, ``k_min``, ``k_max``, ``radial_k`` (the
    integers 0 … N_max), ``n_modes`` (N_k), ``centers`` (c_b), ``windows`` (W_b(k),
    ``(n_b, N_max + 1)``), ``norm`` (Z_b) and ``borders`` (β_b in pixels, ``spec_borders_2d``).
    """
    n1, n2 = _check_shape_2d(spatial_shape)
    n_max = min(n1, n2) // 2
    j_ps = math.floor(math.log2(n_max)) - 1 if J is None else int(J)
    if not 0 <= Jmin <= j_ps - 2:
        raise ValueError(
            f"J={j_ps}, J_min={Jmin}: the spectrum requires 0 <= J_min <= J - 2 "
            "(M-PS-2D, OP-93); pass a smaller Jmin, a larger J, or use a larger image."
        )
    k_min = n_max / (math.sqrt(2.0) * 2.0 ** (j_ps - 1))
    k_max = n_max / (math.sqrt(2.0) * 2.0**Jmin)
    # log₂(k_max / k_min) = J - 1 - J_min exactly (§1.9, "Number of bins").
    n_b = max(4, round(3 * (j_ps - 1 - Jmin))) if n_bins is None else int(n_bins)
    if n_b < 1:
        raise ValueError(f"n_bins={n_bins!r}: pass a positive number of bins (M-PS-2D).")

    edges = np.linspace(math.log(k_min), math.log(k_max), n_b + 1)
    radial_k = np.arange(n_max + 1)
    index = _radial_index_2d(n1, n2)
    n_modes = np.array([np.count_nonzero(index == k) for k in radial_k], dtype=np.float64)

    centers = np.zeros(n_b)
    windows = np.zeros((n_b, n_max + 1))
    norm = np.zeros(n_b)
    for b in range(n_b):
        log_center = (edges[b] + edges[b + 1]) / 2.0
        delta = edges[b + 1] - edges[b]
        centers[b] = math.exp(log_center)
        for k in range(1, n_max + 1):
            windows[b, k] = math.exp(-((math.log(k) - log_center) ** 2) / (2.0 * delta**2))
        norm[b] = sum(n_modes[k] * windows[b, k] for k in range(n_max + 1))

    return {
        "J": j_ps,
        "Jmin": Jmin,
        "n_bins": n_b,
        "N_max": n_max,
        "k_min": k_min,
        "k_max": k_max,
        "radial_k": radial_k,
        "n_modes": n_modes,
        "centers": centers,
        "windows": windows,
        "norm": norm,
        "borders": spec_borders_2d(windows),
    }


def spec_borders_2d(windows: Array) -> NDArray[np.int64]:
    """β_b, the border in pixels of each bin, from its window W_b(k), ``(n_b, N_max + 1)``.
    Implements M-PS-2D (the border of ``pbc_mask``).

    g_b(rho) = π / (2 N_max²) Σ_{k=0}^{N_max} W_b(k) k J₀(π rho k / N_max) at the integer
    radii rho = 0 … N_max; Q_b(rho) = ∫₀^rho 2π rho' g_b(rho')² drho' by the cumulative
    trapezoidal rule on those radii, Q_b(0) = 0; β_b is the smallest rho with
    Q_b(rho) ≥ 0.60 Q_b(N_max), and 0 when Q_b(N_max) = 0. The window is W_b, not the √W_b of
    the band maps (OP-96).
    """
    n_bins, n_k = windows.shape
    n_max = n_k - 1
    radii = np.arange(n_max + 1, dtype=np.float64)
    ks = np.arange(n_max + 1, dtype=np.float64)
    bessel = spec_bessel_j0(math.pi * radii[:, None] * ks[None, :] / n_max)  # [rho, k]
    borders = np.zeros(n_bins, dtype=np.int64)
    for b in range(n_bins):
        g = np.zeros(n_max + 1)
        for rho in range(n_max + 1):
            g[rho] = (
                math.pi
                / (2.0 * n_max**2)
                * sum(windows[b, k] * k * bessel[rho, k] for k in range(n_max + 1))
            )
        energy = 2.0 * math.pi * radii * g**2
        cumulative = np.zeros(n_max + 1)
        for rho in range(1, n_max + 1):
            cumulative[rho] = cumulative[rho - 1] + 0.5 * (energy[rho - 1] + energy[rho])
        if cumulative[n_max] == 0.0:
            continue
        borders[b] = next(
            rho
            for rho in range(n_max + 1)
            if cumulative[rho] >= ENERGY_FRACTION_2D * cumulative[n_max]
        )
    return borders


# ---------------------------------------------------------------------- choice of estimator


def spec_spectrum_method_2d(has_nan: bool, pbc: bool, method: str = "auto") -> str:
    """The estimator of the spectrum. Implements M-PS-2D ("Choice of estimator").

    With ``method="auto"``: ``pbc_nan_mask`` for data with NaN and ``pbc=False``, ``nan_mask``
    for data with NaN otherwise, ``pbc_mask`` for data without NaN and ``pbc=False``, ``fft``
    otherwise. Any other ``method`` is one of the four estimators, and is returned as given.
    """
    if not isinstance(pbc, bool | np.bool_):
        raise ValueError(f"pbc={pbc!r}: pass True or False (M-DATA-2D, OP-4).")
    if method == "auto":
        if has_nan:
            return "nan_mask" if pbc else "pbc_nan_mask"
        return "fft" if pbc else "pbc_mask"
    if method not in METHODS_2D:
        raise ValueError(f'method={method!r}: pass "auto" or one of {METHODS_2D} (M-PS-2D).')
    return method


# ---------------------------------------------------------------------- estimators


def _promote_2d(array: Any) -> Array:
    x = np.asarray(array)
    if np.iscomplexobj(x):
        raise ValueError("the data must be real (M-DATA-2D); pass a real array.")
    if not 2 <= x.ndim <= 4:
        raise ValueError(
            f"the array has {x.ndim} axes; pass (N1, N2), (Nc, N1, N2) or (Nb, Nc, N1, N2)."
        )
    out: Array = np.array(x, dtype=np.float64).reshape((1,) * (4 - x.ndim) + x.shape)
    return out


def _hard_mask_2d(n1: int, n2: int, border: int) -> Array:
    """M_b, the hard border mask: 1 where β ≤ n₁ < N₁ - β and β ≤ n₂ < N₂ - β, 0 elsewhere."""
    rows = (np.arange(n1) >= border) & (np.arange(n1) < n1 - border)
    cols = (np.arange(n2) >= border) & (np.arange(n2) < n2 - border)
    out: Array = (rows[:, None] & cols[None, :]).astype(np.float64)
    return out


def spec_spectra_2d(
    array: Any,
    pbc: bool,
    J: int | None = None,  # noqa: N803 (maths.md notation)
    Jmin: int = 0,  # noqa: N803
    n_bins: int | None = None,
    method: str = "auto",
    cross_matrix: Any = None,
) -> dict[str, Any]:
    """The power spectrum of ``array``, ``(Nb, Nc, Nc, n_b)``. Implements M-PS-2D.

    ``array`` is ``(N1, N2)``, ``(Nc, N1, N2)`` or ``(Nb, Nc, N1, N2)``, real, NaN at its missing
    pixels; ``J``, ``Jmin`` and ``n_bins`` set the bins (``spec_spectrum_bins_2d``), ``method`` the
    estimator (``spec_spectrum_method_2d``), ``cross_matrix`` the pairs c1 ≤ c2 (every pair by
    default, OP-94; a channel in no pair raises, M-CHAN). With x̂ = FFT2(x) / √(N1 N2) on the
    full plane and N_pix = N1 N2:

    - ``fft``: P(k) = (1/N_k) Σ_{round(|**k**|)=k} Re(x̂_{c1}(**k**) conj(x̂_{c2}(**k**))), then
      PS_b = Σ_k N_k W_b(k) P(k) / Z_b;
    - the band maps f_b = IFFT2(x̂ √W_b(round(|**k**|))), √W_b = 0 beyond N_max, orthonormal, of
      the shape (N1, N2) of the data, even or odd; their real part (the imaginary part is
      rounding);
    - ``pbc_mask``: PS_b = N_pix / Σ_n M_b[n] · (1/Z_b) Σ_n M_b[n] f_{b,c1}[n] f_{b,c2}[n], M_b
      the hard mask of border β_b;
    - ``nan_mask``: each map has its missing pixels filled with the mean of its valid pixels,
      then is band-filtered; O is the pixels valid in every batch element and channel, and
      PS_b = N_pix / N_obs · (1/Z_b) Σ_{n∈O} f_{b,c1}[n] f_{b,c2}[n];
    - ``pbc_nan_mask``: as ``pbc_mask``, with M_b O in place of M_b, after the same filling.

    Data with missing pixels given to ``fft`` or ``pbc_mask``, no observed pixel for ``nan_mask``
    or ``pbc_nan_mask``, a bin whose border β_b covers the whole image (M_b null everywhere) for
    ``pbc_mask`` or ``pbc_nan_mask``, and a bin whose M_b O is null everywhere for
    ``pbc_nan_mask`` raise a ``ValueError``.

    Only the real part of the cross spectra is computed (OP-19). Returns ``PS``, ``method`` (the
    estimator used) and ``bins`` (the result of ``spec_spectrum_bins_2d``).
    """
    x = _promote_2d(array)
    nb, nc, n1, n2 = x.shape
    bins = spec_spectrum_bins_2d((n1, n2), J, Jmin, n_bins)
    missing = np.isnan(x)
    chosen = spec_spectrum_method_2d(bool(missing.any()), pbc, method)
    if chosen in ("fft", "pbc_mask") and missing.any():
        raise ValueError(
            f"the data have missing pixels, which the estimator {chosen!r} does not accept "
            '(M-PS-2D); use "nan_mask" or "pbc_nan_mask", or "auto".'
        )
    pairs = _channel_pairs(cross_matrix, nc)
    n_max, n_b = bins["N_max"], bins["n_bins"]
    windows, norm, n_modes = bins["windows"], bins["norm"], bins["n_modes"]
    index = _radial_index_2d(n1, n2)
    n_pix = n1 * n2

    # The observed pixels O, valid in every batch element and channel; then each map with its
    # missing pixels filled with the mean of its valid pixels (nan_mask and pbc_nan_mask). With
    # some observed pixel, every map has a valid pixel.
    observed: Array = np.asarray(~missing.any(axis=(0, 1)), dtype=np.float64)
    if chosen in ("nan_mask", "pbc_nan_mask") and not observed.any():
        raise ValueError(
            "no pixel is valid in every batch element and channel: the estimator "
            f"{chosen!r} has nothing to average (M-PS-2D); give data with common valid pixels."
        )
    filled = np.array(x)
    for batch in range(nb):
        for c in range(nc):
            valid = ~missing[batch, c]
            if (~valid).any():
                filled[batch, c] = np.where(valid, x[batch, c], x[batch, c][valid].mean())

    x_hat = np.fft.fft2(filled, norm="ortho")  # (Nb, Nc, N1, N2), complex
    ps = np.full((nb, nc, nc, n_b), np.nan, dtype=np.complex128)

    if chosen == "fft":
        for c1 in range(nc):
            for c2 in range(c1, nc):
                if not pairs[c1, c2]:
                    continue
                product = (x_hat[:, c1] * np.conj(x_hat[:, c2])).real  # (Nb, N1, N2)
                radial = np.zeros((nb, n_max + 1))
                for k in range(n_max + 1):
                    radial[:, k] = product[:, index == k].sum(axis=-1) / n_modes[k]
                for b in range(n_b):
                    total = sum(n_modes[k] * windows[b, k] * radial[:, k] for k in range(n_max + 1))
                    ps[:, c1, c2, b] = total / norm[b]
        return {"PS": ps, "method": chosen, "bins": bins}

    # Every border first: a bin whose border β_b covers the whole image has a null hard mask
    # M_b, and nothing to average (P4-06), whatever the missing pixels.
    if chosen in ("pbc_mask", "pbc_nan_mask"):
        for b in range(n_b):
            if not _hard_mask_2d(n1, n2, int(bins["borders"][b])).any():
                raise ValueError(
                    f"bin {b}: its border of {bins['borders'][b]} pixels covers the whole image, "
                    f"so the estimator {chosen!r} has nothing to average (M-PS-2D); use a larger "
                    "image or fewer bins."
                )
    for b in range(n_b):
        root = np.zeros((n1, n2))
        for k in range(n_max + 1):
            root = np.where(index == k, math.sqrt(windows[b, k]), root)
        band = np.fft.ifft2(x_hat * root, norm="ortho").real  # f_b, (Nb, Nc, N1, N2)
        weight: Array
        if chosen == "pbc_mask":
            weight = _hard_mask_2d(n1, n2, int(bins["borders"][b]))
        elif chosen == "nan_mask":
            weight = observed
        else:  # pbc_nan_mask
            weight = _hard_mask_2d(n1, n2, int(bins["borders"][b])) * observed
        if chosen == "pbc_nan_mask" and not weight.any():
            raise ValueError(
                f"bin {b}: no observed pixel lies inside its border of {bins['borders'][b]} "
                f"pixels, so the estimator {chosen!r} has nothing to average (M-PS-2D); use "
                "larger data or fewer missing pixels."
            )
        for c1 in range(nc):
            for c2 in range(c1, nc):
                if not pairs[c1, c2]:
                    continue
                total = (weight * band[:, c1] * band[:, c2]).sum(axis=(-2, -1))
                ps[:, c1, c2, b] = n_pix / weight.sum() * total / norm[b]
    return {"PS": ps, "method": chosen, "bins": bins}


# ====================================================================== 1D data (M-PS-1D)


def _check_shape_1d(spatial_shape: tuple[int, ...]) -> int:
    if len(spatial_shape) != 1:
        raise ValueError(
            f"the spatial shape {spatial_shape} is not 1D (M-PS-1D); pass (N,), or use "
            "spec_spectrum_bins_2d or spec_spectrum_bins_tensor_prod."
        )
    n = int(spatial_shape[0])
    if n < 2:
        raise ValueError(f"N={n}: the spectrum needs at least 2 pixels (M-PS-1D); pass more.")
    return n


def _radial_index_1d(n: int) -> NDArray[np.int64]:
    """``(N,)``: the radial frequency k = |k₁| of each mode, in the layout of ``np.fft.fft``
    (k₁ = 0, 1, …, ⌈N/2⌉ - 1, -⌊N/2⌋, …, -1; an odd size has no Nyquist mode)."""
    out: NDArray[np.int64] = np.abs(np.rint(np.fft.fftfreq(n) * n)).astype(np.int64)
    return out


def spec_spectrum_bins_1d(
    spatial_shape: tuple[int, ...],
    J: int | None = None,  # noqa: N803 (maths.md notation)
    Jmin: int = 0,  # noqa: N803
    n_bins: int | None = None,
) -> dict[str, Any]:
    """The bins of the spectrum of 1D data of ``spatial_shape`` = (N,), even or odd. Implements
    M-PS-1D ("Fourier modes and radial frequencies", "Range", "Number of bins, windows", "Bin
    normalisation", and the border β_b of ``pbc_mask``).

    A mode is the integer k₁, its radial frequency k = |k₁|, from 0 to N_max = ⌊N/2⌋. ``J`` is the
    J of the operator, by default ⌊log₂ N_max⌋ - 1 = ⌊log₂ N⌋ - 2; ``Jmin`` is J_min, with
    0 ≤ J_min ≤ J - 2; ``n_bins`` is n_b, by default max(4, round(3 (J - 1 - J_min))). The range,
    the edges, the centres and the windows are those of M-PS-2D, read with this N_max:
    k_min = N_max / (√2 2^(J - 1)), k_max = N_max / (√2 2^J_min),
    W_b(k) = exp(-(ln k - ln c_b)² / (2Δ²)) for k ≥ 1, W_b(0) = 0. N_k is the number of modes
    with |k₁| = k: 1 for k = 0 and for the Nyquist mode of an even N, 2 otherwise;
    Z_b = Σ_k N_k W_b(k).

    Returns the keys of ``spec_spectrum_bins_2d``: ``J``, ``Jmin``, ``n_bins``, ``N_max``,
    ``k_min``, ``k_max``, ``radial_k``, ``n_modes``, ``centers``, ``windows``
    (``(n_b, N_max + 1)``), ``norm`` and ``borders`` (β_b in pixels, ``spec_borders_1d``).
    """
    n = _check_shape_1d(spatial_shape)
    n_max = n // 2
    j_ps = math.floor(math.log2(n_max)) - 1 if J is None else int(J)
    if not 0 <= Jmin <= j_ps - 2:
        raise ValueError(
            f"J={j_ps}, J_min={Jmin}: the spectrum requires 0 <= J_min <= J - 2 "
            "(M-PS-1D, OP-93); pass a smaller Jmin, a larger J, or use longer data."
        )
    k_min = n_max / (math.sqrt(2.0) * 2.0 ** (j_ps - 1))
    k_max = n_max / (math.sqrt(2.0) * 2.0**Jmin)
    n_b = max(4, round(3 * (j_ps - 1 - Jmin))) if n_bins is None else int(n_bins)
    if n_b < 1:
        raise ValueError(f"n_bins={n_bins!r}: pass a positive number of bins (M-PS-1D).")

    edges = np.linspace(math.log(k_min), math.log(k_max), n_b + 1)
    radial_k = np.arange(n_max + 1)
    index = _radial_index_1d(n)
    n_modes = np.array([np.count_nonzero(index == k) for k in radial_k], dtype=np.float64)

    centers = np.zeros(n_b)
    windows = np.zeros((n_b, n_max + 1))
    norm = np.zeros(n_b)
    for b in range(n_b):
        log_center = (edges[b] + edges[b + 1]) / 2.0
        delta = edges[b + 1] - edges[b]
        centers[b] = math.exp(log_center)
        for k in range(1, n_max + 1):
            windows[b, k] = math.exp(-((math.log(k) - log_center) ** 2) / (2.0 * delta**2))
        norm[b] = sum(n_modes[k] * windows[b, k] for k in range(n_max + 1))

    return {
        "J": j_ps,
        "Jmin": Jmin,
        "n_bins": n_b,
        "N_max": n_max,
        "k_min": k_min,
        "k_max": k_max,
        "radial_k": radial_k,
        "n_modes": n_modes,
        "centers": centers,
        "windows": windows,
        "norm": norm,
        "borders": spec_borders_1d(windows),
    }


def spec_borders_1d(windows: Array) -> NDArray[np.int64]:
    """β_b, the border in pixels of each bin of a 1D axis, from its window W_b(k),
    ``(n_b, N_max + 1)``. Implements M-PS-1D (the border of ``pbc_mask``).

    g_b(rho) = 1 / (2 N_max) Σ_{k=0}^{N_max} nu_k W_b(k) cos(π rho k / N_max) at the integer radii
    rho = 0 … N_max, with nu_k = 1 for k = 0 and k = N_max and 2 otherwise: the inverse discrete
    Fourier transform of the window on a periodic axis of 2 N_max pixels, where the 2D border has a
    Hankel transform. Q_b(rho) = ∫₀^rho 2 g_b(rho')² drho' by the cumulative trapezoidal rule on
    those radii, Q_b(0) = 0; β_b is the smallest rho with Q_b(rho) ≥ 0.60 Q_b(N_max), and 0 when
    Q_b(N_max) = 0. The window is W_b, not the √W_b of the band maps (OP-96).
    """
    n_bins, n_k = windows.shape
    n_max = n_k - 1
    borders = np.zeros(n_bins, dtype=np.int64)
    for b in range(n_bins):
        g = np.zeros(n_max + 1)
        for rho in range(n_max + 1):
            g[rho] = sum(
                (1.0 if k in (0, n_max) else 2.0)
                * windows[b, k]
                * math.cos(math.pi * rho * k / n_max)
                for k in range(n_max + 1)
            ) / (2.0 * n_max)
        energy = 2.0 * g**2
        cumulative = np.zeros(n_max + 1)
        for rho in range(1, n_max + 1):
            cumulative[rho] = cumulative[rho - 1] + 0.5 * (energy[rho - 1] + energy[rho])
        if cumulative[n_max] == 0.0:
            continue
        borders[b] = next(
            rho
            for rho in range(n_max + 1)
            if cumulative[rho] >= ENERGY_FRACTION_2D * cumulative[n_max]
        )
    return borders


def _promote_1d(array: Any) -> Array:
    x = np.asarray(array)
    if np.iscomplexobj(x):
        raise ValueError("the data must be real (M-DATA-1D); pass a real array.")
    if not 1 <= x.ndim <= 3:
        raise ValueError(f"the array has {x.ndim} axes; pass (N,), (Nc, N) or (Nb, Nc, N).")
    out: Array = np.array(x, dtype=np.float64).reshape((1,) * (3 - x.ndim) + x.shape)
    return out


def _hard_mask_1d(n: int, border: int) -> Array:
    """M_b, the hard border mask of a 1D axis: 1 where β ≤ n < N - β, 0 elsewhere."""
    out: Array = ((np.arange(n) >= border) & (np.arange(n) < n - border)).astype(np.float64)
    return out


def spec_spectra_1d(
    array: Any,
    pbc: bool,
    J: int | None = None,  # noqa: N803 (maths.md notation)
    Jmin: int = 0,  # noqa: N803
    n_bins: int | None = None,
    method: str = "auto",
    cross_matrix: Any = None,
) -> dict[str, Any]:
    """The power spectrum of 1D data, ``(Nb, Nc, Nc, n_b)``. Implements M-PS-1D.

    ``array`` is ``(N,)``, ``(Nc, N)`` or ``(Nb, Nc, N)``, real, NaN at its missing pixels; the
    other arguments are those of ``spec_spectra_2d``, with the bins of ``spec_spectrum_bins_1d``
    and the choice of estimator of M-PS-2D (``spec_spectrum_method_2d``). With x̂ = FFT(x) / √N on
    the full axis and N_pix = N, the four estimators are those of M-PS-2D with one axis:

    - ``fft``: P(k) = (1/N_k) Σ_{|k₁|=k} Re(x̂_{c1}(k₁) conj(x̂_{c2}(k₁))), then
      PS_b = Σ_k N_k W_b(k) P(k) / Z_b;
    - the band maps f_b = IFFT(x̂ √W_b(|k₁|)), orthonormal, of the size N of the data;
    - ``pbc_mask``: PS_b = N_pix / Σ_n M_b[n] · (1/Z_b) Σ_n M_b[n] f_{b,c1}[n] f_{b,c2}[n], M_b
      the hard mask of border β_b, 1 where β_b ≤ n < N - β_b;
    - ``nan_mask``: each map filled with the mean of its valid pixels, O the pixels valid in
      every batch element and channel, PS_b = N_pix / N_obs · (1/Z_b) Σ_{n∈O} f_{b,c1} f_{b,c2};
    - ``pbc_nan_mask``: as ``pbc_mask``, with M_b O in place of M_b, after the same filling.

    The same cases as in ``spec_spectra_2d`` raise a ``ValueError``. Returns ``PS``, ``method``
    and ``bins`` (the result of ``spec_spectrum_bins_1d``).
    """
    x = _promote_1d(array)
    nb, nc, n = x.shape
    if not isinstance(pbc, bool | np.bool_):
        raise ValueError(f"pbc={pbc!r}: pass True or False (M-DATA-1D, OP-4).")
    bins = spec_spectrum_bins_1d((n,), J, Jmin, n_bins)
    missing = np.isnan(x)
    chosen = spec_spectrum_method_2d(bool(missing.any()), pbc, method)
    if chosen in ("fft", "pbc_mask") and missing.any():
        raise ValueError(
            f"the data have missing pixels, which the estimator {chosen!r} does not accept "
            '(M-PS-1D); use "nan_mask" or "pbc_nan_mask", or "auto".'
        )
    pairs = _channel_pairs(cross_matrix, nc)
    n_max, n_b = bins["N_max"], bins["n_bins"]
    windows, norm, n_modes = bins["windows"], bins["norm"], bins["n_modes"]
    index = _radial_index_1d(n)

    observed: Array = np.asarray(~missing.any(axis=(0, 1)), dtype=np.float64)
    if chosen in ("nan_mask", "pbc_nan_mask") and not observed.any():
        raise ValueError(
            "no pixel is valid in every batch element and channel: the estimator "
            f"{chosen!r} has nothing to average (M-PS-1D); give data with common valid pixels."
        )
    filled = np.array(x)
    for batch in range(nb):
        for c in range(nc):
            valid = ~missing[batch, c]
            if (~valid).any():
                filled[batch, c] = np.where(valid, x[batch, c], x[batch, c][valid].mean())

    x_hat = np.fft.fft(filled, norm="ortho")  # (Nb, Nc, N), complex
    ps = np.full((nb, nc, nc, n_b), np.nan, dtype=np.complex128)

    if chosen == "fft":
        for c1 in range(nc):
            for c2 in range(c1, nc):
                if not pairs[c1, c2]:
                    continue
                product = (x_hat[:, c1] * np.conj(x_hat[:, c2])).real  # (Nb, N)
                radial = np.zeros((nb, n_max + 1))
                for k in range(n_max + 1):
                    radial[:, k] = product[:, index == k].sum(axis=-1) / n_modes[k]
                for b in range(n_b):
                    total = sum(n_modes[k] * windows[b, k] * radial[:, k] for k in range(n_max + 1))
                    ps[:, c1, c2, b] = total / norm[b]
        return {"PS": ps, "method": chosen, "bins": bins}

    if chosen in ("pbc_mask", "pbc_nan_mask"):
        for b in range(n_b):
            if not _hard_mask_1d(n, int(bins["borders"][b])).any():
                raise ValueError(
                    f"bin {b}: its border of {bins['borders'][b]} pixels covers the whole axis, "
                    f"so the estimator {chosen!r} has nothing to average (M-PS-1D); use longer "
                    "data or fewer bins."
                )
    for b in range(n_b):
        root = np.zeros(n)
        for k in range(n_max + 1):
            root = np.where(index == k, math.sqrt(windows[b, k]), root)
        band = np.fft.ifft(x_hat * root, norm="ortho").real  # f_b, (Nb, Nc, N)
        weight: Array
        if chosen == "pbc_mask":
            weight = _hard_mask_1d(n, int(bins["borders"][b]))
        elif chosen == "nan_mask":
            weight = observed
        else:  # pbc_nan_mask
            weight = _hard_mask_1d(n, int(bins["borders"][b])) * observed
        if chosen == "pbc_nan_mask" and not weight.any():
            raise ValueError(
                f"bin {b}: no observed pixel lies inside its border of {bins['borders'][b]} "
                f"pixels, so the estimator {chosen!r} has nothing to average (M-PS-1D); use "
                "longer data or fewer missing pixels."
            )
        for c1 in range(nc):
            for c2 in range(c1, nc):
                if not pairs[c1, c2]:
                    continue
                total = (weight * band[:, c1] * band[:, c2]).sum(axis=-1)
                ps[:, c1, c2, b] = n / weight.sum() * total / norm[b]
    return {"PS": ps, "method": chosen, "bins": bins}


# ====================================================================== tensor products
# (M-PS-TENSORPROD, LF10), the blocks read at the frequencies of M-PS-2D and M-PS-1D: nothing in the
# reference path calls the functions below but ``spec_spectrum_method_tensor_prod`` and the readers
# of the blocks; the library follows M-PS-FREQ, at the end of the file.

LOWPASS_HALF_MAX_TENSOR_PROD = math.sqrt(2.0 * math.log(2.0))
"""h, with exp(-h² / 2) = 1/2: the low-pass bin of a block is 1/2 where its first bin is 1/2 on
its low-frequency side (M-PS-TENSORPROD, "The low-pass bin of a block")."""


def _blocks_and_sizes_tensor_prod(
    blocks: Sequence[int], spatial_shape: Sequence[int]
) -> tuple[tuple[int, ...], list[tuple[int, ...]]]:
    """The number of axes of each block, 2 or 1, and its sizes, from the spatial shape."""
    found = tuple(int(n) for n in blocks)
    if not found or any(n not in (1, 2) for n in found):
        raise ValueError(
            f"blocks={blocks!r}: pass one entry per block, 2 for a 2D block and 1 for a 1D "
            "block, for example (2, 1) (M-DATA-TENSORPROD)."
        )
    if len(spatial_shape) != sum(found):
        raise ValueError(
            f"the spatial shape {tuple(spatial_shape)} has {len(spatial_shape)} axes, and the "
            f"blocks {found} have {sum(found)} (M-DATA-TENSORPROD); pass the sizes of every block."
        )
    sizes, start = [], 0
    for n_axes in found:
        sizes.append(tuple(int(n) for n in spatial_shape[start : start + n_axes]))
        start += n_axes
    return found, sizes


def _per_block_tensor_prod(value: Any, n_blocks: int, name: str) -> list[Any]:
    """``value`` for each block: one entry per block, or one value for every block."""
    if value is None or isinstance(value, int | np.integer):
        return [value] * n_blocks
    found = list(value)
    if len(found) != n_blocks:
        raise ValueError(
            f"{name}={value!r}: pass one entry per block ({n_blocks}), or one value for every "
            "block (M-PS-TENSORPROD)."
        )
    return found


def spec_lowpass_window_tensor_prod(bins: dict[str, Any]) -> Array:
    """W_φ(k), ``(N_max + 1,)``: the low-pass bin of a block whose bins are ``bins`` (the result
    of ``spec_spectrum_bins_2d`` or ``spec_spectrum_bins_1d``). In the form first written
    for M-PS-TENSORPROD, with the rounded frequencies, which the library never computed
    (``spec_spectra_tensor_prod``).

    W_φ(k) = exp(-k² / (2 sigma²)) for k = 0 … N_max, with sigma = c_0 exp(-hΔ) / h,
    h = √(2 ln 2), c_0 the centre of the first bin and Δ the width of the bins in ln k: a Gaussian
    of the frequency, centred on 0, equal to 1/2 at the frequency c_0 exp(-hΔ) where the first bin
    is 1/2 on its low-frequency side. It holds the zero frequency, W_φ(0) = 1.
    """
    n_max, n_b = int(bins["N_max"]), int(bins["n_bins"])
    delta = (math.log(bins["k_max"]) - math.log(bins["k_min"])) / n_b
    sigma = (
        float(bins["centers"][0])
        * math.exp(-LOWPASS_HALF_MAX_TENSOR_PROD * delta)
        / LOWPASS_HALF_MAX_TENSOR_PROD
    )
    window = np.zeros(n_max + 1)
    for k in range(n_max + 1):
        window[k] = math.exp(-(k**2) / (2.0 * sigma**2))
    return window


def spec_spectrum_bins_tensor_prod(
    spatial_shape: Sequence[int],
    blocks: Sequence[int],
    J: Any = None,  # noqa: N803 (maths.md notation)
    Jmin: Any = 0,  # noqa: N803
    n_bins: Any = None,
) -> dict[str, Any]:
    """The bins of the spectrum of a tensor product of ``blocks`` (2 for a 2D block, 1 for a 1D
    block) and ``spatial_shape``, the sizes of every block in block order. In the form first written
    for M-PS-TENSORPROD, with the rounded frequencies, which the library never computed
    (``spec_spectra_tensor_prod``).

    ``J``, ``Jmin`` and ``n_bins`` have one entry per block, or one value for every block (an
    entry ``None`` of ``J`` or ``n_bins`` is the default of the block). Block a has the bins of
    M-PS-2D or M-PS-1D on its own sizes, with its J_a, its J_min and its n_b: N_max, the range,
    the windows, N_k, Z_b and the borders are read per block. With two blocks or more, each
    block has one more bin, its low-pass bin, at index 0, before its n_b bins: its window W_φ
    (``spec_lowpass_window_tensor_prod``), its centre 0, Z_φ = Σ_k N_k W_φ(k) and its border, by
    the rule of the block (``spec_borders_2d`` or ``spec_borders_1d``) on W_φ. With one block
    there is no low-pass bin: the bins are those of the geometry of the block.

    Returns ``lowpass`` (whether the blocks have their low-pass bin), ``shape`` (the number of
    bins n'_a of each block, n_b + 1 or n_b) and ``blocks``, for each block the result of
    ``spec_spectrum_bins_2d`` or ``spec_spectrum_bins_1d`` with four more keys, the low-pass bin
    first where there is one: ``joint_windows`` (``(n'_a, N_max + 1)``), ``joint_centers``,
    ``joint_norm`` and ``joint_borders``.
    """
    found, sizes = _blocks_and_sizes_tensor_prod(blocks, spatial_shape)
    n_blocks = len(found)
    per_j = _per_block_tensor_prod(J, n_blocks, "J")
    per_jmin = _per_block_tensor_prod(Jmin, n_blocks, "Jmin")
    per_bins = _per_block_tensor_prod(n_bins, n_blocks, "n_bins")
    lowpass = n_blocks >= 2
    out = []
    for a, n_axes in enumerate(found):
        block: dict[str, Any]
        build = spec_spectrum_bins_2d if n_axes == 2 else spec_spectrum_bins_1d
        try:
            block = dict(build(sizes[a], per_j[a], per_jmin[a], per_bins[a]))
        except ValueError as error:  # the error of the block's geometry, with its block
            raise ValueError(f"block {a}, of sizes {sizes[a]}: {error}") from error
        windows, centers = block["windows"], block["centers"]
        norm, borders = block["norm"], block["borders"]
        if lowpass:
            window = spec_lowpass_window_tensor_prod(block)
            border = (spec_borders_2d if n_axes == 2 else spec_borders_1d)(window[None])
            total = sum(block["n_modes"][k] * window[k] for k in range(block["N_max"] + 1))
            windows = np.concatenate([window[None], windows])
            centers = np.concatenate([[0.0], centers])
            norm = np.concatenate([[total], norm])
            borders = np.concatenate([border, borders])
        block["joint_windows"] = windows
        block["joint_centers"] = centers
        block["joint_norm"] = norm
        block["joint_borders"] = borders
        out.append(block)
    return {
        "lowpass": lowpass,
        "shape": tuple(int(block["joint_windows"].shape[0]) for block in out),
        "blocks": out,
    }


def spec_spectrum_method_tensor_prod(
    has_nan: bool, pbc: Sequence[bool], method: str = "auto"
) -> str:
    """The estimator of the spectrum of a tensor product. Implements M-PS-TENSORPROD ("Choice of
    estimator").

    ``pbc`` has one boolean per block. The table of M-PS-2D, the data counting as periodic when
    every block is: with ``method="auto"``, ``pbc_nan_mask`` or ``pbc_mask`` as soon as one block
    is not periodic, ``nan_mask`` or ``fft`` otherwise, with or without NaN. Any other ``method``
    is one of the four estimators, and is returned as given.
    """
    flags = [] if isinstance(pbc, bool | np.bool_) or pbc is None else list(pbc)
    if not flags or any(not isinstance(p, bool | np.bool_) for p in flags):
        raise ValueError(
            f"pbc={pbc!r}: pass one boolean per block (M-DATA-TENSORPROD, OP-4), for example "
            "(True, False)."
        )
    return spec_spectrum_method_2d(has_nan, all(bool(p) for p in flags), method)


def _along_block_tensor_prod(values: Array, found: Sequence[int], a: int) -> Array:
    """``values``, given on the axes of block ``a``, with one axis of size 1 for each axis of
    the other blocks: it broadcasts over the spatial axes of the product."""
    start = sum(found[:a])
    shape = [1] * sum(found)
    shape[start : start + found[a]] = values.shape
    out: Array = values.reshape(shape)
    return out


def spec_spectra_tensor_prod(
    array: Any,
    blocks: Sequence[int],
    pbc: Sequence[bool],
    J: Any = None,  # noqa: N803 (maths.md notation)
    Jmin: Any = 0,  # noqa: N803
    n_bins: Any = None,
    method: str = "auto",
    cross_matrix: Any = None,
) -> dict[str, Any]:
    """The power spectrum of a tensor product, ``(Nb, Nc, Nc, n'_0, …, n'_{B-1})``, in the form
    first written for LF10: M-PS-TENSORPROD with the rounded frequencies of M-PS-2D and those of
    M-PS-1D in the blocks, which the library never computed. It stays as a second computation,
    written apart, that the tests compare with ``spec_spectra_frequency_tensor_prod`` where the
    two frequencies agree, on 1D blocks of even size.

    ``array`` has the spatial axes of the blocks, in block order, after none, one (channels) or
    two (batch, channels) leading axes; it is real, NaN at its missing pixels. ``blocks`` has 2
    for a 2D block and 1 for a 1D block, ``pbc`` one boolean per block; ``J``, ``Jmin`` and
    ``n_bins`` set the bins of each block (``spec_spectrum_bins_tensor_prod``), ``method`` the
    estimator (``spec_spectrum_method_tensor_prod``), ``cross_matrix`` the pairs c1 ≤ c2 (every
    pair by default; M-CHAN). A mode is **k** = (**k**⁽⁰⁾, …, **k**⁽ᴮ⁻¹⁾), and k_a is the radial
    frequency of its part in block a: round(|**k**⁽ᵃ⁾|) in a 2D block (M-PS-2D), |k₁| in a 1D block
    (M-PS-1D). For the joint bin b = (b_0, …, b_{B-1}):

    - the joint window W_b(**k**) = ∏_a W⁽ᵃ⁾_{b_a}(k_a), null where k_a > N_max of a 2D block;
      the bin with the low-pass bin in every block leaves the mode **k** = 0, the mean, out:
      its window is null there. Z_b = Σ_**k** W_b(**k**), over the modes of the full transform;
    - x̂ is the orthonormal FFT over every spatial axis, N_pix the number of pixels of the product;
    - ``fft``: PS_b = (1/Z_b) Σ_**k** W_b(**k**) Re(x̂_{c1}(**k**) conj(x̂_{c2}(**k**)));
    - the band maps f_b = IFFT(x̂ √W_b), orthonormal, of the shape of the data; their real part;
    - ``pbc_mask``: PS_b = N_pix / Σ_n M_b[n] · (1/Z_b) Σ_n M_b[n] f_{b,c1}[n] f_{b,c2}[n], with
      M_b the product, over the cropped blocks, of the hard mask of block a of border
      β⁽ᵃ⁾_{b_a} along its axes (M-PS-2D, M-PS-1D). The cropped blocks are those that are not
      periodic, or every block when all are periodic (the estimator was then asked for by name);
    - ``nan_mask``: each map filled with the mean of its valid pixels, O the pixels of the product
      valid in every batch element and channel, PS_b = N_pix / N_obs · (1/Z_b) Σ_{n∈O} f f;
    - ``pbc_nan_mask``: as ``pbc_mask``, with M_b O in place of M_b, after the same filling.

    Data with missing pixels given to ``fft`` or ``pbc_mask``, no observed pixel, a border that
    covers a cropped block (2 β ≥ its smallest size) and a joint bin whose M_b O is null
    everywhere raise a ``ValueError``. With one block the result is that of ``spec_spectra_2d``
    or ``spec_spectra_1d``. Only the real part of the cross spectra is computed (OP-19). Returns
    ``PS``, ``method`` and ``bins`` (the result of ``spec_spectrum_bins_tensor_prod``).
    """
    x = np.asarray(array)
    if np.iscomplexobj(x):
        raise ValueError("the data must be real (M-DATA-TENSORPROD); pass a real array.")
    n_spatial = sum(int(n) for n in blocks)
    if not n_spatial <= x.ndim <= n_spatial + 2:
        raise ValueError(
            f"the array has {x.ndim} axes, and the blocks {tuple(blocks)} have {n_spatial} "
            "spatial axes; pass them after none, one (channels) or two (batch, channels) leading "
            "axes (M-DATA-TENSORPROD)."
        )
    x = np.array(x, dtype=np.float64).reshape((1,) * (n_spatial + 2 - x.ndim) + x.shape)
    nb, nc = x.shape[:2]
    spatial = x.shape[2:]
    found, sizes = _blocks_and_sizes_tensor_prod(blocks, spatial)
    bins = spec_spectrum_bins_tensor_prod(spatial, found, J, Jmin, n_bins)
    missing = np.isnan(x)
    chosen = spec_spectrum_method_tensor_prod(bool(missing.any()), pbc, method)
    if len(list(pbc)) != len(found):
        raise ValueError(
            f"pbc={pbc!r}: pass one boolean per block ({len(found)}) (M-DATA-TENSORPROD, OP-4)."
        )
    if chosen in ("fft", "pbc_mask") and missing.any():
        raise ValueError(
            f"the data have missing pixels, which the estimator {chosen!r} does not accept "
            '(M-PS-TENSORPROD); use "nan_mask" or "pbc_nan_mask", or "auto".'
        )
    pairs = _channel_pairs(cross_matrix, nc)
    axes = tuple(range(2, 2 + n_spatial))
    n_pix = int(np.prod(spatial))

    observed: Array = np.asarray(~missing.any(axis=(0, 1)), dtype=np.float64)
    if chosen in ("nan_mask", "pbc_nan_mask") and not observed.any():
        raise ValueError(
            "no pixel is valid in every batch element and channel: the estimator "
            f"{chosen!r} has nothing to average (M-PS-TENSORPROD); give data with common valid "
            "pixels."
        )
    filled = np.array(x)
    for batch in range(nb):
        for c in range(nc):
            valid = ~missing[batch, c]
            if (~valid).any():
                filled[batch, c] = np.where(valid, x[batch, c], x[batch, c][valid].mean())

    # The window of each bin of each block at each mode of the block: W⁽ᵃ⁾_b(k_a), null beyond
    # N_max (a 2D block; a 1D block has no such mode).
    mode_windows = []
    for a, n_axes in enumerate(found):
        block = bins["blocks"][a]
        n_max = int(block["N_max"])
        index = _radial_index_2d(*sizes[a]) if n_axes == 2 else _radial_index_1d(*sizes[a])
        tables = []
        for window in block["joint_windows"]:
            table = np.zeros(sizes[a])
            for k in range(n_max + 1):
                table = np.where(index == k, window[k], table)
            tables.append(table)
        mode_windows.append(tables)

    # The cropped blocks of pbc_mask and pbc_nan_mask, and their borders, checked first: a border
    # that covers its block leaves nothing to average, whatever the missing pixels.
    cropped: list[int] = []
    if chosen in ("pbc_mask", "pbc_nan_mask"):
        cropped = [a for a in range(len(found)) if not pbc[a]] or list(range(len(found)))
        for a in cropped:
            for b, border in enumerate(bins["blocks"][a]["joint_borders"]):
                if 2 * int(border) >= min(sizes[a]):
                    raise ValueError(
                        f"block {a}, bin {b}: its border of {border} pixels covers the whole "
                        f"block, so the estimator {chosen!r} has nothing to average "
                        "(M-PS-TENSORPROD); use larger data or fewer bins."
                    )

    def hard_mask(a: int, border: int) -> Array:
        if found[a] == 2:
            return _hard_mask_2d(sizes[a][0], sizes[a][1], border)
        return _hard_mask_1d(sizes[a][0], border)

    x_hat = np.fft.fftn(filled, axes=axes, norm="ortho")  # (Nb, Nc, *spatial), complex
    ps = np.full((nb, nc, nc, *bins["shape"]), np.nan, dtype=np.complex128)
    zero_mode = (0,) * n_spatial

    for joint in itertools.product(*[range(n) for n in bins["shape"]]):
        window = np.ones(spatial)
        for a in range(len(found)):
            window = window * _along_block_tensor_prod(mode_windows[a][joint[a]], found, a)
        if bins["lowpass"] and not any(joint):
            window[zero_mode] = 0.0  # the mean is left out of the bin that is low-pass everywhere
        norm = window.sum()

        if chosen == "fft":
            for c1 in range(nc):
                for c2 in range(c1, nc):
                    if not pairs[c1, c2]:
                        continue
                    product = (x_hat[:, c1] * np.conj(x_hat[:, c2])).real  # (Nb, *spatial)
                    total = (window * product).reshape(nb, -1).sum(axis=-1)
                    entry: tuple[Any, ...] = (slice(None), c1, c2, *joint)
                    ps[entry] = total / norm
            continue

        band = np.fft.ifftn(x_hat * np.sqrt(window), axes=axes, norm="ortho").real  # f_b
        weight = np.ones(spatial)
        for a in cropped:
            border = int(bins["blocks"][a]["joint_borders"][joint[a]])
            weight = weight * _along_block_tensor_prod(hard_mask(a, border), found, a)
        if chosen in ("nan_mask", "pbc_nan_mask"):
            weight = weight * observed
        if not weight.any():
            raise ValueError(
                f"joint bin {joint}: no observed pixel lies inside its borders, so the estimator "
                f"{chosen!r} has nothing to average (M-PS-TENSORPROD); use larger data or fewer "
                "missing pixels."
            )
        for c1 in range(nc):
            for c2 in range(c1, nc):
                if not pairs[c1, c2]:
                    continue
                total = (weight * band[:, c1] * band[:, c2]).reshape(nb, -1).sum(axis=-1)
                at: tuple[Any, ...] = (slice(None), c1, c2, *joint)
                ps[at] = n_pix / weight.sum() * total / norm
    return {"PS": ps, "method": chosen, "bins": bins}


# ====================================================================== the physical frequency
# of each mode (M-PS-FREQ, LF49): the oracle of the 2D and 1D spectra of the library, which
# ``spec_apply`` calls. The 2D functions above stay that of 1.0.0, compared with STL's fixtures, and
# those of M-PS-2D and M-PS-1D give their bins to the blocks of ``spec_spectra_tensor_prod``.

CENTRE_FREQUENCY_2D = 1.0 / (2.0 * math.sqrt(2.0))
"""ξ₀ = 1/(2√2) cycles per pixel, the centre of the 2D wavelets of scale 0 (M-WAV-2D), which
sets the band of the spectrum (M-PS-2D, "Range"; M-PS-FREQ)."""


def spec_mode_frequencies_2d(spatial_shape: tuple[int, ...]) -> tuple[Array, NDArray[np.bool_]]:
    """``(N1, N2)`` twice: the frequency of each mode of the full plane, in cycles per pixel, and
    whether the mode is kept. Implements M-PS-FREQ ("Frequency of a mode", "Modes kept").

    f(**k**) = √((k₁/N₁)² + (k₂/N₂)²), in the layout of ``np.fft.fft2`` (k_i = 0, 1, …,
    ⌈N_i/2⌉ - 1, -⌊N_i/2⌋, …, -1), with no rounding. A mode is kept when f ≤ 1/2, tested in
    integers: 4 (k₁² N₂² + k₂² N₁²) ≤ N₁² N₂², so that a mode on the circle is kept.
    """
    n1, n2 = _check_shape_2d(spatial_shape)
    k1 = np.rint(np.fft.fftfreq(n1) * n1).astype(np.int64)
    k2 = np.rint(np.fft.fftfreq(n2) * n2).astype(np.int64)
    frequency: Array = np.hypot(k1[:, None] / n1, k2[None, :] / n2)
    kept: NDArray[np.bool_] = (
        4 * (k1[:, None] ** 2 * n2**2 + k2[None, :] ** 2 * n1**2) <= n1**2 * n2**2
    )
    return frequency, kept


def spec_spectrum_bins_frequency_2d(
    spatial_shape: tuple[int, ...],
    J: int | None = None,  # noqa: N803 (maths.md notation)
    Jmin: int = 0,  # noqa: N803
    n_bins: int | None = None,
) -> dict[str, Any]:
    """The bins of the spectrum of data of ``spatial_shape`` = (N1, N2), each mode at its
    physical frequency. Implements M-PS-FREQ ("Range, bins, windows", "The border").

    ``J``, ``Jmin`` and ``n_bins`` as in ``spec_spectrum_bins_2d``. In cycles per pixel, with
    ξ₀ = 1/(2√2): f_min = ξ₀ / 2^(J - 1), f_max = ξ₀ / 2^J_min; the edges e_0 … e_{n_b} evenly
    spaced in ln f; ln c_b = (e_b + e_{b+1}) / 2 and Δ = e_{b+1} - e_b. For a kept mode
    (``spec_mode_frequencies_2d``) with f > 0, W_b(**k**) = exp(-(ln f(**k**) - ln c_b)² / (2Δ²));
    W_b = 0 at **k** = 0 and at the modes that are not kept; Z_b = Σ_**k** W_b(**k**) over the
    full plane. No radial frequency, no N_k.

    The borders are those of M-PS-2D, unchanged: ``spec_borders_2d`` on the window read at the
    frequencies k / (2 N_max), k = 0 … N_max, with N_max = ⌊min(N1, N2)/2⌋ (``radial_windows``).

    Returns ``J``, ``Jmin``, ``n_bins``, ``N_max``, ``f_min``, ``f_max``, ``frequency`` and
    ``kept`` (``(N1, N2)``), ``centers`` (c_b, in cycles per pixel), ``windows`` (W_b(**k**),
    ``(n_b, N1, N2)``), ``norm`` (Z_b), ``radial_windows`` (``(n_b, N_max + 1)``) and ``borders``
    (β_b in pixels).
    """
    n1, n2 = _check_shape_2d(spatial_shape)
    n_max = min(n1, n2) // 2
    j_ps = math.floor(math.log2(n_max)) - 1 if J is None else int(J)
    if not 0 <= Jmin <= j_ps - 2:
        raise ValueError(
            f"J={j_ps}, J_min={Jmin}: the spectrum requires 0 <= J_min <= J - 2 "
            "(M-PS-2D, OP-93); pass a smaller Jmin, a larger J, or use a larger image."
        )
    f_min = CENTRE_FREQUENCY_2D / 2.0 ** (j_ps - 1)
    f_max = CENTRE_FREQUENCY_2D / 2.0**Jmin
    n_b = max(4, round(3 * (j_ps - 1 - Jmin))) if n_bins is None else int(n_bins)
    if n_b < 1:
        raise ValueError(f"n_bins={n_bins!r}: pass a positive number of bins (M-PS-2D).")

    edges = np.linspace(math.log(f_min), math.log(f_max), n_b + 1)
    frequency, kept = spec_mode_frequencies_2d((n1, n2))

    centers = np.zeros(n_b)
    windows = np.zeros((n_b, n1, n2))
    radial_windows = np.zeros((n_b, n_max + 1))
    norm = np.zeros(n_b)
    for b in range(n_b):
        log_center = (edges[b] + edges[b + 1]) / 2.0
        delta = edges[b + 1] - edges[b]
        centers[b] = math.exp(log_center)
        for i in range(n1):
            for j in range(n2):
                if kept[i, j] and frequency[i, j] > 0.0:
                    distance = math.log(frequency[i, j]) - log_center
                    windows[b, i, j] = math.exp(-(distance**2) / (2.0 * delta**2))
        norm[b] = windows[b].sum()
        for k in range(1, n_max + 1):
            distance = math.log(k / (2.0 * n_max)) - log_center
            radial_windows[b, k] = math.exp(-(distance**2) / (2.0 * delta**2))

    return {
        "J": j_ps,
        "Jmin": Jmin,
        "n_bins": n_b,
        "N_max": n_max,
        "f_min": f_min,
        "f_max": f_max,
        "frequency": frequency,
        "kept": kept,
        "centers": centers,
        "windows": windows,
        "norm": norm,
        "radial_windows": radial_windows,
        "borders": spec_borders_2d(radial_windows),
    }


def spec_spectra_frequency_2d(
    array: Any,
    pbc: bool,
    J: int | None = None,  # noqa: N803 (maths.md notation)
    Jmin: int = 0,  # noqa: N803
    n_bins: int | None = None,
    method: str = "auto",
    cross_matrix: Any = None,
) -> dict[str, Any]:
    """The power spectrum of ``array``, ``(Nb, Nc, Nc, n_b)``, each mode binned at its physical
    frequency. Implements M-PS-FREQ.

    The arguments, the choice of estimator, the channel pairs, the filling of the missing pixels,
    the hard masks, the prefactors and the errors are those of ``spec_spectra_2d`` (M-PS-2D); the
    bins are those of ``spec_spectrum_bins_frequency_2d``. With x̂ = FFT2(x) / √(N1 N2) on the
    full plane:

    - ``fft``: PS_b = (1/Z_b) Σ_**k** W_b(**k**) Re(x̂_{c1}(**k**) conj(x̂_{c2}(**k**))), with no
      radial average;
    - the band maps f_b = IFFT2(x̂ √W_b(**k**)), of the shape of the data; their real part;
    - ``pbc_mask``, ``nan_mask`` and ``pbc_nan_mask``: the weighted means of f_{b,c1} f_{b,c2} of
      M-PS-2D, with the border β_b of M-PS-2D, over Z_b.

    Returns ``PS``, ``method`` and ``bins``.
    """
    x = _promote_2d(array)
    nb, nc, n1, n2 = x.shape
    bins = spec_spectrum_bins_frequency_2d((n1, n2), J, Jmin, n_bins)
    missing = np.isnan(x)
    chosen = spec_spectrum_method_2d(bool(missing.any()), pbc, method)
    if chosen in ("fft", "pbc_mask") and missing.any():
        raise ValueError(
            f"the data have missing pixels, which the estimator {chosen!r} does not accept "
            '(M-PS-2D); use "nan_mask" or "pbc_nan_mask", or "auto".'
        )
    pairs = _channel_pairs(cross_matrix, nc)
    n_b, windows, norm = bins["n_bins"], bins["windows"], bins["norm"]
    n_pix = n1 * n2

    observed: Array = np.asarray(~missing.any(axis=(0, 1)), dtype=np.float64)
    if chosen in ("nan_mask", "pbc_nan_mask") and not observed.any():
        raise ValueError(
            "no pixel is valid in every batch element and channel: the estimator "
            f"{chosen!r} has nothing to average (M-PS-2D); give data with common valid pixels."
        )
    filled = np.array(x)
    for batch in range(nb):
        for c in range(nc):
            valid = ~missing[batch, c]
            if (~valid).any():
                filled[batch, c] = np.where(valid, x[batch, c], x[batch, c][valid].mean())

    x_hat = np.fft.fft2(filled, norm="ortho")  # (Nb, Nc, N1, N2), complex
    ps = np.full((nb, nc, nc, n_b), np.nan, dtype=np.complex128)

    if chosen == "fft":
        for b in range(n_b):
            for c1 in range(nc):
                for c2 in range(c1, nc):
                    if not pairs[c1, c2]:
                        continue
                    product = (x_hat[:, c1] * np.conj(x_hat[:, c2])).real  # (Nb, N1, N2)
                    ps[:, c1, c2, b] = (windows[b] * product).sum(axis=(-2, -1)) / norm[b]
        return {"PS": ps, "method": chosen, "bins": bins}

    if chosen in ("pbc_mask", "pbc_nan_mask"):
        for b in range(n_b):
            if not _hard_mask_2d(n1, n2, int(bins["borders"][b])).any():
                raise ValueError(
                    f"bin {b}: its border of {bins['borders'][b]} pixels covers the whole image, "
                    f"so the estimator {chosen!r} has nothing to average (M-PS-2D); use a larger "
                    "image or fewer bins."
                )
    for b in range(n_b):
        band = np.fft.ifft2(x_hat * np.sqrt(windows[b]), norm="ortho").real  # f_b
        weight: Array
        if chosen == "pbc_mask":
            weight = _hard_mask_2d(n1, n2, int(bins["borders"][b]))
        elif chosen == "nan_mask":
            weight = observed
        else:  # pbc_nan_mask
            weight = _hard_mask_2d(n1, n2, int(bins["borders"][b])) * observed
        if chosen == "pbc_nan_mask" and not weight.any():
            raise ValueError(
                f"bin {b}: no observed pixel lies inside its border of {bins['borders'][b]} "
                f"pixels, so the estimator {chosen!r} has nothing to average (M-PS-2D); use "
                "larger data or fewer missing pixels."
            )
        for c1 in range(nc):
            for c2 in range(c1, nc):
                if not pairs[c1, c2]:
                    continue
                total = (weight * band[:, c1] * band[:, c2]).sum(axis=(-2, -1))
                ps[:, c1, c2, b] = n_pix / weight.sum() * total / norm[b]
    return {"PS": ps, "method": chosen, "bins": bins}


# ---------------------------------------------------------------------- the physical frequency:
# 1D data (M-PS-FREQ, "1D data") and tensor products (M-PS-FREQ, "Tensor products";
# M-PS-TENSORPROD), the oracles of the library; LF49, task 5.


def spec_spectrum_bins_frequency_1d(
    spatial_shape: tuple[int, ...],
    J: int | None = None,  # noqa: N803 (maths.md notation)
    Jmin: int = 0,  # noqa: N803
    n_bins: int | None = None,
) -> dict[str, Any]:
    """The bins of the spectrum of 1D data of ``spatial_shape`` = (N,), each mode at its physical
    frequency. Implements M-PS-FREQ ("1D data").

    A mode is the integer k₁, in the layout of ``np.fft.fft``, and its frequency f = |k₁| / N
    cycles per pixel, at most 1/2: every mode is kept. J, J_min, the number of bins, the edges, the
    centres, the width and the windows are those of ``spec_spectrum_bins_frequency_2d``:
    W_b(k₁) = exp(-(ln f - ln c_b)² / (2Δ²)) for k₁ ≠ 0, W_b(0) = 0, and Z_b = Σ_{k₁} W_b(k₁) over
    the N modes. On an even N these are the windows of M-PS-1D; on an odd N, M-PS-1D reads the mode
    k₁ at |k₁| / (N - 1).

    The borders are those of M-PS-1D, unchanged: ``spec_borders_1d`` on the window read at the
    frequencies k / (2 N_max), k = 0 … N_max, with N_max = ⌊N/2⌋ (``radial_windows``).

    Returns the keys of ``spec_spectrum_bins_frequency_2d``, ``frequency`` and ``kept`` of shape
    ``(N,)`` and ``windows`` of shape ``(n_b, N)``.
    """
    n = _check_shape_1d(spatial_shape)
    n_max = n // 2
    j_ps = math.floor(math.log2(n_max)) - 1 if J is None else int(J)
    if not 0 <= Jmin <= j_ps - 2:
        raise ValueError(
            f"J={j_ps}, J_min={Jmin}: the spectrum requires 0 <= J_min <= J - 2 "
            "(M-PS-1D, OP-93); pass a smaller Jmin, a larger J, or use longer data."
        )
    f_min = CENTRE_FREQUENCY_2D / 2.0 ** (j_ps - 1)
    f_max = CENTRE_FREQUENCY_2D / 2.0**Jmin
    n_b = max(4, round(3 * (j_ps - 1 - Jmin))) if n_bins is None else int(n_bins)
    if n_b < 1:
        raise ValueError(f"n_bins={n_bins!r}: pass a positive number of bins (M-PS-1D).")

    edges = np.linspace(math.log(f_min), math.log(f_max), n_b + 1)
    frequency: Array = _radial_index_1d(n) / n

    centers = np.zeros(n_b)
    windows = np.zeros((n_b, n))
    radial_windows = np.zeros((n_b, n_max + 1))
    norm = np.zeros(n_b)
    for b in range(n_b):
        log_center = (edges[b] + edges[b + 1]) / 2.0
        delta = edges[b + 1] - edges[b]
        centers[b] = math.exp(log_center)
        for i in range(n):
            if frequency[i] > 0.0:
                distance = math.log(frequency[i]) - log_center
                windows[b, i] = math.exp(-(distance**2) / (2.0 * delta**2))
        norm[b] = windows[b].sum()
        for k in range(1, n_max + 1):
            distance = math.log(k / (2.0 * n_max)) - log_center
            radial_windows[b, k] = math.exp(-(distance**2) / (2.0 * delta**2))

    return {
        "J": j_ps,
        "Jmin": Jmin,
        "n_bins": n_b,
        "N_max": n_max,
        "f_min": f_min,
        "f_max": f_max,
        "frequency": frequency,
        "kept": np.ones(n, dtype=bool),
        "centers": centers,
        "windows": windows,
        "norm": norm,
        "radial_windows": radial_windows,
        "borders": spec_borders_1d(radial_windows),
    }


def spec_lowpass_window_frequency_tensor_prod(bins: dict[str, Any], frequency: Array) -> Array:
    """W_φ(f) at each ``frequency``, in cycles per pixel, for a block whose bins are ``bins`` (the
    result of ``spec_spectrum_bins_frequency_2d`` or ``spec_spectrum_bins_frequency_1d``).
    Implements M-PS-FREQ ("Tensor products": the low-pass bin of M-PS-TENSORPROD).

    W_φ(f) = exp(-f² / (2 sigma²)), with sigma = c_0 exp(-hΔ) / h cycles per pixel, h = √(2 ln 2),
    c_0 the centre of the first of the n_b bins of the block and Δ the width of its bins in ln f.
    The cut at 1/2 cycle per pixel is the caller's.
    """
    delta = (math.log(bins["f_max"]) - math.log(bins["f_min"])) / int(bins["n_bins"])
    half = LOWPASS_HALF_MAX_TENSOR_PROD
    sigma = float(bins["centers"][0]) * math.exp(-half * delta) / half
    out: Array = np.exp(-(np.asarray(frequency, dtype=np.float64) ** 2) / (2.0 * sigma**2))
    return out


def spec_spectrum_bins_frequency_tensor_prod(
    spatial_shape: Sequence[int],
    blocks: Sequence[int],
    J: Any = None,  # noqa: N803 (maths.md notation)
    Jmin: Any = 0,  # noqa: N803
    n_bins: Any = None,
) -> dict[str, Any]:
    """The bins of the spectrum of a tensor product, each mode at the physical frequency of its
    part in each block. Implements M-PS-TENSORPROD ("Bins of a block") and M-PS-FREQ ("Tensor
    products").

    The arguments are those of ``spec_spectrum_bins_tensor_prod``. Block a has the bins of
    ``spec_spectrum_bins_frequency_2d`` or ``spec_spectrum_bins_frequency_1d`` on its own sizes.
    With two blocks or more, each block has its low-pass bin at index 0: W_φ at the frequency of
    each mode kept (``spec_lowpass_window_frequency_tensor_prod``), 0 at the modes of a 2D block
    beyond 1/2 cycle per pixel; its centre is 0, Z_φ the sum of W_φ over the modes of the block,
    and its border that of M-PS-TENSORPROD, the rule of the block (``spec_borders_2d`` or
    ``spec_borders_1d``) on W_φ read at the frequencies k / (2 N_max), k = 0 … N_max.

    Returns ``lowpass``, ``shape`` and ``blocks`` as ``spec_spectrum_bins_tensor_prod``, with
    ``joint_windows`` given at the modes of the block: ``(n'_a, N1, N2)`` or ``(n'_a, N)``.
    """
    found, sizes = _blocks_and_sizes_tensor_prod(blocks, spatial_shape)
    n_blocks = len(found)
    per_j = _per_block_tensor_prod(J, n_blocks, "J")
    per_jmin = _per_block_tensor_prod(Jmin, n_blocks, "Jmin")
    per_bins = _per_block_tensor_prod(n_bins, n_blocks, "n_bins")
    lowpass = n_blocks >= 2
    out = []
    for a, n_axes in enumerate(found):
        build = spec_spectrum_bins_frequency_2d if n_axes == 2 else spec_spectrum_bins_frequency_1d
        try:
            block = dict(build(sizes[a], per_j[a], per_jmin[a], per_bins[a]))
        except ValueError as error:  # the error of the block's geometry, with its block
            raise ValueError(f"block {a}, of sizes {sizes[a]}: {error}") from error
        windows, centers = block["windows"], block["centers"]
        norm, borders = block["norm"], block["borders"]
        if lowpass:
            at_modes = spec_lowpass_window_frequency_tensor_prod(block, block["frequency"])
            window = np.where(block["kept"], at_modes, 0.0)
            n_max = int(block["N_max"])
            radial = spec_lowpass_window_frequency_tensor_prod(
                block, np.arange(n_max + 1) / (2.0 * n_max)
            )
            border = (spec_borders_2d if n_axes == 2 else spec_borders_1d)(radial[None])
            windows = np.concatenate([window[None], windows])
            centers = np.concatenate([[0.0], centers])
            norm = np.concatenate([[window.sum()], norm])
            borders = np.concatenate([border, borders])
        block["joint_windows"] = windows
        block["joint_centers"] = centers
        block["joint_norm"] = norm
        block["joint_borders"] = borders
        out.append(block)
    return {
        "lowpass": lowpass,
        "shape": tuple(int(block["joint_windows"].shape[0]) for block in out),
        "blocks": out,
    }


def spec_spectra_frequency_tensor_prod(
    array: Any,
    blocks: Sequence[int],
    pbc: Sequence[bool],
    J: Any = None,  # noqa: N803 (maths.md notation)
    Jmin: Any = 0,  # noqa: N803
    n_bins: Any = None,
    method: str = "auto",
    cross_matrix: Any = None,
) -> dict[str, Any]:
    """The power spectrum of a tensor product, ``(Nb, Nc, Nc, n'_0, …, n'_{B-1})``, each mode
    binned at its physical frequency in each block: that of the library. Implements
    M-PS-TENSORPROD and M-PS-FREQ ("Tensor products").

    The arguments, the choice of estimator, the pairs, the filling, the hard masks, the cropped
    blocks, the prefactors and the errors are those of ``spec_spectra_tensor_prod``
    (M-PS-TENSORPROD); the bins are those of ``spec_spectrum_bins_frequency_tensor_prod``. For the
    joint bin b = (b_0, …, b_{B-1}), with f_a the frequency in block a of the mode
    **k** = (**k**⁽⁰⁾, …, **k**⁽ᴮ⁻¹⁾):

    - W_b(**k**) = ∏_a W⁽ᵃ⁾_{b_a}(f_a), null where a 2D block has f_a > 1/2, and at **k** = 0 for
      the bin with the low-pass bin in every block; Z_b = Σ_**k** W_b(**k**);
    - ``fft``: PS_b = (1/Z_b) Σ_**k** W_b(**k**) Re(x̂_{c1}(**k**) conj(x̂_{c2}(**k**)));
    - the band maps f_b = IFFT(x̂ √W_b), their real part, and for ``pbc_mask``, ``nan_mask`` and
      ``pbc_nan_mask`` PS_b = N_pix / Σ_n w[n] · (1/Z_b) Σ_n w[n] f_{b,c1}[n] f_{b,c2}[n], with
      w = M_b, O or M_b O.

    With one block of 2D data the result is that of ``spec_spectra_frequency_2d``. Returns ``PS``,
    ``method`` and ``bins``.
    """
    x = np.asarray(array)
    if np.iscomplexobj(x):
        raise ValueError("the data must be real (M-DATA-TENSORPROD); pass a real array.")
    n_spatial = sum(int(n) for n in blocks)
    if not n_spatial <= x.ndim <= n_spatial + 2:
        raise ValueError(
            f"the array has {x.ndim} axes, and the blocks {tuple(blocks)} have {n_spatial} "
            "spatial axes; pass them after none, one (channels) or two (batch, channels) leading "
            "axes (M-DATA-TENSORPROD)."
        )
    x = np.array(x, dtype=np.float64).reshape((1,) * (n_spatial + 2 - x.ndim) + x.shape)
    nb, nc = x.shape[:2]
    spatial = x.shape[2:]
    found, sizes = _blocks_and_sizes_tensor_prod(blocks, spatial)
    bins = spec_spectrum_bins_frequency_tensor_prod(spatial, found, J, Jmin, n_bins)
    missing = np.isnan(x)
    chosen = spec_spectrum_method_tensor_prod(bool(missing.any()), pbc, method)
    if len(list(pbc)) != len(found):
        raise ValueError(
            f"pbc={pbc!r}: pass one boolean per block ({len(found)}) (M-DATA-TENSORPROD, OP-4)."
        )
    if chosen in ("fft", "pbc_mask") and missing.any():
        raise ValueError(
            f"the data have missing pixels, which the estimator {chosen!r} does not accept "
            '(M-PS-TENSORPROD); use "nan_mask" or "pbc_nan_mask", or "auto".'
        )
    pairs = _channel_pairs(cross_matrix, nc)
    axes = tuple(range(2, 2 + n_spatial))
    n_pix = int(np.prod(spatial))

    observed: Array = np.asarray(~missing.any(axis=(0, 1)), dtype=np.float64)
    if chosen in ("nan_mask", "pbc_nan_mask") and not observed.any():
        raise ValueError(
            "no pixel is valid in every batch element and channel: the estimator "
            f"{chosen!r} has nothing to average (M-PS-TENSORPROD); give data with common valid "
            "pixels."
        )
    filled = np.array(x)
    for batch in range(nb):
        for c in range(nc):
            valid = ~missing[batch, c]
            if (~valid).any():
                filled[batch, c] = np.where(valid, x[batch, c], x[batch, c][valid].mean())

    # The cropped blocks: those that are not periodic, or every block when all are (the estimator
    # was then asked for by name).
    cropped: list[int] = []
    if chosen in ("pbc_mask", "pbc_nan_mask"):
        cropped = [a for a in range(len(found)) if not pbc[a]] or list(range(len(found)))
        for a in cropped:
            for b, border in enumerate(bins["blocks"][a]["joint_borders"]):
                if 2 * int(border) >= min(sizes[a]):
                    raise ValueError(
                        f"block {a}, bin {b}: its border of {border} pixels covers the whole "
                        f"block, so the estimator {chosen!r} has nothing to average "
                        "(M-PS-TENSORPROD); use larger data or fewer bins."
                    )

    x_hat = np.fft.fftn(filled, axes=axes, norm="ortho")  # (Nb, Nc, *spatial), complex
    ps = np.full((nb, nc, nc, *bins["shape"]), np.nan, dtype=np.complex128)
    zero_mode = (0,) * n_spatial

    for joint in itertools.product(*[range(n) for n in bins["shape"]]):
        window = np.ones(spatial)
        for a in range(len(found)):
            at_modes = bins["blocks"][a]["joint_windows"][joint[a]]
            window = window * _along_block_tensor_prod(at_modes, found, a)
        if bins["lowpass"] and not any(joint):
            window[zero_mode] = 0.0  # the mean is left out of the bin that is low-pass everywhere
        norm = window.sum()

        weight = np.ones(spatial)
        for a in cropped:
            border = int(bins["blocks"][a]["joint_borders"][joint[a]])
            hard = (
                _hard_mask_2d(sizes[a][0], sizes[a][1], border)
                if found[a] == 2
                else _hard_mask_1d(sizes[a][0], border)
            )
            weight = weight * _along_block_tensor_prod(hard, found, a)
        if chosen in ("nan_mask", "pbc_nan_mask"):
            weight = weight * observed
        if not weight.any():
            raise ValueError(
                f"joint bin {joint}: no observed pixel lies inside its borders, so the estimator "
                f"{chosen!r} has nothing to average (M-PS-TENSORPROD); use larger data or fewer "
                "missing pixels."
            )
        band = np.fft.ifftn(x_hat * np.sqrt(window), axes=axes, norm="ortho").real  # f_b
        for c1 in range(nc):
            for c2 in range(c1, nc):
                if not pairs[c1, c2]:
                    continue
                entry: tuple[Any, ...] = (slice(None), c1, c2, *joint)
                if chosen == "fft":
                    product = (x_hat[:, c1] * np.conj(x_hat[:, c2])).real  # (Nb, *spatial)
                    ps[entry] = (window * product).reshape(nb, -1).sum(axis=-1) / norm
                else:
                    total = (weight * band[:, c1] * band[:, c2]).reshape(nb, -1).sum(axis=-1)
                    ps[entry] = n_pix / weight.sum() * total / norm
    return {"PS": ps, "method": chosen, "bins": bins}


def spec_spectra_frequency_1d(
    array: Any,
    pbc: bool,
    J: int | None = None,  # noqa: N803 (maths.md notation)
    Jmin: int = 0,  # noqa: N803
    n_bins: int | None = None,
    method: str = "auto",
    cross_matrix: Any = None,
) -> dict[str, Any]:
    """The power spectrum of 1D data, ``(Nb, Nc, Nc, n_b)``, each mode binned at its physical
    frequency |k₁| / N. Implements M-PS-FREQ ("1D data").

    ``array`` is ``(N,)``, ``(Nc, N)`` or ``(Nb, Nc, N)``. The arguments, the choice of estimator,
    the channel pairs, the filling of the missing pixels, the hard masks, the prefactors and the
    errors are those of ``spec_spectra_1d`` (M-PS-1D); the bins are those of
    ``spec_spectrum_bins_frequency_1d``. With x̂ = FFT(x) / √N on the full axis:

    - ``fft``: PS_b = (1/Z_b) Σ_{k₁} W_b(k₁) Re(x̂_{c1}(k₁) conj(x̂_{c2}(k₁)));
    - the band maps f_b = IFFT(x̂ √W_b(k₁)), of the size of the data; their real part;
    - ``pbc_mask``, ``nan_mask`` and ``pbc_nan_mask``: the weighted means of f_{b,c1} f_{b,c2} of
      M-PS-1D, with the border β_b of M-PS-1D, over Z_b.

    Returns ``PS``, ``method`` and ``bins``.
    """
    x = _promote_1d(array)
    nb, nc, n = x.shape
    if not isinstance(pbc, bool | np.bool_):
        raise ValueError(f"pbc={pbc!r}: pass True or False (M-DATA-1D, OP-4).")
    bins = spec_spectrum_bins_frequency_1d((n,), J, Jmin, n_bins)
    missing = np.isnan(x)
    chosen = spec_spectrum_method_2d(bool(missing.any()), pbc, method)
    if chosen in ("fft", "pbc_mask") and missing.any():
        raise ValueError(
            f"the data have missing pixels, which the estimator {chosen!r} does not accept "
            '(M-PS-1D); use "nan_mask" or "pbc_nan_mask", or "auto".'
        )
    pairs = _channel_pairs(cross_matrix, nc)
    n_b, windows, norm = bins["n_bins"], bins["windows"], bins["norm"]

    observed: Array = np.asarray(~missing.any(axis=(0, 1)), dtype=np.float64)
    if chosen in ("nan_mask", "pbc_nan_mask") and not observed.any():
        raise ValueError(
            "no pixel is valid in every batch element and channel: the estimator "
            f"{chosen!r} has nothing to average (M-PS-1D); give data with common valid pixels."
        )
    filled = np.array(x)
    for batch in range(nb):
        for c in range(nc):
            valid = ~missing[batch, c]
            if (~valid).any():
                filled[batch, c] = np.where(valid, x[batch, c], x[batch, c][valid].mean())

    x_hat = np.fft.fft(filled, norm="ortho")  # (Nb, Nc, N), complex
    ps = np.full((nb, nc, nc, n_b), np.nan, dtype=np.complex128)

    if chosen == "fft":
        for b in range(n_b):
            for c1 in range(nc):
                for c2 in range(c1, nc):
                    if not pairs[c1, c2]:
                        continue
                    product = (x_hat[:, c1] * np.conj(x_hat[:, c2])).real  # (Nb, N)
                    ps[:, c1, c2, b] = (windows[b] * product).sum(axis=-1) / norm[b]
        return {"PS": ps, "method": chosen, "bins": bins}

    if chosen in ("pbc_mask", "pbc_nan_mask"):
        for b in range(n_b):
            if not _hard_mask_1d(n, int(bins["borders"][b])).any():
                raise ValueError(
                    f"bin {b}: its border of {bins['borders'][b]} pixels covers the whole axis, "
                    f"so the estimator {chosen!r} has nothing to average (M-PS-1D); use longer "
                    "data or fewer bins."
                )
    for b in range(n_b):
        band = np.fft.ifft(x_hat * np.sqrt(windows[b]), norm="ortho").real  # f_b, (Nb, Nc, N)
        weight: Array
        if chosen == "pbc_mask":
            weight = _hard_mask_1d(n, int(bins["borders"][b]))
        elif chosen == "nan_mask":
            weight = observed
        else:  # pbc_nan_mask
            weight = _hard_mask_1d(n, int(bins["borders"][b])) * observed
        if chosen == "pbc_nan_mask" and not weight.any():
            raise ValueError(
                f"bin {b}: no observed pixel lies inside its border of {bins['borders'][b]} "
                f"pixels, so the estimator {chosen!r} has nothing to average (M-PS-1D); use "
                "longer data or fewer missing pixels."
            )
        for c1 in range(nc):
            for c2 in range(c1, nc):
                if not pairs[c1, c2]:
                    continue
                total = (weight * band[:, c1] * band[:, c2]).sum(axis=-1)
                ps[:, c1, c2, b] = n / weight.sum() * total / norm[b]
    return {"PS": ps, "method": chosen, "bins": bins}
