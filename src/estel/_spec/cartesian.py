# AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval.
"""The oracle for Cartesian data, 1D and 2D grids: sections 1 (2D) and 2 (1D) of
``docs/maths.md``.

A second implementation of the mathematics, written to be read against ``docs/maths.md`` rather
than to be fast (reference, §4.2): float64, NumPy and the standard library only, nothing from the
rest of ``estel``. The loops over scales, orientations, channels and kernel taps are explicit, as
the formulas are written; only the sums over pixels are NumPy operations. What every geometry
shares (the means, the moments, the standardisation, the normalisation, the reductions and the
flattening) is in ``common``.

**Conventions.**

- ``ndim`` is the number of spatial axes: 2 (section 1) or 1 (section 2). Arrays are
  ``(Nb, Nc, *spatial)``; the spatial axes are always the last ``ndim`` axes, and every function
  acts on them whatever the leading axes are.
- Masks and statistics follow the conventions of ``common``.

Every public function lists the ``M-`` IDs it implements; ``tools/check_maths_ids.py`` checks
the mapping in both directions. The power spectrum (M-PS-2D, M-PS-1D) is in ``spectra``;
``spec_apply`` adds it to the statistics when asked (``compute_PS=True``), as the family ``PS``,
``(Nb, Nc, Nc, n_b)``, with its reference in the normalisation and its place, last, in the vectors.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import spectra
from .common import (
    MASK_THRESHOLD,
    Array,
    Mask,
    Statistics,
    _channel_pairs,
    _check_normalization,
    _union,
    spec_angular_fourier_conjugation,
    spec_canonical_sets,
    spec_canonical_sets_reduced,
    spec_centre_data,
    spec_covariance_window,
    spec_cross_s1_summand,
    spec_first_moment_window,
    spec_flatten_canonical,
    spec_iso_conjugation,
    spec_mask_batch,
    spec_normalize,
    spec_reference,
    spec_scale_cosine_lowpass,
    spec_stack_batch,
    spec_standardize,
    spec_standardize_batch,
    spec_window_mean,
)

FOURIER_GRID = 256
"""N, the size of the grid on which the wavelets are designed (M-WAV-2D, M-WAV-1D)."""
KERNEL_SIZE_CARTESIAN = 5
"""K, the size of the wavelet kernels (M-DEF, M-DEF-1D)."""
WIDTH_FACTOR = 2.5
"""c, the width factor of the 2D radial bump (M-WAV-2D)."""
NAN_THRESHOLD = {2: 0.33, 1: 0.5}
"""τ, per number of spatial axes (M-DOWN-MASK, M-SMOOTH-1D)."""
CROP_EPSILON_CARTESIAN = 0.05
"""ε of the crop: a pixel stays in the window of a map only where the padded fraction is at most
ε (M-CROP of ``docs/maths.md`` §1.12, "The crop": "ε = 0.05, a constant of ESTEL, not an
option")."""


def _check_ndim(ndim: int) -> None:
    if ndim not in (1, 2):
        raise ValueError(f"ndim={ndim!r}: Cartesian data have 1 or 2 spatial axes; pass 1 or 2.")


# ---------------------------------------------------------------------- data and defaults


def spec_defaults(spatial_shape: tuple[int, ...]) -> dict[str, Any]:
    """The default parameters for data of ``spatial_shape``. Implements M-DEF and M-DEF-1D.

    ``compute_PS`` is left out: ``spec_apply`` computes the spectrum only when it is asked for
    (``compute_PS=True``), so that without it the statistics are those of sections 1 and 2 alone.
    """
    ndim = len(spatial_shape)
    _check_ndim(ndim)
    return {
        "J": math.floor(math.log2(min(spatial_shape))) - 2,
        "L": 4 if ndim == 2 else 1,
        "K": KERNEL_SIZE_CARTESIAN,
        "nan_threshold": MASK_THRESHOLD,
        "norm": "self",
        "ref_batch_mean": False,
        "standardize": True,
        "cross_matrix": "upper triangle",
    }


def spec_data(
    array: Any,
    ndim: int,
    J: int,  # noqa: N803
    mask: Any = None,
    pbc: Any = None,
) -> tuple[Array, Mask]:
    """The array promoted to ``(Nb, Nc, *spatial)`` in float64, with NaN at its missing pixels,
    and its mask. Implements M-DATA-2D and M-DATA-1D.

    An array with ``ndim`` axes is one map, ``(1, 1, *spatial)``; with one more axis, its first
    axis is the channels, ``(1, Nc, *spatial)`` (in 1D too, OP-29). The data are real, the
    sizes divisible by 2^(J-1), ``pbc`` a boolean (OP-4), and the mask one map of the spatial
    shape, shared by every batch element and channel (OP-26). Without a mask, it is read from
    the NaN of the array, which must then be a single map.
    """
    _check_ndim(ndim)
    x = np.asarray(array)
    if np.iscomplexobj(x):
        raise ValueError("the data must be real (M-DATA-2D); pass a real array.")
    if not ndim <= x.ndim <= ndim + 2:
        raise ValueError(
            f"the array has {x.ndim} axes; pass ({ndim} spatial axes), (Nc, ...) or (Nb, Nc, ...)."
        )
    x = np.array(x, dtype=np.float64).reshape((1,) * (ndim + 2 - x.ndim) + x.shape)
    spatial = x.shape[2:]
    if any(n % 2 ** (J - 1) for n in spatial):
        raise ValueError(
            f"the sizes {spatial} are not divisible by 2^(J-1) = {2 ** (J - 1)} (M-DATA-2D, "
            "OP-8); use a smaller J or other sizes."
        )
    if not isinstance(pbc, bool | np.bool_):
        raise ValueError(f"pbc={pbc!r}: pass True or False (M-DATA-2D, OP-4).")
    if mask is None:
        nan = np.isnan(x)
        if not nan.any():
            return x, None
        if x.shape[0] * x.shape[1] != 1:
            raise ValueError(
                "the mask is read from the NaN of a single map only (M-DATA-2D, OP-26); pass "
                "the mask explicitly."
            )
        invalid = nan.reshape(spatial)
    else:
        invalid = np.asarray(mask, dtype=bool)
        if invalid.shape != spatial:
            raise ValueError(
                f"the mask has shape {invalid.shape}; pass one map of the spatial shape "
                f"{spatial}, shared by every batch element and channel (M-DATA-2D, OP-26)."
            )
    return np.where(invalid, np.nan, x), invalid


# ---------------------------------------------------------------------- filtering and wavelets


def _pad(a: Array, ndim: int, before: int, after: int, pbc: bool) -> Array:
    """``a`` padded on its spatial axes: circular if ``pbc``, replicate otherwise (M-CONV)."""
    widths = [(0, 0)] * (a.ndim - ndim) + [(before, after)] * ndim
    return np.pad(a, widths, mode="wrap" if pbc else "edge")


def spec_correlate_cartesian(a: Array, kernel: Array, pbc: bool) -> Array:
    """The filtering of ``a`` by ``kernel`` along its last axes, one per axis of the kernel.
    Implements M-CONV, and the filtering of M-WAV-1D.

    A cross-correlation, the kernel not flipped: ``(w ⋆ a)[n] = Σ_m w[m] ã[n + m - p]``, with
    p = ⌊K/2⌋ and ã the array padded by p pixels on each side, circular if ``pbc`` and
    replicate otherwise. The output has the size of the input. A complex kernel on a real array
    gives the two real correlations of its real and imaginary parts.
    """
    ndim = kernel.ndim
    spatial = a.shape[a.ndim - ndim :]
    p = kernel.shape[0] // 2
    padded = _pad(a, ndim, p, p, pbc)
    out = np.zeros(a.shape, dtype=np.result_type(a.dtype, kernel.dtype))
    for m in np.ndindex(kernel.shape):
        window: tuple[Any, ...] = (..., *(slice(m[i], m[i] + spatial[i]) for i in range(ndim)))
        out = out + kernel[m] * padded[window]
    return out


def _bump(r: Array, c: float) -> Array:
    """``exp(-c r² / (1 - c r²))`` where ``r < c^(-1/2)``, 0 elsewhere (M-WAV-2D, M-WAV-1D)."""
    inside = c * r**2 < 1.0
    safe = np.where(inside, c * r**2, 0.0)
    return np.where(inside, np.exp(-safe / (1.0 - safe)), 0.0)


def _inverse_dft(spectrum: Array, omega: Array, K: int) -> Array:  # noqa: N803
    """The central ``K`` pixels (per axis) of the inverse discrete Fourier transform of
    ``spectrum``, given at the integer frequencies ``omega`` along each of its axes, the pixel 0
    at the centre: ``ψ[n] = N^(-d) Σ_ω ψ̂(ω) exp(2πi ω·n / N)`` for -⌊K/2⌋ ≤ n_i ≤ ⌊K/2⌋."""
    n_grid = omega.size
    pixels = np.arange(K) - K // 2
    phases = np.exp(2j * np.pi * np.outer(pixels, omega) / n_grid)  # [n, ω]
    out: Array = spectrum.astype(np.complex128)
    for _ in range(spectrum.ndim):
        # Sum over the first frequency axis; the new pixel axis goes last.
        out = np.tensordot(out, phases, axes=([0], [1])) / n_grid
    return out


def spec_wavelets_2d(L: int, K: int = KERNEL_SIZE_CARTESIAN) -> Array:  # noqa: N803
    """The ``L`` bump-steerable kernels, ``(L, K, K)``, complex. Implements M-WAV-2D.

    In Fourier space, on the N x N grid of integer frequencies ω_i in [-N/2, N/2), N = 256:
    θ_l = πl/L + π/2, q = ω R(θ_l), the radial bump B(r) with r = | ‖q‖ - ξ₀ | / ξ₀,
    ξ₀ = N/(2√2), c = 2.5, the angular part cos^(L-1) φ for |φ| < π/2, the normalisation by
    the maximum and by c_L / c_4. In pixel space: the inverse transform, the central K x K
    pixels, the mean subtracted, no renormalisation (OP-10).
    """
    n_grid = FOURIER_GRID
    omega = np.arange(-n_grid // 2, n_grid // 2, dtype=np.float64)
    w1, w2 = np.meshgrid(omega, omega, indexing="ij")
    xi0 = n_grid / (2.0 * math.sqrt(2.0))

    def steerable_constant(n: int) -> float:
        return float(
            2 ** (n - 1) * math.factorial(n - 1) / math.sqrt(n * math.factorial(2 * (n - 1)))
        )

    kernels = []
    for ell in range(L):
        theta = math.pi * ell / L + math.pi / 2
        # q = ω R(θ), a row vector times R(θ) = [[cos θ, -sin θ], [sin θ, cos θ]].
        q1 = w1 * math.cos(theta) + w2 * math.sin(theta)
        q2 = -w1 * math.sin(theta) + w2 * math.cos(theta)
        radial = _bump(np.abs(np.hypot(q1, q2) - xi0) / xi0, WIDTH_FACTOR)
        phi = np.arctan2(q2, q1)
        angular = np.where(np.abs(phi) < math.pi / 2, np.cos(phi) ** (L - 1), 0.0)
        psi_hat = radial * angular
        psi_hat = psi_hat / np.abs(psi_hat).max() * steerable_constant(L) / steerable_constant(4)
        psi = _inverse_dft(psi_hat, omega, K)
        kernels.append(psi - psi.mean())
    return np.stack(kernels)


def spec_wavelets_1d(L: int, K: int = KERNEL_SIZE_CARTESIAN) -> Array:  # noqa: N803
    """The 1D bump-steerable kernels, ``(L, K)``, complex, L = 1 or 2. Implements M-WAV-1D.

    In Fourier space, on N = 256 integer frequencies ω in [-N/2, N/2), with ξ₀ = N/2:
    ``exp(-r² / (1 - r²))`` for r = |ω - ξ₀| / ξ₀ < 1, without width factor, angular part or
    normalisation (OP-28). In pixel space: the inverse transform, the central K taps, the mean
    subtracted, no renormalisation. With L = 2 the second kernel is the conjugate of the first.
    """
    if L not in (1, 2):
        raise ValueError(f"L={L!r}: 1D data have L = 1 or L = 2 (M-WAV-1D).")
    n_grid = FOURIER_GRID
    omega = np.arange(-n_grid // 2, n_grid // 2, dtype=np.float64)
    xi0 = n_grid / 2.0
    psi = _inverse_dft(_bump(np.abs(omega - xi0) / xi0, 1.0), omega, K)
    psi = psi - psi.mean()
    return np.stack([psi, np.conj(psi)][:L])


@functools.cache
def _wavelets_cartesian(ndim: int, L: int, K: int) -> Array:  # noqa: N803
    """The wavelet bank of M-WAV-2D or M-WAV-1D, built once per ``(ndim, L, K)`` and read-only,
    so that the cached array cannot be altered."""
    bank = spec_wavelets_2d(L, K) if ndim == 2 else spec_wavelets_1d(L, K)
    bank.flags.writeable = False
    return bank


# ---------------------------------------------------------------------- downsampling


def spec_smoothing_kernel_2d() -> Array:
    """The 6 x 6 smoothing kernel, as STL writes it. Implements M-SMOOTH-2D.

    The table of maths.md: its rows 4 to 6 mirror its rows 3 to 1. It sums to 1.00000004
    (OP-59).
    """
    rows = [
        [0.00238073, -0.00275097, -0.02402609, -0.02402609, -0.00275097, 0.00238073],
        [-0.00275097, 0.0031788, 0.0277626, 0.0277626, 0.0031788, -0.00275097],
        [-0.02402609, 0.0277626, 0.2424694, 0.2424694, 0.0277626, -0.02402609],
    ]
    return np.array(rows + rows[::-1], dtype=np.float64)


def spec_smoothing_kernel_1d() -> Array:
    """The 6-tap smoothing kernel: the third row of the 2D table divided by its sum.
    Implements M-SMOOTH-1D.

    The sum is the correctly rounded one (``math.fsum``), as in STL: its last bit decides the
    pixels whose missing fraction equals τ exactly (OP-12).
    """
    row = spec_smoothing_kernel_2d()[2]
    out: Array = row / math.fsum(row)
    return out


def _smoothing_kernel(ndim: int) -> Array:
    return spec_smoothing_kernel_2d() if ndim == 2 else spec_smoothing_kernel_1d()


def spec_downsample_cartesian(x: Array, ndim: int, pbc: bool) -> Array:
    """One downsampling step of ``x`` along its last ``ndim`` axes, without mask. Implements
    M-DOWN (in 1D, the downsampling of M-SMOOTH-1D).

    ``x^(j+1)[n] = Σ_m s[m] x̃^(j)[2n + m]``, with s the smoothing kernel and x̃ the array padded
    by 2 pixels before and 3 after on each axis (OP-2), circular if ``pbc``, replicate otherwise.
    """
    _check_ndim(ndim)
    s = _smoothing_kernel(ndim)
    spatial = x.shape[x.ndim - ndim :]
    if any(n % 2 for n in spatial):
        raise ValueError(f"cannot downsample the odd sizes {spatial} (M-DATA-2D, OP-8).")
    padded = _pad(x, ndim, 2, 3, pbc)
    out = np.zeros((*x.shape[: x.ndim - ndim], *(n // 2 for n in spatial)), dtype=x.dtype)
    for m in np.ndindex(s.shape):
        window: tuple[Any, ...] = (
            ...,
            *(slice(m[i], m[i] + spatial[i], 2) for i in range(ndim)),
        )
        out = out + s[m] * padded[window]
    return out


def spec_downsample_masked(
    x: Array, invalid: NDArray[np.bool_], ndim: int, pbc: bool
) -> tuple[Array, NDArray[np.bool_]]:
    """One downsampling step of ``x`` whose pixels ``invalid`` are missing: the downsampled
    array and its invalid pixels. Implements M-DOWN-MASK.

    The invalid input pixels are set to 0, the step of M-DOWN is applied, and the result is
    divided by 1 - f, where f is the invalid mask, as 0/1, downsampled by the same step. An
    output pixel is invalid if f > τ (0.33 in 2D, 0.5 in 1D; OP-12), and holds NaN.
    """
    fraction = spec_downsample_cartesian(invalid.astype(np.float64), ndim, pbc)
    invalid_out = fraction > NAN_THRESHOLD[ndim]
    down = spec_downsample_cartesian(np.where(invalid, 0.0, x), ndim, pbc)
    with np.errstate(divide="ignore", invalid="ignore"):
        reweighted = down / (1.0 - fraction)
    return np.where(invalid_out, np.nan, reweighted), invalid_out


def _down(x: Array, invalid: Mask, ndim: int, pbc: bool) -> tuple[Array, Mask]:
    """One step, with M-DOWN-MASK when there is a mask and M-DOWN otherwise."""
    if invalid is None:
        return spec_downsample_cartesian(x, ndim, pbc), None
    return spec_downsample_masked(x, invalid, ndim, pbc)


def _linear_steps(y: Array, ndim: int, pbc: bool, steps: int, smooth: bool) -> Array:
    """``steps`` steps of M-DOWN without mask, then Φ if ``smooth``: the linear map D^steps, or
    Φ D^steps, of M-DOWN-MASK-LINEAR."""
    for _ in range(steps):
        y = spec_downsample_cartesian(y, ndim, pbc)
    return spec_smooth_cartesian(y, ndim, pbc) if smooth else y


def spec_missing_fraction_cartesian(
    invalid: NDArray[np.bool_], ndim: int, pbc: bool, steps: int, smooth: bool = False
) -> Array:
    """The missing fraction of M-DOWN-MASK-LINEAR, ``f = D^steps(m)``: the invalid pixels
    ``invalid`` of a map, as a 0/1 map, through ``steps`` steps of M-DOWN without mask, and through
    Φ after them if ``smooth`` (the Φ of M-LOWPASS: M-DOWN without the stride). Implements
    M-DOWN-MASK-LINEAR.

    No threshold is applied between the steps. With the negative taps of the smoothing kernels
    f is not a share: it leaves [0, 1]. Float64, whatever the data.
    """
    return _linear_steps(invalid.astype(np.float64), ndim, pbc, steps, smooth)


def spec_downsample_linear_cartesian(
    y: Array, invalid: Mask, ndim: int, pbc: bool, steps: int, smooth: bool = False
) -> tuple[Array, Mask]:
    """A map ``steps`` levels above its own, and its invalid pixels there, from the map ``y`` and
    its invalid pixels ``invalid``, with a mask through linear downsamplings. Implements
    M-DOWN-MASK-LINEAR, the rule of the statistics since LF52; ``spec_downsample_masked`` is that of
    1.0.0 (M-DOWN-MASK).

    ``y`` is the map a chain starts from, at its own level d₀: the field at level 0 with the
    mask of the data, or a first-layer modulus with its layer-1 mask (M-MASK). With D the step
    of M-DOWN without mask and m the 0/1 map of ``invalid``:

    - ``f = D^steps(m)`` (``spec_missing_fraction_cartesian``), and the numerator
      ``D^steps((1 - m) y)``, the map downsampled with its missing pixels set to 0. Both go down
      the levels as they are, one step at a time, with no threshold between the steps.
    - A pixel of the result is invalid where ``f > τ``, τ = 0.33 (``common.MASK_THRESHOLD``),
      in 2D as in 1D; a fraction equal to τ is valid.
    - The result is ``D^steps((1 - m) y) / (1 - f)`` at a valid pixel, where 1 - f ≥ 1 - τ, and
      0 at an invalid one: no mean reads it.
    - ``smooth``: Φ, M-DOWN without its stride (``spec_smooth_cartesian``; M-LOWPASS), is one
      more linear step after the downsamplings, on the fraction and on the numerator alike, with
      the one threshold after it.

    With ``steps = 0`` and no Φ the map and its mask are returned as they are. Without a mask
    (``invalid`` is ``None``) the result is M-DOWN repeated, and Φ if asked, and ``None``.
    """
    if steps < 0:
        raise ValueError(f"steps={steps}: pass the number of downsamplings, 0 or more.")
    if invalid is None:
        return _linear_steps(y, ndim, pbc, steps, smooth), None
    if steps == 0 and not smooth:
        return y, invalid
    fraction = spec_missing_fraction_cartesian(invalid, ndim, pbc, steps, smooth)
    numerator = _linear_steps(np.where(invalid, 0.0, y), ndim, pbc, steps, smooth)
    invalid_out: NDArray[np.bool_] = fraction > MASK_THRESHOLD
    value: Array = np.where(
        invalid_out, 0.0, numerator / np.where(invalid_out, 1.0, 1.0 - fraction)
    )
    return value, invalid_out


# ---------------------------------------------------------------------- masks and borders


def spec_mask_conv(invalid: Mask, ndim: int, pbc: bool, K: int = KERNEL_SIZE_CARTESIAN) -> Mask:  # noqa: N803
    """The invalid pixels of data filtered by a wavelet, from those of its input. Implements
    M-MASK (the rule of layers 1 and 2).

    ``(E ⋆ m) > 0``, with E the K-wide support of the wavelets, all ones: an output pixel is
    invalid if the support touches an invalid input pixel. The mask is padded like the data.
    """
    if invalid is None:
        return None
    support = np.ones((K,) * ndim)
    touched: NDArray[np.bool_] = (
        spec_correlate_cartesian(invalid.astype(np.float64), support, pbc) > 0
    )
    return touched


def spec_border_cartesian(
    history: tuple[int, ...],
    level: int,
    pbc: bool,
    K: int = KERNEL_SIZE_CARTESIAN,  # noqa: N803
) -> int:
    """The border width β, in pixels at ``level``, of data filtered at the scales ``history``
    (none, one or two). Implements M-BORDER (the fully flexible method).

    0 without filtering or with ``pbc``; ⌈2^(j-d) ⌊K/2⌋⌉ after one filtering at scale j, the
    data at level d; after two, at j2 then j3: β₁ = ⌈2^(j2-j3) ⌊K/2⌋⌉, then
    ⌈2^(j3-d) (β₁ + ⌊K/2⌋)⌉.
    """
    half = K // 2
    if pbc or not history:
        return 0
    if len(history) == 1:
        return math.ceil(2.0 ** (history[0] - level) * half)
    j2, j3 = history
    first = math.ceil(2.0 ** (j2 - j3) * half)
    return math.ceil(2.0 ** (j3 - level) * (first + half))


# ---------------------------------------------------------------------- the crop of step 2 (LF57)


def _pad_fraction(f: Array, before: int, after: int, pbc: bool) -> Array:
    """``f`` padded on every axis: circularly if ``pbc``, where the padding reads pixels of the
    level; otherwise each pixel of the padding counts 1, whatever the padding mode of the data
    (M-CROP)."""
    widths = [(before, after)] * f.ndim
    if pbc:
        return np.pad(f, widths, mode="wrap")
    return np.pad(f, widths, mode="constant", constant_values=1.0)


def spec_fraction_conv_cartesian(f: Array, kernel: Array, pbc: bool) -> Array:
    """The padded fraction after a filtering by ``kernel``, a wavelet ψ_l at its level, from the
    fraction ``f`` of its input. Implements M-CROP of ``docs/maths.md`` §1.12 ("The padded
    fraction": an operation with a kernel), with the correlation of M-CONV.

    ``f_out[n] = Σ_m |k[m]| f̃[n + m - p] / Σ_m |k[m]|``, the correlation of M-CONV with the
    moduli of the taps: p = ⌊K/2⌋ and f̃ the fraction padded by p pixels on each side, by 1
    without periodicity, circularly with it. ``f`` and ``kernel`` have the same number of axes.
    """
    moduli = np.abs(kernel)
    p = kernel.shape[0] // 2
    padded = _pad_fraction(f, p, p, pbc)
    total = np.zeros(f.shape)
    for m in np.ndindex(kernel.shape):
        window = tuple(slice(m[i], m[i] + f.shape[i]) for i in range(f.ndim))
        total = total + moduli[m] * padded[window]
    out: Array = total / moduli.sum()
    return out


def spec_fraction_down_cartesian(f: Array, pbc: bool) -> Array:
    """The padded fraction after one downsampling step, from the fraction ``f`` of its input,
    one axis (1D) or two (2D). Implements M-CROP of ``docs/maths.md`` §1.12 ("The padded
    fraction": an operation with a kernel), with M-DOWN, M-SMOOTH-2D and M-SMOOTH-1D.

    ``f_out[n] = Σ_m |s[m]| f̃[2n + m] / Σ_m |s[m]|``, the step of M-DOWN with the moduli of the
    taps of the smoothing kernel s: f̃ is the fraction padded by 2 pixels before and 3 after on
    each axis (OP-2), by 1 without periodicity, circularly with it; one pixel in two is kept on
    each axis.
    """
    ndim = f.ndim
    _check_ndim(ndim)
    if any(n % 2 for n in f.shape):
        raise ValueError(f"cannot downsample the odd sizes {f.shape} (M-DATA-2D, OP-8).")
    moduli = np.abs(_smoothing_kernel(ndim))
    padded = _pad_fraction(f, 2, 3, pbc)
    total = np.zeros(tuple(n // 2 for n in f.shape))
    for m in np.ndindex(moduli.shape):
        window = tuple(slice(m[i], m[i] + f.shape[i], 2) for i in range(ndim))
        total = total + moduli[m] * padded[window]
    out: Array = total / moduli.sum()
    return out


def spec_padded_fraction_cartesian(
    spatial_shape: tuple[int, ...],
    history: tuple[int, ...],
    level: int,
    L: int,  # noqa: N803
    pbc: bool,
    K: int = KERNEL_SIZE_CARTESIAN,  # noqa: N803
) -> Array:
    """The padded fraction f of a map at ``level``, the largest over its orientation indices,
    pixel by pixel. Implements M-CROP of ``docs/maths.md`` §1.12 ("The padded fraction").

    ``spatial_shape`` is the shape of level 0, 1D or 2D. ``history`` holds the scales of the
    wavelet filterings of the map, as in M-BORDER: none (the field, at level 0 only: above it,
    the field is the low-pass filter, not counted by the entry, and refused), one, j (W_j x), or
    two, j2 ≤ j3 (ψ_{l3} ⋆ D_{j2→j3} U_{j2} x); ``level`` is at least the last of them. From
    f = 0 on the field at level 0: a downsampling step (``spec_fraction_down_cartesian``) per
    level up to the first scale, the filtering by ψ_l at that level
    (``spec_fraction_conv_cartesian``), the modulus, which leaves f unchanged, steps up to the
    second scale, the filtering by ψ_{l3}; then steps up to ``level``. f is computed for every
    orientation index, l for one filtering, (l2, l3) for two, and the largest is kept: one
    fraction per map.
    """
    ndim = len(spatial_shape)
    _check_ndim(ndim)
    if list(history) != sorted(history) or len(history) > 2 or any(j < 0 for j in history):
        raise ValueError(f"history={history!r}: pass (), (j,) or (j2, j3) with 0 ≤ j2 ≤ j3.")
    if history and level < history[-1]:
        raise ValueError(f"level={level!r}: the map is at a level ≥ its last scale {history[-1]}.")
    if not history and level > 0:
        raise ValueError(
            f"history=() at level={level!r}: the field at a level above 0 is the low-pass filter, "
            "which M-CROP does not count; its crop is LF60's (and LF6's). Pass level=0, or a "
            "history with a wavelet filtering."
        )
    psi = _wavelets_cartesian(ndim, L, K)
    fractions = [np.zeros(spatial_shape)]  # one per orientation index reached so far
    current = 0
    for scale in history:
        for _ in range(current, scale):
            fractions = [spec_fraction_down_cartesian(f, pbc) for f in fractions]
        current = scale
        fractions = [
            spec_fraction_conv_cartesian(f, psi[ell], pbc) for f in fractions for ell in range(L)
        ]
    for _ in range(current, level):
        fractions = [spec_fraction_down_cartesian(f, pbc) for f in fractions]
    out: Array = np.max(np.stack(fractions), axis=0)
    return out


def spec_rectangle_width_cartesian(fraction: Array) -> int:
    """β, the width of the window of a map, from its padded fraction at its level, 1D or 2D.
    Implements M-CROP of ``docs/maths.md`` §1.12 ("The crop").

    The window is a rectangle: the level without β pixels at both ends of each axis, β the
    smallest width such that f ≤ ε on the whole rectangle, ε = ``CROP_EPSILON_CARTESIAN``. One
    width for every side and axis. A width with 2β ≥ the smallest size of the level leaves no
    pixel, and f ≤ ε holds on it: when no rectangle with a pixel passes, β is the smallest such
    width and the window is empty, so a mean over it is NaN. The width is never reduced to fit
    the level (the reduction of OP-13 is removed).
    """
    beta = 0
    while 2 * beta < min(fraction.shape):
        inside = fraction[tuple(slice(beta, n - beta) for n in fraction.shape)]
        if inside.max() <= CROP_EPSILON_CARTESIAN:
            return beta
        beta += 1
    return beta


def spec_crop_width_cartesian(
    spatial_shape: tuple[int, ...],
    history: tuple[int, ...],
    level: int,
    L: int,  # noqa: N803
    pbc: bool,
    K: int = KERNEL_SIZE_CARTESIAN,  # noqa: N803
) -> int:
    """β, the width of the window of a map, 1D or 2D: 0 on a periodic axis, otherwise from the
    padded fraction of the map. Implements M-CROP of ``docs/maths.md`` §1.12 ("Where", "The
    crop").

    The arguments are those of ``spec_padded_fraction_cartesian``; the width is that of
    ``spec_rectangle_width_cartesian`` on its fraction. With ``pbc`` the axis has no border, as in
    1.0.0 (the fraction is 0 there, since the padding reads pixels of the level).
    """
    if pbc:
        return 0
    fraction = spec_padded_fraction_cartesian(spatial_shape, history, level, L, pbc, K)
    return spec_rectangle_width_cartesian(fraction)


def spec_crop_window_cartesian(
    level_shape: tuple[int, ...], widths: tuple[int, ...], invalid: Mask = None
) -> NDArray[np.bool_]:
    """The window of a mean at a level, True on the pixels it reads, 1D or 2D. Implements
    M-CROP of ``docs/maths.md`` §1.12 ("A mean"), with M-MASK and M-MEAN.

    ``widths`` holds the widths of the maps of the mean: one for a map, two for a pair, whose
    covariance and two means run over the window of the pair (M-WIN, "One window per pair";
    M-COV, "The window"). The window is their intersection: the level without the largest width
    at both ends of each axis, minus the ``invalid`` pixels of the mean (the mask stays apart
    from the border). The width is not reduced: the window may be empty.
    """
    beta = max(widths)
    window = np.zeros(level_shape, dtype=bool)
    window[tuple(slice(beta, max(n - beta, beta)) for n in level_shape)] = True
    if invalid is not None:
        window = window & ~invalid
    return window


def spec_first_layer(
    x_level: Array,
    ndim: int,
    L: int,  # noqa: N803
    pbc: bool,
    K: int = KERNEL_SIZE_CARTESIAN,  # noqa: N803
) -> tuple[Array, Array]:
    """The first layer at one scale, from the field at that level, ``(Nb, Nc, *spatial)``:
    ``W = ψ_l ⋆ x^(j)`` and ``U = |W|``, ``(Nb, Nc, L, *spatial)`` each. Implements M-W1.
    """
    psi = _wavelets_cartesian(ndim, L, K)
    w = np.stack([spec_correlate_cartesian(x_level, psi[ell], pbc) for ell in range(L)], axis=2)
    return w, np.abs(w)


# ---------------------------------------------------------------------- scattering statistics


def spec_scattering(
    x: Array,
    ndim: int,
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    pbc: bool,
    invalid: Mask = None,
    cross_matrix: Any = None,
    K: int = KERNEL_SIZE_CARTESIAN,  # noqa: N803
) -> Statistics:
    """The scattering statistics S1 to S4 of ``x``, ``(Nb, Nc, *spatial)`` with NaN at its
    ``invalid`` pixels, in STL's full grids. Implements M-S1, M-S2, M-S3, M-S4 and M-CHAN, with
    the masks of M-MASK, the crop of M-CROP and the first layer of M-W1.

    Every mean is taken at the level of its arguments, over the window of M-CROP: the
    rectangle of the larger of their two widths (``spec_crop_width_cartesian``), without the
    union of their two masks (``spec_crop_window_cartesian``, ``spec_window_mean``); a window
    with no pixel gives NaN. S1 and S2 are filled for the pairs c1 ≤ c2 of ``cross_matrix``
    only; S3 and S4 for both orders of each pair. Everything is stored complex, and NaN where
    it is not computed.
    """
    _check_ndim(ndim)
    nb, nc = x.shape[:2]
    pairs = _channel_pairs(cross_matrix, nc)
    psi = _wavelets_cartesian(ndim, L, K)
    spatial = tuple(int(n) for n in x.shape[2:])

    def width(history: tuple[int, ...]) -> int:
        """The width of M-CROP of the map ``history`` at the level of its last scale."""
        return spec_crop_width_cartesian(spatial, history, history[-1], L, pbc, K)

    histories: list[tuple[int, ...]] = [(j,) for j in range(J)]
    histories += [(j2, j3) for j3 in range(J) for j2 in range(j3 + 1)]
    widths = {history: width(history) for history in histories}

    def window(
        level_shape: tuple[int, ...], histories: tuple[tuple[int, ...], ...], invalid: Mask
    ) -> NDArray[np.bool_]:
        """The window of a mean of the maps ``histories`` at a level of shape ``level_shape``."""
        found = tuple(widths[h] for h in histories)
        return spec_crop_window_cartesian(level_shape, found, invalid)

    # Layer 0: the field and its mask at each level (M-DOWN, M-DOWN-MASK).
    field, field_invalid = [x], [invalid]
    for _ in range(1, J):
        down, down_invalid = _down(field[-1], field_invalid[-1], ndim, pbc)
        field.append(down)
        field_invalid.append(down_invalid)

    # Layer 1: W_j x and U_j x at level j, and their mask (M-W1, M-MASK).
    w, u, mask1 = [], [], []
    for j in range(J):
        w_j, u_j = spec_first_layer(field[j], ndim, L, pbc, K)
        w.append(w_j)
        u.append(u_j)
        mask1.append(spec_mask_conv(field_invalid[j], ndim, pbc, K))

    # Layer 2: ψ_{l3} ⋆ D_{j→j3} U_j x at level j3, [b, c, l, l3, *spatial], and its mask.
    v: dict[tuple[int, int], Array] = {}
    mask2: dict[tuple[int, int], Mask] = {}
    for j in range(J):
        modulus, modulus_invalid = u[j], mask1[j]
        for j3 in range(j, J):
            if j3 > j:
                modulus, modulus_invalid = _down(modulus, modulus_invalid, ndim, pbc)
            v[j, j3] = np.stack(
                [spec_correlate_cartesian(modulus, psi[l3], pbc) for l3 in range(L)], axis=3
            )
            mask2[j, j3] = spec_mask_conv(modulus_invalid, ndim, pbc, K)

    s1 = np.full((nb, nc, nc, J, L), np.nan, dtype=np.complex128)
    s2 = np.full((nb, nc, nc, J, L), np.nan, dtype=np.complex128)
    s3 = np.full((nb, nc, nc, J, J, L, L), np.nan, dtype=np.complex128)
    s4 = np.full((nb, nc, nc, J, J, J, L, L, L), np.nan, dtype=np.complex128)

    for c1 in range(nc):
        for c2 in range(c1, nc):
            if not pairs[c1, c2]:
                continue
            orders = [(c1, c2)] if c1 == c2 else [(c1, c2), (c2, c1)]

            for j in range(J):
                window1 = window(w[j].shape[-ndim:], ((j,),), mask1[j])
                for ell in range(L):
                    z1, z2 = w[j][:, c1, ell], w[j][:, c2, ell]
                    if c1 == c2:
                        first = np.abs(z1)
                        second = np.abs(z1) ** 2
                    else:
                        first = spec_cross_s1_summand(z1, z2, window1)  # M-S1-EPS
                        second = z1 * np.conj(z2)
                    s1[:, c1, c2, j, ell] = spec_window_mean(first, window1)
                    s2[:, c1, c2, j, ell] = spec_window_mean(second, window1)

            for a, b in orders:
                for j3 in range(J):
                    level_shape = w[j3].shape[-ndim:]
                    for j2 in range(j3 + 1):
                        union = _union(mask2[j2, j3], mask1[j3])
                        window3 = window(level_shape, ((j2, j3), (j3,)), union)
                        for l2 in range(L):
                            for l3 in range(L):
                                product = v[j2, j3][:, a, l2, l3] * np.conj(w[j3][:, b, l3])
                                s3[:, a, b, j2, j3, l2, l3] = spec_window_mean(product, window3)
                        for j1 in range(j2 + 1):
                            union = _union(mask2[j1, j3], mask2[j2, j3])
                            window4 = window(level_shape, ((j1, j3), (j2, j3)), union)
                            for l1 in range(L):
                                for l2 in range(L):
                                    for l3 in range(L):
                                        product = v[j1, j3][:, a, l1, l3] * np.conj(
                                            v[j2, j3][:, b, l2, l3]
                                        )
                                        s4[:, a, b, j1, j2, j3, l1, l2, l3] = spec_window_mean(
                                            product, window4
                                        )
    return {"S1": s1, "S2": s2, "S3": s3, "S4": s4}


# ---------------------------------------------------------------------- centred covariances (LF33)


def spec_maps_cartesian(
    x: Array,
    ndim: int,
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    pbc: bool,
    invalid: Mask = None,
    K: int = KERNEL_SIZE_CARTESIAN,  # noqa: N803
) -> dict[str, Any]:
    """The maps whose moments the statistics take, and their masks, 1D or 2D: ``"first"[j]``,
    W_j x at level j, ``(Nb, Nc, L, *spatial)``, with ``"mask1"[j]``; ``"second"[j2, j3]``,
    ψ_{l3} ⋆ D_{j2→j3} U_{j2} x at level j3, ``(Nb, Nc, L2, L3, *spatial)``, with
    ``"mask2"[j2, j3]``. Implements the maps A₁ … A_P of M-COV, with M-W1, M-DOWN, M-DOWN-MASK
    and M-MASK.

    The steps of ``spec_scattering``, the maps kept instead of averaged: the field downsampled
    level by level, the first layer at each scale, the moduli downsampled to each level j3 ≥ j2
    and filtered again. Without a mask every mask is ``None``.
    """
    field, field_invalid = [x], [invalid]
    for _ in range(1, J):
        down, down_invalid = _down(field[-1], field_invalid[-1], ndim, pbc)
        field.append(down)
        field_invalid.append(down_invalid)
    psi = _wavelets_cartesian(ndim, L, K)
    first, moduli, mask1 = [], [], []
    for j in range(J):
        w_j, u_j = spec_first_layer(field[j], ndim, L, pbc, K)
        first.append(w_j)
        moduli.append(u_j)
        mask1.append(spec_mask_conv(field_invalid[j], ndim, pbc, K))
    second: dict[tuple[int, int], Array] = {}
    mask2: dict[tuple[int, int], Mask] = {}
    for j2 in range(J):
        modulus, modulus_invalid = moduli[j2], mask1[j2]
        for j3 in range(j2, J):
            if j3 > j2:
                modulus, modulus_invalid = _down(modulus, modulus_invalid, ndim, pbc)
            second[j2, j3] = np.stack(
                [spec_correlate_cartesian(modulus, psi[l3], pbc) for l3 in range(L)], axis=3
            )
            mask2[j2, j3] = spec_mask_conv(modulus_invalid, ndim, pbc, K)
    return {"first": first, "mask1": mask1, "second": second, "mask2": mask2}


def spec_maps_linear_cartesian(
    x: Array,
    ndim: int,
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    pbc: bool,
    invalid: Mask = None,
    K: int = KERNEL_SIZE_CARTESIAN,  # noqa: N803
) -> dict[str, Any]:
    """The maps of ``spec_maps_cartesian`` and their masks, 1D or 2D, with the masks through
    linear downsamplings: the same keys, and ``"mask0"[d]``, the invalid pixels of the field at
    level d. Implements M-DOWN-MASK-LINEAR ("Which maps", "Layer masks"), with M-W1 and M-MASK.

    Two kinds of chains (``spec_downsample_linear_cartesian``), each from its own start, with no
    threshold between its steps:

    - the field at level 0, with the mask of the data, to every level d < J: x⁽ᵈ⁾ and
      ``"mask0"[d]``. W_j x is the first layer of x⁽ʲ⁾ (M-W1), and ``"mask1"[j]`` the pixels
      whose wavelet support touches an invalid pixel of level j (M-MASK, unchanged);
    - each first-layer modulus U_{j2} at level j2, with its layer-1 mask, which is 0 or 1, to
      every level j3 ≥ j2: ``"second"[j2, j3]`` is ψ_{l3} ⋆ of that map, and ``"mask2"[j2, j3]``
      the support of its invalid pixels. At j3 = j2 the modulus and its mask are taken as they
      are.

    Without a mask every mask is ``None`` and the maps are those of ``spec_maps_cartesian``, bit
    for bit.
    """
    psi = _wavelets_cartesian(ndim, L, K)
    first, moduli, mask0, mask1 = [], [], [], []
    for j in range(J):
        field, field_invalid = spec_downsample_linear_cartesian(x, invalid, ndim, pbc, j)
        w_j, u_j = spec_first_layer(field, ndim, L, pbc, K)
        first.append(w_j)
        moduli.append(u_j)
        mask0.append(field_invalid)
        mask1.append(spec_mask_conv(field_invalid, ndim, pbc, K))
    second: dict[tuple[int, int], Array] = {}
    mask2: dict[tuple[int, int], Mask] = {}
    for j2 in range(J):
        for j3 in range(j2, J):
            modulus, modulus_invalid = spec_downsample_linear_cartesian(
                moduli[j2], mask1[j2], ndim, pbc, j3 - j2
            )
            second[j2, j3] = np.stack(
                [spec_correlate_cartesian(modulus, psi[l3], pbc) for l3 in range(L)], axis=3
            )
            mask2[j2, j3] = spec_mask_conv(modulus_invalid, ndim, pbc, K)
    return {"first": first, "mask0": mask0, "mask1": mask1, "second": second, "mask2": mask2}


def spec_windows_centred_cartesian(
    spatial_shape: tuple[int, ...],
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    pbc: bool,
    maps: dict[str, Any],
    K: int = KERNEL_SIZE_CARTESIAN,  # noqa: N803
) -> dict[str, Any]:
    """The window of every map and of every mean of the centred statistics, True on the pixels
    it reads, and whether the covariances of each level are corrected, 1D or 2D. Implements M-COV
    ("What the plan centres", "The window") and M-WIN (one window per pair), with the widths of
    M-CROP and the masks of ``maps`` (``spec_maps_linear_cartesian``; M-MASK).

    - ``"centred"[d]``: every map of level d ends with a wavelet, so the plan proves its mean
      zero exactly when its window is the whole level of a periodic domain without mask; the
      covariances of the level are corrected otherwise.
    - ``"first"[j]``: the window of the map W_j x, the rectangle of its width of M-CROP without
      its invalid pixels; ``"second"[j2, j3]``: that of ψ ⋆ D_{j2→j3} U_{j2} x. A map's window
      depends on its history only, not on its orientation or its channel.
    - ``"S1"[j]`` and ``"S2"[j]``: the window of W_j x: S1 takes no correction and keeps its own
      window, and S2 runs over the window of its map, that of S1.
    - ``"S3"[j2, j3]`` and ``"S4"[j1, j2, j3]``: the window of the pair, the intersection of the
      windows of its two maps, that is the rectangle of the larger of their two widths without
      the invalid pixels of either map (M-MASK, OP-35). Its second moment and its two means run
      over it.
    """
    level_shape = [tuple(n >> d for n in spatial_shape) for d in range(J)]
    mask1, mask2 = maps["mask1"], maps["mask2"]
    proved = pbc and mask1[0] is None

    def window(history: tuple[int, ...], level: int, invalid: Mask) -> NDArray[np.bool_]:
        width = spec_crop_width_cartesian(spatial_shape, history, level, L, pbc, K)
        return spec_crop_window_cartesian(level_shape[level], (width,), invalid)

    first = [window((j,), j, mask1[j]) for j in range(J)]
    second = {
        (j2, j3): window((j2, j3), j3, mask2[j2, j3]) for j3 in range(J) for j2 in range(j3 + 1)
    }
    s3, s4 = {}, {}
    for j3 in range(J):
        for j2 in range(j3 + 1):
            s3[j2, j3] = second[j2, j3] & first[j3]
            for j1 in range(j2 + 1):
                s4[j1, j2, j3] = second[j1, j3] & second[j2, j3]
    return {
        "centred": [not proved for _ in range(J)],
        "first": first,
        "second": second,
        "S1": list(first),
        "S2": list(first),
        "S3": s3,
        "S4": s4,
    }


def spec_statistics_centred_cartesian(
    x: Array,
    ndim: int,
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    pbc: bool,
    invalid: Mask = None,
    cross_matrix: Any = None,
    standardize: bool = True,
    K: int = KERNEL_SIZE_CARTESIAN,  # noqa: N803
) -> Statistics:
    """``mean``, ``var`` and S1 to S4 of ``x``, ``(Nb, Nc, *spatial)``, 1D or 2D, with its
    ``invalid`` pixels, in STL's full grids, centred as M-COV says. Implements M-COV, with
    M-WIN, M-CROP, M-S1 to M-S4 and M-CHAN.

    1. The data mean removed first, whatever ``standardize`` says (``common.spec_centre_data``):
       without ``standardize``, ``mean`` is μ; with it, the field is divided by sigma, μ and
       sigma are kept as ``mean_pre_std`` and ``std_pre_std``, and ``mean`` is that of the
       standardised field, 0 up to rounding, as in 1.0.0. ``var`` is the variance of the field.
    2. The maps of that field (``spec_maps_linear_cartesian``) and their windows
       (``spec_windows_centred_cartesian``).
    3. S1, auto and cross, the means of M-S1 over the window of its own map, never corrected
       (``common.spec_first_moment_window``). S2, S3 and S4 the covariances of M-S2, M-S3 and M-S4
       over the window of their pair (S2 over that of its map), ``G - m_{i|k} conj(m_{k|i})`` with
       the two means over that same window where the level is corrected, and ``G`` alone at a level
       whose means are proved zero (``common.spec_covariance_window``). An empty window gives NaN
       (OP-3); a window of one pixel gives NaN too, for S1 as for S2, S3 and S4 (M-COV, "The
       window").

    S1 and S2 are filled for the pairs c1 ≤ c2 of ``cross_matrix``, S3 and S4 for both orders of
    each pair, as in ``spec_scattering``; no normalisation and no reduction.
    """
    _check_ndim(ndim)
    nb, nc = x.shape[:2]
    pairs = _channel_pairs(cross_matrix, nc)
    field, out = spec_centre_data(x, ndim, invalid, standardize)
    maps = spec_maps_linear_cartesian(field, ndim, J, L, pbc, invalid, K)
    windows = spec_windows_centred_cartesian(x.shape[2:], J, L, pbc, maps, K)
    w, v = maps["first"], maps["second"]
    centred = windows["centred"]

    s1 = np.full((nb, nc, nc, J, L), np.nan, dtype=np.complex128)
    s2 = np.full((nb, nc, nc, J, L), np.nan, dtype=np.complex128)
    s3 = np.full((nb, nc, nc, J, J, L, L), np.nan, dtype=np.complex128)
    s4 = np.full((nb, nc, nc, J, J, J, L, L, L), np.nan, dtype=np.complex128)
    for c1 in range(nc):
        for c2 in range(c1, nc):
            if not pairs[c1, c2]:
                continue
            orders = [(c1, c2)] if c1 == c2 else [(c1, c2), (c2, c1)]
            for j in range(J):
                for ell in range(L):
                    z1, z2 = w[j][:, c1, ell], w[j][:, c2, ell]
                    if c1 == c2:
                        first = np.abs(z1)
                    else:
                        first = spec_cross_s1_summand(z1, z2, windows["S1"][j])  # M-S1-EPS
                    s1[:, c1, c2, j, ell] = spec_first_moment_window(first, windows["S1"][j])
                    s2[:, c1, c2, j, ell] = spec_covariance_window(
                        z1, z2, windows["S2"][j], centred[j]
                    )
            for a, b in orders:
                for j3 in range(J):
                    for j2 in range(j3 + 1):
                        for l2 in range(L):
                            for l3 in range(L):
                                s3[:, a, b, j2, j3, l2, l3] = spec_covariance_window(
                                    v[j2, j3][:, a, l2, l3],
                                    w[j3][:, b, l3],
                                    windows["S3"][j2, j3],
                                    centred[j3],
                                )
                        for j1 in range(j2 + 1):
                            for l1 in range(L):
                                for l2 in range(L):
                                    for l3 in range(L):
                                        s4[:, a, b, j1, j2, j3, l1, l2, l3] = (
                                            spec_covariance_window(
                                                v[j1, j3][:, a, l1, l3],
                                                v[j2, j3][:, b, l2, l3],
                                                windows["S4"][j1, j2, j3],
                                                centred[j3],
                                            )
                                        )
    return {**out, "S1": s1, "S2": s2, "S3": s3, "S4": s4}


# ---------------------------------------------------------------------- the low-pass filter (LF6)

STEPS = ("down", "psi", "phi")
"""The steps of a map's history along one Cartesian domain: a downsampling (M-DOWN, stride 2), a
wavelet ψ_l at its level (M-CONV) and the low-pass filter Φ (M-DOWN without the stride,
M-LOWPASS)."""


def spec_smooth_cartesian(x: Array, ndim: int, pbc: bool) -> Array:
    """Φ y, the smoothing of ``y`` along its last ``ndim`` axes without the stride. Implements
    M-LOWPASS ("Realisation"), with M-DOWN, M-SMOOTH-2D and M-SMOOTH-1D.

    ``Φ y[n] = Σ_m s[m] ỹ[n + m]``, with s the smoothing kernel and ỹ the array padded as M-DOWN
    pads it, 2 pixels before and 3 after on each axis, circular if ``pbc``, replicate otherwise:
    M-DOWN without its stride, so Φ y has the size of y. A complex array is smoothed part by part,
    which this real kernel does.
    """
    _check_ndim(ndim)
    s = _smoothing_kernel(ndim)
    spatial = x.shape[x.ndim - ndim :]
    padded = _pad(x, ndim, 2, 3, pbc)
    out = np.zeros(x.shape, dtype=np.result_type(x.dtype, np.float64))
    for m in np.ndindex(s.shape):
        window: tuple[Any, ...] = (..., *(slice(m[i], m[i] + spatial[i]) for i in range(ndim)))
        out = out + s[m] * padded[window]
    return out


def spec_smooth_masked_cartesian(
    x: Array, invalid: Mask, ndim: int, pbc: bool
) -> tuple[Array, Mask]:
    """Φ y with the invalid pixels ``invalid`` of y: the smoothed array and its invalid pixels.
    Implements M-LOWPASS ("With a mask"), under the rule of 1.0.0: one step of M-DOWN-MASK without
    the stride. Tensor products keep that rule (``tensor_prod.spec_smooth_masked_tensor_prod``);
    the statistics of 1D and 2D data take ``spec_downsample_linear_cartesian`` since LF52.

    The invalid pixels of y are set to 0, Φ of the result is divided by 1 - f, with f = Φ m the
    share of invalid input at each output pixel, m the invalid 0/1 mask of y; an output pixel is
    invalid where f > τ (0.33 in 2D, 0.5 in 1D; OP-12), and holds NaN. Without a mask, Φ y and
    ``None``.
    """
    if invalid is None:
        return spec_smooth_cartesian(x, ndim, pbc), None
    fraction = spec_smooth_cartesian(invalid.astype(np.float64), ndim, pbc)
    invalid_out: NDArray[np.bool_] = fraction > NAN_THRESHOLD[ndim]
    smoothed = spec_smooth_cartesian(np.where(invalid, 0.0, x), ndim, pbc)
    with np.errstate(divide="ignore", invalid="ignore"):  # 1 - f = 0 only on invalid pixels
        reweighted = smoothed / (1.0 - fraction)
    return np.where(invalid_out, np.nan, reweighted), invalid_out


def _check_history(history: tuple[str, ...]) -> None:
    if any(step not in STEPS for step in history):
        raise ValueError(f"history={history!r}: pass a tuple of the steps {STEPS}.")


def _wavelet_history(history: tuple[str, ...]) -> tuple[tuple[int, ...], int]:
    """The scales of the wavelet filterings of a history, its Φ left out, as M-CROP takes them, and
    the level the history ends at."""
    scales, level = [], 0
    for step in history:
        if step == "down":
            level += 1
        elif step == "psi":
            scales.append(level)
    return tuple(scales), level


def spec_lowpass_sides_cartesian(
    spatial_shape: tuple[int, ...],
    history: tuple[str, ...],
    L: int,  # noqa: N803
    pbc: bool,
    K: int = KERNEL_SIZE_CARTESIAN,  # noqa: N803
) -> tuple[tuple[int, int], ...]:
    """The widths at the start and at the end of each axis of the window of a map, 1D or 2D, from
    its ``history`` (the steps of ``STEPS`` from the field at level 0). Implements M-LOWPASS
    ("Windows"), with M-CROP.

    A periodic axis has no border: both widths are 0. On a non-periodic axis, β at the start and
    max(β, q) at the end, with

    - q, the number of times the low-pass filter Φ was applied: each application spoils mostly the
      last pixel of its output, where the second of the two central taps of the smoothing kernel
      falls on a padded pixel;
    - β, the width of M-CROP of the map without its Φ (``spec_crop_width_cartesian``), 0 for a map
      that no wavelet has filtered.

    So X = Φ x⁽ᴶ⁻¹⁾ loses (0, 1) and Φ U_J (0, 2); an arm Φ D U_{j₁} keeps the width of M-CROP of
    D U_{j₁} on both sides, as long as it is at least 1; a map without Φ, a wavelet map, keeps its
    width of M-CROP.
    """
    _check_history(history)
    if pbc:
        return ((0, 0),) * len(spatial_shape)
    scales, level = _wavelet_history(history)
    beta = spec_crop_width_cartesian(spatial_shape, scales, level, L, pbc, K) if scales else 0
    return ((beta, max(beta, history.count("phi"))),) * len(spatial_shape)


def spec_window_sides_cartesian(
    level_shape: tuple[int, ...],
    sides: tuple[tuple[int, int], ...],
    invalid: Mask = None,
) -> NDArray[np.bool_]:
    """The window of a map at its level, True on the pixels it reads: the level without
    ``sides[i][0]`` pixels at the start and ``sides[i][1]`` at the end of axis i, minus its
    ``invalid`` pixels. Implements M-WIN (the window of a map), with M-LOWPASS
    ("Windows"). The window of a pair is the intersection of the windows
    of its two maps."""
    window = np.zeros(level_shape, dtype=bool)
    inside = zip(level_shape, sides, strict=True)
    window[tuple(slice(lo, max(n - hi, lo)) for n, (lo, hi) in inside)] = True
    if invalid is not None:
        window = window & ~invalid
    return window


def spec_lowpass_histories_cartesian(J: int) -> dict[Any, tuple[str, ...]]:  # noqa: N803
    """The history of each map of the low-pass band, keyed as in ``spec_maps_lowpass_cartesian``:
    ``"X"``, Φ x⁽ᴶ⁻¹⁾ (J - 1 downsamplings, then Φ); j₁ < J, the arm Φ D U_{j₁} (j₁
    downsamplings, ψ, J - 1 - j₁ downsamplings, Φ); J, the arm Φ U_J (Φ twice). Implements M-LOWPASS
    ("Maps")."""
    out: dict[Any, tuple[str, ...]] = {"X": ("down",) * (J - 1) + ("phi",)}
    for j1 in range(J):
        out[j1] = ("down",) * j1 + ("psi",) + ("down",) * (J - 1 - j1) + ("phi",)
    out[J] = ("down",) * (J - 1) + ("phi", "phi")
    return out


def spec_maps_lowpass_cartesian(
    x: Array,
    ndim: int,
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    pbc: bool,
    invalid: Mask = None,
    K: int = KERNEL_SIZE_CARTESIAN,  # noqa: N803
) -> dict[str, Any]:
    """The maps of the low-pass band at level J-1, from the centred field ``x``,
    ``(Nb, Nc, *spatial)``, and their masks, 1D or 2D. Implements M-LOWPASS
    ("Maps", "With a mask"), under the rule of 1.0.0, with M-DOWN, M-DOWN-MASK, M-W1 and M-MASK;
    the statistics take ``spec_maps_lowpass_linear_cartesian`` since LF52.

    - ``"X"``: X = Φ x⁽ᴶ⁻¹⁾, ``(Nb, Nc, *spatial)``, with ``"mask_X"``, from m⁽ᴶ⁻¹⁾;
    - ``"arms"[j1]`` for j₁ < J: Φ D_{j₁→J-1} U_{j₁} x, ``(Nb, Nc, L, *spatial)``, with
      ``"mask_arms"[j1]``, from the layer-1 mask of scale j₁ brought to level J-1 by M-DOWN-MASK;
    - ``"mask_lowpass_arm"``: the mask of the arm Φ U_J, from that of X (U_J itself depends on the
      centring over the window of S1[J], so the statistics build it).

    Φ is ``spec_smooth_masked_cartesian``; every mask is ``None`` without a mask.
    """
    field, field_invalid = [x], [invalid]
    for _ in range(1, J):
        down, down_invalid = _down(field[-1], field_invalid[-1], ndim, pbc)
        field.append(down)
        field_invalid.append(down_invalid)
    lowpass, mask_lowpass = spec_smooth_masked_cartesian(field[-1], field_invalid[-1], ndim, pbc)
    arms, mask_arms = {}, {}
    for j1 in range(J):
        _, modulus = spec_first_layer(field[j1], ndim, L, pbc, K)
        modulus_invalid = spec_mask_conv(field_invalid[j1], ndim, pbc, K)
        for _ in range(j1, J - 1):
            modulus, modulus_invalid = _down(modulus, modulus_invalid, ndim, pbc)
        arms[j1], mask_arms[j1] = spec_smooth_masked_cartesian(modulus, modulus_invalid, ndim, pbc)
    mask_lowpass_arm = None
    if mask_lowpass is not None:
        fraction = spec_smooth_cartesian(mask_lowpass.astype(np.float64), ndim, pbc)
        mask_lowpass_arm = fraction > NAN_THRESHOLD[ndim]
    return {
        "X": lowpass,
        "mask_X": mask_lowpass,
        "arms": arms,
        "mask_arms": mask_arms,
        "mask_lowpass_arm": mask_lowpass_arm,
    }


def spec_maps_lowpass_linear_cartesian(
    x: Array,
    ndim: int,
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    pbc: bool,
    invalid: Mask = None,
    K: int = KERNEL_SIZE_CARTESIAN,  # noqa: N803
) -> dict[str, Any]:
    """The maps of ``spec_maps_lowpass_cartesian`` and their masks, 1D or 2D, with the masks
    through linear downsamplings: the same keys. Implements M-DOWN-MASK-LINEAR
    ("The low-pass filter"), with M-LOWPASS ("Maps"), M-W1 and M-MASK.

    Φ is one more linear step of a chain, without the stride, with one threshold after it and
    none before (``spec_downsample_linear_cartesian`` with ``smooth``):

    - ``"X"``: the chain of the field through its J - 1 downsamplings and Φ, with ``"mask_X"``;
    - ``"arms"[j1]`` for j₁ < J: the chain of U_{j₁}, from its layer-1 mask, through its
      J - 1 - j₁ downsamplings and Φ, with ``"mask_arms"[j1]``;
    - ``"mask_lowpass_arm"``: the mask of the arm Φ U_J. U_J = |X - ⟨X⟩| lives at level J - 1
      with the invalid pixels of X, which are 0 or 1, and a new chain starts from it: the arm is
      ``spec_downsample_linear_cartesian(U_J, mask_X, ndim, pbc, 0, smooth=True)``, which the
      statistics build, since U_J depends on the centring over the window of S1[J].

    Without a mask every mask is ``None`` and the maps are those of
    ``spec_maps_lowpass_cartesian``, bit for bit.
    """
    lowpass, mask_lowpass = spec_downsample_linear_cartesian(
        x, invalid, ndim, pbc, J - 1, smooth=True
    )
    arms, mask_arms = {}, {}
    for j1 in range(J):
        field, field_invalid = spec_downsample_linear_cartesian(x, invalid, ndim, pbc, j1)
        _, modulus = spec_first_layer(field, ndim, L, pbc, K)
        modulus_invalid = spec_mask_conv(field_invalid, ndim, pbc, K)
        arms[j1], mask_arms[j1] = spec_downsample_linear_cartesian(
            modulus, modulus_invalid, ndim, pbc, J - 1 - j1, smooth=True
        )
    mask_lowpass_arm = None
    if mask_lowpass is not None:
        fraction = spec_missing_fraction_cartesian(mask_lowpass, ndim, pbc, 0, smooth=True)
        mask_lowpass_arm = fraction > MASK_THRESHOLD
    return {
        "X": lowpass,
        "mask_X": mask_lowpass,
        "arms": arms,
        "mask_arms": mask_arms,
        "mask_lowpass_arm": mask_lowpass_arm,
    }


def spec_windows_lowpass_cartesian(
    spatial_shape: tuple[int, ...],
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    pbc: bool,
    maps: dict[str, Any],
    K: int = KERNEL_SIZE_CARTESIAN,  # noqa: N803
) -> dict[str, Any]:
    """The windows of the low-pass band at level J-1, True on the pixels a mean reads, and what
    the plan proves, 1D or 2D. Implements M-LOWPASS ("Windows"), M-WIN
    (one window per pair) and M-COV ("What the plan centres"), with the masks of ``maps``
    (``spec_maps_lowpass_linear_cartesian``).

    - ``"maps"``: the window of each map, keyed ``"X"``, j₁ < J (the arm Φ D U_{j₁}) and J (the
      arm Φ U_J, whose input U_J has the mask of X): the rectangle of its widths
      (``spec_lowpass_sides_cartesian`` on its history, ``spec_lowpass_histories_cartesian``)
      without its invalid pixels. U_J has the window of X.
    - ``"S1"`` and ``"S2"``: the window of X, that of S1[J] and of the centring of U_J.
    - ``"S3"[j1]``, j₁ ≤ J: the pair (arm j₁, X), the intersection of their windows; ``"S4"[j1,
      j2]``, j₁ ≤ j₂ ≤ J: the pair of the two arms.
    - ``"proved"``: the plan proves ⟨X⟩ = 0 on a periodic domain without mask (M-COV); no arm's
      mean is proved zero.
    """
    level_shape = tuple(n >> (J - 1) for n in spatial_shape)
    histories = spec_lowpass_histories_cartesian(J)
    masks: dict[Any, Mask] = {"X": maps["mask_X"], J: maps["mask_lowpass_arm"], **maps["mask_arms"]}
    windows = {
        key: spec_window_sides_cartesian(
            level_shape,
            spec_lowpass_sides_cartesian(spatial_shape, history, L, pbc, K),
            masks[key],
        )
        for key, history in histories.items()
    }
    return {
        "maps": windows,
        "S1": windows["X"],
        "S2": windows["X"],
        "S3": {j1: windows[j1] & windows["X"] for j1 in range(J + 1)},
        "S4": {(j1, j2): windows[j1] & windows[j2] for j2 in range(J + 1) for j1 in range(j2 + 1)},
        "proved": pbc and maps["mask_X"] is None,
    }


ZERO_TERMS_SEED = 1217
"""The seed of the oracle's own random fields in ``spec_zero_lowpass_pairs_cartesian``."""

ZERO_TERMS_THRESHOLD = 1e-10
"""A covariance is 0 whatever the data when it is below this share of its operands, on every
random field (M-LOWPASS, "Terms that are 0 whatever the data")."""

ZERO_TERMS_DRAWS = 64
"""The number of random fields of ``spec_zero_lowpass_pairs_cartesian``. A covariance can vanish
for a share of the inputs without vanishing for all: on a window of 3 pixels, an arm that is a
ramp has no covariance with a Φ U_J that is symmetric there, which 3 fields in 4 gave in one
periodic 1D case of 16 pixels, J = 3. Two fields left that pair out; 64 make it unlikely."""


def spec_zero_lowpass_pairs_cartesian(
    spatial_shape: tuple[int, ...],
    ndim: int,
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    pbc: bool,
    invalid: Mask = None,
    K: int = KERNEL_SIZE_CARTESIAN,  # noqa: N803
) -> set[tuple[Any, ...]]:
    """The pairs that hold the arm Φ U_J, ``("S3", J, J)`` and ``("S4", j1, J, J)``, whose
    covariance is 0 whatever the data, 1D or 2D. Implements M-LOWPASS ("Terms that are 0 whatever
    the data").

    :data:`ZERO_TERMS_DRAWS` random fields, from :data:`ZERO_TERMS_SEED`, give the maps and
    windows of the low-pass band (``spec_maps_lowpass_linear_cartesian``,
    ``spec_windows_lowpass_cartesian``) and Φ U_J, as ``spec_statistics_lowpass_cartesian``
    builds them. A pair is 0 whatever the data where its covariance over its window, divided by
    the square root of the product of the mean squares of its operands there, is below
    :data:`ZERO_TERMS_THRESHOLD` for every field and every orientation. A window of fewer than
    two pixels is left to M-COV ("The window").
    """
    rng = np.random.default_rng(ZERO_TERMS_SEED)
    x = rng.standard_normal((ZERO_TERMS_DRAWS, 1, *spatial_shape))
    field, _ = spec_centre_data(x, ndim, invalid, False)
    maps = spec_maps_lowpass_linear_cartesian(field, ndim, J, L, pbc, invalid, K)
    windows = spec_windows_lowpass_cartesian(spatial_shape, J, L, pbc, maps, K)
    lowpass = np.nan_to_num(maps["X"][:, 0])
    if not windows["proved"]:
        centre = spec_window_mean(lowpass, windows["S1"])
        lowpass = lowpass - centre.reshape(*centre.shape, *(1,) * ndim)
    arm = spec_downsample_linear_cartesian(
        np.abs(lowpass), maps["mask_X"], ndim, pbc, 0, smooth=True
    )[0]

    def relative(a: Array, b: Array, window: NDArray[np.bool_]) -> float:
        """The largest |Cov(a, b)| / √(⟨a²⟩⟨b²⟩) over ``window``, ``a`` ``(Nb, n, *spatial)``
        and ``b`` ``(Nb, *spatial)``."""
        first, second = a[..., window], b[..., window][:, None]
        covariance = (first * second).mean(-1) - first.mean(-1) * second.mean(-1)
        scale = np.sqrt((first**2).mean(-1) * (second**2).mean(-1))
        # An operand 0 over the window: the covariance is 0 as well.
        safe = np.where(scale > 0, scale, 1.0)
        return float(np.max(np.where(scale > 0, np.abs(covariance) / safe, 0.0)))

    pairs: dict[tuple[Any, ...], tuple[Array, Array, NDArray[np.bool_]]] = {
        ("S3", J, J): (arm[:, None], lowpass, windows["S3"][J]),
        **{
            ("S4", j1, J, J): (
                arm[:, None] if j1 == J else np.nan_to_num(maps["arms"][j1][:, 0]),
                arm,
                windows["S4"][j1, J],
            )
            for j1 in range(J + 1)
        },
    }
    return {
        key
        for key, (a, b, window) in pairs.items()
        if window.sum() >= 2 and relative(a, b, window) < ZERO_TERMS_THRESHOLD
    }


def spec_statistics_lowpass_cartesian(
    x: Array,
    ndim: int,
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    pbc: bool,
    invalid: Mask = None,
    cross_matrix: Any = None,
    standardize: bool = True,
    K: int = KERNEL_SIZE_CARTESIAN,  # noqa: N803
) -> Statistics:
    """``mean``, ``var`` and S1 to S4 of ``x``, ``(Nb, Nc, *spatial)``, 1D or 2D, with the
    low-pass filter as the scale J, in full grids with J + 1 scales, centred as M-COV says.
    Implements M-LOWPASS ("Index", "Statistics", "Which combinations",
    "Storage", "Windows"), with M-COV, M-WIN, M-S1 to M-S4 and M-CHAN.

    - The wavelet terms, every j < J and every S3 and S4 with j₃ < J, and ``mean`` and ``var``:
      those of ``spec_statistics_centred_cartesian`` (LF33), unchanged.
    - The scale J, orientation 0 (the other orientations NaN), from the maps of
      ``spec_maps_lowpass_linear_cartesian`` over the windows of ``spec_windows_lowpass_cartesian``:
      - X centred first over the window of S1[J], X - ⟨X⟩, unless the plan proves ⟨X⟩ = 0;
        U_J = |X - ⟨X⟩| and its arm Φ U_J (``spec_downsample_linear_cartesian``, the mask of X);
      - S1[J] = ⟨U_J⟩, and the cross S1 of M-S1 on X - ⟨X⟩, never corrected;
      - S2[J] = Cov(X, X); S3[j₁, l₁; J] = Cov(Φ D U_{j₁, l₁}, X) for j₁ < J and
        S3[J; J] = Cov(Φ U_J, X); S4[j₁, l₁, j₂, l₂; J] = Cov(Φ D U_{j₁, l₁}, Φ D U_{j₂, l₂}) for
        j₁ ≤ j₂ < J, S4[j₁, l₁, J; J] = Cov(Φ D U_{j₁, l₁}, Φ U_J) and S4[J, J; J] =
        Cov(Φ U_J, Φ U_J): each over the window of its pair, G and both means alike
        (``common.spec_covariance_window``), with no correction where the plan proves the mean of
        X zero (S2 and S3 on a periodic domain without mask), corrected otherwise. An empty
        window gives NaN (OP-3); a window of one pixel gives NaN too, for S1 as for S2, S3 and
        S4 (M-COV, "The window"; ``common.spec_first_moment_window``).
      - The pairs whose covariance is 0 whatever the data give NaN too
        (``spec_zero_lowpass_pairs_cartesian``; M-LOWPASS, "Terms that are 0 whatever the
        data").

    The pairs of channels as in ``spec_statistics_centred_cartesian``; no normalisation, no
    reduction.
    """
    _check_ndim(ndim)
    nb, nc = x.shape[:2]
    pairs = _channel_pairs(cross_matrix, nc)
    wavelet = spec_statistics_centred_cartesian(
        x, ndim, J, L, pbc, invalid, cross_matrix, standardize, K
    )
    field, _ = spec_centre_data(x, ndim, invalid, standardize)
    maps = spec_maps_lowpass_linear_cartesian(field, ndim, J, L, pbc, invalid, K)
    windows = spec_windows_lowpass_cartesian(x.shape[2:], J, L, pbc, maps, K)
    proved = windows["proved"]
    lowpass = maps["X"]
    if not proved:
        centre = spec_window_mean(lowpass, windows["S1"])
        lowpass = lowpass - centre.reshape(*centre.shape, *(1,) * ndim)
    modulus = np.abs(lowpass)
    arms = dict(maps["arms"])
    # The arm Φ U_J, one orientation, (Nb, Nc, 1, *spatial) like the other arms.
    arms[J] = spec_downsample_linear_cartesian(modulus, maps["mask_X"], ndim, pbc, 0, smooth=True)[
        0
    ][:, :, None]
    n_orient = {j1: (L if j1 < J else 1) for j1 in range(J + 1)}

    s1 = np.full((nb, nc, nc, J + 1, L), np.nan, dtype=np.complex128)
    s2 = np.full((nb, nc, nc, J + 1, L), np.nan, dtype=np.complex128)
    s3 = np.full((nb, nc, nc, J + 1, J + 1, L, L), np.nan, dtype=np.complex128)
    s4 = np.full((nb, nc, nc, J + 1, J + 1, J + 1, L, L, L), np.nan, dtype=np.complex128)
    s1[:, :, :, :J] = wavelet["S1"]
    s2[:, :, :, :J] = wavelet["S2"]
    s3[:, :, :, :J, :J] = wavelet["S3"]
    s4[:, :, :, :J, :J, :J] = wavelet["S4"]
    for c1 in range(nc):
        for c2 in range(c1, nc):
            if not pairs[c1, c2]:
                continue
            z1, z2 = lowpass[:, c1], lowpass[:, c2]
            # The auto S1, or the cross S1 of M-S1-EPS.
            cross = c1 != c2
            first = spec_cross_s1_summand(z1, z2, windows["S1"]) if cross else np.abs(z1)
            s1[:, c1, c2, J, 0] = spec_first_moment_window(first, windows["S1"])
            s2[:, c1, c2, J, 0] = spec_covariance_window(z1, z2, windows["S2"], not proved)
            for a, b in [(c1, c2)] if c1 == c2 else [(c1, c2), (c2, c1)]:
                for j1 in range(J + 1):
                    for l1 in range(n_orient[j1]):
                        s3[:, a, b, j1, J, l1, 0] = spec_covariance_window(
                            arms[j1][:, a, l1], lowpass[:, b], windows["S3"][j1], not proved
                        )
                for j2 in range(J + 1):
                    for j1 in range(j2 + 1):
                        for l1 in range(n_orient[j1]):
                            for l2 in range(n_orient[j2]):
                                s4[:, a, b, j1, j2, J, l1, l2, 0] = spec_covariance_window(
                                    arms[j1][:, a, l1],
                                    arms[j2][:, b, l2],
                                    windows["S4"][j1, j2],
                                    True,
                                )
    # The pairs 0 whatever the data are left out, NaN (M-LOWPASS).
    zero = spec_zero_lowpass_pairs_cartesian(x.shape[2:], ndim, J, L, pbc, invalid, K)
    for key in zero:
        if key[0] == "S3":
            s3[:, :, :, J, J] = np.nan
        else:
            s4[:, :, :, key[1], J, J] = np.nan
    return {**wavelet, "S1": s1, "S2": s2, "S3": s3, "S4": s4}


# ---------------------------------------------------------------------- apply


def spec_apply(
    array: Any,
    ndim: int,
    pbc: bool,
    mask: Any = None,
    J: int | None = None,  # noqa: N803
    L: int | None = None,  # noqa: N803
    *,
    norm: str = "self",
    ref: Statistics | None = None,
    ref_batch_mean: bool = False,
    standardize: bool = True,
    cross_matrix: Any = None,
    iso: bool = False,
    angular_fourier: bool = False,
    angular_harmonics: int | None = None,
    scale_cosine: bool = False,
    scale_harmonics: int | None = None,
    dj: int | None = None,
    flatten: bool = False,
    compute_PS: bool = False,  # noqa: N803
    n_bins: int | None = None,
    Jmin: int = 0,  # noqa: N803
    spectrum_method: str = "auto",
) -> Statistics:
    """The statistics of ``array``: the whole of ``apply``, in its order. Implements M-ORDER.

    1. promotion to ``(Nb, Nc, …)`` and channel pairs (M-DATA-2D, M-DATA-1D, M-CHAN);
    2. to 4. ``spec_statistics_lowpass_cartesian`` (M-LOWPASS, M-COV, M-WIN; since LF6): the data
       mean removed first, the standardisation if asked (M-STD), ``mean`` and ``var`` (M-MOM,
       ``var`` the variance), and the scattering statistics S1 to S4 (M-S1 to M-S4), centred where
       the plan cannot prove a zero mean, with the low-pass filter as their last scale J;
    5. the power spectrum, if asked (``compute_PS``): ``spectra.spec_spectra_frequency_2d`` on 2D
       data (M-PS-2D) and ``spectra.spec_spectra_frequency_1d`` on 1D data (M-PS-1D), each mode at
       its physical frequency (M-PS-FREQ; since LF49), on the field at full
       resolution, after the standardisation, with the J of the operator,
       the pairs of ``cross_matrix``, ``Jmin``, ``n_bins`` and ``spectrum_method`` (the
       automatic choice by default, from ``pbc`` and the NaN of the field), under ``"PS"``;
    6. normalisation (M-NORM): ``norm="self"`` by the statistics themselves, ``norm="ref"`` by
       ``ref``, the ``"reference"`` of other statistics, ``norm="none"`` not at all;
    7. the reductions asked for, in the order ``iso``, ``angular_fourier``, ``scale_cosine``
       (M-RED-ISO, M-RED-ANG, M-RED-SCALE), consistent with the conjugation of the orientations
       across π (M-RED-CONJUGATION; ``common.spec_iso_conjugation`` and
       ``common.spec_angular_fourier_conjugation``; since LF32), with the terms at J as M-LOWPASS
       says;
    8. the flattening, if asked, under ``"vector"``: the canonical set as one real vector
       (M-CANON, "The vector"; ``common.spec_flatten_canonical`` on the sets of
       ``spec_canonical_sets_cartesian``, or, for reduced statistics, on those of
       ``common.spec_canonical_sets_reduced``, M-RED-CONJUGATION).

    Returns the families, the ``"reference"`` used (``None`` with ``norm="none"``) and, with
    ``standardize``, ``"mean_pre_std"`` and ``"std_pre_std"``. J and L default to M-DEF and
    M-DEF-1D; ``norm`` is ``"self"`` by default, as in M-DEF; ``standardize`` is True by default,
    as in M-DEF (OP-120; STL: False).

    ``compute_PS`` is False by default, so that without it every value is that of the
    statistics alone; ``n_bins``, ``Jmin`` and ``spectrum_method`` other than their defaults
    need it, and it needs J ≥ 2 + Jmin (decisions of the maintainer on #148).
    """
    spatial = np.shape(array)[-ndim:]
    defaults = spec_defaults(tuple(int(n) for n in spatial))
    n_scales = defaults["J"] if J is None else J
    n_orient = defaults["L"] if L is None else L
    if norm not in ("self", "ref", "none"):
        raise ValueError(f'norm={norm!r}: pass "self", "ref" or "none" (M-NORM).')
    if norm == "self" and ref is not None:
        raise ValueError('norm="self" takes no reference (M-NORM).')
    if norm == "ref" and ref is None:
        raise ValueError('norm="ref" needs a reference (M-NORM).')
    _check_normalization(cross_matrix, norm, bool(compute_PS))
    if scale_cosine and not iso:
        raise ValueError("scale_cosine is defined after iso only (M-RED-SCALE).")
    if not compute_PS and (n_bins is not None or Jmin != 0 or spectrum_method != "auto"):
        raise ValueError(
            "n_bins, Jmin and spectrum_method act only with compute_PS=True (M-PS-2D); pass "
            "compute_PS=True or leave them at their defaults."
        )
    if compute_PS and n_scales < 2 + Jmin:
        raise ValueError(
            f"J={n_scales} < 2 + Jmin = {2 + Jmin}: the spectrum needs J >= 2 + Jmin (M-PS-2D, "
            "M-PS-1D, OP-93); pass compute_PS=False or use larger data."
        )

    x, invalid = spec_data(array, ndim, n_scales, mask, pbc)  # 1
    # 2 to 4: the data mean removed first, the standardisation, mean and var, and S1 to S4,
    # centred where the plan cannot prove a zero mean (M-COV, M-WIN; LF33), with the low-pass
    # filter as their last scale (M-LOWPASS; LF6).
    out: Statistics = spec_statistics_lowpass_cartesian(
        x, ndim, n_scales, n_orient, pbc, invalid, cross_matrix, standardize
    )
    if compute_PS:  # 5, on the field after the standardisation, as in 1.0.0 (M-COV)
        field = spec_standardize(x, ndim, invalid)[0] if standardize else x
        spec_spectra = (
            spectra.spec_spectra_frequency_2d if ndim == 2 else spectra.spec_spectra_frequency_1d
        )
        out["PS"] = spec_spectra(field, pbc, n_scales, Jmin, n_bins, spectrum_method, cross_matrix)[
            "PS"
        ]
    out["reference"] = None
    if norm != "none":  # 6
        # ref is None exactly with norm="self", checked above (M-NORM).
        reference = spec_reference(out, ref_batch_mean) if ref is None else ref
        out = {**spec_normalize(out, reference), "reference": reference}
    # 7. The orientations of 2D data are rotations; those of 1D data are not (M-RED-CONJUGATION).
    rotation = ndim == 2
    if iso:
        out = spec_iso_conjugation(out, rotation=rotation)
    if angular_fourier:
        out = spec_angular_fourier_conjugation(out, angular_harmonics, iso, rotation=rotation)
    if scale_cosine:
        out = spec_scale_cosine_lowpass(out, scale_harmonics, dj)
    if flatten and (iso or angular_fourier):  # 8, the canonical set of reduced statistics
        sets = spec_canonical_sets_reduced(
            n_scales, n_orient, rotation, x.shape[1], cross_matrix, iso, angular_fourier,
            angular_harmonics, scale_cosine, scale_harmonics, dj,
        )  # fmt: skip
        out["vector"] = spec_flatten_canonical(out, sets)
    elif flatten:  # 8, the canonical set
        sets = spec_canonical_sets_cartesian(ndim, n_scales, n_orient, x.shape[1], cross_matrix)
        out["vector"] = spec_flatten_canonical(out, sets)
    return out


# ---------------------------------------------------------------------- a mask per batch element


def spec_apply_batch_cartesian(
    array: Any,
    ndim: int,
    pbc: bool,
    mask: Any = None,
    J: int | None = None,  # noqa: N803
    L: int | None = None,  # noqa: N803
    *,
    norm: str = "self",
    ref: Statistics | None = None,
    ref_batch_mean: bool = False,
    standardize: bool | str = True,
    cross_matrix: Any = None,
    compute_PS: bool = False,  # noqa: N803
    spectrum_method: str = "auto",
    n_bins: int | None = None,
    Jmin: int = 0,  # noqa: N803
    **reductions: Any,
) -> Statistics:
    """The statistics of 1D or 2D data whose batch elements can each have a mask of their own.
    Implements M-MASK-BATCH, ahead of its engine (LF54).

    The arguments are those of ``spec_apply`` but ``flatten``; ``mask`` is one map, or one per
    batch element, read from the NaN of the array when it is not given
    (``common.spec_mask_batch``); ``standardize`` can also be ``"batch"``
    (``common.spec_standardize_batch``); ``reductions`` are the reductions asked for.

    - Without a mask, or with one that the batch shares: ``spec_apply`` on the whole batch.
    - With a mask per element, each element's statistics are those ``spec_apply`` gives of that
      element alone, its power spectrum with the estimator of the batch, that of data with missing
      pixels. A coefficient that is not computed for an element alone is NaN there, and there only.
      ``"present"`` says which elements have each coefficient of ``mean``, ``var`` and S1 to S4,
      after the normalisation and before the reductions (``common.spec_stack_batch``). An element
      that has no coefficient of a family raises an error.
    - With ``ref_batch_mean``, the reference is the mean over the elements that have the
      coefficient (``common.spec_mean_batch``). A coefficient of an element whose own S2 is not
      computed is then divided by that of the others, and kept.
    - The mean over the batch of the result is ``common.spec_statistics_mean_batch``.
    - The vector is ``common.spec_flatten_canonical`` of the result: family by family, each
      holding every element in turn, with the coefficients that the element has.
    """
    _check_ndim(ndim)
    x = np.asarray(array)
    x = np.array(x, dtype=np.float64).reshape((1,) * (ndim + 2 - x.ndim) + x.shape)
    invalid = spec_mask_batch(x, ndim, mask)
    if not (isinstance(standardize, bool | np.bool_) or standardize == "batch"):
        raise ValueError(f'standardize={standardize!r}: pass True, "batch" or False (M-STD).')
    if "flatten" in reductions:
        raise ValueError(
            "flatten is not an option here: flatten the result with "
            "common.spec_flatten_canonical (M-MASK-BATCH)."
        )
    if not compute_PS and (n_bins is not None or Jmin != 0 or spectrum_method != "auto"):
        raise ValueError(
            "n_bins, Jmin and spectrum_method act only with compute_PS=True (M-PS-2D); pass "
            "compute_PS=True or leave them at their defaults."
        )
    removed: Statistics = {}
    if standardize == "batch":
        x, mu, sigma = spec_standardize_batch(x, ndim, invalid)
        removed = {"mean_pre_std": mu, "std_pre_std": sigma}
    of_each_map = standardize != "batch" and bool(standardize)
    if invalid is None or invalid.ndim == ndim:
        whole = spec_apply(
            x, ndim, pbc, invalid, J, L, norm=norm, ref=ref, ref_batch_mean=ref_batch_mean,
            standardize=of_each_map, cross_matrix=cross_matrix, compute_PS=compute_PS,
            n_bins=n_bins, Jmin=Jmin, spectrum_method=spectrum_method, **reductions,
        )  # fmt: skip
        return {**whole, **removed}
    spectrum = {}
    if compute_PS:  # one estimator for the batch, which has missing pixels
        method = spectra.spec_spectrum_method_2d(True, pbc, spectrum_method)
        spectrum = {"compute_PS": True, "n_bins": n_bins, "Jmin": Jmin, "spectrum_method": method}

    def element(e: int, field: Array, **options: Any) -> Statistics:
        own = invalid[e] if invalid[e].any() else None
        try:
            return spec_apply(
                field[e : e + 1], ndim, pbc, own, J, L, cross_matrix=cross_matrix, **options
            )
        except ValueError as error:
            raise ValueError(f"batch element {e}: {error}") from error

    out = spec_stack_batch(
        x, element, spectrum, reductions, norm=norm, ref=ref, ref_batch_mean=ref_batch_mean,
        standardize=of_each_map,
    )  # fmt: skip
    return {**out, **removed}


# ---------------------------------------------------------------------- canonical set


def spec_canonical_sets_cartesian(
    ndim: int,
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    n_channels: int = 1,
    cross_matrix: Any = None,
) -> dict[str, dict[str, Array]]:
    """The canonical set of S1 to S4 of 1D or 2D data, on their full grids with J + 1 scales.
    Implements M-CANON ("2D and HEALPix", "1D").

    ``common.spec_canonical_sets`` for one block. In 2D no orientation is the conjugate of
    another: the L orientations cover [0, π). In 1D with L = 2, l = 1 is the conjugate filter
    (M-WAV-1D): only l = 0 is kept, and the set is that of L = 1. ``spec_apply`` returns the full
    grids of M-CHAN, and flattens this set (M-CANON, "The vector").
    """
    _check_ndim(ndim)
    return spec_canonical_sets([J], [L], [ndim == 1 and L == 2], n_channels, cross_matrix)
