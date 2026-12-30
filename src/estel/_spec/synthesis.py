# AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval.
"""The oracle of three definitions of the syntheses, on 2D data: the frequency cut (M-SYN-NYQ), the
Gaussian start (M-SYN-INIT) and the filtered variable (M-SYN-PRECOND) of section 5 of
``docs/maths.md``.

A second implementation of the mathematics, written to be read against ``docs/maths.md`` rather
than to be fast (reference, §4.2): float64, NumPy and the standard library only, nothing from the
rest of ``estel``. The rest of the syntheses (the target, the loss, L-BFGS, the de-standardisation,
the checkpoints) has no oracle, by decision.

**Conventions.**

- Fields are ``(..., N1, N2)``, real; the transforms use the full complex plane (``np.fft.fft2``,
  not normalised), and a mode is **k** = (k₁, k₂), of frequency |**f**(**k**)| =
  √((k₁/N₁)² + (k₂/N₂)²) cycles per pixel (``spec_mode_frequencies_2d``, of M-PS-FREQ, whose modes
  kept are those of M-SYN-NYQ).
- A power law P(f) = A f^(-β) is the pair (β, A), one per channel and per row of the reference of
  the target: ``(Nr, Nc)``, with Nr = 1 or one row per field.
- ``shape`` is (N1, N2), the shape of the running fields ("The grid" of M-SYN-INIT).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .cartesian import spec_smoothing_kernel_2d, spec_wavelets_2d
from .spectra import spec_mode_frequencies_2d

Array = NDArray[Any]

LARGEST_INDEX_2D = 4.0
"""The largest index β of the law; its opposite is the smallest one read from S2 (M-SYN-INIT)."""
VARIABLE_INDEX_2D = 2.0
"""β₀, the index of the spectrum of the variable (M-SYN-PRECOND)."""


# ---------------------------------------------------------------------- the frequency cut


def spec_prefilter_2d(field: Array) -> Array:
    """``field`` without its modes beyond ½ cycle per pixel. Implements M-SYN-NYQ.

    A mode is kept when 4 (k₁² N₂² + k₂² N₁²) ≤ N₁² N₂², in integers; the others are set to 0.
    """
    _, kept = spec_mode_frequencies_2d(field.shape[-2:])
    out: Array = np.fft.ifft2(np.where(kept, np.fft.fft2(field), 0.0)).real
    return out


# ---------------------------------------------------------------------- the law of the start


def _slope(x: Array, y: Array) -> float:
    """The least-squares slope of ``y`` on ``x``, each point with the same weight."""
    dx, dy = x - x.mean(), y - y.mean()
    return float((dx * dy).sum() / (dx * dx).sum())


def _check_positive(values: Array, name: str) -> None:
    if not (values > 0.0).all():
        raise ValueError(
            f"a value of {name} is not positive, so the power law does not exist (M-SYN-INIT); use "
            "the start of spec_start_white."
        )


def _sum_of_powers(shape: tuple[int, ...], beta: float, only_kept: bool) -> float:
    """Σ |**f**(**k**)|^(-β) over the modes **k** ≠ 0, all of them or those kept by the cut."""
    frequency, kept = spec_mode_frequencies_2d(shape)
    total = 0.0
    for mode in np.ndindex(frequency.shape):
        if frequency[mode] > 0.0 and (kept[mode] or not only_kept):
            total += float(frequency[mode]) ** -beta
    return total


def spec_index_spectrum_2d(spectrum: Array, centers: Array) -> Array:
    """β, the index of the law fitted on the binned spectrum, ``(...)``. Implements M-SYN-INIT
    ("Power law", "The index").

    ``spectrum`` is ``(..., n_b)``, the binned auto spectrum of the standardised target, and
    ``centers`` the centres c_b of its bins. β = min(β_ls, β_med, 4), with β_ls the opposite of the
    least-squares slope of ln PS_b on ln c_b over the bins, and β_med the median of the n_b - 1
    opposite slopes between neighbouring bins, -(ln PS_{b+1} - ln PS_b) / (ln c_{b+1} - ln c_b): the
    middle one, or the mean of the two middle ones when their number is even. With a single bin
    there is no slope, and β = 0.
    """
    _check_positive(spectrum, "the spectrum")
    n_bins = spectrum.shape[-1]
    beta = np.zeros(spectrum.shape[:-1])
    if n_bins == 1:
        return beta
    x = np.log(centers)
    for row in np.ndindex(beta.shape):
        y = np.log(spectrum[row])
        slopes = sorted(-(y[b + 1] - y[b]) / (x[b + 1] - x[b]) for b in range(n_bins - 1))
        middle = len(slopes) // 2
        if len(slopes) % 2 == 1:
            median = slopes[middle]
        else:
            median = (slopes[middle - 1] + slopes[middle]) / 2.0
        beta[row] = min(-_slope(x, y), median, LARGEST_INDEX_2D)
    return beta


def spec_scale_gains_2d(shape: tuple[int, ...], J: int, L: int) -> Array:  # noqa: N803
    """G_j(**k**), what the S2 of each wavelet scale reads of a mode of unit power,
    ``(J, N1, N2)``. Implements M-SYN-INIT ("Without a spectrum").

    G_j(**k**) = Π_{i<j} |ŝ(2^i **f**)|² · (1/L) Σ_l |ψ̂_l(2^j **f**)|², with ŝ and ψ̂_l the transfer
    functions Σ_m w[m] exp(2πi **f**·m) of the smoothing kernel (M-SMOOTH-2D) and of the wavelets
    (M-WAV-2D), summed tap by tap. The origin of the taps changes a phase, not a modulus.
    """
    n1, n2 = shape
    f1 = np.fft.fftfreq(n1)[:, None]
    f2 = np.fft.fftfreq(n2)[None, :]

    def power(kernel: Array, level: int) -> Array:
        """|ŵ(2^level **f**)|² at every mode."""
        transfer = np.zeros((n1, n2), dtype=np.complex128)
        for m1, m2 in np.ndindex(kernel.shape):
            phase = 2.0**level * (f1 * m1 + f2 * m2)
            transfer = transfer + kernel[m1, m2] * np.exp(2j * np.pi * phase)
        out: Array = np.abs(transfer) ** 2
        return out

    smoothing, wavelets = spec_smoothing_kernel_2d(), spec_wavelets_2d(L)
    gains = []
    for j in range(J):
        gain = np.zeros((n1, n2))
        for ell in range(L):
            gain = gain + power(wavelets[ell], j) / L
        for i in range(j):
            gain = gain * power(smoothing, i)
        gains.append(gain)
    return np.stack(gains)


def spec_index_scales_2d(s2: Array, shape: tuple[int, ...]) -> Array:
    """β, the index of the law read from S2, ``(...)``. Implements M-SYN-INIT ("Without a
    spectrum").

    ``s2`` is ``(..., J, L)``, the auto S2 of the standardised target at its J wavelet scales, the
    low-pass scale left out; S2[j] is its mean over the orientations. β is such that the
    least-squares slope over 0 ≤ j < J of ln S2[j] - ln M_j(β) is 0, with
    M_j(β) = (1/(N₁N₂)) Σ_{**k** ≠ 0 kept} G_j(**k**) |**f**(**k**)|^(-β) (``spec_scale_gains_2d``).
    It is found by bisection between -4 and 4, taking the slope to fall as β grows; it is the
    nearer bound when the slope does not vanish between them, and 0 with J = 1.
    """
    J, L = s2.shape[-2:]  # noqa: N806
    s2 = s2.mean(axis=-1)
    _check_positive(s2, "S2")
    beta = np.zeros(s2.shape[:-1])
    if J == 1:
        return beta
    frequency, kept = spec_mode_frequencies_2d(shape)
    used = kept & (frequency > 0.0)
    gains = spec_scale_gains_2d(shape, J, L)

    def slope(measured: Array, index: float) -> float:
        expected = [
            (g[used] * frequency[used] ** -index).sum() / (shape[0] * shape[1]) for g in gains
        ]
        return _slope(np.arange(J, dtype=np.float64), np.log(measured) - np.log(expected))

    for row in np.ndindex(beta.shape):
        low, high = -LARGEST_INDEX_2D, LARGEST_INDEX_2D
        if slope(s2[row], low) <= 0.0:
            beta[row] = low
        elif slope(s2[row], high) >= 0.0:
            beta[row] = high
        else:
            for _ in range(60):  # 8 / 2^60 is below the rounding of β
                middle = (low + high) / 2.0
                if slope(s2[row], middle) > 0.0:
                    low = middle
                else:
                    high = middle
            beta[row] = (low + high) / 2.0
    return beta


def spec_amplitude_2d(beta: Array, variance: Array, shape: tuple[int, ...]) -> Array:
    """A, the amplitude of the law of index ``beta`` that has the ``variance`` of the target,
    entry by entry. Implements M-SYN-INIT ("Power law", "The amplitude").

    (1/(N₁N₂)) Σ_{**k** ≠ 0} A |**f**(**k**)|^(-β) = v, over every mode of the grid but the zero
    one, those beyond ½ cycle per pixel included; ``variance`` is ``var_ref`` (M-NORM).
    """
    amplitude = np.zeros(beta.shape)
    for row in np.ndindex(beta.shape):
        total = _sum_of_powers(shape, float(beta[row]), only_kept=False)
        amplitude[row] = variance[row] * shape[0] * shape[1] / total
    return amplitude


# ---------------------------------------------------------------------- the field of the start


def spec_start_2d(noise: Array, beta: Array, amplitude: Array) -> Array:
    """The start of 2D running fields, ``(nbatch, Nc, N1, N2)``, from the white noise ``noise`` of
    that shape and the law of each channel. Implements M-SYN-INIT ("Power law").

    û₀(**k**) = √A |**f**(**k**)|^(-β/2) ŵ(**k**) for **k** ≠ 0 and û₀(0) = ŵ(0), then the cut of
    M-SYN-NYQ (``spec_prefilter_2d``).
    """
    frequency, _ = spec_mode_frequencies_2d(noise.shape[-2:])
    start = np.zeros(noise.shape)
    for i, c in np.ndindex(noise.shape[:2]):
        row = (i if beta.shape[0] > 1 else 0, c)
        colour = np.ones(frequency.shape)
        for mode in np.ndindex(frequency.shape):
            if frequency[mode] > 0.0:
                colour[mode] = math.sqrt(amplitude[row]) * frequency[mode] ** (-beta[row] / 2.0)
        start[i, c] = np.fft.ifft2(colour * np.fft.fft2(noise[i, c])).real
    return spec_prefilter_2d(start)


def spec_start_white(noise: Array, variance: Array) -> Array:
    """The start without a power law, ``(nbatch, Nc, *spatial)``: ``noise`` scaled so that the
    variance of the batch about its mean is that of the target. Implements M-SYN-INIT ("On HEALPix
    data").

    ``noise`` is P(w): the white noise on HEALPix data, ``spec_prefilter_2d`` of it on 2D data
    where a value the law is fitted on is not positive. ``variance`` is ``var_ref``, ``(Nr, Nc)``.
    u₀ = s_c P(w), with s_c² = v̄_c / ((1/n) Σ_i ⟨(P(w)_{i,c} - m_c)²⟩), m_c = (1/n) Σ_i ⟨P(w)_{i,c}⟩
    and v̄_c the mean of ``variance`` over its rows.
    """
    start = np.zeros(noise.shape)
    for c in range(noise.shape[1]):
        # Every field has the same number of pixels: the mean of their means is that of the batch.
        centred = noise[:, c] - noise[:, c].mean()
        start[:, c] = math.sqrt(variance[:, c].mean() / (centred**2).mean()) * noise[:, c]
    return start


# ---------------------------------------------------------------------- the filtered variable


def spec_variable_filter_2d(beta: Array, amplitude: Array, shape: tuple[int, ...]) -> Array:
    """A(**k**), the filter that gives the running field from the variable of L-BFGS,
    ``(Nr, Nc, N1, N2)``. Implements M-SYN-PRECOND.

    A(**k**) = √A_law s |**f**(**k**)|^(-(β - β₀)/2) for **k** ≠ 0 kept by M-SYN-NYQ, 1 at **k** = 0
    and 0 at the modes that are not kept, with β₀ = 2 and
    s² = (1/(N₁N₂)) Σ_{**k** ≠ 0 kept} |**f**(**k**)|^(-β₀).
    """
    frequency, kept = spec_mode_frequencies_2d(shape)
    s = math.sqrt(_sum_of_powers(shape, VARIABLE_INDEX_2D, only_kept=True) / (shape[0] * shape[1]))
    out = np.zeros((*beta.shape, *shape))
    for row in np.ndindex(beta.shape):
        for mode in np.ndindex(frequency.shape):
            if frequency[mode] == 0.0:
                out[row][mode] = 1.0
            elif kept[mode]:
                power = frequency[mode] ** (-(beta[row] - VARIABLE_INDEX_2D) / 2.0)
                out[row][mode] = math.sqrt(amplitude[row]) * s * power
    return out


def spec_field_from_variable_2d(variable: Array, variable_filter: Array) -> Array:
    """The running field u = F⁻¹(A F(v)) of the ``variable`` v, ``(nbatch, Nc, N1, N2)``, with the
    filter A of ``spec_variable_filter_2d``. Implements M-SYN-PRECOND."""
    out: Array = np.fft.ifft2(variable_filter * np.fft.fft2(variable)).real
    return out


def spec_variable_from_field_2d(field: Array, variable_filter: Array) -> Array:
    """The variable v = F⁻¹(F(u) / A) of the running ``field`` u on the modes kept, where A is not
    0, and 0 on the others. Implements M-SYN-PRECOND ("The start")."""
    kept = variable_filter > 0.0
    inverse = np.where(kept, 1.0 / np.where(kept, variable_filter, 1.0), 0.0)
    out: Array = np.fft.ifft2(inverse * np.fft.fft2(field)).real
    return out
