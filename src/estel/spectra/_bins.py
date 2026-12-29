"""The bins of the power spectrum of a Cartesian grid, 1D or 2D, built once in NumPy with the plan
(maths.md §1.9, "Frequencies and bins" and the border of ``pbc_mask``; §1.19, M-PS-FREQ; §2.7,
M-PS-1D; transfer document, Part II, §12.8; tasks T4.1, LF10 and LF49).

:func:`log_gaussian_bins_cartesian` gives, for data of a geometry and a spatial shape, (N₁, N₂) or
(N,), even or odd (LF61), and the range J, J_min of the spectrum (J the J of the operator),
everything static the estimators need, in cycles per pixel: the frequency f of every Fourier mode of
the half plane of the real FFT, exact, and its weight, from the hook of the geometry
(``Data._spectrum_grids``), the log-Gaussian window W_b of each bin at the frequency of each mode,
their normalisations Z_b = Σ W_b over the modes of the full transform, the centres c_b, and the
border β_b of each bin in pixels: 60 % of the energy of the kernel of the bin, the Hankel transform
of W_b in 2D, within rho ≤ N_max (OP-21, OP-96), its cosine sum in 1D, both on W_b read at the
frequencies k / (2 N_max), k = 0 … N_max. Every array is float64 and read-only, whatever the dtype
of the data: the operator casts what it needs once, when it builds its filters. One window per mode
(``mode_window``) is computed when asked and not kept: the bins are cached, and a table of every
window at every mode would hold n_b times the data.

**The Bessel function J₀** (:func:`bessel_j0`). NumPy has none and SciPy is not a dependency
of ESTEL (decision on #148): ESTEL computes it here, in float64, to an absolute error of at most
1e-12 on [0, π N_max] (maths.md §1.9), with nothing shared with the oracle (decision on #149).
Three regions: the power series for |x| ≤ 8, Miller's backward recurrence for 8 < |x| < 25,
and Hankel's asymptotic expansion for |x| ≥ 25. Its absolute error is at most about 1.4e-14,
near x = 8, where the cancellation of the series is largest, and below 3e-16 beyond x = 8
(measured against the exact series).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..data._base import Data
from ..data._static import read_only

CENTRE_FREQUENCY_CARTESIAN = 1.0 / (2.0 * math.sqrt(2.0))
"""ξ₀ = 1/(2√2) cycles per pixel, the centre of the 2D wavelets of scale 0, which sets the band of
the spectrum (maths.md §1.9, "Range"; §1.19; §2.7)."""

ENERGY_FRACTION_CARTESIAN = 0.60
"""The fraction of the energy of the kernel of a bin within its border (maths.md §1.9, §2.7; OP-21:
fixed, not an option)."""

_SERIES_LIMIT = 8.0
"""Below this |x|, J₀ is its power series: the largest term is about 114 at x = 8, so the
cancellation costs up to about 1.5e-14."""
_ASYMPTOTIC_LIMIT = 25.0
"""From this |x| on, J₀ is Hankel's asymptotic expansion, whose 48 terms decrease below 1e-17 at
x = 25 (they would grow again from about the 2x-th)."""
_MILLER_START = 80
"""The order at which Miller's recurrence starts for 8 < |x| < 25: J_80(x) is at most 1.2e-32
there (at x = 25), so the truncation costs nothing measurable."""
_SERIES_TERMS = 40
_ASYMPTOTIC_TERMS = 24


def bessel_j0(x: Any) -> NDArray[np.float64]:
    """The Bessel function of the first kind of order 0, element by element, in float64
    (maths.md §1.9: absolute error at most 1e-12 on [0, π N_max]).

    * |x| ≤ 8: the series Σ_m (-x²/4)^m / (m!)², 40 terms.
    * 8 < |x| < 25: Miller's backward recurrence J_{n-1} = (2n/x) J_n - J_{n+1} from n = 80,
      normalised by 1 = J_0 + 2 Σ_{k≥1} J_{2k}.
    * |x| ≥ 25: J₀(x) = √(2/(πx)) (P(x) cos χ - Q(x) sin χ), χ = x - π/4, with Hankel's
      series P and Q, 24 terms each.
    """
    x = np.abs(np.asarray(x, dtype=np.float64))
    out = np.zeros_like(x)
    small = x <= _SERIES_LIMIT
    large = x >= _ASYMPTOTIC_LIMIT
    middle = ~(small | large)
    out = np.where(small, _series(np.where(small, x, 0.0)), out)
    out = np.where(middle, _miller(np.where(middle, x, 10.0)), out)
    out = np.where(large, _asymptotic(np.where(large, x, 30.0)), out)
    result: NDArray[np.float64] = out
    return result


def _series(x: NDArray[np.float64]) -> NDArray[np.float64]:
    q = -(x * x) / 4.0
    term = np.ones_like(x)
    total = np.ones_like(x)
    for m in range(1, _SERIES_TERMS):
        term = term * q / float(m * m)
        total = total + term
    return total


def _miller(x: NDArray[np.float64]) -> NDArray[np.float64]:
    following = np.zeros_like(x)  # J_{n+1}, unnormalised
    current = np.full_like(x, 1e-30)  # J_n
    even = np.zeros_like(x)  # Σ J_{2k}, k ≥ 1
    for n in range(_MILLER_START, 0, -1):
        previous = (2.0 * n / x) * current - following  # J_{n-1}
        following, current = current, previous
        if (n - 1) % 2 == 0 and n - 1 > 0:
            even = even + current
    result: NDArray[np.float64] = current / (current + 2.0 * even)
    return result


def _asymptotic(x: NDArray[np.float64]) -> NDArray[np.float64]:
    # With a_k = Π_{i=1}^{k} (2i - 1)² / (k! 8^k), Hankel's coefficients of order 0 are (-1)^k a_k:
    # P = Σ (-1)^m a_{2m} / x^{2m} and Q = -Σ (-1)^m a_{2m+1} / x^{2m+1} (Q ≈ -1/(8x)).
    p = np.zeros_like(x)
    q = np.zeros_like(x)
    a = 1.0
    power = np.ones_like(x)
    for k in range(2 * _ASYMPTOTIC_TERMS):
        if k > 0:
            a = a * (2 * k - 1) ** 2 / (k * 8.0)
            power = power / x
        sign = -1.0 if (k // 2) % 2 else 1.0
        if k % 2 == 0:
            p = p + sign * a * power
        else:
            q = q - sign * a * power
    cos, sin = np.cos(x), np.sin(x)
    root = math.sqrt(0.5)
    cos_chi = root * (cos + sin)  # cos(x - π/4)
    sin_chi = root * (sin - cos)  # sin(x - π/4)
    result: NDArray[np.float64] = np.sqrt(2.0 / (math.pi * x)) * (p * cos_chi - q * sin_chi)
    return result


# ---------------------------------------------------------------------- the bins


@dataclass(frozen=True, eq=False)
class SpectrumBinsCartesian:
    """The static tables of the spectrum of one Cartesian grid and range (maths.md §1.9, §1.19,
    §2.7), in cycles per pixel, float64, read-only. Built by :func:`log_gaussian_bins_cartesian`,
    cached. ``*half`` is the shape of the half plane of the real FFT: ``(N₁, ⌊N₂/2⌋ + 1)`` in 2D,
    ``(⌊N/2⌋ + 1,)`` in 1D."""

    spatial_shape: tuple[int, ...]
    """(N₁, N₂) or (N,), even or odd (LF61)."""
    J: int
    """J, the J of the operator."""
    Jmin: int
    """J_min."""
    n_bins: int
    """n_b."""
    n_max: int
    """N_max = ⌊min(N₁, N₂)/2⌋, or ⌊N/2⌋."""
    log_frequency: NDArray[np.float64]
    """``(*half,)``: ln f of each mode, f in cycles per pixel, with no rounding; -inf at the zero
    mode, where every window is 0."""
    mode_weights: NDArray[np.float64]
    """``(*half,)``: the weight w of each mode, 2, or 1 on the zero column and, for an even last
    size, on the Nyquist column, 0 beyond 1/2 cycle per pixel."""
    log_centers: NDArray[np.float64]
    """``(n_b,)``: ln c_b, c_b in cycles per pixel."""
    widths: NDArray[np.float64]
    """``(n_b,)``: Δ, the width of each bin in ln f."""
    norm: NDArray[np.float64]
    """``(n_b,)``: Z_b, the sum of W_b over the modes of the full transform."""
    borders: NDArray[np.int64]
    """``(n_b,)``: β_b, the border of each bin in pixels (``flexible_crop``)."""

    @property
    def centers(self) -> NDArray[np.float64]:
        """``(n_b,)``: c_b, the centres in cycles per pixel, as STL's ``bin_centers``."""
        found: NDArray[np.float64] = np.exp(self.log_centers)
        return found

    def mode_window(self, b: int) -> NDArray[np.float64]:
        """``(*half,)``: W_b at the frequency of each mode, 0 at the zero mode and beyond 1/2 cycle
        per pixel."""
        window = _window(self.log_frequency, float(self.log_centers[b]), float(self.widths[b]))
        found: NDArray[np.float64] = np.where(self.mode_weights > 0.0, window, 0.0)
        return found

    def mode_windows(self) -> NDArray[np.float64]:
        """``(n_b, *half)``: :meth:`mode_window` of every bin."""
        return np.stack([self.mode_window(b) for b in range(self.n_bins)])

    def hard_mask_sides(
        self, borders: NDArray[np.int64] | None = None
    ) -> tuple[NDArray[np.bool_], ...]:
        """The factors of the hard border masks, one per spatial axis: ``(n_b, N_i)``, the pixels
        β_b ≤ n_i < N_i - β_b of each bin, so that M_b is their product. ``borders``: those of
        other bins on the same pixels (a block of a tensor product, its low-pass bin included)."""
        beta = (self.borders if borders is None else borders)[:, None]
        return tuple(
            (np.arange(n)[None] >= beta) & (np.arange(n)[None] < n - beta)
            for n in self.spatial_shape
        )

    def hard_masks(self, borders: NDArray[np.int64] | None = None) -> NDArray[np.float64]:
        """``(n_b, *spatial)``: the hard border mask M_b of each bin, 1 where
        β_b ≤ n_i < N_i - β_b along every axis i, 0 elsewhere (maths.md §1.9; the smooth mask is
        not transferred), with the borders of the bins or ``borders``
        (:meth:`hard_mask_sides`)."""
        ndim = len(self.spatial_shape)
        found = np.ones((1, *self.spatial_shape))
        for axis, side in enumerate(self.hard_mask_sides(borders)):
            along = (side.shape[1] if i == axis else 1 for i in range(ndim))
            found = found * side.reshape(side.shape[0], *along)
        return found


def _log(frequency: NDArray[np.float64]) -> NDArray[np.float64]:
    """ln f, -inf at f = 0."""
    with np.errstate(divide="ignore"):
        found: NDArray[np.float64] = np.log(frequency)
    return found


def _window(log_f: NDArray[np.float64], log_center: float, width: float) -> NDArray[np.float64]:
    """W(f) = exp(-(ln f - ln c)² / (2 Δ²)) at each ln f, 0 at f = 0, where ln f = -inf (maths.md
    §1.9)."""
    found: NDArray[np.float64] = np.exp(-((log_f - log_center) ** 2) / (2.0 * width**2))
    return found


@functools.lru_cache(maxsize=32)
def log_gaussian_bins_cartesian(
    geometry: type[Data],
    spatial_shape: tuple[int, ...],
    J: int,  # noqa: N803 (maths.md notation)
    Jmin: int,  # noqa: N803
    n_bins: int,
) -> SpectrumBinsCartesian:
    """The :class:`SpectrumBinsCartesian` of data of the class ``geometry`` and of
    ``spatial_shape``, even or odd, with the range ``J`` (the J of the operator) and ``Jmin``
    (J_min) and ``n_bins`` bins (maths.md §1.9, §1.19, §2.7; STL
    ``_build_log_gaussian_bin_masks``, but for the frequency of each mode, which STL rounds, and
    ``estimate_pbc_border_crop``). The arguments were checked by the plan
    (``spectra._estimators.build_spectrum_plan_cartesian``)."""
    shape = tuple(int(n) for n in spatial_shape)
    n_max = min(shape) // 2
    f_min = CENTRE_FREQUENCY_CARTESIAN / 2.0 ** (J - 1)
    f_max = CENTRE_FREQUENCY_CARTESIAN / 2.0**Jmin
    edges = np.linspace(math.log(f_min), math.log(f_max), n_bins + 1)
    log_centers = 0.5 * (edges[:-1] + edges[1:])
    widths = edges[1:] - edges[:-1]

    grids = geometry._spectrum_grids(shape)
    log_f = _log(grids.frequency)
    weights = np.where(grids.kept, grids.weights, 0.0)
    of_bins = [(float(c), float(d)) for c, d in zip(log_centers, widths, strict=True)]
    # One window at a time: the table of every bin at every mode would hold n_b times the data.
    norm = np.array([(weights * _window(log_f, c, d)).sum() for c, d in of_bins])
    borders = borders_cartesian(
        lambda radial: np.stack([_window(radial, c, d) for c, d in of_bins]), n_max, len(shape)
    )

    return SpectrumBinsCartesian(
        spatial_shape=shape,
        J=int(J),
        Jmin=int(Jmin),
        n_bins=int(n_bins),
        n_max=n_max,
        log_frequency=read_only(log_f),
        mode_weights=read_only(weights),
        log_centers=read_only(log_centers),
        widths=read_only(widths),
        norm=read_only(norm),
        borders=read_only(borders),
    )


def borders_cartesian(
    windows_at: Callable[[NDArray[np.float64]], NDArray[np.float64]], n_max: int, ndim: int
) -> NDArray[np.int64]:
    """β_b of the bins whose windows at each ln f ``windows_at`` gives, ``(n, …)``, on a grid of
    ``ndim`` axes, 1 or 2, and of N_max ``n_max``: the rule of the number of axes on the windows
    read at the frequencies k / (2 N_max), k = 0 … N_max (maths.md §1.19, "The borders")."""
    windows = windows_at(_log(np.arange(n_max + 1) / (2.0 * n_max)))
    return (_borders_1d if ndim == 1 else _borders_2d)(windows, n_max)


def _borders_2d(windows: NDArray[np.float64], n_max: int) -> NDArray[np.int64]:
    """β_b in 2D (maths.md §1.9), from W_b(k), the window at the frequency k / (2 N_max), ``(n_b,
    N_max + 1)``: g_b(rho) = π / (2 N_max²) Σ_k W_b(k) k J₀(π rho k / N_max) at the integer radii
    rho = 0 … N_max, and the energy 2π rho g_b(rho)² per unit of radius. From W_b, not √W_b
    (OP-96)."""
    grid = np.arange(n_max + 1, dtype=np.float64)
    kernel = bessel_j0(math.pi * np.outer(grid, grid) / n_max)  # [rho, k]
    g = np.matmul((math.pi / (2.0 * n_max**2)) * (windows * grid[None, :]), kernel.T)  # (n_b, rho)
    return _borders_of_energy_cartesian(2.0 * math.pi * grid[None, :] * g**2)


def _borders_1d(windows: NDArray[np.float64], n_max: int) -> NDArray[np.int64]:
    """β_b in 1D (maths.md §2.7), from W_b(k) as :func:`_borders_2d`: g_b(rho) = 1 / (2 N_max) Σ_k
    nu_k W_b(k) cos(π rho k / N_max) at the integer radii rho = 0 … N_max, nu_k = 1 for k = 0 and k
    = N_max and 2 otherwise, and the energy 2 g_b(rho)² per unit of radius. From W_b, not √W_b
    (OP-96). The sum is the inverse real FFT of the window on 2 N_max pixels, and is computed so:
    the table of the cosines would hold N_max² entries, 8 GB for a signal of 65,536 pixels."""
    g = np.fft.irfft(windows, n=2 * n_max, axis=1)[:, : n_max + 1]  # (n_b, rho)
    return _borders_of_energy_cartesian(2.0 * g**2)


def _borders_of_energy_cartesian(energy: NDArray[np.float64]) -> NDArray[np.int64]:
    """The border of each bin from the ``energy`` of its kernel per unit of radius at the radii
    rho = 0 … N_max, ``(n_b, N_max + 1)``: with Q_b its cumulative trapezoidal rule, the smallest
    rho with Q_b(rho) ≥ 0.60 Q_b(N_max); 0 when Q_b(N_max) = 0 (maths.md §1.9, §2.7)."""
    steps = 0.5 * (energy[:, 1:] + energy[:, :-1])
    cumulative = np.concatenate([np.zeros((energy.shape[0], 1)), np.cumsum(steps, axis=1)], axis=1)
    total = cumulative[:, -1:]
    reached = cumulative >= ENERGY_FRACTION_CARTESIAN * total
    found = np.where(total[:, 0] > 0.0, np.argmax(reached, axis=1), 0)
    return found.astype(np.int64)
