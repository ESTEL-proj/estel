"""The start of a synthesis: the standardisation of the target and the Gaussian start (maths.md
M-SYN-TARGET, M-SYN-INIT; transfer document, Part II, §12.9; task T6.1; card LF59).

Pure functions on backend arrays of shape ``(Nb, Nc, *spatial)``, ``(Nb, Nc, N1, N2)`` on 2D data
and ``(Nb, Nc, Npix)`` on HEALPix data, without missing values (LF47). The pre-filter of
M-SYN-NYQ is the geometry hook ``Data._nyquist_filter`` (transfer document, Part II, §12.4).

The power law of the Gaussian start (``fit_power_law_2d``, ``fit_power_law_s2_2d``,
``power_law_amplitude_2d``) is computed once per run, in NumPy float64, from the binned spectrum
of the target and the static bins of its plan, or from its S2 and the kernels of the operator
when the loss holds no spectrum: it is a constant of the run, like the plan, not traced code.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..backend._protocol import Backend, DType
from ..data._base import Data
from ..data._moments import Standardized
from ..spectra._bins import SpectrumBinsCartesian
from ..statistics._arrays import device_of, dtype_name


def standardize_target(backend: Backend, x: Any, mean_field: bool) -> Standardized:
    """The standardisation of the target (M-SYN-TARGET, M-STD; STL's ``standardize``), ``x``
    being ``(Nb, Nc, *spatial)``: μ and sigma are ``(1, Nc)`` with ``mean_field``, else
    ``(Nb, Nc)``.

    Without missing values the mean over valid pixels is the mean over the grid, or over the
    pixels of the sphere. With ``mean_field``, μ is the batch mean of the means and sigma² the
    batch mean of the second moments of the fields centred by that μ; otherwise μ and sigma are
    those of each map.
    """
    xp = backend.xp
    axes = tuple(range(2, len(x.shape)))  # every axis after the channel axis
    expand = (Ellipsis, *([None] * len(axes)))
    mean = xp.mean(x, axis=axes)  # (Nb, Nc)
    if mean_field:
        mean = xp.mean(mean, axis=0, keepdims=True)
    centered = x - mean[expand]
    var = xp.mean(centered * centered, axis=axes)
    if mean_field:
        var = xp.mean(var, axis=0, keepdims=True)
    std = xp.sqrt(var)
    return Standardized(x=centered / std[expand], mean=mean, std=std)


def unstandardize(u: Any, mean: Any, std: Any) -> Any:
    """x = u sigma + μ (M-SYN-OUT, M-STD), ``u`` being ``(Nb, Nc, *spatial)`` and μ and sigma of
    shape ``(1, Nc)``, ``(Nb, Nc)`` or ``(Nc,)``."""
    expand = (Ellipsis, *([None] * (len(u.shape) - 2)))
    return u * std[expand] + mean[expand]


def gaussian_start(backend: Backend, seed: int, shape: tuple[int, ...], dtype: DType) -> Any:
    """A Gaussian white noise of unit variance, of ``shape`` (M-SYN-INIT), drawn with the key of
    ``seed`` (reference, §3.1, rule 5; OP-55): the same seed gives the same start on the same
    backend and device. The Gaussian start of a synthesis is this noise, coloured by the power
    law of the target on 2D data (:func:`fit_power_law_2d`, :func:`fit_power_law_s2_2d`,
    :func:`coloured_2d`) or, on HEALPix data, scaled to the variance of the target
    (:func:`scaled_to_variance`)."""
    return backend.random_normal(backend.make_key(seed), shape, dtype)


STEEPEST_INDEX = 4.0
"""The largest index β of the power law of the Gaussian start (M-SYN-INIT, "The index"): a
steeper slope of the target's spectrum, that of a smooth target which is no power law, is
replaced by it, since the law is extended below the first bin, where a steep index puts a
power that the target does not have."""


BLUEST_INDEX_S2 = -4.0
"""The smallest index β of a power law read from S2 (M-SYN-INIT, "Without a spectrum"): below
it the highest frequencies dominate the S2 expected at every scale, which then no longer tell
one index from another."""


class PowerLaw(NamedTuple):
    """The power law of the Gaussian start (M-SYN-INIT, "Power law"): the spectrum
    P(f) = exp(``log_amplitude``) f^(-``beta``), with f the frequency in cycles per pixel and P
    in the units of M-PS-2D (1 for a white noise of unit variance), for each row of the
    target's reference and each channel."""

    beta: NDArray[np.float64]
    """β, ``(Nr, Nc)``."""
    log_amplitude: NDArray[np.float64]
    """ln A, ``(Nr, Nc)``."""


def _frequencies_2d(shape: tuple[int, int], half: bool) -> NDArray[np.float64]:
    """|f| of each Fourier mode of a 2D field of ``shape``, in cycles per pixel: the full plane
    of ``fft2``, or the half plane of ``rfft2``."""
    n1, n2 = shape
    f2 = np.fft.rfftfreq(n2) if half else np.fft.fftfreq(n2)
    found: NDArray[np.float64] = np.hypot(np.fft.fftfreq(n1)[:, None], f2[None, :])
    return found


def kept_modes_2d(backend: Backend, data: Data) -> NDArray[np.bool_]:
    """The Fourier modes that the pre-filter of the 2D ``data`` keeps, ``(N1, N2)`` on the full
    plane of ``fft2`` (M-SYN-NYQ): read from the response of the geometry hook
    ``Data._nyquist_filter`` to a unit impulse, whose transform is 1 on the modes kept and 0 on
    the others, so that L2 needs no other hook."""
    n1, n2 = (int(n) for n in data.shape[-2:])
    impulse = (np.arange(n1 * n2) == 0).astype(np.float64).reshape(1, 1, n1, n2)
    array = data.array
    response = data._nyquist_filter(backend.asarray(impulse, dtype_name(array), device_of(array)))
    found: NDArray[np.bool_] = np.abs(np.fft.fft2(backend.to_numpy(response)[0, 0])) > 0.5
    return found


def binned_unit_law_2d(
    bins: SpectrumBinsCartesian, beta: NDArray[np.float64], kept: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """M_b(β), ``(..., n_b)`` for β of shape ``(...)``: the binned spectrum (M-PS-2D, the ``fft``
    estimator) expected of a Gaussian field of spectrum f^(-β) on the modes ``kept`` by the
    pre-filter (:func:`kept_modes_2d`), the zero mode left out, on the grid of ``bins``.

    The power of the modes is first summed per radial frequency, on which alone the windows
    depend, so that no array of one window per mode is built."""
    n1, n2 = bins.spatial_shape
    f = _frequencies_2d((n1, n2), half=True)
    inside = kept[:, : n2 // 2 + 1] & (f > 0) & (bins.radial >= 0)
    radial, weights, log_f = bins.radial[inside], bins.mode_weights[inside], np.log(f[inside])
    per_radial = np.stack(
        [
            np.bincount(radial, weights=weights * np.exp(-b * log_f), minlength=bins.n_max + 1)
            for b in np.reshape(beta, (-1,))  # one sum per channel and row of the reference
        ]
    )
    found: NDArray[np.float64] = np.reshape(
        np.matmul(per_radial, bins.windows.T) / bins.norm, (*np.shape(beta), bins.n_bins)
    )
    return found


def fit_power_law_2d(
    ps: NDArray[np.float64], bins: SpectrumBinsCartesian, kept: NDArray[np.bool_]
) -> PowerLaw:
    """The power law of the Gaussian start (M-SYN-INIT, "Power law") from ``ps``, the binned
    auto spectra of the target ``(Nr, Nc, n_b)``, positive; ``bins`` are those of the spectrum
    of the running fields, whose centres in cycles per pixel are those of the target's, and
    ``kept`` the modes their pre-filter keeps.

    β is the least-squares slope of ln PS_b on ln f_b over the bins, f_b being their centres in
    cycles per pixel, and at most :data:`STEEPEST_INDEX`; A is the smallest amplitude for which
    the binned spectrum expected of the start, A M_b(β) (:func:`binned_unit_law_2d`), is at
    least PS_b in every bin: it equals PS_b in one bin and exceeds it in the others."""
    x = np.log(bins.centers_cycles)
    y = np.log(np.asarray(ps, dtype=np.float64))
    dx = x - x.mean()
    beta = np.minimum(-(y * dx).sum(axis=-1) / (dx * dx).sum(), STEEPEST_INDEX)
    log_amplitude = (y - np.log(binned_unit_law_2d(bins, beta, kept))).max(axis=-1)
    return PowerLaw(beta, log_amplitude)


class ScaleGains(NamedTuple):
    """What each scale of S2 reads of a spectrum that depends on |f| alone (M-SYN-INIT, "Without
    a spectrum"): S2[j], averaged over the orientations, of a Gaussian field of spectrum P is
    Σ_f ``gains``[j, f] P(f) in expectation."""

    frequencies: NDArray[np.float64]
    """``(n,)``: the distinct |f| of the modes the pre-filter keeps, but 0, in cycles per
    pixel."""
    gains: NDArray[np.float64]
    """``(J + 1, n)``: G_j(f), the mean over the grid of |H_j|² summed over the modes of each
    |f|, the low-pass scale J last."""


def scale_gains_2d(
    kernels: NDArray[Any], smoothing: NDArray[Any], n_scales: int, kept: NDArray[np.bool_]
) -> ScaleGains:
    """The :class:`ScaleGains` of the J = ``n_scales`` wavelet scales and of the low-pass scale of
    2D data, from the wavelet bank ``(L, K, K)`` and the smoothing kernel (M-WAV-2D,
    M-SMOOTH-2D), on the grid of ``kept``, the modes the pre-filter keeps.

    Scale j smooths and downsamples j times, then convolves: |H_{j,l}(f)|² = Π_{i<j} |ŝ(2^i f)|²
    |ψ̂_l(2^j f)|², and the low-pass scale smooths once more at the level J - 1 (M-LOWPASS).
    The aliases of the downsampling add in power, their modes being independent."""
    shape = (int(kept.shape[0]), int(kept.shape[1]))
    f1, f2 = np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1])

    def power(kernel: NDArray[Any], step: int) -> NDArray[np.float64]:
        """|k̂|² at ``step`` times the frequency of each mode, over the leading axes too."""
        taps1, taps2 = np.arange(kernel.shape[-2]), np.arange(kernel.shape[-1])
        e1 = np.exp(2j * np.pi * step * np.outer(taps1, f1))
        e2 = np.exp(2j * np.pi * step * np.outer(taps2, f2))
        response = np.matmul(np.swapaxes(np.matmul(kernel, e2), -1, -2), e1)
        found: NDArray[np.float64] = np.abs(np.swapaxes(response, -1, -2)) ** 2
        return found

    smooth = [power(smoothing, 2**i) for i in range(n_scales)]
    before = [np.prod(smooth[:j], axis=0) if j else np.ones(shape) for j in range(n_scales + 1)]
    wavelets = [before[j] * power(kernels, 2**j).mean(axis=0) for j in range(n_scales)]
    f = _frequencies_2d(shape, half=False)
    inside = kept & (f > 0)
    frequencies, index = np.unique(f[inside], return_inverse=True)
    gains = [
        np.bincount(index, weights=gain[inside], minlength=frequencies.size)
        for gain in (*wavelets, before[n_scales])
    ]
    return ScaleGains(frequencies, np.stack(gains) / (shape[0] * shape[1]))


def fit_power_law_s2_2d(s2: NDArray[np.float64], gains: ScaleGains) -> PowerLaw:
    """The power law of the Gaussian start when the loss holds no spectrum (M-SYN-INIT, "Without
    a spectrum") from ``s2``, the auto S2 of the target averaged over the orientations,
    ``(Nr, Nc, J + 1)``, positive, the low-pass scale last.

    With M_j(β) = Σ_f G_j(f) f^(-β) the S2 expected of the spectrum f^(-β), β is the index for
    which ln S2_j - ln M_j(β) has no slope in j over the J wavelet scales, found by bisection
    between :data:`BLUEST_INDEX_S2` and :data:`STEEPEST_INDEX`, the nearer of the two when the
    slope vanishes outside, 0 with a single scale; A is the smallest amplitude for which A M_j(β)
    is at least S2_j at every scale, the low-pass scale included."""
    log_f = np.log(gains.frequencies)
    y = np.log(np.asarray(s2, dtype=np.float64))
    n_scales = y.shape[-1] - 1
    j = np.arange(n_scales) - (n_scales - 1) / 2

    def excess(beta: NDArray[np.float64]) -> NDArray[np.float64]:
        """ln S2_j - ln M_j(β)."""
        found: NDArray[np.float64] = y - np.log(
            np.matmul(np.exp(-beta[..., None] * log_f), gains.gains.T)
        )
        return found

    beta = np.zeros(y.shape[:-1])
    if n_scales > 1:
        # ln M_j(β) tilts towards the large scales as β grows, so the slope of the excess falls;
        # near the bounds this can fail on long grids, where another index is then found, and
        # the lift below holds all the same (M-SYN-INIT).
        low, high = np.full(beta.shape, BLUEST_INDEX_S2), np.full(beta.shape, STEEPEST_INDEX)
        for _ in range(50):  # an interval of 8, halved to less than 1e-14
            middle = (low + high) / 2
            redder = (excess(middle)[..., :-1] * j).sum(axis=-1) > 0
            low, high = np.where(redder, middle, low), np.where(redder, high, middle)
        beta = np.round((low + high) / 2, 13)  # a bound reached is given exactly
    return PowerLaw(beta, excess(beta).max(axis=-1))


def power_law_amplitude_2d(law: PowerLaw, shape: tuple[int, int]) -> NDArray[np.float64]:
    """√P at each Fourier mode of a 2D field of ``shape``, ``(Nr, Nc, N1, N2)`` (M-SYN-INIT):
    √A |f|^(-β/2), and 1 at the zero mode, which stays that of the white noise."""
    f = _frequencies_2d(shape, half=False)
    safe = np.where(f > 0, f, 1.0)
    amplitude = np.exp(law.log_amplitude[..., None, None] / 2) * safe ** (
        -law.beta[..., None, None] / 2
    )
    found: NDArray[np.float64] = np.where(f > 0, amplitude, 1.0)
    return found


STANDARD_INDEX_2D = 2.0
"""β₀, the spectral index that the variable L-BFGS optimises on 2D fields has when the running
field follows the power law of the target (M-SYN-PRECOND): the index of equal power per
octave in two dimensions, for which an argument on orders of magnitude and the measurements of
card LF70 find the loss about as well conditioned at every scale."""


def variable_amplitude_2d(
    law: PowerLaw, kept: NDArray[np.bool_], standard_index: float
) -> NDArray[np.float64]:
    """A, ``(Nr, Nc, N1, N2)``: the filter of the preconditioning of 2D fields,
    u = F⁻¹(A F(v)) (M-SYN-PRECOND). On the modes ``kept`` by the pre-filter,
    √A_law s |f|^(-(β - β₀)/2), with s² the mean over the grid of |f|^(-β₀) on those modes, so
    that v has a unit expected variance when u is the Gaussian start; 1 at the zero mode; 0 on
    the modes not kept, where u therefore has no power."""
    n1, n2 = kept.shape
    f = _frequencies_2d((n1, n2), half=False)
    inside = kept & (f > 0)
    safe = np.where(inside, f, 1.0)
    scale = np.sqrt(np.where(inside, safe**-standard_index, 0.0).sum() / (n1 * n2))
    amplitude = (
        np.exp(law.log_amplitude[..., None, None] / 2)
        * scale
        * safe ** (-(law.beta[..., None, None] - standard_index) / 2)
    )
    found: NDArray[np.float64] = np.where(inside, amplitude, np.where(f > 0, 0.0, 1.0))
    return found


def inverse_amplitude(amplitude: NDArray[np.float64]) -> NDArray[np.float64]:
    """1 / A where A is not 0, and 0 elsewhere: v = F⁻¹(F(u) / A) on the modes that the
    pre-filter keeps (M-SYN-PRECOND)."""
    nonzero = amplitude != 0
    found: NDArray[np.float64] = np.where(nonzero, 1.0 / np.where(nonzero, amplitude, 1.0), 0.0)
    return found


def coloured_2d(backend: Backend, noise: Any, amplitude: Any) -> Any:
    """``noise``, ``(Nb, Nc, N1, N2)``, with each Fourier mode multiplied by ``amplitude``, real
    and even in the frequency, which broadcasts to its shape: for a white noise of unit variance,
    a Gaussian field of spectrum ``amplitude``² (M-SYN-INIT)."""
    xp = backend.xp
    axes = (-2, -1)
    return xp.real(xp.fft.ifftn(xp.fft.fftn(noise, axes=axes) * amplitude, axes=axes))


def scaled_to_variance(backend: Backend, x: Any, var: Any) -> Any:
    """``x``, ``(Nb, Nc, *spatial)``, multiplied by one factor per channel, so that its variance
    over the batch and the pixels, about its mean over them, is the batch mean of ``var``,
    ``(Nr, Nc)``: the batch is scaled together, not each field (M-SYN-INIT, "On HEALPix
    data"; LF59, decision of 25 November 2026). The variance is the pooled one of
    M-SYN-TARGET, about the mean of the batch, not that of each field about its own mean."""
    xp = backend.xp
    axes = (0, *range(2, len(x.shape)))
    mean = xp.mean(x, axis=axes, keepdims=True)
    centred = x - mean
    pooled = xp.mean(centred * centred, axis=axes, keepdims=True)
    expand = (None, slice(None), *([None] * (len(x.shape) - 2)))
    return x * xp.sqrt(xp.mean(var, axis=0)[expand] / pooled)
