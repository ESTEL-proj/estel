"""The start of a synthesis: the standardisation of the target and the Gaussian start (maths.md
M-SYN-TARGET, M-SYN-INIT; transfer document, Part II, §12.9; task T6.1; card LF59).

Pure functions on backend arrays of shape ``(Nb, Nc, *spatial)``, ``(Nb, Nc, N1, N2)`` on 2D data
and ``(Nb, Nc, Npix)`` on HEALPix data, without missing values (LF47). The pre-filter of
M-SYN-NYQ is the geometry hook ``Data._nyquist_filter`` (transfer document, Part II, §12.4).

The power law of the Gaussian start (``fit_power_law_2d``, ``power_law_amplitude_2d``) is computed
once per run, in NumPy float64, from the binned spectrum of the target and the static bins of
its plan: it is a constant of the run, like the plan, not traced code.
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
    law of the target on 2D data (:func:`fit_power_law_2d`, :func:`coloured_2d`) or, without a
    spectrum, scaled to the variance of the target (:func:`scaled_to_variance`)."""
    return backend.random_normal(backend.make_key(seed), shape, dtype)


STEEPEST_INDEX = 4.0
"""The largest index β of the power law of the Gaussian start (M-SYN-INIT, "The index"): a
steeper slope of the target's spectrum, that of a smooth target which is no power law, is
replaced by it, since the law is extended below the first bin, where a steep index puts a
power that the target does not have."""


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
    ``(Nr, Nc)``: the batch is scaled together, not each field (M-SYN-INIT, "Without a
    spectrum"; LF59, decision of 25 November 2026). The variance is the pooled one of
    M-SYN-TARGET, about the mean of the batch, not that of each field about its own mean."""
    xp = backend.xp
    axes = (0, *range(2, len(x.shape)))
    mean = xp.mean(x, axis=axes, keepdims=True)
    centred = x - mean
    pooled = xp.mean(centred * centred, axis=axes, keepdims=True)
    expand = (None, slice(None), *([None] * (len(x.shape) - 2)))
    return x * xp.sqrt(xp.mean(var, axis=0)[expand] / pooled)
