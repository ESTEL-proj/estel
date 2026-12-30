"""``diagnostics.frequency_response`` and ``diagnostics.aliasing``: the filters of Cartesian data in
Fourier space (register card LF11; maths.md §1.0, "Filters and scales"; maths_step2.md M-FB).

The transforms are sums over the taps of the kernels, evaluated at the frequencies asked for, so
that they hold for every grid and not for the size of the data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..scattering._operator import STOperator
from ..scattering._plan import STPlanTensorProd
from ..wavelets._checks import _is_int
from ..wavelets._operator import WaveletPlanCartesian


def frequency_response(
    op: STOperator,
    N: int,  # noqa: N803 (maths.md notation)
) -> dict[str, NDArray[Any]] | tuple[dict[str, NDArray[Any]], ...]:
    """The Fourier transform of the effective filters of an operator, those seen from full
    resolution: each kernel cascaded through the downsamplings that come before it (maths.md §1.0,
    "Filters and scales").

    The effective wavelet of scale j is the transform of the kernel at the frequency 2ʲ f, times
    those of the smoothing kernel at f, 2 f, …, 2ʲ⁻¹ f; the low-pass filter is the product of J
    smoothings. On a tensor product a filter is the product of one filter per block, and the
    result has one entry per block.

    The transform of a kernel w is Σₘ w[m] exp(-2πi f·m), m counted from the pixel where the
    filter is applied. ESTEL filters by correlation (maths.md M-CONV): the mode f of a map is
    multiplied by the value given here at -f. The wavelets have a real transform before the
    smoothings, which shift the grid by half a pixel each and give it a phase.

    Parameters
    ----------
    op : STOperator
        An operator of 1D or 2D data or of a tensor product. On HEALPix data the response needs
        spherical harmonics, which ESTEL does not have yet.
    N : int
        The number of frequencies along each axis.

    Returns
    -------
    dict of str to ndarray, or tuple of them
        ``"frequency"``, the N frequencies of every axis in cycles per pixel, in the order of
        ``numpy.fft.fftfreq``; ``"wavelets"``, ``(J, L, N)`` in 1D and ``(J, L, N, N)`` in 2D, with
        2 L orientations for a 2D block that is not the first (maths.md M-ORIENT-TENSORPROD);
        ``"lowpass"``, ``(N,)`` or ``(N, N)``. The filters are complex128. On a tensor product, a
        tuple with one such dict per block.
    """
    blocks, product = _blocks(op, "frequency_response")
    f = _frequencies(N, "frequency_response")
    found = tuple(_response(block, f) for block in blocks)
    return found if product else found[0]


def aliasing(op: STOperator, N: int) -> float | tuple[float, ...]:  # noqa: N803
    """The fraction of the energy let through by the smoothing kernel that a downsampling folds
    back, for a field of flat spectrum (maths_step2.md M-FB): the integral of \\|ŝ\\|² over the
    frequencies above 1/4 cycle per pixel along one axis at least, those that the coarser grid does
    not hold, over its integral on every frequency.

    Every downsampling of an operator has the same smoothing kernel, so this is one number, for
    each of them: 0.105 in 1D and 0.199 in 2D with the kernels of ESTEL.

    Parameters
    ----------
    op : STOperator
        An operator of 1D or 2D data or of a tensor product.
    N : int
        The number of frequencies along each axis, on which the integrals are computed: a multiple
        of 4, 64 or more, so that the edge, 1/4, is one of them. The error is below 1e-3 at 64 and
        below 1e-4 at 256.

    Returns
    -------
    float or tuple of float
        The fraction, between 0 and 1; on a tensor product, one per block.
    """
    blocks, product = _blocks(op, "aliasing")
    f = _frequencies(N, "aliasing")
    if f.size < 64 or f.size % 4:
        raise ValueError(
            f"diagnostics.aliasing(N={N}): pass a multiple of 4, 64 or more, for example 256; on "
            "another grid the integrals are not accurate."
        )
    # The trapezoidal rule: a frequency on the edge counts for one half.
    held = np.where(np.abs(f) < 0.25, 1.0, np.where(np.abs(f) == 0.25, 0.5, 0.0))
    found = []
    for block in blocks:
        response = _transform(block.smoothing_kernel(), f, before=2)
        energy = response.real**2 + response.imag**2
        inside = held if block.ndim == 1 else held[:, None] * held[None, :]
        found.append(1.0 - float((energy * inside).sum() / energy.sum()))
    return tuple(found) if product else found[0]


def _blocks(op: Any, function: str) -> tuple[tuple[WaveletPlanCartesian, ...], bool]:
    """The static part of the wavelets of each block of ``op``, one for data that are no product,
    and whether they are one."""
    if not isinstance(op, STOperator):
        raise TypeError(
            f"diagnostics.{function}: pass an STOperator or an STOperatorTensorProd, got "
            f"{type(op).__name__}; STOperator.from_statistics gives that of statistics."
        )
    plan: Any = op._plan
    product = isinstance(plan, STPlanTensorProd)
    blocks = tuple(plan.wavelets.blocks) if product else (plan.wavelets,)
    if not all(isinstance(block, WaveletPlanCartesian) for block in blocks):
        raise ValueError(
            f"diagnostics.{function}: the filters of {plan.geometry.__name__} have no Fourier "
            "transform on a regular grid; on the sphere it needs spherical harmonics, which ESTEL "
            "does not have yet. Pass an operator of 1D or 2D data, or of a tensor product."
        )
    return blocks, product


def _frequencies(n: Any, function: str) -> NDArray[np.float64]:
    if not _is_int(n) or int(n) < 2:
        raise ValueError(
            f"diagnostics.{function}(N={n!r}): pass the number of frequencies along each axis, an "
            "integer of 2 or more, for example 256."
        )
    found: NDArray[np.float64] = np.fft.fftfreq(int(n))
    return found


def _transform(kernel: NDArray[Any], f: NDArray[np.float64], before: int) -> NDArray[np.complex128]:
    """The transform of one kernel at the frequencies ``f`` along each of its axes, its tap
    ``before`` being the pixel where it is applied."""
    phases = np.exp(-2j * np.pi * f[:, None] * (np.arange(kernel.shape[-1]) - before))
    found: NDArray[np.complex128] = np.matmul(phases, kernel.astype(np.complex128))
    return found if kernel.ndim == 1 else np.matmul(found, phases.T)


def _response(block: WaveletPlanCartesian, f: NDArray[np.float64]) -> dict[str, NDArray[Any]]:
    bank, smoothing = block.bank(), block.smoothing_kernel()

    def smoothed(steps: int) -> NDArray[np.complex128]:
        """The transform of ``steps`` smoothings, one per level (maths.md §1.0, Ŝ_d)."""
        total = np.ones((f.size,) * block.ndim, dtype=np.complex128)
        for d in range(steps):
            total = total * _transform(smoothing, 2**d * f, before=2)  # the padding of M-DOWN
        return total

    wavelets = [
        smoothed(level)
        * np.stack([_transform(k, 2**level * f, before=k.shape[-1] // 2) for k in bank])
        for level in block.scale_levels[: block.J]
    ]
    return {
        "frequency": f.copy(),
        "wavelets": np.stack(wavelets),
        # The smoothing of one more step, without its stride (maths.md M-LOWPASS).
        "lowpass": smoothed(block.lowpass_level + 1),
    }
