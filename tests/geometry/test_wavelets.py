"""Unit tests of the Cartesian wavelet banks and of the smoothing kernel (maths.md M-WAV-2D,
M-WAV-1D, M-SMOOTH-2D, M-SMOOTH-1D;
task T2.2).

Properties that hold by construction, and the validation of the parameters. Equality with STL's
kernels is in ``tests/parity/test_kernels.py``. The banks are NumPy float64 whatever the run's
dtype and backend (tag N of reference, §9.4). STL's kernels do not satisfy the Littlewood-Paley
condition exactly, and 1.0.0 does not test it (transfer document, Part II, §12.5; LF22).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from estel.wavelets._banks_cartesian import (
    FOURIER_GRID,
    KERNEL_SIZE_CARTESIAN,
    bump_steerable_1d,
    bump_steerable_2d,
    smoothing_kernel_cartesian,
)
from estel.wavelets._checks import _check_zero_sum

pytestmark = pytest.mark.maths("M-WAV-2D", "M-WAV-1D", "M-SMOOTH-2D", "M-SMOOTH-1D")


@pytest.mark.parametrize("n_orientations", [1, 2, 3, 4, 8, 16])  # allow-large-L: #133
@pytest.mark.parametrize("size", [3, KERNEL_SIZE_CARTESIAN, 7])
def test_bump_steerable_2d_shape_dtype_and_zero_mean(n_orientations: int, size: int) -> None:
    kernels = bump_steerable_2d(n_orientations, size)
    assert kernels.shape == (n_orientations, size, size)
    assert kernels.dtype == np.complex128
    np.testing.assert_allclose(kernels.sum(axis=(1, 2)), 0.0, atol=1e-15)
    assert np.all(np.abs(kernels).max(axis=(1, 2)) > 0.0)


def test_bump_steerable_2d_orientation_0_oscillates_along_axis_2() -> None:
    """θ_0 = π/2 from axis 1: orientation 0 responds to oscillations along axis 2 (OP-22)."""
    response = np.abs(np.fft.fft2(bump_steerable_2d(4)[0], s=(64, 64)))
    k1, k2 = (int(k) for k in np.unravel_index(np.argmax(response), response.shape))
    k1, k2 = (k - 64 if k >= 32 else k for k in (k1, k2))
    assert abs(k2) > abs(k1)


def test_bump_steerable_1d_shape_and_conjugate() -> None:
    analytic = bump_steerable_1d()
    both = bump_steerable_1d(conjugate=True)
    assert analytic.shape == (1, KERNEL_SIZE_CARTESIAN)
    assert both.shape == (2, KERNEL_SIZE_CARTESIAN)
    assert both.dtype == np.complex128
    np.testing.assert_array_equal(both[0], analytic[0])
    np.testing.assert_array_equal(both[1], np.conj(analytic[0]))
    np.testing.assert_allclose(analytic.sum(), 0.0, atol=1e-15)


def test_bump_steerable_1d_default_xi0_is_nyquist() -> None:
    """ξ₀ = N/2 by default (M-WAV-1D, OP-28)."""
    np.testing.assert_array_equal(bump_steerable_1d(), bump_steerable_1d(FOURIER_GRID / 2))
    assert not np.allclose(bump_steerable_1d(), bump_steerable_1d(FOURIER_GRID / 4))


def test_banks_are_new_arrays() -> None:
    first = bump_steerable_2d(4)
    first[...] = 0.0
    assert np.abs(bump_steerable_2d(4)).max() > 0.0
    s = smoothing_kernel_cartesian(2)
    s[...] = 0.0
    assert smoothing_kernel_cartesian(2).sum() > 0.5


def _assert_zero_sum(kernels: np.ndarray, ndim: int) -> None:
    """|sum| <= 1e-12 max|kernel| in float64 for each kernel (reference, §10.7.11, rule 3)."""
    axes = tuple(range(-ndim, 0))
    values = np.asarray(kernels, dtype=np.complex128)
    sums = np.abs(values.sum(axis=axes))
    peaks = np.abs(values).max(axis=axes)
    assert np.all(peaks > 0.0)
    assert np.all(sums <= 1e-12 * peaks), sums / peaks
    _check_zero_sum(kernels, ndim, "test bank")


@pytest.mark.parametrize("n_orientations", [1, 2, 3, 4, 8, 16])  # allow-large-L: #133
@pytest.mark.parametrize("size", [3, KERNEL_SIZE_CARTESIAN, 7, 31])
def test_every_2d_band_pass_kernel_is_zero_sum(n_orientations: int, size: int) -> None:
    _assert_zero_sum(bump_steerable_2d(n_orientations, size), ndim=2)


@pytest.mark.parametrize("xi0", [None, FOURIER_GRID / 4, FOURIER_GRID / 8, 10.0])
@pytest.mark.parametrize("size", [3, KERNEL_SIZE_CARTESIAN, 7, 31])
@pytest.mark.parametrize("conjugate", [False, True])
def test_every_1d_band_pass_kernel_is_zero_sum(
    xi0: float | None, size: int, conjugate: bool
) -> None:
    _assert_zero_sum(bump_steerable_1d(xi0, size, conjugate), ndim=1)


@pytest.mark.parametrize("ndim", [1, 2])
def test_zero_sum_check_rejects_a_kernel_with_a_non_zero_sum(ndim: int) -> None:
    """Reference, §10.7.11, rule 3: the construction fails, naming the kernel."""
    bank = bump_steerable_2d(4) if ndim == 2 else bump_steerable_1d(conjugate=True)
    peak = np.abs(bank[1]).max()
    n_pixels = bank[1].size
    bank[1] += 1e-9 * peak / n_pixels  # |sum| = 1e-9 max|kernel|, above the 1e-12 tolerance
    _check_zero_sum(bank[:1], ndim, "unchanged")
    with pytest.raises(ValueError, match=r"my bank: kernel 1 is not zero-sum"):
        _check_zero_sum(bank, ndim, "my bank")


@pytest.mark.parametrize("value", [0, -1])
def test_bump_steerable_2d_rejects_l_below_one(value: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        bump_steerable_2d(value)


@pytest.mark.parametrize("value", [2.0, True, "4", None])
def test_bump_steerable_2d_rejects_non_integer_l(value: Any) -> None:
    with pytest.raises(TypeError, match="integer"):
        bump_steerable_2d(value)


@pytest.mark.parametrize("size", [0, 4, -3, FOURIER_GRID + 1])
def test_banks_reject_bad_sizes(size: int) -> None:
    with pytest.raises(ValueError, match="odd"):
        bump_steerable_2d(4, size)
    with pytest.raises(ValueError, match="odd"):
        bump_steerable_1d(size=size)


@pytest.mark.parametrize("xi0", [0.0, -1.0, float("nan"), float("inf"), "128"])
def test_bump_steerable_1d_rejects_bad_xi0(xi0: Any) -> None:
    with pytest.raises(ValueError, match="positive frequency"):
        bump_steerable_1d(xi0)


def test_bump_steerable_1d_rejects_non_boolean_conjugate() -> None:
    with pytest.raises(TypeError, match="True"):
        bump_steerable_1d(conjugate=2)  # type: ignore[arg-type]


def test_smoothing_kernel_2d_is_stls_table() -> None:
    """M-SMOOTH-2D: 6 x 6, symmetric, the product of the 1D kernel up to the rounding of STL's
    literals, summing to 1 up to that rounding (1.00000004)."""
    h2 = smoothing_kernel_cartesian(2)
    h1 = smoothing_kernel_cartesian(1)
    assert h2.shape == (6, 6)
    assert h2.dtype == np.float64
    np.testing.assert_array_equal(h2, h2.T)
    np.testing.assert_array_equal(h2, h2[::-1, ::-1])
    np.testing.assert_allclose(h2, np.outer(h1, h1), atol=1e-8)
    assert h2.sum() == pytest.approx(1.0, abs=1e-7)
    assert h2[2, 2] == 0.2424694


def test_smoothing_kernel_1d_is_the_third_row_normalized() -> None:
    """M-SMOOTH-1D: the third row of the 2D table divided by its sum (0.49241182 at the centre)."""
    h1 = smoothing_kernel_cartesian(1)
    row = smoothing_kernel_cartesian(2)[2]
    np.testing.assert_array_equal(h1, row / 0.49241182)  # the correctly rounded sum
    assert h1.sum() == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_allclose(
        h1, [-0.04879268, 0.05638086, 0.49241182, 0.49241182, 0.05638086, -0.04879268], atol=5e-9
    )


@pytest.mark.parametrize("ndim", [0, 3, True])
def test_smoothing_kernel_rejects_other_dimensions(ndim: Any) -> None:
    with pytest.raises(ValueError, match="ndim=1 or ndim=2"):
        smoothing_kernel_cartesian(ndim)
