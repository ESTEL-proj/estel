"""The oracle of the power spectrum of 1D data (LF10; maths.md §2.7, M-PS-1D). Since LF49 the
engine is compared with ``spec_spectra_frequency_1d`` (M-PS-FREQ; ``test_spectra_operator.py``),
which equals this oracle on an even size (``test_spectra_frequency_blocks.py``). Tensor products
come with task 5 of LF10.

No fixture holds these spectra: STL-Dev ``2D+1D`` predates the estimators of v1.6.0, and no
behaviour of STL is kept (``docs/register/decisions.md``, rows of 25 November 2026 on LF10). The
oracle is checked on what is known apart from it:

- closed forms: the spectrum of a cosine, and of a field whose modes all have the same power;
- brute-force NumPy sums: the border from the kernel of each bin computed with an inverse FFT; the
  band estimators computed in pixel space, as circular convolutions;
- the 2D oracle, which STL's fixtures check (``test_spectra.py``): the centres and the windows are
  those of the square image of the same side.

Every test runs in the fast tier, on 16 to 33 pixels (64 for one border, 8 in the cases that
raise).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel._spec import spectra as spec

Array = NDArray[Any]
RTOL = 1e-12
"""Float64 rounding of sums over the modes or the pixels of a signal, with a margin."""


def _assert_close(found: Any, expected: Any) -> None:
    """Same shape, NaN at the same entries, and values within RTOL of the largest expected one."""
    found, expected = np.asarray(found), np.asarray(expected)
    assert found.shape == expected.shape
    assert np.array_equal(np.isnan(found), np.isnan(expected))
    scale = np.nanmax(np.abs(expected))
    np.testing.assert_allclose(found, expected, rtol=0, atol=RTOL * scale)


def _field(shape: tuple[int, ...], seed: int) -> Array:
    """A seeded white field of mean 0.5; its channels, when it has some, are independent draws."""
    out: Array = np.random.default_rng(seed).standard_normal(shape) + 0.5
    return out


# ====================================================================== 1D data: M-PS-1D


@pytest.mark.maths("M-PS-1D")
@pytest.mark.parametrize(
    ("n", "n_max", "j", "n_bins", "last"),
    [
        pytest.param(32, 16, 3, 6, 1.0, id="32"),
        pytest.param(33, 16, 3, 6, 2.0, id="33-no-nyquist-mode"),
        pytest.param(16, 8, 2, 4, 1.0, id="16"),
    ],
)
def test_bins_of_1d_data(n: int, n_max: int, j: int, n_bins: int, last: float) -> None:
    """N_max = ⌊N/2⌋, the default J = ⌊log₂ N⌋ - 2 and n_b, the band of M-PS-2D read with this
    N_max, N_k = 1 for k = 0 and for the Nyquist mode of an even N and 2 otherwise, the centres
    evenly spaced in ln k, and Z_b = Σ_k N_k W_b(k). The centres and the windows are those of
    M-PS-2D on the square image of the same side, which has the same N_max and J and which STL's
    fixtures check (``test_spectra.py``): with the default bins, and with J_min = 1 and 5 bins."""
    bins = spec.spec_spectrum_bins_1d((n,))
    for options in ({}, {"J": j + 1, "Jmin": 1, "n_bins": 5}):
        axis = spec.spec_spectrum_bins_1d((n,), **options)
        square = spec.spec_spectrum_bins_2d((n, n), **options)
        assert np.array_equal(axis["centers"], square["centers"])
        assert np.array_equal(axis["windows"], square["windows"])
        assert (axis["k_min"], axis["k_max"]) == (square["k_min"], square["k_max"])
    assert (bins["N_max"], bins["J"], bins["n_bins"]) == (n_max, j, n_bins)
    assert bins["k_min"] == pytest.approx(n_max / (math.sqrt(2) * 2 ** (j - 1)), rel=1e-15)
    assert bins["k_max"] == pytest.approx(n_max / math.sqrt(2), rel=1e-15)
    expected_modes = np.full(n_max + 1, 2.0)
    expected_modes[0], expected_modes[-1] = 1.0, last
    assert np.array_equal(bins["n_modes"], expected_modes)
    assert bins["n_modes"].sum() == n
    ratios = bins["centers"][1:] / bins["centers"][:-1]
    np.testing.assert_allclose(ratios, 2 ** ((j - 1) / n_bins), rtol=1e-14)
    assert np.all(bins["windows"][:, 0] == 0.0)
    np.testing.assert_allclose(bins["norm"], bins["windows"] @ bins["n_modes"], rtol=1e-14)


def _border_from_the_kernel(window: Array) -> int:
    """The border of a 1D window W(k), k = 0 … N_max, from its kernel computed apart, as the
    inverse FFT of the window on a periodic axis of 2 N_max pixels: the smallest radius rho within
    which lies 60 % of the whole energy Σ_n g[n]², the two pixels at the distance rho counted
    for half (the trapezoidal rule); the whole energy is Q(N_max)."""
    n_max = window.size - 1
    k = np.abs(np.rint(np.fft.fftfreq(2 * n_max) * 2 * n_max)).astype(int)
    energy = np.fft.ifft(window[k]).real ** 2  # g[n]², n = 0 … N_max - 1, -N_max … -1
    total = energy.sum()
    # The energy within the radius rho: g[0]², the pixels 0 < |n| < rho, and half of the two
    # pixels at |n| = rho; nothing at rho = 0, the whole energy at rho = N_max, where the two
    # pixels ±N_max are one.
    within = [0.0] + [
        energy[0] + 2 * energy[1:rho].sum() + energy[rho] for rho in range(1, n_max + 1)
    ]
    assert within[n_max] == pytest.approx(total, rel=1e-12)
    return next(rho for rho in range(n_max + 1) if within[rho] >= 0.60 * total)


@pytest.mark.maths("M-PS-1D")
@pytest.mark.parametrize(("n", "j"), [(32, None), (16, None), (64, 3), (33, None)])
def test_borders_of_1d_data_from_the_kernel_of_each_bin(n: int, j: int | None) -> None:
    """β_b from the kernel of each bin computed apart (``_border_from_the_kernel``). At N = 32
    the borders are [5, 4, 3, 3, 2, 2]."""
    bins = spec.spec_spectrum_bins_1d((n,), J=j)
    for b, window in enumerate(bins["windows"]):
        assert bins["borders"][b] == _border_from_the_kernel(window)
    if n == 32 and j is None:
        assert bins["borders"].tolist() == [5, 4, 3, 3, 2, 2]


@pytest.mark.maths("M-PS-1D")
@pytest.mark.parametrize("method", ["fft", "nan_mask"])
@pytest.mark.parametrize(("n", "mode"), [(32, 5), (33, 16), (32, 3)])
def test_spectrum_of_a_cosine_1d(n: int, mode: int, method: str) -> None:
    """A cos(2π k₀ n / N + φ) holds the two modes ±k₀ with the power A² N / 4 each:
    PS_b = A² N W_b(k₀) / (2 Z_b), for ``fft`` and for ``nan_mask`` without a missing pixel
    (its band maps are the cosine times √W_b(k₀)). At N = 33, k₀ = 16 is the last radial
    frequency and not a Nyquist mode: N_k counts both of its modes."""
    amplitude, phase = 1.7, 0.4
    field = amplitude * np.cos(2 * np.pi * mode * np.arange(n) / n + phase)
    bins = spec.spec_spectrum_bins_1d((n,))
    expected = amplitude**2 * n * bins["windows"][:, mode] / (2 * bins["norm"])
    found = spec.spec_spectra_1d(field, True, method=method)
    assert found["method"] == method
    _assert_close(found["PS"][0, 0, 0].real, expected)
    assert np.all(found["PS"].imag == 0.0)


@pytest.mark.maths("M-PS-1D")
def test_equal_power_in_every_mode_gives_one_1d() -> None:
    """An impulse of height √N has |x̂|² = 1 at every mode: every bin is 1, a weighted mean."""
    field = np.zeros(32)
    field[11] = math.sqrt(32)
    _assert_close(spec.spec_spectra_1d(field, True)["PS"][0, 0, 0].real, np.ones(6))


def _bands_in_pixel_space(filled: Array, bins: dict[str, Any]) -> Array:
    """``(n_b, N)``: the band maps of one map of even size N, each computed in pixel space as
    the circular convolution with the kernel of √W_b, f_b[n] = Σ_m h_b[m] x[n - m], with explicit
    sums over the pixels; ``h_b[m] = (1/N) Σ_k √W_b(|k|) cos(2π k m / N)``."""
    n = filled.size
    signed = np.rint(np.fft.fftfreq(n) * n)
    out = np.zeros((bins["n_bins"], n))
    for b in range(bins["n_bins"]):
        root = np.sqrt(bins["windows"][b])[np.abs(signed).astype(int)]
        kernel = [float(np.sum(root * np.cos(2 * np.pi * signed * m / n))) / n for m in range(n)]
        for pixel in range(n):
            out[b, pixel] = sum(kernel[m] * filled[(pixel - m) % n] for m in range(n))
    return out


@pytest.mark.maths("M-PS-1D")
@pytest.mark.parametrize("method", ["pbc_mask", "nan_mask", "pbc_nan_mask"])
def test_band_estimators_1d_in_pixel_space(method: str) -> None:
    """The three band estimators on one map of 32 pixels, with the band maps computed in pixel
    space, without a Fourier transform of the data: the filling with the mean of the valid
    pixels, the hard mask of border β_b, the observed pixels, and the prefactor N / Σ weight."""
    n = 32
    field = _field((n,), seed=1001)
    missing = np.zeros(n, dtype=bool)
    if method != "pbc_mask":
        missing[[9, 10, 11, 20]] = True
    data = np.where(missing, np.nan, field)
    bins = spec.spec_spectrum_bins_1d((n,))
    bands = _bands_in_pixel_space(np.where(missing, field[~missing].mean(), field), bins)
    expected = np.zeros(bins["n_bins"])
    for b in range(bins["n_bins"]):
        weight = (~missing).astype(float)
        if method != "nan_mask":
            border = int(bins["borders"][b])
            weight = weight * ((np.arange(n) >= border) & (np.arange(n) < n - border))
        expected[b] = n / weight.sum() * np.sum(weight * bands[b] ** 2) / bins["norm"][b]
    found = spec.spec_spectra_1d(data, method != "nan_mask", method=method)
    assert found["method"] == method
    _assert_close(found["PS"][0, 0, 0].real, expected)


@pytest.mark.maths("M-PS-1D")
def test_channel_pairs_and_batch_1d() -> None:
    """``(Nb, Nc, Nc, n_b)``: NaN below the diagonal and at the pairs left out; the auto spectra
    are those of each map alone; a 2D array is read as (Nc, N) (M-DATA-1D)."""
    field = _field((2, 3, 32), seed=1002)
    cross = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1]], dtype=bool)
    found = spec.spec_spectra_1d(field, True, cross_matrix=cross)["PS"]
    assert found.shape == (2, 3, 3, 6)
    assert np.array_equal(~np.isnan(found[..., 0].real), np.broadcast_to(cross, (2, 3, 3)))
    alone = spec.spec_spectra_1d(field[1, 2], True)["PS"]
    _assert_close(found[1, 2, 2].real, alone[0, 0, 0].real)
    as_channels = spec.spec_spectra_1d(field[0], True)["PS"]
    assert as_channels.shape == (1, 3, 3, 6)


@pytest.mark.maths("M-PS-1D")
@pytest.mark.parametrize(
    ("has_nan", "pbc", "expected"),
    [
        (False, True, "fft"),
        (False, False, "pbc_mask"),
        (True, True, "nan_mask"),
        (True, False, "pbc_nan_mask"),
    ],
)
def test_choice_of_estimator_1d(has_nan: bool, pbc: bool, expected: str) -> None:
    """The table of M-PS-2D, on 1D data."""
    field = _field((32,), seed=1003)
    if has_nan:
        field[14:17] = np.nan
    assert spec.spec_spectra_1d(field, pbc)["method"] == expected


# ====================================================================== errors


@pytest.mark.maths("M-PS-1D")
@pytest.mark.parametrize(
    ("call", "message"),
    [
        pytest.param(
            lambda: spec.spec_spectrum_bins_1d((8,)), "J_min <= J - 2", id="1d-eight-pixels"
        ),
        pytest.param(lambda: spec.spec_spectrum_bins_1d((16, 16)), "not 1D", id="1d-shape"),
        pytest.param(lambda: spec.spec_spectrum_bins_1d((1,)), "at least 2 pixels", id="1d-one"),
        pytest.param(
            lambda: spec.spec_spectrum_bins_1d((32,), n_bins=0), "positive", id="1d-no-bin"
        ),
        pytest.param(
            lambda: spec.spec_spectra_1d(np.ones(32, dtype=complex), True), "real", id="1d-complex"
        ),
        pytest.param(
            lambda: spec.spec_spectra_1d(np.ones((1, 1, 1, 32)), True), "axes", id="1d-four-axes"
        ),
        pytest.param(
            lambda: spec.spec_spectra_1d(np.full((2, 32), np.nan), True),
            "no pixel is valid in every batch element and channel",
            id="1d-no-observed-pixel",
        ),
        pytest.param(
            lambda: spec.spec_spectra_1d(np.r_[np.nan, np.ones(31)], True, method="fft"),
            "missing pixels",
            id="1d-nan-with-fft",
        ),
        pytest.param(
            lambda: spec.spec_spectra_1d(np.ones(32), None),  # type: ignore[arg-type]
            "pbc",
            id="1d-pbc-none",
        ),
        pytest.param(
            lambda: spec.spec_spectra_1d(np.r_[1.0, np.full(31, np.nan)], False),
            "no observed pixel lies inside its border",
            id="1d-null-bin-of-pbc-nan-mask",
        ),
    ],
)
def test_errors(call: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()
