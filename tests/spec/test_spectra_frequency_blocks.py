"""The oracle of the power spectrum of 1D data, each mode binned at its physical frequency (LF49,
task 5; ``docs/maths.md`` §1.19, M-PS-FREQ, "1D data"). Tensor products come with LF10's task 5.

The 2D part of the entry is tested in ``test_spectra_frequency.py``. Here the oracle is checked on
what is known apart from it:

- the card's "Done when": a cosine on an odd N has its closed form at the frequency |k₁| / N;
- the spectra of LF10 (M-PS-1D), which this rule must leave as they are on an axis of even size,
  for the four estimators;
- the band estimators on an odd N, rebuilt with the windows written out in this file.

Every test runs in the fast tier, on 16 to 33 pixels (8 in a case that raises).
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel._spec import spectra as spec

pytestmark = pytest.mark.maths("M-PS-FREQ")
Array = NDArray[Any]
RTOL = 1e-12
"""Float64 rounding of sums over the modes or the pixels of a signal, with a margin."""
XI0 = 1 / (2 * math.sqrt(2))
"""ξ₀, in cycles per pixel (M-WAV-2D)."""
ESTIMATORS = [
    pytest.param("fft", True, False, id="fft"),
    pytest.param("pbc_mask", False, False, id="pbc_mask"),
    pytest.param("nan_mask", True, True, id="nan_mask"),
    pytest.param("pbc_nan_mask", False, True, id="pbc_nan_mask"),
]
"""The estimator the automatic choice takes, whether the data are periodic, and masked."""


def _assert_close(found: Any, expected: Any) -> None:
    """Same shape, NaN at the same entries, and values within RTOL of the largest expected one."""
    found, expected = np.asarray(found), np.asarray(expected)
    assert found.shape == expected.shape
    assert np.array_equal(np.isnan(found), np.isnan(expected))
    np.testing.assert_allclose(found, expected, rtol=0, atol=RTOL * np.nanmax(np.abs(expected)))


def _field(shape: tuple[int, ...], seed: int) -> Array:
    """A seeded white field of mean 0.5."""
    out: Array = np.random.default_rng(seed).standard_normal(shape) + 0.5
    return out


def _windows(n: int, J: int) -> Array:  # noqa: N803
    """``(n_b, N)``: the windows at the frequency of each mode, written out apart from the oracle,
    with J_min = 0 and the default number of bins: the log-Gaussians of M-PS-FREQ, null at f = 0."""
    frequency = np.abs(np.fft.fftfreq(n))
    n_bins = max(4, 3 * (J - 1))
    edges = np.linspace(np.log(XI0 / 2 ** (J - 1)), np.log(XI0), n_bins + 1)
    delta = edges[1] - edges[0]
    log_f = np.log(np.where(frequency > 0, frequency, 1.0))
    found = [
        np.where(frequency > 0, np.exp(-((log_f - (low + high) / 2) ** 2) / (2 * delta**2)), 0.0)
        for low, high in itertools.pairwise(edges)
    ]
    return np.stack(found)


@pytest.mark.parametrize("method", ["fft", "nan_mask"])
@pytest.mark.parametrize(("n", "mode"), [(33, 5), (33, 16), (17, 1), (32, 5)])
def test_a_cosine_has_its_closed_form_at_its_physical_frequency(
    n: int, mode: int, method: str
) -> None:
    """The card's "Done when": A cos(2π k₀ n / N + φ) holds the two modes ±k₀ with the power
    A² N / 4 each, so PS_b = A² N W_b(k₀ / N) / (2 Z_b), the windows and Z_b written out in this
    file. On an odd N M-PS-1D, which reads the mode at k₀ / (N - 1), gives another value."""
    j = 3 if n > 17 else 2
    amplitude = 1.7
    field = amplitude * np.cos(2 * np.pi * mode * np.arange(n) / n + 0.4)
    windows = _windows(n, j)
    expected = amplitude**2 * n * windows[:, mode] / (2 * windows.sum(axis=1))
    found = spec.spec_spectra_frequency_1d(field, True, J=j, method=method)
    assert found["method"] == method
    _assert_close(found["PS"][0, 0, 0].real, expected)
    assert np.all(found["PS"].imag == 0.0)
    old = spec.spec_spectra_1d(field, True, J=j, method=method)["PS"][0, 0, 0].real
    moved = np.abs(old - expected).max() / expected.max()
    assert moved > 1e-3 if n % 2 else moved < RTOL


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="default"),
        pytest.param({"J": 5, "Jmin": 1}, id="jmin"),
        pytest.param({"J": 4, "Jmin": 1, "n_bins": 5}, id="n-bins"),
        pytest.param({"cross_matrix": np.eye(2, dtype=bool)}, id="auto-spectra"),
    ],
)
@pytest.mark.parametrize(("method", "pbc", "masked"), ESTIMATORS)
def test_an_even_axis_keeps_the_spectrum_of_m_ps_1d(
    method: str, pbc: bool, masked: bool, options: dict[str, Any]
) -> None:
    """On an even N, |k₁| / N is the frequency M-PS-1D reads: the four estimators are unchanged,
    for two maps of two channels, with J_min = 1, its default number of bins and one given, and for
    the pairs of a ``cross_matrix``."""
    field = _field((2, 2, 32), seed=5001)
    if masked:
        field[:, :, 9:11] = np.nan
        field[1, 0, 20] = np.nan  # missing in one map alone: not observed
    found = spec.spec_spectra_frequency_1d(field, pbc, **options)
    old = spec.spec_spectra_1d(field, pbc, **options)
    assert found["method"] == old["method"] == method
    _assert_close(found["PS"].real, old["PS"].real)


@pytest.mark.parametrize(("n", "J"), [(16, None), (32, None), (33, None), (17, None), (32, 4)])
def test_the_bins_of_an_axis(n: int, J: int | None) -> None:  # noqa: N803
    """The frequency |k₁| / N of each mode, every mode kept; the windows and Z_b written out in this
    file; and what the rule leaves unchanged: J, the number of bins, the borders of M-PS-1D, and the
    centres, those of M-PS-1D in cycles per pixel."""
    bins = spec.spec_spectrum_bins_frequency_1d((n,), J=J)
    np.testing.assert_allclose(bins["frequency"], np.abs(np.fft.fftfreq(n)), rtol=1e-15)
    assert bins["kept"].all()
    expected = _windows(n, bins["J"])
    np.testing.assert_allclose(bins["windows"], expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(bins["norm"], expected.sum(axis=1), rtol=1e-12)
    old = spec.spec_spectrum_bins_1d((n,), J=J)
    assert (bins["J"], bins["n_bins"], bins["N_max"]) == (old["J"], old["n_bins"], old["N_max"])
    assert np.array_equal(bins["borders"], old["borders"])
    np.testing.assert_allclose(bins["centers"], old["centers"] / (2 * old["N_max"]), rtol=1e-14)


@pytest.mark.parametrize(("method", "pbc", "masked"), ESTIMATORS)
def test_estimators_on_an_odd_axis_rebuilt_apart(method: str, pbc: bool, masked: bool) -> None:
    """The four estimators on one map of two channels of 33 pixels, against the formulas rebuilt
    with the windows written out in this file: the weighted sum of the modes for ``fft``; for the
    others one inverse FFT per bin, the missing pixels filled with the mean of the valid ones, the
    hard mask with the border of M-PS-1D, and the prefactor N / Σ weight."""
    n = 33
    field = _field((1, 2, n), seed=5009)
    missing = np.zeros(n, dtype=bool)
    if masked:
        missing[[9, 10, 11, 20]] = True
    found = spec.spec_spectra_frequency_1d(np.where(missing, np.nan, field), pbc)
    assert found["method"] == method
    windows, borders = _windows(n, 3), spec.spec_spectrum_bins_1d((n,))["borders"]
    filled = np.where(missing, field[..., ~missing].mean(axis=-1, keepdims=True), field)
    x_hat = np.fft.fft(filled, norm="ortho")
    expected = np.full((1, 2, 2, windows.shape[0]), np.nan)
    for b, window in enumerate(windows):
        inside = (np.arange(n) >= borders[b]) & (np.arange(n) < n - borders[b])
        weight = (~missing) * (inside if not pbc else 1.0)
        bands = np.fft.ifft(x_hat * np.sqrt(window), norm="ortho").real
        for c1, c2 in ((0, 0), (0, 1), (1, 1)):
            if method == "fft":
                power = (x_hat[0, c1] * np.conj(x_hat[0, c2])).real
                expected[0, c1, c2, b] = np.sum(window * power) / window.sum()
            else:
                total = np.sum(weight * bands[0, c1] * bands[0, c2])
                expected[0, c1, c2, b] = n / weight.sum() * total / window.sum()
    _assert_close(found["PS"].real, expected)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        pytest.param(
            lambda: spec.spec_spectra_frequency_1d(np.ones(8), True),
            r"^J=1, J_min=0.*M-PS-1D, OP-93",
            id="1d-eight-pixels",
        ),
        pytest.param(
            lambda: spec.spec_spectra_frequency_1d(np.ones(32), None),  # type: ignore[arg-type]
            "pass True or False",
            id="1d-pbc-none",
        ),
        pytest.param(
            lambda: spec.spec_spectrum_bins_frequency_1d((32,), n_bins=0),
            "positive",
            id="1d-no-bin",
        ),
        pytest.param(
            lambda: spec.spec_spectra_frequency_1d(np.r_[np.nan, np.ones(31)], True, method="fft"),
            "missing pixels",
            id="1d-nan-with-fft",
        ),
        pytest.param(
            lambda: spec.spec_spectra_frequency_1d(np.full((2, 32), np.nan), True),
            "no pixel is valid in every batch element and channel",
            id="1d-no-observed-pixel",
        ),
        pytest.param(
            lambda: spec.spec_spectra_frequency_1d(np.r_[1.0, np.full(31, np.nan)], False),
            "no observed pixel lies inside its border",
            id="1d-null-bin-of-pbc-nan-mask",
        ),
    ],
)
def test_errors(call: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()
