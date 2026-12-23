"""The oracle of the 2D power spectrum binned at the physical frequency of each mode, written
ahead of its engine (LF49; ``docs/maths_step2.md``, M-PS-FREQ; ``docs/agents/value_changes.md``).

STL bins the rounded radial frequency (M-PS-2D), so no fixture holds these spectra. The oracle is
checked on what is known apart from it:

- the card's "Done when": on a 32 x 64 image, two modes of the same frequency on the two axes
  have the same weight in every bin, where M-PS-2D gives them different bins;
- closed forms: the spectrum of a cosine with the window written out in the test; a field with
  the same power in every mode; a field with the power f⁻³ at each mode, whose binned spectrum
  is the same on a rectangular and on a square image, where M-PS-2D is off by a factor 3;
- symmetries: an image and its transpose have the same spectrum, for the four estimators;
- sums rebuilt apart: the windows from the frequencies of ``np.fft.fftfreq``, the three band
  estimators with one inverse FFT per bin;
- M-PS-2D, which STL's fixtures check (``test_spectra.py``): the borders, the number of bins and
  the centres in cycles per pixel are unchanged.

The other item of the card's "Done when", the binned spectra of 32 x 64 and 32 x 32 draws of a
process within their statistical error, is a test of the engine, in the full tier.

Every test runs in the fast tier, on 16 to 64 pixels per axis.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel._spec import spectra as spec

pytestmark = pytest.mark.maths("M-PS-FREQ")
Array = NDArray[Any]
RTOL = 1e-12
"""Float64 rounding of sums over at most 2048 modes or pixels, with a margin."""
XI0 = 1 / (2 * math.sqrt(2))
"""ξ₀, in cycles per pixel (M-WAV-2D)."""


def _assert_close(found: Any, expected: Any) -> None:
    """Same shape, NaN at the same entries, and values within RTOL of the largest expected one."""
    found, expected = np.asarray(found), np.asarray(expected)
    assert found.shape == expected.shape
    assert np.array_equal(np.isnan(found), np.isnan(expected))
    np.testing.assert_allclose(found, expected, rtol=0, atol=RTOL * np.nanmax(np.abs(expected)))


def _frequencies(shape: tuple[int, int]) -> Array:
    """The frequency of each mode of the full plane, in cycles per pixel, from NumPy's own."""
    out: Array = np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :])
    return out


def _windows(shape: tuple[int, int], J: int, Jmin: int = 0) -> Array:  # noqa: N803
    """``(n_b, N1, N2)``: the windows of M-PS-FREQ written out apart from the oracle, with the
    default number of bins: edges evenly spaced in ln f from ξ₀ / 2^(J-1) to ξ₀ / 2^J_min, the
    log-Gaussian of width Δ around each centre, null at f = 0 and beyond 1/2 cycle per pixel."""
    frequency = _frequencies(shape)
    n_bins = max(4, round(3 * (J - 1 - Jmin)))
    edges = np.linspace(np.log(XI0 / 2 ** (J - 1)), np.log(XI0 / 2**Jmin), n_bins + 1)
    inside = (frequency > 0) & (frequency <= 0.5)
    log_f = np.log(np.where(inside, frequency, 1.0))
    centres = (edges[:-1] + edges[1:]) / 2
    delta = edges[1] - edges[0]
    out: Array = np.where(
        inside, np.exp(-((log_f - centres[:, None, None]) ** 2) / (2 * delta**2)), 0.0
    )
    return out


def _field(shape: tuple[int, ...], seed: int) -> Array:
    """A seeded white field of mean 0.5."""
    out: Array = np.random.default_rng(seed).standard_normal(shape) + 0.5
    return out


def _with_power(shape: tuple[int, int], slope: float, seed: int) -> Array:
    """A real field whose modes have exactly the power f^slope (0 at f = 0), with the phases of a
    seeded white field: dividing the transform of a real field by its modulus keeps its Hermitian
    symmetry."""
    white = np.fft.fft2(np.random.default_rng(seed).standard_normal(shape), norm="ortho")
    frequency = _frequencies(shape)
    amplitude = np.where(frequency > 0, np.where(frequency > 0, frequency, 1.0) ** (slope / 2), 0.0)
    out: Array = np.fft.ifft2(white / np.abs(white) * amplitude, norm="ortho").real
    return out


# ---------------------------------------------------------------------- frequencies and bins


def test_two_modes_of_the_same_frequency_weigh_the_same() -> None:
    """The card's "Done when": on a 32 x 64 image the modes (3, 0) and (0, 6), both at 3/32 cycle
    per pixel, have the same weight in every bin, and the cosines that hold them the same
    spectrum; M-PS-2D bins them at the radial frequencies 3 and 6, and their spectra differ."""
    shape = (32, 64)
    bins = spec.spec_spectrum_bins_frequency_2d(shape)
    assert bins["frequency"][3, 0] == bins["frequency"][0, 6] == 3 / 32
    assert np.array_equal(bins["windows"][:, 3, 0], bins["windows"][:, 0, 6])
    rows, cols = np.meshgrid(np.arange(32), np.arange(64), indexing="ij")
    along_1 = np.cos(2 * np.pi * 3 * rows / 32)
    along_2 = np.cos(2 * np.pi * 6 * cols / 64)
    first = spec.spec_spectra_frequency_2d(along_1, True)["PS"][0, 0, 0].real
    second = spec.spec_spectra_frequency_2d(along_2, True)["PS"][0, 0, 0].real
    _assert_close(second, first)
    old_1 = spec.spec_spectra_2d(along_1, True)["PS"][0, 0, 0].real
    old_2 = spec.spec_spectra_2d(along_2, True)["PS"][0, 0, 0].real
    assert np.abs(old_2 - old_1).max() > 0.5 * np.abs(old_1).max()


@pytest.mark.parametrize(
    ("shape", "n_kept"),
    [
        ((32, 32), 795),
        ((32, 64), 1595),
        ((33, 33), 861),
        ((16, 16), 195),
        ((17, 16), 212),
        # Eight modes on the circle off the axes, (±6, ±8) and (±8, ±6): (6/20)² + (8/20)² = 1/4.
        ((20, 20), 315),
    ],
)
def test_modes_kept_are_those_within_half_a_cycle_per_pixel(
    shape: tuple[int, int], n_kept: int
) -> None:
    """f = √((k₁/N₁)² + (k₂/N₂)²) exactly, and the modes kept are the disk f ≤ 1/2: its count,
    the Nyquist modes of the even axes on the circle, no window outside it, none at **k** = 0.
    The count is that of the integer rule, the modes on the circle included."""
    frequency, kept = spec.spec_mode_frequencies_2d(shape)
    np.testing.assert_allclose(frequency, _frequencies(shape), rtol=1e-15)
    assert np.array_equal(kept, _frequencies(shape) <= 0.5)
    assert int(kept.sum()) == n_kept
    for axis, n in enumerate(shape):
        if n % 2 == 0:
            nyquist = (n // 2, 0) if axis == 0 else (0, n // 2)
            assert frequency[nyquist] == 0.5
            assert kept[nyquist]
    windows = spec.spec_spectrum_bins_frequency_2d(shape, J=2)["windows"]
    assert np.all(windows[:, ~kept] == 0.0)
    assert np.all(windows[:, 0, 0] == 0.0)
    assert np.all(windows[:, kept & (frequency > 0)] > 0.0)


@pytest.mark.parametrize(
    ("shape", "J", "Jmin"), [((32, 64), 3, 0), ((33, 17), 2, 0), ((64, 64), 4, 1), ((16, 16), 2, 0)]
)
def test_windows_and_normalisation_written_out(shape: tuple[int, int], J: int, Jmin: int) -> None:  # noqa: N803
    """W_b(**k**) and Z_b = Σ_**k** W_b(**k**) against the formula written out in this file."""
    bins = spec.spec_spectrum_bins_frequency_2d(shape, J=J, Jmin=Jmin)
    expected = _windows(shape, J, Jmin)
    np.testing.assert_allclose(bins["windows"], expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(bins["norm"], expected.sum(axis=(1, 2)), rtol=1e-12)
    assert (bins["f_min"], bins["f_max"]) == (XI0 / 2 ** (J - 1), XI0 / 2**Jmin)


@pytest.mark.parametrize(
    "shape", [(16, 16), (32, 32), (64, 64), (33, 33), (32, 64), (17, 16), (48, 32)]
)
def test_borders_bins_and_centres_are_those_of_m_ps_2d(shape: tuple[int, int]) -> None:
    """What M-PS-FREQ leaves unchanged: J, the number of bins, the borders β_b, value for value,
    and the centres, which are those of M-PS-2D in cycles per pixel, c_b / (2 N_max)."""
    new = spec.spec_spectrum_bins_frequency_2d(shape)
    old = spec.spec_spectrum_bins_2d(shape)
    assert (new["J"], new["n_bins"], new["N_max"]) == (old["J"], old["n_bins"], old["N_max"])
    assert np.array_equal(new["borders"], old["borders"])
    np.testing.assert_allclose(new["centers"], old["centers"] / (2 * old["N_max"]), rtol=1e-14)
    np.testing.assert_allclose(new["radial_windows"], old["windows"], rtol=1e-12, atol=1e-300)


# ---------------------------------------------------------------------- closed forms


@pytest.mark.parametrize("method", ["fft", "nan_mask"])
@pytest.mark.parametrize(
    ("shape", "mode", "J"),
    [
        pytest.param((32, 64), (3, -10), 3, id="32x64"),
        pytest.param((33, 17), (-5, 2), 2, id="33x17-odd"),
        # The mode (1, 1), of frequency √2 / 32, which M-PS-2D counts at the radial frequency 1.
        pytest.param((32, 32), (1, 1), 3, id="32x32-diagonal"),
    ],
)
def test_spectrum_of_a_cosine(
    shape: tuple[int, int],
    mode: tuple[int, int],
    J: int,  # noqa: N803
    method: str,
) -> None:
    """A cos(2π (k₁ n₁/N₁ + k₂ n₂/N₂)) holds the two modes ±(k₁, k₂) with the power N_pix / 4
    each: PS_b = N_pix W_b(f) / (2 Z_b), with W_b at the frequency f of the mode and Z_b written
    out in this file; for ``fft``, and for ``nan_mask`` without a missing pixel."""
    n1, n2 = shape
    k1, k2 = mode
    rows, cols = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
    field = np.cos(2 * np.pi * (k1 * rows / n1 + k2 * cols / n2))
    windows = _windows(shape, J)
    expected = n1 * n2 * windows[:, k1 % n1, k2 % n2] / (2 * windows.sum(axis=(1, 2)))
    found = spec.spec_spectra_frequency_2d(field, True, J=J, method=method)
    assert found["method"] == method
    _assert_close(found["PS"][0, 0, 0].real, expected)
    assert np.all(found["PS"].imag == 0.0)


def test_equal_power_gives_one_and_a_constant_is_in_no_bin() -> None:
    """An impulse of height √N_pix has |x̂|² = 1 at every mode: every bin is 1. The mode **k** = 0
    has no weight: adding a constant changes nothing."""
    field = np.zeros((32, 48))
    field[5, 7] = math.sqrt(field.size)
    _assert_close(spec.spec_spectra_frequency_2d(field, True)["PS"][0, 0, 0].real, np.ones(6))
    seeded = _field((32, 48), seed=4901)
    first = spec.spec_spectra_frequency_2d(seeded, True)["PS"].real
    second = spec.spec_spectra_frequency_2d(seeded + 3.0, True)["PS"].real
    _assert_close(second, first)


@pytest.mark.parametrize(
    ("shape", "old_factor"),
    [((32, 64), (3.0, 3.2)), ((32, 48), (1.85, 1.95)), ((64, 32), (3.0, 3.2))],
)
def test_a_power_law_has_the_same_bins_on_a_rectangle_and_on_a_square(
    shape: tuple[int, int], old_factor: tuple[float, float]
) -> None:
    """Fields whose modes have exactly the power f⁻³: the binned spectrum of a rectangular image
    equals that of a 32 x 32 one within 0.1 % in every bin (the measurement behind the decision
    of 25 November 2026), where M-PS-2D, which reads the long axis in the mode numbers of the
    short one, is off by a factor 3 at 32 x 64 and 1.9 at 32 x 48 (OP-6)."""
    rectangle = _with_power(shape, -3.0, seed=4902)
    square = _with_power((32, 32), -3.0, seed=4903)
    new = spec.spec_spectra_frequency_2d(rectangle, True, J=3)["PS"][0, 0, 0].real
    reference = spec.spec_spectra_frequency_2d(square, True, J=3)["PS"][0, 0, 0].real
    np.testing.assert_allclose(new / reference, 1.0, rtol=0, atol=1e-3)
    old = spec.spec_spectra_2d(rectangle, True, J=3)["PS"][0, 0, 0].real
    old_reference = spec.spec_spectra_2d(square, True, J=3)["PS"][0, 0, 0].real
    assert np.all((old / old_reference > old_factor[0]) & (old / old_reference < old_factor[1]))


def test_a_square_image_changes_through_the_rounding_removed() -> None:
    """On a 32 x 32 field of power f⁻³, the bins move by +14 % (the lowest), then +4.5, +0.5,
    +3.0, +3.0 and +2.1 % against M-PS-2D: the numbers of the decision of 25 November 2026."""
    field = _with_power((32, 32), -3.0, seed=4904)
    new = spec.spec_spectra_frequency_2d(field, True)["PS"][0, 0, 0].real
    old = spec.spec_spectra_2d(field, True)["PS"][0, 0, 0].real
    np.testing.assert_allclose(
        new / old, [1.1387, 1.0450, 1.0050, 1.0301, 1.0300, 1.0208], rtol=0, atol=2e-4
    )


# ---------------------------------------------------------------------- the estimators


def _masked(field: Array) -> Array:
    out = np.array(field)
    out[..., 3:6, 9:13] = np.nan
    out[..., 20, 2] = np.nan
    return out


@pytest.mark.parametrize(
    ("method", "pbc", "masked"),
    [
        ("fft", True, False),
        ("pbc_mask", False, False),
        ("nan_mask", True, True),
        ("pbc_nan_mask", False, True),
    ],
)
def test_estimators_rebuilt_apart(method: str, pbc: bool, masked: bool) -> None:
    """The automatic choice and each estimator on two 32 x 16 maps of two channels, against the
    formulas rebuilt with the windows written out in this file: the weighted sum of the modes
    for ``fft``; for the others one inverse FFT per bin, the missing pixels of each map filled
    with the mean of its valid ones, the hard mask of the border of M-PS-2D, the pixels
    observed in every map, and the prefactor N_pix / Σ weight."""
    shape = (32, 16)
    field = _field((2, 2, *shape), seed=4905)
    data = _masked(field) if masked else field
    missing = np.isnan(data)
    found = spec.spec_spectra_frequency_2d(data, pbc)
    assert found["method"] == method
    windows = _windows(shape, 2)
    borders = spec.spec_spectrum_bins_2d(shape)["borders"]
    filled = np.array(data)
    for b in range(2):
        for c in range(2):
            filled[b, c][missing[b, c]] = data[b, c][~missing[b, c]].mean()
    x_hat = np.fft.fft2(filled, norm="ortho")
    observed = (~missing.any(axis=(0, 1))).astype(float)
    rows, cols = np.arange(32)[:, None], np.arange(16)[None, :]
    expected = np.full((2, 2, 2, windows.shape[0]), np.nan)
    for b, window in enumerate(windows):
        inside = (
            (rows >= borders[b])
            & (rows < 32 - borders[b])
            & (cols >= borders[b])
            & (cols < 16 - borders[b])
        )
        weight = (inside if not pbc else 1.0) * observed
        bands = np.fft.ifft2(x_hat * np.sqrt(window), norm="ortho").real
        for c1, c2 in ((0, 0), (0, 1), (1, 1)):
            if method == "fft":
                power = (x_hat[:, c1] * np.conj(x_hat[:, c2])).real
                expected[:, c1, c2, b] = (window * power).sum(axis=(1, 2)) / window.sum()
            else:
                total = (weight * bands[:, c1] * bands[:, c2]).sum(axis=(1, 2))
                expected[:, c1, c2, b] = 32 * 16 / weight.sum() * total / window.sum()
    _assert_close(found["PS"].real, expected)


@pytest.mark.parametrize(
    ("method", "pbc", "masked"),
    [
        ("fft", True, False),
        ("pbc_mask", False, False),
        ("nan_mask", True, True),
        ("pbc_nan_mask", False, True),
    ],
)
def test_an_image_and_its_transpose_have_the_same_spectrum(
    method: str, pbc: bool, masked: bool
) -> None:
    """A 32 x 64 image and its transpose, 64 x 32: the same spectrum to rounding, for the four
    estimators, since the frequency of a mode, the border and the masks do not tell the axes
    apart."""
    field = _field((2, 32, 64), seed=4906)
    data = _masked(field) if masked else field
    first = spec.spec_spectra_frequency_2d(data, pbc)
    second = spec.spec_spectra_frequency_2d(np.swapaxes(data, -2, -1), pbc)
    assert first["method"] == second["method"] == method
    _assert_close(second["PS"].real, first["PS"].real)


def test_the_pairs_and_the_pixels_observed_in_every_map() -> None:
    """``cross_matrix`` selects the pairs, the others NaN; and with one map missing one more pixel
    than the others, ``nan_mask`` averages over the pixels valid in every map, each map filled
    with the mean of its own valid pixels."""
    field = _field((2, 3, 32, 16), seed=4908)
    data = _masked(field)
    data[1, 2, 25, 8] = np.nan
    cross = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1]], dtype=bool)
    found = spec.spec_spectra_frequency_2d(data, True, cross_matrix=cross)
    assert found["method"] == "nan_mask"
    windows = _windows((32, 16), 2)
    missing = np.isnan(data)
    observed = ~missing.any(axis=(0, 1))
    assert int(observed.sum()) == 32 * 16 - 14
    filled = np.array(data)
    for b, c in np.ndindex(2, 3):
        filled[b, c][missing[b, c]] = data[b, c][~missing[b, c]].mean()
    x_hat = np.fft.fft2(filled, norm="ortho")
    expected = np.full((2, 3, 3, windows.shape[0]), np.nan)
    for b, window in enumerate(windows):
        bands = np.fft.ifft2(x_hat * np.sqrt(window), norm="ortho").real
        for c1, c2 in zip(*np.nonzero(cross), strict=True):
            product = (bands[:, c1] * bands[:, c2])[:, observed]
            expected[:, c1, c2, b] = 32 * 16 * product.mean(axis=1) / window.sum()
    _assert_close(found["PS"].real, expected)


def test_nan_mask_without_missing_pixels_is_fft() -> None:
    """Without a missing pixel ``nan_mask`` sums the band maps over every pixel: Parseval."""
    field = _field((2, 32, 48), seed=4907)
    periodic = spec.spec_spectra_frequency_2d(field, True)["PS"].real
    forced = spec.spec_spectra_frequency_2d(field, True, method="nan_mask")["PS"].real
    _assert_close(forced, periodic)


# ---------------------------------------------------------------------- errors


@pytest.mark.parametrize(
    ("call", "message"),
    [
        pytest.param(
            lambda: spec.spec_spectrum_bins_frequency_2d((32, 32), J=3, Jmin=2),
            "J_min",
            id="Jmin-too-large",
        ),
        pytest.param(
            lambda: spec.spec_spectrum_bins_frequency_2d((32, 32), n_bins=0),
            "positive",
            id="no-bin",
        ),
        pytest.param(lambda: spec.spec_mode_frequencies_2d((32,)), "not 2D", id="shape"),
        pytest.param(
            lambda: spec.spec_spectra_frequency_2d(
                np.where(np.eye(16) > 0, np.nan, 1.0), True, method="fft"
            ),
            "missing pixels",
            id="nan-with-fft",
        ),
        pytest.param(
            lambda: spec.spec_spectra_frequency_2d(np.full((2, 16, 16), np.nan), True),
            "no pixel is valid in every batch element and channel",
            id="no-observed-pixel",
        ),
        pytest.param(
            # The borders are those of M-PS-2D: 8 x 8, J = 2, 30 bins, bin 24 (P4-06).
            lambda: spec.spec_spectra_frequency_2d(np.ones((8, 8)), False, J=2, n_bins=30),
            "bin 24: its border of 4 pixels covers the whole image",
            id="border-covers-the-image",
        ),
        pytest.param(
            lambda: spec.spec_spectra_frequency_2d(
                np.where(np.arange(16)[:, None] > 0, np.nan, np.ones((16, 16))), False
            ),
            "no observed pixel lies inside its border",
            id="null-bin-of-pbc-nan-mask",
        ),
    ],
)
def test_errors(call: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()
