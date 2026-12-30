"""The oracle of the frequency cut, the start and the filtered variable of the 2D syntheses
(``docs/maths.md`` §5.3, §5.2 and §5.10: M-SYN-NYQ, M-SYN-INIT, M-SYN-PRECOND).

ESTEL defines them, so no fixture of STL holds them. Each function is checked on what is known apart
from it: the cut on exact fractions; the index on bins, or scales, that follow a law exactly; the
amplitude on a grid of four modes; the gains of the scales on cosines, through the convolutions and
downsamplings of the oracle of S2; the variance of the start on a noise of the same power in every
mode, and over draws.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel._spec import cartesian
from estel._spec import synthesis as spec

Array = NDArray[Any]
RTOL = 1e-12
"""Float64 rounding of sums over at most 9604 modes, with a margin."""


def _frequencies(shape: tuple[int, int]) -> Array:
    """The frequency of each mode, in cycles per pixel, from NumPy's own."""
    out: Array = np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :])
    return out


def _kept(shape: tuple[int, int]) -> NDArray[np.bool_]:
    """The modes with (k₁/N₁)² + (k₂/N₂)² ≤ 1/4, in exact fractions, mode by mode."""
    kept = np.zeros(shape, dtype=bool)
    for i, j in np.ndindex(shape):
        k1 = i if 2 * i < shape[0] else i - shape[0]
        k2 = j if 2 * j < shape[1] else j - shape[1]
        kept[i, j] = Fraction(k1, shape[0]) ** 2 + Fraction(k2, shape[1]) ** 2 <= Fraction(1, 4)
    return kept


def _unit_noise(shape: tuple[int, ...], seed: int = 0) -> Array:
    """Real fields with |ŵ|² = N₁N₂ at every mode, the power expected of a white noise of unit
    variance: the variance of what is made of them is the expected one, with no error of a draw."""
    white = np.fft.fft2(np.random.default_rng(seed).standard_normal(shape))
    out: Array = np.fft.ifft2(white / np.abs(white) * math.sqrt(shape[-2] * shape[-1])).real
    return out


@pytest.mark.maths("M-SYN-NYQ")
@pytest.mark.parametrize(
    "shape",
    [(1, 6), (15, 20), (16, 16), (20, 20), (30, 50), (59, 120), (98, 98)],
    ids=lambda shape: f"{shape[0]}x{shape[1]}",
)
def test_the_cut_keeps_the_modes_of_the_exact_fractions(shape: tuple[int, int]) -> None:
    """The modes kept are unchanged, the others null. Modes lie on the circle off the axes at
    20 x 20 and 30 x 50, and float frequencies lose some of the circle at 98 x 98."""
    field = np.random.default_rng(1).standard_normal((2, *shape))
    modes = np.fft.fft2(field)
    actual = np.fft.fft2(spec.spec_prefilter_2d(field))
    expected = np.where(_kept(shape), modes, 0.0)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=RTOL * np.abs(modes).max())


@pytest.mark.maths("M-SYN-INIT")
class TestIndex:
    """β, from the spectrum and from S2."""

    def test_spectrum(self) -> None:
        """Exact power laws give their index, and a steeper one than 4 gives 4."""
        centers = np.geomspace(0.05, 0.35, 6)
        laws = np.array([-5.0, 0.0, 2.5, 4.0, 7.0])
        spectra = 3.0 * centers ** -laws[:, None]
        actual = spec.spec_index_spectrum_2d(spectra, centers)
        np.testing.assert_allclose(actual, [-5.0, 0.0, 2.5, 4.0, 4.0], rtol=0, atol=RTOL)

    @pytest.mark.parametrize(
        ("slopes", "expected"),
        [
            pytest.param([0.0, 3.0, 3.0], 2.1, id="least-squares-below-median-3"),
            pytest.param([9.0, 1.0, 1.0], 1.0, id="median-below-least-squares-3.4"),
            pytest.param([5.0, 6.0, 7.0], 4.0, id="bound-below-both-6"),
            pytest.param([9.0, 1.0, 2.0, 1.0], 1.5, id="even-number-below-least-squares-2.9"),
            pytest.param([2.5], 2.5, id="two-bins"),
            pytest.param([], 0.0, id="one-bin"),
        ],
    )
    def test_spectrum_made_by_hand(self, slopes: list[float], expected: float) -> None:
        """The smallest of the two slopes and of the bound, on n bins evenly spaced in ln f, with
        the index ``slopes[i]`` from each bin to the next. The least-squares slope is then their
        mean with the weights i (n - i), i = 1 … n - 1: 3, 4, 3 for four bins, 4, 6, 6, 4 for
        five."""
        step = 0.4
        log_f = np.log(0.05) + step * np.arange(len(slopes) + 1)
        log_ps = 1.0 - step * np.cumsum([0.0, *slopes])
        actual = spec.spec_index_spectrum_2d(np.exp(log_ps), np.exp(log_f))
        assert actual == pytest.approx(expected, abs=RTOL)

    def test_gains_are_the_s2_of_cosines(self) -> None:
        """The S2 of cos(2π **k**·n/N + φ), convolved and downsampled in pixel space and averaged
        over φ = 0 and π/2, is (G_j(**k**) + G_j(-**k**)) / 4."""
        shape, J, L = (12, 16), 2, 3  # noqa: N806
        gains = spec.spec_scale_gains_2d(shape, J, L)
        n1, n2 = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
        modes = [(1, 0), (0, 3), (2, -5), (-4, 7), (5, 1)]
        phases = [0.0, np.pi / 2]
        x = np.array(
            [
                [np.cos(2 * np.pi * (k1 * n1 / shape[0] + k2 * n2 / shape[1]) + p) for p in phases]
                for k1, k2 in modes
            ]
        )
        maps = [x, cartesian.spec_downsample_cartesian(x, 2, True)]
        s2 = [
            np.mean(
                [
                    np.abs(cartesian.spec_correlate_cartesian(y, w, True)) ** 2
                    for w in cartesian.spec_wavelets_2d(L)
                ],
                axis=(0, 2, 3, 4),
            )
            for y in maps
        ]
        expected = [[(g[k1, k2] + g[-k1, -k2]) / 4 for k1, k2 in modes] for g in gains]
        np.testing.assert_allclose(s2, expected, rtol=0, atol=RTOL * np.max(expected))

    def test_scales(self) -> None:
        """The S2 expected of a law gives its index back; outside [-4, 4], the nearer bound; a
        single scale, 0. The orientations are averaged."""
        shape, laws = (16, 24), [-6.0, -3.0, 0.0, 2.5, 6.0]
        frequency = _frequencies(shape)
        used = _kept(shape) & (frequency > 0)
        gains = spec.spec_scale_gains_2d(shape, 3, 4)
        s2 = np.array([[(g[used] * frequency[used] ** -b).sum() for g in gains] for b in laws])
        s2 = s2[..., None] * np.array([0.4, 1.6, 0.7, 1.3])
        actual = spec.spec_index_scales_2d(s2, shape)
        np.testing.assert_allclose(actual, [-4.0, -3.0, 0.0, 2.5, 4.0], rtol=0, atol=1e-10)
        assert spec.spec_index_scales_2d(s2[:, :1], shape).tolist() == [0.0] * 5

    def test_a_value_that_is_not_positive_has_no_law(self) -> None:
        with pytest.raises(ValueError, match="spec_start_white"):
            spec.spec_index_spectrum_2d(np.array([1.0, 0.0]), np.array([0.1, 0.2]))
        with pytest.raises(ValueError, match="spec_start_white"):
            spec.spec_index_scales_2d(np.array([[1.0], [0.0]]), (8, 8))


@pytest.mark.maths("M-SYN-INIT")
def test_amplitude_on_four_modes() -> None:
    """At 2 x 2 the modes but the zero one have the frequencies 1/2, 1/2 and 1/√2, so
    v = A (2 · 2^β + 2^(β/2)) / 4: the corner, beyond the cut, counts."""
    beta, variance = np.array([[0.0, 3.0]]), np.array([[1.0, 5.0]])
    expected = 4.0 * variance / (2.0 * 2.0**beta + 2.0 ** (beta / 2.0))
    actual = spec.spec_amplitude_2d(beta, variance, (2, 2))
    np.testing.assert_allclose(actual, expected, rtol=RTOL)


@pytest.mark.maths("M-SYN-INIT")
class TestStart:
    """The field of the start."""

    shape = (12, 16)

    def test_expected_variance_and_spectrum(self) -> None:
        """On noises of the power expected of a white one in every mode, two fields of two channels
        with a law each: the power of each mode is that of the law inside the disc and 0 beyond,
        the zero mode that of the noise, and what the cut removes brings the variance to the
        target's."""
        n_pix = math.prod(self.shape)
        beta = np.array([[0.0, 1.5], [3.0, 4.0]])
        variance = np.array([[1.0, 2.0], [0.5, 1.0]])
        noise = _unit_noise((2, 2, *self.shape))
        amplitude = spec.spec_amplitude_2d(beta, variance, self.shape)
        start = spec.spec_start_2d(noise, beta, amplitude)
        frequency = _frequencies(self.shape)
        law = amplitude[..., None, None] * np.where(frequency > 0, frequency, 1.0) ** (
            -beta[..., None, None]
        )
        law[..., 0, 0] = 1.0
        power = np.abs(np.fft.fft2(start)) ** 2 / n_pix
        np.testing.assert_allclose(power, np.where(_kept(self.shape), law, 0.0), atol=1e-11)
        np.testing.assert_allclose(start.mean((-2, -1)), noise.mean((-2, -1)), atol=RTOL)
        removed = np.where(_kept(self.shape), 0.0, law).sum((-2, -1)) / n_pix
        np.testing.assert_allclose(start.var((-2, -1)) + removed, variance, rtol=RTOL)

    def test_variance_over_draws(self) -> None:
        """The mean variance of 1000 starts of index 2, with one law for all, is that of the target
        less the share beyond the disc, within 4 standard errors."""
        beta, variance = np.array([[2.0]]), np.array([[3.0]])
        amplitude = spec.spec_amplitude_2d(beta, variance, (8, 8))
        noise = np.random.default_rng(3).standard_normal((1000, 1, 8, 8))
        draws = spec.spec_start_2d(noise, beta, amplitude).var(axis=(-2, -1))
        beyond = (amplitude[0, 0] * _frequencies((8, 8))[~_kept((8, 8))] ** -2.0).sum() / 64
        error = draws.std() / math.sqrt(draws.size)
        assert abs(draws.mean() - (3.0 - beyond)) < 4 * error
        assert error < 0.02 * 3.0

    def test_white(self) -> None:
        """Without a law, the batch of each channel, taken together, has the variance of the target,
        averaged over the rows of its reference, and stays proportional to the noise."""
        noise = np.random.default_rng(4).standard_normal((3, 2, 5)) + np.arange(3)[:, None, None]
        start = spec.spec_start_white(noise, np.array([[1.0, 0.2], [2.0, 0.4]]))
        np.testing.assert_allclose(start.var(axis=(0, 2)), [1.5, 0.3], rtol=RTOL)
        ratio = start / noise
        np.testing.assert_allclose(ratio, ratio[:1, :, :1] * np.ones((3, 1, 5)), rtol=RTOL)


@pytest.mark.maths("M-SYN-PRECOND")
def test_variable_of_the_start_and_back() -> None:
    """The variable of the start of a noise of equal power in every mode has the spectrum
    |**f**|^(-2) / s² inside the disc, whatever the law, hence the variance 1, and its zero mode is
    that of the noise; the field it gives back is the start, which determines the filter. From any
    v, u and back is the identity on the modes kept, and 0 on the others."""
    shape = (12, 16)
    beta = np.array([[0.0, 1.5], [3.0, 4.0]])
    amplitude = spec.spec_amplitude_2d(beta, np.array([[1.0, 2.0], [0.5, 1.0]]), shape)
    noise = _unit_noise((2, 2, *shape))
    start = spec.spec_start_2d(noise, beta, amplitude)
    variable_filter = spec.spec_variable_filter_2d(beta, amplitude, shape)
    variable = spec.spec_variable_from_field_2d(start, variable_filter)
    back = spec.spec_field_from_variable_2d(variable, variable_filter)
    np.testing.assert_allclose(back, start, rtol=0, atol=RTOL * np.abs(start).max())

    np.testing.assert_allclose(variable.var((-2, -1)), 1.0, rtol=RTOL)
    np.testing.assert_allclose(variable.mean((-2, -1)), noise.mean((-2, -1)), atol=RTOL)
    frequency, kept = _frequencies(shape), _kept(shape)
    used = kept & (frequency > 0)
    scaled = np.abs(np.fft.fft2(variable))[..., used] * frequency[used]
    np.testing.assert_allclose(scaled, scaled[0, 0, 0], rtol=1e-11)

    v = np.random.default_rng(5).standard_normal((2, 2, *shape))
    u = spec.spec_field_from_variable_2d(v, variable_filter)
    actual = np.fft.fft2(spec.spec_variable_from_field_2d(u, variable_filter))
    expected = np.where(kept, np.fft.fft2(v), 0.0)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11 * np.abs(expected).max())
