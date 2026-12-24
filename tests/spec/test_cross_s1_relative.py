"""The oracle of the cross S1 with an ε relative to each map, M-S1-EPS (``docs/maths.md``
§1.16; register card LF28), written ahead of its engine (``docs/agents/value_changes.md``), with
its independent check.

The function tested is ``common.spec_cross_s1_summand``, the summand ``r_1 conj(r_2)`` of the
cross S1; the cross S1 is its mean over the window of the S1 of its scale
(``common.spec_first_moment_window``). Since LF28's engine, every statistics function of the
oracle calls it. The independent check:

- **a sum written pixel by pixel** (``TestPixelByPixel``), with the scalars of the standard
  library: ε_c from the sum of the moduli over the window, the division with its branch, the mean;
- **closed forms** (``TestClosedForms``): two plane waves of constant modulus, whose cross S1 is
  ``√(A B) e^{-iφ} / (1 + η)``, with η = 10⁻⁸ written here, or 0 for two different frequencies;
  one map taken twice, which gives the auto S1 up to a factor between 1 - η and 1; and the first
  order in η of the cross S1, ``-(η/2) ⟨r_1 conj(r_2) (⟨|z_1|⟩/|z_1| + ⟨|z_2|⟩/|z_2|)⟩`` at
  η = 0;
- **the covariance of the card's goal** (``TestCovariance``), on the maps and the windows that
  the oracle of each geometry builds (2D, 1D, a tensor product, HEALPix; borders, masks, mixed
  scales and the low-pass scale): x_c → a x_c multiplies the cross S1 by √a for one channel and
  by a for both, to rounding, for a = 10⁻⁶ and 10⁶, where the formula of 1.0.0 with ε = 10⁻⁸ is
  off by more than 10⁻³ at a = 10⁻⁶; and a < 0;
- **the values that the study of 23 December 2026 measured** with a prototype in the library
  (``TestMeasuredValues``): on fields of unit scale the study found the cross S1 to move by
  2·10⁻⁸ to 2·10⁻⁷ of its largest coefficient against 1.0.0, with a bias against η → 0 of 0.9 to
  1.0 η; the oracle has 1.9·10⁻⁸ to 7.1·10⁻⁸ and 0.80 to 1.15 η on the cases here, and the tests
  bound them by 10⁻⁸ to 3·10⁻⁷ and by η/2 to 2 η.

Then the parts of the entry that have no formula to compare with: the safe division (a null map,
a pixel where z = 0, NaN), the windows (NaN outside, an empty window, one pixel), ε_c taken for
each map of the batch. Comparisons of two float64 computations use ``[rounding.float64]`` of
``tests/tolerances.toml``, atol relative to the largest expected value.

A disagreement is a finding about the entry or the oracle: do not change the oracle or a test to
make them agree; report the case to a maintainer (the card has no issue yet).
"""

from __future__ import annotations

import cmath
import functools
import math
import warnings
from typing import Any

import numpy as np
import pytest

from estel._spec import cartesian, common, healpix, tensor_prod
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-S1-EPS")
ETA = common.S1_ETA
EPSILON_1_0_0 = 1e-8
"""The constant ε of the cross S1 of 1.0.0, STL's, which M-S1-EPS replaced (OP-16)."""


def _close(actual: Any, expected: Any) -> None:
    """Equal to float64 rounding, ``[rounding.float64]`` of ``tests/tolerances.toml``, atol
    relative to the largest expected value; NaN at the same positions."""
    rtol, atol = ROUNDING["float64"]
    expected = np.asarray(expected)
    finite = np.abs(expected[~np.isnan(expected)])
    scale = float(finite.max()) if finite.size else 1.0
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * scale, equal_nan=True)


def _cross_s1(z1: Any, z2: Any, window: Any, eta: float = ETA) -> Any:
    """The cross S1 of M-S1-EPS of two maps: the mean of the summand over the window of S1."""
    summand = common.spec_cross_s1_summand(z1, z2, window, eta)
    return common.spec_first_moment_window(summand, window)


def _cross_s1_absolute(z1: Any, z2: Any, window: Any) -> Any:
    """The cross S1 of 1.0.0, with the constant ε = 10⁻⁸ of STL, as its oracle wrote it."""
    with np.errstate(invalid="ignore"):  # NaN at the invalid pixels
        r1 = z1 / np.sqrt(np.abs(z1) + EPSILON_1_0_0)
        r2 = z2 / np.sqrt(np.abs(z2) + EPSILON_1_0_0)
        summand = r1 * np.conj(r2)
    return common.spec_first_moment_window(summand, window)


def _complex_maps(seed: int, *shape: int) -> Any:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


# ---------------------------------------------------------------------- the pixel-by-pixel sum


def _pixel_by_pixel(z1: Any, z2: Any, window: Any, eta: float) -> complex:
    """The cross S1 of two maps of one batch element, with Python scalars: no array operation."""
    pixels = [index for index in np.ndindex(*window.shape) if window[index]]
    ratios = []
    for z in (z1, z2):
        epsilon = eta * math.fsum(abs(complex(z[n])) for n in pixels) / len(pixels)
        ratio = {}
        for n in pixels:
            value = complex(z[n])
            total = abs(value) + epsilon
            ratio[n] = value / math.sqrt(total) if total > 0 else 0j
        ratios.append(ratio)
    total_sum = sum(ratios[0][n] * ratios[1][n].conjugate() for n in pixels)
    return total_sum / len(pixels)


class TestPixelByPixel:
    @pytest.mark.parametrize("eta", [ETA, 1e-2])
    def test_equals_a_sum_written_pixel_by_pixel(self, eta: float) -> None:
        """Two maps of shape (2, 3, 6, 5), a batch and three orientations, over a window with a
        border and two holes, with NaN at the pixels outside it and a pixel where z = 0."""
        z1, z2 = _complex_maps(1, 2, 3, 6, 5), 0.3 * _complex_maps(2, 2, 3, 6, 5)
        window = np.zeros((6, 5), dtype=bool)
        window[1:5, 1:4] = True
        window[2, 2] = window[4, 1] = False
        z1[..., ~window] = np.nan
        z2[..., ~window] = np.nan
        z1[0, 1, 3, 3] = 0.0
        actual = _cross_s1(z1, z2, window, eta)
        expected = np.array(
            [
                [_pixel_by_pixel(z1[b, ell], z2[b, ell], window, eta) for ell in range(3)]
                for b in range(2)
            ]
        )
        assert actual.shape == (2, 3)
        _close(actual, expected)


# ---------------------------------------------------------------------- closed forms


class TestClosedForms:
    @pytest.mark.parametrize("eta", [None, 0.25])
    def test_two_plane_waves_of_constant_modulus(self, eta: float | None) -> None:
        """z_1 = A e^{ikn} and z_2 = B e^{i(kn + φ)} over a whole period: ε_c = η |z_c|, so
        r_c = z_c / √(|z_c| (1 + η)) and the cross S1 is √(A B) e^{-iφ} / (1 + η). Without
        ``eta`` the function takes its default, and the expected value the η = 10⁻⁸ of the
        decision of 24 November 2026, written here: 10⁻⁷ would be 9·10⁻⁸ away, beyond rounding."""
        n = np.arange(32)
        amplitude1, amplitude2, phase = 3.0, 0.02, 0.7
        z1 = amplitude1 * np.exp(2j * np.pi * 3 * n / 32)
        z2 = amplitude2 * np.exp(1j * (2 * np.pi * 3 * n / 32 + phase))
        window = np.ones(32, dtype=bool)
        if eta is None:
            summand = common.spec_cross_s1_summand(z1, z2, window)
            actual = common.spec_first_moment_window(summand, window)
            eta = 1e-8
        else:
            actual = _cross_s1(z1, z2, window, eta)
        expected = math.sqrt(amplitude1 * amplitude2) * cmath.exp(-1j * phase) / (1 + eta)
        _close(actual, expected)

    def test_two_plane_waves_of_different_frequencies(self) -> None:
        """The summand is then a plane wave of constant modulus √(A B) / (1 + η), of mean 0."""
        n = np.arange(32)
        z1 = 3.0 * np.exp(2j * np.pi * 3 * n / 32)
        z2 = 0.02 * np.exp(2j * np.pi * 5 * n / 32)
        window = np.ones(32, dtype=bool)
        rtol, _ = ROUNDING["float64"]
        assert abs(_cross_s1(z1, z2, window)) <= rtol * math.sqrt(3.0 * 0.02)

    def test_one_map_twice_is_the_auto_s1_up_to_eta(self) -> None:
        """For z_1 = z_2 the summand is |z|² / (|z| + ε) = |z| - ε |z| / (|z| + ε), between
        |z| - ε and |z|: the cross formula gives the auto S1 times a factor in [1 - η, 1]."""
        eta = 1e-3
        z = _complex_maps(4, 2, 8, 8)
        window = np.ones((8, 8), dtype=bool)
        window[0] = False
        auto = common.spec_first_moment_window(np.abs(z), window)
        cross = _cross_s1(z, z, window, eta)
        rtol, _ = ROUNDING["float64"]
        assert np.all(np.abs(cross.imag) <= rtol * auto)
        assert np.all(cross.real < auto)
        assert np.all(cross.real >= (1 - eta) * auto)

    def test_first_order_in_eta(self) -> None:
        """r_c = z_c |z_c|^(-1/2) (1 - ε_c / (2 |z_c|)) to first order in ε_c, so that
        S(η) - S(0) = -(η/2) ⟨r_1 conj(r_2) (⟨|z_1|⟩/|z_1| + ⟨|z_2|⟩/|z_2|)⟩, with r at η = 0.
        Compared at η = 10⁻⁸, where the second order is 10⁻⁸ of the first, to 10⁻⁶ of the first
        order: the difference of two values of order 1 is known to 10⁻¹⁶ / 10⁻⁸."""
        z1, z2 = _complex_maps(5, 2, 12, 12), _complex_maps(6, 2, 12, 12)
        window = np.ones((12, 12), dtype=bool)
        window[:, :2] = False
        modulus1, modulus2 = np.abs(z1), np.abs(z2)
        mean1 = common.spec_window_mean(modulus1, window)[:, None, None]
        mean2 = common.spec_window_mean(modulus2, window)[:, None, None]
        limit = (z1 / np.sqrt(modulus1)) * np.conj(z2 / np.sqrt(modulus2))
        first_order = -(ETA / 2) * common.spec_window_mean(
            limit * (mean1 / modulus1 + mean2 / modulus2), window
        )
        actual = _cross_s1(z1, z2, window, ETA) - _cross_s1(z1, z2, window, 0.0)
        atol = 1e-6 * np.abs(first_order).max()
        np.testing.assert_allclose(actual, first_order, rtol=0, atol=atol)


# ---------------------------------------------------------------------- the covariance
#
# The maps of the first layer and the windows of S1 that the oracle of each geometry builds, on
# small fields of two correlated channels with a non-zero mean; each case is the list of its
# scales, (label, W_j x of shape (Nb, Nc, …, *spatial), window). The field is centred first, not
# standardised (M-COV), so that a scaling of a channel reaches its maps.


def _field(seed: int, *shape: int) -> Any:
    x = np.random.default_rng(seed).standard_normal(shape) + 0.5
    x[:, 1] = 0.6 * x[:, 0] + 0.8 * x[:, 1]
    return x


def _scaled(x: Any, factors: tuple[float, float]) -> Any:
    out = np.array(x)
    for channel, factor in enumerate(factors):
        out[:, channel] = factor * out[:, channel]
    return out


def _centre(z: Any, window: Any) -> Any:
    """A map centred over its window, as M-COV centres a map whose last filter is a low-pass
    filter."""
    mean = common.spec_window_mean(z, window)
    return z - mean.reshape(*mean.shape, *(1,) * window.ndim)


def _cartesian(ndim: int, shape: tuple[int, ...], J: int, L: int, pbc: bool, invalid: Any) -> Any:  # noqa: N803
    def scales(factors: tuple[float, float]) -> list[tuple[str, Any, Any]]:
        x = _scaled(_field(28, 2, 2, *shape), factors)
        field, _ = common.spec_centre_data(x, ndim, invalid, False)
        maps = cartesian.spec_maps_linear_cartesian(field, ndim, J, L, pbc, invalid)
        windows = cartesian.spec_windows_centred_cartesian(shape, J, L, pbc, maps)
        out = [(f"j={j}", maps["first"][j], windows["S1"][j]) for j in range(J)]
        lowpass = cartesian.spec_maps_lowpass_linear_cartesian(field, ndim, J, L, pbc, invalid)
        windows = cartesian.spec_windows_lowpass_cartesian(shape, J, L, pbc, lowpass)
        low = lowpass["X"] if windows["proved"] else _centre(lowpass["X"], windows["S1"])
        return [*out, ("low-pass", low, windows["S1"])]

    return scales


PRODUCT = ((2, 1), (1, 1), (4, 2), (False, True))
"""The blocks, J, L and the periodicity of the tensor product."""


def _tensor_prod(factors: tuple[float, float]) -> list[tuple[str, Any, Any]]:
    blocks, J, L, pbc = PRODUCT  # noqa: N806
    x = _scaled(_field(29, 1, 2, 8, 8, 8), factors)
    field, _ = common.spec_centre_data(x, 3, None, False)
    out = []
    for j in np.ndindex(*(n + 1 for n in J)):  # J_a, the low-pass scale of block a (M-LOWPASS)
        z, invalid = tensor_prod.spec_first_layer_lowpass_tensor_prod(
            field, None, blocks, j, J, L, pbc
        )
        window = tensor_prod.spec_map_window_lowpass_tensor_prod(
            x.shape[2:], blocks, J, L, pbc, None, j, invalid
        )
        # The map with the low-pass filter in every block is centred over its window, one block
        # being open.
        out.append((f"j={j}", _centre(z, window) if j == J else z, window))
    return out


def _mask_healpix() -> Any:
    invalid = np.zeros(12 * 16, dtype=bool)
    invalid[[5, 6, 100]] = True
    return invalid


def _healpix(factors: tuple[float, float]) -> list[tuple[str, Any, Any]]:
    invalid = _mask_healpix()
    x = _scaled(_field(30, 1, 2, 12 * 16), factors)
    field, _ = common.spec_centre_data(x, 1, invalid, False)
    maps = healpix.spec_maps_linear_healpix(field, 4, None, 2, 2, invalid)
    windows = healpix.spec_windows_centred_healpix(2, maps)
    out = [(f"j={j}", maps["first"][j], windows["S1"][j]) for j in range(2)]
    lowpass = healpix.spec_maps_lowpass_linear_healpix(field, 4, None, 2, 2, invalid)
    window = healpix.spec_windows_lowpass_healpix(2, lowpass)["S1"]
    # On HEALPix data the plan proves no mean zero: X is always centred (M-COV).
    return [*out, ("low-pass", _centre(lowpass["X"], window), window)]


def _mask_2d() -> Any:
    invalid = np.zeros((32, 32), dtype=bool)
    invalid[5:7, 6] = True
    invalid[21, 12] = True
    return invalid


GEOMETRIES = {
    "2d-open-mask": _cartesian(2, (32, 32), 2, 4, False, _mask_2d()),
    "1d-periodic": _cartesian(1, (64,), 3, 2, True, None),
    "tensor-prod-2d-open-1d-periodic": _tensor_prod,
    "healpix-mask": _healpix,
}


def _statistics_of(geometry: str) -> Any:
    """S1 of the oracle's statistics of the field of ``geometry``, raw and not standardised."""
    raw: dict[str, Any] = {"norm": "none", "standardize": False}
    if geometry == "2d-open-mask":
        x = _field(28, 2, 2, 32, 32)
        return cartesian.spec_apply(x, 2, False, _mask_2d(), 2, 4, **raw)["S1"]
    if geometry == "1d-periodic":
        return cartesian.spec_apply(_field(28, 2, 2, 64), 1, True, None, 3, 2, **raw)["S1"]
    if geometry == "healpix-mask":
        x = _field(30, 1, 2, 12 * 16)
        return healpix.spec_apply_healpix(x, mask=_mask_healpix(), J=2, L=2, **raw)["S1"]
    blocks, J, L, pbc = PRODUCT  # noqa: N806
    x = _field(29, 1, 2, 8, 8, 8)
    return tensor_prod.spec_apply_tensor_prod(x, blocks, pbc, J, L, **raw)["S1"]


@pytest.mark.parametrize("geometry", list(GEOMETRIES))
def test_the_mean_modulus_is_the_auto_s1_of_the_statistics(geometry: str) -> None:
    """The maps and the windows of these cases are those of the statistics, at every scale: ε_c is
    η times the auto S1 of channel c before any normalisation (M-S1-EPS, "The map and its
    mean")."""
    s1 = np.asarray(_statistics_of(geometry))  # (Nb, Nc, Nc, *scales, *orientations)
    n_blocks = (s1.ndim - 3) // 2
    scales = np.ndindex(*s1.shape[3 : 3 + n_blocks])
    for scale, (_, z, window) in zip(scales, GEOMETRIES[geometry]((1.0, 1.0)), strict=True):
        mean = common.spec_window_mean(np.abs(z), window)
        for c in (0, 1):
            auto = s1[(slice(None), c, c, *scale)]  # NaN at the orientations Φ has not
            _close(mean[:, c].reshape(-1), auto[~np.isnan(auto)].real)


@functools.cache
def _cross_s1_of(
    geometry: str, factors: tuple[float, float], absolute: bool = False
) -> dict[str, Any]:
    """The cross S1 of channels 0 and 1 at every scale of a geometry, the channels of the field
    multiplied by ``factors``: M-S1-EPS, or 1.0.0 with ε = 10⁻⁸ (``absolute``)."""
    rule = _cross_s1_absolute if absolute else _cross_s1
    return {
        label: rule(z[:, 0], z[:, 1], window) for label, z, window in GEOMETRIES[geometry](factors)
    }


def _error(actual: dict[str, Any], expected: dict[str, Any], factor: float) -> float:
    """max |S(a x) - f S(x)| / max |f S(x)| over the scales, the orientations and the batch: the
    error of the study of 23 December 2026."""
    difference = max(float(np.abs(actual[k] - factor * expected[k]).max()) for k in expected)
    return difference / max(float(np.abs(factor * expected[k]).max()) for k in expected)


@pytest.mark.parametrize("geometry", list(GEOMETRIES))
class TestCovariance:
    def test_every_scale_has_a_cross_s1(self, geometry: str) -> None:
        """The cases exercise something: no scale is empty, none is null."""
        for value in _cross_s1_of(geometry, (1.0, 1.0)).values():
            assert np.all(np.isfinite(value))
            assert np.abs(value).max() > 1e-3

    @pytest.mark.parametrize("channel", [0, 1])
    @pytest.mark.parametrize("a", [1e-6, 1e6])
    def test_one_channel_scaled_multiplies_by_its_square_root(
        self, geometry: str, a: float, channel: int
    ) -> None:
        reference = _cross_s1_of(geometry, (1.0, 1.0))
        scaled = _cross_s1_of(geometry, (a, 1.0) if channel == 0 else (1.0, a))
        for label, value in reference.items():
            _close(scaled[label], math.sqrt(a) * value)

    @pytest.mark.parametrize("a", [1e-6, 1e6])
    def test_both_channels_scaled_multiply_by_the_factor(self, geometry: str, a: float) -> None:
        reference = _cross_s1_of(geometry, (1.0, 1.0))
        scaled = _cross_s1_of(geometry, (a, a))
        for label, value in reference.items():
            _close(scaled[label], a * value)

    def test_a_negative_factor(self, geometry: str) -> None:
        """r_c is multiplied by -√|a|: the cross S1 by -√|a| for one channel, by |a| for both."""
        reference = _cross_s1_of(geometry, (1.0, 1.0))
        one, both = _cross_s1_of(geometry, (-3.0, 1.0)), _cross_s1_of(geometry, (-3.0, -3.0))
        for label, value in reference.items():
            _close(one[label], -math.sqrt(3.0) * value)
            _close(both[label], 3.0 * value)

    def test_the_absolute_epsilon_breaks_the_law_at_small_amplitude(self, geometry: str) -> None:
        """With ε = 10⁻⁸ a channel of amplitude 10⁻⁶ has a cross S1 off by more than 10⁻³ (the
        study: 1 to 8 %), where the relative ε is at rounding (``[rounding.float64]``): the
        tests above tell the two apart."""
        a = 1e-6
        absolute = _error(
            _cross_s1_of(geometry, (a, 1.0), True),
            _cross_s1_of(geometry, (1.0, 1.0), True),
            math.sqrt(a),
        )
        relative = _error(
            _cross_s1_of(geometry, (a, 1.0)), _cross_s1_of(geometry, (1.0, 1.0)), math.sqrt(a)
        )
        rtol, _ = ROUNDING["float64"]
        assert absolute > 1e-3
        assert relative < rtol


# ---------------------------------------------------------------------- the measured values


@pytest.mark.parametrize("geometry", list(GEOMETRIES))
class TestMeasuredValues:
    def test_the_change_against_the_absolute_epsilon(self, geometry: str) -> None:
        """On fields of unit scale the cross S1 moves by a few 10⁻⁸ of its largest coefficient
        against 1.0.0 (the study: 2·10⁻⁸ to 2·10⁻⁷; here 1.9·10⁻⁸ to 7.1·10⁻⁸): more than the
        float64 tolerance of the reference values, less than the float32 one."""
        new, old = _cross_s1_of(geometry, (1.0, 1.0)), _cross_s1_of(geometry, (1.0, 1.0), True)
        change = _error(new, old, 1.0)
        assert 1e-8 < change < 3e-7

    @pytest.mark.parametrize("eta", [ETA, 1e-4])
    def test_the_bias_against_eta_zero_is_of_the_order_of_eta(
        self, geometry: str, eta: float
    ) -> None:
        """max |S_η - S_0| / max |S_0| is between η/2 and 2 η (the study: 0.9 to 1.0 η; here
        0.80 to 1.15 η)."""
        scales = GEOMETRIES[geometry]((1.0, 1.0))
        limit = {label: _cross_s1(z[:, 0], z[:, 1], w, 0.0) for label, z, w in scales}
        biased = {label: _cross_s1(z[:, 0], z[:, 1], w, eta) for label, z, w in scales}
        assert eta / 2 < _error(biased, limit, 1.0) < 2 * eta


# ---------------------------------------------------------------------- safe division, windows


class TestSafeDivision:
    def test_a_null_map_gives_zero(self) -> None:
        """A map null over its window has ε_c = 0: r_c = 0 · z_c at every pixel, the summand and
        the cross S1 are exactly 0, with no warning."""
        z1 = _complex_maps(7, 2, 6, 6)
        z2 = np.zeros((2, 6, 6), dtype=complex)
        window = np.ones((6, 6), dtype=bool)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            summand = common.spec_cross_s1_summand(z1, z2, window)
            both = common.spec_cross_s1_summand(z2, z2, window)
        np.testing.assert_array_equal(summand, np.zeros((2, 6, 6)))
        np.testing.assert_array_equal(both, np.zeros((2, 6, 6)))
        np.testing.assert_array_equal(_cross_s1(z1, z2, window), np.zeros(2))

    def test_a_map_null_over_the_window_only(self) -> None:
        """What counts is the window: a map null on it and not outside it is a null map."""
        z1, z2 = _complex_maps(8, 1, 6, 6), _complex_maps(9, 1, 6, 6)
        window = np.zeros((6, 6), dtype=bool)
        window[2:5, 2:5] = True
        z2[..., window] = 0.0
        np.testing.assert_array_equal(_cross_s1(z1, z2, window), [0])

    def test_a_pixel_where_z_vanishes(self) -> None:
        """In a map that is not null, |z| + ε > 0 everywhere: the summand is 0 at a pixel where
        z = 0, and the other pixels do not see it but through ε."""
        z1, z2 = _complex_maps(10, 1, 6, 6), _complex_maps(11, 1, 6, 6)
        window = np.ones((6, 6), dtype=bool)
        z1[0, 2, 3] = 0.0
        summand = common.spec_cross_s1_summand(z1, z2, window)
        assert summand[0, 2, 3] == 0
        assert np.all(np.isfinite(summand))
        assert np.count_nonzero(summand) == 35

    def test_epsilon_is_taken_for_each_map_of_the_batch(self) -> None:
        """The statistics of a map do not depend on the other maps of its batch: a batch with a
        null map and a map 10⁶ times larger gives each map the cross S1 it has alone, to
        rounding (an ε taken over the batch would move the first by about 10⁻³)."""
        z1, z2 = _complex_maps(12, 3, 6, 6), _complex_maps(13, 3, 6, 6)
        z2[1] = 0.0
        z1[2] = 1e6 * z1[2]
        window = np.ones((6, 6), dtype=bool)
        together = _cross_s1(z1, z2, window)
        for b in range(3):
            _close(together[b], _cross_s1(z1[b : b + 1], z2[b : b + 1], window)[0])
        assert together[1] == 0

    def test_real_maps_give_a_real_summand(self) -> None:
        """The map of the low-pass scale, X - ⟨X⟩, is real."""
        rng = np.random.default_rng(14)
        z1, z2 = rng.standard_normal((2, 8)), rng.standard_normal((2, 8))
        summand = common.spec_cross_s1_summand(z1, z2, np.ones(8, dtype=bool))
        assert summand.dtype == np.float64
        total1 = np.abs(z1) + ETA * np.abs(z1).mean(axis=-1, keepdims=True)
        total2 = np.abs(z2) + ETA * np.abs(z2).mean(axis=-1, keepdims=True)
        _close(summand, z1 * z2 / np.sqrt(total1 * total2))

    def test_the_maps_must_have_the_same_shape(self) -> None:
        with pytest.raises(ValueError, match="same shape"):
            common.spec_cross_s1_summand(np.zeros((2, 8)), np.zeros((1, 8)), np.ones(8, dtype=bool))


class TestWindows:
    def test_pixels_outside_the_window_do_not_count(self) -> None:
        """NaN, or any value, outside the window changes neither ε_c nor the cross S1; the
        summand is NaN where a map is."""
        z1, z2 = _complex_maps(15, 2, 6, 6), _complex_maps(16, 2, 6, 6)
        window = np.ones((6, 6), dtype=bool)
        window[0] = window[:, 5] = False
        expected = _cross_s1(z1, z2, window)
        with_nan, with_large = np.array(z1), np.array(z1)
        with_nan[..., ~window] = np.nan
        with_large[..., ~window] = 1e30
        np.testing.assert_array_equal(_cross_s1(with_nan, z2, window), expected)
        np.testing.assert_array_equal(_cross_s1(with_large, z2, window), expected)
        summand = common.spec_cross_s1_summand(with_nan, z2, window)
        np.testing.assert_array_equal(np.isnan(summand), np.broadcast_to(~window, (2, 6, 6)))

    def test_nan_in_the_window_gives_nan_for_that_map_only(self) -> None:
        z1, z2 = _complex_maps(17, 2, 6, 6), _complex_maps(18, 2, 6, 6)
        window = np.ones((6, 6), dtype=bool)
        z1[1, 2, 2] = np.nan
        value = _cross_s1(z1, z2, window)
        assert np.isfinite(value[0])
        assert np.isnan(value[1])

    def test_a_null_map_with_nan_gives_nan(self) -> None:
        """The branch 0 · z_c of the safe division keeps a NaN of z_c."""
        z1 = _complex_maps(19, 1, 4, 4)
        z2 = np.zeros((1, 4, 4), dtype=complex)
        z2[0, 1, 1] = np.nan
        assert np.isnan(_cross_s1(z1, z2, np.ones((4, 4), dtype=bool))[0])

    def test_an_empty_window_and_a_window_of_one_pixel_give_nan(self) -> None:
        """As the auto S1 over the same window (OP-3; M-COV, "The window")."""
        z1, z2 = _complex_maps(20, 2, 4, 4), _complex_maps(21, 2, 4, 4)
        empty = np.zeros((4, 4), dtype=bool)
        one = np.array(empty)
        one[1, 2] = True
        assert np.all(np.isnan(_cross_s1(z1, z2, empty)))
        assert np.all(np.isnan(_cross_s1(z1, z2, one)))
