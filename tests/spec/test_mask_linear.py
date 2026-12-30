"""The oracle of the masks through linear downsamplings, M-DOWN-MASK-LINEAR (``docs/maths.md``
§1.18; register card LF52), on 2D, 1D and HEALPix data, with its independent check; and the masks
of the plan against it. Tensor products are left to the card's task 5.

The functions tested: the chain of a map, ``spec_downsample_linear_cartesian`` and
``spec_downsample_linear_healpix``, with its missing fraction; and the maps the statistics take
under the rule, ``spec_maps_linear_cartesian``, ``spec_maps_lowpass_linear_cartesian`` and their
HEALPix counterparts, which the statistics of the oracle call since LF52's engine. The
independent check:

- **a chain written pixel by pixel** (``TestPixelByPixel``), in 1D and in 2D, periodic and not,
  from the smoothing kernel alone: the padding, the stride, the fraction, the threshold and the
  division, with Python loops; and Φ after the downsamplings;
- **closed forms** (``TestClosedForms``): a constant field stays constant on the valid pixels in
  1D, and becomes c (s^k - f) / (1 - f) in 2D, with s the sum of the 2D kernel (OP-59); one
  missing pixel gives the kernel as its fraction, and the kernel downsampled once more after two
  steps on a periodic axis;
- **what the entry states of 1.0.0** (``TestAgainstOneZero``): the first step is M-DOWN-MASK
  exactly, and the rules differ from the second step on; without a mask every map is that of
  1.0.0, bit for bit;
- **the masks the study of 23 December 2026 measured** (``TestStudyMasks``): under its strips
  at 128², the share of the pixels that the first layer keeps at each scale under each rule.

Then the parts of the entry: τ and its ties, in 1D against integer arithmetic, the fraction that
is not a share and stays in [0, 1] on HEALPix, the invalid pixels that do not count, the maps and
their layer masks built here from the chains, the low-pass filter as one more step, and the
statistics of the oracle against those with the masks of 1.0.0. Comparisons of two float64
computations use ``[rounding.float64]`` of ``tests/tolerances.toml``, atol relative to the
largest expected value.

A disagreement is a finding about the entry or the oracle: do not change the oracle or a test to
make them agree; report the case to a maintainer (the card has no issue yet).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from estel import Data1D, Data2D, _config
from estel._config import FloatDType
from estel._spec import cartesian, common, healpix
from estel.backend import _registry
from estel.data._masks import downsample_step_cartesian
from estel.wavelets._banks_cartesian import smoothing_kernel_cartesian
from estel.wavelets._operator import (
    WaveletPlanCartesian,
    build_wavelet_filters_cartesian,
    build_wavelet_plan_single_domain,
)
from tests._mask_rule import use_the_rule_of_1_0_0
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-DOWN-MASK-LINEAR")
TAU = 0.33
TAU_1D = 0.5 + 1e-9
"""τ of M-DOWN-MASK-LINEAR, on 2D and HEALPix data and on 1D data, with the margin of its ties
there, written here: the tests pin the values of ``common.MASK_THRESHOLD`` and
``MASK_THRESHOLD_1D``."""


def _tau(ndim: int) -> float:
    """τ of Cartesian data of ``ndim`` spatial axes."""
    return TAU if ndim == 2 else TAU_1D


def _close(actual: Any, expected: Any) -> None:
    """Equal to float64 rounding, ``[rounding.float64]`` of ``tests/tolerances.toml``, atol
    relative to the largest expected value; NaN at the same positions."""
    rtol, atol = ROUNDING["float64"]
    expected = np.asarray(expected)
    finite = np.abs(expected[~np.isnan(expected)])
    scale = float(finite.max()) if finite.size else 1.0
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * scale, equal_nan=True)


def _mask(shape: tuple[int, ...], pixels: list[tuple[int, ...]]) -> Any:
    out = np.zeros(shape, dtype=bool)
    for pixel in pixels:
        out[pixel] = True
    return out


def _linear(
    y: Any, invalid: Any, ndim: int, pbc: bool, steps: int, smooth: bool = False
) -> tuple[Any, Any]:
    """``cartesian.spec_downsample_linear_cartesian``, the function tested."""
    return cartesian.spec_downsample_linear_cartesian(y, invalid, ndim, pbc, steps, smooth)


def _linear_healpix(y: Any, matrices: Any, invalid: Any) -> tuple[Any, Any]:
    """``healpix.spec_downsample_linear_healpix``, the function tested."""
    return healpix.spec_downsample_linear_healpix(y, matrices, invalid)


def _masked(y: Any, invalid: Any, ndim: int, pbc: bool) -> tuple[Any, Any]:
    """``cartesian.spec_downsample_masked``, M-DOWN-MASK: one step of 1.0.0."""
    return cartesian.spec_downsample_masked(y, invalid, ndim, pbc)


def _block_2d() -> Any:
    """Scattered missing pixels and a block of 5 by 5, so that a chain of two downsamplings has
    invalid pixels, and valid ones."""
    out = _mask((16, 16), [(2, 3), (2, 4), (3, 3), (9, 12), (10, 12), (15, 0), (6, 6)])
    out[8:13, 2:7] = True
    return out


RNG = np.random.default_rng(52)
Y1D = RNG.standard_normal((2, 32)) + 1.0
Y2D = RNG.standard_normal((2, 16, 16)) + 1.0
MASK1D = _mask((32,), [(3,), (4,), (11,), *((n,) for n in range(18, 25)), (30,)])
MASK2D = _block_2d()


# ---------------------------------------------------------------------- the chain, pixel by pixel


def _index(i: int, n: int, pbc: bool) -> int:
    """The pixel that the padded pixel i - 2 of an axis of n pixels reads: circular, or
    replicate (M-DOWN: 2 pixels before, 3 after)."""
    return (i - 2) % n if pbc else min(max(i - 2, 0), n - 1)


def _step(x: Any, kernel: Any, pbc: bool, stride: int) -> Any:
    """One step of M-DOWN (``stride`` 2) or Φ (``stride`` 1) of a 1D or 2D array, with Python
    loops over the pixels and the taps."""
    out = np.zeros(tuple(n // stride for n in x.shape))
    for n in np.ndindex(*out.shape):
        total = 0.0
        for m in np.ndindex(*kernel.shape):
            source = tuple(_index(stride * n[a] + m[a], x.shape[a], pbc) for a in range(x.ndim))
            total += kernel[m] * x[source]
        out[n] = total
    return out


def _chain(y: Any, invalid: Any, pbc: bool, steps: int, smooth: bool) -> tuple[Any, Any]:
    """M-DOWN-MASK-LINEAR of one real map, as the entry writes it: f = D^steps(m), the numerator
    D^steps((1 - m) y), Φ on both if ``smooth``, invalid where f > τ, the ratio elsewhere."""
    kernel = (
        cartesian.spec_smoothing_kernel_2d()
        if y.ndim == 2
        else cartesian.spec_smoothing_kernel_1d()
    )
    fraction = invalid.astype(float)
    numerator = np.where(invalid, 0.0, y)
    for _ in range(steps):
        fraction, numerator = _step(fraction, kernel, pbc, 2), _step(numerator, kernel, pbc, 2)
    if smooth:
        fraction, numerator = _step(fraction, kernel, pbc, 1), _step(numerator, kernel, pbc, 1)
    invalid_out = fraction > _tau(fraction.ndim)
    value = np.zeros(fraction.shape)
    for n in np.ndindex(*fraction.shape):
        if not invalid_out[n]:
            value[n] = numerator[n] / (1.0 - fraction[n])
    return value, invalid_out


CHAINS = [(2, False), (1, True), (0, True), (2, True)]


class TestPixelByPixel:
    @pytest.mark.parametrize("pbc", [True, False])
    @pytest.mark.parametrize(("steps", "smooth"), CHAINS)
    def test_1d(self, steps: int, smooth: bool, pbc: bool) -> None:
        actual, invalid = _linear(Y1D, MASK1D, 1, pbc, steps, smooth)
        for b in range(2):
            expected, expected_invalid = _chain(Y1D[b], MASK1D, pbc, steps, smooth)
            np.testing.assert_array_equal(invalid, expected_invalid)
            _close(actual[b], expected)
        assert invalid.any()
        assert not invalid.all()

    @pytest.mark.parametrize("pbc", [True, False])
    @pytest.mark.parametrize(("steps", "smooth"), CHAINS)
    def test_2d(self, steps: int, smooth: bool, pbc: bool) -> None:
        actual, invalid = _linear(Y2D[:1], MASK2D, 2, pbc, steps, smooth)
        expected, expected_invalid = _chain(Y2D[0], MASK2D, pbc, steps, smooth)
        np.testing.assert_array_equal(invalid, expected_invalid)
        _close(actual[0], expected)
        assert invalid.any()
        assert not invalid.all()

    def test_the_fraction_is_the_one_of_the_chain(self) -> None:
        fraction = cartesian.spec_missing_fraction_cartesian(MASK2D, 2, False, 2)
        kernel = cartesian.spec_smoothing_kernel_2d()
        expected = _step(_step(MASK2D.astype(float), kernel, False, 2), kernel, False, 2)
        _close(fraction, expected)


# ---------------------------------------------------------------------- closed forms


class TestClosedForms:
    @pytest.mark.parametrize(("steps", "smooth"), [(1, False), (3, False), (2, True)])
    def test_a_constant_field_stays_constant_in_1d(self, steps: int, smooth: bool) -> None:
        """The 1D kernel sums to 1, so D^k((1 - m) c) = c (1 - f): the ratio is c."""
        y = np.full((1, 32), 2.5)
        value, invalid = _linear(y, MASK1D, 1, True, steps, smooth)
        assert not invalid.all()
        _close(value[0][~invalid], np.full(int((~invalid).sum()), 2.5))
        np.testing.assert_array_equal(value[0][invalid], 0.0)

    def test_a_constant_field_in_2d_carries_the_sum_of_the_kernel(self) -> None:
        """The 2D kernel sums to s = 1.00000004 (OP-59), so D^k((1 - m) c) = c (s^k - f): the
        ratio is c (s^k - f) / (1 - f), and not c s^k, which dividing by the downsampled valid
        map would give. The two differ by 4·10⁻⁸ f / (1 - f) per step, beyond rounding."""
        steps, c = 2, 2.5
        s = float(cartesian.spec_smoothing_kernel_2d().sum())
        y = np.full((1, 16, 16), c)
        value, invalid = _linear(y, MASK2D, 2, True, steps)
        fraction = cartesian.spec_missing_fraction_cartesian(MASK2D, 2, True, steps)
        valid = ~invalid & (np.abs(fraction) > 0.05)
        assert valid.any()
        _close(value[0][valid], (c * (s**steps - fraction) / (1.0 - fraction))[valid])
        rtol, _ = ROUNDING["float64"]
        assert np.all(np.abs(value[0][valid] - c * s**steps) > 10 * rtol * c)

    def test_one_missing_pixel_gives_the_kernel(self) -> None:
        """On a periodic axis one missing pixel p gives f[n] = s[p + 2 - 2n] after one step, and
        after two the kernel downsampled once more, Σ_q s[q] s[p + 2 - 2(2n + q - 2)]."""
        s = cartesian.spec_smoothing_kernel_1d()
        p, size = 13, 32
        invalid = _mask((size,), [(p,)])

        def tap(i: int) -> float:
            return float(s[i]) if 0 <= i < 6 else 0.0

        one = np.array([tap((p + 2 - 2 * n) % size) for n in range(size // 2)])
        two = np.array(
            [
                sum(
                    s[q] * tap((p + 2 - 2 * ((2 * n + q - 2) % (size // 2))) % size)
                    for q in range(6)
                )
                for n in range(size // 4)
            ]
        )
        _close(cartesian.spec_missing_fraction_cartesian(invalid, 1, True, 1), one)
        _close(cartesian.spec_missing_fraction_cartesian(invalid, 1, True, 2), two)


# ---------------------------------------------------------------------- against 1.0.0


def _strips(n: int) -> Any:
    """The mask ``strips of 1 to 3 pixels`` of the study of 23 December 2026, 2D
    (``lf52_study.py``, ``masks_of``; its seed 52 and the draws before it)."""
    rng = np.random.default_rng(52)
    for size in (0.19, 0.16, 0.13, 0.10, 0.07):
        rng.integers(0, n - max(1, round(size * n)), size=2)
    strips = np.zeros((n, n), dtype=bool)
    position, width = 3, 1
    while position < n - 3:
        if (position // 7) % 2:
            strips[position : position + width, :] = True
        else:
            strips[:, position : position + width] = True
        position += 20 * width + int(rng.integers(0, 8))
        width = width % 3 + 1
    return strips


def _levels_one_zero(invalid: Any, ndim: int, pbc: bool, n_levels: int) -> list[Any]:
    """The invalid pixels of the field at each level under M-DOWN-MASK: a threshold at every
    step."""
    out = [invalid]
    for _ in range(1, n_levels):
        out.append(_masked(np.zeros(out[-1].shape), out[-1], ndim, pbc)[1])
    return out


class TestAgainstOneZero:
    @pytest.mark.parametrize("pbc", [True, False])
    @pytest.mark.parametrize("ndim", [1, 2])
    def test_the_first_step_is_m_down_mask(self, ndim: int, pbc: bool) -> None:
        """Same invalid pixels, the same values bit for bit on the valid ones; 0 where 1.0.0 has
        NaN. Φ alone, one step without the stride, likewise. In 1D the mask has ties, at the
        edge of its gap, valid under both rules."""
        y, mask = (Y2D, MASK2D) if ndim == 2 else (Y1D, MASK1D)
        if ndim == 1:
            assert (cartesian.spec_missing_fraction_cartesian(mask, 1, pbc, 1) == 0.5).any()
        new, new_invalid = _linear(y, mask, ndim, pbc, 1)
        old, old_invalid = _masked(y, mask, ndim, pbc)
        assert old_invalid.any()
        np.testing.assert_array_equal(new_invalid, old_invalid)
        np.testing.assert_array_equal(new[..., ~old_invalid], old[..., ~old_invalid])
        np.testing.assert_array_equal(new[..., old_invalid], 0.0)
        assert np.all(np.isnan(old[..., old_invalid]))
        new, new_invalid = _linear(y, mask, ndim, pbc, 0, True)
        smoothed: tuple[Any, Any] = cartesian.spec_smooth_masked_cartesian(y, mask, ndim, pbc)
        old, old_invalid = smoothed
        np.testing.assert_array_equal(new_invalid, old_invalid)
        np.testing.assert_array_equal(new[..., ~old_invalid], old[..., ~old_invalid])

    def test_the_second_step_differs_in_2d(self) -> None:
        """M-DOWN-MASK downsamples the thresholded mask and the reweighted values again; this
        rule, m and (1 - m) y themselves: other values where both keep a pixel."""
        new, new_invalid = _linear(Y2D, MASK2D, 2, True, 2)
        old, old_invalid = Y2D, MASK2D
        for _ in range(2):
            old, old_invalid = _masked(old, old_invalid, 2, True)
        both = ~new_invalid & ~old_invalid
        rtol, _ = ROUNDING["float64"]
        assert both.any()
        difference = np.abs(new[..., both] - old[..., both]).max()
        assert difference > 1e3 * rtol * np.abs(old[..., both]).max()

    @pytest.mark.parametrize("pbc", [True, False])
    def test_every_mask_of_8_pixels_has_the_first_scale_of_1_0_0(self, pbc: bool) -> None:
        """In 1D, the 255 masks of 8 pixels: the invalid pixels of the first step, and those of Φ
        alone, are those of M-DOWN-MASK, ties included: the margin of 10⁻⁹ is far below the
        distance of the other fractions to 0.5 there, 0.0076."""
        ties = 0
        for code in range(1, 256):
            mask = (code >> np.arange(8)) & 1 == 1
            for steps, smooth in ((1, False), (0, True)):
                fraction = cartesian.spec_missing_fraction_cartesian(mask, 1, pbc, steps, smooth)
                expected = fraction > cartesian.NAN_THRESHOLD[1]
                actual = _linear(np.zeros(8), mask, 1, pbc, steps, smooth)[1]
                np.testing.assert_array_equal(actual, expected)
                ties += int((fraction == 0.5).sum())
                assert np.all(np.abs(fraction[fraction != 0.5] - 0.5) > 0.0075)
        assert ties > 0

    def test_one_missing_pixel_in_1d_is_valid_at_the_next_level(self) -> None:
        """A missing pixel under a central tap of the 1D kernel gives f = 0.4924, below τ = 0.5:
        its coarse pixel is valid, as in 1.0.0, where the τ = 0.33 of 2D would leave it out."""
        invalid = _mask((32,), [(13,)])
        fraction = cartesian.spec_missing_fraction_cartesian(invalid, 1, True, 1)
        assert round(float(fraction.max()), 4) == 0.4924
        assert not _linear(Y1D, invalid, 1, True, 1)[1].any()

    @pytest.mark.parametrize("ndim", [1, 2])
    @pytest.mark.parametrize("smooth", [False, True])
    def test_without_a_mask_it_is_m_down(self, ndim: int, smooth: bool) -> None:
        """``None`` gives M-DOWN repeated (and Φ), bit for bit; so does a mask with no missing
        pixel, whose fraction is 0 at every level."""
        y = Y2D if ndim == 2 else Y1D
        expected = y
        for _ in range(2):
            expected = cartesian.spec_downsample_cartesian(expected, ndim, False)
        if smooth:
            expected = cartesian.spec_smooth_cartesian(expected, ndim, False)
        value, invalid = _linear(y, None, ndim, False, 2, smooth)
        assert invalid is None
        np.testing.assert_array_equal(value, expected)
        nothing = np.zeros(y.shape[1:], dtype=bool)
        value, invalid = _linear(y, nothing, ndim, False, 2, smooth)
        assert not invalid.any()
        np.testing.assert_array_equal(value, expected)
        assert not cartesian.spec_missing_fraction_cartesian(nothing, ndim, False, 2, smooth).any()


class TestStudyMasks:
    def test_the_strips_of_the_study_at_128(self) -> None:
        """The study, 2D at 128² under strips 1 to 3 pixels wide: 1.0.0 keeps 21 % of the pixels
        at scale 3 and none at scale 4, this rule 88 and 100 %. The share kept is that of the
        first layer: the pixels whose wavelet support touches no invalid pixel of the level.
        128² is the size of the study's numbers; masks only, no wavelet."""
        strips = _strips(128)
        assert round(float(strips.mean()), 3) == 0.046
        old = _levels_one_zero(strips, 2, True, 5)
        kept_old, kept_new = [], []
        for j in (3, 4):
            new = _linear(np.zeros((128, 128)), strips, 2, True, j)
            support_old: Any = cartesian.spec_mask_conv(old[j], 2, True)
            support_new: Any = cartesian.spec_mask_conv(new[1], 2, True)
            kept_old.append(1.0 - support_old.mean())
            kept_new.append(1.0 - support_new.mean())
        assert [round(float(k), 2) for k in kept_old] == [0.21, 0.0]
        assert [round(float(k), 2) for k in kept_new] == [0.88, 1.0]


# ---------------------------------------------------------------------- the parts of the entry


class TestRule:
    def test_the_thresholds(self) -> None:
        assert (common.MASK_THRESHOLD, common.MASK_THRESHOLD_1D) == (TAU, TAU_1D)

    def test_a_fraction_equal_to_the_threshold_is_valid_on_healpix(self) -> None:
        """One step whose rows give f = 0.33 exactly, then just above: the first pixel is valid,
        the second is not. On HEALPix data a step is a matrix, which lets the test write it."""
        matrix = np.array([[0.33, 0.67], [0.33 + 1e-12, 0.67 - 1e-12]])
        y = np.array([[5.0, 3.0]])
        value, invalid = _linear_healpix(y, [matrix], np.array([True, False]))
        np.testing.assert_array_equal(invalid, [False, True])
        _close(value, [[3.0, 0.0]])

    def test_a_fraction_equal_to_the_threshold_is_valid_on_cartesian_data(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """In 2D, where τ has no margin. No mask gives f = 0.33 exactly with the smoothing kernel,
        so the test moves τ to the largest fraction of one missing pixel: that pixel is then valid,
        and invalid again with τ one rounding step below. In 1D: ``TestTies``."""
        invalid = _mask((16, 16), [(7, 7)])
        largest = float(cartesian.spec_missing_fraction_cartesian(invalid, 2, True, 1).max())
        monkeypatch.setattr(cartesian, "MASK_THRESHOLD", largest)
        assert not _linear(Y2D, invalid, 2, True, 1)[1].any()
        monkeypatch.setattr(cartesian, "MASK_THRESHOLD", float(np.nextafter(largest, 0.0)))
        assert _linear(Y2D, invalid, 2, True, 1)[1].sum() == 1

    def test_the_fraction_is_not_a_share_on_cartesian_data(self) -> None:
        """The smoothing kernels have negative taps: f leaves [0, 1]. At a valid pixel
        1 - f ≥ 1 - τ all the same, and the values there are finite."""
        strips = np.zeros((16, 16), dtype=bool)
        strips[:, 7:11] = True  # four columns, under the four central taps of coarse column 4
        fraction = cartesian.spec_missing_fraction_cartesian(strips, 2, False, 1)
        assert fraction.min() < -0.01
        assert fraction.max() > 1.01
        y = np.random.default_rng(1).standard_normal((1, 16, 16))
        value, invalid = _linear(y, strips, 2, False, 1)
        np.testing.assert_array_equal(invalid, fraction > _tau(fraction.ndim))
        assert np.all(1.0 - fraction[~invalid] >= 1.0 - TAU)
        assert np.all(np.isfinite(value))

    def test_the_fraction_is_float64_whatever_the_data(self) -> None:
        """The plan decides the invalid pixels in float64, whatever the dtype of the data: the
        fraction is float64, and the mask of float32 data is that of float64 data (a guard: the
        mask does not read the data)."""
        assert cartesian.spec_missing_fraction_cartesian(MASK1D, 1, True, 2).dtype == np.float64
        _, invalid64 = _linear(Y1D, MASK1D, 1, True, 2)
        _, invalid32 = _linear(Y1D.astype(np.float32), MASK1D, 1, True, 2)
        np.testing.assert_array_equal(invalid32, invalid64)

    @pytest.mark.parametrize("fill", [np.nan, 1e30])
    @pytest.mark.parametrize("ndim", [1, 2])
    def test_the_values_at_the_invalid_pixels_do_not_count(self, ndim: int, fill: float) -> None:
        y, invalid = (Y2D, MASK2D) if ndim == 2 else (Y1D, MASK1D)
        expected = _linear(y, invalid, ndim, False, 2, True)[0]
        value = _linear(np.where(invalid, fill, y), invalid, ndim, False, 2, True)[0]
        np.testing.assert_array_equal(value, expected)

    def test_it_is_linear_in_the_map_and_takes_complex_maps(self) -> None:
        a, b = Y2D, np.random.default_rng(2).standard_normal(Y2D.shape)

        def chain(y: Any) -> Any:
            return _linear(y, MASK2D, 2, True, 2)[0]

        _close(chain(2.0 * a - 3.0 * b), 2.0 * chain(a) - 3.0 * chain(b))
        _close(chain(a + 1j * b), chain(a) + 1j * chain(b))

    def test_no_step_returns_the_map_and_its_mask(self) -> None:
        value, invalid = _linear(Y2D, MASK2D, 2, True, 0)
        assert value is Y2D
        assert invalid is MASK2D
        with pytest.raises(ValueError, match="steps"):
            _linear(Y2D, MASK2D, 2, True, -1)


# ---------------------------------------------------------------------- the maps


def _hole(shape: tuple[int, ...], lo: int, hi: int) -> Any:
    out = np.zeros(shape, dtype=bool)
    out[(slice(lo, hi),) * len(shape)] = True
    return out


X2D = np.random.default_rng(3).standard_normal((1, 2, 32, 32)) + 0.5
X1D = np.random.default_rng(4).standard_normal((1, 2, 64)) + 0.5
MASK_X2D = _mask((32, 32), [(5, 6), (6, 6), (21, 12), (22, 12), (22, 13)])
MASK_X1D = _mask((64,), [(9,), (40,), (41,)])
# A hole large enough for X, at level 2, to have invalid pixels, and Φ U_J others.
HOLE_2D = _hole((32, 32), 8, 22)
HOLE_1D = _hole((64,), 16, 44)
N_ORIENT = {1: 2, 2: 4}


def _field(ndim: int, invalid: Any) -> Any:
    x = X2D if ndim == 2 else X1D
    return common.spec_centre_data(x, ndim, invalid, False)[0]


def _maps(ndim: int, linear: bool, invalid: Any, pbc: bool = True) -> Any:
    build = cartesian.spec_maps_linear_cartesian if linear else cartesian.spec_maps_cartesian
    return build(_field(ndim, invalid), ndim, 3, N_ORIENT[ndim], pbc, invalid)


def _lowpass(ndim: int, linear: bool, invalid: Any) -> Any:
    build = (
        cartesian.spec_maps_lowpass_linear_cartesian
        if linear
        else cartesian.spec_maps_lowpass_cartesian
    )
    return build(_field(ndim, invalid), ndim, 3, N_ORIENT[ndim], False, invalid)


class TestMaps:
    @pytest.mark.parametrize("ndim", [1, 2])
    def test_without_a_mask_the_maps_are_those_of_one_zero(self, ndim: int) -> None:
        new, old = _maps(ndim, True, None, False), _maps(ndim, False, None, False)
        for j in range(3):
            np.testing.assert_array_equal(new["first"][j], old["first"][j])
            assert new["mask0"][j] is None
            assert new["mask1"][j] is None
        for key, value in old["second"].items():
            np.testing.assert_array_equal(new["second"][key], value)
            assert new["mask2"][key] is None
        new, old = _lowpass(ndim, True, None), _lowpass(ndim, False, None)
        np.testing.assert_array_equal(new["X"], old["X"])
        for j1 in range(3):
            np.testing.assert_array_equal(new["arms"][j1], old["arms"][j1])
        assert new["mask_X"] is None
        assert new["mask_lowpass_arm"] is None

    def test_with_a_mask_in_2d_the_first_steps_are_those_of_one_zero(self) -> None:
        """Levels 0 and 1 of the field, and every modulus brought one level down, are one step
        from a 0/1 mask: the masks of 1.0.0, and its maps on their valid pixels. From two steps
        on they differ."""
        new, old = _maps(2, True, MASK_X2D), _maps(2, False, MASK_X2D)
        for j in (0, 1):
            np.testing.assert_array_equal(new["mask1"][j], old["mask1"][j])
            valid = ~old["mask1"][j]
            np.testing.assert_array_equal(new["first"][j][..., valid], old["first"][j][..., valid])
        for pair in ((0, 0), (0, 1), (1, 1), (1, 2)):
            np.testing.assert_array_equal(new["mask2"][pair], old["mask2"][pair])
        valid = ~old["mask2"][0, 1]
        np.testing.assert_array_equal(
            new["second"][0, 1][..., valid], old["second"][0, 1][..., valid]
        )
        valid = ~(new["mask1"][2] | old["mask1"][2])
        assert valid.any()
        assert not np.array_equal(new["first"][2][..., valid], old["first"][2][..., valid])

    @pytest.mark.parametrize("ndim", [1, 2])
    def test_the_maps_are_the_chains_and_their_layers(self, ndim: int) -> None:
        """Built here from the chain: the field at each level and its first layer, ``mask0`` from
        the missing fraction of the data, ``mask1`` its support (M-MASK); each modulus from its
        layer-1 mask, which starts again from 0 or 1, the wavelets of its level, ``mask2`` the
        support of its invalid pixels."""
        invalid = MASK_X2D if ndim == 2 else MASK_X1D
        n_orient = N_ORIENT[ndim]
        psi = cartesian.spec_wavelets_2d(4) if ndim == 2 else cartesian.spec_wavelets_1d(2)
        maps, field = _maps(ndim, True, invalid), _field(ndim, invalid)
        for j in range(3):
            fraction = cartesian.spec_missing_fraction_cartesian(invalid, ndim, True, j)
            np.testing.assert_array_equal(maps["mask0"][j], fraction > _tau(fraction.ndim))
            np.testing.assert_array_equal(
                maps["mask1"][j], cartesian.spec_mask_conv(maps["mask0"][j], ndim, True)
            )
            level = _linear(field, invalid, ndim, True, j)[0]
            expected = cartesian.spec_first_layer(level, ndim, n_orient, True)[0]
            np.testing.assert_array_equal(maps["first"][j], expected)
        for j2, j3 in maps["mask2"]:
            modulus, modulus_invalid = _linear(
                np.abs(maps["first"][j2]), maps["mask1"][j2], ndim, True, j3 - j2
            )
            expected = np.stack(
                [
                    cartesian.spec_correlate_cartesian(modulus, psi[l3], True)
                    for l3 in range(n_orient)
                ],
                axis=3,
            )
            np.testing.assert_array_equal(maps["second"][j2, j3], expected)
            np.testing.assert_array_equal(
                maps["mask2"][j2, j3], cartesian.spec_mask_conv(modulus_invalid, ndim, True)
            )

    @pytest.mark.parametrize("ndim", [1, 2])
    def test_the_low_pass_filter_is_one_more_step(self, ndim: int) -> None:
        """X is the chain of the field through J - 1 downsamplings and Φ, an arm that of its
        modulus, each with one threshold, after Φ; the mask of Φ U_J is a new chain of one step
        from the invalid pixels of X, which a hole gives here, and which it changes."""
        invalid = HOLE_2D if ndim == 2 else HOLE_1D
        field = _field(ndim, invalid)
        low, maps = _lowpass(ndim, True, invalid), _maps(ndim, True, invalid, False)
        value, mask = _linear(field, invalid, ndim, False, 2, True)
        np.testing.assert_array_equal(low["X"], value)
        np.testing.assert_array_equal(low["mask_X"], mask)
        fraction = cartesian.spec_missing_fraction_cartesian(invalid, ndim, False, 2, True)
        np.testing.assert_array_equal(low["mask_X"], fraction > _tau(fraction.ndim))
        assert low["mask_X"].any()
        assert not low["mask_X"].all()
        for j1 in range(3):
            value, mask = _linear(
                np.abs(maps["first"][j1]), maps["mask1"][j1], ndim, False, 2 - j1, True
            )
            np.testing.assert_array_equal(low["arms"][j1], value)
            np.testing.assert_array_equal(low["mask_arms"][j1], mask)
        fraction = cartesian.spec_smooth_cartesian(low["mask_X"].astype(float), ndim, False)
        np.testing.assert_array_equal(low["mask_lowpass_arm"], fraction > _tau(fraction.ndim))
        assert low["mask_lowpass_arm"].any()
        assert not np.array_equal(low["mask_lowpass_arm"], low["mask_X"])


# ---------------------------------------------------------------------- HEALPix

NSIDE = 4
XHP = np.random.default_rng(5).standard_normal((1, 2, 12 * NSIDE**2)) + 1.0
# Two base-resolution blocks of 16 and 8 pixels, a block of 4 and one pixel: the field has 29, 8
# and no invalid pixel at levels 0, 1 and 2 under the rule.
MASKHP = _mask((12 * NSIDE**2,), [(n,) for n in (*range(24), 100, 101, 102, 103, 150)])


def _levels_hp() -> tuple[Any, list[Any]]:
    levels = healpix.spec_levels_healpix(NSIDE, None, 3, 2)
    return levels, [levels[0]["down"], levels[1]["down"]]


class TestHealpix:
    def test_the_first_step_is_m_down_mask_and_the_second_differs(self) -> None:
        _, down = _levels_hp()
        y = XHP[:, 0]
        new, new_invalid = _linear_healpix(y, down[:1], MASKHP)
        one_zero: tuple[Any, Any] = healpix.spec_downsample_healpix(y, down[0], MASKHP)
        old, old_invalid = one_zero
        assert old_invalid.sum() == 8
        np.testing.assert_array_equal(new_invalid, old_invalid)
        np.testing.assert_array_equal(new, old)
        new, new_invalid = _linear_healpix(y, down, MASKHP)
        two_steps: tuple[Any, Any] = healpix.spec_downsample_healpix(old, down[1], old_invalid)
        old, old_invalid = two_steps
        both = ~new_invalid & ~old_invalid
        rtol, _ = ROUNDING["float64"]
        assert both.any()
        assert np.abs(new[..., both] - old[..., both]).max() > 1e3 * rtol * np.abs(old).max()

    def test_the_chain_is_the_product_of_its_steps(self) -> None:
        """f = M m and M ((1 - m) y) / (1 - f), with M the product of a decimation and of Φ,
        formed here; f stays in [0, 1], the weights being non-negative with rows of sum 1."""
        levels, down = _levels_hp()
        smoothing = healpix.spec_smoothing_healpix(levels[1]["nside"], levels[1]["cell_ids"])
        steps = [down[0], smoothing]
        product = smoothing @ down[0]
        fraction = product @ MASKHP.astype(float)
        _close(healpix.spec_missing_fraction_healpix(MASKHP, steps), fraction)
        assert fraction.min() >= 0.0
        assert fraction.max() <= 1.0
        value, invalid = _linear_healpix(XHP[:, 0], steps, MASKHP)
        assert invalid.any()
        assert not invalid.all()
        np.testing.assert_array_equal(invalid, fraction > TAU)
        expected = np.where(MASKHP, 0.0, XHP[:, 0]) @ product.T / (1.0 - fraction)
        _close(value[..., ~invalid], expected[..., ~invalid])
        np.testing.assert_array_equal(value[..., invalid], 0.0)

    def test_without_a_mask_the_maps_are_those_of_one_zero(self) -> None:
        new = healpix.spec_maps_linear_healpix(XHP, NSIDE, None, 3, 2)
        old = healpix.spec_maps_healpix(XHP, NSIDE, None, 3, 2)
        for j in range(3):
            np.testing.assert_array_equal(new["first"][j], old["first"][j])
            assert new["mask1"][j] is None
        for key, value in old["second"].items():
            np.testing.assert_array_equal(new["second"][key], value)
        new = healpix.spec_maps_lowpass_linear_healpix(XHP, NSIDE, None, 3, 2)
        old = healpix.spec_maps_lowpass_healpix(XHP, NSIDE, None, 3, 2)
        np.testing.assert_array_equal(new["X"], old["X"])
        np.testing.assert_array_equal(new["arms"][0], old["arms"][0])

    def test_with_a_mask_the_maps_are_the_chains_and_their_layers(self) -> None:
        """Levels 0 and 1 as 1.0.0. Built here from the chain: the field at each level and its
        convolution, ``mask0`` from the fraction of the data, the layer masks its supports; each
        modulus from its layer-1 mask. At level 2 the rule keeps every pixel of the first layer,
        where the threshold at every step of 1.0.0 leaves none."""
        new = healpix.spec_maps_linear_healpix(XHP, NSIDE, None, 3, 2, MASKHP)
        old = healpix.spec_maps_healpix(XHP, NSIDE, None, 3, 2, MASKHP)
        levels, down = _levels_hp()
        kernel = healpix.spec_wavelet_healpix()
        start = np.where(MASKHP, 0.0, XHP)
        for j in (0, 1):
            np.testing.assert_array_equal(new["mask1"][j], old["mask1"][j])
            np.testing.assert_array_equal(new["first"][j], old["first"][j])
        assert [int(m.sum()) for m in new["mask0"]] == [29, 8, 0]
        assert not new["mask1"][2].any()
        assert old["mask1"][2].all()
        for j in range(3):
            fraction = healpix.spec_missing_fraction_healpix(MASKHP, down[:j])
            np.testing.assert_array_equal(new["mask0"][j], fraction > TAU)
            np.testing.assert_array_equal(
                new["mask1"][j], healpix.spec_support_healpix(new["mask0"][j], levels[j]["conv"])
            )
            level = _linear_healpix(start, down[:j], MASKHP)[0]
            expected = healpix.spec_conv_healpix(level, levels[j]["conv"], kernel)
            np.testing.assert_array_equal(new["first"][j], expected)
        for j2, j3 in new["mask2"]:
            modulus, modulus_invalid = _linear_healpix(
                np.abs(new["first"][j2]), down[j2:j3], new["mask1"][j2]
            )
            expected = healpix.spec_conv_healpix(modulus, levels[j3]["conv"], kernel)
            np.testing.assert_array_equal(new["second"][j2, j3], expected)
            np.testing.assert_array_equal(
                new["mask2"][j2, j3],
                healpix.spec_support_healpix(modulus_invalid, levels[j3]["conv"]),
            )

    def test_with_a_mask_the_low_pass_band_follows_the_chains(self) -> None:
        """X the chain of the field through a decimation and Φ, an arm that of its modulus from
        its layer-1 mask, the mask of Φ U_J a new chain of one step from the invalid pixels of X.
        At ``nside`` 8 with J = 2 and three quarters of a base pixel missing, X, the two arms and
        Φ U_J all have invalid pixels and valid ones; at ``nside`` 4 no mask tried does both."""
        nside = 8
        x = np.random.default_rng(6).standard_normal((1, 2, 12 * nside**2)) + 1.0
        invalid = _mask((12 * nside**2,), [(n,) for n in range(48)])
        low = healpix.spec_maps_lowpass_linear_healpix(x, nside, None, 2, 2, invalid)
        maps = healpix.spec_maps_linear_healpix(x, nside, None, 2, 2, invalid)
        steps = [healpix.spec_levels_healpix(nside, None, 2, 2)[0]["down"], low["smoothing"]]
        value, mask = _linear_healpix(np.where(invalid, 0.0, x), steps, invalid)
        np.testing.assert_array_equal(low["X"], value)
        np.testing.assert_array_equal(low["mask_X"], mask)
        for found in (low["mask_X"], *low["mask_arms"].values(), low["mask_lowpass_arm"]):
            assert found.any()
            assert not found.all()
        for j1 in range(2):
            value, mask = _linear_healpix(np.abs(maps["first"][j1]), steps[j1:], maps["mask1"][j1])
            np.testing.assert_array_equal(low["arms"][j1], value)
            np.testing.assert_array_equal(low["mask_arms"][j1], mask)
        fraction = low["smoothing"] @ low["mask_X"].astype(float)
        np.testing.assert_array_equal(low["mask_lowpass_arm"], fraction > TAU)
        assert not np.array_equal(low["mask_lowpass_arm"], low["mask_X"])


# ---------------------------------------------------------------------- the masks of the plan


def _reweighting(fraction: Any) -> Any:
    """1 / (1 - f) on the valid pixels, 0 on the others."""
    invalid = fraction > _tau(fraction.ndim)
    return np.where(invalid, 0.0, 1.0 / np.where(invalid, 1.0, 1.0 - fraction))


@pytest.mark.parametrize("pbc", [True, False])
@pytest.mark.parametrize("ndim", [1, 2])
def test_the_masks_of_the_plan_are_the_oracles(ndim: int, pbc: bool) -> None:
    """Every static map that the plan of 1D and 2D data holds (``MaskMaps``): the invalid pixels
    of the field, of the two layers and of the low-pass filter exactly, the reweighting maps to
    rounding, from the fractions of the oracle."""
    J = 3  # noqa: N806
    mask = MASK_X1D if ndim == 1 else MASK_X2D
    data = (Data1D if ndim == 1 else Data2D)(np.zeros(mask.shape), mask=mask, pbc=pbc)
    found = build_wavelet_plan_single_domain(data, J).masks
    assert found is not None
    zeros = np.zeros((1, 1, *mask.shape))
    maps = cartesian.spec_maps_linear_cartesian(zeros, ndim, J, 1, pbc, mask)
    low = cartesian.spec_maps_lowpass_linear_cartesian(zeros, ndim, J, 1, pbc, mask)

    def fraction(start: Any, steps: int, smooth: bool = False) -> Any:
        return cartesian.spec_missing_fraction_cartesian(start, ndim, pbc, steps, smooth)

    assert sorted(found.smooth_invalid) == [1, 2]
    for d in (1, 2):
        np.testing.assert_array_equal(found.smooth_invalid[d], maps["mask0"][d])
        _close(found.smooth_reweight[d], _reweighting(fraction(mask, d)))
    for j in range(J):
        np.testing.assert_array_equal(found.layer1[j], maps["mask1"][j])
    assert sorted(found.wav_invalid) == [(1, 0), (2, 0), (2, 1)]
    for (d, j), invalid in found.wav_invalid.items():
        f = fraction(maps["mask1"][j], d - j)
        np.testing.assert_array_equal(invalid, f > _tau(f.ndim))
        _close(found.wav_reweight[d, j], _reweighting(f))
    assert {(j2, j3) for j3, j2 in found.layer2} == set(maps["mask2"])
    for (j3, j2), invalid in found.layer2.items():
        np.testing.assert_array_equal(invalid, maps["mask2"][j2, j3])
    starts: dict[tuple[int, ...], tuple[Any, int, Any]] = {
        (): (mask, J - 1, low["mask_X"]),
        **{(j,): (maps["mask1"][j], J - 1 - j, low["mask_arms"][j]) for j in range(J)},
        (J,): (low["mask_X"], 0, low["mask_lowpass_arm"]),
    }
    assert set(found.lowpass_invalid) == set(starts)
    for history, (start, steps, invalid) in starts.items():
        np.testing.assert_array_equal(found.lowpass_invalid[history], invalid)
        _close(found.lowpass_reweight[history], _reweighting(fraction(start, steps, smooth=True)))
    assert any(m.any() for m in found.lowpass_invalid.values())


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("tau", ["tie", "below"])
def test_a_tie_gives_the_same_pixels_in_both_dtypes(
    tau: str, dtype: FloatDType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plan decides in float64 whatever the dtype of the data (OP-12): with τ set to the
    fraction of a pixel, that pixel is valid, and with the float64 number just below, invalid, in
    float32 as in float64, where the two thresholds are one number in float32. In the plan, and in
    the reweighting maps the operator applies, cast to the dtype: 0 at the invalid pixels only."""
    s = smoothing_kernel_cartesian(2)
    fraction = MASK_X2D.astype(np.float64)
    for _ in range(2):  # the plan's own steps: the tie is of their last bit
        fraction = downsample_step_cartesian(fraction, s, True)
    value = float(np.max(fraction))
    limit = value if tau == "tie" else float(np.nextafter(value, 0.0))
    assert np.float32(value) == np.float32(np.nextafter(value, 0.0))
    monkeypatch.setattr(_config, "_dtype", dtype)
    monkeypatch.setattr(Data2D, "_nan_threshold", limit)
    data = Data2D(np.zeros(MASK_X2D.shape), mask=MASK_X2D, pbc=True)
    plan = build_wavelet_plan_single_domain(data, 3)
    found = plan.masks
    assert found is not None
    at = np.unravel_index(int(np.argmax(fraction)), fraction.shape)
    assert bool(found.smooth_invalid[2][at]) is (tau == "below")
    assert isinstance(plan, WaveletPlanCartesian)
    filters = build_wavelet_filters_cartesian(plan, data.backend, dtype, None)
    reweight = _registry.current_backend().to_numpy(filters.chain_reweight[2, ()])
    assert reweight.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(reweight == 0, found.smooth_invalid[2])


# ---------------------------------------------------------------------- the ties of 1D data


TIES = [
    # The missing pixels of a period of 32, the number of downsamplings, and whether Φ follows them.
    # Masks where the oracle's sum falls above 0.5, then where the engine's does (Apple M1 Pro, 30
    # December 2026): without its margin each would call a valid pixel missing.
    pytest.param([2, 3, 4, 5, 6, 7, 8, 10], 2, False, id="oracle-second-step"),
    pytest.param([0, 1, 2, 3, 4, 5, 6, 8], 1, True, id="oracle-low-pass-filter"),
    pytest.param([10, 11, 12, 13, 14, 17, 19, 20], 2, False, id="engine-second-step"),
    pytest.param([8, 9, 10, 11, 12, 15, 17, 18], 1, True, id="engine-low-pass-filter"),
    # The two edges of a gap, each at the centre of what a coarse pixel reads.
    pytest.param([*range(2, 18)], 2, False, id="gap"),
]


def _integers(mask: Any, steps: int, smooth: bool) -> tuple[list[int], int]:
    """The fraction of a chain on a periodic axis in integers, ``(N, D)`` with f = N / D: the taps
    of the 1D kernel are the third row of the 2D one over its sum (M-SMOOTH-1D), whose literals
    have 8 decimals."""
    taps = [round(v * 1e8) for v in cartesian.spec_smoothing_kernel_2d()[2].tolist()]
    numerators, denominator = [int(m) for m in mask], 1
    for stride in (*(2,) * steps, *(1,) * smooth):
        n = len(numerators)
        numerators = [
            sum(tap * numerators[(i - 2 + m) % n] for m, tap in enumerate(taps))
            for i in range(0, n, stride)
        ]
        denominator *= sum(taps)
    return numerators, denominator


class TestTies:
    """M-DOWN-MASK-LINEAR, "The margin": in 1D a fraction equal to 0.5 is valid, whatever the
    order of the additions that give it."""

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize(("missing", "steps", "smooth"), TIES)
    def test_engine_oracle_and_integers_agree(
        self,
        missing: list[int],
        steps: int,
        smooth: bool,
        dtype: FloatDType,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(_config, "_dtype", dtype)
        mask = _mask((32,), [(i,) for i in missing])
        numerators, denominator = _integers(mask, steps, smooth)
        assert any(2 * n == denominator for n in numerators), "precondition: the mask has a tie"
        expected = [2 * n > denominator for n in numerators]
        oracle = _linear(np.zeros(32), mask, 1, True, steps, smooth)[1]
        np.testing.assert_array_equal(oracle, expected)
        data = Data1D(np.zeros(32), mask=mask, pbc=True)
        plan = build_wavelet_plan_single_domain(data, steps + 1)
        assert plan.masks is not None
        masks = plan.masks
        found = masks.lowpass_invalid[()] if smooth else masks.smooth_invalid[steps]
        np.testing.assert_array_equal(found, expected)

    def test_the_margin_is_what_decides_them(self) -> None:
        """The float64 value of a tie is 0.5 to 2·10⁻¹⁶, not 0.5: without the margin its side would
        be that of the rounding. Every other fraction of these chains is farther from 0.5 than 10⁵
        times the margin."""
        moved = 0
        for case in TIES:
            missing, steps, smooth = case.values
            mask = _mask((32,), [(i,) for i in missing])  # type: ignore[union-attr]
            fraction = cartesian.spec_missing_fraction_cartesian(mask, 1, True, steps, smooth)  # type: ignore[arg-type]
            numerators, denominator = _integers(mask, steps, smooth)  # type: ignore[arg-type]
            tied = np.array([2 * n == denominator for n in numerators])
            assert np.abs(fraction[tied] - 0.5).max() < 1e-15
            assert np.abs(fraction[~tied] - 0.5).min() > 1e-4
            moved += int((fraction[tied] != 0.5).sum())
        assert moved > 0


# ---------------------------------------------------------------------- the statistics, switched


def _statistics_1_0_0(monkeypatch: pytest.MonkeyPatch, x: Any, *args: Any) -> Any:
    """The oracle's statistics of 1D and 2D data with the masks of 1.0.0."""
    with monkeypatch.context() as patch:
        use_the_rule_of_1_0_0(patch)
        return cartesian.spec_statistics_lowpass_cartesian(x, *args)


def _statistics_1_0_0_healpix(monkeypatch: pytest.MonkeyPatch, *args: Any) -> Any:
    """The same on HEALPix data, whose arm Φ U_J is one step under either rule."""
    with monkeypatch.context() as patch:
        patch.setattr(healpix, "spec_maps_linear_healpix", healpix.spec_maps_healpix)
        patch.setattr(
            healpix, "spec_maps_lowpass_linear_healpix", healpix.spec_maps_lowpass_healpix
        )
        return healpix.spec_statistics_lowpass_healpix(*args)


SCATTERING = ("S1", "S2", "S3", "S4")


def _changed(new: Any, old: Any) -> None:
    """Finite where 1.0.0 computes the coefficient, and another value, beyond rounding."""
    computed = np.isfinite(old)
    assert computed.any()
    assert np.all(np.isfinite(new[computed]))
    rtol, _ = ROUNDING["float64"]
    assert np.abs(new[computed] - old[computed]).max() > 1e3 * rtol * np.abs(old[computed]).max()


class TestStatisticsSwitched:
    @pytest.mark.parametrize("ndim", [1, 2])
    def test_without_a_mask_nothing_changes(
        self, ndim: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        x = X2D[..., :16, :16] if ndim == 2 else X1D
        old = _statistics_1_0_0(monkeypatch, x, ndim, 2, N_ORIENT[ndim], False)
        new = cartesian.spec_statistics_lowpass_cartesian(x, ndim, 2, N_ORIENT[ndim], False)
        for family in SCATTERING:
            np.testing.assert_array_equal(new[family], old[family])

    def test_with_a_mask_in_2d(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Periodic 2D, J = 3: the terms that read levels 0 and 1 only, one step from a 0/1 mask,
        keep the values of 1.0.0 (S1 and S2 at j ≤ 1, S3 and S4 at j3 ≤ 1); terms of level 2 and
        of the low-pass band change, and stay finite where 1.0.0 computes them."""
        old = _statistics_1_0_0(monkeypatch, X2D, 2, 3, 4, True, MASK_X2D)
        new = cartesian.spec_statistics_lowpass_cartesian(X2D, 2, 3, 4, True, MASK_X2D)
        _close(new["S1"][..., :2, :], old["S1"][..., :2, :])
        _close(new["S2"][..., :2, :], old["S2"][..., :2, :])
        _close(new["S3"][..., :2, :2, :, :], old["S3"][..., :2, :2, :, :])
        _close(new["S4"][..., :2, :2, :2, :, :, :], old["S4"][..., :2, :2, :2, :, :, :])
        _changed(new["S2"][..., 2, :], old["S2"][..., 2, :])
        _changed(new["S2"][..., 3, 0], old["S2"][..., 3, 0])

    @pytest.mark.parametrize("ndim", [1, 2])
    def test_with_a_hole_the_low_pass_band_has_invalid_pixels(
        self, ndim: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A hole that leaves X, U_J and Φ U_J with invalid pixels, on a domain with borders:
        the low-pass terms are computed under the rule, the arm Φ U_J included (S4[J, J; J]), and
        differ from those of 1.0.0."""
        x, invalid = (X2D, HOLE_2D) if ndim == 2 else (X1D, HOLE_1D)
        n_orient = N_ORIENT[ndim]
        old = _statistics_1_0_0(monkeypatch, x, ndim, 3, n_orient, False, invalid)
        new = cartesian.spec_statistics_lowpass_cartesian(x, ndim, 3, n_orient, False, invalid)
        for c in (0, 1):
            assert np.isfinite(new["S1"][0, c, c, 3, 0])
            assert np.isfinite(new["S2"][0, c, c, 3, 0])
            assert np.isfinite(new["S4"][0, c, c, 3, 3, 3, 0, 0, 0])
        _changed(new["S2"][..., 3, 0], old["S2"][..., 3, 0])

    def test_with_a_mask_on_healpix(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Levels 0 and 1 as 1.0.0, to rounding. At level 2 the threshold at every step of 1.0.0
        leaves no pixel to the first layer, and no S1; the rule computes it. The low-pass scale
        of J = 3, two decimations and Φ under one threshold, changes."""
        old = _statistics_1_0_0_healpix(monkeypatch, XHP, NSIDE, None, 3, 2, MASKHP)
        new = healpix.spec_statistics_lowpass_healpix(XHP, NSIDE, None, 3, 2, MASKHP)
        _close(new["S1"][..., :2, :], old["S1"][..., :2, :])
        _close(new["S2"][..., :2, :], old["S2"][..., :2, :])
        assert np.all(np.isnan(old["S1"][0, 0, 0, 2]))
        assert np.all(np.isfinite(new["S1"][0, 0, 0, 2]))
        _changed(new["S2"][..., 3, 0], old["S2"][..., 3, 0])
