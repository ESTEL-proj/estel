"""The oracle of the masks through linear downsamplings, M-DOWN-MASK2 (``docs/maths_step2.md``
§6.15; register card LF52), written ahead of its engine (``docs/agents/value_changes.md``), on
2D, 1D and HEALPix data, with its independent check. Tensor products are left to the card's
task 5.

The functions tested: the chain of a map, ``spec_downsample_linear_cartesian`` and
``spec_downsample_linear_healpix``, with its missing fraction; and the maps the statistics take
under the rule, ``spec_maps_linear_cartesian``, ``spec_maps_lowpass_linear_cartesian`` and their
HEALPix counterparts. No statistic of the oracle calls them yet. The independent check:

- **a chain written pixel by pixel** (``TestPixelByPixel``), in 1D and in 2D, periodic and not,
  from the smoothing kernel alone: the padding, the stride, the fraction, the threshold and the
  division, with Python loops; and Φ after the downsamplings;
- **closed forms** (``TestClosedForms``): a constant field stays constant on the valid pixels in
  1D, and becomes c (s^k - f) / (1 - f) in 2D, with s the sum of the 2D kernel (OP-59); one
  missing pixel gives the kernel as its fraction, and its square after two steps on a periodic
  axis;
- **what the entry states of 1.0.0** (``TestAgainstOneZero``): the first step is M-DOWN-MASK
  exactly in 2D and on HEALPix, the rules differ from the second step on, and in 1D from the
  first, through τ; without a mask every map is that of 1.0.0, bit for bit;
- **the masks the study of 23 December 2026 measured** (``TestStudyMasks``): under its strips
  at 128², the share of the pixels that the first layer keeps at each scale under each rule.

Then the parts of the entry: one τ and its tie, the fraction that is not a share and stays in
[0, 1] on HEALPix, the invalid pixels that do not count, the maps and their layer masks, the
low-pass filter as one more step, and the statistics of the oracle with its maps switched to the
rule, as the integration will switch them. Comparisons of two float64 computations use
``[rounding.float64]`` of ``tests/tolerances.toml``, atol relative to the largest expected value.

A disagreement is a finding about the entry or the oracle: do not change the oracle or a test to
make them agree; report the case to a maintainer (the card has no issue yet).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from estel._spec import cartesian, common, healpix
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-DOWN-MASK2")
TAU = 0.33
"""τ of M-DOWN-MASK2, written here: the tests pin the value of ``common.MASK_THRESHOLD``."""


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


def _linear_healpix(y: Any, invalid: Any, matrices: Any) -> tuple[Any, Any]:
    """``healpix.spec_downsample_linear_healpix``, the function tested."""
    return healpix.spec_downsample_linear_healpix(y, invalid, matrices)


def _masked(y: Any, invalid: Any, ndim: int, pbc: bool) -> tuple[Any, Any]:
    """``cartesian.spec_downsample_masked``, M-DOWN-MASK: one step of 1.0.0."""
    return cartesian.spec_downsample_masked(y, invalid, ndim, pbc)


RNG = np.random.default_rng(52)
Y1D = RNG.standard_normal((2, 32)) + 1.0
Y2D = RNG.standard_normal((2, 16, 16)) + 1.0
MASK1D = _mask((32,), [(3,), (4,), (11,), (20,), (21,), (22,), (30,)])
MASK2D = _mask((16, 16), [(2, 3), (2, 4), (3, 3), (9, 12), (10, 12), (15, 0), (6, 6)])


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
    """M-DOWN-MASK2 of one real map, as the entry writes it: f = D^steps(m), the numerator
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
    invalid_out = fraction > TAU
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
    def test_the_first_step_is_m_down_mask_in_2d(self, pbc: bool) -> None:
        """Same invalid pixels, the same values bit for bit on the valid ones; 0 where 1.0.0 has
        NaN. Φ alone, one step without the stride, likewise."""
        new, new_invalid = _linear(Y2D, MASK2D, 2, pbc, 1)
        old, old_invalid = _masked(Y2D, MASK2D, 2, pbc)
        np.testing.assert_array_equal(new_invalid, old_invalid)
        np.testing.assert_array_equal(new[..., ~old_invalid], old[..., ~old_invalid])
        np.testing.assert_array_equal(new[..., old_invalid], 0.0)
        assert np.all(np.isnan(old[..., old_invalid]))
        new, new_invalid = _linear(Y2D, MASK2D, 2, pbc, 0, True)
        smoothed: tuple[Any, Any] = cartesian.spec_smooth_masked_cartesian(Y2D, MASK2D, 2, pbc)
        old, old_invalid = smoothed
        np.testing.assert_array_equal(new_invalid, old_invalid)
        np.testing.assert_array_equal(new[..., ~old_invalid], old[..., ~old_invalid])

    def test_the_second_step_differs_in_2d(self) -> None:
        """M-DOWN-MASK downsamples the thresholded mask and the reweighted values again; this
        rule, m and (1 - m) y themselves: other invalid pixels, and other values where both keep
        a pixel."""
        new, new_invalid = _linear(Y2D, MASK2D, 2, True, 2)
        old, old_invalid = Y2D, MASK2D
        for _ in range(2):
            old, old_invalid = _masked(old, old_invalid, 2, True)
        both = ~new_invalid & ~old_invalid
        rtol, _ = ROUNDING["float64"]
        assert both.any()
        assert (
            np.abs(new[..., both] - old[..., both]).max()
            > 1e3 * rtol * np.abs(old[..., both]).max()
        )

    def test_one_missing_pixel_in_1d_and_the_threshold(self) -> None:
        """A missing pixel under a central tap of the 1D kernel gives f = 0.4999, valid with the
        τ = 0.5 of 1.0.0 in 1D and invalid with τ = 0.33: the rules differ from the first step.
        Where both keep a pixel, the first step has the values of 1.0.0, bit for bit."""
        invalid = _mask((32,), [(13,)])
        fraction = cartesian.spec_missing_fraction_cartesian(invalid, 1, True, 1)
        assert 0.49 < fraction.max() < 0.5
        new, new_invalid = _linear(Y1D, invalid, 1, True, 1)
        old, old_invalid = _masked(Y1D, invalid, 1, True)
        assert not old_invalid.any()
        assert new_invalid.sum() == 1  # the coarse pixel that reads it under a central tap
        np.testing.assert_array_equal(new[..., ~new_invalid], old[..., ~new_invalid])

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
        first layer: the pixels whose wavelet support touches no invalid pixel of the level."""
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
    def test_one_threshold(self) -> None:
        assert common.MASK_THRESHOLD == TAU

    def test_a_fraction_equal_to_the_threshold_is_valid(self) -> None:
        """One step whose rows give f = 0.33 exactly, then just above: the first pixel is valid,
        the second is not. On HEALPix data a step is a matrix, which lets the test write it."""
        matrix = np.array([[0.33, 0.67], [0.33 + 1e-12, 0.67 - 1e-12]])
        y = np.array([[5.0, 3.0]])
        value, invalid = _linear_healpix(y, np.array([True, False]), [matrix])
        np.testing.assert_array_equal(invalid, [False, True])
        _close(value, [[3.0, 0.0]])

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
        np.testing.assert_array_equal(invalid, fraction > TAU)
        assert np.all(1.0 - fraction[~invalid] >= 1.0 - TAU)
        assert np.all(np.isfinite(value))

    def test_the_fraction_is_float64_and_the_mask_does_not_depend_on_the_data(self) -> None:
        """The plan decides the invalid pixels in float64, whatever the dtype of the data."""
        assert cartesian.spec_missing_fraction_cartesian(MASK1D, 1, True, 2).dtype == np.float64
        _, invalid64 = _linear(Y1D, MASK1D, 1, True, 2)
        _, invalid32 = _linear(Y1D.astype(np.float32), MASK1D, 1, True, 2)
        np.testing.assert_array_equal(invalid32, invalid64)

    @pytest.mark.parametrize("ndim", [1, 2])
    def test_the_values_at_the_invalid_pixels_do_not_count(self, ndim: int) -> None:
        y, invalid = (Y2D, MASK2D) if ndim == 2 else (Y1D, MASK1D)
        expected = _linear(y, invalid, ndim, False, 2, True)[0]
        for fill in (np.nan, 1e30):
            other = np.where(invalid, fill, y)
            value = _linear(other, invalid, ndim, False, 2, True)[0]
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

X2D = np.random.default_rng(3).standard_normal((1, 2, 32, 32)) + 0.5
X1D = np.random.default_rng(4).standard_normal((1, 2, 64)) + 0.5
MASK_X2D = _mask((32, 32), [(5, 6), (6, 6), (21, 12), (22, 12), (22, 13)])
MASK_X1D = _mask((64,), [(9,), (40,), (41,)])


def _maps(ndim: int, linear: bool, invalid: Any, pbc: bool = True, J: int = 3) -> Any:  # noqa: N803
    x, L = (X2D, 4) if ndim == 2 else (X1D, 2)  # noqa: N806
    field, _ = common.spec_centre_data(x, ndim, invalid, False)
    build = cartesian.spec_maps_linear_cartesian if linear else cartesian.spec_maps_cartesian
    return build(field, ndim, J, L, pbc, invalid)


def _lowpass(ndim: int, linear: bool, invalid: Any, J: int = 3) -> Any:  # noqa: N803
    x, L = (X2D, 4) if ndim == 2 else (X1D, 2)  # noqa: N806
    field, _ = common.spec_centre_data(x, ndim, invalid, False)
    build = (
        cartesian.spec_maps_lowpass_linear_cartesian
        if linear
        else cartesian.spec_maps_lowpass_cartesian
    )
    return build(field, ndim, J, L, False, invalid)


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
        for j2, j3 in ((0, 0), (0, 1), (1, 1), (1, 2), (2, 2)):
            if j3 < 2 or j2 == 1:
                np.testing.assert_array_equal(new["mask2"][j2, j3], old["mask2"][j2, j3])
        valid = ~old["mask2"][0, 1]
        np.testing.assert_array_equal(
            new["second"][0, 1][..., valid], old["second"][0, 1][..., valid]
        )
        valid = ~(new["mask1"][2] | old["mask1"][2])
        assert valid.any()
        assert not np.array_equal(new["first"][2][..., valid], old["first"][2][..., valid])

    @pytest.mark.parametrize("ndim", [1, 2])
    def test_the_masks_of_the_maps_are_the_chains_and_their_supports(self, ndim: int) -> None:
        """``mask0`` from the missing fraction of the data, ``mask1`` its support (M-MASK),
        ``mask2`` the support of the chain of a layer-1 mask, which starts again from 0 or 1."""
        invalid = MASK_X2D if ndim == 2 else MASK_X1D
        maps = _maps(ndim, True, invalid)
        for j in range(3):
            fraction = cartesian.spec_missing_fraction_cartesian(invalid, ndim, True, j)
            np.testing.assert_array_equal(maps["mask0"][j], fraction > TAU)
            np.testing.assert_array_equal(
                maps["mask1"][j], cartesian.spec_mask_conv(maps["mask0"][j], ndim, True)
            )
        for j2, j3 in maps["mask2"]:
            fraction = cartesian.spec_missing_fraction_cartesian(
                maps["mask1"][j2], ndim, True, j3 - j2
            )
            np.testing.assert_array_equal(
                maps["mask2"][j2, j3], cartesian.spec_mask_conv(fraction > TAU, ndim, True)
            )

    @pytest.mark.parametrize("ndim", [1, 2])
    def test_the_low_pass_filter_is_one_more_step(self, ndim: int) -> None:
        """X is the chain of the field through J - 1 downsamplings and Φ, an arm that of its
        modulus, each with one threshold, after Φ; the mask of Φ U_J is a new chain of one step
        from the invalid pixels of X."""
        x, invalid = (X2D, MASK_X2D) if ndim == 2 else (X1D, MASK_X1D)
        field, _ = common.spec_centre_data(x, ndim, invalid, False)
        low, maps = _lowpass(ndim, True, invalid), _maps(ndim, True, invalid, False)
        value, mask = _linear(field, invalid, ndim, False, 2, True)
        np.testing.assert_array_equal(low["X"], value)
        np.testing.assert_array_equal(low["mask_X"], mask)
        fraction = cartesian.spec_missing_fraction_cartesian(invalid, ndim, False, 2, True)
        np.testing.assert_array_equal(low["mask_X"], fraction > TAU)
        for j1 in range(3):
            value, mask = _linear(
                np.abs(maps["first"][j1]), maps["mask1"][j1], ndim, False, 2 - j1, True
            )
            np.testing.assert_array_equal(low["arms"][j1], value)
            np.testing.assert_array_equal(low["mask_arms"][j1], mask)
        fraction = cartesian.spec_smooth_cartesian(low["mask_X"].astype(float), ndim, False)
        np.testing.assert_array_equal(low["mask_lowpass_arm"], fraction > TAU)


# ---------------------------------------------------------------------- HEALPix

NSIDE = 4
XHP = np.random.default_rng(5).standard_normal((1, 2, 12 * NSIDE**2)) + 1.0
MASKHP = _mask((12 * NSIDE**2,), [(5,), (6,), (7,), (100,), (101,), (150,)])


class TestHealpix:
    def test_the_first_step_is_m_down_mask_and_the_second_differs(self) -> None:
        levels = healpix.spec_levels_healpix(NSIDE, None, 3, 2)
        down = [levels[0]["down"], levels[1]["down"]]
        y = XHP[:, 0]
        new, new_invalid = _linear_healpix(y, MASKHP, down[:1])
        one_zero: tuple[Any, Any] = healpix.spec_downsample_healpix(y, down[0], MASKHP)
        old, old_invalid = one_zero
        np.testing.assert_array_equal(new_invalid, old_invalid)
        np.testing.assert_array_equal(new, old)
        new, new_invalid = _linear_healpix(y, MASKHP, down)
        two_steps: tuple[Any, Any] = healpix.spec_downsample_healpix(old, down[1], old_invalid)
        old, old_invalid = two_steps
        both = ~new_invalid & ~old_invalid
        rtol, _ = ROUNDING["float64"]
        assert np.abs(new[..., both] - old[..., both]).max() > 1e3 * rtol * np.abs(old).max()

    def test_the_chain_is_the_product_of_its_steps(self) -> None:
        """f = M m and M ((1 - m) y) / (1 - f), with M the product of the decimations and of Φ,
        formed here; f stays in [0, 1], the weights being positive with rows of sum 1."""
        levels = healpix.spec_levels_healpix(NSIDE, None, 3, 2)
        smoothing = healpix.spec_smoothing_healpix(levels[2]["nside"], levels[2]["cell_ids"])
        steps = [levels[0]["down"], levels[1]["down"], smoothing]
        product = smoothing @ levels[1]["down"] @ levels[0]["down"]
        fraction = product @ MASKHP.astype(float)
        _close(healpix.spec_missing_fraction_healpix(MASKHP, steps), fraction)
        assert fraction.min() >= 0.0
        assert fraction.max() <= 1.0
        value, invalid = _linear_healpix(XHP[:, 0], MASKHP, steps)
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

    def test_with_a_mask_the_maps_follow_the_chains(self) -> None:
        """Levels 0 and 1 as 1.0.0; ``mask0`` from the fraction of the data, the layer masks its
        supports; X the chain through the decimations and Φ."""
        new = healpix.spec_maps_linear_healpix(XHP, NSIDE, None, 3, 2, MASKHP)
        old = healpix.spec_maps_healpix(XHP, NSIDE, None, 3, 2, MASKHP)
        levels = healpix.spec_levels_healpix(NSIDE, None, 3, 2)
        down = [levels[0]["down"], levels[1]["down"]]
        for j in (0, 1):
            np.testing.assert_array_equal(new["mask1"][j], old["mask1"][j])
            np.testing.assert_array_equal(new["first"][j], old["first"][j])
        for j in range(3):
            fraction = healpix.spec_missing_fraction_healpix(MASKHP, down[:j])
            np.testing.assert_array_equal(new["mask0"][j], fraction > TAU)
            np.testing.assert_array_equal(
                new["mask1"][j], healpix.spec_support_healpix(new["mask0"][j], levels[j]["conv"])
            )
        low = healpix.spec_maps_lowpass_linear_healpix(XHP, NSIDE, None, 3, 2, MASKHP)
        start = np.where(MASKHP, 0.0, XHP)
        value, mask = _linear_healpix(start, MASKHP, [*down, low["smoothing"]])
        np.testing.assert_array_equal(low["X"], value)
        np.testing.assert_array_equal(low["mask_X"], mask)


# ---------------------------------------------------------------------- the statistics, switched


def _switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """The oracle's statistics with their maps under M-DOWN-MASK2, as the integration will
    switch them: the maps of the wavelet terms and of the low-pass band, and the arm Φ U_J, a
    new chain of one step from the invalid pixels of X."""
    monkeypatch.setattr(cartesian, "spec_maps_cartesian", cartesian.spec_maps_linear_cartesian)
    monkeypatch.setattr(
        cartesian, "spec_maps_lowpass_cartesian", cartesian.spec_maps_lowpass_linear_cartesian
    )
    monkeypatch.setattr(
        cartesian,
        "spec_smooth_masked_cartesian",
        lambda x, invalid, ndim, pbc: _linear(x, invalid, ndim, pbc, 0, smooth=True),
    )
    monkeypatch.setattr(healpix, "spec_maps_healpix", healpix.spec_maps_linear_healpix)
    monkeypatch.setattr(
        healpix, "spec_maps_lowpass_healpix", healpix.spec_maps_lowpass_linear_healpix
    )


SCATTERING = ("S1", "S2", "S3", "S4")


class TestStatisticsSwitched:
    @pytest.mark.parametrize("ndim", [1, 2])
    def test_without_a_mask_nothing_changes(
        self, ndim: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        x, L = (X2D[..., :16, :16], 4) if ndim == 2 else (X1D, 2)  # noqa: N806
        old = cartesian.spec_statistics_lowpass_cartesian(x, ndim, 2, L, False)
        _switch(monkeypatch)
        new = cartesian.spec_statistics_lowpass_cartesian(x, ndim, 2, L, False)
        for family in SCATTERING:
            np.testing.assert_array_equal(new[family], old[family])

    def test_with_a_mask_in_2d(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Periodic 2D, J = 3: the terms that read levels 0 and 1 only, one step from a 0/1 mask,
        keep the values of 1.0.0 (S1 and S2 at j ≤ 1, S3 and S4 at j3 ≤ 1); terms of level 2 and
        of the low-pass band change, and stay finite where 1.0.0 computes them."""
        old = cartesian.spec_statistics_lowpass_cartesian(X2D, 2, 3, 4, True, MASK_X2D)
        _switch(monkeypatch)
        new = cartesian.spec_statistics_lowpass_cartesian(X2D, 2, 3, 4, True, MASK_X2D)
        _close(new["S1"][..., :2, :], old["S1"][..., :2, :])
        _close(new["S2"][..., :2, :], old["S2"][..., :2, :])
        _close(new["S3"][..., :2, :2, :, :], old["S3"][..., :2, :2, :, :])
        _close(new["S4"][..., :2, :2, :2, :, :, :], old["S4"][..., :2, :2, :2, :, :, :])
        rtol, _ = ROUNDING["float64"]
        for index in ((..., 2, slice(None)), (..., 3, 0)):
            a, b = new["S2"][index], old["S2"][index]
            computed = np.isfinite(b)
            assert computed.any()
            assert np.all(np.isfinite(a[computed]))
            assert np.abs(a[computed] - b[computed]).max() > 1e3 * rtol * np.abs(b[computed]).max()

    def test_with_a_mask_on_healpix(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Levels 0 and 1 as 1.0.0, to rounding; the low-pass scale of J = 3, two decimations
        and Φ under one threshold, changes."""
        old = healpix.spec_statistics_lowpass_healpix(XHP, NSIDE, None, 3, 2, MASKHP)
        _switch(monkeypatch)
        new = healpix.spec_statistics_lowpass_healpix(XHP, NSIDE, None, 3, 2, MASKHP)
        _close(new["S1"][..., :2, :], old["S1"][..., :2, :])
        _close(new["S2"][..., :2, :], old["S2"][..., :2, :])
        a, b = new["S2"][..., 3, 0], old["S2"][..., 3, 0]
        computed = np.isfinite(b)
        assert computed.any()
        assert np.all(np.isfinite(a[computed]))
        rtol, _ = ROUNDING["float64"]
        assert np.abs(a[computed] - b[computed]).max() > 1e3 * rtol * np.abs(b[computed]).max()
