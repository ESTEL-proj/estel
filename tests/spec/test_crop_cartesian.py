"""The oracle of the border crop of step 2, M-BORDER2 (``docs/maths_step2.md`` §6.13; register card
LF57, issue #158), for Cartesian data, 1D and 2D, and its independent check.

The independent check is the one the card names in "Done when":

- **The widths of the entry** ("Values"), 2D at 128² with J = 5 and L = 4: 2 px for W_j x at its
  level; for ψ ⋆ U_j2 at the level of j3, 3 px when j3 - j2 ≤ 1 and 2 px otherwise; 3 px for the
  common window of a level. With them, the fractions the study reports in its findings 1 and 3.
- **A 1D case derived by hand** from the taps of M-SMOOTH-1D and M-WAV-1D
  (``TestHandDerivation1D``, the derivation in its docstring).

Then the parts of the entry, each on the smallest data that shows it: the rectangle, the largest
fraction over the orientations, the window of a pair, a mask, an empty window (NaN), a periodic
axis. Comparisons of two float64 computations use ``[rounding.float64]`` of
``tests/tolerances.toml``, atol relative to the largest expected value.

A disagreement is a finding about the entry or the oracle: do not change the oracle or a test to
make them agree; report the case on the issue.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from estel._spec import cartesian, common
from estel._spec.cartesian import CROP_EPSILON_CARTESIAN as EPSILON
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-BORDER2")


def _close(actual: Any, expected: Any) -> None:
    """Equal to float64 rounding, ``[rounding.float64]`` of ``tests/tolerances.toml``, atol
    relative to the largest expected value; NaN at the same positions."""
    rtol, atol = ROUNDING["float64"]
    expected = np.asarray(expected)
    finite = np.abs(expected[~np.isnan(expected)])
    scale = float(finite.max()) if finite.size else 1.0
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * scale, equal_nan=True)


# ---------------------------------------------------------------------- the independent check, 2D

SIZE_2D, J_2D, L_2D = (128, 128), 5, 4
SECOND_LAYER = [(j2, j3) for j3 in range(J_2D) for j2 in range(j3 + 1)]


class TestWidthsOfTheEntry2D:
    """The widths of "Values" of M-BORDER2, reproduced at 128² with J = 5 and L = 4, without
    periodicity; and the fractions of the study's findings (issue #158)."""

    @pytest.mark.parametrize("j", range(J_2D), ids=lambda j: f"j={j}")
    def test_a_first_layer_map_is_cropped_by_2_pixels(self, j: int) -> None:
        actual = cartesian.spec_crop_width_cartesian(SIZE_2D, (j,), j, L_2D, False)
        assert actual == 2

    @pytest.mark.parametrize(
        ("j2", "j3"), SECOND_LAYER, ids=[f"j2={j2}-j3={j3}" for j2, j3 in SECOND_LAYER]
    )
    def test_a_second_layer_map_is_cropped_by_3_pixels_up_to_one_octave_and_2_beyond(
        self, j2: int, j3: int
    ) -> None:
        expected = 3 if j3 - j2 <= 1 else 2
        actual = cartesian.spec_crop_width_cartesian(SIZE_2D, (j2, j3), j3, L_2D, False)
        assert actual == expected

    @pytest.mark.parametrize("level", range(J_2D), ids=lambda d: f"level={d}")
    def test_the_common_window_of_a_level_is_cropped_by_3_pixels(self, level: int) -> None:
        actual = cartesian.spec_common_width_cartesian(SIZE_2D, level, L_2D, False)
        assert actual == 3

    @pytest.mark.parametrize(
        ("size", "history", "level", "where", "expected"),
        [
            # Finding 3: "the fraction at the centre of ψ ⋆ U₄ at j = 4 on 128²", 0.0377.
            ((128, 128), (4, 4), 4, (slice(3, 5), slice(3, 5)), 0.0377),
            # Finding 3: the corner of the ring 2 px from the side of ψ ⋆ U₀, 0.105.
            ((128, 128), (0, 0), 0, (2, 2), 0.105),
            # Finding 1: at 64², every pixel of the 4 x 4 level of j = 4, at least 27.5 %.
            ((64, 64), (4,), 4, (slice(None), slice(None)), 0.275),
        ],
        ids=["centre-of-the-coarsest-map", "corner-of-the-ring", "least-at-64-j=4"],
    )
    def test_the_fractions_of_the_study_come_out(
        self,
        size: tuple[int, int],
        history: tuple[int, ...],
        level: int,
        where: Any,
        expected: float,
    ) -> None:
        """The study gives these values to three digits: the smallest fraction of the samples
        named, rounded to three significant digits, is the study's."""
        fraction = cartesian.spec_padded_fraction_cartesian(size, history, level, L_2D, False)
        actual = float(np.min(fraction[where]))
        assert float(f"{actual:.3g}") == expected


# ---------------------------------------------------------------------- the independent check, 1D


def _hand_fractions_1d() -> dict[str, list[float]]:
    """The fractions at the start of the level, derived by hand (``TestHandDerivation1D``)."""
    p = np.abs(cartesian.spec_wavelets_1d(1)[0])  # |ψ[m]|, m = 0 … 4
    q = np.abs(cartesian.spec_smoothing_kernel_1d())  # |s[m]|, m = 0 … 5
    big_p, big_q = p.sum(), q.sum()
    a, b = (p[0] + p[1]) / big_p, p[0] / big_p
    g0 = (q[0] + q[1]) / big_q
    c = [(p[0] + p[1] + p[2] * g0) / big_p, (p[0] + p[1] * g0) / big_p, p[0] * g0 / big_p]
    h0 = (q[0] + q[1] + q[2] * a + q[3] * b) / big_q
    h1 = (q[0] * a + q[1] * b) / big_q
    return {
        "W0": [a, b],
        "V00": [
            (p[0] + p[1] + p[2] * a + p[3] * b) / big_p,
            (p[0] + p[1] * a + p[2] * b) / big_p,
            (p[0] * a + p[1] * b) / big_p,
            p[0] * b / big_p,
        ],
        "W1": c,
        "V01": [
            (p[0] + p[1] + p[2] * h0 + p[3] * h1) / big_p,
            (p[0] + p[1] * h0 + p[2] * h1) / big_p,
            (p[0] * h0 + p[1] * h1) / big_p,
            p[0] * h1 / big_p,
        ],
        "V11": [
            (p[0] + p[1] + p[2] * c[0] + p[3] * c[1] + p[4] * c[2]) / big_p,
            (p[0] + p[1] * c[0] + p[2] * c[1] + p[3] * c[2]) / big_p,
            (p[0] * c[0] + p[1] * c[1] + p[2] * c[2]) / big_p,
            (p[0] * c[1] + p[1] * c[2]) / big_p,
            p[0] * c[2] / big_p,
        ],
    }


HAND_CASES_1D = [
    # (name, history, level, the width derived by hand)
    ("W0", (0,), 0, 2),
    ("V00", (0, 0), 0, 3),
    ("W1", (1,), 1, 2),
    ("V01", (0, 1), 1, 2),
    ("V11", (1, 1), 1, 3),
]


class TestHandDerivation1D:
    """A 1D case derived by hand from the taps, 32 samples at level 0, without periodicity.

    **The taps.** p_m = |ψ[m]|, m = 0 … 4, the moduli of the kernel of M-WAV-1D: 0.10572, 0.23694,
    0.30053, 0.23694, 0.10572, P = Σ p_m = 0.98585 (|ψ[-m]| = |ψ[m]|: the kernel is Hermitian).
    q_m = |s[m]|, m = 0 … 5, the moduli of the kernel of M-SMOOTH-1D: 0.04879, 0.05638, 0.49241,
    0.49241, 0.05638, 0.04879, Q = Σ q_m = 1.19517.

    **The rules** (M-BORDER2, "The padded fraction"). A filtering reads, for the output n, the
    samples n - 2 … n + 2 on the taps 0 … 4 (M-CONV): f'[n] = Σ_m p_m f[n + m - 2] / P. A
    downsampling reads the samples 2n - 2 … 2n + 3 on the taps 0 … 5 (M-DOWN, OP-2): f'[n] = Σ_m
    q_m f[2n - 2 + m] / Q. A sample of the padding (index < 0 or ≥ N) counts 1; the field at
    level 0 counts 0.

    **W_0 x, level 0.** f[0] = (p0 + p1) / P = a = 0.3476 (taps 0 and 1 on the padding), f[1] = p0 /
    P = b = 0.1072, f[n] = 0 for 2 ≤ n ≤ 29, and the mirror at the other end, since p is
    symmetric. f[1] > ε = 0.05 and f[2] = 0, so the window starts at 2: **β = 2**.

    **ψ ⋆ U_0 at level 0** (the modulus leaves f unchanged): f[0] = (p0 + p1 + p2 a + p3 b) / P,
    f[1] = (p0 + p1 a + p2 b) / P, f[2] = (p0 a + p1 b) / P = 0.0631 > ε, f[3] = p0 b / P = 0.0115
    ≤ ε, then 0: **β = 3**.

    **W_1 x, level 1** (16 samples). One downsampling of 0: g[0] = (q0 + q1) / Q = 0.0880 (taps 0
    and 1 on the padding), g[n] = 0 inside, the mirror at the end (|s| is symmetric, and the last
    output reads two samples of the padding on taps 4 and 5). Then ψ: f[0] = (p0 + p1 + p2 g0) / P
    = 0.3744, f[1] = (p0 + p1 g0) / P = 0.1284 > ε, f[2] = p0 g0 / P = 0.0094 ≤ ε: **β = 2**.

    **ψ ⋆ D U_0 at level 1.** The fraction of W_0 x (a, b, 0, …) downsampled:
    h[0] = (q0 + q1 + q2 a + q3 b) / Q = 0.2754, h[1] = (q0 a + q1 b) / Q = 0.0192, h[n] = 0
    inside. Then ψ: f[0] = (p0 + p1 + p2 h0 + p3 h1) / P, f[1] = (p0 + p1 h0 + p2 h1) / P =
    0.1793 > ε, f[2] = (p0 h0 + p1 h1) / P = 0.0342 ≤ ε, f[3] = p0 h1 / P: **β = 2**.

    **ψ ⋆ U_1 at level 1.** From c = (0.3744, 0.1284, 0.0094), the fraction of W_1 x:
    f[0] = (p0 + p1 + p2 c0 + p3 c1 + p4 c2) / P, f[1] = (p0 + p1 c0 + p2 c1 + p3 c2) / P,
    f[2] = (p0 c0 + p1 c1 + p2 c2) / P = 0.0739 > ε, f[3] = (p0 c1 + p1 c2) / P = 0.0160 ≤ ε,
    f[4] = p0 c2 / P: **β = 3**.

    So in 1D: 2 px for W_j x, and for ψ ⋆ U_j2 at the level of j3, 3 px when j3 = j2 and 2 px
    when j3 - j2 = 1. With L = 2 the second kernel is conj(ψ), with the same moduli: nothing
    changes.
    """

    @pytest.mark.parametrize(
        ("name", "history", "level", "width"), HAND_CASES_1D, ids=[c[0] for c in HAND_CASES_1D]
    )
    def test_the_fraction_is_the_one_derived_by_hand(
        self, name: str, history: tuple[int, ...], level: int, width: int
    ) -> None:
        start = _hand_fractions_1d()[name]
        n = 32 // 2**level
        expected = np.zeros(n)
        expected[: len(start)] = start
        expected[n - len(start) :] = start[::-1]
        actual = cartesian.spec_padded_fraction_cartesian((32,), history, level, 1, False)
        _close(actual, expected)

    @pytest.mark.parametrize(
        ("name", "history", "level", "width"), HAND_CASES_1D, ids=[c[0] for c in HAND_CASES_1D]
    )
    @pytest.mark.parametrize("L", [1, 2], ids=["L=1", "L=2"])
    def test_the_width_is_the_one_derived_by_hand(
        self,
        name: str,
        history: tuple[int, ...],
        level: int,
        width: int,
        L: int,  # noqa: N803
    ) -> None:
        actual = cartesian.spec_crop_width_cartesian((32,), history, level, L, False)
        assert actual == width


class TestWidths1D:
    """The 1D widths at 128 samples with J = 5, which the entry leaves **[to verify]** and the
    pull request of the oracle reports: 2 px for W_j x; for ψ ⋆ U_j2 at the level of j3, 3 px
    when j3 = j2 and 2 px otherwise (in 2D, 3 px up to j3 - j2 = 1); 3 px for the common window.
    The cases j3 - j2 ≤ 1 at the finest levels are derived by hand in ``TestHandDerivation1D``;
    these widths were recomputed by the independent reviewer of the pull request."""

    @pytest.mark.parametrize("j", range(5), ids=lambda j: f"j={j}")
    def test_a_first_layer_map_is_cropped_by_2_pixels(self, j: int) -> None:
        assert cartesian.spec_crop_width_cartesian((128,), (j,), j, 1, False) == 2

    @pytest.mark.parametrize(
        ("j2", "j3"), SECOND_LAYER, ids=[f"j2={j2}-j3={j3}" for j2, j3 in SECOND_LAYER]
    )
    def test_a_second_layer_map_is_cropped_by_3_pixels_at_its_own_scale_and_2_beyond(
        self, j2: int, j3: int
    ) -> None:
        expected = 3 if j3 == j2 else 2
        assert cartesian.spec_crop_width_cartesian((128,), (j2, j3), j3, 1, False) == expected

    @pytest.mark.parametrize("level", range(5), ids=lambda d: f"level={d}")
    def test_the_common_window_of_a_level_is_cropped_by_3_pixels(self, level: int) -> None:
        assert cartesian.spec_common_width_cartesian((128,), level, 1, False) == 3


# ---------------------------------------------------------------------- the parts of the entry


class TestRectangle:
    """The window of a map is a rectangle: one width for every side and axis, the smallest with
    f ≤ ε on the whole rectangle; never reduced to fit the level."""

    @pytest.mark.parametrize(
        ("shape", "samples", "expected"),
        [
            ((8, 8), {}, 0),
            # One sample above ε, 1 from the top and 1 from the right side: the rectangle of
            # width 1 holds it, so the width is 2 on every side, though the other samples of its
            # row and column are 0.
            ((8, 8), {(1, 6): EPSILON + 0.01}, 2),
            # f = ε is kept: f ≤ ε.
            ((8, 8), {(0, 3): EPSILON}, 0),
            # Above ε at the centre: no rectangle with a sample passes; the window is empty.
            ((8, 8), {(3, 4): EPSILON + 0.01}, 4),
            # Not square: the rectangle is empty once 2β reaches the smaller size.
            ((4, 8), {(2, 1): EPSILON + 0.01}, 2),
            ((8,), {(0,): 1.0, (7,): EPSILON + 0.01}, 1),
            ((8,), {(2,): EPSILON + 0.01}, 3),
        ],
        ids=[
            "zero",
            "one-sample-crops-every-side",
            "equal-to-epsilon",
            "empty",
            "not-square",
            "1d",
            "1d-inside",
        ],
    )
    def test_the_width_is_the_smallest_rectangle_under_epsilon(
        self, shape: tuple[int, ...], samples: dict[tuple[int, ...], float], expected: int
    ) -> None:
        fraction = np.zeros(shape)
        for index, value in samples.items():
            fraction[index] = value
        assert cartesian.spec_rectangle_width_cartesian(fraction) == expected


class TestOrientations:
    """One fraction per map: the largest over all its orientation indices, sample by sample."""

    def test_a_first_layer_map_takes_the_largest_over_l(self) -> None:
        """W_1 x at level 1, 32 x 32: one downsampling, then ψ_l, for each l."""
        psi = cartesian.spec_wavelets_2d(L_2D)
        down = cartesian.spec_fraction_down_cartesian(np.zeros((32, 32)), False)
        per_orientation = np.stack(
            [cartesian.spec_fraction_conv_cartesian(down, psi[ell], False) for ell in range(L_2D)]
        )
        expected = per_orientation.max(axis=0)
        actual = cartesian.spec_padded_fraction_cartesian((32, 32), (1,), 1, L_2D, False)
        _close(actual, expected)
        # The largest matters: no single orientation reaches it everywhere.
        assert (per_orientation < expected - 1e-3).any(axis=(1, 2)).all()

    def test_a_second_layer_map_takes_the_largest_over_l2_and_l3(self) -> None:
        """ψ_l3 ⋆ D U_{0, l2} at level 1, 32 x 32: ψ_l2, the modulus, one downsampling, ψ_l3, for
        each (l2, l3)."""
        psi = cartesian.spec_wavelets_2d(L_2D)
        zero = np.zeros((32, 32))
        first = [cartesian.spec_fraction_conv_cartesian(zero, psi[l2], False) for l2 in range(L_2D)]
        down = [cartesian.spec_fraction_down_cartesian(f, False) for f in first]
        per_orientation = np.stack(
            [
                cartesian.spec_fraction_conv_cartesian(f, psi[l3], False)
                for f in down
                for l3 in range(L_2D)
            ]
        )
        expected = per_orientation.max(axis=0)
        actual = cartesian.spec_padded_fraction_cartesian((32, 32), (0, 1), 1, L_2D, False)
        _close(actual, expected)
        assert (per_orientation < expected - 1e-3).any(axis=(1, 2)).all()


class TestWindowAndMean:
    """A mean runs over the window of its map; a pair over the intersection, the larger width;
    with a mask, without the invalid samples; an empty window gives NaN."""

    @pytest.mark.parametrize(
        ("widths", "beta"),
        [((2,), 2), ((2, 3), 3), ((3, 2), 3), ((0,), 0)],
        ids=["one-map", "pair", "pair-reversed", "no-border"],
    )
    def test_the_window_is_the_intersection_of_the_rectangles(
        self, widths: tuple[int, ...], beta: int
    ) -> None:
        expected = np.zeros((8, 8), dtype=bool)
        expected[beta : 8 - beta, beta : 8 - beta] = True
        actual = cartesian.spec_crop_window_cartesian((8, 8), widths)
        np.testing.assert_array_equal(actual, expected)
        intersection = np.logical_and.reduce(
            [cartesian.spec_crop_window_cartesian((8, 8), (w,)) for w in widths]
        )
        np.testing.assert_array_equal(actual, intersection)

    def test_the_mean_runs_over_the_window(self) -> None:
        a = np.arange(2 * 64, dtype=np.float64).reshape(2, 8, 8)
        window = cartesian.spec_crop_window_cartesian((8, 8), (2, 3))
        actual = common.spec_window_mean(a, window)
        expected = a[:, 3:5, 3:5].mean(axis=(1, 2))
        _close(actual, expected)

    @pytest.mark.parametrize(
        ("invalid_samples", "expected_samples"),
        [
            (
                [(2, 2), (5, 3)],
                [
                    (2, 3),
                    (2, 4),
                    (2, 5),
                    (3, 2),
                    (3, 3),
                    (3, 4),
                    (3, 5),
                    (4, 2),
                    (4, 3),
                    (4, 4),
                    (4, 5),
                    (5, 2),
                    (5, 4),
                    (5, 5),
                ],
            ),
            # Invalid samples outside the rectangle change nothing.
            ([(0, 0), (1, 7)], [(r, c) for r in range(2, 6) for c in range(2, 6)]),
        ],
        ids=["inside", "outside"],
    )
    def test_the_invalid_samples_leave_the_window(
        self, invalid_samples: list[tuple[int, int]], expected_samples: list[tuple[int, int]]
    ) -> None:
        invalid = np.zeros((8, 8), dtype=bool)
        for index in invalid_samples:
            invalid[index] = True
        expected = np.zeros((8, 8), dtype=bool)
        for index in expected_samples:
            expected[index] = True
        window = cartesian.spec_crop_window_cartesian((8, 8), (2,), invalid)
        np.testing.assert_array_equal(window, expected)
        a = np.where(invalid, np.nan, np.arange(64, dtype=np.float64).reshape(8, 8))
        actual = common.spec_window_mean(a, window)
        _close(actual, np.mean([a[index] for index in expected_samples]))

    @pytest.mark.parametrize(
        ("shape", "widths", "invalid"),
        [
            ((8, 8), (4,), None),
            # Not reduced to fit the level (the reduction of OP-13 is removed).
            ((4,), (3,), None),
            ((8, 8), (2,), np.pad(np.ones((4, 4), dtype=bool), 2)),
        ],
        ids=["width-too-large", "not-reduced-1d", "masked-out"],
    )
    def test_an_empty_window_gives_nan(
        self, shape: tuple[int, ...], widths: tuple[int, ...], invalid: Any
    ) -> None:
        window = cartesian.spec_crop_window_cartesian(shape, widths, invalid)
        assert not window.any()
        a = np.ones((2, 3, *shape), dtype=np.complex128)
        actual = common.spec_window_mean(a, window)
        assert actual.shape == (2, 3)
        assert np.isnan(actual).all()

    @pytest.mark.parametrize(
        ("history", "level"),
        [((4,), 4), ((3, 4), 4), ((4, 4), 4)],
        ids=["W4", "V34", "V44"],
    )
    def test_the_coarsest_level_of_64_by_64_keeps_no_pixel(
        self, history: tuple[int, ...], level: int
    ) -> None:
        """Finding 1 of the study: at 64² with J = 5, no window keeps a pixel of the 4 x 4 level
        of j = 4, so its means are NaN."""
        width = cartesian.spec_crop_width_cartesian((64, 64), history, level, L_2D, False)
        window = cartesian.spec_crop_window_cartesian((4, 4), (width,))
        assert not window.any()


class TestPeriodic:
    """A periodic axis has no border: the padding reads samples of the level, and f stays 0."""

    @pytest.mark.parametrize(
        ("shape", "history", "level", "L"),
        [((32, 32), (0, 2), 2, 4), ((32, 32), (1,), 3, 4), ((32,), (1, 1), 1, 1)],
        ids=["2d-second-layer", "2d-first-layer-downsampled", "1d"],
    )
    def test_a_periodic_axis_has_no_border(
        self,
        shape: tuple[int, ...],
        history: tuple[int, ...],
        level: int,
        L: int,  # noqa: N803
    ) -> None:
        fraction = cartesian.spec_padded_fraction_cartesian(shape, history, level, L, True)
        assert not fraction.any()
        assert cartesian.spec_crop_width_cartesian(shape, history, level, L, True) == 0
        assert cartesian.spec_crop_width_cartesian(shape, history, level, L, False) > 0


class TestErrors:
    @pytest.mark.parametrize(
        ("shape", "history", "level", "match"),
        [
            ((16, 16), (2, 1), 2, "0 ≤ j2 ≤ j3"),
            ((16, 16), (0, 1, 2), 2, "0 ≤ j2 ≤ j3"),
            ((16, 16), (-1,), 0, "0 ≤ j2 ≤ j3"),
            ((16, 16), (0, 2), 1, "level ≥ its last scale"),
            ((4, 4, 4), (0,), 0, "1 or 2 spatial axes"),
            # The field above level 0 is the low-pass filter, which the entry does not count.
            ((16, 16), (), 2, "low-pass filter"),
        ],
        ids=["decreasing", "three-filterings", "negative", "level-below-scale", "3d", "low-pass"],
    )
    def test_a_wrong_history_is_refused(
        self, shape: tuple[int, ...], history: tuple[int, ...], level: int, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            cartesian.spec_padded_fraction_cartesian(shape, history, level, 1, False)

    def test_an_odd_size_cannot_be_downsampled(self) -> None:
        with pytest.raises(ValueError, match="odd sizes"):
            cartesian.spec_fraction_down_cartesian(np.zeros(5), False)
