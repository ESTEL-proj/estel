"""The oracle of the low-pass filter in every geometry and in S3 and S4, M-LOWPASS
(``docs/maths.md`` §1.15; register card LF6), centred as M-COV says, with its independent
check.

The independent check is the one the card names in "Done when", and M-LOWPASS in "Checked by":

- **S2[J] on periodic data** equals the variance of Φ x⁽ᴶ⁻¹⁾ computed apart here, from the
  centred field and the smoothing kernel, with ``np.roll`` (``TestComputedApart``): in 2D, in 1D
  and on a tensor product, whose low-pass block sits at level J_a - 1. The whole low-pass band of
  periodic data is computed apart the same way: X, U_J, the arms Φ D U_{j₁} and Φ U_J, then S1 to
  S4 at J as direct covariances.
- **x → x + c** leaves every low-pass term unchanged, masks and borders included, in
  every geometry (``TestShift``).
- **The counts of the entry** (``TestCounts``): plain 2D with J = 4 and L = 4, 17, 17, 177 and
  1,457 finite coefficients, 1,670 with ``mean`` and ``var``; a tensor product the product over
  its blocks; HEALPix; and the NaN at the other orientations of a filter at J.
- **Case F of M-LP** (``TestCaseF``): a block of size 12 with J = 3 has its low-pass filter, with
  no warning.

Then the parts the check takes from the oracle, tested apart: Φ with a mask
(``TestSmoothing``), the windows (``TestWindows``), every S1 to S4 at J against a
direct covariance of the oracle's maps over each pair's window, built here
(``TestDirectCovariance``), the wavelet terms unchanged from LF33, the tensor-product mixed scales,
the normalisation and the reductions. Comparisons of two float64 computations use
``[rounding.float64]`` of ``tests/tolerances.toml``, atol relative to the largest expected value.

A disagreement is a finding about the entry or the oracle: do not change the oracle or a test to
make them agree; report the case on the card's issue.
"""

from __future__ import annotations

import functools
import itertools
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel._spec import cartesian, common, healpix, tensor_prod
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-LOWPASS")
Bool = NDArray[np.bool_]
SCATTERING = ("S1", "S2", "S3", "S4")


def _close(actual: Any, expected: Any) -> None:
    """Equal to float64 rounding, ``[rounding.float64]`` of ``tests/tolerances.toml``, atol
    relative to the largest expected value; NaN at the same positions."""
    rtol, atol = ROUNDING["float64"]
    expected = np.asarray(expected)
    finite = np.abs(expected[~np.isnan(expected)])
    scale = float(finite.max()) if finite.size else 1.0
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * scale, equal_nan=True)


def _mask(shape: tuple[int, ...], pixels: list[tuple[int, ...]]) -> Bool:
    out = np.zeros(shape, dtype=bool)
    for pixel in pixels:
        out[pixel] = True
    return out


# ---------------------------------------------------------------------- the cases
#
# Small fields with a non-zero mean and two channels, so that the centring and the cross terms are
# checked: periodic and open, with and without a mask, in 2D and 1D, on tensor products and on
# HEALPix. The sizes keep a window at level J - 1 but where a test says otherwise.

RNG = np.random.default_rng(6)
X2D = RNG.standard_normal((1, 2, 16, 16)) + 1.5
X_LARGE_2D = RNG.standard_normal((1, 2, 32, 32)) + 1.5
X1D = RNG.standard_normal((1, 2, 64)) - 0.5
XTP = RNG.standard_normal((1, 2, 16, 16, 8)) + 0.5
XHP = RNG.standard_normal((1, 2, 12 * 16)) + 1.0
XHP_LARGE = RNG.standard_normal((1, 2, 12 * 64)) + 1.0


# Each mask holds a few scattered samples and a block of invalid samples large enough to survive the
# thresholded downsamplings down to level J - 1, so that X, its centring and the mask of Φ U_J are
# masked too: 4 x 4 in 2D, 8 samples in 1D, a 4 x 4 x 6 box on the tensor product of two scales,
# and on HEALPix one base face, 64 NESTED pixels (an 8 x 8 patch: a 4 x 4 patch does not survive
# the decimation and the Gaussian of level 1, whose radius is 3 of its pixels).
def _with_block(mask: Bool, block: tuple[slice, ...]) -> Bool:
    mask = mask.copy()
    mask[block] = True
    return mask


MASK_LARGE_2D = _with_block(
    _mask((32, 32), [(9, 10), (10, 10), (20, 14)]), (slice(20, 24), slice(4, 8))
)
MASK2D = _with_block(_mask((16, 16), [(4, 5), (5, 5)]), (slice(8, 12), slice(8, 12)))
MASK1D = _with_block(_mask((64,), [(20,), (41,)]), (slice(48, 56),))
MASKTP_BLOCK = _with_block(
    _mask((16, 16, 8), [(13, 2, 6)]), (slice(4, 8), slice(8, 12), slice(1, 7))
)
MASKHP = _with_block(_mask((12 * 64,), [(5,), (6,), (400,)]), (slice(64, 128),))
XHP_PARTIAL = RNG.standard_normal((1, 2, 128)) + 1.0
PARTIAL_CELLS = np.arange(128)  # two of the twelve faces at nside 8, NESTED indices

CASES: dict[str, dict[str, Any]] = {
    "2d-periodic": {"geometry": "cartesian", "x": X2D, "ndim": 2, "J": 2, "L": 4, "pbc": True},
    # Periodic with a mask: nothing is proved, so X is centred and S2, S3 corrected.
    "2d-periodic-mask": {
        "geometry": "cartesian",
        "x": X2D,
        "ndim": 2,
        "J": 2,
        "L": 4,
        "pbc": True,
        "invalid": MASK2D,
    },
    "2d-open": {"geometry": "cartesian", "x": X_LARGE_2D, "ndim": 2, "J": 2, "L": 4, "pbc": False},
    "2d-open-mask": {
        "geometry": "cartesian",
        "x": X_LARGE_2D,
        "ndim": 2,
        "J": 2,
        "L": 4,
        "pbc": False,
        "invalid": MASK_LARGE_2D,
    },
    "1d-periodic": {"geometry": "cartesian", "x": X1D, "ndim": 1, "J": 3, "L": 2, "pbc": True},
    "1d-open-mask": {
        "geometry": "cartesian",
        "x": X1D,
        "ndim": 1,
        "J": 3,
        "L": 2,
        "pbc": False,
        "invalid": MASK1D,
    },
    "tensor-prod-periodic": {
        "geometry": "tensor_prod",
        "x": XTP,
        "J": (1, 2),
        "L": (4, 2),
        "pbc": (True, True),
    },
    "tensor-prod-open": {
        "geometry": "tensor_prod",
        "x": XTP,
        "J": (2, 1),
        "L": (4, 2),
        "pbc": (False, True),
    },
    # J = (2, 2): the low-pass level of each block is 1, so masked downsamplings enter the low-pass
    # maps, and block 1 downsamples after block 0 has filtered, so the order of the entry shows;
    # the mixed scales smooth along one block what the other filtered. Block 0 open, so that the
    # windows have a border. L = 2 in both blocks, which halves the oracle's time; the other
    # tensor-product cases keep L = 4 in the 2D block.
    "tensor-prod-mask-two-scales": {
        "geometry": "tensor_prod",
        "x": XTP,
        "J": (2, 2),
        "L": (2, 2),
        "pbc": (False, True),
        "invalid": MASKTP_BLOCK,
    },
    "healpix-full-sky": {"geometry": "healpix", "x": XHP, "nside": 4, "J": 2, "L": 4},
    "healpix-partial-sky": {
        "geometry": "healpix",
        "x": XHP_PARTIAL,
        "nside": 8,
        "cell_ids": PARTIAL_CELLS,
        "J": 2,
        "L": 4,
    },
    "healpix-mask": {
        "geometry": "healpix",
        "x": XHP_LARGE,
        "nside": 8,
        "J": 2,
        "L": 4,
        "invalid": MASKHP,
    },
}
CASE_IDS = list(CASES)
# The periodic cases without mask, where no window is empty, for the counts.
PERIODIC = [
    name
    for name in CASE_IDS
    if "invalid" not in CASES[name] and np.all(CASES[name].get("pbc", True))
]


def _statistics(case: dict[str, Any], x: Any = None, standardize: bool = False) -> Any:
    """The statistics of a case with the low-pass terms, of ``x`` if given."""
    x = case["x"] if x is None else x
    invalid = case.get("invalid")
    if case["geometry"] == "cartesian":
        return cartesian.spec_statistics_lowpass_cartesian(
            x, case["ndim"], case["J"], case["L"], case["pbc"], invalid,
            standardize=standardize,
        )  # fmt: skip
    if case["geometry"] == "tensor_prod":
        return tensor_prod.spec_statistics_lowpass_tensor_prod(
            x, (2, 1), case["J"], case["L"], case["pbc"], "ST", invalid,
            standardize=standardize,
        )  # fmt: skip
    return healpix.spec_statistics_lowpass_healpix(
        x, case["nside"], case.get("cell_ids"), case["J"], case["L"], invalid,
        standardize=standardize,
    )  # fmt: skip


@functools.cache
def _statistics_of(name: str) -> Any:
    return _statistics(CASES[name])


# ---------------------------------------------------------------------- computed apart


def _kernel(ndim: int) -> Any:
    if ndim == 2:
        return cartesian.spec_smoothing_kernel_2d()
    return cartesian.spec_smoothing_kernel_1d()


def _smooth_apart(y: Any, axes: tuple[int, ...], stride: int) -> Any:
    """Σ_m s[m] y[stride n + m - 2] along ``axes``, periodic: a downsampling of M-DOWN
    (``stride`` 2) or Φ (``stride`` 1), written with ``np.roll`` apart from the oracle."""
    s = _kernel(len(axes))
    out = np.zeros(y.shape, dtype=np.result_type(y.dtype, np.float64))
    for m in np.ndindex(s.shape):
        out = out + s[m] * np.roll(y, [2 - mi for mi in m], axis=axes)
    index = [slice(None)] * y.ndim
    for axis in axes:
        index[axis] = slice(None, None, stride)
    return out[tuple(index)]


def _lowpass_apart(x: Any, axes_levels: list[tuple[tuple[int, ...], int]]) -> Any:
    """X = Φ x⁽ᴶ⁻¹⁾ of the centred field ``x``, periodic, apart from the oracle: along each group
    of ``axes`` (a block), its ``level`` downsamplings, then Φ, in that order."""
    y = x - x.mean(axis=tuple(a for axes, _ in axes_levels for a in axes), keepdims=True)
    for axes, level in axes_levels:
        for _ in range(level):
            y = _smooth_apart(y, axes, 2)
        y = _smooth_apart(y, axes, 1)
    return y


def _gaussian_apart(nside: int) -> Any:
    """Φ on the full sky of ``nside``, apart from the oracle: for each pixel, the Gaussian weights
    of the pixels within rho = 3 pixel sizes, sigma = rho / 2, normalised (M-LOWPASS, "HEALPix")."""
    theta, phi = healpix.spec_pixel_centres(nside)
    sin = np.sin(theta)
    points = np.stack([sin * np.cos(phi), sin * np.sin(phi), np.cos(theta)], -1)
    rho = 3 * np.sqrt(4 * np.pi / (12 * nside**2))
    gamma = np.arccos(np.clip(points @ points.T, -1, 1))
    weights = np.where(gamma <= rho, np.exp(-(gamma**2) / (2 * (rho / 2) ** 2)), 0.0)
    return weights / weights.sum(axis=1, keepdims=True)


def _direct_covariance(a: Any, b: Any, window: Bool) -> Any:
    """⟨(A - ⟨A⟩)(B - ⟨B⟩)*⟩ over the window, each map centred first; NaN when it is empty or has
    one sample (M-COV, "The window")."""
    a, b = np.broadcast_arrays(a, b)
    inside_a, inside_b = a[..., window], b[..., window]
    if inside_a.shape[-1] < 2:
        return np.full(inside_a.shape[:-1], np.nan)
    inside_a = inside_a - inside_a.mean(axis=-1, keepdims=True)
    inside_b = inside_b - inside_b.mean(axis=-1, keepdims=True)
    return (inside_a * np.conj(inside_b)).mean(axis=-1)


class TestComputedApart:
    """S2[J] on periodic data equals the variance of Φ x⁽ᴶ⁻¹⁾ computed here from the field and
    the smoothing kernel; on periodic 2D data, every low-pass term is computed apart."""

    @pytest.mark.parametrize(
        ("name", "axes_levels"),
        [
            ("2d-periodic", [((-2, -1), 1)]),
            ("1d-periodic", [((-1,), 2)]),
            ("tensor-prod-periodic", [((-3, -2), 0), ((-1,), 1)]),
        ],
        ids=["2d", "1d", "tensor-prod"],
    )
    def test_s2_at_j_is_the_variance_of_the_smoothed_field(
        self, name: str, axes_levels: list[tuple[tuple[int, ...], int]]
    ) -> None:
        lowpass = _lowpass_apart(CASES[name]["x"], axes_levels)
        n_spatial = sum(len(axes) for axes, _ in axes_levels)
        pixels = lowpass.reshape(*lowpass.shape[:2], -1)
        centred = pixels - pixels.mean(axis=-1, keepdims=True)
        covariance = np.einsum("bcn,bdn->bcd", centred, np.conj(centred)) / pixels.shape[-1]
        s2 = _statistics_of(name)["S2"]
        top = tuple(s2.shape[3 + k] - 1 for k in range(len(axes_levels)))
        actual = s2[(slice(None), slice(None), slice(None), *top, *(0,) * len(axes_levels))]
        upper = np.triu(np.ones(covariance.shape[1:], dtype=bool))
        _close(actual[:, upper], covariance[:, upper])
        assert lowpass.ndim - 2 == n_spatial  # every spatial axis smoothed

    def test_s2_at_j_on_the_full_sky_is_the_variance_of_the_smoothed_field(self) -> None:
        """HEALPix, nside 4 and J = 2: X = Φ D x, D the decimation of M-DOWN-HEALPIX (the oracle of
        1.0.0) and Φ the Gaussian of level 1 built here."""
        case = CASES["healpix-full-sky"]
        x = case["x"] - case["x"].mean(axis=-1, keepdims=True)
        down, _ = healpix.spec_decimation_healpix(4)
        lowpass = x @ down.T @ _gaussian_apart(2).T  # (Nb, Nc, Npix of level 1)
        centred = lowpass - lowpass.mean(axis=-1, keepdims=True)
        covariance = np.einsum("bcn,bdn->bcd", centred, centred) / centred.shape[-1]
        upper = np.triu(np.ones(covariance.shape[1:], dtype=bool))
        actual = _statistics_of("healpix-full-sky")["S2"][:, :, :, 2, 0]
        _close(actual[:, upper], covariance[:, upper])

    def test_every_low_pass_term_of_periodic_2d_data(self) -> None:
        """X, U_J = |X| (its mean is proved zero), the arms Φ D U_{j₁} and Φ U_J, computed
        apart; S1 to S4 at J are their means and direct covariances over every pixel."""
        case = CASES["2d-periodic"]
        x, J, L = case["x"], case["J"], case["L"]  # noqa: N806
        field = x - x.mean(axis=(-2, -1), keepdims=True)
        lowpass = _lowpass_apart(x, [((-2, -1), J - 1)])
        arms = {}
        level = field
        for j1 in range(J):
            _, modulus = cartesian.spec_first_layer(level, 2, L, True)  # M-W1, of 1.0.0
            for _ in range(j1, J - 1):
                modulus = _smooth_apart(modulus, (-2, -1), 2)
            arms[j1] = _smooth_apart(modulus, (-2, -1), 1)
            level = _smooth_apart(level, (-2, -1), 2)
        arms[J] = _smooth_apart(np.abs(lowpass), (-2, -1), 1)[:, :, None]
        everywhere = np.ones(lowpass.shape[-2:], dtype=bool)
        actual = _statistics_of("2d-periodic")
        for c in range(x.shape[1]):
            _close(actual["S1"][:, c, c, J, 0], np.abs(lowpass[:, c]).mean(axis=(-2, -1)))
            for j1 in range(J + 1):
                expected = _direct_covariance(
                    arms[j1][:, c], lowpass[:, c, None], everywhere
                )  # (Nb, l1)
                _close(actual["S3"][:, c, c, j1, J, : expected.shape[1], 0], expected)
                for j2 in range(j1, J + 1):
                    expected = _direct_covariance(
                        arms[j1][:, c, :, None], arms[j2][:, c, None, :], everywhere
                    )
                    o1, o2 = expected.shape[1:]
                    _close(actual["S4"][:, c, c, j1, j2, J, :o1, :o2, 0], expected)


# ---------------------------------------------------------------------- Φ with a mask


class TestSmoothing:
    """Φ is M-DOWN without the stride, and with a mask one step of M-DOWN-MASK without the
    stride: the invalid samples set to 0, divided by 1 - f, invalid where f > τ."""

    @pytest.mark.parametrize("ndim", [1, 2])
    def test_phi_is_the_downsampling_without_its_stride(self, ndim: int) -> None:
        y = RNG.standard_normal((2,) + (16,) * ndim)
        axes = tuple(range(-ndim, 0))
        _close(cartesian.spec_smooth_cartesian(y, ndim, True), _smooth_apart(y, axes, 1))
        _close(cartesian.spec_downsample_cartesian(y, ndim, True), _smooth_apart(y, axes, 2))

    def test_phi_pads_two_before_and_three_after(self) -> None:
        """Replicate padding: the first output reads y[0] twice before y[0 … 3], the last reads
        y[N-1] three times after y[N-3 … N-1]."""
        y = RNG.standard_normal(16)
        s = _kernel(1)
        out = cartesian.spec_smooth_cartesian(y, 1, False)
        padded = np.concatenate([[y[0]] * 2, y, [y[-1]] * 3])
        _close(out, [s @ padded[n : n + 6] for n in range(16)])

    @pytest.mark.parametrize("ndim", [1, 2])
    def test_with_a_mask_it_is_reweighted_and_thresholded(self, ndim: int) -> None:
        y = RNG.standard_normal((1,) + (16,) * ndim)
        invalid = np.zeros((16,) * ndim, dtype=bool)
        invalid[(5,) * ndim] = True
        invalid[(6,) * ndim] = True
        axes = tuple(range(-ndim, 0))
        fraction = _smooth_apart(invalid.astype(float), axes, 1)
        expected_invalid = fraction > (0.33 if ndim == 2 else 0.5)
        expected = _smooth_apart(np.where(invalid, 0.0, y), axes, 1) / (1 - fraction)
        actual, actual_invalid = cartesian.spec_smooth_masked_cartesian(y, invalid, ndim, True)
        np.testing.assert_array_equal(actual_invalid, expected_invalid)
        _close(actual[..., ~expected_invalid], expected[..., ~expected_invalid])
        assert not np.allclose(fraction[~expected_invalid], 0.0)  # the reweighting matters

    def test_along_a_block_with_a_mask_it_is_reweighted_and_thresholded(self) -> None:
        """Φ⁽¹⁾ along the 1D block of a 2D + 1D product, with a mask that varies along both
        blocks: the invalid samples set to 0, divided by 1 - f, f = Φ_1 m, invalid where
        f > 0.5 and 0 there."""
        y = RNG.standard_normal((1, 1, 4, 4, 16))
        invalid = np.zeros((4, 4, 16), dtype=bool)
        invalid[1, 2, 5:7] = True
        invalid[3, 0, 9] = True
        fraction = _smooth_apart(invalid.astype(float), (-1,), 1)
        expected_invalid = fraction > 0.5
        expected = _smooth_apart(np.where(invalid, 0.0, y), (-1,), 1) / (1 - fraction)
        actual, actual_invalid = tensor_prod.spec_smooth_masked_tensor_prod(
            y, invalid, (2, 1), 1, (True, True)
        )
        np.testing.assert_array_equal(actual_invalid, expected_invalid)
        _close(actual[..., ~expected_invalid], expected[..., ~expected_invalid])
        assert not actual[..., expected_invalid].any()

    def test_healpix_phi_is_the_gaussian_of_the_level(self) -> None:
        """Row n₀ of Φ: the Gaussian weights of the pixels within rho = 3 pixel sizes of n₀,
        sigma = rho / 2, normalised; computed apart from the pixel centres."""
        _close(healpix.spec_smoothing_healpix(4), _gaussian_apart(4))


# ---------------------------------------------------------------------- the masks of the maps


class TestMasks:
    """The masks of the low-pass maps, built here from the steps of 1.0.0 (M-DOWN-MASK, M-MASK
    and their HEALPix forms) and Φ's threshold: m⁽ᴶ⁻¹⁾ for X; for an arm Φ D U_{j₁}, the layer-1
    mask of j₁ brought to level J - 1 and thresholded; for Φ U_J, the mask of X. The direct check
    takes the windows of the maps from the oracle, so their masks are checked here."""

    @pytest.mark.parametrize("name", ["2d-periodic-mask", "2d-open-mask", "1d-open-mask"])
    def test_the_masks_of_cartesian_maps(self, name: str) -> None:
        case = CASES[name]
        ndim, J, L, pbc, invalid = (case[k] for k in ("ndim", "J", "L", "pbc", "invalid"))  # noqa: N806
        tau = 0.33 if ndim == 2 else 0.5

        def phi(m: Bool) -> Bool:
            out: Bool = cartesian.spec_smooth_cartesian(m.astype(float), ndim, pbc) > tau
            return out

        def down(m: Bool) -> Bool:
            out: Bool = cartesian.spec_downsample_masked(np.zeros(m.shape), m, ndim, pbc)[1]
            return out

        field = [invalid]
        for _ in range(1, J):
            field.append(down(field[-1]))
        centred, _ = common.spec_centre_data(case["x"], ndim, invalid, False)
        maps = cartesian.spec_maps_lowpass_cartesian(centred, ndim, J, L, pbc, invalid)
        np.testing.assert_array_equal(maps["mask_X"], phi(field[J - 1]))
        np.testing.assert_array_equal(maps["mask_lowpass_arm"], phi(phi(field[J - 1])))
        for j1 in range(J):
            m = cartesian.spec_mask_conv(field[j1], ndim, pbc)
            assert m is not None  # the case has a mask
            for _ in range(j1, J - 1):
                m = down(m)
            np.testing.assert_array_equal(maps["mask_arms"][j1], phi(m))
        # The masks matter: the block of invalid samples reaches X, Φ U_J and an arm.
        assert maps["mask_X"].any()
        assert maps["mask_lowpass_arm"].any()
        assert any(maps["mask_arms"][j1].any() for j1 in range(J))

    def test_the_masks_of_healpix_maps(self) -> None:
        case = CASES["healpix-mask"]
        J, invalid = case["J"], case["invalid"]  # noqa: N806
        levels = healpix.spec_levels_healpix(case["nside"], None, J)
        masks = healpix.spec_masks_healpix(levels, invalid)
        gaussian = _gaussian_apart(case["nside"] >> (J - 1))

        def phi(m: Bool) -> Bool:
            out: Bool = gaussian @ m.astype(float) > 0.33
            return out

        centred, _ = common.spec_centre_data(case["x"], 1, invalid, False)
        maps = healpix.spec_maps_lowpass_healpix(centred, case["nside"], None, J, 4, invalid)
        np.testing.assert_array_equal(maps["mask_X"], phi(masks["field"][J - 1]))
        np.testing.assert_array_equal(maps["mask_lowpass_arm"], phi(phi(masks["field"][J - 1])))
        for j1 in range(J):
            arm = masks["layer1"][j1] if j1 == J - 1 else masks["down1"][J - 1, j1]
            np.testing.assert_array_equal(maps["mask_arms"][j1], phi(arm))
        # The masks matter: the patch of invalid pixels reaches X, Φ U_J and an arm.
        assert maps["mask_X"].any()
        assert maps["mask_lowpass_arm"].any()
        assert any(maps["mask_arms"][j1].any() for j1 in range(J))

    def test_phi_on_a_partial_sky_is_renormalised_over_its_pixels(self) -> None:
        """OP-50: on a partial sky, the Gaussian weights of each pixel of level J - 1 over the
        available pixels of that level only, built here from their centres; it is the matrix
        with which the maps of the case are smoothed."""
        case = CASES["healpix-partial-sky"]
        coarse = np.unique(case["cell_ids"] // 4)  # level 1, nside 4
        theta, phi = healpix.spec_pixel_centres(4, coarse)
        sin = np.sin(theta)
        points = np.stack([sin * np.cos(phi), sin * np.sin(phi), np.cos(theta)], -1)
        rho = 3 * np.sqrt(4 * np.pi / (12 * 4**2))
        gamma = np.arccos(np.clip(points @ points.T, -1, 1))
        weights = np.where(gamma <= rho, np.exp(-(gamma**2) / (2 * (rho / 2) ** 2)), 0.0)
        expected = weights / weights.sum(axis=1, keepdims=True)
        _close(healpix.spec_smoothing_healpix(4, coarse), expected)
        maps = healpix.spec_maps_lowpass_healpix(case["x"], 8, case["cell_ids"], 2, 4)
        _close(maps["smoothing"], expected)
        down, _ = healpix.spec_decimation_healpix(8, case["cell_ids"])
        _close(maps["X"], case["x"] @ down.T @ expected.T)
        full = _gaussian_apart(4)[np.ix_(coarse, coarse)]
        assert not np.allclose(full, expected)  # the edge pixels lose weight, renormalised


# ---------------------------------------------------------------------- the windows


def _windows_without_mask(shape: tuple[int, ...], J: int, L: int, pbc: bool) -> dict[str, Any]:  # noqa: N803
    """The windows of the low-pass band of data without a mask, which do not read the maps."""
    masks = {"mask_X": None, "mask_lowpass_arm": None, "mask_arms": dict.fromkeys(range(J))}
    return cartesian.spec_windows_lowpass_cartesian(shape, J, L, pbc, masks)


class TestWindows:
    """The rule of M-LOWPASS, "Windows", against values written by hand: on a non-periodic axis, a
    map whose last filter is Φ loses β at the start and max(β, q) at the end, β its width of M-CROP
    without its Φ and q the number of times Φ was applied. (first, last + 1) of the samples kept on
    each axis of level J - 1."""

    @pytest.mark.parametrize(
        ("ndim", "L", "expected"),
        [
            (2, 4, {"X": (0, 7), 5: (0, 6), 0: (1, 7), 1: (1, 7), 2: (1, 7), 3: (2, 6), 4: (2, 6)}),
            (1, 2, {"X": (0, 7), 5: (0, 6), 0: (1, 7), 1: (1, 7), 2: (1, 7), 3: (1, 7), 4: (2, 6)}),
        ],
        ids=["2d", "1d"],
    )
    def test_every_map_of_the_band(
        self,
        ndim: int,
        L: int,  # noqa: N803
        expected: dict[Any, tuple[int, int]],
    ) -> None:
        """128 samples per axis, J = 5, level 4 of 8 samples: X loses 1 at the end and Φ U_J 2;
        the arms, β = 1 or 2 by M-CROP, keep their width on both sides. In 2D they keep 49, 36,
        then 36 (j₁ = 0 to 2) and 16 pixels (3 and 4); in 1D 7, 6, then 6 (0 to 3) and 4 (4)."""
        maps = _windows_without_mask((128,) * ndim, 5, L, False)["maps"]
        assert set(maps) == set(expected)
        for key, (start, stop) in expected.items():
            window = np.zeros((8,) * ndim, dtype=bool)
            window[(slice(start, stop),) * ndim] = True
            np.testing.assert_array_equal(maps[key], window, err_msg=str(key))

    def test_the_window_of_a_pair_is_the_intersection(self) -> None:
        """As above, in 1D: S1 and S2 read the window of X; S3[J; J] that of Φ U_J, inside it;
        S4[0, J; J] the samples 1 to 5, the start of the arm and the end of Φ U_J."""
        windows = _windows_without_mask((128,), 5, 2, False)
        kept = {
            "S1": windows["S1"],
            "S2": windows["S2"],
            "S3": windows["S3"][5],
            "S4": windows["S4"][0, 5],
        }
        assert {k: np.flatnonzero(w).tolist() for k, w in kept.items()} == {
            "S1": [0, 1, 2, 3, 4, 5, 6],
            "S2": [0, 1, 2, 3, 4, 5, 6],
            "S3": [0, 1, 2, 3, 4, 5],
            "S4": [1, 2, 3, 4, 5],
        }

    def test_a_periodic_axis_has_no_border(self) -> None:
        maps = _windows_without_mask((64, 64), 3, 4, True)["maps"]
        assert all(window.all() for window in maps.values())

    @pytest.mark.parametrize(
        ("pbc", "j2", "j3", "expected"),
        [
            ((False, False), None, (2, 2), ((0, 15), (0, 15))),
            ((False, False), None, (2, 0), ((0, 15), (2, 30))),
            ((False, False), None, (0, 2), ((2, 30), (0, 15))),
            ((False, False), (0, 0), (2, 2), ((1, 15), (1, 15))),
            ((False, False), (2, 0), (2, 2), ((0, 14), (1, 15))),
            ((False, False), (2, 2), (2, 2), ((0, 14), (0, 14))),
            ((False, True), (2, 0), (2, 0), ((0, 14), (0, 32))),
        ],
        ids=["X", "phi-psi", "psi-phi", "arm", "phi-twice-in-2d", "phi-twice", "periodic-1d"],
    )
    def test_each_block_has_its_own_widths_tensor_prod(
        self, pbc: tuple[bool, bool], j2: Any, j3: Any, expected: tuple[tuple[int, int], ...]
    ) -> None:
        """Blocks 32 x 32 and 32, J = (2, 2): 16 samples per axis at a block's low-pass scale, 32
        at its wavelet scale 0. Each block from its own history: Φ once, 1 at the end; Φ twice, 2;
        an arm's wavelet then Φ, β = 1 on both sides; a wavelet last, its width of M-CROP, 2 at
        scale 0; a periodic block, none."""
        window = tensor_prod.spec_map_window_lowpass_tensor_prod(
            (32, 32, 32), (2, 1), (2, 2), (4, 2), pbc, j2, j3, None
        )
        (start_2d, stop_2d), (start_1d, stop_1d) = expected
        kept = np.zeros(window.shape, dtype=bool)
        kept[start_2d:stop_2d, start_2d:stop_2d, start_1d:stop_1d] = True
        np.testing.assert_array_equal(window, kept)


# ---------------------------------------------------------------------- the direct covariance


def _expected_single(name: str) -> dict[str, Any]:
    """S1 to S4 at J of a 2D, 1D or HEALPix case from its maps and the windows of its maps, each
    pair's window built here as their intersection, X centred here unless proved."""
    case = CASES[name]
    invalid, J, L = case.get("invalid"), case["J"], case["L"]  # noqa: N806
    if case["geometry"] == "cartesian":
        ndim = case["ndim"]
        field, _ = common.spec_centre_data(case["x"], ndim, invalid, False)
        maps = cartesian.spec_maps_lowpass_cartesian(field, ndim, J, L, case["pbc"], invalid)
        windows = cartesian.spec_windows_lowpass_cartesian(
            case["x"].shape[2:], J, L, case["pbc"], maps
        )["maps"]
        proved = case["pbc"] and invalid is None

        def smooth(y: Any, m: Any) -> Any:
            return cartesian.spec_smooth_masked_cartesian(y, m, ndim, case["pbc"])[0]
    else:
        field, _ = common.spec_centre_data(case["x"], 1, invalid, False)
        maps = healpix.spec_maps_lowpass_healpix(
            field, case["nside"], case.get("cell_ids"), J, L, invalid
        )
        windows = healpix.spec_windows_lowpass_healpix(J, maps)["maps"]
        proved = False

        def smooth(y: Any, m: Any) -> Any:
            return healpix.spec_downsample_healpix(y, maps["smoothing"], m)[0]

    lowpass = maps["X"]
    own = windows["X"]
    if not proved:
        lowpass = lowpass - lowpass[..., own].mean(axis=-1)[(..., *(None,) * own.ndim)]
    arms = dict(maps["arms"])
    arms[J] = smooth(np.abs(lowpass), maps["mask_X"])[:, :, None]
    nb, nc = lowpass.shape[:2]
    out = {
        "S1": np.full((nb, nc, nc), np.nan, complex),
        "S2": np.full((nb, nc, nc), np.nan, complex),
        "S3": np.full((nb, nc, nc, J + 1, L), np.nan, complex),
        "S4": np.full((nb, nc, nc, J + 1, J + 1, L, L), np.nan, complex),
    }
    for c1, c2 in itertools.combinations_with_replacement(range(nc), 2):
        z1, z2 = lowpass[:, c1], lowpass[:, c2]
        if c1 == c2:
            first = np.abs(z1)
        else:
            with np.errstate(invalid="ignore"):
                r1 = z1 / np.sqrt(np.abs(z1) + common.S1_EPSILON)
                r2 = z2 / np.sqrt(np.abs(z2) + common.S1_EPSILON)
            first = r1 * np.conj(r2)
        # NaN over one sample or none, as S2 (M-COV, "The window").
        out["S1"][:, c1, c2] = first[..., own].mean(axis=-1) if own.sum() > 1 else np.nan
        out["S2"][:, c1, c2] = _direct_covariance(z1, z2, own)
        for a, b in {(c1, c2), (c2, c1)}:
            for j1 in range(J + 1):
                window = windows[j1] & own
                expected = _direct_covariance(arms[j1][:, a], lowpass[:, b, None], window)
                out["S3"][:, a, b, j1, : expected.shape[1]] = expected
                for j2 in range(j1, J + 1):
                    window = windows[j1] & windows[j2]
                    expected = _direct_covariance(
                        arms[j1][:, a, :, None], arms[j2][:, b, None, :], window
                    )
                    o1, o2 = expected.shape[1:]
                    out["S4"][:, a, b, j1, j2, :o1, :o2] = expected
    return out


SINGLE = [name for name in CASE_IDS if CASES[name]["geometry"] != "tensor_prod"]


class TestDirectCovariance:
    """Every S1 to S4 at J of 2D, 1D and HEALPix data against its direct formula: the maps and
    the windows of the maps from the oracle, each pair's window their intersection, built here,
    each map centred here apart from the oracle's correction."""

    @pytest.mark.parametrize("name", SINGLE)
    def test_each_low_pass_coefficient_is_the_direct_covariance(self, name: str) -> None:
        actual = _statistics_of(name)
        expected = _expected_single(name)
        J = CASES[name]["J"]  # noqa: N806
        _close(actual["S1"][:, :, :, J, 0], expected["S1"])
        _close(actual["S2"][:, :, :, J, 0], expected["S2"])
        _close(actual["S3"][:, :, :, :, J, :, 0], expected["S3"])
        _close(actual["S4"][:, :, :, :, :, J, :, :, 0], expected["S4"])
        assert np.isfinite(expected["S4"]).any()


def _expected_tensor_prod(name: str) -> dict[str, Any]:
    """Every S1 to S4 of a tensor-product case from its maps (the oracle's first and second
    layers) and the windows of its maps, each pair's window built here as their intersection, X
    centred here over its own window unless every block is periodic without mask."""
    case = CASES[name]
    invalid, J, L, pbc = case.get("invalid"), case["J"], case["L"], case["pbc"]  # noqa: N806
    field, _ = common.spec_centre_data(case["x"], 3, invalid, False)
    sets = tensor_prod.spec_index_sets_lowpass_tensor_prod(J, (True, True))
    proved = invalid is None and all(pbc)

    def window(j2: Any, j3: Any, mask: Any) -> Bool:
        return tensor_prod.spec_map_window_lowpass_tensor_prod(
            case["x"].shape[2:], (2, 1), J, L, pbc, j2, j3, mask
        )

    w, own, first_mask = {}, {}, {}
    for j in sets["all"]:
        w[j], first_mask[j] = tensor_prod.spec_first_layer_lowpass_tensor_prod(
            field, invalid, (2, 1), j, J, L, pbc
        )
        own[j] = window(None, j, first_mask[j])
        if j == tuple(J) and not proved:
            w[j] = w[j] - w[j][..., own[j]].mean(axis=-1)[(..., *(None,) * 3)]
    v, arm = {}, {}
    for j2, j3 in sets["S3"]:
        v[j2, j3], mask = tensor_prod.spec_second_layer_lowpass_tensor_prod(
            np.abs(w[j2]), first_mask[j2], (2, 1), j2, j3, J, L, pbc
        )
        arm[j2, j3] = window(j2, j3, mask)
    nb, nc = field.shape[:2]
    extended = [j + 1 for j in J]
    out = {
        "S1": np.full((nb, nc, nc, *extended, *L), np.nan, complex),
        "S2": np.full((nb, nc, nc, *extended, *L), np.nan, complex),
        "S3": np.full((nb, nc, nc, *extended, *extended, *L, *L), np.nan, complex),
        "S4": np.full((nb, nc, nc, *extended, *extended, *extended, *L, *L, *L), np.nan, complex),
    }
    for c1, c2 in itertools.combinations_with_replacement(range(nc), 2):
        for j in sets["all"]:
            z1, z2 = w[j][:, c1], w[j][:, c2]
            if c1 == c2:
                first = np.abs(z1)
            else:
                r1 = z1 / np.sqrt(np.abs(z1) + common.S1_EPSILON)
                r2 = z2 / np.sqrt(np.abs(z2) + common.S1_EPSILON)
                first = r1 * np.conj(r2)
            if own[j].sum() > 1:  # S1 is left out over one sample, as S2
                expected = first[..., own[j]].mean(axis=-1)  # never corrected
            else:
                expected = np.full(first.shape[: first.ndim - 3], np.nan)
            orientations = tuple(slice(n) for n in expected.shape[1:])
            out["S1"][(slice(None), c1, c2, *j, *orientations)] = expected
            expected = _direct_covariance(z1, z2, own[j])
            out["S2"][(slice(None), c1, c2, *j, *orientations)] = expected
        for a, b in {(c1, c2), (c2, c1)}:
            for j2, j3 in sets["S3"]:
                left = v[j2, j3][:, a]  # (Nb, *l2, *l3, *spatial)
                right = w[j3][:, b][:, None, None]  # (Nb, 1, 1, *l3, *spatial)
                expected = _direct_covariance(left, right, arm[j2, j3] & own[j3])
                index = (slice(None), a, b, *j2, *j3, *(slice(n) for n in expected.shape[1:]))
                out["S3"][index] = expected
            for j1, j2, j3 in sets["S4"]:
                left = v[j1, j3][:, a][:, :, :, None, None]  # (Nb, *l1, 1, 1, *l3, *spatial)
                right = v[j2, j3][:, b][:, None, None]  # (Nb, 1, 1, *l2, *l3, *spatial)
                expected = _direct_covariance(left, right, arm[j1, j3] & arm[j2, j3])
                index = (slice(None), a, b, *j1, *j2, *j3, *(slice(n) for n in expected.shape[1:]))
                out["S4"][index] = expected
    return out


class TestDirectCovarianceTensorProd:
    """Every S1 to S4 of a tensor product, the low-pass scales and the mixed ones included,
    against its direct formula over the window of its pair, built here. The terms of the arm Φ U_J
    are finite, so that its window, and its mask in the masked case, are checked."""

    @pytest.mark.parametrize("name", ["tensor-prod-open", "tensor-prod-mask-two-scales"])
    def test_each_coefficient_is_the_direct_covariance(self, name: str) -> None:
        actual = _statistics_of(name)
        expected = _expected_tensor_prod(name)
        for family in SCATTERING:
            _close(actual[family], expected[family])
        # S3[J; J] and S4[J, J; J], orientation 0 in every block.
        top = tuple(CASES[name]["J"])
        everywhere = (slice(None),) * 3
        assert np.isfinite(actual["S3"][(*everywhere, *top * 2, *(0,) * 4)]).all()
        assert np.isfinite(actual["S4"][(*everywhere, *top * 3, *(0,) * 6)]).all()


class TestOnePixel:
    """S1 and S2, which share the window of their map, are left out together (NaN) when it has one
    pixel, whatever the last filter of the map: X, a wavelet map or a mixed scale (M-COV, "The
    window")."""

    def test_s1_at_j_on_cartesian_data(self) -> None:
        """1D, open, 8 samples, J = 3: X has 2 samples at level 2 and loses the last; W_0 x keeps
        4 of its 8."""
        x = RNG.standard_normal((1, 2, 8))
        window = _windows_without_mask((8,), 3, 2, False)["S1"]
        assert window.sum() == 1, "precondition of the case"
        stats = cartesian.spec_statistics_lowpass_cartesian(x, 1, 3, 2, False)
        assert np.isnan(stats["S1"][:, :, :, 3]).all()
        assert np.isnan(stats["S2"][:, :, :, 3]).all()
        assert np.isfinite(stats["S1"][:, 0, :, 0]).all()

    def test_s1_at_j_on_healpix_data(self) -> None:
        """The 4 children of one pixel of nside 1, J = 2: level 1 has one pixel, so S1 and S2 are
        left out at J and at the wavelet scale 1; level 0 has four."""
        x = RNG.standard_normal((1, 2, 4))
        stats = healpix.spec_statistics_lowpass_healpix(x, 2, np.arange(4), 2, 4)
        for family in ("S1", "S2"):
            assert np.isnan(stats[family][:, :, :, 1:]).all()
            assert np.isfinite(stats[family][:, 0, :, 0]).all()

    def test_s1_with_the_low_pass_filter_in_every_block(self) -> None:
        """Blocks 1 x 1, periodic, and 8, open, J = (1, 3): X has 2 samples at level 2 of block 1
        and loses the last. The scale (1, 0), Φ then a wavelet, keeps 4 of its 8."""
        x = RNG.standard_normal((1, 2, 1, 1, 8))
        J, L, pbc = (1, 3), (4, 2), (True, False)  # noqa: N806
        window = tensor_prod.spec_map_window_lowpass_tensor_prod(
            (1, 1, 8), (2, 1), J, L, pbc, None, J, None
        )
        assert window.sum() == 1, "precondition of the case"
        stats = tensor_prod.spec_statistics_lowpass_tensor_prod(x, (2, 1), J, L, pbc, "ST")
        assert np.isnan(stats["S1"][:, :, :, 1, 3]).all()
        assert np.isnan(stats["S2"][:, :, :, 1, 3]).all()
        assert np.isfinite(stats["S1"][:, 0, :, 1, 0, 0]).all()

    def test_a_mixed_scale_over_one_sample_is_left_out(self) -> None:
        """Blocks 2 x 2 and 5, open, J = (1, 1): at the scale (1, 0), the low-pass filter then a
        wavelet, the map has one sample in its window. It is a wavelet map, not centred, whose
        modulus is not 0: its S1 is left out all the same, with its S2, raw and normalised. At the
        scale (1, 1) the window has four samples, and both are finite."""
        x = RNG.standard_normal((1, 2, 2, 2, 5))
        J, L, pbc = (1, 1), (4, 2), (False, False)  # noqa: N806
        upper = np.triu(np.ones((2, 2), dtype=bool))  # S1 and S2 hold the pairs c1 ≤ c2
        field, _ = common.spec_centre_data(x, 3, None, False)
        w, _ = tensor_prod.spec_first_layer_lowpass_tensor_prod(
            field, None, (2, 1), (1, 0), J, L, pbc
        )
        window = tensor_prod.spec_map_window_lowpass_tensor_prod(
            (2, 2, 5), (2, 1), J, L, pbc, None, (1, 0), None
        )
        assert window.sum() == 1, "precondition of the case"
        stats = tensor_prod.spec_statistics_lowpass_tensor_prod(
            x, (2, 1), J, L, pbc, "ST", standardize=False
        )
        assert (np.abs(w[..., window]) > 0).all()
        reference = common.spec_reference(stats)
        normalized = tensor_prod.spec_normalize_lowpass_tensor_prod(stats, reference, J)
        for values in (stats, normalized):
            for family in ("S1", "S2"):
                assert np.isnan(values[family][:, :, :, 1, 0]).all()
                assert np.isfinite(values[family][:, upper, 1, 1, 0, 0]).all()

    @pytest.mark.parametrize(
        ("size_1d", "periodic_1d"), [(5, False), (1, True)], ids=["open", "one-periodic-sample"]
    )
    def test_a_wavelet_scale_over_one_sample_is_left_out(
        self, size_1d: int, periodic_1d: bool
    ) -> None:
        """Blocks 5 x 5, open, and 5, open, or one periodic sample, J = (1, 1), no low-pass filter:
        the only scale, a wavelet in every block, has one sample in its window."""
        x = RNG.standard_normal((1, 2, 5, 5, size_1d))
        J, L, pbc = (1, 1), (4, 2), (False, periodic_1d)  # noqa: N806
        window = tensor_prod.spec_map_window_lowpass_tensor_prod(
            x.shape[2:], (2, 1), J, L, pbc, None, (0, 0), None
        )
        assert window.sum() == 1, "precondition of the case"
        stats = tensor_prod.spec_statistics_lowpass_tensor_prod(
            x, (2, 1), J, L, pbc, None, standardize=False
        )
        assert np.isnan(stats["S1"]).all()
        assert np.isnan(stats["S2"]).all()


# ---------------------------------------------------------------------- shift and LF33


class TestShift:
    """x → x + c leaves every statistic but ``mean`` unchanged, low-pass terms included, masks
    and borders included, in every geometry. On the cases with a mask or a border: on periodic
    data without mask the low-pass terms are computed apart (``TestComputedApart``), which this
    adds nothing to."""

    @pytest.mark.parametrize("name", [name for name in CASE_IDS if name not in PERIODIC])
    def test_a_constant_changes_no_low_pass_term(self, name: str) -> None:
        case = CASES[name]
        before = _statistics_of(name)
        after = _statistics(case, case["x"] + 4.75)
        for family in ("var", *SCATTERING):
            _close(after[family], before[family])


class TestWaveletTermsKept:
    """The wavelet terms keep the values of LF33's centred oracle (M-LOWPASS, "Changes values?"). On
    tensor products only: there the low-pass oracle computes every scale itself, in the order of
    M-MASK-TENSORPROD, while on 2D, 1D and HEALPix data it copies LF33's output by construction."""

    @pytest.mark.parametrize(
        "name", [name for name in CASE_IDS if CASES[name]["geometry"] == "tensor_prod"]
    )
    def test_the_wavelet_terms_are_those_of_lf33(self, name: str) -> None:
        case = CASES[name]
        actual = _statistics_of(name)
        old = tensor_prod.spec_statistics_centred_tensor_prod(
            case["x"], (2, 1), case["J"], case["L"], case["pbc"], (False, False),
            case.get("invalid"), standardize=False,
        )  # fmt: skip
        wavelet = tuple(slice(j) for j in case["J"])
        parts = {"S1": wavelet, "S2": wavelet, "S3": wavelet * 2, "S4": wavelet * 3}
        for family, scales in parts.items():
            _close(actual[family][(slice(None),) * 3 + scales], old[family])
        _close(actual["mean"], old["mean"])
        _close(actual["var"], old["var"])


# ---------------------------------------------------------------------- counts and case F


def _counts(scales: tuple[int, ...], orientations: tuple[int, ...]) -> dict[str, int]:
    """The counts of M-LOWPASS per channel pair, as the entry writes them: the product over the
    blocks of n_S1 = n_S2 = JL + 1, n_S3 = L² J(J+1)/2 + JL + 1 and
    n_S4 = L³ J(J+1)(J+2)/6 + L² J(J+1)/2 + JL + 1, each with the J and L of its block."""
    out = {family: 1 for family in SCATTERING}
    for j, ell in zip(scales, orientations, strict=True):
        n1 = j * ell + 1
        n3 = ell**2 * j * (j + 1) // 2 + j * ell + 1
        n4 = ell**3 * j * (j + 1) * (j + 2) // 6 + ell**2 * j * (j + 1) // 2 + j * ell + 1
        out["S1"], out["S2"], out["S3"], out["S4"] = (
            out["S1"] * n1, out["S2"] * n1, out["S3"] * n3, out["S4"] * n4,
        )  # fmt: skip
    return out


def _finite(stats: Any, c1: int = 0, c2: int = 0) -> dict[str, int]:
    return {family: int(np.isfinite(stats[family][0, c1, c2]).sum()) for family in SCATTERING}


class TestCounts:
    """The counts of the entry, and where the scale J stores its one orientation."""

    def test_plain_2d_with_j_4_and_l_4(self) -> None:
        # 24 x 24, the smallest periodic size ESTEL accepts at J = 4: at 16 x 16 level 3 has 2
        # samples per axis, where every covariance at J is 0 whatever the data (M-LOWPASS).
        x = RNG.standard_normal((1, 1, 24, 24))
        stats = cartesian.spec_statistics_lowpass_cartesian(x, 2, 4, 4, True)
        assert _finite(stats) == {"S1": 17, "S2": 17, "S3": 177, "S4": 1457}
        assert common.spec_flatten(stats).size == 1670

    @pytest.mark.parametrize("name", PERIODIC)
    def test_every_periodic_case_has_the_counts_of_the_entry(self, name: str) -> None:
        """Periodic data without mask, where no window is empty; with a mask or a border some
        windows are empty at these sizes, the masks being checked in ``TestMasks``."""
        case = CASES[name]
        J = tuple(case["J"]) if case["geometry"] == "tensor_prod" else (case["J"],)  # noqa: N806
        L = tuple(case["L"]) if case["geometry"] == "tensor_prod" else (case["L"],)  # noqa: N806
        expected = _counts(J, L)
        stats = _statistics_of(name)
        assert _finite(stats, 0, 0) == expected
        assert _finite(stats, 0, 1) == expected  # the cross terms, S1 to S4

    def test_a_filter_at_j_has_orientation_0_only(self) -> None:
        stats = _statistics_of("2d-periodic")
        upper = np.triu(np.ones((2, 2), dtype=bool))  # S1 and S2 hold the pairs c1 ≤ c2
        assert np.isfinite(stats["S1"][:, upper, 2, 0]).all()
        assert np.isnan(stats["S1"][..., 2, 1:]).all()
        # S3[c1, c2, j2, j3, l2, l3]: at j2 = J only l2 = 0, at j3 = J only l3 = 0.
        assert np.isnan(stats["S3"][:, :, :, 2, :, 1:, :]).all()
        assert np.isnan(stats["S3"][:, :, :, :, 2, :, 1:]).all()
        assert np.isfinite(stats["S3"][:, :, :, 2, 2, 0, 0]).all()


class TestCaseF:
    """Case F of M-LP: a block of size 12 with J = 3, whose low-pass filter 1.0.0 dropped with a
    warning (OP-34). Its level J_a - 1 = 2 needs sizes divisible by 4 only."""

    def test_a_block_of_size_12_has_its_low_pass_filter(self) -> None:
        """With ``lowpass="ST"`` every block has its low-pass filter (M-LOWPASS), where 1.0.0's rule
        drops block 1's (``spec_lowpass_tensor_prod``, OP-34)."""
        x = RNG.standard_normal((1, 1, 8, 8, 12))
        assert tensor_prod.spec_lowpass_tensor_prod((2, 1), (8, 8, 12), (1, 3)) == [True, False]
        assert tensor_prod.spec_lowpass_flags_tensor_prod((2, 1), "ST") == [True, True]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            stats = tensor_prod.spec_statistics_lowpass_tensor_prod(
                x, (2, 1), (1, 3), (4, 2), (True, True), "ST"
            )
        assert stats["S1"].shape == (1, 1, 1, 2, 4, 4, 2)
        assert _finite(stats) == _counts((1, 3), (4, 2))

    def test_without_low_pass_filter_no_block_has_one(self) -> None:
        assert tensor_prod.spec_lowpass_flags_tensor_prod((2, 1), None) == [False, False]
        with pytest.raises(ValueError, match="lowpass"):
            tensor_prod.spec_lowpass_flags_tensor_prod((2, 1), "PS")

    def test_without_low_pass_filter_the_statistics_are_those_of_lf33(self) -> None:
        """``lowpass=None``: no scale J in any block, so the statistics are LF33's without
        low-pass filter, and their normalisation that of 1.0.0."""
        case = CASES["tensor-prod-periodic"]
        x, J, L, pbc = (case[k] for k in ("x", "J", "L", "pbc"))  # noqa: N806
        actual = tensor_prod.spec_statistics_lowpass_tensor_prod(
            x, (2, 1), J, L, pbc, None, standardize=False
        )
        expected = tensor_prod.spec_statistics_centred_tensor_prod(
            x, (2, 1), J, L, pbc, (False, False), standardize=False
        )
        for family in ("mean", "var", *SCATTERING):
            assert actual[family].shape == expected[family].shape
            _close(actual[family], expected[family])
        reference = common.spec_reference(expected)
        normalized = tensor_prod.spec_normalize_lowpass_tensor_prod(actual, reference, J, None)
        expected = tensor_prod.spec_normalize_tensor_prod(expected, reference, J)
        for family in ("var", *SCATTERING):
            _close(normalized[family], expected[family])


# ---------------------------------------------------------------------- tensor products


def _phi_apart(y: Any, ndim: int, pbc: bool) -> Any:
    """Φ along the last ``ndim`` axes, apart from the oracle: Σ_m s[m] ỹ[n + m], ỹ padded by 2
    before and 3 after, circular or replicate (M-LOWPASS, "Realisation")."""
    s = _kernel(ndim)
    widths = [(0, 0)] * (y.ndim - ndim) + [(2, 3)] * ndim
    padded = np.pad(y, widths, mode="wrap" if pbc else "edge")
    spatial = y.shape[y.ndim - ndim :]
    out = np.zeros(y.shape, dtype=np.result_type(y.dtype, np.float64))
    for m in np.ndindex(s.shape):
        window: tuple[Any, ...] = (..., *(slice(m[i], m[i] + spatial[i]) for i in range(ndim)))
        out = out + s[m] * padded[window]
    return out


def _filter_apart(y: Any, mask: Bool, a: int, wavelet: bool, case: dict[str, Any]) -> Any:
    """The filter of block a with its mask, in the steps of M-MASK-TENSORPROD and M-LOWPASS: the
    wavelets with Δ_a (the oracle of LF8), or Φ⁽ᵃ⁾ as a step of M-DOWN-MASK without the stride,
    written here."""
    blocks, pbc = (2, 1), case["pbc"]
    if wavelet:
        y = tensor_prod._block_wavelets(y, blocks, a, case["L"], pbc)
        return y, tensor_prod.spec_mask_conv_tensor_prod(mask, blocks, a, pbc)

    def phi(z: Any) -> Any:
        return tensor_prod.spec_along_block_tensor_prod(
            z, blocks, a, lambda w: _phi_apart(w, blocks[a], pbc[a])
        )

    fraction = phi(mask.astype(float))
    invalid = fraction > (0.33 if blocks[a] == 2 else 0.5)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(invalid, 0.0, phi(np.where(mask, 0.0, y)) / (1.0 - fraction))
    return np.expand_dims(y, y.ndim - 3), invalid


def _layers_apart(case: dict[str, Any]) -> tuple[dict[Any, Any], dict[Any, Any]]:
    """The first layer and the arms of a masked tensor-product case, with their masks, built
    here in the order of M-MASK-TENSORPROD: block 0 first; along each block, its downsamplings
    (M-DOWN-MASK, the oracle of LF8) to the level of the scale (J_a - 1 at the low-pass scale),
    then its filter; the arms from the moduli of the first layer."""
    J, pbc, invalid = case["J"], case["pbc"], case["invalid"]  # noqa: N806
    field, _ = common.spec_centre_data(case["x"], 3, invalid, False)
    sets = tensor_prod.spec_index_sets_lowpass_tensor_prod(J, (True, True))

    def level(j_a: int, top: int) -> int:
        return min(j_a, top - 1)

    first: dict[Any, Any] = {}
    for j in sets["all"]:
        y, mask = field, invalid
        for a in range(2):
            for _ in range(level(j[a], J[a])):
                y, mask = tensor_prod.spec_downsample_masked_tensor_prod(y, mask, (2, 1), a, pbc)
            y, mask = _filter_apart(y, mask, a, j[a] < J[a], case)
        first[j] = (y, mask)
    second: dict[Any, Any] = {}
    for j2, j3 in sets["S3"]:
        y, mask = np.abs(first[j2][0]), first[j2][1]
        for a in range(2):
            for _ in range(level(j3[a], J[a]) - level(j2[a], J[a])):
                y, mask = tensor_prod.spec_downsample_masked_tensor_prod(y, mask, (2, 1), a, pbc)
            y, mask = _filter_apart(y, mask, a, j3[a] < J[a], case)
        second[j2, j3] = (y, mask)
    return first, second


class TestMaskedTensorProd:
    """A masked tensor product whose low-pass maps go through masked downsamplings
    (``tensor-prod-mask-two-scales``, J = (2, 2), a block of invalid samples): every map of the
    oracle's layers, and its mask, against the same map built here in the order of
    M-MASK-TENSORPROD. Since the masked steps do not commute, a wrong order of the blocks or of
    the downsamplings and the filters changes these maps."""

    def test_the_layers_follow_the_order_of_the_entry(self) -> None:
        case = CASES["tensor-prod-mask-two-scales"]
        J, L, pbc, invalid = case["J"], case["L"], case["pbc"], case["invalid"]  # noqa: N806
        field, _ = common.spec_centre_data(case["x"], 3, invalid, False)
        first, second = _layers_apart(case)
        for j, (expected, expected_mask) in first.items():
            actual, mask = tensor_prod.spec_first_layer_lowpass_tensor_prod(
                field, invalid, (2, 1), j, J, L, pbc
            )
            np.testing.assert_array_equal(mask, expected_mask)
            _close(actual, expected)
        for (j2, j3), (expected, expected_mask) in second.items():
            actual, mask = tensor_prod.spec_second_layer_lowpass_tensor_prod(
                np.abs(first[j2][0]), first[j2][1], (2, 1), j2, j3, J, L, pbc
            )
            np.testing.assert_array_equal(mask, expected_mask)
            _close(actual, expected)
        assert first[tuple(J)][1].any()  # the mask reaches X


class TestTensorProd:
    """The low-pass filter of a block at level J_a - 1, the mixed scales, and what is centred."""

    def test_the_low_pass_block_is_at_level_j_minus_1(self) -> None:
        y, _ = tensor_prod.spec_first_layer_lowpass_tensor_prod(
            XTP, None, (2, 1), (2, 1), (2, 1), (4, 2), (True, True)
        )
        assert y.shape == (1, 2, 1, 1, 8, 8, 8)
        expected = _lowpass_apart(XTP, [((-3, -2), 1), ((-1,), 0)])
        centred = XTP - XTP.mean(axis=(-3, -2, -1), keepdims=True)
        y_centred, _ = tensor_prod.spec_first_layer_lowpass_tensor_prod(
            centred, None, (2, 1), (2, 1), (2, 1), (4, 2), (True, True)
        )
        _close(y_centred[:, :, 0, 0], expected)

    def test_a_mixed_scale_smooths_the_complex_result_of_the_earlier_blocks(self) -> None:
        """Scale (0, 1) of J = (1, 1): ψ along block 0 at level 0, then Φ along block 1 at its
        level 0, part by part: the same as Φ of the real and imaginary parts."""
        y, _ = tensor_prod.spec_first_layer_lowpass_tensor_prod(
            XTP, None, (2, 1), (0, 1), (1, 1), (4, 2), (True, True)
        )
        psi = tensor_prod.spec_wavelet_transform_tensor_prod(
            XTP, (2, 1), (4, 2), (True, True), (True, False)
        )
        expected = _smooth_apart(psi.real, (-1,), 1) + 1j * _smooth_apart(psi.imag, (-1,), 1)
        _close(y, expected)

    def test_an_arm_of_the_low_pass_map_is_never_proved(self) -> None:
        proved = tensor_prod.spec_proved_zero_lowpass_tensor_prod
        assert proved((False, False), (True, True), False, True)  # Φ x, periodic
        assert not proved((False, False), (True, True), False, False)  # Φ D U
        assert proved((True, False), (True, False), False, False)  # a periodic wavelet block
        assert not proved((False, False), (True, True), True, True)  # a mask

    def test_the_masked_mixed_scale_is_not_centred(self) -> None:
        """``tensor-prod-mask-two-scales``, scale (0, 2): a wavelet in block 0 and the low-pass
        filter in block 1, a wavelet map: S1 = ⟨|W|⟩ over its own window, not centred."""
        case = CASES["tensor-prod-mask-two-scales"]
        J, L, pbc = case["J"], case["L"], case["pbc"]  # noqa: N806
        field, _ = common.spec_centre_data(case["x"], 3, case["invalid"], False)
        w, mask = tensor_prod.spec_first_layer_lowpass_tensor_prod(
            field, case["invalid"], (2, 1), (0, 2), J, L, pbc
        )
        window = tensor_prod.spec_map_window_lowpass_tensor_prod(
            (16, 16, 8), (2, 1), J, L, pbc, None, (0, 2), mask
        )
        expected = np.abs(w)[..., window].mean(axis=-1)  # (Nb, Nc, L0, 1)
        s1 = _statistics_of("tensor-prod-mask-two-scales")["S1"]
        auto = np.moveaxis(np.diagonal(s1, axis1=1, axis2=2), -1, 1)  # (Nb, Nc, *J', *L)
        _close(auto[:, :, 0, 2, :, :1], expected)
        assert np.isfinite(expected).all()

    def test_the_normalisation_takes_the_low_pass_scales_of_the_reference(self) -> None:
        stats = _statistics_of("tensor-prod-periodic")
        reference = common.spec_reference(stats)
        normalized = tensor_prod.spec_normalize_lowpass_tensor_prod(stats, reference, (1, 2), "ST")
        sigma = reference["sigma"]  # (Nr, Nc, J'0, J'1, L0, L1)
        j2, l2 = (0, 1), (2, 1)  # a wavelet in block 0, an orientation of block 1's wavelet
        j3, l3 = (1, 2), (0, 0)  # the low-pass filter in both blocks
        index = (0, 0, 1, *j2, *j3, *l2, *l3)
        expected = stats["S3"][index] / (sigma[(0, 0, *j2, *l2)] * sigma[(0, 1, *j3, *l3)])
        assert np.isfinite(expected)
        _close(normalized["S3"][index], expected)


# ---------------------------------------------------------------------- normalisation, reductions


def _wavelet_part(stats: Any, J: int = 2) -> dict[str, Any]:  # noqa: N803
    """The wavelet terms of single-domain full grids: the scales below J on every scale axis."""
    w = slice(J)
    return {
        "S1": stats["S1"][:, :, :, w],
        "S2": stats["S2"][:, :, :, w],
        "S3": stats["S3"][:, :, :, w, w],
        "S4": stats["S4"][:, :, :, w, w, w],
    }


class TestNormalisationAndReductions:
    """M-NORM with the scale J in the reference; ``iso`` and ``angular_fourier`` with a filter
    at J, which has no orientation to reduce."""

    def test_the_reference_holds_the_scale_j(self) -> None:
        stats = _statistics_of("2d-periodic")
        reference = common.spec_reference(stats)
        normalized = common.spec_normalize(stats, reference)
        sigma = reference["sigma"]  # (Nr, Nc, J + 1, L)
        _close(normalized["S2"][:, 0, 0, 2, 0], np.ones(1))
        expected = stats["S3"][0, 0, 1, 1, 2, 3, 0] / (sigma[0, 0, 1, 3] * sigma[0, 1, 2, 0])
        _close(normalized["S3"][0, 0, 1, 1, 2, 3, 0], expected)
        expected = stats["S4"][0, 1, 0, 0, 2, 2, 1, 0, 0] / (sigma[0, 1, 0, 1] * sigma[0, 0, 2, 0])
        _close(normalized["S4"][0, 1, 0, 0, 2, 2, 1, 0, 0], expected)

    def test_iso_averages_over_the_wavelet_orientations_only(self) -> None:
        stats = _statistics_of("2d-open")
        iso = common.spec_iso_lowpass(stats)
        wavelet = common.spec_iso(_wavelet_part(stats))
        _close(iso["S1"][..., :2], wavelet["S1"])
        _close(iso["S3"][..., :2, :2, :], wavelet["S3"])
        _close(iso["S4"][..., :2, :2, :2, :, :], wavelet["S4"])
        _close(iso["S1"][..., 2], stats["S1"][..., 2, 0])
        _close(iso["S3"][..., 1, 2, 0], stats["S3"][..., 1, 2, :, 0].mean(axis=-1))
        assert np.isnan(iso["S3"][..., 1, 2, 1:]).all()
        for d2 in range(4):
            terms = [stats["S4"][..., 0, 1, 2, l1, (l1 + d2) % 4, 0] for l1 in range(4)]
            _close(iso["S4"][..., 0, 1, 2, d2, 0], np.mean(terms, axis=0))
        _close(iso["S4"][..., 1, 2, 2, 0, 0], stats["S4"][..., 1, 2, 2, :, 0, 0].mean(axis=-1))
        _close(iso["S4"][..., 2, 2, 2, 0, 0], stats["S4"][..., 2, 2, 2, 0, 0, 0])

    def test_scale_cosine_keeps_the_terms_at_j_at_one_more_harmonic(self) -> None:
        """After ``iso``: the wavelet harmonics are those of 1.0.0 without the terms at J; the
        index ``harmonics`` holds S3[J - a, J] and S4[J - b, J - b + a, J], untransformed."""
        stats = common.spec_iso_lowpass(_statistics_of("2d-open"))
        out = common.spec_scale_cosine_lowpass(stats)
        J = 2  # noqa: N806
        reference = common.spec_scale_cosine(_wavelet_part(stats))
        assert out["S3"].shape[3:5] == (J + 1, J + 1)
        assert out["S4"].shape[3:6] == (J + 1, J + 1, J + 1)
        _close(out["S3"][:, :, :, :J, :J], reference["S3"])
        _close(out["S4"][:, :, :, :J, :J, :J], reference["S4"])
        for b in range(J + 1):
            _close(out["S3"][:, :, :, J, b], stats["S3"][:, :, :, J - b, J])
            for a in range(b + 1):
                _close(out["S4"][:, :, :, J, a, b], stats["S4"][:, :, :, J - b, J - b + a, J])
        assert np.isfinite(out["S3"][:, :, :, J, :, 0]).all()

    def test_scale_cosine_with_fewer_harmonics_puts_the_terms_at_j_at_index_harmonics(
        self,
    ) -> None:
        """With harmonics = 1 < J the harmonic axis has 2 entries: harmonic 0 of 1.0.0, then the
        terms at J at the index ``harmonics`` = 1, not at the top of a J + 1 axis."""
        stats = common.spec_iso_lowpass(_statistics_of("2d-open"))
        out = common.spec_scale_cosine_lowpass(stats, harmonics=1)
        J = 2  # noqa: N806
        reference = common.spec_scale_cosine(_wavelet_part(stats), harmonics=1)
        assert out["S3"].shape[3] == 2
        _close(out["S3"][:, :, :, :1, :J], reference["S3"])
        for b in range(J + 1):
            _close(out["S3"][:, :, :, 1, b], stats["S3"][:, :, :, J - b, J])
            for a in range(b + 1):
                _close(out["S4"][:, :, :, 1, a, b], stats["S4"][:, :, :, J - b, J - b + a, J])

    @pytest.mark.parametrize("after_iso", [False, True], ids=["raw", "after-iso"])
    def test_angular_fourier_keeps_harmonic_0_of_a_filter_at_j(self, after_iso: bool) -> None:
        stats = _statistics_of("2d-open")
        if after_iso:
            stats = common.spec_iso_lowpass(stats)
        out = common.spec_angular_fourier_lowpass(stats, after_iso=after_iso)
        reference = common.spec_angular_fourier(_wavelet_part(stats), after_iso=after_iso)
        _close(out["S3"][:, :, :, :2, :2], reference["S3"])
        _close(out["S4"][:, :, :, :2, :2, :2], reference["S4"])
        if after_iso:
            _close(out["S3"][..., 1, 2, 0], stats["S3"][..., 1, 2, 0])
            assert np.isnan(out["S3"][..., 1, 2, 1:]).all()
        else:
            # S3[j2 = 1, j3 = J]: the DFT along l2, harmonic 0 along the axis of the filter at J.
            h = np.arange(4)
            basis = np.exp(-2j * np.pi * np.outer(h, h) / 4) / 2.0
            expected = np.einsum("hl,...l->...h", basis, stats["S3"][..., 1, 2, :, 0])
            _close(out["S3"][..., 1, 2, :, 0], expected)
            assert np.isnan(out["S3"][..., 1, 2, :, 1:]).all()
