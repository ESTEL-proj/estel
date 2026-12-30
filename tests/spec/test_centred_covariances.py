"""The oracle of centred covariances, M-COV (``docs/maths.md`` §1.14; register card LF33),
with one window per pair (M-WIN), in every geometry of ``estel._spec``, and its independent check.

The independent check is the one the card names in "Done when", and M-COV in "Checked by":

- **A direct NumPy covariance** (``TestDirectCovariance``): every S2, S3 and S4 of the oracle
  equals ``⟨(A - ⟨A⟩)(B - ⟨B⟩)*⟩`` of its two maps over the window of its pair, the means taken
  over that same window. The pair's window is built here, the intersection of the windows of its
  two maps that the oracle exposes (S2 over that of its map), and each map is centred first,
  apart from the oracle's own ``G - m_{i|k} conj(m_{k|i})``; S1 equals the mean of the modulus
  over the window of its own map, never corrected, the map with the low-pass filter in every
  block centred first.
- **x → x + c** (``TestShift``) leaves every statistic but ``mean`` unchanged in every geometry,
  borders and masks included: a check of the data mean removed first.
- **Periodic 2D and 1D data without mask** (``TestPeriodicAsBefore``) keep S1 to S4 of the oracle
  of 1.0.0, and so do tensor products without mask, with and without low-pass terms.

The direct check takes the maps and the windows of the maps from the oracle, so more tests check
them: the windows of M-WIN in every geometry (``TestWindows``: the widths of M-CROP, the masks,
and on periodic data with a mask the windows of the pairs of 1.0.0), and the maps under a mask,
whose S1, on periodic data, equals that of 1.0.0 (``TestMaskedMaps``). Then the parts of the
entry: the data mean removed first (``mean``, ``var``), what the plan proves, a mixed scale of a
tensor product, an empty window, and a mask that emptied the window common to a level, which one
window per pair replaced. Comparisons of two float64 computations use
``[rounding.float64]`` of ``tests/tolerances.toml``, atol relative to the largest expected value.

A disagreement is a finding about the entry or the oracle: do not change the oracle or a test to
make them agree; report the case on the card's issue.
"""

from __future__ import annotations

import functools
import itertools
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel._spec import cartesian, common, healpix, tensor_prod
from tests._mask_rule import use_the_rule_of_1_0_0
from tests._tolerances import ROUNDING

# In one worker: the tests share ``_statistics_of`` and the like, computed once per process.
pytestmark = [pytest.mark.maths("M-COV"), pytest.mark.xdist_group("spec_centred_covariances")]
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


def _close_families(actual: Any, expected: Any, families: tuple[str, ...]) -> None:
    """``_close`` on each of ``families``, the same computation compared family by family."""
    for family in families:
        _close(actual[family], expected[family])


def _zero(actual: Any, scale: float) -> None:
    """0 up to rounding, ``[rounding.float64]`` of ``tests/tolerances.toml`` relative to
    ``scale``, the size of the quantity it is the mean of: a relative tolerance has no scale at
    0."""
    rtol, _ = ROUNDING["float64"]
    assert np.abs(np.asarray(actual)).max() <= rtol * scale


def _mask(shape: tuple[int, ...], pixels: list[tuple[int, ...]]) -> Bool:
    out = np.zeros(shape, dtype=bool)
    for pixel in pixels:
        out[pixel] = True
    return out


# ---------------------------------------------------------------------- the cases
#
# Each case is a small field with what it exercises: a non-periodic axis (borders of M-CROP), a
# mask, periodic data, low-pass and mixed scales of tensor products, HEALPix on the full sky, with a
# mask and on a partial sky. Two channels, so that the cross terms are checked too; the fields have
# a non-zero mean. The sizes are the smallest that keep every window of a masked case large enough
# for a covariance to mean something (more than a few pixels at every level).

RNG = np.random.default_rng(3)
X2D = RNG.standard_normal((2, 2, 16, 16)) + 2.0
X_LARGE_2D = RNG.standard_normal((2, 2, 32, 32)) + 2.0
X1D = RNG.standard_normal((2, 2, 32)) - 1.5
X_LARGE_1D = RNG.standard_normal((2, 2, 64)) - 1.5
XTP = RNG.standard_normal((1, 2, 8, 8, 8)) + 0.5
# 16 x 16 in block 0, so that the second layer keeps valid pixels around the missing one.
XTP_MASKED = RNG.standard_normal((1, 2, 16, 16, 8)) + 0.5
XHP = RNG.standard_normal((1, 2, 12 * 16)) + 1.0
X_ONE_TENSOR_PROD = np.random.default_rng(16).standard_normal(
    (1, 2, 5, 5, 5)
)  # one pixel in the window
XHP_LARGE = RNG.standard_normal((1, 2, 12 * 64)) + 1.0
XHP_PARTIAL = RNG.standard_normal((1, 2, 128)) + 1.0
PARTIAL_CELLS = np.arange(128)  # two of the twelve faces at nside 8, NESTED indices
MASK2D = _mask((16, 16), [(5, 6), (6, 6), (11, 2)])
MASK_LARGE_2D = _mask((32, 32), [(5, 6), (6, 6), (21, 12)])
MASK1D = _mask((64,), [(9,), (40,)])
# The smoothing kernel has negative taps, so the masks of two arms need not be nested: with this
# mask, at level 1, the masks of ψ ⋆ D U_0 and ψ ⋆ U_1 each hold pixels the other lacks, and the
# window of their pair, without both, keeps 9 of 32 pixels (13 and 15 without either alone).
MASK_SCATTER_1D = _mask((64,), [(7,), (9,), (23,), (24,), (51,)])
MASKTP = _mask((16, 16, 8), [(3, 4, 2)])
MASKTP_TWO = _mask((16, 16, 8), [(3, 4, 2), (12, 9, 5)])
MASKHP = _mask((12 * 64,), [(5,), (6,), (400,)])


def _scatter_hole_mask() -> Bool:
    """The mask ``scatter_hole`` of the reference configuration ``scattering_2d standardized``
    (``tools/stl_parity/cases/scattering_2d.py``, ``input_mask``): 32², a seeded scatter of 3 %
    of the pixels and a hole of rows 10 to 16 and columns 4 to 12."""
    n = 32
    scatter = np.random.default_rng(1).random((n, n)) < 0.03
    rows = (np.arange(n) >= 10) & (np.arange(n) < 17)
    cols = (np.arange(n) >= 4) & (np.arange(n) < 13)
    return scatter | (rows[:, None] & cols[None, :])


# The reference configuration ``scattering_2d standardized``: its mask empties the window that was
# common to level 1, while S1 and S2 there keep pixels (``TestMaskThatEmptiedTheLevel``).
MASK_SCATTER_HOLE = _scatter_hole_mask()
X_SCATTER_HOLE = np.where(
    MASK_SCATTER_HOLE, np.nan, np.random.default_rng(14).standard_normal((1, 1, 32, 32)) + 0.3
)

CASES: dict[str, dict[str, Any]] = {
    "2d-open": {"geometry": "cartesian", "x": X_LARGE_2D, "ndim": 2, "J": 2, "L": 4, "pbc": False},
    "2d-periodic-mask": {
        "geometry": "cartesian",
        "x": X_LARGE_2D,
        "ndim": 2,
        "J": 2,
        "L": 4,
        "pbc": True,
        "invalid": MASK_LARGE_2D,
    },
    "2d-periodic": {"geometry": "cartesian", "x": X2D, "ndim": 2, "J": 2, "L": 4, "pbc": True},
    "2d-open-scatter-hole": {
        "geometry": "cartesian",
        "x": X_SCATTER_HOLE,
        "ndim": 2,
        "J": 3,
        "L": 4,
        "pbc": False,
        "invalid": MASK_SCATTER_HOLE,
    },
    "1d-open-mask": {
        "geometry": "cartesian",
        "x": X_LARGE_1D,
        "ndim": 1,
        "J": 3,
        "L": 2,
        "pbc": False,
        "invalid": MASK1D,
    },
    "1d-periodic-mask": {
        "geometry": "cartesian",
        "x": X_LARGE_1D,
        "ndim": 1,
        "J": 3,
        "L": 2,
        "pbc": True,
        "invalid": MASK1D,
    },
    "1d-periodic-scatter": {
        "geometry": "cartesian",
        "x": X_LARGE_1D,
        "ndim": 1,
        "J": 3,
        "L": 2,
        "pbc": True,
        "invalid": MASK_SCATTER_1D,
    },
    "tensor-prod-mixed-periodicity": {
        "geometry": "tensor_prod",
        "x": XTP,
        "J": (1, 1),
        "L": (4, 2),
        "pbc": (False, True),
        "lowpass": (True, True),
    },
    "tensor-prod-open": {
        "geometry": "tensor_prod",
        "x": XTP,
        "J": (1, 1),
        "L": (4, 2),
        "pbc": (False, False),
        "lowpass": (True, True),
    },
    "tensor-prod-periodic": {
        "geometry": "tensor_prod",
        "x": XTP,
        "J": (1, 1),
        "L": (4, 2),
        "pbc": (True, True),
        "lowpass": (True, True),
    },
    "tensor-prod-mask": {
        "geometry": "tensor_prod",
        "x": XTP_MASKED,
        "J": (1, 1),
        "L": (4, 2),
        "pbc": (True, True),
        "lowpass": (True, True),
        "invalid": MASKTP,
    },
    # J = (2, 1): the wavelet level (1, 0) holds two arms, ψ ⋆ D U_(0, 0) and ψ ⋆ U_(1, 0), so the
    # pairs of S4 take the masks of two different arms, the second layer downsamples under the
    # mask, and S3 and S4 have j2 ≠ j3.
    "tensor-prod-mask-two-scales": {
        "geometry": "tensor_prod",
        "x": XTP_MASKED,
        "J": (2, 1),
        "L": (4, 2),
        "pbc": (True, True),
        "lowpass": (True, True),
        "invalid": MASKTP_TWO,
    },
    "healpix-full-sky": {"geometry": "healpix", "x": XHP, "nside": 4, "J": 2, "L": 4},
    "healpix-mask": {
        "geometry": "healpix",
        "x": XHP_LARGE,
        "nside": 8,
        "J": 2,
        "L": 4,
        "invalid": MASKHP,
    },
    "healpix-partial-sky": {
        "geometry": "healpix",
        "x": XHP_PARTIAL,
        "nside": 8,
        "cell_ids": PARTIAL_CELLS,
        "J": 2,
        "L": 4,
    },
}
CASE_IDS = list(CASES)
# The cases of the moments: every geometry, without and with a mask, and the partial sky.
MOMENT_CASES = [
    "2d-periodic",
    "2d-periodic-mask",
    "1d-open-mask",
    "tensor-prod-open",
    "tensor-prod-mask",
    "healpix-full-sky",
    "healpix-mask",
    "healpix-partial-sky",
]


def _statistics(case: dict[str, Any], x: Any = None, standardize: bool = False) -> Any:
    """The centred statistics of a case, of ``x`` if given."""
    x = case["x"] if x is None else x
    invalid = case.get("invalid")
    if case["geometry"] == "cartesian":
        return cartesian.spec_statistics_centred_cartesian(
            x, case["ndim"], case["J"], case["L"], case["pbc"], invalid, standardize=standardize
        )
    if case["geometry"] == "tensor_prod":
        return tensor_prod.spec_statistics_centred_tensor_prod(
            x,
            (2, 1),
            case["J"],
            case["L"],
            case["pbc"],
            case["lowpass"],
            invalid,
            standardize=standardize,
        )
    return healpix.spec_statistics_centred_healpix(
        x,
        case["nside"],
        case.get("cell_ids"),
        case["J"],
        case["L"],
        invalid,
        standardize=standardize,
    )


def _maps_and_windows(case: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The maps of the centred field of a case, and the windows of its means, as the oracle
    builds them."""
    invalid, x = case.get("invalid"), case["x"]
    if case["geometry"] == "cartesian":
        field, _ = common.spec_centre_data(x, case["ndim"], invalid, False)
        maps = cartesian.spec_maps_linear_cartesian(
            field, case["ndim"], case["J"], case["L"], case["pbc"], invalid
        )
        windows = cartesian.spec_windows_centred_cartesian(
            x.shape[2:], case["J"], case["L"], case["pbc"], maps
        )
        return maps, windows
    if case["geometry"] == "tensor_prod":
        field, _ = common.spec_centre_data(x, 3, invalid, False)
        maps = tensor_prod.spec_maps_tensor_prod(
            field, (2, 1), case["J"], case["L"], case["pbc"], case["lowpass"], invalid
        )
        windows = tensor_prod.spec_windows_centred_tensor_prod(
            x.shape[2:], (2, 1), case["J"], case["L"], case["pbc"], case["lowpass"], maps
        )
        return maps, windows
    field, _ = common.spec_centre_data(x, 1, invalid, False)
    maps = healpix.spec_maps_linear_healpix(
        field, case["nside"], case.get("cell_ids"), case["J"], case["L"], invalid
    )
    return maps, healpix.spec_windows_centred_healpix(case["J"], maps)


# ---------------------------------------------------------------------- the direct covariance


def _direct_covariance(a: Any, b: Any, window: Bool) -> Any:
    """⟨(A - ⟨A⟩)(B - ⟨B⟩)*⟩ over the window, each map centred first: the pixels of the
    window taken out, their mean removed, then the mean of the products; NaN when it is
    empty or has one pixel (M-COV, "The window"). ``a`` and ``b`` broadcast against each
    other."""
    a, b = np.broadcast_arrays(a, b)
    inside_a, inside_b = a[..., window], b[..., window]
    if inside_a.shape[-1] < 2:
        return np.full(inside_a.shape[:-1], np.nan)
    inside_a = inside_a - inside_a.mean(axis=-1, keepdims=True)
    inside_b = inside_b - inside_b.mean(axis=-1, keepdims=True)
    return (inside_a * np.conj(inside_b)).mean(axis=-1)


def _direct_first(z1: Any, z2: Any, window: Bool, auto: bool) -> Any:
    """S1 over the window of its map: the mean of |z| (auto), or of r1 r2* (cross, M-S1), with
    no correction; NaN when the window is empty or has one pixel, as its S2 (M-COV, "The
    window"). The cross term is written here from the pixels of the window alone: each map
    divided by the root of its modulus plus 10⁻⁸ times the mean of that modulus over the window
    (M-S1-EPS); no map of these cases is null."""
    inside1, inside2 = z1[..., window], z2[..., window]
    if inside1.shape[-1] < 2:
        return np.full(inside1.shape[:-1], np.nan)
    if auto:
        return np.abs(inside1).mean(axis=-1)
    ratios = []
    for inside in (inside1, inside2):
        modulus = np.abs(inside)
        ratios.append(inside / np.sqrt(modulus + 1e-8 * modulus.mean(axis=-1, keepdims=True)))
    return (ratios[0] * np.conj(ratios[1])).mean(axis=-1)


def _pair_windows(windows: dict[str, Any]) -> dict[str, Any]:
    """The window of each mean, built here from the windows of the maps the oracle exposes (M-WIN,
    one window per pair): S1 and S2 over the window of their map W_j x, S3 and S4 over the
    intersection of the windows of their two maps."""
    first, second = windows["first"], windows["second"]
    return {
        "S1": first,
        "S2": first,
        "S3": {(j2, j3): w & first[j3] for (j2, j3), w in second.items()},
        "S4": {
            (j1, j2, j3): second[j1, j3] & second[j2, j3]
            for (j1, j3) in second
            for (j2, k3) in second
            if k3 == j3
        },
    }


def _expected(case: dict[str, Any]) -> dict[str, Any]:
    """Every S1 to S4 of the case from the direct formulas, in the layout of the oracle."""
    maps, oracle_windows = _maps_and_windows(case)
    windows = {"centred": oracle_windows["centred"], **_pair_windows(oracle_windows)}
    single = case["geometry"] != "tensor_prod"
    J = (case["J"],) if single else tuple(case["J"])  # noqa: N806
    L = (case["L"],) if single else tuple(case["L"])  # noqa: N806
    lowpass = (False,) if single else tuple(case["lowpass"])
    n_blocks, nc = len(J), case["x"].shape[1]
    nb = case["x"].shape[0]
    sets = tensor_prod.spec_index_sets_tensor_prod(J, lowpass)

    def key(j: tuple[int, ...]) -> Any:
        """The key of a scale in the maps and windows: an int on a single domain."""
        return j[0] if single else j

    first, second = maps["first"], maps["second"]
    extended = [j + int(lp) for j, lp in zip(J, lowpass, strict=True)]
    out = {
        "S1": np.full((nb, nc, nc, *extended, *L), np.nan, dtype=complex),
        "S2": np.full((nb, nc, nc, *extended, *L), np.nan, dtype=complex),
        "S3": np.full((nb, nc, nc, *J, *J, *L, *L), np.nan, dtype=complex),
        "S4": np.full((nb, nc, nc, *J, *J, *J, *L, *L, *L), np.nan, dtype=complex),
    }
    ones = (1,) * n_blocks
    for c1, c2 in itertools.combinations_with_replacement(range(nc), 2):
        for j in sets["all"]:
            z1, z2 = first[key(j)][:, c1], first[key(j)][:, c2]
            s1_window = windows["S1"][key(j)]
            lowpass_map = all(j_a == J_a for j_a, J_a in zip(j, J, strict=True))
            if lowpass_map and windows["centred"][key(j)]:
                # The map with the low-pass filter in every block, centred first over its window
                # (M-COV), unless the plan proves its mean zero.
                z1 = z1 - z1[..., s1_window].mean(axis=-1)[(..., *(None,) * s1_window.ndim)]
                z2 = z2 - z2[..., s1_window].mean(axis=-1)[(..., *(None,) * s1_window.ndim)]
            orient = tuple(slice(0, n) for n in z1.shape[1 : 1 + n_blocks])
            index = (slice(None), c1, c2, *j, *orient)
            out["S1"][index] = _direct_first(z1, z2, s1_window, c1 == c2)
            out["S2"][index] = _direct_covariance(z1, z2, windows["S2"][key(j)])
        for a, b in {(c1, c2), (c2, c1)}:
            for j2, j3 in sets["S3"]:
                right = first[key(j3)][:, b]
                right = right.reshape(nb, *ones, *right.shape[1:])
                out["S3"][(slice(None), a, b, *j2, *j3)] = _direct_covariance(
                    second[key(j2), key(j3)][:, a], right, windows["S3"][key(j2), key(j3)]
                )
            for j1, j2, j3 in sets["S4"]:
                left = second[key(j1), key(j3)][:, a]
                left = left.reshape(nb, *L, *ones, *left.shape[1 + n_blocks :])
                right = second[key(j2), key(j3)][:, b]
                right = right.reshape(nb, *ones, *right.shape[1:])
                out["S4"][(slice(None), a, b, *j1, *j2, *j3)] = _direct_covariance(
                    left, right, windows["S4"][key(j1), key(j2), key(j3)]
                )
    return out


@functools.cache
def _statistics_of(name: str) -> Any:
    """The centred statistics of the case ``name``, computed once for every family."""
    return _statistics(CASES[name])


@functools.cache
def _expected_of(name: str) -> Any:
    """The direct formulas of the case ``name``, computed once for every family."""
    return _expected(CASES[name])


class TestDirectCovariance:
    """The independent check of the card: each coefficient against its direct formula. The
    statistics and the direct formulas of a case are computed once (``_statistics_of``,
    ``_expected_of``), and each test reads one family."""

    @pytest.mark.parametrize("name", CASE_IDS)
    @pytest.mark.parametrize("family", SCATTERING)
    def test_each_coefficient_is_the_direct_covariance_of_its_maps(
        self, name: str, family: str
    ) -> None:
        actual = _statistics_of(name)[family]
        expected = _expected_of(name)[family]
        assert np.isfinite(expected).any()
        _close(actual, expected)


# ---------------------------------------------------------------------- shift and 1.0.0


class TestShift:
    """x → x + c leaves every statistic but ``mean`` unchanged, in every case, borders and masks
    included; without ``standardize``, ``mean`` moves by c, and with it, ``mean`` stays 0 up to
    rounding. Since the data mean is removed first, x and x + c give the same field: this checks
    that removal in every geometry, not the correction, which the direct check covers."""

    @pytest.mark.parametrize("name", CASE_IDS)
    def test_a_constant_moves_only_the_mean(self, name: str) -> None:
        case = CASES[name]
        before = _statistics(case, standardize=False)
        after = _statistics(case, case["x"] + 7.25, standardize=False)
        _close_families(after, before, ("var", *SCATTERING))
        _close(after["mean"], before["mean"] + 7.25)

    @pytest.mark.parametrize("name", CASE_IDS)
    def test_a_constant_changes_nothing_once_standardised(self, name: str) -> None:
        case = CASES[name]
        before = _statistics(case, standardize=True)
        after = _statistics(case, case["x"] + 7.25, standardize=True)
        _close_families(after, before, ("var", *SCATTERING))
        _zero(after["mean"], 1.0)  # the standardised field has unit variance
        _zero(before["mean"], 1.0)

    def test_a_large_mean_is_removed_twice(self) -> None:
        """The data mean is removed twice (M-COV, "The data mean, first"): μ is rounded at the
        scale of the data, and on periodic data, where ⟨X⟩ is proved 0, X is not centred again:
        what is left of μ would reach every coefficient whose last scale is the low-pass J, S1[J],
        S3[·, J] and S4[·, J, J]. The field lives on a grid of 2^-20 and the shifts are integers,
        so x + c is exact and both fields are one field moved by a constant; with μ removed once,
        the shift by 10⁹ moves S3[·, J], S4[·, J, J] and S1[J] by up to 2.4e5, 8.9e4 and 117
        times the tolerance, and nothing else."""
        grid = np.round(X2D[:1, :1] * 2.0**20) / 2.0**20
        before, after = (
            cartesian.spec_statistics_lowpass_cartesian(grid + c, 2, 2, 4, True, standardize=True)
            for c in (0.0, 1.0e9)
        )
        _close_families(after, before, SCATTERING)
        _zero(after["mean"], 1.0)  # the standardised field has unit variance


class TestPeriodicAsBefore:
    """Periodic data without mask and without low-pass terms keep S1 to S4 of 1.0.0, whose cross
    S1 takes the ε of M-S1-EPS in the oracle (LF28)."""

    @pytest.mark.parametrize(
        ("x", "ndim", "J", "L"),
        [(X2D, 2, 3, 4), (X1D, 1, 3, 1)],
        ids=["2d", "1d"],
    )
    def test_cartesian_data_keep_their_values(
        self,
        x: Any,
        ndim: int,
        J: int,  # noqa: N803
        L: int,  # noqa: N803
    ) -> None:
        actual = cartesian.spec_statistics_centred_cartesian(x, ndim, J, L, True, standardize=False)
        expected = cartesian.spec_scattering(x, ndim, J, L, True)
        _close_families(actual, expected, SCATTERING)

    @pytest.mark.parametrize(
        ("J", "lowpass"),
        [((2, 2), (False, False)), ((1, 1), (True, True))],
        ids=["no-low-pass", "low-pass"],
    )
    def test_periodic_data_keep_their_values_tensor_prod(
        self,
        J: tuple[int, int],  # noqa: N803
        lowpass: tuple[bool, bool],
    ) -> None:
        """With the low-pass terms too: every block periodic, Φ x is proved of zero mean and not
        centred, while 1.0.0 centres it; both agree, the mean of the field being removed first."""
        actual = tensor_prod.spec_statistics_centred_tensor_prod(
            XTP, (2, 1), J, (4, 2), (True, True), lowpass, standardize=False
        )
        expected = tensor_prod.spec_scattering_tensor_prod(
            XTP, (2, 1), J, (4, 2), (True, True), lowpass
        )
        _close_families(actual, expected, SCATTERING)


MASKED_PERIODIC_CASES = [
    "2d-periodic-mask",
    "1d-periodic-mask",
    "1d-periodic-scatter",
    "tensor-prod-mask",
    "tensor-prod-mask-two-scales",
    "healpix-mask",
]


@functools.cache
def _statistics_1_0_0(name: str) -> Any:
    """S1 to S4 of the oracle of 1.0.0, raw, on the centred field of the case ``name``: the maps
    and the windows of 1.0.0, apart from those of the new oracle."""
    case = CASES[name]
    invalid = case.get("invalid")
    if case["geometry"] == "cartesian":
        field, _ = common.spec_centre_data(case["x"], case["ndim"], invalid, False)
        return cartesian.spec_scattering(
            field, case["ndim"], case["J"], case["L"], case["pbc"], invalid
        )
    if case["geometry"] == "tensor_prod":
        field, _ = common.spec_centre_data(case["x"], 3, invalid, False)
        if invalid is None:
            return tensor_prod.spec_scattering_tensor_prod(
                field, (2, 1), case["J"], case["L"], case["pbc"], case["lowpass"]
            )
        return tensor_prod.spec_scattering_masked_tensor_prod(
            field, invalid, (2, 1), case["J"], case["L"], case["pbc"], case["lowpass"]
        )
    field, _ = common.spec_centre_data(case["x"], 1, invalid, False)
    return healpix.spec_scattering_healpix(
        field, case["nside"], case.get("cell_ids"), case["J"], case["L"], invalid
    )


def _pair_windows_1_0_0(case: dict[str, Any], maps: dict[str, Any]) -> tuple[Any, Any]:
    """The windows of the pairs of S3 and S4 by the rule of 1.0.0, on periodic data with a mask
    (no border): on 2D and HEALPix data, the valid pixels of the union of the masks of the two
    maps (M-MASK, OP-35), taken from the masks of ``maps``; on a tensor product, the windows of
    M-MASK-TENSORPROD built by the oracle of 1.0.0. A wrong mask in ``maps`` gives a window
    other than the one 1.0.0 uses, and the comparison with its S3 and S4 fails."""
    if case["geometry"] == "tensor_prod":
        windows = tensor_prod.spec_masks_tensor_prod(
            case["invalid"], (2, 1), case["pbc"], case["J"]
        )["windows"]
        return (
            {k: w > 0 for k, w in windows["S3"].items()},
            {k: w > 0 for k, w in windows["S4"].items()},
        )
    mask1, mask2, J = maps["mask1"], maps["mask2"], case["J"]  # noqa: N806
    s3, s4 = {}, {}
    for j3 in range(J):
        for j2 in range(j3 + 1):
            s3[j2, j3] = ~(mask2[j2, j3] | mask1[j3])
            for j1 in range(j2 + 1):
                s4[j1, j2, j3] = ~(mask2[j1, j3] | mask2[j2, j3])
    return s3, s4


@functools.cache
def _raw_second_layer(name: str) -> dict[str, Any]:
    """S3 and S4 without correction, G of the new oracle's maps over the windows of the pairs of
    1.0.0, in the layout of the oracle."""
    case = CASES[name]
    maps, _ = _maps_and_windows(case)
    s3_windows, s4_windows = _pair_windows_1_0_0(case, maps)
    single = case["geometry"] != "tensor_prod"
    J = (case["J"],) if single else tuple(case["J"])  # noqa: N806
    L = (case["L"],) if single else tuple(case["L"])  # noqa: N806
    lowpass = (False,) if single else tuple(case["lowpass"])
    nb, nc = case["x"].shape[:2]
    n_blocks, ones = len(J), (1,) * len(J)
    sets = tensor_prod.spec_index_sets_tensor_prod(J, lowpass)

    def key(j: tuple[int, ...]) -> Any:
        return j[0] if single else j

    def raw(a: Any, b: Any, window: Bool) -> Any:
        product = a * np.conj(b)
        if not window.any():
            return np.full(product.shape[: product.ndim - window.ndim], np.nan)
        return product[..., window].mean(axis=-1)

    first, second = maps["first"], maps["second"]
    out = {
        "S3": np.full((nb, nc, nc, *J, *J, *L, *L), np.nan, dtype=complex),
        "S4": np.full((nb, nc, nc, *J, *J, *J, *L, *L, *L), np.nan, dtype=complex),
    }
    for a, b in itertools.product(range(nc), repeat=2):
        for j2, j3 in sets["S3"]:
            right = first[key(j3)][:, b]
            right = right.reshape(nb, *ones, *right.shape[1:])
            out["S3"][(slice(None), a, b, *j2, *j3)] = raw(
                second[key(j2), key(j3)][:, a], right, s3_windows[key(j2), key(j3)]
            )
        for j1, j2, j3 in sets["S4"]:
            left = second[key(j1), key(j3)][:, a]
            left = left.reshape(nb, *L, *ones, *left.shape[1 + n_blocks :])
            right = second[key(j2), key(j3)][:, b]
            right = right.reshape(nb, *ones, *right.shape[1:])
            out["S4"][(slice(None), a, b, *j1, *j2, *j3)] = raw(
                left, right, s4_windows[key(j1), key(j2), key(j3)]
            )
    return out


class TestMaskedMaps:
    """The maps under a mask, which the direct check takes from the oracle, checked against the
    oracle of 1.0.0 on the same centred field. On periodic data with a mask, M-CROP crops
    nothing: S1, never corrected, is that of 1.0.0 (on a tensor product the low-pass map centred
    over its valid pixels, as 1.0.0 does); and the second moments G of the second-layer maps,
    taken over the windows of the pairs of 1.0.0, are S3 and S4 of 1.0.0, which are not
    corrected.

    With the masks of 1.0.0 on 1D data (``tests/_mask_rule.py``): since LF52 those of the
    statistics have one threshold after linear downsamplings, where 1.0.0 has one at every step; on
    the 2D and HEALPix cases, of J = 2, one step, the two are the same."""

    @pytest.mark.parametrize("name", MASKED_PERIODIC_CASES)
    def test_s1_is_that_of_1_0_0(self, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
        case = CASES[name]
        if case.get("ndim") == 1:
            use_the_rule_of_1_0_0(monkeypatch)
            actual = _statistics(case)["S1"]
        else:
            actual = _statistics_of(name)["S1"]
        _close(actual, _statistics_1_0_0(name)["S1"])

    @pytest.mark.parametrize("name", MASKED_PERIODIC_CASES)
    @pytest.mark.parametrize("family", ["S3", "S4"])
    def test_the_second_layer_is_that_of_1_0_0(
        self, name: str, family: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        expected = _statistics_1_0_0(name)[family]
        if CASES[name].get("ndim") == 1:
            use_the_rule_of_1_0_0(monkeypatch)
            actual = _raw_second_layer.__wrapped__(name)[family]  # not kept: the maps of 1.0.0
        else:
            actual = _raw_second_layer(name)[family]
        assert np.isfinite(expected).any()
        _close(actual, expected)


class TestOpenProductAsBefore:
    """On a tensor product with no periodic block, ``spec_statistics_centred_tensor_prod``, which
    this class checks, keeps the border of 0 of OP-81 at the low-pass scales, which the
    statistics no longer use since LF60 (they take M-LOWPASS, "Windows"): S1 and S2 of the scale
    with the low-pass filter in every block, and S1
    of the mixed scales, never corrected, are those of 1.0.0 on the same centred field, which
    the windows of M-CROP keep. The S2 of a mixed scale is corrected and is not compared."""

    @pytest.mark.parametrize(
        ("family", "scale"),
        [("S1", (1, 1)), ("S2", (1, 1)), ("S1", (0, 1)), ("S1", (1, 0))],
        ids=["s1-low-pass", "s2-low-pass", "s1-mixed-0-1", "s1-mixed-1-0"],
    )
    def test_the_low_pass_terms_are_those_of_1_0_0(
        self, family: str, scale: tuple[int, int]
    ) -> None:
        index = (slice(None), slice(None), slice(None), *scale)
        actual = _statistics_of("tensor-prod-open")[family][index]
        expected = _statistics_1_0_0("tensor-prod-open")[family][index]
        assert np.isfinite(expected).any()
        _close(actual, expected)


# ---------------------------------------------------------------------- the data mean


class TestDataMean:
    """The data mean is removed first, whatever ``standardize`` says. Without ``standardize``,
    ``mean`` is μ; with it, μ and sigma are kept as ``mean_pre_std`` and ``std_pre_std``, and
    ``mean``, that of the standardised field, is 0 up to rounding, as in 1.0.0. ``var`` is the
    variance of the field over its valid pixels."""

    @staticmethod
    def _valid_pixels(case: dict[str, Any]) -> Any:
        """The field of a case at its valid pixels, ``(Nb, Nc, n)``."""
        x, invalid = case["x"], case.get("invalid")
        valid = np.ones(x.shape[2:], dtype=bool) if invalid is None else ~invalid
        return x[..., valid]

    @pytest.mark.parametrize("name", MOMENT_CASES)
    def test_without_standardisation_mean_is_mu_and_var_the_variance(self, name: str) -> None:
        pixels = self._valid_pixels(CASES[name])
        actual = _statistics(CASES[name], standardize=False)
        _close(actual["mean"], pixels.mean(axis=-1))
        _close(actual["var"], pixels.var(axis=-1))
        assert "mean_pre_std" not in actual

    @pytest.mark.parametrize("name", MOMENT_CASES)
    def test_with_standardisation_mean_is_zero_and_mu_is_kept_apart(self, name: str) -> None:
        pixels = self._valid_pixels(CASES[name])
        actual = _statistics(CASES[name], standardize=True)
        _zero(actual["mean"], 1.0)  # the standardised field has unit variance
        _close(actual["var"], np.ones(pixels.shape[:2]))
        _close(actual["mean_pre_std"], pixels.mean(axis=-1))
        _close(actual["std_pre_std"], pixels.std(axis=-1))

    def test_the_field_is_centred_and_its_invalid_pixels_hold_zero(self) -> None:
        field, _ = common.spec_centre_data(X2D, 2, MASK2D, False)
        actual = np.abs(field[..., ~MASK2D].mean(axis=-1)).max()
        rtol, _ = ROUNDING["float64"]  # [rounding.float64], relative to the size of the field
        assert actual <= rtol * np.abs(field).max()
        assert not field[..., MASK2D].any()


# ---------------------------------------------------------------------- what the plan proves


class TestProof:
    """A covariance takes no correction only where the plan proves a zero mean."""

    @pytest.mark.parametrize(
        ("wavelet", "pbc", "masked", "expected"),
        [
            ((True, True), (True, False), False, True),
            ((True, True), (False, True), False, True),
            ((True, True), (False, False), False, False),
            ((True, False), (False, True), False, False),  # the periodic block is low-pass
            ((False, True), (False, True), False, True),
            ((False, False), (True, True), False, True),  # Φ x, every block periodic
            ((False, False), (True, False), False, False),
            ((True, True), (True, True), True, False),  # a mask proves nothing
            ((False, False), (True, True), True, False),
        ],
        ids=[
            "wavelets-block-0-periodic",
            "wavelets-block-1-periodic",
            "wavelets-none-periodic",
            "periodic-block-low-pass",
            "periodic-block-wavelet",
            "low-pass-every-block-periodic",
            "low-pass-one-block-periodic",
            "wavelets-masked",
            "low-pass-masked",
        ],
    )
    def test_what_the_plan_proves_tensor_prod(
        self, wavelet: tuple[bool, ...], pbc: tuple[bool, ...], masked: bool, expected: bool
    ) -> None:
        assert tensor_prod.spec_proved_zero_tensor_prod(wavelet, pbc, masked) is expected

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("2d-periodic", [False, False]),
            ("2d-periodic-mask", [True, True]),
            ("2d-open", [True, True]),
            ("healpix-full-sky", [True, True]),  # HEALPix proves nothing
            ("healpix-mask", [True, True]),
            ("healpix-partial-sky", [True, True]),
        ],
    )
    def test_what_the_plan_proves_on_single_domains(self, name: str, expected: list[bool]) -> None:
        _, windows = _maps_and_windows(CASES[name])
        assert list(windows["centred"]) == expected

    def test_a_level_follows_its_maps_tensor_prod(self) -> None:
        _, windows = _maps_and_windows(CASES["tensor-prod-mixed-periodicity"])
        # Block 1 periodic: proved where block 1 ends with a wavelet, j_1 = 0; (0, 1) and (1, 1)
        # end with the low-pass filter in block 1 and are centred.
        expected = {(0, 0): False, (1, 0): False, (0, 1): True, (1, 1): True}
        assert windows["centred"] == expected


class TestMixedScale:
    """A mixed scale of a tensor product is a wavelet map (M-COV, "What the plan centres"; the
    maintainer's decision of 11 December 2026): its S1 is not centred, S1 = ⟨|W|⟩ over the
    window of its own map, while its S2 is corrected where its mean is not proved zero.

    The case ``tensor-prod-open``, scale (0, 1): a wavelet in block 0, not periodic, and the
    low-pass filter in block 1, so the plan proves nothing and the level is centred."""

    @staticmethod
    def _auto_at_mixed_scale(family: Any) -> Any:
        """The auto terms of S1 or S2 at the scale (0, 1), ``(Nb, Nc, L0, 1)``: the channel
        diagonal, orientation 0 of the low-pass block."""
        diagonal = np.diagonal(family, axis1=1, axis2=2)  # (Nb, *J', *L, Nc)
        return np.moveaxis(diagonal[:, 0, 1, :, :1], -1, 1)

    def test_its_s1_is_not_centred(self) -> None:
        maps, windows = _maps_and_windows(CASES["tensor-prod-open"])
        w, window = maps["first"][0, 1], windows["S1"][0, 1]
        expected = np.abs(w)[..., window].mean(axis=-1)  # (Nb, Nc, L0, 1)
        centred = np.abs(w - w[..., window].mean(axis=-1)[..., None, None, None])
        centred_mean = centred[..., window].mean(axis=-1)
        actual = self._auto_at_mixed_scale(_statistics(CASES["tensor-prod-open"])["S1"])
        _close(actual, expected)
        # Centring would change it: the mean of the map is not zero here. A lower bound on the
        # effect, far above rounding, not a tolerance; the comparison above uses tolerances.toml.
        assert np.abs(centred_mean - expected).max() > 1e-6 * np.abs(expected).max()

    def test_its_s2_is_corrected(self) -> None:
        maps, windows = _maps_and_windows(CASES["tensor-prod-open"])
        assert windows["centred"][0, 1]
        w, window = maps["first"][0, 1], windows["S2"][0, 1]
        expected = _direct_covariance(w, w, window)
        raw = (np.abs(w) ** 2)[..., window].mean(axis=-1)
        actual = self._auto_at_mixed_scale(_statistics(CASES["tensor-prod-open"])["S2"])
        _close(actual, expected)
        # The correction matters: a lower bound on its effect, not a tolerance.
        assert np.abs(raw - expected).max() > 1e-6 * np.abs(expected).max()


# ---------------------------------------------------------------------- the windows


@pytest.mark.maths("M-WIN")
class TestWindows:
    """One window per pair: S1 and S2 over the window of their map W_j x; S3 and S4 over the
    window of their pair, the rectangle of the larger of the two widths of M-CROP (per block on a
    tensor product) without the invalid pixels of either map. The windows of the maps are checked
    here, apart from the direct check, which builds each pair's from them."""

    @staticmethod
    def _rectangle(shape: tuple[int, ...], widths: tuple[int, ...]) -> Bool:
        """The rectangle of ``shape`` without ``widths[i]`` pixels at both ends of axis i."""
        out = np.zeros(shape, dtype=bool)
        out[tuple(slice(w, n - w) for n, w in zip(shape, widths, strict=True))] = True
        return out

    def test_each_pair_takes_the_larger_width_of_its_two_maps(self) -> None:
        """At 32² with J = 3 the widths of M-CROP are 2 for W_j x, 3 for ψ ⋆ D U_{j2} x with
        j3 - j2 ≤ 1 and 2 with j3 - j2 = 2. At level 2, S4 of the arms (0, 0) has a width of 2,
        where a window common to the level would crop 3."""
        maps = cartesian.spec_maps_cartesian(np.zeros((1, 1, 32, 32)), 2, 3, 4, False)
        windows = cartesian.spec_windows_centred_cartesian((32, 32), 3, 4, False, maps)
        two_1, three_1 = self._rectangle((16, 16), (2, 2)), self._rectangle((16, 16), (3, 3))
        two_2, three_2 = self._rectangle((8, 8), (2, 2)), self._rectangle((8, 8), (3, 3))
        np.testing.assert_array_equal(windows["first"][1], two_1)
        np.testing.assert_array_equal(windows["second"][0, 1], three_1)
        np.testing.assert_array_equal(windows["second"][0, 2], two_2)
        np.testing.assert_array_equal(windows["second"][1, 2], three_2)
        np.testing.assert_array_equal(windows["S1"][1], two_1)
        np.testing.assert_array_equal(windows["S2"][1], two_1)
        np.testing.assert_array_equal(windows["S3"][0, 1], three_1)
        np.testing.assert_array_equal(windows["S3"][0, 2], two_2)
        np.testing.assert_array_equal(windows["S4"][0, 0, 2], two_2)
        np.testing.assert_array_equal(windows["S4"][0, 1, 2], three_2)

    def test_the_windows_of_open_masked_1d_data(self) -> None:
        """``1d-open-mask``, level 1, 32 pixels: the widths of M-CROP in 1D (2 for W_j x and
        for ψ ⋆ D U_{j2} x with j3 > j2, 3 with j3 = j2), each window without the invalid pixels
        of its own map, and the pairs their intersection."""
        maps, windows = _maps_and_windows(CASES["1d-open-mask"])
        two, three = self._rectangle((32,), (2,)), self._rectangle((32,), (3,))
        band, arm_0, arm_1 = maps["mask1"][1], maps["mask2"][0, 1], maps["mask2"][1, 1]
        np.testing.assert_array_equal(windows["first"][1], two & ~band)
        np.testing.assert_array_equal(windows["second"][0, 1], two & ~arm_0)
        np.testing.assert_array_equal(windows["second"][1, 1], three & ~arm_1)
        np.testing.assert_array_equal(windows["S2"][1], two & ~band)
        np.testing.assert_array_equal(windows["S3"][0, 1], two & ~(arm_0 | band))
        np.testing.assert_array_equal(windows["S4"][0, 1, 1], three & ~(arm_0 | arm_1))

    @pytest.mark.parametrize("name", MASKED_PERIODIC_CASES)
    def test_on_periodic_data_with_a_mask_the_windows_are_those_of_1_0_0(self, name: str) -> None:
        """No border on periodic data: S2 runs over the valid pixels of its map (the S2 window of
        1.0.0), and S3 and S4 over the windows of the pairs of 1.0.0, the union of the masks of
        the two maps (M-MASK, OP-35; on a tensor product the windows of M-MASK-TENSORPROD built
        by the oracle of 1.0.0)."""
        case = CASES[name]
        maps, windows = _maps_and_windows(case)
        s3_windows, s4_windows = _pair_windows_1_0_0(case, maps)
        mask1 = maps["mask1"]
        for key, mask in mask1.items() if isinstance(mask1, dict) else enumerate(mask1):
            np.testing.assert_array_equal(windows["S2"][key], ~mask)
        assert windows["S3"].keys() == s3_windows.keys()
        assert windows["S4"].keys() == s4_windows.keys()
        for key, window in s3_windows.items():
            np.testing.assert_array_equal(windows["S3"][key], window)
        for key, window in s4_windows.items():
            np.testing.assert_array_equal(windows["S4"][key], window)

    def test_a_pair_drops_the_invalid_pixels_of_both_maps(self) -> None:
        """``1d-periodic-scatter``, S4 of the arms j1 = 0 and j2 = 1 at level 1: neither arm's
        mask contains the other's, so the window of the pair, without the invalid pixels of
        both (M-MASK, OP-35), keeps fewer pixels than either mask alone would leave."""
        maps, windows = _maps_and_windows(CASES["1d-periodic-scatter"])
        first, second = maps["mask2"][0, 1], maps["mask2"][1, 1]
        nested = (
            "precondition of the case: the masks of the two arms are nested; choose missing "
            "pixels for which each holds pixels the other lacks."
        )
        assert (first & ~second).any(), nested
        assert (second & ~first).any(), nested
        expected = ~(first | second)
        assert expected.any()
        np.testing.assert_array_equal(windows["S4"][0, 1, 1], expected)

    def test_each_pair_takes_the_larger_width_per_block_tensor_prod(self) -> None:
        """``tensor-prod-open``, level (0, 0), 8 pixels per axis: in each block, W_j x crops 2
        and ψ ⋆ U_j at its own level 3 (M-CROP): S1 and S2 crop 2, S3 and S4 3."""
        _, windows = _maps_and_windows(CASES["tensor-prod-open"])
        three = self._rectangle((8, 8, 8), (3, 3, 3))
        two = self._rectangle((8, 8, 8), (2, 2, 2))
        np.testing.assert_array_equal(windows["S1"][0, 0], two)
        np.testing.assert_array_equal(windows["S2"][0, 0], two)
        np.testing.assert_array_equal(windows["S3"][(0, 0), (0, 0)], three)
        np.testing.assert_array_equal(windows["S4"][(0, 0), (0, 0), (0, 0)], three)

    def test_a_proved_level_has_the_same_windows(self) -> None:
        """``tensor-prod-mixed-periodicity``, level (0, 0), 8 pixels per axis: proved, since
        block 1 is periodic, and its windows follow the same rule as a corrected level. Block 0
        is open: W_j x crops 2 there and ψ ⋆ U_j 3 (M-CROP); block 1 crops nothing. S2 keeps the
        window of W_j x; S3 and S4 that of their two maps, the larger width along block 0."""
        _, windows = _maps_and_windows(CASES["tensor-prod-mixed-periodicity"])
        two = np.zeros((8, 8, 8), dtype=bool)
        two[2:6, 2:6, :] = True
        three = np.zeros((8, 8, 8), dtype=bool)
        three[3:5, 3:5, :] = True
        np.testing.assert_array_equal(windows["S1"][0, 0], two)
        np.testing.assert_array_equal(windows["S2"][0, 0], two)
        np.testing.assert_array_equal(windows["S3"][(0, 0), (0, 0)], three)
        np.testing.assert_array_equal(windows["S4"][(0, 0), (0, 0), (0, 0)], three)

    @pytest.mark.parametrize(("family", "level_axis"), [("S2", 3), ("S3", 4), ("S4", 5)])
    def test_an_empty_window_gives_nan(self, family: str, level_axis: int) -> None:
        """At 16² with J = 3, level 2 is 4 x 4 and the window of each of its pairs, 2 or 3 px
        on each side, is empty: its S2, S3 and S4 are NaN; the finer levels are not.
        ``level_axis`` is the axis of the scale of the level, j for S2 and j3 for S3 and S4."""
        actual = cartesian.spec_statistics_centred_cartesian(X2D, 2, 3, 4, False)[family]
        assert np.isnan(np.take(actual, 2, axis=level_axis)).all()
        assert np.isfinite(np.take(actual, 1, axis=level_axis)).any()


class TestOnePixel:
    """A window of one pixel leaves its coefficients out, NaN, as an empty one does (M-COV, "The
    window"; the maintainer's decisions of 16 December 2026): a covariance would be 0 whatever the
    data, and S1 the value of a single pixel. S1 and S2 share the window of their map, so they are
    left out together, whatever its last filter."""

    # The values at the pixels 0, 1 and 2, worked out by hand over the pixels 0 and 1: the second
    # moment G = ((1+2i)·2 + 3·(-4i)) / 2 = 1 - 4i, and the means 2 + i and 1 + 2i.
    A, B = np.array([[1.0 + 2.0j, 3.0, 5.0]]), np.array([[2.0, 4.0j, 7.0]])

    @pytest.mark.parametrize(
        ("window", "correct", "expected"),
        [
            ([False, False, False], True, np.nan),
            ([False, False, False], False, np.nan),
            ([False, True, False], True, np.nan),
            ([False, True, False], False, np.nan),
            ([True, True, False], True, (1.0 - 4.0j) - (2.0 + 1.0j) * (1.0 - 2.0j)),
            ([True, True, False], False, 1.0 - 4.0j),
        ],
        ids=["0-corrected", "0-proved", "1-corrected", "1-proved", "2-corrected", "2-proved"],
    )
    def test_a_covariance_needs_two_pixels(
        self, window: list[bool], correct: bool, expected: complex
    ) -> None:
        actual = common.spec_covariance_window(self.A, self.B, np.array(window), correct)
        _close(actual, [expected])

    @pytest.mark.parametrize(
        ("window", "expected"),
        [([False, False, False], np.nan), ([False, True, False], np.nan), ([True, True, False], 2)],
        ids=["0", "1", "2"],
    )
    def test_s1_needs_two_pixels(self, window: list[bool], expected: float) -> None:
        first = np.array([[1.0, 3.0, 5.0]])
        _close(common.spec_first_moment_window(first, np.array(window)), [expected])

    def test_a_wavelet_scale_over_one_pixel_is_left_out(self) -> None:
        """1D, open, 32 pixels, J = 3, pixels 7 to 9 missing: the window of W_2 x keeps one
        pixel. Its S1 and its S2 are NaN, not 0 for S2, so that what M-NORM divides by that S2 is
        NaN: S1 and S2 at j = 2, S3 with j2 or j3 = 2, S4 with j1 or j2 = 2. Nothing is infinite."""
        invalid = _mask((32,), [(7,), (8,), (9,)])
        case = {"geometry": "cartesian", "x": X_LARGE_1D[..., :32], "ndim": 1, "J": 3, "L": 2,
                "pbc": False, "invalid": invalid}  # fmt: skip
        _, windows = _maps_and_windows(case)
        assert [int(w.sum()) for w in windows["first"]] == [21, 7, 1], "precondition of the case"
        stats = _statistics(case)
        upper = np.triu(np.ones((2, 2), dtype=bool))  # S1 and S2 hold the pairs c1 ≤ c2
        for family in ("S1", "S2"):
            assert np.isfinite(stats[family][:, upper, :2]).all()
            assert np.isnan(stats[family][:, :, :, 2]).all()
        normalized = common.spec_normalize(stats, common.spec_reference(stats))
        assert np.isnan(normalized["S1"][:, :, :, 2]).all()
        assert np.isnan(normalized["S2"][:, :, :, 2]).all()
        assert np.isnan(normalized["S3"][:, :, :, 2]).all()
        assert np.isnan(normalized["S3"][:, :, :, :, 2]).all()
        assert np.isnan(normalized["S4"][:, :, :, 2]).all()
        assert np.isnan(normalized["S4"][:, :, :, :, 2]).all()
        assert np.isfinite(normalized["S1"][:, upper, :2]).all()
        families = ("var", *SCATTERING)
        assert not any(np.isinf(stats[f]).any() for f in families)
        assert not any(np.isinf(normalized[f]).any() for f in families)

    def test_the_s1_of_the_low_pass_map_needs_two_pixels_tensor_prod(self) -> None:
        """Sizes 2 x 2 and 2 with J = (1, 1), open: the map with the low-pass filter in every block
        has one pixel at its level, so it is X - ⟨X⟩ = 0 and its S1 is left out."""
        x = RNG.standard_normal((1, 2, 2, 2, 2))
        case = {"geometry": "tensor_prod", "x": x, "J": (1, 1), "L": (4, 2),
                "pbc": (False, False), "lowpass": (True, True)}  # fmt: skip
        _, windows = _maps_and_windows(case)
        assert windows["S1"][1, 1].sum() == 1, "precondition of the case"
        stats = _statistics(case)
        assert np.isnan(stats["S1"][:, :, :, 1, 1]).all()
        assert np.isnan(stats["S2"][:, :, :, 1, 1]).all()

    def test_a_mixed_scale_over_one_pixel_is_left_out_tensor_prod(self) -> None:
        """Sizes 2 x 2 and 5, open, the low-pass filter in block 0 only: at the scale (1, 0), the
        low-pass filter then a wavelet, the map has one pixel in its window. It is a wavelet map,
        not centred, whose modulus is not 0: its S1 is left out all the same, with its S2."""
        x = RNG.standard_normal((1, 2, 2, 2, 5))
        case = {"geometry": "tensor_prod", "x": x, "J": (1, 1), "L": (4, 2),
                "pbc": (False, False), "lowpass": (True, False)}  # fmt: skip
        maps, windows = _maps_and_windows(case)
        window = windows["S1"][1, 0]
        assert window.sum() == 1, "precondition of the case"
        stats = _statistics(case)
        assert (np.abs(maps["first"][1, 0][..., window]) > 0).all()
        assert np.isnan(stats["S1"][:, :, :, 1, 0]).all()
        assert np.isnan(stats["S2"][:, :, :, 1, 0]).all()

    @pytest.mark.parametrize(
        ("case", "n_pixels"),
        [
            ({"geometry": "cartesian", "x": X2D[..., :5, :5], "ndim": 2, "J": 1, "L": 4,
              "pbc": False}, [1]),
            ({"geometry": "cartesian", "x": X2D[..., :5, :6], "ndim": 2, "J": 1, "L": 4,
              "pbc": False}, [2]),
            ({"geometry": "healpix", "x": X_LARGE_1D[..., :4], "nside": 2, "J": 2, "L": 4,
              "cell_ids": np.arange(4)}, [4, 1]),
            ({"geometry": "tensor_prod", "x": X_ONE_TENSOR_PROD, "J": (1, 1), "L": (4, 2),
              "pbc": (False, False), "lowpass": (False, False)}, [1]),
            ({"geometry": "tensor_prod", "x": X_ONE_TENSOR_PROD[..., :1], "J": (1, 1), "L": (4, 2),
              "pbc": (False, True), "lowpass": (False, False)}, [1]),
        ],
        ids=["2d-one", "2d-two", "healpix-one", "tensor-prod-one", "tensor-prod-one-periodic"],
    )  # fmt: skip
    def test_a_wavelet_scale_needs_two_pixels(
        self, case: dict[str, Any], n_pixels: list[int]
    ) -> None:
        """S1 and S2 of each scale are finite over two pixels or more, both NaN over one. 2D, open,
        J = 1: 5 x 5 leaves one pixel and 5 x 6 two, 2 cut on each side. HEALPix, the 4 children of
        one pixel of nside 1, J = 2: level 1 has one pixel. Tensor products, J = (1, 1): 5 x 5 and
        5, both open, and 5 x 5, open, with a periodic block of one pixel, where the plan proves a
        zero mean."""
        _, windows = _maps_and_windows(case)
        first = windows["first"]
        kept = [int(w.sum()) for w in (first.values() if isinstance(first, dict) else first)]
        assert kept == n_pixels, "precondition of the case"
        stats = _statistics(case)
        upper = np.triu(np.ones((2, 2), dtype=bool))
        s1_s2 = np.stack([stats["S1"], stats["S2"]], axis=-1)[:, upper]  # (Nb, pairs, j, …)
        expected = np.reshape(np.array(n_pixels) > 1, (-1, *(1,) * (s1_s2.ndim - 3)))
        np.testing.assert_array_equal(np.isfinite(s1_s2), np.broadcast_to(expected, s1_s2.shape))


@pytest.mark.maths("M-WIN")
class TestMaskThatEmptiedTheLevel:
    """The case that led to one window per pair (the maintainer's decision of 14 December 2026):
    ``scattering_2d standardized``, 32², open, J = 3, the mask ``scatter_hole``."""

    def test_s2_is_finite_wherever_s1_is(self) -> None:
        """At scale 1 the arm ψ ⋆ D U_0 keeps no pixel, so a window common to the level would be
        empty and S2 NaN, while S1 keeps pixels. With one window per pair, S2 is finite wherever
        S1 is."""
        case = CASES["2d-open-scatter-hole"]
        _, windows = _maps_and_windows(case)
        level_1 = windows["first"][1] & windows["second"][0, 1] & windows["second"][1, 1]
        precondition = (
            "precondition of the case: the window common to level 1 is empty and that of S1 is "
            "not; the mask of the reference configuration no longer shows the point."
        )
        assert windows["first"][1].any(), precondition
        assert not level_1.any(), precondition
        stats = _statistics(case, standardize=True)
        np.testing.assert_array_equal(np.isfinite(stats["S2"]), np.isfinite(stats["S1"]))
        assert np.isfinite(stats["S2"][:, :, :, 1]).all()
