"""The oracle of the orientation reductions made consistent with the conjugation across π,
M-RED-CONJUGATION (``docs/maths.md`` §1.20; register card LF32), with its independent check. The
engine is compared with it by ``tests/statistics/test_reductions.py``.

The independent check is the one the card names in "Done when", and M-RED-CONJUGATION in "Checked
by", on seeded data in 2D, in 1D and on HEALPix:

- **``iso``** is the average over the 2L orientations of the last filter over [0, 2π), summed
  here entry by entry on the grids extended by conjugation, and it is invariant under the action
  of a rotation by π/L on the coefficients, where the average of 1.0.0 is not (``TestIso``);
- **in 1D**, ``iso`` and ``angular_fourier`` with L = 2 give the statistics of L = 1 on the same
  data (``TestOneDimension``);
- **``angular_fourier`` without ``iso``** is NumPy's FFT of the grids extended by conjugation,
  over √2; its even harmonics are those of the real parts and its odd harmonics carry the
  imaginary parts; the squares of the harmonics sum to those of the coefficients; a rotation by
  π/L multiplies each harmonic by a phase (``TestAngularFourier``);
- **the canonical set of the reduced families**: each entry left out is its kept entry,
  conjugated or with the opposite sign as the sets say; the kept entries have distinct values
  and no part that is null; the vector rebuilds the reduced statistics; its length is that of
  the statistics before an invertible reduction, and the closed form of ``iso`` (``TestSets``).

The statistics are those of the oracle of each geometry, not reduced: ``spec_apply`` and
``spec_apply_healpix`` return the full grids. Comparisons of two float64 computations use
``[rounding.float64]`` of ``tests/tolerances.toml``, atol relative to the largest expected value.

A disagreement is a finding about the entry or the oracle: do not change the oracle or a test to
make them agree; report the case to a maintainer (the card has no issue yet).
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from estel._spec import cartesian, common, healpix
from tests._tolerances import ROUNDING

# In one worker: the tests share ``_case`` and ``_reduced``, computed once per process.
pytestmark = [
    pytest.mark.maths("M-RED-CONJUGATION"),
    pytest.mark.xdist_group("spec_reductions_conjugation"),
]
SCATTERING = ("S1", "S2", "S3", "S4")


def _close(actual: Any, expected: Any) -> None:
    """Equal to float64 rounding, ``[rounding.float64]`` of ``tests/tolerances.toml``, atol
    relative to the largest expected value; NaN at the same positions."""
    rtol, atol = ROUNDING["float64"]
    expected = np.asarray(expected)
    finite = np.abs(expected[~np.isnan(expected)])
    scale = float(finite.max()) if finite.size else 1.0
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * scale, equal_nan=True)


# ---------------------------------------------------------------------- the cases
#
# Small fields of two correlated channels and two batch elements. Each case is (statistics, J, L,
# rotation, cross_matrix): the full grids of the oracle of its geometry, not reduced, and whether
# its orientations are rotations (2D, HEALPix) or not (1D).


def _field(seed: int, *spatial: int) -> Any:
    x = np.random.default_rng(seed).standard_normal((2, 2, *spatial)) + 0.5
    x[:, 1] = 0.6 * x[:, 0] + 0.8 * x[:, 1]
    return x


def _mask(shape: tuple[int, ...], *pixels: tuple[int, ...]) -> Any:
    out = np.zeros(shape, dtype=bool)
    for pixel in pixels:
        out[pixel] = True
    return out


Case = tuple[dict[str, Any], int, int, bool, Any]


def _cartesian(
    ndim: int,
    size: int,
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    pbc: bool,
    mask: Any = None,
    norm: str = "none",
    cross_matrix: Any = None,
) -> Case:
    x = _field(11 + ndim + L, *(size,) * ndim)
    ref = None
    if norm == "ref":  # the reference of another field, as the loss of a synthesis uses it
        other = _field(5, *(size,) * ndim)
        ref = cartesian.spec_apply(other, ndim, pbc, mask, J, L, norm="self")["reference"]
    stats = cartesian.spec_apply(
        x, ndim, pbc, mask, J, L, norm=norm, ref=ref, cross_matrix=cross_matrix
    )
    return stats, J, L, ndim == 2, cross_matrix


def _healpix() -> Case:
    x = _field(31, 12 * 8 * 8)
    mask = _mask((12 * 8 * 8,), (5,), (6,), (300,))
    return healpix.spec_apply_healpix(x, mask=mask, J=2, L=4, norm="none"), 2, 4, True, None


CASES: dict[str, Callable[[], Case]] = {
    "2d_periodic": lambda: _cartesian(2, 16, 2, 4, True),
    "2d_open_mask_normalised": lambda: _cartesian(
        2, 16, 2, 4, False, _mask((16, 16), (3, 4), (3, 5), (9, 12)), norm="ref"
    ),
    "2d_three_orientations": lambda: _cartesian(2, 16, 2, 3, True),
    "2d_cross_pair_alone": lambda: _cartesian(
        2, 16, 2, 4, True, cross_matrix=[[False, True], [False, True]]
    ),
    "healpix_mask": _healpix,
    "1d_L1": lambda: _cartesian(1, 32, 3, 1, True),
    "1d_L2_open_mask": lambda: _cartesian(1, 32, 3, 2, False, _mask((32,), (7,), (20,))),
}
ROTATIONS = [name for name in CASES if not name.startswith("1d")]
MISSING_ENTRIES = ("2d_open_mask_normalised", "1d_L2_open_mask")
"""The cases where a mean has no valid pixel: some entries that exist are NaN (M-FLAT)."""

REDUCTIONS: dict[str, dict[str, Any]] = {
    "iso": {"iso": True},
    "iso+angular": {"iso": True, "angular_fourier": True},
    "iso+scale": {"iso": True, "scale_cosine": True},
    "iso+angular+scale": {"iso": True, "angular_fourier": True, "scale_cosine": True},
    "angular": {"angular_fourier": True},
    "angular_3_harmonics": {"angular_fourier": True, "angular_harmonics": 3},
    "iso+angular_3_harmonics+scale_dj": {
        "iso": True,
        "angular_fourier": True,
        "angular_harmonics": 3,
        "scale_cosine": True,
        "scale_harmonics": 1,
        "dj": 1,
    },
}


@functools.cache
def _case(name: str) -> Case:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return CASES[name]()


def _reduce(
    stats: dict[str, Any],
    rotation: bool,
    iso: bool = False,
    angular_fourier: bool = False,
    angular_harmonics: int | None = None,
    scale_cosine: bool = False,
    scale_harmonics: int | None = None,
    dj: int | None = None,
) -> dict[str, Any]:
    """The reductions in the order of M-ORDER, with the functions of M-RED-CONJUGATION."""
    out = stats
    if iso:
        out = common.spec_iso_conjugation(out, rotation=rotation)
    if angular_fourier:
        out = common.spec_angular_fourier_conjugation(
            out, angular_harmonics, iso, rotation=rotation
        )
    if scale_cosine:
        out = common.spec_scale_cosine_lowpass(out, scale_harmonics, dj)
    return out


@functools.cache
def _reduced(name: str, reduction: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """The reduced statistics of a case and their canonical sets."""
    stats, J, L, rotation, cross_matrix = _case(name)  # noqa: N806
    sets = common.spec_canonical_sets_reduced(
        J, L, rotation, 2, cross_matrix, **REDUCTIONS[reduction]
    )
    return _reduce(stats, rotation, **REDUCTIONS[reduction]), sets


def _wavelet(x: Any, family: str) -> Any:
    """The entries of a full grid whose filters are all wavelets: the scales below J."""
    return np.asarray(x)[(slice(None),) * 3 + (slice(-1),) * common.N_SCALE_AXES[family]]


def _full_turn(x: Any) -> Any:
    """A grid of wavelet terms with the orientations of its last filter over [0, 2π): the
    entries of l + L are the conjugates of those of l (M-RED-CONJUGATION, "Band orientation")."""
    return np.concatenate([x, np.conj(x)], axis=-1)


def _turned(stats: dict[str, Any]) -> dict[str, Any]:
    """The action of a rotation by π/L on the coefficients (LF32, "Done when"): every
    orientation shifted by one, the orientation of the last filter that passes L conjugated. A
    filter at J has no orientation."""
    out = dict(stats)
    for family in SCATTERING:
        x = np.asarray(stats[family])
        n_axes = common.N_ORIENTATION_AXES[family]
        scale_shape = x.shape[3 : 3 + common.N_SCALE_AXES[family]]
        top = scale_shape[0] - 1
        turned = np.full_like(x, np.nan)
        for scales in np.ndindex(*scale_shape):
            term = x[(slice(None),) * 3 + scales]
            for axis, scale in zip(range(-n_axes, 0), scales[-n_axes:], strict=True):
                if scale != top:
                    term = np.roll(term, 1, axis=axis)
            if scales[-1] != top:
                term = np.concatenate([np.conj(term[..., :1]), term[..., 1:]], axis=-1)
            turned[(slice(None),) * 3 + scales] = term
        out[family] = turned
    return out


# ---------------------------------------------------------------------- iso


class TestIso:
    @pytest.mark.parametrize("name", ROTATIONS)
    def test_is_the_average_over_the_orientations_of_the_full_turn(self, name: str) -> None:
        """The wavelet terms: the mean over the 2L orientations of the last filter over
        [0, 2π), the first filters at fixed differences of orientations, summed here entry by
        entry on the grids extended by conjugation."""
        stats, _, L, _, _ = _case(name)  # noqa: N806
        iso = common.spec_iso_conjugation(stats, rotation=True)
        for family in ("S1", "S2"):
            assert not np.iscomplexobj(iso[family])
            mean = _full_turn(_wavelet(stats[family], family)).mean(axis=-1)
            _close(_wavelet(iso[family], family), mean.real)
            assert np.nanmax(np.abs(mean.imag)) <= ROUNDING["float64"][1] * np.nanmax(np.abs(mean))
        s3 = _full_turn(_wavelet(stats["S3"], "S3"))
        s4 = _full_turn(_wavelet(stats["S4"], "S4"))
        iso3 = np.zeros((*s3.shape[:-2], L), dtype=complex)
        iso4 = np.zeros((*s4.shape[:-3], L, L), dtype=complex)
        for l3 in range(2 * L):
            for d3 in range(L):
                iso3[..., d3] += s3[..., (l3 - d3) % L, l3] / (2 * L)
                for d2 in range(L):
                    iso4[..., d2, d3] += s4[..., (l3 - d3) % L, (l3 - d3 + d2) % L, l3] / (2 * L)
        for family, expected in (("S3", iso3), ("S4", iso4)):
            assert not np.iscomplexobj(iso[family])
            _close(_wavelet(iso[family], family), expected.real)
            # The mean over the full turn is real: each term comes with its conjugate.
            scale = np.nanmax(np.abs(expected))
            assert np.nanmax(np.abs(expected.imag)) <= ROUNDING["float64"][1] * scale

    @pytest.mark.parametrize("name", ROTATIONS)
    def test_a_term_at_the_low_pass_scale_is_averaged_over_its_first_filters(
        self, name: str
    ) -> None:
        """A last filter at J has no orientation: the term, real already, is averaged over the
        orientations of its first filters at fixed differences, summed here entry by entry, at
        the difference 0 along the axis of a filter at J (M-LOWPASS, "Reductions")."""
        stats, J, L, _, _ = _case(name)  # noqa: N806
        iso = common.spec_iso_conjugation(stats, rotation=True)
        for family in ("S1", "S2"):
            _close(iso[family][:, :, :, J], stats[family][:, :, :, J, 0].real)
        s3, s4 = stats["S3"], stats["S4"]
        iso3 = np.full_like(iso["S3"][:, :, :, :, J], np.nan)
        iso4 = np.full_like(iso["S4"][:, :, :, :, :, J], np.nan)
        iso3[:, :, :, J, 0] = s3[:, :, :, J, J, 0, 0].real
        iso4[:, :, :, J, J, 0, 0] = s4[:, :, :, J, J, J, 0, 0, 0].real
        for j in range(J):
            iso3[:, :, :, j, 0] = sum(s3[:, :, :, j, J, ell, 0].real for ell in range(L)) / L
            iso4[:, :, :, j, J, 0, 0] = (
                sum(s4[:, :, :, j, J, J, ell, 0, 0].real for ell in range(L)) / L
            )
            for j2, d2 in np.ndindex(J, L):
                iso4[:, :, :, j, j2, d2, 0] = (
                    sum(s4[:, :, :, j, j2, J, ell, (ell + d2) % L, 0].real for ell in range(L)) / L
                )
        _close(iso["S3"][:, :, :, :, J], iso3)
        _close(iso["S4"][:, :, :, :, :, J], iso4)
        assert not np.isnan(iso3).all()

    @pytest.mark.parametrize("name", ROTATIONS)
    def test_is_invariant_under_a_rotation_by_pi_over_l(self, name: str) -> None:
        stats, *_ = _case(name)
        turned = _turned(stats)
        iso, iso_turned = (common.spec_iso_conjugation(s, rotation=True) for s in (stats, turned))
        before = common.spec_iso_lowpass(stats)
        before_turned = common.spec_iso_lowpass(turned)
        for family in SCATTERING:
            _close(iso_turned[family], iso[family])
            # The real parts of the average of 1.0.0 are these values; its imaginary parts,
            # those of S3, S4 and of the cross S1 and S2, change by more than a tenth of their
            # size (OP-5).
            _close(before_turned[family].real, iso[family])
            change = np.nanmax(np.abs(before_turned[family].imag - before[family].imag))
            assert change > 0.1 * np.nanmax(np.abs(before[family].imag)) > 0.0

    def test_keeps_the_values_of_one_orientation(self) -> None:
        """With L = 1 in 2D the average over [0, 2π) has two terms, a coefficient and its
        conjugate: the real part of each coefficient."""
        x = _field(3, 8, 8)
        stats = cartesian.spec_apply(x, 2, True, None, 2, 1, norm="none")
        iso = common.spec_iso_conjugation(stats, rotation=True)
        for family, n_axes in common.N_ORIENTATION_AXES.items():
            first: Any = (..., *(0,) * n_axes)
            _close(iso[family].reshape(stats[family][first].shape), stats[family][first].real)


# ---------------------------------------------------------------------- 1D


class TestOneDimension:
    @pytest.mark.parametrize("pbc", [True, False])
    def test_two_orientations_give_the_statistics_of_one(self, pbc: bool) -> None:
        """LF32, question 2: on the same data, ``iso`` with L = 2 is ``iso`` with L = 1, which
        changes no value (M-WAV-1D); and so is ``angular_fourier``, with or without ``iso``."""
        x = _field(41, 32)
        one = cartesian.spec_apply(x, 1, pbc, None, 3, 1, norm="none")
        two = cartesian.spec_apply(x, 1, pbc, None, 3, 2, norm="none")
        for reduction in ("iso", "iso+angular", "angular", "iso+angular+scale"):
            reduced_one = _reduce(one, False, **REDUCTIONS[reduction])
            reduced_two = _reduce(two, False, **REDUCTIONS[reduction])
            for family in SCATTERING:
                assert reduced_two[family].shape == reduced_one[family].shape
                _close(reduced_two[family], reduced_one[family])
        iso = common.spec_iso_conjugation(two, rotation=False)
        angular = common.spec_angular_fourier_conjugation(two, rotation=False)
        for family in SCATTERING:
            # No average and no transform: the entries of l = 0 of L = 1, complex as they are.
            _close(iso[family].reshape(-1), one[family].reshape(-1))
            _close(angular[family], one[family])
        assert np.nanmax(np.abs(iso["S3"].imag)) > 1e-3 * np.nanmax(np.abs(iso["S3"]))

    def test_sets_of_two_orientations_are_those_of_one(self) -> None:
        for reduction, options in REDUCTIONS.items():
            one = common.spec_canonical_sets_reduced(3, 1, False, 2, **options)
            two = common.spec_canonical_sets_reduced(3, 2, False, 2, **options)
            for family in SCATTERING:
                for key, value in one[family].items():
                    assert (two[family][key] == value).all(), (reduction, family, key)


# ---------------------------------------------------------------------- angular_fourier


class TestAngularFourier:
    @pytest.mark.parametrize("name", ROTATIONS)
    def test_without_iso_is_the_transform_over_the_full_turn(self, name: str) -> None:
        """The wavelet terms: NumPy's orthonormal FFT of the grid extended by conjugation, over
        the L orientations of each first filter and the 2L of the last one, over √2. The even
        harmonics of the last filter are those of 1.0.0 of the real parts: NumPy's orthonormal
        FFT over the L orientations of every filter."""
        stats, *_ = _case(name)
        angular = common.spec_angular_fourier_conjugation(stats, rotation=True)
        for family, n_axes in (("S3", 2), ("S4", 3)):
            x, axes = _wavelet(stats[family], family), tuple(range(-n_axes, 0))
            found = _wavelet(angular[family], family)
            _close(found, np.fft.fftn(_full_turn(x), axes=axes, norm="ortho") / np.sqrt(2))
            _close(found[..., 0::2], np.fft.fftn(x.real, axes=axes, norm="ortho"))
        for family in ("S1", "S2"):  # not transformed (M-RED-ANG)
            np.testing.assert_array_equal(angular[family], stats[family])

    @pytest.mark.parametrize("name", ROTATIONS)
    def test_the_squares_of_the_harmonics_sum_to_those_of_the_coefficients(self, name: str) -> None:
        """On the full grids, without ``iso``, for each group of scales: the terms whose last
        filter is a wavelet and those whose last filter is at J keep one weight (M-RED-CONJUGATION,
        "The squares")."""
        stats, *_ = _case(name)
        angular = common.spec_angular_fourier_conjugation(stats, rotation=True)
        for family, n_axes in (("S3", 2), ("S4", 3)):
            of_harmonics, of_terms = (
                np.nansum(np.abs(s[family]) ** 2, axis=tuple(range(-n_axes, 0)))
                for s in (angular, stats)
            )
            _close(of_harmonics, of_terms)
            assert (of_terms[..., -1] > 0).any()  # the last filter at J
            assert (of_terms[..., :-1] > 0).any()

    @pytest.mark.parametrize("after_iso", [False, True])
    @pytest.mark.parametrize("name", ROTATIONS)
    def test_a_term_with_a_filter_at_the_low_pass_scale(self, name: str, after_iso: bool) -> None:
        """NumPy's orthonormal FFT over the axes of the wavelets alone; along the axis of a
        filter at J, the harmonic 0 holds the term and the others are NaN (M-LOWPASS)."""
        stats, J, *_ = _case(name)  # noqa: N806
        if after_iso:
            stats = common.spec_iso_conjugation(stats, rotation=True)
        angular = common.spec_angular_fourier_conjugation(stats, after_iso=after_iso, rotation=True)
        for family, n_axes in (("S3", 2 - after_iso), ("S4", 3 - after_iso)):
            x, found = stats[family], angular[family]
            for scales in np.ndindex(*(J + 1,) * common.N_SCALE_AXES[family]):
                if scales[-1] < J:
                    continue
                at: Any = (slice(None),) * 3 + scales
                wavelets = [j < J for j in scales[-n_axes:]]
                axes = tuple(axis - n_axes for axis in range(n_axes) if wavelets[axis])
                index = (..., *(slice(None) if w else slice(1) for w in wavelets))
                expected = np.full_like(found[at], np.nan)
                term = x[at][index]
                expected[index] = np.fft.fftn(term, axes=axes, norm="ortho") if axes else term
                _close(found[at], expected)

    @pytest.mark.parametrize("name", ROTATIONS)
    def test_even_harmonics_carry_the_real_parts_and_odd_harmonics_the_imaginary_parts(
        self, name: str
    ) -> None:
        stats, *_ = _case(name)
        angular = common.spec_angular_fourier_conjugation(stats, rotation=True)
        # x - i Im x and x - Re x: the two parts, with the NaN of x.
        real = {**stats, **{k: stats[k] - 1.0j * stats[k].imag for k in ("S3", "S4")}}
        imaginary = {**stats, **{k: stats[k] - stats[k].real for k in ("S3", "S4")}}
        of_real = common.spec_angular_fourier_conjugation(real, rotation=True)
        of_imaginary = common.spec_angular_fourier_conjugation(imaginary, rotation=True)
        for family in ("S3", "S4"):
            whole = _wavelet(angular[family], family)
            scale = ROUNDING["float64"][1] * np.nanmax(np.abs(whole))
            even, odd = _wavelet(of_real[family], family), _wavelet(of_imaginary[family], family)
            _close(even[..., 0::2], whole[..., 0::2])
            _close(odd[..., 1::2], whole[..., 1::2])
            assert np.nanmax(np.abs(even[..., 1::2])) <= scale
            assert np.nanmax(np.abs(odd[..., 0::2])) <= scale
            assert np.nanmax(np.abs(whole[..., 1::2])) > 1e6 * scale

    @pytest.mark.parametrize("name", ROTATIONS)
    def test_a_rotation_by_pi_over_l_multiplies_each_harmonic_by_a_phase(self, name: str) -> None:
        """exp(-2πi h / L) for each first filter and exp(-2πi h / 2L) for the last one; a filter
        at J has no orientation and gives no phase."""
        stats, _, L, _, _ = _case(name)  # noqa: N806
        angular = common.spec_angular_fourier_conjugation(stats, rotation=True)
        turned = common.spec_angular_fourier_conjugation(_turned(stats), rotation=True)
        for family, n_axes in (("S3", 2), ("S4", 3)):
            x = angular[family]
            scale_shape = x.shape[3 : 3 + n_axes]
            expected = np.full_like(x, np.nan)
            for scales in np.ndindex(*scale_shape):
                term = x[(slice(None),) * 3 + scales]
                for position, scale in enumerate(scales):
                    if scale == scale_shape[0] - 1:
                        continue
                    n = 2 * L if position == n_axes - 1 else L
                    phase = np.exp(-2j * np.pi * np.arange(n) / n)
                    term = term * phase.reshape((n,) + (1,) * (n_axes - 1 - position))
                expected[(slice(None),) * 3 + scales] = term
            _close(turned[family], expected)
            assert np.nanmax(np.abs(turned[family] - x)) > 1e-3 * np.nanmax(np.abs(x))

    @pytest.mark.parametrize("name", ROTATIONS)
    def test_after_iso_is_the_transform_of_a_real_sequence(self, name: str) -> None:
        """Over the differences of orientations, n = L: the harmonics h and L - h of S3 are
        conjugates, so its canonical set keeps h ≤ L / 2 (LF32, task 1)."""
        stats, J, L, _, cross_matrix = _case(name)  # noqa: N806
        iso = common.spec_iso_conjugation(stats, rotation=True)
        angular = common.spec_angular_fourier_conjugation(iso, after_iso=True, rotation=True)
        for family, n_axes in (("S3", 1), ("S4", 2)):
            expected = np.fft.fftn(
                _wavelet(iso[family], family), axes=tuple(range(-n_axes, 0)), norm="ortho"
            )
            _close(_wavelet(angular[family], family), expected)
        s3 = _wavelet(angular["S3"], "S3")
        _close(s3[..., (-np.arange(L)) % L], np.conj(s3))
        sets = common.spec_canonical_sets_reduced(
            J, L, True, 2, cross_matrix, iso=True, angular_fourier=True
        )
        kept = _wavelet(sets["S3"]["kept"][None], "S3")
        exists = _wavelet(sets["S3"]["exists"][None], "S3")
        assert (kept == (exists & (np.arange(L) <= L // 2))).all()

    @pytest.mark.parametrize(
        ("after_iso", "shape_s3", "shape_s4"),
        [(False, (3, 3), (3, 3, 3)), (True, (3,), (3, 3))],
    )
    def test_keeps_the_first_harmonics(
        self, after_iso: bool, shape_s3: tuple[int, ...], shape_s4: tuple[int, ...]
    ) -> None:
        stats, *_ = _case("2d_periodic")
        if after_iso:
            stats = common.spec_iso_conjugation(stats, rotation=True)
        every = common.spec_angular_fourier_conjugation(stats, after_iso=after_iso, rotation=True)
        first = common.spec_angular_fourier_conjugation(stats, 3, after_iso, rotation=True)
        for family, shape in (("S3", shape_s3), ("S4", shape_s4)):
            assert first[family].shape[-len(shape) :] == shape
            cut: Any = (..., *(slice(3),) * len(shape))
            _close(first[family], every[family][cut])
        # More harmonics than an axis has: every harmonic of that axis, L or 2L.
        many = common.spec_angular_fourier_conjugation(stats, 5, after_iso, rotation=True)
        assert many["S3"].shape[5:] == ((4,) if after_iso else (4, 5))


# ---------------------------------------------------------------------- the canonical sets


def _rebuilt(x: Any, entry: dict[str, Any]) -> tuple[Any, Any]:
    """The entries of one reduced family that are not null by construction, as computed and as
    rebuilt from their kept entries (M-RED-CONJUGATION, "The canonical set of reduced
    statistics")."""
    flat = np.asarray(x).reshape(np.shape(x)[0], -1)
    where = np.flatnonzero(entry["source"].reshape(-1) >= 0)
    kept = flat[:, entry["source"].reshape(-1)[where]]
    kept = np.where(entry["conjugated"].reshape(-1)[where][None], np.conj(kept), kept)
    kept = np.where(entry["negated"].reshape(-1)[where][None], -kept, kept)
    return flat[:, where], kept


def _n_reals(entry: dict[str, Any]) -> int:
    """The reals that a family gives to the vector: one for a kept entry with a part null by
    construction, two for any other."""
    kept = entry["kept"]
    imaginary = entry.get("imaginary", np.zeros_like(kept))
    return int(2 * kept.sum() - (kept & entry["real"]).sum() - (kept & imaginary).sum())


class TestSets:
    @pytest.mark.parametrize("reduction", list(REDUCTIONS))
    @pytest.mark.parametrize("name", list(CASES))
    def test_entry_left_out_is_given_by_its_kept_entry(self, name: str, reduction: str) -> None:
        reduced, sets = _reduced(name, reduction)
        for family in SCATTERING:
            x, entry = np.asarray(reduced[family]), sets[family]
            # The sets describe the reduced grid: its shape, and nothing computed outside them.
            # An entry that exists is NaN only where a mean has no valid pixel (M-FLAT), with
            # the entries of its group: the comparison below wants the NaN at the same places.
            assert entry["exists"].shape == x.shape[1:]
            assert not (~np.isnan(x) & ~entry["exists"][None]).any()
            if name not in MISSING_ENTRIES:
                assert (~np.isnan(x) == entry["exists"][None]).all()
            actual, expected = _rebuilt(x, entry)
            _close(actual, expected)
            flat = {key: value.reshape(-1) for key, value in entry.items()}
            null = flat["real"] & flat["imaginary"]
            # A source is a kept entry, a kept entry is its own source, and an entry has a
            # source unless it does not exist or is null by construction.
            assert flat["kept"][flat["source"][flat["source"] >= 0]].all()
            assert (flat["source"][flat["kept"]] == np.flatnonzero(flat["kept"])).all()
            # The kept entry of a group is its first in the row-major order of the grid.
            assert (flat["source"] <= np.arange(flat["source"].size)).all()
            assert ((flat["source"] >= 0) == (flat["exists"] & ~null)).all()
            assert not ((flat["real"] | flat["imaginary"]) & ~flat["exists"]).any()
            # The parts null by construction are null, to rounding.
            values = x.reshape(x.shape[0], -1)
            tolerance = ROUNDING["float64"][1] * np.nanmax(np.abs(x))
            assert np.nanmax(np.abs(values[:, flat["real"]].imag), initial=0.0) <= tolerance
            assert np.nanmax(np.abs(values[:, flat["imaginary"]].real), initial=0.0) <= tolerance
            # A copy rather than a conjugate where the entry is real.
            assert not (flat["real"] & flat["conjugated"]).any()

    @pytest.mark.parametrize(
        ("name", "reduction"),
        [
            (name, reduction)
            for name in CASES
            for reduction, options in REDUCTIONS.items()
            if not ("scale_cosine" in options and name in MISSING_ENTRIES)
        ],
    )
    def test_kept_entries_have_distinct_values_and_no_null_part(
        self, name: str, reduction: str
    ) -> None:
        """No two kept entries of a family are equal, up to a conjugation and a sign, and no
        part of a kept entry is null unless its set says so: the closest two, and the smallest
        part, are beyond the relative tolerance within which the test above finds an entry left
        out equal to its kept entry. So the sets leave out everything that the symmetries give,
        and nothing more could be left out.

        Not after ``scale_cosine`` where a mean has no valid pixel: M-RED-SCALE sets a missing
        entry to 0 for its transform, and a harmonic can then be null by its weights alone (in
        ``1d_L2_open_mask``, S3[0; 1] is missing and S3[1; 2] has the weight cos(π/2) in the
        harmonic 1 of J = 3). That is no symmetry of the family, and the sets say nothing of it.
        """
        reduced, sets = _reduced(name, reduction)
        for family in SCATTERING:
            x = np.asarray(reduced[family])[0].reshape(-1)
            flat = {key: value.reshape(-1) for key, value in sets[family].items()}
            present = flat["kept"] & ~np.isnan(x)
            kept = x[present]
            tolerance = ROUNDING["float64"][0] * np.abs(kept).max()
            # A value, its conjugate and their opposites are one.
            values = np.abs(kept.real) + 1j * np.abs(kept.imag)
            distances = np.abs(values[:, None] - values[None, :])
            np.fill_diagonal(distances, np.inf)
            assert distances.min() > tolerance, family
            real, imaginary = flat["real"][present], flat["imaginary"][present]
            assert np.abs(kept.real[~imaginary]).min() > tolerance, family
            assert np.abs(kept.imag[~real]).min(initial=np.inf) > tolerance, family

    @pytest.mark.parametrize("L", [1, 2, 3, 4])
    def test_iso_keeps_the_entries_of_the_rule(self, L: int) -> None:  # noqa: N803
        """M-RED-CONJUGATION: at j₁ = j₂, an auto term keeps δ₂ < L / 2 with every δ₃, and at
        δ₂ = L / 2 δ₃ < L / 2, or δ₃ = 0 when the last filter is at J; a cross pair keeps c₁ < c₂
        with every (δ₂, δ₃). Everything else is kept."""
        J = 2  # noqa: N806
        sets = common.spec_canonical_sets_reduced(J, L, True, 2, iso=True)
        for family in ("S1", "S2", "S3"):
            assert (sets[family]["kept"] == sets[family]["exists"]).all()
        exists, kept = sets["S4"]["exists"], sets["S4"]["kept"]
        for index in zip(*np.nonzero(exists), strict=True):
            c1, c2, j1, j2, j3, d2, d3 = (int(i) for i in index)
            if j1 != j2:
                expected = True
            elif c1 != c2:
                expected = c1 < c2
            else:
                expected = 2 * d2 < L or (2 * d2 == L and (j3 == J or 2 * d3 < L))
            assert kept[index] == expected, index

    @pytest.mark.parametrize("reduction", list(REDUCTIONS))
    @pytest.mark.parametrize("name", ["2d_open_mask_normalised", "2d_three_orientations", "1d_L1"])
    def test_vector_rebuilds_the_reduced_statistics(self, name: str, reduction: str) -> None:
        """The vector holds, family by family, the parts of the kept entries that are not null
        by construction, and they give every entry of the reduced grids."""
        reduced, sets = _reduced(name, reduction)
        vector = common.spec_flatten_canonical(reduced, sets, keep_batch_dim=True)
        n_batch = vector.shape[0]
        position = 0
        for family in ("mean", "var"):
            size = np.asarray(reduced[family])[0].size
            _close(vector[:, position : position + size], reduced[family].reshape(n_batch, -1))
            position += size
        for family in SCATTERING:
            flat = {key: value.reshape(-1) for key, value in sets[family].items()}
            x = np.zeros((n_batch, flat["kept"].size), dtype=complex)
            missing = np.isnan(np.asarray(reduced[family])[0].reshape(-1))
            x[:, missing] = np.nan  # the vector leaves the NaN entries out (M-FLAT)
            # The kept entries, in the row-major order of the grid.
            for index in np.flatnonzero(flat["kept"] & ~missing):
                if not flat["imaginary"][index]:
                    x[:, index] += vector[:, position]
                    position += 1
                if not flat["real"][index]:
                    x[:, index] += 1j * vector[:, position]
                    position += 1
            _, rebuilt = _rebuilt(x, sets[family])
            x[:, flat["source"] >= 0] = rebuilt
            x[:, ~flat["exists"]] = np.nan
            _close(x.reshape(reduced[family].shape), reduced[family])
        assert position == vector.shape[1]

    @pytest.mark.parametrize(
        ("J", "L", "rotation"), [(2, 4, True), (3, 3, True), (2, 1, True), (3, 2, False)]
    )
    def test_an_invertible_reduction_keeps_the_number_of_reals(
        self,
        J: int,  # noqa: N803
        L: int,  # noqa: N803
        rotation: bool,
    ) -> None:
        """A Fourier transform is invertible: the vector after ``angular_fourier`` alone has
        the length of the canonical vector of the statistics that are not reduced (M-CANON), and
        the vector after ``iso`` and ``angular_fourier`` that of the vector after ``iso``."""
        full = common.spec_canonical_sets([J], [L], [not rotation and L == 2], 2)
        iso = common.spec_canonical_sets_reduced(J, L, rotation, 2, iso=True)
        angular = common.spec_canonical_sets_reduced(J, L, rotation, 2, angular_fourier=True)
        both = common.spec_canonical_sets_reduced(J, L, rotation, 2, iso=True, angular_fourier=True)
        for family in SCATTERING:
            assert _n_reals(angular[family]) == _n_reals(full[family]), family
            assert _n_reals(both[family]) == _n_reals(iso[family]), family
            assert _n_reals(iso[family]) < _n_reals(full[family]) or not rotation

    @pytest.mark.parametrize(("J", "L"), [(2, 4), (3, 3), (4, 4), (3, 2), (2, 1)])
    def test_iso_counts_are_those_of_the_closed_forms(self, J: int, L: int) -> None:  # noqa: N803
        """M-RED-CONJUGATION, "Counts": per channel, with T = J (J + 1) / 2 and
        Q = J (J + 1) (J + 2) / 6, every entry one real."""
        sets = common.spec_canonical_sets_reduced(J, L, True, 2, iso=True)
        T, Q = J * (J + 1) // 2, J * (J + 1) * (J + 2) // 6  # noqa: N806
        n_s3 = L * T + J + 1
        full_s4 = L**2 * Q + L * T + J + 1
        # At j₁ = j₂: L (L + 1) / 2 of the L² pairs (δ₂, δ₃) of a wavelet last filter, and
        # L // 2 + 1 of the L differences δ₂ of a last filter at J.
        left_out = T * L * (L - 1) // 2 + J * (L - L // 2 - 1)
        auto: Any = (0, 0)
        assert int(sets["S1"]["kept"][auto].sum()) == int(sets["S2"]["kept"][auto].sum()) == J + 1
        assert int(sets["S3"]["kept"][auto].sum()) == n_s3
        assert int(sets["S4"]["exists"][auto].sum()) == full_s4
        assert int(sets["S4"]["kept"][auto].sum()) == full_s4 - left_out
        # A cross pair: both channel orders of S3 and S4, but one of S4 at j₁ = j₂.
        cross = sets["S4"]["kept"][0, 1].sum() + sets["S4"]["kept"][1, 0].sum()
        assert int(cross) == 2 * full_s4 - (T * L**2 + J * L + 1)
        assert all(sets[family]["real"][sets[family]["exists"]].all() for family in SCATTERING)

    @pytest.mark.parametrize(
        ("reduction", "n_kept", "n_reals", "n_null", "cross"),
        [
            ("iso", 356, 356, 0, (653, 653)),
            ("iso+angular", 250, 356, 0, (437, 653)),
            ("iso+scale", 356, 356, 0, (653, 653)),
            ("iso+angular+scale", 250, 356, 0, (437, 653)),
            ("angular", 1368, 2444, 160, (2645, 4869)),
        ],
    )
    def test_counts_of_the_table(
        self, reduction: str, n_kept: int, n_reals: int, n_null: int, cross: tuple[int, int]
    ) -> None:
        """The table of M-RED-CONJUGATION, "Counts", for 2D and HEALPix data with J = 4 and L = 4:
        for one channel, the kept entries of S1 to S4 together, the reals they give to the vector,
        and the entries null by construction, ``mean`` and ``var`` adding one real each; for one
        cross pair, its kept entries and their reals."""
        sets = common.spec_canonical_sets_reduced(4, 4, True, 1, **REDUCTIONS[reduction])
        pair = common.spec_canonical_sets_reduced(
            4, 4, True, 2, [[False, True], [False, False]], **REDUCTIONS[reduction]
        )
        assert sum(int(pair[family]["kept"].sum()) for family in SCATTERING) == cross[0]
        assert sum(_n_reals(pair[family]) for family in SCATTERING) == cross[1]
        assert sum(int(sets[family]["kept"].sum()) for family in SCATTERING) == n_kept
        assert sum(_n_reals(sets[family]) for family in SCATTERING) == n_reals
        null = sum(
            int((sets[family]["real"] & sets[family]["imaginary"]).sum()) for family in SCATTERING
        )
        assert null == n_null

    @pytest.mark.parametrize(
        ("options", "match"),
        [
            ({}, "pass iso=True or angular_fourier=True"),
            ({"angular_fourier": True, "scale_cosine": True}, "pass iso=True"),
            ({"iso": True, "angular_harmonics": 2}, "angular_fourier=True"),
            ({"iso": True, "scale_harmonics": 2}, "scale_cosine=True"),
            ({"iso": True, "dj": 1}, "scale_cosine=True"),
        ],
    )
    def test_sets_say_what_to_pass(self, options: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            common.spec_canonical_sets_reduced(2, 4, True, **options)

    def test_reductions_without_rotation_want_the_orientations_of_1d_data(self) -> None:
        stats, *_ = _case("2d_periodic")
        for function in (
            common.spec_iso_conjugation,
            common.spec_angular_fourier_conjugation,
        ):
            with pytest.raises(ValueError, match="rotation=True for 2D and HEALPix"):
                function(stats, rotation=False)
