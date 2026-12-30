"""The oracle of a mask per batch element, M-MASK-BATCH (``docs/maths.md`` §1.21; register card
LF54), on 2D, 1D and HEALPix data, with its independent check. Tensor products keep one mask for
the batch (M-MASK-TENSORPROD). ``tests/scattering/test_batch_masks.py`` compares ESTEL with it.

The functions tested: ``common.spec_mask_batch``, ``spec_standardize_batch``, ``spec_mean_batch``
and ``spec_stack_batch``, ``cartesian.spec_apply_batch_cartesian`` and
``healpix.spec_apply_batch_healpix``. The checks:

- **each element alone** (``TestEachElementAlone``): the statistics and the spectra of a batch are
  those of each element computed alone, with its NaN at the same entries. The oracle is written
  element by element, so this checks how it assembles them, and the spectrum of a complete
  element, which the batch computes with another estimator;
- **a mask the batch shares** (``TestSharedMask``): the values of ``spec_apply`` and
  ``spec_apply_healpix``, bit for bit, whether the mask is given once, once per element, or read
  from the NaN;
- **the form of an engine** (``TestWeightsPerElement``): ``mean``, ``var``, S1, S2 and S3 of the
  wavelet scales, and the spectrum ``nan_mask``, written here on the whole batch at once, with the
  masks as 0/1 weights ``(Nb, 1, *spatial)`` and one denominator per element, from the kernels
  alone: no function of the oracle's statistics is used. An entry that an element lacks is set to
  0 by the table of the entries present. It leaves out S4, the low-pass scale, several channels
  and the normalisation;
- **which elements have a coefficient, and the means over the batch** (``TestMeansOverTheBatch``);
- **the mask itself** (``TestMask``): its shapes, its detection, and what is refused.

``standardize="batch"`` of ESTEL (LF58) is compared with this oracle here on masks the batch
shares. A disagreement is a finding about the entry or the oracle: do not change the oracle or a
test to make them agree; report the case to a maintainer.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from estel import Data2D, STOperator, _config
from estel._spec import cartesian, common, healpix, spectra
from estel.backend._protocol import Backend
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-MASK-BATCH")
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")
TAU = 0.33


def _close(actual: Any, expected: Any) -> None:
    """Equal to float64 rounding, atol relative to the largest expected value; NaN at the same
    entries."""
    rtol, atol = ROUNDING["float64"]
    expected = np.asarray(expected)
    finite = np.abs(expected[~np.isnan(expected)])
    scale = float(finite.max()) if finite.size else 1.0
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * scale, equal_nan=True)


def _batch(shape: tuple[int, ...], n_channels: int = 1, seed: int = 54) -> np.ndarray:
    """Four maps of different means and amplitudes: the first complete, the others with NaN at
    different places, few in the second and third, many in the fourth."""
    rng = np.random.default_rng(seed)
    scale = np.arange(1.0, 5.0).reshape(4, 1, *(1,) * len(shape))
    x = scale * (rng.standard_normal((4, n_channels, *shape)) + 1.0)
    first = np.arange(shape[0]).reshape(-1, *(1,) * (len(shape) - 1))
    last = np.arange(shape[-1])
    size = shape[0]
    masks = np.stack(
        np.broadcast_arrays(
            np.zeros(shape, dtype=bool),
            (first < 2) & (last < size // 4),
            (first == size - 2) & (last >= 3) & (last < size - 4) if len(shape) > 1 else first == 9,
            first % (size // 2) < size // 5,
        )
    )
    return np.where(masks[:, None], np.nan, x)


def _alone(x: np.ndarray, e: int, ndim: int, pbc: bool, **options: Any) -> dict[str, Any]:
    """The oracle of 1.0.0 and after on the element ``e``, whose mask is its own NaN."""
    missing = np.isnan(x[e, 0])
    return cartesian.spec_apply(
        x[e : e + 1], ndim, pbc, missing if missing.any() else None, **options
    )


class TestEachElementAlone:
    """M-MASK-BATCH, "Statistics": a batch is its elements."""

    @pytest.mark.parametrize(
        ("shape", "pbc", "options"),
        [
            pytest.param(
                (16, 16), True, {"L": 3, "iso": True, "angular_fourier": True}, id="2d-reduced"
            ),
            pytest.param((16, 16), False, {"L": 2, "standardize": False}, id="2d-open"),
            pytest.param((32,), True, {"norm": "none"}, id="1d-raw"),
            pytest.param((32,), False, {"L": 2}, id="1d-open"),
        ],
    )
    def test_cartesian(self, shape: tuple[int, ...], pbc: bool, options: dict[str, Any]) -> None:
        x, ndim = _batch(shape, n_channels=2), len(shape)
        found = cartesian.spec_apply_batch_cartesian(x, ndim, pbc, J=2, **options)
        for e in range(4):
            alone = _alone(x, e, ndim, pbc, J=2, **options)
            for family in FAMILIES:
                _close(found[family][e], alone[family][0])
            if options.get("standardize", True):
                _close(found["mean_pre_std"][e], alone["mean_pre_std"][0])

    def test_healpix(self) -> None:
        x = _batch((192,), n_channels=2)
        found = healpix.spec_apply_batch_healpix(x, J=2, L=2)
        for e in range(4):
            missing = np.isnan(x[e, 0])
            alone = healpix.spec_apply_healpix(
                x[e : e + 1], mask=missing if missing.any() else None, J=2, L=2
            )
            for family in FAMILIES:
                _close(found[family][e], alone[family][0])

    @pytest.mark.parametrize("shape", [(16, 16), (32,)])
    @pytest.mark.parametrize("pbc", [True, False])
    def test_spectra(self, shape: tuple[int, ...], pbc: bool) -> None:
        """The complete element has the estimator of the batch, ``nan_mask`` or ``pbc_nan_mask``,
        which on a complete map gives the values of the one it has alone, ``fft`` or
        ``pbc_mask`` (Parseval). One orientation: the scattering terms are not compared."""
        x = _batch(shape, n_channels=2)
        # The fourth element with the few missing pixels of the second: every bin has pixels.
        x[3] = np.where(np.isnan(x[1]), np.nan, np.nan_to_num(x[3]))
        options: dict[str, Any] = {"J": 2, "L": 1, "compute_PS": True}
        found = cartesian.spec_apply_batch_cartesian(x, len(shape), pbc, **options)
        for e in range(4):
            _close(found["PS"][e], _alone(x, e, len(shape), pbc, **options)["PS"][0])


class TestSharedMask:
    """M-MASK-BATCH, "The mask": one map for the batch gives today's values, bit for bit."""

    @pytest.mark.parametrize("ndim", [1, 2])
    @pytest.mark.parametrize("form", ["none", "once", "per-element", "nan"])
    def test_cartesian(self, ndim: int, form: str) -> None:
        shape = (32, 32)[:ndim]
        x = np.random.default_rng(1).standard_normal((3, 2, *shape))
        shared = np.zeros(shape, dtype=bool)
        shared[3:6] = True
        mask: Any = {"once": shared, "per-element": np.stack([shared] * 3)}.get(form)
        if form == "nan":
            x = np.where(shared, np.nan, x)
        options: dict[str, Any] = {"J": 2, "compute_PS": True, "ref_batch_mean": True}
        found = cartesian.spec_apply_batch_cartesian(x, ndim, True, mask, **options)
        expected = cartesian.spec_apply(
            x, ndim, True, None if form == "none" else shared, **options
        )
        assert found.keys() == expected.keys()
        for family in (*FAMILIES, "PS", "mean_pre_std", "std_pre_std"):
            np.testing.assert_array_equal(found[family], expected[family])
        for key, value in expected["reference"].items():
            np.testing.assert_array_equal(found["reference"][key], value)

    def test_healpix(self) -> None:
        x = np.random.default_rng(1).standard_normal((2, 1, 192))
        shared = np.arange(192) < 11
        expected = healpix.spec_apply_healpix(x, mask=shared, J=2)
        for mask in (shared, np.stack([shared] * 2)):
            found = healpix.spec_apply_batch_healpix(x, mask=mask, J=2)
            for family in FAMILIES:
                np.testing.assert_array_equal(found[family], expected[family])


def _correlate(a: np.ndarray, kernel: np.ndarray, before: int) -> np.ndarray:
    """Σ_m kernel[m] a[n + m - before] on a periodic grid, the last axes, with rolls."""
    axes = tuple(range(a.ndim - kernel.ndim, a.ndim))
    out = np.zeros(a.shape, dtype=np.result_type(a, kernel))
    for m in np.ndindex(kernel.shape):
        out = out + kernel[m] * np.roll(a, tuple(before - i for i in m), axis=axes)
    return out


def _down(a: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """One step of M-DOWN on a periodic grid: the 6 taps start 2 pixels before."""
    every_other: tuple[Any, ...] = (..., *(slice(None, None, 2),) * kernel.ndim)
    return np.asarray(_correlate(a, kernel, 2)[every_other])


class TestWeightsPerElement:
    """The statistics of the whole batch at once, with weights ``(Nb, 1, *spatial)``."""

    @pytest.mark.parametrize("shape", [(16, 16), (32,)])
    def test_wavelet_terms(self, shape: tuple[int, ...]) -> None:
        """Periodic data, J = 3 (1D) or 2, one channel, not standardised nor normalised."""
        ndim = len(shape)
        J = 2 if ndim == 2 else 3  # noqa: N806
        x = _batch(shape)
        axes = tuple(range(-ndim, 0))
        expand = (..., *(None,) * ndim)
        psi = cartesian.spec_wavelets_2d(4) if ndim == 2 else cartesian.spec_wavelets_1d(1)
        phi = (
            cartesian.spec_smoothing_kernel_2d()
            if ndim == 2
            else cartesian.spec_smoothing_kernel_1d()
        )
        support = np.ones((5,) * ndim)

        def mean(a: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """The mean over the pixels of weight 1, one denominator per element, 1 where the
            element has none, and whether the element has the coefficient: over two pixels or
            more, a window of one being left out (M-COV, "The window")."""
            count = weights.sum(axis=axes)
            return (a * weights).sum(axis=axes) / np.where(count > 0, count, 1.0), count > 1

        def covariance(a: np.ndarray, b: np.ndarray, weights: np.ndarray) -> Any:
            second, present = mean(a * np.conj(b), weights)
            return second - mean(a, weights)[0] * np.conj(mean(b, weights)[0]), present

        def chain(y: np.ndarray, missing: np.ndarray, steps: int) -> Any:
            """M-DOWN-MASK-LINEAR on the batch: the numerator and the fraction, one threshold."""
            if steps == 0:
                return y, missing
            numerator, fraction = y * (1.0 - missing), missing
            for _ in range(steps):
                numerator, fraction = _down(numerator, phi), _down(fraction, phi)
            out = (fraction > TAU).astype(float)
            return np.where(out > 0, 0.0, numerator / np.where(out > 0, 1.0, 1.0 - fraction)), out

        def wavelet(y: np.ndarray, missing: np.ndarray) -> Any:
            """W y, the orientation after the leading axes of ``y``, and its valid pixels."""
            maps = np.stack([_correlate(y, k, 2) for k in psi], axis=-ndim - 1)
            return maps, 1.0 - (_correlate(missing, support, 2) > 0.5)

        missing = np.isnan(x).astype(float)  # (Nb, 1, *spatial)
        filled = np.where(np.isnan(x), 0.0, x)
        mu, _ = mean(filled, 1.0 - missing)
        field = (filled - mu[expand]) * (1.0 - missing)
        found = cartesian.spec_apply_batch_cartesian(
            x, ndim, True, J=J, norm="none", standardize=False
        )
        _close(found["mean"], mu)
        _close(found["var"], mean(field**2, 1.0 - missing)[0])
        # The moduli of the scale j2 with their layer-1 masks, (Nb, 1, l2, *spatial).
        layer = {}
        for j in range(J):
            maps, valid = wavelet(*chain(field, missing, j))
            layer[j] = (maps, valid)
            weights = valid[:, :, None]
            for family, (value, present) in {
                "S1": (mean(np.abs(maps), weights)[0], mean(maps, weights)[1]),
                "S2": covariance(maps, maps, weights),
            }.items():
                present = np.broadcast_to(present, value.shape)
                _close(np.nan_to_num(found[family][:, :, 0, j]), np.where(present, value, 0.0))
                np.testing.assert_array_equal(found["present"][family][:, :, 0, j], present)
        for j3 in range(J):
            band, band_valid = layer[j3]
            for j2 in range(j3 + 1):
                modulus, valid = layer[j2]
                # An invalid pixel of the modulus enters nowhere: the chain sets it to 0.
                started = chain(np.abs(modulus), 1.0 - valid[:, :, None], j3 - j2)
                maps, second = wavelet(*started)  # (Nb, 1, l2, l3, *spatial)
                weights = second[:, :, :, None] * band_valid[:, :, None, None]
                value, present = covariance(maps, band[:, :, None], weights)
                present = np.broadcast_to(present, value.shape)
                actual = found["S3"][:, :, 0, j2, j3]
                _close(np.nan_to_num(actual), np.where(present, value, 0.0))
                np.testing.assert_array_equal(found["present"]["S3"][:, :, 0, j2, j3], present)
        assert not found["present"]["S3"].all(axis=0)[found["present"]["S3"].any(axis=0)].all()

    def test_spectrum(self) -> None:
        """``nan_mask`` on the batch at once: the observed pixels ``(Nb, 1, N1, N2)``, their
        number per element, each element filled with its own mean."""
        x = _batch((32, 32))
        observed = (~np.isnan(x)).astype(float)
        count = observed.sum(axis=(-2, -1))
        filled = np.where(np.isnan(x), 0.0, x)
        mean = filled.sum(axis=(-2, -1)) / count
        filled = filled + mean[..., None, None] * (1.0 - observed)
        bins = spectra.spec_spectrum_bins_frequency_2d((32, 32), 3)
        transform = np.fft.fft2(filled, norm="ortho")
        found = cartesian.spec_apply_batch_cartesian(
            x, 2, True, J=3, L=1, compute_PS=True, norm="none", standardize=False
        )
        for b in range(bins["n_bins"]):
            band = np.fft.ifft2(transform * np.sqrt(bins["windows"][b]), norm="ortho").real
            total = (observed * band**2).sum(axis=(-2, -1))
            _close(found["PS"][:, 0, 0, b], (32 * 32 / count * total / bins["norm"][b])[:, 0])


class TestMeansOverTheBatch:
    """M-MASK-BATCH, "Which elements have a coefficient" and "Means over the batch"."""

    def test_each_coefficient_over_the_elements_that_have_it(self) -> None:
        """The reference of ``ref_batch_mean``: var and S2, each averaged with equal weights over
        the elements that have it; no element is lost to another, and nothing is NaN but what no
        element has."""
        x = _batch((16, 16))
        raw = cartesian.spec_apply_batch_cartesian(x, 2, True, J=2, L=2, norm="none")
        present = raw["present"]["S2"][:, 0, 0]
        assert present.any(axis=0).sum() > present.all(axis=0).sum()  # the case tests the rule
        found = cartesian.spec_apply_batch_cartesian(x, 2, True, J=2, L=2, ref_batch_mean=True)
        sigma = found["reference"]["sigma"]
        assert sigma.shape == (1, 1, 3, 2)
        for j, ell in np.ndindex(3, 2):
            values = [raw["S2"][e, 0, 0, j, ell] for e in range(4) if present[e, j, ell]]
            expected = np.sqrt(np.mean(values)) if values else np.nan
            _close(sigma[0, 0, j, ell], expected)
        with np.errstate(invalid="ignore"):  # NaN where no element has the coefficient
            _close(found["S2"][:, 0, 0], raw["S2"][:, 0, 0] / sigma[:, 0] ** 2)
        np.testing.assert_array_equal(np.isfinite(found["S2"][:, 0, 0]), present)

    def test_a_coefficient_whose_divisor_an_element_lacks(self) -> None:
        """Under this mask the element has S3[1, 2] and not S2[1], which divides it (M-COV, "The
        window"). It has S3[1, 2] without normalisation; not with ``norm="self"``, as alone; and
        with ``ref_batch_mean``, or a reference that holds sigma(1), it has it, divided by the
        sigma of the other element."""
        x = np.random.default_rng(2).standard_normal((2, 1, 16, 16))
        missing = [2, 3, 18, 19, 34, 35, 68, 70, 84, 86, 100, 102, 116, 132]
        x[1].reshape(-1)[missing] = np.nan
        raw = cartesian.spec_apply_batch_cartesian(x, 2, False, J=2, L=2, norm="none")
        assert not raw["present"]["S2"][1, 0, 0, 1].any()
        assert raw["present"]["S3"][1, 0, 0, 1, 2, :, 0].all()
        own = cartesian.spec_apply_batch_cartesian(x, 2, False, J=2, L=2)
        assert not own["present"]["S3"][1, 0, 0, 1, 2].any()
        assert own["present"]["S3"][0, 0, 0, 1, 2, :, 0].all()
        mean = cartesian.spec_apply_batch_cartesian(x, 2, False, J=2, L=2, ref_batch_mean=True)
        given = cartesian.spec_apply_batch_cartesian(
            x, 2, False, J=2, L=2, norm="ref", ref=mean["reference"]
        )
        # sigma(1) is that of the first element, the only one with S2[1]; sigma(2) of both.
        raw = cartesian.spec_apply_batch_cartesian(
            x, 2, False, J=2, L=2, norm="none", standardize=True
        )
        s2 = raw["S2"][:, 0, 0]
        sigma = np.sqrt(s2[0, 1]) * np.sqrt(s2[:, 2, 0].mean())
        for found in (mean, given):
            assert found["present"]["S3"][1, 0, 0, 1, 2, :, 0].all()
            _close(found["S3"][1, 0, 0, 1, 2, :, 0], raw["S3"][1, 0, 0, 1, 2, :, 0] / sigma)
        for found in (own, mean, given):  # the table is that of the values, finite here
            for family in FAMILIES:
                np.testing.assert_array_equal(np.isfinite(found[family]), found["present"][family])

    def test_mean_over_the_batch_then_the_vector(self) -> None:
        """The mean that a loss takes with ``mean_field``: every coefficient that an element has
        at least is in its vector, where the plain mean keeps those that every element has."""
        x = _batch((32,), n_channels=2)
        sets = cartesian.spec_canonical_sets_cartesian(1, 2, 1, 2)
        found = cartesian.spec_apply_batch_cartesian(x, 1, True, J=2)
        mean = common.spec_statistics_mean_batch(found)
        for family in FAMILIES:
            values, present = found[family], found["present"][family]
            for index in np.ndindex(values.shape[1:]):
                have = [values[(e, *index)] for e in range(4) if present[(e, *index)]]
                _close(mean[family][(0, *index)], np.mean(have) if have else np.nan)
        vector = common.spec_flatten_canonical(mean, sets)
        plain = common.spec_flatten_canonical(found, sets, mean_along_batch=True)
        assert np.isfinite(vector).all()
        assert vector.size > plain.size
        shared = cartesian.spec_apply_batch_cartesian(np.nan_to_num(x), 1, True, J=2)
        _close(
            common.spec_flatten_canonical(common.spec_statistics_mean_batch(shared), sets),
            common.spec_flatten_canonical(shared, sets, mean_along_batch=True),
        )
        reduced = cartesian.spec_apply_batch_cartesian(x, 1, True, J=2, iso=True)
        with pytest.raises(ValueError, match="before their reductions"):
            common.spec_statistics_mean_batch(reduced)

    def test_a_nan_of_the_data_is_not_a_missing_coefficient(self) -> None:
        """A constant element has NaN statistics once standardised (M-STD), at entries that are
        present: the mean over the batch is then NaN, as with one mask."""
        x = _batch((16, 16))
        x[0] = 1.0
        found = cartesian.spec_apply_batch_cartesian(x, 2, True, J=2, ref_batch_mean=True)
        assert found["present"]["S2"][0, 0, 0, 0, 0]
        assert np.isnan(found["reference"]["sigma"][0, 0, 0, 0])

    def test_vector(self) -> None:
        """The vector holds, family by family, the coefficients of each element in turn, those it
        has: the pieces of the vectors of the elements alone, with no NaN."""
        x = _batch((16, 16))
        sets = cartesian.spec_canonical_sets_cartesian(2, 2, 4)
        found = cartesian.spec_apply_batch_cartesian(x, 2, True, J=2)
        vector = common.spec_flatten_canonical(found, sets)
        alone = [_alone(x, e, 2, True, J=2) for e in range(4)]
        lengths = [common.spec_flatten_canonical(a, sets).size for a in alone]
        assert np.isfinite(vector).all()
        assert vector.size == sum(lengths)
        assert len(set(lengths)) > 1
        with pytest.raises(ValueError, match="differ between batch elements"):
            common.spec_flatten_canonical(found, sets, keep_batch_dim=True)

    def test_batch_standardisation_gives_the_elements_equal_weights(self) -> None:
        """μ and sigma² are the plain means over the batch of those of the elements, each over its
        own valid pixels, not the means over the pooled pixels."""
        x = _batch((16, 16))
        found = cartesian.spec_apply_batch_cartesian(x, 2, True, J=2, standardize="batch")
        means = np.array([np.nanmean(x[e]) for e in range(4)])
        moments = np.array([np.nanmean((x[e] - means.mean()) ** 2) for e in range(4)])
        _close(found["mean_pre_std"], [[means.mean()]])
        _close(found["std_pre_std"], [[np.sqrt(moments.mean())]])
        assert abs(np.nanmean(x) - means.mean()) > 1e-2 * means.mean()
        _close(found["mean"][:, 0], (means - means.mean()) / np.sqrt(moments.mean()))

    @pytest.mark.maths("M-STD")
    def test_estel_standardises_over_the_batch_as_the_oracle(
        self, backend: Backend, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``standardize="batch"`` of the library (LF58) on a mask the batch shares."""
        monkeypatch.setattr(_config, "_dtype", "float64")
        x = _batch((16, 16), n_channels=2)[:3]
        shared = np.isnan(x[2, 0])
        x = np.where(shared, np.nan, np.nan_to_num(x))
        data = Data2D(np.nan_to_num(x), shared, pbc=True)
        operator = STOperator(data, 2, standardize="batch", compute_PS=False)
        actual = operator.apply(data, norm="self", ref_batch_mean=True)
        expected = cartesian.spec_apply_batch_cartesian(
            x, 2, True, J=2, standardize="batch", ref_batch_mean=True
        )
        for family in ("mean", "var", "S1", "S2"):
            found = np.asarray(actual.full_grid(family))
            kept = np.isfinite(found)
            assert kept.any()
            _close(found[kept], expected[family][kept])


class TestMask:
    """M-MASK-BATCH, "The mask"."""

    def test_it_is_read_from_the_nan_of_each_element(self) -> None:
        x = _batch((16, 16), n_channels=2)
        found = common.spec_mask_batch(x, 2)
        assert found is not None
        assert found.shape == (4, 16, 16)
        np.testing.assert_array_equal(found, np.isnan(x[:, 0]))
        # Given, the same; and one map when all are equal, as for a single map.
        np.testing.assert_array_equal(common.spec_mask_batch(np.nan_to_num(x), 2, found), found)
        single = common.spec_mask_batch(x[1:2], 2)
        assert single is not None
        assert single.shape == (16, 16)
        assert common.spec_mask_batch(np.nan_to_num(x), 2) is None

    def test_masks_per_channel_are_refused(self) -> None:
        x = _batch((16, 16), n_channels=2)
        x[1, 0, 9, 9] = np.nan
        with pytest.raises(ValueError, match=r"element\(s\) \[1\] differ between .*LF42"):
            common.spec_mask_batch(x, 2)
        for given in (np.isnan(x), np.isnan(x)[:, :1], np.isnan(x)[1]):  # with a channel axis
            with pytest.raises(ValueError, match="LF42"):
                common.spec_mask_batch(np.nan_to_num(x), 2, given)

    def test_wrong_shapes_and_nan_outside_the_mask_are_refused(self) -> None:
        x = _batch((16, 16))
        with pytest.raises(ValueError, match="one map"):
            common.spec_mask_batch(x, 2, np.zeros((3, 16, 16), dtype=bool))
        with pytest.raises(ValueError, match="NaN outside"):
            common.spec_mask_batch(x, 2, np.zeros((16, 16), dtype=bool))

    def test_an_element_without_a_coefficient_of_a_family_is_named(self) -> None:
        x = _batch((16, 16))
        x[2] = np.nan
        with pytest.raises(ValueError, match=r"batch element\(s\) \[2\]"):
            cartesian.spec_apply_batch_cartesian(x, 2, True, J=2)

    @pytest.mark.parametrize(
        ("options", "match"),
        [
            ({"standardize": "map"}, '"batch"'),
            ({"norm": "mean"}, '"self", "ref" or "none"'),
            ({"norm": "ref"}, "needs a reference"),
            ({"ref": {"var": np.ones((1, 1))}}, "takes no reference"),
            ({"norm": "ref", "ref": {"var": np.ones((3, 1))}}, "3 rows for 4 batch elements"),
            ({"n_bins": 7}, "compute_PS=True"),
            ({"scale_cosine": True}, "after iso only"),
            ({"flatten": True}, "spec_flatten_canonical"),
        ],
    )
    def test_options_are_checked_as_with_one_mask(
        self, options: dict[str, Any], match: str
    ) -> None:
        """What ``spec_apply`` refuses is refused with a mask per element, and names no element."""
        with pytest.raises(ValueError, match=match) as raised:
            cartesian.spec_apply_batch_cartesian(_batch((16, 16)), 2, True, J=2, **options)
        assert "batch element 0" not in str(raised.value)
