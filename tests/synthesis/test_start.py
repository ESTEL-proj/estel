"""The start of a synthesis and the Nyquist pre-filter (task T6.1, issue #28; card LF59;
maths.md M-SYN-INIT, M-SYN-NYQ).

Section 5 of ``docs/maths.md`` has no oracle (transfer document, Part IV, §22, "No oracle for the
syntheses"): these tests check the start against the definitions of M-SYN-INIT and M-SYN-NYQ
directly, written here in NumPy. The start is ``(n_batch, Nc, N1, N2)``, or ``running_shape``.
The initial field given is used as it is. The Gaussian start is a white noise of unit variance
drawn from an explicit key, coloured on 2D data by the power law fitted on the binned spectrum
of the target and lifted above it in every bin when the loss holds the spectrum, on its S2 and
at every scale otherwise, and scaled to the variance of the target on HEALPix data (LF59). Then
comes the pre-filter, which sets to 0 every mode beyond 1/2 cycle per pixel, where
(k₁/N₁)² + (k₂/N₂)² > 1/4, and keeps the others (LF64). The statistical thresholds are five
standard deviations of the estimator, computed from the number of pixels or of modes kept.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import estel
from estel import Data2D, DataHealpix, _config
from estel.backend._protocol import Backend
from estel.data._cartesian import nyquist_filter, nyquist_mask
from estel.spectra._bins import log_gaussian_bins_cartesian
from estel.spectra._estimators import SpectrumEstimatorPlanCartesian
from estel.synthesis import _checkpoints
from estel.synthesis._api import _first_field, _maps_setup, _running_data, _start
from estel.synthesis._init import (
    STEEPEST_INDEX,
    ScaleGains,
    fit_power_law_2d,
    fit_power_law_s2_2d,
    gaussian_start,
    kept_modes_2d,
    scaled_to_variance,
)

pytestmark = pytest.mark.maths("M-SYN-INIT", "M-SYN-NYQ")
SIGMAS = 5.0


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _running(shape: tuple[int, ...]) -> Any:
    """Running data of ``shape`` (n_batch, Nc, N1, N2), as a synthesis builds them."""
    data = Data2D(np.zeros(shape[1:]), pbc=True)
    backend = estel.backend._registry.current_backend()
    return _running_data(Data2D, data._meta(), shape, data.array.dtype, data.array.device, backend)


def _definition(x: np.ndarray) -> np.ndarray:
    """M-SYN-NYQ written in NumPy, mode by mode, in exact fractions: (k₁/N₁)² + (k₂/N₂)² ≤ 1/4."""
    n1, n2 = x.shape[-2:]
    modes = [[Fraction(k if 2 * k < n else k - n, n) for k in range(n)] for n in (n1, n2)]
    kept = [[a**2 + b**2 <= Fraction(1, 4) for b in modes[1]] for a in modes[0]]
    return np.fft.ifft2(np.where(kept, np.fft.fft2(x), 0.0)).real


def test_shape_follows_the_target_or_running_shape(backend: Backend) -> None:
    """(n_batch, Nc, N1, N2) of the target, or ``running_shape`` (M-SYN-INIT), seen in the
    fields a synthesis returns: one iteration, the batch and channel axes kept (OP-75)."""
    target = Data2D(np.random.default_rng(0).standard_normal((2, 16, 16)), pbc=True)
    options: dict[str, Any] = {"compute_PS": False, "max_iter": 1, "st_kwargs": {"J": 2}}
    same = estel.synthesize_from_maps(target, n_batch=3, **options)
    assert tuple(same.field.shape) == (3, 2, 16, 16)
    other = estel.synthesize_from_maps(target, n_batch=3, running_shape=(32, 16), **options)
    assert tuple(other.field.shape) == (3, 2, 32, 16)
    assert other.manifest["running_shape"] == [3, 2, 32, 16]


def test_same_key_same_start_other_key_other_start(backend: Backend) -> None:
    running = _running((2, 1, 16, 16))
    first = backend.to_numpy(_start(backend, "gaussian", 5, running, "float64"))
    again = backend.to_numpy(_start(backend, "gaussian", 5, running, "float64"))
    other = backend.to_numpy(_start(backend, "gaussian", 6, running, "float64"))
    assert first.shape == (2, 1, 16, 16)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_initial_field_is_used_as_it_is(backend: Backend) -> None:
    """The initial field given, broadcast to the running shape, unchanged (M-SYN-INIT): the
    pre-filter comes after, as for the Gaussian start."""
    running = _running((2, 1, 16, 16))
    init = np.random.default_rng(1).standard_normal((1, 16, 16))
    start = backend.to_numpy(_start(backend, init, 0, running, "float64"))
    np.testing.assert_array_equal(start, np.broadcast_to(init, (2, 1, 16, 16)))


def test_gaussian_start_is_a_unit_white_noise(backend: Backend) -> None:
    """Before the pre-filter: mean 0 and variance 1, within five standard deviations of their
    estimators over n pixels, 1/√n and √(2/n); and white: its periodogram is flat, the mean
    power of the modes in each half of the frequencies within five standard deviations of 1."""
    shape = (2, 1, 64, 64)
    noise = backend.to_numpy(gaussian_start(backend, 11, shape, "float64"))
    n = noise.size
    assert abs(noise.mean()) <= SIGMAS / math.sqrt(n)
    assert abs(noise.var() - 1.0) <= SIGMAS * math.sqrt(2.0 / n)
    power = np.abs(np.fft.fft2(noise)) ** 2 / (64 * 64)  # expectation 1 at every mode
    low = nyquist_mask((64, 64))
    for part in (low, ~low):
        count = int(part.sum()) * 2  # modes, over the two batch elements
        assert abs(power[..., part].mean() - 1.0) <= SIGMAS / math.sqrt(count / 2)


def test_prefilter_zeroes_the_modes_outside_the_disc(backend: Backend) -> None:
    """After the pre-filter: every mode outside the disc of M-SYN-NYQ is 0, those inside are
    unchanged, and the variance is the fraction of modes kept, within five standard deviations
    (a projection of a unit white noise onto m modes of n: mean m/n, standard deviation
    √(2m)/n). At 32 x 32 the filter keeps 795 modes of 1024 (M-SYN-INIT: 0.77 to 0.78)."""
    shape = (4, 1, 32, 32)
    noise = gaussian_start(backend, 12, shape, "float64")
    start = backend.to_numpy(nyquist_filter(backend, noise))
    kept = nyquist_mask((32, 32))
    assert int(kept.sum()) == 795
    before, after = np.fft.fft2(backend.to_numpy(noise)), np.fft.fft2(start)
    scale = np.abs(before).max()
    assert np.abs(after[..., ~kept]).max() <= 1e-12 * scale
    np.testing.assert_allclose(after[..., kept], before[..., kept], rtol=0, atol=1e-12 * scale)
    m, n = int(kept.sum()) * shape[0], start.size
    assert abs(np.mean(start**2) - m / n) <= SIGMAS * math.sqrt(2.0 * m) / n


def _binned_definition(shape: tuple[int, int], J: int, power: np.ndarray) -> np.ndarray:  # noqa: N803
    """M-PS-FREQ written in NumPy on the full plane: the binned spectrum of a field whose modes
    have the power ``power`` (N1, N2), with J_min = 0 and the default number of bins. On the
    sizes of these tests the only modes at 1/2 cycle per pixel are on the axes, where f is exact."""
    f = np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :])
    f_max = 1.0 / (2.0 * math.sqrt(2.0))
    n_bins = max(4, round(3 * (J - 1)))
    edges = np.linspace(math.log(f_max / 2 ** (J - 1)), math.log(f_max), n_bins + 1)
    counted = (f > 0) & (f <= 0.5)
    log_f = np.log(f[counted])
    found = []
    for low, high in itertools.pairwise(edges):
        window = np.exp(-((log_f - (low + high) / 2) ** 2) / (2 * (high - low) ** 2))
        found.append((window * power[counted]).sum() / window.sum())
    return np.array(found)


def _law_power(shape: tuple[int, int], log_amplitude: float, index: float) -> np.ndarray:
    """A f^(-β) on the modes the pre-filter keeps, f in cycles per pixel; 0 at the zero mode and
    beyond the disc (M-SYN-INIT, M-SYN-NYQ)."""
    f = np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :])
    kept = nyquist_mask(shape) & (f > 0)
    return np.where(kept, math.exp(log_amplitude) * np.where(kept, f, 1.0) ** (-index), 0.0)


@pytest.mark.parametrize(("shape", "J"), [((32, 32), 3), ((16, 24), 2)])
def test_power_law_is_fitted_and_lifted_above_every_bin(shape: tuple[int, int], J: int) -> None:  # noqa: N803
    """M-SYN-INIT, "Power law": on bins that follow A f_b^(-β) exactly, the index is β; on any
    bins, the index is the least-squares slope, and the binned spectrum expected of the start,
    written here on the full plane, is at least PS_b in every bin and equals it in one."""
    bins = log_gaussian_bins_cartesian(Data2D, shape, J, 0, max(4, round(3 * (J - 1))))
    f_b = bins.centers
    kept = nyquist_mask(shape)
    exact = fit_power_law_2d((3.0 * f_b**-2.5)[None, None], bins, kept)
    np.testing.assert_allclose(exact.beta, 2.5, rtol=1e-12)
    ps = 3.0 * f_b**-2.5 * np.exp(0.3 * np.random.default_rng(4).standard_normal(f_b.shape))
    law = fit_power_law_2d(np.stack([ps, 2.0 * ps])[None], bins, kept)  # two channels
    slope = np.polyfit(np.log(f_b), np.log(ps), 1)[0]
    np.testing.assert_allclose(law.beta[0], -slope, rtol=1e-12)
    np.testing.assert_allclose(law.log_amplitude[0, 1] - law.log_amplitude[0, 0], math.log(2.0))
    power = _law_power(shape, float(law.log_amplitude[0, 0]), float(law.beta[0, 0]))
    ratio: np.ndarray = _binned_definition(shape, J, power) / ps
    assert float(np.min(ratio)) == pytest.approx(1.0, abs=1e-12)
    assert float(np.max(ratio)) > 1.05


def test_index_of_the_power_law_is_at_most_the_steepest() -> None:
    """M-SYN-INIT, "The index": a slope steeper than 4, that of a smooth target, is replaced by
    4, and the amplitude is still the smallest that puts the law at or above every bin."""
    assert STEEPEST_INDEX == 4.0
    bins = log_gaussian_bins_cartesian(Data2D, (32, 32), 3, 0, 6)
    ps = (2.0 * bins.centers**-7.0)[None, None]
    law = fit_power_law_2d(ps, bins, nyquist_mask((32, 32)))
    assert float(law.beta[0, 0]) == 4.0
    power = _law_power((32, 32), float(law.log_amplitude[0, 0]), 4.0)
    ratio: np.ndarray = _binned_definition((32, 32), 3, power) / ps[0, 0]
    assert float(np.min(ratio)) == pytest.approx(1.0, abs=1e-12)
    assert int(np.argmin(ratio)) == 0  # the law of index 4 meets the steeper bins at the first


def test_power_law_on_another_running_shape_and_per_map(backend: Backend) -> None:
    """M-SYN-INIT, "The grid" and "Channels and batch": with a reference per map
    (``mean_field=False``), two maps of two channels have one law per map and channel; on
    running fields of another shape, the law is lifted on their grid, against the binned
    spectra of the targets, whose bin centres in cycles per pixel are the same."""
    x = np.random.default_rng(9).standard_normal((2, 2, 32, 32)).cumsum(axis=-1).cumsum(axis=-2)
    setup = _maps_setup(backend, Data2D(x, pbc=True), (2, 2, 16, 16), False, True, {"J": 2})
    start, said = _first_field(backend, "gaussian", 1, setup.objective, "float64")
    assert tuple(start.shape) == (2, 2, 16, 16)
    assert np.shape(said["index"]) == np.shape(said["log_amplitude"]) == (2, 2)
    ps = backend.to_numpy(setup.objective.reference.ps_sqrt).real ** 2  # (2, 2, n_b), targets
    for b, c in itertools.product(range(2), range(2)):
        power = _law_power((16, 16), said["log_amplitude"][b][c], said["index"][b][c])
        ratio: np.ndarray = _binned_definition((16, 16), 2, power) / ps[b, c]
        assert float(np.min(ratio)) == pytest.approx(1.0, abs=1e-10)


def test_gaussian_start_is_the_white_noise_coloured_by_the_power_law(backend: Backend) -> None:
    """The Gaussian start of a synthesis whose target's statistics hold a spectrum
    (M-SYN-INIT): the white noise of the seed, each mode multiplied by √A |f|^(-β/2), the zero
    mode left as it is, then the pre-filter; and A M_b(β) is at least the binned spectrum of the
    standardised target in every bin, computed here by the operator, and equals it in one."""
    white = np.random.default_rng(2).standard_normal((32, 32))
    red = np.fft.ifft2(np.fft.fft2(white) * np.sqrt(_law_power((32, 32), 0.0, 3.0))).real
    target = Data2D(np.exp(red / red.std())[None, None], pbc=True)  # a red target, index near 3
    setup = _maps_setup(backend, target, (2, 1, 32, 32), True, True, {})
    spectrum = setup.target_op.plan._spectrum_plan
    assert isinstance(spectrum, SpectrumEstimatorPlanCartesian)
    bins = spectrum.bins()
    start, said = _first_field(backend, "gaussian", 5, setup.objective, "float64")
    assert said["kind"] == "power_law"
    index, log_amplitude = said["index"][0][0], said["log_amplitude"][0][0]
    noise = backend.to_numpy(gaussian_start(backend, 5, (2, 1, 32, 32), "float64"))
    power = _law_power((32, 32), log_amplitude, index)
    amplitude = np.sqrt(power)
    amplitude[0, 0] = 1.0
    expected = np.fft.fft2(noise) * amplitude
    actual = np.fft.fft2(backend.to_numpy(start))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11 * np.abs(expected).max())
    standardized = target.with_array(setup.standardized.x)
    ps = backend.to_numpy(setup.target_op.apply(standardized, norm="none").full_grid("PS"))
    ratio: np.ndarray = _binned_definition((32, 32), bins.J, power) / ps.real.reshape(-1)
    assert float(np.min(ratio)) == pytest.approx(1.0, abs=1e-10)
    assert 2.0 < index < 4.0


def _gains_by_mode(
    backend: Backend,
    shape: tuple[int, int],
    J: int,  # noqa: N803
) -> tuple[np.ndarray, np.ndarray]:
    """|f| and G_j of each mode the pre-filter keeps but 0, ``(J + 1, modes)``, measured through
    the operator, with no use of its kernels: S2 of √2 cos(2π f·x + φ), a field of unit
    variance, averaged over φ = 0 and π/2, where the aliases of ±k cancel, and over the
    orientations; the low-pass scale last."""
    f1, f2 = (
        f.reshape(-1) for f in np.meshgrid(*(np.fft.fftfreq(n) for n in shape), indexing="ij")
    )
    inside = nyquist_mask(shape).reshape(-1) & (np.hypot(f1, f2) > 0)
    f1, f2 = f1[inside], f2[inside]
    grid1, grid2 = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    phase = 2 * np.pi * (f1[:, None, None] * grid1 + f2[:, None, None] * grid2)
    waves = math.sqrt(2.0) * np.stack([np.cos(phase), np.sin(phase)])  # (2, modes, *shape)
    data = Data2D(waves.reshape(-1, 1, *shape), pbc=True)
    stats = estel.STOperator(data, J, standardize=False, compute_PS=False).apply(data, norm="none")
    s2 = np.asarray(backend.to_numpy(stats.full_grid("S2"))).real[:, 0, 0]
    per_scale = np.concatenate([s2[:, :-1].mean(axis=-1), s2[:, -1:, 0]], axis=-1)
    return np.hypot(f1, f2), per_scale.reshape(2, -1, J + 1).mean(axis=0).T


@pytest.mark.parametrize("shape", [(16, 16), (16, 24)])
def test_without_a_spectrum_the_law_is_read_from_s2(
    backend: Backend, shape: tuple[int, int]
) -> None:
    """M-SYN-INIT, "Without a spectrum": the start is the white noise coloured by the law whose
    expected S2 has the slope of the target's over the wavelet scales, and is at least the
    target's S2 at every scale, the low-pass scale included, and equal at one. The S2 expected
    of a spectrum is computed from the gain of each mode, measured through the operator."""
    J = 2  # noqa: N806
    x = np.random.default_rng(3).standard_normal((2, 2, *shape)).cumsum(axis=-1)
    setup = _maps_setup(backend, Data2D(x, pbc=True), (2, 2, *shape), False, False, {"J": J})
    start, said = _first_field(backend, "gaussian", 7, setup.objective, "float64")
    assert said["kind"] == "power_law"
    assert np.shape(said["index"]) == (2, 2)  # one law per map and channel
    f, gains = _gains_by_mode(backend, shape, J)
    sigma = np.asarray(backend.to_numpy(setup.objective.reference.s2_sqrt)).real
    noise = np.fft.fft2(backend.to_numpy(gaussian_start(backend, 7, (2, 2, *shape), "float64")))
    actual = np.fft.fft2(backend.to_numpy(start))
    for b, c in itertools.product(range(2), range(2)):
        beta, log_a = said["index"][b][c], said["log_amplitude"][b][c]
        target = np.append((sigma[b, c, :J] ** 2).mean(axis=-1), sigma[b, c, J, 0] ** 2)
        ratio = math.exp(log_a) * (gains * f**-beta).sum(axis=-1) / math.prod(shape) / target
        assert float(np.min(ratio)) == pytest.approx(1.0, abs=1e-9)
        assert beta == 4.0 or np.polyfit(np.arange(J), np.log(ratio[:J]), 1)[0] == pytest.approx(
            0.0, abs=1e-9
        )
        amplitude = np.sqrt(_law_power(shape, log_a, beta))
        amplitude[0, 0] = 1.0
        expected = noise[b, c] * amplitude
        np.testing.assert_allclose(actual[b, c], expected, atol=1e-11 * np.abs(expected).max())


def test_law_of_s2_with_one_scale_is_white_and_the_index_is_bounded() -> None:
    """With J = 1 no slope exists and the index is 0; an index from -4 to 4 is found exactly,
    blue ones included, and one outside gives the nearer bound. The amplitude is still the
    smallest that puts the law at or above every scale."""
    frequencies = np.array([0.05, 0.1, 0.2, 0.4])
    one = ScaleGains(frequencies, np.array([[0.0, 0.1, 0.5, 1.0], [1.0, 0.5, 0.1, 0.0]]))
    law = fit_power_law_s2_2d(np.array([[[2.0, 3.0]]]), one)
    assert float(law.beta[0, 0]) == 0.0
    assert math.exp(float(law.log_amplitude[0, 0])) == pytest.approx(3.0 / 1.6)
    two = ScaleGains(frequencies, np.array([[0, 0, 0.5, 1.0], [0, 1.0, 0.5, 0], [1.0, 0.5, 0, 0]]))
    for beta, expected in ((7.0, 4.0), (2.5, 2.5), (-3.0, -3.0), (-90.0, -4.0)):
        s2 = np.matmul(two.gains, frequencies**-beta)
        law = fit_power_law_s2_2d(s2[None, None], two)
        assert float(law.beta[0, 0]) == pytest.approx(expected, abs=1e-9)
        ratio = np.exp(law.log_amplitude) * np.matmul(two.gains, frequencies**-expected) / s2
        assert float(np.min(ratio)) == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("n_batch", [1, 2])
def test_start_on_healpix_data_has_the_variance_of_the_target(
    backend: Backend, n_batch: int
) -> None:
    """On HEALPix data, which have no power law (M-SYN-INIT, "On HEALPix data"): the white noise
    of the seed, the batch scaled together so that its variance, about its mean, is the target's
    to 1e-12: 1 for a single standardised target."""
    target = DataHealpix(np.random.default_rng(3).standard_normal((1, 1, 192)) * 3.0, depth=2)
    setup = _maps_setup(backend, target, (n_batch, 1, 192), True, False, {"J": 2})
    start, said = _first_field(backend, "gaussian", 7, setup.objective, "float64")
    assert said == {"kind": "white"}
    actual = backend.to_numpy(start)
    assert actual.var() == pytest.approx(1.0, rel=1e-12)
    noise = backend.to_numpy(gaussian_start(backend, 7, (n_batch, 1, 192), "float64"))
    np.testing.assert_allclose(actual, noise * math.sqrt(1.0 / noise.var()), atol=1e-12)


def test_start_on_healpix_data_takes_the_batch_mean_of_the_reference_variance(
    backend: Backend,
) -> None:
    """With ``mean_field=True`` and targets of different means, the batch mean of ``var_ref``
    is below 1 (M-SYN-TARGET, item 4), and the start has that variance, not 1."""
    x = np.random.default_rng(4).standard_normal((3, 1, 192))
    target = DataHealpix(x + np.array([0.0, 2.0, 5.0])[:, None, None], depth=2)
    setup = _maps_setup(backend, target, (2, 1, 192), True, False, {"J": 2})
    expected = float(np.mean(backend.to_numpy(setup.objective.reference.var)[:, 0]))
    assert expected < 0.5
    start, _ = _first_field(backend, "gaussian", 7, setup.objective, "float64")
    assert backend.to_numpy(start).var() == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("shape", [(16, 16), (16, 24), (15, 20)])
def test_kept_modes_are_those_of_the_prefilter(backend: Backend, shape: tuple[int, int]) -> None:
    """The modes the Gaussian start counts as kept, read from the response of the geometry
    hook to an impulse, are those of M-SYN-NYQ."""
    np.testing.assert_array_equal(
        kept_modes_2d(backend, _running((1, 1, *shape))), nyquist_mask(shape)
    )


def test_scaling_to_a_variance_is_per_channel_over_the_batch(backend: Backend) -> None:
    """One factor per channel for the whole batch: the pooled variance of each channel is the
    batch mean of the reference variances, and the fields keep their ratios (M-SYN-INIT)."""
    x = np.random.default_rng(6).standard_normal((3, 2, 48)) * np.array([1.0, 5.0])[:, None]
    var = np.array([[2.0, 0.5], [4.0, 1.5]])
    actual = backend.to_numpy(
        scaled_to_variance(backend, backend.asarray(x, "float64"), backend.asarray(var, "float64"))
    )
    np.testing.assert_allclose(actual.var(axis=(0, 2)), [3.0, 1.0], rtol=1e-12)
    np.testing.assert_allclose(actual / x, np.broadcast_to((actual / x)[:1, :, :1], x.shape))


def test_manifest_says_what_the_start_was(backend: Backend) -> None:
    """``manifest["start"]``: the power law on 2D data, with the spectrum, from maps and from
    statistics, and without it; the white noise on HEALPix data; and a given ``init``, which
    stays as it is (M-SYN-INIT)."""
    target = Data2D(np.random.default_rng(8).standard_normal((1, 1, 16, 16)), pbc=True)
    options: dict[str, Any] = {"max_iter": 1, "st_kwargs": {"J": 2}}
    with_ps = estel.synthesize_from_maps(target, **options)
    assert with_ps.manifest["start"]["kind"] == "power_law"
    assert np.shape(with_ps.manifest["start"]["index"]) == (1, 1)
    without = estel.synthesize_from_maps(target, compute_PS=False, **options)
    assert without.manifest["start"]["kind"] == "power_law"
    assert without.manifest["start"]["index"] != with_ps.manifest["start"]["index"]
    given = estel.synthesize_from_maps(target, init=np.ones((16, 16)), **options)
    assert given.manifest["start"] == {"kind": "given"}
    stats = estel.STOperator(target, 2, standardize=True).apply(target, norm="self")
    from_stats = estel.synthesize_from_stats(stats, n_batch=2, max_iter=1)
    assert from_stats.manifest["start"]["kind"] == "power_law"
    sky = DataHealpix(np.random.default_rng(8).standard_normal((1, 1, 192)), depth=2)
    on_sphere = estel.synthesize_from_maps(sky, max_iter=1)
    assert on_sphere.manifest["start"] == {"kind": "white"}


def test_checkpoints_keep_what_the_start_was(backend: Backend, tmp_path: Path) -> None:
    """A checkpoint holds what the start was, and a resumed run repeats it; a checkpoint that
    holds none, written before LF59, resumes the same run and says ``unknown``."""
    target = Data2D(np.random.default_rng(8).standard_normal((1, 1, 16, 16)), pbc=True)
    options: dict[str, Any] = {"max_iter": 3, "st_kwargs": {"J": 2}}
    first = estel.synthesize_from_maps(
        target, checkpoint_every=2, checkpoint_dir=tmp_path, **options
    )
    resumed = estel.synthesize_from_maps(target, resume_from=first.checkpoints[0], **options)
    assert resumed.manifest["start"] == first.manifest["start"]
    stored = _checkpoints.load(first.checkpoints[0])
    meta = {key: value for key, value in stored.meta.items() if key != "start"}
    old = tmp_path / "old.npz"
    _checkpoints.save(old, dataclasses.replace(stored, meta=meta))  # the same file, less `start`
    again = estel.synthesize_from_maps(target, resume_from=old, **options)
    assert again.manifest["start"] == {"kind": "unknown"}
    np.testing.assert_array_equal(again.losses, first.losses)


@pytest.mark.parametrize(
    "shape", [(16, 16), (32, 32), (20, 20), (16, 24), (24, 16), (15, 15), (15, 20), (12, 40)]
)
def test_prefilter_is_its_definition(backend: Backend, shape: tuple[int, int]) -> None:
    """M-SYN-NYQ against its definition written in exact fractions, on square, rectangular and
    odd fields: modes on the circle kept, corners removed, a projection that leaves the mean
    unchanged; for a rectangle, 1/2 cycle per pixel on both axes (LF64, OP-54)."""
    x = np.random.default_rng(sum(shape)).standard_normal((2, 3, *shape))
    once = backend.to_numpy(nyquist_filter(backend, backend.asarray(x, "float64")))
    np.testing.assert_allclose(once, _definition(x), rtol=0, atol=1e-13)
    twice = backend.to_numpy(nyquist_filter(backend, backend.asarray(once, "float64")))
    np.testing.assert_allclose(twice, once, rtol=0, atol=1e-13)
    np.testing.assert_allclose(once.mean(axis=(-2, -1)), x.mean(axis=(-2, -1)), atol=1e-14)
    kept = nyquist_mask(shape)
    counts = {(16, 16): 195, (32, 32): 795}
    if shape in counts:
        assert int(kept.sum()) == counts[shape]
        half = shape[0] // 2
        assert kept[half, 0]  # (N/2, 0), on the circle
        assert kept[0, half]  # (0, N/2), on the circle
        assert not kept[half, half]  # a corner
    if shape == (16, 24):  # up to the Nyquist mode of each axis, where OP-54 stopped at 8
        assert kept[8, 0]
        assert kept[0, 12]
        assert int(kept.sum()) == 295
    if shape == (20, 20):  # off the axes, 6² + 8² = 10²: on the circle, kept
        assert kept[6, 8]


@pytest.mark.parametrize("n", [15, 16, 20, 32, 64])
def test_prefilter_of_a_square_field_is_a_disc_of_mode_numbers(n: int) -> None:
    """On a square grid the physical disc is the disc k₁² + k₂² ≤ (N/2)², mode for mode, tested
    here on float64 frequencies as ESTEL 1.0.0 did, so square syntheses keep their values
    (LF64), but at the sizes of the next test, the smallest 98."""
    k = np.fft.fftfreq(n, d=1.0 / n)
    disc = k[:, None] ** 2 + k[None, :] ** 2 <= (n / 2) ** 2
    np.testing.assert_array_equal(nyquist_mask((n, n)), disc)


@pytest.mark.parametrize("n", [98, 196])
def test_prefilter_keeps_the_modes_on_the_circle_whatever_the_rounding(n: int) -> None:
    """The cut is computed in integers: at these sizes n x (1/n) is rounded, and the float64 test
    of 1.0.0 lost the Nyquist modes of the two axes, which M-SYN-NYQ keeps (LF64)."""
    kept = nyquist_mask((n, n))
    k = np.rint(np.fft.fftfreq(n) * n).astype(int)
    np.testing.assert_array_equal(kept, 4 * (k[:, None] ** 2 + k[None, :] ** 2) <= n * n)
    assert kept[n // 2, 0]
    assert kept[0, n // 2]


@pytest.mark.parametrize("shape", [(16, 16), (16, 32), (32, 12), (15, 20), (20, 15)])
def test_prefilter_keeps_the_modes_that_the_bins_read(shape: tuple[int, int]) -> None:
    """The modes kept are those of the bins of the 2D spectrum, with the mean (M-SYN-NYQ,
    M-PS-FREQ): no bin is partly empty on a rectangle (LF64)."""
    bins = log_gaussian_bins_cartesian(Data2D, shape, 2, 0, 4)
    np.testing.assert_array_equal(
        nyquist_mask(shape)[:, : shape[1] // 2 + 1], bins.mode_weights > 0
    )
