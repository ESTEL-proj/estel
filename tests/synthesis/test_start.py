"""The start of a synthesis and the Nyquist pre-filter (task T6.1, issue #28; card LF59;
maths.md M-SYN-INIT, M-SYN-NYQ).

The start and the pre-filter are compared with their oracle, ``estel._spec.synthesis``, which
``tests/spec/test_synthesis.py`` checks. The start is ``(n_batch, Nc, N1, N2)``, or
``running_shape``. The initial field given is used as it is. The Gaussian start is a white noise of
unit variance drawn from an explicit key, coloured on 2D data by the power law that has the
variance of the target and an index fitted on its binned spectrum when the loss holds the
spectrum, on its S2 otherwise, and scaled to the variance of the target on HEALPix data (LF59).
Then comes the pre-filter, which sets to 0 every mode beyond 1/2 cycle per pixel, where
(k₁/N₁)² + (k₂/N₂)² > 1/4, and keeps the others (LF64). The statistical thresholds are five
standard deviations of the estimator, computed from the number of pixels or of modes kept.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import estel
from estel import Data2D, DataHealpix, _config
from estel._spec import cartesian, spectra
from estel._spec import synthesis as spec
from estel.backend._protocol import Backend
from estel.data._cartesian import nyquist_filter, nyquist_mask
from estel.spectra._bins import log_gaussian_bins_cartesian
from estel.synthesis import _api, _checkpoints
from estel.synthesis._api import _first_field, _maps_setup, _running_data, _start
from estel.synthesis._init import (
    STEEPEST_INDEX,
    ScaleGains,
    fit_index_2d,
    fit_index_s2_2d,
    gaussian_start,
    kept_modes_2d,
    power_law_of_variance_2d,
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


@pytest.mark.parametrize(("shape", "J"), [((32, 32), 3), ((16, 24), 2)])
def test_index_of_the_power_law_is_that_of_the_oracle(shape: tuple[int, int], J: int) -> None:  # noqa: N803
    """M-SYN-INIT, "The index": on bins that follow a law exactly, on any bins, and on bins
    steeper than the largest index, 4, as those of a smooth target."""
    bins = log_gaussian_bins_cartesian(Data2D, shape, J, 0, max(4, round(3 * (J - 1))))
    f_b = bins.centers
    noise = np.exp(0.3 * np.random.default_rng(4).standard_normal(f_b.shape))
    ps = np.stack([3.0 * f_b**-2.5, f_b**-2.5 * noise, 2.0 * f_b**-7.0])[None]  # three channels
    actual = fit_index_2d(ps, bins)
    np.testing.assert_allclose(actual, spec.spec_index_spectrum_2d(ps, f_b), rtol=1e-12)
    assert STEEPEST_INDEX == actual[0, 2] == 4.0


@pytest.mark.parametrize("shape", [(32, 32), (16, 24), (15, 20)])
def test_amplitude_of_the_power_law_is_that_of_the_oracle(shape: tuple[int, int]) -> None:
    """M-SYN-INIT, "The amplitude": that of the variance of the target, for each map and channel
    and any index."""
    beta = np.array([[0.0, 2.0], [4.0, -1.5]])
    var = np.array([[1.0, 0.3], [2.0, 5.0]])
    law = power_law_of_variance_2d(beta, var, shape)
    np.testing.assert_array_equal(law.beta, beta)
    expected = spec.spec_amplitude_2d(beta, var, shape)
    np.testing.assert_allclose(np.exp(law.log_amplitude), expected, rtol=1e-12)


@pytest.mark.parametrize(
    ("with_spectrum", "n_maps", "shape", "running"),
    [
        (True, 1, (32, 32), (32, 32)),
        (True, 2, (32, 32), (16, 16)),
        (False, 1, (16, 16), (16, 16)),
        (False, 2, (12, 16), (12, 16)),
        (False, 2, (32, 32), (16, 16)),
    ],
)
def test_gaussian_start_is_that_of_the_oracle(
    backend: Backend,
    with_spectrum: bool,
    n_maps: int,
    shape: tuple[int, int],
    running: tuple[int, int],
) -> None:
    """The start of two fields of two channels, from one map, whose law serves both fields, or
    from two maps with a reference per map (``mean_field=False``), a law each: the white noise of
    the seed coloured by the law of each channel, then the pre-filter (M-SYN-INIT). The oracle
    computes everything from the maps but the noise: the statistics, the index, from the spectrum
    or from S2, the amplitude and the field. On running fields of another shape, the law is that
    of their grid ("The grid"), and the number of bins the smaller default of the two shapes
    (M-SYN-OPS)."""
    x = np.random.default_rng(9).standard_normal((n_maps, 2, *shape)).cumsum(axis=-1)
    target = Data2D(x, pbc=True)
    setup = _maps_setup(backend, target, (2, 2, *running), False, with_spectrum, {"J": 2})
    start, said = _first_field(backend, "gaussian", 7, setup.objective, "float64")
    n_bins = None
    if with_spectrum:
        n_bins = min(spectra.spec_spectrum_bins_2d(s)["n_bins"] for s in (shape, running))
    stats = cartesian.spec_apply(
        x, 2, True, J=2, norm="none", compute_PS=with_spectrum, n_bins=n_bins
    )
    if with_spectrum:
        auto = np.stack([stats["PS"][:, c, c].real for c in range(2)], axis=1)
        bins = spectra.spec_spectrum_bins_frequency_2d(running, 2, n_bins=n_bins)
        beta = spec.spec_index_spectrum_2d(auto, bins["centers"])
    else:  # the two wavelet scales, without the low-pass one
        auto = np.stack([stats["S2"][:, c, c, :2].real for c in range(2)], axis=1)
        beta = spec.spec_index_scales_2d(auto, running)
    amplitude = spec.spec_amplitude_2d(beta, stats["var"], running)
    assert said["kind"] == "power_law"
    np.testing.assert_allclose(said["index"], beta, rtol=0, atol=1e-11)
    np.testing.assert_allclose(np.exp(said["log_amplitude"]), amplitude, rtol=1e-11)
    noise = backend.to_numpy(gaussian_start(backend, 7, (2, 2, *running), "float64"))
    expected = spec.spec_start_2d(noise, beta, amplitude)
    actual = backend.to_numpy(start)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11 * np.abs(expected).max())


def test_law_from_the_statistics_is_that_from_the_maps(backend: Backend) -> None:
    """M-SYN-INIT: from the statistics of a red target, the law is that of the synthesis from the
    target itself."""
    x = np.random.default_rng(2).standard_normal((1, 1, 32, 32)).cumsum(axis=-1).cumsum(axis=-2)
    target = Data2D(x, pbc=True)
    setup = _maps_setup(backend, target, (2, 1, 32, 32), True, True, {})
    _, said = _first_field(backend, "gaussian", 5, setup.objective, "float64")
    own = estel.STOperator(target, standardize=True).apply(target, norm="self")
    from_stats = estel.synthesize_from_stats(own, n_batch=2, max_iter=1).manifest["start"]
    np.testing.assert_allclose(from_stats["index"], said["index"], rtol=1e-10)
    np.testing.assert_allclose(from_stats["log_amplitude"], said["log_amplitude"], rtol=1e-10)


def test_index_of_the_power_law_is_the_smaller_of_two_slopes() -> None:
    """M-SYN-INIT, "The index", on spectra whose slopes from bin to bin are given: the median of
    the slopes when a bin that stands out steepens the least-squares slope (a peak in the second
    bin), the least-squares slope when the median is the steeper (a break), the mean of the two
    middle slopes when their number is even, the one slope of two bins, 0 with a single bin."""

    def index(slopes: list[float]) -> float:
        n_bins = len(slopes) + 1
        bins = log_gaussian_bins_cartesian(Data2D, (32, 32), 3, 0, n_bins)
        steps = np.array(slopes) * np.diff(bins.log_centers)
        ps = np.exp(-np.concatenate([[0.0], np.cumsum(steps)]))
        return float(fit_index_2d(ps[None, None], bins)[0, 0])

    def fitted(slopes: list[float]) -> float:  # the bins are equally spaced in ln f
        y = np.concatenate([[0.0], np.cumsum(slopes)])
        return float(np.polyfit(np.arange(y.size), y, 1)[0])

    peak, broken = [-7.0, 12.0, 2.0, 1.0, 2.0], [0.0, 0.0, 3.0, 3.5, 3.9]
    assert fitted(peak) > 2.2
    assert index(peak) == pytest.approx(2.0, rel=1e-12)
    assert fitted(broken) < 2.9
    assert index(broken) == pytest.approx(fitted(broken), rel=1e-12)
    even = [-6.0, 14.0, 1.0, 2.0]
    assert fitted(even) > 1.6
    assert index(even) == pytest.approx(1.5, rel=1e-12)
    assert index([2.5]) == pytest.approx(2.5, rel=1e-12)
    assert index([]) == 0.0


def test_index_of_s2_is_white_with_one_scale_and_is_bounded() -> None:
    """With J = 1 no slope exists and the index is 0; an index from -4 to 4 is found exactly,
    blue ones included, and one outside gives the nearer bound."""
    frequencies = np.array([0.05, 0.1, 0.2, 0.4])
    one = ScaleGains(frequencies, np.array([[0.0, 0.1, 0.5, 1.0]]))
    assert float(fit_index_s2_2d(np.array([[[2.0]]]), one)[0, 0]) == 0.0
    two = ScaleGains(frequencies, np.array([[0, 0, 0.5, 1.0], [0, 1.0, 0.5, 0]]))
    for beta, expected in ((7.0, 4.0), (2.5, 2.5), (-3.0, -3.0), (-90.0, -4.0)):
        s2 = np.matmul(two.gains, frequencies**-beta)
        index = float(fit_index_s2_2d(s2[None, None], two)[0, 0])
        assert index == pytest.approx(expected, abs=1e-9)


def test_start_on_2d_data_without_a_law(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Where a value the law is fitted on is not positive, the start is the white noise,
    pre-filtered, then scaled to the variance of the target (M-SYN-INIT, "On HEALPix data")."""
    monkeypatch.setattr(_api, "_power_law_2d", lambda *_: None)
    target = Data2D(np.random.default_rng(3).standard_normal((1, 2, 16, 24)), pbc=True)
    setup = _maps_setup(backend, target, (2, 2, 16, 24), True, False, {"J": 2})
    start, said = _first_field(backend, "gaussian", 7, setup.objective, "float64")
    assert said == {"kind": "white"}
    noise = backend.to_numpy(gaussian_start(backend, 7, (2, 2, 16, 24), "float64"))
    expected = spec.spec_start_white(spec.spec_prefilter_2d(noise), np.ones((1, 2)))
    np.testing.assert_allclose(backend.to_numpy(start), expected, rtol=0, atol=1e-12)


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
    expected = spec.spec_start_white(noise, np.ones((1, 1)))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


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
    """One factor per channel for the whole batch, from the batch mean of the reference
    variances, as in the oracle (M-SYN-INIT)."""
    x = np.random.default_rng(6).standard_normal((3, 2, 48)) * np.array([1.0, 5.0])[:, None]
    var = np.array([[2.0, 0.5], [4.0, 1.5]])
    actual = backend.to_numpy(
        scaled_to_variance(backend, backend.asarray(x, "float64"), backend.asarray(var, "float64"))
    )
    np.testing.assert_allclose(actual, spec.spec_start_white(x, var), rtol=1e-12)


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
    """M-SYN-NYQ against its oracle, on square, rectangular and odd fields: modes on the
    circle kept, corners removed, a projection that leaves the mean unchanged; for a rectangle,
    1/2 cycle per pixel on both axes (LF64, OP-54)."""
    x = np.random.default_rng(sum(shape)).standard_normal((2, 3, *shape))
    once = backend.to_numpy(nyquist_filter(backend, backend.asarray(x, "float64")))
    np.testing.assert_allclose(once, spec.spec_prefilter_2d(x), rtol=0, atol=1e-13)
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
    np.testing.assert_array_equal(kept, spectra.spec_mode_frequencies_2d((n, n))[1])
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
