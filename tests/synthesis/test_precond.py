"""The preconditioning of a synthesis (card LF70; maths.md M-SYN-PRECOND): on 2D data,
L-BFGS optimises a variable v, of which the running field is a filtered copy,
u = F⁻¹(A F(v)).

Section 5 of ``docs/maths.md`` has no oracle (transfer document, Part IV, §22, "No oracle for the
syntheses"): these tests check the filter A, the variable at the start, the field of a run and
its checkpoints against the definitions of M-SYN-PRECOND written here in NumPy. The loss handed
to L-BFGS is checked in ``tests/synthesis/test_definitions.py``.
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
from estel.backend import _registry
from estel.backend._protocol import Backend
from estel.data._cartesian import nyquist_mask
from estel.synthesis import _api, _checkpoints
from estel.synthesis._api import (
    _first_field,
    _maps_setup,
    _power_law_2d,
    _preconditioning,
    _variable_amplitude_2d,
)
from estel.synthesis._init import (
    PowerLaw,
    coloured_2d,
    gaussian_start,
    inverse_amplitude,
    variable_amplitude_2d,
)

pytestmark = pytest.mark.maths("M-SYN-PRECOND")


class _StopError(Exception):
    """Raised by the spy of ``Backend.lbfgs`` once it has recorded its call."""


N = 16
OPTIONS: dict[str, Any] = {"st_kwargs": {"J": 2}, "seed": 3}


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _target(seed: int = 0) -> Data2D:
    """A red target of 16 x 16 pixels: a white noise summed along both axes."""
    white = np.random.default_rng(seed).standard_normal((N, N))
    return Data2D(np.cumsum(np.cumsum(white, axis=0), axis=1)[None, None], pbc=True)


def _frequencies(shape: tuple[int, int]) -> np.ndarray:
    """|f| of each mode, in cycles per pixel."""
    return np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :])


def _definition(shape: tuple[int, int], beta: float, log_amplitude: float) -> np.ndarray:
    """A of M-SYN-PRECOND written in NumPy, with β₀ = 2."""
    f = _frequencies(shape)
    inside = nyquist_mask(shape) & (f > 0)
    scale = math.sqrt(sum(f[inside] ** -2.0) / (shape[0] * shape[1]))
    a = np.zeros(shape)
    a[inside] = math.exp(log_amplitude / 2) * scale * f[inside] ** (-(beta - 2.0) / 2)
    a[0, 0] = 1.0
    return a


@pytest.mark.parametrize("shape", [(16, 16), (16, 24)])
def test_filter_is_its_definition(shape: tuple[int, int]) -> None:
    """A on the modes kept, 1 at the zero mode, 0 on the modes the pre-filter removes; its
    inverse on the modes kept; and a constant on those modes for a target of index 2."""
    law = PowerLaw(np.array([[3.0, 2.0]]), np.array([[1.2, -0.4]]))
    kept = nyquist_mask(shape)
    actual = variable_amplitude_2d(law, kept, 2.0)
    assert actual.shape == (1, 2, *shape)
    np.testing.assert_allclose(actual[0, 0], _definition(shape, 3.0, 1.2), rtol=1e-12)
    np.testing.assert_allclose(actual[0, 1], _definition(shape, 2.0, -0.4), rtol=1e-12)
    assert actual[0, 0, 0, 0] == 1.0
    assert not actual[0, 0][~kept].any()
    nonzero = kept & (_frequencies(shape) > 0)
    assert np.ptp(actual[0, 1][nonzero]) <= 1e-12 * actual[0, 1][nonzero].max()
    inverse = inverse_amplitude(actual)
    np.testing.assert_allclose((actual * inverse)[..., kept], 1.0, rtol=1e-12)
    assert not inverse[..., ~kept].any()


def test_variable_at_the_gaussian_start(backend: Backend) -> None:
    """v₀ = F⁻¹(F(u₀) / A): for the Gaussian start it is the white noise of the seed with the
    spectrum |f|^(-2) / s², of unit expected variance, with no power beyond the disc; and
    F⁻¹(A F(v₀)) is u₀."""
    setup = _maps_setup(backend, _target(), (2, 1, N, N), True, True, {"J": 2})
    objective = setup.objective
    u0, _ = _first_field(backend, "gaussian", 5, objective, "float64")
    said = _preconditioning(_power_law_2d(backend, objective))
    assert said["kind"] == "power_law"
    assert said["standard_index"] == 2.0
    amplitude = _variable_amplitude_2d(backend, objective, said, "float64")
    assert amplitude is not None
    v0 = coloured_2d(backend, u0, amplitude.inverse)
    f = _frequencies((N, N))
    inside = nyquist_mask((N, N)) & (f > 0)
    colour = np.zeros((N, N))
    colour[inside] = 1.0 / f[inside]
    colour = colour / math.sqrt((colour**2).sum() / N**2)
    assert (colour**2).sum() / N**2 == pytest.approx(1.0)  # the expected variance of v₀
    noise = backend.to_numpy(gaussian_start(backend, 5, (2, 1, N, N), "float64"))
    expected = np.fft.fft2(noise) * colour
    actual = np.fft.fft2(backend.to_numpy(v0))
    scale = np.abs(expected).max()
    np.testing.assert_allclose(actual[..., inside], expected[..., inside], atol=1e-11 * scale)
    assert np.abs(actual[..., ~nyquist_mask((N, N))]).max() <= 1e-12 * scale
    back = backend.to_numpy(coloured_2d(backend, v0, amplitude.forward))
    np.testing.assert_allclose(back, backend.to_numpy(u0), atol=1e-12 * np.abs(back).max())


def test_field_has_no_power_beyond_the_disc_and_its_loss_is_the_loss(backend: Backend) -> None:
    """A run of a few iterations from a given start (``max_iter`` 8, which caps the
    evaluations at 10): the field has no power on the modes the pre-filter removes, and the
    last loss of the run is the loss of M-SYN-LOSS at that field, computed here by the loss of
    a synthesis without the variable."""
    target = _target(1)
    init = np.random.default_rng(2).standard_normal((N, N))
    result = estel.synthesize_from_maps(target, init=init, max_iter=8, **OPTIONS)
    assert result.n_iter >= 2
    assert result.manifest["preconditioning"]["kind"] == "power_law"
    field = np.asarray(backend.to_numpy(result.field))
    transform = np.fft.fft2(field)
    assert np.abs(transform[..., ~nyquist_mask((N, N))]).max() <= 1e-12 * np.abs(transform).max()
    setup = _maps_setup(backend, target, (1, 1, N, N), True, True, {"J": 2})
    mean = backend.to_numpy(setup.standardized.mean).reshape(-1)[0]
    std = backend.to_numpy(setup.standardized.std).reshape(-1)[0]
    u = backend.asarray(((field - mean) / std).reshape(1, 1, N, N), "float64")
    loss = float(backend.to_numpy(setup.objective(u)))
    assert loss == pytest.approx(float(result.losses[-1]), rel=1e-9)
    assert result.losses[-1] < result.losses[0]


def test_without_the_spectrum_the_law_is_that_of_s2(backend: Backend) -> None:
    """Without the spectrum in the loss, the filter is that of the power law read from S2, the
    one of the start (M-SYN-INIT, "Without a spectrum"), and the field has no power beyond the
    disc; on HEALPix data there is no law and no variable."""
    result = estel.synthesize_from_maps(_target(), compute_PS=False, max_iter=4, **OPTIONS)
    said = result.manifest["preconditioning"]
    assert said["kind"] == "power_law"
    assert said["index"] == result.manifest["start"]["index"]
    transform = np.fft.fft2(np.asarray(backend.to_numpy(result.field)))
    assert np.abs(transform[..., ~nyquist_mask((N, N))]).max() <= 1e-12 * np.abs(transform).max()
    sky = DataHealpix(np.random.default_rng(4).standard_normal((1, 1, 192)), depth=2)
    on_sphere = estel.synthesize_from_maps(sky, max_iter=1)
    assert on_sphere.manifest["preconditioning"] == {"kind": "none"}


def test_without_a_law_the_loss_is_that_of_the_projected_field(
    backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M-SYN-LOSS, "The projection": where no power law exists on 2D data, L-BFGS optimises u,
    and the loss is computed on P(u): power added beyond the disc changes nothing to it, and the
    field of a run has none."""
    monkeypatch.setattr(_api, "_power_law_2d", lambda *_: None)
    target = _target(1)
    init = np.random.default_rng(2).standard_normal((N, N))
    result = estel.synthesize_from_maps(target, init=init, max_iter=4, **OPTIONS)
    assert result.manifest["preconditioning"] == {"kind": "none"}
    transform = np.fft.fft2(np.asarray(backend.to_numpy(result.field)))
    assert np.abs(transform[..., ~nyquist_mask((N, N))]).max() <= 1e-12 * np.abs(transform).max()
    calls: list[Any] = []

    def spy(fun: Any, x0: Any, **settings: Any) -> Any:
        calls.append((fun, x0))
        raise _StopError

    monkeypatch.setattr(_registry.backend_named(backend.name), "lbfgs", spy)
    with pytest.raises(_StopError):
        estel.synthesize_from_maps(target, init=init, max_iter=4, **OPTIONS)
    ((fun, x0),) = calls
    corner = backend.asarray((-1.0) ** np.add.outer(np.arange(N), np.arange(N)), "float64")
    assert float(fun(x0 + 5.0 * corner)) == pytest.approx(float(fun(x0)), rel=1e-12)


def test_one_filter_per_map_and_channel_with_a_reference_per_map(backend: Backend) -> None:
    """With ``mean_field=False`` the reference is per map: two maps of two channels have four
    power laws and four filters, and the fields of a short run have no power beyond the disc."""
    x = np.random.default_rng(3).standard_normal((2, 2, N, N)).cumsum(axis=-1).cumsum(axis=-2)
    result = estel.synthesize_from_maps(
        Data2D(x, pbc=True), n_batch=2, mean_field=False, max_iter=4, **OPTIONS
    )
    said = result.manifest["preconditioning"]
    assert np.shape(said["index"]) == np.shape(said["log_amplitude"]) == (2, 2)
    assert said["index"] == result.manifest["start"]["index"]
    transform = np.fft.fft2(np.asarray(backend.to_numpy(result.field)))
    assert tuple(transform.shape) == (2, 2, N, N)
    assert np.abs(transform[..., ~nyquist_mask((N, N))]).max() <= 1e-12 * np.abs(transform).max()
    assert result.losses[-1] < result.losses[0]


def test_checkpoints_hold_the_field_and_the_variable(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkpoint holds u under ``field``, for whoever reads the running field, and v under
    ``variable``, with what rebuilds A: u is F⁻¹(A F(v)), and the resumed run follows the same
    trajectory. A checkpoint of format 1, as those written before LF70, holds no variable: its
    run resumes with u as its variable, on the trajectory of a run without the variable. That a
    run which writes checkpoints is, bit for bit, the run that writes none is checked in
    ``tests/synthesis/test_api.py``
    (``test_checkpoints_are_written_and_resume_the_same_run``)."""
    target = _target(2)
    whole = estel.synthesize_from_maps(
        target, max_iter=4, checkpoint_every=2, checkpoint_dir=tmp_path / "new", **OPTIONS
    )
    stored = _checkpoints.load(whole.checkpoints[-1])
    said = stored.meta["preconditioning"]
    assert said == whole.manifest["preconditioning"]
    assert stored.variable is not None
    a = _definition((N, N), said["index"][0][0], said["log_amplitude"][0][0])
    expected = np.fft.ifft2(np.fft.fft2(stored.variable) * a).real
    np.testing.assert_allclose(stored.field, expected, atol=1e-12 * np.abs(expected).max())
    assert np.abs(stored.field - stored.variable).max() > 1e-3 * np.abs(stored.field).max()
    setup = _maps_setup(backend, target, (1, 1, N, N), True, True, {"J": 2})
    mean = backend.to_numpy(setup.standardized.mean).reshape(-1)[0]
    std = backend.to_numpy(setup.standardized.std).reshape(-1)[0]
    final = np.asarray(backend.to_numpy(whole.field)).reshape(1, 1, N, N)
    np.testing.assert_allclose(stored.field * std + mean, final, atol=1e-12 * np.abs(final).max())
    resumed = estel.synthesize_from_maps(
        target, max_iter=4, resume_from=whole.checkpoints[0], **OPTIONS
    )
    np.testing.assert_array_equal(resumed.losses, whole.losses)

    with monkeypatch.context() as patch:  # the run of an earlier version: no variable
        patch.setattr(_api, "_preconditioning", lambda law: {"kind": "none"})
        before = estel.synthesize_from_maps(
            target, max_iter=4, checkpoint_every=2, checkpoint_dir=tmp_path / "old", **OPTIONS
        )
    old = _checkpoints.load(before.checkpoints[0])
    meta = {key: value for key, value in old.meta.items() if key != "preconditioning"}
    path = tmp_path / "old" / "checkpoint_000002.npz"
    with monkeypatch.context() as patch:  # written as format 1, the format before LF70
        patch.setattr(_checkpoints, "FORMAT", 1)
        _checkpoints.save(path, _checkpoints.Checkpoint(old.field, old.losses, old.state, meta))
    assert _checkpoints.FORMAT == 2
    again = estel.synthesize_from_maps(target, max_iter=4, resume_from=path, **OPTIONS)
    assert again.manifest["preconditioning"] == {"kind": "none"}
    np.testing.assert_array_equal(again.losses, before.losses)
    assert not np.array_equal(before.losses, whole.losses)


def test_checkpoint_that_disagrees_on_the_variable_is_refused(
    backend: Backend, tmp_path: Path
) -> None:
    """A checkpoint whose manifest says a variable while its arrays hold none, or the other way
    round, was changed after it was written: resuming it says so, and what to do."""
    target = _target(2)
    options: dict[str, Any] = {"max_iter": 4, **OPTIONS}
    first = estel.synthesize_from_maps(
        target, checkpoint_every=2, checkpoint_dir=tmp_path, **options
    )
    stored = _checkpoints.load(first.checkpoints[0])
    without_array = tmp_path / "without_array.npz"
    _checkpoints.save(without_array, dataclasses.replace(stored, variable=None))
    meta = {key: value for key, value in stored.meta.items() if key != "preconditioning"}
    without_manifest = tmp_path / "without_manifest.npz"
    _checkpoints.save(without_manifest, dataclasses.replace(stored, meta=meta))
    for path in (without_array, without_manifest):
        with pytest.raises(ValueError, match=r"disagree on the variable.*Resume from a checkpoint"):
            estel.synthesize_from_maps(target, resume_from=path, **options)
