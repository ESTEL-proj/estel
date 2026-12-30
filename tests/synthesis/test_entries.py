"""One loss, one standardisation and one form of the result for both entries of the syntheses (card
LF58; maths.md M-SYN-TARGET, M-SYN-LOSS, M-SYN-OUT).

A synthesis from maps is a synthesis from the statistics of these maps, computed with
``standardize="batch"`` and ``ref_batch_mean=True`` when ``mean_field=True``, with
``standardize=True`` when it is False. The result has the leading axes of the target.
"""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import estel
from estel import Data2D, DataHealpix, STOperator, STStatistics, _config
from estel.backend._protocol import Backend
from estel.synthesis import _checkpoints
from estel.synthesis._api import _maps_setup, _target_axes

pytestmark = pytest.mark.maths("M-SYN-TARGET", "M-SYN-LOSS", "M-SYN-OUT")


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _targets(n_maps: int, n_channels: int) -> np.ndarray:
    """Maps of 16 x 16 pixels of different means and amplitudes."""
    rng = np.random.default_rng(58)
    scale = np.arange(1.0, n_maps + 1)[:, None, None, None]
    return np.asarray(scale * rng.standard_normal((n_maps, n_channels, 16, 16)) + 2.0 * scale)


@pytest.mark.parametrize(
    ("n_maps", "mean_field", "n_channels"),
    [(1, True, 1), (1, False, 2), (3, True, 2), (3, False, 1)],
)
def test_maps_and_their_statistics_give_the_same_synthesis(
    backend: Backend, n_maps: int, mean_field: bool, n_channels: int
) -> None:
    """The same losses to 1e-12 and the same fields, from maps and from their statistics; the
    card's "Done when" (its 8 combinations, by half: the other half varies nothing new)."""
    data = Data2D(_targets(n_maps, n_channels), pbc=True)
    n_batch = 2 if mean_field else n_maps
    options: dict[str, Any] = {"n_batch": n_batch, "mean_field": mean_field, "max_iter": 4}
    from_maps = estel.synthesize_from_maps(data, st_kwargs={"J": 2}, **options)
    operator = STOperator(data, 2, standardize="batch" if mean_field else True)
    stats = operator.apply(data, norm="self", ref_batch_mean=mean_field)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from_stats = estel.synthesize_from_stats(stats, **options)
    np.testing.assert_allclose(from_stats.losses, from_maps.losses, rtol=1e-12)
    a, b = (np.asarray(backend.to_numpy(r.field)) for r in (from_stats, from_maps))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9 * np.abs(b).max())
    assert from_stats.manifest["n_terms"] == from_maps.manifest["n_terms"]


@pytest.mark.parametrize(
    ("shape", "one", "two"),
    [
        ((16, 16), (16, 16), (2, 16, 16)),
        ((1, 16, 16), (1, 16, 16), (2, 1, 16, 16)),
        ((1, 1, 16, 16), (1, 1, 16, 16), (2, 1, 16, 16)),
        ((192,), (192,), (2, 192)),
        ((2, 192), (2, 192), (2, 2, 192)),
        ((1, 1, 192), (1, 1, 192), (2, 1, 192)),
    ],
)
def test_the_result_has_the_axes_of_the_target(
    backend: Backend, tmp_path: Path, shape: tuple[int, ...], one: tuple[int, ...], two: Any
) -> None:
    """The leading axes of the target, ``n_batch`` in place of the batch axis (M-SYN-OUT), for one
    field and two: as the statistics of the target record them, also once written to a file and
    read. The syntheses of this file check that both entries use them."""
    x = np.random.default_rng(3).standard_normal(shape)
    data = DataHealpix(x) if shape[-1] == 192 else Data2D(x, pbc=True)
    stats = STOperator(data, 2, standardize="batch").apply(data)
    stats.save(tmp_path / "stats.npz")
    for found in (stats, STStatistics.load(tmp_path / "stats.npz")):
        for n_batch, expected in ((1, one), (2, two)):
            field = np.zeros((n_batch, *data.shape[1:]))
            assert _target_axes(field, found._leading).shape == expected


def test_a_healpix_target_without_leading_axes_gives_none(backend: Backend) -> None:
    """One sky given as ``(Npix,)`` gives ``(Npix,)``, from maps and from its statistics."""
    data = DataHealpix(np.random.default_rng(3).standard_normal(192))
    from_maps = estel.synthesize_from_maps(data, max_iter=1)
    from_stats = estel.synthesize_from_stats(STOperator(data).apply(data), n_batch=1, max_iter=1)
    assert tuple(from_maps.field.shape) == tuple(from_stats.field.shape) == (192,)


@pytest.mark.parametrize(
    ("geometry", "n_channels", "mean_field", "spectrum"),
    [
        ("2d", 1, True, True),
        ("2d", 2, False, True),
        ("2d", 2, True, False),
        ("healpix", 1, True, False),
        ("healpix", 2, False, False),
    ],
)
def test_number_of_terms_is_that_of_the_families_compared(
    backend: Backend, geometry: str, n_channels: int, mean_field: bool, spectrum: bool
) -> None:
    """``n_terms`` is the number of real terms the loss sums, counted here family by family with
    ``to_vector`` on one map: every family but ``var`` on 2D data, whose weight is 0; times the
    number of maps with ``mean_field=False`` (M-SYN-LOSS, "The intensive loss")."""
    shape = (3, n_channels, 192) if geometry == "healpix" else (3, n_channels, 16, 16)
    x = np.random.default_rng(6).standard_normal(shape)
    data = DataHealpix(x) if geometry == "healpix" else Data2D(x, pbc=True)
    options: dict[str, Any] = {"J": 2}
    setup = _maps_setup(data, 3, data.shape[2:], mean_field, spectrum, options)
    one = STOperator(data[0], 2, compute_PS=spectrum).apply(data[0])
    families = ["mean", "S1", "S2", "S3", "S4"] + ["PS"] * spectrum
    families += ["var"] * (geometry == "healpix")
    counted = sum(int(one.select(f).to_vector().shape[0]) for f in families)
    assert setup.objective.n_terms == counted * (1 if mean_field else 3)


def test_intensive_losses_and_a_checkpoint_of_a_divided_loss(
    backend: Backend, tmp_path: Path
) -> None:
    """At 32 x 32, J = 3 and with the spectrum the loss sums 1,225 real terms, and
    ``intensive_losses`` are the losses divided by them. A checkpoint that does not say its number
    of terms, written before LF58, whose loss could be divided by the number of target maps, is
    refused."""
    x = np.random.default_rng(7).standard_normal((32, 32))
    run = estel.synthesize_from_maps(x, max_iter=1, checkpoint_every=1, checkpoint_dir=tmp_path)
    assert run.manifest["n_terms"] == 1225
    np.testing.assert_allclose(run.intensive_losses, run.losses / 1225, rtol=1e-15)
    stored = _checkpoints.load(run.checkpoints[0])
    meta = {key: value for key, value in stored.meta.items() if key != "n_terms"}
    old = tmp_path / "old.npz"
    _checkpoints.save(old, dataclasses.replace(stored, meta=meta))
    with pytest.raises(ValueError, match="n_terms"):
        estel.synthesize_from_maps(x, max_iter=2, resume_from=old)


def test_an_array_and_its_data_object_give_the_same_axes(backend: Backend) -> None:
    """An array and the ``Data2D`` built from it, new or changed by ``with_array``, are one target
    (LF58; in 1.0.0 the object kept its channel axis, OP-75)."""
    x = np.random.default_rng(4).standard_normal((16, 16))
    data = Data2D(x, pbc=True)
    for target in (x, data, data.with_array(2.0 * data.array)):
        result = estel.synthesize_from_maps(target, max_iter=1, st_kwargs={"J": 2})
        assert tuple(result.field.shape) == (16, 16)


@pytest.mark.parametrize("standardize", [True, False])
def test_statistics_not_standardised_over_the_batch_warn(
    backend: Backend, standardize: bool
) -> None:
    """With ``mean_field=True``, the statistics of several maps standardised one by one, or not
    at all, give a warning that says how to compute them, and the synthesis runs. The fields are
    then in the units of the statistics (``standardize=False``), or de-standardised with the
    batch mean of the μ and the root of the batch mean of the sigma² (M-SYN-OUT)."""
    x = _targets(3, 1)
    data = Data2D(x, pbc=True)
    stats = STOperator(data, 2, standardize=standardize).apply(data, ref_batch_mean=True)
    with pytest.warns(UserWarning, match=r'standardize="batch".*ref_batch_mean=True'):
        result = estel.synthesize_from_stats(stats, n_batch=1, max_iter=1)
    assert np.all(np.isfinite(result.losses))
    if standardize:
        # The last loss of the run is that of (field - μ) / sigma with these μ and sigma only.
        mu, sigma = x.mean(axis=(1, 2, 3)), x.std(axis=(1, 2, 3))
        field = np.asarray(backend.to_numpy(result.field)).reshape(1, 1, 16, 16)
        u = Data2D((field - mu.mean()) / np.sqrt((sigma**2).mean()), pbc=True)
        phi = STOperator(data, 2, standardize=False).apply(u, stats, norm="ref")
        weights = {"S3": 3.5, "S4": 3.5**2, "var": 0.0}
        a, b = (
            np.asarray(backend.to_numpy(s._to_loss_vector(mean_along_batch=True, weights=weights)))
            for s in (phi, stats)
        )
        assert float(np.sum((a - b) ** 2)) == pytest.approx(float(result.losses[-1]), rel=1e-9)


def test_statistics_normalised_map_by_map_warn_with_mean_field_only(backend: Backend) -> None:
    """``ref_batch_mean=False``, the default of ``apply``: with ``mean_field=True`` and several
    maps standardised over the batch, the field i would be normalised by the reference of the map
    i, which is another synthesis than from the maps: a warning says so, and the synthesis runs.
    With ``mean_field=False``, where each field has its own map, nothing warns."""
    data = Data2D(_targets(3, 1), pbc=True)
    stats = STOperator(data, 2, standardize="batch").apply(data)
    options: dict[str, Any] = {"n_batch": 3, "max_iter": 1}
    with pytest.warns(UserWarning, match=r"ref_batch_mean=False.*ref_batch_mean=True"):
        result = estel.synthesize_from_stats(stats, **options)
    # One power law per field, that of its map, where the maps give one for all (M-SYN-INIT).
    from_maps = estel.synthesize_from_maps(data, st_kwargs={"J": 2}, **options)
    assert np.shape(result.manifest["start"]["index"]) == (3, 1)
    assert np.shape(from_maps.manifest["start"]["index"]) == (1, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        estel.synthesize_from_stats(stats, mean_field=False, **options)


def test_statistics_of_one_map_do_not_warn(backend: Backend) -> None:
    """One map standardised on its own is standardised over its batch: the default of
    ``STOperator`` gives no warning, and the same synthesis as ``standardize="batch"``."""
    data = Data2D(_targets(1, 1), pbc=True)
    runs = []
    for standardize in (True, "batch"):
        stats = STOperator(data, 2, standardize=standardize).apply(data)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            runs.append(estel.synthesize_from_stats(stats, n_batch=1, max_iter=3))
    np.testing.assert_allclose(runs[0].losses, runs[1].losses, rtol=1e-12)
