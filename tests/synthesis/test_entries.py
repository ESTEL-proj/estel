"""One loss, one standardisation and one form of the result for both entries of the syntheses (card
LF58; maths.md M-SYN-TARGET, M-SYN-LOSS, M-SYN-OUT).

A synthesis from maps is a synthesis from the statistics of these maps, computed with
``standardize="batch"`` and ``ref_batch_mean=True`` when ``mean_field=True``, with
``standardize=True`` when it is False. The result has the leading axes of the target.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import estel
from estel import Data2D, DataHealpix, STOperator, STStatistics, _config
from estel.backend._protocol import Backend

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
    """The leading axes of the target, ``n_batch`` in place of the batch axis (M-SYN-OUT): one
    field and two, from maps and from their statistics, also once written to a file and read."""
    x = np.random.default_rng(3).standard_normal(shape)
    data = DataHealpix(x) if shape[-1] == 192 else Data2D(x, pbc=True)
    options: dict[str, Any] = {"max_iter": 1}
    result = estel.synthesize_from_maps(data, st_kwargs={"J": 2}, **options)
    assert tuple(result.field.shape) == one
    stats = STOperator(data, 2, standardize="batch").apply(data)
    stats.save(tmp_path / "stats.npz")
    for found in (stats, STStatistics.load(tmp_path / "stats.npz")):
        result = estel.synthesize_from_stats(found, n_batch=2, **options)
        assert tuple(result.field.shape) == two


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
