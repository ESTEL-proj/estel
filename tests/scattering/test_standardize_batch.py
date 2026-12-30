"""``standardize="batch"`` (maths.md M-STD, "Over the batch"; card LF58): one μ and one sigma per
channel for the maps of a batch, written here in NumPy.

The statistics are those that ``standardize=False`` gives of the maps so standardised beforehand,
which the tests of the oracle check (``tests/spec``), in every geometry, with borders and with
missing values.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from estel import (
    Data1D,
    Data2D,
    DataHealpix,
    DataTensorProd,
    STOperator,
    STOperatorTensorProd,
    STStatistics,
    _config,
)
from estel.backend._protocol import Backend
from estel.statistics._statistics import _leading_from_content

pytestmark = pytest.mark.maths("M-STD")

MASK_2D = np.zeros((16, 16), dtype=bool)
MASK_2D[3:6, 4:8] = True

CASES: dict[str, tuple[tuple[int, ...], Any, Callable[[Any], Any], Any]] = {
    "2d": ((16, 16), None, lambda x: Data2D(x, pbc=True), 2),
    "2d-open-masked": ((16, 16), MASK_2D, lambda x: Data2D(x, MASK_2D, pbc=False), 2),
    "1d": ((32,), None, lambda x: Data1D(x, pbc=True), 2),
    "healpix": ((192,), None, lambda x: DataHealpix(x), 2),
    "2d+1d": (
        (8, 8, 8),
        None,
        lambda x: DataTensorProd(x, (Data2D, Data1D), pbc=(True, True)),
        (2, 2),
    ),
}


def _batch(shape: tuple[int, ...]) -> np.ndarray:
    """Three maps of two channels, of different means and amplitudes."""
    rng = np.random.default_rng(8)
    scale = np.array([1.0, 2.0, 5.0]).reshape(3, 1, *(1,) * len(shape))
    return np.asarray(scale * (rng.standard_normal((3, 2, *shape)) + 1.0))


def _operator(data: Any, J: Any, standardize: bool | str) -> STOperator:  # noqa: N803
    kind = STOperatorTensorProd if isinstance(data, DataTensorProd) else STOperator
    return kind(data, J, standardize=standardize)


@pytest.mark.parametrize("case", sorted(CASES))
def test_statistics_are_those_of_the_maps_standardised_together(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """μ is the batch mean of the means of the maps, sigma² that of their second moments about μ,
    over the valid pixels; both are kept, ``(1, Nc)``, and the statistics follow, ``mean`` and the
    spectrum included. The three maps differ, so no other choice gives the same."""
    monkeypatch.setattr(_config, "_dtype", "float64")
    shape, mask, build, J = CASES[case]  # noqa: N806
    x = _batch(shape)
    axes = tuple(range(2, x.ndim))
    valid = np.ones(shape, dtype=bool) if mask is None else ~mask
    mu = np.mean(x, axis=axes, where=valid).mean(axis=0, keepdims=True)  # (1, Nc)
    wide = (..., *(None,) * len(shape))
    sigma2 = np.mean((x - mu[wide]) ** 2, axis=axes, where=valid).mean(axis=0, keepdims=True)
    data = build(x)
    actual = _operator(data, J, "batch").apply(data, norm="self", ref_batch_mean=True)
    assert actual._standardization is not None
    for found, expected in zip(actual._standardization, (mu, np.sqrt(sigma2)), strict=True):
        np.testing.assert_allclose(backend.to_numpy(found), expected, rtol=1e-13)
    other = build((x - mu[wide]) / np.sqrt(sigma2)[wide])
    alone = _operator(other, J, False).apply(other, norm="self", ref_batch_mean=True)
    vector = np.asarray(backend.to_numpy(alone.to_vector()))
    np.testing.assert_allclose(
        backend.to_numpy(actual.to_vector()), vector, rtol=1e-10, atol=1e-11 * np.abs(vector).max()
    )


def test_one_map_is_standardised_as_on_its_own(
    backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """For a batch of one map the two standardisations are the same (M-STD)."""
    monkeypatch.setattr(_config, "_dtype", "float64")
    data = Data2D(_batch((16, 16))[:1], pbc=True)
    batch, alone = (
        backend.to_numpy(STOperator(data, 2, standardize=how).apply(data, norm="none").to_vector())
        for how in ("batch", True)
    )
    np.testing.assert_allclose(batch, alone, rtol=0, atol=1e-13 * np.abs(alone).max())


def test_the_choice_is_kept_and_checked(backend: Backend, tmp_path: Path) -> None:
    """``"batch"`` is a property of the operator and of its plan, written with the statistics; any
    other string is refused, with the three values."""
    data = Data2D(_batch((16, 16)), pbc=True)
    operator = STOperator(data, 2, standardize="batch")
    assert operator.standardize == "batch"
    assert "standardize='batch'" in repr(operator)
    assert operator.plan != STOperator(data, 2, standardize=True).plan
    stats = operator.apply(data)
    stats.save(tmp_path / "stats.npz")
    loaded = STStatistics.load(tmp_path / "stats.npz")
    assert STOperator.from_statistics(loaded).standardize == "batch"
    assert loaded._standardization is not None
    assert tuple(loaded._standardization[0].shape) == (1, 2)
    with pytest.raises(TypeError, match=r'True.*"batch".*False'):
        STOperator(data, 2, standardize="map")


def test_the_leading_axes_of_a_file_are_checked() -> None:
    """The axes a file of statistics names (M-SYN-OUT, LF58): both when it names none, as a file
    written before; others than those ESTEL writes are refused."""
    assert _leading_from_content({}) == ("batch", "channel")
    assert _leading_from_content({"leading_axes": []}) == ()
    assert _leading_from_content({"leading_axes": ["channel"]}) == ("channel",)
    for damaged in (["channel", "batch"], ["pixel"]):
        with pytest.raises(ValueError, match="damaged"):
            _leading_from_content({"leading_axes": damaged})
