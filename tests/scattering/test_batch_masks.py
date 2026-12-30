"""One mask per batch element on 2D, 1D and HEALPix data, against the oracle (maths.md M-MASK-BATCH;
LF54): ``spec_apply_batch_cartesian`` and ``spec_apply_batch_healpix``, whose own tests compare
each element with that element alone (``tests/spec/test_mask_batch.py``).

The mask itself, given or read from the NaN, is tested with the data (``tests/geometry/``), and
the gradients, to second order, in ``tests/differentiation/`` (the cases ``*-masks-*``).
"""

from __future__ import annotations

import gc
import warnings
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import estel
from estel import (
    Data,
    Data1D,
    Data2D,
    DataHealpix,
    DataTensorProd,
    STOperator,
    STStatistics,
    _config,
)
from estel._spec import cartesian, common, healpix
from estel.backend import _registry
from estel.backend._protocol import Backend
from estel.scattering._plan import STPlanSingleDomain
from estel.statistics import _layout_cache
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-MASK-BATCH")
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _batch(shape: tuple[int, ...], n_channels: int = 1, seed: int = 54) -> NDArray[np.float64]:
    """Three maps of different means and amplitudes: the first complete, the second with a few NaN,
    the third with many, at other places."""
    rng = np.random.default_rng(seed)
    scale = np.arange(1.0, 4.0).reshape(3, 1, *(1,) * len(shape))
    x = scale * (rng.standard_normal((3, n_channels, *shape)) + 1.0)
    size = int(np.prod(shape))
    pixel = np.arange(size).reshape(shape)
    missing = np.stack([pixel < 0, (pixel >= 3) & (pixel < 6), pixel % (size // 2) < size // 6])
    found: NDArray[np.float64] = np.where(missing[:, None], np.nan, x)
    return found


def _operator(data: Data, J: int = 2, **options: Any) -> STOperator:  # noqa: N803
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the coefficients left out: tested below
        return STOperator(data, J, **options)


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.backend_object_of(x).to_numpy(x))


def _close(actual: Any, expected: Any, name: str = "", scale: float = 0.0) -> None:
    """Equal to float64 rounding, atol relative to the largest expected value; NaN at the same
    entries."""
    rtol, atol = ROUNDING["float64"]
    expected = np.asarray(expected)
    finite = np.abs(expected[~np.isnan(expected)])
    size = max(scale, float(finite.max()) if finite.size else 1.0)
    np.testing.assert_allclose(
        _numpy(actual), expected, rtol=rtol, atol=atol * size, equal_nan=True, err_msg=name
    )


def _check(stats: STStatistics, spec: dict[str, Any], families: tuple[str, ...]) -> None:
    for name in families:
        # The mean of a standardised map is 0 to rounding, on the scale of its values, 1.
        _close(stats.full_grid(name), spec[name], name, scale=float(name == "mean"))


# ---------------------------------------------------------------------- against the oracle


@pytest.mark.parametrize(
    ("shape", "pbc", "options", "call"),
    [
        pytest.param((16, 16), True, {}, {}, id="2d"),
        pytest.param((16, 16), True, {}, {"ref_batch_mean": True}, id="2d-batch-mean"),
        pytest.param((16, 16), False, {"compute_PS": False}, {"norm": "none"}, id="2d-open"),
        pytest.param((32,), True, {}, {}, id="1d"),
        pytest.param((32,), False, {"standardize": False}, {"ref_batch_mean": True}, id="1d-open"),
    ],
)
def test_a_batch_equals_the_oracle(
    shape: tuple[int, ...], pbc: bool, options: dict[str, Any], call: dict[str, Any]
) -> None:
    """The statistics, with the spectrum, and the vector: each element's are those of that element
    under its own mask, NaN where it lacks a coefficient and there only, with two channels."""
    x = _batch(shape, 2)
    data = (Data2D if len(shape) == 2 else Data1D)(x, pbc=pbc)
    stats = _operator(data, **options).apply(data, **call)
    with_ps = options.get("compute_PS", True)
    spec = cartesian.spec_apply_batch_cartesian(
        x, len(shape), pbc, J=2, **{"compute_PS": with_ps, **options}, **call
    )
    _check(stats, spec, (*FAMILIES, "PS") if with_ps else FAMILIES)
    if options.get("standardize", True):  # what each map lost is its own
        assert stats._standardization is not None
        for found, name in zip(
            stats._standardization, ("mean_pre_std", "std_pre_std"), strict=True
        ):
            _close(found, spec[name], name)
    present = spec["present"]["S4"].reshape(3, -1)
    assert (present.any(axis=0) != present.all(axis=0)).any()  # the case tests the rule
    if not with_ps:
        sets = cartesian.spec_canonical_sets_cartesian(2, 2, 4, 2)
        _close(stats.to_vector(), common.spec_flatten_canonical(spec, sets))


def test_a_healpix_batch_equals_the_oracle() -> None:
    x = _batch((192,))
    data = DataHealpix(x)
    stats = _operator(data).apply(data)
    _check(stats, healpix.spec_apply_batch_healpix(x, J=2), FAMILIES)


def test_a_coefficient_whose_divisor_an_element_lacks() -> None:
    """The second element has S3[1, 2] and not S2[1], which divides it (M-MASK-BATCH, "Once
    normalised"): not kept with ``norm="self"``; kept with ``ref_batch_mean``, or a reference that
    holds sigma(1), divided by the sigma of the other element; and a reference with one row per
    element gives each element its own row, on other data too."""
    x = np.random.default_rng(2).standard_normal((2, 1, 16, 16))
    missing = [2, 3, 18, 19, 34, 35, 68, 70, 84, 86, 100, 102, 116, 132]
    x[1].reshape(-1)[missing] = np.nan
    data = Data2D(x, pbc=False)
    operator = _operator(data, compute_PS=False)
    own = operator.apply(data)
    options: dict[str, Any] = {"J": 2}
    spec = cartesian.spec_apply_batch_cartesian(x, 2, False, **options)
    _check(own, spec, FAMILIES)
    assert np.isnan(_numpy(own.full_grid("S3"))[1, 0, 0, 1, 2]).all()
    with pytest.warns(UserWarning, match="replaces the reference"):
        mean = operator.apply(data, ref_batch_mean=True)
    kept = _numpy(mean.full_grid("S3"))[1, 0, 0, 1, 2]
    assert np.isfinite(kept[:, 0]).all()
    _check(operator.apply(data, norm="ref"), _values(mean), FAMILIES)
    _check(operator.apply(data, mean, norm="ref"), _values(mean), FAMILIES)
    _check(operator.apply(data, own, norm="ref"), spec, FAMILIES)
    # Complete data normalised by the rows of the masked batch: NaN where a row lacks a sigma.
    full = Data2D(np.nan_to_num(x), pbc=False)
    raw = _operator(full, compute_PS=False)
    _check(
        raw.apply(full, own, norm="ref"),
        cartesian.spec_apply(np.nan_to_num(x), 2, False, J=2, norm="ref", ref=spec["reference"]),
        FAMILIES,
    )


def test_each_map_takes_its_row_of_a_reference_made_without_a_mask(backend: Backend) -> None:
    """Three complete maps give one row each, which normalises the map of its position
    (M-MASK-BATCH); no gradient flows into them (M-NORM; LF21)."""
    x = _batch((32,))
    data = Data1D(x, pbc=True)
    complete = np.random.default_rng(7).standard_normal(x.shape) * np.arange(1, 4)[:, None, None]
    full = Data1D(complete, pbc=True)
    operator, of_full = _operator(data, compute_PS=False), _operator(full, compute_PS=False)
    row = cartesian.spec_apply(complete, 1, True, J=2)["reference"]
    _check(
        operator.apply(data, of_full.apply(full), norm="ref"),
        cartesian.spec_apply_batch_cartesian(x, 1, True, J=2, norm="ref", ref=row),
        FAMILIES,
    )

    def loss(array: Any) -> Any:
        scattering = estel.functional.scattering
        ref = scattering(full.with_array(array), of_full.plan, of_full.filters)
        found = scattering(data, operator.plan, operator.filters, ref, norm="ref").to_vector()
        return backend.xp.sum(found**2) + backend.xp.sum(array)

    gradient = backend.value_and_grad(loss)(full.array)[1]
    np.testing.assert_array_equal(_numpy(gradient), 1.0)


def _values(stats: STStatistics) -> dict[str, Any]:
    return {name: _numpy(stats.full_grid(name)) for name in FAMILIES}


# ---------------------------------------------------------------------- the methods


def test_reductions_and_selections_are_those_of_each_element(tmp_path: Path) -> None:
    """``reduce``, ``select``, ``to_vector`` with a mask, ``save`` and ``load``: each
    element as alone, whatever the others lack."""
    x = _batch((16, 16), 2)
    data = Data2D(x, pbc=True)
    stats = _operator(data).apply(data)
    alone = [_operator(data[e]).apply(data[e]) for e in range(3)]
    assert [data[e].mask is None for e in range(3)] == [True, False, False]

    def same(found: STStatistics, each: list[STStatistics]) -> None:
        for grid in found._grids:
            expected = np.concatenate([_numpy(s.full_grid(grid.name)) for s in each])
            _close(found.full_grid(grid.name), expected, grid.name, scale=1.0)

    reduced = {"iso": True, "angular_fourier": True, "scale_cosine": True}
    same(stats.reduce(**reduced), [s.reduce(**reduced) for s in alone])
    assert "3 batch elements" in repr(stats)
    assert "reductions=iso" in repr(stats.reduce(iso=True))
    same(
        stats.select("S4", j3=[1, 2], channel=(0, 1)),
        [s.select("S4", j3=[1, 2], channel=(0, 1)) for s in alone],
    )
    same(stats.select(j=2), [s.select(j=2) for s in alone])  # the last element lacks some
    vector = _numpy(stats.to_vector())
    assert np.isfinite(vector).all()
    assert vector.shape[0] == sum(int(s.to_vector().shape[0]) for s in alone)
    keep = np.arange(vector.shape[0]) % 3 == 0
    np.testing.assert_array_equal(_numpy(stats.to_vector(keep)), vector[keep])
    stats.save(tmp_path / "masks.npz")
    loaded = STStatistics.load(tmp_path / "masks.npz")
    np.testing.assert_array_equal(_numpy(loaded.to_vector()), vector)
    assert loaded._plan == stats._plan
    again = STOperator.from_statistics(loaded).apply(data, norm="ref")
    _close(again.to_vector(), vector)
    with pytest.raises(NotImplementedError, match="LF47"):
        stats._to_loss_vector(keep_batch_dim=True)


def test_a_synthesis_from_a_mask_per_element_is_refused(backend: Backend) -> None:
    data = Data2D(_batch((16, 16)), pbc=True)
    stats = _operator(data, compute_PS=False).apply(data)
    refused: type[Exception] = ValueError
    match = "LF47"
    if "lbfgs" in getattr(backend, "not_provided", frozenset()):
        refused, match = NotImplementedError, "L-BFGS"
    with pytest.raises(refused, match=match):
        estel.synthesize_from_stats(stats, n_batch=1)


def test_the_statistics_pass_through_a_transform(backend: Backend) -> None:
    """The statistics are a pytree: compiled where the backend compiles, and differentiated; the
    gradient of a loss is finite, 0 at the missing pixels of each element, and an element's does not
    depend on the others."""
    x = _batch((32,))
    data = Data1D(x, pbc=False)
    operator = _operator(data)

    def loss(array: Any) -> Any:
        stats = estel.functional.scattering(data.with_array(array), operator.plan, operator.filters)
        return backend.xp.sum(stats.to_vector() ** 2)

    given = backend.asarray(np.nan_to_num(x, nan=7.0), "float64")  # values never read
    value, gradient = backend.jit(backend.value_and_grad(loss))(given)
    found = _numpy(gradient)
    assert np.isfinite(float(value))
    assert np.isfinite(found).all()
    np.testing.assert_array_equal(found[np.isnan(x)], 0.0)
    moved = backend.asarray(
        np.where(np.arange(3)[:, None, None] == 2, 2.0, 1.0) * np.nan_to_num(x), "float64"
    )
    first = backend.asarray(np.nan_to_num(x), "float64")
    before, after = [
        _numpy(operator.apply(data.with_array(a), norm="none").full_grid("S4"))[:2]
        for a in (first, moved)
    ]
    np.testing.assert_array_equal(before, after)


# ---------------------------------------------------------------------- one mask, and the refusals


def test_a_plan_goes_with_its_operator() -> None:
    """No cache keeps the plan of an operator that is deleted: with masks per element it is large,
    and each batch of masks needs its own operator."""
    data = Data1D(_batch((32,)), pbc=True)
    operator = _operator(data)
    operator.apply(data, ref_batch_mean=True).to_vector()
    plan = weakref.ref(operator.plan)
    del operator
    gc.collect()
    if estel.get_backend() == "torch":  # JAX keeps the static arguments of its programs
        assert plan() is None


def test_the_caches_hold_every_layout_of_a_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """With more distinct sets of coefficients than the entries that a cache keeps in any case, a
    second call finds every static table and compiled function of the first; the room goes with
    the operator (counted, not timed; on JAX a miss is a compilation)."""
    monkeypatch.setattr(_layout_cache, "ROOM", 2)
    rng = np.random.default_rng(3)
    x = rng.standard_normal((12, 1, 32))
    x[(rng.random((12, 32)) < 0.12)[:, None]] = np.nan
    data = Data1D(x, pbc=False)
    operator = _operator(data)
    assert len({plan._layout() for plan in operator.plan.elements}) > 4
    caches = _layout_cache._CACHES

    def call(operator: STOperator) -> int:
        before = sum(cache.cache_info().misses for cache in caches)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # the reference replaced
            operator.apply(data).reduce(iso=True).to_vector()
        return sum(cache.cache_info().misses for cache in caches) - before

    assert call(operator) > 0
    assert call(operator) == 0
    room = _layout_cache._room()
    del operator
    gc.collect()
    if estel.get_backend() == "torch":  # JAX keeps the static arguments of its programs
        assert _layout_cache._room() == room - 12 * _layout_cache.PER_ELEMENT


def test_equal_masks_are_one_shared_mask() -> None:
    """The plan, so the values, of the shared map, bit for bit, whatever form the mask has."""
    x = _batch((32,), 2)
    mask = np.isnan(x[1, 0])
    field = np.nan_to_num(x)
    shared = Data1D(field, mask, pbc=True)
    operator = _operator(shared)
    expected = _numpy(operator.apply(shared).to_vector())
    for data in (
        Data1D(field, np.stack([mask] * 3), pbc=True),
        Data1D(np.where(mask, np.nan, field), pbc=True),
    ):
        built = _operator(data)
        assert built.plan == operator.plan
        assert not built.plan.elements
        np.testing.assert_array_equal(_numpy(built.apply(data).to_vector()), expected)


def test_the_elements_that_lack_coefficients_give_one_warning() -> None:
    data = Data2D(_batch((16, 16)), pbc=True)
    with pytest.warns(
        UserWarning, match=r"2 of the 3 batch elements lack.*element 2: \d+\)"
    ) as caught:
        operator = STOperator(data, 2)
    assert len(caught) == 1
    assert caught[0].filename == __file__
    plan = operator.plan
    assert isinstance(plan, STPlanSingleDomain)
    # The number is that of the NaN of the full grids, those of the low-pass scale apart.
    stats = operator.apply(data, norm="none")
    grids = [_numpy(stats.full_grid(f)).reshape(3, -1) for f in FAMILIES]
    nan = np.isnan(np.concatenate(grids, axis=1)).sum(axis=1)
    assert f"element 2: {nan[2] - nan[0]})" in str(caught[0].message)


def test_a_mask_per_element_is_refused_tensor_prod() -> None:
    with pytest.raises(ValueError, match="2D, 1D and HEALPix data take such masks"):
        DataTensorProd(
            np.zeros((2, 1, 8, 8, 8)),
            [Data2D, Data1D],
            mask=np.zeros((2, 8, 8, 8), dtype=bool),
            pbc=[True, True],
        )


def test_what_an_element_or_the_batch_cannot_have_is_refused() -> None:
    """An element without any coefficient of a family is named (OP-3); an error of the options names
    none; the operator takes batches of the same masks only."""
    x = _batch((16, 16))
    data = Data2D(x, pbc=True)
    with pytest.raises(ValueError, match="J=9") as raised:
        STOperator(data, 9)
    assert "batch element" not in str(raised.value)
    with pytest.raises(ValueError, match="does not accept missing pixels") as raised:
        STOperator(data, 2, spectrum_method="fft")
    assert "batch element" not in str(raised.value)
    few = x.copy()
    few[1, 0, 2:] = np.nan
    with pytest.raises(ValueError, match=r"batch element 1: no .* leave it out of the batch"):
        STOperator(Data2D(few, pbc=True), 2)
    operator = _operator(data)
    for other in (data[:2], Data2D(np.nan_to_num(x), pbc=True), Data2D(x[::-1].copy(), pbc=True)):
        with pytest.raises(ValueError, match="one per batch element"):
            operator.apply(other)
    stats = operator.apply(data)
    two = Data2D(np.nan_to_num(x[:2]), pbc=True)
    with pytest.raises(ValueError, match="batch of 3, with one mask per element"):
        _operator(two).apply(two, stats, norm="ref")
    moved = np.nan_to_num(x)
    moved[1, 0, 9, 9:12] = np.nan  # as many pixels as in x, elsewhere
    moved[2] = x[2]
    assert _operator(Data2D(moved, pbc=True)).plan != operator.plan  # the key holds every mask
