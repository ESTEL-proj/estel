"""The compact coefficient layout (tasks T2.15 and T3.7, issues #93 and #139; reference, §10.5.2,
§10.5.4 to §10.5.6).

The values are compared with STL through the full-grid views in ``tests/parity/``, and the
accessors in ``test_statistics.py``. These tests check what those do not: that the buffer and the
full-grid views hold the same coefficients both ways, through the normalisation, the selection
and every reduction; that real entries take one float; and that the computation builds no
full-grid view.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import estel
from estel import Data, Data1D, Data2D, STOperator, STStatistics, _config
from estel._spec import common as spec_common
from estel.backend import _registry
from estel.functional import _scattering
from estel.scattering._plan import STPlanSingleDomain
from estel.statistics import _grid, _layout, _normalization, _statistics
from estel.statistics import _reductions as reductions
from estel.statistics._arrays import constant
from tests._statistics import present

pytestmark = pytest.mark.maths("M-FLAT")


@pytest.fixture(autouse=True)
def _run_dtype(monkeypatch: pytest.MonkeyPatch, dtype: str) -> None:
    monkeypatch.setattr(_config, "_dtype", dtype)


def _field(shape: tuple[int, ...], seed: int = 0) -> NDArray[np.float64]:
    field: NDArray[np.float64] = np.random.default_rng(seed).standard_normal(shape) + 0.2
    return field


def _apply(data: Data, J: int, norm: str = "self", **kwargs: Any) -> STStatistics:  # noqa: N803
    options: dict[str, Any] = {"compute_PS": False}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, OP-13
        return STOperator(data, J, **{**options, **kwargs}).apply(data, norm=norm)


@functools.lru_cache(maxsize=8)
def _statistics_2d(dtype: str, backend: str) -> STStatistics:
    """2D, not periodic, a mask with empty means, cross channels, ``norm="self"``; built once
    per dtype and backend. Channel 0 is not crossed with channel 1. A channel without auto
    statistics is not normalised (OP-30): it is the case ``2d-norm-none``."""
    mask = np.zeros((32, 32), dtype=bool)
    mask[14:17, 14:18] = True
    masked = Data2D(_field((2, 3, 32, 32)), mask=mask, pbc=False)
    matrix = np.array([[True, False, True], [False, True, True], [False, False, True]])
    return _apply(masked, 3, cross_matrix=matrix)


def _line(norm: str | None) -> STStatistics:
    line = Data1D(_field((2, 2, 32), seed=1), pbc=True)
    return _apply(line, 3, L=2, **({} if norm is None else {"norm": norm}))


def _masked_without_norm() -> STStatistics:
    """As ``_statistics_2d``, without normalisation, where channel 1 has cross statistics only
    (OP-30): the one normalisation that computes them."""
    mask = np.zeros((32, 32), dtype=bool)
    mask[14:17, 14:18] = True
    matrix = np.array([[True, False, True], [False, False, True], [False, False, True]])
    data = Data2D(_field((2, 3, 32, 32)), mask=mask, pbc=False)
    return _apply(data, 3, norm="none", cross_matrix=matrix)


CASES: dict[str, Callable[[STStatistics], STStatistics]] = {
    "2d": lambda stats_2d: stats_2d,
    "2d-norm-none": lambda stats_2d: _masked_without_norm(),
    "line-norm-none": lambda stats_2d: _line("none"),
    "line-norm-self": lambda stats_2d: _line(None),
    "select-channels": lambda stats_2d: stats_2d.select(c1=[0, 2], j3=2),
    "select-S4": lambda stats_2d: stats_2d.select("S4", channel=(0, 2), l1=1),
    "iso": lambda stats_2d: stats_2d.reduce(iso=True),
    "angular": lambda stats_2d: stats_2d.reduce(angular_fourier=True, angular_harmonics=2),
    "angular-odd-L": lambda stats_2d: _two_channels(L=3).reduce(angular_fourier=True),
    "all-reductions": lambda stats_2d: stats_2d.reduce(
        iso=True, angular_fourier=True, scale_cosine=True, dj=2
    ),
}
"""1D and 2D, periodic and not, a mask with empty means, cross channels, a channel without
auto statistics (OP-30, without normalisation), each normalisation, then the selection and
every reduction."""


def _case(name: str, dtype: str) -> STStatistics:
    return CASES[name](_statistics_2d(dtype, _registry.get_backend()))


def _buffer_from_grids(stats: STStatistics) -> NDArray[Any]:
    """The buffer read back from the full-grid views, with NumPy: each entry of the layout at
    its position, its real part, then its imaginary part if it has one, or its imaginary part
    alone where its real part is null by construction."""
    layout = stats._layout
    floats = np.zeros((int(stats._buffer.shape[0]), layout.n_floats + 1))
    columns: list[NDArray[Any]] = []
    for grid in layout.grids:
        full = np.asarray(stats.full_grid(grid.name))
        entries = layout.entries(grid.name)
        values = full.reshape(full.shape[0], -1)[
            :, _layout.flat_positions(entries.positions, grid.shape)
        ]
        pairs = np.stack([values.real, values.imag], axis=-1)
        assert not (entries.imaginary & entries.is_complex).any()
        columns.extend(
            pairs[:, i, int(entries.imaginary[i]) :][:, : 1 + int(entries.is_complex[i])]
            for i in range(entries.n_entries)
        )
    return np.concatenate([c for c in columns], axis=1) if columns else floats[:, :0]


@pytest.mark.parametrize("case", CASES)
def test_buffer_and_full_grid_round_trip(case: str, dtype: str) -> None:
    """buffer -> full_grid -> buffer is the identity, and every position of the full grid
    outside the layout is NaN."""
    stats = _case(case, dtype)
    buffer = np.asarray(stats._buffer)
    np.testing.assert_array_equal(_buffer_from_grids(stats), buffer)
    assert np.isfinite(buffer).all()
    full = {grid.name: np.asarray(stats.full_grid(grid.name)) for grid in stats._grids}
    assert all(full[grid.name].shape[1:] == grid.shape for grid in stats._grids)
    assert all(
        np.array_equal(np.isnan(full[g.name]), np.broadcast_to(~present(g), full[g.name].shape))
        for g in stats._grids
    )


J_TWO_CHANNELS = 2
"""J of ``_two_channels``: the scale of the low-pass filter, which is real (M-LOWPASS)."""

REAL_ENTRIES: dict[str, Callable[[NDArray[Any]], NDArray[Any]]] = {
    "mean": lambda p: np.zeros(len(p), bool),
    "var": lambda p: np.zeros(len(p), bool),
    "S1": lambda p: (p[:, 0] != p[:, 1]) & (p[:, 2] < J_TWO_CHANNELS),
    "S2": lambda p: (p[:, 0] != p[:, 1]) & (p[:, 2] < J_TWO_CHANNELS),
    "S3": lambda p: p[:, 3] < J_TWO_CHANNELS,
    "S4": lambda p: (
        ~((p[:, 0] == p[:, 1]) & (p[:, 2] == p[:, 3]) & (p[:, 5] == p[:, 6]))
        & (p[:, 4] < J_TWO_CHANNELS)
    ),
}
"""Which entries of each family are complex, from their positions: mean, var, the auto S1
and S2, the diagonal of S4 and every entry whose last filter is the low-pass filter are real
(maths.md M-CANON, "Real entries")."""


def _two_channels(L: int = 4) -> STStatistics:  # noqa: N803 (maths.md notation)
    return _apply(Data2D(_field((1, 2, 16, 16)), pbc=True), J_TWO_CHANNELS, norm="none", L=L)


@pytest.mark.maths("M-CANON")
@pytest.mark.parametrize("family", REAL_ENTRIES)
def test_real_entries_take_one_float(family: str) -> None:
    """Mean, var, the auto S1 and S2, the diagonal of S4 and the entries whose last filter is
    the low-pass filter take one float, every other entry two; their imaginary part is 0 in the
    full-grid view. S4 at j1 = j2 stores neither l1 > l2 of an auto term nor the order c1 > c2 of
    a cross pair (M-CANON, "The set")."""
    stats = _two_channels()
    entries = stats._layout.entries(family)
    np.testing.assert_array_equal(entries.is_complex, REAL_ENTRIES[family](entries.positions))
    if family not in ("mean", "var"):
        full = np.asarray(stats.full_grid(family))
        real = entries.positions[~entries.is_complex]
        assert np.all(full[(slice(None), *real.T)].imag == 0)
    if family == "S4":
        p = entries.positions[entries.positions[:, 2] == entries.positions[:, 3]]
        assert p.shape[0]
        assert not (p[:, 0] > p[:, 1]).any()
        assert not ((p[:, 0] == p[:, 1]) & (p[:, 5] > p[:, 6])).any()


@pytest.mark.maths("M-CANON")
def test_entries_left_out_are_read_from_those_kept(tmp_path: Path) -> None:
    """The full grid rebuilds the entries that the canonical set leaves out (M-CANON, "Rebuilding
    an entry left out"), exactly, since it reads them from those kept. In 2D, with two channels:
    S4 at j1 = j2 is Hermitian in (c1, l1) and (c2, l2). In 1D with L = 2: l = 1 is the conjugate
    for the last filter and a copy for a first filter, and the layout stores l = 0 alone at the
    wavelet scales. The statistics go through a file and back with their layout."""
    stats = _two_channels()
    s4 = np.asarray(stats.full_grid("S4"))  # (Nb, c1, c2, j1, j2, j3, l1, l2, l3)
    for j in range(J_TWO_CHANNELS + 1):
        same = s4[:, :, :, j, j]  # (Nb, c1, c2, j3, l1, l2, l3)
        exchanged = np.conj(np.swapaxes(np.swapaxes(same, 1, 2), 4, 5))
        np.testing.assert_array_equal(same, exchanged)
    assert np.abs(s4[:, 1, 0, 0, 0, 0].imag).max() > 0  # the order c1 > c2, not stored

    line = _line("none")  # J = 3, L = 2, two channels
    s1 = np.asarray(line.full_grid("S1"))[:, :, :, :3]  # the wavelet scales
    s3 = np.asarray(line.full_grid("S3"))[:, :, :, :3, :3]  # (Nb, c1, c2, j2, j3, l2, l3)
    np.testing.assert_array_equal(s1[..., 1], np.conj(s1[..., 0]))
    np.testing.assert_array_equal(s3[..., 1, :], s3[..., 0, :])
    np.testing.assert_array_equal(s3[..., 1], np.conj(s3[..., 0]))
    assert np.abs(s1[:, 0, 1, :, 1].imag).max() > 0
    for family, n_filters in (("S1", 1), ("S2", 1), ("S3", 2), ("S4", 3)):
        assert not line._layout.entries(family).positions[:, -n_filters:].any()

    for found in (stats, line):
        found.save(tmp_path / "canonical.npz")
        loaded = STStatistics.load(tmp_path / "canonical.npz")
        assert loaded._layout == found._layout
        for family in ("S1", "S4"):
            np.testing.assert_array_equal(
                np.asarray(loaded.full_grid(family)), np.asarray(found.full_grid(family))
            )
        np.testing.assert_array_equal(np.asarray(loaded.to_vector()), np.asarray(found.to_vector()))


@pytest.mark.maths("M-CANON")
def test_a_selection_keeps_the_canonical_set_where_it_can(dtype: str) -> None:
    """M-CANON, "Selections": one channel pair c1 ≤ c2 is the canonical set of that pair, here
    the vector of the channel computed alone; a selection along the scales stores the entries
    that were stored at these scales; the order c1 > c2 of S4 stores the entries that the order
    c1 < c2 stores, those of j1 = j2 rebuilt."""
    stats = _two_channels()
    field = _field((1, 2, 16, 16))[:, :1]
    alone = _apply(Data2D(field, pbc=True), J_TWO_CHANNELS, norm="none")
    families = ("S1", "S2", "S3", "S4")
    tolerance = 1e-5 if dtype == "float32" else 1e-12
    np.testing.assert_allclose(
        np.asarray(stats.select(families, channel=(0, 0)).to_vector()),
        np.asarray(alone.select(families).to_vector()),
        rtol=tolerance,
        atol=tolerance,
    )
    stored = stats._layout.entries("S4").positions  # (c1, c2, j1, j2, j3, l1, l2, l3)
    at_scale = stats.select("S4", j3=1)._layout.entries("S4")
    assert at_scale.n_entries == np.count_nonzero(stored[:, 4] == 1)
    full = np.asarray(stats.full_grid("S4"))
    other = stats.select("S4", channel=(1, 0))
    np.testing.assert_array_equal(np.asarray(other.full_grid("S4")), full[:, 1, 0])
    assert other._layout.entries("S4").n_entries == np.count_nonzero(~np.isnan(full[0, 1, 0]))
    assert not (stored[:, 0] > stored[:, 1])[stored[:, 2] == stored[:, 3]].any()

    # On 1D data with L = 2, that order stores l = 0 alone, as the order c1 < c2 does.
    line = _line("none")
    pair = line.select("S4", channel=(1, 0))
    np.testing.assert_array_equal(
        np.asarray(pair.full_grid("S4")), np.asarray(line.full_grid("S4"))[:, 1, 0]
    )
    np.testing.assert_array_equal(
        pair._layout.entries("S4").positions,
        line.select("S4", channel=(0, 1))._layout.entries("S4").positions,
    )


def test_buffer_counts_one_float_per_real_entry() -> None:
    """The buffer holds one float per entry and one more per complex entry; S4 has one
    segment per level."""
    stats = _two_channels()
    layout = stats._layout
    n_entries = sum(layout.entries(n).n_entries for n in layout.names)
    n_complex = sum(int(layout.entries(n).is_complex.sum()) for n in layout.names)
    assert layout.n_floats == n_entries + n_complex
    assert tuple(stats._buffer.shape) == (1, layout.n_floats)
    assert {s.level for s in layout.segments if s.family == "S4"} == {(0,), (1,)}


@pytest.mark.parametrize("norm", ["self", "ref"])
def test_scattering_builds_no_full_grid_view(monkeypatch: pytest.MonkeyPatch, norm: str) -> None:
    """Reference, §10.5.5 and review rule X5: ``estel.functional.scattering`` calls neither a
    full-grid view nor ``scatter_to_grid``, with each normalisation."""
    data = Data2D(_field((1, 2, 16, 16)), pbc=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        operator = STOperator(data, 2, compute_PS=False)
    reference = None
    if norm == "ref":
        reference = estel.functional.scattering(data, operator.plan, operator.filters)

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("scattering() built a full-grid view")

    backend = _registry.backend_named(data.backend)
    monkeypatch.setattr(_layout, "full_grid", refuse)
    monkeypatch.setattr(type(backend), "scatter_to_grid", refuse)
    _scattering._loop.cache_clear()  # JAX: trace the loop again, with the patches
    try:
        stats = estel.functional.scattering(
            data, operator.plan, operator.filters, reference, norm=norm
        )
        stats.to_vector()
        stats.reduce(iso=True).to_vector()
    finally:
        _scattering._loop.cache_clear()


def test_select_repeats_and_reorders_positions(dtype: str) -> None:
    """``select`` with a repeated and reordered sequence and a reversed slice, computed on the
    entries, gives the full-grid view indexed the same way."""
    stats_2d = _statistics_2d(dtype, _registry.get_backend())
    chosen = stats_2d.select("S3", j3=[2, 0, 2], l2=slice(None, None, -1))
    expected = np.asarray(stats_2d.full_grid("S3"))[:, :, :, :, [2, 0, 2]][:, :, :, :, :, ::-1]
    np.testing.assert_array_equal(np.asarray(chosen.full_grid("S3")), expected)


def test_angular_fourier_is_applied_one_axis_at_a_time(dtype: str) -> None:
    """Reference, §10.5.6: one step per orientation axis of S4, each output entry reading at most
    L complex entries, or, along the last filter, the 2 L of [0, 2π) (M-RED-CONJUGATION), rather
    than one step over the Kronecker product of the axes, which grows as L to the power of twice
    their number."""
    stats_2d = _statistics_2d(dtype, _registry.get_backend())
    plan = stats_2d._plan
    assert isinstance(plan, STPlanSingleDomain)
    found = reductions.angular_fourier(stats_2d._layout, 3, False, plan.L, plan.J, True)
    steps = [
        [step for step in part.steps if isinstance(step, _layout.OnOrientations)]
        for p in found.parts
        for part in getattr(p, "groups", ())  # one per orientation shape
    ]
    assert max(len(of_part) for of_part in steps) == 3
    assert all(step.n_axes == 1 for of_part in steps for step in of_part)
    assert max(step.columns.shape[1] for of_part in steps for step in of_part) <= 2 * plan.L


def _static_elements(found: Any, seen: set[int] | None = None) -> int:
    """The elements of the NumPy arrays reachable from ``found`` through containers, named
    tuples and the attributes of objects (cached properties included), each base array once."""
    seen = set() if seen is None else seen
    if id(found) in seen or isinstance(found, str | bytes | int | float | bool | type | None):
        return 0
    seen.add(id(found))
    if isinstance(found, np.ndarray):
        base = found
        while isinstance(base.base, np.ndarray):
            base = base.base
        if base is not found and id(base) in seen:
            return 0
        seen.add(id(base))
        return int(base.size)
    if isinstance(found, dict):
        found = list(found.values())
    if isinstance(found, tuple | list | set | frozenset):
        return sum(_static_elements(item, seen) for item in found)
    return sum(_static_elements(item, seen) for item in vars(found).values())


def test_layout_tables_grow_with_the_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reference, §10.5.4 and §10.5.6 (T3.7): on 2D data with J = 5 and L = 4, the static arrays of
    the layout of the loop and of its normalisation, its maps' caches filled, hold fewer
    elements in all than the coefficients the layout stores: one row per chunk, no table per
    coefficient. Applying the maps (the normalisation of ``norm="self"``, ``to_vector``, the
    reductions, ``select``) makes no constant that large either: their indices are built inside
    the computation, from the tables of the chunks.

    Two channels since LF20 (maths.md M-CANON), one before. The canonical set stores fewer
    coefficients; the layout holds a few more numbers per kind of chunk (which entries it leaves
    out). With one channel the tables hold 2,593 elements for 2,416 coefficients stored, where
    they held 2,569 for 2,806: the tables that were there before, alone, exceed the coefficients
    now stored, so the bound cannot hold on that case whatever LF20 adds. With two channels they
    hold 6,974 for 9,357 (6,427 for 11,178 before): the tables grow with the chunks and the kinds,
    the coefficients with the chunks times their orientations. The counts of the canonical set are
    checked against the oracle's closed forms, where this test compared them with those of the full
    grids."""
    data = Data2D(_field((1, 2, 48, 48)), pbc=True)  # 3 · 2^(J-1), the smallest for J = 5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        operator = STOperator(data, 5, L=4, compute_PS=False)
    plan = operator.plan
    assert isinstance(plan, STPlanSingleDomain)
    layout = _layout.layout_single_domain(plan)
    auto = _grid.auto_scales_single_domain(plan)
    tables = _normalization._norm_tables(layout, auto.shape, auto.tobytes())
    assert all(
        layout.chunk_starts(name).shape == (layout.grid(name).n_chunks,) for name in layout.names
    )
    n_coefficients = sum(layout.entries(g.name).n_entries for g in layout.grids)
    # The canonical set (M-CANON): the counts of the oracle, with mean and var.
    counts = spec_common.spec_canonical_counts([5], [4], [False])
    for key, stored in (("kept", n_coefficients), ("floats", layout.n_floats)):
        of_channel = sum(family[key] for family in counts["auto"].values())
        of_pair = sum(family[key] for family in counts["cross"].values())
        # Two channels, each with mean and var, and their pair.
        assert stored == 2 * (2 + of_channel) + of_pair
    assert n_coefficients < sum(int(np.count_nonzero(present(g))) for g in layout.grids)
    assert _static_elements((layout, tables)) < n_coefficients

    sizes: list[int] = []

    def recording(backend: Any, array: Any, like: Any, dtype: Any = None) -> Any:
        sizes.append(int(np.asarray(array).size))
        return constant(backend, array, like, dtype)

    for module in (_layout, _normalization, _statistics):
        monkeypatch.setattr(module, "constant", recording)
    stats = operator.apply(data)
    stats.to_vector()
    stats.reduce(iso=True, angular_fourier=True, scale_cosine=True).to_vector()
    stats.select("S4", l1=[1, 0]).to_vector()
    assert sizes
    assert max(sizes) < n_coefficients
