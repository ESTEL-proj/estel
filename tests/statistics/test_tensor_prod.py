"""The statistics of tensor products on the compact buffer, without their loop (task T3.6,
issue #137; maths.md M-IDX-TENSORPROD, M-LP, M-S-TENSORPROD, M-NORM-TENSORPROD, M-FLAT; transfer
document, Part II, §12.7; reference, §10.5.4 to §10.5.6).

These tests, written before the operator of tensor products (T3.2), take the raw statistics from the
parity fixtures of T3.4 (``scattering_tensor_prod``), or from the oracle
``spec_apply_tensor_prod(..., norm="none")`` on the fields of ``statistics_tensor_prod``, which
stores only normalised values, place them in the layout of the plan (``layout_tensor_prod``), and
read them back through ``STStatistics``: the positions of every family, the normalisation, its
references and the two flat vectors are compared with the fixtures, in float64, with the tolerances
of transfer document, Part II, §14.3.
"""

from __future__ import annotations

import dataclasses
import tracemalloc
import warnings
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import estel
from estel import Data1D, Data2D, DataTensorProd, STStatistics
from estel._spec import common as spec_common
from estel._spec import tensor_prod as spec
from estel.backend import _registry
from estel.io import _schema
from estel.scattering._plan import (
    STPlanSingleDomain,
    STPlanTensorProd,
    build_statistics_plan_tensor_prod,
)
from estel.statistics import _grid, _layout, _normalization, _statistics
from estel.statistics._arrays import constant
from tests._statistics import statistics_of
from tests.parity._compare import (
    SINGLE,
    assert_parity,
    compares,
    full_grid,
    load_fixture,
    read_manifest,
    wavelet_terms_tensor_prod,
    without_removed_means,
)
from tests.statistics.test_layout import _static_elements

pytestmark = pytest.mark.maths(
    "M-IDX-TENSORPROD", "M-LP", "M-S-TENSORPROD", "M-NORM-TENSORPROD", "M-CHAN", "M-FLAT"
)
GEOMETRIES = {"2D": Data2D, "1D": Data1D}
AXES = {"2D": 2, "1D": 1}
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")
MODES = {"ST": "st", None: "none"}


@cache
def _arrays(case: str) -> dict[str, NDArray[Any]]:
    return load_fixture(case)


def _parameters(case: str) -> dict[str, Any]:
    parameters: dict[str, Any] = read_manifest()[f"{case}.npz"]["parameters"]
    return parameters


def _plan(
    field: NDArray[np.float64],
    blocks: list[str],
    pbc: list[bool],
    J: Any,  # noqa: N803 (maths.md notation)
    **options: Any,
) -> STPlanTensorProd:
    data = DataTensorProd(field, [GEOMETRIES[b] for b in blocks], pbc=pbc)
    with warnings.catch_warnings():
        # OP-3: the means that the crop leaves without pixels (G, D).
        warnings.filterwarnings("ignore", r".*mean\(s\) have (no|a single) pixel left", UserWarning)
        return build_statistics_plan_tensor_prod(data, J, **options)


def _buffer(layout: _layout.Layout, grids: dict[str, NDArray[Any]], partial: bool = False) -> Any:
    """The buffer of ``layout`` filled from STL's full grids, with NumPy: each entry at its
    position, its real part, then its imaginary part if it has one; on the current backend, in
    float64. With ``partial``, the positions the grids do not hold, NaN there, stay NaN."""
    n_batch = int(grids["mean"].shape[0])
    floats = np.full((n_batch, layout.n_floats), np.nan)
    for grid in layout.grids:
        entries = layout.entries(grid.name)
        values = grids[grid.name].reshape(n_batch, -1)[
            :, _layout.flat_positions(entries.positions, grid.shape)
        ]
        floats[:, entries.first] = values.real
        floats[:, entries.first[entries.is_complex] + 1] = values.imag[:, entries.is_complex]
    # Every position of the layout holds a coefficient of STL: none falls on a NaN.
    assert partial or np.isfinite(floats).all()
    return _registry.current_backend().asarray(floats, "float64", None)


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _scattering_runs() -> list[Any]:
    """The configurations and their low-pass settings."""
    return [
        pytest.param(name, lowpass, id=f"{name}-{MODES[lowpass]}")
        for name, config in _parameters("scattering_tensor_prod")["configs"].items()
        for lowpass in config["lowpass"]
    ]


@pytest.mark.parametrize(("name", "lowpass"), _scattering_runs())
def test_positions_equal_the_fixture(name: str, lowpass: str | None) -> None:
    """For every configuration of ``scattering_tensor_prod``, the layout built from the per-block
    index sets holds a coefficient exactly where STL's full grid is finite, family by family: the
    values placed in the buffer come back through ``full_grid`` with STL's shapes and NaN at
    the same positions (transfer document, Part II, §14.3). S3 and S4 of ``lowpass=None`` are those
    of ``"ST"`` (maths.md M-LP). In G, the means that the crop of M-CROP leaves empty since LF57
    have no position: S1 and S2 are compared without them, NaN in STL's grid too, and S3 and S4
    are not compared. With ``"ST"``, since LF6, the positions are the oracle's, and STL's at its
    scales (``_positions_since_lf6``)."""
    parameters = _parameters("scattering_tensor_prod")
    config = parameters["configs"][name]
    case = parameters["cases"][config["case"]]
    arrays = _arrays("scattering_tensor_prod")
    matrix = config.get("cross_matrix")
    plan = _plan(
        arrays[f"{name}_field"],
        case["blocks"],
        case["pbc"],
        case["J"],
        lowpass=lowpass,
        cross_matrix=None if matrix is None else np.array(matrix),
    )
    prefix = f"{name}_{MODES[lowpass]}"
    grids = {
        "mean": arrays[f"{prefix}_mean"],
        "var": arrays[f"{prefix}_var"],
        **{f: full_grid(arrays, f"{prefix}_{f}") for f in ("S1", "S2")},
        **{f: full_grid(arrays, f"{name}_st_{f}") for f in ("S3", "S4")},
    }
    if lowpass == "ST":
        _positions_since_lf6(plan, grids, name, case, arrays[f"{name}_field"].shape[2:])
        return
    # The positions change only where the crop of M-CROP leaves a mean empty (G): there, S1 and
    # S2 without their empty means, NaN in STL's grid too, and not S3 and S4, removed whole
    # (``tests/parity/_compare.REMOVED``).
    empty = bool(plan.empty_scales or plan.empty_s3_pairs or plan.empty_s4_triples)
    for family in ("S1", "S2"):
        grids[family] = without_removed_means(grids[family], "scattering_tensor_prod", name)
    stats = statistics_of(_buffer(_layout.layout_tensor_prod(plan), grids), plan)
    for family in FAMILIES:
        if not empty or compares("scattering_tensor_prod", name, family):
            assert_parity(_numpy(stats.full_grid(family)), grids[family])


def _oracle_positions(
    case: dict[str, Any], spatial_shape: tuple[int, ...], stl: dict[str, NDArray[Any]]
) -> dict[str, NDArray[np.bool_]]:
    """Where the oracle computes a coefficient with ``lowpass="ST"``, True in a full grid without
    the batch axis, from its index sets and its windows (``spec_windows_lowpass_tensor_prod``),
    without its statistics: where its window keeps 2 pixels or more (M-COV, "The window"), at the
    orientations of its scales, one along a block at its low-pass scale. The channel pairs are
    those of STL's grid, and so are ``mean`` and ``var``: LF6 changes neither. The oracle's
    statistics on three blocks take 9 s of CPU; their windows 0.1 s."""
    blocks = [AXES[b] for b in case["blocks"]]
    defaults = spec.spec_defaults_tensor_prod(blocks, spatial_shape)
    J, L = case["J"] or defaults["J"], defaults["L"]  # noqa: N806
    sets = spec.spec_index_sets_lowpass_tensor_prod(J, [True] * len(blocks))
    windows = spec.spec_windows_lowpass_tensor_prod(
        spatial_shape,
        blocks,
        J,
        L,
        case["pbc"],
        [True] * len(blocks),
        dict.fromkeys(sets["all"]),
        dict.fromkeys(sets["S3"]),
    )
    extended = [j_a + 1 for j_a in J]
    grids = {f: np.isfinite(stl[f]).any(axis=0) for f in ("mean", "var")}
    for family, n_scales in (("S1", 1), ("S2", 1), ("S3", 2), ("S4", 3)):
        channels = np.isfinite(stl[family]).reshape(*stl[family].shape[:3], -1).any(axis=(0, -1))
        grid = np.zeros((*extended * n_scales, *L * n_scales), dtype=bool)
        for scales, window in windows[family].items():
            scales = (scales,) if n_scales == 1 else scales
            if int(window.sum()) < 2:
                continue
            kept = tuple(
                slice(0, L[a] if j[a] < J[a] else 1) for j in scales for a in range(len(J))
            )
            grid[tuple(i for j in scales for i in j) + kept] = True
        grids[family] = channels.reshape(*channels.shape, *(1,) * grid.ndim) & grid
    return grids


def _positions_since_lf6(
    plan: STPlanTensorProd,
    stl: dict[str, NDArray[Any]],
    name: str,
    case: dict[str, Any],
    spatial_shape: tuple[int, ...],
) -> None:
    """With ``lowpass="ST"``, since LF6 (maths.md M-LOWPASS): the layout holds a coefficient
    exactly where the oracle computes one (``_oracle_positions``), but the terms 0 whatever the
    data, which the plan leaves out and the oracle computes; and, at STL's scales, exactly where
    STL's grid is finite, but the S1 and S2 of the scales with a low-pass filter
    (``_compare.REMOVED``), and S3 and S4 where they are not compared. The positions of the
    layout are compared as flat indices, without a full grid of values: that of S4 on D's three
    blocks has 24 million entries."""
    grids = _oracle_positions(case, spatial_shape, stl)
    for family, *scales in plan.loop.zero:
        grids[family][(slice(None),) * 2 + tuple(j for s in scales for j in s)] = False
    layout = _layout.layout_tensor_prod(plan)
    for family in FAMILIES:
        grid = layout.grid(family)
        assert grid.shape == grids[family].shape, family
        flat = _layout.flat_positions(layout.entries(family).positions, grid.shape)
        np.testing.assert_array_equal(np.sort(flat), np.flatnonzero(grids[family]), family)
        if family in ("mean", "var"):
            continue
        expected = stl[family]
        trimmed = grids[family][tuple(slice(n) for n in expected.shape[1:])]
        at_stl = np.broadcast_to(np.where(trimmed, 1.0, np.nan), expected.shape).copy()
        if family in ("S1", "S2"):
            at_stl, expected = (
                without_removed_means(g, "scattering_tensor_prod", name) for g in (at_stl, expected)
            )
        elif not compares("scattering_tensor_prod", name, family):
            continue
        np.testing.assert_array_equal(np.isnan(at_stl), np.isnan(expected), family)


def _padded(values: NDArray[Any], shape: tuple[int, ...]) -> NDArray[Any]:
    """``values``, a full grid with its batch axis, at the start of each axis of a full grid of
    ``shape`` without it, NaN elsewhere: the entries of the low-pass scales that ``values`` has
    not (M-LOWPASS), at the end of each scale axis of the layout."""
    empty = complex(np.nan, np.nan) if np.iscomplexobj(values) else np.nan
    padded = np.full((*values.shape[:1], *shape), empty, dtype=values.dtype)
    padded[tuple(slice(n) for n in values.shape)] = values
    return padded


@cache
def _plan_of(key: str) -> STPlanTensorProd:
    """The plan of the field ``key`` of ``statistics_tensor_prod``, with ``lowpass="ST"``."""
    parameters = _parameters("statistics_tensor_prod")
    blocks, pbc, J = parameters["blocks"], parameters["pbc"], parameters["J"]  # noqa: N806
    return _plan(_arrays("statistics_tensor_prod")[key], blocks, pbc, J)


@cache
def _raw_buffer(key: str) -> Any:
    """The raw statistics of the oracle (``norm="none"``) on the field ``key`` of
    ``statistics_tensor_prod``, in the buffer of its layout, at the wavelet scales: the oracle
    with ``lowpass=None``, whose S1 to S4 there are those of ``"ST"`` (M-LOWPASS; bit for bit on
    this case), took 0.07 s of CPU on one field, with ``"ST"`` 0.15 s. The entries of the
    low-pass scales, which the test of the normalisation does not compare, hold NaN: an entry
    it compares that read one would be NaN too. Read only, never changed."""
    parameters = _parameters("statistics_tensor_prod")
    blocks, pbc, J = parameters["blocks"], parameters["pbc"], parameters["J"]  # noqa: N806
    raw = spec.spec_apply_tensor_prod(
        _arrays("statistics_tensor_prod")[key],
        [AXES[b] for b in blocks],
        pbc,
        J,
        lowpass=None,
        norm="none",
        standardize=False,  # STL's default (OP-120)
    )
    layout = _layout.layout_tensor_prod(_plan_of(key))
    return _buffer(layout, {g.name: _padded(raw[g.name], g.shape) for g in layout.grids}, True)


@cache
def _normalised(run: str) -> STStatistics:
    """The run ``run`` of ``statistics_tensor_prod``: ``store`` (``norm="self"``), ``load``
    (``norm="ref"`` by the reference of ``store``, on the other field) or ``store_batch_mean``
    (``norm="self"`` with ``ref_batch_mean``), from the raw statistics of the oracle. Each run
    computes only what it needs: the tests of the runs may run in different workers."""
    if run == "load":
        reference = _normalised("store")._reference
        plan = _plan_of("other_field")
        return statistics_of(_raw_buffer("other_field"), plan, reference, norm="ref")
    batch_mean = run == "store_batch_mean"
    plan = _plan_of("field")
    return statistics_of(_raw_buffer("field"), plan, norm="self", ref_batch_mean=batch_mean)


# One test per run, each computing only what its run needs (0.3 s of CPU for the three
# together); in one worker, they share the oracle's raw statistics of each field.
@pytest.mark.xdist_group("statistics_tensor_prod_normalisation")
@pytest.mark.parametrize("run", ["store", "load", "store_batch_mean"])
def test_normalisation_equals_the_fixture(run: str) -> None:
    """``statistics_tensor_prod``: the normalised statistics of each of the three runs and their
    references (``S2_ref_sqrt_chan_diag``) equal STL's (maths.md M-NORM-TENSORPROD), but what LF33
    changed (``tests/parity/_compare.REMOVED``): ``var``, which ``norm="self"`` still sets to 1, its
    reference, and S1 and S2 at the one scale M-COV corrects, and since LF6 the S1 and S2 of the
    scales with a low-pass filter, whose level changed; the other entries are compared at STL's
    scales."""
    arrays = _arrays("statistics_tensor_prod")
    stats = _normalised(run)
    var_ref = arrays["store_batch_mean_var_ref" if run == "store_batch_mean" else "store_var_ref"]
    scale = float(np.sqrt(np.max(arrays[f"{run}_var"] * var_ref)))
    assert_parity(_numpy(stats.full_grid("mean")), arrays[f"{run}_mean"], scale=scale)
    if run == "store":
        assert_parity(_numpy(stats.full_grid("var")), arrays["store_var"])
    grids = {f: (_numpy(stats.full_grid(f)), full_grid(arrays, f"{run}_{f}")) for f in FAMILIES[2:]}
    if run != "load":
        assert stats._reference is not None
        s2_ref = full_grid(arrays, f"{run}_s2_ref")
        grids["s2_ref"] = (_numpy(stats._reference.s2_sqrt), s2_ref)
    for family, (found, expected) in grids.items():
        # LF6: at STL's scales, the low-pass entries of S3 and S4 left out.
        found = wavelet_terms_tensor_prod(found, expected, 2 if family == "s2_ref" else 3)
        if family in ("S1", "S2", "s2_ref"):
            found, expected = (
                without_removed_means(g, "statistics_tensor_prod", SINGLE)
                for g in (found, expected)
            )
        assert_parity(found, expected)


def test_complex_vector_equals_the_fixture() -> None:
    """``statistics_tensor_prod``: the complex flat vector of STL's own statistics, placed in the
    layout, equals STL's complex vector (M-FLAT), once the entries that STL has not, the low-pass
    entries of S3 and S4 (M-LOWPASS), are left out. Since LF6 the real vector is not compared
    here: the real entries of S4 that STL has not hold NaN and 0 in it, so its floats no longer
    split by entry. Cut from ``test_normalisation_equals_the_fixture``: it needs no oracle."""
    arrays = _arrays("statistics_tensor_prod")
    plan = _plan_of("field")
    layout = _layout.layout_tensor_prod(plan)
    stl = {
        **{f: arrays[f"store_{f}"] for f in FAMILIES[:2]},
        **{f: full_grid(arrays, f"store_{f}") for f in FAMILIES[2:]},
    }
    for grid in layout.grids:
        # Since LF6 the layout holds the low-pass entries of S3 and S4, at the end of each scale
        # axis, which STL has not: NaN there, left out of the vectors below.
        stl[grid.name] = _padded(stl[grid.name], grid.shape)
    of_stl = statistics_of(_buffer(layout, stl, partial=True), plan)
    # The entries STL has, in the complex form: one number per entry, NaN elsewhere.
    entries = _numpy(of_stl._to_complex_vector()).reshape(-1)
    expected = spec_common.spec_flatten(stl, flatten_complex=False)
    assert_parity(entries[~np.isnan(entries)], expected)
    assert_parity(expected, arrays["vector_complex"])


# ---------------------------------------------------------------------- memory


@cache
def _three_blocks(*J: int) -> STPlanTensorProd:  # noqa: N803 (maths.md notation)
    """2D + 1D + 1D, 16 x 16 x 16 x 16, L = (4, 2, 2), with the low-pass filter of every block.
    Cached: the plan is frozen, and no test changes it."""
    field = np.zeros((1, 1, 16, 16, 16, 16))
    return _plan(field, ["2D", "1D", "1D"], [True, False, True], list(J))


def _layout_and_tables(plan: STPlanTensorProd) -> tuple[_layout.Layout, Any]:
    """The layout of ``plan`` and the tables of its normalisation."""
    present = _grid.auto_scales_tensor_prod(plan)
    layout = _layout.layout_tensor_prod(plan)
    tables = _normalization._norm_tables(layout, present.shape, present.tobytes())
    return layout, tables


# The two tests of the layout at J = (2, 2, 2) share its plan in one worker.
@pytest.mark.xdist_group("three_block_layout")
def test_three_block_layout_holds_fewer_static_elements_than_coefficients() -> None:
    """The static arrays of the layout of a small three-block tensor product and of the tables
    of its normalisation hold fewer elements than the coefficients the layout stores: one row
    per chunk, and one row of orientations per kind (decision of 22 November 2026 on #23; task
    T3.6). Cut from ``test_three_block_layout_allocates_no_full_grid``.

    The layout at J = (2, 2, 2): 751,513 coefficients. Since LF6 a family has up to 2^(3B)
    orientation shapes, each a kind: at J = (2, 1, 1), 82 kinds of S4 hold 82 x 4,096
    orientations, more than its coefficients."""
    layout, tables = _layout_and_tables(_three_blocks(2, 2, 2))
    n_coefficients = sum(layout.entries(g.name).n_entries for g in layout.grids)
    # maths.md §3.9, since LF6: S1 and S2 9 x 5 x 5, S3 57 x 17 x 17, S4 313 x 49 x 49
    # coefficients, the low-pass filter of every block in S3 and S4.
    assert n_coefficients == 2 + 2 * 9 * 5 * 5 + 57 * 17**2 + 313 * 49**2
    assert _static_elements((layout, tables)) < n_coefficients


@pytest.mark.xdist_group("three_block_layout")
def test_three_block_layout_allocates_no_full_grid() -> None:
    """Building the layout of a small three-block tensor product and the tables of its
    normalisation allocates nothing the size of its full grid, not even a boolean mask (decision
    of 22 November 2026 on #23; task T3.6). Their static arrays hold fewer elements than the
    coefficients the layout stores
    (``test_three_block_layout_holds_fewer_static_elements_than_coefficients``), and applying
    the maps makes no constant as large as the coefficients
    (``test_three_block_maps_make_no_constant_as_large_as_the_coefficients``): cut from this
    test, which took 0.5 s of CPU with them.

    The layout at J = (2, 2, 2): 80,621,568 entries in the full grid."""
    # A tiny tensor product first, so that the one-time costs of NumPy are not counted.
    _layout_and_tables(_plan(np.zeros((1, 1, 8, 8, 8)), ["2D", "1D"], [True, True], [1, 1]))
    plan = _three_blocks(2, 2, 2)
    _layout.layout_tensor_prod.cache_clear()
    _normalization._norm_tables.cache_clear()
    # The rows of the corners too: the test before it, in its group, builds this very layout.
    _grid._corner_row.cache_clear()
    tracemalloc.start()
    try:
        layout, _ = _layout_and_tables(plan)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    full_grid_entries = sum(int(np.prod(g.shape, dtype=np.int64)) for g in layout.grids)
    assert full_grid_entries == 2 + 2 * 3**3 * 16 + 3**6 * 16**2 + 3**9 * 16**3
    # Less than a boolean mask of the full grid, one byte per entry (81 MB here).
    assert peak < full_grid_entries


def test_three_block_maps_make_no_constant_as_large_as_the_coefficients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Applying the maps of a small three-block tensor product (the normalisation of
    ``norm="self"``, ``to_vector``, ``select``) makes no constant as large as the coefficients
    the layout stores (decision of 22 November 2026 on #23; task T3.6). On J = (2, 1, 1),
    73,382 coefficients: on 1.5 million floats, at J = (2, 2, 2), they took 1.1 s of CPU. Cut
    from ``test_three_block_layout_allocates_no_full_grid``."""
    plan = _three_blocks(2, 1, 1)
    layout = _layout.layout_tensor_prod(plan)
    n_coefficients = sum(layout.entries(g.name).n_entries for g in layout.grids)
    assert n_coefficients == 2 + 2 * 9 * 3 * 3 + 57 * 7**2 + 313 * 15**2

    sizes: list[int] = []

    def recording(backend: Any, array: Any, like: Any, dtype: Any = None) -> Any:
        sizes.append(int(np.asarray(array).size))
        return constant(backend, array, like, dtype)

    for module in (_layout, _normalization, _statistics):
        monkeypatch.setattr(module, "constant", recording)
    buffer = _registry.current_backend().asarray(
        np.random.default_rng(0).random((1, layout.n_floats)) + 0.5, "float64", None
    )
    stats = statistics_of(buffer, plan, norm="self")
    stats.to_vector()
    stats.select(("S1", "S3"), channel=(0, 0)).to_vector()
    assert sizes
    assert max(sizes) < n_coefficients


# ---------------------------------------------------------------------- accessors


@cache
def _two_channels() -> STStatistics:
    """Case C of maths.md §3 with two channels, normalised by itself: low-pass scales in both
    blocks (S1 and S2 with four orientation shapes), the plan of ``statistics_tensor_prod``.
    The tests of the accessors compare no value with the oracle or with STL: positive values
    drawn at random fill the layout, without the 0.3 s of CPU of the oracle."""
    plan = _plan_of("field")
    floats = np.random.default_rng(5).random((2, _layout.layout_tensor_prod(plan).n_floats))
    buffer = _registry.current_backend().asarray(floats + 0.5, "float64", None)
    return statistics_of(buffer, plan, norm="self")


def test_full_grid_is_refused_above_the_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Transfer document, Part II, §12.7 (LF65): a full-grid view of a tensor product over the
    threshold, batch included, in its dtype, is refused with its size and what to use instead; the
    threshold is lowered here rather than allocating gigabytes."""
    stats = _two_channels()
    s4 = _layout.full_grid_bytes(stats._layout, "S4", 2, 8)
    # J = (2, 1) and the low-pass filter of each block in S3 and S4: J' = (3, 2) (M-LOWPASS).
    assert s4 == 2 * 2 * 2 * (3 * 2) ** 3 * (4 * 2) ** 3 * 16
    monkeypatch.setattr(STPlanTensorProd, "_full_grid_limit", s4 - 1)
    with pytest.raises(ValueError, match=r"GiB.*to_vector\(\).*select"):
        stats.full_grid("S4")
    assert _numpy(stats.full_grid("S3")).shape == (2, 2, 2, 3, 2, 3, 2, 4, 2, 4, 2)


def test_select_takes_family_and_channels() -> None:
    """``select`` on a tensor product: ``family`` and the channels (``c1``, ``c2``,
    ``channel``), on families with several orientation shapes too; any scale or orientation
    axis raises an error that points to LF44 (transfer document, Part II, §12.7)."""
    stats = _two_channels()
    s1 = _numpy(stats.full_grid("S1"))
    chosen = stats.select(("S1", "S4"), c1=[1, 0])
    np.testing.assert_array_equal(_numpy(chosen.full_grid("S1")), s1[:, [1, 0]])
    s4 = _numpy(stats.full_grid("S4"))
    pair = stats.select("S4", channel=(1, 0))
    np.testing.assert_array_equal(_numpy(pair.full_grid("S4")), s4[:, 1, 0])
    assert [g.name for g in pair._grids] == ["S4"]
    np.testing.assert_array_equal(
        _numpy(stats.select("var", c=1).full_grid("var")), _numpy(stats.full_grid("var"))[:, 1]
    )
    expected = np.concatenate(
        [_flat(s1[:, [1, 0]], real_part=True), _flat(s4[:, [1, 0]], real_part=False)]
    )
    np.testing.assert_array_equal(_numpy(chosen.to_vector()), expected)


@pytest.mark.parametrize(
    ("family", "index", "match"),
    [
        pytest.param("S3", {"j[0]": 0}, r"LF44\). Until then, use full_grid", id="block-axis"),
        pytest.param(
            "S3", {"l": 0}, r"in block order \(maths\.md M-S-TENSORPROD\)", id="single-domain-l"
        ),
        pytest.param("S4", {"j3": 1}, r"or to_vector\.$", id="single-domain-j3"),
        pytest.param(
            "S1",
            {"c": 0},
            r"no selected family \(S1\) has an axis 'c'; valid axis names: c1, c2 \(channel="
            r"\(a, b\) stands for c1, c2; on a tensor product, the scale and orientation axes "
            r"of the blocks have no name yet, LF44\)\.$",
            id="valid-names",
        ),
        pytest.param(
            ("S1", "mean"),
            {"c": 0, "c1": 0},
            r"no selected family has every axis of \['c', 'c1'\]: mean has c; S1 has c1, c2\.$",
            id="every-axis",
        ),
    ],
)
def test_select_errors_name_the_channels_only(
    family: str | tuple[str, ...], index: dict[str, int], match: str
) -> None:
    """On a tensor product, the errors of ``select`` name the channel axes only, the axes of
    the blocks having no public name yet (LF44, answer 2 of the maintainer on #137), and say
    what to use instead: ``full_grid`` on a small case, or ``to_vector``."""
    with pytest.raises(ValueError, match=match) as raised:
        _two_channels().select(family, **index)
    # No axis of the blocks is named, but the one the caller passed.
    message = str(raised.value).replace(f"select({next(iter(index))}=...)", "")
    assert "[0]" not in message
    assert "[1]" not in message


def _flat(grid: NDArray[Any], real_part: bool) -> NDArray[Any]:
    """M-FLAT of one family of a full grid: each batch element in turn, its finite entries in
    row-major order, the real part alone or (re, im)."""
    rows = grid.reshape(grid.shape[0], -1)
    kept = rows[:, np.isfinite(rows[0])]
    pairs = kept.real if real_part else np.stack([kept.real, kept.imag], axis=-1)
    return pairs.reshape(-1)


@pytest.mark.parametrize("reduction", ["iso", "angular_fourier", "scale_cosine"])
def test_reduce_raises_before_computing(reduction: str) -> None:
    """The reductions are not defined on tensor products (maths.md M-NORM-TENSORPROD, OP-44): a
    clear error, raised before any computation, even with arguments that single-domain statistics
    refuse (``scale_cosine`` without ``iso``)."""
    with pytest.raises(ValueError, match=r"OP-44.*LF26"):
        _two_channels().reduce(**{reduction: True})


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    """``estel.io``: the statistics of a tensor product, their blocks, J, L,
    low-pass flags and reference come back unchanged; the plan is rebuilt with the signature of
    ``DataTensorProd``."""
    stats = _two_channels()
    path = tmp_path / "tensor_prod.npz"
    stats.save(path)
    loaded = STStatistics.load(path)
    assert loaded._plan == stats._plan
    assert loaded._layout == stats._layout
    for family in FAMILIES:
        np.testing.assert_array_equal(
            _numpy(loaded.full_grid(family)), _numpy(stats.full_grid(family))
        )
    np.testing.assert_array_equal(_numpy(loaded.to_vector()), _numpy(stats.to_vector()))
    assert loaded._reference is not None
    assert stats._reference is not None
    assert loaded._reference.blocks == stats._reference.blocks
    np.testing.assert_array_equal(
        _numpy(loaded._reference.s2_sqrt), _numpy(stats._reference.s2_sqrt)
    )


def test_load_of_a_file_written_before_lf6_asks_to_recompute(tmp_path: Path) -> None:
    """A file of a tensor product written before LF6 for them records the low-pass flag of each
    block, which no file records since: it is of another version, not damaged, and ``load``
    asks to recompute, with its own message, not chained to the message of a damaged file
    (maths.md M-LOWPASS, "Tensor products")."""
    _two_channels().save(tmp_path / "tensor_prod.npz")
    arrays, content = _schema.read(tmp_path / "tensor_prod.npz", _schema.STATISTICS_FORMAT)
    assert "lowpass_blocks" not in content["plan"]
    content["plan"]["lowpass_blocks"] = [True, True]  # as a file of 1.0.0 records them
    _schema.write(tmp_path / "other.npz", _schema.STATISTICS_FORMAT, arrays, content)
    with pytest.raises(
        ValueError, match=r"^the file .* holds the statistics of a tensor product written by"
    ) as raised:
        STStatistics.load(tmp_path / "other.npz")
    assert str(raised.value).endswith("save them with STStatistics.save.")
    assert raised.value.__cause__ is None


def test_reference_of_other_tensor_prod_data_is_accepted() -> None:
    """A reference from another tensor product with the same blocks, J, L, low-pass flags and
    channels is accepted, whatever its sizes and periodicity (maths.md M-NORM-TENSORPROD); a
    single-domain reference is refused on a tensor product, and the reference of a tensor
    product on single-domain statistics."""
    reference = _two_channels()._reference
    assert reference is not None
    rng = np.random.default_rng(3)
    other = _plan(rng.standard_normal((2, 2, 32, 32, 16)), ["2D", "1D"], [False, True], [2, 1])
    buffer = _registry.current_backend().asarray(
        rng.random((2, _layout.layout_tensor_prod(other).n_floats)) + 0.5, "float64", None
    )
    stats = statistics_of(buffer, other, reference, norm="ref")
    assert stats._reference is not None
    single_domain = estel.STOperator(
        Data2D(rng.standard_normal((2, 2, 16, 16)), pbc=True), 2, compute_PS=False
    ).apply(Data2D(rng.standard_normal((2, 2, 16, 16)), pbc=True))
    assert single_domain._reference is not None
    with pytest.raises(ValueError, match="single-domain statistics, and these are"):
        statistics_of(buffer, other, single_domain._reference, norm="ref")
    assert isinstance(single_domain._plan, STPlanSingleDomain)
    with pytest.raises(ValueError, match="tensor product"):
        _normalization.check_reference_single_domain(
            reference, single_domain._plan, 2, reference.var.dtype
        )


@pytest.mark.parametrize(
    ("what", "blocks", "shape", "J", "lowpass"),
    [
        pytest.param("J", ["2D", "1D"], (32, 32, 16), [3, 1], "ST", id="J"),
        pytest.param("blocks", ["1D", "2D"], (8, 16, 16), [1, 2], "ST", id="blocks"),
        # Since LF6 every block has its low-pass filter with lowpass="ST", whatever its sizes
        # (M-LOWPASS): the flags differ with lowpass=None only.
        pytest.param("low-pass flags", ["2D", "1D"], (16, 16, 16), [2, 1], None, id="low-pass"),
    ],
)
def test_reference_of_other_tensor_prod_data_is_refused(
    what: str,
    blocks: list[str],
    shape: tuple[int, ...],
    J: list[int],  # noqa: N803 (maths.md notation)
    lowpass: str | None,
) -> None:
    """A reference from a tensor product whose blocks, J or low-pass flags differ is refused
    with an error naming what differs (maths.md M-NORM-TENSORPROD; transfer document, Part IV,
    R-Y03)."""
    reference = _two_channels()._reference
    assert reference is not None
    plan = _plan(np.zeros((2, 2, *shape)), blocks, [True, True], J, lowpass=lowpass)
    n_floats = _layout.layout_tensor_prod(plan).n_floats
    data = _registry.current_backend().asarray(np.ones((2, n_floats)), "float64", None)
    with pytest.raises(ValueError, match=what):
        statistics_of(data, plan, reference, norm="ref")


def test_layout_refuses_a_segment_of_another_orientation_shape() -> None:
    """``Layout`` checks that the orientations of each segment are those of its chunks: a
    segment of S1 at a low-pass scale holds orientation 0 only along that block (maths.md
    M-LP), and claiming the full orientations for it is refused (task T3.6)."""
    layout = _two_channels()._layout
    index, segment = next(
        (i, s)
        for i, s in enumerate(layout.segments)
        if s.family == "S1" and s.orientations != (4, 2)
    )
    wrong = dataclasses.replace(segment, orientations=(4, 2))
    segments = (*layout.segments[:index], wrong, *layout.segments[index + 1 :])
    with pytest.raises(ValueError, match="orientations of a segment are not those of its chunks"):
        _layout.Layout(grids=layout.grids, segments=segments, n_floats=layout.n_floats)
