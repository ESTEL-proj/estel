"""``iso`` on the statistics of tensor products, in the engine (maths.md M-RED-CONJUGATION, "Tensor
products"; register card LF26).

The oracle's ``spec_iso_tensor_prod`` averages ESTEL's own full grids, and every reduction is
compared with it: the reduced grids, the entries stored, those of the oracle's set, and the vector.
The oracle is checked by ``tests/spec/test_reductions_tensor_prod.py``, on the action of a turn of
one block and on brute-force sums.
"""

from __future__ import annotations

import functools
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from estel import (
    Data1D,
    Data2D,
    DataTensorProd,
    STOperator,
    STOperatorTensorProd,
    STStatistics,
    _config,
)
from estel._spec import common, tensor_prod
from estel.backend import _registry
from estel.scattering._plan import STPlanTensorProd

# In one worker: the tests share ``_case``, computed once per process.
pytestmark = [
    pytest.mark.maths("M-RED-CONJUGATION", "M-CANON"),
    pytest.mark.xdist_group("statistics_iso_tensor_prod"),
]
GEOMETRIES = {2: Data2D, 1: Data1D}
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")
TIME_REVERSAL = (
    "averaging block {} over time reversal drops the direction of propagation; its imaginary parts "
    "are lost."
)
"""The warning decided on 25 November 2026 (LF26)."""
CASES: dict[str, tuple[tuple[int, ...], tuple[int, ...], list[int], list[int] | None, bool]] = {
    "2D+1D": ((2, 1), (8, 8, 8), [1, 2], [2, 2], True),
    "2D+1D-open-L3": ((2, 1), (8, 8, 16), [1, 1], [3, 2], False),
    "1D+2D": ((1, 2), (8, 8, 8), [2, 1], [2, 3], True),
    "2D+1D+1D": ((2, 1, 1), (8, 8, 4, 4), [1, 1, 1], [1, 2, 2], True),
    "2D+1D+1D-cross": ((2, 1, 1), (8, 8, 4, 4), [1, 1, 1], [1, 2, 2], True),
    "2D+2D": ((2, 2), (4, 4, 4, 4), [1, 1], [2, 2], True),
    "1D+1D": ((1, 1), (16, 16), [2, 1], None, True),
    "2D": ((2,), (16, 16), [2], [3], True),
    "1D": ((1,), (16,), [2], [2], True),
}
"""The blocks, the spatial shape, J, L and whether the last block is periodic. At most
three orientations in a 2D block, since the cost of the oracle's sets grows with the cube of
their number."""
CHANNELS: dict[str, list[list[bool]]] = {
    "2D+1D+1D": [[True]],
    "2D+1D+1D-cross": [[False, True], [False, False]],
}
"""The ``cross_matrix`` of the cases that do not take every pair of two channels: on three blocks,
one channel, or the pair of the two channels without the auto terms, since every pair takes
0.5 s of CPU."""


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    """A comparison with the oracle, which is in float64."""
    monkeypatch.setattr(_config, "_dtype", "float64")


def _matrix(name: str) -> np.ndarray:
    return np.array(CHANNELS.get(name, [[True, True], [False, True]]), dtype=bool)


def _data(name: str) -> DataTensorProd:
    blocks, shape, _, _, periodic = CASES[name]
    x = np.random.default_rng(7).standard_normal((1, 2, *shape)) + 0.3
    x = np.stack([x[:, 0], 0.6 * x[:, 0] + 0.8 * x[:, 1]], axis=1)[:, : len(_matrix(name))]
    pbc = [*[True] * (len(blocks) - 1), periodic]
    return DataTensorProd(x, [GEOMETRIES[b] for b in blocks], pbc=pbc)


@functools.cache
def _case(name: str, backend: str) -> STStatistics:
    data = _data(name)
    _, _, J, L, _ = CASES[name]  # noqa: N806
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3
        operator = STOperatorTensorProd(data, J, L, cross_matrix=_matrix(name), compute_PS=False)
        return operator.apply(data, norm="none")


def _statistics(name: str) -> STStatistics:
    return _case(name, _registry.get_backend())


def _reduce(stats: STStatistics, iso: Any) -> STStatistics:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # time reversal, tested below
        return stats.reduce(iso=iso)


@pytest.mark.parametrize(
    ("name", "iso"),
    [
        ("2D+1D", True),
        ("2D+1D", (1,)),
        ("2D+1D", (1, 0)),
        ("2D+1D-open-L3", True),
        ("2D+1D-open-L3", (0, 1)),
        ("1D+2D", True),
        ("1D+2D", (0,)),
        pytest.param("2D+1D+1D-cross", True, id="2D+1D+1D-True"),
        ("2D+1D+1D", (0, 2)),
        ("2D+1D+1D", (0, 1, 2)),
        ("2D+2D", True),
        ("2D+2D", (1,)),
        ("1D+1D", True),
        ("1D+1D", (0,)),
        ("1D+1D", (1,)),
        ("1D", (0,)),
    ],
)
def test_iso_equals_the_oracle(name: str, iso: Any) -> None:
    """The average over the rotations of the 2D blocks and the time reversal of the 1D blocks, its
    canonical set and its vector. On three blocks, the cross terms in one case, the auto terms in
    the two others."""
    stats = _statistics(name)
    plan = stats._plan
    assert isinstance(plan, STPlanTensorProd)
    blocks, full_turn = CASES[name][0], tuple(b.full_turn for b in plan.wavelets.blocks)
    grids = {f: np.asarray(stats.full_grid(f)) for f in FAMILIES}
    of_plan = {"J": list(plan.J), "L": list(plan.L), "full_turn": full_turn}
    expected = tensor_prod.spec_iso_tensor_prod({**grids, **of_plan}, blocks, iso)
    sets = tensor_prod.spec_canonical_sets_iso_tensor_prod(
        blocks, plan.J, plan.L, iso, len(_matrix(name)), _matrix(name), full_turn
    )
    reduced = _reduce(stats, iso)
    for family in FAMILIES[2:]:
        found = np.asarray(reduced.full_grid(family))
        scale = np.nanmax(np.abs(expected[family]))
        np.testing.assert_allclose(
            found, expected[family], rtol=0, atol=1e-13 * scale, err_msg=family
        )
        stored = np.zeros(found.shape[1:], dtype=bool)
        stored[tuple(reduced._layout.entries(family).positions.T)] = True
        np.testing.assert_array_equal(stored, sets[family]["kept"] & ~np.isnan(found[0]))
    vector = common.spec_flatten_canonical({f: expected[f] for f in FAMILIES}, sets)
    np.testing.assert_allclose(
        np.asarray(reduced.to_vector()), vector, rtol=0, atol=1e-13 * np.max(np.abs(vector))
    )


@pytest.mark.parametrize("name", ["2D", "1D"])
def test_one_block_has_the_iso_of_its_geometry_bit_for_bit(name: str) -> None:
    """A product of one block: LF32's reduction of the statistics of its geometry, on the same
    buffer."""
    stats = _reduce(_statistics(name), True)
    _, _, J, L, _ = CASES[name]  # noqa: N806
    data = _data(name)
    alone = GEOMETRIES[CASES[name][0][0]](np.asarray(data.array), pbc=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # L = 2 on 1D data
        operator = STOperator(alone, J[0], L[0] if L else None, compute_PS=False)
        expected = operator.apply(alone, norm="none")
    np.testing.assert_array_equal(
        np.asarray(expected.to_vector()), np.asarray(_statistics(name).to_vector())
    )
    np.testing.assert_array_equal(
        np.asarray(stats.to_vector()), np.asarray(expected.reduce(iso=True).to_vector())
    )


def test_a_selection_and_a_file_keep_the_reduced_statistics(tmp_path: Path) -> None:
    """One channel pair selected, then averaged, or averaged, then selected; and a file and back,
    the blocks averaged included."""
    stats = _statistics("2D+1D")
    reduced = _reduce(stats, (0, 1))
    whole = np.asarray(reduced.full_grid("S4"))
    for c1, c2 in ((0, 0), (0, 1), (1, 0)):
        after = reduced.select(channel=(c1, c2))
        before = _reduce(stats.select(channel=(c1, c2)), (0, 1))
        assert before._layout.n_floats == after._layout.n_floats
        np.testing.assert_array_equal(np.asarray(after.full_grid("S4")), whole[:, c1, c2])
        np.testing.assert_allclose(
            np.asarray(before.full_grid("S4")), whole[:, c1, c2], rtol=0, atol=1e-13
        )
    reduced.save(tmp_path / "iso.npz")
    loaded = STStatistics.load(tmp_path / "iso.npz")
    assert loaded._layout == reduced._layout
    assert loaded._reductions == reduced._reductions
    np.testing.assert_array_equal(np.asarray(loaded.full_grid("S4")), whole)


def test_the_power_spectrum_passes_unchanged() -> None:
    """``PS`` and its bins, with the other families or alone (maths.md §1.9, "Reductions")."""
    array = np.random.default_rng(2).standard_normal((1, 1, 16, 16, 16))
    data = DataTensorProd(array, [Data2D, Data1D], pbc=[True, True])
    stats = STOperatorTensorProd(data, [2, 2], [2, 2], compute_PS=True).apply(data)
    reduced = stats.reduce(iso=True)
    np.testing.assert_array_equal(
        np.asarray(reduced.full_grid("PS")), np.asarray(stats.full_grid("PS"))
    )
    for found, expected in zip(reduced.bin_centers, stats.bin_centers, strict=True):
        np.testing.assert_array_equal(found, expected)
    alone = stats.select("PS")
    assert alone.reduce(iso=True)._layout == alone._layout


def test_a_product_of_three_blocks_holds_no_table_of_its_entries() -> None:
    """The layout of a reduced product of three blocks holds the pattern of each kind of chunk, not
    the source of each of its entries (``FamilyGrid.patterns``), which is derived on demand."""
    grid = _reduce(_statistics("2D+1D+1D"), True)._layout.grid("S4")
    assert grid.sources is None
    assert grid.links is None
    assert grid.patterns is not None
    assert grid.patterns.shape == (grid.real.shape[0], 9)


# ---------------------------------------------------------------------- warnings and errors


def test_time_reversal_warns() -> None:
    """The warning of a 1D block, one per block, at the line that calls ``reduce``; none for the
    rotations of a 2D block."""
    stats, lines = _statistics("2D+1D"), _statistics("1D+1D")
    with pytest.warns(UserWarning, match="over time reversal") as caught:
        lines.reduce(iso=(1, 0))
    assert [str(w.message) for w in caught] == [TIME_REVERSAL.format(a) for a in (0, 1)]
    assert {w.filename for w in caught} == {__file__}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stats.reduce(iso=True)
        stats.reduce(iso=(0,))


def test_an_average_over_filters_that_are_not_computed_raises() -> None:
    """With L = 1 in the 1D block, half of the products of a wavelet of each block are missing: the
    average over the rotations of space needs them."""
    data = _data("2D+1D")
    operator = STOperatorTensorProd(data, [1, 2], [4, 1], compute_PS=False)
    stats = operator.apply(data, norm="none")
    with pytest.raises(ValueError, match=r"needs filters .* blocks \[0, 1\] .* L = 2 in every 1D"):
        stats.reduce(iso=True)


@pytest.mark.parametrize(
    ("iso", "error", "message"),
    [
        ((True, False), TypeError, "not one flag per block"),
        ("01", TypeError, "a sequence of block positions"),
        ((0, 2), ValueError, "between 0 and 1"),
        ((0, 0), ValueError, "each once"),
        ((-1,), ValueError, "between 0 and 1"),
    ],
)
def test_the_blocks_are_checked(iso: Any, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        _statistics("2D+1D").reduce(iso=iso)


@pytest.mark.parametrize(
    ("case", "iso", "name"),
    [
        ("2D+1D", True, "iso over block 0"),
        ("2D+1D", (0,), "iso over block 0"),
        ("2D+1D", (1,), "iso over block 1"),
        ("2D+1D", (1, 0), "iso over blocks 0, 1"),
        ("1D+1D", True, "iso over no block"),
    ],
)
def test_the_reduction_is_named_with_the_blocks_averaged(case: str, iso: Any, name: str) -> None:
    """In the ``repr`` and in the attributes of the export: the statistics of two averages over
    other blocks do not read alike, and ``True`` says which blocks it takes."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # time reversal
        reduced = _statistics(case).reduce(iso=iso)
    assert f", reductions={name}, backend=" in repr(reduced)
    assert reduced.select("S1").to_xarray().attrs["reductions"] == name


def test_no_block_and_the_other_reductions() -> None:
    """An empty sequence averages over no block; a sequence is for tensor products alone; the two
    other reductions keep the error of OP-44."""
    stats = _statistics("2D+1D")
    assert stats.reduce(iso=()) is stats
    flags: tuple[Any, ...] = (np.True_, True)
    of_numpy, of_python = (stats.reduce(iso=flag) for flag in flags)
    assert of_numpy._layout == of_python._layout
    with pytest.raises(ValueError, match="without scale_cosine=True"):
        stats.reduce(iso=(), dj=1)
    for reduction in ("angular_fourier", "scale_cosine"):
        with pytest.raises(ValueError, match=r"OP-44.*LF68"):
            stats.reduce(iso=True, **{reduction: True})
    with pytest.raises(
        ValueError,
        match=re.escape("already reduced (iso over block 0)") + r".*reduce\(iso=True\)\.",
    ):
        stats.reduce(iso=True).reduce(iso=True)
    data = Data2D(np.random.default_rng(0).standard_normal((1, 1, 16, 16)), pbc=True)
    with pytest.raises(TypeError, match="blocks of a tensor product"):
        STOperator(data, 2, compute_PS=False).apply(data).reduce(iso=(0,))
    of_map = STOperator(data, 2, compute_PS=False).apply(data)
    of_map.reduce(iso=np.False_, angular_fourier=np.True_)  # type: ignore[arg-type]
