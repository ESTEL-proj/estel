"""The orientation reductions consistent with the conjugation of the orientations across π, and the
canonical set of the reduced statistics, in the engine (maths.md M-RED-CONJUGATION; register card
LF32), on 2D, 1D and HEALPix data.

The oracle's functions of the entry reduce ESTEL's own full grids, and every reduction of ESTEL is
compared with them: the reduced grids, the vector, and which entries are stored, those of the
oracle's sets. The oracle is checked by ``tests/spec/test_reductions_conjugation.py``, on closed
forms and brute-force sums; ``tests/spec/test_statistics.py`` and ``test_scattering_healpix.py``
compare the statistics themselves, normalised, then reduced. The other tests are those the card
names in "Done when": the action of a rotation by π/L, and 1D data with L = 2.
"""

from __future__ import annotations

import functools
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import (
    Data,
    Data1D,
    Data2D,
    DataHealpix,
    DataTensorProd,
    STOperator,
    STOperatorTensorProd,
    STStatistics,
    _config,
)
from estel._spec import common
from estel.backend import _registry
from estel.io import _schema
from estel.scattering._plan import STPlanSingleDomain
from estel.statistics import _layout
from tests._statistics import statistics_of

# In one worker: the tests share ``_case``, computed once per process.
pytestmark = [
    pytest.mark.maths("M-RED-CONJUGATION", "M-RED-ISO", "M-RED-ANG", "M-CANON"),
    pytest.mark.xdist_group("statistics_reductions"),
]
FAMILIES = ("S1", "S2", "S3", "S4")
TWO_ORIENTATIONS = (
    r"L = 2 on real 1D data gives the statistics of L = 1 \(\N{SCRIPT SMALL L} = 1 is the "
    r"conjugate filter\); use L = 1\. L = 2 is for the 1D blocks of tensor products\."
).replace(r"\N{SCRIPT SMALL L}", "\N{SCRIPT SMALL L}")
"""The warning of question 2 of LF32, as the maintainer wrote it."""


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    """A comparison with the oracle, which is in float64."""
    monkeypatch.setattr(_config, "_dtype", "float64")


def _field(*spatial: int, seed: int = 3) -> NDArray[np.float64]:
    """Two maps of two correlated channels, with a mean that is not zero."""
    x = np.random.default_rng(seed).standard_normal((2, 2, *spatial)) + 0.5
    return np.stack([x[:, 0], 0.6 * x[:, 0] + 0.8 * x[:, 1]], axis=1)


def _mask(*shape: int) -> NDArray[np.bool_]:
    mask = np.zeros(shape, dtype=bool)
    mask.reshape(-1)[[5, 6, 21]] = True
    return mask


def _apply(data: Data, J: int, L: int) -> STStatistics:  # noqa: N803 (maths.md notation)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, and L = 2 on 1D data, tested below
        return STOperator(data, J, L, compute_PS=False).apply(data, norm="none")


CASES: dict[str, tuple[Any, int, int]] = {
    "2d": (lambda: Data2D(_field(16, 16), pbc=True), 2, 4),
    "2d-open-mask": (lambda: Data2D(_field(16, 16), mask=_mask(16, 16), pbc=False), 2, 4),
    "2d-L3": (lambda: Data2D(_field(16, 16), pbc=True), 2, 3),
    "2d-L2": (lambda: Data2D(_field(16, 16), pbc=True), 2, 2),
    "2d-L1": (lambda: Data2D(_field(16, 16), pbc=True), 2, 1),
    "healpix": (lambda: DataHealpix(_field(192), mask=_mask(192), depth=2), 2, 4),
    "1d-L1": (lambda: Data1D(_field(32), pbc=True), 3, 1),
    "1d-L2-mask": (lambda: Data1D(_field(32), mask=_mask(32), pbc=False), 3, 2),
}
"""The statistics, J and L of each case. L = 1 on 2D data: the shape of a chunk no longer says
whether its last filter is the low-pass filter, which has no harmonics. L = 2: every harmonic of a
first filter is its own opposite."""
CHAINS: dict[str, dict[str, Any]] = {
    "iso": {"iso": True},
    "iso+scale": {"iso": True, "scale_cosine": True},
    "iso+angular": {"iso": True, "angular_fourier": True},
    "iso+angular+scale": {"iso": True, "angular_fourier": True, "scale_cosine": True},
    "angular": {"angular_fourier": True},
}


@functools.cache
def _case(name: str, backend: str) -> STStatistics:
    build, J, L = CASES[name]  # noqa: N806
    return _apply(build(), J, L)


def _statistics(name: str) -> STStatistics:
    return _case(name, _registry.get_backend())


def _grids(stats: STStatistics) -> dict[str, NDArray[Any]]:
    return {g.name: np.asarray(stats.full_grid(g.name)) for g in stats._grids}


def _rotation(name: str) -> bool:
    return not name.startswith("1d")


def _oracle(
    grids: dict[str, NDArray[Any]], rotation: bool, **chain: Any
) -> dict[str, NDArray[Any]]:
    """The reductions of ``chain`` by the oracle, on the full grids ``grids``."""
    out: dict[str, Any] = dict(grids)
    iso = bool(chain.get("iso"))
    if iso:
        out = common.spec_iso_conjugation(out, rotation=rotation)
    if chain.get("angular_fourier"):
        out = common.spec_angular_fourier_conjugation(
            out, chain.get("angular_harmonics"), iso, rotation=rotation
        )
    if chain.get("scale_cosine"):
        out = common.spec_scale_cosine_lowpass(out, chain.get("scale_harmonics"), chain.get("dj"))
    return out


def _check(name: str, chain: dict[str, Any]) -> None:
    """``reduce(**chain)`` on the case ``name`` against the oracle: the grids, the entries stored
    and the vector."""
    stats = _statistics(name)
    reduced = stats.reduce(**chain)
    grids, found = _grids(stats), _grids(reduced)
    expected = _oracle(grids, _rotation(name), **chain)
    J, L = CASES[name][1:]  # noqa: N806
    sets = common.spec_canonical_sets_reduced(J, L, _rotation(name), 2, **chain)
    for family in FAMILIES:
        scale = np.nanmax(np.abs(expected[family]))
        np.testing.assert_allclose(
            found[family], expected[family], rtol=0, atol=1e-13 * scale, err_msg=family
        )
        entries = reduced._layout.entries(family)
        stored = np.zeros(sets[family]["kept"].shape, dtype=bool)
        stored[tuple(entries.positions.T)] = True
        exists = ~np.isnan(expected[family][0])
        np.testing.assert_array_equal(stored, sets[family]["kept"] & exists, err_msg=family)
    vector = common.spec_flatten_canonical(expected, sets)
    np.testing.assert_allclose(
        np.asarray(reduced.to_vector()), vector, rtol=0, atol=1e-13 * np.max(np.abs(vector))
    )


@pytest.mark.parametrize("chain", CHAINS)
@pytest.mark.parametrize("name", CASES)
def test_reductions_equal_the_oracle(name: str, chain: str) -> None:
    """Each chain of reductions, every harmonic kept, in the three geometries."""
    _check(name, CHAINS[chain])


@pytest.mark.parametrize("harmonics", [1, 2, 3])
@pytest.mark.parametrize("name", ["2d", "2d-L3", "healpix"])
def test_harmonics_left_out_equal_the_oracle(name: str, harmonics: int) -> None:
    """``angular_harmonics`` below the number of orientations: it leaves out some entries that
    others are read from, for a cross S4 at j1 = j2 in the chunk of the other channel order, so
    that this chunk stores a part of its entries and reads the others from the first one."""
    truncated = {"angular_fourier": True, "angular_harmonics": harmonics}
    _check(name, {"iso": True, **truncated, "scale_cosine": True, "scale_harmonics": 1, "dj": 2})
    _check(name, truncated)


def test_harmonics_over_the_full_turn_equal_the_oracle() -> None:
    """Without ``iso`` the last filter has 2 L harmonics: between L and 2 L of them."""
    _check("2d", {"angular_fourier": True, "angular_harmonics": 6})
    with pytest.raises(ValueError, match="between 1 and 2 L = 8"):
        _statistics("2d").reduce(angular_fourier=True, angular_harmonics=9)
    with pytest.raises(ValueError, match="between 1 and L = 4"):
        _statistics("2d").reduce(iso=True, angular_fourier=True, angular_harmonics=5)


@pytest.mark.parametrize("chain", ["iso", "iso+angular+scale", "angular"])
@pytest.mark.parametrize("name", ["2d-L3", "1d-L2-mask"])
def test_a_reduction_and_a_selection_of_channels_commute(name: str, chain: str) -> None:
    """One channel pair selected, then reduced, or reduced, then selected: the same grids and as
    many entries stored, for an auto pair, a cross pair, and the order c1 > c2 alone, whose S4 at
    j1 = j2 are no longer read from the other order (M-CANON, "Selections")."""
    stats = _statistics(name)
    reduced = stats.reduce(**CHAINS[chain])
    for c1, c2 in ((0, 0), (0, 1), (1, 0)):
        before = stats.select(channel=(c1, c2)).reduce(**CHAINS[chain])
        after = reduced.select(channel=(c1, c2))
        assert before._layout.n_floats == after._layout.n_floats
        for family in FAMILIES:
            every = np.asarray(reduced.full_grid(family))
            whole = every[:, c1, c2]
            np.testing.assert_array_equal(np.asarray(after.full_grid(family)), whole)
            np.testing.assert_allclose(
                np.asarray(before.full_grid(family)),
                whole,
                rtol=0,
                atol=1e-13 * np.nanmax(np.abs(every)),
            )


def test_selections_of_two_pairs_of_one_kind_have_one_layout() -> None:
    """Two auto pairs, or two cross pairs, selected from the statistics, reduced or not, have equal
    layouts, so that the pytrees of the two selections can be mapped together, and one function is
    compiled for both. An auto pair and a cross pair do not: a reduction tells them apart."""
    data = Data2D(np.random.default_rng(1).standard_normal((1, 3, 16, 16)), pbc=True)
    stats = _apply(data, 2, 4)
    for found in (stats, stats.reduce(iso=True), stats.reduce(angular_fourier=True)):
        auto = [found.select(channel=(c, c))._layout for c in range(3)]
        cross = [found.select(channel=pair)._layout for pair in ((0, 1), (0, 2), (1, 2))]
        assert auto[0] == auto[1] == auto[2]
        assert cross[0] == cross[1] == cross[2]
        assert auto[0] != cross[0]


@pytest.mark.parametrize("L", [1, 4])
def test_a_pair_that_is_not_computed_reduces_to_nothing(L: int) -> None:  # noqa: N803
    """A pair of channels that ``cross_matrix`` leaves out, selected: families without a chunk,
    whose reductions have none either."""
    data = Data2D(_field(16, 16), pbc=True)
    operator = STOperator(data, 2, L, cross_matrix=np.eye(2, dtype=bool), compute_PS=False)
    empty = operator.apply(data).select(channel=(0, 1))
    for chain in CHAINS.values():
        assert tuple(empty.reduce(**chain).to_vector().shape) == (0,)


def test_a_selection_of_harmonics_stores_each_of_them(tmp_path: Path) -> None:
    """A selection along the angles of a reduced family stores every entry selected, an entry whose
    real part is null still as its imaginary part alone; it goes through a file and back."""
    reduced = _statistics("2d-L3").reduce(angular_fourier=True)
    chosen = reduced.select("S4", hl3=[3, 1], channel=(0, 0))
    whole = np.asarray(reduced.full_grid("S4"))[:, 0, 0][..., [3, 1]]
    np.testing.assert_array_equal(np.asarray(chosen.full_grid("S4")), whole)
    assert chosen._layout.entries("S4").imaginary.any()
    for original in (reduced, chosen):
        original.save(tmp_path / "reduced.npz")
        loaded = STStatistics.load(tmp_path / "reduced.npz")
        assert loaded._layout == original._layout
        np.testing.assert_array_equal(
            np.asarray(loaded.to_vector()), np.asarray(original.to_vector())
        )
        np.testing.assert_array_equal(
            np.asarray(loaded.full_grid("S4")), np.asarray(original.full_grid("S4"))
        )


@pytest.mark.parametrize("chain", ["iso", "angular"])
def test_load_refuses_statistics_reduced_before_the_canonical_set(
    tmp_path: Path, chain: str
) -> None:
    """A reduced file without ``canonical_set``, as ESTEL wrote them before LF32, holds other
    values and every entry: it is refused, with what to do. A file of statistics that are not
    reduced never says it, and loads."""
    stats = _statistics("1d-L1")
    path = tmp_path / "old.npz"
    stats.reduce(**CHAINS[chain]).save(path)
    arrays, content = _schema.read(path, _schema.STATISTICS_FORMAT)
    assert content["reductions"].pop("canonical_set") is True
    _schema.write(path, _schema.STATISTICS_FORMAT, arrays, content)
    with pytest.raises(ValueError, match="Reduce again the statistics they come from") as raised:
        STStatistics.load(path)
    assert raised.value.__cause__ is None  # not reported as damaged
    stats.save(path)
    assert "canonical_set" not in _schema.read(path, _schema.STATISTICS_FORMAT)[1]["reductions"]
    assert STStatistics.load(path)._layout == stats._layout


# ---------------------------------------------------------------------- rotations


def _turned(stats: STStatistics) -> STStatistics:
    """The statistics after the action of a rotation by π/L on the coefficients: every orientation
    shifted by one, the orientation of the last filter that passes L conjugated; a filter at the
    low-pass scale has no orientation."""
    plan = stats._plan
    assert isinstance(plan, STPlanSingleDomain)
    J, L = plan.J, plan.L  # noqa: N806
    layout = stats._layout
    columns = [np.asarray(stats._buffer)[:, slice(*layout.span(name))] for name in ("mean", "var")]
    for family in FAMILIES:
        entries = layout.entries(family)
        n_filters = {"S1": 1, "S2": 1, "S3": 2, "S4": 3}[family]
        scales = entries.positions[:, 2 : 2 + n_filters]
        angles = entries.positions[:, 2 + n_filters :]
        wavelet = scales < J
        read = np.where(wavelet, (angles - 1) % L, 0)
        full = np.asarray(stats.full_grid(family))
        at = np.concatenate([entries.positions[:, : 2 + n_filters], read], axis=1)
        values = full[(slice(None), *at.T)]
        passed = wavelet[:, -1] & (angles[:, -1] == 0)  # from L - 1 to L: conjugated
        values = np.where(passed, np.conj(values), values)
        parts = np.stack([values.real, values.imag], axis=-1)
        kept = np.stack([np.ones_like(entries.is_complex), entries.is_complex], axis=-1)
        columns.append(parts[:, kept])
    backend = _registry.current_backend()
    buffer = backend.asarray(np.concatenate(columns, axis=1), "float64")
    return statistics_of(buffer, plan)


@pytest.mark.parametrize("name", ["2d", "2d-L3", "healpix"])
def test_a_rotation_leaves_iso_and_multiplies_the_harmonics_by_a_phase(name: str) -> None:
    """LF32, "Done when": under a rotation by π/L of the coefficients, ``iso`` is unchanged, and
    each harmonic of ``angular_fourier`` alone is multiplied by exp(-2πi (h2 / L + h3 / 2L)) in
    S3, and by the same with h1 in S4."""
    stats = _statistics(name)
    turned = _turned(stats)
    L = CASES[name][2]  # noqa: N806
    assert not np.allclose(np.asarray(turned.to_vector()), np.asarray(stats.to_vector()))
    vector = np.asarray(stats.reduce(iso=True).to_vector())
    np.testing.assert_allclose(
        np.asarray(turned.reduce(iso=True).to_vector()),
        vector,
        rtol=0,
        atol=1e-13 * np.max(np.abs(vector)),
    )
    before, after = (_grids(s.reduce(angular_fourier=True)) for s in (stats, turned))
    for family in ("S3", "S4"):
        shape = before[family].shape
        n_first = {"S3": 1, "S4": 2}[family]
        h = np.indices(shape[-(n_first + 1) :])
        phase = np.exp(-2j * np.pi * (h[:-1].sum(axis=0) / L + h[-1] / (2 * L)))
        np.testing.assert_allclose(
            after[family],
            before[family] * phase,
            rtol=0,
            atol=1e-13 * np.nanmax(np.abs(before[family])),
        )


# ---------------------------------------------------------------------- 1D data


def test_two_orientations_on_1d_data_reduce_to_one() -> None:
    """LF32, question 2: on the same 1D data, ``iso`` and ``angular_fourier`` with L = 2 give the
    statistics of L = 1, to rounding: the same grids, as many entries stored, the same vector."""
    data = Data1D(_field(32), pbc=True)
    one, two = _apply(data, 3, 1), _apply(data, 3, 2)
    for chain in CHAINS.values():
        of_one, of_two = one.reduce(**chain), two.reduce(**chain)
        assert of_one._layout.n_floats == of_two._layout.n_floats
        for name, grid in _grids(of_one).items():
            atol = 1e-13 * np.nanmax(np.abs(grid))
            np.testing.assert_allclose(np.asarray(of_two.full_grid(name)), grid, rtol=0, atol=atol)
        vector = np.asarray(of_one.to_vector())
        np.testing.assert_allclose(
            np.asarray(of_two.to_vector()), vector, rtol=0, atol=1e-13 * np.max(np.abs(vector))
        )
    np.testing.assert_array_equal(  # and they change no value of L = 1
        np.asarray(one.reduce(iso=True).to_vector()), np.asarray(one.to_vector())
    )


def test_two_orientations_on_1d_data_warn() -> None:
    """LF32, question 2: an operator built on 1D data with L = 2 warns, at the line that builds it;
    L = 1 does not, nor do the 1D blocks of a tensor product, nor an operator rebuilt from
    statistics."""
    line = Data1D(_field(32), pbc=True)
    with pytest.warns(UserWarning, match=TWO_ORIENTATIONS) as caught:
        operator = STOperator(line, 2, L=2, compute_PS=False)
    assert [w.filename for w in caught] == [__file__]
    product = DataTensorProd(_field(8, 8, 8), [Data2D, Data1D], pbc=[True, True])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        STOperator(line, 2, compute_PS=False)
        STOperatorTensorProd(product, [1, 1], [4, 2], compute_PS=False)
        STOperator.from_statistics(operator.apply(line))


def test_a_reduction_is_one_linear_map(monkeypatch: pytest.MonkeyPatch) -> None:
    """``angular_fourier`` is one map of the buffer, its axes transformed one after the other, and
    no reduction builds a full-grid view (reference, §10.5.6)."""
    stats = _statistics("2d")
    applied: list[Any] = []
    monkeypatch.setattr(_layout, "full_grid", lambda *_: pytest.fail("a full-grid view was built"))
    tables = _layout.map_tables

    def counting(*args: Any) -> Any:
        applied.append(args)
        return tables(*args)

    monkeypatch.setattr(_layout, "map_tables", counting)
    stats.reduce(iso=True, angular_fourier=True, scale_cosine=True)
    assert len(applied) == 3
