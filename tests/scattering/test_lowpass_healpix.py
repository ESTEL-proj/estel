"""The low-pass scale J of the statistics of HEALPix data (maths.md M-LOWPASS, "HEALPix"; LF6):
what the tests of each module do not check.

Elsewhere: ESTEL against the oracle at J = 2, full and partial skies, with and without a mask, one
channel and a cross pair, raw and ``norm="self"``, in ``test_centring_healpix.py``; the options,
``norm="ref"`` and the reductions, in ``tests/spec/test_scattering_healpix.py``; x → x + c, every
family on four skies, in ``tests/invariance/test_invariances.py``; the gradients, first and second
order, on a full sky and on a masked partial sky, in ``tests/differentiation/test_scattering.py``;
float32 against float64 on a full sky, in ``test_centring_healpix.py`` (full tier).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import DataHealpix, STOperator, STStatistics, _config
from estel._spec import common, healpix
from estel.backend import _registry
from estel.io import _schema
from estel.scattering._plan import STPlanSingleDomain, build_plan_single_domain
from estel.statistics._layout import layout_single_domain
from estel.wavelets._tables_healpix import decimation_healpix
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-LOWPASS", "M-CANON", "M-DOWN-HEALPIX", "M-DEF-HEALPIX")
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _plan(operator: STOperator) -> STPlanSingleDomain:
    plan = operator.plan
    assert isinstance(plan, STPlanSingleDomain)
    return plan


# ---------------------------------------------------------------------- the table of Φ


@pytest.mark.parametrize(
    ("depth", "cell_ids"),
    [(0, None), (2, None), (2, np.arange(40, 150))],
    ids=["nside-1", "nside-4", "nside-4-partial"],
)
def test_the_table_of_the_lowpass_filter_is_the_oracles(
    depth: int, cell_ids: NDArray[np.int64] | None
) -> None:
    """The smoothing of the decimation without the decimation (``decimate=False``) equals the
    oracle's matrix of Φ, on the full sky and on a partial sky, at ``nside`` 1 too, where each
    pixel reads 11 of the 12."""
    table = decimation_healpix(cell_ids, depth, decimate=False)
    n = table.num_segments
    matrix = np.zeros((n, n))
    np.add.at(matrix, (table.segment_ids, table.index[:, 0, 0]), table.weight[:, 0, 0])
    expected = healpix.spec_smoothing_healpix(1 << depth, cell_ids)
    rtol, atol = ROUNDING["float64"]
    np.testing.assert_allclose(matrix, expected, rtol=rtol, atol=atol)
    np.testing.assert_array_equal(matrix > 0, expected > 0)
    if depth == 0:
        assert (np.bincount(table.segment_ids) == 11).all()


# ---------------------------------------------------------------------- the coefficients


@pytest.mark.parametrize(
    ("depth", "J", "count", "kept"),
    [(3, 2, 390, 306), (6, 5, 2806, 2416)],
    ids=["3-2-390", "6-5-2806"],
)
def test_the_counts_read_from_the_layout(
    depth: int,
    J: int,  # noqa: N803 (maths.md notation)
    count: int,
    kept: int,
) -> None:
    """One channel, L = 4, ``mean`` and ``var`` included: those of M-LOWPASS, "Which
    combinations", J L + 1 per S1 and S2, L² J(J+1)/2 + J L + 1 for S3, L³ J(J+1)(J+2)/6 +
    L² J(J+1)/2 + J L + 1 for S4, of which the canonical set leaves out, in S4, L(L-1)/2 (L
    J(J+1)/2 + J) (M-CANON, "2D and HEALPix"). Read from the layout of the plan, without applying
    it: the entries that the chunks hold, and those they store."""
    data = DataHealpix(np.zeros(12 * 4**depth))
    layout = layout_single_domain(build_plan_single_domain(data, J, 4))
    grids = {f: layout.grid(f) for f in FAMILIES}
    counts = {f: int(np.count_nonzero(g.exists[g.kinds])) for f, g in grids.items()}
    s3 = 16 * J * (J + 1) // 2 + 4 * J + 1
    s4 = 64 * J * (J + 1) * (J + 2) // 6 + 16 * J * (J + 1) // 2 + 4 * J + 1
    assert counts == {"mean": 1, "var": 1, "S1": 4 * J + 1, "S2": 4 * J + 1, "S3": s3, "S4": s4}
    assert sum(counts.values()) == count
    stored = {f: layout.entries(f).n_entries for f in FAMILIES}
    assert stored == {**counts, "S4": s4 - 6 * (4 * J * (J + 1) // 2 + J)}
    assert sum(stored.values()) == kept


def _assert_equal(stats: Any, expected: dict[str, Any], spread: float, floor: float = 0.0) -> None:
    """Equal to the rounding of ``[rounding.float64]``, NaN at the same positions; the scale of
    the atol the largest value of each family (of ``mean``, ``spread``), at least ``floor`` for S3
    and S4. The floor is for families whose terms left in are all rounding noise: S3[0; J] and
    S3[1; J] on the sky "seven-pixels-mask" (``ZERO_CASES``), about 1e-22."""
    rtol, atol = ROUNDING["float64"]
    for family in FAMILIES:
        got, want = _numpy(stats.full_grid(family)), np.asarray(expected[family])
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want), family)
        finite = ~np.isnan(want)
        largest = float(np.max(np.abs(want[finite]), initial=0.0))
        scale = spread if family == "mean" else largest
        if family in ("S3", "S4"):
            scale = max(scale, floor)
        np.testing.assert_allclose(
            got[finite], want[finite], rtol=rtol, atol=atol * scale, err_msg=family
        )


@pytest.mark.parametrize(
    ("J", "n_channels", "partial"),
    [(1, 1, False), (1, 1, True), (3, 2, False), (3, 1, True)],
    ids=["J1-full", "J1-partial-mask", "J3-full-cross", "J3-partial-mask"],
)
def test_the_statistics_equal_the_oracle_at_every_scale_count(
    J: int,  # noqa: N803
    n_channels: int,
    partial: bool,
) -> None:
    """At ``nside`` 4, the smallest J and the largest, whose level J-1 has ``nside`` 1 (maths.md
    M-LOWPASS, "HEALPix": J keeps its range), raw and with ``norm="self"``: on the full sky, and on
    a partial sky with one missing pixel."""
    cell_ids = np.arange(40, 150) if partial else None
    npix = 192 if cell_ids is None else cell_ids.size
    field = np.random.default_rng(6).standard_normal((1, n_channels, npix)) + 0.4
    mask = np.arange(npix) == 23 if partial else None
    data = DataHealpix(field, mask=mask, depth=2, cell_ids=cell_ids)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, M-COV: tested with the plan
        operator = STOperator(data, J, 2, standardize=False)
        raw = healpix.spec_apply_healpix(
            field, 4, cell_ids, mask, J, 2, norm="none", standardize=False
        )
    assert _plan(operator).wavelets.lowpass_level == J - 1
    spread = float(np.sqrt(np.max(raw["var"])))
    _assert_equal(operator.apply(data, norm="none"), raw, spread)
    normalised = common.spec_normalize(raw, common.spec_reference(raw, False))
    _assert_equal(operator.apply(data, norm="self"), normalised, spread)


def test_a_file_without_the_low_pass_scale_is_refused(tmp_path: Path) -> None:
    """The statistics of HEALPix data saved before LF6 on HEALPix hold fewer coefficients:
    ``load`` says to compute them again, names the geometry, and does not call the file
    damaged."""
    data = DataHealpix(np.random.default_rng(1).standard_normal(48))
    STOperator(data, 1, 2).apply(data, norm="none").save(tmp_path / "new.npz")
    arrays, content = _schema.read(tmp_path / "new.npz", _schema.STATISTICS_FORMAT)
    assert content["plan"].pop("lowpass") is True  # the entry LF6 adds
    _schema.write(tmp_path / "old.npz", _schema.STATISTICS_FORMAT, arrays, content)
    with pytest.raises(ValueError, match=r"old\.npz .* HEALPix data without their low-pass") as e:
        STStatistics.load(tmp_path / "old.npz")
    assert "Compute the statistics again" in str(e.value)
    assert e.value.__cause__ is None


# ---------------------------------------------------------------------- terms 0 whatever the data


ZERO_CASES: dict[str, tuple[int, list[int] | None, int, int, list[int]]] = {
    "two-pixels": (2, [0, 1], 1, 2, []),
    "eight-pixels": (2, list(range(8)), 2, 2, []),
    "seven-pixels-mask": (1, list(range(36, 43)), 2, 1, [4]),
    "nside-1": (0, None, 1, 2, []),
}
"""Skies on which the arm Φ U_J is constant over the windows of some pairs, or of none: depth,
``cell_ids``, J, L and the positions of the missing pixels. Found by a search of 7,000 random
configurations with the oracle, ``nside`` 1 to 4, where such terms occur on partial skies of 2 to
52 pixels only, never on a full sky."""


def _zero_covariances(
    depth: int,
    cell_ids: NDArray[np.int64] | None,
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    mask: NDArray[np.bool_] | None,
) -> set[tuple[Any, ...]]:
    """The pairs that share the arm Φ U_J whose covariance in the oracle, with the rule of these
    terms switched off, is 0 on 64 random fields: within 1e-12 of its largest value over the
    fields, or rounding noise on every field, within 1e-10 of the largest modulus of S1 to S4."""
    npix = 12 * 4**depth if cell_ids is None else cell_ids.size
    fields = np.random.default_rng(5).standard_normal((64, 1, npix))
    with (
        mock.patch.object(healpix, "spec_zero_lowpass_pairs_healpix", return_value=set()),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", RuntimeWarning)
        stats = healpix.spec_statistics_lowpass_healpix(
            fields, 1 << depth, cell_ids, J, L, mask, standardize=False
        )
    largest = max(np.nanmax(np.abs(stats[f])) for f in ("S1", "S2", "S3", "S4"))
    zero: set[tuple[Any, ...]] = set()
    keys: list[tuple[str, tuple[int, ...]]] = [
        ("S3", (J, J)),
        *(("S4", (j1, J, J)) for j1 in range(J + 1)),
    ]
    for family, scales in keys:
        key = (family, *scales)
        values = np.abs(stats[family][:, 0, 0][(slice(None), *scales)].reshape(64, -1))
        finite = np.isfinite(values[0])
        if not finite.any():
            continue  # a window of fewer than two pixels (M-COV, "The window")
        top = values[:, finite].max(axis=0)
        if ((values[:, finite] <= 1e-12 * top).all(axis=0) | (top <= 1e-10 * largest)).all():
            zero.add(key)
    return zero


@pytest.mark.parametrize("case", ZERO_CASES)
def test_the_terms_left_out_are_those_of_the_oracle(case: str) -> None:
    """On these four skies, the pairs that share the arm Φ U_J and that the plan leaves out
    (maths.md M-LOWPASS, "Terms that are 0 whatever the data") are exactly those over whose
    window the oracle finds Φ U_J constant on 64 random fields of its own
    (``spec_zero_lowpass_pairs_healpix``). The plan's static patterns agree with its random maps
    (an ``InternalInconsistencyWarning`` would fail the test). Independently of that criterion,
    each of those terms is 0 whatever the data: its covariance vanishes on 64 random fields
    (``_zero_covariances``); the converse does not hold, since a covariance can also be 0 through
    its other arm, which the rule leaves in (the maintainer's decision of 18 December 2026; LF86).
    ESTEL's statistics equal
    ``spec_apply_healpix``, those terms NaN in both; the atol at least that of the largest modulus
    of S1 to S4, since on such skies the terms left in of a family can all be 0 whatever the data,
    rounding noise in both."""
    depth, cells, J, L, missing = ZERO_CASES[case]  # noqa: N806
    cell_ids = None if cells is None else np.asarray(cells)
    npix = 12 * 4**depth if cell_ids is None else cell_ids.size
    mask = np.isin(np.arange(npix), missing) if missing else None
    field = np.random.default_rng(5).standard_normal((1, 1, npix)) + 0.4
    data = DataHealpix(field, mask=mask, depth=depth, cell_ids=cell_ids)
    with warnings.catch_warnings():
        # The warning of these terms: tests/scattering/test_zero_terms.py.
        warnings.simplefilter("ignore", UserWarning)
        operator = STOperator(data, J, L, standardize=False)
        expected = healpix.spec_apply_healpix(
            field, 1 << depth, cell_ids, mask, J, L, norm="none", standardize=False
        )
    plan = _plan(operator)
    oracle = healpix.spec_zero_lowpass_pairs_healpix(1 << depth, cell_ids, J, L, mask)
    assert set(plan.zero_terms) == oracle
    assert oracle <= _zero_covariances(depth, cell_ids, J, L, mask)
    for family, *scales in oracle:
        assert np.isnan(np.asarray(expected[family])[(slice(None),) * 3 + tuple(scales)]).all()
    spread = float(np.sqrt(np.max(expected["var"])))
    largest = max(float(np.nanmax(np.abs(expected[f]))) for f in ("S1", "S2", "S3", "S4"))
    _assert_equal(operator.apply(data, norm="none"), expected, spread, largest)
