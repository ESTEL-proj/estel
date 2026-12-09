"""The options ``Jmin_ST``, ``scale_order`` and ``compute_S4`` of ``STOperator``, on the
temporary branch ``tmp/jmin-strict-order`` only, which is never merged (decisions of the
maintainer of 9 December 2026, outside the register: LF76 and LF35 stay open; maths.md M-S3,
M-S4; maths_step2.md M-STRICT).

``Jmin_ST`` leaves out the scattering coefficients with a scale below it, and ``scale_order`` the
S3 pairs with j2 = j3 and the S4 triples with j2 = j3 (``"strict"``), or also with j1 = j2
(``"strict_all"``). They only remove coefficients: every one kept equals the default operator's,
bit for bit for ``mean``, ``var``, S1 and S2, within ``[rounding.<dtype>]`` for S3 and S4, whose
Gram products stack fewer arms. ``Jmin``, the J_min of the spectrum, is unchanged and tested with
the spectrum. ``compute_S4=False`` leaves S4 out altogether, from the plan on (decisions S1 to S4):
no S4 triple, no Gram product for S4, no S4 family; the other families keep the coefficients of the
defaults likewise. The data are the smallest with four scales: 32 samples in 1D, 16 x 16 pixels in
2D, a HEALPix sky at depth 3, a few iterations of each synthesis.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any, cast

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
    STOperatorTensorProd,
    STStatistics,
    _config,
)
from estel.backend._protocol import Backend
from estel.io import _schema
from estel.scattering._loop import gram_sums
from estel.scattering._plan import STPlanSingleDomain
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-S1", "M-S2", "M-S3", "M-S4", "M-STRICT", "M-NORM")

J = 4
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")
OPTIONS = [
    pytest.param(1, "nonstrict", id="Jmin_ST1-nonstrict"),
    pytest.param(1, "strict", id="Jmin_ST1-strict"),
    pytest.param(1, "strict_all", id="Jmin_ST1-strict_all"),
    pytest.param(2, "nonstrict", id="Jmin_ST2-nonstrict"),
    pytest.param(2, "strict", id="Jmin_ST2-strict"),
]
"""``Jmin_ST`` 1 and 2 with each order that leaves S3 and S4 a scale combination at J = 4:
``"strict_all"`` needs J - Jmin_ST ≥ 3, so ``Jmin_ST=2`` with it is an error, tested below."""


@pytest.fixture(autouse=True)
def _run_dtype(monkeypatch: pytest.MonkeyPatch, dtype: str) -> None:
    """Data and operators in the run's dtype."""
    monkeypatch.setattr(_config, "_dtype", dtype)


def _data(geometry: str, seed: int = 0) -> Data:
    """The data of ``geometry``, periodic, with four scales, two channels in 1D and 2D."""
    rng = np.random.default_rng(seed)
    if geometry == "1D":
        return Data1D(rng.standard_normal((2, 2, 32)) + 0.2, pbc=True)
    if geometry == "2D":
        return Data2D(rng.standard_normal((2, 2, 16, 16)) + 0.2, pbc=True)
    return DataHealpix(rng.standard_normal((2, 1, 12 * 4**3)) + 0.2)


def _operator(data: Data, **options: Any) -> STOperator:
    """An operator with J = 4, without standardisation and without the spectrum (which
    ``Jmin_ST`` does not touch, tested below), L = 2 in 1D."""
    extra: dict[str, Any] = {"L": 2} if isinstance(data, Data1D) else {}
    if isinstance(data, Data2D):
        extra = {"compute_PS": False}
    return STOperator(data, J, standardize=False, **extra, **options)


def _apply(operator: STOperator, data: Data, other: Data, norm: str) -> STStatistics:
    """The statistics of ``data`` normalised by ``norm``; with ``"ref"``, by the reference of
    ``other`` computed by the same operator."""
    if norm == "ref":
        return operator.apply(data, operator.apply(other, norm="self"), norm="ref")
    return operator.apply(data, norm=norm)


@cache
def _default_grids(
    geometry: str, norm: str, dtype: str, reduced: bool = False
) -> dict[str, NDArray[Any]]:
    """The full grids of the default operator (``Jmin_ST=0``, ``"nonstrict"``), with ``reduced``
    after ``reduce(iso=True, angular_fourier=True)``."""
    stats = _apply(_operator(_data(geometry)), _data(geometry), _data(geometry, 1), norm)
    if reduced:
        stats = stats.reduce(iso=True, angular_fourier=True)
    return {f: np.asarray(stats.full_grid(f)) for f in FAMILIES}


def _kept(family: str, jmin_st: int, scale_order: str) -> NDArray[np.bool_]:
    """The scale combinations ``Jmin_ST`` and ``scale_order`` keep, over the scale axes of
    ``family``: j ≥ Jmin_ST for S1 and S2; j2 ≥ Jmin_ST and j2 ≤ j3, or j2 < j3 in a strict
    order, for S3; j1 ≥ Jmin_ST, j1 ≤ j2, or j1 < j2 with ``"strict_all"``, and j2 ≤ j3, or
    j2 < j3 in a strict order, for S4."""
    j = np.arange(J)
    strict = scale_order != "nonstrict"
    if family in ("S1", "S2"):
        return j >= jmin_st
    if family == "S3":
        arm, band = np.meshgrid(j, j, indexing="ij")
        return (arm >= jmin_st) & ((arm < band) if strict else (arm <= band))
    j1, j2, j3 = np.meshgrid(j, j, j, indexing="ij")
    first = (j1 < j2) if scale_order == "strict_all" else (j1 <= j2)
    return (j1 >= jmin_st) & first & ((j2 < j3) if strict else (j2 <= j3))


def _expected_finite(family: str, default: NDArray[Any], jmin_st: int, order: str) -> Any:
    """Where the statistics with the options are finite: where the default's are, on the scale
    combinations the options keep; ``mean`` and ``var`` everywhere the default's are."""
    if family in ("mean", "var"):
        return np.isfinite(default)
    kept = _kept(family, jmin_st, order)
    # The full grid: (Nb, Nc, Nc), the scale axes, then the orientation axes (fewer once reduced).
    shape = (1, 1, 1, *kept.shape, *(1,) * (default.ndim - 3 - kept.ndim))
    return np.isfinite(default) & kept.reshape(shape)


def _assert_kept_equal(
    stats: STStatistics, defaults: dict[str, NDArray[Any]], jmin_st: int, order: str, dtype: str
) -> None:
    """``stats`` hold exactly the coefficients of the default statistics ``defaults`` on the
    scale combinations the options keep, NaN elsewhere: bit for bit for ``mean``, ``var``, S1 and
    S2, within ``[rounding.<dtype>]`` of ``tests/tolerances.toml`` for S3 and S4."""
    rtol, atol = ROUNDING[dtype]
    for family, expected in defaults.items():
        actual = np.asarray(stats.full_grid(family))
        finite = _expected_finite(family, expected, jmin_st, order)
        np.testing.assert_array_equal(np.isfinite(actual), finite, err_msg=family)
        if family in ("S3", "S4"):
            # [rounding.<dtype>] of tests/tolerances.toml, atol relative to the largest value.
            scale = float(np.nanmax(np.abs(expected)))
            np.testing.assert_allclose(
                actual[finite], expected[finite], rtol=rtol, atol=atol * scale, err_msg=family
            )
        else:
            np.testing.assert_array_equal(actual[finite], expected[finite], err_msg=family)


@pytest.mark.parametrize(("jmin_st", "scale_order"), OPTIONS)
@pytest.mark.parametrize(
    ("geometry", "norm"),
    [("1D", "self"), ("2D", "none"), ("2D", "self"), ("2D", "ref"), ("HEALPix", "self")],
    ids=["1D-self", "2D-none", "2D-self", "2D-ref", "HEALPix-self"],
)
def test_the_options_keep_the_default_coefficients_of_their_index_set(
    geometry: str, norm: str, jmin_st: int, scale_order: str, dtype: str
) -> None:
    """With ``Jmin_ST`` and ``scale_order``, the statistics hold exactly the coefficients of the
    scale combinations the options keep, NaN elsewhere, and each equals the default operator's:
    bit for bit for ``mean``, ``var``, S1 and S2, within ``[rounding.<dtype>]`` of
    ``tests/tolerances.toml`` for S3 and S4. Every geometry with ``norm="self"``; on 2D data
    with ``"none"`` and ``"ref"`` too, the normalisation being the same code on every geometry."""
    data, other = _data(geometry), _data(geometry, 1)
    stats = _apply(_operator(data, Jmin_ST=jmin_st, scale_order=scale_order), data, other, norm)
    _assert_kept_equal(stats, _default_grids(geometry, norm, dtype), jmin_st, scale_order, dtype)


@pytest.mark.parametrize(("jmin_st", "scale_order"), OPTIONS[1:4])
def test_iso_and_angular_fourier_reduce_the_kept_coefficients_as_the_defaults(
    jmin_st: int, scale_order: str, dtype: str
) -> None:
    """``reduce(iso=True, angular_fourier=True)`` keeps working with the options: the reduced
    statistics are the default's reduced ones on the scale combinations the options keep (D5),
    on 2D data, with ``norm="self"``."""
    data = _data("2D")
    stats = _operator(data, Jmin_ST=jmin_st, scale_order=scale_order).apply(data, norm="self")
    reduced = stats.reduce(iso=True, angular_fourier=True)
    defaults = _default_grids("2D", "self", dtype, reduced=True)
    _assert_kept_equal(reduced, defaults, jmin_st, scale_order, dtype)


@pytest.mark.parametrize("jmin", [0, 1], ids=["Jmin0", "Jmin1"])
def test_jmin_st_leaves_the_spectrum_and_jmin_as_they_are(jmin: int) -> None:
    """``Jmin_ST`` cuts the scattering statistics alone: with the spectrum, its plan and its
    values are those of the operator without ``Jmin_ST``, for each ``Jmin``, which cuts the
    spectrum alone; the two are independent (maths.md §1.9)."""
    data = Data2D(np.random.default_rng(0).standard_normal((1, 1, 16, 16)), pbc=True)
    expected = STOperator(data, J, Jmin=jmin)
    actual = STOperator(data, J, Jmin=jmin, Jmin_ST=1)
    assert actual.plan._spectrum_plan == expected.plan._spectrum_plan
    stats = actual.apply(data, norm="none")
    np.testing.assert_array_equal(
        np.asarray(stats.full_grid("PS")),
        np.asarray(expected.apply(data, norm="none").full_grid("PS")),
    )
    assert np.isnan(np.asarray(stats.full_grid("S1"))[..., 0, :]).all()


WITHOUT_S4 = [
    pytest.param(0, "nonstrict", id="defaults"),
    pytest.param(1, "nonstrict", id="Jmin_ST1"),
    pytest.param(1, "strict_all", id="Jmin_ST1-strict_all"),
    pytest.param(2, "strict_all", id="Jmin_ST2-strict_all"),
]
"""``compute_S4=False`` alone and with the other options. ``Jmin_ST=2`` with ``"strict_all"``
leaves S4 without a scale combination at J = 4, an error with S4, and is taken without it:
``scale_order`` then acts on S3 alone, whose ``"strict_all"`` pairs are those of ``"strict"``."""


@pytest.mark.parametrize(("jmin_st", "scale_order"), WITHOUT_S4)
@pytest.mark.parametrize(
    ("geometry", "norm"),
    [("1D", "self"), ("2D", "none"), ("2D", "ref"), ("HEALPix", "self")],
    ids=["1D-self", "2D-none", "2D-ref", "HEALPix-self"],
)
def test_without_s4_the_other_coefficients_are_those_of_the_defaults(
    backend: Backend, geometry: str, norm: str, jmin_st: int, scale_order: str, dtype: str
) -> None:
    """With ``compute_S4=False`` the plan holds no S4 triple and the statistics no S4 family,
    while S3 keeps its pairs and its second-layer maps, those of the same options with S4
    (``"strict"`` in place of ``"strict_all"``, which has the same S3); the other coefficients
    equal the default operator's as with the other options: bit for bit for ``mean``, ``var``, S1
    and S2, within ``[rounding.<dtype>]`` for S3. On PyTorch they are also those of the same
    options with S4 bit for bit, S3 included, its products being the same; XLA may contract S3
    otherwise once the Gram product of S4 is gone, so JAX is held to the first comparison."""
    data, other = _data(geometry), _data(geometry, 1)
    operator = _operator(data, Jmin_ST=jmin_st, scale_order=scale_order, compute_S4=False)
    order_with_s4 = "strict" if scale_order == "strict_all" else scale_order
    with_s4 = cast(
        STPlanSingleDomain, _operator(data, Jmin_ST=jmin_st, scale_order=order_with_s4).plan
    )
    plan = cast(STPlanSingleDomain, operator.plan)
    assert (plan.s4_triples, dict(plan.s4), plan.empty_s4_triples) == ((), {}, ())
    assert plan.s3_pairs == with_s4.s3_pairs
    assert {j: m.arms for j, m in plan.second_layer.items()} == {
        j: m.arms for j, m in with_s4.second_layer.items()
    }
    stats = _apply(operator, data, other, norm)
    assert stats._layout.names == ("mean", "var", "S1", "S2", "S3")
    defaults = _default_grids(geometry, norm, dtype)
    without = {family: grid for family, grid in defaults.items() if family != "S4"}
    _assert_kept_equal(stats, without, jmin_st, scale_order, dtype)
    if backend.name == "torch":
        operator_with_s4 = _operator(data, Jmin_ST=jmin_st, scale_order=order_with_s4)
        same = _apply(operator_with_s4, data, other, norm)
        for family in stats._layout.names:
            np.testing.assert_array_equal(
                np.asarray(stats.full_grid(family)),
                np.asarray(same.full_grid(family)),
                err_msg=family,
            )


def test_without_s4_the_loop_takes_no_gram_product_for_s4(monkeypatch: pytest.MonkeyPatch) -> None:
    """``compute_S4=False`` acts from the plan on: the loop asks no Gram product of the
    second-layer maps (``with_s4``), only their products with the band map, for S3."""
    asked: list[tuple[bool, bool]] = []

    def recorded(v: Any, band: Any, with_s3: bool, with_s4: bool) -> Any:
        asked.append((with_s3, with_s4))
        return gram_sums(v, band, with_s3, with_s4)

    monkeypatch.setattr("estel.scattering._loop_single_domain.gram_sums", recorded)
    data = _data("2D")
    _operator(data).apply(data, norm="none")
    assert any(with_s4 for _, with_s4 in asked)
    asked.clear()
    _operator(data, compute_S4=False).apply(data, norm="none")
    assert asked
    assert all(with_s3 and not with_s4 for with_s3, with_s4 in asked)


def test_without_s4_every_reduction_acts_on_s3_as_on_the_defaults(dtype: str) -> None:
    """``iso``, ``angular_fourier`` and ``scale_cosine`` keep working without S4: each family of
    the reduced statistics is that of the reduced defaults within ``[rounding.<dtype>]``, S3
    included, ``scale_cosine`` acting on S3 alone as on the S3 of the defaults; on 2D data,
    ``norm="self"``."""
    data = _data("2D")
    options = {"iso": True, "angular_fourier": True, "scale_cosine": True}
    actual = _operator(data, compute_S4=False).apply(data, norm="self").reduce(**options)
    expected = _operator(data).apply(data, norm="self").reduce(**options)
    assert actual._layout.names == ("mean", "var", "S1", "S2", "S3")
    rtol, atol = ROUNDING[dtype]
    for family in actual._layout.names:
        found, wanted = np.asarray(actual.full_grid(family)), np.asarray(expected.full_grid(family))
        scale = float(np.nanmax(np.abs(wanted)))
        np.testing.assert_allclose(found, wanted, rtol=rtol, atol=atol * scale, err_msg=family)


def _space_time() -> DataTensorProd:
    field = np.random.default_rng(0).standard_normal((1, 1, 8, 8, 8))
    return DataTensorProd(field, [Data2D, Data1D], pbc=[True, False])


def _stats_2d(**options: Any) -> STStatistics:
    data = _data("2D")
    return _operator(data, **options).apply(data, norm="self")


def _reference_of_other_options(found: dict[str, Any], wanted: dict[str, Any]) -> Callable[[], Any]:
    """``norm="ref"`` by statistics computed with the options ``found``, on an operator with the
    options ``wanted``."""

    def run() -> Any:
        data = _data("2D")
        return _operator(data, **wanted).apply(data, _stats_2d(**found), norm="ref")

    return run


ERRORS: dict[str, tuple[Callable[[], Any], type[Exception], str]] = {
    "Jmin_ST-too-large": (
        lambda: _operator(_data("2D"), Jmin_ST=J),
        ValueError,
        r"Jmin_ST=4 with J = 4: the scattering statistics need 0 ≤ Jmin_ST ≤ J - 1",
    ),
    "Jmin_ST-negative": (
        lambda: _operator(_data("1D"), Jmin_ST=-1),
        ValueError,
        r"Jmin_ST=-1 with J = 4: .*Pass a Jmin_ST in that range",
    ),
    "Jmin_ST-not-integer": (
        lambda: _operator(_data("2D"), Jmin_ST=1.5),
        TypeError,
        r"Jmin_ST=1\.5: pass an integer",
    ),
    "scale_order-not-a-string": (
        lambda: _operator(_data("1D"), scale_order=None),
        TypeError,
        r"scale_order=None: pass a string, 'nonstrict' \(the default\)",
    ),
    "scale_order-unknown": (
        lambda: _operator(_data("2D"), scale_order="strictest"),
        ValueError,
        r"scale_order='strictest': pass 'nonstrict' .*'strict' .*'strict_all'",
    ),
    "strict-without-S3-or-S4": (
        lambda: _operator(_data("HEALPix"), Jmin_ST=3, scale_order="strict"),
        ValueError,
        r"leaves S3 and S4 without any scale combination: it needs J - Jmin_ST ≥ 2",
    ),
    "strict_all-without-S4": (
        lambda: _operator(_data("2D"), Jmin_ST=2, scale_order="strict_all"),
        ValueError,
        r"leaves S4 without any scale combination: it needs J - Jmin_ST ≥ 3",
    ),
    "tensor-prod-Jmin_ST": (
        lambda: STOperatorTensorProd(_space_time(), Jmin_ST=1),
        ValueError,
        r"STOperatorTensorProd: Jmin_ST=1 on a tensor product.*single-domain data only",
    ),
    "tensor-prod-scale_order": (
        lambda: STOperatorTensorProd(_space_time(), scale_order="strict"),
        ValueError,
        r"scale_order='strict' on a tensor product.*single-domain data only",
    ),
    "tensor-data-on-STOperator": (
        lambda: STOperator(_space_time(), Jmin_ST=1),
        ValueError,
        r"STOperator: Jmin_ST=1 on a tensor product.*single-domain data only",
    ),
    "scale_cosine-Jmin_ST": (
        lambda: _stats_2d(Jmin_ST=1).reduce(iso=True, scale_cosine=True),
        ValueError,
        r"scale_cosine=True\) on statistics computed with Jmin_ST=1.*needs Jmin_ST=0",
    ),
    "scale_cosine-scale_order": (
        lambda: _stats_2d(scale_order="strict").reduce(iso=True, scale_cosine=True),
        ValueError,
        r"scale_order='strict'.*needs Jmin_ST=0 and scale_order='nonstrict'",
    ),
    "ref-other-Jmin_ST": (
        _reference_of_other_options({}, {"Jmin_ST": 1}),
        ValueError,
        r"the reference has Jmin_ST = 0 \(the operator has 1\)",
    ),
    "ref-other-scale_order": (
        _reference_of_other_options({"scale_order": "strict_all"}, {"scale_order": "strict"}),
        ValueError,
        r"the reference has scale_order = 'strict_all' \(the operator has 'strict'\)",
    ),
    "compute_S4-not-a-bool": (
        lambda: _operator(_data("2D"), compute_S4=None),
        TypeError,
        r"compute_S4=None: pass True \(the default\) or False",
    ),
    "without-S4-strict-without-S3": (
        lambda: _operator(_data("2D"), Jmin_ST=3, scale_order="strict_all", compute_S4=False),
        ValueError,
        r"leaves S3 without any scale combination: it needs J - Jmin_ST ≥ 2",
    ),
    "without-S4-full_grid": (
        lambda: _stats_2d(compute_S4=False).full_grid("S4"),
        ValueError,
        r"family 'S4': these statistics hold mean, var, S1, S2, S3;.*computed with "
        r"compute_S4=False.*compute_S4=True",
    ),
    "without-S4-select-family": (
        lambda: _stats_2d(compute_S4=False).select(["S3", "S4"]),
        ValueError,
        r"family 'S4': these statistics hold .*computed with compute_S4=False",
    ),
    "without-S4-select-axis": (
        lambda: _stats_2d(compute_S4=False).select(j1=0),
        ValueError,
        r"select\(j1=\.\.\.\): no selected family .*computed with compute_S4=False",
    ),
    "tensor-prod-compute_S4": (
        lambda: STOperatorTensorProd(_space_time(), compute_S4=False),
        ValueError,
        r"STOperatorTensorProd: compute_S4=False on a tensor product.*single-domain data only",
    ),
    "tensor-data-on-STOperator-compute_S4": (
        lambda: STOperator(_space_time(), compute_S4=False),
        ValueError,
        r"STOperator: compute_S4=False on a tensor product.*single-domain data only",
    ),
    "ref-other-compute_S4": (
        _reference_of_other_options({}, {"compute_S4": False}),
        ValueError,
        r"the reference has compute_S4 = True \(the operator has False\)",
    ),
}


@pytest.mark.parametrize("case", sorted(ERRORS))
def test_the_options_raise_errors_that_say_what_to_do(case: str) -> None:
    """``Jmin_ST`` out of 0 … J - 1 or not an integer, an unknown ``scale_order``, a
    ``compute_S4`` that is not a boolean, options that leave S3 or S4 without any scale
    combination, an option on a tensor product (single-domain data only),
    ``reduce(scale_cosine=True)`` with ``Jmin_ST`` or ``scale_order``, ``norm="ref"`` by a
    reference of other options, and S4 asked of statistics without it raise, saying what to
    do."""
    call, error, match = ERRORS[case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-34 of the tensor product: tested there
        with pytest.raises(error, match=match):
            call()


def _without_options(content: dict[str, Any]) -> None:
    """A file as main writes it: no options in the plan and the reference."""
    for part in (content["plan"], content["reference"]):
        del part["Jmin_ST"], part["scale_order"], part["compute_S4"]


@pytest.mark.parametrize(
    ("options", "edit", "written"),
    [
        pytest.param(
            {"Jmin_ST": 1, "scale_order": "strict"},
            None,
            _schema.STATISTICS_FORMAT_TEMPORARY,
            id="options",
        ),
        pytest.param(
            {"compute_S4": False}, None, _schema.STATISTICS_FORMAT_TEMPORARY, id="without-S4"
        ),
        pytest.param(
            {"Jmin_ST": 1, "scale_order": "strict", "compute_S4": False},
            None,
            _schema.STATISTICS_FORMAT_TEMPORARY,
            id="options-without-S4",
        ),
        pytest.param({}, _without_options, _schema.STATISTICS_FORMAT, id="written-by-main"),
    ],
)
def test_a_file_keeps_the_options(
    tmp_path: Path,
    options: dict[str, Any],
    edit: Callable[[dict[str, Any]], None] | None,
    written: str,
) -> None:
    """``save`` and ``load`` keep the options in the plan and in the reference, and the operator
    of ``from_statistics`` normalises by it. A file with the options has a format of its own,
    which main refuses rather than read with the default index sets; one without them, as main
    writes it, loads with their defaults."""
    data = _data("2D")
    operator = _operator(data, **options)
    stats = operator.apply(data, norm="self")
    stats.save(tmp_path / "stats.npz")
    arrays, content = _schema.read(tmp_path / "stats.npz", written)
    if edit is not None:
        edit(content)
        _schema.write(tmp_path / "stats.npz", written, arrays, content)
    loaded = STStatistics.load(tmp_path / "stats.npz")
    assert loaded._plan == stats._plan
    reference = loaded._reference
    assert reference is not None
    assert (reference.Jmin_ST, reference.scale_order, reference.compute_S4) == (
        options.get("Jmin_ST", 0),
        options.get("scale_order", "nonstrict"),
        options.get("compute_S4", True),
    )
    assert loaded._layout.names == stats._layout.names
    actual = STOperator.from_statistics(loaded).apply(data, norm="ref")
    expected = operator.apply(data, norm="ref")
    for family in expected._layout.names:
        np.testing.assert_array_equal(
            np.asarray(actual.full_grid(family)), np.asarray(expected.full_grid(family))
        )


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"Jmin_ST": 1, "scale_order": "strict"}, id="Jmin_ST-strict"),
        pytest.param({"Jmin_ST": 1, "compute_S4": False}, id="Jmin_ST-without-S4"),
    ],
)
@pytest.mark.parametrize("entry", ["maps", "stats"])
def test_the_syntheses_carry_the_options(
    backend: Backend, entry: str, options: dict[str, Any]
) -> None:
    """``synthesize_from_maps`` takes ``Jmin_ST``, ``scale_order`` and ``compute_S4`` from
    ``st_kwargs``, and ``synthesize_from_stats`` from the statistics; both give them to their
    operators and record them in the manifest. Without S4, the loss has no S4 term and its weight
    is unused. Two iterations on 16 x 16 pixels, J = 3, without the spectrum. On a backend
    without L-BFGS (JAX before LF1), the error of a synthesis instead."""
    maps = np.random.default_rng(0).standard_normal((1, 1, 16, 16))
    data = Data2D(maps, pbc=True)

    def run() -> Any:
        if entry == "maps":
            return estel.synthesize_from_maps(
                data, compute_PS=False, st_kwargs={"J": 3, **options}, max_iter=2
            )
        operator = STOperator(data, 3, compute_PS=False, **options)
        return estel.synthesize_from_stats(operator.apply(data), n_batch=1, max_iter=2)

    if "lbfgs" in getattr(backend, "not_provided", frozenset()):
        with pytest.raises(NotImplementedError, match="torch backend"):
            run()
        return
    result = run()
    assert {key: result.manifest[key] for key in options} == options
    assert ("S4" in result.manifest["weights"]) == options.get("compute_S4", True)
    assert np.isfinite(result.losses).all()
