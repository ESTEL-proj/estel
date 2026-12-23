"""``STOperator`` and its loop (tasks T2.4, T2.5, issues #16, #17; transfer document, Part II,
§12.6; reference, §3.1.1; maths.md M-S1 to M-S4, M-CHAN, M-MEAN, OP-3, OP-27, OP-30).

Values are compared with STL in ``tests/parity/test_scattering.py``, in float64. These tests run
on the run's backend and dtype, and check what parity does not: the full-grid shapes and dtypes
and the NaN of absent coefficients, that missing values are never read, that the computation is
pure and batch elements independent, that gradients are finite to second order with missing
values, and the errors of the constructor and of ``apply``. The statistics are read through
``STStatistics.full_grid``; the normalisation and the reductions are tested in
``tests/statistics/``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import estel
from estel import (
    Data,
    Data1D,
    Data2D,
    DataTensorProd,
    STOperator,
    STOperatorTensorProd,
    STStatistics,
    _config,
)
from estel._spec import cartesian as spec
from estel.backend import _registry
from estel.backend._protocol import Backend, DType
from estel.scattering._plan import STPlanSingleDomain, channel_pairs
from estel.scattering._zero_terms import InternalInconsistencyWarning
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-S1", "M-S2", "M-S3", "M-S4", "M-CHAN", "M-MEAN")
FAMILIES = ("S1", "S2", "S3", "S4")


@pytest.fixture(autouse=True)
def _run_dtype(monkeypatch: pytest.MonkeyPatch, dtype: str) -> None:
    """Data and operators in the run's dtype."""
    monkeypatch.setattr(_config, "_dtype", dtype)


def _field(shape: tuple[int, ...], seed: int = 0) -> NDArray[np.float64]:
    field: NDArray[np.float64] = np.random.default_rng(seed).standard_normal(shape) + 0.2
    return field


def _hole(n: int, ndim: int) -> NDArray[np.bool_]:
    mask = np.zeros((n,) * ndim, dtype=bool)
    mask[(slice(n // 4, n // 4 + 3),) * ndim] = True
    return mask


def _operator(data: Data, J: int | None, **kwargs: Any) -> STOperator:  # noqa: N803
    """An operator without standardisation, applied below with ``norm="none"``."""
    options: dict[str, Any] = {
        "standardize": False,
        "compute_PS": False if data.ndim == 2 else None,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, OP-13: tested with the plan
        return STOperator(data, J, **{**options, **kwargs})


def _numpy(stats: STStatistics) -> dict[str, NDArray[Any]]:
    """Every family as NumPy, and the moments removed by ``standardize`` when there are some."""
    out = {f: np.asarray(stats.full_grid(f)) for f in ("mean", "var", *FAMILIES)}
    if stats._standardization is not None:
        mean, std = stats._standardization
        out = {**out, "mean_pre_std": np.asarray(mean), "std_pre_std": np.asarray(std)}
    return out


# ---------------------------------------------------------------------- shapes, dtypes, NaN


@pytest.mark.dtype
@pytest.mark.parametrize(("cls", "n", "L"), [(Data2D, 16, 4), (Data1D, 32, 1), (Data1D, 32, 2)])
def test_full_grids_have_stls_shapes_dtypes_and_nan(
    cls: type[Data2D] | type[Data1D],
    n: int,
    L: int,  # noqa: N803 (maths.md notation)
    dtype: str,
) -> None:
    J, nb, nc = 3, 2, 2  # noqa: N806
    data = cls(_field((nb, nc) + (n,) * cls.ndim), pbc=True)
    values = _numpy(_operator(data, J, L=L).apply(data, norm="none"))
    complex_dtype = {"float32": np.complex64, "float64": np.complex128}[dtype]
    assert values["mean"].shape == values["var"].shape == (nb, nc)
    assert values["mean"].dtype == values["var"].dtype == np.dtype(dtype)
    n_scales = J + 1  # STL's, and the low-pass scale J, at the orientation 0 alone (M-LOWPASS)
    shapes = {
        "S1": (nb, nc, nc, *(n_scales,) * 1, L),
        "S2": (nb, nc, nc, *(n_scales,) * 1, L),
        "S3": (nb, nc, nc, *(n_scales,) * 2, L, L),
        "S4": (nb, nc, nc, *(n_scales,) * 3, L, L, L),
    }

    def check(grid: NDArray[Any], scales: tuple[int, ...], computed: bool) -> None:
        """Finite at the orientations of ``scales`` where computed, NaN elsewhere."""
        valid = np.zeros(grid.shape, dtype=bool)
        if computed:
            valid[(..., *(slice(None) if j < J else 0 for j in scales))] = True
        np.testing.assert_array_equal(np.isfinite(grid), valid, str(scales))
        assert np.isnan(grid[~valid]).all()

    for family, shape in shapes.items():
        assert values[family].shape == shape, family
        assert values[family].dtype == complex_dtype, family
    # M-CHAN: (c2, c1) of S1 and S2 is NaN, both orders of S3 and S4 are computed.
    for family in ("S1", "S2"):
        assert np.isnan(values[family][:, 1, 0]).all()
        for j in range(n_scales):
            check(values[family][:, [0, 0, 1], [0, 1, 1], j], (j,), True)
        # The auto terms are real, stored complex.
        auto = values[family][:, [0, 1], [0, 1]]
        np.testing.assert_array_equal(auto[np.isfinite(auto)].imag, 0.0)
    for j2, j3 in np.ndindex(n_scales, n_scales):
        check(values["S3"][:, :, :, j2, j3], (j2, j3), j2 <= j3)
    for j1, j2, j3 in np.ndindex(n_scales, n_scales, n_scales):
        check(values["S4"][:, :, :, j1, j2, j3], (j1, j2, j3), j1 <= j2 <= j3)


def _open_masked_2d() -> Data2D:
    mask = np.zeros((32, 32), dtype=bool)
    mask[14:17, 14:18] = True
    return Data2D(_field((32, 32)), mask=mask, pbc=False)


@pytest.mark.parametrize(
    ("message", "data", "J"),
    [
        ("have no pixel left", _open_masked_2d, 3),
        ("have no pixel left", lambda: Data1D(_field((16,)), pbc=False), 4),
    ],
    ids=["OP-3-mask", "OP-3-crop"],
)
def test_warnings_of_the_plan_point_at_the_line_that_builds_the_operator(
    message: str,
    data: Callable[[], Data],
    J: int,  # noqa: N803 (maths.md notation)
) -> None:
    """The warning of the empty means (OP-3), left by a mask or by a crop too large for the grid
    (M-CROP, never reduced), given while the plan is built, points at the user's line, not
    inside ESTEL."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("error", InternalInconsistencyWarning)  # still an error here
        STOperator(data(), J, compute_PS=False)
    assert any(message in str(w.message) for w in caught), message
    assert all(w.filename == __file__ for w in caught), [(w.filename, w.lineno) for w in caught]


def test_empty_means_are_nan_and_the_rest_finite() -> None:
    """The means with no valid pixel (OP-3) are NaN in the full grid, without being computed;
    every other coefficient within the index sets is finite."""
    n = 64
    mask = np.zeros((n, n), dtype=bool)
    mask[30:33, 30:34] = True
    data = Data2D(_field((n, n)), mask=mask, pbc=False)
    operator = _operator(data, 4)
    plan = operator.plan
    assert isinstance(plan, STPlanSingleDomain)
    assert plan.empty_s3_pairs
    assert plan.empty_s4_triples
    values = _numpy(operator.apply(data, norm="none"))
    for family, sets, empty in (
        ("S3", plan.s3_pairs, plan.empty_s3_pairs),
        ("S4", plan.s4_triples, plan.empty_s4_triples),
    ):
        for scales in sets:
            # At the low-pass scale J = 4, the orientation 0 alone (M-LOWPASS).
            orientations = tuple(slice(None) if j < 4 else 0 for j in scales)
            found = values[family][(0, 0, 0, *scales, *orientations)]
            assert (np.isnan if scales in empty else np.isfinite)(found).all(), scales


def test_custom_cross_matrix(dtype: str) -> None:
    """A channel without auto statistics but in a cross pair (OP-30); entries below the
    diagonal are ignored, as in STL."""
    matrix = np.array([[True, False, True], [True, False, True], [True, True, True]])
    data = Data2D(_field((1, 3, 16, 16)), pbc=True)
    values = _numpy(_operator(data, 2, cross_matrix=matrix).apply(data, norm="none"))
    computed_s1 = ~np.isnan(values["S1"][0, :, :, 0, 0])
    np.testing.assert_array_equal(
        computed_s1, np.triu(matrix) & ~np.eye(3, dtype=bool) | np.diag([1, 0, 1]).astype(bool)
    )
    computed_s3 = ~np.isnan(values["S3"][0, :, :, 0, 0, 0, 0])
    upper = np.triu(matrix)
    np.testing.assert_array_equal(computed_s3, upper | upper.T)


def test_channel_pairs_follow_stls_order() -> None:
    pairs = channel_pairs(np.array([[True, True, False], [False, False, True], [True, True, True]]))
    assert pairs.auto == (0, 2)
    assert pairs.cross == ((0, 1), (1, 2))
    assert pairs.ordered == ((0, 0), (0, 1), (1, 0), (1, 2), (2, 1), (2, 2))


# ---------------------------------------------------------------------- missing values, purity


@pytest.mark.parametrize(("cls", "n"), [(Data2D, 32), (Data1D, 64)])
@pytest.mark.parametrize("pbc", [True, False])
def test_missing_values_are_never_read(cls: type[Data2D] | type[Data1D], n: int, pbc: bool) -> None:
    """NaN, 0 or a huge value at the missing pixels give the same statistics (OP-27)."""
    mask = _hole(n, cls.ndim)
    field = _field((2, 2) + (n,) * cls.ndim)
    operator = _operator(cls(field, mask=mask, pbc=pbc), 3, standardize=True)
    results = [
        _numpy(operator.apply(cls(np.where(mask, fill, field), mask=mask, pbc=pbc), norm="none"))
        for fill in (np.nan, 0.0, 1e30)
    ]
    for other in results[1:]:
        for key, value in results[0].items():
            np.testing.assert_array_equal(other[key], value, err_msg=key)
    assert all(
        np.isfinite(results[0][k]).all() for k in ("mean", "var", "mean_pre_std", "std_pre_std")
    )


def test_apply_is_pure_and_batch_elements_are_independent(backend: Backend, dtype: str) -> None:
    field = _field((3, 2, 16, 16))
    data = Data2D(field, pbc=False)
    before = backend.to_numpy(data.array).copy()
    operator = _operator(data, 3)
    first = _numpy(operator.apply(data, norm="none"))
    np.testing.assert_array_equal(backend.to_numpy(data.array), before)
    again = _numpy(operator.apply(data, norm="none"))
    single = _numpy(operator.apply(data[1], norm="none"))
    rtol = 1e-5 if dtype == "float32" else 1e-12
    for key, value in first.items():
        np.testing.assert_array_equal(again[key], value, err_msg=key)
        np.testing.assert_allclose(single[key][0], value[1], rtol=rtol, atol=rtol, err_msg=key)


@pytest.mark.dtype
@pytest.mark.parametrize("cls", [Data2D, Data1D])
def test_the_default_path_equals_the_oracle(cls: type[Data2D] | type[Data1D], dtype: str) -> None:
    """The default path, ``STOperator(data, J)``: ``standardize=True`` (OP-120) and, on 2D data,
    the power spectrum (task T4.1), against the oracle with the same defaults (M-ORDER, M-STD,
    M-PS-2D), in both dtypes: every family, ``PS`` included, and the moments removed,
    ``mean_pre_std`` and ``std_pre_std``. Tolerances of reference, §5.2 (``tests/_tolerances.py``),
    ``atol`` relative to the largest value. ``mean``, zero in theory, is a sum of values that
    cancel: its rounding is relative to the largest standardised value it averages, so its
    ``atol`` is the ``atol`` of §5.2 times that value."""
    field = 3.0 + 2.0 * _field((1, 2) + (32,) * cls.ndim)
    data = cls(field, pbc=True)
    operator = STOperator(data, 2)
    assert operator.standardize
    stats = operator.apply(data, norm="none")
    values = _numpy(stats)
    ps = cls is Data2D
    if ps:
        values["PS"] = np.asarray(stats.full_grid("PS"))
    assert ("PS" in stats._layout.names) is ps
    L = 4 if ps else 1  # noqa: N806 (maths.md notation): the default L (M-DEF)
    assert operator.L == L
    oracle = spec.spec_apply(field, cls.ndim, True, None, 2, L, norm="none", compute_PS=ps)
    rtol, atol = ROUNDING[dtype]
    axes = tuple(range(2, field.ndim))
    standardised = (field - field.mean(axis=axes, keepdims=True)) / field.std(
        axis=axes, keepdims=True
    )
    mean_atol = atol * float(np.abs(standardised).max())
    np.testing.assert_allclose(values.pop("mean"), oracle["mean"], rtol=rtol, atol=mean_atol)
    for key, value in values.items():
        expected = np.asarray(oracle[key])
        scale = float(np.nanmax(np.abs(expected)))
        np.testing.assert_allclose(value, expected, rtol=rtol, atol=atol * scale, err_msg=key)


def test_a_constant_map_has_nan_statistics_when_standardized() -> None:
    """A map of zero variance, standardised (by default), has NaN statistics in every family, as
    the oracle and STL, with no special case (M-STD, OP-120): the safe modulus keeps a NaN field
    NaN (reference, §3.2.3, rule 3). The oracle reads a NaN field as missing pixels and has no
    spectrum of it: PS is checked in ESTEL alone."""
    field = np.full((1, 2, 16, 16), 3.0)
    data = Data2D(field, pbc=True)
    stats = STOperator(data, 2).apply(data, norm="none")
    with np.errstate(invalid="ignore"):  # the oracle divides 0 by 0, as STL
        oracle = spec.spec_apply(field, 2, True, None, 2, 4, norm="none")
    for family in ("mean", "var", *FAMILIES):
        assert np.isnan(oracle[family]).all(), family
        assert np.isnan(np.asarray(stats.full_grid(family))).all(), family
    assert np.isnan(np.asarray(stats.full_grid("PS"))).all()


def test_standardize_returns_the_moments_removed(dtype: str) -> None:
    field = 5.0 + 2.0 * _field((2, 1, 32, 32))
    data = Data2D(field, pbc=True)
    values = _numpy(_operator(data, 2, standardize=True).apply(data, norm="none"))
    rtol = 1e-5 if dtype == "float32" else 1e-12
    np.testing.assert_allclose(values["mean_pre_std"], field.mean(axis=(-2, -1)), rtol=rtol)
    np.testing.assert_allclose(values["std_pre_std"], field.std(axis=(-2, -1)), rtol=rtol)
    np.testing.assert_allclose(values["var"], 1.0, rtol=10 * rtol)
    np.testing.assert_allclose(values["mean"], 0.0, atol=10 * rtol)
    assert "mean_pre_std" not in _numpy(_operator(data, 2).apply(data, norm="none"))


# ---------------------------------------------------------------------- differentiation


@pytest.mark.slow
@pytest.mark.parametrize(("cls", "n"), [(Data2D, 16), (Data1D, 32)])
def test_gradients_are_finite_with_missing_values(
    cls: type[Data2D] | type[Data1D], n: int, backend: Backend, dtype: DType
) -> None:
    """First and second order through the whole loop, with exact zeros (the missing pixels,
    filled with 0) and NaN in the input there (reference, §3.2.3): finite, and zero at the missing
    pixels. Gradient values are checked in T2.7.

    Slow: a Hessian-vector product through the whole scattering loop (second order)."""
    mask = _hole(n, cls.ndim)
    field = np.where(mask, np.nan, _field((1, 1) + (n,) * cls.ndim))
    data = cls(field, mask=mask, pbc=False)
    operator = _operator(data, 2)
    xp = backend.xp

    def loss(array: Any) -> Any:
        stats = operator.apply(data.with_array(array), norm="none")
        total = xp.sum(stats.full_grid("var"))
        for family in FAMILIES:
            pairs = backend.complex_to_real_pairs(stats.full_grid(family))
            total = total + xp.sum(xp.where(xp.isnan(pairs), xp.zeros_like(pairs), pairs) ** 2)
        return total

    _, grad = backend.value_and_grad(loss)(data.array)
    grad = backend.to_numpy(grad)
    assert np.isfinite(grad).all()
    np.testing.assert_array_equal(grad[..., mask], 0.0)
    direction = backend.asarray(np.where(mask, 0.0, 1.0) * np.ones(data.shape), dtype)
    hessian_v = backend.to_numpy(backend.hvp(loss, data.array, direction))
    assert np.isfinite(hessian_v).all()
    np.testing.assert_array_equal(hessian_v[..., mask], 0.0)


# ---------------------------------------------------------------------- errors


def _built() -> STOperator:
    return _operator(Data2D(_field((16, 16)), pbc=True), 2)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (
            lambda: STOperator(_field((16, 16)), 2),  # type: ignore[arg-type]
            "STOperator takes a Data object",
        ),
        (
            lambda: STOperator.from_statistics(_field((4,))),  # type: ignore[arg-type]
            "STOperator.from_statistics takes",
        ),
        (
            lambda: STOperatorTensorProd.from_statistics(_field((4,))),  # type: ignore[arg-type]
            "STOperatorTensorProd.from_statistics takes",
        ),
        (
            lambda: estel.functional.scattering(
                Data2D(_field((16, 16)), pbc=True),
                _built().filters,  # type: ignore[arg-type]
                _built().plan,  # type: ignore[arg-type]
            ),
            "the plan and the filters of a scattering operator",
        ),
    ],
    ids=["constructor", "from_statistics", "from_statistics tensor product", "functional"],
)
def test_what_is_not_data_plan_or_statistics_is_refused(
    call: Callable[[], Any], message: str
) -> None:
    """Each entry point says what it takes when given something else: the constructor a Data
    object, ``from_statistics`` statistics, ``functional.scattering`` the plan and the filters of
    an operator, here swapped."""
    with pytest.raises(TypeError, match=message):
        call()


_SHORT = r"with pbc(\[\d\])?=True needs every axis of .* to hold at least {} pixels"


@pytest.mark.maths("M-DATA-2D", "M-DOWN", "M-LP")
@pytest.mark.parametrize(
    ("geometry", "sizes", "J", "pbc", "refused"),
    [
        ("1D", (6,), 2, True, None),
        ("1D", (4,), 2, True, _SHORT.format(6) + r".*Use J ≤ 1, or larger data"),
        ("1D", (4,), 3, True, _SHORT.format(12) + r".*Use J ≤ 1, or larger data"),
        ("1D", (4,), 3, False, r"no S1 and S2 coefficient can be computed.*OP-3"),
        ("1D", (8,), 4, True, _SHORT.format(24) + r".*Use J ≤ 2, or larger data"),
        ("1D", (8,), 4, False, None),
        ("2D", (12, 12), 3, True, None),
        ("2D", (8, 8), 3, True, _SHORT.format(12) + r".*Use J ≤ 2, or larger data"),
        ("2D", (12, 8), 3, True, _SHORT.format(12) + r".*Use J ≤ 2, or larger data"),
        ("1D+2D", (4, 32, 32), [2, 3], True, r"J\[0\]=2 .*Use J\[0\] ≤ 1, or larger data"),
        ("1D+2D", (4, 32, 32), [3, 3], True, r"J\[0\]=3 .*Use J\[0\] ≤ 1, or larger data"),
        ("1D+2D", (8, 8, 8), [3, 2], True, _SHORT.format(12) + r", but its shape is \(8,\)"),
        ("1D+2D", (12, 8, 8), [3, 2], True, None),
        ("1D+2D", (16, 8, 8), [2, 3], True, r"J\[1\]=3 with pbc\[1\]=True .* block 1"),
        ("1D+2D", (2, 8, 8), [2, 1], True, r"J\[0\]=2 .*Use larger data"),
    ],
    ids=lambda value: str(value).replace(" ", ""),
)
def test_a_periodic_axis_too_short_for_j_is_refused_when_built(
    geometry: str,
    sizes: tuple[int, ...],
    J: Any,  # noqa: N803
    pbc: bool,
    refused: str | None,
) -> None:
    """A periodic axis of 1D and 2D data, and of every block of a tensor product, needs more
    than 2^J pixels, so 3 · 2^(J-1), for the low-pass filter (LF6; maths.md M-DATA-2D, "Size";
    M-LP; issue #373): a shorter one is refused when the operator is built, with the largest J
    that fits; the configurations that fit, and an open axis shorter than 2^J (8 pixels
    at J = 4, its coarsest means empty, OP-3), are built and applied. An open axis of 4 pixels
    at J = 3 is refused for another reason: the crop of M-CROP, 2 pixels at each end for S1 and
    S2, is never reduced, so that no S1 is left (M-MEAN, OP-3)."""
    field = _field((1, 1, *sizes))

    def build() -> tuple[Any, Any]:
        if geometry == "1D+2D":
            data = DataTensorProd(field, [Data1D, Data2D], pbc=[pbc, pbc])
            with warnings.catch_warnings():
                # OP-3: the means that the crop leaves without pixels on these small blocks.
                warnings.filterwarnings(
                    "ignore", r".*mean\(s\) have (no|a single) pixel left", UserWarning
                )
                return data, STOperatorTensorProd(data, J, standardize=False)
        single = (Data1D if geometry == "1D" else Data2D)(field, pbc=pbc)
        return single, _operator(single, J)

    if refused is not None:
        with pytest.raises(ValueError, match=refused):
            build()
        return
    data, operator = build()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, OP-13
        operator.apply(data)


@pytest.mark.parametrize(
    "option", [{"norm": "self"}, {"ref_batch_mean": True}], ids=["norm", "ref_batch_mean"]
)
def test_the_normalisation_is_chosen_at_apply(option: dict[str, Any]) -> None:
    """``norm`` and ``ref_batch_mean`` are arguments of ``apply``, not of the constructor (task
    T2.19); the errors of ``apply`` are tested with the valid cases, in
    ``tests/statistics/test_statistics.py``."""
    data = Data2D(_field((16, 16)), pbc=True)
    with pytest.raises(TypeError, match="unexpected keyword"):
        STOperator(data, 2, compute_PS=False, **option)
    assert "norm" not in repr(_operator(data, 2))


def test_compute_ps() -> None:
    """The spectrum is computed by default on 2D data (task T4.1), and refused on 1D data
    (LF23)."""
    data = Data2D(_field((16, 16)), pbc=True)
    stats = STOperator(data, 2).apply(data, norm="none")
    assert stats._layout.names[-1] == "PS"
    plain = STOperator(data, 2, compute_PS=False).apply(data, norm="none")
    assert "PS" not in plain._layout.names
    with pytest.raises(ValueError, match="LF23"):
        STOperator(Data1D(_field((32,)), pbc=True), 2, compute_PS=True)
    STOperator(Data1D(_field((32,)), pbc=True), 2, compute_PS=False)


@pytest.mark.parametrize("cls", [Data2D, Data1D])
@pytest.mark.parametrize(
    "option",
    [{"n_bins": 5}, {"Jmin": 1}, {"spectrum_method": "fft"}],
    ids=["n_bins", "Jmin", "spectrum_method"],
)
def test_the_options_of_the_spectrum_need_the_spectrum(
    cls: type[Data2D] | type[Data1D], option: dict[str, Any]
) -> None:
    """The options of the spectrum act only with it (decisions on #148): refused without it, on
    2D data with ``compute_PS=False``, on 1D data, which have none, by default."""
    data = cls(_field((16,) * cls.ndim), pbc=True)
    without: dict[str, Any] = {"compute_PS": False} if cls is Data2D else {}
    with pytest.raises(ValueError, match=r"act only on the power spectrum"):
        STOperator(data, 2, **without, **option)


def test_building_asks_the_backend_for_full_precision(
    monkeypatch: pytest.MonkeyPatch, dtype: str
) -> None:
    """An operator asks its backend for the full precision of its device and dtype when it is
    built: TF32 off for float32 on CUDA (``tests/backend/test_torch.py``)."""
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(_registry, "ensure_full_precision", lambda *args: calls.append(args))
    data = Data1D(_field((32,)), pbc=True)
    operator = _operator(data, 2)
    assert calls == [(data.backend, operator._device, dtype)]


def test_defaults_follow_m_def() -> None:
    operator = _operator(Data2D(_field((32, 64)), pbc=True), None)
    assert (operator.J, operator.L) == (3, 4)
    operator = _operator(Data1D(_field((64,)), pbc=True), None)
    assert (operator.J, operator.L) == (4, 1)
    with pytest.raises(ValueError, match="default J"):
        _operator(Data1D(_field((4,)), pbc=True), None)
    with pytest.raises(ValueError, match="L = 2"):
        _operator(Data1D(_field((32,)), pbc=True), 2, L=3)


@pytest.mark.parametrize(
    "other",
    [
        lambda: Data2D(_field((2, 16, 16)), pbc=False),
        lambda: Data2D(_field((2, 32, 32)), pbc=True),
        lambda: Data2D(_field((2, 16, 16)), mask=_hole(16, 2), pbc=True),
        lambda: Data1D(_field((2, 16)), pbc=True, leading_axis="channel"),
    ],
    ids=["pbc", "size", "mask", "geometry"],
)
def test_apply_refuses_data_of_another_plan(other: Callable[[], Data]) -> None:
    """Data whose plan differs from the operator's (periodicity, size, mask, geometry) are
    refused by ``apply``, which says to build a new operator."""
    operator = _operator(Data2D(_field((2, 16, 16)), pbc=True), 2)
    with pytest.raises(ValueError, match="build a new STOperator"):
        operator.apply(other(), norm="none")


@pytest.mark.maths("M-DATA-1D")
@pytest.mark.parametrize(
    ("leading_axis", "full"), [("batch", (4, 1, 32)), ("channel", (1, 4, 32)), (None, (1, 4, 32))]
)
def test_a_2d_array_of_1d_data_has_the_statistics_of_the_axis_it_names(
    leading_axis: str | None, full: tuple[int, ...]
) -> None:
    """M-DATA-1D, OP-29 (LF55): a ``(4, 32)`` array read as batch has the statistics of the
    ``(4, 1, 32)`` array, read as channels those of ``(1, 4, 32)``; without the keyword, those of
    the channels, as in 1.0.0, with a warning."""
    field = _field((4, 32))
    if leading_axis is None:
        with pytest.warns(UserWarning, match="leading_axis"):
            data = Data1D(field, pbc=True)
    else:
        data = Data1D(field, pbc=True, leading_axis=leading_axis)
    named = Data1D(field.reshape(full), pbc=True)
    got = _numpy(_operator(data, 2).apply(data, norm="none"))
    expected = _numpy(_operator(named, 2).apply(named, norm="none"))
    for name, values in expected.items():
        np.testing.assert_array_equal(got[name], values, name)


@pytest.mark.parametrize("entry", ["apply", "functional"])
def test_doubly_wrong_data_raise_the_error_of_the_normalisation_first(entry: str) -> None:
    """The data are checked once per call, after the normalisation, through ``apply`` as
    through ``functional.scattering``: data of another plan with an invalid ``norm`` raise the
    error of ``norm`` on both paths."""
    operator = _operator(Data2D(_field((16, 16)), pbc=True), 2)
    other = Data2D(_field((32, 32)), pbc=True)
    call: Callable[[], Any] = (
        (lambda: operator.apply(other, norm="bad"))
        if entry == "apply"
        else (
            lambda: estel.functional.scattering(other, operator.plan, operator.filters, norm="bad")
        )
    )
    with pytest.raises(ValueError, match="norm='bad': pass one of"):
        call()


def test_apply_refuses_other_data(dtype: str) -> None:
    data = Data2D(_field((2, 16, 16)), pbc=True)
    operator = _operator(data, 2)
    with pytest.raises(TypeError, match="Data object"):
        operator.apply(_field((2, 16, 16)), norm="none")  # type: ignore[arg-type]
    other_dtype = "float64" if dtype == "float32" else "float32"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_config, "_dtype", other_dtype)
        mismatched = Data2D(_field((2, 16, 16)), pbc=True)
    with pytest.raises(TypeError, match="set_default_dtype"):
        operator.apply(mismatched, norm="none")


def test_cross_matrix_errors() -> None:
    data = Data2D(_field((3, 16, 16)), pbc=True)
    with pytest.raises(ValueError, match="OP-30"):
        _operator(data, 2, cross_matrix=np.diag([True, False, True]))
    with pytest.raises(TypeError, match="boolean"):
        _operator(data, 2, cross_matrix=np.ones((3, 3)))
    with pytest.raises(ValueError, match="channel"):
        _operator(data, 2, cross_matrix=np.ones((2, 2), dtype=bool))
    operator = _operator(data, 2, cross_matrix=np.ones((3, 3), dtype=bool))
    with pytest.raises(ValueError, match="channel"):
        operator.apply(Data2D(_field((2, 16, 16)), pbc=True), norm="none")
    # The number of channels is fixed at construction, with the default matrix too (issue #17).
    with pytest.raises(ValueError, match="fixed at construction"):
        _operator(data, 2).apply(Data2D(_field((2, 16, 16)), pbc=True), norm="none")
    with pytest.raises(TypeError, match="standardize"):
        _operator(data, 2, standardize=1)
