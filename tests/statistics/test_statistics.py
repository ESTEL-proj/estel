"""``STStatistics``: selection, flattening, reductions, normalisation references, storage and
pytrees (task T2.5, issue #17; transfer document, Part II, §12.7; maths.md M-NORM, M-RED-ISO,
M-RED-ANG, M-RED-SCALE, M-FLAT, OP-3, OP-30, OP-37).

Values are compared with STL in ``tests/parity/test_statistics.py``, in float64. These tests run
on the run's backend and dtype, and check what parity does not: that the static layout predicts
every NaN, the semantics of ``select`` and ``to_vector(mask_st)``, the errors of ``reduce``,
the life of the reference in the operator, the gradients through it, the round trip through
``estel.io``, and the pytree registration.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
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
    STOperatorTensorProd,
    STStatistics,
    _config,
)
from estel._spec import cartesian as spec_cartesian
from estel.backend._protocol import Backend, DType
from estel.io import _schema
from estel.scattering._plan import STPlanSingleDomain
from tests._backends import backend_name
from tests._statistics import present, statistics_of

pytestmark = pytest.mark.maths("M-NORM", "M-RED-ISO", "M-RED-ANG", "M-RED-SCALE", "M-FLAT")
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")
jax_only = pytest.mark.skipif(backend_name() != "jax", reason="names JAX's tree utilities")
torch_only = pytest.mark.skipif(backend_name() != "torch", reason="names PyTorch's pytrees")


@pytest.fixture(autouse=True)
def _run_dtype(monkeypatch: pytest.MonkeyPatch, dtype: str) -> None:
    """Data and operators in the run's dtype."""
    monkeypatch.setattr(_config, "_dtype", dtype)


def _field(shape: tuple[int, ...], seed: int = 0) -> NDArray[np.float64]:
    field: NDArray[np.float64] = np.random.default_rng(seed).standard_normal(shape) + 0.2
    return field


def _operator(data: Data, J: int, **kwargs: Any) -> STOperator:  # noqa: N803
    options: dict[str, Any] = {"compute_PS": False}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, OP-13
        return STOperator(data, J, **{**options, **kwargs})


def _masked_2d(nb: int = 2, nc: int = 2, seed: int = 0) -> Data2D:
    """Open 2D data with a hole that leaves some means empty at J = 4 (OP-3)."""
    mask = np.zeros((64, 64), dtype=bool)
    mask[30:33, 30:34] = True
    return Data2D(_field((nb, nc, 64, 64), seed), mask=mask, pbc=False)


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(x)


def _tol(dtype: str) -> float:
    return 1e-5 if dtype == "float32" else 1e-12


def _check_layout(stats: STStatistics) -> None:
    """The static layout predicts every NaN of every family, on every batch element."""
    for grid in stats._grids:
        values = _numpy(stats.full_grid(grid.name))
        assert values.shape[1:] == grid.shape, grid.name
        expected = np.broadcast_to(~present(grid), values.shape)
        np.testing.assert_array_equal(np.isnan(values), expected, err_msg=grid.name)


# ---------------------------------------------------------------------- static layout


def test_layout_predicts_every_nan() -> None:
    """Structural NaN, empty means (OP-3), a channel without auto statistics (OP-30), which only
    ``norm="none"`` computes, missing scales of scale_cosine: all static, through every
    operation."""
    data = _masked_2d(nc=3)
    cross_only = np.array([[True, False, True], [False, False, True], [False, False, True]])
    every_auto = cross_only | np.eye(3, dtype=bool)
    for matrix, norm in ((cross_only, "none"), (every_auto, "self")):
        stats = _operator(data, 4, cross_matrix=matrix).apply(data, norm=norm)
        assert isinstance(stats._plan, STPlanSingleDomain)
        assert stats._plan.empty_s3_pairs
        for reduced in (
            stats,
            stats.reduce(iso=True),
            stats.reduce(angular_fourier=True, angular_harmonics=2),
            stats.reduce(iso=True, angular_fourier=True, angular_harmonics=3),
            stats.reduce(iso=True, scale_cosine=True, scale_harmonics=3, dj=3),
            stats.reduce(iso=True, angular_fourier=True, scale_cosine=True),
            stats.select(j3=[1, 3]),
            stats.select("S4", channel=(0, 2), l1=1),
            # Lists of orientations that move, repeat or leave out the 0 of the low-pass scale.
            stats.select("S3", l2=[2, 0, 0], l3=slice(None, None, -1)),
            stats.select("S1", j=4, l=[3, 0]),
        ):
            _check_layout(reduced)
        # The cross S1 of channel 1 exist in both: raw, and normalised by its own scale.
        s1 = stats._grids[2]
        assert s1.name == "S1"
        assert present(s1)[1, 2, :4].all()
        assert present(s1)[0, 2, :4].all()
        np.testing.assert_array_equal(present(s1)[1, 2, 4], [True, False, False, False])


# ---------------------------------------------------------------------- full_grid and select


def test_full_grid_shapes_and_unknown_family() -> None:
    data = Data1D(_field((2, 2, 64)), pbc=True)
    stats = _operator(data, 3, L=2).apply(data)
    shapes = {
        "mean": (2, 2),
        "var": (2, 2),
        "S1": (2, 2, 2, 4, 2),  # the three wavelet scales and the low-pass scale (M-LOWPASS)
        "S2": (2, 2, 2, 4, 2),
        "S3": (2, 2, 2, 4, 4, 2, 2),
        "S4": (2, 2, 2, 4, 4, 4, 2, 2, 2),
    }
    for family, shape in shapes.items():
        assert tuple(stats.full_grid(family).shape) == shape
    with pytest.raises(ValueError, match="hold mean, var, S1, S2, S3, S4"):
        stats.full_grid("PS")


def test_select_restricts_along_named_axes() -> None:
    data = Data2D(_field((2, 3, 32, 32)), pbc=True)
    stats = _operator(data, 3).apply(data)
    full = {f: _numpy(stats.full_grid(f)) for f in FAMILIES}

    by_scale = stats.select(j3=2)  # S3 and S4 only, the axis dropped
    assert [g.name for g in by_scale._grids] == ["S3", "S4"]
    np.testing.assert_array_equal(_numpy(by_scale.full_grid("S3")), full["S3"][:, :, :, :, 2])
    np.testing.assert_array_equal(_numpy(by_scale.full_grid("S4")), full["S4"][:, :, :, :, :, 2])
    assert by_scale._grids[0].axes == ("c1", "c2", "j2", "l2", "l3")

    kept = stats.select("S1", j=[2, 0], l=slice(1, 3))  # sequences and slices keep the axis
    np.testing.assert_array_equal(
        _numpy(kept.full_grid("S1")), full["S1"][:, :, :, [2, 0]][..., 1:3]
    )
    assert kept._grids[0].coords[2:] == ((2, 0), (1, 2))

    pair = stats.select(channel=(0, 2))  # c1, c2: mean and var are left out
    assert [g.name for g in pair._grids] == ["S1", "S2", "S3", "S4"]
    np.testing.assert_array_equal(_numpy(pair.full_grid("S2")), full["S2"][:, 0, 2])

    moments = stats.select(("mean", "var"), c=1)
    np.testing.assert_array_equal(_numpy(moments.full_grid("var")), full["var"][:, 1])

    # The result keeps every method: reductions along untouched axes, and to_vector.
    np.testing.assert_array_equal(
        _numpy(stats.select(c1=[0], c2=[2]).reduce(iso=True).full_grid("S3")),
        _numpy(stats.reduce(iso=True).select(c1=[0], c2=[2]).full_grid("S3")),
    )
    assert _numpy(pair.to_vector()).ndim == 1


def test_select_errors() -> None:
    data = Data2D(_field((1, 2, 16, 16)), pbc=True)
    stats = _operator(data, 2).apply(data)
    with pytest.raises(ValueError, match="valid axis names: c1, c2, j, l"):
        stats.select("S1", j3=0)
    with pytest.raises(
        ValueError, match=r"no selected family \(mean, var, S1, S2, S3, S4\) has an axis 'x'"
    ):
        stats.select(x=0)
    with pytest.raises(ValueError, match="no selected family has every axis"):
        stats.select(j=0, j3=0)
    with pytest.raises(ValueError, match="hold mean, var"):
        stats.select("PS")
    with pytest.raises(ValueError, match="not both"):
        stats.select(channel=(0, 1), c1=0)
    with pytest.raises(ValueError, match="pair of channels"):
        stats.select(channel=0)
    with pytest.raises(IndexError, match="3 position"):
        stats.select(j=3)  # j = 2 = J is the low-pass scale
    with pytest.raises(TypeError, match="sequence of integers"):
        stats.select(j=[[0]])
    with pytest.raises(ValueError, match="apply the reductions before selecting"):
        stats.select(l2=[0, 1]).reduce(iso=True)


# ---------------------------------------------------------------------- to_vector


def _vector_from_grids(stats: STStatistics) -> NDArray[Any]:
    """STL's ``to_flatten(flatten_complex=True)``, written with NumPy and ``isnan``."""
    parts = []
    for grid in stats._grids:
        values = _numpy(stats.full_grid(grid.name))
        if np.iscomplexobj(values):
            pairs = np.stack([values.real, values.imag], axis=-1)
            values = pairs[..., 0] if grid.name in ("S1", "S2") else pairs
        flat = values.reshape(-1)
        parts.append(flat[~np.isnan(flat)])
    return np.concatenate(parts)


def _canonical_from_grids(
    stats: STStatistics, sets: dict[str, dict[str, NDArray[Any]]], j2: int | None = None
) -> NDArray[Any]:
    """The vector of the canonical set (maths.md M-CANON, "The vector"), written with NumPy from
    the full grids and the oracle's sets ``sets``: the kept entries in the order of the grid, one
    float for an entry real by construction, two for any other; ``j2`` is the position selected
    along the axis ``j2``, when one is."""
    parts = []
    for grid in stats._grids:
        values = _numpy(stats.full_grid(grid.name))
        kept = real = np.ones(values.shape[1:], dtype=bool)
        if grid.name in sets:
            kept, real = sets[grid.name]["kept"], sets[grid.name]["real"]
            if j2 is not None:  # after the two channels, and j1 in S4
                where = (slice(None),) * {"S3": 2, "S4": 3}[grid.name] + (j2,)
                kept, real = kept[where], real[where]
        pairs = np.stack([values.real, values.imag], axis=-1)
        parts.append(pairs[np.stack([kept, kept & ~real], axis=-1) & ~np.isnan(pairs)])
    return np.concatenate(parts)


@pytest.mark.maths("M-CANON")
def test_to_vector_is_the_canonical_set_or_stls_flattening(backend: Backend) -> None:
    """``to_vector`` holds the canonical set, also after a selection along the scales; after a
    reduction it is STL's flattening (M-CANON, "The vector", "Reduced statistics")."""
    data = _masked_2d(nc=2)
    stats = _operator(data, 4).apply(data)
    reduced = stats.reduce(
        iso=True,
        angular_fourier=True,
        angular_harmonics=2,
        scale_cosine=True,
        scale_harmonics=2,
        dj=3,
    )
    sets = spec_cartesian.spec_canonical_sets_cartesian(2, 4, 4, 2)
    expected = (
        (stats, _canonical_from_grids(stats, sets)),
        (stats.select(j2=1), _canonical_from_grids(stats.select(j2=1), sets, j2=1)),
        (reduced, _vector_from_grids(reduced)),
    )
    for found, vector in expected:
        np.testing.assert_array_equal(_numpy(found.to_vector()), vector)
        assert np.isfinite(vector).all()
    # LF53: the imaginary parts of the cross S1 and S2 are not zero, and are in the vector.
    assert np.abs(_numpy(stats.full_grid("S2"))[:, 0, 1, :4].imag).max() > 0
    assert _numpy(stats.to_vector()).shape[0] < _vector_from_grids(stats).shape[0]


def test_to_vector_mask_st(backend: Backend) -> None:
    data = Data1D(_field((2, 1, 64)), pbc=True)
    stats = _operator(data, 3).apply(data)
    vector = _numpy(stats.to_vector())
    mask_st = np.arange(vector.shape[0]) % 3 == 0
    np.testing.assert_array_equal(_numpy(stats.to_vector(mask_st)), vector[mask_st])
    as_backend = backend.asarray(mask_st, "bool")
    np.testing.assert_array_equal(_numpy(stats.to_vector(as_backend)), vector[mask_st])
    with pytest.raises(ValueError, match="entries, but the vector has"):
        stats.to_vector(mask_st[:-1])
    with pytest.raises(TypeError, match="1D boolean array"):
        stats.to_vector(mask_st.astype(int))


# ---------------------------------------------------------------------- reductions


def test_reduce_errors_and_axis_names() -> None:
    """Each error of reduce says what to do instead (R-S08); the reduced axes are named."""
    data = Data2D(_field((1, 1, 16, 16)), pbc=True)
    stats = _operator(data, 2).apply(data)
    with pytest.raises(ValueError, match="no reduction selected"):
        stats.reduce()
    alone: list[tuple[dict[str, Any], str]] = [
        ({"angular_harmonics": 2}, "angular_fourier"),
        ({"iso": True, "scale_harmonics": 2}, "scale_cosine"),
        ({"iso": True, "dj": 1}, "scale_cosine"),
    ]
    for kwargs, transform in alone:
        with pytest.raises(ValueError, match=f"pass {transform}=True as well"):
            stats.reduce(**kwargs)
    with pytest.raises(ValueError, match="without iso=True"):
        stats.reduce(scale_cosine=True)
    with pytest.raises(ValueError, match=r"already reduced \(iso\); call reduce once"):
        stats.reduce(iso=True).reduce(angular_fourier=True)
    with pytest.raises(ValueError, match="between 1 and L = 4"):
        stats.reduce(angular_fourier=True, angular_harmonics=5)
    with pytest.raises(ValueError, match="between 1 and J = 2"):
        stats.reduce(iso=True, scale_cosine=True, dj=0)
    with pytest.raises(TypeError, match="True or False"):
        stats.reduce(iso=1)  # type: ignore[arg-type]
    reduced = stats.reduce(iso=True, angular_fourier=True, scale_cosine=True)
    names = {g.name: g.axes for g in reduced._grids}
    assert names["S3"] == ("c1", "c2", "k", "a", "hdl")
    assert names["S4"] == ("c1", "c2", "k", "a", "b", "hdl2", "hdl3")
    angular = stats.reduce(angular_fourier=True)
    assert {g.name: g.axes for g in angular._grids}["S3"][-2:] == ("hl2", "hl3")


@pytest.mark.parametrize("position", [1, [1]], ids=["int", "list"])
@pytest.mark.parametrize(
    ("axis", "reduction", "message"),
    [
        ("l", {"iso": True}, r"reduce\(iso=True\): S1 lacks some of its orientation axes l "),
        ("l2", {"angular_fourier": True}, r"reduce\(angular_fourier=True\): S3 lacks"),
        ("j1", {"iso": True, "scale_cosine": True}, r"reduce\(scale_cosine=True\): S4 lacks"),
    ],
    ids=["l-iso", "l2-angular_fourier", "j1-scale_cosine"],
)
def test_reduce_after_select_along_its_axes(
    position: Any, axis: str, reduction: dict[str, bool], message: str
) -> None:
    """A reduction along an axis that select restricted raises the error of reduce, whether
    the int dropped the axis or the list kept one position of it (transfer document, Part II,
    §12.7)."""
    data = Data2D(_field((1, 1, 16, 16)), pbc=True)
    stats = _operator(data, 2).apply(data)
    with pytest.raises(ValueError, match=message):
        stats.select(**{axis: position}).reduce(**reduction)


def test_iso_is_the_sum_of_m_red_iso(dtype: str) -> None:
    """iso S1 is the mean over l; iso S3 at d is (1/L) Σ_{l2} S3[.., l2, l2 + d mod L]
    (M-RED-ISO), written here with NumPy; at the low-pass scale J = 3, iso S1 is S1 at the
    orientation 0, and iso S3 the mean over the orientations of the arm, at d = 0 (M-LOWPASS)."""
    data = Data2D(_field((1, 1, 32, 32)), pbc=True)
    stats = _operator(data, 3).apply(data)
    iso = stats.reduce(iso=True)
    s1 = _numpy(stats.full_grid("S1"))
    mean = np.concatenate([s1[..., :3, :].mean(axis=-1), s1[..., 3:, 0]], axis=-1)
    np.testing.assert_allclose(
        _numpy(iso.full_grid("S1")), mean, rtol=_tol(dtype), atol=_tol(dtype)
    )
    s3 = _numpy(stats.full_grid("S3"))
    expected = np.stack(
        [np.mean([s3[..., m, (m + d) % 4] for m in range(4)], axis=0) for d in range(4)], -1
    )
    expected[..., :3, 3, 0] = s3[..., :3, 3, :, 0].mean(axis=-1)
    expected[..., 3, 3, 0] = s3[..., 3, 3, 0, 0]
    np.testing.assert_allclose(
        _numpy(iso.full_grid("S3")), expected, rtol=_tol(dtype), atol=_tol(dtype)
    )


# ---------------------------------------------------------------------- normalisation


def test_norm_self_keeps_and_replaces_the_reference(dtype: str) -> None:
    data = Data2D(_field((2, 2, 32, 32)), pbc=True)
    operator = _operator(data, 3)
    first = operator.apply(data)
    assert operator._reference is first._reference
    np.testing.assert_allclose(_numpy(first.full_grid("var")), 1.0, rtol=10 * _tol(dtype))
    s2 = _numpy(first.full_grid("S2"))
    auto = s2[:, [0, 1], [0, 1]].real  # at the low-pass scale, the orientation 0 alone
    np.testing.assert_allclose(auto[:, :, :3], 1.0, rtol=10 * _tol(dtype))
    np.testing.assert_allclose(auto[:, :, 3, 0], 1.0, rtol=10 * _tol(dtype))
    with pytest.warns(UserWarning, match="replaces the reference"):
        second = operator.apply(data.with_array(2 * data.array))
    assert operator._reference is second._reference


def test_ref_batch_mean(dtype: str) -> None:
    data = Data1D(_field((3, 1, 64)), pbc=True)
    stats = _operator(data, 3).apply(data, ref_batch_mean=True)
    reference = stats._reference
    assert reference is not None
    assert tuple(reference.var.shape) == (1, 1)
    np.testing.assert_allclose(
        _numpy(reference.var)[0],
        _numpy(_operator(data, 3).apply(data, norm="none").full_grid("var")).mean(axis=0),
        rtol=_tol(dtype),
    )
    per_element = _operator(data, 3).apply(data)._reference
    assert per_element is not None
    assert tuple(per_element.var.shape) == (3, 1)


def test_norm_ref(dtype: str) -> None:
    data = Data2D(_field((2, 2, 32, 32)), pbc=False)
    other = data.with_array(data.array * 3 + 1)
    target = _operator(data, 3).apply(data)
    loading = _operator(data, 3)
    # The target normalised by its own reference is its norm="self" statistics.
    again = loading.apply(data, ref=target, norm="ref")
    assert (again._norm, again._ref_batch_mean) == ("ref", False)
    for family in FAMILIES:
        np.testing.assert_allclose(
            _numpy(again.full_grid(family)),
            _numpy(target.full_grid(family)),
            rtol=_tol(dtype),
            atol=_tol(dtype),
            err_msg=family,
        )
    assert loading._reference is None  # norm="ref" stores nothing
    loaded = loading.apply(other, ref=target, norm="ref")
    # from_statistics: an operator holding the reference of its statistics.
    rebuilt = STOperator.from_statistics(loaded)
    np.testing.assert_array_equal(
        _numpy(rebuilt.apply(other, norm="ref").to_vector()), _numpy(loaded.to_vector())
    )
    smaller = _operator(data[0], 3).apply(data[0])  # a reference of one batch element
    loading.apply(other, ref=smaller, norm="ref")  # broadcasts
    three = Data2D(_field((3, 2, 32, 32)), pbc=False)
    with pytest.raises(ValueError, match="batch element"):
        _operator(three, 3).apply(three, ref=target, norm="ref")
    with pytest.raises(ValueError, match="same J, L and channels"):
        _operator(data, 2).apply(data, ref=target, norm="ref")


def test_one_operator_serves_every_normalisation(dtype: str) -> None:
    """One operator applied with ``norm="self"`` on a target, then ``norm="ref"`` on another
    field, gives the statistics of two operators, one per normalisation, the second given the
    target's statistics (STL's ``store_ref`` then ``load_ref``; task T2.19). ``norm="none"``
    reads and stores no reference."""
    data = Data2D(_field((2, 2, 32, 32)), pbc=False)
    other = data.with_array(data.array * 3 + 1)
    target = _operator(data, 3).apply(data)
    pair = _operator(data, 3).apply(other, ref=target, norm="ref")
    operator = _operator(data, 3)
    first = operator.apply(data)
    stored = operator._reference
    second = operator.apply(other, norm="ref")
    np.testing.assert_array_equal(_numpy(first.to_vector()), _numpy(target.to_vector()))
    np.testing.assert_array_equal(_numpy(second.to_vector()), _numpy(pair.to_vector()))
    raw = operator.apply(other, norm="none")
    assert raw._reference is None
    assert operator._reference is stored
    assert stored is not None
    expected = _numpy(raw.full_grid("var")) / _numpy(stored.var)
    np.testing.assert_allclose(_numpy(second.full_grid("var")), expected, rtol=_tol(dtype))


def _normalisation_error(case: str) -> tuple[dict[str, Any], type[Exception], str]:
    """The arguments of ``apply`` and of ``functional.scattering`` for one invalid
    normalisation (maths.md M-NORM; issue #192, decisions, point 2), the error and its
    message. A case that passes ``ref`` computes it, in one scattering pass, two for the
    statistics of ``norm="ref"``, which need a reference first."""
    data = Data2D(_field((1, 2, 32, 32)), pbc=True)

    def statistics(**options: Any) -> STStatistics:
        return _operator(data, 3).apply(data, **options)

    def loaded() -> STStatistics:
        operator = _operator(data, 3)
        operator.apply(data)  # stores the reference, read by the norm="ref" call
        return operator.apply(data, norm="ref")

    cases: dict[str, tuple[Callable[[], dict[str, Any]], type[Exception], str]] = {
        "unknown norm": (lambda: {"norm": "store_ref"}, ValueError, "'self', 'ref', 'none'"),
        "norm not a string": (lambda: {"norm": None}, ValueError, "'self', 'ref', 'none'"),
        "ref without a reference": (
            lambda: {"norm": "ref"},
            ValueError,
            'norm="ref" needs a reference',
        ),
        "ref with norm=self": (
            lambda: {"ref": statistics()},
            ValueError,
            'norm="self" takes no reference',
        ),
        "ref with norm=none": (
            lambda: {"ref": statistics(), "norm": "none"},
            ValueError,
            'norm="none" takes no reference',
        ),
        "ref not statistics": (
            lambda: {"ref": object(), "norm": "ref"},
            TypeError,
            "pass STStatistics",
        ),
        "ref of norm=none": (
            lambda: {"ref": statistics(norm="none"), "norm": "ref"},
            ValueError,
            'computed with norm="none"',
        ),
        "ref of norm=ref": (
            lambda: {"ref": loaded(), "norm": "ref"},
            ValueError,
            'computed with norm="ref"',
        ),
        "ref_batch_mean with norm=ref": (
            lambda: {"ref": statistics(), "norm": "ref", "ref_batch_mean": True},
            ValueError,
            'ref_batch_mean=True with norm="ref"',
        ),
        "ref_batch_mean with norm=none": (
            lambda: {"norm": "none", "ref_batch_mean": True},
            ValueError,
            'ref_batch_mean=True with norm="none"',
        ),
        "ref_batch_mean not a boolean": (
            lambda: {"ref_batch_mean": 1},
            TypeError,
            "pass True or False",
        ),
    }
    options, error, message = cases[case]
    return options(), error, message


@pytest.mark.parametrize(
    "case",
    [
        "unknown norm",
        "norm not a string",
        "ref without a reference",
        "ref with norm=self",
        "ref with norm=none",
        "ref not statistics",
        "ref of norm=none",
        "ref of norm=ref",
        "ref_batch_mean with norm=ref",
        "ref_batch_mean with norm=none",
        "ref_batch_mean not a boolean",
    ],
)
def test_invalid_normalisations_are_refused(case: str) -> None:
    """Each invalid normalisation of M-NORM raises a clear error through ``apply`` and through
    ``functional.scattering``, before the loop, and the operator keeps the reference it held."""
    options, error, message = _normalisation_error(case)
    data = Data2D(_field((1, 2, 32, 32), seed=1), pbc=True)
    operator = _operator(data, 3)
    with pytest.raises(error, match=message):
        operator.apply(data, **options)
    assert operator._reference is None
    with pytest.raises(error, match=message):
        estel.functional.scattering(data, operator.plan, operator.filters, **options)
    if case == "ref without a reference":
        # The advice of apply: compute a reference first, or pass one.
        with pytest.raises(ValueError, match=r'Call STOperator.apply\(data, norm="self"\) first'):
            operator.apply(data, norm="ref")


def test_reference_of_other_data_is_accepted(dtype: str) -> None:
    """A reference computed on data of another size, mask and periodicity normalises these
    statistics, through ``apply`` and ``functional.scattering``: the syntheses need it."""
    target = _masked_2d(nb=1, nc=2)  # 64 x 64, a hole, open
    reference = _operator(target, 3).apply(target)
    data = Data2D(_field((2, 2, 32, 32), seed=1), pbc=True)  # 32 x 32, no mask, periodic
    loading = _operator(data, 3)
    raw = _operator(data, 3).apply(data, norm="none")
    stored = reference._reference
    assert stored is not None
    expected_var = _numpy(raw.full_grid("var")) / _numpy(stored.var)
    for loaded in (
        loading.apply(data, ref=reference, norm="ref"),
        estel.functional.scattering(data, loading.plan, loading.filters, ref=reference, norm="ref"),
    ):
        np.testing.assert_allclose(
            _numpy(loaded.full_grid("var")), expected_var, rtol=_tol(dtype), atol=0
        )
        _check_layout(loaded)


@pytest.mark.parametrize(
    ("J", "L", "nc", "matrix", "message"),
    [
        (2, 4, 2, None, r"J = 2 \(the operator has 3\)"),
        (3, 2, 2, None, r"L = 2 \(the operator has 4\)"),
        (3, 4, 3, None, r"number of channels = 3 \(the operator has 2\)"),
        (3, 4, 2, [[True, True], [False, False]], r"no normalisation scale for channel\(s\) \[1\]"),
    ],
)
def test_reference_of_another_plan_is_refused(
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    nc: int,
    matrix: list[list[bool]] | None,
    message: str,
) -> None:
    """A reference without the J, L or channels the operator normalises raises, through
    ``apply`` and ``functional.scattering``, naming what differs. A reference without the scale
    of a channel cannot come from ``apply`` any more (OP-30), but a file written before may hold
    one: it is built here from the raw buffer, as such a file would be read."""
    source = Data2D(_field((1, nc, 32, 32)), pbc=True)
    cross = None if matrix is None else np.array(matrix)
    operator = _operator(source, J, L=L, cross_matrix=cross)
    if cross is None:
        reference = operator.apply(source)
    else:
        raw = operator.apply(source, norm="none")._buffer
        reference = statistics_of(raw, operator.plan, norm="self")
    data = Data2D(_field((1, 2, 32, 32), seed=1), pbc=True)
    loading = _operator(data, 3)
    with pytest.raises(ValueError, match=message):
        loading.apply(data, ref=reference, norm="ref")
    with pytest.raises(ValueError, match=message):
        estel.functional.scattering(data, loading.plan, loading.filters, ref=reference, norm="ref")


@pytest.mark.parametrize(
    ("make", "spectrum"),
    [
        (lambda m: STOperator(Data2D(_field((1, 3, 16, 16)), pbc=True), 2, cross_matrix=m), True),
        (
            lambda m: STOperator(
                Data2D(_field((1, 3, 16, 16)), pbc=True), 2, cross_matrix=m, compute_PS=False
            ),
            False,
        ),
        (
            lambda m: STOperatorTensorProd(
                DataTensorProd(_field((1, 3, 8, 8, 8)), [Data2D, Data1D], pbc=[True, True]),
                [1, 1],
                cross_matrix=m,
            ),
            False,
        ),
    ],
    ids=["2d-spectrum", "2d", "tensor-product"],
)
def test_normalisation_needs_the_diagonal_of_every_channel(
    make: Callable[[NDArray[np.bool_]], STOperator], spectrum: bool
) -> None:
    """OP-30, unlike STL: ``norm="self"`` and ``norm="ref"`` divide by the auto S2 (and the auto
    spectrum) of each channel, so a channel without its diagonal entry raises before computing,
    through ``apply`` and ``functional.scattering``, saying what to do; ``norm="none"`` computes
    its cross statistics. The constructor no longer warns."""
    matrix = np.array([[True, False, True], [False, False, True], [False, False, True]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        operator = make(matrix)
        data: Data = Data2D(_field((1, 3, 16, 16)), pbc=True)
        if isinstance(operator, STOperatorTensorProd):
            data = DataTensorProd(_field((1, 3, 8, 8, 8)), [Data2D, Data1D], pbc=[True, True])
        raw = operator.apply(data, norm="none")
    assert np.isfinite(_numpy(raw.full_grid("S1"))[0, 1, 2]).any()  # beside structural NaN
    reference = make(matrix | np.eye(3, dtype=bool)).apply(data)
    alone = "S2 and the power spectrum" if spectrum else "S2"
    message = (
        rf'norm="(self|ref)" needs the {alone} of each channel alone; channel\(s\) \[1\] have '
        r"no diagonal entry in cross_matrix .* Set their diagonal entries, cross_matrix\[c, c\] "
        r'= True, or pass norm="none"\.$'
    )
    plan, filters = operator.plan, operator.filters
    with pytest.raises(ValueError, match=message):
        operator.apply(data)
    with pytest.raises(ValueError, match=message):
        operator.apply(data, ref=reference, norm="ref")
    with pytest.raises(ValueError, match=message):  # before asking for a reference
        operator.apply(data, norm="ref")
    with pytest.raises(ValueError, match=message):
        estel.functional.scattering(data, plan, filters)
    with pytest.raises(ValueError, match=message):
        estel.functional.scattering(data, plan, filters, ref=reference, norm="ref")


@pytest.mark.slow
def test_gradients_flow_through_norm_self_not_norm_ref(backend: Backend, dtype: DType) -> None:
    """With norm="self" the reference is part of the computation; with norm="ref" it is a
    constant (M-NORM, LF21). Both are finite to second order with missing values and empty
    means, since nothing absent reaches them.

    Slow: Hessian-vector products through two normalised operators (second order)."""
    data = _masked_2d(nb=1, nc=2)
    storing = _operator(data, 4)
    loading = _operator(data, 4)
    xp = backend.xp

    def store_loss(array: Any) -> Any:
        return xp.sum(storing.apply(data.with_array(array)).to_vector() ** 2)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the reference is replaced at each call
        reference = storing.apply(data)

        def load_loss(array: Any) -> Any:
            stats = loading.apply(data.with_array(array), ref=reference, norm="ref")
            return xp.sum(stats.to_vector() ** 2)

        _, grad_store = backend.value_and_grad(store_loss)(data.array)
        _, grad_load = backend.value_and_grad(load_loss)(data.array)
        assert data.mask is not None
        direction = backend.asarray(np.where(data.mask, 0.0, 1.0) * np.ones(data.shape), dtype)
        hessian_v = backend.to_numpy(backend.hvp(store_loss, data.array, direction))
    grad_store, grad_load = backend.to_numpy(grad_store), backend.to_numpy(grad_load)
    assert np.isfinite(grad_store).all()
    assert np.isfinite(grad_load).all()
    assert np.isfinite(hessian_v).all()
    np.testing.assert_array_equal(grad_store[..., data.mask], 0.0)
    # The two losses agree at this point, their gradients do not: norm="self" differentiates
    # the reference as well.
    assert np.abs(grad_store - grad_load).max() > 1e-3 * np.abs(grad_load).max()


# ---------------------------------------------------------------------- functional


def test_functional_scattering_is_apply(backend: Backend) -> None:
    data = Data1D(_field((2, 2, 64)), pbc=False)
    operator = _operator(data, 3)
    stats = estel.functional.scattering(data, operator.plan, operator.filters, norm="none")
    np.testing.assert_array_equal(
        _numpy(stats.to_vector()), _numpy(operator.apply(data, norm="none").to_vector())
    )
    storing = _operator(data, 3)
    stored = estel.functional.scattering(data, storing.plan, storing.filters)
    assert storing._reference is None  # the pure function keeps nothing
    with pytest.raises(ValueError, match="needs a reference"):
        estel.functional.scattering(data, storing.plan, storing.filters, norm="ref")
    loaded = estel.functional.scattering(
        data, storing.plan, storing.filters, ref=stored, norm="ref"
    )
    np.testing.assert_allclose(
        _numpy(loaded.to_vector()), _numpy(stored.to_vector()), rtol=1e-5, atol=1e-5
    )
    with pytest.raises(ValueError, match="build a new STOperator"):
        estel.functional.scattering(
            Data1D(_field((1, 2, 32)), pbc=False), operator.plan, operator.filters
        )
    # 2D data with the power spectrum, the pure function of SpectrumOperator removed (T4.6): the
    # family PS of the pure function is that of apply, normalised by itself.
    data_2d = Data2D(_field((2, 2, 16, 16)), pbc=True)
    with_ps = STOperator(data_2d, 2, 1, compute_PS=True)
    np.testing.assert_array_equal(
        _numpy(estel.functional.scattering(data_2d, with_ps.plan, with_ps.filters).full_grid("PS")),
        _numpy(with_ps.apply(data_2d).full_grid("PS")),
    )


def _masked_16(corner: int) -> Data2D:
    mask = np.zeros((16, 16), dtype=bool)
    mask[corner : corner + 2, corner : corner + 2] = True
    return Data2D(_field((1, 1, 16, 16)), mask=mask, pbc=True)


@pytest.mark.parametrize(
    ("data_of_plan", "J_of_plan", "data_of_filters", "J_of_filters"),
    [
        (lambda: Data2D(_field((1, 1, 16, 16)), pbc=True), 3, None, 2),
        (lambda: _masked_16(0), 2, lambda: _masked_16(8), 2),
    ],
    ids=["other-J", "other-mask"],
)
def test_functional_scattering_refuses_the_filters_of_another_plan(
    data_of_plan: Callable[[], Data],
    J_of_plan: int,  # noqa: N803 (maths.md notation)
    data_of_filters: Callable[[], Data] | None,
    J_of_filters: int,  # noqa: N803
) -> None:
    """The filters keep the key of their plan: those of another operator of the same class, of
    another J or another mask, raise a clear error before the loop, not a raw crash in it."""
    data = data_of_plan()
    other = data if data_of_filters is None else data_of_filters()
    plan, filters = _operator(data, J_of_plan).plan, _operator(other, J_of_filters).filters
    with pytest.raises(ValueError, match="these filters were not built from this plan"):
        estel.functional.scattering(data, plan, filters)


def test_plan_and_filters_are_opaque_and_static() -> None:
    data = Data2D(_field((1, 2, 16, 16)), pbc=True)
    first, second = _operator(data, 2), _operator(data, 2)
    assert isinstance(first.plan, estel.STPlan)
    assert isinstance(first.filters, estel.STFilters)
    assert first.plan == second.plan
    assert hash(first.plan) == hash(second.plan)
    assert first.plan != _operator(data, 2, standardize=False).plan
    assert first.plan != _operator(data, 2, cross_matrix=np.eye(2, dtype=bool)).plan


# ---------------------------------------------------------------------- storage


@pytest.mark.dtype
def test_save_and_load_round_trip(tmp_path: Path, dtype: str) -> None:
    data = _masked_2d(nc=2)
    stats = _operator(data, 4, standardize=True).apply(data, ref_batch_mean=True)
    reduced = stats.reduce(
        iso=True,
        angular_fourier=True,
        angular_harmonics=2,
        scale_cosine=True,
        scale_harmonics=3,
        dj=2,
    ).select(c1=[0, 1])
    for original in (stats, reduced):
        path = tmp_path / "stats.npz"
        original.save(path)
        loaded = STStatistics.load(path)
        assert loaded._plan == original._plan
        assert loaded._grids == original._grids
        assert loaded._reductions == original._reductions
        assert (loaded._norm, loaded._ref_batch_mean) == ("self", True)
        for grid in original._grids:
            np.testing.assert_array_equal(
                _numpy(loaded.full_grid(grid.name)), _numpy(original.full_grid(grid.name))
            )
            assert str(loaded.full_grid(grid.name).dtype) == str(
                original.full_grid(grid.name).dtype
            )
        np.testing.assert_array_equal(_numpy(loaded.to_vector()), _numpy(original.to_vector()))
        assert loaded._reference is not None
        assert original._reference is not None
        np.testing.assert_array_equal(
            _numpy(loaded._reference.s2_sqrt), _numpy(original._reference.s2_sqrt)
        )
        assert loaded._standardization is not None
    rebuilt = STOperator.from_statistics(STStatistics.load(tmp_path / "stats.npz"))
    assert rebuilt.plan == stats._plan
    assert rebuilt._dtype == dtype


@pytest.mark.parametrize("target", ["stats.npz", "new.npz"], ids=["existing", "new"])
def test_an_interrupted_save_leaves_the_file_as_it_was(
    target: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``save`` writes a partial file, renamed onto ``path`` once complete (P2B-06): a
    write that fails midway leaves an earlier file whole and readable, creates no file at a new
    path, and removes its partial file."""
    data = Data1D(_field((1, 1, 32)), pbc=True)
    stats = _operator(data, 2).apply(data)
    path = tmp_path / "stats.npz"
    stats.save(path)
    before = path.read_bytes()

    def failing(handle: Any, **members: Any) -> None:
        handle.write(b"PK\x03\x04 the start of an archive")
        raise OSError("no space left on device")

    monkeypatch.setattr(np, "savez", failing)
    with pytest.raises(OSError, match="no space left"):
        stats.save(tmp_path / target)
    monkeypatch.undo()
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["stats.npz"]
    np.testing.assert_array_equal(
        _numpy(STStatistics.load(path).to_vector()), _numpy(stats.to_vector())
    )


def test_concurrent_saves_of_one_path_leave_a_whole_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second ``save`` to the same path, made while the first one writes its archive, has its
    own partial file: both complete, the file loads whole, the last rename wins (the first
    write, renamed last), and no partial file is left."""
    data = Data1D(_field((1, 1, 32)), pbc=True)
    outer = _operator(data, 2).apply(data)
    inner = _operator(data, 2).apply(Data1D(_field((1, 1, 32), seed=1), pbc=True))
    path = tmp_path / "stats.npz"
    savez = np.savez
    started: list[bool] = []

    def interleaved(handle: Any, **members: Any) -> None:
        if not started:
            started.append(True)
            inner.save(path)  # the second writer, while the first holds its partial file open
        savez(handle, **members)

    monkeypatch.setattr(np, "savez", interleaved)
    outer.save(path)
    monkeypatch.undo()
    np.testing.assert_array_equal(
        _numpy(STStatistics.load(path).to_vector()), _numpy(outer.to_vector())
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["stats.npz"]


def test_a_save_into_a_missing_directory_names_it(tmp_path: Path) -> None:
    """The error names the path given and its missing directory, not the partial file."""
    data = Data1D(_field((1, 1, 32)), pbc=True)
    stats = _operator(data, 2).apply(data)
    with pytest.raises(FileNotFoundError, match=r"cannot write .*b\.npz: the directory .*missing"):
        stats.save(tmp_path / "missing" / "b.npz")


def test_load_checks_the_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = Data1D(_field((1, 1, 32)), pbc=True)
    stats = _operator(data, 2).apply(data)
    path = tmp_path / "stats.npz"
    stats.save(path)
    np.savez(tmp_path / "plain.npz", x=np.zeros(3))
    with pytest.raises(ValueError, match="not written by ESTEL"):
        STStatistics.load(tmp_path / "plain.npz")
    (tmp_path / "text.npz").write_text("not an archive")
    with pytest.raises(ValueError, match="is not an ESTEL file"):
        STStatistics.load(tmp_path / "text.npz")
    _schema.write(tmp_path / "other.npz", "estel.other", {}, {})
    with pytest.raises(ValueError, match=r"not 'estel\.statistics'"):
        STStatistics.load(tmp_path / "other.npz")
    written = _schema.SCHEMA_VERSION
    monkeypatch.setattr(_schema, "SCHEMA_VERSION", written + 1)
    with pytest.raises(ValueError, match=f"schema version {written}"):
        STStatistics.load(path)
    monkeypatch.setattr(_schema, "SCHEMA_VERSION", written)
    monkeypatch.setattr(_schema, "STATISTICS_REFERENCE", 7)
    with pytest.warns(UserWarning, match="STATISTICS_REFERENCE"):
        STStatistics.load(path)


DAMAGED = (
    r"^the file \S*damaged\.npz is damaged or was not written by ESTEL: compute the statistics "
    r"again and save them with STStatistics\.save\.$"
)


def _damaged_copy(data: Data, J: int, path: Path, edit: Callable[[dict[str, Any]], None]) -> Path:  # noqa: N803
    """The statistics of ``data`` saved, then written again to ``damaged.npz`` with their
    content changed by ``edit``, as a hand-edited file."""
    _operator(data, J).apply(data).save(path / "stats.npz")
    arrays, content = _schema.read(path / "stats.npz", _schema.STATISTICS_FORMAT)
    edit(content)
    _schema.write(path / "damaged.npz", _schema.STATISTICS_FORMAT, arrays, content)
    return path / "damaged.npz"


def _segment_floats(content: dict[str, Any]) -> None:
    content["layout"]["segments"][0]["n_floats"] += 1


def _plan_entry(name: str, value: object) -> Callable[[dict[str, Any]], None]:
    def edit(content: dict[str, Any]) -> None:
        content["plan"][name] = value

    return edit


@pytest.mark.parametrize(
    ("data", "J", "edit", "cause", "cause_text"),
    [
        pytest.param(
            lambda: Data1D(_field((1, 1, 32)), pbc=True),
            2,
            _segment_floats,
            ValueError,
            "counts another number of floats",
            id="layout",
        ),
        pytest.param(
            lambda: DataHealpix(_field((1, 1, 192))),
            1,
            _plan_entry("kernel_size", 4),
            ValueError,
            "HEALPix stencil size is 4",
            id="healpix-stencil-even",
        ),
        pytest.param(
            lambda: DataHealpix(_field((1, 1, 192))),
            1,
            _plan_entry("kernel_size", 2.5),
            TypeError,
            "HEALPix stencil size is 2.5",
            id="healpix-stencil-float",
        ),
        pytest.param(
            lambda: Data1D(_field((1, 1, 32)), pbc=True),
            2,
            _plan_entry("geometry", "tensor_prod"),
            NotImplementedError,
            "does not implement _example_from_content",
            id="geometry",
        ),
        pytest.param(
            lambda: Data1D(_field((1, 1, 32)), pbc=True),
            2,
            lambda content: content.update(reference=[]),
            AttributeError,
            "'list' object",
            id="reference",
        ),
    ],
)
def test_load_refuses_a_damaged_file(
    tmp_path: Path,
    data: Callable[[], Data],
    J: int,  # noqa: N803
    edit: Callable[[dict[str, Any]], None],
    cause: type[Exception],
    cause_text: str,
) -> None:
    """A damaged or hand-edited file (a layout that breaks its invariants, an even or
    non-integer HEALPix stencil size, a geometry edited to one ``load`` cannot rebuild from the
    parameters, a reference that is not an object) gives one message, in public names, with
    what to do (rule 11 of reference, §2.4.1); the error its content triggered is chained."""
    path = _damaged_copy(data(), J, tmp_path, edit)
    with pytest.raises(ValueError, match=DAMAGED) as raised:
        STStatistics.load(path)
    assert isinstance(raised.value.__cause__, cause)
    assert cause_text in str(raised.value.__cause__)


def test_load_refuses_a_buffer_of_another_dtype(tmp_path: Path) -> None:
    """A buffer rewritten in a dtype ``save`` never writes is left on the file's side, so the
    file is reported as damaged, not with the backend's message on dtypes."""
    _operator(data := Data1D(_field((1, 1, 32)), pbc=True), 2).apply(data).save(
        tmp_path / "stats.npz"
    )
    arrays, content = _schema.read(tmp_path / "stats.npz", _schema.STATISTICS_FORMAT)
    arrays["buffer"] = arrays["buffer"].astype(np.float16)
    _schema.write(tmp_path / "damaged.npz", _schema.STATISTICS_FORMAT, arrays, content)
    with pytest.raises(ValueError, match=DAMAGED) as raised:
        STStatistics.load(tmp_path / "damaged.npz")
    assert isinstance(raised.value.__cause__, KeyError)


def test_load_of_another_nan_threshold_asks_to_recompute(tmp_path: Path) -> None:
    """A file recorded with another NaN threshold than the geometry now uses is not damaged but
    of another version: ``load`` asks to recompute, with its own message, not chained to the
    message of a damaged file."""

    def edit(content: dict[str, Any]) -> None:
        content["plan"]["nan_threshold"] = 0.125

    path = _damaged_copy(Data1D(_field((1, 1, 32)), pbc=True), 2, tmp_path, edit)
    with pytest.raises(
        ValueError, match=r"^the file was computed with a NaN threshold 0\.125, but Data1D now"
    ) as raised:
        STStatistics.load(path)
    assert str(raised.value).endswith("recompute the statistics.")
    assert raised.value.__cause__ is None


def test_statistics_are_immutable_and_not_built_directly() -> None:
    data = Data1D(_field((1, 1, 32)), pbc=True)
    stats = _operator(data, 2).apply(data)
    with pytest.raises(AttributeError, match="immutable"):
        stats._buffer = None
    with pytest.raises(TypeError, match="computed, not built"):
        STStatistics()
    assert "STStatistics(mean(1, 1)" in repr(stats)


# ---------------------------------------------------------------------- pytrees


@jax_only
def test_jit_returns_statistics() -> None:
    import jax

    data = Data2D(_field((2, 16, 16)), mask=None, pbc=True)  # without a batch axis
    operator = _operator(data, 2)
    plan, filters = operator.plan, operator.filters
    compiled = jax.jit(lambda d, f: estel.functional.scattering(d, plan, f))
    stats = compiled(data, filters)
    assert isinstance(stats, STStatistics)
    expected = _numpy(operator.apply(data).to_vector())
    scale = float(np.abs(expected).max())
    np.testing.assert_allclose(_numpy(stats.to_vector()), expected, rtol=1e-5, atol=1e-6 * scale)
    leaves, treedef = jax.tree_util.tree_flatten(stats)
    # The compact buffer, the two arrays of the reference, and the two moments removed by the
    # standardisation, on by default (OP-120).
    assert len(leaves) == 1 + 2 + 2
    again = jax.tree_util.tree_unflatten(treedef, leaves)
    assert again._grids == stats._grids
    assert again._leading == stats._leading == ("channel",)  # static (LF58)
    # norm is a Python value, static under jit as the plan is (task T2.19).
    raw = jax.jit(lambda d, f: estel.functional.scattering(d, plan, f, norm="none"))(data, filters)
    assert (raw._norm, raw._reference) == ("none", None)
    assert len(jax.tree_util.tree_leaves(raw)) == 1 + 2


@torch_only
def test_torch_pytree_flattens_statistics() -> None:
    from torch.utils import _pytree

    data = Data1D(_field((32,)), pbc=True)  # without leading axes
    stats = _operator(data, 2, standardize=True).apply(data)
    leaves, spec = _pytree.tree_flatten(stats)
    assert len(leaves) == 1 + 2 + 2  # the compact buffer, reference, standardisation
    again = _pytree.tree_unflatten(leaves, spec)
    assert isinstance(again, STStatistics)
    assert again._leading == stats._leading == ()  # static (LF58)
    np.testing.assert_array_equal(_numpy(again.to_vector()), _numpy(stats.to_vector()))
