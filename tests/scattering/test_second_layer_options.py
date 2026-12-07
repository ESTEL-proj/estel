"""The prototype options of the second layer (``estel.scattering._options``; register cards LF38
and LF35; maths_step2.md M-STRIDE and M-STRICT, the diagonal only): off by default, they leave
every plan and value unchanged; on, the strided convolution equals the full one subsampled, the
dropped coefficients are those with j1 = j2 = j3, and the statistics stay differentiable.

Every case is the smallest that exercises the behaviour (golden rule 13): 16 x 16 or 8 x 8 pixels,
J = 2, and a tensor product of 8 x 8 x 4; the differentiation cases take 32 x 32 with a mask, the
smallest where the S4 means of j3 = 1 keep a pixel once the diagonal is dropped (OP-3).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

import estel
from estel import (
    Data1D,
    Data2D,
    DataHealpix,
    DataTensorProd,
    STOperator,
    STOperatorTensorProd,
    _config,
)
from estel.backend._protocol import Backend
from estel.functional import _scattering
from estel.scattering import _loop, _options
from estel.scattering._options import SecondLayerOptions
from estel.scattering._plan import STPlanSingleDomain, STPlanTensorProd, build_plan_single_domain
from estel.wavelets._operator import WaveletOperatorSingleDomain
from estel.wavelets._operator_tensor_prod import WaveletOperatorTensorProd
from tests._tolerances import ROUNDING, differentiation_tolerance
from tests.differentiation.test_scattering import _central_difference

RTOL, ATOL = differentiation_tolerance()  # [differentiation.float64] of tests/tolerances.toml

BOTH = SecondLayerOptions(stride=2, drop_s4_diagonal=True)


def _assert_same(backend: Backend, actual: Any, expected: Any) -> None:
    """One convolution against another, in float64: ``[rounding.float64]`` of
    ``tests/tolerances.toml``, its atol relative to the largest value of ``expected``."""
    rtol, atol = ROUNDING["float64"]
    desired = backend.to_numpy(expected)
    scale = float(np.max(np.abs(desired))) if desired.size else 1.0
    np.testing.assert_allclose(backend.to_numpy(actual), desired, rtol=rtol, atol=atol * scale)


def _filters(operator: STOperator) -> Any:
    """The filters of ``operator`` as ``Any``: ``STOperator.filters`` is typed as the opaque
    ``STFilters``, and the tests read the internal field ``s4_corners``."""
    return operator.filters


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    """Data and operators in float64, whatever the dtypes of the run, as
    ``tests/differentiation/conftest.py`` does: one convolution is compared with another to
    round-off. Sets the default dtype alone: the JAX run switches its 64-bit mode on at start
    (``tests/conftest.py``), and PyTorch needs nothing."""
    monkeypatch.setattr(_config, "_dtype", "float64")


@pytest.fixture
def _sliced_second_layer() -> Any:
    """Step (1) of the brief in place of step (2) for one test: the loops compute the full
    convolution and subsample it (``_loop._SUBSAMPLE_BY_SLICING``). The compiled loops are
    dropped before and after, since JAX caches one program per plan (``functional._scattering``)
    and the flag is not part of the plan."""
    _loop._SUBSAMPLE_BY_SLICING = True
    _scattering._loop.cache_clear()
    try:
        yield
    finally:
        _loop._SUBSAMPLE_BY_SLICING = False
        _scattering._loop.cache_clear()


JAX_SMOKE = pytest.mark.jax_smoke
# The cases of the statistics with the strided second layer: name, data, operator arguments. On
# JAX, which compiles two loops per case, the 2D case and the first tensor product only.
STRIDED_CASES = [
    pytest.param(lambda: _data_2d(masked=True), {"L": 2}, id="2d-open-mask", marks=JAX_SMOKE),
    pytest.param(lambda: _data_2d(pbc=True, channels=2), {"L": 2}, id="2d-pbc-cross"),
    pytest.param(lambda: Data1D(_field((1, 1, 16)), pbc=False), {"L": 2}, id="1d-open"),
    pytest.param(
        lambda: _data_tensor_prod(), {"J": [2, 1], "L": [2, 2]}, id="tensor-prod", marks=JAX_SMOKE
    ),
    # Two scales along a 1D block of 8 points (4 cannot hold them): a downsampling along block 1
    # after the stride of block 0.
    pytest.param(
        lambda: DataTensorProd(_field((1, 2, 8, 8, 8), 1), [Data2D, Data1D], pbc=[False, True]),
        {"J": [1, 2], "L": [2, 2]},
        id="tensor-prod-1d-scales",
    ),
]


def _field(shape: tuple[int, ...], seed: int = 0) -> Any:
    return np.random.default_rng(seed).standard_normal(shape) + 0.2


def _data_2d(masked: bool = False, pbc: bool = False, channels: int = 1, n: int = 16) -> Data2D:
    mask = None
    if masked:  # away from the centre, which the S4 means of j3 = 1 keep (M-BORDER)
        mask = np.zeros((n, n), dtype=bool)
        mask[10:12, 2:5] = True
    return Data2D(_field((1, channels, n, n)), mask=mask, pbc=pbc)


def _data_tensor_prod() -> DataTensorProd:
    return DataTensorProd(_field((1, 2, 8, 8, 4), 1), [Data2D, Data1D], pbc=[False, True])


def _operator(data: Any, options: SecondLayerOptions, **kwargs: Any) -> STOperator:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, OP-13
        with _options.use(options.stride, options.drop_s4_diagonal):
            if data._geometry == "tensor_prod":
                return STOperatorTensorProd(data, standardize=False, **kwargs)
            return STOperator(data, 2, compute_PS=False, standardize=False, **kwargs)


def _vector(operator: STOperator, data: Any) -> Any:
    return operator.apply(data, norm="none").to_vector()


# ---------------------------------------------------------------------- the options themselves


class TestOptions:
    def test_the_defaults_are_off_and_use_restores_them(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(_options.STRIDE_VARIABLE, raising=False)
        monkeypatch.delenv(_options.DROP_VARIABLE, raising=False)
        assert _options.current() == SecondLayerOptions()
        assert _options.current().default
        with _options.use(stride=2) as found:
            assert found == _options.current() == SecondLayerOptions(stride=2)
            with _options.use(drop_s4_diagonal=True):
                assert _options.current() == SecondLayerOptions(drop_s4_diagonal=True)
            assert _options.current() == found
        assert _options.current().default

    @pytest.mark.parametrize(
        ("variables", "expected"),
        [
            ({}, SecondLayerOptions()),
            ({_options.STRIDE_VARIABLE: "2"}, SecondLayerOptions(stride=2)),
            ({_options.DROP_VARIABLE: "1"}, SecondLayerOptions(drop_s4_diagonal=True)),
            ({_options.STRIDE_VARIABLE: "2", _options.DROP_VARIABLE: "1"}, BOTH),
        ],
        ids=["unset", "stride", "drop", "both"],
    )
    def test_the_environment_sets_the_options(
        self,
        monkeypatch: pytest.MonkeyPatch,
        variables: dict[str, str],
        expected: SecondLayerOptions,
    ) -> None:
        monkeypatch.delenv(_options.STRIDE_VARIABLE, raising=False)
        monkeypatch.delenv(_options.DROP_VARIABLE, raising=False)
        for name, value in variables.items():
            monkeypatch.setenv(name, value)
        assert _options.current() == expected
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # OP-13
            plan = STOperator(_data_2d(), 2, compute_PS=False).plan  # read from the environment
        again = _operator(_data_2d(), expected).plan  # ``use`` with the same values
        assert isinstance(plan, STPlanSingleDomain)
        assert isinstance(again, STPlanSingleDomain)
        assert plan.options == expected == again.options
        with _options.use():
            assert _options.current().default

    @pytest.mark.parametrize(
        ("name", "value", "match"),
        [
            (_options.STRIDE_VARIABLE, "3", "ESTEL_SECOND_LAYER_STRIDE='3'"),
            (_options.DROP_VARIABLE, "yes", "ESTEL_DROP_S4_DIAGONAL='yes'"),
        ],
        ids=["stride", "drop"],
    )
    def test_a_wrong_variable_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, name: str, value: str, match: str
    ) -> None:
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=match):
            _options.current()

    @pytest.mark.parametrize(
        ("kwargs", "error", "match"),
        [
            ({"stride": 3}, ValueError, "1 .the default. or 2"),
            ({"stride": True}, ValueError, "stride=True"),
            ({"drop_s4_diagonal": 1}, TypeError, "True or False"),
        ],
        ids=["stride-3", "stride-bool", "drop-int"],
    )
    def test_invalid_options_are_refused(
        self, kwargs: dict[str, Any], error: Any, match: str
    ) -> None:
        with pytest.raises(error, match=match):
            SecondLayerOptions(**kwargs)

    def test_a_plan_built_without_options_is_the_default_one(self) -> None:
        data = _data_2d(pbc=True)
        plan = build_plan_single_domain(data, 2, 4)
        explicit = build_plan_single_domain(data, 2, 4, options=SecondLayerOptions())
        assert plan.options is _options.DEFAULT
        assert plan == explicit
        assert hash(plan) == hash(explicit)
        assert plan != build_plan_single_domain(data, 2, 4, options=BOTH)

    def test_healpix_has_no_stride(self) -> None:
        data = DataHealpix(_field((1, 1, 192)), depth=2)
        with pytest.raises(NotImplementedError, match="DataHealpix has no stride"):
            _operator(data, SecondLayerOptions(stride=2))

    def test_the_statistics_of_an_option_are_not_saved(self, tmp_path: Any) -> None:
        data = _data_2d()
        stats = _operator(data, SecondLayerOptions(stride=2)).apply(data, norm="none")
        with pytest.raises(NotImplementedError, match="prototype option"):
            stats.save(tmp_path / "stats.npz")


# ---------------------------------------------------------------------- the strided convolution


@pytest.mark.jax_smoke
class TestStridedConvolution:
    """Step (2) of the brief, the convolution at stride 2, against step (1), the full convolution
    subsampled by slicing, correct by construction: the same values to rounding, on both
    backends."""

    @pytest.mark.parametrize("pbc", [True, False], ids=["pbc", "open"])
    @pytest.mark.parametrize("cls", [Data2D, Data1D], ids=["2d", "1d"])
    @pytest.mark.parametrize("complex_input", [False, True], ids=["real", "complex"])
    def test_apply_at_stride_2_is_apply_subsampled(
        self, backend: Backend, cls: Any, pbc: bool, complex_input: bool
    ) -> None:
        data = cls(_field((1, 1, *(16,) * cls.ndim)), pbc=pbc)
        wavelets = WaveletOperatorSingleDomain(data, 2, 2)
        x = data.array
        if complex_input:
            x = backend.real_pairs_to_complex(backend.xp.stack([x, 0.5 * x], axis=-1))
        full = wavelets.apply(x, 0)
        strided = wavelets.apply(x, 0, stride=2)
        expected = full[(..., *_options.subsample_slices(cls.ndim, 2))]
        assert tuple(strided.shape) == tuple(expected.shape) == (1, 2, 1, *(8,) * cls.ndim)
        _assert_same(backend, strided, expected)

    def test_convolve_at_stride_2_along_each_block(self, backend: Backend) -> None:
        """Block by block, on a map already strided along the blocks before."""
        data = _data_tensor_prod()
        wavelets = WaveletOperatorTensorProd(data, [2, 1], [2, 2])
        x = backend.xp.reshape(data.array, (1, 2, 8, 8, 4))  # (Nb, *O, *spatial), one map
        level = (0, 0)
        first = wavelets.convolve(x, 0, block=0, level=level)
        strided = wavelets.convolve(x, 0, block=0, level=level, stride=2)
        _assert_same(backend, strided, first[..., ::2, ::2, :])
        second = wavelets.convolve(strided, 0, block=1, level=level, stride=2)
        expected = wavelets.convolve(strided, 0, block=1, level=level)[..., ::2]
        assert tuple(second.shape) == (1, 2, 2, 2, 4, 4, 2)
        _assert_same(backend, second, expected)


class TestStridedStatistics:
    """The statistics with the strided second layer (M-STRIDE): the convolution at stride 2 against
    the full convolution subsampled (``_loop._SUBSAMPLE_BY_SLICING``), and the first layer
    unchanged."""

    @pytest.mark.parametrize(("make", "kwargs"), STRIDED_CASES)
    @pytest.mark.usefixtures("_sliced_second_layer")
    def test_strided_convolution_equals_subsampling(
        self, backend: Backend, make: Any, kwargs: dict[str, Any]
    ) -> None:
        data = make()
        operator = _operator(data, SecondLayerOptions(stride=2), **kwargs)
        expected = _vector(operator, data)  # step (1): the full convolution, subsampled
        _loop._SUBSAMPLE_BY_SLICING = False  # step (2): the convolution at stride 2
        _scattering._loop.cache_clear()
        _assert_same(backend, _vector(operator, data), expected)
        # S1, S2, mean and var are those of the default computation, bit for bit.
        default = _operator(data, SecondLayerOptions(), **kwargs)
        found, reference = operator.apply(data, norm="none"), default.apply(data, norm="none")
        for name in ("mean", "var", "S1", "S2"):
            assert np.array_equal(
                backend.to_numpy(found.full_grid(name)),
                backend.to_numpy(reference.full_grid(name)),
                equal_nan=True,
            )
        assert found.to_vector().shape == reference.to_vector().shape

    def test_the_denominators_count_the_pixels_of_gamma(self) -> None:
        """The windows of the second layer and its denominators are those of Γ ∩ w: one pixel
        in two along each axis, the band map's window subsampled alike (OP-3 if none is left)."""
        data = _data_2d(masked=True)
        plan = _operator(data, SecondLayerOptions(stride=2)).plan
        reference = _operator(data, SecondLayerOptions()).plan
        assert isinstance(plan, STPlanSingleDomain)
        assert isinstance(reference, STPlanSingleDomain)
        for triple, s4 in plan.s4.items():
            full = reference.s4[triple].weights
            assert np.array_equal(s4.weights, full[::2, ::2])
            assert s4.denominator == float(full[::2, ::2].sum()) > 0
        for pair, s3 in plan.s3.items():
            assert np.array_equal(s3.weights, reference.s3[pair].weights[::2, ::2])
        for j3, maps in plan.second_layer.items():
            assert all(w.shape == (8 // 2**j3,) * 2 for w in maps.windows)
            if maps.band_window is not None:
                band = reference.first_layer[j3].weights[::2, ::2]
                assert np.array_equal(maps.windows[maps.band_window], band)
        assert plan.first_layer[0].weights.shape == (16, 16)


# ---------------------------------------------------------------------- the dropped diagonal


class TestDropS4Diagonal:
    """M-STRICT, the terms with both arms at the band scale only: removed from the index set, the
    layout and the vector, NaN in the full grid, J L³ of them per channel pair; every other
    coefficient unchanged, and no S4 Gram product at a scale with none left."""

    def test_removes_j_l_cubed_per_pair_and_nothing_else(self) -> None:
        data = _data_2d(channels=2)  # three ordered pairs: (0, 0), (1, 1), (0, 1), (1, 0)
        reference = _operator(data, SecondLayerOptions()).apply(data, norm="none")
        operator = _operator(data, SecondLayerOptions(drop_s4_diagonal=True))
        plan = operator.plan
        assert isinstance(plan, STPlanSingleDomain)
        J, L = plan.J, plan.L  # noqa: N806
        assert plan.s4_triples == ((0, 0, 1), (0, 1, 1))
        assert all(key[2] == 1 for key in plan.s4)
        assert 1 in plan.second_layer
        assert _filters(operator).s4_corners[0].shape[0] == 0  # no S4 Gram product at j3 = 0
        found = operator.apply(data, norm="none")
        n_pairs = len(plan.pairs.ordered)
        before, after = np.asarray(reference.full_grid("S4")), np.asarray(found.full_grid("S4"))
        dropped = np.isnan(after) & ~np.isnan(before)
        assert int(dropped.sum()) == n_pairs * J * L**3 == 4 * 2 * 64
        assert np.array_equal(before[~dropped], after[~dropped], equal_nan=True)
        assert np.all(np.isnan(after[:, :, :, 0, 0, 0]) & np.isnan(after[:, :, :, 1, 1, 1]))
        for name in ("mean", "var", "S1", "S2", "S3"):
            assert np.array_equal(
                np.asarray(reference.full_grid(name)),
                np.asarray(found.full_grid(name)),
                equal_nan=True,
            )
        assert found.to_vector().shape[-1] < reference.to_vector().shape[-1]

    def test_drops_the_equal_multi_indices_tensor_prod(self) -> None:
        data = _data_tensor_prod()
        kwargs = {"J": [2, 1], "L": [2, 2]}
        reference = _operator(data, SecondLayerOptions(), **kwargs).apply(data, norm="none")
        operator = _operator(data, SecondLayerOptions(drop_s4_diagonal=True), **kwargs)
        plan = operator.plan
        assert isinstance(plan, STPlanTensorProd)
        found = operator.apply(data, norm="none")
        before, after = np.asarray(reference.full_grid("S4")), np.asarray(found.full_grid("S4"))
        dropped = np.isnan(after) & ~np.isnan(before)
        n_pairs, n_scales, n_o = len(plan.pairs.ordered), int(np.prod(plan.J)), int(np.prod(plan.L))
        assert int(dropped.sum()) == n_pairs * n_scales * n_o**3 == 4 * 2 * 64
        assert np.array_equal(before[~dropped], after[~dropped], equal_nan=True)
        # The finest scale, j3 = (0, 0), has its arm j2 = (0, 0) only: no S4 product there.
        assert _filters(operator).s4_corners[(0, 0)].shape[0] == 0
        assert _filters(operator).s4_corners[(1, 0)].shape[0] > 0
        assert np.array_equal(
            np.asarray(reference.full_grid("S3")), np.asarray(found.full_grid("S3")), equal_nan=True
        )


# ---------------------------------------------------------------------- differentiation


@pytest.mark.jax_smoke
class TestDifferentiation:
    """With both options on, the statistics stay a differentiable function of the field: the JVP
    against central differences (first order, fast tier) and the HVP (second order, full tier),
    on both backends."""

    @staticmethod
    def _function(backend: Backend, data: Any) -> tuple[Any, Any]:
        kwargs = {"J": [2, 1], "L": [2, 2]} if data._geometry == "tensor_prod" else {"L": 2}
        operator = _operator(data, BOTH, **kwargs)

        def function(array: Any) -> Any:
            return estel.functional.scattering(
                data.with_array(array), operator.plan, operator.filters, norm="none"
            ).to_vector()

        return data.array, function

    # 32 x 32 with a mask: at 16 x 16 the S4 means of j3 = 1 are all empty with a mask (OP-3),
    # and the dropped diagonal would leave none.
    @pytest.mark.parametrize(
        "make",
        [lambda: _data_2d(masked=True, n=32), _data_tensor_prod],
        ids=["2d-open-mask", "tensor-prod"],
    )
    def test_jvp_matches_finite_differences(self, backend: Backend, make: Any) -> None:
        x, function = self._function(backend, make())
        v = backend.asarray(_field(tuple(x.shape), 1), "float64")
        value, tangent = backend.jvp(function, (x,), (v,))
        assert bool(np.all(np.isfinite(backend.to_numpy(value))))
        np.testing.assert_allclose(
            backend.to_numpy(tangent),
            _central_difference(backend, function, x, v),
            rtol=RTOL,
            atol=ATOL,
        )

    @pytest.mark.slow
    @pytest.mark.parametrize(
        "make",
        [lambda: _data_2d(masked=True, n=32), _data_tensor_prod],
        ids=["2d-open-mask", "tensor-prod"],
    )
    def test_hvp_matches_finite_differences(self, backend: Backend, make: Any) -> None:
        """Slow: second order through the whole loop, which JAX compiles (reference, §5.4)."""
        x, function = self._function(backend, make())
        function = backend.jit(function)
        v = backend.asarray(_field(tuple(x.shape), 1), "float64")
        weights = backend.asarray(_field(tuple(function(x).shape), 2), "float64")

        def scalar(array: Any) -> Any:
            return backend.xp.sum(function(array) * weights)

        gradient = backend.value_and_grad(scalar)
        hvp = backend.hvp(scalar, x, v)
        expected = _central_difference(backend, lambda a: gradient(a)[1], x, v)
        np.testing.assert_allclose(backend.to_numpy(hvp), expected, rtol=RTOL, atol=ATOL)
