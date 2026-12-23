"""The prototype option of the second layer (``estel.scattering._options``; register card LF38;
maths_step2.md M-STRIDE): off by default, it leaves every plan and value unchanged; on, the
strided convolution equals the full one subsampled, the S3 and S4 of a strided band scale are
the centred covariances of the full grid taken over Γ ∩ w (maths.md M-WIN, M-COV, M-LOWPASS,
M-MASK-TENSORPROD), the layout does not change, the band scales below the floor keep the values
of the full grid bit for bit, and the statistics stay differentiable.

**The reference of the strided statistics** is the loop of the full grid itself, run with the
windows of the strided band scales restricted to Γ (:func:`_over_gamma`): every map is then
computed on the whole level, set to zero outside Γ ∩ w, and its sums, its means and its
denominators run over Γ ∩ w, which is the definition of M-STRIDE. Nothing of the stride enters
it: neither the strided convolution, nor the chains of a tensor product kept per stride, nor the
maps of the downsampling steps read on Γ, nor the windows of Γ of the plan.

Every case is the smallest that exercises the behaviour (golden rule 13): 16 x 16 or 32 x 32
pixels, J = 2, and tensor products of 8 x 16 x 16 or 8 x 32 x 32 with L = 2 in every block.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable
from types import MappingProxyType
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
from estel.scattering._loop import means_over_maps
from estel.scattering._options import SecondLayerOptions
from estel.scattering._plan import STPlanSingleDomain, STPlanTensorProd, build_plan_single_domain
from estel.wavelets._operator import WaveletOperatorSingleDomain
from estel.wavelets._operator_tensor_prod import WaveletOperatorTensorProd
from tests._tolerances import ROUNDING, differentiation_tolerance
from tests.differentiation.test_scattering import _central_difference

RTOL, ATOL = differentiation_tolerance()  # [differentiation.float64] of tests/tolerances.toml
VARIABLES = (_options.STRIDE_VARIABLE, _options.MIN_POINTS_VARIABLE)

# The stride at every band scale that keeps two points (the lowest floor), on data too small for
# the default floor.
LOWEST = SecondLayerOptions(stride=2, min_points=2)
# The stride with its default floor: 256 points, which 32 x 32 periodic data reach at j3 = 0
# (16 x 16 on Γ) and not at j3 = 1 (8 x 8), and 16 x 16 x 8 periodic data at j3 = (0, 0) only.
FLOOR = SecondLayerOptions(stride=2)
OFF = SecondLayerOptions()


def _assert_same(backend: Backend, actual: Any, expected: Any) -> None:
    """One computation against another, in float64: ``[rounding.float64]`` of
    ``tests/tolerances.toml``, its atol relative to the largest value of ``expected``."""
    rtol, atol = ROUNDING["float64"]
    desired = backend.to_numpy(expected)
    scale = float(np.max(np.abs(desired))) if desired.size else 1.0
    np.testing.assert_allclose(backend.to_numpy(actual), desired, rtol=rtol, atol=atol * scale)


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    """Data and operators in float64, whatever the dtypes of the run, as
    ``tests/differentiation/conftest.py`` does: one computation is compared with another to
    round-off. Sets the default dtype alone: the JAX run switches its 64-bit mode on at start
    (``tests/conftest.py``), and PyTorch needs nothing."""
    monkeypatch.setattr(_config, "_dtype", "float64")


@pytest.fixture
def _sliced_second_layer() -> Any:
    """The loops compute the full convolution and subsample it
    (``_loop._SUBSAMPLE_BY_SLICING``), for one test. The compiled loops are dropped before and
    after, since JAX caches one program per plan (``functional._scattering``) and the flag is not
    part of the plan."""
    _loop._SUBSAMPLE_BY_SLICING = True
    _scattering._loop.cache_clear()
    try:
        yield
    finally:
        _loop._SUBSAMPLE_BY_SLICING = False
        _scattering._loop.cache_clear()


def _field(shape: tuple[int, ...], seed: int = 0) -> Any:
    return np.random.default_rng(seed).standard_normal(shape) + 0.2


def _coast(n: int) -> Any:
    """A coast along one edge and an island: the kind of mask of the STOC syntheses."""
    mask = np.zeros((n, n), dtype=bool)
    mask[:, :2] = True
    mask[n // 2 : n // 2 + 2, 2:4] = True
    return mask


def _data_2d(
    masked: bool = False, pbc: bool = False, channels: int = 1, n: int = 16, hidden: bool = True
) -> Data2D:
    """2D data; ``masked`` with a coast, or, with ``hidden=False``, with a mask that hides
    nothing, whose statistics take the path of missing values."""
    mask = None
    if masked:
        mask = _coast(n) if hidden else np.zeros((n, n), dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a mask with no missing pixel
        return Data2D(_field((1, channels, n, n)), mask=mask, pbc=pbc)


def _data_1d(masked: bool = False, pbc: bool = False, hidden: bool = True) -> Data1D:
    """1D data of 64 pixels; ``masked`` with a gap, or, with ``hidden=False``, with a mask that
    hides nothing."""
    mask = None
    if masked:
        mask = np.zeros(64, dtype=bool)
        mask[20:23] = hidden
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a mask with no missing pixel
        return Data1D(_field((1, 1, 64), 3), mask=mask, pbc=pbc)


def _data_time_space(
    n: int = 32,
    masked: bool = True,
    hidden: bool = True,
    pbc: tuple[bool, bool] = (True, False),
    gap: bool = False,
) -> DataTensorProd:
    """The shape of the STOC syntheses, small: a 1D block (time, periodic), then a 2D block
    (space, open), the coast mask on the 2D block; 8 x n x n. With ``gap``, a few pixels are
    missing during two hours as well, so that the mask varies along both blocks."""
    mask: Any = None
    if masked:
        mask = [None, _coast(n) if hidden else np.zeros((n, n), dtype=bool)]
    if gap:
        mask = np.broadcast_to(_coast(n), (8, n, n)).copy()
        mask[2:4, n // 2 - 3 : n // 2, n - 8 : n - 5] = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a mask with no missing pixel
        return DataTensorProd(_field((1, 1, 8, n, n), 2), [Data1D, Data2D], mask, pbc=list(pbc))


def _data_space_time(masked: bool = False) -> DataTensorProd:
    """A 2D block, then a 1D block, two channels: 16 x 16 x 8, the 2D block open, the 1D block
    periodic; ``masked`` with the coast on the 2D block."""
    mask = [_coast(16), None] if masked else None
    return DataTensorProd(_field((1, 2, 16, 16, 8), 1), [Data2D, Data1D], mask, pbc=[False, True])


def _data_16_tensor_prod() -> DataTensorProd:
    """16 x 16 x 8, periodic: with J = (2, 2), the floor of 256 points keeps j3 = (0, 0) strided
    (8 x 8 x 4) and leaves the other scales with a wavelet in a block on the full grid."""
    return DataTensorProd(_field((1, 1, 16, 16, 8), 2), [Data2D, Data1D], pbc=[True, True])


SCALES_TENSOR_PROD: dict[str, Any] = {"J": [2, 2], "L": [2, 2]}


def _operator(data: Any, options: SecondLayerOptions, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, the floor of the stride
        with _options.use(options.stride, options.min_points):
            if data._geometry == "tensor_prod":
                return STOperatorTensorProd(data, standardize=False, **kwargs)
            others = {name: value for name, value in kwargs.items() if name != "J"}
            return STOperator(
                data, kwargs.get("J", 2), compute_PS=False, standardize=False, **others
            )


def _vector(operator: Any, data: Any) -> Any:
    return operator.apply(data, norm="none").to_vector()


# ---------------------------------------------------------------------- the reference over Γ


def _gamma(shape: tuple[int, ...]) -> Any:
    """1 on Γ, the even positions of every axis, 0 elsewhere."""
    found = np.zeros(shape)
    found[(slice(None, None, 2),) * len(shape)] = 1.0
    return found


def _read_only(array: Any) -> Any:
    found = np.array(array, dtype=np.float64)
    found.flags.writeable = False
    return found


def _over_gamma(operator: Any, scales: Any, data: Any, rule: Any) -> Any:
    """The statistics of ``data`` by the loop of the full grid, with the windows of the band
    scales ``scales`` restricted to Γ: the reference of the strided second layer (the docstring
    of this module). ``operator`` is the default operator of data with missing values, whose
    windows are 0/1 maps (a mask that hides nothing gives them too). ``rule`` is the default
    plan of the data of the case themselves, which says what the full grid centres: a band
    scale it leaves without correction takes none over Γ either (the proof of the full grid
    carried to Γ), whatever the mask that hides nothing would correct."""
    plan = operator.plan
    assert plan.options.default
    assert rule.options.default
    if isinstance(plan, STPlanTensorProd):
        restricted: Any = _over_gamma_tensor_prod(plan, scales, rule)
    else:
        restricted = _over_gamma_single_domain(plan, scales, rule)
    filters = restricted._build_filters(operator._backend, operator._dtype, operator._device)
    return estel.functional.scattering(data, restricted, filters, norm="none").to_vector()


def _over_gamma_single_domain(
    plan: STPlanSingleDomain, scales: Any, rule: STPlanSingleDomain
) -> STPlanSingleDomain:
    def on(found: Any) -> Any:
        weights = _read_only(found.weights * _gamma(found.weights.shape))
        return dataclasses.replace(
            found, weights=weights, denominator=float(weights.sum()), box=None
        )

    second = dict(plan.second_layer)
    means = dict(plan.centring.second_layer)
    for j3 in scales:
        maps = second[j3]
        windows, arm_windows, band_window = maps.windows, maps.arm_windows, maps.band_window
        if not windows:  # every window is the whole level: one window, for every map
            windows = (np.ones(plan.wavelets.level_shapes[plan.scale_levels[j3]]),)
            arm_windows = (0,) * len(maps.arms)
            band_window = 0 if any(key[1] == j3 for key in plan.s3) else None
        windows = tuple(_read_only(w * _gamma(w.shape)) for w in windows)
        second[j3] = dataclasses.replace(
            maps, windows=windows, arm_windows=arm_windows, band_window=band_window
        )
        means[j3] = means_over_maps(windows, arm_windows, band_window)
    centring = dataclasses.replace(plan.centring, second_layer=MappingProxyType(means))
    if rule.centring.regime == "proved":
        # The full grid of these data, periodic and without mask, corrects nothing but the
        # low-pass scale: the reference neither, where the mask that hides nothing would.
        kept = {j3: found for j3, found in means.items() if j3 == plan.centring.lowpass}
        centring = dataclasses.replace(
            centring, regime="proved", second_layer=MappingProxyType(kept)
        )
    return dataclasses.replace(
        plan,
        s3=MappingProxyType({k: on(w) if k[1] in scales else w for k, w in plan.s3.items()}),
        s4=MappingProxyType({k: on(w) if k[2] in scales else w for k, w in plan.s4.items()}),
        second_layer=MappingProxyType(second),
        centring=centring,
        _key=(*plan._key, "over Γ", tuple(scales)),
    )


def _over_gamma_tensor_prod(
    plan: STPlanTensorProd, scales: Any, rule: STPlanTensorProd
) -> STPlanTensorProd:
    nc = plan.n_channels

    def on(found: Any) -> Any:
        if found.j3 not in scales:
            return found
        windows = _read_only(found.windows * _gamma(found.windows.shape[1:]))
        counted = means_over_maps(list(windows), found.arm_windows, found.band_window)
        # What the full grid of the data of the case centres at this scale: nothing (``None``),
        # the arms alone (no window for the band map), or everything.
        full = rule.loop.second(found.j3).means
        means = None
        if full is not None:
            band = None if full.band_window is None else found.band_window
            means = means_over_maps(list(windows), found.arm_windows, band)
        own, n_arms = np.asarray(found.arm_windows), len(found.arms)
        s3 = counted.counts[own[found.s3_rows // (nc * nc)], found.band_window]
        first = found.s4_rows // (nc * n_arms * nc)
        second = (found.s4_rows // nc) % n_arms
        centred = found.centred and tuple(
            (None, max(1.0, float(windows[i].sum()))) for i in found.arm_windows
        )
        return dataclasses.replace(
            found,
            windows=windows,
            means=means,
            s3_denominators=_read_only(s3),
            s4_denominators=_read_only(counted.counts[own[first], own[second]]),
            centred=centred,
        )

    loop = dataclasses.replace(plan.loop, second_layer=tuple(on(s) for s in plan.loop.second_layer))
    return dataclasses.replace(plan, loop=loop, _key=(*plan._key, "over Γ", tuple(scales)))


# ---------------------------------------------------------------------- the option itself


class TestOptions:
    def test_the_default_is_off_and_use_restores_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in VARIABLES:
            monkeypatch.delenv(name, raising=False)
        assert _options.current() is _options.DEFAULT
        assert _options.current().default
        with _options.use(stride=2) as found:
            assert found == _options.current() == SecondLayerOptions(stride=2)
            with _options.use(min_points=8):
                assert _options.current() == SecondLayerOptions(min_points=8)
            assert _options.current() == found
        assert _options.current().default

    @pytest.mark.parametrize(
        ("variables", "expected"),
        [
            ({}, OFF),
            ({_options.STRIDE_VARIABLE: "2"}, FLOOR),
            (
                {_options.STRIDE_VARIABLE: "2", _options.MIN_POINTS_VARIABLE: "2"},
                LOWEST,
            ),
            ({_options.MIN_POINTS_VARIABLE: "64"}, SecondLayerOptions(min_points=64)),
        ],
        ids=["unset", "stride", "both", "floor"],
    )
    def test_the_environment_sets_the_option(
        self,
        monkeypatch: pytest.MonkeyPatch,
        variables: dict[str, str],
        expected: SecondLayerOptions,
    ) -> None:
        for name in VARIABLES:
            monkeypatch.delenv(name, raising=False)
        for name, value in variables.items():
            monkeypatch.setenv(name, value)
        assert _options.current() == expected
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # the floor of the stride
            # Read from the environment.
            plan = STOperator(_data_2d(), 2, compute_PS=False, standardize=False).plan
        again = _operator(_data_2d(), expected).plan  # ``use`` with the same values
        assert isinstance(plan, STPlanSingleDomain)
        assert plan.options == expected == again.options
        assert plan == again
        with _options.use():
            assert _options.current().default

    @pytest.mark.parametrize(
        ("name", "value", "match"),
        [
            (_options.STRIDE_VARIABLE, "3", "ESTEL_SECOND_LAYER_STRIDE='3'"),
            (_options.MIN_POINTS_VARIABLE, "1", "ESTEL_STRIDE_MIN_POINTS='1'"),
            (_options.MIN_POINTS_VARIABLE, "many", "ESTEL_STRIDE_MIN_POINTS='many'"),
        ],
        ids=["stride", "floor-1", "floor-text"],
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
            ({"min_points": 1}, ValueError, "at least 2 points"),
            ({"min_points": 2.5}, TypeError, "an integer of points"),
        ],
        ids=["stride-3", "stride-bool", "floor-1", "floor-float"],
    )
    def test_an_invalid_option_is_refused(
        self, kwargs: dict[str, Any], error: Any, match: str
    ) -> None:
        with pytest.raises(error, match=match):
            SecondLayerOptions(**kwargs)

    def test_a_plan_built_without_the_option_is_the_default_one(self) -> None:
        """The key of a default plan is that of ``main``: the option enters it only when on, and
        the floor only with the stride."""
        data = _data_2d(pbc=True)
        plan = build_plan_single_domain(data, 2, 4)
        explicit = build_plan_single_domain(data, 2, 4, options=SecondLayerOptions(min_points=8))
        assert plan.options is _options.DEFAULT
        assert plan == explicit
        assert hash(plan) == hash(explicit)
        assert len(plan._key) == 5
        assert plan.strided_scales == ()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # the floor of the stride
            strided = build_plan_single_domain(data, 2, 4, options=LOWEST)
            other = build_plan_single_domain(data, 2, 4, options=FLOOR)
        assert plan != strided != other

    def test_healpix_has_no_stride(self) -> None:
        data = DataHealpix(_field((1, 1, 192)), depth=2)
        with pytest.raises(NotImplementedError, match="DataHealpix has no stride"):
            _operator(data, LOWEST)

    def test_the_statistics_of_the_option_are_not_saved(self, tmp_path: Any) -> None:
        data = _data_2d()
        stats = _operator(data, LOWEST).apply(data, norm="none")
        with pytest.raises(NotImplementedError, match="prototype option"):
            stats.save(tmp_path / "stats.npz")


# ---------------------------------------------------------------------- the strided convolution


@pytest.mark.jax_smoke
class TestStridedConvolution:
    """The convolution at stride 2 against the full convolution subsampled by slicing, correct
    by construction: the same values to rounding, on both backends."""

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
        data = _data_space_time()
        wavelets = WaveletOperatorTensorProd(data, [2, 1], [2, 2])
        x = backend.xp.reshape(data.array, (1, 2, 16, 16, 8))  # (Nb, *O, *spatial), one map
        level = (0, 0)
        first = wavelets.convolve(x, 0, block=0, level=level)
        strided = wavelets.convolve(x, 0, block=0, level=level, stride=2)
        _assert_same(backend, strided, first[..., ::2, ::2, :])
        second = wavelets.convolve(strided, 0, block=1, level=level, stride=2)
        expected = wavelets.convolve(strided, 0, block=1, level=level, strided=True)[..., ::2]
        assert tuple(second.shape) == (1, 2, 2, 2, 8, 8, 4)
        _assert_same(backend, second, expected)
        with pytest.raises(ValueError, match="internal inconsistency"):
            wavelets.convolve(strided, 0, block=1, level=level)  # the whole shape is checked


# ---------------------------------------------------------------------- the strided statistics

JAX_SMOKE = pytest.mark.jax_smoke
# The cases of the statistics with the strided second layer: the data (``hidden=False`` gives
# the same data with a mask that hides nothing, where the case has no mask), the operator's
# arguments, the option. On JAX, which compiles two loops per case (13 s for a tensor product),
# one of them in the fast tier, in the first test alone; the full tier runs them all.
CASES = [
    pytest.param(_data_2d, {"masked": True, "n": 32}, {"L": 2}, LOWEST, id="2d-open-coast"),
    pytest.param(
        _data_2d, {"pbc": True, "channels": 2}, {"L": 2}, LOWEST, id="2d-pbc-cross", marks=JAX_SMOKE
    ),
    pytest.param(_data_2d, {}, {"L": 2}, LOWEST, id="2d-open"),
    # The floor: j3 = 0 strided, j3 = 1 and the low-pass scale on the full grid.
    pytest.param(_data_2d, {"pbc": True, "n": 32}, {"L": 2}, FLOOR, id="2d-pbc-floor"),
    # Time x space as STOC runs it, with the default floor: (0, 0), (1, 0) and (2, 0) strided,
    # the others not, so every prefix is filtered at both strides along the time block, and the
    # maps of the steps along space are read on Γ along time.
    pytest.param(_data_time_space, {}, SCALES_TENSOR_PROD, FLOOR, id="time-space-coast-floor"),
    pytest.param(_data_time_space, {}, SCALES_TENSOR_PROD, LOWEST, id="time-space-coast"),
    # 16 x 16: 42 means have no pixel left on the full grid, and are left out with the stride.
    pytest.param(_data_time_space, {"n": 16}, SCALES_TENSOR_PROD, LOWEST, id="time-space-coast-16"),
    pytest.param(
        _data_time_space,
        {"n": 16, "masked": False},
        SCALES_TENSOR_PROD,
        LOWEST,
        id="time-space-open",
    ),
    pytest.param(
        _data_time_space,
        {"n": 16, "masked": False, "pbc": (True, True)},
        SCALES_TENSOR_PROD,
        LOWEST,
        id="time-space-pbc",
    ),
    # A level of odd size: 12, 6, then 3 pixels per axis, whose Γ has 2 (the positions 0 and 2).
    pytest.param(_data_2d, {"pbc": True, "n": 12}, {"L": 2, "J": 3}, LOWEST, id="2d-pbc-odd"),
    # The 2D block first, with the coast and two channels: the steps along time take maps that
    # vary along space, read on Γ there.
    pytest.param(
        _data_space_time, {"masked": True}, SCALES_TENSOR_PROD, LOWEST, id="space-time-coast"
    ),
    # A mask that varies along both blocks: the maps of the steps along space, read on Γ along
    # time, differ from one hour to the next.
    pytest.param(_data_time_space, {"gap": True}, SCALES_TENSOR_PROD, LOWEST, id="time-space-gap"),
    pytest.param(_data_1d, {"masked": True}, {"L": 2}, LOWEST, id="1d-open-gap"),
    pytest.param(_data_1d, {"pbc": True}, {"L": 2}, LOWEST, id="1d-pbc"),
]
# Those of the second test: the 2D cases without the cross channels, and time x space with the
# default floor.
SLICED = [CASES[i] for i in (0, 2, 3, 4)]


def _with_windows(make: Callable[..., Any], arguments: dict[str, Any]) -> Any:
    """The data of a case as data with missing values: the case itself when it has a mask,
    else the same data with a mask that hides nothing."""
    if arguments.get("masked", make is _data_time_space):
        return make(**arguments)
    return make(**{**arguments, "masked": True, "hidden": False})


class TestStridedStatistics:
    """The statistics with the strided second layer (M-STRIDE)."""

    @pytest.mark.parametrize(("make", "arguments", "kwargs", "options"), CASES)
    def test_they_are_those_of_the_full_grid_over_gamma(
        self,
        backend: Backend,
        make: Callable[..., Any],
        arguments: dict[str, Any],
        kwargs: dict[str, Any],
        options: SecondLayerOptions,
    ) -> None:
        """S3 and S4 of a strided band scale are the covariances of the full grid, their sums
        and, where the full grid of the same data centres them, their means over Γ ∩ w (M-WIN,
        M-COV), low-pass arms included (M-LOWPASS), with a mask in a tensor product
        (M-MASK-TENSORPROD) and without one; everything else is that of the full grid.

        A case without mask is compared with the same data under a mask that hides nothing,
        whose windows are 0/1 maps. Such a mask corrects every covariance, which the full grid
        of the case does not where it proves the means zero (a wavelet as last filter on a
        periodic block): there the strided scale takes no correction either (the proof of the
        full grid carried to Γ, decision of 23 December 2026), so the reference takes the
        centring rule of the default plan of the case, scale by scale, and the comparison stays
        to rounding."""
        data = make(**arguments)
        operator = _operator(data, options, **kwargs)
        scales = operator.plan.strided_scales
        assert scales
        windowed = _with_windows(make, arguments)
        rule = _operator(data, OFF, **kwargs).plan
        reference = _over_gamma(_operator(windowed, OFF, **kwargs), scales, windowed, rule)
        _assert_same(backend, _vector(operator, data), reference)

    @pytest.mark.parametrize(("make", "arguments", "kwargs", "options"), SLICED)
    @pytest.mark.usefixtures("_sliced_second_layer")
    def test_the_strided_convolution_equals_subsampling_and_the_layout_is_unchanged(
        self,
        backend: Backend,
        make: Callable[..., Any],
        arguments: dict[str, Any],
        kwargs: dict[str, Any],
        options: SecondLayerOptions,
    ) -> None:
        data = make(**arguments)
        operator = _operator(data, options, **kwargs)
        expected = _vector(operator, data)  # the full convolution, subsampled
        _loop._SUBSAMPLE_BY_SLICING = False  # the convolution at stride 2
        _scattering._loop.cache_clear()
        _assert_same(backend, _vector(operator, data), expected)
        # S1, S2, mean and var are those of the default computation, bit for bit, and the means
        # left out are the same: no coefficient appears or disappears with the stride.
        default = _operator(data, OFF, **kwargs)
        found, reference = operator.apply(data, norm="none"), default.apply(data, norm="none")
        for name in ("mean", "var", "S1", "S2"):
            assert np.array_equal(
                backend.to_numpy(found.full_grid(name)),
                backend.to_numpy(reference.full_grid(name)),
                equal_nan=True,
            )
        for name in ("S3", "S4"):
            assert np.array_equal(
                np.isnan(backend.to_numpy(found.full_grid(name))),
                np.isnan(backend.to_numpy(reference.full_grid(name))),
            )
        assert found.to_vector().shape == reference.to_vector().shape

    def test_the_windows_and_denominators_are_those_of_gamma(self) -> None:
        """The windows of the second layer and its denominators are those of Γ ∩ w: one pixel
        in two along each axis, from the even positions whatever the mask, the band map's window
        subsampled alike; the first layer keeps its windows."""
        data = _data_2d(masked=True, n=32)
        plan = _operator(data, SecondLayerOptions(stride=2, min_points=32)).plan
        reference = _operator(data, OFF).plan
        assert isinstance(plan, STPlanSingleDomain)
        assert plan.strided_scales == (0,)
        for triple, s4 in plan.s4.items():
            full = reference.s4[triple].weights
            if triple[2] == 0:
                assert np.array_equal(s4.weights, full[::2, ::2])
                assert s4.denominator == float(full[::2, ::2].sum()) >= 32
            else:
                assert s4.weights is full or np.array_equal(s4.weights, full)
                assert s4.denominator == reference.s4[triple].denominator
        for pair, s3 in plan.s3.items():
            full = reference.s3[pair].weights
            assert np.array_equal(s3.weights, full[::2, ::2] if pair[1] == 0 else full)
        maps = plan.second_layer[0]
        assert all(w.shape == (16, 16) for w in maps.windows)
        assert maps.band_window is not None
        assert np.array_equal(
            maps.windows[maps.band_window], reference.first_layer[0].weights[::2, ::2]
        )
        assert plan.first_layer[0].weights.shape == (32, 32)
        assert plan.s3.keys() == reference.s3.keys()
        assert plan.s4.keys() == reference.s4.keys()

    def test_a_strided_scale_takes_no_correction_where_the_full_grid_proves_its_means_zero(
        self,
    ) -> None:
        """Periodic data without mask: the full grid corrects nothing at the wavelet scales
        (M-COV, "What the plan centres"), and a strided scale follows it, the proof of the full
        grid carried to Γ (decision of 23 December 2026), in both geometries. So, at a strided
        scale, a mask that hides nothing, which corrects every covariance, no longer equals no
        mask to rounding: the two differ by the products of the means of the maps over Γ, small
        beside the coefficients (under 2 % of the largest S4 here), and equal elsewhere to
        rounding."""
        data = _data_2d(pbc=True, n=32)
        operator = _operator(data, FLOOR, L=2)
        plan, reference = operator.plan, _operator(data, OFF, L=2).plan
        assert reference.centring.regime == "proved" == plan.centring.regime
        assert plan.strided_scales == (0,)
        assert not plan.centring.corrects_second(0)
        assert 0 not in plan.centring.second_layer
        assert plan.centring.second_layer.keys() == reference.centring.second_layer.keys()
        product = _operator(
            _data_time_space(masked=False, pbc=(True, True)), FLOOR, **SCALES_TENSOR_PROD
        )
        assert product.plan.strided_scales
        assert all(
            (found.means is None) == (full.means is None)
            for found, full in zip(
                product.plan.loop.second_layer,
                _operator(
                    _data_time_space(masked=False, pbc=(True, True)), OFF, **SCALES_TENSOR_PROD
                ).plan.loop.second_layer,
                strict=True,
            )
        )
        # The values: no mask against a mask that hides nothing, S4 by band scale j3 (axis 5).
        hidden = _data_2d(masked=True, hidden=False, pbc=True, n=32)
        plain = np.asarray(operator.apply(data, norm="none").full_grid("S4"))
        masked = np.asarray(
            _operator(hidden, FLOOR, L=2).apply(hidden, norm="none").full_grid("S4")
        )
        rtol, atol = ROUNDING["float64"]
        scale = float(np.nanmax(np.abs(plain)))
        gap = np.nanmax(np.abs(np.take(plain, 0, 5) - np.take(masked, 0, 5)))
        assert 100 * atol * scale < gap < 0.02 * scale
        for j3 in (1, 2):
            np.testing.assert_allclose(
                np.take(masked, j3, 5), np.take(plain, j3, 5), rtol=rtol, atol=atol * scale
            )

    def test_the_floor_counts_the_valid_pixels_of_gamma_tensor_prod(self) -> None:
        """Time x space with the coast: the floor reads, for each scale, the smallest number of
        valid pixels of Γ among the windows of its pairs, a sum over the product grid (the valid
        pixels of Γ in the 2D block times the points of Γ in the 1D block); the denominators of
        a strided scale are these numbers, pair by pair, and the count of the warning the
        smallest of a scale left on the full grid; Γ starts at the first pixel of every axis
        whatever the mask."""
        data = _data_time_space()
        with (
            _options.use(stride=2),
            pytest.warns(UserWarning, match=r"j3=\(0, 1\) \(80 points\)") as caught,
        ):
            operator = STOperatorTensorProd(data, standardize=False, **SCALES_TENSOR_PROD)
        text = next(str(w.message) for w in caught if "strided second layer" in str(w.message))
        assert "leaves 6 band scale(s)" in text
        assert isinstance(operator.plan, STPlanTensorProd)
        plan: Any = operator.plan
        reference = _operator(data, OFF, **SCALES_TENSOR_PROD).plan
        assert plan.strided_scales == ((0, 0), (1, 0), (2, 0))
        nc, left = plan.n_channels, dict(plan.loop.unstrided)
        for found, full in zip(plan.loop.second_layer, reference.loop.second_layer, strict=True):
            assert found.s3_rows.tolist() == full.s3_rows.tolist()
            assert found.s4_rows.tolist() == full.s4_rows.tolist()
            # Γ ∩ w, from the default plan: the windows of the full grid at the even positions
            # of every axis, and the pixels each pair of the rows shares there.
            on_gamma = full.windows[:, ::2, ::2, ::2]
            arms, n_arms = on_gamma[np.asarray(full.arm_windows)], len(full.arms)
            first, second = full.s4_rows // (nc * n_arms * nc), (full.s4_rows // nc) % n_arms
            s3 = (arms[full.s3_rows // (nc * nc)] * on_gamma[full.band_window]).sum(axis=(1, 2, 3))
            s4 = (arms[first] * arms[second]).sum(axis=(1, 2, 3))
            # The mask is constant along time: the points of Γ in the 1D block times the valid
            # pixels of Γ in the 2D block.
            in_space = (arms[first][:, 0] * arms[second][:, 0]).sum(axis=(1, 2))
            assert np.array_equal(s4, on_gamma.shape[1] * in_space)
            counts = [*s3.tolist(), *s4.tolist()]
            if found.stride == 1:
                assert np.array_equal(found.windows, full.windows)
                assert np.array_equal(found.s3_denominators, full.s3_denominators)
                assert np.array_equal(found.s4_denominators, full.s4_denominators)
                assert not counts or left[found.j3] == int(min(counts)) < 256
                continue
            assert min(counts) >= 256.0
            assert np.array_equal(found.s3_denominators, s3)
            assert np.array_equal(found.s4_denominators, s4)
            assert {w.tobytes() for w in found.windows} == {w.tobytes() for w in on_gamma}
            assert found.means is not None
            assert found.means.band_window is not None
        assert plan.loop.empty == reference.loop.empty
        assert plan.loop.one_pixel == reference.loop.one_pixel
        assert plan.loop.zero == reference.loop.zero


# ---------------------------------------------------------------------- the floor


class TestFloor:
    """The floor of the stride (decision of 7 December 2026): a band scale whose smallest S3 or
    S4 window keeps fewer than ``min_points`` points on Γ is computed on the full grid, bit for
    bit as without the option, with one warning naming it and its count."""

    def test_2d_strides_the_band_scales_above_the_floor_and_warns(self) -> None:
        data = _data_2d(pbc=True, n=32)  # on Γ: 16 x 16 = 256 points at j3 = 0, 8 x 8 at j3 = 1
        with (
            _options.use(stride=2),
            pytest.warns(UserWarning, match=r"j3=1 \(64 points\), j3=2 \(64 points\)") as found,
        ):
            operator = STOperator(data, 2, 2, compute_PS=False, standardize=False)
        assert len(found) == 1
        assert "leaves 2 band scale(s)" in str(found[0].message)
        plan = operator.plan
        assert isinstance(plan, STPlanSingleDomain)
        assert plan.strided_scales == (0,)
        assert (plan.stride_of(0), plan.stride_of(1), plan.stride_of(2)) == (2, 1, 1)
        assert plan.s4[(0, 0, 0)].denominator == 256.0  # Γ of level 0, 16 x 16
        assert plan.s4[(0, 0, 1)].denominator == 256.0  # the full grid of level 1, 16 x 16
        reference = _operator(data, OFF, L=2).apply(data, norm="none")
        strided = operator.apply(data, norm="none")
        # The j3 axis of the full grids: S3 is (Nb, c1, c2, j2, j3, l2, l3), S4 (Nb, c1, c2,
        # j1, j2, j3, l1, l2, l3).
        for name, axis in (("S3", 4), ("S4", 5)):
            before, after = (
                np.asarray(reference.full_grid(name)),
                np.asarray(strided.full_grid(name)),
            )
            for j3 in (1, 2):
                assert np.array_equal(
                    np.take(before, j3, axis), np.take(after, j3, axis), equal_nan=True
                )
            assert not np.array_equal(
                np.take(before, 0, axis), np.take(after, 0, axis), equal_nan=True
            )

    def test_a_lower_floor_strides_every_band_scale_without_a_warning(self) -> None:
        data = _data_2d(pbc=True, n=32)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with _options.use(stride=2, min_points=64):
                plan = STOperator(data, 2, 2, compute_PS=False, standardize=False).plan
            without = STOperator(data, 2, 2, compute_PS=False, standardize=False).plan
        assert isinstance(plan, STPlanSingleDomain)
        assert isinstance(without, STPlanSingleDomain)
        assert plan.strided_scales == (0, 1, 2)
        assert without.strided_scales == ()

    def test_tensor_prod_strides_the_scales_above_the_floor_and_warns(self) -> None:
        data = _data_16_tensor_prod()
        with (
            _options.use(stride=2),
            pytest.warns(UserWarning, match=r"j3=\(0, 1\) \(128 points\)") as found,
        ):
            operator = STOperatorTensorProd(data, standardize=False, **SCALES_TENSOR_PROD)
        assert len(found) == 1
        plan = operator.plan
        assert isinstance(plan, STPlanTensorProd)
        assert plan.strided_scales == ((0, 0),)
        assert [s.stride for s in plan.loop.second_layer] == [2, *(1,) * 8]
        assert [j3 for j3, _ in plan.loop.unstrided] == [s.j3 for s in plan.loop.second_layer[1:]]

    @pytest.mark.parametrize(
        "make", [_data_16_tensor_prod, _data_time_space], ids=["pbc", "time-space-coast"]
    )
    def test_the_scales_below_the_floor_keep_the_values_of_the_full_grid(
        self, make: Callable[[], Any]
    ) -> None:
        """Bit for bit, with the default floor: the chains of a prefix read at both strides do
        not touch the values of the scales left on the full grid, with a mask and an open block
        too."""
        data = make()
        operator = _operator(data, FLOOR, **SCALES_TENSOR_PROD)
        strided = operator.apply(data, norm="none")
        reference = _operator(data, OFF, **SCALES_TENSOR_PROD).apply(data, norm="none")
        scales = operator.plan.strided_scales
        assert scales
        # The axes of the full grids: Nb, c1, c2, then j2, j3 for S3 and j1, j2, j3 for S4, two
        # axes each, then the orientations.
        for name, lead in (("S3", 5), ("S4", 7)):
            before, after = (
                np.asarray(reference.full_grid(name)),
                np.asarray(strided.full_grid(name)),
            )
            assert np.array_equal(np.isnan(before), np.isnan(after))
            for j3 in (s.j3 for s in operator.plan.loop.second_layer):
                kept = (slice(None),) * lead + j3
                same = np.array_equal(before[kept], after[kept], equal_nan=True)
                assert same == (j3 not in scales)


# ---------------------------------------------------------------------- differentiation


class TestDifferentiation:
    """With the strided second layer, the statistics stay a differentiable function of the
    field: the JVP against central differences (first order, fast tier; on JAX the 2D case
    alone, the tensor product in the full tier) and the HVP (second order, full tier), on both
    backends."""

    @staticmethod
    def _function(
        data: Any, options: SecondLayerOptions = LOWEST, **kwargs: Any
    ) -> tuple[Any, Any]:
        if not kwargs:
            kwargs = SCALES_TENSOR_PROD if data._geometry == "tensor_prod" else {"L": 2}
        operator = _operator(data, options, **kwargs)
        assert operator.plan.strided_scales

        def function(array: Any) -> Any:
            return estel.functional.scattering(
                data.with_array(array), operator.plan, operator.filters, norm="none"
            ).to_vector()

        return data.array, function

    @pytest.mark.parametrize(
        ("make", "options"),
        [
            pytest.param(
                lambda: _data_2d(masked=True, n=32), LOWEST, id="2d-open-coast", marks=JAX_SMOKE
            ),
            # Time x space with the coast and a floor of 64 points: (0, 0), (0, 1), (0, 2),
            # (1, 0) and (2, 0) strided, the four others not, so the time block is filtered at
            # both strides, and a strided chain is downsampled along space, with its maps on Γ.
            pytest.param(
                _data_time_space, SecondLayerOptions(stride=2, min_points=64), id="time-space-coast"
            ),
        ],
    )
    def test_jvp_matches_finite_differences(
        self, backend: Backend, make: Any, options: SecondLayerOptions
    ) -> None:
        x, function = self._function(make(), options)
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
        [lambda: _data_2d(masked=True, n=32), lambda: _data_time_space(n=16)],
        ids=["2d-open-coast", "time-space-coast"],
    )
    def test_hvp_matches_finite_differences(self, backend: Backend, make: Any) -> None:
        """Slow: second order through the whole loop, which JAX compiles (reference, §5.4)."""
        x, function = self._function(make())
        function = backend.jit(function)
        v = backend.asarray(_field(tuple(x.shape), 1), "float64")
        weights = backend.asarray(_field(tuple(function(x).shape), 2), "float64")

        def scalar(array: Any) -> Any:
            return backend.xp.sum(function(array) * weights)

        gradient = backend.value_and_grad(scalar)
        hvp = backend.hvp(scalar, x, v)
        expected = _central_difference(backend, lambda a: gradient(a)[1], x, v)
        np.testing.assert_allclose(backend.to_numpy(hvp), expected, rtol=RTOL, atol=ATOL)
