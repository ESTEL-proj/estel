"""The internal ``WaveletOperatorSingleDomain`` (reference, §2.3; transfer document, Part II, §12.5;
task T2.10): its functions against the geometry hooks and the maths entries they implement.

The hooks are tested against NumPy references in ``test_hooks.py``, the mask maps in
``test_masks.py`` and the weights of every mean of a plan in ``tests/scattering/test_plan.py``;
here the wavelet operator is checked to call them with the right tables, maps and levels, so
the comparisons are exact. Its derivatives are in ``tests/differentiation/``.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data, Data1D, Data2D, DataHealpix
from estel.backend._protocol import Backend
from estel.data._base import DownsampleWeights
from estel.data._masks import build_mask_maps_cartesian
from estel.data._moments import modulus
from estel.wavelets._banks_cartesian import (
    bump_steerable_1d,
    bump_steerable_2d,
    smoothing_kernel_cartesian,
)
from estel.wavelets._operator import (
    COMPLEX,
    WaveletFilters,
    WaveletOperator,
    WaveletOperatorSingleDomain,
    WaveletPlan,
    WaveletPlanCartesian,
    WaveletPlanSingleDomain,
    _wavelet_plan_cartesian,
    build_wavelet_filters_cartesian,
    build_wavelet_plan_single_domain,
)

GEOMETRIES: dict[int, type[Data]] = {2: Data2D, 1: Data1D}
N = 16


def _data(ndim: int, pbc: bool, masked: bool = False, lead: tuple[int, ...] = (2, 3)) -> Data:
    """Seeded data; the mask, two pixels in a row along each axis, is far from the borders."""
    mask = None
    if masked:
        mask = np.zeros((N,) * ndim, dtype=bool)
        mask[(slice(6, 8),) * ndim] = True
    field = np.random.default_rng(0).standard_normal((*lead, *(N,) * ndim))
    return GEOMETRIES[ndim](field, mask=mask, pbc=pbc)


def _equal(backend: Backend, actual: Any, expected: Any) -> None:
    np.testing.assert_array_equal(backend.to_numpy(actual), backend.to_numpy(expected))


def _dtype(backend: Backend, x: Any) -> Any:
    return "float64" if x.dtype == backend.xp.float64 else "float32"


@pytest.mark.maths("M-W1", "M-WAV-2D", "M-WAV-1D")
@pytest.mark.parametrize("pbc", [True, False])
@pytest.mark.parametrize("ndim", [2, 1])
def test_apply_is_the_hook_conv_with_the_bank_of_the_geometry(
    backend: Backend, ndim: int, pbc: bool
) -> None:
    """``apply(x, j)`` is ``_conv`` with the bump-steerable bank, on the field and, with the
    orientation axis of a first convolution kept, on the first layer: W x, then ψ ⋆ |W x|.
    The orientation of the convolution is right after the batch axis, in both layers (transfer
    document, Part III, §19.12, point 2)."""
    data = _data(ndim, pbc)
    L = 2  # noqa: N806
    operator = WaveletOperatorSingleDomain(data, 2, L)
    x = data.array
    bank = bump_steerable_2d(L) if ndim == 2 else bump_steerable_1d(conjugate=True)
    kernels = backend.asarray(bank, COMPLEX[_dtype(backend, x)])
    w = operator.apply(x, 0)
    assert tuple(w.shape) == (2, L, 3, *(N,) * ndim)
    _equal(backend, w, data._conv(x, kernels, 0))

    u = operator.downsample(modulus(w), 0, history=(0,))
    v = operator.apply(u, 1)
    half = (N // 2,) * ndim
    assert tuple(v.shape) == (2, L, L, 3, *half)  # (Nb, L2, L1, Nc, *spatial)
    xp = backend.xp
    flat = data._conv(xp.reshape(u, (2, L * 3, *half)), kernels, 1)
    _equal(backend, v, xp.reshape(flat, (2, L, L, 3, *half)))


@pytest.mark.maths("M-DOWN", "M-DOWN-MASK", "M-MASK")
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("ndim", [2, 1])
def test_downsample_is_the_hook_step_with_the_maps_of_its_level(
    backend: Backend, ndim: int, masked: bool
) -> None:
    """``downsample(x, level)`` is ``_downsample`` with the smoothing kernel and, with missing
    values, the valid pixels where the chain of the map starts, then nothing: numerators
    (M-DOWN-MASK2). ``reweight`` multiplies the numerator of a level by 1 / (1 - f) there, and
    returns the map itself where its chain starts. For the field, and for first-layer data, with
    the ``history`` of the map."""
    data = _data(ndim, pbc=False, masked=masked)
    operator = WaveletOperatorSingleDomain(data, 3, 1)
    x = data.array
    dtype = _dtype(backend, x)
    s = backend.asarray(smoothing_kernel_cartesian(ndim), dtype)
    maps = None
    if data.mask is not None:
        maps = build_mask_maps_cartesian(
            data.mask,
            (0, 1, 2),
            smoothing_kernel_cartesian(ndim),
            5,
            type(data)._nan_threshold,
            pbc=False,
        )

    def start(invalid: NDArray[np.bool_] | None) -> DownsampleWeights:
        return DownsampleWeights(
            s, None if invalid is None else backend.asarray(~invalid, "bool")
        )

    def values(numerator: Any, reweight: NDArray[np.float64] | None) -> Any:
        return numerator if reweight is None else numerator * backend.asarray(reweight, dtype)

    x1 = operator.downsample(x, 0)
    _equal(backend, x1, data._downsample(x, start(None if maps is None else maps.full_res), 0))
    x2 = operator.downsample(x1, 1)
    _equal(backend, x2, data._downsample(x1, start(None), 1))
    assert tuple(x2.shape) == (2, 3, *(N // 4,) * ndim)
    assert operator.reweight(x, 0) is x
    for level, numerator in ((1, x1), (2, x2)):
        expected = values(numerator, None if maps is None else maps.smooth_reweight[level])
        _equal(backend, operator.reweight(numerator, level), expected)

    u = modulus(operator.apply(x, 0))[:, 0]
    u1 = operator.downsample(u, 0, history=(0,))
    _equal(backend, u1, data._downsample(u, start(None if maps is None else maps.layer1[0]), 0))
    u2 = operator.downsample(u1, 1, history=(0,))
    _equal(backend, u2, data._downsample(u1, start(None), 1))
    assert operator.reweight(u, 0, history=(0,)) is u
    expected = values(u2, None if maps is None else maps.wav_reweight[(2, 0)])
    _equal(backend, operator.reweight(u2, 2, history=(0,)), expected)


@pytest.mark.maths("M-CROP", "M-MASK", "M-MEAN")
def test_mean_weights_are_the_crop_times_the_union_of_the_masks() -> None:
    """The weights of a covariance: the crop of the larger width of its operands (M-CROP),
    0 on the union of their masks (M-MASK); ``None`` when no pixel is left (OP-3), with no
    warning here: a width too large for the grid is never reduced (OP-13 removed)."""
    mask = np.zeros((32, 32), dtype=bool)
    mask[20:22, 20:22] = True
    large = Data2D(np.zeros((32, 32)), mask=mask, pbc=False)
    operator = WaveletOperatorSingleDomain.from_parts(
        large, build_wavelet_plan_single_domain(large, 2, 4)
    )
    plan = operator.plan
    assert plan.masks is not None
    assert (plan.crop_width((0, 1), 1), plan.crop_width((1,), 1)) == (3, 2)
    found = operator.mean_weights({"s3": (((0, 1), (1,)), 1), "field": (((),), 0)})
    s3, field = found["s3"], found["field"]
    assert s3 is not None
    assert field is not None
    crop = np.pad(np.ones((10, 10)), 3)
    invalid = plan.masks.layer2[(1, 0)] | plan.masks.layer1[1]
    np.testing.assert_array_equal(s3.weights, np.where(invalid, 0.0, crop))
    assert (s3.level, s3.border, s3.denominator) == (1, 3, s3.weights.sum())
    assert 0 < s3.denominator < 100  # the crop keeps 10 x 10 pixels, the mask removes some
    np.testing.assert_array_equal(field.weights, (~mask).astype(float))

    data = _data(2, pbc=False, masked=True)
    small = WaveletOperatorSingleDomain.from_parts(
        data, build_wavelet_plan_single_domain(data, 3, 4)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        empty = small.mean_weights({"a": (((0, 2),), 2), "b": (((1, 2),), 2)})
    assert empty == {"a": None, "b": None}  # 4 x 4 pixels: widths 2 and 3 leave none


def test_static_part_gives_the_levels_and_is_hashable() -> None:
    """The static part: the shape of each level, the low-pass filter of 2D data (M-LOWPASS), and an
    identity by value, so that the ``STPlan`` that holds it can be a static argument."""
    data = _data(2, pbc=True, masked=True)
    plan = build_wavelet_plan_single_domain(data, 3)
    assert (plan.J, plan.L, plan.kernel_size, plan.levels) == (3, 4, 5, (0, 1, 2))
    assert plan.level_shapes == ((16, 16), (8, 8), (4, 4))
    assert (plan.has_lowpass, plan.lowpass_level) == (True, 2)
    same = build_wavelet_plan_single_domain(_data(2, pbc=True, masked=True, lead=(1, 1)), 3, 4)
    assert plan == same
    assert hash(plan) == hash(same)
    assert plan != build_wavelet_plan_single_domain(data, 2)
    assert plan != build_wavelet_plan_single_domain(_data(2, pbc=True), 3)


@pytest.mark.parametrize(
    "abstract", [WaveletPlan, WaveletPlanSingleDomain, WaveletFilters, WaveletOperator]
)
def test_an_abstract_class_of_the_wavelets_cannot_be_built(abstract: type) -> None:
    """The roots of the wavelet plans, filters and operators, and the plan of single-domain
    data, are abstract (reference, §2.3.1): building one raises, and says what to build instead."""
    with pytest.raises(TypeError, match=r"abstract class of the wavelet .* estel\.STOperator"):
        abstract()


def test_the_single_domain_operator_is_a_wavelet_operator() -> None:
    """It gives the members its root declares: its levels and their shapes, those of its plan; the
    low-pass filter of HEALPix data keeps the pixels of its level (maths.md M-LOWPASS), and a plan
    without the low-pass scale, which only tests build (every plan of ESTEL has one, M-LP),
    raises."""
    data = _data(2, pbc=True, lead=(1, 1))
    operator = WaveletOperatorSingleDomain.from_parts(
        data, build_wavelet_plan_single_domain(data, 3)
    )
    assert isinstance(operator, WaveletOperator)
    assert operator.levels == (0, 1, 2)
    assert [operator.level_shape(d) for d in operator.levels] == [(16, 16), (8, 8), (4, 4)]
    with pytest.raises(ValueError, match=r"the levels are 0 … 2"):
        operator.level_shape(3)
    sphere = DataHealpix(np.zeros((1, 1, 48)))
    assert WaveletOperatorSingleDomain(sphere, 1).lowpass(sphere.array, 0).shape == (1, 1, 48)
    plain = _wavelet_plan_cartesian(
        Data2D, (16, 16), True, None, 3, 4, "bump_steerable", 5, lowpass=False
    )
    with pytest.raises(ValueError, match=r"this plan has no low-pass filter"):
        WaveletOperatorSingleDomain.from_parts(
            data, plain, build_wavelet_filters_cartesian(plain, data.backend, "float64", None)
        ).lowpass(data.array, 2)


def test_wavelet_operator_rejects_bad_arguments(backend: Backend) -> None:
    data = _data(1, pbc=True, lead=(1, 1))
    operator = WaveletOperatorSingleDomain(data, 3)
    x = data.array
    with pytest.raises(ValueError, match="level 1 first"):
        operator.apply(x, 1)  # a map at level 0
    with pytest.raises(ValueError, match="scales 0 … 2"):
        operator.apply(x, 3)
    with pytest.raises(ValueError, match="levels 0 … 1"):
        operator.downsample(x, 2)
    with pytest.raises(ValueError, match=r"history=\(1,\)"):
        operator.downsample(x, 0, history=(1,))
    with pytest.raises(ValueError, match="never downsampled"):
        operator.downsample(x, 0, history=(0, 0))
    with pytest.raises(TypeError, match="tuple of the"):
        operator.downsample(x, 0, history=0)  # type: ignore[arg-type]
    static = WaveletOperatorSingleDomain.from_parts(data, operator.plan)
    with pytest.raises(ValueError, match="static part only"):
        static.apply(x, 0)
    with pytest.raises(AttributeError, match="immutable"):
        operator.plan = static.plan  # type: ignore[misc]
    with pytest.raises(ValueError, match="bump_steerable"):
        WaveletOperatorSingleDomain(data, 3, wavelet="morlet")
    with pytest.raises(ValueError, match="L = 2"):
        WaveletOperatorSingleDomain(data, 3, 3)
    with pytest.raises(ValueError, match=r"2\^\(J-1\)"):
        WaveletOperatorSingleDomain(data, 6)
    with pytest.raises(TypeError, match="Data object"):
        build_wavelet_plan_single_domain(np.zeros(16))  # type: ignore[arg-type]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plan = operator.plan
        assert isinstance(plan, WaveletPlanCartesian)  # the plan of 1D and 2D data
        filters = build_wavelet_filters_cartesian(plan, data.backend, "float64", None)
    assert tuple(filters.kernels.shape) == (1, 5)
    assert not filters.chain_valid
    assert not filters.chain_reweight
    assert not filters.lowpass_reweight
