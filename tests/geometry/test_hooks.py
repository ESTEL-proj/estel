"""The Cartesian geometry hooks ``_conv`` and ``_downsample`` (transfer document, Part II, §12.4;
maths.md M-CONV, M-W1, M-DOWN, M-DOWN-MASK; task T2.2).

Run on the backend and dtype of the test run, against a NumPy float64 reference written here:
padding (circular if ``pbc``, replicate otherwise), then a correlation without flipping the
kernel. Tolerances: reference, §5.2 (``docs/agents/testing.md``), float32 rtol 1e-4 / atol 1e-6,
float64 rtol 1e-10 / atol 1e-12, with atol relative to the largest expected modulus.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data, Data1D, Data2D
from estel.backend._protocol import Backend, DType
from estel.data._base import DownsampleWeights
from estel.data._masks import build_mask_maps_cartesian
from estel.wavelets._banks_cartesian import (
    bump_steerable_1d,
    bump_steerable_2d,
    smoothing_kernel_cartesian,
)
from tests._tolerances import COMPLEX, ROUNDING

GEOMETRIES = {2: Data2D, 1: Data1D}


def _assert_close(backend: Backend, actual: Any, expected: NDArray[Any], dtype: str) -> None:
    rtol, atol = ROUNDING[dtype]
    got = np.asarray(backend.to_numpy(actual))
    assert got.shape == expected.shape
    scale = float(np.abs(expected).max()) or 1.0
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol * scale)


def _geometry(ndim: int, n: int, pbc: bool) -> Data:
    return GEOMETRIES[ndim](np.zeros((n,) * ndim), pbc=pbc)


def _field(shape: tuple[int, ...], seed: int = 0, complex_: bool = False) -> NDArray[Any]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape)
    return x + 1j * rng.standard_normal(shape) if complex_ else x


def _bank(ndim: int) -> NDArray[np.complex128]:
    return bump_steerable_2d(4) if ndim == 2 else bump_steerable_1d(conjugate=True)


def _correlate(
    a: NDArray[Any], k: NDArray[Any], before: int, after: int, pbc: bool, stride: int
) -> NDArray[Any]:
    """NumPy reference: pad every spatial axis (the last k.ndim), correlate, keep one in stride."""
    d = k.ndim
    widths = [(0, 0)] * (a.ndim - d) + [(before, after)] * d
    padded = np.pad(a, widths, mode="wrap" if pbc else "edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k.shape, axis=tuple(range(-d, 0)))
    index: tuple[Any, ...] = (Ellipsis, *[slice(None, None, stride)] * d, *[slice(None)] * d)
    windows = windows[index]
    return np.tensordot(windows, k, axes=(tuple(range(-d, 0)), tuple(range(d))))


@pytest.mark.dtype
@pytest.mark.maths("M-CONV", "M-W1")
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("pbc", [True, False])
@pytest.mark.parametrize("ndim", [2, 1])
def test_conv_is_padded_correlation(
    backend: Backend, dtype: DType, ndim: int, pbc: bool, complex_input: bool
) -> None:
    data = _geometry(ndim, 16, pbc)
    kernels = _bank(ndim)
    x = _field((2, 3) + (16,) * ndim, complex_=complex_input)
    in_dtype = COMPLEX[dtype] if complex_input else dtype
    out = data._conv(backend.asarray(x, in_dtype), backend.asarray(kernels, COMPLEX[dtype]), 0)
    # One output per orientation, right after the batch axis: (Nb, L, Nc, *spatial).
    expected = np.stack([_correlate(x, k, 2, 2, pbc, 1) for k in kernels], axis=1)
    _assert_close(backend, out, expected, dtype)
    assert np.asarray(backend.to_numpy(out)).dtype == np.dtype(COMPLEX[dtype])


@pytest.mark.maths("M-CONV")
def test_conv_does_not_depend_on_level(backend: Backend, dtype: DType) -> None:
    data = _geometry(2, 8, True)
    x = backend.asarray(_field((1, 1, 8, 8)), dtype)
    k = backend.asarray(_bank(2), COMPLEX[dtype])
    np.testing.assert_array_equal(
        backend.to_numpy(data._conv(x, k, 0)), backend.to_numpy(data._conv(x, k, 3))
    )


def test_conv_rejects_a_real_or_misshaped_bank(backend: Backend, dtype: DType) -> None:
    data = _geometry(2, 8, True)
    x = backend.asarray(_field((1, 1, 8, 8)), dtype)
    with pytest.raises(TypeError, match="complex wavelet bank"):
        data._conv(x, backend.asarray(np.ones((4, 5, 5)), dtype), 0)
    with pytest.raises(TypeError, match="complex wavelet bank"):
        data._conv(x, backend.asarray(_bank(1), COMPLEX[dtype]), 0)
    with pytest.raises(ValueError, match="spatial axis"):
        data._conv(
            backend.asarray(_field((8, 8)), dtype), backend.asarray(_bank(2), "complex128"), 0
        )


@pytest.mark.maths("M-DOWN")
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("pbc", [True, False])
@pytest.mark.parametrize("ndim", [2, 1])
def test_downsample_is_strided_correlation_with_the_smoothing_kernel(
    backend: Backend, dtype: DType, ndim: int, pbc: bool, complex_input: bool
) -> None:
    data = _geometry(ndim, 16, pbc)
    s = smoothing_kernel_cartesian(ndim)
    x = _field((2, 3) + (16,) * ndim, complex_=complex_input)
    in_dtype = COMPLEX[dtype] if complex_input else dtype
    out = data._downsample(
        backend.asarray(x, in_dtype), DownsampleWeights(backend.asarray(s, dtype)), 0
    )
    # Padded by 2 before and 3 after, stride 2 (M-DOWN, OP-2).
    _assert_close(backend, out, _correlate(x, s, 2, 3, pbc, 2), dtype)


@pytest.mark.maths("M-DOWN-MASK")
@pytest.mark.parametrize("pbc", [True, False])
@pytest.mark.parametrize("ndim", [2, 1])
def test_masked_downsample_zeroes_invalid_inputs_and_reweights(
    backend: Backend, dtype: DType, ndim: int, pbc: bool
) -> None:
    """M-DOWN-MASK with the static maps of ``_masks.py``: NaN at missing pixels are never read,
    in the values or in the gradient (OP-27)."""
    n = 16
    rng = np.random.default_rng(3)
    mask = rng.random((n,) * ndim) < 0.15
    data = GEOMETRIES[ndim](np.zeros((n,) * ndim), mask=mask, pbc=pbc)
    s = smoothing_kernel_cartesian(ndim)
    maps = build_mask_maps_cartesian(mask, (0, 1), s, 5, data._nan_threshold, pbc)
    field = _field((2, 1) + (n,) * ndim)
    x = np.where(mask, np.nan, field)
    weights = DownsampleWeights(
        backend.asarray(s, dtype),
        backend.asarray(~mask, "bool"),
        backend.asarray(maps.smooth_reweight[1], dtype),
    )
    out = data._downsample(backend.asarray(x, dtype), weights, 0)
    expected = _correlate(np.where(mask, 0.0, field), s, 2, 3, pbc, 2) * maps.smooth_reweight[1]
    _assert_close(backend, out, expected, dtype)

    xp = backend.xp
    _, grad = backend.value_and_grad(lambda a: xp.sum(data._downsample(a, weights, 0)))(
        backend.asarray(x, dtype)
    )
    grad = np.asarray(backend.to_numpy(grad))
    assert np.isfinite(grad).all()
    assert (grad[..., mask] == 0.0).all()


def test_downsample_rejects_bad_inputs(backend: Backend, dtype: DType) -> None:
    data = _geometry(2, 8, True)
    s = backend.asarray(smoothing_kernel_cartesian(2), dtype)
    x = backend.asarray(_field((1, 1, 8, 8)), dtype)
    with pytest.raises(ValueError, match="smoothing_kernel_cartesian"):
        data._downsample(
            x, DownsampleWeights(backend.asarray(smoothing_kernel_cartesian(1), dtype)), 0
        )
    with pytest.raises(ValueError, match="or neither"):
        data._downsample(
            x, DownsampleWeights(s, valid=backend.asarray(np.ones((8, 8), bool), "bool")), 0
        )
    odd = _geometry(2, 6, True)
    with pytest.raises(ValueError, match="divisible by 2"):
        odd._downsample(
            backend.asarray(_field((1, 1, 6, 6))[..., :5, :5], dtype), DownsampleWeights(s), 0
        )


def test_mother_class_hooks_say_to_override() -> None:
    with pytest.raises(NotImplementedError, match="overrides"):
        Data._conv(None, None, None, 0)  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError, match="overrides"):
        Data._downsample(None, None, None, 0)  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError, match="overrides"):
        Data._crop_weights(None, 0, 0)  # type: ignore[arg-type]


@pytest.mark.maths("M-SYN-NYQ")
def test_pre_filter_of_syntheses_is_the_hook_of_2d_data(backend: Backend) -> None:
    """``_nyquist_filter`` (transfer document, Part II, §12.4): the filter of M-SYN-NYQ on 2D data;
    on 1D data, which have no synthesis in ESTEL 1.0.0, the hook of the mother class, whose error
    says what to synthesise instead."""
    from estel.data._cartesian import nyquist_filter

    x = backend.asarray(np.random.default_rng(0).standard_normal((1, 1, 8, 8)), "float64")
    data = Data2D(x, pbc=True)
    np.testing.assert_array_equal(
        backend.to_numpy(data._nyquist_filter(x)), backend.to_numpy(nyquist_filter(backend, x))
    )
    with pytest.raises(NotImplementedError, match=r"Data1D has no pre-filter.*Synthesise"):
        Data1D(np.zeros(8), pbc=True)._nyquist_filter(x)


@pytest.mark.maths("M-BORDER")
@pytest.mark.parametrize("pbc", [False, True])
@pytest.mark.parametrize("ndim", sorted(GEOMETRIES))
@pytest.mark.parametrize(("level", "border"), [(0, 0), (0, 2), (1, 3), (2, 1)])
def test_crop_weights_remove_border_pixels(ndim: int, level: int, border: int, pbc: bool) -> None:
    """0 on ``border`` pixels at both ends of every spatial axis at ``level``, 1 elsewhere
    (STL ``_crop``), whatever ``pbc``: the plan passes a border of 0 for periodic data."""
    weights = _geometry(ndim, 32, pbc)._crop_weights(level, border)
    n = 32 // 2**level
    axis = np.zeros(n)
    axis[border : n - border] = 1.0
    expected = axis if ndim == 1 else np.multiply.outer(axis, axis)
    assert weights.dtype == np.float64
    np.testing.assert_array_equal(weights, expected)


@pytest.mark.maths("M-BORDER2")
@pytest.mark.parametrize("ndim", sorted(GEOMETRIES))
def test_crop_weights_never_reduce_a_border_too_large(ndim: int) -> None:
    """M-BORDER2: a width with 2·width ≥ min N leaves no pixel, with no warning: the reduction
    of OP-13 is removed on 1D and 2D data, and the mean is empty (OP-3)."""
    data = _geometry(ndim, 32, pbc=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert data._crop_weights(3, 2).sum() == 0  # 4 pixels per axis at level 3
        assert data._crop_weights(4, 5).sum() == 0
        assert data._crop_weights(2, 3).sum() == 2**ndim  # 8 pixels: 2·3 < 8


@pytest.mark.maths("M-BORDER-TENSORPROD")
@pytest.mark.parametrize("ndim", sorted(GEOMETRIES))
def test_crop_weights_of_a_block_reduce_a_border_too_large_with_a_warning(ndim: int) -> None:
    """OP-13 along the axes of a block of a tensor product, until LF57 reaches tensor
    products: a border with 2·border ≥ min N is reduced to ⌊(min N - 1)/2⌋, as in STL."""
    along = GEOMETRIES[ndim]._crop_weights_along
    shape = (32,) * ndim
    with pytest.warns(UserWarning, match="OP-13"):
        weights = along(shape, 3, 2, owner="Block.crop")  # 4 pixels per axis at level 3
    assert weights.sum() == 2**ndim  # border 1: the 2 central pixels on each axis
    with pytest.warns(UserWarning, match="OP-13"):
        assert along(shape, 4, 5, owner="Block.crop").sum() == 2**ndim  # border 0


def test_crop_weights_reject_bad_arguments() -> None:
    data = _geometry(2, 32, pbc=False)
    with pytest.raises(ValueError, match="level"):
        data._crop_weights(-1, 0)
    with pytest.raises(ValueError, match="border"):
        data._crop_weights(0, -1)
    with pytest.raises(ValueError, match="divisible"):
        data._crop_weights(6, 0)  # 32 is not divisible by 2^6
