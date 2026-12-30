"""Derivatives of the statistics of tensor products (task T3.2, issue #23; reference, §3.2.2;
maths.md M-S-TENSORPROD, M-LP, M-NORM-TENSORPROD).

The function differentiated is ``estel.functional.scattering`` on a ``DataTensorProd``, seen as
a real function of the data array: ``to_vector`` of its statistics with ``norm="self"``, so that
the reference, the centred scale with the low-pass filter in every block (OP-42) and the Gram
products of the second layer (M-GRAM) are all in it. ``[2D, 1D]``, 8 x 8 x 4, the 2D block open,
two channels with their cross terms, J = (2, 1). The JVP through the L0 primitives
(``Backend.jvp``) is compared with central differences in the fast tier, and the Hessian-vector
product (``Backend.hvp``) in the full tier, in float64, with the tolerances of
``[differentiation.float64]`` in ``tests/tolerances.toml``; the Hessian-vector product also with
a mask on the 2D block, constant in time, and with a mask that varies along both blocks (LF8). On
two 1D blocks, both also where every covariance is corrected for the means of its maps (LF33,
M-COV).

Since LF6 the vectors hold the low-pass filter of every block in S3 and S4 (M-LOWPASS), so the
derivatives flow through it, at second order on PyTorch and JAX with both masks. In these five
configurations the plan leaves out no term as 0 whatever the data, and the gradient of the sum of
the squared low-pass terms of S3 and S4 (j3 at J_a in some block) is not 0 (measured with PyTorch
when LF6 was written).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

import estel
from estel import Data1D, Data2D, DataTensorProd, STOperatorTensorProd
from estel.backend._protocol import Backend
from tests._tolerances import differentiation_tolerance
from tests.differentiation.test_scattering import _central_difference

# [differentiation.float64] of tests/tolerances.toml (reference, §5.2).
RTOL, ATOL = differentiation_tolerance()

pytestmark = pytest.mark.maths("M-S-TENSORPROD", "M-LP", "M-NORM-TENSORPROD")


def _function(backend: Backend) -> tuple[Any, Any]:
    field = np.random.default_rng(0).standard_normal((1, 2, 8, 8, 4)) + 0.2
    data = DataTensorProd(field, [Data2D, Data1D], pbc=[False, True])
    return _differentiated(data, [2, 1])


def _differentiated(
    data: DataTensorProd, scales: list[int], compute_ps: bool = False
) -> tuple[Any, Any]:
    """The array of ``data`` and ``to_vector`` of its statistics, ``norm="self"``, as a
    function of that array; with ``compute_ps``, the power spectrum included."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3
        operator = STOperatorTensorProd(data, scales, standardize=False, compute_PS=compute_ps)

    def function(array: Any) -> Any:
        return estel.functional.scattering(
            data.with_array(array), operator.plan, operator.filters, norm="self"
        ).to_vector()

    return data.array, function


def _direction(backend: Backend, like: Any, seed: int) -> Any:
    values = np.random.default_rng(seed).standard_normal(tuple(like.shape))
    return backend.asarray(values, "float64")


def test_jvp_matches_finite_differences(backend: Backend) -> None:
    """``Backend.jvp`` of every coefficient against central differences."""
    x, function = _function(backend)
    v = _direction(backend, x, 1)
    _, tangent = backend.jvp(function, (x,), (v,))
    np.testing.assert_allclose(
        backend.to_numpy(tangent),
        _central_difference(backend, function, x, v),
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.slow
def test_hvp_matches_finite_differences(backend: Backend) -> None:
    """``Backend.hvp`` of a random linear combination of the coefficients against central
    differences of its gradient: second order through the whole loop (reference, §3.2.2).

    Slow: second order, which the decisions of issue #23 put in the full tier: 0.2 s of CPU on
    PyTorch, and about 24 s on JAX, which compiles the second derivative of the whole loop."""
    _check_hvp(backend, *_function(backend))


@pytest.mark.slow
@pytest.mark.maths("M-MASK", "M-DOWN-MASK", "M-MEAN")
def test_hvp_with_a_mask_matches_finite_differences(backend: Backend) -> None:
    """As :func:`test_hvp_matches_finite_differences`, with missing values on the 2D block, a
    2 x 2 hole constant along the time block (LF8): second order through the
    masked downsamplings, their reweighting maps and the weighted means. ``[2D, 1D]``,
    16 x 16 x 4, J = (2, 1), periodic, so that no border crop leaves a mean without a valid
    pixel around the hole.

    Slow: second order through the whole loop, as the test without a mask, in the full tier."""
    field = np.random.default_rng(0).standard_normal((1, 2, 16, 16, 4)) + 0.2
    hole = np.zeros((16, 16), dtype=bool)
    hole[5:7, 9:11] = True
    data = DataTensorProd(field, [Data2D, Data1D], [hole, None], pbc=[True, True])
    _check_hvp(backend, *_differentiated(data, [2, 1]))


@pytest.mark.slow
@pytest.mark.maths("M-MASK", "M-DOWN-MASK", "M-MEAN")
def test_hvp_with_a_mask_varying_in_time_matches_finite_differences(backend: Backend) -> None:
    """As :func:`test_hvp_with_a_mask_matches_finite_differences`, with a mask that varies along
    both blocks, a 2 x 2 hole moving one pixel per time step (M-MASK-TENSORPROD): second order
    through the maps of the product grid, per history of each map, and the windows of the
    product grid. ``[2D, 1D]``, 16 x 16 x 4, J = (2, 1), periodic.

    Slow: second order through the whole loop, as the test without a mask, in the full tier."""
    field = np.random.default_rng(0).standard_normal((1, 2, 16, 16, 4)) + 0.2
    mask = np.zeros((16, 16, 4), dtype=bool)
    for k in range(4):
        mask[5:7, 9 + k : 11 + k, k] = True
    data = DataTensorProd(field, [Data2D, Data1D], mask, pbc=[True, True])
    _check_hvp(backend, *_differentiated(data, [2, 1]))


def _through_the_means(masked: bool) -> tuple[Any, Any]:
    """Two 1D blocks of 16 pixels with J = (2, 1), one map of two channels, where every
    covariance is corrected (maths.md M-COV): both open without a mask, so that the means are
    sums over slices, or both periodic with one missing pixel, so that they are a product with
    the 0/1 windows. Either way every mean is kept, so that the level of j3 = (1, 0) has two arms,
    each with a mean over the window of its pair with the other. With 8 pixels, the second-layer
    mask would cover the whole periodic block at the pixels it reaches: the windows would be
    constant along it, and every mean 0, the sum of its wavelet."""
    field = np.random.default_rng(0).standard_normal((1, 2, 16, 16)) + 0.2
    mask = None
    if masked:
        mask = np.zeros((16, 16), dtype=bool)
        mask[5, 3] = True
    data = DataTensorProd(field, [Data1D, Data1D], mask, pbc=[masked, masked])
    return _differentiated(data, [2, 1])


@pytest.mark.maths("M-COV")
@pytest.mark.parametrize("masked", [False, True], ids=["open", "periodic-mask"])
def test_jvp_through_the_means_matches_finite_differences(backend: Backend, masked: bool) -> None:
    """``Backend.jvp`` against central differences where every covariance is corrected for the
    means of its maps: the gradients flow through them (maths.md M-COV, "Gradients")."""
    x, function = _through_the_means(masked)
    v = _direction(backend, x, 1)
    _, tangent = backend.jvp(function, (x,), (v,))
    np.testing.assert_allclose(
        backend.to_numpy(tangent),
        _central_difference(backend, function, x, v),
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.slow
@pytest.mark.maths("M-COV")
@pytest.mark.parametrize("masked", [False, True], ids=["open", "periodic-mask"])
def test_hvp_through_the_means_matches_finite_differences(backend: Backend, masked: bool) -> None:
    """As :func:`test_jvp_through_the_means_matches_finite_differences`, at second order.

    Slow: second order through the whole loop, in the full tier as the tests above."""
    _check_hvp(backend, *_through_the_means(masked))


def _with_the_spectrum(masked: bool) -> tuple[Any, Any]:
    """Two 1D blocks of 16 pixels with J = (2, 2), one map of two channels, the power spectrum in
    the vector: ``fft`` on periodic blocks, or ``pbc_nan_mask`` with one block open and two missing
    pixels, filled with the mean of the others."""
    field = np.random.default_rng(0).standard_normal((1, 2, 16, 16)) + 0.2
    mask = None
    if masked:
        mask = np.zeros((16, 16), dtype=bool)
        mask[5, 3:5] = True
    data = DataTensorProd(field, [Data1D, Data1D], mask, pbc=[True, not masked])
    return _differentiated(data, [2, 2], compute_ps=True)


@pytest.mark.maths("M-PS-TENSORPROD")
@pytest.mark.parametrize("masked", [False, True], ids=["fft", "open-mask"])
def test_jvp_with_the_spectrum_matches_finite_differences(backend: Backend, masked: bool) -> None:
    """``Backend.jvp`` against central differences with the power spectrum in the vector,
    normalised by itself (maths.md M-PS-TENSORPROD)."""
    x, function = _with_the_spectrum(masked)
    v = _direction(backend, x, 1)
    _, tangent = backend.jvp(function, (x,), (v,))
    np.testing.assert_allclose(
        backend.to_numpy(tangent),
        _central_difference(backend, function, x, v),
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.slow
@pytest.mark.maths("M-PS-TENSORPROD")
@pytest.mark.parametrize("masked", [False, True], ids=["fft", "open-mask"])
def test_hvp_with_the_spectrum_matches_finite_differences(backend: Backend, masked: bool) -> None:
    """As :func:`test_jvp_with_the_spectrum_matches_finite_differences`, at second order.

    Slow: second order through the whole loop, in the full tier as the tests above."""
    _check_hvp(backend, *_with_the_spectrum(masked))


def _check_hvp(backend: Backend, x: Any, function: Any) -> None:
    """``Backend.hvp`` of a random linear combination of the coefficients of ``function`` at
    ``x``, against central differences of its gradient."""
    function = backend.jit(function)
    v = _direction(backend, x, 1)
    weights = _direction(backend, function(x), 2)

    def scalar(array: Any) -> Any:
        return backend.xp.sum(weights * function(array))

    def gradient(array: Any) -> Any:
        return backend.value_and_grad(scalar)(array)[1]

    # Richardson's extrapolation of two central differences, (4 D(h/2) - D(h)) / 3, removes
    # their h² term: the curvature of the cross S1 (OP-16) makes it 4e-8 at h = 1e-6 on some
    # entries, above ATOL, while it falls as h², so the derivative is right.
    coarse = _central_difference(backend, gradient, x, v, 2e-5)
    fine = _central_difference(backend, gradient, x, v, 1e-5)
    np.testing.assert_allclose(
        backend.to_numpy(backend.hvp(scalar, x, v)),
        (4 * fine - coarse) / 3,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.slow
@pytest.mark.maths("M-RED-CONJUGATION")
@pytest.mark.parametrize("iso", [True, (0, 1)], ids=["space", "space-and-time"])
def test_hvp_through_iso_matches_finite_differences(backend: Backend, iso: Any) -> None:
    """As :func:`test_hvp_matches_finite_differences`, through ``reduce(iso=...)`` of the normalised
    statistics (LF26): second order through the mean over the turns of the blocks.

    Slow: a Hessian-vector product through the whole loop (reference, §5.4)."""
    array = np.random.default_rng(5).standard_normal((1, 1, 8, 8, 4))
    data = DataTensorProd(array, [Data2D, Data1D], pbc=[True, True])
    operator = STOperatorTensorProd(data, [1, 1], [2, 2], compute_PS=False)

    def function(x: Any) -> Any:
        stats = estel.functional.scattering(data.with_array(x), operator.plan, operator.filters)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # time reversal
            return stats.reduce(iso=iso).to_vector()

    _check_hvp(backend, data.array, function)
