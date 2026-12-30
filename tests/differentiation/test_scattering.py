"""The JVP and the Hessian-vector product of the scattering statistics through the L0
primitives, and the derivative through the normalisation reference (task T2.7, issue #19;
reference, §3.2.2; maths.md M-NORM).

These tests run on both backends, through ``Backend.jvp``, ``vjp``, ``hvp`` and
``value_and_grad``, which downstream code uses; ``test_torch.py`` and ``test_jax.py`` run each
backend's own checker on the same configurations (``tests/differentiation/_cases.py``). All of
it is in float64 and compared with central finite differences.

Tolerances. With a step h along a direction of unit root mean square, a central difference
has a truncation error of h² times a third derivative and a round-off error of about 1e-16 / h
of the values: about 1e-10 for h = 1e-6. The comparisons read ``[differentiation.float64]`` of
``tests/tolerances.toml`` (reference, §5.2), ``rtol = 1e-6`` with ``atol = 1e-8`` in 1.0.0, far
above this error and far below any missing term.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

import estel
from estel import Data1D, Data2D
from estel._spec import cartesian
from estel.backend._protocol import Backend
from tests._tolerances import differentiation_tolerance
from tests.differentiation._cases import (
    CASES,
    Case,
    J,
    coefficients,
    data_of,
    direction_like,
    operator_of,
    scattering_function,
)

STEP = 1e-6
# [differentiation.float64] of tests/tolerances.toml (reference, §5.2).
RTOL, ATOL = differentiation_tolerance()
# [differentiation.float64.values]: the values of two normalisations at the same point.
VALUES_RTOL, VALUES_ATOL = differentiation_tolerance("values")
NORMALIZED = Case("1d-open-cross", Data1D, (1, 2, 16), pbc=False, options={"L": 2})


def _central_difference(
    backend: Backend, function: Callable[[Any], Any], x: Any, v: Any, step: float = STEP
) -> NDArray[np.float64]:
    """(f(x + h v) - f(x - h v)) / 2h, as NumPy."""
    plus = backend.to_numpy(function(x + step * v))
    minus = backend.to_numpy(function(x - step * v))
    difference: NDArray[np.float64] = (plus - minus) / (2 * step)
    return difference


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_jvp_and_hvp_match_finite_differences(case: Case, backend: Backend) -> None:
    """``Backend.jvp`` of every coefficient, and ``Backend.hvp`` of a random linear combination
    of them, against central differences of the function and of its gradient.

    Slow: a Hessian-vector product and four more gradients through the whole loop (second
    order), on every configuration (reference, §5.4)."""
    data, function = scattering_function(backend, case)
    function = backend.jit(function)  # on JAX, four times faster than op by op
    x = data.array
    v = direction_like(backend, x, seed=1)
    _, tangent = backend.jvp(function, (x,), (v,))
    np.testing.assert_allclose(
        backend.to_numpy(tangent),
        _central_difference(backend, function, x, v),
        rtol=RTOL,
        atol=ATOL,
    )
    weights = direction_like(backend, function(x), seed=2)

    def scalar(array: Any) -> Any:
        return backend.xp.sum(weights * function(array))

    def gradient(array: Any) -> Any:
        return backend.value_and_grad(scalar)(array)[1]

    np.testing.assert_allclose(
        backend.to_numpy(backend.hvp(scalar, x, v)),
        _central_difference(backend, gradient, x, v),
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.slow
def test_jvp_and_hvp_through_reduce_and_to_vector(backend: Backend) -> None:
    """The reductions, the selection and ``to_vector`` are static linear maps on the compact
    buffer (reference, §10.5.6; task T2.15): their JVP and the Hessian-vector product of a linear
    combination of their result, through the whole loop and the normalisation, against central
    differences.

    Slow: a Hessian-vector product through the whole loop (second order), as the test above."""
    case = Case("2d-open-cross-self", Data2D, (1, 2, 8, 8), pbc=False, options={"L": 2})
    data = data_of(case)
    operator = operator_of(case, data)

    def function(array: Any) -> Any:
        stats = estel.functional.scattering(
            data.with_array(array), operator.plan, operator.filters, norm="self"
        )
        reduced = stats.reduce(iso=True, angular_fourier=True, scale_cosine=True)
        angular = stats.reduce(angular_fourier=True)  # over [0, 2π) (M-RED-CONJUGATION)
        parts = (reduced, angular, stats.select(c1=1))
        return backend.xp.concat([found.to_vector() for found in parts])

    x = data.array
    v = direction_like(backend, x, seed=1)
    _, tangent = backend.jvp(function, (x,), (v,))
    np.testing.assert_allclose(
        backend.to_numpy(tangent),
        _central_difference(backend, function, x, v),
        rtol=RTOL,
        atol=ATOL,
    )
    weights = direction_like(backend, function(x), seed=2)

    def scalar(array: Any) -> Any:
        return backend.xp.sum(weights * function(array))

    def gradient(array: Any) -> Any:
        return backend.value_and_grad(scalar)(array)[1]

    np.testing.assert_allclose(
        backend.to_numpy(backend.hvp(scalar, x, v)),
        _central_difference(backend, gradient, x, v),
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.slow
def test_norm_self_differentiates_the_reference_and_norm_ref_does_not(backend: Backend) -> None:
    """M-NORM. With ``norm="self"`` the derivative includes the one through the reference: it
    is the finite difference of the statistics normalised by their own, moving, reference.
    With ``norm="ref"`` the reference is a constant, even when it was computed from the
    differentiated array: the derivative is the finite difference of the statistics normalised
    by a reference that stays where it was. Both in forward and in reverse mode.

    Slow: the fast tier keeps one differentiation check, the gradcheck of the smallest case
    (issue #19); this one takes six more passes through the loop of one operator, called with
    each normalisation (task T2.19)."""
    data = data_of(NORMALIZED)
    operator = operator_of(NORMALIZED, data)
    x = data.array
    v = direction_like(backend, x, seed=1)

    def own(array: Any) -> Any:
        return estel.functional.scattering(
            data.with_array(array), operator.plan, operator.filters, norm="self"
        )

    def loaded(array: Any, reference: Any) -> Any:
        stats = estel.functional.scattering(
            data.with_array(array), operator.plan, operator.filters, reference, norm="ref"
        )
        return coefficients(backend, stats)

    def self_normalized(array: Any) -> Any:
        return coefficients(backend, own(array))

    def by_its_own_reference(array: Any) -> Any:
        return loaded(array, own(array))

    fixed = own(x)

    def by_a_fixed_reference(array: Any) -> Any:
        return loaded(array, fixed)

    moving = _central_difference(backend, self_normalized, x, v)
    still = _central_difference(backend, by_a_fixed_reference, x, v)
    # The two functions have the same values at x, and derivatives that differ by the term
    # through the reference: the comparisons below tell them apart.
    assert np.abs(moving - still).max() > 1e-3 * np.abs(still).max()
    cotangent = direction_like(backend, self_normalized(x), seed=2)
    for function, expected in ((self_normalized, moving), (by_its_own_reference, still)):
        value, tangent = backend.jvp(function, (x,), (v,))
        np.testing.assert_allclose(backend.to_numpy(tangent), expected, rtol=RTOL, atol=ATOL)
        (pulled,) = backend.vjp(function, x)[1](cotangent)
        np.testing.assert_allclose(
            float(backend.to_numpy(backend.xp.sum(pulled * v))),
            float(np.sum(backend.to_numpy(cotangent) * expected)),
            rtol=RTOL,
            atol=ATOL,
        )
        np.testing.assert_allclose(
            backend.to_numpy(value),
            backend.to_numpy(self_normalized(x)),
            rtol=VALUES_RTOL,
            atol=VALUES_ATOL,
        )


DEFAULT_PATH_STEP = 1e-4
"""The step of :func:`test_the_default_path_matches_finite_differences`, along unit directions."""
DEFAULT_PATH_RTOL, DEFAULT_PATH_ATOL = differentiation_tolerance("default_path")
"""Its tolerance, ``[differentiation.float64.default_path]`` of ``tests/tolerances.toml``
(reference, §5.2): ``rtol = 1e-6`` and ``atol = 0`` in 1.0.0. At this step the directional
derivative and the central difference differ by at most 3.0e-10 relatively on the case of the
test, and by at most 7.0e-9 on 32 x 32 and 64 x 64 log-normal maps with J = 3 and 4 and five
random unit directions each (final review of step 1, P2B-11): truncation (h²) and round-off
(1e-16 / h) both stay below 1e-8. 1e-6 leaves a margin of 100 or more, and is far below a missing
term of the gradient: on the case of the test, dropping the term through the reference (a fixed
reference, ``norm="ref"``) moves the derivative along its three directions by 11 % to 228 %."""


def test_the_default_path_matches_finite_differences(backend: Backend) -> None:
    """The gradient of the loss ``||to_vector(S(x)) - t||²`` on the default path of
    ``STOperator`` on 2D data, the one the benchmark case ``2d-default-256`` differentiates:
    the power spectrum on (here ``pbc_mask``), ``standardize=True``, ``norm="self"``,
    non-periodic (P2B-11; maths.md M-NORM, §1.9, M-STD). Its derivative along three seeded unit
    directions against central differences. STL's gradient through its ``store_ref``
    reference is not finite on this path (its full grids hold NaN where no coefficient exists,
    divided by the reference in the backward pass); ESTEL's compact layout stores no such
    coefficient, so this is the check of its gradient there. With one channel, ``norm="self"``
    makes var, the auto S2 and the spectrum 1 on both fields, and the standardisation makes
    mean 0, so their terms of the loss are 0 up to rounding: the spectrum's backward pass is
    checked here for finiteness only (it enters the gradient as 0 times its derivative), and the
    derivative checked is that of S1, S3 and S4, through the standardisation and the
    reference."""
    data = Data2D(np.random.default_rng(0).standard_normal((1, 1, 32, 32)) + 0.2, pbc=False)
    target_data = Data2D(np.random.default_rng(1).standard_normal((1, 1, 32, 32)), pbc=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-13 at J = 3: tested with the plan
        operator = estel.STOperator(data, 3)  # every other option at its default
    plan = cast(Any, operator.plan)
    assert plan.standardize
    assert plan.spectrum.method == "pbc_mask"
    pure = estel.functional.scattering
    target = backend.stop_gradient(
        pure(target_data, operator.plan, operator.filters, norm="self").to_vector()
    )

    def loss(array: Any) -> Any:
        stats = pure(data.with_array(array), operator.plan, operator.filters, norm="self")
        return backend.xp.sum((stats.to_vector() - target) ** 2)

    x = data.array
    _, gradient = backend.value_and_grad(loss)(x)
    assert np.isfinite(backend.to_numpy(gradient)).all()
    for seed in (1, 2, 3):
        v = direction_like(backend, x, seed=seed)
        v = v / float(np.linalg.norm(backend.to_numpy(v)))
        derivative = float(backend.to_numpy(backend.xp.sum(gradient * v)))
        difference = float(_central_difference(backend, loss, x, v, step=DEFAULT_PATH_STEP))
        np.testing.assert_allclose(
            derivative, difference, rtol=DEFAULT_PATH_RTOL, atol=DEFAULT_PATH_ATOL
        )


def _vanishing_fields() -> dict[str, NDArray[np.float64]]:
    """Two channels of 32 periodic pixels whose second channel vanishes: everywhere
    (``null-channel``), or on half of the domain, the other half holding ±1 of exact zero sum, so
    that the data mean removed first is exactly 0 and W_j x is exactly 0 at pixels of the null
    half (``zero-pixels``)."""
    first = np.random.default_rng(3).standard_normal(32) + 0.2
    half = np.zeros(32)
    half[:16] = np.tile([1.0, -1.0], 8)
    return {
        "null-channel": np.stack([first, np.zeros(32)])[None],
        "zero-pixels": np.stack([first, half])[None],
    }


def _cross_s1(backend: Backend, data: Any, operator: Any) -> Callable[[Any], Any]:
    """The function ``array -> Σ (Re + Im) S1[0, 1]``, over the wavelet scales and the low-pass
    scale, which has one orientation (M-LOWPASS), without normalisation."""
    xp = backend.xp

    def cross(array: Any) -> Any:
        stats = estel.functional.scattering(
            data.with_array(array), operator.plan, operator.filters, norm="none"
        )
        s1 = stats.full_grid("S1")[:, 0, 1]  # (Nb, J + 1, L), complex
        found = xp.concat([xp.reshape(s1[:, :J], (-1,)), s1[:, J, 0]])
        return xp.sum(backend.complex_to_real_pairs(found))

    return cross


@pytest.mark.maths("M-S1-EPS")
def test_the_gradient_of_the_cross_s1_follows_eulers_identity(backend: Backend) -> None:
    """The cross S1 is homogeneous of degree 1/2 in each of its two channels, so Σ_n x_c[n]
    ∂S/∂x_c[n] = S/2 (maths.md M-S1-EPS, "Derivatives"). It holds to rounding, about 1e-16,
    because ε_c = η ⟨|z_c|⟩ is differentiated with the rest: held constant, it leaves a relative
    error of about 1e-8, which no finite difference of the other tests sees. The field is
    periodic; its mean, removed first, is linear in the channel."""
    data = Data2D(np.random.default_rng(5).standard_normal((1, 2, 16, 16)) + 0.2, pbc=True)
    operator = estel.STOperator(data, J, L=2, standardize=False, compute_PS=False)
    x = data.array
    value, gradient = backend.value_and_grad(_cross_s1(backend, data, operator))(x)
    value = float(backend.to_numpy(value))
    per_channel = backend.to_numpy(backend.xp.sum(x * gradient, axis=(0, 2, 3)))
    np.testing.assert_allclose(per_channel, value / 2, rtol=1e-11, atol=0)


@pytest.mark.slow
@pytest.mark.maths("M-S1-EPS")
@pytest.mark.parametrize("name", ["null-channel", "zero-pixels"])
def test_the_cross_s1_has_finite_derivatives_where_a_map_vanishes(
    name: str, backend: Backend
) -> None:
    """The gradient and a Hessian-vector product of the cross S1, with its ε relative to each map
    (maths.md M-S1-EPS, "The safe division", "Derivatives"; LF28), are finite where the map of a
    channel vanishes. For a null channel ε_c = 0 and |z_c| + ε_c = 0 at every pixel: the cross
    S1 is 0, and so are its first and second derivatives, by the double ``where``. Where the map
    vanishes at some pixels only, ε_c > 0: the derivatives are finite there, of the order of
    ε_c^(-1/2) and ε_c^(-3/2), and not all zero. No finite difference is compared: the function
    has no derivative at a null channel, and its second derivative jumps at a pixel where z = 0.

    Slow: a Hessian-vector product through the whole loop (second order; reference, §5.4), 6 to 7 s
    per case on JAX. The fast tier has the same derivatives of the division alone
    (``tests/geometry/test_moments.py``)."""
    field = _vanishing_fields()[name]
    data = Data1D(field, pbc=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        operator = estel.STOperator(data, J, L=2, standardize=False)
    # The premise, on the first-layer map of the scale 0 as the oracle builds it.
    modulus = cartesian.spec_first_layer(field, 1, 2, True)[1][:, 1]
    null = modulus == 0
    assert null.all() if name == "null-channel" else (null.any() and not null.all())

    cross = _cross_s1(backend, data, operator)
    x = data.array
    value, gradient = backend.value_and_grad(cross)(x)
    product = backend.hvp(cross, x, direction_like(backend, x, seed=4))
    value, gradient, product = (backend.to_numpy(a) for a in (value, gradient, product))
    assert np.isfinite(value)
    assert np.isfinite(gradient).all()
    assert np.isfinite(product).all()
    if name == "null-channel":
        assert value == 0.0
        assert not gradient.any()
        assert not product.any()
    else:
        assert np.abs(gradient[:, 1]).max() > 0.0
