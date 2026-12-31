"""The internal moment functions of the Data (task T2.4, issue #16; transfer document, Part II,
§12.4; maths.md M-NOT, M-MEAN, M-MOM, M-S1): the safe modulus, STL's regularised division, the means
over valid pixels and the standardisation, against NumPy float64, on the run's backend and dtype.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel.backend._protocol import Backend, DType
from estel.data import _moments
from estel.data._moments import cov_sum_valid, divide, gram_sum, modulus, standardize, sum_valid
from tests._tolerances import COMPLEX

# Precision tests against NumPy float64: float32 runs in the fast tier too (reference, §5.4).
pytestmark = [pytest.mark.maths("M-MEAN", "M-MOM"), pytest.mark.dtype]
RTOL = {"float32": 1e-5, "float64": 1e-12}


def _complex(rng: np.random.Generator, shape: tuple[int, ...]) -> NDArray[np.complex128]:
    out: NDArray[np.complex128] = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return out


def _weights(rng: np.random.Generator, shape: tuple[int, ...]) -> NDArray[np.float64]:
    w = (rng.random(shape) > 0.3).astype(np.float64)
    w[0, 0] = 1.0
    return w


@pytest.mark.parametrize("complex_input", [True, False], ids=["complex", "real"])
def test_modulus_is_abs(backend: Backend, dtype: DType, complex_input: bool) -> None:
    rng = np.random.default_rng(0)
    z = _complex(rng, (3, 8))
    z[0, :3] = 0.0
    values, kind = (z, COMPLEX[dtype]) if complex_input else (z.real, dtype)
    got = backend.to_numpy(modulus(backend.asarray(values, kind)))
    assert str(got.dtype) == dtype
    np.testing.assert_allclose(got, np.abs(values), rtol=RTOL[dtype], atol=0)


def test_modulus_has_finite_derivatives_at_zero(backend: Backend, dtype: DType) -> None:
    """The double ``where`` of reference, §3.2.3: gradient and Hessian-vector product finite, and
    zero, where the argument is exactly 0. Elsewhere, the Hessian of |z| applied to v is
    (v - u (u . v)) / |z|, u = z / |z|: with v = (1, 1), (0.448, 0.336) at z = (1.5, -2) and
    (2, 0) at z = (0, 0.5)."""
    x = np.array([0.0, 0.0, 1.5, -2.0, 0.0, 0.5])

    def f(a: Any) -> Any:
        xp = backend.xp
        pairs = xp.reshape(a, (3, 2))
        return xp.sum(modulus(backend.real_pairs_to_complex(pairs)))

    value, grad = backend.value_and_grad(f)(backend.asarray(x, dtype))
    grad = backend.to_numpy(grad)
    assert np.isfinite(grad).all()
    np.testing.assert_array_equal(grad[:2], 0.0)
    direction = backend.asarray(np.ones_like(x), dtype)
    hessian_v = backend.to_numpy(backend.hvp(f, backend.asarray(x, dtype), direction))
    assert np.isfinite(hessian_v).all()
    np.testing.assert_array_equal(hessian_v[:2], 0.0)
    np.testing.assert_allclose(hessian_v[2:], [0.448, 0.336, 2.0, 0.0], rtol=RTOL[dtype], atol=0)
    np.testing.assert_allclose(
        float(backend.to_numpy(value)), 3.0, rtol=RTOL[dtype]
    )  # 0 + 2.5 + 0.5


@pytest.mark.maths("M-S1-EPS")
def test_divide_is_stls_regularized_division(backend: Backend, dtype: DType) -> None:
    """``x / (y + eps)^pow`` with ``eps`` a number or an array that broadcasts, and the safe
    branch: 0 where ``y + eps`` vanishes, the first row here, a null map with its ε of 0
    (M-S1-EPS, "The safe division")."""
    rng = np.random.default_rng(1)
    z = _complex(rng, (4, 5))
    y = np.abs(z)
    got = divide(backend.asarray(z, COMPLEX[dtype]), backend.asarray(y, dtype), 1e-8, 0.5)
    np.testing.assert_allclose(backend.to_numpy(got), z / (y + 1e-8) ** 0.5, rtol=RTOL[dtype])
    z[0] = 0.0
    y = np.abs(z)
    eps = 1e-3 * y.mean(axis=1, keepdims=True)  # relative to each row; 0 for the null row
    got = backend.to_numpy(
        divide(
            backend.asarray(z, COMPLEX[dtype]),
            backend.asarray(y, dtype),
            backend.asarray(eps, dtype),
            0.5,
        )
    )
    np.testing.assert_array_equal(got[0], 0.0)
    np.testing.assert_allclose(got[1:], z[1:] / (y[1:] + eps[1:]) ** 0.5, rtol=RTOL[dtype])
    with pytest.raises(TypeError, match="modulus"):
        divide(backend.asarray(z, COMPLEX[dtype]), backend.asarray(z, COMPLEX[dtype]), 1e-8)


@pytest.mark.maths("M-S1-EPS")
def test_divide_has_finite_derivatives_on_a_null_map(backend: Backend, dtype: DType) -> None:
    """The double ``where`` of the division, with the ε of the cross S1, relative to each map: on
    a null map, where |z| + ε = 0 at every pixel, the gradient and a Hessian-vector product are
    0; on a map with one null pixel, where ε > 0, they are finite, and the gradient at that pixel
    is ε^(-1/2) (M-S1-EPS, "The safe division", "Derivatives")."""
    eta = 1e-2
    x = np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.5, -2.0]])  # two maps of two complex pixels

    def f(a: Any) -> Any:
        xp = backend.xp
        z = backend.real_pairs_to_complex(xp.reshape(a, (2, 2, 2)))
        u = modulus(z)
        epsilon = eta * xp.mean(u, axis=1, keepdims=True)
        return xp.sum(backend.complex_to_real_pairs(divide(z, u, epsilon, 0.5)))

    at = backend.asarray(x, dtype)
    _, gradient = backend.value_and_grad(f)(at)
    gradient = backend.to_numpy(gradient)
    product = backend.to_numpy(backend.hvp(f, at, backend.asarray(np.ones_like(x), dtype)))
    np.testing.assert_array_equal(gradient[0], 0.0)
    np.testing.assert_array_equal(product[0], 0.0)
    assert np.isfinite(gradient[1]).all()
    assert np.isfinite(product[1]).all()
    epsilon = eta * 2.5 / 2
    np.testing.assert_allclose(gradient[1, :2], epsilon**-0.5, rtol=RTOL[dtype])


def test_mean_and_cov_over_valid_pixels(backend: Backend, dtype: DType) -> None:
    """The weighted sums of the loop, divided by the number of valid pixels, as the loop divides
    them: the mean and the raw second moment ``⟨x · conj(y)⟩`` over the valid pixels (M-NOT,
    M-MOM), complex and real."""
    rng = np.random.default_rng(2)
    x, y = _complex(rng, (2, 3, 6, 7)), _complex(rng, (2, 3, 6, 7))
    w = _weights(rng, (6, 7))
    valid = w > 0
    weights = backend.asarray(w, dtype)
    kind = COMPLEX[dtype]
    got_mean = sum_valid(backend.asarray(x, kind), weights, (-2, -1)) / w.sum()
    got_cov = (
        cov_sum_valid(backend.asarray(x, kind), backend.asarray(y, kind), weights, (-2, -1))
        / w.sum()
    )
    np.testing.assert_allclose(backend.to_numpy(got_mean), x[..., valid].mean(-1), rtol=RTOL[dtype])
    expected = (x * np.conj(y))[..., valid].mean(-1)
    np.testing.assert_allclose(backend.to_numpy(got_cov), expected, rtol=RTOL[dtype])
    real = (
        cov_sum_valid(
            backend.asarray(x.real, dtype), backend.asarray(y.real, dtype), weights, (-2, -1)
        )
        / w.sum()
    )
    np.testing.assert_allclose(
        backend.to_numpy(real), (x.real * y.real)[..., valid].mean(-1), rtol=10 * RTOL[dtype]
    )


@pytest.mark.parametrize("with_other", [False, True], ids=["self", "other"])
@pytest.mark.parametrize("block", [5, 13, 100])
def test_gram_sum_is_the_matrix_product_by_blocks(
    backend: Backend, dtype: DType, block: int, with_other: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """maths_step2.md M-GRAM: ``a b^H`` over the pixels, and ``a a^H`` without ``b``; the same
    values whether the 13 pixels are cut in blocks with a remainder (5), in one block (13) or
    not at all (100), in the dtype of the maps."""
    monkeypatch.setattr(_moments, "GRAM_BLOCK", block)
    rng = np.random.default_rng(1)
    a, b = _complex(rng, (2, 3, 4, 13)), _complex(rng, (2, 3, 2, 13))
    maps, other = backend.asarray(a, COMPLEX[dtype]), backend.asarray(b, COMPLEX[dtype])
    if with_other:
        got, expected = gram_sum(maps, other), a @ np.conj(np.swapaxes(b, -1, -2))
    else:
        got, expected = gram_sum(maps), a @ np.conj(np.swapaxes(a, -1, -2))
    assert str(backend.to_numpy(got).dtype) == COMPLEX[dtype]
    np.testing.assert_allclose(backend.to_numpy(got), expected, rtol=RTOL[dtype], atol=RTOL[dtype])
    # Real rows, the parts of the maps with the 0/1 windows of the centring (M-COV): real sums.
    real = gram_sum(
        backend.asarray(a.real, dtype), backend.asarray(b.real, dtype) if with_other else None
    )
    other_real = b.real if with_other else a.real
    assert str(backend.to_numpy(real).dtype) == dtype
    np.testing.assert_allclose(
        backend.to_numpy(real),
        a.real @ np.swapaxes(other_real, -1, -2),
        rtol=RTOL[dtype],
        atol=RTOL[dtype],
    )


def _sums(z: Any, ways: str, form: Any) -> list[Any]:
    """The products asked by ``ways`` of the maps ``z``, 5 of ``a`` then 2 of ``b``: by the
    function ``form``, or by ``gram_sum``."""
    a, b = z[..., :5, :], z[..., 5:, :]
    if form is not None:
        found = form(a, b if "S3" in ways else None, "S4" in ways)
        assert [g is not None for g in found] == ["S3" in ways, "S4" in ways]
        return [g for g in found if g is not None]
    return [gram_sum(a, b)] * ("S3" in ways) + [gram_sum(a)] * ("S4" in ways)


_IN_REAL, _BY_PIXEL = _moments.gram_sums_in_real, _moments.gram_sums_by_pixel


@pytest.mark.parametrize(
    ("form", "block", "ways"),
    [
        (_IN_REAL, 5, "S3"),
        (_IN_REAL, 5, "S4"),
        (_IN_REAL, 5, "S3 and S4"),
        (_IN_REAL, 13, "S3 and S4"),
        (_IN_REAL, 100, "S3 and S4"),
        (_BY_PIXEL, 100, "S3"),
        (_BY_PIXEL, 100, "S4"),
        (_BY_PIXEL, 100, "S3 and S4"),
    ],
)
def test_the_other_forms_of_the_complex_products(
    backend: Backend,
    dtype: DType,
    form: Any,
    block: int,
    ways: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """maths_step2.md M-GRAM, LF102: one real product, or the products pixel by pixel, give
    ``a b^H`` and ``a a^H``, together or alone, with the values and the gradient of ``gram_sum``:
    13 pixels in blocks with a remainder (5), in one block (13), or below one block (100); two maps
    in the batch."""
    monkeypatch.setattr(_moments, "GRAM_BLOCK", block)
    pairs = backend.asarray(np.random.default_rng(7).standard_normal((2, 3, 7, 13, 2)), dtype)

    def loss(x: Any, form: Any) -> Any:
        found = _sums(backend.real_pairs_to_complex(x), ways, form)
        return sum(backend.xp.sum(backend.complex_to_real_pairs(g) ** 2) for g in found)

    z = backend.real_pairs_to_complex(pairs)
    for got, expected in zip(_sums(z, ways, form), _sums(z, ways, None), strict=True):
        assert str(backend.to_numpy(got).dtype) == COMPLEX[dtype]
        np.testing.assert_allclose(
            backend.to_numpy(got), backend.to_numpy(expected), rtol=0, atol=RTOL[dtype]
        )
    slopes = [
        backend.to_numpy(backend.value_and_grad(lambda x, f=f: loss(x, f))(pairs)[1])
        for f in (form, None)
    ]
    scale = np.max(np.abs(slopes[1]))
    np.testing.assert_allclose(slopes[0], slopes[1], rtol=0, atol=RTOL[dtype] * scale)


@pytest.mark.slow
@pytest.mark.parametrize("form", [_IN_REAL, _BY_PIXEL])
def test_the_other_forms_to_second_order(
    backend: Backend, dtype: DType, form: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second derivatives of the two other forms are those of ``gram_sum``. Slow: second order
    belongs to the full tier."""
    monkeypatch.setattr(_moments, "GRAM_BLOCK", 5)
    rng = np.random.default_rng(8)
    x, v = (backend.asarray(rng.standard_normal((2, 1, 7, 13, 2)), dtype) for _ in range(2))

    def loss(x: Any, form: Any) -> Any:
        found = _sums(backend.real_pairs_to_complex(x), "S3 and S4", form)
        return sum(backend.xp.sum(backend.complex_to_real_pairs(g) ** 2) for g in found)

    got = backend.to_numpy(backend.hvp(lambda y: loss(y, form), x, v))
    expected = backend.to_numpy(backend.hvp(lambda y: loss(y, None), x, v))
    scale = np.max(np.abs(expected))
    np.testing.assert_allclose(got, expected, rtol=0, atol=RTOL[dtype] * scale)


def test_standardize_as_stl(backend: Backend, dtype: DType) -> None:
    """μ = ⟨x⟩, sigma² = ⟨(x - μ)²⟩ over valid pixels, population normalisation, per map (M-MOM)."""
    rng = np.random.default_rng(3)
    x = 2.0 + 3.0 * rng.standard_normal((2, 3, 8, 8))
    w = _weights(rng, (8, 8))
    valid = w > 0
    out = standardize(backend.asarray(x, dtype), backend.asarray(w, dtype), w.sum(), (-2, -1))
    mean = x[..., valid].mean(-1)
    std = np.sqrt(((x - mean[..., None, None])[..., valid] ** 2).mean(-1))
    np.testing.assert_allclose(backend.to_numpy(out.mean), mean, rtol=RTOL[dtype])
    np.testing.assert_allclose(backend.to_numpy(out.std), std, rtol=RTOL[dtype])
    np.testing.assert_allclose(
        backend.to_numpy(out.x),
        (x - mean[..., None, None]) / std[..., None, None],
        rtol=10 * RTOL[dtype],
        atol=10 * RTOL[dtype],
    )
