"""The prototype switch of level-wise gradients (register card LF36; maths_step2.md M-GRAD):
``ESTEL_LEVELWISE_GRAD`` at ``level`` and ``band`` wraps the second layer of each level (and
band orientation) in a checkpoint (``Backend.checkpoint``), read when the operator is built.

What is checked: the statistics with the switch on are those of the default path bit for bit
(the same operations on the same arrays), the gradient of a loss of the statistics with respect
to the field is the default gradient within ``[differentiation.float64]`` of
``tests/tolerances.toml``, the Hessian-vector product too (second order through the
checkpoints), and an unknown value of the variable is refused with a message that names it. On
PyTorch the gradient is taken with ``torch.autograd.grad``, through which the checkpoint
recomputes (the transforms of ``torch.func`` run the block without recomputation,
``Backend.checkpoint``); on JAX with ``Backend.value_and_grad`` and ``Backend.hvp``.

The cases are the smallest data that run the whole second layer (golden rule 13): a 2D+1D+1D
tensor product of 8 x 8 x 8 x 4 pixels with J = (2, 2, 1) and L = (4, 2, 1), one L per block
so that a band orientation out of order shows, the 2D block open; and 2D data of 16 x 16 pixels
with J = 2, open; in float64. The values and the gradient of the tensor product are two tests,
each under the budget of the fast tier.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import estel
from estel import Data1D, Data2D, DataTensorProd, STOperator, STOperatorTensorProd, _config
from estel.backend._protocol import Backend
from estel.scattering import _levelwise
from tests._tolerances import differentiation_tolerance

pytestmark = [
    pytest.mark.maths("M-GRAD"),
    pytest.mark.filterwarnings("ignore:.*too small for a border crop:UserWarning"),  # OP-13
]

# [differentiation.float64] of tests/tolerances.toml (reference, §5.2).
RTOL, ATOL = differentiation_tolerance()
GRANULARITIES = ("level", "band")
LEVEL_ON_JAX = [pytest.param("level", marks=pytest.mark.jax_smoke), "band"]


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _field(shape: tuple[int, ...], seed: int = 0) -> Any:
    return np.random.default_rng(seed).standard_normal(shape) + 0.2


def _tensor_prod(monkeypatch: pytest.MonkeyPatch, granularity: str) -> tuple[Any, Any]:
    """The data and the operator of the tensor-product case, built with the switch at
    ``granularity`` (``"0"``: the default path)."""
    monkeypatch.setenv(_levelwise.VARIABLE, granularity)
    data = DataTensorProd(
        _field((1, 1, 8, 8, 8, 4)), [Data2D, Data1D, Data1D], pbc=[False, True, True]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-13
        operator = STOperatorTensorProd(data, [2, 2, 1], [4, 2, 1])
    return data, operator


def _single_domain(monkeypatch: pytest.MonkeyPatch, granularity: str) -> tuple[Any, Any]:
    """The data and the operator of the 2D case, built with the switch at ``granularity``."""
    monkeypatch.setenv(_levelwise.VARIABLE, granularity)
    data = Data2D(_field((1, 1, 16, 16)), pbc=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-13
        operator = STOperator(data, 2, compute_PS=False)
    return data, operator


CASES = {"tensor_prod": _tensor_prod, "2d": _single_domain}


def _loss_of(backend: Backend, data: Any, operator: Any) -> Callable[[Any], Any]:
    """A loss of the statistics with ``norm="self"``, as a function of the field: the sum of
    the squares of the vector of the statistics (their distance to a target of zeros)."""
    xp = backend.xp

    def loss(array: Any) -> Any:
        stats = estel.functional.scattering(data.with_array(array), operator.plan, operator.filters)
        vector = stats.to_vector()
        return xp.sum(vector * vector)

    return loss


def _gradient(backend: Backend, loss: Callable[[Any], Any], x: Any) -> Any:
    """∂loss/∂x: on PyTorch through ``torch.autograd.grad``, which the checkpoint recomputes
    through; on JAX through ``Backend.value_and_grad``."""
    if backend.name == "torch":
        import torch

        point = x.detach().clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(loss(point), point)
        return grad
    return backend.value_and_grad(loss)(x)[1]


def _hvp(backend: Backend, loss: Callable[[Any], Any], x: Any, v: Any) -> Any:
    """(∂²loss/∂x²) · v: on PyTorch the double backward of ``torch.autograd.grad``, on JAX
    ``Backend.hvp``."""
    if backend.name == "torch":
        import torch

        point = x.detach().clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(loss(point), point, create_graph=True)
        (hv,) = torch.autograd.grad(torch.sum(grad * v), point)
        return hv
    return backend.hvp(loss, x, v)


@pytest.mark.parametrize("granularity", GRANULARITIES)
def test_tensor_prod_values(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, granularity: str
) -> None:
    """On the tensor product: the plan records the switch, and the statistics are those of
    the default path bit for bit."""
    data, default = _tensor_prod(monkeypatch, _levelwise.OFF)
    _, checkpointed = _tensor_prod(monkeypatch, granularity)
    assert default.plan.levelwise_grad == _levelwise.OFF
    assert checkpointed.plan.levelwise_grad == granularity
    assert checkpointed.plan != default.plan
    expected = backend.to_numpy(default.apply(data).to_vector())
    found = backend.to_numpy(checkpointed.apply(data).to_vector())
    np.testing.assert_array_equal(found, expected)


@pytest.mark.parametrize("granularity", LEVEL_ON_JAX)
def test_tensor_prod_gradient(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, granularity: str
) -> None:
    """On the tensor product: the gradient of the loss with the switch on is the default one
    within tolerance."""
    data, default = _tensor_prod(monkeypatch, _levelwise.OFF)
    _, checkpointed = _tensor_prod(monkeypatch, granularity)
    x = data.array
    reference = backend.to_numpy(_gradient(backend, _loss_of(backend, data, default), x))
    grad = backend.to_numpy(_gradient(backend, _loss_of(backend, data, checkpointed), x))
    np.testing.assert_allclose(grad, reference, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("granularity", GRANULARITIES)
def test_single_domain_values_and_gradient(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, granularity: str
) -> None:
    """On 2D data: the statistics are those of the default path bit for bit, and the
    gradient is the default one within tolerance."""
    data, default = _single_domain(monkeypatch, _levelwise.OFF)
    _, checkpointed = _single_domain(monkeypatch, granularity)
    assert checkpointed.plan.levelwise_grad == granularity
    expected = backend.to_numpy(default.apply(data).to_vector())
    found = backend.to_numpy(checkpointed.apply(data).to_vector())
    np.testing.assert_array_equal(found, expected)
    x = data.array
    reference = backend.to_numpy(_gradient(backend, _loss_of(backend, data, default), x))
    grad = backend.to_numpy(_gradient(backend, _loss_of(backend, data, checkpointed), x))
    np.testing.assert_allclose(grad, reference, rtol=RTOL, atol=ATOL)


@pytest.mark.slow
@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("granularity", GRANULARITIES)
def test_second_order(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, case: str, granularity: str
) -> None:
    """The Hessian-vector product of the loss with the switch on is the default one within
    tolerance: second order through the checkpoints (reference, §3.2).

    Slow: second order through the whole loop, twice, which the decisions of issue #23 put in
    the full tier; on the tensor product the recomputation of the second layer per level
    (and per band orientation) is a second forward pass of the second layer."""
    data, default = CASES[case](monkeypatch, _levelwise.OFF)
    _, checkpointed = CASES[case](monkeypatch, granularity)
    x = data.array
    v = backend.asarray(_field(tuple(x.shape), 2), "float64")
    reference = backend.to_numpy(_hvp(backend, _loss_of(backend, data, default), x, v))
    found = backend.to_numpy(_hvp(backend, _loss_of(backend, data, checkpointed), x, v))
    np.testing.assert_allclose(found, reference, rtol=RTOL, atol=ATOL)


def test_unknown_value_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A value other than 0, level or band raises at construction, naming the variable; the
    empty string is the default."""
    monkeypatch.setenv(_levelwise.VARIABLE, "yes")
    with pytest.raises(ValueError, match="ESTEL_LEVELWISE_GRAD='yes'"):
        STOperator(Data2D(_field((1, 1, 16, 16)), pbc=True), 2, compute_PS=False)
    monkeypatch.setenv(_levelwise.VARIABLE, "")
    assert _levelwise.from_environment() == _levelwise.OFF
    monkeypatch.delenv(_levelwise.VARIABLE)
    assert _levelwise.from_environment() == _levelwise.OFF
