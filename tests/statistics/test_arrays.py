"""The conversions of static NumPy tables kept by ``constant`` (final review of step 1, P2B-02).

The tables made when a map is applied (``map_tables``, ``_vector_tables``, the divisors of the
normalisation) are converted once per content, backend, device and dtype, not at every call; a
conversion valid only in the context that made it (a tracer of a JAX trace, an inference tensor
or a ``FakeTensor`` of PyTorch) is never kept. Marked ``jax_smoke``: the tracer rule concerns
JAX, whose fast tier runs only such tests.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel.backend import _registry
from estel.backend._protocol import Backend, DType
from estel.statistics import _arrays
from estel.statistics._arrays import CACHED_BYTES, constant, device_of

pytestmark = pytest.mark.jax_smoke

TABLE = np.arange(6, dtype=np.int64).reshape(2, 3)


@pytest.fixture(autouse=True)
def _empty_cache() -> None:
    _arrays._converted.cache_clear()


def test_an_equal_table_gives_the_kept_array(backend: Backend) -> None:
    """A NumPy array of equal content, a copy or a non-contiguous view, gives the same backend
    array, with the table's values."""
    like = backend.asarray(np.zeros(3), "float64")
    first = constant(backend, TABLE, like, "int32")
    assert constant(backend, TABLE.copy(), like, "int32") is first
    transposed = constant(backend, TABLE.T, like, "int32")
    assert constant(backend, np.ascontiguousarray(TABLE.T), like, "int32") is transposed
    np.testing.assert_array_equal(backend.to_numpy(transposed), TABLE.T)


SAME_BYTES = np.array([1, 2], dtype=np.int32)
OTHER_KEYS: dict[str, tuple[NDArray[Any], NDArray[Any], DType]] = {
    "content": (TABLE, TABLE + 1, "int32"),
    "shape": (TABLE, TABLE.reshape(3, 2), "int32"),
    "source-dtype": (SAME_BYTES, SAME_BYTES.view(np.float32), "float64"),
    "too-large": (np.arange(CACHED_BYTES // 8 + 1),) * 2 + ("int32",),
    "too-large-converted": (np.zeros(CACHED_BYTES // 4, dtype=bool),) * 2 + ("float64",),
}


@pytest.mark.parametrize("case", OTHER_KEYS.values(), ids=OTHER_KEYS.keys())
def test_another_key_gives_another_array(
    case: tuple[NDArray[Any], NDArray[Any], DType], backend: Backend
) -> None:
    """Another content, shape or source dtype (the same bytes), or an array whose source or
    conversion exceeds ``CACHED_BYTES``, gives another array, with its own values."""
    first, second, kind = case
    like = backend.asarray(np.zeros(3), "float64")
    kept = constant(backend, first, like, kind)
    other = constant(backend, second, like, kind)
    assert other is not kept
    np.testing.assert_array_equal(backend.to_numpy(other), second.astype(kind))


def test_another_target_dtype_gives_another_array(backend: Backend) -> None:
    """The same table converted to another dtype is another array."""
    like = backend.asarray(np.zeros(3), "float64")
    assert constant(backend, TABLE, like, "float64") is not constant(backend, TABLE, like, "int32")


def test_a_like_without_a_device_is_kept_per_default_placement(
    backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``like`` that names no device (a JAX tracer under ``jax.grad``) gives the kept array
    while the backend's default placement stays, and another one once it changes."""
    on_default = constant(backend, TABLE, None, "int32")
    assert constant(backend, TABLE, None, "int32") is on_default
    np.testing.assert_array_equal(backend.to_numpy(on_default), TABLE)
    monkeypatch.setattr(_registry, "default_placement", lambda name: "elsewhere")
    assert constant(backend, TABLE, None, "int32") is not on_default


def test_no_traced_conversion_is_kept(backend: Backend) -> None:
    """A table converted inside ``Backend.jit``, beside a traced and a concrete array, is not kept
    as a tracer: converted again outside, it has a device and computes (on JAX a kept tracer
    would raise there, out of its trace; on PyTorch ``jit`` is the identity)."""
    table = np.arange(4)
    concrete = backend.asarray(np.zeros(4), "float64")

    def traced(x: Any) -> Any:
        on_traced = constant(backend, table, x, "int32")
        return x + on_traced + constant(backend, table, concrete, "int32")

    np.testing.assert_array_equal(backend.to_numpy(backend.jit(traced)(concrete)), 2 * table)
    again = constant(backend, table, concrete, "int32")
    assert device_of(again) is not None
    np.testing.assert_array_equal(backend.to_numpy(concrete + again), table)


def test_the_default_placement_follows_the_backend(backend: Backend) -> None:
    """``default_placement`` follows the backend's own default device, so an entry kept for a
    ``like`` without a device is not given once that default changes: PyTorch's
    ``torch.device`` context (here ``"meta"``), JAX's ``jax.default_device``."""
    outside = constant(backend, TABLE, None, "int32")
    if backend.name == "torch":
        import torch

        with torch.device("meta"):
            inside = constant(backend, TABLE, None, "int32")
        assert inside.device.type == "meta"
    else:
        import jax

        with jax.default_device(jax.devices("cpu")[0]):
            assert _registry.default_placement("jax") is not None
            inside = constant(backend, TABLE, None, "int32")
    assert inside is not outside
    assert constant(backend, TABLE, None, "int32") is outside


def test_a_table_converted_under_the_gradient_is_kept(backend: Backend) -> None:
    """Inside ``Backend.value_and_grad`` (no trace to compile: JAX's ``grad``, PyTorch's
    ``torch.func``) a conversion is a plain array: it is kept, and the gradient is right. On JAX
    the ``like`` is a tracer without a device (the key holds the default placement); on PyTorch
    a wrapped tensor that names its device."""
    weights = np.array([1.0, 2.0, 3.0])

    def scalar(x: Any) -> Any:
        return backend.xp.sum(x * constant(backend, weights, x, "float64"))

    x = backend.asarray(np.ones(3), "float64")
    backend.value_and_grad(scalar)(x)
    _, gradient = backend.value_and_grad(scalar)(x)
    assert _arrays._converted.cache_info()[:2] == (1, 1)  # one hit, one miss
    np.testing.assert_array_equal(backend.to_numpy(gradient), weights)


def _inference(torch: Any) -> Any:
    return torch.inference_mode()


def _fake(torch: Any) -> Any:
    from torch._subclasses.fake_tensor import FakeTensorMode

    return FakeTensorMode()


@pytest.mark.parametrize("mode", [_inference, _fake], ids=["inference-mode", "fake-tensor"])
def test_no_tensor_of_a_torch_mode_is_kept(mode: Callable[[Any], Any], backend: Backend) -> None:
    """A table converted inside ``torch.inference_mode`` (an inference tensor) or a
    ``FakeTensorMode`` of ``torch.compile`` (a ``FakeTensor``) is not kept: converted again
    outside, it is a plain tensor, through which a gradient flows."""
    if backend.name != "torch":
        pytest.skip("inference tensors and FakeTensors are PyTorch's")
    import torch

    weights = np.array([1.0, 2.0, 3.0])
    with mode(torch):
        constant(backend, weights, torch.zeros(3, dtype=torch.float64), "float64")
    again = constant(backend, weights, torch.zeros(3, dtype=torch.float64), "float64")
    assert type(again) is torch.Tensor
    assert not again.is_inference()
    x = torch.ones(3, dtype=torch.float64, requires_grad=True)
    (x * again).sum().backward()  # type: ignore[no-untyped-call]
    np.testing.assert_array_equal(x.grad.numpy(), weights)  # type: ignore[union-attr]
