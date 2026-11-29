"""The conversions ``constant`` never keeps on PyTorch (final review of step 1, P2B-02): an
inference tensor of ``torch.inference_mode``, which would break a later backward pass, and a
``FakeTensor`` of ``torch.compile``'s ``FakeTensorMode``, which would reach later real calls.
On an explicit ``TorchBackend``, as ``tests/backend/test_torch.py``: these tensors are PyTorch's;
collected in the torch run only (``conftest.py``), the JAX job having no PyTorch.
The other rules of the cache are in ``test_arrays.py``, on both backends.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch

from estel.backend.torch._primitives import TorchBackend
from estel.statistics import _arrays
from estel.statistics._arrays import constant


def _fake_tensor_mode() -> Any:
    # A private module of torch, imported here so that a move fails this case only.
    from torch._subclasses.fake_tensor import FakeTensorMode

    return FakeTensorMode()


MODES: dict[str, Callable[[], Any]] = {
    "inference-mode": torch.inference_mode,
    "fake-tensor": _fake_tensor_mode,
}


@pytest.fixture(autouse=True)
def _empty_cache() -> None:
    _arrays._converted.cache_clear()


@pytest.mark.parametrize("mode", MODES.values(), ids=MODES.keys())
def test_no_tensor_of_a_torch_mode_is_kept(mode: Callable[[], Any]) -> None:
    """A table converted inside the mode is not kept: converted again outside, it is a plain
    tensor, through which a gradient flows."""
    backend = TorchBackend()
    weights = np.array([1.0, 2.0, 3.0])
    with mode():
        constant(backend, weights, torch.zeros(3, dtype=torch.float64), "float64")
    again = constant(backend, weights, torch.zeros(3, dtype=torch.float64), "float64")
    assert type(again) is torch.Tensor
    assert not again.is_inference()
    x = torch.ones(3, dtype=torch.float64, requires_grad=True)
    (x * again).sum().backward()  # type: ignore[no-untyped-call]
    np.testing.assert_array_equal(x.grad.numpy(), weights)  # type: ignore[union-attr]
