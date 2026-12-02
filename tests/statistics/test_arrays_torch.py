"""The conversions ``constant`` never keeps on PyTorch (final review of step 1, P2B-02): an
inference tensor of ``torch.inference_mode``, which would break a later backward pass, and a
``FakeTensor`` of ``torch.compile``'s ``FakeTensorMode``, which would reach later real calls.
And the device of the arrays the statistics create, on PyTorch's ``meta`` device (found on an
NVIDIA A100, 2 December 2026): an array created without a device lands on the CPU, and combining
it with one on ``meta`` raises as it does with one on a GPU, so these tests catch on a CPU what
only a GPU run showed.
On an explicit ``TorchBackend``, as ``tests/backend/test_torch.py``: these tensors are PyTorch's;
collected in the torch run only (``conftest.py``), the JAX job having no PyTorch.
The other rules of the cache are in ``test_arrays.py``, on both backends.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

import estel
from estel import (
    Data,
    Data1D,
    Data2D,
    DataHealpix,
    DataTensorProd,
    STOperator,
    STOperatorTensorProd,
    STStatistics,
)
from estel.backend import _registry
from estel.backend.torch._primitives import TorchBackend
from estel.data import _base
from estel.statistics import _arrays, _layout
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


# ---------------------------------------------------------------------- the device of new arrays


def _field(shape: tuple[int, ...]) -> NDArray[np.float64]:
    values: NDArray[np.float64] = np.random.default_rng(0).standard_normal(shape)
    return values


def _corner() -> NDArray[np.bool_]:
    mask = np.zeros((32, 32), dtype=bool)
    mask[:3, :5] = True
    return mask


GEOMETRIES: dict[str, Callable[[], tuple[Data, Any]]] = {
    "1D": lambda: (Data1D(_field((1, 1, 16)), pbc=True), 2),
    "2D": lambda: (Data2D(_field((1, 1, 16, 16)), pbc=True), 2),
    "2D-mask": lambda: (Data2D(_field((1, 1, 32, 32)), _corner(), pbc=False), 2),
    "HEALPix": lambda: (DataHealpix(_field((48,))), 1),
    "tensor-product": lambda: (
        DataTensorProd(_field((1, 1, 8, 8, 4)), [Data2D, Data1D], pbc=[True, True]),
        [1, 1],
    ),
}
"""The smallest data of each geometry and their J; the tensor product has two orientation shapes
in S1 and S2 (low-pass scales), whose full grids are padded with NaN (``_layout.pad_nan``)."""


def _on_meta(data: Data, J: Any) -> STStatistics:  # noqa: N803 (maths.md notation)
    """The statistics, normalised by themselves, of data of the shape of ``data`` on the ``meta``
    device: the filters of its operator's plan built there, and ``data`` given an array there."""
    operator = STOperatorTensorProd if isinstance(data, DataTensorProd) else STOperator
    plan = operator(data, J).plan
    filters = plan._build_filters("torch", "float64", "meta")
    array = torch.zeros(data.shape, dtype=torch.float64, device="meta")
    return estel.functional.scattering(data.with_array(array), plan, filters)


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_statistics_create_their_arrays_on_the_device_of_the_data(geometry: str) -> None:
    """The loop, the full grid of every family, the flat vector and the views of the reference,
    computed on ``meta``, are on ``meta``: no array of theirs is created on the default device
    (the full grids of the S1 and S2 of a tensor product were, on a GPU)."""
    stats = _on_meta(*GEOMETRIES[geometry]())
    reference = stats._reference
    assert reference is not None
    views = [stats.full_grid(grid.name) for grid in stats._layout.grids]
    views += [stats.to_vector(), reference.s2_sqrt, reference.ps_sqrt]
    assert {str(view.device) for view in views if view is not None} == {"meta"}


def test_reading_or_writing_no_chunk_stays_on_the_device_of_the_buffer() -> None:
    """Reading no chunk of a buffer (``_layout.unpack``) and writing no chunk (``_layout.pack``)
    give empty arrays on the device of the buffer, which are combined with those of the other
    chunks."""
    layout = STOperator(Data1D(_field((1, 1, 16)), pbc=True), 2).plan._layout()
    backend = TorchBackend()
    buffer = torch.zeros((1, layout.n_floats), dtype=torch.float64, device="meta")
    read = _layout.unpack(backend, buffer, _layout.unpack_spec(layout, "S1", np.arange(0)))
    written = _layout.pack(backend, read, _layout.pack_spec(layout, "S1"))
    assert (str(read.device), str(written.device)) == ("meta", "meta")


def test_loaded_statistics_go_on_the_default_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``STStatistics.load`` puts every array of the statistics on the default device of ESTEL,
    here ``meta`` in place of a GPU, where ``STOperator.from_statistics`` builds its filters:
    that operator then normalises data there by the loaded reference (decision of 2 December
    2026). The example data the plan is rebuilt from look at their values: they stay on the
    CPU."""
    data = Data2D(_field((1, 1, 16, 16)), pbc=True)
    STOperator(data, 2).apply(data).save(tmp_path / "stats.npz")
    monkeypatch.setattr(_registry, "_device", "meta")
    monkeypatch.setattr(_base, "default_device", lambda: "cpu")
    loaded = STStatistics.load(tmp_path / "stats.npz")
    buffer, reference, standardization = loaded._tree_flatten()[0]
    on_meta = data.with_array(torch.zeros(data.shape, dtype=data.array.dtype, device="meta"))
    again = STOperator.from_statistics(loaded).apply(on_meta, norm="ref")
    arrays = [buffer, *reference, *standardization, again.to_vector()]
    assert {str(array.device) for array in arrays} == {"meta"}
