"""ESTEL on ``"mps"``, the GPU of a Mac, where PyTorch has no float64 (card LF102).

CI has no such GPU. The first tests need none: they check on the CPU, or on PyTorch's fake
tensors, which carry a device name and no data, that nothing asks for double precision there. The
last one computes on the GPU. It runs only where PyTorch has MPS and ``ESTEL_TEST_MPS=1`` is
set, so that ``make check`` on a Mac never uses the GPU unasked::

    ESTEL_TEST_MPS=1 uv run --locked pytest tests/backend/test_mps.py
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch._dynamo  # the first FakeTensorMode imports it, 0.7 s: here, so that no test pays
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map_only

import estel
from estel.backend import _registry
from estel.backend.torch import _optim, _primitives
from estel.data import _moments
from tests._tolerances import MPS, ROUNDING

_DOUBLE = (torch.float64, torch.complex128)


@pytest.fixture(autouse=True)
def _on_torch_in_float32(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("estel._config._dtype", "float32")
    monkeypatch.setattr(_registry, "_device", "cpu")


class _NoDouble(TorchDispatchMode):  # type: ignore[no-untyped-call]  # unannotated in torch
    """Fails at the first operation that makes an array in double precision, as MPS does."""

    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        out = func(*args, **(kwargs or {}))
        made = [t.dtype for t in tree_leaves(out) if isinstance(t, torch.Tensor)]
        assert not set(made) & set(_DOUBLE), f"{func} gives {made}: MPS has no double precision"
        return out


def _data(name: str) -> tuple[Any, Callable[[], Any]]:
    """Data of one geometry and what builds its operator."""
    rng = np.random.default_rng(0)
    hole = np.zeros((16, 16), dtype=bool)
    hole[0, 0] = True
    if name == "2D":
        data: Any = estel.Data2D(rng.standard_normal((16, 16)), pbc=True)
    elif name == "2D large":
        data = estel.Data2D(rng.standard_normal((256, 256)), pbc=False)
    elif name == "2D masked":
        data = estel.Data2D(rng.standard_normal((16, 16)), hole, pbc=False)
    elif name == "1D":
        data = estel.Data1D(rng.standard_normal(64), pbc=True)
    elif name == "HEALPix":
        data = estel.DataHealpix(rng.standard_normal(192))
    else:
        blocks = [estel.Data2D, estel.Data1D]
        data = estel.DataTensorProd(rng.standard_normal((8, 8, 8)), blocks, pbc=[True, True])
        return data, lambda: estel.STOperatorTensorProd(data, J=(1, 1), L=(2, 1))
    return data, lambda: estel.STOperator(data, J=2)


@pytest.mark.parametrize(
    ("device", "real", "complex_"),
    [
        ("mps", torch.float32, torch.complex64),
        ("cuda:0", torch.float64, torch.complex128),
        ("cpu", torch.float64, torch.complex128),
    ],
)
def test_sums_are_in_double_precision_but_on_mps(
    device: str, real: torch.dtype, complex_: torch.dtype
) -> None:
    with FakeTensorMode():
        x = torch.empty(3, dtype=torch.float32, device=device)
        z = torch.empty(3, dtype=torch.complex64, device=device)
    assert _registry.sum_dtype(x) == real
    assert _registry.sum_dtype(z) == complex_
    assert _registry.prefers_real_products(z) is (device == "mps")


@pytest.mark.parametrize(
    ("device", "shape", "way"),
    [
        ("mps", (2, 4, 16, 4096), "gram_sums_in_real"),
        ("mps", (1, 1, 11, 2048), "gram_sums_by_pixel"),
        ("mps", (1, 4, 11, 2048), None),  # several orientations: PyTorch's batched product
        ("mps", (1, 1, 60, 2048), None),  # the table of the products would be too large
        ("cpu", (1, 1, 11, 2048), None),
        ("cuda:0", (2, 4, 16, 4096), None),
    ],
)
def test_the_form_of_the_products(device: str, shape: tuple[int, ...], way: str | None) -> None:
    with FakeTensorMode():
        rows = torch.empty(shape, dtype=torch.complex64, device=device)
    found = _moments.gram_way(rows, shape[-2] + 1)
    assert (None if found is None else found.__name__) == way


class _Lengths(TorchDispatchMode):  # type: ignore[no-untyped-call]  # unannotated in torch
    """Records the number of terms that each matrix product adds."""

    def __init__(self) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self.found: list[int] = []

    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        if func.name() in ("aten::mm", "aten::bmm"):
            self.found.append(int(args[0].shape[-1]))
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize(("device", "lengths"), [("mps", [16384, 16384, 7232]), ("cpu", [40000])])
def test_long_products_are_cut_in_blocks_on_mps(device: str, lengths: list[int]) -> None:
    """A product of 16 channels over 40,000 pixels, that of the spectrum of open data (M-PS-2D):
    PyTorch's issue 195163 gives wrong values from 32,767 terms on."""
    record = _Lengths()
    with FakeTensorMode(), record:
        a = torch.empty((1, 3, 16, 40000), dtype=torch.float32, device=device)
        out = _registry.current_backend().matmul(a, a.mT)
    assert record.found == lengths
    assert out.shape == (1, 3, 16, 16)


def test_a_product_in_blocks_is_the_product() -> None:
    """Values and gradient, with a last block shorter than the others."""
    rng = np.random.default_rng(3)
    a = torch.from_numpy(rng.standard_normal((2, 3, 17))).requires_grad_(True)
    b = torch.from_numpy(rng.standard_normal((2, 17, 4))).requires_grad_(True)
    found = [_primitives._matmul_in_blocks(a, b, 5), a @ b]
    slopes = [torch.autograd.grad((y**2).sum(), (a, b)) for y in found]
    torch.testing.assert_close(found[0], found[1])
    torch.testing.assert_close(slopes[0], slopes[1])


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_double_precision_is_refused_on_mps(dtype: Any) -> None:
    with pytest.raises(ValueError, match=r"set_default_dtype\('float32'\).*'cpu'"):
        _registry.current_backend().asarray(np.zeros(3), dtype, "mps")


@pytest.mark.parametrize("chosen", [True, False], ids=["set_default_device", "first operator"])
def test_an_old_pytorch_warns_once_on_mps(chosen: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """PyTorch's issue 177734: wrong gradients of complex products, silently, in 2.10. One warning
    per process, when the device is chosen or else at the first operator; none from 2.15 on, nor
    on the CPU."""

    def use(version: str, device: str = "mps") -> list[warnings.WarningMessage]:
        monkeypatch.setattr(torch, "__version__", version)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if chosen:
                estel.set_default_device(device)
            else:
                _registry.ensure_full_precision("torch", device, "float32")
        return caught

    monkeypatch.setattr(_primitives, "available_devices", lambda: ("cpu", "mps"))
    for version in ("2.15.0", "2.16.1+cpu", "3.0.0a0"):
        monkeypatch.setattr(_primitives, "_mps_version_checked", False)
        assert not use(version)
    monkeypatch.setattr(_primitives, "_mps_version_checked", False)
    assert not use("2.14.1", "cpu")
    (warning,) = use("2.14.1")
    assert warning.category is UserWarning
    assert str(warning.message).startswith("gradients, and so syntheses, can be wrong")
    assert "estel.set_default_device('cpu')" in str(warning.message)
    assert not use("2.14.1")


def test_a_synthesis_in_float64_from_statistics_on_mps_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Float32 statistics on the device, then ``set_default_dtype("float64")``: ESTEL's message,
    not PyTorch's. Only the name of the device of the statistics is replaced: they stay on the
    CPU."""
    data, build = _data("2D")
    stats = build().apply(data)
    monkeypatch.setattr("estel._config._dtype", "float64")
    monkeypatch.setattr("estel.synthesis._api.device_of", lambda _: "mps")
    with pytest.raises(ValueError, match=r"set_default_dtype\('float32'\)"):
        estel.synthesize_from_stats(stats, n_batch=1, max_iter=1)


def test_lbfgs_with_its_vectors_on_the_cpu_is_lbfgs() -> None:
    """The way L-BFGS runs for MPS, on a point of the CPU, gives the iterates of the plain driver
    bit for bit; a run stopped after 3 iterations resumes from its state on either."""
    scale = torch.linspace(1.0, 30.0, 12)
    x0 = torch.from_numpy(np.random.default_rng(4).standard_normal(12).astype(np.float32))
    options: dict[str, Any] = {
        "lr": 1.0, "max_eval": 40, "history_size": 5, "tolerance_grad": 0, "tolerance_change": 0
    }  # fmt: skip

    def fun(x: torch.Tensor) -> torch.Tensor:
        return ((scale * x) ** 2).sum() + (x**4).sum()

    whole = _optim.lbfgs(fun, x0, max_iter=8, **options)
    again = _optim.lbfgs_on_cpu(fun, x0, max_iter=8, **options)
    assert torch.equal(again.x, whole.x)
    assert torch.equal(again.losses, whole.losses)
    assert again.n_evals == whole.n_evals
    first = _optim.lbfgs_on_cpu(fun, x0, max_iter=3, **options)
    for resume in (_optim.lbfgs, _optim.lbfgs_on_cpu):
        rest = resume(fun, first.x, max_iter=5, state=first.state, **options)
        assert torch.equal(rest.x, whole.x)


def _sums_of_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    """The sums and the products of MPS on the CPU, the pixels cut in blocks of 7: the real products
    above 40 pixels, pixel by pixel below."""
    monkeypatch.setattr(_moments, "GRAM_BLOCK", 7)
    monkeypatch.setattr(_moments, "COMPLEX_PRODUCT_LIMIT", 40)
    monkeypatch.setattr(_primitives, "sum_dtype", lambda x: x.dtype)
    monkeypatch.setattr(_primitives, "prefers_real_products", lambda x: True)


@pytest.mark.parametrize(
    "order", [1, pytest.param(2, marks=pytest.mark.slow)], ids=["gradient", "second-order"]
)
@pytest.mark.parametrize("name", ["2D", "2D masked", "1D", "HEALPix", "2D+1D"])
def test_no_double_precision_without_float64(
    name: str, order: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the sums of MPS, the statistics and their gradient keep their values, within
    ``[rounding.float32]``, and no operation of the forward pass nor of the derivatives makes a
    float64 array. Slow: the second derivatives, which belong to the full tier."""
    data, build = _data(name)

    def run() -> tuple[torch.Tensor, ...]:
        array = data.array.clone().requires_grad_(True)
        if name == "2D+1D":
            blocks = [estel.Data2D, estel.Data1D]
            field: Any = estel.DataTensorProd(array, blocks, pbc=[True, True])
        else:
            field = type(data)._from_parts(array, data.mask, data.pbc, "torch", data._meta())
        vector = build().apply(field).to_vector()
        (grad,) = torch.autograd.grad((vector**2).sum(), array, create_graph=True)
        if order == 1:
            return vector.detach(), grad.detach()
        (second,) = torch.autograd.grad((grad**2).sum(), array)
        return (second,)

    expected = run()
    _sums_of_mps(monkeypatch)
    with _NoDouble():  # type: ignore[no-untyped-call]
        got = run()
    rtol, atol = ROUNDING["float32"]
    for a, b in zip(got, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=rtol, atol=atol * float(b.abs().max()))


@pytest.mark.slow
def test_no_double_precision_in_a_synthesis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the sums of MPS, no operation of a synthesis, of its resumption from a checkpoint, nor
    of the saving and loading of statistics makes a float64 array. Slow: two syntheses."""
    data, build = _data("2D")
    _sums_of_mps(monkeypatch)
    options: dict[str, Any] = {"max_iter": 4, "st_kwargs": {"J": 2}}
    with _NoDouble():  # type: ignore[no-untyped-call]
        run = estel.synthesize_from_maps(
            data, checkpoint_every=2, checkpoint_dir=tmp_path / "run", **options
        )
        resumed = estel.synthesize_from_maps(data, resume_from=run.checkpoints[0], **options)
        build().apply(data).save(tmp_path / "statistics.npz")
        estel.STStatistics.load(tmp_path / "statistics.npz")
    np.testing.assert_array_equal(np.asarray(resumed.field), np.asarray(run.field))


class _IndexByShape(TorchFunctionMode):
    """Indexes a fake array by its shape alone: PyTorch's own indexing asks for the driver of the
    device, which PyTorch has for MPS on a Mac only."""

    def __torch_function__(
        self, func: Any, types: Any, args: Any = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        if func is not torch.Tensor.__getitem__:
            return func(*args, **(kwargs or {}))
        x, index = args
        arrays = [t for t in tree_leaves(index) if isinstance(t, torch.Tensor)]
        assert all(t.device == x.device for t in arrays), "an index is on another device"
        x_meta, index_meta = tree_map_only(
            torch.Tensor, lambda t: torch.empty(t.shape, dtype=t.dtype, device="meta"), (x, index)
        )
        return torch.empty(x_meta[index_meta].shape, dtype=x.dtype, device=x.device)


@pytest.mark.slow
def test_the_operator_runs_on_arrays_named_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    """The forward pass on fake arrays of the device ``mps``, with its products: every array of the
    plan goes there, none in double precision, and no operation mixes it with the CPU. It runs
    where PyTorch is not built for MPS too, as on CI: hence the index of the device, without which
    a transfer asks for its driver, and ``_IndexByShape``. Slow: thousands of operations on fake
    arrays, 0.7 s of CPU on an M1 Pro, too near the budget of 1 s for CI, which is slower."""
    monkeypatch.setattr(_moments, "GRAM_BLOCK", 100)
    monkeypatch.setattr(_moments, "COMPLEX_PRODUCT_LIMIT", 100)
    data, build = _data("2D masked")
    _registry._device = "mps:0"
    fake = FakeTensorMode(allow_non_fake_inputs=True)
    with fake, _NoDouble(), _IndexByShape():  # type: ignore[no-untyped-call]
        array = torch.zeros(data.array.shape, dtype=torch.float32, device="mps:0")
        field = type(data)._from_parts(array, data.mask, data.pbc, "torch", data._meta())
        vector = build().apply(field).to_vector()
    assert vector.device.type == "mps"


@pytest.mark.skipif(
    os.environ.get("ESTEL_TEST_MPS") != "1" or not torch.backends.mps.is_available(),
    reason="computes on the GPU of a Mac: set ESTEL_TEST_MPS=1 on a Mac to run it",
)
@pytest.mark.parametrize("name", ["2D", "2D masked", "1D", "HEALPix", "2D+1D", "2D large"])
def test_mps_equals_the_cpu_in_float64(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The statistics on the GPU, in float32, against the CPU in float64, within
    ``[mps.float32.vector]`` of ``tests/tolerances.toml``: small data in blocks of 100 pixels,
    and a map of 256² in the blocks of the engine."""
    if name != "2D large":
        monkeypatch.setattr(_moments, "GRAM_BLOCK", 100)
    _registry._device = "mps"
    data, build = _data(name)
    got = build().apply(data).to_vector()
    assert got.device.type == "mps"
    _registry._device = "cpu"
    monkeypatch.setattr("estel._config._dtype", "float64")
    data, build = _data(name)
    expected = build().apply(data).to_vector().numpy()
    rtol, atol = MPS["vector"]
    np.testing.assert_allclose(got.cpu().numpy(), expected, rtol=rtol, atol=atol)
