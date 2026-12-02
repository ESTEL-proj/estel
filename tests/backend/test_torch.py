"""What the conformance suite cannot say without naming PyTorch (task T1.2).

The backend-neutral checks are in ``test_conformance.py``; these pin the PyTorch choices of
Part II, §12.3: ``lbfgs`` is ``torch.optim.LBFGS(line_search_fn="strong_wolfe")``, keys
leave the global random state alone, and nothing returned shares memory with an input;
``register_pytree`` registers with ``torch.utils._pytree``, imported when it is called
(task T2.9); ``ensure_full_precision`` switches TF32 off for float32 on CUDA.
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import torch
import torch.utils._pytree as pytree

from estel.backend._protocol import Backend, DType
from estel.backend.torch import _primitives
from estel.backend.torch._primitives import TorchBackend
from tests.backend.test_conformance import pair_class, register_pair


def test_satisfies_the_protocol() -> None:
    backend: Backend = TorchBackend()  # checked by mypy
    assert backend.name == "torch"


@pytest.mark.parametrize("max_iter", [1, 2, 3, 7, 25])
@pytest.mark.parametrize("seed", range(5))
def test_lbfgs_is_one_torch_step(max_iter: int, seed: int, dtype: DType) -> None:
    """Same iterates, bit for bit, and as many iterations as a single ``LBFGS.step``; ``fun``
    evaluated once per point the single step evaluates, although the driver runs one step per
    iteration, each opening at the point the previous one accepted (finding P6-01 of the final
    review). The single step itself may evaluate a point twice, when a tiny step leaves it
    unchanged in float32."""
    torch_dtype = {"float32": torch.float32, "float64": torch.float64}[dtype]
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(12, 6, generator=generator, dtype=torch_dtype)
    b = torch.randn(12, generator=generator, dtype=torch_dtype)
    points: list[torch.Tensor] = []

    def fun(x: torch.Tensor) -> torch.Tensor:
        points.append(x.detach().clone())
        return (torch.sin(a @ x - b) ** 2).sum() + 0.1 * (x**4).sum()

    settings: dict[str, Any] = {
        "history_size": 4,
        "tolerance_grad": 1e-9,
        "tolerance_change": 1e-11,
    }
    x = torch.zeros(6, dtype=torch_dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [x], lr=1, max_iter=max_iter, line_search_fn="strong_wolfe", **settings
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = fun(x)
        loss.backward()  # type: ignore[no-untyped-call]
        return loss

    optimizer.step(closure)  # type: ignore[no-untyped-call]
    distinct = [p for i, p in enumerate(points) if not any(torch.equal(p, q) for q in points[:i])]
    points.clear()
    result = TorchBackend().lbfgs(
        fun, torch.zeros(6, dtype=torch_dtype), max_iter=max_iter, **settings
    )
    assert torch.equal(result.x, x.detach())
    assert result.losses.shape == (optimizer.state[x]["n_iter"],)
    assert len(points) == len(distinct)


def test_lbfgs_state_is_numpy_and_resumes_bit_for_bit(tmp_path: Any) -> None:
    """The state is NumPy arrays and Python scalars (``LbfgsState``): saved with ``numpy.savez``
    and loaded back, it resumes the run with the same iterates, bit for bit (synthesis
    checkpoints, Part II, §12.9; maths.md M-SYN-LBFGS)."""
    generator = torch.Generator().manual_seed(4)
    a = torch.randn(12, 6, generator=generator, dtype=torch.float64)

    def fun(x: torch.Tensor) -> torch.Tensor:
        return (torch.sin(a @ x - 1) ** 2).sum() + 0.1 * (x**4).sum()

    backend = TorchBackend()
    x0 = torch.zeros(6, dtype=torch.float64)
    whole = backend.lbfgs(fun, x0, max_iter=9, max_eval=11, history_size=3)
    first = backend.lbfgs(fun, x0, max_iter=5, max_eval=11, history_size=3)
    arrays = {k: v for k, v in first.state.items() if isinstance(v, np.ndarray)}
    scalars = {k: v for k, v in first.state.items() if not isinstance(v, np.ndarray)}
    assert all(isinstance(v, int | float | str | bool) for v in scalars.values())
    np.savez(tmp_path / "state.npz", **arrays)  # type: ignore[arg-type]  # numpy stubs
    with np.load(tmp_path / "state.npz") as stored:
        state = {**scalars, **{k: stored[k] for k in stored.files}}
    second = backend.lbfgs(
        fun, first.x, max_iter=4, max_eval=11 - first.n_evals, history_size=3, state=state
    )
    assert torch.equal(second.x, whole.x)
    assert torch.equal(torch.cat([first.losses, second.losses]), whole.losses)


def test_random_normal_leaves_the_global_state_alone(dtype: DType) -> None:
    backend = TorchBackend()
    state = torch.get_rng_state()
    backend.random_normal(backend.make_key(3), (100,), dtype)
    assert torch.equal(state, torch.get_rng_state())


def test_outputs_share_no_memory_with_inputs(dtype: DType) -> None:
    backend = TorchBackend()
    x = backend.asarray(np.arange(6.0).reshape(2, 3), dtype).requires_grad_(True)
    stopped = backend.stop_gradient(x)
    assert not stopped.requires_grad
    assert stopped.data_ptr() != x.data_ptr()
    padded = backend.pad(x, [(0, 0)], [1], "circular")
    assert padded.data_ptr() != x.data_ptr()
    pairs = backend.complex_to_real_pairs(backend.real_pairs_to_complex(x[:, :2]))
    assert pairs.data_ptr() != x.data_ptr()
    array = backend.to_numpy(x)
    np.testing.assert_array_equal(array, np.arange(6.0).reshape(2, 3).astype(dtype))


@pytest.mark.dtype
def test_asarray_uses_the_default_device(dtype: DType) -> None:
    x = TorchBackend().asarray(np.ones(3), dtype)
    assert x.device == torch.get_default_device()
    assert x.dtype == {"float32": torch.float32, "float64": torch.float64}[dtype]


class TestRegisterPytree:
    """``register_pytree`` is ``torch.utils._pytree.register_pytree_node``, imported when it is
    called, with a fallback to the older name and a clear error without either (task T2.9)."""

    def test_torch_pytree_sees_the_children(self, dtype: DType) -> None:
        backend = TorchBackend()
        pair = register_pair(backend)
        a, b = backend.asarray(np.ones(3), dtype), backend.asarray(np.zeros(2), dtype)
        leaves, spec = pytree.tree_flatten(pair(a, b, "label"))
        assert len(leaves) == 2
        assert leaves[0] is a
        assert leaves[1] is b
        rebuilt = pytree.tree_unflatten(leaves, spec)
        assert type(rebuilt) is pair
        assert rebuilt.label == "label"
        doubled = pytree.tree_map(lambda x: 2 * x, pair(a, b, "label"))
        assert type(doubled) is pair
        assert torch.equal(doubled.a, 2 * a)

    def test_falls_back_to_the_older_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delattr(pytree, "register_pytree_node")
        backend = TorchBackend()
        pair = register_pair(backend)
        leaves, _ = pytree.tree_flatten(pair(torch.ones(2), torch.zeros(1), "label"))
        assert len(leaves) == 2

    @pytest.mark.parametrize("missing", ["module", "functions"])
    def test_without_the_private_module_says_what_to_do(
        self, missing: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if missing == "module":
            monkeypatch.setitem(sys.modules, "torch.utils._pytree", None)
        else:
            monkeypatch.delattr(pytree, "register_pytree_node")
            monkeypatch.delattr(pytree, "_register_pytree_node")
        backend = TorchBackend()
        pair: Any = pair_class()
        with pytest.raises(
            RuntimeError,
            match=r"^ESTEL could not register its objects as pytrees with PyTorch .*report this "
            r"PyTorch version in an ESTEL issue\.$",
        ):
            backend.register_pytree(pair, lambda p: ((), None), lambda aux, ch: pair)
        x = backend.asarray(np.ones(2), "float32")  # the rest of the backend still works
        assert backend.to_numpy(backend.stop_gradient(x)).sum() == 2.0


class TestEnsureFullPrecision:
    """``ensure_full_precision`` switches TF32 off for float32 on CUDA, once per process, and
    says so once (LF62, question 3; decision of 2 December 2026). Setting PyTorch's flags needs
    no GPU. Each test starts with ESTEL's check not yet made, and puts back the flags it sets:
    they are process-wide, but act on CUDA only."""

    @pytest.fixture(autouse=True)
    def _restore_the_flags(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        monkeypatch.setattr(_primitives, "_tf32_checked", False)
        cudnn, matmul = torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision()
        yield
        torch.backends.fp32_precision = "none"  # type: ignore[attr-defined]
        torch.backends.cudnn.fp32_precision = "none"
        torch.backends.cudnn.allow_tf32 = cudnn
        torch.set_float32_matmul_precision(matmul)

    @staticmethod
    def _allow_tf32() -> None:
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    @pytest.mark.parametrize("device", ["cuda", "cuda:1"])
    def test_switches_tf32_off_for_float32_on_cuda(self, device: str) -> None:
        self._allow_tf32()
        with pytest.warns(UserWarning, match="^ESTEL switched TF32 off") as record:
            _primitives.ensure_full_precision(device, "float32")
        assert not torch.backends.cudnn.allow_tf32
        assert torch.get_float32_matmul_precision() == "highest"
        [notice] = record
        assert notice.filename == __file__  # the caller's line, outside ESTEL
        assert str(notice.message) == (
            "ESTEL switched TF32 off in this process for cuDNN convolutions and float32 matrix "
            "products on CUDA (torch.backends.cudnn.allow_tf32 = False and "
            'torch.set_float32_matmul_precision("highest")), so that float32 means IEEE float32 '
            "on CUDA as on CPU: TF32 keeps about 3 significant digits, and moves ESTEL's float32 "
            "statistics beyond their tolerances. ESTEL does this once, when it builds its first "
            "operator for a CUDA device in float32, and leaves these settings alone afterwards. "
            "To use TF32 anyway, run torch.backends.cudnn.allow_tf32 = True and "
            'torch.set_float32_matmul_precision("high") after building that operator.'
        )

    @pytest.mark.parametrize(
        ("device", "dtype"), [("cpu", "float32"), (None, "float32"), ("cuda", "float64")]
    )
    def test_leaves_the_flags_alone_on_cpu_and_in_float64(
        self, device: str | None, dtype: str
    ) -> None:
        self._allow_tf32()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _primitives.ensure_full_precision(device, dtype)
        assert torch.backends.cudnn.allow_tf32
        assert torch.get_float32_matmul_precision() == "high"

    def test_warns_once_and_a_later_setting_wins(self) -> None:
        torch.backends.cudnn.allow_tf32 = True  # PyTorch's defaults
        torch.set_float32_matmul_precision("highest")
        with pytest.warns(UserWarning, match=r"for cuDNN convolutions on CUDA \(torch\.backends"):
            _primitives.ensure_full_precision("cuda", "float32")
        self._allow_tf32()  # the user opts back in, after the first operator
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _primitives.ensure_full_precision("cuda:0", "float32")
        assert torch.backends.cudnn.allow_tf32
        assert torch.get_float32_matmul_precision() == "high"

    def test_says_nothing_when_tf32_was_off(self) -> None:
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _primitives.ensure_full_precision("cuda", "float32")
        assert not torch.backends.cudnn.allow_tf32

    def test_overrides_a_parent_level_of_the_newer_api(self) -> None:
        """``torch.backends.fp32_precision = "tf32"`` outranks ``allow_tf32 = False``: the
        operations are set too, and ``allow_tf32`` stays readable (``torch.export`` reads it)."""
        torch.backends.fp32_precision = "tf32"  # type: ignore[attr-defined]
        with pytest.warns(UserWarning, match="for cuDNN convolutions"):
            _primitives.ensure_full_precision("cuda", "float32")
        assert _primitives._CUDNN.conv.fp32_precision == "ieee"
        assert torch.backends.cuda.matmul.fp32_precision == "ieee"
        assert not torch.backends.cudnn.allow_tf32
