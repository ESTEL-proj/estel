"""What the conformance suite cannot say without naming PyTorch (task T1.2).

The backend-neutral checks are in ``test_conformance.py``; these pin the PyTorch choices of
transfer document, Part II, §12.3: ``lbfgs`` is
``torch.optim.LBFGS(line_search_fn="strong_wolfe")``, keys leave the global random state alone, and
nothing returned shares memory with an input; ``register_pytree`` registers with
``torch.utils._pytree``, imported when it is called (task T2.9); ``ensure_full_precision`` switches
TF32 off for float32 on CUDA.
"""

from __future__ import annotations

import re
import sys
import warnings
from collections.abc import Callable, Iterator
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
    checkpoints, transfer document, Part II, §12.9; maths.md M-SYN-LBFGS)."""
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


def test_checkpoint_recomputes_under_autograd(dtype: DType) -> None:
    """``checkpoint`` recomputes its block in the backward pass of ``torch.autograd.grad``
    (the block runs twice), the gradient and the double backward are right, and under a
    ``torch.func`` transform, which refuses saved-tensor hooks, the block runs once, without
    the checkpoint (register card LF36)."""
    backend = TorchBackend()
    calls: list[int] = []
    y = backend.asarray(np.array([1.5, -2.0, 0.5]), dtype)

    def block(a: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        return a * c

    def f(a: torch.Tensor) -> torch.Tensor:
        product = backend.checkpoint(block, a, y)
        return torch.sum(product * product)

    x = backend.asarray(np.array([0.3, 1.0, -0.7]), dtype).requires_grad_(True)
    (grad,) = torch.autograd.grad(f(x), x, create_graph=True)
    assert len(calls) == 2, "the block runs once forward and once in the backward pass"
    np.testing.assert_allclose(grad.detach().numpy(), 2 * x.detach().numpy() * y.numpy() ** 2)
    v = backend.asarray(np.array([1.0, 2.0, 3.0]), dtype)
    (hv,) = torch.autograd.grad(torch.sum(grad * v), x)
    np.testing.assert_allclose(hv.numpy(), 2 * y.numpy() ** 2 * v.numpy())
    calls.clear()
    _, func_grad = backend.value_and_grad(f)(x.detach())
    assert len(calls) == 1, "under torch.func the block runs without the checkpoint"
    np.testing.assert_allclose(func_grad.numpy(), grad.detach().numpy())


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


_BACKENDS: Any = torch.backends  # its fp32_precision API is not in PyTorch's type stubs
_FULL = ("ieee", "none")
_OPERATIONS = [
    ("cudnn", "conv"),
    ("cudnn", "rnn"),
    ("cuda", "matmul"),
    ("mkldnn", "matmul"),
    ("mkldnn", "conv"),
    ("mkldnn", "rnn"),
]


def _setting(owner: Any, name: str) -> tuple[Callable[[], Any], Callable[[Any], None]]:
    return (lambda: getattr(owner, name)), (lambda value: setattr(owner, name, value))


# Every TF32 setting of PyTorch 2.15, as (name, read, write), written back in this order: the
# older API first, since its setters also write the operations of the newer one.
_TF32_SETTINGS: list[tuple[str, Callable[[], Any], Callable[[Any], None] | None]] = [
    ("matmul precision", torch.get_float32_matmul_precision, torch.set_float32_matmul_precision),
    ("cudnn.allow_tf32", *_setting(_BACKENDS.cudnn, "allow_tf32")),
    ("cuda.matmul.allow_tf32", _setting(_BACKENDS.cuda.matmul, "allow_tf32")[0], None),
    ("fp32_precision", *_setting(_BACKENDS, "fp32_precision")),
    ("cudnn.fp32_precision", *_setting(_BACKENDS.cudnn, "fp32_precision")),
    ("mkldnn.fp32_precision", *_setting(_BACKENDS.mkldnn, "fp32_precision")),
    *(
        (
            f"{owner}.{op}.fp32_precision",
            *_setting(getattr(getattr(_BACKENDS, owner), op), "fp32_precision"),
        )
        for owner, op in _OPERATIONS
    ),
]


def _tf32_settings() -> dict[str, Any]:
    """Every TF32 setting, as PyTorch reads it; ``None`` where it refuses to read a setting of
    its older API after a mix of its two APIs."""
    values = {}
    for name, read, _ in _TF32_SETTINGS:
        try:
            values[name] = read()
        except RuntimeError:
            values[name] = None
    return values


def _restore_tf32_settings(saved: dict[str, Any]) -> None:
    for name, _, write in _TF32_SETTINGS:
        if write is not None and saved[name] is not None:
            write(saved[name])


def _legacy_flags_on() -> None:
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True


def _newer_api_on_the_operations() -> None:
    _BACKENDS.cudnn.conv.fp32_precision = "tf32"
    _BACKENDS.cuda.matmul.fp32_precision = "tf32"


def _newer_api_on_a_parent_level() -> None:
    _BACKENDS.fp32_precision = "tf32"


def _matmul_then_onednn(legacy: str, onednn: str) -> Callable[[], None]:
    """``torch.set_float32_matmul_precision(legacy)``, then oneDNN's matrix products set apart."""

    def user() -> None:
        torch.set_float32_matmul_precision(legacy)
        _BACKENDS.mkldnn.matmul.fp32_precision = onednn

    return user


class TestEnsureFullPrecision:
    """``ensure_full_precision`` switches TF32 off for float32 on CUDA, once per process, says
    so once, and touches no CPU setting (LF62, question 3; decision of 2 December 2026).
    Setting PyTorch's flags needs no GPU. Each test starts with ESTEL's check not yet made, and
    gives back every TF32 setting as PyTorch reads it, so that the tests share workers."""

    @pytest.fixture(autouse=True)
    def _restore_the_settings(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        monkeypatch.setattr(_primitives, "_tf32_checked", False)
        saved = _tf32_settings()
        yield
        _restore_tf32_settings(saved)
        assert _tf32_settings() == saved

    @pytest.mark.parametrize("device", ["cuda", "cuda:1"])
    def test_switches_tf32_off_for_float32_on_cuda(self, device: str) -> None:
        _legacy_flags_on()
        with pytest.warns(UserWarning, match="^ESTEL switched TF32 off") as record:
            _primitives.ensure_full_precision(device, "float32")
        assert not torch.backends.cudnn.allow_tf32
        assert not torch.backends.cuda.matmul.allow_tf32
        [notice] = record
        assert notice.filename == __file__  # the caller's line, outside ESTEL
        assert str(notice.message) == (
            "ESTEL switched TF32 off on CUDA for this process, for cuDNN convolutions and RNNs "
            "(torch.backends.cudnn.allow_tf32 = False) and CUDA float32 matrix products "
            "(torch.backends.cuda.matmul.allow_tf32 = False), so that float32 means IEEE float32 "
            "on CUDA as on CPU: TF32 keeps about 3 significant digits, and moves ESTEL's float32 "
            "statistics beyond their tolerances. ESTEL does this once, when it builds its first "
            "operator for a CUDA device in float32, and leaves these settings alone afterwards. "
            "To use TF32 anyway, run torch.backends.cudnn.allow_tf32 = True; "
            "torch.backends.cuda.matmul.allow_tf32 = True after building that operator."
        )

    @pytest.mark.parametrize(("device", "dtype"), [("cpu", "float32"), ("cuda", "float64")])
    def test_leaves_the_settings_alone_on_cpu_and_in_float64(self, device: str, dtype: str) -> None:
        _legacy_flags_on()
        before = _tf32_settings()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _primitives.ensure_full_precision(device, dtype)
        assert _tf32_settings() == before

    def test_warns_once_and_a_later_setting_wins(self) -> None:
        with pytest.warns(UserWarning, match=r"for cuDNN convolutions and RNNs \(torch[^)]*\), so"):
            _primitives.ensure_full_precision("cuda", "float32")  # PyTorch's defaults
        _legacy_flags_on()  # the user opts back in, after the first operator
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _primitives.ensure_full_precision("cuda:0", "float32")
        assert torch.backends.cudnn.allow_tf32
        assert torch.backends.cuda.matmul.allow_tf32

    def test_says_nothing_when_tf32_was_off(self) -> None:
        torch.backends.cudnn.allow_tf32 = False
        before = _tf32_settings()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _primitives.ensure_full_precision("cuda", "float32")
        assert _tf32_settings() == before

    @pytest.mark.parametrize(
        ("user", "not_given_back"),
        [
            pytest.param(lambda: None, {}, id="defaults"),
            pytest.param(_legacy_flags_on, {}, id="legacy-flags"),
            pytest.param(lambda: torch.set_float32_matmul_precision("high"), {}, id="matmul-high"),
            pytest.param(
                lambda: torch.set_float32_matmul_precision("medium"), {}, id="matmul-medium"
            ),
            pytest.param(_newer_api_on_the_operations, {}, id="newer-api-operations"),
            pytest.param(_newer_api_on_a_parent_level, {}, id="newer-api-parent"),
            pytest.param(
                _matmul_then_onednn("medium", "ieee"),
                {"matmul precision": "high"},
                id="matmul-medium-onednn-ieee",
            ),
            pytest.param(
                _matmul_then_onednn("medium", "tf32"),
                {"matmul precision": "high"},
                id="matmul-medium-onednn-tf32",
            ),
            pytest.param(_matmul_then_onednn("high", "bf16"), {}, id="matmul-high-onednn-bf16"),
        ],
    )
    def test_the_warning_undoes_it_and_the_cpu_is_untouched(
        self, user: Callable[[], None], not_given_back: dict[str, Any]
    ) -> None:
        """Whatever API set TF32, convolutions and matrix products end in IEEE float32 on
        CUDA, oneDNN's settings for the CPU stay as they were, ``torch.backends.cudnn.allow_tf32``
        stays readable (``torch.export`` and ``torch.backends.cudnn.flags()`` read it), and the
        statements of the warning give back every setting as the user had it, ``allow_tf32``
        included; but the legacy matmul precision ``"medium"`` without oneDNN's bf16, which
        ``torch.set_float32_matmul_precision("medium")`` would set, comes back as ``"high"``
        (edge case 2 of ``_switch_cuda_matmul_off``)."""
        user()
        before = _tf32_settings()
        with pytest.warns(UserWarning, match="^ESTEL switched TF32 off") as record:
            _primitives.ensure_full_precision("cuda", "float32")
        after = _tf32_settings()
        assert after["cudnn.conv.fp32_precision"] in _FULL
        assert after["cuda.matmul.fp32_precision"] in _FULL
        assert after["cudnn.allow_tf32"] is False
        cpu = [name for name in before if name.startswith("mkldnn.")]
        assert [after[name] for name in cpu] == [before[name] for name in cpu]
        undo = re.fullmatch(r".* run (.+) after building that operator\.", str(record[0].message))
        assert undo is not None
        exec(undo[1], {"torch": torch})  # the statements the warning gives the user
        assert _tf32_settings() == {**before, **not_given_back}
