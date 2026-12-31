"""JAX implementation of the L0 primitives: the experimental backend (reference, §2.2.5).

Every method follows the contract written in ``estel.backend._protocol``; read it there. This
module adds only what the contract leaves to the backend: how each primitive is computed with
JAX. JAX arrays are immutable, so every primitive is out of place by construction; every one
is differentiable to second order, in reverse and forward mode, and traceable by ``jax.jit``.

Two things differ from PyTorch:

* **64-bit mode.** JAX stores float64, complex128 and int64 in 32 bits unless its process-wide
  ``jax_enable_x64`` flag is on. The primitives never switch it: asking for a 64-bit dtype
  while it is off raises ``TypeError`` with the way to switch it on. Only the global
  configuration does, through :func:`enable_float64`, when ``estel.set_default_dtype("float64")``
  is called (decision of the maintainers on issue #10; issue #39).
* **L-BFGS is optax's.** :meth:`JaxBackend.lbfgs` runs ``optax.lbfgs`` with its zoom line
  search (``_optim.py``; reference, §10.3.3; LF1). Its trajectories differ from PyTorch's.
  optax is imported at the first run only: the statistics do not need it.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import array_api_compat
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .. import _checks
from .._protocol import DType, LbfgsResult, LbfgsState, PadMode, Primals

_DTYPES: dict[str, Any] = {
    "float32": jnp.float32,
    "float64": jnp.float64,
    "complex64": jnp.complex64,
    "complex128": jnp.complex128,
    "int32": jnp.int32,
    "int64": jnp.int64,
    "bool": jnp.bool_,
}
_WIDE = ("float64", "complex128", "int64")
_REAL_FLOATING = (np.dtype("float32"), np.dtype("float64"))
_COMPLEX = (np.dtype("complex64"), np.dtype("complex128"))
_INDEX = (np.dtype("int32"), np.dtype("int64"))


def _optim() -> ModuleType:
    """The L-BFGS driver, imported at the first run: it needs optax, which the statistics do
    not."""
    try:
        return importlib.import_module("estel.backend.jax._optim")
    except ImportError as error:
        if (error.name or "").split(".")[0] != "optax":
            raise
        raise ImportError(
            "L-BFGS on the JAX backend, which syntheses run, needs optax, which is not "
            "installed. Install it with pip install 'estel[jax]', or run syntheses on the "
            'torch backend: estel.set_backend("torch").'
        ) from error


@dataclass(frozen=True)
class JaxKey:
    """A random key of the JAX backend: the seed itself, immutable.

    The JAX key is built from it at each draw, so that seeds up to ``2**63`` work whether or
    not 64-bit mode is on.
    """

    seed: int


# ------------------------------------------------------------------ argument checks


_CHECKS = _checks.ArrayChecks(
    jax.Array,
    "jax.Array",
    real_dtypes=_REAL_FLOATING,
    complex_dtypes=_COMPLEX,
    index_dtypes=_INDEX,
)
_array = _CHECKS.array
_real = _CHECKS.real
_floating = _CHECKS.floating
_index = _CHECKS.index
_real_primals = _CHECKS.real_primals
_real_output = _CHECKS.real_output
_real_scalar = _CHECKS.real_scalar


def _gather_rows(x: jax.Array, ax: int, index: jax.Array, weight: jax.Array) -> jax.Array:
    """``gather_weighted`` on the rows of ``index`` and ``weight``, checked, at once; an index
    shared by the Q entries of a row, ``(P, 1, M)``, is gathered once.

    The shared index is contracted by ``einsum``: under ``jax.jit`` in float32, XLA on CPU
    (jax 0.10.2) miscompiles the gathered values broadcast along Q, multiplied and summed over
    M, with errors of the order of the values (finding P5-01 of the final review)."""
    p, q, m = index.shape
    post = x.shape[ax + 1 :]
    taken = jnp.take(x, index.reshape(-1), axis=ax)
    if q != weight.shape[1]:  # (..., P, M, *post) -> (..., *post, P, M), then (..., P, Q, *post)
        rows = jnp.moveaxis(taken.reshape(*x.shape[:ax], p, m, *post), (ax, ax + 1), (-2, -1))
        y = jnp.einsum("...pm,pqm->...pq", rows, weight, precision=lax.Precision.HIGHEST)
        return jnp.moveaxis(y, (-2, -1), (ax, ax + 1))
    taken = taken.reshape(*x.shape[:ax], p, q, m, *post)
    w = weight.reshape(p, q, m, *([1] * len(post)))
    return jnp.sum(taken * w, axis=ax + 2)


def _concatenate(parts: list[jax.Array], ax: int) -> jax.Array:
    return jnp.concatenate(parts, axis=ax)


def _x64_enabled() -> bool:
    return bool(jax.config.read("jax_enable_x64"))  # type: ignore[no-untyped-call]


def _require_x64(dtype: str) -> None:
    if dtype in _WIDE and not _x64_enabled():
        raise TypeError(
            f"dtype {dtype} needs JAX's 64-bit mode, which is off: JAX would store the array "
            "in 32 bits. Switch it on at start-up, before creating any JAX array, with "
            "estel.set_default_dtype('float64'), jax.config.update('jax_enable_x64', True) or "
            "the environment variable JAX_ENABLE_X64=1. The primitives never switch it "
            "themselves, since it changes the default dtypes of all JAX code in the process."
        )


def _device(device: Any) -> Any:
    """A JAX device from a device or a name such as ``"cpu"`` or ``"cuda:0"``; ``None`` stays."""
    if not isinstance(device, str):
        return device
    platform, _, number = device.partition(":")
    platform = {"cuda": "gpu"}.get(platform, platform)
    try:
        return jax.devices(platform)[int(number or 0)]
    except (RuntimeError, IndexError, ValueError) as error:
        raise ValueError(
            f"device {device!r} is not available to JAX; the available devices are "
            f"{jax.devices()}. Pass one of them, or None for the default device."
        ) from error


def _backends_started(what: str, instead: str) -> bool:
    """Whether JAX has initialised its backends (it does so at the first array).

    JAX has no public way to ask, so this reads the private
    ``jax._src.xla_bridge.backends_are_initialized``, imported here rather than with the
    module: if a JAX version drops it, only the caller fails, with an error that says what to
    do (``instead``), and the rest of the backend still imports.
    """
    try:
        xla_bridge = importlib.import_module("jax._src.xla_bridge")
        started = xla_bridge.backends_are_initialized
    except (ImportError, AttributeError) as error:
        raise RuntimeError(
            f"{what} could not check whether JAX has started its backends: JAX "
            f"{jax.__version__} has no jax._src.xla_bridge.backends_are_initialized, which "
            f"ESTEL uses for that. {instead}, and report this JAX version in an ESTEL issue."
        ) from error
    return bool(started())


def enable_float64() -> None:
    """Switch JAX's 64-bit mode on, for ``estel.set_default_dtype("float64")`` (reference, §3.1).

    The primitives never switch it themselves; only the global configuration does, through
    this function (``estel.backend._registry``). Once JAX has started its backends in 32-bit
    mode, arrays already made stay 32-bit, so a late switch raises ``RuntimeError`` and changes
    nothing. A mode already on is left alone.
    """
    if _x64_enabled():
        return
    instead = "Set the environment variable JAX_ENABLE_X64=1 before starting Python instead"
    if _backends_started('set_default_dtype("float64")', instead):
        raise RuntimeError(
            'set_default_dtype("float64") came after JAX started in 32-bit mode, so the JAX '
            "arrays made so far are float32 and JAX's 64-bit mode can no longer be switched on "
            'safely. Call estel.set_default_dtype("float64") at set-up, before the first JAX '
            "array is created, or set the environment variable JAX_ENABLE_X64=1 before "
            "starting Python."
        )
    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]


def available_devices() -> tuple[str, ...]:
    """The device names ``estel.set_default_device`` accepts on JAX: ``"cpu"``, then
    ``"cuda:N"`` for each GPU. Starts JAX's backends when asked for GPUs."""
    try:
        gpus = jax.devices("gpu")
    except RuntimeError:  # no GPU platform in this JAX install
        gpus = []
    return ("cpu", *(f"cuda:{i}" for i in range(len(gpus))))


def ensure_full_precision(device: str, dtype: str) -> None:
    """Nothing to do: every contraction of this backend already runs at full precision.

    Called by ``estel.backend._registry.ensure_full_precision`` when an operator is built, as on
    PyTorch, which switches TF32 off there. On JAX, :meth:`JaxBackend.conv_axes`,
    :meth:`JaxBackend.matmul` and :meth:`JaxBackend.gather_weighted` pass
    ``precision=lax.Precision.HIGHEST`` to each operation. An explicit precision takes precedence
    over JAX's default one, ``jax_default_matmul_precision`` (by default, TF32 passes in float32
    on recent NVIDIA GPUs), and the gradients of these operations keep it.
    """


def sum_dtype(x: jax.Array) -> Any:
    """The dtype in which the double-precision sums of ``x`` are accumulated
    (``estel.backend._registry.sum_dtype``): single precision in JAX's 32-bit mode."""
    is_complex = jnp.issubdtype(x.dtype, jnp.complexfloating)
    return jnp.result_type(jnp.complex128 if is_complex else jnp.float64)


def prefers_real_products(x: jax.Array) -> bool:
    """Whether long complex products run as real ones (``estel.backend._registry``): never."""
    return False


# ------------------------------------------------------------------ the backend


class JaxBackend:
    """The L0 primitives on JAX. See ``estel.backend._protocol.Backend`` for every contract."""

    @property
    def name(self) -> str:
        return "jax"

    # ------------------------------------------------------------ namespace and conversion

    @property
    def xp(self) -> ModuleType:
        return array_api_compat.array_namespace(jnp.empty(0))

    def asarray(self, np_array: Any, dtype: DType, device: Any = None) -> jax.Array:
        target = _checks.asarray(np_array, dtype, _DTYPES)
        _require_x64(dtype)
        copy = np.array(np_array, dtype=target, copy=True, order="C")
        result: jax.Array = jax.device_put(copy, _device(device))
        return result

    def to_numpy(self, x: jax.Array) -> Any:
        x = _array(x, "x")
        return np.array(x, copy=True)

    # ------------------------------------------------------------ filtering

    def pad(
        self, x: jax.Array, widths: Sequence[tuple[int, int]], axes: Sequence[int], mode: PadMode
    ) -> jax.Array:
        x = _floating(x, "x")
        norm_axes = _checks.pad(tuple(x.shape), widths, axes, mode)
        y = x
        for axis, (before, after) in zip(norm_axes, widths, strict=True):
            n = y.shape[axis]
            if mode == "zeros":
                full = [(0, 0)] * y.ndim
                full[axis] = (before, after)
                y = jnp.pad(y, full, mode="constant")
            else:
                positions = np.arange(-before, n + after)
                if mode == "circular":
                    positions = np.mod(positions, n)
                else:
                    positions = np.clip(positions, 0, n - 1)
                y = jnp.take(y, jnp.asarray(positions, dtype=jnp.int32), axis=axis)
        return y

    def conv_axes(
        self, x: jax.Array, k: jax.Array, axes: Sequence[int], stride: int | Sequence[int] = 1
    ) -> jax.Array:
        x = _real(x, "x")
        k = _real(k, "k")
        _checks.same_dtype(("x", x), ("k", k))
        norm_axes, strides, sizes, support = _checks.conv_axes(
            tuple(x.shape), tuple(k.shape), axes, stride
        )
        first, d = norm_axes[0], len(norm_axes)
        out_axes = tuple(k.shape[: k.ndim - d])
        out = [(n - kk) // s + 1 for n, kk, s in zip(sizes, support, strides, strict=True)]
        pre = tuple(x.shape[:first])
        post = tuple(x.shape[first + d :])
        # Batch every other axis: (pre, N, post) -> (pre, post, N) -> (B, 1, N).
        moved = jnp.moveaxis(
            x, tuple(range(first + d, x.ndim)), tuple(range(first, first + len(post)))
        )
        batched = moved.reshape(-1, 1, *sizes)
        kernels = k.reshape(-1, 1, *support)
        # lax.conv is a cross-correlation, like torch's: the kernel is not flipped (OP-1).
        y = lax.conv_general_dilated(
            batched, kernels, strides, "VALID", precision=lax.Precision.HIGHEST
        )
        y = y.reshape(*pre, *post, *out_axes, *out)
        n_lead = len(pre) + len(post)
        return jnp.moveaxis(
            y,
            tuple(range(len(pre), n_lead)),
            tuple(range(y.ndim - len(post), y.ndim)),
        )

    # ------------------------------------------------------------ contraction

    def matmul(self, a: jax.Array, b: jax.Array) -> jax.Array:
        a = _floating(a, "a")
        b = _floating(b, "b")
        _checks.same_dtype(("a", a), ("b", b))
        _checks.matmul(tuple(a.shape), tuple(b.shape))
        return jnp.matmul(a, b, precision=lax.Precision.HIGHEST)

    # ------------------------------------------------------------ sparse operations

    def gather_weighted(
        self,
        x: jax.Array,
        axis: int,
        index: jax.Array,
        weight: jax.Array,
        *,
        batch_rows: int | None = None,
    ) -> jax.Array:
        x = _real(x, "x")
        weight = _real(weight, "weight")
        index = _index(index, "index")
        _checks.same_dtype(("x", x), ("weight", weight))
        ax = _checks.gather_weighted(
            tuple(x.shape), axis, tuple(index.shape), tuple(weight.shape), batch_rows
        )
        return _checks.gather_in_row_blocks(
            _gather_rows, _concatenate, x, ax, index, weight, batch_rows
        )

    def segment_sum(
        self, x: jax.Array, axis: int, segment_ids: jax.Array, num_segments: int
    ) -> jax.Array:
        x = _floating(x, "x")
        segment_ids = _index(segment_ids, "segment_ids")
        ax = _checks.segment_sum(tuple(x.shape), axis, tuple(segment_ids.shape), num_segments)
        moved = jnp.moveaxis(x, ax, 0)
        zeros = jnp.zeros((num_segments, *moved.shape[1:]), dtype=x.dtype)
        return jnp.moveaxis(zeros.at[segment_ids].add(moved), 0, ax)

    def _flat_index(self, index: Sequence[Any], shape: Sequence[int], n: int) -> Any:
        coords = [_index(c, f"index[{i}]") for i, c in enumerate(index)]
        _checks.flat_index([tuple(c.shape) for c in coords], shape, n)
        # Row-major ravel, as numpy.ravel_multi_index; int64 when 64-bit mode is on.
        flat_dtype = jnp.int64 if _x64_enabled() else jnp.int32
        flat = coords[0].astype(flat_dtype)
        for c, size in zip(coords[1:], shape[1:], strict=True):
            flat = flat * size + c.astype(flat_dtype)
        return flat

    def scatter_to_grid(
        self,
        values: jax.Array,
        index: Sequence[Any],
        shape: Sequence[int],
        fill: float = float("nan"),
    ) -> jax.Array:
        values = _floating(values, "values")
        shape = _checks.scatter_to_grid(values.ndim, shape)
        n = values.shape[-1]
        flat = self._flat_index(index, shape, n)
        batch = values.shape[:-1]
        grid = jnp.full((*batch, math.prod(shape)), fill, dtype=values.dtype)
        return grid.at[..., flat].set(values).reshape(*batch, *shape)

    # ------------------------------------------------------------ complex values

    def complex_to_real_pairs(self, z: jax.Array) -> jax.Array:
        z = _CHECKS.complex_to_real_pairs(z)
        return jnp.stack((jnp.real(z), jnp.imag(z)), axis=-1)

    def real_pairs_to_complex(self, r: jax.Array) -> jax.Array:
        r = _real(r, "r")
        _checks.real_pairs_to_complex(tuple(r.shape))
        return lax.complex(r[..., 0], r[..., 1])

    # ------------------------------------------------------------ differentiation

    def stop_gradient(self, x: jax.Array) -> jax.Array:
        return lax.stop_gradient(_array(x, "x"))

    def value_and_grad(self, fn: Callable[..., Any]) -> Callable[..., tuple[Any, Any]]:
        scalar_fn = _real_scalar(fn)

        def value_and_grad_fn(x: Any, *args: Any) -> tuple[Any, Any]:
            _real(x, "x")
            value, grad = jax.value_and_grad(scalar_fn)(x, *args)
            return value, grad

        return value_and_grad_fn

    def vjp(self, fn: Callable[..., Any], *primals: Any) -> tuple[Any, Callable[[Any], Primals]]:
        _real_primals(primals, "primals")
        out, vjp_fn = jax.vjp(_real_output(fn), *primals)
        return out, vjp_fn

    def jvp(self, fn: Callable[..., Any], primals: Primals, tangents: Primals) -> tuple[Any, Any]:
        primals, tangents = tuple(primals), tuple(tangents)
        _checks.jvp(primals, tangents)
        _real_primals(primals, "primals")
        _real_primals(tangents, "tangents")
        out, tangent_out = jax.jvp(_real_output(fn), primals, tangents)
        return out, tangent_out

    def hvp(self, fn: Callable[[Any], Any], x: jax.Array, v: Any) -> Any:
        _real(x, "x")
        _real(v, "v")
        # Forward over reverse: the JVP of the gradient.
        return jax.jvp(jax.grad(_real_scalar(fn)), (x,), (v,))[1]

    def jit(
        self, fn: Callable[..., Any], static_argnames: Sequence[str] = ()
    ) -> Callable[..., Any]:
        return jax.jit(fn, static_argnames=tuple(static_argnames))

    # ------------------------------------------------------------ randomness

    def make_key(self, seed: int) -> JaxKey:
        _checks.make_key(seed)
        return JaxKey(seed)

    def random_normal(self, key: Any, shape: Sequence[int], dtype: DType) -> jax.Array:
        _checks.random_normal(key, JaxKey, dtype)
        _require_x64(dtype)
        # The default (threefry) key holds two 32-bit words: the high and low halves of seed.
        data = np.array([key.seed >> 32, key.seed & 0xFFFFFFFF], dtype=np.uint32)
        jax_key = jax.random.wrap_key_data(jnp.asarray(data), impl="threefry2x32")
        return jax.random.normal(jax_key, tuple(shape), dtype=_DTYPES[dtype])

    # ------------------------------------------------------------ optimization

    def lbfgs(
        self,
        fun: Callable[[Any], Any],
        x0: Any,
        *,
        lr: float = 1.0,
        max_iter: int = 100,
        max_eval: int | None = None,
        history_size: int = 50,
        tolerance_grad: float = 1e-12,
        tolerance_change: float = 1e-15,
        state: LbfgsState | None = None,
    ) -> LbfgsResult:
        x0 = _real(x0, "x0")
        result: LbfgsResult = _optim().lbfgs(
            fun,
            x0,
            lr=lr,
            max_iter=max_iter,
            max_eval=max_eval,
            history_size=history_size,
            tolerance_grad=tolerance_grad,
            tolerance_change=tolerance_change,
            state=state,
            checked=_real_scalar,
        )
        return result

    # ------------------------------------------------------------ pytrees

    def register_pytree(
        self,
        cls: type,
        flatten: Callable[[Any], tuple[Sequence[Any], Hashable]],
        unflatten: Callable[[Any, tuple[Any, ...]], Any],
    ) -> None:
        """``jax.tree_util.register_pytree_node``, whose ``unflatten`` takes ``(aux, children)``
        as the protocol does."""
        _checks.register_pytree(cls)

        def flatten_node(obj: Any) -> tuple[tuple[Any, ...], Hashable]:
            children, aux = flatten(obj)
            return tuple(children), aux

        def unflatten_node(aux: Any, children: Any) -> Any:
            return unflatten(aux, tuple(children))

        try:
            jax.tree_util.register_pytree_node(cls, flatten_node, unflatten_node)
        except ValueError as error:
            raise ValueError(_checks.already_registered(cls, "jax.tree_util")) from error
