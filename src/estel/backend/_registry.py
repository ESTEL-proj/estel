"""The backend registry (reference, §2.2.1 and §2.2.3; transfer document, Part II, §12.2; issue
#39).

Holds the global choices that depend on a backend: which backend is the default
(:func:`set_backend`, :func:`get_backend`), whether float64 was asked for, and the default
device. It also maps an array to its backend, so that mixing backends raises
:class:`BackendMismatchError`.

The public setters of dtype and device are in ``estel._config``, which keeps the default dtype
and checks arguments, then calls :func:`enable_float64` and :func:`set_device` here: switching
JAX's 64-bit mode on and checking that a device exists are backend matters, and only
``estel.backend`` may import a backend.

L1 and L2 reach the primitives through :func:`current_backend`; an operator records the
backend it was built with, and checks the arrays it receives with :func:`check_backend`.

It also keeps the classes registered as pytrees (:func:`register_pytree`; reference, §3.1,
rule 9): each is registered on every backend, now on those loaded and on the others when
they are loaded, since only ``estel.backend`` may import a backend.
"""

from __future__ import annotations

import importlib
import re
import sys
import warnings
from collections.abc import Callable, Hashable, Sequence
from types import ModuleType
from typing import Any

from ._protocol import Backend

BACKENDS = ("torch", "jax")
"""The names :func:`set_backend` accepts, the stable one first."""

DEFAULT_BACKEND = "torch"

# Name -> (module, class). A backend module also provides enable_float64(), available_devices(),
# ensure_full_precision(), sum_dtype() and prefers_real_products(). Imported only when the backend
# is selected.
_MODULES = {
    "torch": ("estel.backend.torch._primitives", "TorchBackend"),
    "jax": ("estel.backend.jax._primitives", "JaxBackend"),
}

JAX_WARNING = (
    "The JAX backend of ESTEL is experimental: every L0 primitive is implemented and tested, "
    "but it is not covered by the guarantees of ESTEL 1.0.0, and its syntheses run the L-BFGS "
    "of optax, whose trajectories differ from those of PyTorch. Call "
    'estel.set_backend("torch") for the stable backend.'
)

_DEVICE = re.compile(r"cpu|cuda(:\d+)?|mps")

# How to turn an array of each backend into NumPy, for error messages.
_TO_NUMPY = {"torch": "x.detach().cpu().numpy()", "jax": "numpy.asarray(x)"}


class BackendMismatchError(TypeError):
    """Arrays of two backends were mixed (reference, §2.2.3).

    Raised when an operator or a ``Data`` object built with one backend receives an array of
    another: ESTEL never converts between backends silently. The message names both backends
    and says how to fix it.
    """


# ------------------------------------------------------------------ global state

_current: str = DEFAULT_BACKEND
_instances: dict[str, Backend] = {}
_float64: bool = False
"""``set_default_dtype("float64")`` was called: every backend selected gets 64-bit support."""
_device: str | None = None
"""The device passed to ``set_default_device``; ``None`` until then (STL's rule applies)."""

_Flatten = Callable[[Any], tuple[Sequence[Any], Hashable]]
_Unflatten = Callable[[Any, tuple[Any, ...]], Any]
_pytrees: list[tuple[type, _Flatten, _Unflatten]] = []
"""The classes passed to :func:`register_pytree`, in order."""
_pytrees_done: dict[str, set[type]] = {}
"""Backend name -> the classes already registered with that backend's library. Registration
is process-wide and cannot be undone, so this outlives the backend instances."""


def _module(name: str) -> ModuleType:
    module_name, _ = _MODULES[name]
    try:
        return importlib.import_module(module_name)
    except ImportError as error:
        if name == "jax" and (error.name or "").split(".")[0] in ("jax", "jaxlib"):
            raise ImportError(
                'set_backend("jax") needs JAX, which is not installed. Install it with '
                "pip install 'estel[jax]', or keep the default torch backend."
            ) from error
        raise


def _instance(name: str) -> Backend:
    if name not in _instances:
        _, class_name = _MODULES[name]
        backend: Backend = getattr(_module(name), class_name)()
        for cls, flatten, unflatten in _pytrees:
            _register_on(name, backend, cls, flatten, unflatten)
        _instances[name] = backend
    return _instances[name]


def set_backend(name: str) -> None:
    """Set the default backend.

    Operators record the backend when they are built; changing it later does not affect them.
    Selecting ``"jax"`` imports JAX (``pip install 'estel[jax]'``) and warns, at every call,
    that the JAX backend is experimental. If float64 was asked for, the backend gets it now;
    if a default device was set, it must exist on the backend. On any error, nothing changes.

    Parameters
    ----------
    name : {"torch", "jax"}
        ``"torch"`` (the default) or, experimental, ``"jax"``.
    """
    global _current
    if not isinstance(name, str) or name not in _MODULES:
        accepted = ", ".join(repr(n) for n in BACKENDS)
        raise ValueError(
            f"set_backend({name!r}): ESTEL has no backend of that name. Use one of {accepted}; "
            f'"{DEFAULT_BACKEND}" is the default.'
        )
    module = _module(name)
    if _float64:
        module.enable_float64()
    if _device is not None:
        _check_device(name, module, _device, f"set_backend({name!r})")
    _instance(name)
    _current = name
    if name == "jax":
        warnings.warn(JAX_WARNING, UserWarning, stacklevel=2)


def get_backend() -> str:
    """The name of the default backend: ``"torch"`` or ``"jax"``."""
    return _current


def current_backend() -> Backend:
    """The primitives of the default backend, for L1 and L2. Internal: not in the manifest."""
    return _instance(_current)


def backend_named(name: str) -> Backend:
    """The primitives of the backend ``name`` (``"torch"`` or ``"jax"``), for objects that
    recorded their backend when they were built. Internal: not in the manifest."""
    if name not in _MODULES:
        raise ValueError(f"no backend named {name!r}; ESTEL has {', '.join(BACKENDS)}.")
    return _instance(name)


# ------------------------------------------------------------------ pytrees


def register_pytree(cls: type, flatten: _Flatten, unflatten: _Unflatten) -> None:
    """Register ``cls`` as a pytree on every backend (reference, §3.1, rule 9; task T2.9).

    For L1 and L2, when a class is defined (``Data`` registers each of its subclasses);
    internal: not in the manifest. The class is registered at once on every backend already
    loaded, and on each other backend when it is loaded; see ``Backend.register_pytree`` for
    the contract of ``flatten`` and ``unflatten``. On PyTorch, where pytrees serve only
    ``torch.utils._pytree`` and ``torch.func``, a PyTorch version without the private
    registration function gives a ``RuntimeWarning`` that says what to do, and ESTEL works on
    as before; on JAX, where ``jax.jit`` and ``jax.vmap`` need it, any error is raised.
    """
    _pytrees.append((cls, flatten, unflatten))
    for name, backend in _instances.items():
        _register_on(name, backend, cls, flatten, unflatten)


def _register_on(
    name: str, backend: Backend, cls: type, flatten: _Flatten, unflatten: _Unflatten
) -> None:
    done = _pytrees_done.setdefault(name, set())
    if cls in done:
        return
    try:
        backend.register_pytree(cls, flatten, unflatten)
    except RuntimeError as error:
        if name != "torch":
            raise
        warnings.warn(str(error), RuntimeWarning, stacklevel=3)
    done.add(cls)


# ------------------------------------------------------------------ dtype and device


def enable_float64() -> None:
    """Give the current backend, and every backend selected later, float64 support.

    Called by ``estel.set_default_dtype("float64")``. On JAX, it switches the process-wide
    ``jax_enable_x64`` on, and raises ``RuntimeError`` if JAX already started in 32-bit mode;
    the flag is then left unset, so nothing changes.
    """
    global _float64
    _module(_current).enable_float64()
    _float64 = True


def set_device(device: str) -> None:
    """Set the default device, checked against the current backend. Raises ``ValueError``
    for a malformed name or a device the backend does not have. Called by
    ``estel.set_default_device``."""
    global _device
    caller = f"set_default_device({device!r})"
    if not isinstance(device, str) or not _DEVICE.fullmatch(device):
        raise ValueError(
            f"{caller}: a device is named 'cpu', 'cuda', 'cuda:N' (N the index of a CUDA "
            "device, from 0) or 'mps' (the GPU of a Mac)."
        )
    _check_device(_current, _module(_current), device, caller)
    if device == "mps":  # now rather than at the first operator: it warns of an old PyTorch
        _module(_current).ensure_full_precision(device, "float32")
    _device = device


def default_device() -> str:
    """The default device: the one set with ``set_default_device``, else, as in STL,
    ``"cuda"`` if the current backend has a CUDA device and ``"cpu"`` otherwise: never
    ``"mps"``, which has no float64 and is used only when asked for.

    On JAX, the first answer starts JAX's backends, after which float64 can no longer be
    switched on: set the dtype first.
    """
    if _device is not None:
        return _device
    devices = _module(_current).available_devices()
    return "cuda" if any(d.startswith("cuda") for d in devices) else "cpu"


def loading_device() -> str | None:
    """The device ``STStatistics.load`` puts the arrays of a file on, for the current backend
    (decision of 2 December 2026): on PyTorch, the default device (:func:`default_device`),
    where operators and data put theirs, so that an operator built from loaded statistics finds
    them there. On JAX, ``None``: JAX's own default device, as before that decision, since
    :func:`default_device` would start JAX before the conversion has checked its 64-bit mode,
    which can be switched on only before JAX starts."""
    return None if _current == "jax" else default_device()


def ensure_full_precision(name: str, device: str, dtype: str) -> None:
    """Make the backend ``name`` compute ``dtype`` on ``device`` at the full precision of the
    dtype, before an operator built there runs. Called when an operator is built.

    On PyTorch, the first call for a CUDA device in float32 switches TF32 off for the process
    (cuDNN convolutions and RNNs, CUDA float32 matrix products), and warns once if it was on;
    later calls, other devices and float64 change nothing. On JAX, nothing to do: every
    contraction runs at ``Precision.HIGHEST``. See ``ensure_full_precision`` in each backend
    module.
    """
    _module(name).ensure_full_precision(device, dtype)


def sum_dtype(x: Any) -> Any:
    """The dtype in which L1 and L2 accumulate the sums of the real or complex array ``x`` that
    the statistics take in double precision: the products of the blocks of a Gram matrix
    (maths_step2.md M-GRAM) and the mean of a map that ends with a low-pass filter (M-COV,
    "Numerical stability"). float64 or complex128, as ``x`` is real or complex, where the device
    of ``x`` has them; single precision where it has not: PyTorch's MPS, the GPU of a Mac,
    and JAX in its 32-bit mode. See ``sum_dtype`` in each backend module. Called inside the
    computation, so it imports nothing: ``torch.compile`` stops at an import."""
    module_name, _ = _MODULES[backend_object_of(x).name]
    return sys.modules[module_name].sum_dtype(x)


def prefers_real_products(x: Any) -> bool:
    """Whether, on the device of the complex array ``x``, a long complex matrix product is taken as
    one real product of twice as many rows and columns (``data._moments.gram_sums_in_real``,
    LF102). The values are the same to rounding: only the speed differs. ``True`` on PyTorch's MPS
    alone, whose complex product is slow. Called inside the computation, as :func:`sum_dtype`."""
    module_name, _ = _MODULES[backend_object_of(x).name]
    preferred: bool = sys.modules[module_name].prefers_real_products(x)
    return preferred


def _check_device(name: str, module: ModuleType, device: str, caller: str) -> None:
    if device == "cpu":  # every backend has one; asking JAX for its devices would start it
        return
    available: tuple[str, ...] = module.available_devices()
    has_cuda = any(d.startswith("cuda") for d in available)
    if device in available or (device == "cuda" and has_cuda):
        return
    raise ValueError(
        f"{caller}: device {device!r} is not available on the {name} backend, whose devices "
        f"are {list(available)}. Pass one of them, for example "
        f"estel.set_default_device('cpu')."
    )


# ------------------------------------------------------------------ mixing backends


def device_of(x: Any) -> Any:
    """The device of ``x``, or ``None`` (the backend's default device) when the array does not
    say, as inside a JAX trace."""
    try:
        return getattr(x, "device", None)
    except Exception:  # a tracer may refuse to name its device
        return None


def backend_of(x: object) -> str | None:
    """The backend ``x`` belongs to: ``"torch"`` for a ``torch.Tensor``, ``"jax"`` for a
    ``jax.Array`` (tracers included), ``None`` for anything else, NumPy arrays included.

    Never imports a backend: an array of a backend that is not imported cannot exist.
    """
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(x, torch.Tensor):
        return "torch"
    jax = sys.modules.get("jax")
    if jax is not None and isinstance(x, jax.Array):
        return "jax"
    return None


def backend_object_of(x: Any) -> Backend:
    """The backend of the array ``x`` (:func:`backend_of`), as a :class:`Backend` object; raises
    when ``x`` is not an array of a backend of ESTEL."""
    name = backend_of(x)
    if name is None:
        raise TypeError(
            f"expected an array of a backend of ESTEL, got {type(x).__name__}: convert NumPy "
            "inputs at the boundary, with a Data object."
        )
    return backend_named(name)


def is_plain(x: object) -> bool:
    """Whether ``x`` is a plain array of its backend, valid outside the context that made it: a
    ``torch.Tensor`` of that exact class and not an inference tensor (``torch.inference_mode``),
    or a ``jax.Array`` that is not a tracer. ``False`` for anything else: a subclass such as a
    ``FakeTensor`` of ``torch.compile``, a tracer, a NumPy array. Never imports a backend."""
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(x, torch.Tensor):
        return type(x) is torch.Tensor and not x.is_inference()
    jax = sys.modules.get("jax")
    if jax is not None and isinstance(x, jax.Array):
        return not isinstance(x, jax.core.Tracer)
    return False


def default_placement(name: str) -> object:
    """Where the backend ``name`` puts an array converted without a device (``asarray`` with
    ``device=None``), as a hashable value that changes when that place does: PyTorch's default
    device (``torch.set_default_device``), or JAX's (``jax.default_device``; ``None`` for its
    first device, fixed once JAX has started). Never imports a backend."""
    if name == "torch":
        return sys.modules["torch"].get_default_device()
    return sys.modules["jax"].config.jax_default_device


def check_backend(expected: str, *arrays: object, owner: str = "this operator") -> None:
    """Raise :class:`BackendMismatchError` if an array of ``arrays`` belongs to a backend
    other than ``expected``, the backend ``owner`` was built with. Arrays of no backend
    (NumPy, Python numbers) pass: they are converted at the boundary.
    """
    for position, x in enumerate(arrays):
        found = backend_of(x)
        if found is None or found == expected:
            continue
        which = "the array" if len(arrays) == 1 else f"array {position}"
        raise BackendMismatchError(
            f"{which} passed to {owner} is a {found} array, but {owner} was built with the "
            f"{expected} backend, and ESTEL never converts between backends silently. Either "
            f"build {owner} after estel.set_backend({found!r}), or convert the array to NumPy "
            f"first (for a {found} array x: {_TO_NUMPY[found]}) and pass that."
        )
