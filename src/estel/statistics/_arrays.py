"""Small helpers of the statistics on backend arrays (tasks T2.5, T2.15): static NumPy tables as
backend constants, backends, devices and dtype names. Written on the L0 protocol."""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..backend import _registry
from ..backend._protocol import Backend, DType


def backend_object_of(x: Any) -> Backend:
    """The backend of the array ``x``."""
    name = _registry.backend_of(x)
    if name is None:
        raise TypeError(f"expected an array of a backend of ESTEL, got {type(x).__name__}.")
    return _registry.backend_named(name)


device_of = _registry.device_of
"""The device of an array (``_registry.device_of``, in L0 so that the data classes use it too)."""


def dtype_name(x: Any) -> DType:
    """The dtype of a backend array as the protocol names it (``"float32"``, ``"complex128"``)."""
    name = str(x.dtype).split(".")[-1]
    if name not in ("float32", "float64", "complex64", "complex128"):
        raise TypeError(f"expected a floating array, got dtype {x.dtype}.")
    return name  # type: ignore[return-value]


CACHED_BYTES = 16 * 1024
"""The largest NumPy array, in bytes, whose conversion :func:`constant` keeps (P2B-02): every
static table of the statistics, of the spectrum and of the loop takes at most 2 KiB."""
CACHED_ARRAYS = 1024
"""The most conversions :func:`constant` keeps, the least recently used dropped first: at most
16 MiB of backend memory, against about 15 KB for the tables of one operator."""


def constant(backend: Backend, array: NDArray[Any], like: Any, dtype: DType | None = None) -> Any:
    """The static NumPy ``array`` as a constant of ``like``'s backend and device; booleans stay
    booleans unless ``dtype`` is given.

    The conversion of an array of at most :data:`CACHED_BYTES` is kept, keyed by its content,
    the backend, the device and the dtype (P2B-02): the tables made when a map is applied are
    then converted once, not at every call, and stay arguments of the compiled maps. Nothing
    without a device is kept: neither a conversion for a ``like`` that names none (the backend's
    default device, which may change; a JAX tracer), nor a result that has none (inside a JAX
    trace, a tracer of that trace only)."""
    kind: DType = dtype if dtype is not None else "bool"
    source = np.asarray(array)
    device = device_of(like)
    if device is None or source.dtype.kind not in "biufc" or source.nbytes > CACHED_BYTES:
        return backend.asarray(source, kind, device)
    try:
        return _converted(
            backend.name, device, kind, source.dtype.str, source.shape, source.tobytes()
        )
    except _TracedError as traced:
        return traced.value


class _TracedError(Exception):
    """Raised by :func:`_converted` to return a traced conversion without keeping it."""

    def __init__(self, value: Any) -> None:
        super().__init__()
        self.value = value


@functools.lru_cache(maxsize=CACHED_ARRAYS)
def _converted(
    name: str, device: Any, kind: DType, dtype: str, shape: tuple[int, ...], data: bytes
) -> Any:
    """The array of ``data`` (NumPy ``dtype``, ``shape``) on the backend ``name`` and
    ``device``, as ``kind``; raises :class:`_TracedError` with it when it has no device (a
    tracer), so that ``lru_cache`` does not keep it."""
    source = np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape)
    value = _registry.backend_named(name).asarray(source, kind, device)
    if device_of(value) is None:
        raise _TracedError(value)
    return value
