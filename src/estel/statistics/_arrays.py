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
"""The largest array, in bytes, NumPy source or converted, whose conversion :func:`constant`
keeps (P2B-02): every static table of the statistics, of the spectrum and of the loop takes at
most 2 KiB."""
CACHED_ARRAYS = 1024
"""The most conversions :func:`constant` keeps, the least recently used dropped first: at most
16 MiB of backend memory on each device, the converted arrays, and as much host memory, their
keys, against about 15 KB for the tables of one operator. Kept for the whole process: on a GPU
they stay resident."""


def constant(backend: Backend, array: NDArray[Any], like: Any, dtype: DType | None = None) -> Any:
    """The static NumPy ``array`` as a constant of ``like``'s backend and device; booleans stay
    booleans unless ``dtype`` is given.

    The conversion of an array of at most :data:`CACHED_BYTES` is kept, keyed by its content,
    the backend, the device and the dtype (P2B-02): the tables made when a map is applied are
    then converted once, not at every call, and stay arguments of the compiled maps. For a
    ``like`` that names no device (a JAX tracer, under ``jax.grad`` for example), the key holds
    where the backend puts such a conversion (``_registry.default_placement``), which may
    change. Never kept: a result that is not a plain array of its backend
    (``_registry.is_plain``), valid only in the context that made it: a tracer inside a JAX
    trace, an inference tensor inside ``torch.inference_mode``, a ``FakeTensor`` inside
    ``torch.compile``."""
    kind: DType = dtype if dtype is not None else "bool"
    source = np.asarray(array)
    device = device_of(like)
    try:
        largest = source.size * max(source.dtype.itemsize, np.dtype(kind).itemsize)
    except TypeError:  # not a dtype: the backend's message lists those it accepts
        return backend.asarray(source, kind, device)
    if source.dtype.kind not in "biufc" or largest > CACHED_BYTES:
        return backend.asarray(source, kind, device)
    place = _registry.default_placement(backend.name) if device is None else None
    try:
        return _converted(
            backend.name, device, place, kind, source.dtype.str, source.shape, source.tobytes()
        )
    except _NotKeptError as not_kept:
        return not_kept.value


class _NotKeptError(Exception):
    """Raised by :func:`_converted` to return a conversion without keeping it: control flow,
    not an error (``lru_cache`` keeps no call that raises)."""

    def __init__(self, value: Any) -> None:
        super().__init__()
        self.value = value


@functools.lru_cache(maxsize=CACHED_ARRAYS)
def _converted(
    name: str,
    device: Any,
    place: object,
    kind: DType,
    dtype: str,
    shape: tuple[int, ...],
    data: bytes,
) -> Any:
    """The array of ``data`` (NumPy ``dtype``, ``shape``) on the backend ``name`` (its
    registered instance, the one :func:`constant` is given) and ``device`` (``None``: the
    default placement ``place``, part of the key only), as ``kind``; raises
    :class:`_NotKeptError` with it when it is not a plain array of its backend, so that
    ``lru_cache`` does not keep it."""
    source = np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape)
    value = _registry.backend_named(name).asarray(source, kind, device)
    if not _registry.is_plain(value):
        raise _NotKeptError(value)
    return value
