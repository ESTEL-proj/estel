"""Static NumPy arrays: read-only, and hashable as the metadata of a pytree (reference, §2.3).

The plans, the grids, the bins and the static metadata of data objects hold NumPy arrays that
must never change once built: their hash and the compiled functions keyed on it would go stale.
:func:`read_only` freezes such an array (some modules still set ``flags.writeable`` inline),
:func:`digest` keys it, and :class:`StaticArray` wraps a static array that is part of the
metadata of a pytree (the mask of a ``Data`` object, the ``cell_ids`` of HEALPix data). NumPy and
the standard library only; bare: it serves every geometry.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from numpy.typing import NDArray


def read_only(array: Any, dtype: Any = None) -> NDArray[Any]:
    """``array`` as a read-only NumPy array that owns its data, in ``dtype`` when one is given.

    It is copied unless it already is one: a writable array, or a view whose base may be written,
    is copied first, so that the result never changes, and the caller's array is left as it was.
    """
    found = np.asarray(array, dtype=dtype)
    if found.flags.writeable or found.base is not None:
        found = np.array(found, copy=True)
        found.flags.writeable = False
    return found


def digest(array: NDArray[Any]) -> tuple[Any, ...]:
    """A short key of a static array, for hashing and equality: its shape, its dtype and a digest
    of its bytes, so that a key holds no copy of the array."""
    data = np.ascontiguousarray(array)
    return (data.shape, str(data.dtype), hashlib.blake2b(data.tobytes(), digest_size=16).digest())


class StaticArray:
    """A static array as pytree metadata: hashable, and equal to a wrapper of the same class
    exactly when the two arrays have the same shape, dtype and values.

    JAX hashes and compares the static part of a pytree to reuse compiled functions, and a NumPy
    array can be neither hashed nor compared to a single bool. Two objects with equal static
    arrays then share one compiled function; a different array compiles a new one. The array is
    read-only (:func:`read_only`) and its digest is computed once, here, so that the hash can
    never go stale.
    """

    __slots__ = ("_digest", "array")

    def __init__(self, array: Any, dtype: Any = None) -> None:
        self.array = read_only(array, dtype)
        self._digest = digest(self.array)

    def __hash__(self) -> int:
        return hash(self._digest)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StaticArray) or type(other) is not type(self):
            return NotImplemented
        return self.array is other.array or (
            self._digest == other._digest and bool(np.array_equal(self.array, other.array))
        )
