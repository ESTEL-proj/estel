"""The caches of the static tables and compiled functions keyed by a layout (``Layout``), whose room
follows the batches in use.

One layout serves every batch of data with one mask, or none. With one mask per batch element
(maths.md M-MASK-BATCH) each distinct set of coefficients has its own, and every call goes through
the elements in turn: a cache with fewer entries than layouts drops each entry before it is read
again, and nothing is ever found there; on JAX every call then compiles again. The room of these
caches is therefore :data:`ROOM` entries, as before, plus :data:`PER_ELEMENT` per element of every
batch plan in use (:func:`keep_room`). It falls back when that plan is freed with its operator, and
the oldest entries go with it: no entry holds a plan. On JAX the compiled loop keeps every plan as
a static argument (``functional._scattering._loop``), and so its room, until
``jax.clear_caches()``.
"""

from __future__ import annotations

import contextlib
import functools
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Generic, NamedTuple, ParamSpec, TypeVar, cast

P = ParamSpec("P")
R = TypeVar("R")
_MISSING = object()

ROOM = 64
"""The entries that each cache keeps in any case."""
PER_ELEMENT = 8
"""The entries more, in each cache, per batch element of a plan in use: one element reads a few per
call (its raw and its normalised layout, one map per reduction or selection)."""


class CacheInfo(NamedTuple):
    """What :meth:`LayoutCache.cache_info` returns, as that of ``functools.lru_cache``."""

    hits: int
    misses: int
    maxsize: int
    currsize: int


class LayoutCache(Generic[P, R]):
    """``function`` with its results kept, the least recently used dropped first, as by
    ``functools.lru_cache``, but with the room of this module. The arguments are hashable."""

    def __init__(self, function: Callable[P, R]) -> None:
        functools.update_wrapper(self, function)
        self._function = function
        self._found: OrderedDict[Any, Any] = OrderedDict()
        self._hits = self._misses = 0
        _CACHES.append(self)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        key = (args, tuple(sorted(kwargs.items())))
        with _LOCK:
            result = self._found.get(key, _MISSING)
            if result is not _MISSING:
                self._hits += 1
                # A plan freed since the line above may have dropped the entry (_release).
                with contextlib.suppress(KeyError):
                    self._found.move_to_end(key)
                return cast(R, result)
            self._misses += 1
        made = self._function(*args, **kwargs)
        with _LOCK:
            self._found.update({key: made})
            self.trim()
        return made

    def trim(self) -> None:
        """Drop the oldest entries beyond the room."""
        with _LOCK:
            while len(self._found) > _room():
                self._found.popitem(last=False)

    def cache_info(self) -> CacheInfo:
        return CacheInfo(self._hits, self._misses, _room(), len(self._found))

    def cache_clear(self) -> None:
        with _LOCK:
            self._found.clear()
            self._hits = self._misses = 0


_LOCK = threading.RLock()  # a plan can be freed, and its room released, while an entry is dropped
_CACHES: list[LayoutCache[Any, Any]] = []
_ELEMENTS: dict[int, int] = {}
"""The batch elements of each plan in use, by its ``id``."""


def _room() -> int:
    return ROOM + PER_ELEMENT * sum(_ELEMENTS.values())


def keep_room(plan: object, n_elements: int) -> None:
    """Give the caches the room of ``n_elements`` batch elements, each with a layout of its own, as
    long as ``plan``, the plan of the batch, is in use."""
    with _LOCK:
        known = _ELEMENTS.get(id(plan))
        if known is None:
            weakref.finalize(plan, _release, id(plan))
        _ELEMENTS.update({id(plan): max(n_elements, known or 0)})


def _release(plan_id: int) -> None:
    with _LOCK:
        _ELEMENTS.pop(plan_id, None)
        for cache in _CACHES:
            cache.trim()
