"""The conversions of static NumPy tables kept by ``constant`` (final review of step 1, P2B-02).

The tables made when a map is applied (``map_tables``, ``_vector_tables``, the divisors of the
normalisation) are converted once per content, backend, device and dtype, not at every call; a
conversion made inside a JAX trace is a tracer of that trace only, and is never kept. Marked
``jax_smoke``: the second rule concerns JAX, whose fast tier runs only such tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from estel.backend._protocol import Backend
from estel.statistics import _arrays
from estel.statistics._arrays import CACHED_BYTES, constant, device_of

pytestmark = pytest.mark.jax_smoke


@pytest.fixture(autouse=True)
def _empty_cache() -> None:
    _arrays._converted.cache_clear()


def test_equal_tables_are_converted_once(backend: Backend) -> None:
    """Two NumPy arrays of equal content give the same backend array; another content, another
    dtype, another shape, an array above ``CACHED_BYTES`` or a ``like`` without a device (the
    backend's default device, which may change) gives another one, with its own values."""
    like = backend.asarray(np.zeros(3), "float64")
    table = np.arange(6).reshape(2, 3)
    first = constant(backend, table, like, "int32")
    assert constant(backend, table.copy(), like, "int32") is first
    others = (
        constant(backend, table + 1, like, "int32"),
        constant(backend, table, like, "float64"),
        constant(backend, table.reshape(3, 2), like, "int32"),
    )
    assert all(other is not first for other in others)
    np.testing.assert_array_equal(backend.to_numpy(others[0]), table + 1)
    large = np.arange(CACHED_BYTES // 8 + 1)
    assert constant(backend, large, like, "int32") is not constant(backend, large, like, "int32")
    on_default = constant(backend, table, None, "int32")  # a like that names no device
    assert on_default is not constant(backend, table, None, "int32")
    np.testing.assert_array_equal(backend.to_numpy(on_default), table)


def test_no_traced_conversion_is_kept(backend: Backend) -> None:
    """A table converted inside ``Backend.jit``, beside a traced and a concrete array, is not kept
    as a tracer: converted again outside, it has a device and computes (on JAX a kept tracer
    would raise there, out of its trace)."""
    table = np.arange(4)
    concrete = backend.asarray(np.zeros(4), "float64")

    def traced(x: Any) -> Any:
        on_traced = constant(backend, table, x, "int32")
        return x + on_traced + constant(backend, table, concrete, "int32")

    np.testing.assert_array_equal(backend.to_numpy(backend.jit(traced)(concrete)), 2 * table)
    again = constant(backend, table, concrete, "int32")
    assert device_of(again) is not None
    np.testing.assert_array_equal(backend.to_numpy(concrete + again), table)
