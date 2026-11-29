"""The tolerances of the tests against a float64 computation, and the complex dtype of each real
dtype (Part I, §5.2; ``docs/agents/testing.md``, "Tolerances").

``ROUNDING`` holds the starting values of Part I, §5.2 on CPU, ``(rtol, atol)`` per dtype, with
``atol`` relative to the largest value of the expected array. ``tests/tolerances.toml`` does not
exist yet: task T8.1 creates it and replaces this table, here only. ``PARITY_RTOL``
(``tests/parity/_compare.py``) is another table, the parity tolerances of Part II, §14.3.
"""

from __future__ import annotations

from estel.backend._protocol import DType

ROUNDING: dict[str, tuple[float, float]] = {
    "float32": (1e-4, 1e-6),
    "float64": (1e-10, 1e-12),
}
"""``(rtol, atol)`` of Part I, §5.2 per dtype; ``tests/tolerances.toml`` replaces it at T8.1."""

COMPLEX: dict[str, DType] = {"float32": "complex64", "float64": "complex128"}
"""The complex dtype of each real dtype, as the tests expect it of a computation."""
