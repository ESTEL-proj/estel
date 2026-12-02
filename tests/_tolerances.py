"""The tolerances of the tests, read from ``tests/tolerances.toml``, and the complex dtype of each
real dtype (reference, §5.2; ``docs/agents/testing.md``, "Tolerances").

``tests/tolerances.toml`` (protected) is the one table: ``reference_tolerance`` gives the
``(rtol, atol)`` of the reference values per dtype, device class and family; ``ROUNDING`` the
row ``[rounding]`` of each dtype, which the tests against a float64 computation other than the
reference values use with ``atol`` relative to the largest value of the expected array;
``BACKENDS`` the row of PyTorch against JAX per dtype. ``PARITY_RTOL``
(``tests/parity/_compare.py``) is another table, the parity tolerances of transfer document, Part
II, §14.3, retired with STL parity after 1.0.0.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from estel.backend._protocol import DType

TABLE = Path(__file__).resolve().with_name("tolerances.toml")
DTYPES = ("float32", "float64")
DEVICES = ("cpu", "gpu")
"""The device classes of §5.2: a device other than ``cpu`` (``cuda``, a JAX GPU) is ``gpu``."""
FAMILIES = (
    "mean",
    "var",
    "S1",
    "S2",
    "S3",
    "S4",
    "PS",
    "vector",
    "reference",
    "standardization",
)
"""The families a row of ``[reference]`` may give its own values: the statistics, the flat
vectors, the normalisation references (var_ref, sigma, sigma_PS) and the moments that
``standardize`` removes."""
_ROW_KEYS = {"rtol", "atol", "calibrated"}


def _pair(row: Any, where: str) -> tuple[float, float]:
    """``(rtol, atol)`` of one row, after checking that both are non-negative numbers."""
    if not isinstance(row, dict):
        raise ValueError(f"{TABLE.name}: [{where}] is not a table; restore the file from main.")
    values = []
    for key in ("rtol", "atol"):
        value = row.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
            raise ValueError(
                f"{TABLE.name}: [{where}] needs {key} = a number >= 0, got {value!r}; restore "
                "the file from main (a maintainer changes it, reference, §5.2)."
            )
        values.append(float(value))
    return values[0], values[1]


def _load() -> tuple[
    dict[tuple[str, str, str | None], tuple[float, float]],
    dict[str, dict[str, tuple[float, float]]],
]:
    """The rows of ``[reference]``, keyed by (dtype, device, family or None for the row), and
    those of ``[backends]`` and ``[rounding]``, keyed by section and dtype; every row checked."""
    table = tomllib.loads(TABLE.read_text())
    reference: dict[tuple[str, str, str | None], tuple[float, float]] = {}
    for dtype in DTYPES:
        for device in DEVICES:
            where = f"reference.{dtype}.{device}"
            row = table.get("reference", {}).get(dtype, {}).get(device)
            reference[dtype, device, None] = _pair(row, where)
            for key, value in row.items():
                if key in _ROW_KEYS:
                    continue
                if key not in FAMILIES:
                    raise ValueError(
                        f"{TABLE.name}: [{where}.{key}] is not a family; use one of {FAMILIES}."
                    )
                reference[dtype, device, key] = _pair(value, f"{where}.{key}")
    per_dtype = {
        section: {
            dtype: _pair(table.get(section, {}).get(dtype), f"{section}.{dtype}")
            for dtype in DTYPES
        }
        for section in ("backends", "rounding")
    }
    return reference, per_dtype


_REFERENCE, _PER_DTYPE = _load()

BACKENDS: dict[str, tuple[float, float]] = _PER_DTYPE["backends"]
"""``(rtol, atol)`` of ``[backends.<dtype>]``: PyTorch against JAX, same dtype and device."""

ROUNDING: dict[str, tuple[float, float]] = _PER_DTYPE["rounding"]
"""``(rtol, atol)`` of ``[rounding.<dtype>]`` per dtype: the tests against a float64 computation
other than the reference values, which keep the starting values of the CPU rows of reference, §5.2
(``docs/policy/TOLERANCES.md``)."""


def reference_tolerance(dtype: str, device: str, family: str) -> tuple[float, float]:
    """``(rtol, atol)`` of the reference values for ``dtype``, the device class ``device``
    (``cpu`` or ``gpu``) and ``family``: the family's own entry, or else its row's."""
    if dtype not in DTYPES or device not in DEVICES or family not in FAMILIES:
        raise ValueError(
            f"no tolerance for dtype={dtype!r}, device={device!r}, family={family!r}: pass a "
            f"dtype of {DTYPES}, a device class of {DEVICES} and a family of {FAMILIES}."
        )
    return _REFERENCE.get((dtype, device, family), _REFERENCE[dtype, device, None])


COMPLEX: dict[str, DType] = {"float32": "complex64", "float64": "complex128"}
"""The complex dtype of each real dtype, as the tests expect it of a computation."""
