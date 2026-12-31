"""The tolerances of the tests, read from ``tests/tolerances.toml``, and the complex dtype of each
real dtype (reference, §5.2; ``docs/agents/testing.md``, "Tolerances").

``tests/tolerances.toml`` (protected) is the one table: ``reference_tolerance`` gives the
``(rtol, atol)`` of the reference values per dtype, device class and family; ``ROUNDING`` the
row ``[rounding]`` of each dtype, which the tests against a float64 computation other than the
reference values use with ``atol`` relative to the largest value of the expected array;
``BACKENDS`` the row of PyTorch against JAX per dtype; ``differentiation_tolerance`` the row
``[differentiation.float64]`` of the tests of differentiation, or one of its sub-tables;
``synthesis_tolerance`` the ``(rtol, atol)`` of the synthesis references per device class and
family, in float64 (``[synthesis.float64.<device>]``; card W2).
``PARITY_RTOL`` (``tests/parity/_compare.py``) is another table, the parity tolerances of
transfer document, Part II, §14.3, retired with STL parity after 1.0.0.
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
DIFFERENTIATION_CASES = ("default_path", "values")
"""The sub-tables of ``[differentiation.float64]``, the tests of differentiation whose comparison
differs from the row's: the gradient of ``STOperator``'s default path, and the values of two
normalisations at the same point (``tests/differentiation/test_scattering.py``)."""
SYNTHESIS_FAMILIES = ("losses", "field")
"""The families a row of ``[synthesis.float64]`` may give its own values: the loss after each
iteration of a reference synthesis, and the fields after them."""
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


def _differentiation(table: dict[str, Any]) -> dict[str | None, tuple[float, float]]:
    """The row ``[differentiation.float64]`` (key None) and its sub-tables, each of
    ``DIFFERENTIATION_CASES``, checked."""
    where = "differentiation.float64"
    row = table.get("differentiation", {}).get("float64")
    found: dict[str | None, tuple[float, float]] = {None: _pair(row, where)}
    for key in row:
        if key not in _ROW_KEYS and key not in DIFFERENTIATION_CASES:
            raise ValueError(
                f"{TABLE.name}: [{where}.{key}] is not a case of the tests of differentiation; "
                f"use one of {DIFFERENTIATION_CASES}."
            )
    for case in DIFFERENTIATION_CASES:
        found[case] = _pair(row.get(case), f"{where}.{case}")
    return found


def _families(
    table: dict[str, Any], section: str, dtype: str, device: str, families: tuple[str, ...]
) -> dict[str | None, tuple[float, float]]:
    """The row ``[<section>.<dtype>.<device>]`` (key None) and its sub-tables, each a family of
    ``families``, checked."""
    where = f"{section}.{dtype}.{device}"
    row = table.get(section, {}).get(dtype, {}).get(device)
    found: dict[str | None, tuple[float, float]] = {None: _pair(row, where)}
    for key, value in row.items():
        if key in _ROW_KEYS:
            continue
        if key not in families:
            raise ValueError(
                f"{TABLE.name}: [{where}.{key}] is not a family; use one of {families}."
            )
        found[key] = _pair(value, f"{where}.{key}")
    return found


def _load() -> tuple[
    dict[tuple[str, str, str | None], tuple[float, float]],
    dict[str, dict[str, tuple[float, float]]],
    dict[str | None, tuple[float, float]],
    dict[tuple[str, str | None], tuple[float, float]],
]:
    """The rows of ``[reference]``, keyed by (dtype, device, family or None for the row), those
    of ``[backends]`` and ``[rounding]``, keyed by section and dtype, that of
    ``[differentiation.float64]`` with its sub-tables, and those of ``[synthesis.float64]``,
    keyed by (device, family or None for the row); every row checked."""
    table = tomllib.loads(TABLE.read_text())
    reference: dict[tuple[str, str, str | None], tuple[float, float]] = {}
    for dtype in DTYPES:
        for device in DEVICES:
            for family, pair in _families(table, "reference", dtype, device, FAMILIES).items():
                reference[dtype, device, family] = pair
    per_dtype = {
        section: {
            dtype: _pair(table.get(section, {}).get(dtype), f"{section}.{dtype}")
            for dtype in DTYPES
        }
        for section in ("backends", "rounding")
    }
    synthesis: dict[tuple[str, str | None], tuple[float, float]] = {}
    for device in DEVICES:
        rows = _families(table, "synthesis", "float64", device, SYNTHESIS_FAMILIES)
        for family, pair in rows.items():
            synthesis[device, family] = pair
    return reference, per_dtype, _differentiation(table), synthesis


_REFERENCE, _PER_DTYPE, _DIFFERENTIATION, _SYNTHESIS = _load()

BACKENDS: dict[str, tuple[float, float]] = _PER_DTYPE["backends"]
"""``(rtol, atol)`` of ``[backends.<dtype>]``: PyTorch against JAX, same dtype and device."""

ROUNDING: dict[str, tuple[float, float]] = _PER_DTYPE["rounding"]
"""``(rtol, atol)`` of ``[rounding.<dtype>]`` per dtype: the tests against a float64 computation
other than the reference values, which keep the starting values of the CPU rows of reference, §5.2
(``docs/policy/TOLERANCES.md``)."""


def _mps() -> dict[str | None, tuple[float, float]]:
    """The row ``[mps.float32]`` (key None) and its sub-tables, each of ``FAMILIES``, checked."""
    row = tomllib.loads(TABLE.read_text()).get("mps", {}).get("float32")
    found: dict[str | None, tuple[float, float]] = {None: _pair(row, "mps.float32")}
    for key in set(row) - _ROW_KEYS:
        if key not in FAMILIES:
            raise ValueError(
                f"{TABLE.name}: [mps.float32.{key}] is not a family; use one of {FAMILIES}."
            )
        found[key] = _pair(row[key], f"mps.float32.{key}")
    return found


MPS: dict[str | None, tuple[float, float]] = _mps()
"""``(rtol, atol)`` of ``[mps.float32]`` (key None) and of its families: ESTEL in float32 on the GPU
of a Mac against the CPU in float64. ``tests/backend/test_mps.py`` compares flat vectors: it reads
``vector``."""


def reference_tolerance(dtype: str, device: str, family: str) -> tuple[float, float]:
    """``(rtol, atol)`` of the reference values for ``dtype``, the device class ``device``
    (``cpu`` or ``gpu``) and ``family``: the family's own entry, or else its row's."""
    if dtype not in DTYPES or device not in DEVICES or family not in FAMILIES:
        raise ValueError(
            f"no tolerance for dtype={dtype!r}, device={device!r}, family={family!r}: pass a "
            f"dtype of {DTYPES}, a device class of {DEVICES} and a family of {FAMILIES}."
        )
    return _REFERENCE.get((dtype, device, family), _REFERENCE[dtype, device, None])


def synthesis_tolerance(device: str, family: str) -> tuple[float, float]:
    """``(rtol, atol)`` of the synthesis references (card W2; reference, §5.1), in float64, for
    the device class ``device`` (``cpu`` or ``gpu``) and ``family`` (``losses`` or ``field``):
    the family's own entry, or else its row's. They are compared in float64 only: a float32 run
    leaves the float64 trajectory (``docs/policy/TOLERANCES.md``, "The synthesis references")."""
    if device not in DEVICES or family not in SYNTHESIS_FAMILIES:
        raise ValueError(
            f"no tolerance of the synthesis references for device={device!r}, family={family!r}: "
            f"pass a device class of {DEVICES} and a family of {SYNTHESIS_FAMILIES}."
        )
    return _SYNTHESIS.get((device, family), _SYNTHESIS[device, None])


def differentiation_tolerance(case: str | None = None) -> tuple[float, float]:
    """``(rtol, atol)`` of the tests of differentiation, in float64 (reference, §3.2.2): the row
    ``[differentiation.float64]``, or with ``case`` its sub-table, one of
    ``DIFFERENTIATION_CASES``. Not calibrated: the values of 1.0.0 (``docs/policy/TOLERANCES.md``,
    "The tests of differentiation")."""
    if case is not None and case not in DIFFERENTIATION_CASES:
        raise ValueError(
            f"no tolerance of differentiation for case={case!r}: pass None for the row, or one "
            f"of {DIFFERENTIATION_CASES}."
        )
    return _DIFFERENTIATION[case]


COMPLEX: dict[str, DType] = {"float32": "complex64", "float64": "complex128"}
"""The complex dtype of each real dtype, as the tests expect it of a computation."""
