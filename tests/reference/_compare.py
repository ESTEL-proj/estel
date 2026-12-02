"""The comparison of ESTEL's values with values the oracle ``estel._spec`` computes in float64,
shared by the reference tests (``tests/reference/test_reference.py``) and the benchmark's check
against the oracle (``bench/_oracle.py``; Part I, §5.2).

:func:`assert_within` compares one array with the expected one: same shape, NaN at the same
positions, and elsewhere ``|actual - expected| <= atol x scale + rtol |expected|`` on complex
moduli, with the row of ``tests/tolerances.toml`` its caller gives (:class:`Tolerance`): the
reference tests their row ``[reference.<dtype>.<device>]`` and family, ``atol`` absolute; the
benchmark ``[rounding.<dtype>]``, ``atol`` relative to a scale it chooses. A failure names the
coefficient that fails the worst and ends with what the caller says to do next. It returns the
largest errors of the comparison, pass or fail handed first to ``record`` when the caller gives
one: the largest share of the tolerance used, ``|actual - expected| / (atol x scale + rtol
|expected|)`` (1 is the tolerance; the measure of the calibration, ``docs/policy/
TOLERANCES.md``), and the largest absolute and relative errors, each with its index. It writes
no file: the reference tests write the calibration file (``ESTEL_REFERENCE_ERRORS``)
themselves, through ``record``.

NumPy and the standard library only: the benchmark imports it without the backends.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Tolerance:
    """``|actual - expected| <= atol x scale + rtol |expected|``: ``(rtol, atol)`` of a row of
    ``tests/tolerances.toml``; ``row``, how the messages name it; ``scale``, the value ``atol``
    is relative to, or None for an absolute ``atol``."""

    rtol: float
    atol: float
    row: str
    scale: float | None = None


def assert_within(
    actual: NDArray[Any],
    expected: NDArray[Any],
    tolerance: Tolerance,
    label: str,
    *,
    against: str,
    then: str,
    record: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any] | None:
    """Assert that ``actual`` equals ``expected`` within ``tolerance``: same shape, NaN at the
    same positions, and elsewhere ``|actual - expected| <= atol x scale + rtol |expected|``
    (complex moduli). The messages open with ``label``, name ``expected`` as ``against``
    (``reference``, ``oracle``) and end with ``then``, what to do next. Returns the largest
    errors (:func:`_largest`), or None when every expected value is NaN; they are handed to
    ``record`` before a failure is raised."""
    rtol, atol = tolerance.rtol, tolerance.atol
    if actual.shape != expected.shape:
        raise AssertionError(
            f"{label}: shape {actual.shape}, the {against}'s is {expected.shape}. {then}"
        )
    nan_actual, nan_expected = np.isnan(actual), np.isnan(expected)
    if not np.array_equal(nan_actual, nan_expected):
        positions = np.argwhere(nan_actual != nan_expected)
        raise AssertionError(
            f"{label}: NaN positions differ from the {against}'s at {len(positions)} indices, "
            f"first {[tuple(int(i) for i in q) for q in positions[:5]]}. {then}"
        )
    valid = ~nan_expected
    where = np.argwhere(valid)
    got, want = actual[valid], expected[valid]
    error = np.abs(got.astype(np.complex128) - want)
    bound = atol if tolerance.scale is None else atol * tolerance.scale
    allowed = bound + rtol * np.abs(want)
    found = _largest(error, want, allowed, where)
    if found is not None and record is not None:
        record(found)
    failing = ~(error <= allowed)
    if failing.any():
        worst = int(np.argmax(np.where(failing, error / np.maximum(allowed, 1e-300), -1.0)))
        index = tuple(int(i) for i in where[worst])
        scaled = "" if tolerance.scale is None else f" x {tolerance.scale:.3g}"
        raise AssertionError(
            f"{label}: {int(failing.sum())} of {int(valid.sum())} coefficients differ from the "
            f"{against} beyond atol {atol:g}{scaled} + rtol {rtol:g} x |{against}| "
            f"({tolerance.row}). Worst at {index}: ESTEL {actual[index]}, {against} "
            f"{expected[index]}, difference {error[worst]:.3g}, allowed {allowed[worst]:.3g}. "
            f"{then}"
        )
    return found


def _largest(
    error: NDArray[Any], want: NDArray[Any], allowed: NDArray[Any], where: NDArray[Any]
) -> dict[str, Any] | None:
    """The largest errors of one comparison, each with its index in the compared array
    (``where``, the indices of ``error``): the share of the tolerance ``error / allowed``
    (``used``, with the error and the modulus of the expected value there), the absolute and the
    relative error (``max_abs``, ``max_rel``); None when nothing is compared."""
    if not error.size:
        return None
    magnitude = np.abs(want)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.where(magnitude > 0, error / magnitude, 0.0)
    share = error / np.maximum(allowed, 1e-300)
    at = {
        "used": int(np.argmax(share)),
        "abs": int(np.argmax(error)),
        "rel": int(np.argmax(relative)),
    }
    found: dict[str, Any] = {
        "used": float(share[at["used"]]),
        "used_error": float(error[at["used"]]),
        "used_reference": float(magnitude[at["used"]]),
        "max_abs": float(error[at["abs"]]),
        "max_rel": float(relative[at["rel"]]),
    }
    for name, k in at.items():
        found[f"{name}_at"] = [int(i) for i in where[k]]
    return found
