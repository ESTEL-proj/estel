"""The tolerance loader returns the numbers of its file (reference, §5.3; issue #366).

``tests/_tolerances.py`` reads ``tests/tolerances.toml``; a change of the loader (one line of
``_pair`` that scales its values, say) would loosen every comparison while the table stays as it
is. This test reads the table itself, with ``tomllib``, and asserts that every pair the public
tables of the loader hold equals the ``rtol`` and ``atol`` of its row, sub-tables included: a
family without a sub-table of its own takes its row's pair.
"""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from tests._tolerances import (
    BACKENDS,
    FAMILIES,
    ROUNDING,
    SYNTHESIS_FAMILIES,
    differentiation_tolerance,
    reference_tolerance,
    synthesis_tolerance,
)

TABLE = tomllib.loads(Path(__file__).with_name("tolerances.toml").read_text())


def _pair(row: dict[str, Any]) -> tuple[float, float]:
    return float(row["rtol"]), float(row["atol"])


def _cases() -> list[Any]:
    """One case per pair: what the loader returns, and the row of the file it must equal."""
    cases: list[tuple[str, Callable[[], tuple[float, float]], tuple[float, float]]] = []
    for dtype, devices in TABLE["reference"].items():
        for device, row in devices.items():
            for family in FAMILIES:
                own = row.get(family)
                expected = _pair(own if isinstance(own, dict) else row)
                cases.append(
                    (
                        f"reference.{dtype}.{device}.{family}",
                        partial(reference_tolerance, dtype, device, family),
                        expected,
                    )
                )
    for device, row in TABLE["synthesis"]["float64"].items():
        for family in SYNTHESIS_FAMILIES:
            own = row.get(family)
            expected = _pair(own if isinstance(own, dict) else row)
            cases.append(
                (
                    f"synthesis.float64.{device}.{family}",
                    partial(synthesis_tolerance, device, family),
                    expected,
                )
            )
    for name, loaded in (("rounding", ROUNDING), ("backends", BACKENDS)):
        for dtype, row in TABLE[name].items():
            cases.append((f"{name}.{dtype}", partial(loaded.__getitem__, dtype), _pair(row)))
    row = TABLE["differentiation"]["float64"]
    cases.append(("differentiation.float64", differentiation_tolerance, _pair(row)))
    for case, sub in row.items():
        if isinstance(sub, dict):
            cases.append(
                (
                    f"differentiation.float64.{case}",
                    partial(differentiation_tolerance, case),
                    _pair(sub),
                )
            )
    return [pytest.param(loaded, expected, id=name) for name, loaded, expected in cases]


def test_every_row_is_loaded() -> None:
    """The loader holds a pair for each row of ``[rounding]`` and ``[backends]``, and no other."""
    assert set(ROUNDING) == set(TABLE["rounding"])
    assert set(BACKENDS) == set(TABLE["backends"])


@pytest.mark.parametrize(("loaded", "expected"), _cases())
def test_loader_returns_the_file(
    loaded: Callable[[], tuple[float, float]], expected: tuple[float, float]
) -> None:
    assert loaded() == expected
