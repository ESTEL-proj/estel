"""The thresholds of the benchmark, ``bench/thresholds.toml`` (reference, §6.3; LF62, question 2).

A protected file, whose values humans choose: the factor by which a measure must fall for a
change to be a significant gain, which earns a minor version (``docs/policy/VERSIONING.md``). The
comparison mode reads it (``bench/__main__.py``, ``comparison_verdict``)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

THRESHOLDS_FILE = Path(__file__).resolve().parent / "thresholds.toml"


@dataclass(frozen=True)
class Significant:
    """The factors of a significant gain: ``time`` for the times, ``memory`` for the memory of
    the computation. A median ratio B / A at or below ``1 / factor`` is a significant gain."""

    time: float
    memory: float


def load_thresholds(path: Path = THRESHOLDS_FILE) -> Significant:
    """The factors of ``[significant]``; raises ``ValueError`` for a file that does not hold
    exactly those of :class:`Significant`, each a number above 1."""
    with path.open("rb") as stream:
        content = tomllib.load(stream)
    names = {field.name for field in fields(Significant)}
    table = content.get("significant")
    if (
        set(content) != {"significant"}
        or not isinstance(table, dict)
        or set(table) != names
        or not all(type(value) in (int, float) and value > 1 for value in table.values())
    ):
        raise ValueError(
            f"{path}: the thresholds are one table, [significant], with {sorted(names)}, each a "
            "factor above 1 (2.0: a measure divided by 2 is a significant gain). The file is "
            "protected: ask a maintainer to correct it."
        )
    return Significant(**{name: float(value) for name, value in table.items()})
