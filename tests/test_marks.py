"""The sentence that says why a test leaves the fast tier (``tests/conftest.py``; reference,
§5.4): a test marked ``slow`` without one starting with ``Slow:``, or marked ``serial`` without
one starting with ``Serial:``, in its docstring, its class's or its module's, fails collection."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest

from tests.conftest import without_reason


def _documented(doc: str) -> Callable[[], None]:
    def obj() -> None:
        pass

    obj.__doc__ = doc
    return obj


class _Item:
    """What ``without_reason`` reads of a ``pytest.Item``: its ID, marks and chain of nodes, the
    module, the class and the function, each with its docstring."""

    def __init__(self, marks: tuple[str, ...], docs: tuple[str, str, str]) -> None:
        self.nodeid = "tests/test_x.py::C::test_x"
        self._marks = marks
        self._chain = [SimpleNamespace(obj=_documented(doc)) for doc in docs]

    def get_closest_marker(self, name: str) -> str | None:
        return name if name in self._marks else None

    def listchain(self) -> list[Any]:
        return self._chain


@pytest.mark.parametrize(
    ("marks", "docs", "said"),
    [
        pytest.param((), ("", "", ""), None, id="no-mark"),
        pytest.param(("slow",), ("", "", "Slow: r."), None, id="slow-in-the-test"),
        pytest.param(("serial",), ("", "Serial: r.", ""), None, id="serial-in-the-class"),
        pytest.param(("slow", "serial"), ("Slow: r. Serial: s.", "", ""), None, id="module"),
        pytest.param(("slow",), ("", "", "r."), "Marked slow without a reason", id="slow"),
        pytest.param(("serial",), ("", "", "r."), "Marked serial without a reason", id="serial"),
        pytest.param(
            ("slow", "serial"),
            ("", "", "Slow: r."),
            "Marked serial without a reason: tests/test_x.py::C::test_x. Add a sentence "
            "starting with 'Serial:'",
            id="serial-needs-its-own",
        ),
    ],
)
def test_a_mark_that_leaves_the_fast_tier_says_why(
    marks: tuple[str, ...], docs: tuple[str, str, str], said: str | None
) -> None:
    error = without_reason(cast("list[pytest.Item]", [_Item(marks, docs)]))
    if said is None:
        assert error is None
    else:
        assert error is not None
        assert said in error
