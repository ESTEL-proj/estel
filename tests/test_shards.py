"""The split of a full-tier run into parts (``ESTEL_TEST_SHARD``, ``tests/conftest.py``; task
T2.17): the parts are disjoint and together hold every test."""

from __future__ import annotations

import pytest

from tests.conftest import shard_of

IDS = [
    f"tests/{folder}/test_{name}.py::test_case[{case}-{dtype}]"
    for folder in ("spec", "statistics", "differentiation")
    for name in ("scattering", "plan")
    for case in range(20)
    for dtype in ("float32", "float64")
]


@pytest.mark.parametrize("count", [2, 3, 4, 5, 7, 11])
def test_every_test_belongs_to_exactly_one_part(count: int) -> None:
    """Every ID has one part, whatever the order of the collection, and the parts hold the same
    number of tests, within one: in all, and among the cases of one function, neighbours in the
    order of the IDs."""
    parts = shard_of(IDS, count)
    assert parts == shard_of(reversed(IDS), count)
    assert sorted(parts) == sorted(IDS)
    cases = [nodeid for nodeid in IDS if nodeid.startswith("tests/spec/test_plan.py")]
    for nodeids in (IDS, cases):
        sizes = [sum(parts[nodeid] == index for nodeid in nodeids) for index in range(1, count + 1)]
        assert sum(sizes) == len(nodeids)
        assert max(sizes) - min(sizes) <= 1
