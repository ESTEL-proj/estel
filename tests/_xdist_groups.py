"""The groups of ``pytest.mark.xdist_group`` kept in one worker by ``--dist loadgroup`` again.

pytest-xdist 3.8.0 marks the group of a test by appending it to its node id,
``tests/a.py::test_b[1]@group``, which it writes into ``item._nodeid`` in its
``pytest_collection_modifyitems``; the scheduler of ``loadgroup`` reads the group there. pytest
9.2.0 keeps the node id in ``item._id``, a ``NodeId``, and no longer reads ``_nodeid``: every
group was spread over the workers, and the tests that share a computation in a group computed it
once per worker. The hook below, run after pytest-xdist's, puts that id where pytest reads it.
``tests/conftest.py`` registers it; ``tests/test_xdist_groups.py`` loads it in its own run.

Once the pytest-xdist of ``uv.lock`` writes the id pytest reads, remove this module, its
registration in ``tests/conftest.py`` and the option ``-p tests._xdist_groups`` of that test,
which must then still pass. With a pytest that still reads ``_nodeid`` (before 9.2), the hook
does nothing: the id it would write is already the one pytest reads.
"""

from __future__ import annotations

import pytest


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        grouped = vars(item).get("_nodeid")  # set by pytest-xdist on a worker, with loadgroup
        if isinstance(grouped, str) and grouped != item.nodeid:
            # NodeId.parse keeps the string it is given as the node id, group included.
            item._id = type(item._id).parse(grouped)
