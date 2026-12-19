"""``--dist loadgroup`` keeps the tests of one ``xdist_group`` in one worker
(``tests/_xdist_groups.py``): the tests that share a computation in a group compute it once."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

GROUPED = """import os

import pytest


@pytest.mark.xdist_group("one")
@pytest.mark.parametrize("i", range(4))
def test_grouped(i):
    out = os.path.join(os.environ["GROUPED_OUT"], f"worker-{i}")
    with open(out, "w") as file:
        file.write(os.environ["PYTEST_XDIST_WORKER"])
"""


def test_the_tests_of_a_group_run_in_one_worker(
    tmp_path: Path, pytestconfig: pytest.Config
) -> None:
    """Four tests of one group, two workers: they report the same worker. Without the module, the
    scheduler gave them to both. ``tests/conftest.py`` registers it for the test suite."""
    assert pytestconfig.pluginmanager.has_plugin("estel-xdist-groups")
    (tmp_path / "test_grouped.py").write_text(GROUPED)
    env = {**os.environ, "PYTHONPATH": str(REPO), "GROUPED_OUT": str(tmp_path)}
    command = [sys.executable, "-m", "pytest", "test_grouped.py", "-n", "2", "--dist"]
    command += ["loadgroup", "-p", "tests._xdist_groups", "-p", "no:cacheprovider", "-q"]
    command += ["-c", os.devnull, "--rootdir", str(tmp_path), "--basetemp", str(tmp_path / "t")]
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    workers = {(tmp_path / f"worker-{i}").read_text() for i in range(4)}
    assert len(workers) == 1, workers
