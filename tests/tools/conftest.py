"""Helpers for the tests of the check tools: each builds a small fake repository."""

from __future__ import annotations

import atexit
import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from unittest import mock

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools"


def write(root: Path, files: dict[str, str]) -> None:
    """Write ``files`` (relative path -> content) under ``root``."""
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


def git(root: Path, *args: str) -> None:
    """Run ``git *args`` in the fake repository ``root``; a failing command fails the test."""
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


_EMPTY: list[Path] = []


def git_init(root: Path) -> None:
    """``git init -q`` in ``root``: a copy of an empty repository made once per process, or, in a
    repository already there, git's own, which keeps what it holds."""
    if (root / ".git").exists():
        git(root, "init", "-q")
        return
    if not _EMPTY:
        empty = Path(tempfile.mkdtemp(prefix="estel-empty-repository-"))
        atexit.register(shutil.rmtree, empty, ignore_errors=True)
        git(empty, "init", "-q")
        _EMPTY.append(empty / ".git")
    shutil.copytree(_EMPTY[0], root / ".git", symlinks=True)


def run_tool(
    tool: str, *args: str, cwd: Path | None = None, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run ``tools/<tool>`` as CI does, as a script, and capture its output. ``env``, if given,
    is its whole environment."""
    return subprocess.run(
        [sys.executable, str(TOOLS / tool), *args],
        capture_output=True,
        text=True,
        cwd=cwd,
        env=env,
        check=False,
    )


def run_main(
    main: Callable[[list[str]], int], *args: str, env: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Call a tool's ``main(argv)`` in this process, and give what :func:`run_tool` gives: its
    exit status and what it printed. It saves the start of a Python process and the imports of the
    tool; at least one test per tool still runs it with :func:`run_tool`, as CI does. ``env``, if
    given, is its whole environment, restored after the call. One difference: argparse's usage
    and error lines name the test's program, not the tool's script; assert on them only through
    :func:`run_tool`."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.ExitStack() as stack:
        if env is not None:
            stack.enter_context(mock.patch.dict(os.environ, env, clear=True))
        stack.enter_context(contextlib.redirect_stdout(out))
        stack.enter_context(contextlib.redirect_stderr(err))
        try:
            status: int | None = main(list(args))
        except SystemExit as exit_:  # as the interpreter turns sys.exit(...) into a status
            if exit_.code is None or isinstance(exit_.code, int):
                status = exit_.code
            else:
                print(exit_.code, file=sys.stderr)
                status = 1
    return subprocess.CompletedProcess(list(args), status or 0, out.getvalue(), err.getvalue())


class Templates:
    """Repositories built once per process, each test working in a copy of its own: the copy
    holds the whole repository, ``.git`` included, so that no test sees another's changes."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.built: dict[str, Path] = {}

    def copy(self, key: str, build: Callable[[Path], object], dest: Path) -> Path:
        """Copy into ``dest`` the repository that ``build`` makes in an empty directory, built
        the first time ``key`` is asked for."""
        if key not in self.built:
            # A name of its own, even after a build that failed or one nested in another.
            path = Path(tempfile.mkdtemp(dir=self.root))
            build(path)
            self.built[key] = path
        shutil.copytree(self.built[key], dest, symlinks=True, dirs_exist_ok=True)
        return dest


@pytest.fixture(scope="session")
def templates(tmp_path_factory: pytest.TempPathFactory) -> Templates:
    """The repositories shared by the tests of this process (each xdist worker has its own)."""
    return Templates(tmp_path_factory.mktemp("templates"))


def feature_branch(root: Path, files: dict[str, str]) -> Path:
    """Build in ``root`` a repository whose ``main`` holds ``files``, on a checked-out branch
    ``feature``: the fake repository of most tests."""
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "ci@example.invalid")
    git(root, "config", "user.name", "CI")
    write(root, files)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    git(root, "checkout", "-q", "-b", "feature")
    return root
