"""The guards of Part I, §5.3: a pull request may not lower the number of tests, nor add a
``skip`` or an ``xfail``, unless it has the label ``test-change``.

These are the usual ways an agent "fixes" a red test (risk F2, Part IV, §21; golden rule 2).
Two checks, against the merge base of ``--base`` and ``HEAD``:

* **The number of tests.** The tests of the full tier are collected (``pytest --collect-only``),
  on PyTorch and on JAX, for the base and for the head; a test counts once, whatever the backends
  it runs on. Fewer tests on the head fails. The base is read from git (``git archive``) into a
  temporary directory and collected with its own ``src/``, in the environment of the head. When a
  tree cannot be collected, the check is skipped with a note: a head that does not collect fails
  the test jobs anyway.
* **New skips and xfails** in ``tests/``: every ``skip``, ``skipif``, ``xfail`` and
  ``importorskip`` of ``pytest``, ``pytest.mark`` or ``unittest``, marker or call, every use of a
  module-level name bound to one (``jax_only = pytest.mark.skipif(...)``), and every statement
  that sets or extends ``collect_ignore`` or ``collect_ignore_glob``. Each is keyed by its
  source text, so that one moved to another file is not new; one more of a key on the head than
  on the base is new, and so is a changed reason.

With the label ``test-change``, what would fail is printed as a note: the PR description then
says why (a test of removed code, a merge of duplicates, a backend-only test).

CI runs it on every pull request, in the job "make check" (``.github/workflows/tier0.yml``);
locally, outside the sandbox of an agent (it starts pytest four times)::

    python tools/check_test_changes.py --base origin/main [--labels test-change]
"""

from __future__ import annotations

import argparse
import ast
import io
import os
import subprocess
import sys
import tarfile
import tempfile
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LABEL = "test-change"
BACKENDS = ("torch", "jax")
TESTS = "tests"
SKIP_ATTRIBUTES = frozenset({"skip", "skipif", "xfail", "importorskip"})
SKIP_OWNERS = frozenset({"pytest", "pytest.mark", "unittest"})
IGNORE_NAMES = frozenset({"collect_ignore", "collect_ignore_glob"})
SHOWN = 10  # test IDs listed in a message
ADVICE = (
    "Never delete, skip or xfail a test to make CI pass (AGENTS.md, golden rule 2): fix the "
    "code or the test. If the change is intended (a test of removed code, a merge of "
    "duplicates, a test that only one backend can run), say why in the PR description and add "
    f"the label `{LABEL}` (Part I, §5.3)."
)


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(
            f"check_test_changes: `git {' '.join(args)}` failed: {result.stderr.strip()}. Fetch "
            "the base branch (CI checks out with fetch-depth: 0) and pass it with --base."
        )
    return result.stdout


def extract(root: Path, rev: str, dest: Path) -> None:
    """Write the tree of ``rev`` under ``dest``: the tests import more than ``src/`` (``tools/``,
    ``bench/``)."""
    archive = subprocess.run(
        ["git", "archive", "--format=tar", rev],
        cwd=root,
        capture_output=True,
        check=True,
    )
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(dest, filter="data")


def collect(root: Path, backend: str) -> set[str] | None:
    """The IDs of the tests of the full tier under ``root`` on ``backend``, or None if pytest
    cannot collect them."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("ESTEL_TEST_")}
    env["ESTEL_TEST_BACKEND"] = backend
    # The tree's own package first: the environment's estel may be another tree's.
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(root / "src"), env.get("PYTHONPATH")) if p)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 5):  # 5: no tests
        return None
    lines = result.stdout.splitlines()
    end = lines.index("") if "" in lines else len(lines)
    return {line for line in lines[:end] if "::" in line}


def _test_ids(roots: Iterable[Path]) -> list[set[str] | None]:
    """The tests of each root, on every backend at once; None for a root that does not
    collect on one of them."""
    roots = list(roots)
    jobs = [(root, backend) for root in roots for backend in BACKENDS]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        found = list(pool.map(lambda job: collect(*job), jobs))
    ids: list[set[str] | None] = []
    for index in range(len(roots)):
        union: set[str] | None = set()
        for part in found[index * len(BACKENDS) : (index + 1) * len(BACKENDS)]:
            union = None if union is None or part is None else union | part
        ids.append(union)
    return ids


def _is_skip(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr in SKIP_ATTRIBUTES
        and ast.unparse(node.value) in SKIP_OWNERS
    )


def _sets_ignore(node: ast.AST) -> bool:
    """A statement or call that sets or extends ``collect_ignore`` (or its glob)."""
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return any(isinstance(t, ast.Name) and t.id in IGNORE_NAMES for t in targets)
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in IGNORE_NAMES
    )


def skips(source: str, path: str) -> dict[str, list[str]]:
    """The skips and xfails of one module, by source text, each with its ``path:line``s."""
    tree = ast.parse(source, filename=path)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    found: dict[str, list[str]] = defaultdict(list)
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if _is_skip(node):
            parent = parents.get(node)
            shown = parent if isinstance(parent, ast.Call) and parent.func is node else node
        elif _sets_ignore(node):
            shown = node
        else:
            continue
        found[ast.unparse(shown)].append(f"{path}:{getattr(node, 'lineno', 0)}")
    for statement in tree.body:
        if (
            isinstance(statement, (ast.Assign, ast.AnnAssign))
            and statement.value is not None
            and any(_is_skip(sub) for sub in ast.walk(statement.value))
        ):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            aliases |= {t.id for t in targets if isinstance(t, ast.Name)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in aliases:
            found[node.id].append(f"{path}:{node.lineno}")
    return found


def skips_in(root: Path) -> dict[str, list[str]]:
    """The skips and xfails of every module of ``tests/`` under ``root``."""
    found: dict[str, list[str]] = defaultdict(list)
    for source in sorted((root / TESTS).rglob("*.py")):
        rel = source.relative_to(root).as_posix()
        for key, places in skips(source.read_text(encoding="utf-8"), rel).items():
            found[key] += places
    return found


def _report(report: Report, message: str, labelled: bool) -> None:
    """A note when the label is set, otherwise an error that says what to do."""
    if labelled:
        report.notes.append(message)
    else:
        report.errors.append(f"{message} {ADVICE}")


def compare_counts(base: set[str], head: set[str], report: Report, labelled: bool) -> None:
    if len(head) >= len(base):
        return
    gone = sorted(base - head)
    more = f" and {len(gone) - SHOWN} more" if len(gone) > SHOWN else ""
    message = (
        f"the number of tests drops from {len(base)} to {len(head)} (the full tier, PyTorch and "
        f"JAX). Tests of the base no longer collected: {', '.join(gone[:SHOWN])}{more}."
    )
    _report(report, message, labelled)


def compare_skips(
    base: dict[str, list[str]], head: dict[str, list[str]], report: Report, labelled: bool
) -> None:
    new = [key for key, places in sorted(head.items()) if len(places) > len(base.get(key, []))]
    for key in new:
        _report(
            report, f"new skip or xfail in tests/: `{key}` at {', '.join(head[key])}.", labelled
        )


def check(root: Path, base: str, labels: set[str]) -> Report:
    report = Report()
    labelled = LABEL in labels
    merge_base = _git(root, "merge-base", base, "HEAD").strip()
    with tempfile.TemporaryDirectory(prefix="estel-base-") as directory:
        base_root = Path(directory)
        extract(root, merge_base, base_root)
        compare_skips(skips_in(base_root), skips_in(root), report, labelled)
        base_ids, head_ids = _test_ids([base_root, root])
    if base_ids is None or head_ids is None:
        which = "the base" if base_ids is None else "the head"
        report.notes.append(
            f"pytest cannot collect the tests of {which}: the number of tests is not compared "
            "(the test jobs show the errors)."
        )
    else:
        compare_counts(base_ids, head_ids, report, labelled)
        report.notes.insert(0, f"{len(head_ids)} tests on the head, {len(base_ids)} on the base")
    if labelled:
        report.notes.append(f"the label `{LABEL}` is set: the PR description says why.")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="base branch or commit, e.g. origin/main")
    parser.add_argument("--labels", default="", help="comma-separated PR labels")
    parser.add_argument("--root", type=Path, default=REPO, help="repository root")
    args = parser.parse_args(argv)
    labels = {label.strip() for label in args.labels.split(",") if label.strip()}
    report = check(args.root, args.base, labels)
    for note in report.notes:
        print(f"check_test_changes: note: {note}")
    for error in report.errors:
        print(f"check_test_changes: {error}", file=sys.stderr)
    if not report.errors:
        print("check_test_changes: OK.")
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
