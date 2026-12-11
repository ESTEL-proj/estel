"""The guards of the reference, §5.3: a pull request may not lower the number of tests, add a
``skip`` or an ``xfail``, take a test out of the fast tier, or raise a tolerance, unless it has the
label ``test-change``.

These are the usual ways an agent "fixes" a red test (risk F2 (reference, §11.1); golden rule 2).
Four checks, against the merge base of ``--base`` and ``HEAD``:

* **The number of tests.** The tests of the full tier are collected (``pytest --collect-only``)
  for the base and for the head, on PyTorch and on JAX, each backend compared on its own: fewer
  tests on the head, on either backend, fails. The base is read from git (``git archive``) into
  a temporary directory and collected with its own ``src/``, in the environment of the head. A
  base that cannot be collected (a PR that removes a dependency its tests import, say) fails too;
  a head that cannot be collected is a note, since the test jobs fail on it anyway, and fails
  with ``--head-must-collect``, label or not, as the check ``Test changes`` runs it. The tests of
  the base that the head no longer has are listed, even when their number holds (renamed,
  replaced).
* **The fast tier.** The tests of the fast tier (``pytest --tier fast``) are collected the same
  way, with the tests of ``tests/tools/`` in it on both sides (``ESTEL_TOOLS_CHANGED=1``): a test
  of the base's fast tier that is not in the head's fast tier, on either backend, fails, each one
  named. One still collected in the head's full tier was marked ``slow`` or ``serial``, or lost
  its mark ``dtype`` (its float32 case) or ``jax_smoke``; one no longer collected was renamed or
  removed (one renamed and marked ``slow`` in the same change is reported as renamed or
  removed).
* **New skips and xfails** in ``tests/``: every ``skip``, ``skipif``, ``xfail`` and
  ``importorskip`` of ``pytest``, ``pytest.mark`` or ``unittest``, marker or call, every use of a
  module-level name bound to one (``jax_only = pytest.mark.skipif(...)``), and every statement
  that sets or extends ``collect_ignore`` or ``collect_ignore_glob``. Each is keyed by its
  source text, so that one moved to another file is not new; one more of a key on the head than
  on the base is new, and so is a changed reason.
* **The tolerances** of ``tests/tolerances.toml``: a number of the base raised on the head, or a
  row or sub-table of the base (a table that holds values) removed, fails, each one named, as
  does a number removed from a row, a sub-table added with a number above the one it overrides
  (that of the nearest row of the base above it: ``[reference.float64.cpu]`` for a new
  ``[reference.float64.cpu.S3]``), or a table that no longer parses. A lowered value, a row
  added, and a sub-table added no looser than its row, pass.

With the label ``test-change``, what would fail is printed as a note: the PR description then
says why (a test of removed code, a merge of duplicates, a backend-only test, a test too slow
for the fast tier, a tolerance a maintainer decided to loosen). An agent asks a maintainer for
the label; it does not set it itself.

What the guards cannot see: a test of the full tier replaced by another (the number holds; the
replaced one is listed); a skip moved from one test to another, or an alias such as ``jax_only``
used once less in one module and once more in another (same key, same count); skips imported
under another name (``from pytest import mark``), ``raise unittest.SkipTest``, an alias imported
from another module; deselection outside ``tests/`` (``-k``, ``--deselect`` or ``--ignore`` in
the ``Makefile``); a tolerance written in a test, or changed in ``tests/_tolerances.py``, which
reads the table; a row that no test reads any more; an early ``return`` or a weakened assertion.
Review reads for those.

CI runs it on every pull request, in the check ``Test changes``
(``.github/workflows/test-changes.yml``), which runs again, and runs no test, when a label is set
or removed (issue #370); locally, outside the sandbox of an agent (it starts pytest eight
times)::

    python tools/check_test_changes.py --base origin/main [--labels test-change]
    [--head-must-collect]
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
import tomllib
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
LABEL = "test-change"
BACKENDS = ("torch", "jax")
TIERS = ("full", "fast")
TESTS = "tests"
TOLERANCES = "tests/tolerances.toml"
SKIP_ATTRIBUTES = frozenset({"skip", "skipif", "xfail", "importorskip"})
SKIP_OWNERS = frozenset({"pytest", "pytest.mark", "unittest"})
IGNORE_NAMES = frozenset({"collect_ignore", "collect_ignore_glob"})
SHOWN = 10  # test IDs listed in a message about the number of tests
ADVICE = (
    "Never delete, skip or xfail a test, take it out of the fast tier, or loosen a tolerance to "
    "make CI pass (AGENTS.md, golden rule 2): fix the code or the test. If the change is intended "
    "(a test of removed code, a merge of duplicates, a test that only one backend can run, a test "
    "too slow for the fast tier, a tolerance a maintainer decided to loosen), say why in the PR "
    f"description and ask a maintainer for the label `{LABEL}` (reference, §5.3)."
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
        ["git", "archive", "--format=tar", rev], cwd=root, capture_output=True, check=False
    )
    if archive.returncode != 0:
        raise SystemExit(
            f"check_test_changes: `git archive {rev}` failed: "
            f"{archive.stderr.decode(errors='replace').strip()}. Run the tool in a git checkout "
            "that holds the base branch (CI checks out with fetch-depth: 0)."
        )
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(dest, filter="data")


def collect(root: Path, backend: str, tier: str = "full") -> set[str] | None:
    """The IDs of the tests of ``tier`` under ``root`` on ``backend``, or None if pytest cannot
    collect them. The full tier is a bare ``pytest``'s; the fast tier keeps ``tests/tools/``, so
    that the base and the head are compared alike whatever the change touches."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("ESTEL_TEST_")}
    env["ESTEL_TEST_BACKEND"] = backend
    env["ESTEL_TOOLS_CHANGED"] = "1"
    # The tree's own package first: the environment's estel may be another tree's.
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(root / "src"), env.get("PYTHONPATH")) if p)
    tier_option = ["--tier", "fast"] if tier == "fast" else []
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            *tier_option,
        ],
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


def _test_ids(roots: Iterable[Path]) -> list[dict[tuple[str, str], set[str] | None]]:
    """The tests of each root, by tier and backend (None where pytest cannot collect them), the
    collections run side by side."""
    roots = list(roots)
    jobs = [(root, tier, backend) for root in roots for tier in TIERS for backend in BACKENDS]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        found = dict(
            zip(jobs, pool.map(lambda job: collect(job[0], job[2], job[1]), jobs), strict=True)
        )
    return [
        {(tier, backend): found[root, tier, backend] for tier in TIERS for backend in BACKENDS}
        for root in roots
    ]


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
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as error:
        raise SystemExit(
            f"check_test_changes: {path} does not parse ({error.msg}, line {error.lineno}): "
            "fix it first; `make check` shows the error."
        ) from None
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


def compare_counts(
    base: set[str], head: set[str], report: Report, labelled: bool, backend: str
) -> None:
    """Fewer tests on the head than on the base fails; the tests of the base the head no longer
    has are listed either way."""
    gone = sorted(base - head)
    more = f" and {len(gone) - SHOWN} more" if len(gone) > SHOWN else ""
    listed = f"tests of the base no longer collected on {backend}: {', '.join(gone[:SHOWN])}{more}"
    if len(head) < len(base):
        message = f"the number of tests on {backend} drops from {len(base)} to {len(head)}"
        _report(report, f"{message} (the full tier). The {listed}.", labelled)
    elif gone:
        report.notes.append(f"{len(gone)} {listed} (renamed or replaced: their number holds).")


def compare_skips(
    base: dict[str, list[str]], head: dict[str, list[str]], report: Report, labelled: bool
) -> None:
    new = [key for key, places in sorted(head.items()) if len(places) > len(base.get(key, []))]
    for key in new:
        _report(
            report, f"new skip or xfail in tests/: `{key}` at {', '.join(head[key])}.", labelled
        )


def compare_fast(
    base: set[str],
    head: set[str],
    head_full: set[str],
    report: Report,
    labelled: bool,
    backend: str,
) -> None:
    """A test of the base's fast tier (``base``) that is not in the head's (``head``) fails,
    each one named: those still in the head's full tier (``head_full``) apart from those no
    longer collected."""
    left = sorted(base - head)
    if not left:
        return
    still = [test for test in left if test in head_full]
    gone = [test for test in left if test not in head_full]
    parts = []
    if still:
        parts.append(
            "still collected in the full tier (marked slow or serial, or its mark dtype or "
            f"jax_smoke removed): {', '.join(still)}"
        )
    if gone:
        parts.append(f"no longer collected (renamed or removed): {', '.join(gone)}")
    _report(
        report,
        f"the head's fast tier on {backend} lacks {len(left)} of the base's tests; "
        f"{'; '.join(parts)}.",
        labelled,
    )


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _rows(table: dict[str, Any], path: tuple[str, ...] = ()) -> dict[str, dict[str, Any]]:
    """The rows and sub-tables of a parsed TOML table, the tables that hold values, by dotted
    name, each with its values that are numbers."""
    rows: dict[str, dict[str, Any]] = {}
    values = {key: value for key, value in table.items() if not isinstance(value, dict)}
    if path and values:
        rows[".".join(path)] = {key: value for key, value in values.items() if _is_number(value)}
    for key, value in table.items():
        if isinstance(value, dict):
            rows.update(_rows(value, (*path, key)))
    return rows


def _overridden(name: str, rows: dict[str, dict[str, Any]]) -> str | None:
    """The nearest row of ``rows`` above the table ``name``, whose values a sub-table ``name``
    overrides (``[reference.float64.cpu]`` for ``[reference.float64.cpu.S3]``), or None."""
    parts = name.split(".")
    for end in range(len(parts) - 1, 0, -1):
        if ".".join(parts[:end]) in rows:
            return ".".join(parts[:end])
    return None


def compare_tolerances(base: str | None, head: str | None, report: Report, labelled: bool) -> None:
    """A number of ``tests/tolerances.toml`` raised against the base, a row or sub-table removed,
    a number removed from a row, or a sub-table added with a number above the one it overrides
    (that of the nearest row of the base above it), fails, each one named; ``base`` and ``head``
    are the texts of the file, None where it does not exist. A lowered value, an added row and an
    added sub-table no looser than its row pass."""
    if base is None:
        return
    try:
        before = _rows(tomllib.loads(base))
    except tomllib.TOMLDecodeError as error:
        raise SystemExit(
            f"check_test_changes: {TOLERANCES} of the base does not parse ({error}): the base "
            "branch is broken; fix it there first."
        ) from None
    try:
        after = _rows(tomllib.loads(head)) if head is not None else {}
    except tomllib.TOMLDecodeError as error:
        _report(
            report,
            f"{TOLERANCES} does not parse on the head ({error}), so its values cannot be "
            "compared with the base's: restore its syntax.",
            labelled,
        )
        return
    raised: list[str] = []
    removed: list[str] = []
    for name, values in before.items():
        if name not in after:
            removed.append(f"[{name}]")
            continue
        for key, value in values.items():
            new = after[name].get(key)
            if not _is_number(new):
                removed.append(f"{key} of [{name}] ({value:g})")
            elif not new <= value:  # NaN included
                raised.append(f"{key} of [{name}] from {value:g} to {new:g}")
    for name, values in after.items():
        overridden = _overridden(name, before)
        if name in before or overridden is None:
            continue
        for key, value in values.items():
            inherited = before[overridden].get(key)
            if _is_number(inherited) and not value <= inherited:
                raised.append(
                    f"{key} of [{name}], added, {value:g} above the {inherited:g} of "
                    f"[{overridden}] that it overrides"
                )
    parts = []
    if raised:
        parts.append(f"raised: {', '.join(raised)}")
    if removed:
        parts.append(f"removed: {', '.join(removed)}")
    if parts:
        _report(report, f"{TOLERANCES} is looser than on the base; {'; '.join(parts)}.", labelled)


def _read(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.is_file() else None


def check(root: Path, base: str, labels: set[str], head_must_collect: bool = False) -> Report:
    """The guards, against the merge base of ``base``; with ``head_must_collect``, a head whose
    tests pytest cannot collect fails, label or not, instead of being a note."""
    report = Report()
    labelled = LABEL in labels
    merge_base = _git(root, "merge-base", base, "HEAD").strip()
    with tempfile.TemporaryDirectory(prefix="estel-base-") as directory:
        base_root = Path(directory)
        extract(root, merge_base, base_root)
        compare_skips(skips_in(base_root), skips_in(root), report, labelled)
        compare_tolerances(
            _read(base_root / TOLERANCES), _read(root / TOLERANCES), report, labelled
        )
        base_ids, head_ids = _test_ids([base_root, root])
    for backend in BACKENDS:
        before, after = base_ids["full", backend], head_ids["full", backend]
        before_fast, after_fast = base_ids["fast", backend], head_ids["fast", backend]
        if (after is None or after_fast is None) and head_must_collect:
            report.errors.append(
                f"pytest cannot collect the tests of the head on {backend}, so their number and "
                "the fast tier cannot be compared with the base's. Run `ESTEL_TEST_BACKEND="
                f"{backend} python -m pytest --collect-only` (and with `--tier fast`) to see the "
                "error, and fix it; the label `test-change` does not excuse it."
            )
        elif after is None or after_fast is None:
            report.notes.append(
                f"pytest cannot collect the tests of the head on {backend}: their number and "
                "the fast tier are not compared (the test jobs show the errors)."
            )
        elif before is None or before_fast is None:
            _report(
                report,
                f"pytest cannot collect the tests of the base on {backend} in the environment of "
                "the head, so their number and the fast tier cannot be compared: does the PR "
                "remove a dependency that the base's tests import? Run `python -m pytest "
                "--collect-only` (and with `--tier fast`) on the base to see the error.",
                labelled,
            )
        else:
            report.notes.append(
                f"{backend}: {len(after)} tests on the head, {len(before)} on the base; in the "
                f"fast tier, {len(after_fast)} on the head, {len(before_fast)} on the base"
            )
            compare_counts(before, after, report, labelled, backend)
            compare_fast(before_fast, after_fast, after, report, labelled, backend)
    if labelled:
        report.notes.append(f"the label `{LABEL}` is set: the PR description says why.")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="base branch or commit, e.g. origin/main")
    parser.add_argument("--labels", default="", help="comma-separated PR labels")
    parser.add_argument("--root", type=Path, default=REPO, help="repository root")
    parser.add_argument(
        "--head-must-collect",
        action="store_true",
        help="fail when the tests of the head cannot be collected (the check Test changes)",
    )
    args = parser.parse_args(argv)
    labels = {label.strip() for label in args.labels.split(",") if label.strip()}
    report = check(args.root, args.base, labels, args.head_must_collect)
    for note in report.notes:
        print(f"check_test_changes: note: {note}")
    for error in report.errors:
        print(f"check_test_changes: {error}", file=sys.stderr)
    if not report.errors:
        print("check_test_changes: OK.")
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
