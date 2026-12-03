"""Check the checksums of the reference values, ``tests/reference/MANIFEST.sha256`` (reference,
§5.3; task T8.1).

The reference values (``tests/reference/*.npz``) are written by a maintainer with
``tools/make_reference.py``, which writes the manifest too: one line per reference file,
``<sha256>  <name>``, sorted by name, the format of ``sha256sum``. A reference file is every file
of ``tests/reference/`` but its code and context files (``*.py``, ``*.md``;
``version_impact.is_reference``).

Always (``make check-tools``): every file the manifest lists exists with its checksum, and no
reference file is missing from it. Before the first references are written there is no
manifest, and the check passes, saying so; reference files without a manifest fail.

With ``--base`` (CI, on a pull request): the reference files the branch changes are listed. While
the version of the package, ``project.version`` in ``pyproject.toml`` on the branch, is below
1.0.0, the change is only reported; from 1.0.0 on it fails unless the branch increases
``STATISTICS_REFERENCE`` by exactly one, in ``src/estel/_reference.py``, with CODEOWNER approval
(reference, §5.3 and §7.2). The counter is 0 at 1.0.0 (decision of the maintainer, 3 December
2026), so it cannot tell the freeze. The counters and the version are read as
``tools/version_impact.py`` reads them.

Usage::

    python tools/check_reference_manifest.py [--base origin/main] [--head HEAD]

Standard library only: it never imports estel.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

from version_impact import COUNTERS_FILE, git, is_reference, package_major, read_counters, show

REPO = Path(__file__).resolve().parents[1]
DIRECTORY = "tests/reference/"
MANIFEST = "MANIFEST.sha256"
COUNTER = "STATISTICS_REFERENCE"
LINE_RE = re.compile(r"^(?P<sha>[0-9a-f]{64})  (?P<name>[^/\s][^/]*)$")
GENERATE = (
    "a maintainer generates the reference values with python tools/make_reference.py, which "
    "writes the manifest too (tests/reference/AGENTS.md); an agent never writes them"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference_files(directory: Path) -> list[str]:
    """The names of the reference files of ``directory``, sorted: its manifest and hidden files
    (``.DS_Store``, which git ignores) left out."""
    if not directory.is_dir():
        return []
    return sorted(
        path.name
        for path in directory.iterdir()
        if path.is_file()
        and path.name != MANIFEST
        and not path.name.startswith(".")
        and is_reference(f"{DIRECTORY}{path.name}", DIRECTORY)
    )


def manifest_text(directory: Path) -> str:
    """The manifest of the reference files of ``directory``, as ``make_reference.py`` writes
    it: one line ``<sha256>  <name>`` per file, sorted by name."""
    return "".join(f"{sha256(directory / name)}  {name}\n" for name in reference_files(directory))


def read_manifest(text: str) -> tuple[dict[str, str], list[str]]:
    """The checksum of each file the manifest lists, and the problems of its lines."""
    entries: dict[str, str] = {}
    problems: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        match = LINE_RE.match(line)
        if match is None:
            problems.append(
                f"{MANIFEST}, line {number}: {line!r} is not '<sha256>  <name>'; restore the "
                f"manifest from main: {GENERATE}."
            )
        elif match["name"] in entries:
            problems.append(f"{MANIFEST} lists {match['name']} twice; restore it from main.")
        else:
            entries[match["name"]] = match["sha"]
    return entries, problems


def check_files(directory: Path) -> tuple[list[str], list[str]]:
    """Notes and errors of the manifest against the files of ``directory``."""
    present = reference_files(directory)
    manifest = directory / MANIFEST
    if not manifest.is_file():
        if present:
            return [], [
                f"{DIRECTORY} holds reference files ({', '.join(present)}) but no {MANIFEST}: "
                f"{GENERATE}. If you added them, remove them."
            ]
        return [
            f"no {DIRECTORY}{MANIFEST} yet: no reference value is frozen, nothing to check "
            f"({GENERATE})."
        ], []
    entries, errors = read_manifest(manifest.read_text())
    for name, expected in sorted(entries.items()):
        path = directory / name
        if not path.is_file():
            errors.append(
                f"{MANIFEST} lists {name}, which does not exist: restore it from main; {GENERATE}."
            )
        elif sha256(path) != expected:
            errors.append(
                f"{DIRECTORY}{name} does not match its checksum in {MANIFEST}: it was changed "
                f"outside tools/make_reference.py. Restore it from main; {GENERATE}."
            )
    for name in present:
        if name not in entries:
            errors.append(
                f"{DIRECTORY}{name} is not listed in {MANIFEST}: {GENERATE}. If you added it, "
                "remove it."
            )
    notes = [] if errors else [f"{len(entries)} reference files match {MANIFEST}."]
    return notes, errors


def check_change(root: Path, base: str, head: str) -> tuple[list[str], list[str]]:
    """Notes and errors of the reference files the branch changes, against the counter."""
    merge_base = git(root, "merge-base", base, head).strip()
    changed = sorted(
        path
        for path in git(root, "diff", "--name-only", "--no-renames", merge_base, head).splitlines()
        if is_reference(path, DIRECTORY)
    )
    if not changed:
        return [f"no reference file of {DIRECTORY} changed."], []
    base_text = show(root, merge_base, COUNTERS_FILE)
    old, _ = (
        read_counters(base_text, f"{COUNTERS_FILE} on the base branch") if base_text else ({}, [])
    )
    new, problems = read_counters(show(root, head, COUNTERS_FILE), COUNTERS_FILE)
    if COUNTER not in new:
        return [], problems
    before, after = old.get(COUNTER, 0), new[COUNTER]
    shown = ", ".join(changed[:5]) + (" ..." if len(changed) > 5 else "")
    if after == before + 1:
        return [
            f"reference files changed ({shown}) with {COUNTER} bumped from {before} to {after}: "
            "this needs CODEOWNER approval."
        ], []
    if package_major(show(root, head, "pyproject.toml")) == 0:
        return [
            f"reference files changed ({shown}) before 1.0.0: a change is only reported "
            f"(reference, §5.3); from 1.0.0 on it needs a bump of {COUNTER} by one."
        ], []
    return [], [
        f"reference files changed ({shown}) but {COUNTER} went from {before} to {after}: a "
        f"change of reference values bumps it by exactly one, to {before + 1}, in "
        f"{COUNTERS_FILE}, with CODEOWNER approval (reference, §5.3). If you did not mean to "
        "change reference values, restore these files from main and open an issue (AGENTS.md, "
        "golden rule 1)."
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", help="base branch or commit, e.g. origin/main (pull requests)")
    parser.add_argument("--head", default="HEAD", help="head commit (default: HEAD)")
    parser.add_argument("--root", type=Path, default=REPO, help="repository root")
    args = parser.parse_args(argv)

    notes, errors = check_files(args.root / DIRECTORY)
    if args.base is not None:
        more_notes, more_errors = check_change(args.root, args.base, args.head)
        notes += more_notes
        errors += more_errors
    for note in notes:
        print(f"check_reference_manifest: {note}")
    for error in errors:
        print(f"check_reference_manifest: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
