"""Check the checksums of the reference values, ``tests/reference/MANIFEST.sha256``, and of the
synthesis references, ``tests/reference/synthesis/MANIFEST.sha256`` (reference, §5.3; task T8.1;
card W2).

The reference values (``tests/reference/*.npz``) are written by a maintainer with
``tools/make_reference.py``, which writes the manifest too: one line per reference file,
``<sha256>  <name>``, sorted by name, the format of ``sha256sum``. A reference file is every file
of ``tests/reference/`` but its code and context files (``*.py``, ``*.md``;
``version_impact.is_reference``). The synthesis references (``tests/reference/synthesis/*.npz``)
have a manifest of their own, in their directory, and their own counter: each directory of
``version_impact.COUNTERS`` is checked alike, on the files it holds directly.

Always (``make check-tools``): every file a manifest lists exists with its checksum, and no
reference file is missing from it. Before the first references of a directory are written
there is no manifest, and the check passes, saying so; reference files without a manifest fail.

With ``--base`` (CI, on a pull request): the reference files the branch changes are listed, and
the change fails unless the branch increases the counter of their directory by exactly one
(``STATISTICS_REFERENCE``, or ``SYNTHESIS_REFERENCE`` for the synthesis references), in
``src/estel/_reference.py``, with CODEOWNER approval (reference, §5.3 and §7.2), whatever
``project.version`` the branch declares (decision of the maintainer, 5 December 2026); before
1.0.0 it was only reported. ``STATISTICS_REFERENCE`` is 0 at 1.0.0 (decision of the maintainer,
3 December 2026), so it cannot tell the freeze. The counters are read as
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

from version_impact import COUNTERS, COUNTERS_FILE, git, is_reference, read_counters, show

REPO = Path(__file__).resolve().parents[1]
COUNTER = "STATISTICS_REFERENCE"
DIRECTORY = COUNTERS[COUNTER]
"""The directory of the reference values, ``tests/reference/``: the default of the functions
below, which take the repository path of the directory they check (``name``)."""
MANIFEST = "MANIFEST.sha256"
LINE_RE = re.compile(r"^(?P<sha>[0-9a-f]{64})  (?P<name>[^/\s][^/]*)$")
GENERATE = (
    "a maintainer generates the reference values with python tools/make_reference.py, which "
    "writes the manifest too, and the synthesis references with their cases named, python "
    "tools/make_reference.py synthesis_2d synthesis_healpix (tests/reference/AGENTS.md); an "
    "agent never writes them"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference_files(directory: Path, name: str = DIRECTORY) -> list[str]:
    """The names of the reference files that ``directory`` holds directly, sorted: its manifest
    and hidden files (``.DS_Store``, which git ignores) left out. ``name`` is the repository
    path of the directory, which says what a reference file of it is (``is_reference``)."""
    if not directory.is_dir():
        return []
    return sorted(
        path.name
        for path in directory.iterdir()
        if path.is_file()
        and path.name != MANIFEST
        and not path.name.startswith(".")
        and is_reference(f"{name}{path.name}", name)
    )


def manifest_text(directory: Path, name: str = DIRECTORY) -> str:
    """The manifest of the reference files of ``directory``, as ``make_reference.py`` writes
    it: one line ``<sha256>  <name>`` per file, sorted by name."""
    return "".join(
        f"{sha256(directory / file)}  {file}\n" for file in reference_files(directory, name)
    )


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


def check_files(directory: Path, name: str = DIRECTORY) -> tuple[list[str], list[str]]:
    """Notes and errors of the manifest against the files of ``directory``, whose repository
    path is ``name``."""
    present = reference_files(directory, name)
    manifest = directory / MANIFEST
    if not manifest.is_file():
        if present:
            return [], [
                f"{name} holds reference files ({', '.join(present)}) but no {MANIFEST}: "
                f"{GENERATE}. If you added them, remove them."
            ]
        return [
            f"no {name}{MANIFEST} yet: no reference value is frozen, nothing to check ({GENERATE})."
        ], []
    entries, errors = read_manifest(manifest.read_text())
    for file, expected in sorted(entries.items()):
        path = directory / file
        if not path.is_file():
            errors.append(
                f"{name}{MANIFEST} lists {file}, which does not exist: restore it from main; "
                f"{GENERATE}."
            )
        elif sha256(path) != expected:
            errors.append(
                f"{name}{file} does not match its checksum in {MANIFEST}: it was changed "
                f"outside tools/make_reference.py. Restore it from main; {GENERATE}."
            )
    for file in present:
        if file not in entries:
            errors.append(
                f"{name}{file} is not listed in {MANIFEST}: {GENERATE}. If you added it, remove it."
            )
    notes = [] if errors else [f"{len(entries)} reference files match {name}{MANIFEST}."]
    return notes, errors


def check_change(
    root: Path, base: str, head: str, counter: str = COUNTER
) -> tuple[list[str], list[str]]:
    """Notes and errors of the reference files of ``counter`` the branch changes, against that
    counter."""
    directory = COUNTERS[counter]
    merge_base = git(root, "merge-base", base, head).strip()
    changed = sorted(
        path
        for path in git(root, "diff", "--name-only", "--no-renames", merge_base, head).splitlines()
        if is_reference(path, directory)
    )
    if not changed:
        return [f"no reference file of {directory} changed."], []
    base_text = show(root, merge_base, COUNTERS_FILE)
    old, _ = (
        read_counters(base_text, f"{COUNTERS_FILE} on the base branch") if base_text else ({}, [])
    )
    new, problems = read_counters(show(root, head, COUNTERS_FILE), COUNTERS_FILE)
    if counter not in new:
        return [], problems
    before, after = old.get(counter, 0), new[counter]
    shown = ", ".join(changed[:5]) + (" ..." if len(changed) > 5 else "")
    if after == before + 1:
        return [
            f"reference files changed ({shown}) with {counter} bumped from {before} to {after}: "
            "this needs CODEOWNER approval."
        ], []
    return [], [  # whatever project.version the branch declares
        f"reference files changed ({shown}) but {counter} went from {before} to {after}: a "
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

    notes: list[str] = []
    errors: list[str] = []
    for counter, directory in COUNTERS.items():
        more_notes, more_errors = check_files(args.root / directory, directory)
        notes += more_notes
        errors += more_errors
        if args.base is not None:
            more_notes, more_errors = check_change(args.root, args.base, args.head, counter)
            notes += more_notes
            errors += more_errors
    for note in notes:
        print(f"check_reference_manifest: {note}")
    for error in errors:
        print(f"check_reference_manifest: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
