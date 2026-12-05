"""Check ``CHANGELOG.md``, the source of the release notes, and write the notes of a version.

``CHANGELOG.md`` holds one entry per released version, the newest first, below a header. An entry
is the level-2 heading that towncrier writes (``title_format`` and ``name`` of
``[tool.towncrier]`` in ``pyproject.toml``), then its text, up to the next entry or the end of
the file. Its text holds one counters line, the values of ``STATISTICS_REFERENCE`` and
``SYNTHESIS_REFERENCE`` (``src/estel/_reference.py``) that the version ships, which reference, §7.1
shows in the release notes::

    ## ESTEL 1.0.0 (2026-12-15)

    Reference counters: statistics 0, synthesis 0

    The text of the release, in Markdown, with headings of level 3 (###) and below.

The text of an entry, without its heading, is the text of the version's GitHub Release, word for
word (``.github/workflows/release.yml``). Everything before the first entry is the header of the
file. Lines inside fenced code blocks are neither headings nor counters lines.

    python tools/check_changelog.py                                    # check mode (make check)
    python tools/check_changelog.py --release 1.0.0 --notes-out notes.md          # on a tag v1.0.0
    python tools/check_changelog.py --release 1.0.0rc1 --lenient       # on a rehearsal by hand

**Check mode** checks the form: every level-2 heading is an entry heading with a valid
date; no version has two entries; every entry has exactly one counters line (a line starting
``Reference counters:``), well formed, since ``towncrier build`` does not write it. And
``project.version`` in ``pyproject.toml`` is never below the newest entry, the highest of their
versions, compared as ``tools/version_impact.py`` compares them (decision of the maintainer,
5 December 2026). It never compares the counters with
``src/estel/_reference.py``: a pull request that bumps a counter after a release leaves the
released entry as it is. A missing ``CHANGELOG.md`` passes, saying so.

**Release mode** (``--release VERSION``): the checks of form, and the entry of VERSION exists,
with the counters of ``src/estel/_reference.py``. This is the guarantee: the release workflow
runs it on the tag, before the draft release and before PyPI, and the release PR can run it by
hand. The tool then prints the entry's text, and writes it to ``--notes-out`` if given. With
``--lenient`` (the rehearsal, which creates no release) the problems of the entry are warnings,
and a pre-release with no entry of its own (``1.0.0rc1``) shows the entry of its release
(``1.0.0``); the errors of form still fail.

Standard library only: the release workflow runs it with the runner's ``python3``, before uv is
set up. It never imports estel: it reads the counters as ``tools/version_impact.py`` does.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from version_impact import COUNTERS_FILE, VERSION_FORM, project_version, read_counters, version_key

REPO = Path(__file__).resolve().parents[1]
CHANGELOG = "CHANGELOG.md"
PYPROJECT = "pyproject.toml"
# The heading towncrier writes: title_format "## {name} {version} ({project_date})", name ESTEL.
HEADING_RE = re.compile(r"## ESTEL (?P<version>\d+(?:\.\d+)*\S*) \((?P<date>\d{4}-\d{2}-\d{2})\)")
COUNTERS_START_RE = re.compile(r"reference counters\s*:", re.IGNORECASE)
COUNTERS_RE = re.compile(
    r"Reference counters: statistics (?P<statistics>\d+), synthesis (?P<synthesis>\d+)"
)
# The words of the counters line, and the names of the counters in src/estel/_reference.py.
COUNTERS = {"statistics": "STATISTICS_REFERENCE", "synthesis": "SYNTHESIS_REFERENCE"}
FENCE_RE = re.compile(r"(`{3,}|~{3,})")
RELEASE_RE = re.compile(r"\d+(?:\.\d+)*")  # the release part of a version: 1.0.0 of 1.0.0rc1


@dataclass
class Entry:
    """The entry of one version in ``CHANGELOG.md``."""

    version: str
    heading: str
    line: int  # the line number of its heading
    text: str  # its lines after the heading, without the blank lines at either end
    counters: dict[str, int] | None  # by name in _reference.py; None without a valid line


@dataclass
class Report:
    """What a run found: errors fail it, warnings do not; ``notes`` is the entry to publish."""

    entries: list[Entry] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: Entry | None = None
    fallback: str = ""  # with --lenient: why the notes are those of another version


def counters_line(counters: dict[str, int]) -> str:
    """The counters line of ``counters``, keyed by their names in ``_reference.py``."""
    values = ", ".join(f"{word} {counters[name]}" for word, name in COUNTERS.items())
    return f"Reference counters: {values}"


def _outside_fences(lines: list[str]) -> list[int]:
    """The indices of the lines outside fenced code blocks, the fence lines excluded."""
    indices = []
    fence = ""
    for index, line in enumerate(lines):
        stripped = line.strip()
        if fence:
            if stripped.startswith(fence) and not stripped.strip(fence[0]):
                fence = ""
        elif match := FENCE_RE.match(stripped):
            fence = match[1]
        else:
            indices.append(index)
    return indices


def _trim(lines: list[str]) -> str:
    """``lines`` without the blank lines at either end, as a text ending with a newline."""
    start, end = 0, len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return "".join(f"{line}\n" for line in lines[start:end])


def _is_date(text: str) -> bool:
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return True


def parse(text: str) -> tuple[list[Entry], list[str]]:
    """The entries of a ``CHANGELOG.md``, and the errors of form found in it."""
    lines = text.splitlines()
    outside = _outside_fences(lines)
    starts = [i for i in outside if lines[i].startswith("## ") or lines[i].rstrip() == "##"]
    entries: list[Entry] = []
    errors: list[str] = []
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        heading = lines[start].rstrip()
        match = HEADING_RE.fullmatch(heading)
        if match is None or not _is_date(match["date"]):
            errors.append(
                f"{CHANGELOG}:{start + 1}: `{heading}` is not an entry heading. Write "
                "`## ESTEL <version> (<YYYY-MM-DD>)`, for example `## ESTEL 1.0.0 (2026-12-15)`, "
                "as towncrier does; the header above the first entry has no level-2 heading."
            )
            continue
        version = match["version"]
        found = [
            i for i in outside if start < i < end and COUNTERS_START_RE.match(lines[i].strip())
        ]
        counters = None
        for i in found:
            values = COUNTERS_RE.fullmatch(lines[i].strip())
            if values is None:
                errors.append(
                    f"{CHANGELOG}:{i + 1}: `{lines[i].strip()}` is not a counters line. Write it "
                    "as `Reference counters: statistics <n>, synthesis <m>`, with the values of "
                    f"{COUNTERS_FILE} that {version} ships."
                )
            elif counters is None:
                counters = {name: int(values[word]) for word, name in COUNTERS.items()}
        if not found:
            errors.append(
                f"{CHANGELOG}:{start + 1}: the entry of {version} has no counters line "
                "(towncrier does not write it). Add the line `Reference counters: statistics <n>, "
                f"synthesis <m>` below its heading, with the values of {COUNTERS_FILE} that "
                f"{version} ships."
            )
        elif len(found) > 1:
            errors.append(
                f"{CHANGELOG}:{start + 1}: the entry of {version} has {len(found)} counters lines "
                f"(lines {', '.join(str(i + 1) for i in found)}). Keep one, with the values the "
                "version ships."
            )
        entries.append(Entry(version, heading, start + 1, _trim(lines[start + 1 : end]), counters))
    first: dict[str, Entry] = {}
    for entry in entries:
        if entry.version in first:
            errors.append(
                f"{CHANGELOG}:{entry.line}: a second entry of {entry.version} (the first is at "
                f"line {first[entry.version].line}). Merge them into one."
            )
        first.setdefault(entry.version, entry)
    return entries, errors


def counters_problem(entry: Entry | None, version: str, reference: dict[str, int]) -> str | None:
    """What keeps the entry of ``version`` from giving the counters ``reference``, if anything."""
    line = counters_line(reference)
    if entry is None:
        return (
            f"{CHANGELOG} has no entry for {version}. Add one below the header, above any earlier "
            f"entry: the heading `## ESTEL {version} (<YYYY-MM-DD>)`, the line `{line}`, then the "
            "text of the release notes."
        )
    where = f"{CHANGELOG}:{entry.line}"
    if entry.counters is not None and entry.counters != reference:  # None: an error of form
        values = ", ".join(f"{name} = {reference[name]}" for name in COUNTERS.values())
        return (
            f"{where}: the entry of {version} says `{counters_line(entry.counters)}`, but "
            f"{COUNTERS_FILE} has {values}. Write `{line}` in the entry: the counters the "
            "version ships."
        )
    return None


def version_problems(root: Path, entries: list[Entry]) -> list[str]:
    """What puts ``project.version`` of ``root/pyproject.toml`` below the newest of ``entries``,
    the highest of their versions, if anything: a version is never below one already released
    (reference, §7.1, "Releases"). Nothing to compare without a version or an entry."""
    path = root / PYPROJECT
    version = project_version(path.read_text(encoding="utf-8")) if path.exists() else None
    if version is None or not entries:
        return []
    keys = {name: version_key(name) for name in {version, *(entry.version for entry in entries)}}
    known = {name: key for name, key in keys.items() if key is not None}
    unknown = sorted(name for name in keys if name not in known)
    if unknown:
        return [
            f"{PYPROJECT}: project.version ({version}) cannot be compared with the entries of "
            f"{CHANGELOG}: {', '.join(unknown)} {'is' if len(unknown) == 1 else 'are'} not of the "
            f"form {VERSION_FORM}. Write every version in that form."
        ]
    newest = max(entries, key=lambda entry: known[entry.version])
    if known[version] >= known[newest.version]:
        return []
    return [
        f"{PYPROJECT}: project.version is {version}, below {newest.version}, the newest entry of "
        f"{CHANGELOG} (line {newest.line}): a version is never below one already released "
        f'(reference, §7.1, "Releases"). Set project.version back to {newest.version} or above, '
        "as on main: only a release PR changes it, to the version of the entry it adds."
    ]


def _reference(root: Path) -> tuple[dict[str, int], list[str]]:
    path = root / COUNTERS_FILE
    if not path.exists():
        return {}, [f"{COUNTERS_FILE} is missing. Restore it from main."]
    return read_counters(path.read_text(), COUNTERS_FILE)


def check(root: Path, release: str | None = None, *, lenient: bool = False) -> Report:
    """Check the form of ``root/CHANGELOG.md`` and, without ``release``, that ``project.version``
    is not below its newest entry; with ``release``, the entry of that version."""
    path = root / CHANGELOG
    report = Report(*parse(path.read_text(encoding="utf-8") if path.exists() else ""))
    if release is None:
        report.errors += version_problems(root, report.entries)
        return report  # the counters are compared on a release

    reference, problems = _reference(root)
    if problems:
        report.errors += problems
        return report
    first = {entry.version: entry for entry in reversed(report.entries)}
    entry = first.get(release)
    base = RELEASE_RE.match(release)
    if entry is None and lenient and base and base[0] != release and base[0] in first:
        entry = first[base[0]]
        report.fallback = (
            f"{CHANGELOG} has no entry for {release}: these are the notes of {base[0]}, which a "
            f"tag v{base[0]} would publish."
        )
    problem = counters_problem(entry, entry.version if entry else release, reference)
    if problem is not None:
        (report.warnings if lenient else report.errors).append(problem)
    if entry is not None and (lenient or problem is None):
        report.notes = entry
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO, help="repository root")
    parser.add_argument(
        "--release",
        metavar="VERSION",
        help=f"the entry of VERSION must exist, with the counters of {COUNTERS_FILE}; "
        "print its text, the release notes",
    )
    parser.add_argument(
        "--notes-out", type=Path, metavar="PATH", help="with --release: write the notes to PATH"
    )
    parser.add_argument(
        "--lenient",
        action="store_true",
        help="with --release: the problems of the entry are warnings (a rehearsal by hand)",
    )
    args = parser.parse_args(argv)
    if args.release is None and (args.notes_out is not None or args.lenient):
        parser.error("--notes-out and --lenient go with --release VERSION.")
    if args.release is None and not (args.root / CHANGELOG).exists():
        print(f"check_changelog: OK, no {CHANGELOG} yet: nothing to check.")
        return 0

    report = check(args.root, args.release, lenient=args.lenient)
    for warning in report.warnings:
        print(f"check_changelog: warning: {warning}", file=sys.stderr)
    for error in report.errors:
        print(f"check_changelog: {error}", file=sys.stderr)
    if report.errors:
        return 1
    count = f"{len(report.entries)} entr{'y' if len(report.entries) == 1 else 'ies'}"
    if args.release is None:
        print(f"check_changelog: OK, {CHANGELOG} is well formed ({count}).")
        return 0
    if report.notes is None:
        print(f"check_changelog: no release notes for {args.release} ({count}).")
        return 0
    if report.fallback:
        print(f"check_changelog: {report.fallback}")
    notes = report.notes
    where = f"`{notes.heading}`, {CHANGELOG}:{notes.line}"
    if args.notes_out is not None:
        args.notes_out.write_text(notes.text, encoding="utf-8")
        where += f"; written to {args.notes_out}"
    print(f"check_changelog: the release notes of {notes.version} ({where}):")
    print(notes.text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
