"""Check that every identifier of the lists of the specification that is cited exists (issue #107).

The families checked, and the list that defines each, by a table row that starts with it:

* the open points ``OP-n``: the tables of ``docs/maths.md``;
* the register ``LFn`` and ``Wn``: the cards of ``docs/register/``, one file ``<ID>.md`` per
  entry (``tools/register.py`` checks that each card's ``id`` is its file name);
* the risks ``Fn``: the reference, §11 (``docs/reference/11_risks.md``), by a row of the table
  of the open risks (§11.1) or a bold item ``- **Fn, …`` of the list of the risks closed with
  1.0.0 (§11.2); and the archived table (transfer document, Part IV, §21), each of whose risks
  keeps its entry in the reference, since a risk keeps its identifier for good (reference, §11;
  ``CONTINUED``);
* the tasks ``Tn.m``: the table of the transfer document, Part II, §15.2
  (``docs/transfer/part2.md``), which stays in the archive;
* the remarks ``R-Xnn`` of the review of 16 November 2026, the old open points ``Gn`` and the
  old points to settle ``Qn`` (the former Part IV, §23, retired on 19 November 2026: transfer
  document, Part IV, §22, row "Steps and the register"): no list; only the decision logs.

The decision logs, with the same columns: the archived log (transfer document, Part IV, §22),
that of the reference (``docs/reference/decisions.md``) and that of the register
(``docs/register/decisions.md``).

The rule. A cited identifier is accepted if its list has a row (or a card) for it, or if the
column "ID" of a row of a decision log names it: that is where a closed, done or retired item
lives. So removing an item from its list without its row in a log fails. Moreover:

* an identifier is defined once: two rows with the same identifier in a list fail;
* each identifier of an archived list keeps its entry in the list of the reference that
  continues it (``CONTINUED``), so that removing a risk from the reference fails although the
  archive still defines it;
* a remark ``R-…`` with no row in the log is accepted only if an issue keeps it
  (``KEPT_IN_ISSUES``).

Citations are searched in every Markdown file tracked by git (``git ls-files``), except those
under ``changes/`` (history), and in the Python files of ``src/``, ``tests/``, ``tools/`` and
``bench/`` (comments and docstrings cite identifiers too). Two decision logs are not searched
(``UNSEARCHED_LOGS``): the block of the archived log, from its heading to the next ``## ``
heading, and the whole of ``docs/register/decisions.md``; their rows tell the history and may
name retired identifiers. The log of the reference is searched like any other file, as it was
before this tool read it as a log: an exemption is not widened without a maintainer.

Not checked, because the same letters mean other things: S1 to S18, C1 to C23, A1 to A12 and
R3 to R13 of the archived decision log (S1 to S4 are also the statistics; A, B, C, D, E and X with a
number are also the review rules of ``docs/agents/review_rules.md``); and the ``M-``
identifiers, which ``tools/check_maths_ids.py`` checks.

**Back-citations** (golden rule 16; finding P2A-12 of the final review of step 1). An open point
whose row sends it to a card must be cited back by that card, so that whoever implements the card
sees the point: for each row of the open points not ``closed``, each card ``LFn`` named in its
columns "Proposal" or "Status" (``later (LFn)``, ``reproduce; LFn``, ...) must name the open point
in ``docs/register/LFn.md``. The column "Point" describes the point and is not read. A card
retired into a decision log is an error (the point goes to the card that took it over); a card
neither in the register nor in a log is reported by the rule above. ``NOT_CITED_BACK_YET`` lists,
dated, the pairs that the cards do not cite yet; the owner of the register adds the citations
and removes the pairs, and a pair whose card now cites its point, or that no row sends any more,
is an error until it is removed.

The tool reads text only (and runs ``git ls-files``), uses the standard library only, and never
imports estel.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class IdList:
    """A table of the specification whose rows define identifiers, or a directory of cards."""

    name: str  # as the messages name it
    file: str  # a file, or the directory of the cards
    heading: str | None  # the heading of its section, or None for the whole file
    # What defines an identifier: a "row" of the table, a "card" <ID>.md, or an "entry": a row,
    # or a bold item of a list, ``- **<ID>, …`` (the risks closed with 1.0.0, reference, §11.2).
    entry: str = "row"


OPEN_POINTS = IdList("the open points of docs/maths.md", "docs/maths.md", None)
REGISTER = IdList("the register (docs/register/)", "docs/register", None, entry="card")
RISKS = IdList("the risks (reference, §11)", "docs/reference/11_risks.md", "## 11. ", "entry")
ARCHIVED_RISKS = IdList(
    "the archived risks (transfer document, Part IV, §21)", "docs/transfer/part4.md", "## 21. "
)
TASKS = IdList(
    "the tasks (transfer document, Part II, §15.2)", "docs/transfer/part2.md", "### 15.2 "
)
LISTS = (OPEN_POINTS, REGISTER, RISKS, ARCHIVED_RISKS, TASKS)
# A list of the archive, the list of the reference that continues it, and where an identifier
# goes there: each identifier of the first keeps its entry in the second ("Each risk keeps its
# identifier Fn for good", reference, §11).
CONTINUED = (
    (ARCHIVED_RISKS, RISKS, "a row of §11.1 while it is open, an item of §11.2 once it is closed"),
)

ARCHIVED_LOG = IdList(
    "the archived decision log (transfer document, Part IV, §22)",
    "docs/transfer/part4.md",
    "## 22. ",
)
REFERENCE_LOG = IdList("the decision log of the reference", "docs/reference/decisions.md", None)
REGISTER_LOG = IdList("the decision log of the register", "docs/register/decisions.md", None)
DECISION_LOGS = (ARCHIVED_LOG, REFERENCE_LOG, REGISTER_LOG)
UNSEARCHED_LOGS = (ARCHIVED_LOG, REGISTER_LOG)
LOGS_NAME = (
    "the decision logs (transfer document, Part IV, §22; docs/reference/decisions.md; "
    "docs/register/decisions.md)"
)


@dataclass(frozen=True)
class Family:
    """Identifiers written alike, defined in its lists (or only in the decision logs)."""

    name: str
    pattern: re.Pattern[str]
    defined_in: tuple[IdList, ...]  # the first names the family in the messages


# The look-behinds keep the letters inside other identifiers out: the W of the maths ID M-W1,
# the F of LF12, the letter after "R-" in a remark; and, for the tasks, a T inside a word or
# after a dot.
FAMILIES = (
    Family("open point", re.compile(r"\bOP-\d+\b"), (OPEN_POINTS,)),
    Family("later feature", re.compile(r"\bLF\d+\b"), (REGISTER,)),
    Family("deferred work", re.compile(r"(?<![\w-])W[1-9]\b"), (REGISTER,)),
    Family("risk", re.compile(r"(?<![\w-])F\d+\b"), (RISKS, ARCHIVED_RISKS)),
    Family("task", re.compile(r"(?<![\w.])T\d+\.\d+\b"), (TASKS,)),
    Family("remark of the review of 16 November 2026", re.compile(r"\bR-[A-Z]\d+\b"), ()),
    Family("old open point", re.compile(r"(?<![\w-])G\d+\b"), ()),
    Family("old point to settle", re.compile(r"(?<![\w-])Q\d+\b"), ()),
)


def _remarks(prefix: str, first: int, last: int) -> tuple[str, ...]:
    return tuple(f"R-{prefix}{n:02d}" for n in range(first, last + 1))


# The remarks of the review of 16 November 2026 that have no row in the decision log because an
# issue keeps them, word for word, with that issue. Only a maintainer changes these sets.
KEPT_IN_ISSUES: dict[str, tuple[str, ...]] = {
    "#71": _remarks("N", 1, 18),  # notation
    "#72": _remarks("V", 1, 10),  # vocabulary of the code
    "#73": ("R-S03", "R-S04", "R-S05", "R-S06", "R-S09"),  # structure of the specification
}
KEPT = {remark: issue for issue, remarks in KEPT_IN_ISSUES.items() for remark in remarks}

# The open points that their rows send to a card the card does not cite yet: (open point, card).
# 30 November 2026, when the check was added (finding P2A-12 of the final review of step 1): the
# cards are the register owner's (golden rule 16), who adds the citations and removes each pair
# here. A new pair is never added: cite the point in the card instead. Empty since the same day,
# when the cards cited back the twelve pairs listed at first.
NOT_CITED_BACK_YET: frozenset[tuple[str, str]] = frozenset()

ROW_RE = re.compile(r"^\|\s*([^|]*?)\s*\|")
ITEM_RE = re.compile(r"^[-*]\s+\*\*([^\s,:*]+)")
NOT_SEARCHED = ("changes/",)
PYTHON_DIRS = ("src", "tests", "tools", "bench")


class ListNotFoundError(Exception):
    """A list of the specification is not where the tool looks for it."""


class NotACheckoutError(Exception):
    """The root is not a git checkout, so its Markdown files cannot be listed."""


def _section(root: Path, idlist: IdList) -> Iterator[tuple[int, str]]:
    """The numbered lines of ``idlist``'s section (all of its file when it has no heading)."""
    path = root / idlist.file
    if not path.exists():
        raise ListNotFoundError(f"{idlist.file} is missing: it holds {idlist.name}.")
    lines = list(enumerate(path.read_text().splitlines(), 1))
    if idlist.heading is None:
        yield from lines
        return
    level = idlist.heading.split(" ", 1)[0]
    start = next((i for i, (_, line) in enumerate(lines) if line.startswith(idlist.heading)), None)
    if start is None:
        raise ListNotFoundError(
            f"{idlist.file} has no heading starting with {idlist.heading!r}, the section of "
            f"{idlist.name}: if the list moved, update its place in tools/check_identifiers.py."
        )
    for number, line in lines[start + 1 :]:
        heading = line.split(" ", 1)[0]
        if heading and set(heading) == {"#"} and len(heading) <= len(level):
            return
        yield number, line


@dataclass
class Definitions:
    rows: dict[str, tuple[str, int]]  # identifier -> (file, line) of its row in its list
    logged: set[str]  # the identifiers of the column "ID" of the decision logs
    errors: list[str]


def _cards(root: Path, idlist: IdList, families: list[Family]) -> dict[str, tuple[str, int]]:
    """The identifiers of a directory of cards: the names of its files ``<ID>.md``."""
    directory = root / idlist.file
    if not directory.is_dir():
        raise ListNotFoundError(f"{idlist.file}/ is missing: it holds {idlist.name}.")
    return {
        path.stem: (f"{idlist.file}/{path.name}", 1)
        for path in sorted(directory.glob("*.md"))
        if any(f.pattern.fullmatch(path.stem) for f in families)
    }


def _defined(line: str, idlist: IdList, families: list[Family]) -> str | None:
    """The identifier that ``line`` defines in ``idlist``: a row, or for an "entry" a bold item."""
    match = ROW_RE.match(line)
    if match is None and idlist.entry == "entry":
        match = ITEM_RE.match(line)
    if match is None or not any(f.pattern.fullmatch(match.group(1)) for f in families):
        return None
    return match.group(1)


def definitions(root: Path) -> Definitions:
    rows: dict[str, tuple[str, int]] = {}
    errors = []
    found: dict[IdList, dict[str, int]] = {}  # each list of rows: identifier -> its line
    for idlist in LISTS:
        families = [f for f in FAMILIES if idlist in f.defined_in]
        if idlist.entry == "card":
            rows.update(_cards(root, idlist, families))
            continue
        own = found[idlist] = {}
        for number, line in _section(root, idlist):
            ident = _defined(line, idlist, families)
            if ident is None:
                continue
            if ident in own:
                errors.append(
                    f"{idlist.file}:{number} defines {ident} again in {idlist.name}, already "
                    f"defined at line {own[ident]}: an identifier is defined once; give one of "
                    "the two a new identifier, or merge them."
                )
            else:
                own[ident] = number
                rows.setdefault(ident, (idlist.file, number))
    for archived, current, where in CONTINUED:
        for ident, number in found[archived].items():
            if ident not in found[current]:
                errors.append(
                    f"{archived.file}:{number} defines {ident} in {archived.name}, but "
                    f"{current.file} has no entry for it in {current.name}: an identifier keeps "
                    f"its entry for good. Give {ident} its entry there ({where}); "
                    f"{current.file} is protected: ask a maintainer."
                )
    return Definitions(rows, _logged(root), errors)


def _logged(root: Path) -> set[str]:
    logged: set[str] = set()
    for log in DECISION_LOGS:
        column = None
        for _, line in _section(root, log):
            if not line.startswith("|"):
                continue
            cells = _cells(line)
            if column is None:
                if "ID" not in cells:
                    raise ListNotFoundError(
                        f"{log.file}: the first row of {log.name} has no column "
                        '"ID": if the log changed form, update _logged in '
                        "tools/check_identifiers.py."
                    )
                column = cells.index("ID")
            elif len(cells) > column:
                logged.update(ident.strip() for ident in cells[column].split(","))
    return logged


def _cited_files(root: Path) -> list[Path]:
    """The Markdown files tracked by git, outside ``NOT_SEARCHED``, and the Python files."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.md"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if listed.returncode != 0:
        raise NotACheckoutError(
            f"`git ls-files` failed in {root}: {listed.stderr.strip()} Run the tool on a git "
            "checkout (--root), with git installed."
        )
    markdown = {
        root / rel for rel in listed.stdout.split("\0") if rel and not rel.startswith(NOT_SEARCHED)
    }
    python = {path for d in PYTHON_DIRS for path in root.glob(f"{d}/**/*.py")}
    return sorted(path for path in markdown | python if path.is_file())


def citations(root: Path, files: list[Path]) -> Iterator[tuple[str, Family, str]]:
    """Every identifier cited in ``files``: (file:line, family, identifier), the logs left out."""
    logs = {log.file: log.heading for log in UNSEARCHED_LOGS}
    for path in files:
        rel = path.relative_to(root).as_posix()
        if rel in logs and logs[rel] is None:
            continue  # the whole file is a log
        heading = logs.get(rel)
        in_log = False
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if heading is not None and line.startswith("## "):
                in_log = line.startswith(heading)
            if in_log:
                continue
            for family in FAMILIES:
                for match in family.pattern.finditer(line):
                    yield f"{rel}:{number}", family, match.group()


def _problem(where: str, family: Family, ident: str) -> str:
    log = LOGS_NAME
    if family.defined_in:
        idlist = family.defined_in[0]
        return (
            f"{where} cites {ident}, which has no {idlist.entry} in {idlist.name} and no row "
            f"in {log}: add its {idlist.entry}, or a row to a log if it is closed."
        )
    if ident.startswith("R-"):
        return (
            f"{where} cites {ident}, a remark of the review of 16 November 2026 with no row in "
            f"{log}, and not one of the remarks kept in issues "
            f"{', '.join(KEPT_IN_ISSUES)} (KEPT_IN_ISSUES, tools/check_identifiers.py): add its "
            "row to the log, or cite the issue that keeps it instead of the identifier."
        )
    return (
        f"{where} cites {ident}, an {family.name} with no row in {log}: cite the current "
        "identifier of its point instead, or add its row to the log."
    )


OPEN_POINT_RE = next(f.pattern for f in FAMILIES if OPEN_POINTS in f.defined_in)
CARD_RES = tuple(f.pattern for f in FAMILIES if REGISTER in f.defined_in)
CELL_RE = re.compile(r"(?<!\\)\|")  # a separator of cells, not an escaped pipe inside a cell


def _cells(line: str) -> list[str]:
    """The cells of a row of a Markdown table, an escaped pipe ``\\|`` kept inside its cell."""
    return [cell.strip() for cell in CELL_RE.split(line.strip().strip("|"))]


def sent_to_cards(root: Path) -> list[tuple[str, str, str]]:
    """Each (``docs/maths.md:line``, open point, card) where a row of the open points that is not
    closed names the card in its column "Proposal" or "Status". Raises ``ListNotFoundError`` for
    a row of an open point in a table without these two columns."""
    sent: list[tuple[str, str, str]] = []
    columns: dict[str, int] | None = None
    for number, line in _section(root, OPEN_POINTS):
        if not line.startswith("|"):
            columns = None
            continue
        cells = _cells(line)
        if {"Proposal", "Status"} <= set(cells):
            columns = {name: i for i, name in enumerate(cells)}
            continue
        if not OPEN_POINT_RE.fullmatch(cells[0]):
            continue
        if columns is None or len(cells) <= max(columns.values()):
            raise ListNotFoundError(
                f"{OPEN_POINTS.file}:{number}: the row of {cells[0]} is not in a table with the "
                'columns "Proposal" and "Status", or lacks cells: if the tables of the open '
                "points changed form, update sent_to_cards in tools/check_identifiers.py."
            )
        if cells[columns["Status"]] == "closed":
            continue
        named = f"{cells[columns['Proposal']]} {cells[columns['Status']]}"
        cards = [match.group() for pattern in CARD_RES for match in pattern.finditer(named)]
        sent.extend((f"{OPEN_POINTS.file}:{number}", cells[0], c) for c in dict.fromkeys(cards))
    return sent


def back_citations(
    root: Path, logged: set[str], not_cited_yet: frozenset[tuple[str, str]] = NOT_CITED_BACK_YET
) -> tuple[list[str], int]:
    """The errors of the back-citations, and the number of pairs checked. ``logged``: the
    identifiers of the decision logs, where a retired card lives."""
    errors = []
    sent = sent_to_cards(root)
    named = {(point, card) for _, point, card in sent}
    for where, point, card in sent:
        path = root / REGISTER.file / f"{card}.md"
        if not path.is_file():
            if card in logged:
                errors.append(
                    f"{where}: the row of {point} sends it to {card}, a card retired into a "
                    f"decision log: the point goes to the card that took {card} over. Ask a "
                    f"maintainer to name that card in the row ({OPEN_POINTS.file} is protected)."
                )
            continue  # a card neither in the register nor in a log: reported by the citations
        cited = re.search(rf"(?<![\w-]){point}(?![\w-])", path.read_text()) is not None
        if cited and (point, card) in not_cited_yet:
            errors.append(
                f"{REGISTER.file}/{card}.md now cites {point}: remove ({point!r}, {card!r}) from "
                "NOT_CITED_BACK_YET in tools/check_identifiers.py."
            )
        elif not cited and (point, card) not in not_cited_yet:
            errors.append(
                f"{where}: the row of {point} sends it to {card} (column Proposal or Status), but "
                f"{REGISTER.file}/{card}.md does not cite {point}: name {point} in the card, so "
                f"that whoever implements {card} sees the point (a card is changed by its owner "
                "or its task, AGENTS.md golden rule 16: ask for it). If the point does not go to "
                f"{card}, ask a maintainer to change its row ({OPEN_POINTS.file} is protected)."
            )
    for point, card in sorted(not_cited_yet - named):
        errors.append(
            f"no row of {OPEN_POINTS.file} sends {point} to {card} any more: remove "
            f"({point!r}, {card!r}) from NOT_CITED_BACK_YET in tools/check_identifiers.py."
        )
    return errors, len(named)


@dataclass
class Report:
    errors: list[str]
    files: int = 0
    citations: int = 0
    in_lists: int = 0
    in_log: int = 0
    in_issues: int = 0
    sent_to_cards: int = 0


def check(root: Path, not_cited_yet: frozenset[tuple[str, str]] = NOT_CITED_BACK_YET) -> Report:
    try:
        defs = definitions(root)
        files = _cited_files(root)
    except (ListNotFoundError, NotACheckoutError) as error:
        return Report([str(error)])
    report = Report(list(defs.errors), files=len(files))
    resolved: dict[str, str] = {}
    for where, family, ident in citations(root, files):
        report.citations += 1
        if family.defined_in and ident in defs.rows:
            resolved[ident] = "list"
        elif ident in defs.logged:
            resolved[ident] = "log"
        elif ident in KEPT:
            resolved[ident] = "issue"
        else:
            report.errors.append(_problem(where, family, ident))
    report.in_lists = sum(kind == "list" for kind in resolved.values())
    report.in_log = sum(kind == "log" for kind in resolved.values())
    report.in_issues = sum(kind == "issue" for kind in resolved.values())
    try:
        errors, report.sent_to_cards = back_citations(root, defs.logged, not_cited_yet)
    except ListNotFoundError as error:
        errors = [str(error)]
    report.errors.extend(errors)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO, help="repository root")
    args = parser.parse_args(argv)
    report = check(args.root)
    for error in report.errors:
        print(f"check_identifiers: {error}", file=sys.stderr)
    if not report.errors:
        identifiers = report.in_lists + report.in_log + report.in_issues
        print(
            f"check_identifiers: OK, {report.citations} citations of {identifiers} identifiers "
            f"in {report.files} files: {report.in_lists} defined in their lists, "
            f"{report.in_log} in the decision logs, {report.in_issues} kept in issues; "
            f"{report.sent_to_cards} pairs of an open point and the card its row sends it to, "
            f"each cited back by the card or listed in NOT_CITED_BACK_YET "
            f"({len(NOT_CITED_BACK_YET)})."
        )
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
