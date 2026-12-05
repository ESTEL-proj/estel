"""Check that the description of a pull request fills the sections CI requires (issue #342).

Golden rules 9 and 17 of ``AGENTS.md`` ask every pull request to give, in its description, the
summary of ``make check`` with the commit it ran on, and each finding of its independent review
with what was done. ``.github/PULL_REQUEST_TEMPLATE.md`` gives the sections of a description;
this tool fails when one of these two is missing or empty (reference, §7.3):

* ``make check``: the summary of ``make check`` (or of ``make check-tools``, when
  ``tools/ci_scope.py`` prints ``tests=false``) and the commit it ran on;
* ``Independent review``: each finding of the reviewer and what was done.

A section starts at a Markdown heading (``#`` to ``######``, outside fenced code blocks and
HTML comments) whose text, without code or emphasis marks and ignoring case, is the section's
name, or begins with it followed by a character that is neither a letter nor a digit:
``## make check``, ``## `make check` ``, ``## Independent review (round 2)``. It runs to the
next heading of the same or a higher level. It is empty when it holds nothing but blank lines,
HTML comments (the guidance of the template), the fences of code blocks and deeper headings.
Whether the review is good is not checked (card W10).

HTML comments are read as GitHub shows them (CommonMark): a comment that starts a line (after at
most three spaces) runs to the line holding ``-->``, or to the end of the description; within a
line, ``<!-- … -->`` is a comment, and a ``<!--`` never closed on its line is text; inside a
fenced code block, nothing is a comment.

Pull requests opened by Dependabot are not checked: Dependabot writes their description.

Standard library only: CI runs it with the runner's Python, without installing the environment.
The workflow ``.github/workflows/pr-description.yml`` (the check ``PR description``) passes the
description and its author through the environment variables ``PR_BODY`` and ``PR_AUTHOR``,
never through ``${{ }}`` inside ``run:``::

    python3 tools/check_pr_description.py

Before opening a pull request, its author can check the file of its description::

    python tools/check_pr_description.py --body-file description.md
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

TEMPLATE = ".github/PULL_REQUEST_TEMPLATE.md"
DEPENDABOT = "dependabot[bot]"
COMMENT_BLOCK_RE = re.compile(r"^ {0,3}<!--")
COMMENT_RE = re.compile(r"<!--.*?-->")
COMMENT_END = "-->"
HEADING_RE = re.compile(r"^ {0,3}(?P<marks>#{1,6})(?:[ \t]+(?P<text>.*?))?(?:[ \t]+#+)?[ \t]*$")
# A backtick fence has no backtick after it on its line: ```make check``` is a code span.
FENCE_RE = re.compile(r"^ {0,3}(?P<fence>`{3,}(?=[^`]*$)|~{3,})")
CLOSING_FENCE_RE = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})[ \t]*$")
MARKS_RE = re.compile(r"[`*_]")
AGAIN = (
    "Edit the description: this check runs again on the edit, without a new push. "
    "Locally: python tools/check_pr_description.py --body-file <file>."
)


@dataclass(frozen=True)
class Section:
    """A section the description must fill: its name, what it holds, and the rule asking it."""

    name: str
    holds: str
    rule: str


SECTIONS = (
    Section(
        "make check",
        "the summary that `make check` printed (or `make check-tools`, when "
        "`python tools/ci_scope.py --base origin/main` prints tests=false) and the commit it "
        "ran on",
        "AGENTS.md, golden rule 9",
    ),
    Section(
        "Independent review",
        "each finding of the independent reviewer and what was done",
        "AGENTS.md, golden rule 17",
    ),
)


@dataclass(frozen=True)
class Line:
    """One line of a description: its heading level (0 for other lines) and its text."""

    level: int
    text: str
    fence: bool = False  # the opening or closing fence of a code block


def _closes(raw: str, fence: str) -> bool:
    """Whether ``raw`` closes the code block opened by ``fence``."""
    closing = CLOSING_FENCE_RE.match(raw)
    if closing is None:
        return False
    marks = closing["fence"]
    return marks[0] == fence[0] and len(marks) >= len(fence)


def parse(body: str) -> list[Line]:
    """The lines of ``body`` without its HTML comments; a fenced code block holds no heading."""
    lines = []
    fence = ""  # inside a code block: its opening fence
    comment = False  # inside an HTML comment that started a line
    for raw in body.splitlines():
        if fence:
            closed = _closes(raw, fence)
            fence = "" if closed else fence
            lines.append(Line(0, raw, fence=closed))
            continue
        if comment:
            end = raw.find(COMMENT_END)
            if end < 0:
                continue
            comment = False
            raw = raw[end + len(COMMENT_END) :]
        elif COMMENT_BLOCK_RE.match(raw) and COMMENT_END not in raw.split("<!--", 1)[1]:
            comment = True
            continue
        raw = COMMENT_RE.sub("", raw)
        opening = FENCE_RE.match(raw)
        if opening:
            fence = opening["fence"]
            lines.append(Line(0, raw, fence=True))
            continue
        heading = HEADING_RE.match(raw)
        if heading:
            lines.append(Line(len(heading["marks"]), heading["text"] or ""))
        else:
            lines.append(Line(0, raw))
    return lines


def names(text: str, name: str) -> bool:
    """Whether the heading text ``text`` names the section ``name``."""
    text = MARKS_RE.sub("", text).strip().casefold()
    name = name.casefold()
    return text == name or (text.startswith(name) and not text[len(name)].isalnum())


def filled(lines: list[Line], start: int) -> bool:
    """Whether the section whose heading is ``lines[start]`` holds any text but headings."""
    level = lines[start].level
    for line in lines[start + 1 :]:
        if 0 < line.level <= level:
            return False
        if line.text.strip() and not line.level and not line.fence:
            return True
    return False


def problems(body: str) -> list[str]:
    """What the description ``body`` lacks: one message per section missing or empty."""
    lines = parse(body)
    errors = []
    for section in SECTIONS:
        starts = [
            i for i, line in enumerate(lines) if line.level and names(line.text, section.name)
        ]
        if not starts:
            errors.append(
                f'The description has no section "{section.name}". Add the heading '
                f'"## {section.name}" of {TEMPLATE}, and under it {section.holds} '
                f"({section.rule}). {AGAIN}"
            )
        elif not any(filled(lines, start) for start in starts):
            errors.append(
                f'The section "{section.name}" of the description is empty: neither an HTML '
                "comment nor a sub-heading counts, and a `<!--` that starts a line without its "
                f"`-->` hides everything after it. Write under its heading {section.holds} "
                f"({section.rule}). {AGAIN}"
            )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--body-file",
        type=Path,
        help="the description, in a file (default: the environment variable PR_BODY)",
    )
    args = parser.parse_args(argv)
    if os.environ.get("PR_AUTHOR") == DEPENDABOT:
        print("check_pr_description: a pull request opened by Dependabot: not checked.")
        return 0
    if args.body_file is not None:
        try:
            body = args.body_file.read_text()
        except OSError as failure:
            parser.error(
                f"cannot read {args.body_file} ({failure.strerror}): pass the path of a file "
                "that holds the description."
            )
    elif "PR_BODY" in os.environ:
        body = os.environ["PR_BODY"]
    else:
        parser.error(
            "no description: pass --body-file <file>, or set the environment variable PR_BODY "
            "(as .github/workflows/pr-description.yml does)."
        )
    errors = problems(body)
    # In GitHub Actions, each error is an annotation, shown on the checks page of the PR.
    actions = os.environ.get("GITHUB_ACTIONS") == "true"
    for error in errors:
        if actions:
            print(f"::error title=PR description::{error}")
        else:
            print(f"check_pr_description: {error}", file=sys.stderr)
    if not errors:
        print(
            "check_pr_description: OK, the sections "
            + " and ".join(f'"{section.name}"' for section in SECTIONS)
            + " are filled."
        )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
