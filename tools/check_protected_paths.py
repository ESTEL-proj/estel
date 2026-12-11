"""Say which protected paths a pull request touches (reference, §5.3; issue #366).

The list of protected paths is ``.github/CODEOWNERS`` as it is on the base (``git show
<base>:.github/CODEOWNERS``), never the working tree's, so that a pull request cannot shorten the
list it is checked against. An entry is a pattern of that file, as written there. The files the
pull request changes are those of ``git diff --no-renames`` between the merge base of ``--base``
and ``HEAD`` (a file renamed counts under its old name and its new one). An entry is touched when
one of them matches it, as GitHub matches the forms the file uses:

* ``dir/**``: everything under the directory ``dir`` (anchored at the root);
* a path with a slash, ``docs/maths.md``: that path from the root, or everything under it;
* a bare name, ``AGENTS.md``: a file or directory of that name at any depth;
* a leading slash, ``/Makefile``: that name at the root only.

Any other form (a ``*`` elsewhere, ``?``, ``[``, a trailing ``/``) fails: extend this tool first.
A file may touch two entries (``docs/reference/AGENTS.md`` would touch ``docs/reference/**`` and
``AGENTS.md``): both count.

Three uses:

* ``--base <ref>`` alone prints each entry touched, with the files under it, or says that none is
  touched; exit 0. An author runs it before writing the description.
* With the description (``--body-file <file>``, or the environment variable ``PR_BODY``, as
  ``.github/workflows/pr-description.yml`` sets it): fails unless the section "Protected paths"
  names each entry touched, and no entry that is not touched, or says "none" when none is
  touched. An entry is named when its pattern is a word of the section, with or without
  backticks and with or without its leading slash; "none" is a word of the section, and fails
  when an entry is touched and the section names none of the entries touched. A missing
  section fails. HTML comments do not count. Pull requests opened by Dependabot
  (``PR_AUTHOR``) are not checked, as in ``tools/check_pr_description.py``.
* With ``--labels "<a>,<b>"`` (the check ``PR approvals``, ``.github/workflows/pr-approvals.yml``,
  from the event payload; it runs again, and runs no test, when a label is set or removed, issue
  #370): fails when an entry is touched and the label ``protected-ok`` is absent; with the label,
  the entries are printed as a note. Only a maintainer sets the label, or an agent
  when a maintainer tells it to (``AGENTS.md``, golden rule 2). Dependabot is not excepted.

These checks run from the pull request's own tree: they tell the maintainer who merges what to
read, and do not replace a code owner's approval (card W11).

Standard library only: the checks ``PR description`` and ``PR approvals`` run it with the
runner's Python. Locally::

    python tools/check_protected_paths.py --base origin/main
    python tools/check_protected_paths.py --base origin/main --body-file description.md
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

from check_pr_description import DEPENDABOT, parse

REPO = Path(__file__).resolve().parents[1]
CODEOWNERS = ".github/CODEOWNERS"
LABEL = "protected-ok"
SECTION = "Protected paths"
NONE = "none"
COMMAND = "python tools/check_protected_paths.py --base origin/main"
SECTION_RE = re.compile(r"^protected paths(?![A-Za-z0-9])")
MARKS_RE = re.compile(r"[`*_]")
# What may wrap a word of the section: backticks, quotes, brackets, punctuation after it.
WRAP = "`'\"()[]<>,;:!?"
UNSUPPORTED = re.compile(r"[*?\[\]\\]")


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(
            f"check_protected_paths: `git {' '.join(args)}` failed: {result.stderr.strip()}. "
            "Fetch the base branch (CI checks out with fetch-depth: 0) and pass it with --base, "
            "for example --base origin/main."
        )
    return result.stdout


def entries(text: str) -> list[str]:
    """The patterns of a CODEOWNERS file, in its order; a form this tool cannot match fails."""
    found = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        pattern = line.split()[0]
        body = pattern.lstrip("/")
        body = body[:-3] if body.endswith("/**") else body
        if not body or UNSUPPORTED.search(body) or body.endswith("/"):
            raise SystemExit(
                f"check_protected_paths: the entry `{pattern}` of {CODEOWNERS} has a form this "
                "tool does not match (it matches `dir/**`, a path with a slash, a bare name and "
                "a leading slash): extend tools/check_protected_paths.py and its tests first."
            )
        found.append(pattern)
    return found


def matches(pattern: str, path: str) -> bool:
    """Whether the file ``path`` (relative to the root) falls under the entry ``pattern``."""
    if pattern.endswith("/**"):
        prefix = pattern[:-3].lstrip("/")
        return path.startswith(prefix + "/")
    anchored = pattern.startswith("/") or "/" in pattern
    name = pattern.lstrip("/")
    if anchored:
        return path == name or path.startswith(name + "/")
    return name in path.split("/")


def touched(patterns: Iterable[str], files: Iterable[str]) -> dict[str, list[str]]:
    """The entries touched, in the order of CODEOWNERS, each with its files, sorted."""
    files = sorted(set(files))
    found = {}
    for pattern in patterns:
        under = [path for path in files if matches(pattern, path)]
        if under:
            found[pattern] = under
    return found


def changed_files(root: Path, base: str) -> list[str]:
    merge_base = _git(root, "merge-base", base, "HEAD").strip()
    # -z: the paths unquoted (core.quotePath would quote a path with a non-ASCII character).
    out = _git(root, "diff", "-z", "--no-renames", "--name-only", merge_base, "HEAD")
    return [path for path in out.split("\0") if path]


def listing(found: dict[str, list[str]]) -> str:
    """The entries touched and their files, as an author copies them into the description."""
    if not found:
        return "none: the pull request touches no protected path."
    lines = []
    for pattern, files in found.items():
        lines.append(f"- `{pattern}`: {', '.join(files)}")
    return "\n".join(lines)


def section_words(body: str) -> list[str] | None:
    """The words of the sections "Protected paths" of ``body`` (HTML comments left out), or
    None when it has no such section."""
    lines = parse(body)
    words: list[str] = []
    seen = False
    for i, line in enumerate(lines):
        if not (line.level and SECTION_RE.match(MARKS_RE.sub("", line.text).strip().casefold())):
            continue
        seen = True
        for inner in lines[i + 1 :]:
            if 0 < inner.level <= line.level:
                break
            if inner.fence:
                continue
            for word in inner.text.split():
                word = word.strip(WRAP).rstrip(".").strip(WRAP)
                if word:
                    words.append(word)
    return words if seen else None


def named(pattern: str, words: Iterable[str]) -> bool:
    bare = pattern.lstrip("/")
    return any(word in (pattern, bare, "/" + bare) for word in words)


def description_problems(body: str, patterns: list[str], found: dict[str, list[str]]) -> list[str]:
    """What the section "Protected paths" of ``body`` lacks or has too many."""
    how = (
        f'Under the heading "## {SECTION}", write each entry the pull request touches, as '
        f'`{COMMAND}` prints them, or "{NONE}" when it touches none. Edit the description: the '
        "check runs again on the edit, without a new push."
    )
    words = section_words(body)
    if words is None:
        return [
            f'The description has no section "{SECTION}". {how} Here: '
            + listing(found).replace("\n", "; ")
        ]
    errors = []
    says_none = any(re.sub(r"[^a-z]", "", word.casefold()) == NONE for word in words)
    for pattern, files in found.items():
        if not named(pattern, words):
            errors.append(
                f'The section "{SECTION}" does not name the entry `{pattern}`, which the pull '
                f"request touches ({', '.join(files)}). Add `{pattern}` to it. {how}"
            )
    for pattern in patterns:
        if pattern not in found and named(pattern, words):
            errors.append(
                f'The section "{SECTION}" names the entry `{pattern}`, which the pull request '
                f"does not touch. Remove it. {how}"
            )
    if found and says_none and not any(named(pattern, words) for pattern in found):
        errors.append(
            f'The section "{SECTION}" says "{NONE}", but the pull request touches '
            f'{", ".join(f"`{p}`" for p in found)}. Replace "{NONE}" with these entries. {how}'
        )
    if not found and not says_none:
        errors.append(
            f'The pull request touches no protected path: write "{NONE}" under "## {SECTION}". '
            f"{how}"
        )
    return errors


def label_problems(found: dict[str, list[str]], labels: set[str]) -> tuple[list[str], list[str]]:
    """``(errors, notes)`` of the label use."""
    if not found:
        return [], []
    entries_list = listing(found).replace("\n", "; ")
    if LABEL in labels:
        return [], [f"the label `{LABEL}` is set; the protected entries touched: {entries_list}"]
    return [
        f"the pull request touches protected paths: {entries_list}. A maintainer reads these "
        f"changes and sets the label `{LABEL}`; until then this step fails. An agent asks a "
        "maintainer for the label, and sets it only when a maintainer tells it to (AGENTS.md, "
        "golden rule 2)."
    ], []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="base branch or commit, e.g. origin/main")
    parser.add_argument(
        "--body-file",
        type=Path,
        help="the description, in a file (default: the environment variable PR_BODY, if set)",
    )
    parser.add_argument("--labels", help="comma-separated PR labels: the label use")
    parser.add_argument("--root", type=Path, default=REPO, help="repository root")
    args = parser.parse_args(argv)

    patterns = entries(_git(args.root, "show", f"{args.base}:{CODEOWNERS}"))
    found = touched(patterns, changed_files(args.root, args.base))
    print(f"check_protected_paths: the entries of {CODEOWNERS} (on {args.base}) touched:")
    print(listing(found))

    errors: list[str] = []
    notes: list[str] = []
    if args.labels is not None:
        labels = {label.strip() for label in args.labels.split(",") if label.strip()}
        errors, notes = label_problems(found, labels)
    elif args.body_file is not None or "PR_BODY" in os.environ:
        if os.environ.get("PR_AUTHOR") == DEPENDABOT:
            print("check_protected_paths: a pull request opened by Dependabot: not checked.")
            return 0
        if args.body_file is not None:
            try:
                body = args.body_file.read_text()
            except OSError as failure:
                parser.error(
                    f"cannot read {args.body_file} ({failure.strerror}): pass the path of a file "
                    "that holds the description."
                )
        else:
            body = os.environ["PR_BODY"]
        errors = description_problems(body, patterns, found)
    else:
        return 0

    actions = os.environ.get("GITHUB_ACTIONS") == "true"
    for note in notes:
        print(f"check_protected_paths: note: {note}")
    for error in errors:
        if actions:
            print(f"::error title=Protected paths::{error}")
        else:
            print(f"check_protected_paths: {error}", file=sys.stderr)
    if not errors:
        print("check_protected_paths: OK.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
