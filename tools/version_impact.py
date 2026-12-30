"""Compute the version bump a pull request requires, and compare it with the declared one.

Rules (docs/policy/VERSIONING.md; reference, §7.2):

* ``api/manifest.json``: an entry removed or changed -> major, or minor with the label
  ``minor-api-break``, which only a maintainer sets; an entry added -> minor;
* the geometry registry changed -> major (paths in ``GEOMETRY_REGISTRY``; none yet);
* a reference counter or its references changed -> minor, since a patch leaves reference values
  unchanged; whether it is a major is decided by the maintainers, not by this tool (reference,
  §7.1);
* the ``bench`` label -> minor;
* anything else -> patch.

The label ``minor-api-break`` (step 2; decision of the maintainer, 19 December 2026): a public
name of step 2 removed or changed may ship in a minor, when a maintainer sets the label on its
pull request and says why in it (docs/policy/VERSIONING.md). It lowers to a minor only what an
entry of ``api/manifest.json`` removed or changed requires, and each reason it lowers says so;
every other rule holds as it is. With the label and no entry removed or changed, the tool notes
that the label has no effect, and does not fail. Only a maintainer sets it, but the tool cannot
check who did, nor whether the name is of step 2: it receives the names of the labels, not who
set them, and lowers any entry removed or changed.

A PR whose changed files are all under ``.github/`` does not change the package: it needs no
news fragment and is reported as "no package change". ``.github/`` is protected, so such PRs,
Dependabot's included, still need CODEOWNER approval.

Reference counters (reference, §5.3 and §7.2). ``STATISTICS_REFERENCE`` and
``SYNTHESIS_REFERENCE`` are integer literals in ``src/estel/_reference.py``; the tool reads them
on the base branch and on the PR, without importing estel. A PR that changes the references of
a counter must increase that counter by exactly one, and a PR that changes a counter must change
its references: the files of ``tests/reference/`` for ``STATISTICS_REFERENCE``, and those of its
subdirectory ``tests/reference/synthesis/`` for ``SYNTHESIS_REFERENCE`` (card W2), which are
not references of ``STATISTICS_REFERENCE``; in both, except the code and context files, ``*.py``
and ``*.md`` (``is_reference``). A mismatch fails, whatever ``project.version`` the PR declares
(decision of the maintainer, 5 December 2026); before 1.0.0 it was only reported. No label is
involved: the bump is in the diff, and CODEOWNERS approves it. Counters absent on the base
branch count as 0.

The declared bump is read from the news fragments the branch adds,
``changes/<PR>.<major|minor|patch>.md`` (towncrier). The tool fails if there is none, if one
is misnamed, or if the declared bump is below the required one. A release PR needs none: one
that changes ``project.version`` in ``pyproject.toml`` and adds the entry of that version to
``CHANGELOG.md``, which replaces the fragments it removes (decisions of the maintainer, 3 and
5 December 2026). It leaves no fragment in ``changes/``, those merged after it was branched
included, and changes no other file but ``uv.lock``, which records the version: every other
change, a patch included, goes in a PR of its own, with its fragment, and a release PR with the
``bench`` label fails, since it carries no change of its own. Its version is at least the one
the fragments it removes require, from the version of the base branch: the next major if one of
them is a major, else the next minor if one is a minor, else the next patch (``next_version``).
Versions are compared as PEP 440 orders them, in the forms ESTEL uses (``version_key``), so a
pre-release of that version is below it. Every other rule holds for it.

Standard library only: the check ``PR approvals`` (``.github/workflows/pr-approvals.yml``) runs
it with the runner's Python, again when a label is set or removed (issue #370). Usage (CI passes
the PR number and its labels)::

    python tools/version_impact.py --base origin/main --pr 12 --labels bench
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from api_manifest import MANIFEST, compare, load_manifest_text

REPO = Path(__file__).resolve().parents[1]
LEVELS = ("patch", "minor", "major")
FRAGMENT_RE = re.compile(r"^changes/(?P<pr>\d+)\.(?P<level>major|minor|patch)\.md$")
COUNTERS_FILE = "src/estel/_reference.py"
# Each reference counter and the directory of the references it versions. The directory of the
# synthesis references (card W2) lies in that of the statistics: a file under it is a reference of
# SYNTHESIS_REFERENCE alone (is_reference).
COUNTERS: dict[str, str] = {
    "STATISTICS_REFERENCE": "tests/reference/",
    "SYNTHESIS_REFERENCE": "tests/reference/synthesis/",
}
# The files of a references directory that are not references: the tests of the reference values
# and their helpers, which live beside their files, and the context files (AGENTS.md, CLAUDE.md).
NOT_REFERENCES = (".py", ".md")
# Files that define the geometry registry. The registry does not exist yet (phase P2);
# add its path here in the PR that creates it.
GEOMETRY_REGISTRY: tuple[str, ...] = ()
# A PR that changes only files under this prefix does not change the package (reference, §7.2).
NON_PACKAGE_PREFIX = ".github/"
CHANGELOG = "CHANGELOG.md"
# The files a release PR changes, besides the news fragments it removes: uv.lock records the
# version of ESTEL (reference, §7.1, "Releases").
RELEASE_FILES = ("pyproject.toml", "uv.lock", CHANGELOG)
# The versions ESTEL uses: a release, optionally followed by a pre-release.
VERSION_RE = re.compile(r"(?P<release>\d+(?:\.\d+)*)(?:(?P<pre>a|b|rc)(?P<number>\d+))?")
PRE_RELEASES = ("a", "b", "rc")
VERSION_FORM = (
    "numbers separated by dots, as MAJOR.MINOR.PATCH, optionally followed by a pre-release a<n>, "
    "b<n> or rc<n> (for example 1.1.0 or 1.1.0rc1)"
)


# The reason the `bench` label gives; check_release recognises it, to advise removing the label.
BENCH_REASON = "the `bench` label is set"
# The label that lowers to a minor what an entry of api/manifest.json removed or changed requires
# (step 2; docs/policy/VERSIONING.md), and what each reason it lowers says.
MINOR_API_BREAK = "minor-api-break"
LOWERED = f"major lowered to minor by the label {MINOR_API_BREAK}, set by a maintainer"


@dataclass
class Impact:
    required: str = "patch"
    package_change: bool = True
    reasons: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def require(self, level: str, reason: str) -> None:
        if LEVELS.index(level) > LEVELS.index(self.required):
            self.required = level
        self.reasons.append(f"{level}: {reason}")


def is_reference(path: str, directory: str) -> bool:
    """Whether the repository path ``path`` is a reference file of ``directory``: under it, and
    neither code nor a context file (``NOT_REFERENCES``), nor Python's bytecode, nor under the
    directory of another counter that lies in ``directory`` (the synthesis references, in
    ``tests/reference/synthesis/``, are not references of ``STATISTICS_REFERENCE``)."""
    nested = (d for d in COUNTERS.values() if d != directory and d.startswith(directory))
    return (
        path.startswith(directory)
        and not path.endswith(NOT_REFERENCES)
        and "/__pycache__/" not in path
        and not any(path.startswith(d) for d in nested)
    )


def git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(
            f"version_impact: `git {' '.join(args)}` failed: {result.stderr.strip()}. "
            "Fetch the base branch (CI checks out with fetch-depth: 0) and pass it with --base."
        )
    return result.stdout


def show(root: Path, rev: str, path: str) -> str:
    """The content of ``path`` at ``rev``, or an empty string if it does not exist there."""
    result = subprocess.run(
        ["git", "show", f"{rev}:{path}"], cwd=root, capture_output=True, text=True, check=False
    )
    return result.stdout if result.returncode == 0 else ""


@dataclass
class Files:
    """The files an assessment reads, at its revisions, read beforehand by ``read_files``:
    ``show(rev, path)`` gives what the function ``show`` gives, and reads with it a file not
    read beforehand."""

    root: Path
    texts: dict[tuple[str, str], str] = field(default_factory=dict)

    def show(self, rev: str, path: str) -> str:
        text = self.texts.get((rev, path))
        return show(self.root, rev, path) if text is None else text


def read_files(root: Path, revs: tuple[str, ...], paths: tuple[str, ...]) -> Files:
    """Every ``path`` at every ``rev``, read by one git call, ``git cat-file --batch``, in place
    of one ``git show`` each: each text is what ``show`` gives, decoded as ``subprocess.run``
    decodes it with ``text=True`` (the locale's encoding, universal newlines), or an empty
    string where the path does not exist at the revision. What the batch does not give as a
    file (a directory, an ambiguous name), or a batch that fails, is left to ``show``."""
    specs = [(rev, path) for rev in revs for path in paths]
    request = "".join(f"{rev}:{path}\n" for rev, path in specs).encode()
    result = subprocess.run(
        ["git", "cat-file", "--batch"], cwd=root, input=request, capture_output=True, check=False
    )
    files = Files(root)
    if result.returncode != 0:
        return files
    out, at = result.stdout, 0
    texts: dict[tuple[str, str], str] = {}
    try:
        for spec in specs:
            end = out.index(b"\n", at)
            header = out[at:end].split()
            at = end + 1
            if len(header) == 3 and header[2].isdigit():  # <object> <type> <size>
                size = int(header[2])
                # A file it cannot decode is left to show, which meets the same error.
                if header[1] == b"blob":
                    with contextlib.suppress(UnicodeDecodeError):
                        texts[spec] = io.TextIOWrapper(io.BytesIO(out[at : at + size])).read()
                at += size + 1  # the content, then a newline
            elif header[-1:] == [b"missing"]:  # <rev>:<path> missing
                texts[spec] = ""
    except ValueError:  # output it cannot parse (no newline, a bad size): every file to show
        return files
    files.texts = texts
    return files


def project_version(pyproject_text: str) -> str | None:
    """``project.version`` of a ``pyproject.toml``, or None when there is none."""
    if not pyproject_text:
        return None
    version = tomllib.loads(pyproject_text).get("project", {}).get("version")
    return str(version) if version else None


def version_key(version: str) -> tuple[tuple[int, ...], int, int] | None:
    """A key that orders ``version`` as PEP 440 does, or None when it is not of a form ESTEL uses
    (``VERSION_FORM``): the trailing zeros of the release do not count (1.1 is 1.1.0), and a
    pre-release comes before its release (1.1.0rc1 is below 1.1.0)."""
    match = VERSION_RE.fullmatch(version)
    if match is None:
        return None
    release = [int(part) for part in match["release"].split(".")]
    while len(release) > 1 and release[-1] == 0:
        release.pop()
    if match["pre"] is None:
        return tuple(release), len(PRE_RELEASES), 0
    return tuple(release), PRE_RELEASES.index(match["pre"]), int(match["number"])


def next_version(version: str, level: str) -> str:
    """The next ``level`` (patch, minor or major) after ``version``, of a form ``version_key``
    reads: 1.2.3 gives 1.2.4, 1.3.0 and 2.0.0. After a pre-release, its release comes first when
    it is of that level, as in semantic versioning: 1.1.0rc1 gives 1.1.0, 1.1.0 and 2.0.0."""
    match = VERSION_RE.fullmatch(version)
    if match is None:
        raise ValueError(f"{version} is not a version ESTEL uses: {VERSION_FORM}")
    major, minor, patch = ([int(part) for part in match["release"].split(".")] + [0, 0])[:3]
    pre = match["pre"] is not None
    if level == "major":
        return f"{major}.0.0" if pre and minor == patch == 0 else f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor}.0" if pre and patch == 0 else f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch}" if pre else f"{major}.{minor}.{patch + 1}"


def new_version(files: Files, base: str, head: str) -> str | None:
    """The version ``head`` sets in ``pyproject.toml``, when it differs from ``base``'s."""
    after = project_version(files.show(head, "pyproject.toml"))
    return after if after != project_version(files.show(base, "pyproject.toml")) else None


def changelog_versions(files: Files, rev: str) -> set[str]:
    """The versions of the entries of ``CHANGELOG.md`` at ``rev``, read as
    ``tools/check_changelog.py`` reads them (the example of the format, in a code block of the
    header, is no entry)."""
    # Imported here, not at the top: check_changelog imports this module, and an import at the
    # top would be circular.
    from check_changelog import parse

    return {entry.version for entry in parse(files.show(rev, CHANGELOG))[0]}


def released_version(files: Files, base: str, head: str) -> str | None:
    """The version a release PR releases, or None: the PR changes ``project.version`` and adds
    the entry of that version to ``CHANGELOG.md``."""
    version = new_version(files, base, head)
    if version is None or version not in changelog_versions(files, head):
        return None
    return version if version not in changelog_versions(files, base) else None


def fragments(paths: list[str]) -> list[str]:
    """The news fragments among the repository paths ``paths``: the files of ``changes/`` but its
    hidden ones (``.gitkeep``)."""
    return [p for p in paths if p.startswith("changes/") and not Path(p).name.startswith(".")]


def check_release(
    files: Files,
    merge_base: str,
    head: str,
    release: str,
    changes: list[list[str]],
    impact: Impact,
) -> None:
    """The rules of a release PR (decisions of the maintainer, 3 and 5 December 2026): its entry
    in ``CHANGELOG.md`` replaces the news fragments, so it leaves none in ``changes/`` and needs
    none; it changes no other file but ``RELEASE_FILES``; its version is at least the one the
    fragments it removes require; and it carries no change of its own, so it has no ``bench``
    label. ``changes`` holds the status and the path of each file the PR changes."""
    impact.notes.append(
        f"release PR of {release}: its entry in {CHANGELOG} replaces the news fragments, so it "
        "needs none."
    )
    left = fragments(
        git(files.root, "ls-tree", "-r", "--name-only", head, "--", "changes/").splitlines()
    )
    if left:
        impact.errors.append(
            f"A release PR removes every news fragment: the entry of {release} in {CHANGELOG} "
            "says what they say, and a fragment left in changes/ would come back in the notes of "
            f"the next release. Remove {', '.join(left)}, after putting what they say in the "
            "entry, if it is not there yet."
        )
    # The fragments the PR adds or keeps are those `left` names.
    others = sorted(
        path for _, path in changes if path not in RELEASE_FILES and not fragments([path])
    )
    if others:
        impact.errors.append(
            f"A release PR changes no file but {', '.join(RELEASE_FILES)} and the news fragments "
            "it removes: every other change, a patch included, goes in a PR of its own, with its "
            f"news fragment, merged before the release. Move the changes of {', '.join(others)} "
            "to a PR of its own, and merge it before the release."
        )
    removed = [
        (path, match["level"])
        for status, path in changes
        if status == "D" and (match := FRAGMENT_RE.match(path))
    ]
    check_release_version(files, merge_base, release, removed, impact)
    if any(reason.endswith(BENCH_REASON) for reason in impact.reasons):
        impact.errors.append(
            "The `bench` label requires a minor for a change of performance, but a release PR "
            "carries no change of its own: a change of performance goes in a PR of its own, "
            "merged before the release. Remove the `bench` label."
        )


def check_release_version(
    files: Files, merge_base: str, release: str, removed: list[tuple[str, str]], impact: Impact
) -> None:
    """The version of a release PR is at least the one the news fragments it removes require,
    from the version of the base branch: the next major if one of them is a major, else the next
    minor if one is a minor, else the next patch (decision of the maintainer, 5 December 2026).
    ``removed`` holds the path and the level of each fragment the PR removes."""
    base = project_version(files.show(merge_base, "pyproject.toml")) or "0.0.0"
    release_key = version_key(release)
    unknown = [version for version in (release, base) if version_key(version) is None]
    if release_key is None or unknown:
        impact.errors.append(
            f"The version of this release PR, {release}, cannot be compared with that of the base "
            f"branch, {base}: {' and '.join(unknown)} {'is' if len(unknown) == 1 else 'are'} not "
            f"a version ESTEL uses. Write project.version as {VERSION_FORM}."
        )
        return
    level = max((each for _, each in removed), key=LEVELS.index, default="patch")
    required = next_version(base, level)
    required_key = version_key(required)
    if required_key is None or release_key >= required_key:  # never None: next_version's form
        return
    named = [path for path, each in removed if each == level]
    cause = (
        f"it removes {', '.join(named)}, which declare{'s' if len(named) == 1 else ''} a {level} "
        "change"
        if named
        else "it removes no news fragment, and a release is at least the next patch"
    )
    impact.errors.append(
        f"This release PR sets project.version to {release}, below {required}, the next {level} "
        f"from {base}, the version of the base branch: {cause}. Declare {required}: set "
        f"project.version to {required} in pyproject.toml, run `uv lock` to record it in "
        f"uv.lock, and head its entry of {CHANGELOG} `## ESTEL {required} (<YYYY-MM-DD>)`."
    )


def read_counters(text: str, origin: str) -> tuple[dict[str, int], list[str]]:
    """The integer counters assigned at the top level of ``text``, and the problems found."""
    restore = f"Restore {COUNTERS_FILE} from main; each counter is a plain integer literal."
    try:
        tree = ast.parse(text, filename=origin)
    except SyntaxError as exc:
        return {}, [f"{origin} does not parse ({exc.msg}, line {exc.lineno}). {restore}"]
    values: dict[str, int] = {}
    problems: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for target in targets:
            if not isinstance(target, ast.Name) or target.id not in COUNTERS:
                continue
            if (
                isinstance(value, ast.Constant)
                and isinstance(value.value, int)
                and not isinstance(value.value, bool)
            ):
                values[target.id] = value.value
            else:
                problems.append(
                    f"{origin}: {target.id} = {ast.unparse(value)} is not an integer literal. "
                    + restore
                )
    for name in COUNTERS:
        if name not in values and not any(name in p for p in problems):
            problems.append(f"{origin}: {name} is missing. {restore}")
    return values, problems


def check_counters(
    files: Files, merge_base: str, head: str, changed: set[str], impact: Impact
) -> None:
    """Apply the reference-counter rule of reference, §7.2, and require at least a minor for a
    change of reference values (reference, §7.1; decision of the maintainer, 5 December 2026)."""
    base_text = files.show(merge_base, COUNTERS_FILE)
    head_text = files.show(head, COUNTERS_FILE)
    if base_text:
        old, problems = read_counters(base_text, f"{COUNTERS_FILE} on the base branch")
        if problems:  # the base branch is what it is; compare with what can be read
            impact.notes.extend(problems)
    else:
        old = {}  # the counters did not exist yet: they were 0
    if not head_text:
        impact.errors.append(f"{COUNTERS_FILE} is missing. Restore it from main.")
        return
    new, problems = read_counters(head_text, COUNTERS_FILE)
    impact.errors.extend(problems)

    for name, directory in COUNTERS.items():
        if name not in new:
            continue
        before, after = old.get(name, 0), new[name]
        references = sorted(p for p in changed if is_reference(p, directory))
        where = directory
        values = [f"{where} changed"] if references else []
        values += [f"{name} went from {before} to {after}"] if after != before else []
        if values:
            impact.require(
                "minor",
                f"{' and '.join(values)}: a change of reference values requires at least a minor, "
                "since a patch leaves them unchanged (reference, §7.1)",
            )
        mismatch: str | None = None
        if references and after != before + 1:
            shown = ", ".join(references[:5]) + (" ..." if len(references) > 5 else "")
            mismatch = (
                f"{where} changed ({shown}) but {name} went from {before} to {after}; it must "
                f"increase by exactly one, to {before + 1}, in {COUNTERS_FILE}, with CODEOWNER "
                "approval. If you did not mean to change reference values, revert these files "
                "and open an issue (AGENTS.md, golden rule 1)."
            )
        elif not references and after != before:
            mismatch = (
                f"{name} changed from {before} to {after}, but {directory} did not change. "
                f"A bump of {name} comes with the regenerated references, in the same PR: "
                f"restore {name} to {before} in {COUNTERS_FILE}, or add the references."
            )
        if mismatch is not None:  # whatever project.version the PR declares
            impact.errors.append(mismatch)
        elif after != before:
            impact.notes.append(
                f"{name} bumped from {before} to {after} with {where}; this needs CODEOWNER "
                "approval, and the maintainers decide whether it is a major (reference, §7.1)."
            )


def note_unused_label(labels: set[str], impact: Impact) -> None:
    """With the label ``minor-api-break`` and no entry of ``api/manifest.json`` removed or
    changed, the label lowers nothing: say so, without failing."""
    if MINOR_API_BREAK in labels:
        impact.notes.append(
            f"the label {MINOR_API_BREAK} has no effect: no entry of {MANIFEST} is removed or "
            "changed. It can be removed."
        )


def assess(root: Path, base: str, head: str, pr: int | None, labels: set[str]) -> Impact:
    impact = Impact()
    merge_base = git(root, "merge-base", base, head).strip()
    changes = [
        line.split("\t")
        for line in git(root, "diff", "--name-status", "--no-renames", merge_base, head)
        .strip()
        .splitlines()
        if line
    ]
    changed = {path for _, path in changes}
    added = {path for status, path in changes if status == "A"}

    # CI-only PRs (reference, §7.2): nothing in the package changes, so no bump and no fragment.
    if changed and all(path.startswith(NON_PACKAGE_PREFIX) for path in changed):
        impact.package_change = False
        impact.notes.append(
            f"only {NON_PACKAGE_PREFIX} changed: no news fragment is needed. "
            f"{NON_PACKAGE_PREFIX} is protected, so this PR needs CODEOWNER approval."
        )
        if "bench" in labels:
            impact.notes.append(
                "the `bench` label is ignored: a PR that changes only "
                f"{NON_PACKAGE_PREFIX} cannot change performance. Remove the label."
            )
        note_unused_label(labels, impact)
        return impact

    # The files read at the merge base and at the head: one git call (read_files).
    manifest = str(MANIFEST)
    files = read_files(
        root, (merge_base, head), (COUNTERS_FILE, "pyproject.toml", CHANGELOG, manifest)
    )

    # Public API. The label minor-api-break lowers to a minor what a removed or changed entry
    # requires, and nothing else (step 2; docs/policy/VERSIONING.md).
    breaking: list[str] = []
    if manifest in changed:
        old = load_manifest_text(files.show(merge_base, manifest), f"{manifest} at {base}")
        new = load_manifest_text(files.show(head, manifest), f"{manifest} at {head}")
        diff = compare(old, new)
        breaking = [f"{name} removed from {manifest}" for name in diff.removed]
        breaking += [f"{name} changed in {manifest}" for name in diff.changed]
        for reason in breaking:
            if MINOR_API_BREAK in labels:
                impact.require("minor", f"{reason} ({LOWERED})")
            else:
                impact.require("major", reason)
        for name in diff.added:
            impact.require("minor", f"{name} added to {manifest}")
    if not breaking:
        note_unused_label(labels, impact)

    # Geometry registry.
    for path in sorted(changed & set(GEOMETRY_REGISTRY)):
        impact.require("major", f"geometry registry {path} changed")

    # Benchmark-driven minors.
    if "bench" in labels:
        impact.require("minor", BENCH_REASON)

    # Reference counters.
    check_counters(files, merge_base, head, changed, impact)

    release = released_version(files, merge_base, head)
    if release is not None:
        check_release(files, merge_base, head, release, changes, impact)
        return impact

    # Declared bump, from the news fragments.
    declared: str | None = None
    for path in fragments(sorted(added)):
        match = FRAGMENT_RE.match(path)
        if match is None:
            impact.errors.append(
                f"{path} is not a valid news fragment. Name it "
                "changes/<PR number>.<major|minor|patch>.md."
            )
            continue
        if pr is not None and int(match["pr"]) != pr:
            impact.errors.append(
                f"{path} names PR {match['pr']}, but this is PR {pr}. "
                f"Rename it to changes/{pr}.{match['level']}.md."
            )
        level = match["level"]
        if declared is None or LEVELS.index(level) > LEVELS.index(declared):
            declared = level

    if declared is None:
        version = new_version(files, merge_base, head)
        if version is None:
            release_hint = ""
        elif version in changelog_versions(files, merge_base):
            release_hint = (
                f" The entry of {version} is already in {CHANGELOG} on the base branch, so this "
                "is no release PR: a release PR adds the version and its entry together."
            )
        else:
            release_hint = (
                f" If this is the release PR of {version}, add its entry `## ESTEL {version} "
                f"(<YYYY-MM-DD>)`, with its line of reference counters, to {CHANGELOG} instead: "
                "a release PR needs no fragment."
            )
        impact.errors.append(
            f"No news fragment. Add changes/{pr if pr is not None else '<PR>'}."
            f"{impact.required}.md describing the change in one or two sentences.{release_hint}"
        )
    elif LEVELS.index(declared) < LEVELS.index(impact.required):
        impact.errors.append(
            f"The fragment declares a {declared} change, but the change requires "
            f"{impact.required}. Rename the fragment to <PR>.{impact.required}.md, or undo the "
            "change that requires it."
        )
    return impact


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="base branch or commit, e.g. origin/main")
    parser.add_argument("--head", default="HEAD", help="head commit (default: HEAD)")
    parser.add_argument("--pr", type=int, default=None, help="pull-request number")
    parser.add_argument("--labels", default="", help="comma-separated PR labels")
    parser.add_argument("--root", type=Path, default=REPO, help="repository root")
    args = parser.parse_args(argv)

    labels = {label.strip() for label in args.labels.split(",") if label.strip()}
    impact = assess(args.root, args.base, args.head, args.pr, labels)

    if impact.package_change:
        print(f"version_impact: required bump: {impact.required}")
    else:
        print("version_impact: required bump: none (no package change)")
    for reason in impact.reasons:
        print(f"  - {reason}")
    for note in impact.notes:
        print(f"version_impact: note: {note}")
    for error in impact.errors:
        print(f"version_impact: {error}", file=sys.stderr)
    return 1 if impact.errors else 0


if __name__ == "__main__":
    sys.exit(main())
