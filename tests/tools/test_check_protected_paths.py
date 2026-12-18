"""tools/check_protected_paths.py says which protected paths a pull request touches, checks the
section "Protected paths" of its description, and asks for the label protected-ok."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

import check_protected_paths

from .conftest import Templates, feature_branch, git, run_main, run_tool, write

OWNERS = "@Eralys"
CODEOWNERS = f"""# Protected paths.
tests/reference/**   {OWNERS}
docs/maths.md        {OWNERS}
AGENTS.md            {OWNERS}
/Makefile            {OWNERS}
.github/**           {OWNERS}
"""
BASE_FILES = {
    ".github/CODEOWNERS": CODEOWNERS,
    "tests/reference/s2.npz": "v1",
    "docs/maths.md": "maths",
    "Makefile": "check:",
    "src/estel/a.py": "x = 1",
}


def build(root: Path) -> None:
    feature_branch(root, BASE_FILES)


@pytest.fixture
def repo(tmp_path: Path, templates: Templates) -> Path:
    """A repository whose ``main`` holds the CODEOWNERS above, on a branch ``feature``: a
    copy of one built once."""
    return templates.copy("check_protected_paths", build, tmp_path)


def commit(root: Path, files: dict[str, str]) -> None:
    write(root, files)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "change")


def environment(author: str | None) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("PR_BODY", "PR_AUTHOR", "GITHUB_ACTIONS")
    }
    if author is not None:
        env["PR_AUTHOR"] = author
    return env


def check(root: Path, *args: str, author: str | None = None) -> subprocess.CompletedProcess[str]:
    return run_main(
        check_protected_paths.main,
        "--root",
        str(root),
        "--base",
        "main",
        *args,
        env=environment(author),
    )


def describe(root: Path, body: str, author: str | None = None) -> subprocess.CompletedProcess[str]:
    path = root / ".git" / "description.md"
    path.write_text(body)
    return check(root, "--body-file", str(path), author=author)


def section(text: str) -> str:
    return (
        "## What it does\n\nThings.\n\n## Protected paths\n\n<!-- guidance -->\n"
        f"{text}\n\n## make check\n\nOK\n"
    )


def test_print_lists_the_entries_and_their_files(repo: Path) -> None:
    commit(repo, {"docs/maths.md": "more", "src/estel/backend/AGENTS.md": "rules"})
    result = check(repo)
    assert result.returncode == 0, result.stderr
    assert "- `docs/maths.md`: docs/maths.md" in result.stdout
    assert "- `AGENTS.md`: src/estel/backend/AGENTS.md" in result.stdout


def test_print_says_when_none_is_touched(repo: Path) -> None:
    commit(repo, {"src/estel/a.py": "x = 2"})
    result = check(repo)
    assert result.returncode == 0, result.stderr
    assert "none: the pull request touches no protected path" in result.stdout


@pytest.mark.parametrize(
    ("files", "text"),
    [
        pytest.param({"docs/maths.md": "more"}, "`docs/maths.md`", id="named"),
        pytest.param({"docs/maths.md": "more"}, "- docs/maths.md: authorised.", id="no-backticks"),
        pytest.param({"Makefile": "x:"}, "`/Makefile`", id="leading-slash"),
        pytest.param({"Makefile": "x:"}, "Makefile", id="without-its-leading-slash"),
        pytest.param({"tests/reference/s3.npz": "v1"}, "`tests/reference/**`", id="directory"),
        pytest.param({"src/estel/a.py": "x = 2"}, "none", id="none"),
        pytest.param({"src/estel/a.py": "x = 2"}, "**None.**", id="none-in-bold"),
        # A file named Makefile elsewhere does not touch /Makefile.
        pytest.param({"src/Makefile": "x:"}, "none", id="root-anchored"),
    ],
)
def test_a_section_that_matches_the_diff_passes(
    repo: Path, files: dict[str, str], text: str
) -> None:
    commit(repo, files)
    result = describe(repo, section(text))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK." in result.stdout


@pytest.mark.parametrize(
    ("files", "body", "message"),
    [
        pytest.param(
            {"docs/maths.md": "more"},
            section("`AGENTS.md`"),
            "does not name the entry `docs/maths.md`, which the pull request touches "
            "(docs/maths.md). Add `docs/maths.md` to it.",
            id="touched-not-named",
        ),
        pytest.param(
            {"docs/maths.md": "more"},
            section("`docs/maths.md`, `AGENTS.md`"),
            "names the entry `AGENTS.md`, which the pull request does not touch. Remove it.",
            id="named-not-touched",
        ),
        pytest.param(
            {"docs/maths.md": "more"},
            section("none"),
            'says "none", but the pull request touches `docs/maths.md`. Replace "none" with',
            id="none-with-an-entry-touched",
        ),
        pytest.param(
            {"docs/maths.md": "more"},
            "## What it does\n\nThings.\n",
            'The description has no section "Protected paths". Under the heading "## Protected '
            'paths", write each entry',
            id="missing-section",
        ),
        pytest.param(
            {"src/estel/a.py": "x = 2"},
            section("<!-- only a comment -->"),
            'touches no protected path: write "none" under "## Protected paths"',
            id="nothing-touched-nothing-said",
        ),
        pytest.param(
            {"src/Makefile": "x:"},
            section("`/Makefile`"),
            "names the entry `/Makefile`, which the pull request does not touch",
            id="root-anchored-not-touched",
        ),
    ],
)
def test_a_section_that_does_not_match_fails(
    repo: Path, files: dict[str, str], body: str, message: str
) -> None:
    commit(repo, files)
    result = describe(repo, body)
    assert result.returncode == 1
    assert message in result.stderr
    assert "python tools/check_protected_paths.py --base origin/main" in result.stderr


def test_a_non_ascii_path_is_matched(repo: Path) -> None:
    """git quotes such a path unless asked for -z."""
    commit(repo, {"tests/reference/café.npz": "v1"})
    result = check(repo)
    assert "- `tests/reference/**`: tests/reference/café.npz" in result.stdout


def test_none_in_a_sentence_beside_the_entries_passes(repo: Path) -> None:
    commit(repo, {"docs/maths.md": "more"})
    result = describe(repo, section("`docs/maths.md`: none of the formulas change."))
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_list_is_read_from_the_base(repo: Path) -> None:
    """A pull request that drops an entry from CODEOWNERS is still checked against it."""
    commit(
        repo,
        {
            ".github/CODEOWNERS": CODEOWNERS.replace(f"docs/maths.md        {OWNERS}\n", ""),
            "docs/maths.md": "more",
        },
    )
    result = describe(repo, section("`.github/**`"))
    assert result.returncode == 1
    assert "does not name the entry `docs/maths.md`" in result.stderr


def test_a_renamed_file_counts_under_its_old_name(repo: Path) -> None:
    """The tool run as CI runs it, as a script, on a failing case: its exit status reaches
    the process. The other tests call its ``main``."""
    git(repo, "mv", "docs/maths.md", "docs/other.md")
    git(repo, "commit", "-q", "-m", "move")
    path = repo / ".git" / "description.md"
    path.write_text(section("none"))
    args = ("--root", str(repo), "--base", "main", "--body-file", str(path))
    result = run_tool("check_protected_paths.py", *args, env=environment(None))
    assert result.returncode == 1
    assert "`docs/maths.md`" in result.stderr


@pytest.mark.parametrize(
    ("labels", "code", "message"),
    [
        pytest.param("", 1, "a maintainer reads these changes and sets the label", id="no-label"),
        pytest.param(
            "full-ci", 1, "sets it only when a maintainer tells it to", id="another-label"
        ),
        pytest.param(
            "full-ci,protected-ok", 0, "note: the label `protected-ok` is set", id="label"
        ),
    ],
)
def test_the_label_switches_the_failure_to_a_note(
    repo: Path, labels: str, code: int, message: str
) -> None:
    commit(repo, {"tests/reference/s2.npz": "v2"})
    result = check(repo, "--labels", labels)
    assert result.returncode == code, result.stdout + result.stderr
    assert message.casefold() in (result.stdout + result.stderr).casefold()
    assert "`tests/reference/**`: tests/reference/s2.npz" in result.stdout + result.stderr


def test_no_label_needed_when_nothing_is_touched(repo: Path) -> None:
    commit(repo, {"src/estel/a.py": "x = 2"})
    result = check(repo, "--labels", "")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("args", "code"),
    [pytest.param((), 0, id="description-excepted"), pytest.param(("--labels", ""), 1, id="label")],
)
def test_dependabot(repo: Path, args: tuple[str, ...], code: int) -> None:
    """Dependabot is excepted from the description, not from the label."""
    commit(repo, {".github/dependabot.yml": "version: 2"})
    path = repo / ".git" / "description.md"
    path.write_text("Bumps an action.")
    result = check(repo, "--body-file", str(path), *args, author="dependabot[bot]")
    assert result.returncode == code, result.stdout + result.stderr


@pytest.mark.parametrize("pattern", ["*.py", "docs/*.md", "docs/", "a?b"])
def test_a_pattern_of_another_form_fails(repo: Path, pattern: str) -> None:
    git(repo, "checkout", "-q", "main")
    commit(repo, {".github/CODEOWNERS": CODEOWNERS + f"{pattern}  {OWNERS}\n"})
    git(repo, "checkout", "-q", "feature")
    git(repo, "merge", "-q", "main")
    result = check(repo)
    assert result.returncode == 1
    assert f"the entry `{pattern}` of .github/CODEOWNERS has a form this tool does not match" in (
        result.stderr
    )
