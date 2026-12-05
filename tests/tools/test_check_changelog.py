"""tools/check_changelog.py checks CHANGELOG.md and writes the release notes of a version."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from check_changelog import HEADING_RE, main

from .conftest import REPO, run_tool, write

NOTES = "Reference counters: statistics 1, synthesis 0\n\nThe first release.\n"
ENTRY = f"## ESTEL 1.0.0 (2026-12-15)\n\n{NOTES}"
OLDER = (
    "\n## ESTEL 0.9.0 (2026-06-01)\n\nReference counters: statistics 0, synthesis 0\n\n"
    "```\n## in a fence\n```\n"
)
NO_LINE = ENTRY.replace("Reference counters: statistics 1, synthesis 0\n", "")


def repo(root: Path, entries: str | None) -> Path:
    """A fake repository with the counters 1 and 0 and the ``entries``."""
    files = {
        "src/estel/_reference.py": "STATISTICS_REFERENCE = 1\nSYNTHESIS_REFERENCE = 0\n",
    }
    if entries is not None:
        files["CHANGELOG.md"] = (
            f"# Changelog\n\n<!-- towncrier release notes start -->\n\n{entries}"
        )
    write(root, files)
    return root


def test_repository_passes() -> None:
    result = run_tool("check_changelog.py", "--root", str(REPO))
    assert result.returncode == 0, result.stderr


def test_heading_is_the_towncrier_title() -> None:
    config = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["towncrier"]
    title = config["title_format"].format(
        name=config["name"], version="1.0.0", project_date="2026-12-15"
    )
    assert HEADING_RE.fullmatch(title)


@pytest.mark.parametrize(
    ("entries", "code", "message"),
    [
        pytest.param(None, 0, "OK, no CHANGELOG.md yet", id="no-changelog"),
        pytest.param(ENTRY + OLDER, 0, "well formed (2 entries)", id="match"),
        # The form only: a counter bumped after a release leaves its entry as it is.
        pytest.param(
            ENTRY.replace("statistics 1", "statistics 0"), 0, "(1 entry)", id="counters-differ"
        ),
        pytest.param(
            ENTRY.replace("statistics 1,", "statistics 1;"), 1, "not a counters line", id="form"
        ),
        pytest.param(NO_LINE, 1, "1.0.0 has no counters line (towncrier", id="no-line"),
        pytest.param(ENTRY + ENTRY, 1, "a second entry of 1.0.0", id="twice"),
        pytest.param(
            ENTRY.replace("ESTEL 1.0.0 (2026-12-15)", "[1.0.0] - 2026-12-15"),
            1,
            "`## [1.0.0] - 2026-12-15` is not an entry heading",
            id="heading",
        ),
    ],
)
def test_check(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    entries: str | None,
    code: int,
    message: str,
) -> None:
    assert main(["--root", str(repo(tmp_path, entries))]) == code
    assert message in capsys.readouterr()[code]


@pytest.mark.parametrize(
    ("version", "message"),
    [
        pytest.param("1.0.0", None, id="the-newest"),
        pytest.param("1.1.0", None, id="above"),
        pytest.param(
            "0.99.0",
            "project.version is 0.99.0, below 1.0.0, the newest entry of CHANGELOG.md (line 5)",
            id="below",
        ),
        pytest.param("1.0.0rc1", "project.version is 1.0.0rc1, below 1.0.0", id="pre-release"),
        pytest.param("1.0.0-beta", "1.0.0-beta is not of the form MAJOR.MINOR.PATCH", id="form"),
    ],
)
def test_version_is_never_below_the_newest_entry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], version: str, message: str | None
) -> None:
    root = repo(tmp_path, ENTRY + OLDER)
    write(root, {"pyproject.toml": f'[project]\nname = "estel"\nversion = "{version}"\n'})
    assert main(["--root", str(root)]) == (0 if message is None else 1)
    if message is not None:
        assert message in capsys.readouterr().err


def test_release_writes_the_notes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = repo(tmp_path, ENTRY + OLDER)
    notes = tmp_path / "notes.md"
    assert main(["--root", str(root), "--release", "1.0.0", "--notes-out", str(notes)]) == 0
    assert notes.read_text() == NOTES  # word for word, up to the next entry
    assert capsys.readouterr().out.endswith(NOTES)


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        pytest.param(OLDER, "CHANGELOG.md has no entry for 1.0.0.", id="no-entry"),
        pytest.param(
            ENTRY.replace("statistics 1", "statistics 0"),
            "CHANGELOG.md:5: the entry of 1.0.0 says `Reference counters: statistics 0, "
            "synthesis 0`, but src/estel/_reference.py has STATISTICS_REFERENCE = 1",
            id="mismatch",
        ),
    ],
)
def test_release_fails_before_publishing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], entries: str, message: str
) -> None:
    root = repo(tmp_path, entries)
    notes = tmp_path / "notes.md"
    assert main(["--root", str(root), "--release", "1.0.0", "--notes-out", str(notes)]) == 1
    assert message in capsys.readouterr().err
    assert not notes.exists()


def test_lenient_rehearsal(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A rehearsal of 1.0.0rc1 shows the notes of 1.0.0, and warns about their counters."""
    root = repo(tmp_path, ENTRY.replace("statistics 1", "statistics 0"))
    assert main(["--root", str(root), "--release", "1.0.0rc1", "--lenient"]) == 0
    out, err = capsys.readouterr()
    assert "no entry for 1.0.0rc1: these are the notes of 1.0.0" in out
    assert out.endswith("The first release.\n")
    assert err.startswith("check_changelog: warning: CHANGELOG.md:5: the entry of 1.0.0 says")
