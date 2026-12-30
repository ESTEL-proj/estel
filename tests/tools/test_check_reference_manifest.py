"""tools/check_reference_manifest.py: the checksums of the reference values, and a change of
them against ``STATISTICS_REFERENCE`` (reference, §5.3; task T8.1)."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest

import check_reference_manifest

from .conftest import Templates, feature_branch, git, run_main, run_tool, write

COUNTERS_FILE = "src/estel/_reference.py"
REFERENCE = "tests/reference/"
SYNTHESIS = "tests/reference/synthesis/"


def line(content: str, name: str) -> str:
    return f"{hashlib.sha256(content.encode()).hexdigest()}  {name}\n"


def check(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return run_main(check_reference_manifest.main, "--root", str(root), *args)


def test_no_manifest_and_no_reference_passes_and_says_so(tmp_path: Path) -> None:
    write(tmp_path, {f"{REFERENCE}AGENTS.md": "Rules.", f"{REFERENCE}test_values.py": "x = 1"})
    result = check(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "no tests/reference/MANIFEST.sha256 yet: no reference value is frozen" in result.stdout


def test_references_without_a_manifest_fail(tmp_path: Path) -> None:
    """The tool run as CI runs it, as a script, on a failing case: its exit status reaches
    the process. The other tests call its ``main``."""
    write(tmp_path, {f"{REFERENCE}s2.npz": "v1"})
    result = run_tool("check_reference_manifest.py", "--root", str(tmp_path))
    assert result.returncode == 1
    assert "holds reference files (s2.npz) but no MANIFEST.sha256" in result.stderr
    assert "python tools/make_reference.py" in result.stderr


def test_a_matching_manifest_passes(tmp_path: Path) -> None:
    write(
        tmp_path,
        {
            f"{REFERENCE}a.npz": "a",
            f"{REFERENCE}b.npz": "b",
            f"{REFERENCE}MANIFEST.sha256": line("a", "a.npz") + line("b", "b.npz"),
            f"{REFERENCE}test_values.py": "code, not a reference",
        },
    )
    result = check(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "2 reference files match tests/reference/MANIFEST.sha256" in result.stdout


def test_the_synthesis_references_have_their_own_manifest(tmp_path: Path) -> None:
    """The files of ``tests/reference/synthesis/`` are listed in the manifest of that directory,
    not in that of ``tests/reference/`` (card W2); one of them changed fails."""
    files = {
        f"{REFERENCE}a.npz": "a",
        f"{REFERENCE}MANIFEST.sha256": line("a", "a.npz"),
        f"{SYNTHESIS}s.npz": "s",
        f"{SYNTHESIS}MANIFEST.sha256": line("s", "s.npz"),
    }
    write(tmp_path, files)
    result = check(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "1 reference files match tests/reference/MANIFEST.sha256" in result.stdout
    assert "1 reference files match tests/reference/synthesis/MANIFEST.sha256" in result.stdout
    write(tmp_path, {f"{SYNTHESIS}s.npz": "edited"})
    result = check(tmp_path)
    assert result.returncode == 1
    assert "tests/reference/synthesis/s.npz does not match its checksum" in result.stderr


@pytest.mark.parametrize(
    ("files", "message"),
    [
        pytest.param(
            {"a.npz": "edited", "MANIFEST.sha256": line("a", "a.npz")},
            "a.npz does not match its checksum in MANIFEST.sha256",
            id="changed",
        ),
        pytest.param(
            {"a.npz": "a", "b.npz": "b", "MANIFEST.sha256": line("a", "a.npz")},
            "b.npz is not listed in MANIFEST.sha256",
            id="unlisted",
        ),
        pytest.param(
            {"MANIFEST.sha256": line("a", "a.npz")},
            "MANIFEST.sha256 lists a.npz, which does not exist",
            id="missing",
        ),
        pytest.param(
            {"a.npz": "a", "MANIFEST.sha256": "not a line\n"},
            "is not '<sha256>  <name>'",
            id="malformed",
        ),
    ],
)
def test_a_manifest_that_does_not_match_fails(
    tmp_path: Path, files: dict[str, str], message: str
) -> None:
    write(tmp_path, {f"{REFERENCE}{name}": content for name, content in files.items()})
    result = check(tmp_path)
    assert result.returncode == 1
    assert message in result.stderr


def build(root: Path) -> None:
    feature_branch(root, {COUNTERS_FILE: counters(1), **pyproject("1.0.0"), **references("v1")})


@pytest.fixture
def repo(tmp_path: Path, templates: Templates) -> Path:
    """A repository whose ``main`` is at version 1.0.0, with one reference file, its manifest and
    the counters at 1: a copy of one built once."""
    return templates.copy("check_reference_manifest", build, tmp_path)


def counters(statistics: int, synthesis: int = 0) -> str:
    return f"STATISTICS_REFERENCE = {statistics}\nSYNTHESIS_REFERENCE = {synthesis}\n"


def pyproject(version: str) -> dict[str, str]:
    return {"pyproject.toml": f'[project]\nname = "estel"\nversion = "{version}"\n'}


def references(content: str) -> dict[str, str]:
    return {
        f"{REFERENCE}s2.npz": content,
        f"{REFERENCE}MANIFEST.sha256": line(content, "s2.npz"),
    }


def commit(root: Path, files: dict[str, str]) -> None:
    write(root, files)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "change")


@pytest.mark.parametrize(
    ("version", "base", "head", "code", "message"),
    [
        pytest.param("1.0.0", 1, 1, 1, "went from 1 to 1", id="no-bump-fails"),
        pytest.param("1.0.0", 1, 3, 1, "it by exactly one, to 2", id="bump-by-two-fails"),
        pytest.param("1.0.0", 1, 2, 0, "bumped from 1 to 2: this needs CODEOWNER", id="bump"),
        # The counter is 0 at 1.0.0: the first change of a value after it bumps it to 1.
        pytest.param("1.0.0", 0, 0, 1, "went from 0 to 0", id="no-bump-at-0-fails"),
        pytest.param("1.0.0", 0, 1, 0, "bumped from 0 to 1: this needs CODEOWNER", id="first-bump"),
        # The gate does not read project.version: a branch that declares 0.99.0 fails all the same.
        pytest.param("0.99.0", 1, 1, 1, "went from 1 to 1", id="no-bump-below-1.0.0-fails"),
    ],
)
def test_a_reference_change_needs_a_bump_whatever_the_version(
    repo: Path, version: str, base: int, head: int, code: int, message: str
) -> None:
    if base != 1:
        git(repo, "checkout", "-q", "main")
        commit(repo, {COUNTERS_FILE: counters(base)})
        git(repo, "checkout", "-q", "feature")
        git(repo, "rebase", "-q", "main")
    commit(repo, {COUNTERS_FILE: counters(head), **pyproject(version), **references("v2")})
    result = check(repo, "--base", "main")
    assert result.returncode == code, result.stdout + result.stderr
    assert message in result.stdout + result.stderr


@pytest.mark.parametrize(
    ("statistics", "synthesis", "code", "message"),
    [
        pytest.param(1, 1, 0, "SYNTHESIS_REFERENCE bumped from 0 to 1: this needs", id="bump"),
        pytest.param(1, 0, 1, "but SYNTHESIS_REFERENCE went from 0 to 0", id="no-bump-fails"),
        pytest.param(2, 0, 1, "but SYNTHESIS_REFERENCE went from 0 to 0", id="other-counter-fails"),
    ],
)
def test_a_synthesis_reference_change_needs_a_bump_of_its_counter(
    repo: Path, statistics: int, synthesis: int, code: int, message: str
) -> None:
    """A synthesis reference changed bumps ``SYNTHESIS_REFERENCE``, and is no change of the
    reference files of ``tests/reference/`` (card W2)."""
    content = "s"
    files = {f"{SYNTHESIS}s.npz": content, f"{SYNTHESIS}MANIFEST.sha256": line(content, "s.npz")}
    commit(repo, {COUNTERS_FILE: counters(statistics, synthesis), **files})
    result = check(repo, "--base", "main")
    assert result.returncode == code, result.stdout + result.stderr
    assert message in result.stdout + result.stderr
    assert "no reference file of tests/reference/ changed" in result.stdout


def test_code_beside_the_references_is_no_reference_change(repo: Path) -> None:
    commit(repo, {f"{REFERENCE}test_values.py": "x = 2", f"{REFERENCE}AGENTS.md": "More."})
    result = check(repo, "--base", "main")
    assert result.returncode == 0, result.stderr
    assert "no reference file of tests/reference/ changed" in result.stdout
