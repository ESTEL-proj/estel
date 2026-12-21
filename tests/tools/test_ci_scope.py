"""tools/ci_scope.py skips the test suites only when every changed file is in the no-test scope
(``docs/``, ``.github/``, ``changes/``, the root ``.gitignore``, ``LICENSE``, ``NOTICE`` and
``README.md``, every ``AGENTS.md`` and ``CLAUDE.md``), and none is a file the tests read
(task T0.7)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import ci_scope
from ci_scope import github_base, inputs_read_by_tests

from .conftest import REPO, Templates, feature_branch, git, run_main, run_tool, write

# A test of the fake repository that reads a document, as tests/backend/test_protocol.py does.
READS_MATHS = 'REPO = Path(__file__).parents[1]\ntext = (REPO / "docs/maths.md").read_text()\n'
# A test of the fake repository that reads a nested AGENTS.md through a name bound to its root.
READS_BACKEND_RULES = (
    "ROOT = Path(__file__).resolve().parents[1]\n"
    "HERE = ROOT\n"
    'rules = (HERE / "src" / "estel" / "backend" / "AGENTS.md").read_text()\n'
)
# A test of the fake repository that writes agent files in a temporary repository.
WRITES_FAKE_AGENT_FILES = (
    "def test_mirrors(tmp_path):\n"
    '    write(tmp_path, {"AGENTS.md": "x", "src/estel/backend/AGENTS.md": "y"})\n'
    '    (tmp_path / "CLAUDE.md").write_text("@AGENTS.md")\n'
    '    assert (tmp_path / "README.md").exists()\n'
)


def build(root: Path) -> None:
    feature_branch(root, {"src/estel/a.py": "x = 1\n", "docs/a.md": "a", "README.md": "r"})


@pytest.fixture
def repo(tmp_path: Path, templates: Templates) -> Path:
    """A repository with a ``main`` branch and a checked-out feature branch, a copy of
    one built once."""
    return templates.copy("ci_scope", build, tmp_path)


def scope(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return run_main(ci_scope.main, "--root", str(root), *args)


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        pytest.param({"docs/a.md": "b"}, "tests=false", id="docs"),
        pytest.param({".github/workflows/t.yml": "x"}, "tests=false", id="github"),
        pytest.param({"changes/9.patch.md": "x"}, "tests=false", id="changes"),
        pytest.param(
            {"docs/a.md": "b", ".github/x": "y", "changes/9.patch.md": "z"},
            "tests=false",
            id="all-three",
        ),
        pytest.param({".gitignore": "x"}, "tests=false", id="gitignore"),
        pytest.param({"LICENSE": "x"}, "tests=false", id="license"),
        pytest.param({"NOTICE": "x"}, "tests=false", id="notice"),
        pytest.param({"README.md": "s"}, "tests=false", id="readme"),
        pytest.param({"AGENTS.md": "x", "CLAUDE.md": "@AGENTS.md\n"}, "tests=false", id="agents"),
        pytest.param(
            {"src/estel/backend/AGENTS.md": "x", "src/estel/backend/CLAUDE.md": "@AGENTS.md\n"},
            "tests=false",
            id="nested-agents",
        ),
        pytest.param(
            {"README.md": "s", "docs/a.md": "b", "changes/9.patch.md": "z", "AGENTS.md": "x"},
            "tests=false",
            id="mixed-no-test",
        ),
        pytest.param({"src/estel/a.py": "x = 2\n"}, "tests=true", id="code"),
        pytest.param({"docs/a.md": "b", "Makefile": "s"}, "tests=true", id="docs-and-makefile"),
        pytest.param({"pyproject.toml": "x"}, "tests=true", id="pyproject"),
        pytest.param({"uv.lock": "x"}, "tests=true", id="uv-lock"),
        pytest.param({".python-version": "3.12\n"}, "tests=true", id="python-version"),
        pytest.param({"api/manifest.json": "{}"}, "tests=true", id="manifest"),
        pytest.param({"src/README.md": "x"}, "tests=true", id="readme-not-at-root"),
        pytest.param({"tools/LICENSE": "x"}, "tests=true", id="license-not-at-root"),
        pytest.param({"src/estel/AGENTS.md.bak": "x"}, "tests=true", id="agents-name-in-name-only"),
        pytest.param({"src/estel/MY_AGENTS.md": "x"}, "tests=true", id="agents-suffix-only"),
        pytest.param({"docs-old/a.md": "b"}, "tests=true", id="prefix-in-name-only"),
        pytest.param({"tests/docs/a.py": "b"}, "tests=true", id="docs-not-at-root"),
    ],
)
def test_scope_of_a_change(repo: Path, files: dict[str, str], expected: str) -> None:
    write(repo, files)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "change")
    result = scope(repo, "--base", "main")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


def test_a_file_moved_into_docs_is_a_code_change(repo: Path) -> None:
    git(repo, "mv", "src/estel/a.py", "docs/a.py")
    git(repo, "commit", "-q", "-m", "move")
    assert scope(repo, "--base", "main").stdout.strip() == "tests=true"


def test_an_empty_diff_runs_the_tests(repo: Path) -> None:
    assert scope(repo, "--base", "main").stdout.strip() == "tests=true"


def test_no_base_runs_the_tests(repo: Path) -> None:
    write(repo, {"docs/a.md": "b"})
    git(repo, "commit", "-qam", "docs")
    assert scope(repo).stdout.strip() == "tests=true"


def test_an_unknown_base_fails_and_says_what_to_do(repo: Path) -> None:
    """The tool run as CI runs it, as a script, on a failing case: its exit status reaches
    the process. The other tests call its ``main``."""
    result = run_tool("ci_scope.py", "--root", str(repo), "--base", "origin/nowhere")
    assert result.returncode == 1
    assert result.stdout == ""
    assert "fetch-depth: 0" in result.stderr


def test_the_tests_of_this_repository_read_maths_md(tmp_path: Path) -> None:
    """tests/backend/test_protocol.py reads docs/maths.md: changing it runs the whole suite. The
    file is read as it is in the repository, alone, not with the whole of tests/, which took
    1.1 s of CPU on a slow runner."""
    protocol = "tests/backend/test_protocol.py"
    write(tmp_path, {protocol: (REPO / protocol).read_text()})
    assert "docs/maths.md" in inputs_read_by_tests(tmp_path)


def test_a_test_naming_no_no_test_path_is_not_parsed(tmp_path: Path) -> None:
    """A test file whose text names no path of the no-test scope is skipped before parsing."""
    write(tmp_path, {"tests/test_other.py": "def broken(:\n", "tests/test_maths.py": READS_MATHS})
    assert inputs_read_by_tests(tmp_path) == {"docs/maths.md"}


def test_a_change_to_maths_md_runs_the_tests(repo: Path) -> None:
    write(repo, {"tests/test_protocol.py": READS_MATHS, "docs/maths.md": "#### M-S1\n"})
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "a test reads maths.md")
    git(repo, "branch", "-f", "main")
    write(repo, {"docs/maths.md": "#### M-S1\n#### M-S2\n"})
    git(repo, "commit", "-qam", "maths only")
    result = scope(repo, "--base", "main")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "tests=true"
    assert "tests read docs/maths.md" in result.stderr


@pytest.mark.parametrize(
    ("test", "change", "expected"),
    [
        pytest.param(READS_MATHS, {"docs/maths.md": "b"}, "tests=true", id="one-string"),
        pytest.param(
            'p = REPO / "docs" / "guide" / "a.md"\n',
            {"docs/guide/a.md": "b"},
            "tests=true",
            id="joined-parts",
        ),
        pytest.param(READS_MATHS, {"docs/other.md": "b"}, "tests=false", id="unread-document"),
        pytest.param(
            'text = (REPO / "README.md").read_text()\n',
            {"README.md": "b"},
            "tests=true",
            id="root-file-joined-to-repo",
        ),
        pytest.param(
            'text = Path("LICENSE").read_text()\n', {"LICENSE": "b"}, "tests=true", id="root-file"
        ),
        pytest.param(
            READS_BACKEND_RULES,
            {"src/estel/backend/AGENTS.md": "b"},
            "tests=true",
            id="nested-agents-read",
        ),
        pytest.param(
            READS_BACKEND_RULES,
            {"src/estel/engines/AGENTS.md": "b"},
            "tests=false",
            id="nested-agents-unread",
        ),
        pytest.param(
            WRITES_FAKE_AGENT_FILES,
            {
                "AGENTS.md": "b",
                "CLAUDE.md": "@AGENTS.md\n",
                "README.md": "b",
                "src/estel/backend/AGENTS.md": "b",
            },
            "tests=false",
            id="fake-files-in-a-temporary-repository",
        ),
    ],
)
def test_files_named_by_tests(repo: Path, test: str, change: dict[str, str], expected: str) -> None:
    write(repo, {"tests/test_reads.py": test})
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "a test reads a document")
    git(repo, "branch", "-f", "main")
    write(repo, change)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "docs only")
    assert scope(repo, "--base", "main").stdout.strip() == expected


def test_deleting_a_document_the_tests_read_runs_the_tests(repo: Path) -> None:
    write(repo, {"tests/test_protocol.py": READS_MATHS, "docs/maths.md": "#### M-S1\n"})
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "a test reads maths.md")
    git(repo, "branch", "-f", "main")
    git(repo, "rm", "-q", "docs/maths.md")
    git(repo, "commit", "-q", "-m", "drop maths.md")
    assert scope(repo, "--base", "main").stdout.strip() == "tests=true"


# ---------------------------------------------------------------- --github


def event(tmp_path: Path, payload: object) -> str:
    """The path of a GitHub event payload holding ``payload`` (a string: written as it is)."""
    path = tmp_path / "event.json"
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
    return str(path)


NO_PAYLOAD = object()


ON_MAIN = {"repository": {"default_branch": "main"}}


@pytest.mark.parametrize(
    ("env", "payload", "expected"),
    [
        pytest.param(
            {"GITHUB_EVENT_NAME": "pull_request", "GITHUB_BASE_REF": "main"},
            ON_MAIN,
            "origin/main",
            id="pull-request",
        ),
        pytest.param(
            {"GITHUB_EVENT_NAME": "pull_request", "GITHUB_BASE_REF": "release"},
            ON_MAIN,
            "origin/release",
            id="pull-request-into-another-branch",
        ),
        pytest.param(
            {"GITHUB_EVENT_NAME": "push", "GITHUB_REF_NAME": "main"}, ON_MAIN, None, id="push"
        ),
        pytest.param(
            {"GITHUB_EVENT_NAME": "schedule", "GITHUB_REF_NAME": "main"},
            ON_MAIN,
            None,
            id="nightly",
        ),
        pytest.param(
            {"GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_REF_NAME": "feature"},
            ON_MAIN,
            "origin/main",
            id="by-hand-on-a-branch",
        ),
        pytest.param(
            {"GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_REF_NAME": "feature"},
            {},
            None,
            id="no-default-branch-runs-everything",
        ),
        pytest.param(
            {"GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_REF_NAME": "main"},
            ON_MAIN,
            None,
            id="by-hand-on-main",
        ),
        pytest.param(
            {"GITHUB_EVENT_NAME": "pull_request"}, ON_MAIN, None, id="no-base-runs-everything"
        ),
        pytest.param(
            {"GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_REF_NAME": "feature"},
            NO_PAYLOAD,
            None,
            id="no-payload-runs-everything",
        ),
        pytest.param(
            {"GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_REF_NAME": "feature"},
            "{not json",
            None,
            id="malformed-payload-runs-everything",
        ),
        pytest.param(
            {"GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_REF_NAME": "feature"},
            ["main"],
            None,
            id="payload-not-a-mapping-runs-everything",
        ),
        pytest.param(
            {"GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_REF_NAME": "feature"},
            {"repository": None},
            None,
            id="no-repository-runs-everything",
        ),
    ],
)
def test_github_base(
    tmp_path: Path, env: dict[str, str], payload: object, expected: str | None
) -> None:
    if payload is not NO_PAYLOAD:
        env = {**env, "GITHUB_EVENT_PATH": event(tmp_path, payload)}
    assert github_base(env) == expected


@pytest.mark.parametrize(
    ("event_name", "ref", "expected"),
    [
        pytest.param("pull_request", "", "tests=false", id="pull-request-docs-only"),
        pytest.param("push", "main", "tests=true", id="push-to-main"),
    ],
)
def test_the_github_flag_compares_with_the_base_of_the_run(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    event_name: str,
    ref: str,
    expected: str,
) -> None:
    write(repo, {"docs/a.md": "b"})
    git(repo, "commit", "-qam", "docs")
    git(repo, "update-ref", "refs/remotes/origin/main", "main")
    monkeypatch.setenv("GITHUB_EVENT_NAME", event_name)
    monkeypatch.setenv("GITHUB_BASE_REF", "main")
    monkeypatch.setenv("GITHUB_REF_NAME", ref)
    monkeypatch.setenv("GITHUB_EVENT_PATH", event(repo / ".git", ON_MAIN))  # untracked
    assert ci_scope.main(["--github", "--root", str(repo)]) == 0
    assert capsys.readouterr().out.strip() == expected


def test_the_github_flag_and_a_base_exclude_each_other() -> None:
    with pytest.raises(SystemExit):
        ci_scope.main(["--github", "--base", "origin/main"])
