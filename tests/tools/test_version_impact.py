"""tools/version_impact.py fails when the declared bump is below the required one, and when the
reference counters and the references do not move together (reference, §7.2)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import version_impact
from version_impact import next_version

from .conftest import Templates, feature_branch, git, run_main, run_tool, write

API = {"estel.f": {"kind": "function", "signature": "(x)"}}
COUNTERS_FILE = "src/estel/_reference.py"


def counters(statistics: int | str = 3, synthesis: int | str = 1) -> str:
    return f"STATISTICS_REFERENCE = {statistics}\nSYNTHESIS_REFERENCE = {synthesis}\n"


def manifest(public: dict[str, dict[str, str]]) -> str:
    return json.dumps({"schema": 1, "public": public})


BASE = {
    "pyproject.toml": '[project]\nname = "estel"\nversion = "1.2.0"\n',
    "api/manifest.json": manifest(API),
    "tests/reference/s2.npz": "v1",
    COUNTERS_FILE: counters(),
    "changes/.gitkeep": "",
    "README.md": "x",
}


def build(root: Path) -> None:
    feature_branch(root, BASE)


@pytest.fixture
def repo(tmp_path: Path, templates: Templates) -> Path:
    """A repository with a ``main`` branch and a checked-out feature branch, a copy of
    one built once."""
    return templates.copy("version_impact", build, tmp_path)


def commit(root: Path, files: dict[str, str]) -> None:
    write(root, files)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "change")


def impact(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return run_main(version_impact.main, "--base", "main", "--root", str(root), *args)


def test_docs_change_with_patch_fragment_passes(repo: Path) -> None:
    commit(repo, {"README.md": "y", "changes/7.patch.md": "Docs."})
    result = impact(repo, "--pr", "7")
    assert result.returncode == 0, result.stderr
    assert "required bump: patch" in result.stdout


def test_added_entry_with_minor_fragment_passes(repo: Path) -> None:
    api = {**API, "estel.g": {"kind": "function", "signature": "()"}}
    commit(repo, {"api/manifest.json": manifest(api), "changes/7.minor.md": "Add g."})
    result = impact(repo, "--pr", "7")
    assert result.returncode == 0, result.stderr
    assert "minor: estel.g added" in result.stdout


@pytest.mark.parametrize(
    "labels",
    [pytest.param((), id="no-label"), pytest.param(("--labels", "bench"), id="bench-label")],
)
def test_github_only_change_needs_no_fragment(repo: Path, labels: tuple[str, ...]) -> None:
    commit(
        repo,
        {
            ".github/workflows/tier0.yml": "on: push\n",
            ".github/dependabot.yml": "version: 2\n",
        },
    )
    result = impact(repo, "--pr", "7", *labels)
    assert result.returncode == 0, result.stderr
    assert "required bump: none (no package change)" in result.stdout
    assert "needs CODEOWNER approval" in result.stdout
    assert ("`bench` label is ignored" in result.stdout) == bool(labels)


def test_github_only_deletion_needs_no_fragment(repo: Path) -> None:
    commit(repo, {".github/old.yml": "x"})
    git(repo, "checkout", "-q", "-B", "main")
    git(repo, "checkout", "-q", "-b", "drop-old")
    git(repo, "rm", "-q", ".github/old.yml")
    git(repo, "commit", "-q", "-m", "drop")
    result = impact(repo, "--pr", "7")
    assert result.returncode == 0, result.stderr
    assert "no package change" in result.stdout


@pytest.mark.parametrize(
    "files",
    [
        pytest.param(
            {".github/workflows/tier0.yml": "on: push\n", "README.md": "y"},
            id="github-and-docs",
        ),
        pytest.param({"tools/github/x.py": "", "docs/.github.md": "x"}, id="github-in-name-only"),
    ],
)
def test_github_exemption_needs_every_file_under_github(repo: Path, files: dict[str, str]) -> None:
    commit(repo, files)
    result = impact(repo, "--pr", "7")
    assert result.returncode == 1
    assert "No news fragment. Add changes/7.patch.md" in result.stderr
    assert "no package change" not in result.stdout


def test_empty_diff_still_needs_a_fragment(repo: Path) -> None:
    """The tool run as CI runs it, as a script, on a failing case: its exit status reaches
    the process. The other tests call its ``main``."""
    git(repo, "commit", "-q", "--allow-empty", "-m", "empty")
    result = run_tool("version_impact.py", "--base", "main", "--root", str(repo), "--pr", "7")
    assert result.returncode == 1
    assert "No news fragment" in result.stderr


@pytest.mark.parametrize(
    ("files", "args", "message"),
    [
        pytest.param(
            {"README.md": "y"},
            ("--pr", "7"),
            "No news fragment. Add changes/7.patch.md",
            id="no-fragment",
        ),
        pytest.param(
            {
                "api/manifest.json": manifest(
                    {**API, "estel.g": {"kind": "function", "signature": "()"}}
                ),
                "changes/7.patch.md": "Add g.",
            },
            ("--pr", "7"),
            "declares a patch change, but the change requires minor",
            id="added-entry-declared-patch",
        ),
        pytest.param(
            {"api/manifest.json": manifest({}), "changes/7.minor.md": "Drop f."},
            ("--pr", "7"),
            "declares a minor change, but the change requires major",
            id="removed-entry-declared-minor",
        ),
        pytest.param(
            {
                "api/manifest.json": manifest(
                    {"estel.f": {"kind": "function", "signature": "(x, y)"}}
                ),
                "changes/7.minor.md": "Change f.",
            },
            ("--pr", "7"),
            "declares a minor change, but the change requires major",
            id="changed-signature-declared-minor",
        ),
        pytest.param(
            {"README.md": "y", "changes/7.patch.md": "Faster."},
            ("--pr", "7", "--labels", "bench"),
            "declares a patch change, but the change requires minor",
            id="bench-label-declared-patch",
        ),
        pytest.param(
            {"tests/reference/s2.npz": "v2", "changes/7.patch.md": "Oops."},
            ("--pr", "7"),
            "but STATISTICS_REFERENCE went from 3 to 3; it must increase by exactly one, to 4",
            id="reference-changed-without-bump",
        ),
        pytest.param(
            {"tests/reference/s2.npz": "v2", "changes/7.patch.md": "Oops."},
            ("--pr", "7", "--labels", "major"),
            "but STATISTICS_REFERENCE went from 3 to 3; it must increase by exactly one, to 4",
            id="major-label-does-not-replace-bump",
        ),
        pytest.param(
            {
                "tests/reference/s2.npz": "v2",
                COUNTERS_FILE: counters(statistics=5),
                "changes/7.patch.md": "Jump.",
            },
            ("--pr", "7"),
            "but STATISTICS_REFERENCE went from 3 to 5; it must increase by exactly one, to 4",
            id="reference-changed-bump-by-two",
        ),
        # A patch leaves reference values unchanged (reference, §7.1).
        pytest.param(
            {
                "tests/reference/s2.npz": "v2",
                COUNTERS_FILE: counters(statistics=4),
                "changes/7.patch.md": "New references.",
            },
            ("--pr", "7"),
            "declares a patch change, but the change requires minor. Rename the fragment to "
            "<PR>.minor.md",
            id="counter-bump-declared-patch",
        ),
        pytest.param(
            {COUNTERS_FILE: counters(statistics=4), "changes/7.patch.md": "Bump."},
            ("--pr", "7"),
            "STATISTICS_REFERENCE changed from 3 to 4, but tests/reference/ did not change",
            id="bump-without-reference-change",
        ),
        pytest.param(
            {COUNTERS_FILE: counters(statistics=2), "changes/7.patch.md": "Down."},
            ("--pr", "7"),
            "STATISTICS_REFERENCE changed from 3 to 2, but tests/reference/ did not change",
            id="counter-decreased",
        ),
        pytest.param(
            {COUNTERS_FILE: counters(synthesis=2), "changes/7.patch.md": "Bump."},
            ("--pr", "7"),
            "SYNTHESIS_REFERENCE changed from 1 to 2, but tests/reference/synthesis/ did not "
            "change",
            id="synthesis-bump-without-references",
        ),
        # A synthesis reference is a reference of SYNTHESIS_REFERENCE alone (card W2).
        pytest.param(
            {
                "tests/reference/synthesis/s.npz": "v2",
                COUNTERS_FILE: counters(statistics=4),
                "changes/7.minor.md": "The wrong counter.",
            },
            ("--pr", "7"),
            "tests/reference/synthesis/ changed (tests/reference/synthesis/s.npz) but "
            "SYNTHESIS_REFERENCE went from 1 to 1; it must increase by exactly one, to 2",
            id="synthesis-reference-changed-with-the-other-counter",
        ),
        pytest.param(
            {COUNTERS_FILE: counters(statistics="3 + 1"), "changes/7.patch.md": "Expr."},
            ("--pr", "7"),
            "STATISTICS_REFERENCE = 3 + 1 is not an integer literal",
            id="counter-not-a-literal",
        ),
        pytest.param(
            {COUNTERS_FILE: "SYNTHESIS_REFERENCE = 1\n", "changes/7.patch.md": "Drop."},
            ("--pr", "7"),
            "STATISTICS_REFERENCE is missing",
            id="counter-missing",
        ),
        pytest.param(
            {"README.md": "y", "changes/fix.patch.md": "Docs."},
            ("--pr", "7"),
            "changes/fix.patch.md is not a valid news fragment",
            id="misnamed-fragment",
        ),
        pytest.param(
            {"README.md": "y", "changes/8.patch.md": "Docs."},
            ("--pr", "7"),
            "names PR 8, but this is PR 7",
            id="fragment-for-another-pr",
        ),
    ],
)
def test_crafted_violation_fails(
    repo: Path, files: dict[str, str], args: tuple[str, ...], message: str
) -> None:
    commit(repo, files)
    result = impact(repo, *args)
    assert result.returncode == 1
    assert message in result.stderr


LOWERED = "major lowered to minor by the label minor-api-break, set by a maintainer"


@pytest.mark.parametrize("label", [False, True], ids=["no-label", "minor-api-break"])
def test_removed_entry_in_a_minor_needs_the_label(repo: Path, label: bool) -> None:
    """In step 2, a public name removed may ship in a minor when a maintainer sets the label
    ``minor-api-break`` (docs/policy/VERSIONING.md); the reason says the label lowered it."""
    commit(repo, {"api/manifest.json": manifest({}), "changes/7.minor.md": "Drop f."})
    result = impact(repo, "--pr", "7", *(("--labels", "minor-api-break") if label else ()))
    assert result.returncode == (0 if label else 1), result.stderr
    assert (f"minor: estel.f removed from api/manifest.json ({LOWERED})" in result.stdout) is label
    assert ("requires major" in result.stderr) is not label


def test_minor_api_break_lowers_nothing_else(repo: Path) -> None:
    """With the label, the removed entry is lowered, and a change of references without its
    counter bump still fails as it did."""
    commit(
        repo,
        {
            "api/manifest.json": manifest({}),
            "tests/reference/s2.npz": "v2",
            "changes/7.minor.md": "Drop f.",
        },
    )
    result = impact(repo, "--pr", "7", "--labels", "minor-api-break")
    assert result.returncode == 1
    assert LOWERED in result.stdout
    assert "but STATISTICS_REFERENCE went from 3 to 3; it must increase by exactly one, to 4" in (
        result.stderr
    )


def test_minor_api_break_without_a_manifest_change_is_noted(repo: Path) -> None:
    commit(repo, {"README.md": "y", "changes/7.patch.md": "Docs."})
    result = impact(repo, "--pr", "7", "--labels", "minor-api-break")
    assert result.returncode == 0, result.stderr
    assert "required bump: patch" in result.stdout
    assert (
        "the label minor-api-break has no effect: no entry of api/manifest.json is removed or "
        "changed. It can be removed." in result.stdout
    )


def test_counter_file_deleted_fails(repo: Path) -> None:
    git(repo, "rm", "-q", COUNTERS_FILE)
    commit(repo, {"changes/7.patch.md": "Drop counters."})
    result = impact(repo, "--pr", "7")
    assert result.returncode == 1
    assert f"{COUNTERS_FILE} is missing. Restore it from main." in result.stderr


def test_reference_change_with_bump_by_one_passes(repo: Path) -> None:
    """A change of reference values requires a minor, not a major: the maintainers decide."""
    commit(
        repo,
        {
            "tests/reference/s2.npz": "v2",
            COUNTERS_FILE: counters(statistics=4),
            "changes/7.minor.md": "New references.",
        },
    )
    result = impact(repo, "--pr", "7")
    assert result.returncode == 0, result.stderr
    assert "required bump: minor" in result.stdout
    assert "STATISTICS_REFERENCE bumped from 3 to 4" in result.stdout


def test_synthesis_reference_change_bumps_its_own_counter(repo: Path) -> None:
    """The synthesis references, in ``tests/reference/synthesis/``, their manifest included, move
    with ``SYNTHESIS_REFERENCE`` and leave ``STATISTICS_REFERENCE`` as it is (card W2)."""
    commit(
        repo,
        {
            "tests/reference/synthesis/synthesis_2d.npz": "v1",
            "tests/reference/synthesis/MANIFEST.sha256": "a line\n",
            COUNTERS_FILE: counters(synthesis=2),
            "changes/7.minor.md": "New synthesis references.",
        },
    )
    result = impact(repo, "--pr", "7")
    assert result.returncode == 0, result.stderr
    assert "required bump: minor" in result.stdout
    assert "SYNTHESIS_REFERENCE bumped from 1 to 2 with tests/reference/synthesis/" in result.stdout
    assert "STATISTICS_REFERENCE" not in result.stdout + result.stderr


@pytest.mark.parametrize(
    ("files", "message"),
    [
        pytest.param(
            {"tests/reference/s2.npz": "v2"},
            "but STATISTICS_REFERENCE went from 3 to 3; it must increase by exactly one, to 4",
            id="reference-changed-without-bump",
        ),
        pytest.param(
            {COUNTERS_FILE: counters(statistics=4)},
            "STATISTICS_REFERENCE changed from 3 to 4, but tests/reference/ did not change",
            id="bump-without-reference",
        ),
    ],
)
def test_mismatch_fails_whatever_the_version(
    repo: Path, files: dict[str, str], message: str
) -> None:
    """A PR that declares a version below 1.0.0 is gated all the same."""
    commit(
        repo,
        {
            "pyproject.toml": '[project]\nname = "estel"\nversion = "0.99.0"\n',
            **files,
            "changes/7.minor.md": "Draft references.",
        },
    )
    result = impact(repo, "--pr", "7")
    assert result.returncode == 1
    assert message in result.stderr


def test_code_beside_the_references_is_not_a_reference(repo: Path) -> None:
    """The tests of the reference values and the context files live in ``tests/reference/``:
    changing them needs no bump, even from 1.0.0 (the fixture's version is 1.2.0)."""
    commit(
        repo,
        {
            "tests/reference/test_reference.py": "x = 1\n",
            "tests/reference/AGENTS.md": "Rules.\n",
            "changes/7.patch.md": "Tests.",
        },
    )
    result = impact(repo, "--pr", "7")
    assert result.returncode == 0, result.stderr
    assert "REFERENCE" not in result.stdout + result.stderr


def test_counters_absent_on_base_count_as_zero(tmp_path: Path) -> None:
    feature_branch(
        tmp_path,
        {
            "pyproject.toml": '[project]\nname = "estel"\nversion = "1.0.0"\n',
            "tests/reference/s2.npz": "v1",
            "changes/.gitkeep": "",
        },
    )
    commit(tmp_path, {COUNTERS_FILE: counters(0, 0), "changes/7.patch.md": "Add counters."})
    result = impact(tmp_path, "--pr", "7")
    assert result.returncode == 0, result.stderr
    assert "REFERENCE" not in result.stdout + result.stderr


def release_entry(version: str) -> str:
    return f"## ESTEL {version} (2026-12-15)\n\nReference counters: statistics 3, synthesis 1\n"


PLAIN = "# Changelog\n\n<!-- towncrier release notes start -->\n"
# The header of CHANGELOG.md shows the form of an entry in a code block: no entry.
FENCED = (
    f"# Changelog\n\n```markdown\n{release_entry('1.3.0')}```\n\n"
    "<!-- towncrier release notes start -->\n"
)


FRAGMENTS = ("changes/5.patch.md",)


def on_main(
    templates: Templates,
    repo: Path,
    files: dict[str, str],
    fragments: tuple[str, ...] = FRAGMENTS,
) -> None:
    """Merge ``files`` and the ``fragments`` into ``main``, then branch ``release`` off it.
    ``repo`` becomes a copy of that repository, built once for each ``files`` and
    ``fragments``."""

    def merged(root: Path) -> None:
        templates.copy("version_impact", build, root)
        commit(root, {**files, **{path: "An earlier change." for path in fragments}})
        git(root, "checkout", "-q", "main")
        git(root, "merge", "-q", "--no-ff", "-m", "merge", "feature")
        git(root, "checkout", "-q", "-b", "release")

    shutil.rmtree(repo)
    templates.copy(f"version_impact on main {sorted(files.items())} {fragments}", merged, repo)


def release(
    repo: Path,
    version: str,
    header: str,
    extra: dict[str, str] | None = None,
    keep: bool = False,
    fragments: tuple[str, ...] = FRAGMENTS,
) -> None:
    """The release PR of ``version``: the ``fragments`` removed (unless ``keep``), the version
    and its entry."""
    if not keep:
        git(repo, "rm", "-q", *fragments)
    commit(
        repo,
        {
            "pyproject.toml": f'[project]\nname = "estel"\nversion = "{version}"\n',
            "CHANGELOG.md": f"{header}\n{release_entry(version)}",
            **(extra or {}),
        },
    )


@pytest.mark.parametrize(
    ("header", "version"),
    [
        pytest.param(PLAIN, "1.3.0", id="plain"),
        pytest.param(FENCED, "1.3.0", id="fenced-example"),
        pytest.param(PLAIN, "1.3.0rc1", id="release-candidate"),
    ],
)
def test_release_pr_needs_no_fragment(
    templates: Templates, repo: Path, header: str, version: str
) -> None:
    """A release PR changes ``project.version`` and adds that version's entry to
    ``CHANGELOG.md``, which replaces the fragments it removes."""
    on_main(templates, repo, {"CHANGELOG.md": header})
    release(repo, version, header)
    result = impact(repo, "--pr", "9")
    assert result.returncode == 0, result.stderr
    assert f"release PR of {version}" in result.stdout


@pytest.mark.parametrize(
    ("files", "hint"),
    [
        pytest.param(
            {"pyproject.toml": '[project]\nname = "estel"\nversion = "1.3.0"\n'},
            True,
            id="version-without-entry",
        ),
        pytest.param({"CHANGELOG.md": PLAIN + release_entry("1.3.0")}, False, id="entry-only"),
        pytest.param(
            {
                "pyproject.toml": '[project]\nname = "estel"\nversion = "1.4.0"\n',
                "CHANGELOG.md": PLAIN + release_entry("1.3.0"),
            },
            True,
            id="entry-of-another-version",
        ),
    ],
)
def test_only_a_release_pr_is_spared_the_fragment(
    repo: Path, files: dict[str, str], hint: bool
) -> None:
    commit(repo, files)
    result = impact(repo, "--pr", "9")
    assert result.returncode == 1
    assert "No news fragment" in result.stderr
    assert ("If this is the release PR of" in result.stderr) is hint


def test_an_entry_already_on_main_is_no_release(templates: Templates, repo: Path) -> None:
    on_main(templates, repo, {"CHANGELOG.md": PLAIN + release_entry("1.3.0")})
    commit(repo, {"pyproject.toml": '[project]\nname = "estel"\nversion = "1.3.0"\n'})
    result = impact(repo, "--pr", "9")
    assert result.returncode == 1
    assert "No news fragment" in result.stderr
    assert "already in CHANGELOG.md on the base branch, so this is no release PR" in result.stderr


@pytest.mark.parametrize(
    ("extra", "keep", "left"),
    [
        pytest.param(
            {"changes/9.patch.md": "The release."}, False, "changes/9.patch.md", id="added"
        ),
        pytest.param({}, True, "changes/5.patch.md", id="left-on-main"),
        pytest.param(
            {"changes/r.patch.md": "Misnamed."}, False, "changes/r.patch.md", id="misnamed"
        ),
    ],
)
def test_release_pr_leaves_no_fragment(
    templates: Templates, repo: Path, extra: dict[str, str], keep: bool, left: str
) -> None:
    """A fragment in ``changes/`` after the release PR would come back in the next release's
    notes: the PR removes it, whatever its name, and is told only that."""
    on_main(templates, repo, {"CHANGELOG.md": PLAIN})
    release(repo, "1.3.0", PLAIN, extra, keep=keep)
    result = impact(repo, "--pr", "9")
    assert result.returncode == 1
    assert "A release PR removes every news fragment" in result.stderr
    assert f"Remove {left}," in result.stderr
    assert "Name it" not in result.stderr


@pytest.mark.parametrize(
    ("extra", "others", "fragment"),
    [
        pytest.param({"uv.lock": "estel 1.3.0\n"}, None, False, id="uv-lock-records-the-version"),
        pytest.param({"README.md": "y"}, "README.md", False, id="patch"),
        pytest.param(
            {
                "api/manifest.json": manifest({}),
                "tests/reference/s2.npz": "v2",
                COUNTERS_FILE: counters(statistics=4),
                "changes/9.patch.md": "The release.",
            },
            f"api/manifest.json, {COUNTERS_FILE}, tests/reference/s2.npz",
            True,
            id="major-minor-and-fragment",
        ),
    ],
)
def test_release_pr_changes_no_other_file(
    templates: Templates, repo: Path, extra: dict[str, str], others: str | None, fragment: bool
) -> None:
    """A release PR changes no file but ``pyproject.toml``, ``uv.lock``, ``CHANGELOG.md`` and the
    fragments it removes; every error of a release PR shows at once, with what to do."""
    on_main(templates, repo, {"CHANGELOG.md": PLAIN})
    release(repo, "1.3.0", PLAIN, extra)
    result = impact(repo, "--pr", "9")
    assert result.returncode == (0 if others is None else 1), result.stderr
    if others is not None:
        assert f"Move the changes of {others} to a PR of its own" in result.stderr
    assert ("A release PR removes every news fragment" in result.stderr) is fragment


def test_release_pr_carries_no_bench_label(templates: Templates, repo: Path) -> None:
    on_main(templates, repo, {"CHANGELOG.md": PLAIN})
    release(repo, "1.3.0", PLAIN)
    result = impact(repo, "--pr", "9", "--labels", "bench")
    assert result.returncode == 1
    assert "a release PR carries no change of its own" in result.stderr
    assert "Remove the `bench` label" in result.stderr


@pytest.mark.parametrize(
    ("base", "fragments", "version", "message"),
    [
        pytest.param(
            "1.0.0",
            ("changes/5.patch.md", "changes/6.minor.md"),
            "1.0.1",
            "below 1.1.0, the next minor from 1.0.0, the version of the base branch: it removes "
            "changes/6.minor.md, which declares a minor change. Declare 1.1.0",
            id="minor-released-as-patch",
        ),
        pytest.param(
            "1.0.0",
            ("changes/6.minor.md", "changes/7.major.md"),
            "1.1.0",
            "below 2.0.0, the next major from 1.0.0",
            id="major-released-as-minor",
        ),
        pytest.param("1.0.0", ("changes/6.minor.md",), "1.1.0", None, id="minor-as-minor"),
        # A pre-release of the version required is below it (PEP 440)...
        pytest.param("1.0.0", ("changes/6.minor.md",), "1.1.0rc1", "below 1.1.0", id="rc-below"),
        # ... and after a pre-release, its release comes first (semantic versioning).
        pytest.param("1.1.0rc1", ("changes/5.patch.md",), "1.1.0", None, id="release-after-rc"),
    ],
)
def test_release_version_is_at_least_what_its_fragments_require(
    templates: Templates,
    repo: Path,
    base: str,
    fragments: tuple[str, ...],
    version: str,
    message: str | None,
) -> None:
    """From 1.0.0, a release PR removing a minor fragment releases at least 1.1.0."""
    pyproject = {"pyproject.toml": f'[project]\nname = "estel"\nversion = "{base}"\n'}
    on_main(templates, repo, {"CHANGELOG.md": PLAIN, **pyproject}, fragments)
    release(repo, version, PLAIN, fragments=fragments)
    result = impact(repo, "--pr", "9")
    assert result.returncode == (0 if message is None else 1), result.stderr
    assert f"release PR of {version}" in result.stdout
    if message is not None:
        assert message in result.stderr


@pytest.mark.parametrize(
    ("version", "level", "expected"),
    [
        ("1.1.0rc1", "minor", "1.1.0"),
        ("1.1.1rc1", "minor", "1.2.0"),
        ("2.0.0rc1", "major", "2.0.0"),
        ("1.1.0rc1", "major", "2.0.0"),
    ],
)
def test_next_version_after_a_pre_release(version: str, level: str, expected: str) -> None:
    """After a pre-release, its release comes first when it is of that level (the patch is
    tested through a release PR above)."""
    assert next_version(version, level) == expected
