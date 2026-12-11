"""tools/check_test_changes.py fails a pull request that lowers the number of tests, adds a skip
or an xfail, takes a test out of the fast tier or raises a tolerance, unless it has the label
``test-change`` (reference, §5.3)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

import check_test_changes
from check_test_changes import (
    LABEL,
    SHOWN,
    TOLERANCES,
    Report,
    collect,
    compare_counts,
    compare_fast,
    compare_skips,
    compare_tolerances,
    skips,
)

from .conftest import git, write

HEADER = "import unittest\n\nimport pytest\n\n"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            '@pytest.mark.skip(reason="r")\ndef test_a(): pass\n',
            ["pytest.mark.skip(reason='r')"],
            id="skip-marker",
        ),
        pytest.param(
            "@pytest.mark.xfail\ndef test_a(): pass\n", ["pytest.mark.xfail"], id="bare-xfail"
        ),
        pytest.param(
            '@pytest.mark.skipif(True, reason="r")\ndef test_a(): pass\n',
            ["pytest.mark.skipif(True, reason='r')"],
            id="skipif-marker",
        ),
        pytest.param('def test_a():\n    pytest.skip("r")\n', ["pytest.skip('r')"], id="skip-call"),
        pytest.param(
            'def test_a():\n    pytest.xfail("r")\n', ["pytest.xfail('r')"], id="xfail-call"
        ),
        pytest.param(
            'hp = pytest.importorskip("healpy")\n', ["pytest.importorskip('healpy')"], id="import"
        ),
        pytest.param(
            '@unittest.skip("r")\ndef test_a(): pass\n', ["unittest.skip('r')"], id="unittest"
        ),
        pytest.param(
            "@pytest.mark.parametrize('x', [pytest.param(1, marks=pytest.mark.skip)])\n"
            "def test_a(x): pass\n",
            ["pytest.mark.skip"],
            id="marks-of-a-param",
        ),
        pytest.param(
            'only = pytest.mark.skipif(True, reason="r")\n\n\n@only\ndef test_a(): pass\n\n\n'
            "@only\ndef test_b(): pass\n",
            ["only", "only", "pytest.mark.skipif(True, reason='r')"],
            id="alias-and-its-uses",
        ),
        pytest.param(
            'collect_ignore = ["test_x.py"]\n', ["collect_ignore = ['test_x.py']"], id="ignore"
        ),
        pytest.param(
            'collect_ignore.append("test_x.py")\n',
            ["collect_ignore.append('test_x.py')"],
            id="ignore-append",
        ),
        pytest.param(
            'collect_ignore_glob += ["test_*.py"]\n',
            ["collect_ignore_glob += ['test_*.py']"],
            id="ignore-glob-extended",
        ),
        pytest.param(
            "@pytest.mark.slow\ndef test_a():\n    with pytest.raises(ValueError):\n"
            "        skip = 1  # fmt: skip\n",
            [],
            id="not-a-skip",
        ),
    ],
)
def test_skips_finds_every_kind(source: str, expected: list[str]) -> None:
    found = skips(HEADER + source, "tests/test_x.py")
    assert sorted(key for key, places in found.items() for _ in places) == sorted(expected)


def test_skips_name_their_places() -> None:
    found = skips(HEADER + 'def test_a():\n    pytest.skip("r")\n', "tests/test_x.py")
    assert found == {"pytest.skip('r')": ["tests/test_x.py:6"]}


SKIP = "pytest.skip('r')"
SKIPPED_A = 'import pytest\n\n@pytest.mark.skip(reason="r")\ndef test_a(): pass\n'


@pytest.mark.parametrize(
    ("base", "head", "new"),
    [
        pytest.param({}, {SKIP: ["tests/a.py:3"]}, True, id="added"),
        pytest.param({SKIP: ["tests/a.py:3"]}, {SKIP: ["tests/b.py:9"]}, False, id="moved"),
        pytest.param(
            {SKIP: ["tests/a.py:3"]}, {SKIP: ["tests/a.py:3", "tests/b.py:9"]}, True, id="one-more"
        ),
        pytest.param({SKIP: ["tests/a.py:3"]}, {"pytest.skip('s')": ["a"]}, True, id="new-reason"),
        pytest.param({SKIP: ["tests/a.py:3"]}, {}, False, id="removed"),
    ],
)
def test_compare_skips(base: dict[str, list[str]], head: dict[str, list[str]], new: bool) -> None:
    report = Report()
    compare_skips(base, head, report, labelled=False)
    assert bool(report.errors) is new
    assert not report.notes
    if new:
        assert "new skip or xfail" in report.errors[0]
        assert f"label `{LABEL}`" in report.errors[0]


def test_compare_skips_with_the_label_is_a_note() -> None:
    report = Report()
    compare_skips({}, {SKIP: ["tests/a.py:3"]}, report, labelled=True)
    assert not report.errors
    assert "tests/a.py:3" in report.notes[0]


@pytest.mark.parametrize(
    ("base", "head", "fails"),
    [
        pytest.param({"t::a", "t::b"}, {"t::a"}, True, id="one-less"),
        pytest.param({"t::a", "t::b"}, {"t::a", "t::c"}, False, id="renamed"),
        pytest.param({"t::a"}, {"t::a", "t::b"}, False, id="one-more"),
    ],
)
def test_compare_counts(base: set[str], head: set[str], fails: bool) -> None:
    report = Report()
    compare_counts(base, head, report, labelled=False, backend="jax")
    assert bool(report.errors) is fails
    if fails:
        assert "on jax drops from 2 to 1" in report.errors[0]
        assert "t::b" in report.errors[0]
        assert "ask a maintainer" in report.errors[0]
    gone = sorted(base - head)
    assert bool(gone) is any("t::b" in line for line in report.errors + report.notes)


def test_compare_counts_lists_the_first_tests_only() -> None:
    report = Report()
    compare_counts({f"t::{i:02}" for i in range(SHOWN + 3)}, set(), report, True, "torch")
    assert not report.errors
    assert "and 3 more" in report.notes[0]


@pytest.mark.parametrize(
    ("head", "head_full", "said"),
    [
        pytest.param(
            {"t::a"},
            {"t::a", "t::b"},
            "still collected in the full tier (marked slow or serial, or its mark dtype or "
            "jax_smoke removed): t::b.",
            id="left",
        ),
        pytest.param(
            {"t::a"}, {"t::a"}, "no longer collected (renamed or removed): t::b.", id="gone"
        ),
        pytest.param({"t::a", "t::b", "t::c"}, {"t::a", "t::b", "t::c"}, "", id="one-more"),
    ],
)
def test_compare_fast(head: set[str], head_full: set[str], said: str) -> None:
    """A test of the base's fast tier that is not in the head's fails, named, whether it is
    still in the head's full tier or not."""
    report = Report()
    compare_fast({"t::a", "t::b"}, head, head_full, report, labelled=False, backend="jax")
    assert bool(report.errors) is bool(said)
    assert not report.notes
    if said:
        assert "the head's fast tier on jax lacks 1 of the base's tests" in report.errors[0]
        assert said in report.errors[0]
        assert "ask a maintainer" in report.errors[0]


def test_compare_fast_names_every_test() -> None:
    report = Report()
    left = {f"t::{i:02}" for i in range(SHOWN + 3)}
    compare_fast(left, set(), left, report, labelled=True, backend="torch")
    assert not report.errors
    assert all(test in report.notes[0] for test in left)


TABLE = (
    "[reference.float64.cpu]\nrtol = 5e-13\natol = 5e-15\ncalibrated = true\n\n"
    "[reference.float64.cpu.S2]\nrtol = 4e-14\natol = 4e-16\n"
)


@pytest.mark.parametrize(
    ("head", "said"),
    [
        pytest.param(TABLE, "", id="unchanged"),
        pytest.param(TABLE.replace("4e-14", "3e-14"), "", id="lowered"),
        pytest.param(TABLE + "\n[rounding.float64]\nrtol = 1\natol = 1\n", "", id="row-added"),
        pytest.param(TABLE.replace("true", "false"), "", id="calibrated-changed"),
        pytest.param(
            TABLE + "\n[reference.float64.cpu.S3]\nrtol = 1e-13\natol = 5e-15\n",
            "",
            id="tighter-sub-table-added",
        ),
        pytest.param(
            TABLE + "\n[reference.float64.cpu.S3]\nrtol = 1e-9\natol = 1e-15\n",
            "raised: rtol of [reference.float64.cpu.S3], added, 1e-09 above the 5e-13 of "
            "[reference.float64.cpu] that it overrides",
            id="looser-sub-table-added",
        ),
        pytest.param(
            TABLE.replace("4e-14", "1e-9"),
            "raised: rtol of [reference.float64.cpu.S2] from 4e-14 to 1e-09",
            id="raised",
        ),
        pytest.param(
            TABLE.replace("4e-14", "nan"),
            "raised: rtol of [reference.float64.cpu.S2] from 4e-14 to nan",
            id="nan",
        ),
        pytest.param(
            TABLE.split("\n\n")[0], "removed: [reference.float64.cpu.S2]", id="sub-table-removed"
        ),
        pytest.param(
            TABLE.split("\n\n")[1],
            "removed: [reference.float64.cpu]",
            id="row-removed",
        ),
        pytest.param(
            TABLE.replace("atol = 4e-16\n", ""),
            "removed: atol of [reference.float64.cpu.S2] (4e-16)",
            id="value-removed",
        ),
        pytest.param(
            None, "removed: [reference.float64.cpu], [reference.float64.cpu.S2]", id="file-removed"
        ),
        pytest.param(TABLE + "[[", "does not parse on the head", id="syntax"),
    ],
)
def test_compare_tolerances(head: str | None, said: str) -> None:
    """A value raised, a row, sub-table or value removed, a sub-table added looser than the row
    it overrides, or a table that does not parse, fail, each named; a value lowered, a row added,
    a sub-table added no looser than its row, or a change of ``calibrated``, pass."""
    report = Report()
    compare_tolerances(TABLE, head, report, labelled=False)
    assert bool(report.errors) is bool(said)
    if said:
        assert said in report.errors[0]
        assert f"label `{LABEL}`" in report.errors[0]


def test_compare_tolerances_with_the_label_is_a_note() -> None:
    report = Report()
    compare_tolerances(TABLE, TABLE.replace("5e-13", "1e-9"), report, labelled=True)
    assert not report.errors
    assert "rtol of [reference.float64.cpu] from 5e-13 to 1e-09" in report.notes[0]


# ---------------------------------------------------------------- end to end


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository whose ``main`` has one test and a table of tolerances, on a checked-out
    feature branch."""
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.email", "ci@example.invalid")
    git(tmp_path, "config", "user.name", "CI")
    write(tmp_path, {"tests/test_a.py": "def test_a():\n    pass\n", TOLERANCES: TABLE})
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "base")
    git(tmp_path, "checkout", "-q", "-b", "feature")
    return tmp_path


def _fake_collect(
    repo: Path,
    head: set[str] | None,
    base: set[str] | None,
    on: str = "torch",
    head_fast: set[str] | None = None,
) -> Callable[[Path, str, str], set[str] | None]:
    """``collect`` without pytest: on the backend ``on``, the head's tests for ``repo`` and the
    base's otherwise, the fast tier of the head being ``head_fast`` when given; on the other
    backend, the base's tests for both, in both tiers."""

    def fake(root: Path, backend: str, tier: str = "full") -> set[str] | None:
        if backend != on:
            return {"a"}
        if root != repo:
            return base
        return head_fast if tier == "fast" and head_fast is not None else head

    return fake


SLOW_A = 'import pytest\n\n@pytest.mark.slow\ndef test_a():\n    """Slow: r."""\n'
SERIAL_A = 'import pytest\n\n@pytest.mark.serial\ndef test_a():\n    """Serial: r."""\n'
LEFT = "the head's fast tier on torch lacks 1 of the base's tests; still collected in the full tier"


@pytest.mark.parametrize("labels", ["", LABEL], ids=["unlabelled", "labelled"])
@pytest.mark.parametrize(
    ("change", "head_fast", "status", "said"),
    [
        pytest.param({"tests/test_a.py": SLOW_A}, set(), 1, LEFT, id="marked-slow"),
        pytest.param({"tests/test_a.py": SERIAL_A}, set(), 1, LEFT, id="marked-serial"),
        pytest.param(
            {TOLERANCES: TABLE.replace("4e-16", "1e-9")},
            None,
            1,
            "atol of [reference.float64.cpu.S2] from 4e-16 to 1e-09",
            id="tolerance-raised",
        ),
        pytest.param(
            {TOLERANCES: TABLE.split("\n\n")[0]},
            None,
            1,
            "removed: [reference.float64.cpu.S2]",
            id="row-removed",
        ),
        pytest.param(
            {TOLERANCES: TABLE.replace("5e-13", "1e-13")}, None, 0, "OK", id="tolerance-lowered"
        ),
    ],
)
def test_main_sees_a_test_or_a_tolerance_weakened(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    change: dict[str, str],
    head_fast: set[str] | None,
    status: int,
    said: str,
    labels: str,
) -> None:
    """A test of the fast tier marked slow or serial (still collected in the full tier), a
    tolerance raised or a row removed: each fails without the label and is a note with it; a
    tolerance lowered passes. The collection is faked (``_fake_collect``): the mark leaves the
    head's fast tier empty, as ``tests/conftest.py`` would; that a mark reaches the collection
    of a tree is tested below (``test_collect_lists_the_fast_tier_with_the_tests_of_the_tools``)."""
    write(repo, change)
    git(repo, "commit", "-q", "-am", "change")
    fake = _fake_collect(repo, {"a"}, {"a"}, head_fast=head_fast)
    monkeypatch.setattr(check_test_changes, "collect", fake)
    code = check_test_changes.main(["--base", "main", "--root", str(repo), "--labels", labels])
    out = capsys.readouterr()
    assert code == (status if not labels else 0), out.err
    assert said in (out.err if status and not labels else out.out)


@pytest.mark.parametrize(
    ("change", "head_ids", "base_ids", "labels", "status", "said"),
    [
        pytest.param({}, {"a"}, {"a"}, "", 0, "OK", id="nothing"),
        pytest.param(
            {"tests/test_a.py": SKIPPED_A},
            {"a"},
            {"a"},
            "",
            1,
            "new skip or xfail in tests/: `pytest.mark.skip(reason='r')` at tests/test_a.py:3",
            id="new-skip",
        ),
        pytest.param({}, set(), {"a"}, "", 1, "on torch drops from 1 to 0", id="fewer-tests"),
        pytest.param(
            {}, set(), {"a"}, f"full-ci,{LABEL}", 0, "on torch drops from 1 to 0", id="labelled"
        ),
        pytest.param(
            {}, None, {"a"}, "", 0, "cannot collect the tests of the head on torch", id="no-head"
        ),
        pytest.param(
            {}, {"a"}, None, "", 1, "cannot collect the tests of the base on torch", id="no-base"
        ),
        pytest.param(
            {}, {"a"}, None, LABEL, 0, "cannot collect the tests of the base", id="no-base-label"
        ),
    ],
)
def test_main(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    change: dict[str, str],
    head_ids: set[str] | None,
    base_ids: set[str] | None,
    labels: str,
    status: int,
    said: str,
) -> None:
    write(repo, change)
    git(repo, "commit", "-q", "--allow-empty", "-am", "change")
    monkeypatch.setattr(check_test_changes, "collect", _fake_collect(repo, head_ids, base_ids))
    code = check_test_changes.main(["--base", "main", "--root", str(repo), "--labels", labels])
    out = capsys.readouterr()
    assert code == status, out.err
    assert said in out.out + out.err


@pytest.mark.parametrize("labels", ["", LABEL], ids=["unlabelled", "labelled"])
def test_a_head_that_cannot_be_collected_fails_in_the_check(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], labels: str
) -> None:
    """With ``--head-must-collect``, as the check ``Test changes`` runs it, a head whose tests
    cannot be collected fails, label or not (issue #370); without it, it is a note
    (``test_main``)."""
    git(repo, "commit", "-q", "--allow-empty", "-m", "change")
    monkeypatch.setattr(check_test_changes, "collect", _fake_collect(repo, None, {"a"}))
    argv = ["--base", "main", "--root", str(repo), "--labels", labels, "--head-must-collect"]
    assert check_test_changes.main(argv) == 1
    err = capsys.readouterr().err
    assert "pytest cannot collect the tests of the head on torch" in err
    assert "the label `test-change` does not excuse it" in err


def test_main_reads_the_base_from_git(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The base is the merge base, read from git: a skip already on main is not new."""
    write(repo, {"tests/test_a.py": 'import pytest\n\npytest.skip("r", allow_module_level=True)\n'})
    git(repo, "commit", "-q", "-am", "skip on main")
    git(repo, "branch", "-f", "main")
    write(repo, {"tests/test_b.py": "def test_b():\n    pass\n"})
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "one more test")
    monkeypatch.setattr(check_test_changes, "collect", _fake_collect(repo, {"a", "b"}, {"a"}))
    assert check_test_changes.main(["--base", "main", "--root", str(repo)]) == 0
    assert "torch: 2 tests on the head, 1 on the base" in capsys.readouterr().out


def test_a_test_lost_on_one_backend_fails(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each backend is compared on its own: a test still collected on PyTorch but no longer on
    JAX is one test less."""
    git(repo, "commit", "-q", "--allow-empty", "-m", "change")
    monkeypatch.setattr(check_test_changes, "collect", _fake_collect(repo, set(), {"a"}, "jax"))
    assert check_test_changes.main(["--base", "main", "--root", str(repo)]) == 1
    assert "on jax drops from 1 to 0" in capsys.readouterr().err


def test_collect_lists_the_tests_of_a_tree(repo: Path) -> None:
    write(
        repo,
        {
            "tests/test_b.py": "import pytest\n\n@pytest.mark.parametrize('x', [1, 2])\n"
            "def test_b(x):\n    pass\n"
        },
    )
    assert collect(repo, "torch") == {
        "tests/test_a.py::test_a",
        "tests/test_b.py::test_b[1]",
        "tests/test_b.py::test_b[2]",
    }


TIER_CONFTEST = """import os


def pytest_addoption(parser):
    parser.addoption("--tier", default="full")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--tier") == "fast":
        tools = os.environ.get("ESTEL_TOOLS_CHANGED") == "1"
        items[:] = [
            item
            for item in items
            if not item.get_closest_marker("slow")
            and not item.get_closest_marker("serial")
            and (tools or "tools" not in item.nodeid)
        ]
"""


def test_collect_lists_the_fast_tier_with_the_tests_of_the_tools(repo: Path) -> None:
    """``--tier fast`` reaches the tree's ``conftest.py``, with ``tests/tools/`` in the tier;
    there, as in ``tests/conftest.py``, the tests marked slow or serial leave it."""
    write(
        repo,
        {
            "tests/conftest.py": TIER_CONFTEST,
            "tests/test_b.py": SLOW_A.replace("test_a", "test_b"),
            "tests/test_c.py": SERIAL_A.replace("test_a", "test_c"),
            "tests/tools/test_t.py": "def test_t():\n    pass\n",
        },
    )
    assert collect(repo, "torch", "fast") == {
        "tests/test_a.py::test_a",
        "tests/tools/test_t.py::test_t",
    }


def test_collect_imports_the_package_of_its_tree(repo: Path) -> None:
    """The base is collected with its own ``src/`` first on the path."""
    write(
        repo,
        {"src/onlyhere.py": "", "tests/test_b.py": "import onlyhere\n\n\ndef test_b(): pass\n"},
    )
    assert collect(repo, "torch") == {"tests/test_a.py::test_a", "tests/test_b.py::test_b"}


def test_collect_says_when_it_cannot(repo: Path) -> None:
    write(repo, {"tests/test_b.py": "import nowhere\n"})
    assert collect(repo, "torch") is None
