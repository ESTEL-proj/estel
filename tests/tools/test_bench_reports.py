"""tools/bench_reports.py fails on an invalid report or a stale copy; it writes the view and its
block of current performance."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench_reports import BEGIN, END, load, main, view

from .conftest import REPO, run_tool, write

RUN = "bench/results/2026-12-01-apple-m3.json"


def native(**fields: object) -> str:
    """A native run of ``make bench``: the run of ``main`` and that of the working tree."""
    measured = {"environment": "native", "library": "estel", "case": "planar-periodic"}
    document = {
        "schema": 4,
        "date": "2026-12-01",
        "machine": "apple-m3",
        "estel_commit": "0123456789abcdef0123",
        "estel_uncommitted_changes": False,
        "backend": "torch",
        "settings": {"dtype": "float32", "device": "cpu", "threads": 4},
        "environments": {"native": {"cpu": "Apple M3", "versions": {"torch": "2.15.0"}}},
        "runs": [
            {**measured, "tree": "main", "forward_seconds": 9.0},
            {
                **measured,
                "build_seconds": 0.5,
                "forward_seconds": 0.0786,
                "gradient_seconds": 0.2157,
                "peak_rss_bytes": 2**30,
            },
        ],
    }
    document.update(fields)
    return json.dumps(document)


def report(ident: str, **fields: str) -> str:
    """A valid report of the card ``ident``, with ``fields`` replacing lines of its front matter."""
    lines = {
        "id": f'"{ident}"',
        "title": '"Level-wise gradients"',
        "pr": "300",
        "date": "2026-12-01",
        "machine": '"apple-m3"',
        "verdict": '"kept"',
        "results": f'["{RUN}"]',
        "current": f'"{RUN}"',
    }
    lines.update(fields)
    front = "\n".join(f"{key} = {value}" for key, value in lines.items() if value)
    return f"+++\n{front}\n+++\n\nWhat was tried.\n"


GOOD = {
    "bench/reports/LF36.md": report("LF36"),
    "bench/reports/LF62.md": report("LF62", date="2026-12-02", verdict='"no gain"', current='""'),
    "bench/reports/step1.md": report(
        "step1", pr="0", date="2026-11-29", verdict='"history"', current='""'
    ),
    RUN: native(),
    "docs/register/LF36.md": "+++\n+++\n",
    "docs/register/LF62.md": "+++\n+++\n",
    "README.md": f"# ESTEL\n\n{BEGIN}\nstale\n{END}\n\nAfter.\n",
}


def tree(root: Path, change: dict[str, str] | None = None) -> Path:
    """The reports of ``GOOD`` with ``change``, and their view written by the tool."""
    write(root, GOOD)
    assert main(["--root", str(root), "--write"]) == 0
    write(root, change or {})
    return root


def test_repository_passes() -> None:
    result = run_tool("bench_reports.py", "--root", str(REPO), "--check")
    assert result.returncode == 0, result.stderr


def test_view_of_good_tree(tmp_path: Path) -> None:
    root = tree(tmp_path)
    assert main(["--root", str(root), "--check"]) == 0
    text = (root / "bench/RESULTS.md").read_text()
    row = "| `planar-periodic` | 0.500 | 0.079 | 0.216 | 1.00 |"
    assert row in text
    assert "9.000" not in text  # the run of main is not the current state
    assert "commit `0123456789ab`. From the report `bench/reports/LF36.md`" in text
    ids = [line.split(" | ")[1] for line in text.splitlines() if line.startswith("| 20")]
    assert ids == [f"[{i}](reports/{i}.md)" for i in ("LF62", "LF36", "step1")]  # newest first
    readme = (root / "README.md").read_text()
    assert readme.startswith(f"# ESTEL\n\n{BEGIN}\nMeasured on 2026-12-01")
    assert f"{row}\n{END}\n\nAfter.\n" in readme
    assert view(*load(root)[:2]) == text  # deterministic


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param(
            {"bench/RESULTS.md": "edited by hand\n"},
            "bench/RESULTS.md is out of date with the reports: run `make bench-reports`",
            id="stale-view",
        ),
        pytest.param(
            {"README.md": f"# ESTEL\n\n{BEGIN}\nedited\n{END}\n"},
            "README.md: its block of current performance is out of date: run `make bench-reports`",
            id="stale-copy",
        ),
        pytest.param(
            {"README.md": f"# ESTEL\n\n{BEGIN}\n"},
            "README.md: the block of current performance needs the line",
            id="markers",
        ),
        pytest.param(
            {"bench/reports/LF36.md": "Results.\n"},
            "bench/reports/LF36.md has no front matter",
            id="no-front-matter",
        ),
        pytest.param(
            {"bench/reports/LF36.md": report("LF36", pr="")},
            "bench/reports/LF36.md lacks the fields pr",
            id="missing-field",
        ),
        pytest.param(
            {"bench/reports/LF36.md": report("LF36", card='"LF36"')},
            "bench/reports/LF36.md has unknown fields card",
            id="unknown-field",
        ),
        pytest.param(
            {"bench/reports/LF36.md": report("LF36", title='"unterminated')},
            "bench/reports/LF36.md: its front matter is not valid TOML",
            id="invalid-toml",
        ),
        pytest.param(
            {"bench/reports/LF36.md": report("LF36", date='"2026-12-01"')},
            "`date` must be a date, unquoted",
            id="quoted-date",
        ),
        pytest.param(
            {"bench/reports/step1.md": report("step2", verdict='"history"', current='""')},
            "`id` is 'step2', but the file is step1.md",
            id="id-not-file-name",
        ),
        pytest.param(
            {"bench/reports/LF36.md": report("LF36", verdict='"faster"')},
            "`verdict` is 'faster', not one of baseline, kept, no gain, deferred, history",
            id="verdict",
        ),
        pytest.param(
            {"bench/reports/LF36.md": report("LF36", title='"a b c d e f g h i"')},
            "the title has 9 words",
            id="title-too-long",
        ),
        pytest.param(
            {"bench/reports/LF40.md": report("LF40", verdict='"no gain"', current='""')},
            "bench/reports/LF40.md is named after LF40, which is not a card of docs/register/",
            id="card-unknown",
        ),
        pytest.param(
            {
                "bench/reports/step1.md": report(
                    "step1", verdict='"history"', results='["docs/x.json"]', current='""'
                )
            },
            "`results` lists docs/x.json, which is not under bench/results/",
            id="result-elsewhere",
        ),
        pytest.param(
            {"bench/reports/LF36.md": report("LF36", results=f'["{RUN}", "{RUN[:-5]}-2.json"]')},
            "`results` lists bench/results/2026-12-01-apple-m3-2.json, which does not exist",
            id="result-missing",
        ),
        pytest.param(
            {"bench/reports/LF36.md": report("LF36", results=f'["{RUN}", "{RUN}"]')},
            f"`results` lists {RUN} twice",
            id="result-twice",
        ),
        pytest.param(
            {"bench/reports/LF36.md": report("LF36", current='""')},
            "the verdict is 'kept', but `current` is empty",
            id="kept-without-current",
        ),
        pytest.param(
            {"bench/reports/LF36.md": report("LF36", results="[]")},
            "which `results` does not list",
            id="current-not-a-result",
        ),
        pytest.param(
            {"bench/reports/LF36.md": report("LF36", verdict='"no gain"')},
            "`current` is set, but the verdict is 'no gain'",
            id="current-without-gain",
        ),
        pytest.param(
            {RUN: native(comparison={})},
            "is not a native run",
            id="current-comparison",
        ),
        pytest.param(
            {RUN: native(runs=[])},
            "holds no native run of ESTEL's working tree",
            id="current-without-native-run",
        ),
        pytest.param(
            {RUN: native(estel_uncommitted_changes=True)},
            "was measured with uncommitted changes",
            id="current-dirty",
        ),
        pytest.param(
            {RUN: native(machine="intel-xeon")},
            "`machine` is 'apple-m3', but its current run was measured on 'intel-xeon'",
            id="machine",
        ),
    ],
)
def test_problem_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], change: dict[str, str], message: str
) -> None:
    root = tree(tmp_path, change)
    assert main(["--root", str(root), "--check"]) == 1
    errors = capsys.readouterr().err.strip().splitlines()
    assert len(errors) == 1, errors
    assert message in errors[0]
