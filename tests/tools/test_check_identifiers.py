"""tools/check_identifiers.py fails when a cited identifier has no row in its list or in the log.

This file is itself searched for citations, so every identifier written here exists in the
repository; the small trees below define only some of them. Each tree is a git repository, since
the tool searches the Markdown files that git tracks.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

from check_identifiers import check

from .conftest import REPO, git, git_init, run_tool, write

MATHS = """# maths
| # | Point | Proposal | Status |
| --- | --- | --- | --- |
| OP-1 | Filtering is a correlation | reproduce | reproduced |
"""

PART2 = """# Part II
### 15.2 Work breakdown of step 1
| ID | Phase | Task |
| --- | --- | --- |
| T2.12 | P2 | The Gram form of the second layer |
"""

CARD = '+++\nid = "{}"\n+++\n'
REGISTER_LOG_HEAD = """# Decision log of the register
| Date | ID | Point | Decision | Where |
| --- | --- | --- | --- | --- |
"""
REGISTER_LOG = REGISTER_LOG_HEAD + "| 20 November 2026 | LF30 | Tried in step 1 | a task | — |\n"

G1_ROW = "| 4 November 2026 | G1 | Old open points | replaced |\n"
PART4_HEAD = """# Part IV
## 21. Critical review: failure modes
| # | Failure mode |
| --- | --- |
| F1 | References that freeze bugs |
## 22. Decision log
| Date | ID | Point | Decision |
| --- | --- | --- | --- |
| 17 November 2026 | LF14 | Compact layout | a task now; the log may name LF2 |
| 16 November 2026 | R-A07, R-S08 | Names | renamed |
| 17 November 2026 | Q14 | The vector of the loss | closed |
"""
PART4 = PART4_HEAD + G1_ROW

REFERENCE_RISKS = """# Risks
## 11. Risks
### 11.1 Open risks
| # | Failure mode |
| --- | --- |
| F1 | References that freeze bugs |
### 11.2 Risks closed with 1.0.0
- **F12, the HEALPix dependency:** resolved.
"""
REFERENCE_LOG_HEAD = """# Decision log of the reference
| Date | ID | Point | Decision | Where |
| --- | --- | --- | --- | --- |
"""
REFERENCE_LOG = REFERENCE_LOG_HEAD + "| 2 December 2026 | — | A risk | F12 is closed | §11.2 |\n"

CITES = (
    "OP-1, LF1, W1, F1 and T2.12; LF14, LF30 and Q14, closed; R-A07 and R-S08, decided; "
    "R-N01, R-V10 and R-S09, kept in issues; G1.\n"
)

GOOD = {
    "docs/maths.md": MATHS,
    "docs/transfer/part2.md": PART2,
    "docs/register/LF1.md": CARD.format("LF1"),
    "docs/register/W1.md": CARD.format("W1"),
    "docs/register/decisions.md": REGISTER_LOG,
    "docs/transfer/part4.md": PART4,
    "docs/transfer/part1.md": CITES,
    "docs/reference/11_risks.md": REFERENCE_RISKS,
    "docs/reference/decisions.md": REFERENCE_LOG,
    "AGENTS.md": "# AGENTS\nTask T2.12.\n",
    "src/estel/backend/AGENTS.md": "# Backend\nW1.\n",
    "bench/README.md": "# Benchmark\nTask T2.12.\n",
    "src/estel/_module.py": '"""OP-1."""\n',
    "changes/107.minor.md": "History may name LF2.\n",
}


def repository(root: Path, files: Mapping[str, str | None]) -> None:
    """Write ``files`` (None: left out) under ``root`` and track them in a new git repository."""
    write(root, {rel: text for rel, text in files.items() if text is not None})
    git_init(root)
    git(root, "add", "-A")


@pytest.mark.slow
def test_repository_passes() -> None:
    """Slow: the tool reads every file of the repository (about 1.1 s of CPU, over the budget
    of 1 s); `make check-tools` runs it on every pull request anyway."""
    result = run_tool("check_identifiers.py", "--root", str(REPO))
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_good_tree_passes(tmp_path: Path) -> None:
    repository(tmp_path, GOOD)
    write(tmp_path, {"docs/draft.md": "Not tracked by git: may name LF2.\n"})
    report = check(tmp_path, not_cited_yet=frozenset())
    assert report.errors == []
    assert (report.in_lists, report.in_log, report.in_issues) == (6, 6, 3)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param(
            {"docs/transfer/part1.md": CITES + "OP-2\n"},
            "docs/transfer/part1.md:2 cites OP-2, which has no row in the open points",
            id="open-point",
        ),
        pytest.param(
            {"docs/transfer/part1.md": CITES + "LF2\n"},
            "docs/transfer/part1.md:2 cites LF2, which has no card in the register",
            id="later-feature",
        ),
        pytest.param(
            {"docs/transfer/part1.md": CITES + "W2\n"},
            "docs/transfer/part1.md:2 cites W2, which has no card in the register",
            id="deferred-work",
        ),
        pytest.param(
            {"docs/transfer/part1.md": CITES + "Q7\n"},
            "docs/transfer/part1.md:2 cites Q7, an old point to settle with no row",
            id="old-point-to-settle",
        ),
        pytest.param(
            {"docs/transfer/part1.md": CITES + "F2\n"},
            "docs/transfer/part1.md:2 cites F2, which has no entry in the risks (reference, §11)",
            id="risk",
        ),
        pytest.param(
            {"docs/reference/11_risks.md": REFERENCE_RISKS.rsplit("- **", 1)[0]},
            "docs/reference/decisions.md:4 cites F12, which has no entry in the risks",
            id="closed-risk-removed-from-the-reference",
        ),
        pytest.param(
            {"docs/reference/11_risks.md": REFERENCE_RISKS.replace("| F1 |", "| F 1 |")},
            "docs/transfer/part4.md:5 defines F1 in the archived risks (transfer document, Part "
            "IV, §21), but docs/reference/11_risks.md has no entry for it in the risks "
            "(reference, §11)",
            id="archived-risk-removed-from-the-reference",
        ),
        pytest.param(
            {"docs/reference/11_risks.md": REFERENCE_RISKS + "- **F1, closed too:** twice.\n"},
            "docs/reference/11_risks.md:9 defines F1 again in the risks (reference, §11), already "
            "defined at line 6",
            id="risk-defined-twice-in-the-reference",
        ),
        pytest.param(
            {"docs/reference/11_risks.md": None},
            "docs/reference/11_risks.md is missing: it holds the risks (reference, §11)",
            id="reference-risks-missing",
        ),
        pytest.param(
            {"docs/reference/decisions.md": None},
            "docs/reference/decisions.md is missing: it holds the decision log of the reference",
            id="reference-log-missing",
        ),
        pytest.param(
            {"docs/transfer/part1.md": CITES + "T2.13\n"},
            "docs/transfer/part1.md:2 cites T2.13, which has no row in the tasks",
            id="task",
        ),
        pytest.param(
            {"docs/transfer/part2.md": PART2 + "## 16. After the tasks\n| T2.13 | P2 | a row |\n"},
            "docs/transfer/part2.md:7 cites T2.13, which has no row in the tasks",
            id="row-after-the-list",
        ),
        pytest.param(
            {"src/estel/backend/AGENTS.md": "# Backend\nQ7\n"},
            "src/estel/backend/AGENTS.md:2 cites Q7, an old point to settle with no row",
            id="nested-markdown",
        ),
        pytest.param(
            {"src/estel/_module.py": '"""OP-1."""\n# R-A09\n'},
            "src/estel/_module.py:2 cites R-A09, a remark of the review of 16 November 2026",
            id="remark",
        ),
        pytest.param(
            {"docs/transfer/part4.md": PART4_HEAD},
            "docs/transfer/part1.md:1 cites G1, an old open point with no row",
            id="old-open-point",
        ),
        pytest.param(
            {"docs/register/LF1.md": None},
            "docs/transfer/part1.md:1 cites LF1, which has no card in the register "
            "(docs/register/) and no row in the decision logs (transfer document, Part IV, §22; "
            "docs/reference/decisions.md; docs/register/decisions.md): add its card, or a row to "
            "a log",
            id="removed-from-register",
        ),
        pytest.param(
            {"docs/register/decisions.md": REGISTER_LOG_HEAD},
            "docs/transfer/part1.md:1 cites LF30, which has no card in the register",
            id="removed-from-register-log",
        ),
        pytest.param(
            dict.fromkeys(
                ("docs/register/LF1.md", "docs/register/W1.md", "docs/register/decisions.md")
            ),
            "docs/register/ is missing: it holds the register (docs/register/)",
            id="register-missing",
        ),
        pytest.param(
            {"docs/transfer/part2.md": PART2 + PART2.splitlines(keepends=True)[-1]},
            "docs/transfer/part2.md:6 defines T2.12 again in the tasks (transfer document, Part "
            "II, §15.2), already defined at line 5",
            id="defined-twice",
        ),
        pytest.param(
            {"docs/transfer/part2.md": PART2.replace("### 15.2", "### 15.3")},
            "has no heading starting with '### 15.2 '",
            id="list-moved",
        ),
    ],
)
def test_problem_fails(tmp_path: Path, change: dict[str, str | None], message: str) -> None:
    repository(tmp_path, {**GOOD, **change})
    errors = check(tmp_path, not_cited_yet=frozenset()).errors
    assert len(errors) == 1, errors
    assert message in errors[0]


def test_an_identifier_logged_by_the_reference_passes(tmp_path: Path) -> None:
    """The column "ID" of the reference's log names a closed item, as the other logs do."""
    row = "| 2 December 2026 | Q7 | A question | closed | — |\n"
    files = {"docs/reference/decisions.md": REFERENCE_LOG + row, "AGENTS.md": "# AGENTS\nQ7.\n"}
    repository(tmp_path, {**GOOD, **files})
    assert check(tmp_path, not_cited_yet=frozenset()).errors == []


# ---------------------------------------------------------------------- back-citations


def _maths(proposal: str, status: str = "reproduced", point: str = "A correlation") -> str:
    return (
        "# maths\n| # | Point | Proposal | Status |\n| --- | --- | --- | --- |\n"
        f"| OP-1 | {point} | {proposal} | {status} |\n"
    )


CITING_CARD = CARD.format("LF1") + "\n## Why\n\nThe point of OP-1.\n"


@pytest.mark.parametrize(
    ("maths", "card"),
    [
        pytest.param(_maths("reproduce; LF1"), CITING_CARD, id="proposal-cited-back"),
        pytest.param(_maths("reproduce", "later (LF1)"), CITING_CARD, id="status-cited-back"),
        pytest.param(_maths("reproduce", point="See LF1"), CARD.format("LF1"), id="point-column"),
        pytest.param(_maths("decided; LF1", "closed"), CARD.format("LF1"), id="closed-row"),
        pytest.param(
            _maths("reproduce; LF1", point=r"a \| b"), CITING_CARD, id="escaped-pipe-in-a-cell"
        ),
    ],
)
def test_back_citation_passes(tmp_path: Path, maths: str, card: str) -> None:
    """A row that sends its point to a card passes when the card cites the point; the column
    "Point" and a closed row send nothing."""
    repository(tmp_path, {**GOOD, "docs/maths.md": maths, "docs/register/LF1.md": card})
    report = check(tmp_path, not_cited_yet=frozenset())
    assert report.errors == []


@pytest.mark.parametrize(
    ("maths", "not_cited_yet", "card", "message"),
    [
        pytest.param(
            _maths("reproduce; LF1"),
            frozenset(),
            CARD.format("LF1"),
            "docs/maths.md:4: the row of OP-1 sends it to LF1 (column Proposal or Status), but "
            "docs/register/LF1.md does not cite OP-1: name OP-1 in the card",
            id="proposal",
        ),
        pytest.param(
            _maths("reproduce", "later (LF1)"),
            frozenset(),
            CARD.format("LF1"),
            "docs/maths.md:4: the row of OP-1 sends it to LF1",
            id="status",
        ),
        pytest.param(
            _maths("reproduce; LF1"),
            frozenset({("OP-1", "LF1")}),
            CITING_CARD,
            "docs/register/LF1.md now cites OP-1: remove ('OP-1', 'LF1') from NOT_CITED_BACK_YET",
            id="exemption-now-cited",
        ),
        pytest.param(
            _maths("reproduce"),
            frozenset({("OP-1", "LF1")}),
            CARD.format("LF1"),
            "no row of docs/maths.md sends OP-1 to LF1 any more: remove ('OP-1', 'LF1')",
            id="exemption-row-changed",
        ),
        pytest.param(
            MATHS,
            frozenset({("OP-2", "LF1")}),
            CARD.format("LF1"),
            "no row of docs/maths.md sends OP-2 to LF1 any more: remove ('OP-2', 'LF1')",
            id="exemption-row-removed",
        ),
        pytest.param(
            _maths("reproduce; LF1") + "| OP-10 | b | reproduce | reproduced |\n",
            frozenset(),
            CARD.format("LF1") + "\nOP-10 only.\n",
            "docs/register/LF1.md does not cite OP-1",
            id="another-point-with-the-same-prefix",
        ),
        pytest.param(
            _maths("reproduce", r"later (LF1) \| b"),
            frozenset(),
            CARD.format("LF1"),
            "docs/maths.md:4: the row of OP-1 sends it to LF1",
            id="status-after-an-escaped-pipe",
        ),
        pytest.param(
            "# maths\n| # | Point | Decision |\n| --- | --- | --- |\n| OP-1 | a | later (LF1) |\n",
            frozenset(),
            CARD.format("LF1"),
            'docs/maths.md:4: the row of OP-1 is not in a table with the columns "Proposal" and '
            '"Status"',
            id="table-of-another-form",
        ),
        pytest.param(
            _maths("reproduce", "later (LF30)"),
            frozenset(),
            CARD.format("LF1"),
            "docs/maths.md:4: the row of OP-1 sends it to LF30, a card retired into a decision log",
            id="retired-card",
        ),
    ],
)
def test_back_citation_fails(
    tmp_path: Path,
    maths: str,
    not_cited_yet: frozenset[tuple[str, str]],
    card: str,
    message: str,
) -> None:
    """A row that sends its point to a card the card does not cite fails, unless the pair is
    exempted; an exemption that no longer holds fails until it is removed."""
    repository(tmp_path, {**GOOD, "docs/maths.md": maths, "docs/register/LF1.md": card})
    errors = check(tmp_path, not_cited_yet=not_cited_yet).errors
    assert len(errors) == 1, errors
    assert message in errors[0]


def test_an_exempted_pair_passes(tmp_path: Path) -> None:
    repository(tmp_path, {**GOOD, "docs/maths.md": _maths("reproduce; LF1")})
    assert check(tmp_path, not_cited_yet=frozenset({("OP-1", "LF1")})).errors == []


def test_a_missing_card_is_reported_once(tmp_path: Path) -> None:
    """A card that does not exist is reported by the citations, not again by the back-citations."""
    repository(tmp_path, {**GOOD, "docs/maths.md": _maths("reproduce; LF9")})
    errors = check(tmp_path, not_cited_yet=frozenset()).errors
    assert len(errors) == 1, errors
    assert "docs/maths.md:4 cites LF9, which has no card in the register" in errors[0]
