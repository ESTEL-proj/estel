"""tools/check_pr_description.py fails on a description without its sections "make check" and
"Independent review", or with one of them empty."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from check_pr_description import problems

from .conftest import REPO, run_tool

TEMPLATE = (REPO / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text()
SUMMARY = "make check: fast tier passed in 21 s, budget 60 s (...), on 0123abc"
FINDING = "- B2 (minor): a name too vague. Fixed: renamed."
GOOD = (
    "## What it does\n\nCloses #1.\n\n"
    f"## make check\n\n{SUMMARY}\n\n"
    f"## Independent review\n\n{FINDING}\n"
)
CI_VARIABLES = frozenset({"PR_BODY", "PR_AUTHOR", "GITHUB_ACTIONS"})


def test_unfilled_template_fails_and_filled_template_passes() -> None:
    errors = problems(TEMPLATE)
    assert len(errors) == 2
    assert all("is empty" in error for error in errors)
    filled = TEMPLATE.replace("## make check\n", f"## make check\n\n{SUMMARY}\n").replace(
        "## Independent review\n", f"## Independent review\n\n{FINDING}\n"
    )
    assert problems(filled) == []


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(GOOD, id="plain"),
        pytest.param(GOOD.replace("\n", "\r\n"), id="crlf"),
        pytest.param(GOOD.replace("## make check", "## `make check`"), id="code-marks"),
        pytest.param(GOOD.replace("## make check", "### Make Check:"), id="level-and-case"),
        pytest.param(
            GOOD.replace("## Independent review", "## Independent review (round 2) ##"),
            id="suffix-and-closing-marks",
        ),
        pytest.param(
            GOOD.replace(f"\n{FINDING}", f"\n### Round 1\n\n{FINDING}"), id="in-a-subsection"
        ),
        pytest.param(
            GOOD.replace(SUMMARY, f"```text\n# the summary\n<!-- pasted\n{SUMMARY}\n```"),
            id="comment-opened-in-a-code-block",
        ),
        pytest.param(
            GOOD.replace("Closes #1.", "Closes #1. The tool strips `<!--` comments."),
            id="comment-opened-in-a-line",
        ),
        pytest.param(
            GOOD.replace("Closes #1.", "```make check``` is run.\n\nCloses #1."),
            id="code-span-at-the-start-of-a-line",
        ),
    ],
)
def test_filled_sections_pass(body: str) -> None:
    assert problems(body) == []


@pytest.mark.parametrize(
    ("body", "message"),
    [
        pytest.param("", 'no section "Independent review"', id="empty-description"),
        pytest.param(
            GOOD.replace("## make check", "## Checks"), 'no section "make check"', id="other-name"
        ),
        pytest.param(
            GOOD.replace("## Independent review", "## Independent reviewer"),
            'no section "Independent review"',
            id="longer-word",
        ),
        pytest.param(
            GOOD.replace("## Independent review", "```\n## Independent review").replace(
                FINDING, f"{FINDING}\n```"
            ),
            'no section "Independent review"',
            id="heading-in-a-code-block",
        ),
        pytest.param(
            GOOD.replace("## Independent review", "<!--\n## Independent review").replace(
                FINDING, f"{FINDING}\n-->"
            ),
            'no section "Independent review"',
            id="heading-in-a-comment",
        ),
        pytest.param(
            GOOD.replace(FINDING, "<!-- Each finding. -->\n\n```\n```"),
            'section "Independent review" of the description is empty',
            id="comment-and-empty-code-block",
        ),
        pytest.param(
            GOOD.replace(FINDING, "### Round 1"),
            'section "Independent review" of the description is empty',
            id="subheading-only",
        ),
        pytest.param(
            GOOD.replace(FINDING, "<!-- Each finding,\nnever closed."),
            'section "Independent review" of the description is empty',
            id="comment-left-open",
        ),
        pytest.param(
            GOOD.replace(f"\n{SUMMARY}", f"\n# Notes\n\n{SUMMARY}"),
            'section "make check" of the description is empty',
            id="higher-heading-ends-it",
        ),
    ],
)
def test_missing_or_empty_section_fails(body: str, message: str) -> None:
    assert any(message in error for error in problems(body))


def run(env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    """Run the tool as the workflow does, with ``env`` in place of the CI variables."""
    rest = {name: value for name, value in os.environ.items() if name not in CI_VARIABLES}
    return run_tool("check_pr_description.py", *args, env={**rest, **env})


def test_errors_are_annotations_in_actions() -> None:
    result = run({"PR_BODY": GOOD.replace(FINDING, ""), "GITHUB_ACTIONS": "true"})
    assert result.returncode == 1
    assert result.stdout.startswith('::error title=PR description::The section "Independent')


def test_dependabot_is_not_checked() -> None:
    assert run({"PR_BODY": "", "PR_AUTHOR": "dependabot[bot]"}).returncode == 0
    assert run({"PR_BODY": "", "PR_AUTHOR": "someone"}).returncode == 1


def test_body_file(tmp_path: Path) -> None:
    (tmp_path / "description.md").write_text(GOOD)
    result = run({}, "--body-file", str(tmp_path / "description.md"))
    assert result.returncode == 0, result.stderr
    result = run({}, "--body-file", str(tmp_path / "missing.md"))
    assert result.returncode == 2
    assert "cannot read" in result.stderr
    assert run({}).returncode == 2  # neither PR_BODY nor --body-file
