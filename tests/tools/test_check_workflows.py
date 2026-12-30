"""tools/check_workflows.py fails on workflows that break review rule E5."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import check_workflows

from .conftest import REPO, run_main, run_tool, write

CHECKOUT = "actions/checkout@11d5960a326750d5838078e36cf38b85af677262 # v4.4.0"
SETUP_UV = "astral-sh/setup-uv@d0cc045d04ccac9d8b7881df0226f9e82c39688e # v6.8.0"
REUSABLE = "org/repo/.github/workflows/build.yml@0123456789abcdef0123456789abcdef01234567 # v1.0.0"
DIGEST = "sha256:" + "a" * 64

WORKFLOW = f"""name: ci
on: [push]

# Least privilege.
permissions:
  contents: read

jobs:
  check:
    runs-on: ubuntu-latest
    permissions:
      pull-requests: read
    steps:
      - uses: {CHECKOUT}
        with:
          fetch-depth: 0
          persist-credentials: false

      - name: Second checkout, keys in another order
        with:
          persist-credentials: "false"
          path: other
        uses: {CHECKOUT}

      - uses: {SETUP_UV}
        with:
          enable-cache: true

      - uses: ./.github/actions/local

      - uses: docker://alpine@{DIGEST} # 3.20

      - name: A script that mentions uses and permissions
        run: |
          echo "uses: actions/checkout@v4"
          # permissions: none
        env:
          A: b

  reusable:
    uses: {REUSABLE}
"""

# The `with:` keys of the first checkout, after its `with:` line.
CHECKOUT_WITH = "          fetch-depth: 0\n          persist-credentials: false\n"

TIER0 = ".github/workflows/tier0.yml"
APPROVALS = ".github/workflows/pr-approvals.yml"
TEST_CHANGES = ".github/workflows/test-changes.yml"
FULL_TIER = ".github/workflows/full-tier.yml"
TEXTS = {path: (REPO / path).read_text() for path in (TIER0, APPROVALS, TEST_CHANGES, FULL_TIER)}
TIER0_TEXT = TEXTS[TIER0]

GOOD = {
    ".github/workflows/ci.yml": WORKFLOW,
    ".github/dependabot.yml": "version: 2\n",  # not a workflow: never checked
    **TEXTS,  # the commands of the required jobs are checked in them
}


def check(root: Path, *, script: bool = False) -> tuple[int, str]:
    """The tool on ``root``, called in this process (``run_main``); with ``script``, run as
    CI runs it, which a case that passes and one that fails do."""
    args = ("--root", str(root))
    result = (
        run_tool("check_workflows.py", *args) if script else run_main(check_workflows.main, *args)
    )
    return result.returncode, result.stderr


def test_repository_passes() -> None:
    code, err = check(REPO, script=True)
    assert code == 0, err


def test_compliant_workflow_passes(tmp_path: Path) -> None:
    write(tmp_path, GOOD)
    code, err = check(tmp_path)
    assert code == 0, err


@pytest.mark.parametrize(
    ("workflow", "message"),
    [
        pytest.param(
            WORKFLOW.replace(SETUP_UV, "astral-sh/setup-uv@v6"),
            "`uses: astral-sh/setup-uv@v6` is not pinned to a full commit SHA",
            id="tag",
        ),
        pytest.param(
            WORKFLOW.replace(SETUP_UV, "astral-sh/setup-uv@d0cc045 # v6.8.0"),
            "`uses: astral-sh/setup-uv@d0cc045` is not pinned to a full commit SHA",
            id="short-sha",
        ),
        pytest.param(
            WORKFLOW.replace(REUSABLE, "org/repo/.github/workflows/build.yml@main"),
            "`uses: org/repo/.github/workflows/build.yml@main` is not pinned",
            id="reusable-workflow-on-branch",
        ),
        pytest.param(
            WORKFLOW.replace(SETUP_UV, SETUP_UV.split(" #")[0]),
            "has no version comment",
            id="no-version-comment",
        ),
        pytest.param(
            WORKFLOW.replace(f"alpine@{DIGEST}", "alpine:3.20"),
            "`uses: docker://alpine:3.20` is not pinned to an image digest",
            id="docker-tag",
        ),
        pytest.param(
            WORKFLOW.replace(CHECKOUT_WITH, ""),
            "ci.yml:14: this actions/checkout step keeps the token",
            id="checkout-without-with",
        ),
        pytest.param(
            WORKFLOW.replace("          persist-credentials: false\n", ""),
            "ci.yml:14: this actions/checkout step keeps the token",
            id="checkout-without-persist-credentials",
        ),
        pytest.param(
            WORKFLOW.replace("persist-credentials: false", "persist-credentials: true"),
            "ci.yml:14: this actions/checkout step keeps the token",
            id="checkout-persisting-credentials",
        ),
        pytest.param(
            WORKFLOW.replace('persist-credentials: "false"', "persist-credentials: true"),
            "ci.yml:23: this actions/checkout step keeps the token",
            id="checkout-step-not-starting-with-uses",
        ),
        pytest.param(
            WORKFLOW.replace(CHECKOUT_WITH, "").replace(
                "          enable-cache: true\n", "          persist-credentials: false\n"
            ),
            "ci.yml:14: this actions/checkout step keeps the token",
            id="persist-credentials-in-another-step",
        ),
        pytest.param(
            WORKFLOW.replace("permissions:\n  contents: read\n", ""),
            "ci.yml has no top-level `permissions:` block",
            id="only-job-permissions",
        ),
    ],
)
def test_planted_violation_fails(tmp_path: Path, workflow: str, message: str) -> None:
    write(tmp_path, {**GOOD, ".github/workflows/ci.yml": workflow})
    code, err = check(tmp_path)
    assert code == 1
    assert message in err


@pytest.mark.parametrize(
    ("workflow", "job", "command", "old", "new"),
    [
        pytest.param(
            TIER0,
            "make check",
            "make check-tools",
            "run: make check-tools\n",
            "run: echo skipped\n",
            id="make-check-tools",
        ),
        pytest.param(
            TIER0,
            "make check",
            "make check",
            "run: make check TEST_BACKENDS=torch\n",
            "run: make check-tools TEST_BACKENDS=torch\n",
            id="make-check",
        ),
        pytest.param(
            TIER0,
            "make check",
            "tools/check_reference_manifest.py",
            "tools/check_reference_manifest.py --base",
            "tools/other.py --base",
            id="check_reference_manifest.py",
        ),
        pytest.param(
            TIER0,
            "make check (jax)",
            "make test-fast",
            "run: make test-fast TEST_BACKENDS=jax",
            "run: make test TEST_BACKENDS=jax",
            id="make-test-fast",
        ),
        *(
            pytest.param(
                APPROVALS,
                "PR approvals",
                f"tools/{tool}",
                f"python3 tools/{tool}",
                "python3 tools/other.py",
                id=tool,
            )
            for tool in ("check_protected_paths.py", "version_impact.py")
        ),
        pytest.param(
            TEST_CHANGES,
            "Test changes",
            "tools/check_test_changes.py",
            "python tools/check_test_changes.py",
            "python tools/other.py",
            id="check_test_changes.py",
        ),
    ],
)
def test_a_required_command_removed_fails(
    tmp_path: Path, workflow: str, job: str, command: str, old: str, new: str
) -> None:
    """Each command of each required job, removed from a copy of its workflow, fails, naming the
    workflow, the job and the command."""
    assert TEXTS[workflow].count(old) == 1
    write(tmp_path, {**GOOD, workflow: TEXTS[workflow].replace(old, new)})
    code, err = check(tmp_path)
    assert code == 1
    assert f"{workflow}: the job `{job}` runs no step with `{command}`. Restore the step" in err


@pytest.mark.parametrize("workflow", [APPROVALS, TEST_CHANGES])
def test_a_required_workflow_removed_fails(tmp_path: Path, workflow: str) -> None:
    write(tmp_path, {path: text for path, text in GOOD.items() if path != workflow})
    code, err = check(tmp_path)
    assert code == 1
    assert f"{workflow} is missing: it holds the jobs the main ruleset requires" in err


TIER0_TYPES = "    types: [opened, synchronize, reopened]\n"


@pytest.mark.parametrize(
    ("types", "said"),
    [
        pytest.param(
            "    types: [opened, synchronize, reopened, labeled]\n", "runs on `labeled`", id="flow"
        ),
        pytest.param(
            "    types:\n      - opened\n      - unlabeled\n", "runs on `unlabeled`", id="block"
        ),
        pytest.param(
            "    types: [opened, 'labeled', unlabeled]\n",
            "runs on `labeled` and `unlabeled`",
            id="both",
        ),
        pytest.param(
            "    types: [opened]\n  pull_request_target:\n    types: [labeled]\n",
            "runs on `labeled`",
            id="pull-request-target",
        ),
        pytest.param(
            "    types: [opened]\n  pull_request_target: {types: [unlabeled]}\n",
            "runs on `unlabeled`",
            id="flow-mapping",
        ),
    ],
)
def test_tier0_on_a_label_fails(tmp_path: Path, types: str, said: str) -> None:
    """``tier0.yml`` with ``labeled`` or ``unlabeled`` among the types of its pull-request
    trigger fails (issue #370)."""
    assert TIER0_TEXT.count(TIER0_TYPES) == 1
    write(tmp_path, {**GOOD, TIER0: TIER0_TEXT.replace(TIER0_TYPES, types)})
    code, err = check(tmp_path)
    assert code == 1
    assert f"tier0.yml {said}: a label would run the tests again" in err


def test_a_label_type_of_another_trigger_or_workflow_passes(tmp_path: Path) -> None:
    """Only the pull-request trigger of ``tier0.yml`` counts: ``pr-approvals.yml`` runs on labels,
    and the types of another trigger are not those of a pull request."""
    text = TIER0_TEXT.replace(
        "  workflow_dispatch:\n", "  workflow_dispatch:\n  issues:\n    types: [labeled]\n"
    )
    assert "issues:" in text
    write(tmp_path, {**GOOD, TIER0: text})
    code, err = check(tmp_path)
    assert code == 0, err


@pytest.mark.parametrize(
    "new",
    [
        pytest.param("env:\n          run: make test-fast", id="under-env"),
        pytest.param("run: |\n          # make test-fast\n          true", id="in-a-comment"),
    ],
)
def test_a_command_outside_a_step_run_does_not_count(tmp_path: Path, new: str) -> None:
    old = "run: make test-fast TEST_BACKENDS=jax"
    text = TIER0_TEXT.replace(old, new + "\n        run: echo none")
    write(tmp_path, {**GOOD, TIER0: text})
    code, err = check(tmp_path)
    assert code == 1
    assert "the job `make check (jax)` runs no step with `make test-fast`" in err


def test_a_required_job_renamed_fails(tmp_path: Path) -> None:
    text = TIER0_TEXT.replace("name: make check (jax)\n", "name: jax\n")
    write(tmp_path, {**GOOD, TIER0: text})
    code, err = check(tmp_path)
    assert code == 1
    assert "has no job named `make check (jax)`" in err


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param(r'          - \{ name: "float64, part 2 .*\n', "", id="missing"),
        pytest.param(r'          - \{ name: "float32, part .*\n', "", id="no-float32"),
        pytest.param(r'shard: "2/(\d+)"', r'shard: "1/\1"', id="twice"),
        pytest.param(r'name: "float64, part 2 ', 'name: "float64, part 3 ', id="misnamed"),
    ],
)
@pytest.mark.parametrize("workflow", [TIER0, FULL_TIER])
def test_a_part_of_the_jax_full_tier_left_out_fails(
    tmp_path: Path, workflow: str, old: str, new: str
) -> None:
    """A part missing, repeated or misnamed fails, in either workflow, and so do two workflows
    whose parts differ."""
    text, count = re.subn(old, new, TEXTS[workflow])
    assert count
    write(tmp_path, {**GOOD, workflow: text})
    code, err = check(tmp_path)
    assert code == 1
    assert f"{workflow}: the float" in err
    assert "split the JAX full tier into different parts" in err


@pytest.mark.parametrize("workflow", [TIER0, FULL_TIER])
def test_a_part_not_passed_to_the_tests_fails(tmp_path: Path, workflow: str) -> None:
    """A job that runs one part whatever its matrix row fails."""
    old = "SHARD: ${{ matrix.shard }}"
    assert TEXTS[workflow].count(old) == 1
    write(tmp_path, {**GOOD, workflow: TEXTS[workflow].replace(old, 'SHARD: "1/11"')})
    code, err = check(tmp_path)
    assert code == 1
    assert f"{workflow} has no line `{old}`" in err


def test_the_full_tier_workflow_removed_fails(tmp_path: Path) -> None:
    write(tmp_path, {path: text for path, text in GOOD.items() if path != FULL_TIER})
    code, err = check(tmp_path)
    assert code == 1
    assert f"{FULL_TIER} is missing: it runs the parts of the JAX full tier" in err


def test_yaml_extension_is_checked(tmp_path: Path) -> None:
    write(tmp_path, {**GOOD, ".github/workflows/other.yaml": "on: [push]\njobs: {}\n"})
    code, err = check(tmp_path, script=True)
    assert code == 1
    assert "other.yaml has no top-level `permissions:` block" in err
