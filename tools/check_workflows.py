"""Check the GitHub Actions workflows against review rule E5 (docs/agents/review_rules.md).

For every ``.github/workflows/*.yml`` (and ``*.yaml``):

* **Pinned actions.** Every ``uses:`` (step or reusable workflow) names a full 40-character
  commit SHA followed by a version comment: ``uses: actions/checkout@<sha> # v4.2.2``. Local
  actions (``./path``) are exempt; ``docker://`` images must be pinned by ``@sha256:`` digest.
* **Checkout credentials.** Every ``actions/checkout`` step sets ``persist-credentials: false``
  in its ``with:``, so later steps cannot reuse the token stored in ``.git/config``.
* **Least privilege.** The workflow has a top-level ``permissions:`` block; jobs add only the
  extra permissions they need.

And for the workflows of the jobs the main ruleset requires (reference, §5.3; issues #366 and
#370):

* **The commands of the required jobs.** Each job the main ruleset requires, found by its
  ``name:`` in the workflow ``REQUIRED`` names for it (``make check`` and ``make check (jax)`` in
  ``tier0.yml``, ``PR approvals`` in ``pr-approvals.yml``, ``Test changes`` in
  ``test-changes.yml``), runs every command ``REQUIRED`` lists for it: a command is present when
  the ``run:``
  of one of the job's steps (a key of the step itself, not of its ``with:`` or ``env:``) holds it
  as a whole word, outside the lines of a script that start with ``#`` (``make check`` is not
  present in ``make check-tools``). The list names commands, not steps, so a step may be
  renamed. A missing job or command fails. Limits: a step switched off by its ``if:`` still
  counts (accepted by the decision of 11 December 2026); so does a command whose failure the
  script or the step ignores (``echo``, ``|| true``, ``continue-on-error``). Review reads for
  those.
* **No label runs the tests again** (decision of 11 December 2026, issue #370). ``tier0.yml``
  does not list ``labeled`` or ``unlabeled`` among the ``types:`` of its ``pull_request`` (or
  ``pull_request_target``) trigger: the labels are read by ``PR approvals`` and ``Test changes``,
  and a label event would replace the result of ``make check``. Limits: the ``on:`` key unquoted
  and in the block style (a quoted ``"on":`` or an ``on:`` written on one line is not read).

And for the parts of the JAX full tier (reference, §5.4):

* **Every part runs.** Each workflow of ``PARTS`` exists, and the rows of its matrix name, for
  each dtype, every part from 1 to n once, with one n, and the job's name says the dtype and the
  part that its row runs; the two workflows hold the same rows, and pass the dtype and the part
  of the row to the tests (``PART_LINES``). A part missing would leave its tests out of the full
  tier without a word. Limit: the rows and these lines are searched in the whole file, the rows
  in their one-line form, ``- { name: "float64, part 1 of 11", dtype: float64, shard: "1/11" }``.

The workflows are read line by line, without a YAML library: they use the block style, one
key per line, which is all this check needs.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = Path(".github/workflows")
SHA_RE = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
DIGEST_RE = re.compile(r"^docker://[^@\s]+@sha256:[0-9a-f]{64}$")
KEY_RE = re.compile(r"^(?P<key>[A-Za-z0-9_-]+)\s*:(?:\s+(?P<value>.*))?$")
BLOCK_RE = re.compile(r"^[|>][-+0-9]*$")
FALSE_RE = re.compile(r"""^(?:false|'false'|"false")$""")
TIER0 = WORKFLOWS / "tier0.yml"
PR_APPROVALS = WORKFLOWS / "pr-approvals.yml"
TEST_CHANGES = WORKFLOWS / "test-changes.yml"
REQUIRED: dict[tuple[Path, str], tuple[str, ...]] = {
    (TIER0, "make check"): (
        "make check-tools",
        "make check",
        "tools/check_reference_manifest.py",
    ),
    (TIER0, "make check (jax)"): ("make test-fast",),
    (PR_APPROVALS, "PR approvals"): (
        "tools/check_protected_paths.py",
        "tools/version_impact.py",
    ),
    (TEST_CHANGES, "Test changes"): ("tools/check_test_changes.py",),
}
"""The commands each required job must run, by its workflow and the job's ``name:``."""
PARTS = (TIER0, WORKFLOWS / "full-tier.yml")
"""The workflows that run the JAX full tier in parts."""
PART_DTYPES = ("float64", "float32")
PART_LINES = (
    "DTYPE: ${{ matrix.dtype }}",
    "SHARD: ${{ matrix.shard }}",
    'run: make test TEST_BACKENDS=jax TEST_DTYPE="$DTYPE" TEST_SHARD="$SHARD"',
)
"""The lines that pass the dtype and the part of a row to its tests."""
PART_RE = re.compile(
    r"^ *- \{ name: \"(?P<name>[^\"]*)\", dtype: (?P<dtype>\w+), "
    r"shard: \"(?P<index>\d+)/(?P<count>\d+)\" \}$",
    re.MULTILINE,
)
LABEL_TYPES = ("labeled", "unlabeled")
PULL_REQUEST_TRIGGERS = ("pull_request", "pull_request_target")
FIX_PIN = (
    "Resolve the tag to its commit with `gh api repos/<owner>/<repo>/git/ref/tags/<tag>` "
    "(for an annotated tag, dereference it with `gh api repos/<owner>/<repo>/git/tags/<sha>`), "
    "then write `uses: <action>@<40-character sha> # <version>`."
)


@dataclass(frozen=True)
class Line:
    """One meaningful line of a workflow: its number, key column and ``key: value``."""

    number: int
    column: int  # column of the key, after any list dash
    item: bool  # the line starts a list item (``- key: value``)
    key: str | None
    value: str
    comment: str


def _split_comment(text: str) -> tuple[str, str]:
    """``(content, comment)``: a ``#`` starts a comment outside quotes, after a space."""
    quote = ""
    for i, char in enumerate(text):
        if quote:
            if char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif char == "#" and (i == 0 or text[i - 1] in " \t"):
            return text[:i].rstrip(), text[i + 1 :].strip()
    return text.rstrip(), ""


def parse(text: str) -> list[Line]:
    """The non-blank, non-comment lines of ``text``, skipping block scalars (``run: |``)."""
    lines = []
    block = -1  # inside a block scalar: lines indented deeper than this column are its text
    for number, raw in enumerate(text.splitlines(), start=1):
        indent = len(raw) - len(raw.lstrip())
        if block >= 0:
            if not raw.strip() or indent > block:
                continue
            block = -1
        content, comment = _split_comment(raw)
        if not content.strip():
            continue
        body = content.strip()
        column = indent
        item = body == "-" or body.startswith("- ")
        if item:
            rest = body[1:].lstrip()
            column += len(body) - len(rest)
            body = rest
        match = KEY_RE.match(body)
        key = match["key"] if match else None
        value = (match["value"] or "").strip() if match else body
        if key is not None and BLOCK_RE.match(value):
            block = column
        lines.append(Line(number, column, item, key, _unquote(value), comment))
    return lines


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def _mapping(lines: list[Line], index: int) -> list[Line]:
    """The lines of the mapping that holds ``lines[index]`` (a step, for a ``uses:``)."""
    column = lines[index].column
    start = index  # walk back to the step's dash, which may sit on another key: `- name: ...`
    while (
        not (lines[start].item and lines[start].column == column)
        and start > 0
        and lines[start - 1].column >= column
    ):
        start -= 1
    end = index + 1
    while (
        end < len(lines)
        and lines[end].column >= column
        and not (lines[end].item and lines[end].column == column)
    ):
        end += 1
    return lines[start:end]


def _persists_credentials(step: list[Line]) -> bool:
    """Whether a checkout step leaves ``persist-credentials`` at its default (true)."""
    column = step[0].column
    for i, line in enumerate(step):
        if line.key != "with" or line.column != column:
            continue
        if line.value:  # flow mapping: `with: {persist-credentials: false}`
            return not re.search(r"persist-credentials\s*:\s*['\"]?false\b", line.value)
        for inner in step[i + 1 :]:
            if inner.column <= column:
                break
            if inner.key == "persist-credentials" and FALSE_RE.match(inner.value):
                return False
    return True


def check_workflow(path: Path, root: Path) -> list[str]:
    rel = path.relative_to(root)
    lines = parse(path.read_text())
    errors = []
    if not any(line.key == "permissions" and line.column == 0 for line in lines):
        errors.append(
            f"{rel} has no top-level `permissions:` block. Add `permissions:` with "
            "`contents: read` at the top of the workflow, and give each job only the extra "
            "permissions it needs in its own `permissions:`."
        )
    for i, line in enumerate(lines):
        if line.key != "uses":
            continue
        where = f"{rel}:{line.number}"
        ref = line.value
        if ref.startswith("./"):
            continue
        if ref.startswith("docker://"):
            if not DIGEST_RE.match(ref):
                errors.append(
                    f"{where}: `uses: {ref}` is not pinned to an image digest. "
                    "Write `uses: docker://<image>@sha256:<digest> # <tag>`."
                )
            continue
        if not SHA_RE.match(ref):
            errors.append(f"{where}: `uses: {ref}` is not pinned to a full commit SHA. {FIX_PIN}")
        elif not line.comment:
            errors.append(
                f"{where}: `uses: {ref}` has no version comment. Add the version the SHA "
                "resolves to after it, for example `# v4.2.2`, so Dependabot can update both."
            )
        action = ref.split("@", 1)[0].lower()
        if action == "actions/checkout" and _persists_credentials(_mapping(lines, i)):
            errors.append(
                f"{where}: this actions/checkout step keeps the token in .git/config. Add "
                "`persist-credentials: false` under its `with:`; a later step that needs to "
                "push should receive a token explicitly instead."
            )
    return errors


def job_runs(text: str) -> dict[str, list[str]]:
    """The ``run:`` texts of each job of a workflow, by the job's ``name:`` (or its key, if it
    has none); a block scalar's lines are joined by spaces."""
    raw = text.splitlines()
    jobs: dict[str, tuple[str, list[str]]] = {}
    in_jobs = False
    current = ""
    step = -1  # the column of the keys of a step of the current job, once its `steps:` is seen
    for line in parse(text):
        if line.column == 0:
            in_jobs = line.key == "jobs"
            current = ""
            continue
        if not in_jobs:
            continue
        if line.column == 2 and line.key and not line.item:
            current = line.key
            jobs[current] = (current, [])
            step = -1
            continue
        if not current:
            continue
        runs = jobs[current][1]
        if line.column == 4 and not line.item:
            if line.key == "name":
                jobs[current] = (line.value, runs)
            step = 0 if line.key == "steps" else -1
            continue
        if step == 0 and line.item:
            step = line.column
        if line.key == "run" and step > 0 and line.column == step:
            if BLOCK_RE.match(line.value):
                block = []
                for text_line in raw[line.number :]:
                    indent = len(text_line) - len(text_line.lstrip())
                    if text_line.strip() and indent <= line.column:
                        break
                    if not text_line.strip().startswith("#"):
                        block.append(text_line.strip())
                runs.append(" ".join(block))
            else:
                runs.append(line.value)
    return dict(jobs.values())


def _holds(run: str, command: str) -> bool:
    """Whether ``run`` holds ``command`` as a whole word."""
    return re.search(rf"(?<![\w./-]){re.escape(command)}(?![\w-])", run) is not None


def check_required(root: Path) -> list[str]:
    """The commands of ``REQUIRED`` that their job does not run, in its workflow."""
    errors = []
    for workflow in dict.fromkeys(workflow for workflow, _ in REQUIRED):
        required = {
            job: commands for (where, job), commands in REQUIRED.items() if where == workflow
        }
        path = root / workflow
        if not path.is_file():
            errors.append(
                f"{workflow} is missing: it holds the jobs the main ruleset requires "
                f"({', '.join(required)}). Restore it."
            )
            continue
        jobs = job_runs(path.read_text())
        for job, commands in required.items():
            if job not in jobs:
                errors.append(
                    f"{workflow} has no job named `{job}`, which the main ruleset requires. "
                    "Restore the job, with that `name:` (reference, §5.3)."
                )
                continue
            for command in commands:
                if not any(_holds(run, command) for run in jobs[job]):
                    errors.append(
                        f"{workflow}: the job `{job}` runs no step with `{command}`. Restore the "
                        "step that runs it: the guards of reference, §5.3 rely on it (issues "
                        "#366 and #370)."
                    )
    return errors


def pull_request_types(text: str) -> list[str]:
    """The ``types:`` of the ``pull_request`` and ``pull_request_target`` triggers of a
    workflow's ``on:``, in a flow list (``[a, b]``) or a block list."""
    lines = parse(text)
    found: list[str] = []
    in_on = False
    trigger = -1  # the column of the current pull-request trigger, once seen
    for i, line in enumerate(lines):
        if line.column == 0:
            in_on = line.key == "on"
            trigger = -1
            continue
        if not in_on:
            continue
        if line.key in PULL_REQUEST_TRIGGERS:
            trigger = line.column
            if "types" in line.value:  # flow mapping: `pull_request: {types: [a, b]}`
                found += re.findall(r"[A-Za-z_]+", line.value.split("types", 1)[1])
            continue
        if trigger >= 0 and line.column <= trigger and not line.item:
            trigger = -1
        if trigger < 0 or line.key != "types":
            continue
        if line.value:
            found += [part.strip(" '\"") for part in line.value.strip("[]").split(",")]
        for inner in lines[i + 1 :]:
            if not (inner.item and inner.key is None):
                break
            found.append(inner.value)
    return [kind for kind in found if kind]


def check_label_trigger(root: Path) -> list[str]:
    """``tier0.yml`` runs on no label event (decision of 11 December 2026, issue #370)."""
    path = root / TIER0
    if not path.is_file():
        return []  # check_required says it is missing
    labels = [kind for kind in pull_request_types(path.read_text()) if kind in LABEL_TYPES]
    if not labels:
        return []
    return [
        f"{TIER0} runs on {' and '.join(f'`{kind}`' for kind in labels)}: a label would run the "
        "tests again, and its run would replace the result of `make check`. Remove "
        f"{'them' if len(labels) > 1 else 'it'} from the `types:` of its pull-request trigger; "
        f"the labels are read by `PR approvals` ({PR_APPROVALS}), `Test changes` "
        f"({TEST_CHANGES}) and the full tier of full-tier.yml (reference, §5.3; issue #370)."
    ]


def check_parts(root: Path) -> list[str]:
    """The parts of the JAX full tier that a workflow of ``PARTS`` leaves out, repeats or
    misnames, or does not pass to the tests, and the workflows whose parts differ."""
    errors = []
    rows: dict[Path, list[tuple[str, ...]]] = {}
    for workflow in PARTS:
        path = root / workflow
        if not path.is_file():
            errors.append(
                f"{workflow} is missing: it runs the parts of the JAX full tier. Restore it "
                "(reference, §5.4)."
            )
            continue
        text = path.read_text()
        lines = {line.strip() for line in text.splitlines()}
        errors += [
            f"{workflow} has no line `{line}`: each job of the JAX full tier passes the dtype and "
            "the part of its matrix row to the tests. Restore the line (reference, §5.4)."
            for line in PART_LINES
            if line not in lines
        ]
        rows[workflow] = PART_RE.findall(text)
        for dtype in PART_DTYPES:
            parts = [row for row in rows[workflow] if row[1] == dtype]
            count = len(parts)
            expected = [
                (f"{dtype}, part {index} of {count}", dtype, str(index), str(count))
                for index in range(1, count + 1)
            ]
            if not parts or parts != expected:
                errors.append(
                    f"{workflow}: the {dtype} parts of the JAX full tier are not every part from 1 "
                    f"to n, once and in order: {[row[0] for row in parts]}, shards "
                    f"{['/'.join(row[2:]) for row in parts]}. Write one matrix row per part, "
                    f'`- {{ name: "{dtype}, part <i> of <n>", dtype: {dtype}, shard: "<i>/<n>" }}`'
                    "; a part left out leaves its tests out (reference, §5.4)."
                )
    if len({tuple(found) for found in rows.values()}) > 1:
        errors.append(
            f"{' and '.join(map(str, rows))} split the JAX full tier into different parts. Give "
            "both the same matrix rows (reference, §5.4)."
        )
    return errors


def workflows(root: Path) -> list[Path]:
    folder = root / WORKFLOWS
    return sorted([*folder.glob("*.yml"), *folder.glob("*.yaml")])


def check(root: Path) -> list[str]:
    errors = []
    for path in workflows(root):
        errors += check_workflow(path, root)
    return errors + check_required(root) + check_label_trigger(root) + check_parts(root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO, help="repository root")
    args = parser.parse_args(argv)
    errors = check(args.root)
    for error in errors:
        print(f"check_workflows: {error}", file=sys.stderr)
    if not errors:
        print(f"check_workflows: OK, {len(workflows(args.root))} workflows.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
