"""Check the mapping between docs/maths.md, the oracle estel._spec and the tests (reference, §4.1).

* **Definitions.** An ID (``M-...``) is defined by a heading of ``docs/maths.md``
  (``#### M-S1``, ``### 1.4 Masks of the scattering layers — M-MASK``). Each ID is defined
  once, and every ID cited in the text of ``docs/maths.md`` is defined, in ``docs/maths.md``
  or in ``docs/maths_step2.md``: the entries of step 2 cite each other and move one at a time
  (issue #359).
* **Oracle.** Every public top-level function of ``src/estel/_spec/`` lists in its docstring
  the IDs it implements, and each of them is defined, in ``docs/maths.md`` or, ahead of its
  engine, in ``docs/maths_step2.md`` (below).
* **Tests.** Tests cite IDs with ``@pytest.mark.maths("M-S1", ...)`` (or a module-level
  ``pytestmark``); each cited ID is defined, in either file.
* **Coverage** (the other direction): every ID of ``docs/maths.md`` has at least one ``_spec``
  function and at least one test, except those of the sections without an oracle by decision,
  which need a test and no ``_spec`` function, and those listed below as not yet implemented.

**Ahead of their engine.** For a register card that changes values, the oracle lands first, in
a pull request of its own, citing the ID of its entry in ``docs/maths_step2.md``; the entry moves
to ``docs/maths.md`` later, with the engine (``docs/agents/value_changes.md``; reference, §4.1).
An ID defined by a heading of ``docs/maths_step2.md`` and by none of ``docs/maths.md`` may
therefore be cited by ``_spec`` functions and tests; the text of ``docs/maths.md`` may cite it
too (above). One that an oracle function cites needs a test, like any other; one that no oracle
function cites needs nothing, since ``docs/maths_step2.md`` holds proposals. The summary counts
the IDs that an oracle function cites ahead of their engine apart. An ID defined in both files
is one of ``docs/maths.md``.

**Without an oracle by decision.** ``SECTIONS_WITHOUT_ORACLE`` lists the sections of
``docs/maths.md`` that have no oracle, each with the decision that says so: section 5, the
syntheses (transfer document, Part IV, §22, row of 21 November 2026, "No oracle for the
syntheses"; task T6.1): the decision stays in the archived log, and the reference, §5.1, cites
it there.
Each of their IDs needs at least one test; a ``_spec`` function that cites one is an error, and
so is an entry whose section defines no ID. ``IDS_WITH_ORACLE`` lists the IDs of these sections
that a later decision gives an oracle: the start, the frequency cut and the filtered variable of the
syntheses (decision of 30 December 2026, ``docs/register/decisions.md``, "An oracle for the start,
the filtered variable and the cut"). They need a ``_spec`` function and a test, like the IDs of any
other section; an entry that no section without an oracle defines is an error.

**Not yet implemented.** The oracle covers sections 1 (2D) and 2 (1D) of
``docs/maths.md`` (task T2.6, issue #18), section 3 (tensor products; task T3.3, issue #126),
the 2D power spectrum M-PS-2D (task T4.2, issue #149) and section 4 (HEALPix; task T5.4, issue
#165): both lists are empty. ``NOT_YET_IMPLEMENTED_SECTIONS``
and ``NOT_YET_IMPLEMENTED_IDS`` list what the coverage step accepts without an oracle function
or a test, each with the task that implements it; that task removes its own entries. An entry
that names nothing, or whose IDs all have an oracle function and a test, is an error: remove it.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MATHS = Path("docs/maths.md")
# The mathematics proposed for step 2: its IDs may be cited by an oracle written ahead of its
# engine (docs/agents/value_changes.md).
MATHS_STEP2 = Path("docs/maths_step2.md")
SPEC = Path("src/estel/_spec")
TESTS = Path("tests")
# What the coverage step accepts as not yet implemented, with the task that implements it and
# removes the entry (decision of the maintainer on issue #18).
NOT_YET_IMPLEMENTED_SECTIONS: dict[str, str] = {}
# Sections without an oracle by decision, with the decision: their IDs need a test and no
# _spec function.
SECTIONS_WITHOUT_ORACLE = {
    "5": (  # syntheses
        'transfer document, Part IV, §22, row of 21 November 2026, "No oracle for the syntheses"'
    ),
}
# The IDs of these sections that have an oracle all the same, with the decision.
_ORACLE_OF_THE_START = (
    'docs/register/decisions.md, row of 30 December 2026, "An oracle for the start, the filtered '
    'variable and the cut"'
)
IDS_WITH_ORACLE = {
    "M-SYN-INIT": _ORACLE_OF_THE_START,
    "M-SYN-NYQ": _ORACLE_OF_THE_START,
    "M-SYN-PRECOND": _ORACLE_OF_THE_START,
}
NOT_YET_IMPLEMENTED_IDS: dict[str, str] = {}
SECTION_RE = re.compile(r"^##\s+(\d+)\.")
ID_RE = re.compile(r"(?<![\w-])M-[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*(?![\w-])")
HEADING_RE = re.compile(r"^#{1,6}\s")


def defined_ids(text: str) -> tuple[Counter[str], set[str]]:
    """IDs defined by headings (with their counts), and IDs cited outside code fences."""
    defined: Counter[str] = Counter()
    cited: set[str] = set()
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue  # formulas and code blocks neither define nor cite IDs
        if HEADING_RE.match(line):
            defined.update(ID_RE.findall(line))
        cited.update(ID_RE.findall(line))
    return defined, cited


def id_sections(text: str) -> dict[str, str]:
    """``{id: section}``: the number of the top-level section (``## 3. Tensor products``) whose
    headings define each ID; ``""`` before the first numbered section."""
    sections: dict[str, str] = {}
    section = ""
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not HEADING_RE.match(line):
            continue
        numbered = SECTION_RE.match(line)
        if numbered:
            section = numbered.group(1)
        for mid in ID_RE.findall(line):
            sections.setdefault(mid, section)
    return sections


def step2_ids(root: Path, defined: set[str]) -> set[str]:
    """The IDs that an oracle, a test or the text of ``docs/maths.md`` may cite ahead of their
    engine: defined by a heading of ``docs/maths_step2.md`` and by none of ``docs/maths.md``
    (``defined``)."""
    path = root / MATHS_STEP2
    if not path.exists():
        return set()
    return set(defined_ids(path.read_text())[0]) - defined


def not_yet_implemented(
    sections: dict[str, str], covered: set[str]
) -> tuple[dict[str, str], list[str]]:
    """``{id: task}`` for the IDs the lists accept without an oracle function or a test, and the
    errors of the lists themselves: an entry that names nothing, or that is no longer needed."""
    pending: dict[str, str] = {}
    errors = []
    for section, task in NOT_YET_IMPLEMENTED_SECTIONS.items():
        members = sorted(mid for mid, found in sections.items() if found == section)
        if not members:
            errors.append(
                f"NOT_YET_IMPLEMENTED_SECTIONS lists section {section} ({task}), but no ID of "
                f"{MATHS} is defined there. Remove the entry from tools/check_maths_ids.py."
            )
        elif all(mid in covered for mid in members):
            errors.append(
                f"NOT_YET_IMPLEMENTED_SECTIONS lists section {section} ({task}), but every ID of "
                "that section has an oracle function and a test. Remove the entry from "
                "tools/check_maths_ids.py."
            )
        pending.update(dict.fromkeys(members, task))
    for mid, task in NOT_YET_IMPLEMENTED_IDS.items():
        if mid not in sections:
            errors.append(
                f"NOT_YET_IMPLEMENTED_IDS lists {mid} ({task}), which {MATHS} does not define. "
                "Remove the entry from tools/check_maths_ids.py."
            )
        elif mid in covered:
            errors.append(
                f"NOT_YET_IMPLEMENTED_IDS lists {mid} ({task}), which has an oracle function and "
                "a test. Remove the entry from tools/check_maths_ids.py."
            )
        pending[mid] = task
    return pending, errors


def without_oracle(sections: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """``{id: decision}`` for the IDs of the sections without an oracle by decision, less those
    of ``IDS_WITH_ORACLE``, and the errors of the two lists: a section that defines no ID, and an
    ID that none of these sections defines."""
    found: dict[str, str] = {}
    errors = []
    for section, decision in SECTIONS_WITHOUT_ORACLE.items():
        members = sorted(mid for mid, where in sections.items() if where == section)
        if not members:
            errors.append(
                f"SECTIONS_WITHOUT_ORACLE lists section {section} ({decision}), but no ID of "
                f"{MATHS} is defined there. Remove the entry from tools/check_maths_ids.py."
            )
        found.update(dict.fromkeys(members, decision))
    for mid, decision in IDS_WITH_ORACLE.items():
        if found.pop(mid, None) is None:
            errors.append(
                f"IDS_WITH_ORACLE lists {mid} ({decision}), which no section without an oracle of "
                f"{MATHS} defines. Remove the entry from tools/check_maths_ids.py."
            )
    return found, errors


def spec_ids(spec_dir: Path, root: Path) -> tuple[dict[str, set[str]], list[str]]:
    """``{id: {function, ...}}`` from the docstrings of public ``_spec`` functions."""
    found: dict[str, set[str]] = {}
    errors = []
    for path in sorted(spec_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                continue
            where = f"{path.relative_to(root)}:{node.lineno} {node.name}"
            ids = ID_RE.findall(ast.get_docstring(node) or "")
            if not ids:
                errors.append(
                    f"{where} cites no maths ID. List the IDs it implements in its docstring "
                    "(for example 'Implements M-S1.'), or make it private with a leading "
                    "underscore if it is a helper."
                )
            for mid in ids:
                found.setdefault(mid, set()).add(where)
    return found, errors


def _maths_marker_ids(node: ast.expr) -> list[str] | None:
    """The IDs of a ``pytest.mark.maths(...)`` expression, or None if it is not one."""
    if not isinstance(node, ast.Call):
        return None
    if not ast.unparse(node.func).endswith("mark.maths"):
        return None
    ids = []
    for arg in node.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            ids.append(arg.value)
    return ids


def cited_by_tests(tests_dir: Path, root: Path) -> dict[str, set[str]]:
    """``{id: {test, ...}}`` from ``pytest.mark.maths`` markers under ``tests_dir``."""
    found: dict[str, set[str]] = {}
    for path in sorted(tests_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            exprs: list[ast.expr] = []
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                exprs = list(node.decorator_list)
            elif isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
            ):
                value = node.value
                exprs = list(value.elts) if isinstance(value, ast.List | ast.Tuple) else [value]
            for expr in exprs:
                ids = _maths_marker_ids(expr)
                if ids is None:
                    continue
                where = f"{path.relative_to(root)}:{getattr(node, 'lineno', '?')}"
                for mid in ids:
                    found.setdefault(mid, set()).add(where)
    return found


def check(root: Path) -> list[str]:
    maths = root / MATHS
    if not maths.exists():
        return [f"{MATHS} is missing. Restore it from main."]
    text = maths.read_text()
    defined_counts, cited = defined_ids(text)
    defined = set(defined_counts)
    errors = []

    for mid, count in sorted(defined_counts.items()):
        if count > 1:
            errors.append(f"{MATHS}: {mid} is defined by {count} headings; an ID is defined once.")
    ahead = step2_ids(root, defined)
    for mid in sorted(cited - defined - ahead):
        errors.append(
            f"{MATHS} cites {mid}, which no heading defines, in {MATHS} or in {MATHS_STEP2}. "
            "Fix the reference, or ask the maintainers to define it (both files are protected)."
        )

    spec, spec_errors = spec_ids(root / SPEC, root) if (root / SPEC).exists() else ({}, [])
    errors += spec_errors
    for mid in sorted(spec.keys() - defined - ahead):
        for where in sorted(spec[mid]):
            errors.append(
                f"{where} cites {mid}, which {MATHS} does not define, nor {MATHS_STEP2}. Use an "
                f"ID of {MATHS}, or one of {MATHS_STEP2} for an oracle written ahead of its "
                "engine (docs/agents/value_changes.md)."
            )

    tests = cited_by_tests(root / TESTS, root) if (root / TESTS).exists() else {}
    for mid in sorted(tests.keys() - defined - ahead):
        for where in sorted(tests[mid]):
            errors.append(
                f"{where} marks {mid}, which {MATHS} does not define, nor {MATHS_STEP2}. Use an "
                "ID that one of these files defines."
            )
    for mid in sorted((spec.keys() & ahead) - tests.keys()):
        errors.append(
            f"{mid} has no test: an oracle function cites it ahead of its engine "
            f"({MATHS_STEP2}), and it needs a test like any other. Mark a test with "
            f"@pytest.mark.maths({mid!r})."
        )

    sections = id_sections(text)
    pending, list_errors = not_yet_implemented(sections, spec.keys() & tests.keys())
    errors += list_errors
    no_oracle, no_oracle_errors = without_oracle(sections)
    errors += no_oracle_errors
    for mid in sorted(spec.keys() & no_oracle.keys()):
        for where in sorted(spec[mid]):
            errors.append(
                f"{where} cites {mid}, whose section has no oracle by decision "
                f"({no_oracle[mid]}). Remove the function, or ask the maintainers to change "
                "the decision and list the ID in IDS_WITH_ORACLE."
            )
    for mid in sorted(defined - spec.keys() - pending.keys() - no_oracle.keys()):
        errors.append(
            f"{mid} has no oracle function. Add one to {SPEC}/ whose docstring cites {mid}."
        )
    for mid in sorted(defined - tests.keys() - pending.keys()):
        errors.append(f"{mid} has no test. Mark a test with @pytest.mark.maths({mid!r}).")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO, help="repository root")
    args = parser.parse_args(argv)
    errors = check(args.root)
    for error in errors:
        print(f"check_maths_ids: {error}", file=sys.stderr)
    if not errors:
        text = (args.root / MATHS).read_text()
        defined, _ = defined_ids(text)
        sections = id_sections(text)
        pending, _ = not_yet_implemented(sections, set())
        no_oracle, _ = without_oracle(sections)
        waiting = len(defined.keys() & pending.keys())
        tested = len(defined.keys() & no_oracle.keys())
        spec_dir = args.root / SPEC
        spec = spec_ids(spec_dir, args.root)[0] if spec_dir.exists() else {}
        ahead = len(spec.keys() & step2_ids(args.root, set(defined)))
        print(
            f"check_maths_ids: OK, {len(defined)} IDs of {MATHS}: "
            f"{len(defined) - waiting - tested} with an oracle function and a test, {tested} with "
            f"a test and no oracle by decision, {waiting} listed as not yet implemented; {ahead} "
            f"of {MATHS_STEP2} ahead of their engine, with an oracle function and a test."
        )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
