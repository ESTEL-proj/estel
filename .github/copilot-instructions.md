<!-- GENERATED from AGENTS.md by `python tools/check_agent_mirrors.py --fix`. Do not edit: change AGENTS.md (protected) and regenerate. -->

# AGENTS.md — ESTEL

<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. Read docs/policy/VERSIONING.md. -->

**Within one value of `STATISTICS_REFERENCE`, statistics and test results are unchanged up to the tolerances of `tests/tolerances.toml`.**

ESTEL computes scattering-transform statistics and simple syntheses. Most changes are written by coding agents. This file is the context every agent reads first; Claude Code reads it through `CLAUDE.md`, GitHub Copilot through its generated mirror.

## Golden rules

1. Statistics never change silently. If your change alters any reference value, stop: it requires bumping `STATISTICS_REFERENCE` and a human decision. Open an issue instead. The one exception is a task of a register card that changes values (`changes_values = "yes"`), which follows `docs/agents/value_changes.md`: its pull request lists the coefficients it changes, leaves their reference tests red, and a maintainer regenerates the references.
2. Never edit protected paths (see below). Never weaken, skip or delete a test to make CI pass. Never merge a pull request, switch on auto-merge, set or remove a label, or push a tag, unless a maintainer tells you to in your session.
3. `torch` and `jax` are imported only in `src/estel/backend/`. L1 and L2 code is functional: no in-place updates, no Python control flow on array values.
4. Every mathematical change goes through `docs/maths.md` (with an `M-` ID), `estel._spec`, and a reference regeneration by a human.
5. Declare the version impact in `changes/<PR>.<major|minor|patch>.md`. CI computes the real one.
6. One topic per PR, branched from `origin/main` (golden rule 14). Name follow-ups explicitly.
7. Public API changes start in `api/manifest.json`. Additions are minors, breaking changes majors, unless a maintainer sets the label `minor-api-break` (step 2, `docs/policy/VERSIONING.md`).
8. Error messages say what to do next: agents read them.
9. Before opening a PR, run `make check` (tier 0, locally), and paste its summary, with the commit it ran on, under the heading "## make check" of the description (`.github/PULL_REQUEST_TEMPLATE.md`). A PR into the integration branch of a card that changes values passes it but for the reference tests whose values the card changes (`docs/agents/value_changes.md`).
10. When the specification is ambiguous, ask in an issue. Do not choose.
11. **Step discipline.** A new capability enters ESTEL only through its card in the register of later features (`docs/register/`), and ships as the new behaviour once done (reference, §1.3).
12. **Public or internal.** Only names listed in `api/manifest.json` are public. Anything else lives in a private module (`_name.py`) or starts with an underscore. Every internal name follows the tree of geometries (reference, §2.4.1; review rule X11).
13. **Tests are as short as possible.** The fast tier must stay under 2 minutes of wall time on CI and under 1 minute for a local `make check`. A new test runs in under 1 second, on the smallest data that exercises the behaviour (for example 16 x 16 or 32 x 32 pixels, J = 2 or 3); a test that cannot is marked slow, with the reason in its docstring, and runs in the full tier only. Large configurations, second-order gradients, and a second dtype for tests of logic belong to the full tier. Before adding a test, check that no existing test already covers the behaviour. A pull request that makes the fast tier slower by more than 10 % says why in its description, with the before and after times. In 2D, including the 2D blocks of tensor products, tests, benchmark cases and parity cases use L ≤ 4, the default: the cost grows fast with L (S4 has L³ orientations). L > 4 enters the repository only where a human approved it on an issue, marked on its line with `# allow-large-L: #<issue>`; `make check` enforces it (`tools/check_orientations.py`). An agent that judges a local run with L > 4 essential to check a feature may make it, outside the repository, and says so to the human in its report.
14. **Branches from `origin/main`.** Sessions never check out `main`: run `git fetch origin`, then create the branch from `origin/main` (`git switch -c <branch> --no-track origin/main`). Another session's worktree may hold `main`, and git refuses a branch open in two worktrees. `--no-track` writes nothing to `.git/config`, a file a sandboxed session cannot write; for the same reason, push with `git push origin <branch>`, without `-u`. The authors of a card that changes values branch from its integration branch instead (`docs/agents/value_changes.md`).
15. **Read sections, not files.** Read the sections an issue cites, found by their heading or their ID (`grep -n`), not whole specification files. The reference's §10 (later developments) and §11 (risks), the decision logs and the archived transfer document are read only when the issue cites them. An issue's inputs cite sections (for example (reference, §2.3.1), maths M-NORM), never a whole file. When a citation is missing or too broad, ask on the issue rather than read everything.
16. **The register of later features.** Each entry of the register is a card in `docs/register/` (view: `docs/register/README.md`), whatever its step (2a, 2b, 3 or the queue). Something found during work that belongs to a later step (2a, 2b or 3) becomes a new card with `step = "queue"` and `status = "decision"`, the next free LF number, and optionally a suggested step in its body. Never change the step, phase, status or content of an existing card unless your task names that card.
17. **Independent review.** Before opening a pull request, launch a fresh reviewer (a new agent session or a subagent). Give it only the diff against `origin/main`, the issue and its decisions, `docs/agents/review_rules.md` and the spec sections they cite, never your own reasoning. Fix or answer each finding, and list them, with what you did, under the heading "## Independent review" of the PR description. The check `PR description` fails without these two sections: before opening the PR, run `python tools/check_pr_description.py --body-file <file>` on its description. A later round goes to the same reviewer.

## Layer map

| Layer | Where | May import |
|---|---|---|
| Frontend (public API) | `src/estel/__init__.py` and public modules | everything below |
| Engine layer | `src/estel/engines/` | engines, never a backend directly |
| L2 skeleton | `src/estel/scattering/`, `statistics/`, `synthesis/`, `functional/`, `spectra/` | L1, L0 protocol |
| L1 geometry | `src/estel/data/`, `wavelets/` | L0 protocol |
| L0 primitives | `src/estel/backend/` | `torch`, and `jax` (experimental) |
| Files (used by L2) | `src/estel/io/` | NumPy and `estel._reference` only |
| Oracle | `src/estel/_spec/` | NumPy only, nothing from `estel` |
| Rust engine (step 2) | `rust/` | — (local rules in `rust/AGENTS.md`) |

The static plan (`STPlan`) is built in NumPy when an operator is constructed. Masks and their reweighting maps are part of it: they are static.

## Numerical rules (summary; details in `docs/agents/jax_rules.md`)

- Build per-level results in lists, then `stack`; no preallocation filled by index.
- Shapes are static; index sets, crop widths, stencils and mean denominators live in the plan.
- No `.item()`, `float(x)`, `if x.isnan().any()` inside the computation.
- Every computation runs in float32 (default) and float64; no hard-coded float64 constant.
- Loops run over scales and levels, never over coefficients. A reorganisation of the loop that makes the computation faster or lighter is accepted if every value stays within the tolerances of the reference values and the benchmark shows its gain; one that changes values is a change of the statistics, under golden rule 1 and §7.1 of the reference (reference, §3.1, rule 8).
- Safe modulus (double `where`); masks are weights; no `custom_vjp` in the Python engine. Second order must work on PyTorch and JAX.

## Protected paths (CODEOWNER approval)

`tests/reference/**`, `tests/tolerances.toml`, `src/estel/_reference.py`, `CHANGELOG.md`, `tests/parity/fixtures/**`, `docs/transfer/**`, `docs/reference/**`, `docs/validation/**`, `src/estel/_spec/**`, `docs/maths.md`, `docs/maths_step2.md`, `docs/register/**`, `docs/policy/**`, `api/manifest.json`, `AGENTS.md`, `CLAUDE.md` and their mirrors, `docs/agents/review_rules.md`, `docs/agents/value_changes.md`, `.github/**`, `bench/thresholds.toml`; the code of the guards: `tools/**`, `tests/_tolerances.py`, `tests/conftest.py`, and, at the root, `Makefile`, `pyproject.toml`, `uv.lock` and `.readthedocs.yaml`; the files of Claude Code sessions, `.claude/**`; in step 2, the Rust binding and the capability schema. A pull request names the entries of this list it touches under the heading "## Protected paths" of its description, or "none" (`python tools/check_protected_paths.py --base origin/main` prints them), and one that touches an entry stays red until a maintainer sets the label `protected-ok`.

The reference, `docs/reference/`, and `docs/maths.md` are the specification of ESTEL (`docs/reference/README.md`), with `docs/maths_step2.md` for the proposals of step 2. `docs/transfer/`, the transfer document, is the archive of step 1, frozen at 1.0.0: cite a section that moved as "(reference, §3.1)", one that stayed as "(transfer document, Part IV, §22)"; `docs/reference/MAPPING.md` says which. All are protected, and change only when a maintainer asks for it; never edit them on your own initiative. Nothing in `docs/maths_step2.md` is implemented unless a task says so; implement from `docs/maths.md`.

## Commands

| Command | What |
|---|---|
| `make check` | the fast tier of tier 0, as CI runs it on a pull request: lint, types, import contracts, AST layer rules, manifest, mirrors, maths IDs, retired names, docstrings, identifiers, orientations, workflows, register, bench reports, changelog, reference checksums, the tests not marked slow or serial (float64, and float32 for those marked `dtype`; JAX: those marked `jax_smoke`; `tests/tools/` only when tools change); about 20 s, budget 60 s |
| `make check-full` | the full tier, as CI runs it on `main`, nightly and with the `full-ci` label: every test, both backends, float32 and float64 |
| `make check-tools` | tier 0 without the test suites: the check tools of `make check` |
| `make mirrors-fix` | regenerate `.github/copilot-instructions.md` after changing `AGENTS.md` |
| `make test-spec` | spec parity against the oracle |
| `make parity` | STL parity (step 1 only; needs the parity container) |
| `make bench` | the benchmark of 1.0.0, outside CI: ESTEL natively, checked against `origin/main` (run `git fetch origin` first; against the oracle: `BENCH_CHECK=oracle`); STL and ESTEL in the parity container on request (`BENCH_ENV=container`, after `make parity-image`) (reference, §6.3; `bench/README.md`) |
| `make bench-reports` | regenerate `bench/RESULTS.md`, and every copy of its block of current performance, from `bench/reports/` after adding or changing a report |

When every changed file is in the no-test scope (`docs/`, `.github/`, `changes/`; `.gitignore`, `LICENSE`, `NOTICE` and `README.md` at the root; every `AGENTS.md` and `CLAUDE.md`; none read by a test), that is when `python tools/ci_scope.py --base origin/main` prints `tests=false`, run `make check-tools` instead of `make check` before opening the PR. CI does the same.

## More context

Before editing in `src/estel/backend/`, `src/estel/engines/`, `src/estel/_spec/`, `tests/reference/` or `rust/`, read the `AGENTS.md` of that directory: it holds the local rules.

`docs/agents/architecture.md` (and its "do not copy from STL" section), `jax_rules.md`, `differentiation.md`, `testing.md`, `review_rules.md`, `value_changes.md` (a card that changes values), `storage.md`; the sections of the reference (`docs/reference/`) and of `docs/maths.md` an issue cites (golden rule 15); `docs/policy/`.

A plot or diagnostic you need and ESTEL lacks: comment on #186 (LF11).
