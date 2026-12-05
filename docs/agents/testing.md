# Tests, reference values, tolerances

Summary of the reference, [§5 — Tests, reference values, tolerances](../reference/05_tests.md#5-tests-reference-values-tolerances). The reference is authoritative.

## Test families ([§5.1](../reference/05_tests.md#51-test-families))

| Family | What |
| --- | --- |
| Backend conformance | each L0 primitive vs NumPy float64, values and gradients |
| Spec parity | ESTEL vs the `_spec` oracle, float64, small inputs, every combination (`make test-spec`) |
| Reference values | seeded inputs and stored outputs in `tests/reference/*.npz`, including normalisation references; every backend and dtype |
| Invariances | time reversal, scaling, constant shift, batch/channel/block permutations, all-valid mask = no mask, single-block tensor product = the Cartesian geometry of its block; rotations come with the joint design of the filters (reference, §10.7.10) |
| Differentiation | the table of [differentiation.md](differentiation.md), float64 |
| Synthesis | the API (runs, checkpoints, resumes), and one comparison with STL over the first iterations (T6.1, full tier) |
| maths ↔ spec ↔ tests | every `M-` ID has a `_spec` function and a test, and vice versa (`tools/check_maths_ids.py`); an oracle function written ahead of its engine cites its ID in `docs/maths_step2.md`, and needs a test too ([value_changes.md](value_changes.md)) |
| API | manifest up to date, public vs internal, actionable error messages |
| Reserved interfaces | each step-2 interface exercised through its trivial implementation |
| STL parity | ESTEL vs STL in float64, frozen at 1.0.0: a pull request that changes values removes the parity tests it breaks (`docs/register/decisions.md`, row "Versions" of 20 November 2026). STL's results are fixtures of `tests/parity/fixtures/` (protected), made in the container by `make parity-fixtures`; the tests compare with them through `tests/parity/_compare.py` |

Every test runs in float32 and float64 (the `dtype` fixture, parametrised by `tests/conftest.py`; `ESTEL_TEST_DTYPE` restricts a full run to one), on PyTorch and on the experimental JAX backend (`ESTEL_TEST_BACKEND=torch|jax`, the `backend` fixture; `tests/_backends.py`), one backend per process. `tests/backend/test_torch.py` and `test_jax.py` run only on their own backend.

## Speed and tiers ([§5.4](../reference/05_tests.md#54-test-speed-the-fast-and-the-full-tier))

Tests are as short as possible (golden rule 13; review rule C11). Two tiers, `pytest --tier fast|full`:

- **fast** (`make check`, under 60 s; CI on a PR, under 120 s per job): the tests not marked `slow` or `serial`; on PyTorch in float64, plus float32 for the tests marked `dtype`; on JAX only the tests marked `jax_smoke`, in float64. `tests/tools/` runs only when the change touches `tools/`, `tests/tools/` or `pyproject.toml` (compared with `ESTEL_TEST_BASE`, `origin/main` by default; `ESTEL_TOOLS_CHANGED=1` forces it). Each backend runs in one process and `make check` runs the check tools and both backends side by side: the start-up of one worker (about 6 s for PyTorch) costs more than the tests it would share. Two exceptions: a PyTorch run that includes `tests/tools/` uses one worker per core, since these tests start many subprocesses (make check took about 4 s longer on such a PR than on main, #77); and CI's job "make check (jax)" runs one worker per CPU (`PYTEST_WORKERS="$(nproc)"`), whose workers share the compilations of JAX's cache, empty in each CI job.
- **full** (`make check-full`, a bare `pytest`; CI on `main`, nightly, and on a PR labelled `full-ci`): everything, both backends, both dtypes.

Orientations: in 2D, including the 2D blocks of tensor products, tests, benchmark cases and parity cases use L ≤ 4 (golden rule 13). `tools/check_orientations.py`, part of `make check`, fails on a larger L in `tests/`, `bench/` or `tools/stl_parity/cases/` unless its line carries `# allow-large-L: #<issue>`, the issue where a human approved it. A local run with L > 4 that an agent judges essential to check a feature stays outside the repository and is reported to the human.

Markers:

- `slow`: over 1 s even on the smallest data that exercises the behaviour (large configurations, second-order gradients through the loop, fresh processes). The docstring of the test, its class or its module says why in a sentence starting with `Slow:`; collection fails without it.
- `serial`: runs alone, in the full tier only: the test starts fresh processes or switches a process-wide setting. The docstring of the test, its class or its module says why in a sentence starting with `Serial:`; collection fails without it.
- `dtype`: also run in float32 in the fast tier. Only for tests of dtype propagation through a public function, representative parity cases and precision tests; a test of logic needs one dtype.
- `jax_smoke`: run on JAX in the fast tier: the L0 conformance suite and one parity case, of the scattering statistics (the whole loop). On a cold CI runner JAX compiles every operation, and each parity case costs about 10 s.

In the fast tier a test that takes more than 1 s of CPU time (its subprocesses included) fails in CI; locally it fails at 2 s, and the run lists those between 1 and 2 s, which CI would fail. On JAX the times are reported, not enforced (its eager mode compiles one executable per operation on first use); the same tests meet the budget on PyTorch. Each pytest run ends with a line giving its tier, its number of tests, their CPU time and the slowest; `pytest --tier fast --durations=20` lists more.

The tests run in parallel, in `pytest-xdist` workers (`make test`; `PYTEST_WORKERS`, `auto` by default), then the tests marked `serial` run alone, in one process. Mark `serial` a test that starts fresh processes or switches a process-wide setting (such as JAX's 64-bit mode), with its `Serial:` sentence; `tests/conftest.py` refuses to run one in a worker. A change confined to the no-test scope runs only the check tools (`make check-tools`; `tools/ci_scope.py`): `docs/`, `.github/` and `changes/`; `.gitignore`, `LICENSE`, `NOTICE` and `README.md` at the root; every `AGENTS.md` and `CLAUDE.md`, at any depth. Everything else is a code change, including `Makefile`, `pyproject.toml`, `uv.lock`, `.python-version` and `api/manifest.json`. In CI both required jobs still report success. Locally, when `python tools/ci_scope.py --base origin/main` prints `tests=false`, run `make check-tools` instead of `make check` before opening the PR. A no-test file that a test reads is a test input, and changing it runs the whole suite: a path written in `tests/` as one string (such as `"docs/maths.md"`) or joined onto the repository root (`REPO / "src" / "estel" / "backend" / "AGENTS.md"`). Fake files that tests write in a temporary repository (dictionary keys given to `write`, paths joined onto `tmp_path`) are not test inputs.

## Reference values

- Produced by `tools/make_reference.py` from `_spec` in float64, **never from ESTEL**, and only by a human. The exception: the synthesis references of card W2, which come from ESTEL, per backend, since syntheses have no oracle (reference, §5.1).
- If a reference test fails: do not regenerate, do not loosen tolerances. Report the failing coefficients in an issue.
- A change that alters a reference value needs a `STATISTICS_REFERENCE` bump and a human decision.
- The exception: a task of a register card that changes values follows [value_changes.md](value_changes.md). Its pull requests per geometry list the coefficients they change and leave those reference tests red, and a maintainer regenerates the references once, in the card's final pull request.

## Tolerances ([§5.2](../reference/05_tests.md#52-tolerances))

`tests/tolerances.toml` (protected) is the one table of tolerances: one entry per dtype and device class, with a sub-table for a family that needs its own values; `tests/_tolerances.py` reads it. Each row says whether it is calibrated ([`docs/policy/TOLERANCES.md`](../policy/TOLERANCES.md): the rule, the measurements, the hardware and the date); until then it holds the starting value of reference, §5.2. The CPU rows are calibrated on Apple silicon and CI, the GPU rows on an NVIDIA A100 with PyTorch. Comparisons use **normalised** coefficients (divided by the reference S2 scale). Starting values: float64 CPU rtol 1e-10 / atol 1e-12; float64 GPU 1e-9 / 1e-11; float32 1e-4 / 1e-6. The rows of the reference values are calibrated on the reference inputs alone; the other tests against a float64 computation (`ROUNDING`: the conformance of the backends, the hooks, the operators against the oracle) read `[rounding.<dtype>]`, which keeps the starting values. The tests of differentiation (`tests/differentiation/`, float64) read `[differentiation.float64]`, with a sub-table for a test whose comparison differs (`differentiation_tolerance`): the values of 1.0.0, not calibrated; the step of a finite difference stays in the tests. A test with an explicit tolerance must cite this table. A run of the full tier ends with the largest errors of the reference tests, one line per backend, row and family starting with `REFERENCE_ERRORS`, which a new calibration reads.

## Protection ([§5.3](../reference/05_tests.md#53-protection-of-reference-values))

- CODEOWNERS protects reference data and tolerances, the specification (`docs/reference/**`, `docs/maths.md`, `docs/maths_step2.md`) and its archive, the transfer document (`docs/transfer/**`), the oracle, policy and API, context files, and infrastructure (full list in the root `AGENTS.md`).
- `tests/reference/MANIFEST.sha256` is checked in CI. Since the release of 1.0.0, changing a reference file needs a `STATISTICS_REFERENCE` bump with CODEOWNER approval, and at least a minor, or CI fails, whatever `project.version` the PR declares; before 1.0.0 the change was only reported.
- CI fails if the number of tests drops, or if, without the `test-change` label, a new `skip`/`xfail` appears, a test of the fast tier leaves it, or a value of `tests/tolerances.toml` is raised or a row or sub-table removed (`tools/check_test_changes.py`, in the job "make check" of a pull request: the tests of the full tier and those of the fast tier collected against the base on each backend, every skip, xfail and `collect_ignore` of `tests/`, and every value of `tests/tolerances.toml`; its docstring lists what it cannot see). A test of the fast tier leaves it when it is marked `slow` or `serial`, loses its mark `dtype` or `jax_smoke`, or is renamed or removed. A sub-table added with a value above that of the row it overrides counts as a raised value; a lowered tolerance, an added row, or a sub-table no looser than its row passes. Never weaken, skip or delete a test, or loosen a tolerance, to make CI pass. A PR that removes, skips or slows tests on purpose (a test of removed code, a merge of duplicates, a test only one backend can run, a test too slow for the fast tier) says why in its description and asks a maintainer for the label, which an agent sets only when a maintainer tells it to (`AGENTS.md`, golden rule 2). Locally: `python tools/check_test_changes.py --base origin/main`.
