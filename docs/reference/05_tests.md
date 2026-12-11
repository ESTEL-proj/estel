<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## 5. Tests, reference values, tolerances

### 5.1 Test families

| Family | What | Runs |
| --- | --- | --- |
| Backend conformance | Each L0 primitive against NumPy float64, values and gradients | every backend, every PR |
| Spec parity | ESTEL against `_spec`, float64, small inputs, every family, geometry, mask and pbc combination | every PR |
| **Reference values** | Fixed seeded inputs and their stored outputs (`tests/reference/*.npz`): the core of "unchanged statistics within one `STATISTICS_REFERENCE`". They include the normalisation references (`var_ref`, the S2 reference, the PS reference), computed on inputs of roughly unit variance, so that a bug in S2 cannot hide behind the normalisation | every PR, every backend and dtype (the turbulence maps of `statistics_default_2d` in float64 only), with the tolerances of §5.2 |
| Invariances | Time reversal swaps the 1D wavelet and its conjugate; S1 ∝ \|a\| and S2 ∝ a² for x → a·x; normalised coefficients unchanged for x → a·x with a > 0, and with a < 0 too except S3, whose sign changes, and mean, which is not normalised (M-NORM); coefficients without box and low-pass terms unchanged for x → x + constant; batch independence; channel-permutation equivariance; block-permutation equivariance of tensor products; an all-valid mask equals no mask; a single-block tensor product equals the Cartesian geometry of its block, which is the reference. Exact translation invariance is not tested in 1.0.0: the downsampling of 1.0.0 probably breaks it (LF25, [§10.7.8](10_later_developments.md#1078-exact-translation-invariance)). Nor is invariance under rotations: the 2D kernels of 1.0.0 are not exact rotations of each other (`docs/maths.md`, OP-58), so a rotation by π/2 matches only to about 1e-2; it is a requirement of the joint design of the filters, tested with it ([§10.7.10](10_later_developments.md#10710-joint-design-of-the-smoothing-kernel-and-the-wavelets)). Two invariances hold only approximately with the definitions of 1.0.0, and are tested where they are exact: the scaling of the cross S1, because of its ε (OP-16), and the constant shift of 2D data with a mask, because the 2D smoothing kernel sums to 1.00000004 (OP-59) | every PR |
| Consistency of the estimators | The statistics of one stationary process, estimated on a periodic field, on the same field read as non-periodic, and on the same field with a mask, agree within their statistical error (paired z-scores, with a threshold corrected for the number of comparisons); only the scales that keep enough valid pixels are compared. A configuration where a gap is known (a positive control) shows that the test can see one. A systematic gap is a property of the estimator of 1.0.0: it is measured and recorded as an open point, not corrected (transfer document, Part II, §15.2, T2.16) | full tier |
| Differentiation | The §3.2.2 table, float64 | every PR, CPU |
| Synthesis | The synthesis API: a synthesis from maps or from statistics runs, reports its losses and its counts, writes checkpoints and resumes from them on the same trajectory; its start and the Nyquist pre-filter follow their definitions (M-SYN-INIT, M-SYN-NYQ). Syntheses have no reference outputs in 1.0.0, and `SYNTHESIS_REFERENCE` is 0. Card W2 adds them in step 2a: reference outputs per backend, versioned by `SYNTHESIS_REFERENCE`, with tolerances calibrated as in §5.2; then a criterion between PyTorch and JAX, once JAX has its optimiser (LF1) | every PR (API); the reference outputs of W2 in the full tier |
| maths ↔ spec ↔ tests | Every `M-` ID has a `_spec` function and at least one test, and vice versa; the syntheses (section 5 of `maths.md`) have tests and no `_spec` function (transfer document, Part IV, §22, row of 21 November 2026, "No oracle for the syntheses") | every PR |
| API | `api/manifest.json` up to date; public vs internal (§2.4); every error message names the fix | every PR |
| Reserved interfaces | Each interface reserved for a later step ([§9.2](09_version_1.md#92-interfaces-reserved-for-later-steps)) is exercised through its trivial implementation | every PR |
| Engine parity | Reference values and gradients of an engine against the Python engine, per claimed configuration ([§10.4](10_later_developments.md#104-the-rust-engine)); whether gradients are checked against the oracle instead is card [LF83](../register/LF83.md) | from step 2b, every PR touching engines |

The parity tests against the predecessor library ran in step 1 and retire after 1.0.0 ([Appendix B.4](appendix_b_provenance.md#b4-the-parity-report)).

**Reference inputs** are seeded synthetic fields, plus two turbulence maps, averaged to 64 × 64, in the case `statistics_default_2d`. The reference file stores them with its values: `turbulence.input.field` and `turbulence.input.ref_field` in `tests/reference/statistics_default_2d.npz`. Their origin is in [Appendix B.5](appendix_b_provenance.md#b5-where-the-first-reference-values-come-from). Public data for more cases are chosen with the benchmark of step 2 (LF62; their sources in [Appendix B.1](appendix_b_provenance.md#b1-sources-and-frozen-commits)).

**Reference values** are produced by `tools/make_reference.py` from `_spec` in float64, never from ESTEL itself, and only by a maintainer. Where the first ones come from is in [Appendix B.5](appendix_b_provenance.md#b5-where-the-first-reference-values-come-from). The synthesis references of card W2 are the exception: syntheses have no oracle (the row "maths ↔ spec ↔ tests"), so they come from ESTEL, per backend, still generated by a maintainer with `tools/make_reference.py`.

"Every PR" in this table reads with the tiers of §5.4: a PR runs the fast tier, and what it leaves out (the tests marked `slow` or `serial`, the float32 runs of the tests not marked `dtype`, JAX outside `jax_smoke`) runs on every merge to `main`, nightly, and on a PR labelled `full-ci`.

### 5.2 Tolerances

`tests/tolerances.toml` (protected) has one entry per dtype, device class and family. Comparisons are made on **normalised** coefficients (divided by the reference S2 scale), so that `atol` means the same for every family; the reference S2 scale is itself a reference value, compared with its own tolerance (§5.1). Starting values, calibrated before the freeze except the rows listed below as not calibrated:

| Comparison | rtol | atol (normalised) |
| --- | --- | --- |
| float64 CPU vs reference | 1e-10 | 1e-12 |
| float64 GPU vs reference | 1e-9 | 1e-11 |
| float32 CPU or GPU vs reference | 1e-4 | 1e-6 |
| PyTorch vs JAX, same dtype and device | 1e-12 (f64), 1e-5 (f32) | idem |
| Rust engine, float64 (step 2) | its own row; bit-identical between runs for a fixed thread count, block size and device | — |

Calibration, written in [`docs/policy/TOLERANCES.md`](../policy/TOLERANCES.md): run every backend, device and dtype on every reference input; take the largest error observed; multiply it by 10; record the hardware and the date. Explicit tolerances in tests cite this table, which is how review rule C10 allows non-default tolerances.

The calibrated values are those of `tests/tolerances.toml`, and `TOLERANCES.md` gives their measurements. The rows of the reference values are calibrated, the CPU rows on Apple silicon and CI, the GPU rows on an NVIDIA A100 with PyTorch, with a sub-table for each family that needs its own values; each row says whether it is calibrated (`calibrated`). Three kinds of rows are not calibrated, the first two with their starting values:

- `[rounding.<dtype>]`, read by the tests that compare a computation with a float64 one other than the reference values (the conformance of the backends, the hooks, the operators against the oracle on their own inputs): the calibration measured the reference inputs alone;
- `[backends.<dtype>]`, PyTorch against JAX, which no test reads yet: each backend is compared with the reference values instead;
- `[differentiation.float64]`, read by the tests of differentiation, which compare gradients with finite differences or with the solution of a small implicit problem, in float64 (§3.2.2): the values these tests held in 1.0.0.

### 5.3 Protection of reference values

- **CODEOWNERS** names the reviewers of the protected paths, and a maintainer merges every pull request that touches one; the rules of the repository do not enforce a code owner's approval until at least the end of step 2a (transfer document, Part IV, §22, P0-02; card W11):
  - reference data and tolerances: `tests/reference/**`, `tests/tolerances.toml`;
  - the reference counters: `src/estel/_reference.py`;
  - the release notes, changed only by the release PR (§7.1): `CHANGELOG.md`;
  - the parity report and its fixtures, kept frozen with the archive ([Appendix B.4](appendix_b_provenance.md#b4-the-parity-report)): `docs/validation/**`, `tests/parity/fixtures/**`;
  - the specification: `docs/reference/**`, `docs/maths.md` and `docs/maths_step2.md`, changed only through pull requests that a maintainer requests and merges; and the archive, `docs/transfer/**`, which no longer changes;
  - the register of later features and its decision log: `docs/register/**`;
  - the oracle and the mathematics: `src/estel/_spec/**`, `docs/maths.md`, `docs/maths_step2.md`;
  - policy and API: `docs/policy/**`, `api/manifest.json`;
  - context files: `AGENTS.md`, `CLAUDE.md`, their mirrors, `docs/agents/review_rules.md`, `docs/agents/value_changes.md`;
  - infrastructure: `.github/**`, `bench/thresholds.toml`;
  - the code of the guards, which decides what the checks run and what they compare with: `tools/**`, `tests/_tolerances.py`, `tests/conftest.py`, and, at the root, `Makefile`, `pyproject.toml`, `uv.lock` and `.readthedocs.yaml`; and the files of Claude Code sessions, `.claude/**` (decision of 11 December 2026, [decisions.md](decisions.md));
  - in step 2, the Rust binding and the capability schema.
- **Banners.** `AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval.`, in a comment, opens `AGENTS.md`, the nested `AGENTS.md`, `docs/policy/`, `docs/agents/review_rules.md`, `docs/agents/value_changes.md`, `docs/maths.md`, `docs/maths_step2.md`, every file of `docs/reference/` but its working table `MAPPING.md`, every file of `docs/transfer/`, `src/estel/_reference.py` and the five modules of `src/estel/_spec/`; the register cards and `CLAUDE.md` carry none, and `.github/` none but the generated mirror of `AGENTS.md`. The banners only warn: the protection rests on the list of protected paths of `AGENTS.md` (golden rule 2), `CODEOWNERS` and the maintainer's merge.
- **A pull request says which protected paths it touches.** `tools/check_protected_paths.py` reads the list from `.github/CODEOWNERS` on the base branch. The check `PR description` fails unless the section "Protected paths" of the description names each entry of the list the pull request touches, and no other, or "none"; Dependabot's pull requests are excepted. The check `PR approvals` fails on a pull request that touches an entry without the label `protected-ok`, which a maintainer sets, or an agent when a maintainer tells it to (`AGENTS.md`, golden rule 2); setting the label runs that check again, in a few seconds, and no test. Both run from the pull request's own tree, and agent sessions act under a maintainer's account: they tell the maintainer who merges what to read, and do not replace the approval of card [W11](../register/W11.md).
- **The guards are checked where a tool can.** `tools/check_workflows.py` holds the commands that each required job must run, `make check` and `make check (jax)` of `tier0.yml`, `PR approvals` and `Test changes`, and fails when one is missing, or when `tier0.yml` runs on a label; a step switched off by its condition passes. A test compares what `tests/_tolerances.py` returns with the numbers of `tests/tolerances.toml`.
- **`tests/reference/MANIFEST.sha256`** is checked in CI (`tools/check_reference_manifest.py`). From 1.0.0, a PR that changes any reference file fails unless it bumps `STATISTICS_REFERENCE` by exactly one; the bump needs CODEOWNER approval; before 1.0.0 the change was only reported.
- **CI fails if the number of tests drops**, or if, without the `test-change` label, a new `skip` or `xfail` appears, a test of the fast tier leaves it, or a value of `tests/tolerances.toml` is raised or a row removed (`tools/check_test_changes.py`, in the check `Test changes`, which collects the tests and runs none). These are the usual ways an agent "fixes" a red test.
- **A label never runs the tests again.** `tier0.yml` does not run when a label is set or removed: `protected-ok` and `bench` are read by the check `PR approvals`, `test-change` by the check `Test changes`, and `full-ci` starts the full tier in a workflow of its own. A maintainer's approval therefore runs again only the check that reads it, and cannot replace the result of `make check` (decision of 11 December 2026, [decisions.md](decisions.md)).
- **Mutation testing** (`mutmut`) on L2 measures how strong the tests are: a one-off study, not a nightly run (card W9; transfer document, Part IV, §22, P0-01).

### 5.4 Test speed: the fast and the full tier

Tests are as short as possible. The fast tier must stay under 2 minutes of wall time on CI and under 1 minute for a local `make check`. A new test runs in under 1 second, on the smallest data that exercises the behaviour (for example 16 x 16 or 32 x 32 pixels, J = 2 or 3); a test that cannot is marked slow, with the reason in its docstring, and runs in the full tier only. Large configurations, second-order gradients, and a second dtype for tests of logic belong to the full tier. Before adding a test, check that no existing test already covers the behaviour. A pull request that makes the fast tier slower by more than 10 % says why in its description, with the before and after times.

The tests run in two tiers (`tests/conftest.py`, `pytest --tier fast|full`):

| Tier | When | What |
| --- | --- | --- |
| fast | every PR, and every run of the full tier, under the names of the checks a merge requires (CI); `make check` (locally) | the check tools; on PyTorch, every test not marked `slow` or `serial` in float64, and the tests marked `dtype` in float32 too (the L0 conformance suite; dtype propagation through the data, the moments, the hooks, tensor products and saved statistics; the operators against the oracle, on the default path, the 2D spectrum and HEALPix; the periodic reference cases `scattering_2d` and `statistics_2d`; a few representative parity cases); on the experimental JAX backend, the tests marked `jax_smoke`, in float64 (the L0 conformance suite, the tests of `tests/backend/test_jax.py`, the conversions of static tables of `tests/statistics/test_arrays.py`, and the periodic 2D case of the scattering statistics, which runs the whole loop, as a reference case and as a parity case). The parity cases among them retire with the parity tests (§5.1). The tests of the check tools (`tests/tools/`) run only when the change touches `tools/`, `tests/tools/` or `pyproject.toml`; every PR runs the tools themselves on the repository. Each backend runs in one process, beside the check tools: the start-up of one worker (importing PyTorch and its first gradient, about 6 s) costs more than the fast tier's tests. Two exceptions: a PyTorch run that includes the tests of the check tools uses one worker per core, since these tests start many subprocesses (make check took about 4 s longer on such a PR than on main, #77); and CI's job "make check (jax)" runs one worker per CPU, whose workers share the compilations of JAX's cache, empty in each CI job |
| full | every push to `main`, nightly, by hand, a PR labelled `full-ci` (CI), in jobs of its own that a merge does not require, each JAX run, float32 and float64, in two parts; `make check-full` (locally) | the check tools and every test, `slow` included, on both backends, in float32 and float64 |

Nothing leaves the full tier: a test marked `slow` or left out of the fast tier still runs on every merge to `main` and every night. What is enforced:

- **Per test.** In the fast tier, a test that takes more than 1 second (set-up and call) fails, with a message saying to make it faster or to mark it `slow`. The time is CPU time, the test's subprocesses included, so that the load of the other parallel workers does not count; a wall-time limit five times larger catches a test that waits. CI is the reference machine: a laptop with efficiency cores measures up to three times more under load, so outside CI a test fails at 2 seconds and the run lists those between 1 and 2. On the experimental JAX backend, whose eager mode compiles or loads one executable per operation the first time a process builds an operator (1 to 3 seconds for a parity case with JAX's compilation cache, 10 to 20 without it), the times of the smoke subset are reported, not enforced: the same tests meet the budget on PyTorch, and the JAX job has its own total budget. A test marked `slow` without a docstring sentence starting with `Slow:` that gives the reason fails at collection, and so does a test marked `serial` without a sentence starting with `Serial:`.
- **In total.** In CI, each job of the fast tier fails above 120 seconds of wall time, set-up included. `make check` warns above 60 seconds and fails above 120, since machines differ. Each pytest run ends with a summary line: its tier, its number of tests, their CPU time and the slowest one.
