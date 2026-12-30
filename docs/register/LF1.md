+++
id = "LF1"
title = "JAX backend"
category = "Structure"
step = "2a"
phase = "2a.X"
status = "in-progress"
decide = []
depends = ["LF62"]
changes_values = "no; minor (JAX made stable; experimental since 1.0.0)"
issue = 0
+++

## Goal

`estel.set_backend("jax")` without a warning: statistics, spectra, syntheses (with `optax.lbfgs`) and differentiation to second order on JAX, in every geometry of 1.0.0, HEALPix included, covered by the guarantees of 1.x on CPU and GPU (reference, §10.3.1; the decisions below). HEALPix spectra are not part of it (LF24). LF2 (HEALPix on JAX) is merged into this entry.

## Decisions

- 25 November 2026, Pablo Richard: the devices of the guarantee (question 1, answer (a), with GPU defined). The stable guarantee covers CPU, tested on every pull request, and GPU, by the full tier run by hand on the GPU node of the benchmark of step 2 (LF62) before each release. TPU is outside the guarantee: ESTEL cannot select a TPU, its devices being `cpu` and `cuda:N` (`_DEVICE` in `src/estel/backend/_registry.py`; transfer document, Part II, §12.2); supporting it would be a new card. Task 5 also updates reference, §10.3.1 ("on CPU, GPU and TPU"), protected text, with a human's go when that task is done (`docs/register/decisions.md`).
- 25 November 2026, Pablo Richard: JAX on each pull request (question 2, answer (a)). The tests marked `jax_smoke`, as in step 1, and one L-BFGS synthesis case marked `jax_smoke`: the configuration of the scattering parity smoke case (`scattering_2d`, `periodic`: 32 × 32, J = 3), so that its forward executables are already compiled in the job, 2 to 3 iterations, in float64; checkpoints and resume stay in the full tier. The conformance tests of `TestLbfgs`, the quadratic `test_solves_least_squares` among them, run on JAX once their `_lbfgs_not_provided` gate is removed. The pull request that adds the case reports the time of the JAX fast job before and after (golden rule 13): JAX times are reported, not enforced per test, and the job has its own budget of 120 s (reference, §5.4). The reasons of the former recommendation, corrected: the JAX full tier runs on every push to `main`, in jobs a merge does not require (the job `full-jax` of `.github/workflows/tier0.yml`), not only nightly; and the AST checks (`tools/check_layers.py`) do not cover `.item()` or `float(x)` (`docs/register/decisions.md`).
- 25 November 2026, Pablo Richard: LF2 (HEALPix on JAX) is merged into this entry, and its card removed; the row of the decision log keeps every citation of LF2 valid. This entry takes from LF2: the HEALPix tests on JAX in both dtypes, to second order (task 3); the peak memory of `gather_weighted` on HEALPix (task 4); its inputs (M-CONV-HEALPIX, M-DOWN-HEALPIX, M-MASK-HEALPIX, reference, §9.1, reference, §3.1 rule 4) and its Source (C9); the exclusion of HEALPix spectra (LF24), in the Goal (`docs/register/decisions.md`).
- 23 December 2026, proposed under the maintainer's mandate of 23 December 2026, confirmed by the maintainer on 30 December 2026: the line search is the default one of `optax.lbfgs`, the zoom search with at most 20 evaluations and a first step of 1, not one with PyTorch's cap of 25: the card gave both numbers without choosing, and the default is the simplest and the one optax tests. The three tolerances, `max_eval` and `max_iter` are checked by the loop, between iterations (`docs/register/decisions.md`).
- 23 December 2026, proposed under the maintainer's mandate of 23 December 2026, confirmed by the maintainer on 30 December 2026: a step that would increase the loss is not taken, and the run stops there, converged. optax alone would take it: its search steps to the last point tried when its 20 evaluations find no decrease, and its approximate criterion accepts a rise of 10⁻⁶ of the loss. The contract of `Backend.lbfgs` now says, on every backend, that the loss never increases (`docs/register/decisions.md`).
- 23 December 2026, proposed under the maintainer's mandate of 23 December 2026, confirmed by the maintainer on 30 December 2026: optax 0.2.5 at least, and not 0.2.7, where the reference, §1.6 named 0.2.4. With 0.2.4 the zoom search fails on float32 data when JAX's 64-bit mode is on; 0.2.7 does not import with JAX 0.12; 0.2.5, 0.2.6, 0.2.8 and 0.2.9 run float32 and float64 and resume bit for bit. The text of §1.6 is corrected, with the maintainer's go (`docs/register/decisions.md`).
- 23 December 2026, proposed under the maintainer's mandate of 23 December 2026, confirmed by the maintainer on 30 December 2026: the `not_provided` guards go with task 1, not with task 5 as decided on 25 November 2026, since nothing declares a primitive missing once `lbfgs` exists. The warning and the texts of the reference stay for task 5 (`docs/register/decisions.md`).
- 30 December 2026, proposed under the maintainer's mandate of 23 December 2026, confirmed by the maintainer on 30 December 2026: each backend is compared with its own run. One file holds a run of PyTorch and one of JAX, which one command writes together. JAX is not compared with PyTorch's run, since a seed draws other numbers on each and their line searches differ: the numbers of iterations differ in 14 configurations of 16, and the loss after the first iteration by up to 1.4 times (30 December 2026, before LF20, LF28 and LF49). JAX reads the rows of tolerances calibrated on PyTorch, 5e-12 for the losses and 6e-10 for the fields: measured on later syntheses (`step2-values`), it uses at most 0.8 % of them. Rows of its own wait for the first full tier of CI that compares a JAX run (`docs/register/decisions.md`; card W2).

## Inputs

Reference, §10.3.1 to §10.3.5, §2.2.5, §3.1 (rule 4: large constants are arguments), §3.2.2, §5.2 (the rows "vs reference", and "PyTorch vs JAX"), §5.4, §6.1, §9.1 ("HEALPix in 1.0.0"); transfer document, Part II, §12.2, §12.3 (`lbfgs`, `gather_weighted`, `segment_sum`), §12.9; maths M-SYN-LBFGS, M-CONV-HEALPIX, M-DOWN-HEALPIX, M-MASK-HEALPIX; transfer document, Part IV, §22, "JAX in step 1"; the cards LF62, W2, W3, LF24.
Modules: `src/estel/backend/jax/_primitives.py` (`lbfgs`, `gather_weighted` and `segment_sum`, implemented since T1.3), `src/estel/backend/jax/_optim.py`, `src/estel/backend/_registry.py` (`JAX_WARNING`), `src/estel/synthesis/`, the HEALPix data and tables of step 1 (T5.1), `tests/backend/test_conformance.py`, `tests/backend/test_jax.py`, `tests/conftest.py`, the synthesis and HEALPix tests, `pyproject.toml` (the extra `jax`, the marker `jax_smoke`).

## Tasks

1. `JaxBackend.lbfgs` by `optax.lbfgs` with `optax.scale_by_zoom_linesearch`, with the settings of M-SYN-LBFGS where optax has them; `optax` in the extra `jax`; its state saved and resumed by the checkpoints. The settings of M-SYN-LBFGS with no optax counterpart are implemented by the loop around it: `max_iter`, `max_eval`, `tolerance_grad` and `tolerance_change`; the line search stops after at most 25 evaluations in PyTorch's strong Wolfe search, 20 by default in optax's `lbfgs`. The conformance tests of `TestLbfgs` (`tests/backend/test_conformance.py`) run on both backends. Done on 23 December 2026.
2. Syntheses on JAX: the synthesis tests on both backends; the L-BFGS synthesis case marked `jax_smoke` (the decision on question 2), with the time of the JAX fast job before and after in its pull request; the references per backend, with W2. Done in December 2026, but for the cross-backend criteria, which W2 (task 4) and W3 set.
3. HEALPix on JAX: the HEALPix tests on JAX in float32 and float64, reference and second-order tests included (the full tier runs them from step 1): fix what fails in L0; a fix needed in L1 or L2 is a bug of step 1 (reference, §10.3.2).
4. The compile times of the JAX cases of the benchmark of step 2 (LF62), HEALPix included, within their budgets in `bench/thresholds.toml`; what exceeds them fixed. On the HEALPix cases, the peak memory of `gather_weighted`, whose `take` builds every stencil value before the sum unless XLA fuses it, against PyTorch's; a lighter gather if over budget. Measured on 30 December 2026: the filters and tables of a synthesis are constants of the compiled loss and gradient, where the reference, §3.1, rule 4 asks for arguments; in float32 this program weighs 9 MB at `nside` 16 and 150 MB at `nside` 64, nearly all of it these constants (0.2 MB in 2D at 64 × 64).
5. [human] Declared stable, per the decisions: the warning (`JAX_WARNING`) removed (the `not_provided` guards went with task 1); reference, §2.2.5 and transfer document, Part II, §12.2 updated, and reference, §10.3.1 (CPU and GPU, not TPU) with a human's go; `changes/<PR>.minor.md`.

## Done when

The exit criteria of reference, §10.3.5: the conformance suite passes on JAX in float32 and float64; every reference test passes on JAX within its tolerances, the rows "vs reference" of reference, §5.2 (`tests/tolerances.toml`, created by T8.1); the differentiation tests pass in both modes to second order; the compile times are within their budgets. And: a periodic 2D synthesis runs on JAX, writes checkpoints and resumes from them; the L-BFGS synthesis case runs in the fast tier on JAX; every HEALPix test passes on JAX in both dtypes, the second-order tests included, and the HEALPix cases of LF62 compile within budget on JAX; the full tier passes on JAX on the GPU node of LF62.

## Feature

JAX backend

## Why

`jit`, `vmap`, GPU, functional ecosystem

## Builds on (reserved in 1.0.0)

L0 protocol, functional rules

## To decide

—

## Details

Reference, §10.3

## Source

C9

## Step before 20 November 2026

?
