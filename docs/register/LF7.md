+++
id = "LF7"
title = "Positive spectrum estimator for non-periodic data"
category = "New feature"
step = "2a"
phase = "2a.3"
status = "done"
decide = []
depends = []
changes_values = "no: closed by its study with `pbc_mask` kept (proposed on 23 December 2026, confirmed by the maintainer on 30 December 2026)"
issue = 0
+++

## Goal

Spectra of non-periodic 2D data, with or without missing values, from an estimator whose auto bins are positive by construction and whose border leakage is measured, chosen by `method="auto"`; for every geometry whose non-periodic spectra exist when it lands (2D in 1.0.0; 1D and tensor products once LF23 or LF10 has landed).

## Decisions

- 23 December 2026, proposed under the maintainer's mandate of that day, confirmed by the maintainer on 30 December 2026: the card closes by the rule of its question 2 (`docs/register/decisions.md`). No auto bin is negative, for any estimator; `pbc_mask` and `pbc_nan_mask` have no bin beyond the threshold of the consistency test on its fields. They stay the estimators of non-periodic data: no estimator and no name is added (question 1, (b), with the crop of 1.0.0; question 3 has no object), `method="auto"` and every value are unchanged, and tasks 2 to 6 are not done. The "Why" below, "today's estimator gives negative bins", was not observed, and cannot be for `pbc_mask`. The leak of the border on steep spectra, found beside the question, is the new card LF88.

## Study of 23 December 2026 (task 1)

Its report and script are outside the repository (`review-v1.0.0/auto-run/studies/LF7.md`). The bins, windows and borders are the oracle's, with the default J of the size (12 bins at N = 128, 15 at N = 256); auto spectra of one channel; 64 draws; without holes and with five square holes (9 % of the pixels).

- **Estimators.** `pbc_mask` and `pbc_nan_mask` as 1.0.0 (hard mask, the border of 60 % of the energy), equal to the oracle's to 10⁻¹⁵; the same with 90 % of the energy; STL's smooth mask; with holes, the two hard masks with the holes cropped like the border; (a) the periodogram of the map times a separable Tukey window (α = 0.1, 0.25, 0.5, 1) and the observed pixels, its weighted mean removed, normalised by the sum of the squared weights; (c) three sine tapers.
- **Negative bins:** none, in any estimator, experiment or size. For `pbc_mask` an auto bin is a sum of M\_b f\_b² ≥ 0 (M-PS-2D).
- **The card's experiment:** the periodic lognormal field of `tests/consistency` read as non-periodic data, paired with `fft` on the same field. `pbc_mask`: largest |z| 2.7 and 1.0 without holes at N = 128 and 256, 4.3 and 4.4 with holes (its lowest bins 6 to 12 % low), for an RMS of the difference of 0.087 and 0.058, and 0.107 and 0.074 with holes. The smooth mask has the smallest RMS (0.045 and 0.032); the Tukey window with α = 0.1 is beyond the threshold at N = 128 (z = 7.9). These fields have no jump at their edges: the experiment does not measure the leakage.
- **Maps that are not periodic:** Gaussian fields of known spectral density, drawn on a periodic domain of 2N and cut to N × N, against the density binned as `fft` bins it. With the density of the consistency test, (k₀² + f²)⁻¹, `pbc_mask` has a bias of at most 5.1 % and no bin beyond the threshold (largest |z| 2.9), with and without holes; the tapers, multiplied by the 0/1 holes, are 1 to 4 % too high at the top of the spectrum, beyond the threshold for most.
- **A steep spectrum,** the density (k₀² + f²)⁻²: `pbc_mask` leaks up to +17.5 % at N = 128 and +7.6 % at N = 256 (z = 17 and 25), and +47 % and +23 % with holes. Card LF88 holds these numbers and what reduces them.

## Brief

- **Question 1. The estimator for non-periodic data, with and without a mask** (reference, §10.7.2: the taper, its parameter, the normalisation of the bins; the definition to write in `docs/maths_step2.md`).
  - (a) tapered periodogram: the periodogram of w·m·x (w a separable Tukey window of fraction α, m the observed mask), normalised by Σ(w·m)², binned with W_b as `fft`; one FFT per map, no band maps, so no even-size constraint (OP-20);
  - (b) `pbc_mask` kept, with a crop at a larger energy fraction than 60 % or its "smooth" mask: no new estimator, fewer pixels per bin;
  - (c) multitaper (K sine tapers): lower variance, K FFTs per map.
  - **Recommendation:** none before the study of question 2.
- **Question 2. Is there a defect, and which parameter?** By M-PS-2D the auto bins of `pbc_mask` are sums of M_b f_b² ≥ 0: the negative bins that transfer document, Part III, §20.2 attributes to OP-21 must first be seen; the 60 % crop may leave a leakage bias instead. Study (at most a day): the process of T2.16 (`tests/consistency/`), N = 128 and 256, 64 draws, each field read periodic (`fft`, the reference) and non-periodic, without and with its five holes; per bin, the paired bias (z) and RMS against `fft`, and the count of negative auto bins, for `pbc_mask` (hard, smooth), (a) with α ∈ {0.1, 0.25, 0.5} and (c) with K = 3.
  - **Recommendation:** status `study`; then the estimator with the smallest RMS among those with no bin beyond the threshold of T2.16 (|z| ≤ 6.1); close LF7 if that is `pbc_mask` and it has no negative auto bin.
- **Question 3. Its place.**
  - (a) `method="auto"` selects it for non-periodic data; `"pbc_mask"` and `"pbc_nan_mask"` stay selectable until 2.0.0, since removing a name of the manifest is a major;
  - (b) it replaces their computation under their names.
  - **Recommendation:** (a): the decisions of 20 November 2026 make a correction the default, with no opt-in, and (a) breaks no public name.

## Inputs

- Read: reference, §10.7.2; maths M-PS-2D ("Estimators", "Choice of estimator"), OP-20, OP-21, OP-96; transfer document, Part II, §12.8 (`estimate_tapered`); reference, §5.1, the row "Consistency of the estimators"; transfer document, Part II, §15.2, T2.16.
- Modules: `src/estel/spectra/` (`_estimators.py`, `_bins.py`, from T4.1) and the selection of `method="auto"`; `src/estel/_spec/cartesian.py`; `tests/consistency/test_estimators.py`; `api/manifest.json` (the method names; protected).

## Tasks

Its tasks run as `docs/agents/value_changes.md` says: its `_spec` task is the oracle PR, its engine tasks are the PRs per geometry into its integration branch, and where a task below says the references are regenerated, that happens once, in the final PR [human].

1. The study of question 2: its numbers and a recommendation on the issue.
2. [human] Questions 1 and 3 decided; the M- definition in `docs/maths_step2.md` [human review].
3. `_spec`: the estimator, and its tests.
4. The estimator in `src/estel/spectra/` for 2D, and for the non-periodic 1D and tensor-product spectra if LF23 or LF10 has landed; `method="auto"` selects it; its name in `api/manifest.json` [human].
5. [human] References regenerated, `STATISTICS_REFERENCE` bumped, the STL parity tests of non-periodic spectra that break removed.
6. Its cost on the benchmark of step 2 (LF62), once it exists.

## Done when

- `make test-spec` passes with the new definition; every auto bin is ≥ 0 on non-periodic and masked fields of 16 × 16 and 32 × 32 (fast tier);
- on the paired fields of T2.16, the non-periodic and masked spectra agree with the periodic `fft` one within its threshold (|z| ≤ 6.1) on every bin the study validated (full tier);
- `STATISTICS_REFERENCE` bumped with CODEOWNER approval.

## Feature

Positive spectrum estimator for non-periodic data

## Why

today's estimator gives negative bins

## Builds on (reserved in 1.0.0)

estimator registry

## To decide

—

## Details

Reference, §10.7.2

## Source

OP-21, OP-96

## Step before 20 November 2026

?
