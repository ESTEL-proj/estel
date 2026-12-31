# Tolerances

<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

The calibration of the tolerances of `tests/tolerances.toml` (reference, §5.2; task T8.1): "run every backend, device and dtype on every reference input; take the largest error observed; multiply it by 10; record the hardware and the date". `tests/tolerances.toml` holds the values; this file says how they were obtained, from which measurements, on which machine.

## The rule

A comparison passes where `|actual − expected| ≤ atol + rtol |expected|`, element by element, on normalised coefficients (§5.2). The rule is element-wise and its tolerance is a pair, so "the largest error × 10" is read as follows.

1. **The share.** Each element uses a share of the tolerance in force, `q = |actual − expected| / (atol + rtol |expected|)`; it passes while `q ≤ 1`. The largest error of a row, or of a family, is its largest share `Q`, over every machine measured (Apple silicon and CI for the CPU rows, an NVIDIA A100 with PyTorch for the GPU rows), backend, device, dtype of the row, reference input and element.
2. **The pair.** The calibrated pair keeps the ratio `atol / rtol` of the starting value of §5.2 (1/100 in every row), and is scaled so that the largest share becomes 1/10: `rtol = 10 Q × rtol₀`, `atol = 10 Q × atol₀`, where `(rtol₀, atol₀)` is the pair in force during the measurement, rounded up to one significant digit. Every element measured then passes with a margin of at least 10: `|actual − expected| ≤ (atol + rtol |expected|) / 10`.
3. **Families.** A row is calibrated on the largest share of its families. A family whose largest share is more than ten times smaller than its row's gets its own sub-table, `[reference.<dtype>.<device>.<family>]`, calibrated on its own largest share.
4. **Never loosen silently.** A family whose calibrated value would exceed its starting value gets its own sub-table, and its row is calibrated on the other families. Its value waits for a maintainer's decision (golden rule 1; `tests/reference/AGENTS.md`), until then the starting value with `calibrated = false`; the decision is recorded below.

The share is used rather than the absolute and the relative errors apart: the largest relative errors come from references that are zero up to rounding (an entry of a flat vector, the mean of a standardised field), up to 3.5e16 in float64, and say nothing of the pair.

## The measurements

`tests/reference/test_reference.py` records, for each comparison, the largest share, the largest absolute and the largest relative errors and their indices: in `ESTEL_REFERENCE_ERRORS=<file>`, one JSON line per comparison, and, in every run of the full tier, in the lines of its summary that start with `REFERENCE_ERRORS`, one per backend, row and family (`tests/conftest.py`). Each line gives the share used of the tolerance in force: the `rtol` a line calls for is `10 × used × rtol`, rounded up to one significant digit, whatever the values in force, since the calibration keeps the ratio of the pair.

Commands, for each backend `b` in `torch` and `jax`, both dtypes in the same run:

```sh
ESTEL_TEST_BACKEND=b ESTEL_REFERENCE_ERRORS=errors-b.jsonl uv run --locked pytest tests/reference -n auto --dist loadgroup --tier full
```

### Apple silicon (CPU), 30 November 2026

- Apple M1 Pro (8 performance and 2 efficiency cores, 32 GB), macOS 26.6.2 (25G83), arm64.
- Python 3.11.18, NumPy 2.4.6, PyTorch 2.15.0, JAX 0.10.2 (jaxlib 0.10.2), from `uv.lock`.
- 112 tests per backend (56 configurations of the 11 reference files, float32 and float64), 1,444 comparisons per backend; every one passed with the starting values.
- Measured with the starting values of §5.2 in force: float64 `rtol₀ = 1e-10`, `atol₀ = 1e-12`; float32 `rtol₀ = 1e-4`, `atol₀ = 1e-6`.
- Run again with the values set: every test passes on both backends, with the same errors (the runs are deterministic).

Each table gives, per family, the largest share on this machine over both backends and where it occurs (case, configuration, run and family, index, backend), with the error and the reference there; the largest absolute error and where it occurs; the pair the rule gives from this machine alone (10 × the share); and the value set in `tests/tolerances.toml`, in the row or in the family's sub-table, from the larger of this machine's and CI's maxima ("The values set" below).

#### `[reference.float64.cpu]`: rtol 5e-13, atol 5e-15, calibrated

| Family | Largest share | Where | Largest \|error\| | Where | 10 × share → rtol, atol | Set: rtol, atol |
| --- | --- | --- | --- | --- | --- | --- |
| mean | 4.4e-4 | `scattering_2d` `standardized` `raw.mean` (0, 0), jax; \|error\| 4.4e-16, \|reference\| 3e-17 | 8.3e-16 | `scattering_tensor_prod` `F_none` `raw.mean` (0, 0), jax | 5e-13, 5e-15 | 5e-13, 5e-15 (row) |
| var | 1.7e-5 | `statistics_2d` `cross_matrix` `raw_ref.var` (0, 1), jax; \|error\| 1.7e-15, \|reference\| 0.95 | 1.7e-15 | `statistics_2d` `cross_matrix` `raw_ref.var` (0, 1), jax | 2e-14, 2e-16 | 2e-14, 2e-16 (`var`) |
| S1 | 2.8e-5 | `scattering_tensor_prod` `D_st` `raw.S1` (0, 0, 0, 0, 0, 0, 2, 1, 1), torch; \|error\| 2.6e-15, \|reference\| 0.89 | 2.6e-15 | `scattering_tensor_prod` `D_st` `raw.S1` (0, 0, 0, 0, 0, 0, 2, 1, 1), torch | 3e-14, 3e-16 | 5e-14, 5e-16 (`S1`) |
| S2 | 3.0e-5 | `statistics_ps_2d` `spectrum_options` `ref.S2` (1, 0, 1, 0, 2), jax; \|error\| 2.1e-15, \|reference\| 0.7 | 8.0e-15 | `statistics_ps_2d` `periodic_masked` `ref.S2` (0, 1, 1, 2, 2), jax | 3e-14, 3e-16 | 4e-14, 4e-16 (`S2`) |
| S3 | 2.2e-4 | `statistics_ps_2d` `cross_matrix` `raw_ref.S3` (0, 1, 0, 2, 2, 3, 3), jax; \|error\| 4.5e-16, \|reference\| 0.01 | 1.1e-15 | `statistics_2d` `deep_open` `ref.S3` (0, 0, 0, 3, 3, 3, 3), torch | 3e-13, 3e-15 | 5e-13, 5e-15 (row) |
| S4 | 8.0e-5 | `statistics_1d` `conjugate_batch_mean` `angular.S4` (1, 0, 0, 1, 2, 3, 0, 0, 0), torch; \|error\| 9.6e-17, \|reference\| 0.0019 | 1.7e-16 | `statistics_ps_2d` `open` `ref.S4` (0, 0, 0, 2, 2, 2, 1, 1, 3), torch | 9e-14, 9e-16 | 5e-13, 5e-15 (row) |
| PS | 4.4e-5 | `spectrum_2d` `rect_wide` `spectrum_pbc_mask.PS` (0, 0, 0, 3), jax; \|error\| 4.1e-15, \|reference\| 0.92 | 4.1e-15 | `spectrum_2d` `rect_wide` `spectrum_pbc_mask.PS` (0, 0, 0, 3), jax | 5e-14, 5e-16 | 5e-14, 5e-16 (`PS`) |
| vector | 2.4e-4 | `statistics_healpix` `nan_16` `self.vector` (226,), jax; \|error\| 2.9e-16, \|reference\| 0.0024 | 1.6e-15 | `statistics_ps_2d` `periodic_J2` `self.vector` (2,), jax | 3e-13, 3e-15 | 5e-13, 5e-15 (row) |
| reference | 1.5e-5 | `scattering_l2_2d` `open` `reference.var` (0, 0), jax; \|error\| 1.4e-15, \|reference\| 0.99 | 2.2e-15 | `spectrum_2d` `periodic_nan` `reference.sigma_PS` (0, 0, 0), jax | 2e-14, 2e-16 | 2e-14, 2e-16 (`reference`) |
| standardization | 1.5e-5 | `scattering_2d` `standardized` `raw.mean_pre_std` (0, 0), jax; \|error\| 4.4e-16, \|reference\| 0.29 | 4.4e-16 | `scattering_2d` `standardized` `raw.mean_pre_std` (0, 0), jax | 2e-14, 2e-16 | 2e-14, 2e-16 (`standardization`) |

On this machine alone the row's largest share is that of the mean, 4.4e-4, and PS (4.43e-5) is 9.9 times below it; with CI's mean, 4.64e-4, PS is 10.5 times below it and gets its own sub-table.

#### `[reference.float32.cpu]`: rtol 7e-5, atol 7e-7, calibrated; `mean` 3e-4, 3e-6

| Family | Largest share | Where | Largest \|error\| | Where | 10 × share → rtol, atol | Set: rtol, atol |
| --- | --- | --- | --- | --- | --- | --- |
| mean | 0.215 | `scattering_2d` `standardized` `raw.mean` (0, 0), jax; \|error\| 2.1e-7, \|reference\| 3e-17 | 5.0e-7 | `statistics_healpix` `nan_16` `self.mean` (1, 0), jax | 3e-4, 3e-6 | 3e-4, 3e-6 (`mean`) |
| var | 0.020 | `statistics_healpix` `nan_16` `ref.var` (1, 0), jax; \|error\| 2.1e-6, \|reference\| 1.0 | 2.1e-6 | `statistics_healpix` `nan_16` `ref.var` (1, 0), jax | 3e-5, 3e-7 | 7e-5, 7e-7 (row) |
| S1 | 0.015 | `statistics_ps_2d` `spectrum_options` `self.S1` (0, 0, 1, 0, 0), jax; \|error\| 8.3e-7, \|reference\| 0.54 | 1.3e-6 | `statistics_healpix` `nan_16` `self.S1` (0, 0, 0, 0, 2), jax | 2e-5, 2e-7 | 7e-5, 7e-7 (row) |
| S2 | 0.022 | `statistics_healpix` `nan_16` `ref.S2` (0, 0, 0, 0, 1), jax; \|error\| 2.3e-6, \|reference\| 1.0 | 2.3e-6 | `statistics_healpix` `nan_16` `ref.S2` (0, 0, 0, 0, 1), jax | 3e-5, 3e-7 | 7e-5, 7e-7 (row) |
| S3 | 0.065 | `statistics_1d` `conjugate_batch_mean` `angular.S3` (1, 0, 1, 2, 3, 0, 0), jax; \|error\| 8.9e-8, \|reference\| 0.0038 | 2.8e-7 | `statistics_2d` `deep_open` `ref.S3` (0, 0, 0, 3, 3, 3, 1), torch | 7e-5, 7e-7 | 7e-5, 7e-7 (row) |
| S4 | 0.028 | `statistics_1d` `conjugate_batch_mean` `angular.S4` (1, 1, 1, 1, 3, 3, 0, 0, 0), jax; \|error\| 3.5e-8, \|reference\| 0.0025 | 5.7e-8 | `statistics_2d` `deep_open` `ref.S4` (0, 0, 0, 3, 3, 3, 3, 3, 1), torch | 3e-5, 3e-7 | 7e-5, 7e-7 (row) |
| PS | 0.019 | `spectrum_2d` `rect_tall` `spectrum_auto.PS` (0, 1, 1, 5), jax; \|error\| 1.9e-6, \|reference\| 1.0 | 1.9e-6 | `spectrum_2d` `rect_tall` `spectrum_auto.PS` (0, 1, 1, 5), jax | 2e-5, 2e-7 | 7e-5, 7e-7 (row) |
| vector | 0.066 | `statistics_2d` `deep_open` `self.vector` (292,), torch; \|error\| 6.6e-8, \|reference\| 2e-5 | 1.3e-6 | `statistics_healpix` `nan_16` `self.vector` (6,), jax | 7e-5, 7e-7 | 7e-5, 7e-7 (row) |
| reference | 0.014 | `statistics_ps_2d` `periodic_masked` `reference.var` (0, 1), jax; \|error\| 1.6e-6, \|reference\| 1.1 | 1.6e-6 | `statistics_ps_2d` `periodic_masked` `reference.var` (0, 1), jax | 2e-5, 2e-7 | 7e-5, 7e-7 (row) |
| standardization | 0.0070 | `scattering_2d` `standardized` `raw.mean_pre_std` (0, 0), jax; \|error\| 2.1e-7, \|reference\| 0.29 | 2.1e-7 | `scattering_2d` `standardized` `raw.mean_pre_std` (0, 0), jax | 8e-6, 8e-8 | 7e-5, 7e-7 (row) |

The mean of a field that ESTEL standardised is zero up to rounding, and its error is absolute: on JAX, 2.1e-7, so 10 × the error exceeds the starting atol of 1e-6 (on PyTorch the share is 0.017). The family `mean` has its own sub-table and the row is calibrated on the other families (rule 4), whose largest share is that of `vector`, 0.066. Standardization (0.0070) is 9.4 times below it, not more than ten, and stays on the row.

**Decision of 1 December 2026 (Pablo Richard, maintainer).** `[reference.float32.cpu.mean]` is calibrated by the rule, on the largest share of this machine and CI (0.217, CI): rtol 3e-4, atol 3e-6, `calibrated = true`. It is looser than the starting value of §5.2 (1e-4, 1e-6), by the calibration rule, on the decision of the maintainer.

### CI (x86-64 Linux)

GitHub-hosted runners (`ubuntu-latest`, x86-64), run 46604319095 of the workflow `tier0` (`workflow_dispatch`) on commit 52f3212 of this calibration, 1 December 2026: the jobs "full tier (torch)" and "full tier (jax, …)", whose logs end with the `REFERENCE_ERRORS` lines. Python 3.11.18; NumPy, PyTorch and JAX from the same `uv.lock` as above. Measured with the starting values of §5.2 in force.

| Family | float64: largest share | Where | float32: largest share | Where |
| --- | --- | --- | --- | --- |
| mean | 4.64e-4 | `scattering_2d` `standardized` `raw.mean` (0, 0), jax | 0.217 | `scattering_2d` `standardized` `raw.mean` (0, 0), jax |
| var | 1.66e-5 | `statistics_ps_2d` `open` `ref.var` (0, 0), jax | 0.0115 | `statistics_ps_2d` `periodic_J2` `ref.var` (1, 0), jax |
| S1 | 4.16e-5 | `scattering_2d` `periodic` `raw.S1` (1, 0, 1, 2, 0), jax | 0.0218 | `statistics_tensor_prod` `C` `ref.S1` (1, 0, 1, 0, 0, 0, 0), jax |
| S2 | 3.62e-5 | `statistics_ps_2d` `cross_matrix` `raw.S2` (0, 0, 1, 0, 3), jax | 0.0214 | `statistics_tensor_prod` `C_batch_mean` `self.S2` (1, 0, 1, 0, 0, 2, 1), jax |
| S3 | 1.51e-4 | `statistics_ps_2d` `cross_matrix` `raw_ref.S3` (0, 0, 1, 2, 2, 3, 3), jax | 0.0517 | `statistics_1d` `conjugate_batch_mean` `angular.S3` (1, 0, 1, 2, 3, 0, 0), jax |
| S4 | 8.7e-5 | `statistics_healpix` `nan_16` `angular.S4` (0, 0, 0, 1, 2, 2, 0, 0, 1), jax | 0.0207 | `scattering_2d` `open` `raw.S4` (1, 1, 0, 1, 2, 2, 3, 3, 1), torch |
| PS | 4.43e-5 | `spectrum_2d` `rect_wide` `spectrum_pbc_mask.PS` (0, 0, 0, 3), jax | 0.0137 | `statistics_ps_2d` `periodic_masked` `ref.PS` (0, 1, 1, 0), jax |
| vector | 2.18e-4 | `statistics_healpix` `nan_16` `self.vector` (226,), jax | 0.0632 | `statistics_2d` `deep_open` `self.vector` (292,), torch |
| reference | 1.45e-5 | `scattering_l2_2d` `open` `reference.var` (0, 0), jax | 0.00948 | `scattering_2d` `cross_matrix` `reference.var` (0, 1), jax |
| standardization | 1.49e-5 | `scattering_2d` `standardized` `raw.mean_pre_std` (0, 0), jax | 0.00701 | `scattering_2d` `standardized` `raw.mean_pre_std` (0, 0), jax |

### The values set

The rule applied to the larger of the two machines' largest shares, per row and family (CI's where marked):

| Row | Family | Largest share | rtol, atol |
| --- | --- | --- | --- |
| float64 | row (mean, CI) | 4.64e-4 | 5e-13, 5e-15 |
| float64 | S3, S4, vector | 2.21e-4, 8.7e-5 (CI), 2.36e-4 | the row |
| float64 | S1 | 4.16e-5 (CI) | 5e-14, 5e-16 |
| float64 | S2 | 3.62e-5 (CI) | 4e-14, 4e-16 |
| float64 | PS | 4.43e-5 | 5e-14, 5e-16 |
| float64 | var, reference, standardization | 1.74e-5, 1.45e-5, 1.49e-5 | 2e-14, 2e-16 |
| float32 | row (vector) | 0.066 | 7e-5, 7e-7 |
| float32 | mean (CI) | 0.217 | 3e-4, 3e-6 (decision of 1 December 2026) |
| float32 | the others | 0.0070 to 0.065 | the row |

### The case `statistics_default_2d`, 1 December 2026

The case of ESTEL's default path in 2D (T8.1, part A; transfer document, Part IV, §22, rows of 30 November 2026, "The reference cases" and "The public data of the references") entered the references afterwards. It was measured on Apple silicon, on both backends, in both dtypes, by the rule above. Its `turbulence` configuration is compared in float64 only, as its parity test is (decision of the maintainer, 1 December 2026).

- **float64, `mean` and `vector`: share 2.91 of the values above.** The turbulence maps have a mean of about 20 against a standard deviation of 0.24. Standardisation removes the mean and amplifies float64 rounding by about 83 (2.2e-16 × 83 ≈ 2e-14). On the standardised mean, zero in theory, ESTEL gives −1.23e-14 on both backends and the oracle 2.3e-15. The same number is element 0 of the flat vectors. Every other float64 family stays within 0.1 of its values.
- **float32 row: share 0.1029,** on `vector` (`seeded`, `self.vector[630]`, PyTorch), against 0.1 allowed by the rule.
- **float32 `standardization`:** it now sits 10.3 times below the new row, so the rule gives it its own sub-table.

The maintainer decided on 1 December 2026 to apply the rule to these maxima:

| Row | Family | Largest share | rtol, atol |
| --- | --- | --- | --- |
| float64 | mean, vector | 2.91 of 5e-13 | 2e-11, 2e-13 (sub-tables; still five times tighter than the starting value of §5.2) |
| float64 | the others | unchanged | as above |
| float32 | row (vector) | 0.1029 of 7e-5 | 8e-5, 8e-7 |
| float32 | standardization | 7.01e-6 needed | 8e-6, 8e-8 (sub-table) |
| float32 | mean | unchanged | 3e-4, 3e-6 |

CI's maxima on this case come from the full-tier run of its pull request, which carries the `full-ci` label. Before the merge, they are applied by the same rule, taking the larger of the two machines.

### NVIDIA A100 (GPU), 2 December 2026

The maintainer decided on 2 December 2026 to calibrate the GPU rows before 1.0.0, on the first GPU ESTEL ran on (`docs/reference/decisions.md`). Until then they kept the starting values of §5.2, to be calibrated on LF62's node in step 2a or with tier 1 (reference, §6.1; transfer document, Part IV, §22, row of 30 November 2026, "The GPU rows of the tolerances").

- NVIDIA A100-SXM4-80GB of the cluster Datarmor (Ifremer), through its JupyterHub; driver 595.71.05, CUDA 13.2, cuDNN 9.26.
- Python 3.13.16, NumPy 2.5.5, PyTorch 2.15.0+cu132, installed by `pip install -e .`, not from `uv.lock`.
- Commit a23b254, the head of the pull request that puts the arrays of the statistics on their device (#300), whose tree is that of c5dced9 on `main`: float32 runs in IEEE float32, TF32 switched off (#297).
- PyTorch only: the JAX backend, experimental, was not measured on a GPU, since no CUDA build of jaxlib was installed.
- 115 tests (float32 and float64), 1,549 comparisons; every one passed with the starting values.
- Measured with the starting values of §5.2 in force: float64 `rtol₀ = 1e-9`, `atol₀ = 1e-11`; float32 `rtol₀ = 1e-4`, `atol₀ = 1e-6`.
- The command above, with `python -m pytest` in place of `uv run --locked pytest`, `ESTEL_TEST_BACKEND=torch` and `-n 4`, where ESTEL's default device is CUDA; run twice.
- **The runs are not bit-identical on HEALPix.** The two runs give the same share and largest error on every comparison except 47 in float32 and 48 in float64, all of `statistics_healpix` (of its 84 per dtype); the share moves in 44 and 42 of them, by up to 0.012 in float32 (`nan_16` `ref.S3`) and 2.2e-6 in float64 (`nan_16` `iso_angular_scale.vector`). The PyTorch backend's `segment_sum` adds with `index_add`, whose order of additions on CUDA is not fixed. The tables take the larger of the two runs, and name the run where their maxima differ.

#### `[reference.float64.gpu]`: rtol 3e-13, atol 3e-15, calibrated; `S2` 3e-14, `var` 5e-15, `reference` 2e-14, `standardization` 3e-15

| Family | Largest share | Where | Largest \|error\| | Where | 10 × share → rtol, atol | Set: rtol, atol |
| --- | --- | --- | --- | --- | --- | --- |
| mean | 9.6e-6 | `statistics_default_2d` `seeded` `ref.mean` (0, 0); \|error\| 9.6e-17, \|reference\| 7.3e-17 | 1.1e-16 | `statistics_2d` `masked_batch_mean` `self.mean` (0, 0) | 1e-13, 1e-15 | 3e-13, 3e-15 (row) |
| var | 4.7e-7 | `statistics_healpix` `full_16_cross` `ref.var` (0, 1); \|error\| 4.4e-16, \|reference\| 0.94 | 4.4e-16 | `statistics_2d` `masked_batch_mean` `ref.var` (0, 1) | 5e-15, 5e-17 | 5e-15, 5e-17 (`var`) |
| S1 | 4.0e-6 | `statistics_default_2d` `seeded` `ref.S1` (1, 0, 2, 2, 3); \|error\| 3.8e-16, \|reference\| 0.086 | 1.8e-15 | `statistics_ps_2d` `periodic_masked` `ref.S1` (0, 1, 1, 2, 2) | 5e-14, 5e-16 | 3e-13, 3e-15 (row) |
| S2 | 2.11e-6 | `scattering_2d` `periodic` `raw.S2` (1, 0, 1, 2, 0); \|error\| 2.7e-16, \|reference\| 0.12 | 7.1e-15 | `statistics_ps_2d` `periodic_masked` `ref.S2` (0, 1, 1, 2, 2) | 3e-14, 3e-16 | 3e-14, 3e-16 (`S2`) |
| S3 | 1.6e-5 | `statistics_healpix` `full_16_cross` `angular.S3` (0, 1, 1, 0, 0, 0, 0); \|error\| 2.2e-16, \|reference\| 0.0039 | 7.5e-16 | `statistics_healpix` `nan_16` `angular.S3` (0, 0, 0, 2, 2, 0, 0), run 2 | 2e-13, 2e-15 | 3e-13, 3e-15 (row) |
| S4 | 8.2e-6 | `statistics_healpix` `nan_16` `angular.S4` (0, 0, 0, 1, 2, 2, 0, 0, 1), run 2; \|error\| 1.2e-16, \|reference\| 0.0041 | 2.8e-16 | `statistics_healpix` `nan_16` `angular.S4` (0, 0, 0, 2, 2, 2, 0, 0, 0), run 2 | 9e-14, 9e-16 | 3e-13, 3e-15 (row) |
| PS | 3.8e-6 | `spectrum_2d` `rect_wide` `spectrum_pbc_mask.PS` (0, 0, 0, 3); \|error\| 3.6e-15, \|reference\| 0.92 | 3.6e-15 | `spectrum_2d` `rect_wide` `spectrum_pbc_mask.PS` (0, 0, 0, 3) | 4e-14, 4e-16 | 3e-13, 3e-15 (row) |
| vector | 2.14e-5 | `statistics_healpix` `nan_16` `self.vector` (226,), run 1; \|error\| 2.7e-16, \|reference\| 0.0024 | 1.2e-15 | `statistics_ps_2d` `periodic_masked` `self.vector` (1366,) | 3e-13, 3e-15 | 3e-13, 3e-15 (row) |
| reference | 1.2e-6 | `spectrum_2d` `open` `reference.sigma_PS` (1, 0, 2); \|error\| 1.6e-15, \|reference\| 1.3 | 2.7e-15 | `spectrum_2d` `rect_tall` `reference.sigma_PS` (0, 1, 0) | 2e-14, 2e-16 | 2e-14, 2e-16 (`reference`) |
| standardization | 2.0e-7 | `scattering_1d` `standardized` `raw.mean_pre_std` (1, 0); \|error\| 2.8e-17, \|reference\| 0.13 | 1.1e-16 | `scattering_2d` `standardized` `raw.std_pre_std` (1, 0) | 3e-15, 3e-17 | 3e-15, 3e-17 (`standardization`) |

#### `[reference.float32.gpu]`: rtol 8e-5, atol 8e-7, calibrated; `var` 2e-6, `reference` 6e-6, `standardization` 8e-7

| Family | Largest share | Where | Largest \|error\| | Where | 10 × share → rtol, atol | Set: rtol, atol |
| --- | --- | --- | --- | --- | --- | --- |
| mean | 0.019 | `scattering_tensor_prod` `A_standardized_st` `raw.mean` (0, 0); \|error\| 1.9e-8, \|reference\| 6.9e-18 | 5e-8 | `statistics_ps_2d` `open_masked` `ref.mean` (1, 1) | 2e-5, 2e-7 | 8e-5, 8e-7 (row) |
| var | 0.0018 | `scattering_2d` `standardized` `raw.var` (1, 0); \|error\| 1.8e-7, \|reference\| 1 | 1.8e-7 | `scattering_2d` `standardized` `raw.var` (1, 0) | 2e-6, 2e-8 | 2e-6, 2e-8 (`var`) |
| S1 | 0.013 | `scattering_2d` `periodic` `raw.S1` (1, 0, 1, 2, 0); \|error\| 6.3e-8, \|reference\| 0.04 | 5.7e-7 | `statistics_2d` `deep_open` `ref.S1` (0, 0, 0, 3, 3) | 2e-5, 2e-7 | 8e-5, 8e-7 (row) |
| S2 | 0.0075 | `statistics_default_2d` `seeded` `self.S2` (0, 1, 2, 2, 2); \|error\| 1.8e-7, \|reference\| 0.23 | 1.9e-6 | `statistics_2d` `deep_open` `ref.S2` (0, 0, 0, 3, 3) | 8e-6, 8e-8 | 8e-5, 8e-7 (row) |
| S3 | 0.046 | `statistics_1d` `conjugate_batch_mean` `angular.S3` (1, 0, 1, 0, 3, 0, 0); \|error\| 4.6e-8, \|reference\| 0.00013 | 2.8e-7 | `statistics_2d` `deep_open` `ref.S3` (0, 0, 0, 3, 3, 3, 1) | 5e-5, 5e-7 | 8e-5, 8e-7 (row) |
| S4 | 0.026 | `statistics_healpix` `full_16_cross` `angular.S4` (0, 0, 0, 0, 0, 0, 1, 1, 2); \|error\| 2.8e-8, \|reference\| 0.0006 | 6.5e-8 | `statistics_2d` `deep_open` `ref.S4` (0, 0, 0, 3, 3, 3, 3, 3, 1) | 3e-5, 3e-7 | 8e-5, 8e-7 (row) |
| PS | 0.014 | `statistics_ps_2d` `cross_matrix` `raw_ref.PS` (0, 1, 1, 1); \|error\| 1.3e-6, \|reference\| 0.88 | 1.3e-6 | `statistics_ps_2d` `cross_matrix` `raw_ref.PS` (0, 1, 1, 1) | 2e-5, 2e-7 | 8e-5, 8e-7 (row) |
| vector | 0.0705 | `statistics_default_2d` `seeded` `self.vector` (630,); \|error\| 8e-8, \|reference\| 0.0013 | 6.1e-7 | `statistics_ps_2d` `periodic` `self.vector` (11954,) | 8e-5, 8e-7 | 8e-5, 8e-7 (row) |
| reference | 0.0054 | `spectrum_2d` `periodic` `reference.sigma_PS` (1, 1, 1); \|error\| 1e-6, \|reference\| 1.9 | 1e-6 | `spectrum_2d` `periodic` `reference.sigma_PS` (1, 1, 1) | 6e-6, 6e-8 | 6e-6, 6e-8 (`reference`) |
| standardization | 0.00072 | `statistics_default_2d` `seeded` `ref.std_pre_std` (0, 1); \|error\| 7.2e-8, \|reference\| 1 | 7.3e-8 | `statistics_default_2d` `seeded` `ref.std_pre_std` (0, 2) | 8e-7, 8e-9 | 8e-7, 8e-9 (`standardization`) |

- **float64.** No family needs the looser `mean` and `vector` sub-tables of the CPU: on the turbulence maps of `statistics_default_2d`, the error of the standardised mean is 1.2e-17 on the GPU, against about 1.5e-14 on the CPU (above). The row, 3e-13, is tighter than the CPU's. `S2` is 10.2 times below the row (2.11e-6 against 2.14e-5, the row's maximum being run 1's; 9.9 times on run 2 alone), just more than ten, and gets its own sub-table, as do `reference`, `var` and `standardization`.
- **float32.** The row, 8e-5, equals the CPU's. `mean`, which needs 3e-4 on the CPU because of JAX (above), uses 0.019 on the GPU and stays on the row. `S2` is 9.4 times below the row and stays on it; `reference`, `var` and `standardization`, 13, 40 and 98 times below, get their own sub-tables.
- No value exceeds its starting value: nothing is loosened.
- CI has no GPU: these rows are read only by a run of the reference tests on a GPU.
- **JAX on a GPU may need the rule again.** The JAX backend was not measured on a GPU. Its errors on the CPU (above) would use about 1.0 of `[reference.float32.gpu.var]` and 0.9 of `[reference.float32.gpu.standardization]`, against the 0.1 the rule aims at. In float64, the standardised mean of the turbulence maps, which both backends give on the CPU with an error of about 1.5e-14, would use about 4.9 of the GPU row; PyTorch on the GPU gives 1.2e-17, so it depends on the order in which XLA adds on a GPU. The first run of JAX on a GPU applies the rule again to the GPU rows ("Later").

### Apple M1 Pro (GPU, MPS), 31 December 2026

The row `[mps.float32]` (card LF102) is apart from the GPU rows: `tests/backend/test_mps.py`, run by hand on a Mac, compares ESTEL in float32 on PyTorch's MPS, which has no float64, with the CPU in float64. The reference values are never computed there; the calibration reads them.

- Apple M1 Pro, macOS 26.6.2, Python 3.12.16, NumPy 2.5.4, PyTorch 2.15.0, at commit 41d8ed8, run by Pablo Richard: `uv run --locked python -m bench.mps_calibration`, every reference input compared in float32 and the inputs of that test, twice, 755 comparisons each. 61 of them differ between the two runs; the table takes the larger.
- Measured with the starting values of §5.2: `rtol₀ = 1e-4`, `atol₀ = 1e-6`.

| Family | Largest share | Where | 10 × share → rtol, atol | Set: rtol, atol |
| --- | --- | --- | --- | --- |
| S1 | 0.046 | `statistics_ps_2d` `open_masked` `self.S1` (1, 0, 1, 2, 0) | 5e-5, 5e-7 | 5e-5, 5e-7 (row) |
| S2 | 0.046 | `scattering_2d` `standardized` `raw.S2` (0, 0, 0, 2, 0) | 5e-5, 5e-7 | 5e-5, 5e-7 (row) |
| S3 | 0.11 | `statistics_ps_2d` `spectrum_options` `self.S3` (0, 0, 0, 3, 3, 0, 0) | 2e-4, 2e-6 | 1e-4, 1e-6 (`S3`) |
| S4 | 0.16 | `scattering_2d` `masked_open` `raw.S4` (1, 1, 1, 2, 3, 3, 0, 0, 0) | 2e-4, 2e-6 | 1e-4, 1e-6 (`S4`) |
| vector | 0.11 | `statistics_ps_2d` `spectrum_options` `self.vector` (416,) | 2e-4, 2e-6 | 1e-4, 1e-6 (`vector`) |
| mean | 0.015 | `scattering_1d` `standardized` `raw.mean` (0, 0) | 2e-5, 2e-7 | 5e-5, 5e-7 (row) |
| reference | 0.015 | `scattering_2d` `standardized` `reference.sigma` (0, 0, 2, 0) | 2e-5, 2e-7 | 5e-5, 5e-7 (row) |
| PS | 0.0077 | `spectrum_2d` `open_Jmin1` `spectrum_pbc_mask.PS` (1, 0, 1, 0) | 8e-6, 8e-8 | 5e-5, 5e-7 (row) |
| var | 0.0018 | `statistics_default_2d` `seeded` `ref.var` (0, 2) | 2e-6, 2e-8 | 5e-5, 5e-7 (row) |
| standardization | 0.0011 | `scattering_1d` `standardized` `raw.mean_pre_std` (1, 0) | 2e-6, 2e-8 | 5e-5, 5e-7 (row) |

- **Decision of 31 December 2026 (Pablo Richard, maintainer): "keep 1e-4"** for S3, S4 and the flat vectors, for which the rule asks 2e-4, above the starting value (rule 4). They keep it, in sub-tables of their own, with a margin of 6 on the largest share measured, 0.16, where the rule asks for 10; the row is calibrated on the other families.
- The test compares flat vectors: it reads `vector`, 1e-4. No test reads the other values, so `var` and `standardization`, more than ten times below the row, take no sub-table (rule 3).

## The synthesis references

The rows `[synthesis.float64.<device>]` (card W2; reference, §5.1, the row "Synthesis") are read by `tests/reference/test_synthesis.py`, which runs each configuration of `tools/synthesis_reference.py` again and compares the loss after each iteration (family `losses`) and the fields after them (family `field`) with the run stored in `tests/reference/synthesis/`, by the rule above, with an absolute `atol`; the settings and the counts of iterations and of evaluations must be equal. **The CPU rows are calibrated** on Apple silicon, where the error is 0, and on CI, by the rule above; they were set on 23 December 2026, and loosened by decision of the maintainer on 30 December 2026 ("The values set"). That of the fields is looser than the starting value of §5.2. The GPU rows hold the CPU values, not measured. This was measured on PyTorch, the only backend with syntheses then; "JAX" below says how JAX, which reads the same rows since, compares.

**Why the rule needs a second machine.** The references come from ESTEL itself (syntheses have no oracle), on CPU in float64; those of 23 December, from PyTorch alone, on the Apple silicon machine below. There a second run gives the same bits, with 8 threads as with 1: the largest error observed is 0. What the tolerance must cover is the difference between two machines, which CI measures: these tests run in the full tier, and a run of it ends with their `REFERENCE_ERRORS` lines (`synthesis.float64.cpu`, `losses` and `field`). Before a full tier had run on CI, the values were set from a stand-in, noise at every evaluation of the loss; that measurement is kept below, with what CI then found.

### Apple silicon (CPU), 23 December 2026

- Apple M1 Pro (8 performance and 2 efficiency cores, 32 GB), macOS 26.6.2 (25G83), arm64.
- Python 3.12.16, NumPy 2.5.4, PyTorch 2.15.0, array-api-compat 1.16.0, from `uv.lock`; the reference files record them.
- 16 configurations, 8 per case (`synthesis_2d`, 32 × 32 pixels, J = 3, with the spectrum; `synthesis_healpix`, depth 3, J = 2), `max_iter` = 10: 5 to 8 iterations and 12 or 13 evaluations of the loss each; about 0.4 s per configuration.
- Shares are of the pair rtol 1e-10, atol 1e-12, the starting value of the float64 CPU row of §5.2.

| Measure | Runs | Counts | `losses`: largest share | `field`: largest share |
| --- | --- | --- | --- | --- |
| A second run, 8 threads | 16 | equal | 0 | 0 |
| A second run, 1 thread | 16 | equal | 0 | 0 |
| Noise of 1e-15 at every evaluation, 50 draws per configuration | 800 | equal | 0.0274 (`synthesis_2d` `stats_per_map_nc1_nb1`; relative error 2.7e-12) | 1.81 (`synthesis_2d` `stats_mean_field_nc2_nb1`) |
| The same, `synthesis_healpix` alone | 400 | equal | 0.0190 (`maps_mean_field_nc2_nb2`) | 1.38 (`maps_mean_field_nc2_nb2`) |
| The same, 30 other draws per configuration (the independent reviewer) | 480 | equal | 0.0279 | 1.91 (`synthesis_2d` `stats_mean_field_nc2_nb1`) |

**The noise** stands in for the rounding of another machine. At every evaluation of the loss and of its gradient (each call of `estel.synthesis._loss.Objective`), the running field u is replaced by u (1 + ε ξ), with ε = 1e-15, about 5 units in the last place, and ξ a unit Gaussian noise per pixel, `torch.randn` of the shape and dtype of u, drawn from a `torch.Generator` seeded once per run: the seeds 1000 to 1049 for the 50 draws of the table, 5000 to 5029 for the reviewer's. The run is then compared with the stored one. It is a stand-in, not a measurement of another machine, and its result depends on what was chosen:

- **the number of draws**: the largest share of the fields is 0.70 over the first 10 draws, 1.81 over the 50, and 1.91 over the 1,280 runs of the two sets; over the 50 draws, three configurations have a largest share above 1 (`synthesis_2d` `stats_mean_field_nc2_nb1` and `stats_per_map_nc2_nb2`, `synthesis_healpix` `maps_mean_field_nc2_nb2`);
- **the amplitude**: on three configurations with 8 draws, the reviewer found shares of the fields up to 4.0 with ε = 1e-14 and up to 28 with ε = 1e-13.

Before CI ran, what two machines differ by was known for one comparison only: that of T6.1 with STL, computed in the parity container (x86-64), found losses within 1.0e-15 of ESTEL's over 20 iterations in 2D, and within 5.0e-13 on HEALPix (`tests/parity/test_synthesis.py`).

**The values the stand-in gave**, ten times the largest shares of the 1,280 runs, rounded up to one significant digit, in force until CI ran: rtol 3e-11, atol 3e-13 for the losses (0.0279); 2e-9, 2e-11 for the fields (1.91).

### CI (x86-64 Linux), 23 December 2026

- GitHub-hosted runner, x86-64, image `ubuntu-26.04` version 20261214.36.1 (Azure, region `centralus`).
- Run 51437185728 of the full tier on pull request #427 at commit 41dfd37, the job "full tier (torch)", whose log ends with the `REFERENCE_ERRORS` lines. Python 3.12.16; NumPy, PyTorch and array-api-compat from the same `uv.lock` as above.
- The 16 tests passed, with the counts and the settings of the references, measured with the values of the stand-in in force.

| Family | In force | Largest share | Where | Largest \|error\| | 10 × share → rtol, atol |
| --- | --- | --- | --- | --- | --- |
| `losses` | 3e-11, 3e-13 | 0.015 | `synthesis_2d` `maps_per_map_nc2_nb1` `torch.losses` (6,); \|error\| 7.39e-11, \|reference\| 165; relative at most 4.49e-13 | 1.65e-10 (`synthesis_2d` `stats_per_map_nc1_nb1` `torch.losses` (2,)) | 5e-12, 5e-14 |
| `field` | 2e-9, 2e-11 | 0.0266 | `synthesis_2d` `stats_per_map_nc2_nb2` `torch.field` (1, 0, 18, 31); \|error\| 7.57e-13, \|reference\| 0.00425 | 1.66e-12 (`synthesis_2d` `stats_per_map_nc2_nb2` `torch.field` (1, 0, 17, 29)) | 6e-10, 6e-12 |

In shares of the pair (1e-10, 1e-12), CI's errors are 0.0045 for the losses and 0.53 for the fields, where the stand-in gave 0.028 and 1.91: the noise of 1e-15 overstated the difference between these two machines, 6 times for the losses and 3.6 times for the fields. All the largest errors are in `synthesis_2d`.

### CI (x86-64 Linux), 30 December 2026

- GitHub-hosted runner, x86-64, image `ubuntu-26.04` version 20261214.36.1 (Azure, region `westus2` for the job of PyTorch).
- Run 52765739415 of the full tier on pull request #484 at commit 5cce844, which holds the first references in force (`SYNTHESIS_REFERENCE` 1: LF20, LF28 and LF49, without LF59 and LF70). Python 3.12.16.
- Every test passed, with the counts and the settings of the references, measured with the values of 23 December in force. JAX: the largest shares over its 18 parts, float64 and float32.

| Backend | Family | In force | Largest share | Where | Largest \|error\| | 10 × share → rtol, atol |
| --- | --- | --- | --- | --- | --- | --- |
| PyTorch | `losses` | 5e-12, 5e-14 | 0.373 | `synthesis_2d` `stats_per_map_nc2_nb2` `torch.losses` (7,); \|error\| 4.17e-10, \|reference\| 224; relative at most 1.86e-12 | 6.29e-10 (the same, (2,)) | 2e-11, 2e-13 |
| PyTorch | `field` | 6e-10, 6e-12 | 0.215 | `synthesis_2d` `stats_per_map_nc2_nb2` `torch.field` (1, 0, 31, 9); \|error\| 1.4e-12, \|reference\| 0.000854 | 1.15e-11 (the same, (1, 0, 17, 28)) | 2e-9, 2e-11 |
| JAX | `losses` | 5e-12, 5e-14 | 0.00468 | `synthesis_healpix` `stats_per_map_nc2_nb2` | – | 3e-13, 3e-15 |
| JAX | `field` | 6e-10, 6e-12 | 0.00367 | `synthesis_healpix` `stats_per_map_nc2_nb2` | – | 3e-11, 3e-13 |

PyTorch's shares are above the 0.1 that the rule aims at: the syntheses with LF20, LF28 and LF49 amplify the rounding of another machine more than those of 23 December did, about 4 times more for the losses and 2.4 times for the fields.

### The values set

The rule applied to the larger of the two machines' largest shares, CI's of 30 December 2026, since the error on Apple silicon is 0:

| Row | Family | Largest share of the pair in force | rtol, atol |
| --- | --- | --- | --- |
| `[synthesis.float64.cpu]` | row (`losses`) | 0.373 of 5e-12 | 2e-11, 2e-13, `calibrated = true` |
| `[synthesis.float64.cpu.field]` | `field`, above the starting value | 0.215 of 6e-10 | 2e-9, 2e-11, `calibrated = true` |
| `[synthesis.float64.gpu]` | the CPU values: no GPU measured | — | 2e-11, 2e-13; `field` 2e-9, 2e-11; `calibrated = false` |

**Two calibrations.** From 23 to 30 December 2026 the values were those of CI's first run: rtol 5e-12 and atol 5e-14 for the losses, 6e-10 and 6e-12 for the fields. The full tier of pull request #484 used 0.373 and 0.215 of them, a margin of 2.7 and 4.7 where the rule asks for 10. **The maintainer decided on 30 December 2026** to merge that pull request with the old values and to loosen them with LF59 and LF70 (#490), not to loosen them first (`docs/register/decisions.md`, row of 30 December 2026, W2). What CI's errors are on the syntheses of LF59 and LF70 is in "The rows predate LF59 and LF70".

The value of the fields is looser than the starting value of §5.2 for float64 on a CPU (1e-10, 1e-12), which CI's errors of 30 December exceed by 1.3 times: by rule 4 such a family has its own sub-table, as here, and a maintainer decides. A run of CI is measured on one runner: another processor may give other errors, and a later full tier whose `REFERENCE_ERRORS` lines show a share above 0.1 calls for the rule again, unless the run took another path ("A synthesis whose path rounding chooses").

**What the tolerances still see.** Two small changes of the computation, each run on the 16 configurations against the references: the weight of S3 multiplied by 1.001 moves the losses by at least 6.2e7 times their tolerance of 23 December and the fields by 3.2e7 times theirs, in every configuration; a step size of 0.99 in place of 1 changes the counts in 3 configurations and moves the losses of the others by at least 2.9e8 times their tolerance. The values of 30 December being 4 and 3.3 times looser, these factors are 1.6e7, 9.6e6 and 7e7 (computed, on the syntheses of 23 December, not run again). Made as changes of the defaults, both are seen by the comparison of the settings first.

**In float64 only.** A float32 run from the same start (the float64 draw of the seed, cast) keeps the counts of the float64 run in the 16 configurations, but not its trajectory: in the 8 from maps and in 4 of the 8 from statistics the losses stay within 3.4e-4 of the references, relative; in the 4 others (`synthesis_2d` `stats_mean_field_nc1_nb2`, `stats_mean_field_nc2_nb1` and `stats_per_map_nc2_nb2`, `synthesis_healpix` `stats_mean_field_nc1_nb2`) a line search ends on another point at the second or third iteration and the loss differs by 10 to 18 % for one to four iterations. No tolerance separates this from a real change, 1e-3 for the two above: the synthesis references are compared in float64 only, whatever the dtype of the run, as the demonstration of the README is (`tests/synthesis/test_demo.py`). The default start is not the same in float32 either: the seed draws other numbers in another dtype.

**The targets.** The targets are sums of noises drawn on coarser and coarser grids (`tools/synthesis_reference.py`, "Targets"). White lognormal targets, exp(0.8 g) of a white Gaussian g, were measured first, with the same noise, on the 16 combinations of the four settings with 5 draws each, at `max_iter` = 10: the largest share of the fields was 31 in 2D and 399 on HEALPix. The same measurement, 16 combinations and 5 draws, gave 0.84 and 0.75 for the targets kept, about 40 and about 500 times less; the white targets were left out.

### JAX, 30 December 2026

Since LF1 the syntheses run on JAX too, and the reference files hold a run of each backend (`BACKENDS` of `tools/synthesis_reference.py`). A backend is compared with its own run, never with the other's: a seed draws other numbers on each, and their optimisers take other paths (reference, §10.3.1). In the measurements below, the numbers of iterations differ in 15 configurations of 16, and in 2D the losses after the first iteration differ by up to 2.9 times: no tolerance makes one run a reference for the other.

**Measured on the syntheses of the branch `step2-values`** (f4525fd), which holds LF20, LF28, LF49, LF59, LF70 and LF64: on these square fields, the loss of the references since `SYNTHESIS_REFERENCE` 2, but the power law of LF59, which sets the start and the filter of the optimised variable (M-SYN-PRECOND), before the decisions of 30 December 2026 on its amplitude and its index. On the code before LF20, LF28 and LF49, one run of each backend was made on 30 December 2026, and no error of JAX was measured: the numbers of iterations differ in 14 configurations of 16, and the losses after the first iteration by up to 1.4 times. The first references (`SYNTHESIS_REFERENCE` 1) held LF20, LF28 and LF49, without LF59 and LF70: JAX was not measured on their syntheses. On the machine of 23 December (Apple M1 Pro), in float64, with JAX and jaxlib 0.12.0.1, optax 0.2.9, NumPy 2.5.4 and Python 3.12.16, each run is compared with a run of the same code in place of a stored one. Shares are of the pair rtol 1e-10, atol 1e-12, as above; the counts were equal in every run.

| Measure on JAX | Runs | `losses`: largest share | `field`: largest share |
| --- | --- | --- | --- |
| A second process, with the XLA flags of the tests (one thread) against none, as a maintainer generates | 16 | 0, the same bits | 0, the same bits |
| XLA without its optimisations (`--xla_backend_optimization_level=0`) | 16 | 5.1e-5 | 0.0060 |
| Python 3.11 with JAX and jaxlib 0.10.2 and NumPy 2.4.6, the other set of `uv.lock`, that of the nightly run | 16 | 9.4e-5 | 0.011 |
| Noise of 1e-15 at every evaluation, 20 draws per configuration | 320 | 4.0e-4 (`synthesis_healpix` `stats_per_map_nc1_nb1`) | 0.039 (`synthesis_healpix` `stats_per_map_nc2_nb2`) |

The noise has the size of that of 23 December, but is put elsewhere: on the variable that L-BFGS optimises (M-SYN-PRECOND), before its filter, at the start and at every evaluation, with the seeds 1000 to 1019. The iteration of JAX being compiled, its key is made there of the bits of the sum of the variable: the noise is a fixed function of the variable, and the draws differ by their start.

**JAX reads the same rows as PyTorch.** The largest shares above are 0.8 % and 0.7 % of the values of 23 December, rtol 5e-12 for the losses and 6e-10 for the fields. The rows see a real change as they are: the weight of S3 multiplied by 1.001 moves the losses by at least 6.3e7 times that tolerance and the fields by 4.2e7 times theirs, in the 16 configurations (1.6e7 and 1.3e7 times the values of 30 December, computed).

**What CI told, on 30 December 2026:** between the generating machine and x86-64, whose compiler generates other code, JAX uses 0.00468 of the values of 23 December for the losses and 0.00367 for the fields ("CI (x86-64 Linux), 30 December 2026"), on the first references: about 80 and 60 times less than PyTorch. The 16 configurations are shared by the parts of the float64 run, and run again, in float64 too, in those of the float32 run, so the maximum is taken over the logs of both. The rule would give JAX 3e-13 and 3e-11, about 70 times tighter than the rows, but no row is per backend: it needs a key for the backend in the table and in `synthesis_tolerance` (`tests/_tolerances.py`), a follow-up. A later share above 0.1 calls for the rule, whose value, if looser than the rows, waits for a maintainer (rule 4).

### A synthesis whose path rounding chooses, 30 December 2026

**What CI found.** Run 52821008343 of the full tier (x86-64) on pull request #490 at commit 99a8608, the first on the references of LF59 and LF70 (`SYNTHESIS_REFERENCE` 2). JAX passed everywhere. PyTorch failed on one configuration of 16, `synthesis_2d` `maps_mean_field_nc2_nb2`, with the counts of the reference, 4 iterations and 12 evaluations, and other losses:

| Loss after iteration | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| Reference of then, from the seed 26 (Apple silicon) | 515.55682129 | 426.41611702 | 306.54655161 | 201.39674728 |
| CI (x86-64) | 515.55966515 | 426.42677336 | 306.50922401 | 201.39326413 |

The largest error is 6.1e6 times the tolerance. The 15 others passed; their fields use at most 0.0344 of the tolerance (`stats_mean_field_nc1_nb2`), and the share of their losses is only known to be below 1, since the line `REFERENCE_ERRORS` gives the largest alone, that of the failure. The next full tier, from the new seed, read both ("The rows predate LF59 and LF70").

**The cause.** The strong Wolfe line search of PyTorch fits a cubic through two trials (`torch.optim.lbfgs._cubic_interpolate`). Where the cubic has a minimum, d₂² ≥ 0 in its code, the next step is that minimum, or the bound it exceeds; where it has none, d₂² < 0, the next step is the middle of the interval allowed. At the second interpolation of the first iteration of this synthesis, that interval goes from just above the last trial, 0.000917, to ten times it, and d₂² / d₁² is −5.05e-11: it is zero to within rounding, and rounding chooses between the middle, 0.00504, and the upper bound, 0.00917. The two runs then differ for good. Both are correct runs of the algorithm; the case is ill-conditioned, and no tolerance covers it.

**Measured** on the maintainer's machine (Apple silicon, PyTorch 2.15.0, 8 threads), where the run without noise gives the reference's losses on the configuration above, to the 8 decimals printed, by a script that the maintainer ran and that is not in the repository. A relative noise of 1e-15 is put on the variable that L-BFGS optimises, at every evaluation of the loss, drawn from a `torch.Generator` with the seeds 1000 to 1007: 8 draws per synthesis, each compared with the run without noise. On the configuration above, 5 draws of 8 take the other step, and give CI's four losses to the 8 decimals printed; the 3 others keep the reference's. The same noise on the 16 configurations, each from six seeds of the start, 26 to 31, is 96 pairs of a configuration and a seed. In shares of the tolerances in force, 2e-11 for the losses and 2e-9 for the fields:

- 3 pairs, about 3 %, take another path: a share above 1e6 or other counts. They are the configuration above from the seed 26, `synthesis_2d` `stats_per_map_nc2_nb2` from the seed 29, and `synthesis_healpix` `maps_mean_field_nc2_nb2` from the seed 27;
- 1 more exceeds the tolerance with the same counts: `synthesis_healpix` `stats_per_map_nc2_nb2` from the seed 28, 3.7 for the fields;
- from the seed 26, the 15 other configurations use at most 0.080 for the losses and 0.072 for the fields;
- two seeds pass on the 16 configurations: 30, at most 0.068 and 0.22, and 31, at most 0.46 and 0.29.

**The seed.** `synthesis_2d` `maps_mean_field_nc2_nb2` starts from the seed 27, where the noise uses 5.5e-4 of the tolerance of the losses and 3.9e-4 of that of the fields; the 15 others keep 26 (`SEEDS` of `tools/synthesis_reference.py`). The seed 30 for all would do as well, but would move the 15 references that CI has passed.

**The rule.** Before each regeneration of the synthesis references, a maintainer puts this noise on the new syntheses on PyTorch, on the generating machine; a configuration with a share above 1, or whose counts change, takes another seed of the start, the noise being measured again from it. A passing noise is no proof: 8 draws can miss a branch that rounding takes rarely, and the full tier of CI stays the check. For JAX, where the noise is made otherwise ("JAX, 30 December 2026"), that check is the only one asked. A follow-up: the script of the noise, to be put in `tools/`.

The maintainer confirmed the seed and the rule on 30 December 2026 (`docs/register/decisions.md`, row of 30 December 2026, W2), and regenerated the references: the runs of the configuration above changed on both backends, which share the seed, and no other. **On JAX** this noise was not measured on these syntheses; its 16 runs passed on CI, with the new seed too.

### The rows predate LF59 and LF70

The rows are calibrated on the first references, which hold LF20, LF28 and LF49: LF20 counts each group of equal coefficients once, LF28 changes the ε of the cross S1, and LF49 the bins of the 2D spectrum. LF59 then changed the start and the 2D loss, and LF70 the variable that L-BFGS optimises in 2D. From `SYNTHESIS_REFERENCE` 2 the references are generated with them: the rows compare syntheses on which they were not calibrated. LF52 changes the masks, which these syntheses do not have.

**CI's errors on these syntheses are within the rows.** Run 52846032795 of the full tier (x86-64) on pull request #490 at commit cdbaa9f, 30 December 2026, the first where the 16 configurations pass. JAX: the largest shares over its 18 parts, float64 and float32.

| Backend | Family | In force | Largest share | Where |
| --- | --- | --- | --- | --- |
| PyTorch | `losses` | 2e-11, 2e-13 | 0.0428 | `synthesis_2d` `stats_mean_field_nc1_nb2` `torch.losses` (3,); \|error\| 1.46e-11, \|reference\| 17.1 |
| PyTorch | `field` | 2e-9, 2e-11 | 0.0386 | `synthesis_2d` `stats_mean_field_nc1_nb2` `torch.field` (1, 22, 3); \|error\| 2.41e-12, \|reference\| 0.0212 |
| JAX | `losses` | 2e-11, 2e-13 | 0.000642 | `synthesis_2d` `maps_per_map_nc1_nb2` `jax.losses` (4,) |
| JAX | `field` | 2e-9, 2e-11 | 0.000551 | `synthesis_2d` `maps_mean_field_nc2_nb2` `jax.field` (0, 0, 31, 24), the configuration of the new seed |

All are below the 0.1 of the rule: the rows stay.

**The configuration that rounding moves most, apart from the one above.** On `step2-values`, before the decisions of 30 December 2026 on the power law of the start, the same noise on PyTorch, 20 draws per configuration, moves `synthesis_2d` `stats_mean_field_nc1_nb2` by 0.144 (losses) and 9.2 (fields) of the pair rtol 1e-10, atol 1e-12, which is 0.72 and 0.46 of the rows (2.9 and 1.5 times those of 23 December); the 15 others stay within 0.02 and 0.06 of them. On 23 December a noise of the same size, put on the running field, overstated CI's errors 6 and 3.6 times: such ratios would have put CI at about 0.12 of the rows on this configuration, where the rule asks for 0.1. On the syntheses of `SYNTHESIS_REFERENCE` 2 it is still the largest of the 15 from the seed 26, 0.080 and 0.072 of the rows under the noise (8 draws), and CI's largest errors are on it, 0.0428 and 0.0386 of the rows. The lines `REFERENCE_ERRORS torch synthesis.float64.cpu` of the first full tier after each regeneration are read before the merge, and say whether the rule must be applied again.

## PyTorch against JAX

The rows `[backends.<dtype>]` (§5.2, "PyTorch vs JAX, same dtype and device") are not calibrated: no test reads them yet (`tests/_tolerances.py`, `BACKENDS`). Each backend is compared with the references instead.

## The other tests against a float64 computation

The tests that compare a computation with a float64 one other than the references (the conformance of the backends with NumPy, the hooks of the geometries, the operators against the oracle on their own inputs: `ROUNDING` in `tests/_tolerances.py`, with `atol` relative to the largest expected value) used the CPU rows of `[reference]`. The calibration measured the reference inputs alone, so they now read `[rounding.<dtype>]`, which keeps the starting values of §5.2, not calibrated. With the calibrated rows, one of them failed: the least-squares solve of L-BFGS (`tests/backend/test_conformance.py`, `TestLbfgs`), whose tolerance, 100 × rtol, stands for the square root of the machine epsilon and reaches 3e-8 relative in float64.

## The tests of differentiation

The tests of differentiation (reference, §3.2.2), which compare gradients with finite differences or with the solution of a small implicit problem, in float64, read `[differentiation.float64]`. Its values are those these tests held in 1.0.0, moved unchanged (#341), and are not calibrated: a finite difference has an error of its own, which the rule above does not measure.

## Later

- **A new reference file or case** is measured as above, and the rule applied again to every row it adds to.
- **Another GPU, or the JAX backend on a GPU,** is measured as above, and the rule applied again to the GPU rows, on the larger of the maxima.
