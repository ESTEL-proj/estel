# Tolerances

<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

The calibration of the tolerances of `tests/tolerances.toml` (Part I, §5.2; task T8.1): "run every backend, device and dtype on every reference input; take the largest error observed; multiply it by 10; record the hardware and the date". `tests/tolerances.toml` holds the values; this file says how they were obtained, from which measurements, on which machine.

## The rule

A comparison passes where `|actual − expected| ≤ atol + rtol |expected|`, element by element, on normalised coefficients (§5.2). The rule is element-wise and its tolerance is a pair, so "the largest error × 10" is read as follows.

1. **The share.** Each element uses a share of the tolerance in force, `q = |actual − expected| / (atol + rtol |expected|)`; it passes while `q ≤ 1`. The largest error of a row, or of a family, is its largest share `Q`, over every backend, device, dtype of the row, reference input and element.
2. **The pair.** The calibrated pair keeps the ratio `atol / rtol` of the starting value of §5.2 (1/100 in every row), and is scaled so that the largest share becomes 1/10: `rtol = 10 Q × rtol₀`, `atol = 10 Q × atol₀`, where `(rtol₀, atol₀)` is the pair in force during the measurement, rounded up to one significant digit. Every element measured then passes with a margin of at least 10: `|actual − expected| ≤ (atol + rtol |expected|) / 10`.
3. **Families.** A row is calibrated on the largest share of its families. A family whose largest share is more than ten times smaller than its row's gets its own sub-table, `[reference.<dtype>.<device>.<family>]`, calibrated on its own largest share.
4. **Never loosen silently.** A family whose calibrated value would exceed its starting value keeps the starting value, in a sub-table with `calibrated = false`, and its row is calibrated on the other families. A maintainer decides its value (golden rule 1; `tests/reference/AGENTS.md`).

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
- Run again with the values set: every test passes on both backends, with the same errors (the runs are deterministic); the largest share is at most 0.099, except the float32 mean, 0.215, which keeps its starting value.

Each table gives, per family, the largest share over both backends and where it occurs (case, configuration, run and family, index, backend), with the error and the reference there; the largest absolute error and where it occurs; the pair the rule gives (10 × the share); and the value set in `tests/tolerances.toml`, in the row or in the family's sub-table.

#### `[reference.float64.cpu]`: rtol 5e-13, atol 5e-15, calibrated

| Family | Largest share | Where | Largest \|error\| | Where | 10 × share → rtol, atol | Set: rtol, atol |
| --- | --- | --- | --- | --- | --- | --- |
| mean | 4.4e-4 | `scattering_2d` `standardized` `raw.mean` (0, 0), jax; \|error\| 4.4e-16, \|reference\| 3e-17 | 8.3e-16 | `scattering_tensor_prod` `F_none` `raw.mean` (0, 0), jax | 5e-13, 5e-15 | 5e-13, 5e-15 (row) |
| var | 1.7e-5 | `statistics_2d` `cross_matrix` `raw_ref.var` (0, 1), jax; \|error\| 1.7e-15, \|reference\| 0.95 | 1.7e-15 | `statistics_2d` `cross_matrix` `raw_ref.var` (0, 1), jax | 2e-14, 2e-16 | 2e-14, 2e-16 (`var`) |
| S1 | 2.8e-5 | `scattering_tensor_prod` `D_st` `raw.S1` (0, 0, 0, 0, 0, 0, 2, 1, 1), torch; \|error\| 2.6e-15, \|reference\| 0.89 | 2.6e-15 | `scattering_tensor_prod` `D_st` `raw.S1` (0, 0, 0, 0, 0, 0, 2, 1, 1), torch | 3e-14, 3e-16 | 3e-14, 3e-16 (`S1`) |
| S2 | 3.0e-5 | `statistics_ps_2d` `spectrum_options` `ref.S2` (1, 0, 1, 0, 2), jax; \|error\| 2.1e-15, \|reference\| 0.7 | 8.0e-15 | `statistics_ps_2d` `periodic_masked` `ref.S2` (0, 1, 1, 2, 2), jax | 3e-14, 3e-16 | 3e-14, 3e-16 (`S2`) |
| S3 | 2.2e-4 | `statistics_ps_2d` `cross_matrix` `raw_ref.S3` (0, 1, 0, 2, 2, 3, 3), jax; \|error\| 4.5e-16, \|reference\| 0.01 | 1.1e-15 | `statistics_2d` `deep_open` `ref.S3` (0, 0, 0, 3, 3, 3, 3), torch | 3e-13, 3e-15 | 5e-13, 5e-15 (row) |
| S4 | 8.0e-5 | `statistics_1d` `conjugate_batch_mean` `angular.S4` (1, 0, 0, 1, 2, 3, 0, 0, 0), torch; \|error\| 9.6e-17, \|reference\| 0.0019 | 1.7e-16 | `statistics_ps_2d` `open` `ref.S4` (0, 0, 0, 2, 2, 2, 1, 1, 3), torch | 9e-14, 9e-16 | 5e-13, 5e-15 (row) |
| PS | 4.4e-5 | `spectrum_2d` `rect_wide` `spectrum_pbc_mask.PS` (0, 0, 0, 3), jax; \|error\| 4.1e-15, \|reference\| 0.92 | 4.1e-15 | `spectrum_2d` `rect_wide` `spectrum_pbc_mask.PS` (0, 0, 0, 3), jax | 5e-14, 5e-16 | 5e-13, 5e-15 (row) |
| vector | 2.4e-4 | `statistics_healpix` `nan_16` `self.vector` (226,), jax; \|error\| 2.9e-16, \|reference\| 0.0024 | 1.6e-15 | `statistics_ps_2d` `periodic_J2` `self.vector` (2,), jax | 3e-13, 3e-15 | 5e-13, 5e-15 (row) |
| reference | 1.5e-5 | `scattering_l2_2d` `open` `reference.var` (0, 0), jax; \|error\| 1.4e-15, \|reference\| 0.99 | 2.2e-15 | `spectrum_2d` `periodic_nan` `reference.sigma_PS` (0, 0, 0), jax | 2e-14, 2e-16 | 2e-14, 2e-16 (`reference`) |
| standardization | 1.5e-5 | `scattering_2d` `standardized` `raw.mean_pre_std` (0, 0), jax; \|error\| 4.4e-16, \|reference\| 0.29 | 4.4e-16 | `scattering_2d` `standardized` `raw.mean_pre_std` (0, 0), jax | 2e-14, 2e-16 | 2e-14, 2e-16 (`standardization`) |

The row's largest share is that of the mean, 4.4e-4; PS (4.43e-5) is 9.9 times below it, not more than ten, and stays on the row.

#### `[reference.float32.cpu]`: rtol 7e-5, atol 7e-7, calibrated; `mean` not calibrated

| Family | Largest share | Where | Largest \|error\| | Where | 10 × share → rtol, atol | Set: rtol, atol |
| --- | --- | --- | --- | --- | --- | --- |
| mean | 0.215 | `scattering_2d` `standardized` `raw.mean` (0, 0), jax; \|error\| 2.1e-7, \|reference\| 3e-17 | 5.0e-7 | `statistics_healpix` `nan_16` `self.mean` (1, 0), jax | 3e-4, 3e-6 | 1e-4, 1e-6 (`mean`, not calibrated) |
| var | 0.020 | `statistics_healpix` `nan_16` `ref.var` (1, 0), jax; \|error\| 2.1e-6, \|reference\| 1.0 | 2.1e-6 | `statistics_healpix` `nan_16` `ref.var` (1, 0), jax | 3e-5, 3e-7 | 7e-5, 7e-7 (row) |
| S1 | 0.015 | `statistics_ps_2d` `spectrum_options` `self.S1` (0, 0, 1, 0, 0), jax; \|error\| 8.3e-7, \|reference\| 0.54 | 1.3e-6 | `statistics_healpix` `nan_16` `self.S1` (0, 0, 0, 0, 2), jax | 2e-5, 2e-7 | 7e-5, 7e-7 (row) |
| S2 | 0.022 | `statistics_healpix` `nan_16` `ref.S2` (0, 0, 0, 0, 1), jax; \|error\| 2.3e-6, \|reference\| 1.0 | 2.3e-6 | `statistics_healpix` `nan_16` `ref.S2` (0, 0, 0, 0, 1), jax | 3e-5, 3e-7 | 7e-5, 7e-7 (row) |
| S3 | 0.065 | `statistics_1d` `conjugate_batch_mean` `angular.S3` (1, 0, 1, 2, 3, 0, 0), jax; \|error\| 8.9e-8, \|reference\| 0.0038 | 2.8e-7 | `statistics_2d` `deep_open` `ref.S3` (0, 0, 0, 3, 3, 3, 1), torch | 7e-5, 7e-7 | 7e-5, 7e-7 (row) |
| S4 | 0.028 | `statistics_1d` `conjugate_batch_mean` `angular.S4` (1, 1, 1, 1, 3, 3, 0, 0, 0), jax; \|error\| 3.5e-8, \|reference\| 0.0025 | 5.7e-8 | `statistics_2d` `deep_open` `ref.S4` (0, 0, 0, 3, 3, 3, 3, 3, 1), torch | 3e-5, 3e-7 | 7e-5, 7e-7 (row) |
| PS | 0.019 | `spectrum_2d` `rect_tall` `spectrum_auto.PS` (0, 1, 1, 5), jax; \|error\| 1.9e-6, \|reference\| 1.0 | 1.9e-6 | `spectrum_2d` `rect_tall` `spectrum_auto.PS` (0, 1, 1, 5), jax | 2e-5, 2e-7 | 7e-5, 7e-7 (row) |
| vector | 0.066 | `statistics_2d` `deep_open` `self.vector` (292,), torch; \|error\| 6.6e-8, \|reference\| 2e-5 | 1.3e-6 | `statistics_healpix` `nan_16` `self.vector` (6,), jax | 7e-5, 7e-7 | 7e-5, 7e-7 (row) |
| reference | 0.014 | `statistics_ps_2d` `periodic_masked` `reference.var` (0, 1), jax; \|error\| 1.6e-6, \|reference\| 1.1 | 1.6e-6 | `statistics_ps_2d` `periodic_masked` `reference.var` (0, 1), jax | 2e-5, 2e-7 | 7e-5, 7e-7 (row) |
| standardization | 0.0070 | `scattering_2d` `standardized` `raw.mean_pre_std` (0, 0), jax; \|error\| 2.1e-7, \|reference\| 0.29 | 2.1e-7 | `scattering_2d` `standardized` `raw.mean_pre_std` (0, 0), jax | 8e-6, 8e-8 | 7e-5, 7e-7 (row) |

The mean of a field that ESTEL standardised is zero up to rounding, and its error is absolute: on JAX, 2.1e-7, so 10 × the error exceeds the starting atol of 1e-6 (on PyTorch the share is 0.017). The family `mean` keeps the starting value, `calibrated = false`, until a maintainer decides (rule 4); the row is calibrated on the other families, whose largest share is that of `vector`, 0.066. Standardization (0.0070) is 9.4 times below it, not more than ten, and stays on the row.

### CI (x86-64 Linux)

To be measured. The full tier of CI prints the `REFERENCE_ERRORS` lines in the logs of its jobs "full tier (torch)" and "full tier (jax, …)". The values set are the larger of this machine's and CI's, by the rule above.

### GPU

The rows `[reference.float64.gpu]` and `[reference.float32.gpu]` are not calibrated (Part IV, §22, row of 30 November 2026, "The GPU rows of the tolerances"): they keep the starting values of §5.2 until ESTEL runs on a GPU, on LF62's node in step 2a or with tier 1 (Part I, §6.1).

## PyTorch against JAX

The rows `[backends.<dtype>]` (§5.2, "PyTorch vs JAX, same dtype and device") are not calibrated: no test reads them yet (`tests/_tolerances.py`, `BACKENDS`). Each backend is compared with the references instead.

## The other tests against a float64 computation

The tests that compare a computation with a float64 one other than the references (the conformance of the backends with NumPy, the hooks of the geometries, the operators against the oracle on their own inputs: `ROUNDING` in `tests/_tolerances.py`, with `atol` relative to the largest expected value) used the CPU rows of `[reference]`. The calibration measured the reference inputs alone, so they now read `[rounding.<dtype>]`, which keeps the starting values of §5.2, not calibrated. With the calibrated rows, one of them failed: the least-squares solve of L-BFGS (`tests/backend/test_conformance.py`, `TestLbfgs`), whose tolerance, 100 × rtol, stands for the square root of the machine epsilon and reaches 3e-8 relative in float64.

## Later

- **`statistics_default_2d`.** The case of ESTEL's default path in 2D (T8.1, part A) adds references on two turbulence maps (Part IV, §22, row of 30 November 2026, "The public data of the references"). In float32 its standardised mean reaches about 8.8e-6, beyond the starting atol of 1e-6, as the mean above does. Its calibration comes when its references arrive; the values here do not anticipate it.
- **A new reference file or case** is measured as above, and the rule applied again to every row it adds to.
