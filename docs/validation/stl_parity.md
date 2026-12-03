# STL parity report of ESTEL 1.0.0

The parity report of step 1 (reference, Appendix B.5, point 3; task T8.2, #32). Its readers are the
three CODEOWNERS, who sign it off, and the maintainers who come after them. It is kept in
`docs/validation/`, a protected path; reference, Appendix B.4 and B.5 cite it.

## 1. Purpose and verdict

ESTEL 1.0.0 transfers STL exactly (transfer document, Part II, §9.2): where STL gives a result,
ESTEL gives the same one, unless a recorded decision says otherwise. This report checks that claim
against STL's own outputs. STL ran in a pinned container on seeded inputs, at three frozen commits:
`master` `8eaf769` (2D statistics and spectra), `2D+1D` `8f51143` (1D and tensor products) and
`HealpixUpdate` `90eb1a9` (HEALPix). Its results are the 25 fixtures of `tests/parity/fixtures/`.
ESTEL (commit `a446cb8`, PyTorch backend, float64) was compared with every fixture, and so was the
oracle `estel._spec` wherever `tests/spec/` compares it with STL. **Verdict: in float64, every
comparison passes the tolerances of transfer document, Part II, §14.3.** That is 974 comparisons of
ESTEL (1,278,083 values) and 960 of the oracle (1,037,305 values), plus exact comparisons of
integers, masks and NaN positions. On statistics and spectra, the largest difference uses 9.2e-4 of
the tolerance for ESTEL and 1.5e-3 for the oracle. Over all fixtures, the largest is 1.2e-2 of the
tolerance: the final field of the HEALPix synthesis, after 20 iterations of L-BFGS. In float64, no
difference exceeds the tolerance. In float32, the secondary check of transfer document, Part II,
§14.3, one case does: the `turbulence` configuration of `statistics_default_2d` (section 3, "Beyond
the float32 tolerance"). It is the only case the parity tests exclude in float32, and it needs the
individual approval of transfer document, Part II, §14.3, which the CODEOWNERS give by signing off
this report. ESTEL departs from STL on purpose in the places listed in section 5; there, the parity
cases either run STL with the setting ESTEL reproduces, or compare only where STL gives a value.

## 2. Environment

### STL in the container

| Environment | STL-Dev branch | Commit | Used for |
| --- | --- | --- | --- |
| `/opt/venv/master` | `master` | `8eaf7691d55f3c3441cde9b95f1f80eb17aa8014` (v1.6.0) | every 2D result: statistics, spectra, syntheses |
| `/opt/venv/2d1d` | `2D+1D` | `8f51143c5f8ebc259328830f246894d7031acae5` | 1D and tensor-product statistics |
| `/opt/venv/healpix` | `HealpixUpdate` | `90eb1a954e71abb7af621b10e70b0456e8a86b4e` | HEALPix statistics and syntheses |

The image (`tools/stl_parity/Dockerfile`, linux/amd64) pins Python 3.11, PyTorch 2.15.0 (CPU) in
the three environments, uv 0.13.8, and healpix-analyse `aac5e26` (v2026.10.2) in the `healpix`
environment only. Every other dependency is pinned in `tools/stl_parity/requirements/`.

STL runs with these settings, recorded in `MANIFEST.json` and in the cases:

- `torch.set_default_dtype(torch.float64)` in every run, so that STL builds its kernels in
  float64 (OP-31). STL's code is unchanged.
- HEALPix: the sphere (`ellipsoid="sphere"`, OP-45), healpix-analyse's cache of tables disabled
  (`conv_cache_dir=None`), and the kernel of `HealPixConv` kept in float64 by a run-time
  replacement of `set_kernel` (OP-46; `tools/stl_parity/cases/_healpix.py`).
- HEALPix statistics and the syntheses: `replace_nan_value=None`, the setting STL's own syntheses
  pass (OP-60, OP-102).
- STL's `standardize=False` everywhere but `statistics_default_2d` and the configurations named
  `standardized` (OP-120).

### The images

`MANIFEST.json` records for each fixture the ID of the image that produced it
(`docker image inspect --format '{{.Id}}'`). A locally built image has no registry digest. Three
images produced the fixtures:

| Image ID | Fixtures |
| --- | --- |
| `sha256:d4d2d6767579f2c9c27b4e808cc163bdfbe9bb9f8d26b48309590f32955a5d26` | `bump_steerable_kernel_1d`, `bump_steerable_kernel_2d`, `masks_1d`, `masks_2d` |
| `sha256:8b35ee00a5fc4f993e95083087b63c2fbab51f0bffeb865ea3dbfa19ece7f757` | `empty_means_1d`, `empty_means_2d`, `plan_1d`, `plan_2d`, `scattering_1d`, `scattering_2d`, `statistics_1d`, `statistics_2d` |
| `sha256:b9005e58949c40858cd4b696727d7532d2302285acdf7e8257a9df3bc217ef86` | the 13 others |

Whether the latest image reproduces the fixtures of the two earlier ones byte for byte:
to confirm. The README says a regenerated case is written byte for byte the same when STL's results
are the same, but no record shows the earlier fixtures regenerated with the latest image. The
three image IDs are left as they are: the three CODEOWNERS sign off knowing this, and it was not
checked by regenerating the fixtures (decision of the maintainer, 1 December 2026).
`tools/stl_parity/Dockerfile` and `tools/stl_parity/requirements/` last changed in #57, which
added the first fixture, and there only in comments of the Dockerfile: the three images come from
the same definition; only the base image and the downloaded packages could differ.

The image is not archived (decision of the maintainer, 1 December 2026). The comparison is
reproducible from `tools/stl_parity/Dockerfile` and the pinned commits of the three STL
environments. A rebuild depends on the availability of the pinned packages.

### How to rerun

From the repository root (`tools/stl_parity/README.md`):

```bash
make parity-image                         # build the image estel-stl-parity
make parity                               # smoke check: STL runs in float64 in every environment
make parity-fixtures                      # maintainers only: rewrite tests/parity/fixtures/
make parity-fixtures CASES=<case>         # one case
```

The comparisons need no container. The parity tests compare ESTEL with the fixtures; the tests of
`tests/spec/` compare the oracle with them:

```bash
ESTEL_TEST_BACKEND=torch ESTEL_TEST_DTYPE=float64 uv run --locked pytest tests/parity tests/spec -n auto --dist loadgroup --tier full -m "not serial"
```

### This measurement

- Date: 1 December 2026.
- Machine: Apple M1 Pro, 32 GB, macOS 26.6.2 (25G83), arm64.
- Versions: ESTEL at commit `a446cb89df333689b817b7ff68503c110928ad9c`; Python 3.11.18,
  NumPy 2.4.6, PyTorch 2.15.0 (from `uv.lock`); backend PyTorch, CPU, float64.
- Method: the command above (596 tests, all passed), with a pytest plugin written for this
  measurement. The plugin wrapped `assert_parity`, `load_fixture` and `full_grid` of
  `tests/parity/_compare.py`, so it measured exactly the arrays the tests compare, and attributed
  each comparison to the fixture array it reads. For the syntheses it also recorded the loss after
  each iteration. The self-tests of `assert_parity` (`tests/parity/test_fixtures.py`) were left
  out. The plugin was not kept, so the figures of section 3 cannot be regenerated from the
  repository as it stands; a new measurement would write a plugin around the same three
  functions.
- Not measured here: the float32 secondary check of transfer document, Part II, §14.3 and the
  experimental JAX backend. The test suite runs both (the fast and the full tiers).

## 3. Results

### The tolerance

Unless the table says otherwise, a comparison is `assert_parity` (transfer document, Part II,
§14.3): same shape, NaN at exactly the same positions, and elsewhere
`|ESTEL − STL| ≤ atol + rtol · |STL|` element by element, with rtol = 1e-10 and
atol = 0.1 · rtol · max|STL| over the array. For `mean`, zero in theory, the scale is the standard
deviation of the data: atol = 0.1 · rtol · sqrt(max(var)).

The numbers below are, over every array of the fixture:

- **abs:** the largest `|ESTEL − STL|` (complex modulus for complex arrays);
- **rel:** the largest `|ESTEL − STL| / |STL|` over the elements with `|STL|` above atol. Its
  largest values come from entries that are zero up to rounding, such as an entry of a flat
  vector;
- **share:** the largest `|ESTEL − STL| / (atol + rtol · |STL|)`, the part of the tolerance used,
  as in `docs/policy/TOLERANCES.md`. A comparison passes while it is at most 1.

### The fixtures

| Case | STL | What it covers | Comparison |
| --- | --- | --- | --- |
| `bump_steerable_kernel_2d` | `master` | 2D bump-steerable kernels, L = 4, K = 5 | `assert_parity` |
| `bump_steerable_kernel_1d` | `2D+1D` | 1D kernels, L = 1 and 2 | `assert_parity` |
| `masks_2d` | `master` | layer masks and reweighting maps, circular and replicate padding, 32 × 32, J = 4; the smoothing kernel | masks and kernel exact; maps `assert_parity` |
| `masks_1d` | `2D+1D` | the same in 1D, N = 128 | as `masks_2d` |
| `plan_2d` | `master` | borders, pixel counts and weights of every mean | exact |
| `plan_1d` | `2D+1D` | the same in 1D | exact |
| `empty_means_2d` | `master` | the NaN coefficients of means with no valid pixel (OP-3) | NaN positions exact |
| `empty_means_1d` | `2D+1D` | the same in 1D | NaN positions exact |
| `scattering_2d` | `master` | statistics without normalisation: periodic, open, masked (open and periodic), standardised, partial `cross_matrix`; 32 × 32, J = 3, and 64 × 64, J = 4 | `assert_parity` |
| `scattering_l2_2d` | `master` | L = 2, 32 × 32, J = 3, periodic and open | `assert_parity` |
| `scattering_rect_2d` | `master` | 32 × 64: periodic at the default J, masked open at J = 3 | `assert_parity` |
| `scattering_1d` | `2D+1D` | N = 128, J = 3 and 4: periodic, open, masked, standardised, partial `cross_matrix`, L = 2 | `assert_parity` |
| `statistics_2d` | `master` | `norm="self"` and `"ref"`, the reference, the five chains of reductions, the two flat vectors; `ref_batch_mean`, a mask, a partial `cross_matrix` | `assert_parity` |
| `statistics_1d` | `2D+1D` | the same in 1D, L = 1 and 2 | `assert_parity` |
| `spectrum_2d` | `master` | the power spectrum: its four estimators, the automatic choice, the bins, 32 × 48 and 48 × 32, J = 2, J_min = 1 with 5 bins, missing pixels per map | `assert_parity`; integer tables exact. ESTEL leaves out `nan_per_map` (OP-98); the oracle compares it |
| `statistics_ps_2d` | `master` | statistics with the spectrum, its reference and the vectors: periodic, open, masked, partial `cross_matrix`, J = 2, J_min, `n_bins` and estimator | `assert_parity` |
| `statistics_default_2d` | `master` | ESTEL's default call (`standardize=True`, the spectrum, default J, L, bins and harmonics, `norm="self"` and `"ref"`): three channels, 32 × 32, open, seeded; two of STL's turbulence maps, 64 × 64, periodic | `assert_parity`; `turbulence` in float64 only |
| `scattering_tensor_prod` | `2D+1D` | statistics without normalisation of ten block layouts: [2D, 1D] (cases A, B, C, F, G), [2D, 1D, 1D] (D), [1D, 2D] (E), [1D, 1D], one 2D block, one 1D block; `lowpass="ST"` and `None`; standardised; partial `cross_matrix` | `assert_parity` |
| `statistics_tensor_prod` | `2D+1D` | case C: `norm="self"` and `"ref"`, `ref_batch_mean`, the reference, the vectors | `assert_parity` |
| `statistics_healpix` | `HealpixUpdate` | full skies `full_8`, `full_16_cross`, `nan_16`: statistics without normalisation, `"self"`, `"ref"`, reductions, vectors, masks; discs `disc_16` and `disc_nan_16`: masks and decimations only (OP-110) | `assert_parity` |
| `operators_healpix` | `HealpixUpdate` | convolution and decimation: dense at `nside` 4; responses to random maps at `nside` 8 and 16, full sky and disc | `assert_parity`; on the discs, the ill-conditioned rows are left out (16 at `nside` 8, 14 at `nside` 16; OP-110) |
| `gradient_tensor_prod` | `2D+1D` | the synthesis loss of case C and its gradient with respect to the field | `assert_parity` |
| `synthesis_2d` | `master` | 20 iterations of L-BFGS, periodic 64 × 64, J = 4, without the spectrum | loss: relative 1e-10 at every iteration, no atol; counts exact; final field `assert_parity` |
| `synthesis_ps_2d` | `master` | the same with the spectrum in the loss; the target's reference | as `synthesis_2d` |
| `synthesis_healpix` | `HealpixUpdate` | 20 iterations, full sky, `nside` 16, J = 3, without the pre-filter and the spectrum (OP-77) | as `synthesis_2d` |

### The differences

"—": the oracle is not compared with this fixture. "exact": the comparison is equality, and it
holds.

| Case | ESTEL abs | ESTEL rel | ESTEL share | Oracle abs | Oracle rel | Oracle share |
| --- | --- | --- | --- | --- | --- | --- |
| `bump_steerable_kernel_2d` | 1.7e-17 | 4.8e-15 | 2.0e-6 | — | — | — |
| `bump_steerable_kernel_1d` | 2.2e-17 | 2.1e-16 | 1.6e-6 | — | — | — |
| `masks_2d` | 4.4e-16 | 3.3e-16 | 3.0e-6 | — | — | — |
| `masks_1d` | 0 | 0 | 0 | — | — | — |
| `plan_2d`, `plan_1d` | exact | | | — | — | — |
| `empty_means_2d`, `empty_means_1d` | exact | | | — | — | — |
| `scattering_2d` | 5.6e-17 | 9.3e-14 | 8.6e-5 | 2.2e-16 | 1.7e-13 | 1.2e-4 |
| `scattering_l2_2d` | 5.6e-17 | 1.1e-14 | 2.6e-5 | 2.2e-16 | 1.6e-14 | 5.9e-5 |
| `scattering_rect_2d` | 5.6e-17 | 4.7e-14 | 4.3e-5 | 1.1e-16 | 4.6e-14 | 4.9e-5 |
| `scattering_1d` | 5.6e-17 | 1.9e-14 | 2.5e-5 | 4.4e-16 | 1.3e-13 | 7.7e-5 |
| `statistics_2d` | 4.8e-16 | 1.8e-12 | 6.3e-5 | 1.1e-15 | 1.6e-11 | 1.2e-4 |
| `statistics_1d` | 1.1e-15 | 5.6e-13 | 4.5e-5 | 1.8e-15 | 3.2e-13 | 5.5e-5 |
| `spectrum_2d` | 7.4e-13 | 7.1e-14 | 4.6e-5 | 6.8e-13 | 7.1e-14 | 4.6e-5 |
| `statistics_ps_2d` | 1.4e-15 | 1.6e-11 | 7.8e-5 | 5.3e-15 | 7.4e-12 | 1.2e-4 |
| `statistics_default_2d` | 2.4e-15 | 7.9e-12 | 3.7e-5 | 1.5e-14 | 1.1e-11 | 1.5e-3 |
| `scattering_tensor_prod` | 1.1e-16 | 7.0e-13 | 5.6e-5 | 2.2e-16 | 1.2e-12 | 1.0e-4 |
| `statistics_tensor_prod` | 1.6e-15 | 2.8e-11 | 4.2e-5 | 1.7e-15 | 7.3e-11 | 7.1e-5 |
| `statistics_healpix` | 2.0e-15 | 3.9e-11 | 9.2e-4 | 1.3e-15 | 2.2e-11 | 7.0e-4 |
| `operators_healpix` | 2.5e-14 | 8.2e-12 | 1.2e-3 | 3.6e-14 | 7.7e-12 | 1.6e-3 |
| `gradient_tensor_prod` | 3.6e-15 | 2.5e-11 | 4.9e-5 | — | — | — |
| `synthesis_2d`, loss | 8.5e-14 | 3.6e-15 | 3.6e-5 | — | — | — |
| `synthesis_2d`, field | 1.3e-14 | 2.1e-12 | 1.1e-4 | — | — | — |
| `synthesis_ps_2d`, loss | 9.1e-13 | 6.6e-15 | 6.6e-5 | — | — | — |
| `synthesis_ps_2d`, field | 1.1e-13 | 1.6e-12 | 1.1e-3 | — | — | — |
| `synthesis_healpix`, loss | 9.9e-14 | 7.5e-13 | 7.5e-3 | — | — | — |
| `synthesis_healpix`, field | 1.4e-12 | 4.5e-10 | 1.2e-2 | — | — | — |

Notes on the largest values:

- `spectrum_2d`: the largest absolute differences are on `bin_norm`, whose values reach 392; the
  share stays 4.6e-5.
- `statistics_default_2d`, oracle: 1.5e-3 of the tolerance on the mean of the standardised
  turbulence map, zero in theory. Its maps have a mean of about 20 against a standard deviation
  of 0.24, and standardisation amplifies float64 rounding by about 83 (`docs/policy/TOLERANCES.md`,
  "The case `statistics_default_2d`").
- `statistics_healpix`, ESTEL: 9.2e-4 of the tolerance on the S3 without normalisation of
  `full_16_cross`, the largest on any statistic.
- `operators_healpix`: the full-sky convolutions at `nside` 16. The oracle builds its own
  HEALPix geometry, independent of the port (transfer document, Part IV, §22, "The HEALPix geometry
  of the oracle").
- Syntheses: the loss of the 2D syntheses departs from STL's by at most 6.6e-15 relative, and
  that of HEALPix by 7.5e-13. The gaps grow with the iterations, as rounding feeds L-BFGS.

### Beyond the float32 tolerance: `turbulence`

The `turbulence` configuration of `statistics_default_2d`, two of STL's turbulence maps, goes
beyond the float32 tolerance of transfer document, Part II, §14.3, the secondary check. Its maps
have a mean of about 20 against a standard deviation of 0.24, and the standardisation amplifies
rounding by about 83. In float32 this leaves about 8.8e-6 on the standardised mean, zero in theory,
against an atol of 1e-6, and puts one S3 of its angular reduction just outside the tolerance. In
float64 it passes (the row of the table above). The maintainer decided on 1 December 2026 to compare
it in float64 only (`tests/parity/test_statistics_default_2d.py`; `docs/policy/TOLERANCES.md`, "The
case `statistics_default_2d`"). As transfer document, Part II, §14.3 asks of a larger difference, it
is documented here, explained, and approved by the CODEOWNERS with this report.

## 4. Coverage

### The matrix (transfer document, Part II, §14.4)

"STL": compared with an STL fixture. "oracle": compared with the oracle only. "no": not
computed, or refused by ESTEL with a clear error. Two blocks of a tensor product are named by
their geometries.

| Option | 1D | 2D | HEALPix | 2D+1D | 2D+1D+1D |
| --- | --- | --- | --- | --- | --- |
| periodic | STL | STL | STL (full sky) | STL | STL (one block periodic) |
| not periodic | STL | STL | discs: operators and masks STL, statistics oracle (OP-110) | STL | STL |
| masks | STL | STL | STL (full sky); statistics of a masked disc oracle | no (OP-41, LF8) | no (OP-41, LF8) |
| cross channels | STL | STL | STL | STL | no |
| `norm="none"` | STL | STL | STL | STL | STL |
| `norm="self"`, `"ref"` | STL | STL | STL | STL (case C only) | no |
| `ref_batch_mean` | STL | STL | STL | STL (case C only) | no |
| `standardize=True` | STL | STL | oracle | STL | no |
| reductions (five chains) | STL | STL | STL | no (OP-44, LF26) | no (OP-44, LF26) |
| flat vectors | STL | STL | STL | STL (case C only) | no |
| spectrum estimators (four) | no (LF10, formerly LF23) | STL | no (LF24) | no (LF10, formerly LF23) | no (LF10, formerly LF23) |
| `lowpass="ST"` and `None` | — | — | — | STL | STL |

A single-block tensor product is compared with STL (`single_2d`, `single_1d` of
`scattering_tensor_prod`), and, in the oracle, with the Cartesian geometry of its block
(`tests/spec/test_tensor_prod.py`, OP-82). [1D, 2D] (case E) and [1D, 1D] are compared with STL
too. ESTEL's default call in 2D is compared with STL (`statistics_default_2d`).

### What STL never computed

These inputs and options have no STL fixture. They are not frozen as references from STL's side
(transfer document, Part IV, §22, row of 30 November 2026, "The reference cases"):

- **L = 1 and L = 3 in 2D.** The 2D fixtures use L = 4, and L = 2 in `scattering_l2_2d`. The 1D
  fixtures use L = 1 and 2; HEALPix and the 2D blocks of tensor products, L = 4.
- **Larger sizes and J.** The largest compared are 64 × 64 with J = 4 in 2D, 32 × 64 at the
  default J, N = 128 with J = 4 in 1D, `nside` 16 with J = 3 on HEALPix, and blocks of at most
  32 × 16 and 32 pixels with J = 3 in tensor products.
- **HEALPix beyond `statistics_healpix`.** No fixture has `nside` above 16, J above 3, or
  `standardize=True`. The partial skies, `disc_16` and `disc_nan_16`, are compared with the
  oracle only (OP-110; `tests/spec/test_scattering_healpix.py`), as are `standardize=True`, a
  `cross_matrix` without the auto statistics of a channel (OP-30), and `norm="ref"` with and
  without `ref_batch_mean`, at `nside` 4.
- **Tensor products.** The normalisation beyond case C (`statistics_tensor_prod` holds case C
  only); [2D, 2D]; an L other than the default in a tensor product.
- **First-order gradients.** Compared with STL for tensor products only
  (`gradient_tensor_prod`). The syntheses of 2D data, of 2D data with the spectrum, and of
  HEALPix data are checked through the loss of their first 20 iterations, which L-BFGS drives
  with the gradient. Where STL's gradient is not finite (OP-60, OP-121), nothing is compared.
  Second order is tested in ESTEL only (transfer document, Part II, §14.3).

## 5. Deliberate departures from STL

### The open points of `docs/maths.md` with status `differs`

| Point | STL | ESTEL | Why | Decided |
| --- | --- | --- | --- | --- |
| OP-4 | `pbc=None` breaks the scattering transform but means periodic for spectra | requires an explicit boolean | one meaning | maths §1.11 |
| OP-8 | the default J can fail on sizes not divisible by 2^(J−1) | rejects the combination at construction, with a clear message | STL gives no value; parity not concerned | maths §1.11; transfer document, Part IV, §22, "OP-3, OP-8" |
| OP-20 | `fft` computes on any size; the band estimators fail on an odd last size | requires even sizes for every estimator, with a clear error | one rule for the four estimators; odd sizes in LF61 | maths §1.11; #148; transfer document, Part IV, §22, "Spectra on odd sizes" |
| OP-25 | `sigma_smooth` has no effect | dropped from the API | dead option | maths §1.11 |
| OP-27 | missing pixels filled with NaN during downsampling, which breaks gradients | masks as weights, same values | finite gradients | maths §1.11; transfer document, Part IV, §22, "OP-26, OP-27" |
| OP-30 | normalised cross statistics of a channel without a diagonal entry in `cross_matrix` are NaN, with a warning | `norm="self"` and `"ref"` raise before computing, naming the channels; `norm="none"` computes | no normalisation scale exists; LF79 may compute it | maths §1.11; transfer document, Part IV, §22, row OP-30 (29 November 2026) |
| OP-31 | builds its wavelet kernels at torch's default dtype, float32 unless changed | builds them in float64 | full float64 precision; the harness sets STL's default dtype to float64 | maths §1.11; transfer document, Part II, §14.2 |
| OP-35 | computes S3 on the layer-2 mask alone; for some masked 1D data its S3 is NaN | uses the union of the two masks, as the formula defines | both agree wherever STL gives a value | maths §1.11 |
| OP-60 | with missing data and J ≥ 2, the gradient is NaN at every valid pixel (`replace_nan_value=NaN`) | finite gradient, masks as weights | values unchanged; compared with STL run with `replace_nan_value=None` | maths §1.11 (T2.16) |
| OP-93 | every 2D scattering operator with J = 1 fails, since it always builds a spectrum operator | builds the spectrum only when it computes it; accepts J = 1 with `compute_PS=False`; a clear error when `compute_PS=True` and J < 2 + J_min | STL gives no value; parity not concerned | maths §1.11; #148 |
| OP-94 | default channel pairs of the spectrum: every pair inside the scattering operator, auto only in the spectrum operator alone | `cross_matrix=None` means every pair c₁ ≤ c₂, statistics and spectrum alike | one default; the parity cases pass the matrix explicitly | maths §1.11; #148 |
| OP-98 | missing pixels of the spectrum read from each map's NaN, per batch element and channel | one static mask for every map; a forced `fft` or `pbc_mask` with missing pixels raises at construction | static masks (OP-26); per-map masks in LF54 | maths §1.11; PR #161 |
| OP-120 | `standardize=False` by default | `standardize=True` by default; STL's values with `standardize=False` | statistics independent of the mean and scale of the field | maths §1.11; transfer document, Part IV, §22, "One operator for every normalisation" (25 November 2026) |
| OP-121 | gradient through a `store_ref` reference is non-finite at every pixel from J ≥ 2 (0 · NaN on its full grids) | finite gradient: the compact layout holds no structural coefficient | checked against finite differences | maths §1.11; transfer document, Part IV, §22, row P2B-11 (29 November 2026) |
| OP-41 | missing data in tensor products fail in the first block's operator | a clear error at construction | data with missing values in LF8 | maths §3.10; transfer document, Part IV, §22, Q12 |
| OP-44 | reductions on tensor-product statistics raise after the computation, or return a transform across blocks without error | a clear error before the computation | reductions redefined in LF26 | maths §3.10; transfer document, Part IV, §22, Q12 |
| OP-80 | an operator built without NaN, applied to data with a NaN, returns NaN everywhere; the spectrum raises | `NotImplementedError` at construction from data with a NaN; applied to such data, NaN everywhere, as STL | as OP-41; LF8 | maths §3.10; decision on #23 (23 November 2026) |
| OP-83 | a block under 8 pixels fails with an `IndexError`; a list J holding `None` is modified in place; an integer J or L raises an unrelated error | validates the arguments at construction, with clear errors; the caller's objects unchanged | clear errors, no side effects | maths §3.10 |
| OP-45 | pixel centres on the WGS84 ellipsoid by default (convolutions change by 2 to 4 % rms) | the sphere only; the harness runs STL with `ellipsoid="sphere"` | the ported code supports the sphere only; an ellipsoid in LF43 | maths §4.6; transfer document, Part IV, §22, Q7 |
| OP-46 | healpix-analyse casts the kernel through float32 and caches float32 weights (S3 and S4 change by up to 2.5e-7) | kernel and tables in float64, cast to the data's dtype | as OP-31; the harness disables the cache and keeps the kernel in float64 | maths §4.6; transfer document, Part IV, §22, T5.1 (24 November 2026) |
| OP-90 | `cell_ids` out of order give permuted values, without error | requires strictly increasing `cell_ids`, with a clear error | silent wrong values | maths §4.6; transfer document, Part IV, §22, T5.5 |
| OP-91 | a partial sky of 12 n² pixels without `nside` is taken for a full sky | infers `depth` on a full sky only, requires it with `cell_ids` | no silent misreading | maths §4.6; transfer document, Part IV, §22, T5.5 |
| OP-102 | with `replace_nan_value=NaN`, a valid pixel that reads an invalid one with a rounding-size weight gets NaN | masks as weights, finite values; the fixtures run STL with `replace_nan_value=None` | as OP-60 | maths §4.6; #163, #164 |
| OP-110 | on a partial sky, points on a pixel longitude or a ring are decided by rounding | a neighbour of weight below 10⁻¹² is absent; parity leaves out the ill-conditioned rows, and partial-sky statistics are compared with the oracle only | STL's values there are set by rounding; the edge in LF67 | maths §4.6; #165 |
| OP-111 | `cell_ids` covering the whole sphere are taken as a full sky | refused, with a message to omit `cell_ids` | a full sky has one way to be said; no value changes | maths §4.6; #166 |
| OP-55 | global seed, default seed 26 | an explicit key, no default seed | functional randomness | maths §5.9 |
| OP-70 | a synthesis from statistics modifies the caller's statistics in place | leaves its inputs unchanged; the first synthesis is reproduced | functional | maths §5.9; transfer document, Part IV, §22, Q31 |
| OP-76 | `synthesize_from_stats` builds the running operator with the default L and wavelet, and the spectrum without J_min | takes every setting from the statistics, J_min included | STL fails or synthesises another target | maths §5.9; transfer document, Part IV, §22, Q31 |
| OP-77 | HEALPix syntheses band-limit through a spherical-harmonic transform and put the angular spectrum in the loss | full-sky syntheses without the pre-filter and the spectrum; compared with STL run with `prefilter_Nyquist=False`, `compute_PS=False` | no spherical-harmonic transform in 1.0.0 (LF24) | maths §5.9; transfer document, Part IV, §22, T5.8 |
| OP-99 | the start of a HEALPix synthesis from maps depends on the convolutions built after the seed | an explicit key; the comparison starts from STL's stored start | as OP-55 | maths §5.9; transfer document, Part IV, §22, T5.2; #164 |
| OP-100 | `synthesize_from_stats` with `mean_field=True` fails on statistics computed with `standardize=False` | de-standardises only statistics computed with `standardize=True`; otherwise returns the field in the units of the statistics | STL fails; a recorded exception to transfer document, Part II, §9.2 | maths §5.9; transfer document, Part IV, §22, T5.2; #163 |
| OP-101 | `running_shape` fails on HEALPix | kept for 2D fields, refused on HEALPix with a clear error | STL has no HEALPix synthesis at another depth | maths §5.9; transfer document, Part IV, §22, T5.2; #163 |

### Decision rows that depart from STL, not covered above

| Decision | STL | ESTEL | Why | Decided |
| --- | --- | --- | --- | --- |
| Default dtype | float64 on CPU (`STL_main.torch_backend`) | float32 by default, float64 on request | transfer document, Part IV, §22, "Selection" | 4–6 November 2026 |
| Periodic syntheses only | non-periodic and masked syntheses | a target with missing values or `pbc=False` raises a clear error | their choices are to be reconsidered (LF47; OP-52, OP-53, OP-56) | transfer document, Part IV, §22, 17 November 2026; #99 |
| Spectra outside 2D data | 1D and tensor-product spectra (`2D+1D`), HEALPix spectra (`HealpixUpdate`) | `compute_PS=True` raises on any geometry but 2D | outside 1.0.0 (LF10, formerly LF23; LF24) | transfer document, Part IV, §22, C22 and T5.6 |
| The spectrum operator alone | `get_CS_op`, with its own J | removed: the spectrum comes with the scattering statistics, at the operator's J | a spectrum without the statistics is not a use of ESTEL | transfer document, Part IV, §22, rows of 26 November 2026; T4.6 |
| A spectrum border covering the image (P4-06) | divides 0 by 0 | `pbc_mask` and `pbc_nan_mask` raise at construction when 2 β_b ≥ min(N₁, N₂) | STL gives no value | transfer document, Part IV, §22, P4-06 (29 November 2026); #236 |

### Not transferred

What STL has and ESTEL does not transfer is listed in reference, Appendix B.3. The decision rows of
transfer document, Part IV, §22 behind it:

- Fourier-space wavelets (`STL_2D_FFT_Torch`): obsolete (4–6 November 2026; OP-23).
- The Sihao variant (`has_fewer_convolutions`, `SC`) and WPH: only vanilla ScatCov
  (4–6 November 2026).
- Morlet wavelets: bump-steerable only (row OP-24, 12–13 November 2026; LF22).
- The public wavelet operator `get_wavelet_op()`: internal (16 November 2026, "Wavelet operator,
  internal").
- The Python pyramid and patch classes of `HealpixUpdate` (21 November 2026; LF3).
- The options of `HealpixUpdate` carried by `wavelet_op_kwargs`, `power_spectrum_method`, the
  pyramid engine and the patch syntheses (T5.2, 24 November 2026).
- The legacy bins of the spectrum (OP-95, decision on #148), `largest_crop` and the smooth border
  mask, and the per-call overrides of the spectrum's options (decisions on #148).

## 6. Points reproduced but questionable

ESTEL reproduces these in 1.0.0, and a card of the register takes them up later
(`docs/register/`):

- OP-5: `iso` and `angular_fourier` keep imaginary parts that are not rotation invariant (LF32).
- OP-6: the radial binning of the spectrum is not isotropic on rectangular images (LF49).
- OP-7: `nan_mask` leaks the filled mean near mask edges (LF78).
- OP-9: the width factor 2.5 is tuned for L = 4 only (LF50).
- OP-10: kernels cropped to 5 × 5, not renormalised (LF51).
- OP-11: `var` and the "covariances" are non-centred second moments (LF33).
- OP-12: the NaN threshold and its ties, decided by the last bit of the smoothing kernel (LF52).
- OP-14: S1 and S2 store c₁ ≤ c₂, S3 and S4 both orders; conjugate duplicates (LF20).
- OP-16: the cross-channel S1, with ε = 10⁻⁸ (LF28).
- OP-19: only the real part of cross-spectra is kept (LF53).
- OP-21: the spectrum border at 60 % of the point-spread energy (LF7).
- OP-22: orientations θ_ℓ = πℓ/L + π/2 (LF80).
- OP-26: one 2D mask shared by every map (LF54).
- OP-28: the 1D wavelet is centred on the Nyquist frequency (LF22).
- OP-29: a 2D array given as 1D data is read as `(Nc, N)` (LF55).
- OP-32: the energy partition of the kernels is only close to 1 (LF22).
- OP-34: a block's low-pass filter is dropped when its size is not divisible by 2^(J_a) (LF6).
- OP-36: raw second moments, not covariances (LF33).
- OP-37: the real flattening drops the imaginary part of cross-channel S1, S2 and PS (LF53).
- OP-40: with L = 2 in 1D, `iso` averages a coefficient with its conjugate counterpart (LF32).
- OP-42: tensor-product statistics are centred only at the low-pass scale of every block (LF33).
- OP-43: no S3 or S4 involves a low-pass filter (LF6).
- OP-48: the HEALPix wavelet is not the 2D one (LF22).
- OP-51: weights 3.5 and 3.5² of S3 and S4 in the synthesis loss (LF56).
- OP-61: a reduced border biases the coarsest non-periodic means (LF57).
- OP-71: from statistics with `mean_field=True` the loss is divided by Nb, from maps it is not
  (LF58).
- OP-72: the standardisation differs between the two synthesis entries (LF58).
- OP-73: the running field of a synthesis is never standardised (LF59).
- OP-81: a block taken at its low-pass scale has a border of 0 (LF6, LF33, LF60).
- OP-96: the border of the non-periodic spectrum (LF7).

With the status `later` or `open`:

- OP-50: no border on a partial HEALPix sky; reproduced (LF67).
- OP-52: syntheses use the default J minus 1 on non-periodic fields; out of 1.0.0, which
  synthesises periodic fields only (LF47).
- OP-53: missing pixels of the running field set to 10¹⁰; out of 1.0.0 (LF47).
- OP-56: the default `prefilter_Nyquist` fails when an initial field is given; out of 1.0.0
  (LF47).
- OP-62: the border and size formulas take a scale for its level, exact while d = j (LF41).
- OP-75: when the channel axis of a synthesis result is removed (LF58).
- OP-97: sizes as general as possible for every statistic (LF61).

Reproduced and deferred to step 2 without a card of their own: OP-2 (the even smoothing kernel's
possible half-pixel shift), OP-49 (the HEALPix decimation is a Gaussian, not the Cartesian
smoothing kernel; reference, §10.7.10), OP-58 (2D kernels not rotations of each other; reference,
§10.7.10) and OP-59 (the smoothing table sums to 1.00000004).

## 7. Findings of the final review deferred to step 2

The final review of step 1 put its decisions in transfer document, Part IV, §22
through PRs #238 and #249 (rows of 29 November 2026). Those that leave work for step 2:

- P0-01: the DCO sign-off is not checked in CI (W8, at the latest at the end of step 2); nightly
  mutation testing never ran, replaced by a one-off study (W9).
- P0-02: the rules of the repository do not enforce a code owner's approval until at least the
  end of step 2a (W11).
- P0-05: whether a new geometry is a major or a minor version, settled among the first tasks of
  step 2 (LF81).
- ORCH-08: the AI review that never ran; an AI review in CI (W10).
- P2A-12: OP-7's better estimator had no card (LF78).
- P1-03: the gain of #230 decomposed; no step-1 fix (transfer document, Part III, §19.14; LF82).
- OP-30: computing the missing auto statistics for the reference (LF79).
- OP-22: orientations in [0, π) (LF80).

## 8. From parity to references

The reference values of 1.0.0 are computed by the oracle, in float64, on the inputs of the STL
parity cases that produce statistics (transfer document, Part IV, §22, row of 30 November 2026, "The
reference cases"; task T8.1). The partial skies of HEALPix are left out (OP-110). The case
`statistics_default_2d` brings ESTEL's default path and two of STL's turbulence maps
(`data/test/Turb_6.npy`; row "The public data of the references"). The files are in
`tests/reference/`. The comparisons of the oracle with STL in this report check the oracle itself
(reference, Appendix B.5, point 2). The tolerances of the references were calibrated by the rule of
`docs/policy/TOLERANCES.md`, on CPU (Apple silicon and CI) and on one GPU, an NVIDIA A100 with
PyTorch, where every reference test passed (#301; JAX was not measured on a GPU). The references
are frozen with the 1.0.0 tag, at `STATISTICS_REFERENCE = 0`: the counter names them, and its
first bump comes with the first change of a value after 1.0.0 (decision of the maintainer,
3 December 2026; `src/estel/_reference.py`; `docs/policy/VERSIONING.md`).

## 9. Sign-off

Each CODEOWNER signs off with an approving review of the pull request that adds this report
(#285), or with a comment on it that says so: GitHub does not let the author of a pull request
approve it.

| CODEOWNER | GitHub |
| --- | --- |
| Erwan Allys | `Eralys` |
| Jean-Marc Delouis | `jmdelouis` |
| Pablo Richard | `pablo-richard` |
