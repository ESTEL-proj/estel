# Changelog

The release notes of ESTEL: one entry per released version, the newest first. The release
workflow (`.github/workflows/release.yml`) takes the text of the tagged version's entry, word for
word, as the text of its GitHub Release.

An entry is the heading `## ESTEL <version> (<YYYY-MM-DD>)`, the one `towncrier build` writes,
then a line with the two reference counters the version ships, the values of
`STATISTICS_REFERENCE` and `SYNTHESIS_REFERENCE` in `src/estel/_reference.py`, then the notes:

```markdown
## ESTEL 1.0.0 (2026-12-15)

Reference counters: statistics 0, synthesis 0

The notes, in Markdown, with headings of level 3 (`###`) and below.
```

The GitHub Release takes everything below the heading, up to the next entry. `make check` runs
`tools/check_changelog.py`, which checks the form of every entry, its counters line included
(`towncrier build` does not write it), but never compares the counters with
`src/estel/_reference.py`: a later bump of a counter leaves the released entries as they are. On a
tag `v<version>`, the release workflow checks that the entry exists with the counters of
`src/estel/_reference.py`, before anything is published; the release PR can run the same check by
hand, `python tools/check_changelog.py --release <version>`. This header has no level-2 heading; the
entries go below the next line.

<!-- towncrier release notes start -->

## ESTEL 1.0.0 (2026-12-03)

Reference counters: statistics 0, synthesis 0

ESTEL 1.0.0 is the first release of ESTEL, the successor of STL. It computes the same
scattering-transform statistics as STL, checked against STL wherever STL computes them and
against an independent NumPy oracle, and its reference values are frozen.

### What it computes

- **Geometries:** 1D and 2D grids (`Data1D`, `Data2D`), the HEALPix sphere, full or partial sky
  (`DataHealpix`), and tensor products of 1D and 2D blocks (`DataTensorProd`). Batches, several
  channels with their cross statistics, and static masks of missing values, except in tensor
  products.
- **Statistics:** `mean`, `var`, the scattering statistics `S1` to `S4`, and on 2D data the power
  spectrum, with four estimators and an automatic choice. Normalisation by the data's own
  statistics or by a reference; isotropic, angular-Fourier and scale-cosine reductions, except on
  tensor products; flat vectors; saving and loading.
- **Synthesis:** fields whose statistics match target maps or target statistics, for periodic 2D
  fields and the full HEALPix sky, with L-BFGS and checkpoints, on the PyTorch backend.
- **Differentiation:** first and second order, through PyTorch's autograd.

### Backends and devices

- **PyTorch,** on the CPU and on NVIDIA GPUs, in float32 by default and float64 on request. On
  CUDA, float32 is IEEE float32: ESTEL switches TF32 off once per process, with a warning that
  says how to switch it back on.
- **On a GPU,** the reference tests pass on an NVIDIA A100 with their own tolerances. CI runs on
  the CPU only.
- **JAX** is an experimental backend for the statistics: tested on every pull request, not
  covered by the guarantees of 1.0.0, and not measured on a GPU. Syntheses run on PyTorch only.

### Parity with STL and the reference values

- **Parity.** Every comparison with STL passes in float64. The parity report,
  [`docs/validation/stl_parity.md`](https://github.com/ESTEL-proj/estel/blob/v1.0.0/docs/validation/stl_parity.md),
  is signed off by the three CODEOWNERS; one case is compared in float64 only, and a few cases,
  partial HEALPix skies among them, with the oracle only.
- **Departures.** ESTEL departs from STL where a decision says so, as the report lists: for
  example, float32 is the default, where STL computes in float64 on the CPU; missing values are
  weights, with finite gradients; and `standardize=True` is the default.
- **Reference values.** They are frozen with this release, at `STATISTICS_REFERENCE = 0`. Within
  one value of the counter, statistics and test results are unchanged up to the tolerances of
  `tests/tolerances.toml`.

### Compatibility

- **Requirements:** Python 3.11 or later, NumPy 2.0 or later, PyTorch 2.6 or later (below 3), and
  array-api-compat 1.12 or later, since 1.11 gives wrong gradients with PyTorch 2.6 to 2.11; JAX
  0.5 or later for the experimental backend (`pip install "estel[jax]"`).
- **Files** saved by versions before 1.0.0 are not supported: the schema of `estel.io` starts
  again at version 1, and files of schema versions 2 to 10 are refused.
- **The public API** is the list of `api/manifest.json`. Removing or changing a name is a major
  version; during step 2, changes of defaults ship in 1.x minor versions, until 2.0.0.
- **Statistics values** may change in a 1.x release, as step 2 corrects the mathematics. Each
  change bumps `STATISTICS_REFERENCE`, which every file saved by `STStatistics.save` records:
  record it with your results.

### Documentation and performance

- **Documentation:** [estel.readthedocs.io](https://estel.readthedocs.io/en/stable/): install,
  quickstart, an example for every geometry, GPUs, the code structure, the mathematics, the API,
  and the ESTEL reference document, which, with the mathematics, is the specification of ESTEL.
- **Performance:** the figures of the current version are on the
  [Performance](https://estel.readthedocs.io/en/stable/performance.html) page, and indicative
  figures on an NVIDIA A100 on the [GPUs](https://estel.readthedocs.io/en/stable/gpu.html) page.
- **Questions and problems:** [the issues](https://github.com/ESTEL-proj/estel/issues).

### What comes next

The [roadmap](https://estel.readthedocs.io/en/stable/roadmap.html). Step 2a corrects the
mathematics: centred covariances, the low-pass filter in every family, the canonical set of
coefficients, and complete reductions. These change statistics values in 1.x releases, each with
a bump of `STATISTICS_REFERENCE`. Step 2b brings the advanced optimisations, the Rust engine among
them, and ends with 2.0.0. Other entries of the roadmap include JAX as a stable backend, MPI, the
power spectrum in every geometry, masks in tensor products, and syntheses of non-periodic and
masked fields.
