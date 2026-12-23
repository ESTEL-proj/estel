<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## Appendix B — Provenance and references

ESTEL 1.0.0 is the transfer of STL, the scattering-transform library of the STL-Proj organisation, into a new library, with a new architecture. Its statistics are STL's within the parity tolerance, except the deliberate departures that the parity report records (B.4). Step 1 took STL's code from three frozen commits of its repository, STL-Dev, and compared ESTEL's values with STL's. The statistics of partial HEALPix skies were compared with the oracle only (`docs/maths.md`, OP-110). STL-Dev-MPI, the Rust, MPI and CUDA port of STL's HEALPix engine, enters ESTEL in step 2b ([§10.4](10_later_developments.md#104-the-rust-engine)). This appendix is the only place of the reference that names STL, STL-Dev and STL-Dev-MPI. The full record of the transfer is the transfer document, [`docs/transfer/`](../transfer/README.md), archived in place at 1.0.0; [MAPPING.md](MAPPING.md) gives, for each of its headings, where it moved.

### B.1 Sources and frozen commits

| Source | Version | What ESTEL takes | What it does not take |
| --- | --- | --- | --- |
| STL-Dev `master` | `8eaf769` (v1.6.0), frozen | 2D kernel classes; the unified 2D cross-spectrum operator, with its four estimators (`fft`, `pbc_mask`, `nan_mask`, `pbc_nan_mask`) and their automatic selection; ST operator and statistics | the Fourier-space class; legacy modules |
| STL-Dev `2D+1D` | `8f51143`, frozen | dimension-generic Cartesian kernel code; the 1D class; tensor products of 1D and 2D blocks with multi-index scales; low-pass φ and box term in tensor products; Gaussian start | its cross-spectrum refactor, with the 1D and tensor-product spectra: later, in [LF10](../register/LF10.md) (formerly LF23) |
| STL-Dev `HealpixUpdate` | `90eb1a9`, frozen | the HEALPix kernel class: gauge-equivariant convolution and downsampling, ported into ESTEL (B.2) | its spherical-harmonic spectra: later (LF24); the Python pyramid engine (`PyramidScattering`, `PatchScattering`, `LocalScattering`, `AdjointOps`), superseded by STL-Dev-MPI ([§10.4](10_later_developments.md#104-the-rust-engine)) |
| STL-Dev-MPI | `6f0f870` | no code in 1.0.0. Its exact HEALPix formulas document `docs/maths.md`. Its fixtures are to give an independent check of the Rust engine in step 2b ([§10.4.2](10_later_developments.md#1042-integration-rules)); no test uses them in 1.0.0 | the Rust engine, which moves into the ESTEL repository in step 2b ([§10.4](10_later_developments.md#104-the-rust-engine)) |
| STOC deliverable 1 | 30 October 2026 | the description of tensor products, low-pass filters, missing values and non-periodic domains; the test cases | its candidate features (§5 of the deliverable): step 2 |
| GRID4EARTH review rules | `d38b775` | the review rubric, adapted in §8.3 | rules specific to healpix-geo |
| healpix-analyse | `aac5e26` (v2026.10.2, its latest pushed version) | no runtime code: the parts STL uses are ported into ESTEL (B.2). The package is pinned in the parity container only (B.4), never a dependency of ESTEL | everything else |

The full commits are `8eaf7691d55f3c3441cde9b95f1f80eb17aa8014` (`master`), `8f51143c5f8ebc259328830f246894d7031acae5` (`2D+1D`) and `90eb1a954e71abb7af621b10e70b0456e8a86b4e` (`HealpixUpdate`), as `tools/stl_parity/Dockerfile` checks them and `tests/parity/fixtures/MANIFEST.json` records them, fixture by fixture.

- STL-Dev: [github.com/STL-Proj/STL-Dev](https://github.com/STL-Proj/STL-Dev), branches [`master`](https://github.com/STL-Proj/STL-Dev/tree/master), [`2D+1D`](https://github.com/STL-Proj/STL-Dev/tree/2D%2B1D) and [`HealpixUpdate`](https://github.com/STL-Proj/STL-Dev/tree/HealpixUpdate).
- STL-Dev-MPI, commit `6f0f870`, private repository (access on request to its author).
- STOC deliverable 1, *Development of the code* (block approach), 30 October 2026.
- ESTEL: proposal for integrating the Rust engines of STL-Dev-MPI (private document, available on request), 5 November 2026. §10.4 condenses it, with the decisions taken on it.
- GRID4EARTH review rules: [github.com/GRID4EARTH/review-rules](https://github.com/GRID4EARTH/review-rules).
- healpix-analyse: [pypi.org/project/healpix-analyse](https://pypi.org/project/healpix-analyse/).

**The Rust code.** STL-Dev-MPI is the Rust, MPI and CUDA port of the block-wise pyramid engine of `HealpixUpdate`. It matches STL-Dev to 1e-10, and 1, 2 and 4 ranks agree to 1e-15. It has about 31,000 lines of Rust, under the MIT licence. Its crates `stl-core`, `stl-gpu` and `stl-mpi` become `rust/estel-core`, `rust/estel-gpu` and `rust/estel-mpi`; its C ABI, `stl-bridge`, is replaced by a PyO3 binding, `rust/estel-py`; its applications (`stl-cli`, the ensemble driver, the diffusion model, the paper) stay out ([§10.4.1](10_later_developments.md#1041-what-the-rust-code-is)). The timings of §10.4 come from STL-Dev-MPI: those at `nside` 128 from its README (STL-Dev autograd against STL-Dev-MPI, one A100), the scaling of [§10.4.3](10_later_developments.md#1043-mpi) from its `text/figures/scaling.txt`.

**The exact formulas.** `docs/maths.md` is written in the style of the exact formulas of the `CLAUDE.md` of STL-Dev-MPI (§4.1). Its HEALPix definitions, M-WAV-HEALPIX, follow §3 of that file, whose definitions give the same numbers as STL's PyTorch code (§4.3).

**The spectrum timings.** The timings of the HEALPix spectra in [§10.4.4](10_later_developments.md#1044-healpix-spectra-in-rust) (one map, `nside` 256, `lmax = 511`) were measured with the Rust code of STL-Dev-MPI, beside healpy, and are reported in its `docs/spectrum.md`, §5.

The 2D spectrum estimators of 1.0.0 are those of STL-Dev `master` v1.6.0.

### B.2 Code ported, and its licence

- **From STL.** ESTEL 1.0.0 ports STL's code from the three commits of B.1, function by function, into its own architecture (transfer document, Part II, §12): the kernels of the 1D, 2D and HEALPix geometries, the scattering loop, the statistics and their normalisations and reductions, the 2D spectrum estimators, and the syntheses. The bump-steerable bank (`bump_steerable_bank`) of STL's Fourier-space class is ported to build ESTEL's real-space kernels (B.3).
- **The HEALPix tables.** STL's HEALPix path calls healpix-analyse (`HealPixConv`, `HealPixDown`, `HEALPixSHT`), a young package with no stated API stability and heavy unrelated dependencies. Following the porting rule of §1.6, of which it is the first case, ESTEL ports what it needs instead ([§9.1](09_version_1.md#91-scope)). The rotations of the gauge `"cosmo"`, the stencil and its binding on a partial sky, and the decimation are ported from `TorchGeometry` of STL `HealpixUpdate` `90eb1a9`, which reproduces in vectorised code the tables of healpix-analyse `aac5e26` on the sphere; the search of the candidate fine pixels of the decimation is ESTEL's own (`wavelets/_tables_healpix.py`). They are built in NumPy with the plan and applied with `gather_weighted` and `segment_sum`, so they run on every backend. No spherical-harmonic transform is ported (LF24).
- **Rewritten, not ported.** `TorchGeometry` (`STL_main/TorchGeometry.py` of STL `HealpixUpdate` `90eb1a9`) and healpix-analyse transcribe the bilinear interpolation of HEALPix C++ (`healpix_base.cc`, GPL-2). ESTEL does not port it. The NESTED and RING pixel numbering and the pixel centres are written from the published HEALPix formulas (Górski et al. 2005), and the bilinear interpolation from its definition in `docs/maths.md` (M-CONV-HEALPIX, step 3), in `wavelets/_pixels_healpix.py`, by an author who had read neither HEALPix C++ nor a port of it; healpy checks them in the tests only (T5.1, #26, #173; risk F23, closed in §11.2).
- **Licence.** The code ported from STL is released under Apache-2.0 by its authors, who are ESTEL's, within ESTEL; `NOTICE` names ESTEL's authors only (transfer document, Part IV, §22, row of 30 November 2026, "The licence of the code ported from STL"). The Rust code of STL-Dev-MPI, under MIT in its repository, gets its licence in ESTEL when it enters ESTEL ([§10.4](10_later_developments.md#104-the-rust-engine)).

### B.3 What was not carried over

| STL code | Why | What replaces it |
| --- | --- | --- |
| `STL_2D_FFT_Torch` (Fourier-space wavelets) | obsolete in ESTEL | real-space kernels; its `bump_steerable_bank` is ported to build them (`docs/maths.md`, OP-23) |
| The `has_fewer_convolutions` path and the `SC` switch | only vanilla ScatCov (STL's word) is kept; also removed from the Rust engine's bridge | — |
| The dead modules `StlData`, `DataType1`, `DataType2`, `WaveletTransform`, `cs_op.py`, `LossOptim` | unused or broken | — |
| `inplace=` arguments | incompatible with JAX and second-order differentiation | functional updates (`with_array`) |
| `mean`, `cov`, `standardize` duplicated in each wavelet operator | duplication | one implementation in the mother class `Data` |
| Dynamic class creation in the tensor-product class (`self.__class__ = …`) | opaque to readers and tools | composition: a tensor-product object holds one array and the geometry of each block |
| Exact class-name checks (`type(data).__name__ != …`, three places) | break subclasses | `isinstance` or declared capabilities |
| The mutable `conv_history` list on data objects | hidden state | crop widths in the static plan |
| The Python pyramid engine of `HealpixUpdate` (`PyramidScattering`, `PatchScattering`, `LocalScattering`, `AdjointOps`): the methods `build_plan`, `apply_pyramid`, `vjp_pyramid`, `loss_and_grad_pyramid`, `apply_patched`, `vjp_patched`, `loss_and_grad_patched`, `apply_local`, `vjp_local` and `loss_and_grad_local` of `ST_Operator`, the methods `apply_level`, `adjoint_level` and `downsample_adjoint` of the HEALPix wavelet operator, and its option `pyramid_pixel_batch_size` | superseded by its validated Rust port; `ST_Operator.apply` stays the reference (`docs/maths.md` §4, T5.2; decision on #163) | the Rust engine ([§10.4](10_later_developments.md#104-the-rust-engine)) |
| The patch syntheses of `HealpixUpdate`, `synthesize_healpix_from_patches` and `_synthesize_healpix_from_local_patches` | experiments on memory: the first assembles the gradient of the same loss block by block, with Adam or SGD; the second optimises an average of local losses, another objective (decision on #163) | the syntheses of 1.0.0 (transfer document, Part II, §12.9); the memory work of T5.7, then the Rust engine ([§10.4](10_later_developments.md#104-the-rust-engine)) |
| The runtime dependency on healpix-analyse | young research code with heavy dependencies (§1.6) | the ported HEALPix convolution and downsampling (B.2) |
| `wavelet_op_kwargs` of `ST_Operator`, and the options of STL's HEALPix wavelet operator it carries: the gauge `"phi"`, the ellipsoids other than the sphere and healpix-analyse's cache of tables (`gauge_type`, `ellipsoid`, `conv_cache_dir`), the NaN-aware statistics (`nan_aware_stats`), the options of the decimation (`down_kwargs`: `radius_deg`, `sigma_deg`, `weight_norm`), and the width of the same-resolution smoothing (`sigma_smooth`, with `apply_smooth`, which the scattering loop does not call) | ESTEL's internal `WaveletOperator` takes no open options (transfer document, Part II, §12.5); ESTEL's API has no gauge, and keeps STL's default, `"cosmo"`; ESTEL computes on the sphere (`docs/maths.md`, OP-45); the cache stores weights in float32, which changes S3 and S4 (OP-46); one way to handle missing data, masks as weights (M-MASK-HEALPIX); the decimation is that of M-DOWN-HEALPIX, fixed (OP-49) (decision on #163) | the gauge `"cosmo"` on the sphere, with the tables built in the plan (B.2; transfer document, Part IV, §22, rows of 24 November 2026); the masks of M-MASK-HEALPIX |
| The 1D and tensor-product spectra of `2D+1D`; the HEALPix spectra of `HealpixUpdate`, with the option `power_spectrum_method` of its `ST_Operator` (the bin windows of the angular spectrum; decision on #163) | outside the scope of 1.0.0 (transfer document, Part IV, §22, C22) | later: [LF10](../register/LF10.md) (formerly LF23), LF24 |
| Morlet wavelets (`WType="Morlet"`) of the 2D kernel class | only bump-steerable wavelets are transferred; a general optimisation of the wavelets comes later, and may or may not include them | bump-steerable wavelets; LF22 (`docs/maths.md`, OP-24) |
| The public wavelet operator (`data.get_wavelet_op()`) | ESTEL computes scattering statistics; the wavelet operator is internal (transfer document, Part IV, §22, "Wavelet operator, internal") | `STOperator`, which uses the internal `WaveletOperator` (§2.3) |
| The `"legacy"` bins of the 2D spectrum (`binning_type="legacy"`, `_build_legacy_bin_masks`) | not reached from `ST_Operator`; they need a numerical quadrature (SciPy), and leave bins empty, with NaN coefficients, when J is large or `Jmin` > 0 (`docs/maths.md`, OP-95; decision on #148) | the log-Gaussian bins (`_bins.py`, `log_gaussian_bins_cartesian`) |
| `largest_crop` and the `"smooth"` border mask of the non-periodic 2D spectrum (`get_crop_border_size_method`, `pbc_mask_type`) | not reached from `ST_Operator`; the non-periodic estimator is redesigned later (LF7; decision on #148) | `flexible_crop` with the hard mask, the defaults of STL |
| The per-call overrides of the spectrum's `apply` (`spectrum_method`, `get_crop_border_size_method`, `pbc_mask_type`) and of `ST_Operator.apply` (`compute_PS`, `PS_ref_sqrt_chan_diag`); the `PS_ref_sqrt_chan_diag` of the `ST_Operator` constructor | every option is set at construction (§2.3, rule A6; decision on #148) | the options of `STOperator`; a reference through `apply(data, ref=…)` |
| STL's spectrum operator alone (`get_CS_op`, `CS_operator_2D_Kernel_Torch`), with its own J | ESTEL computes scattering statistics, and the power spectrum with them, not alone; the J of the operator sets the scales of the statistics and the band of the spectrum, as in STL's `ST_Operator` (transfer document, Part IV, §22, rows of 26 November 2026; `docs/maths.md` §1.9, "Range") | `STOperator(data, J, compute_PS=True)`, whose spectrum takes the operator's J, and `select("PS")` |
| `build_pbc_mask` and `plot_cross_spectrum` as methods of the spectrum operator | the mask is internal to the plan; plotting is not the operator's job (decision on #148) | the plan; plotting comes with LF11, in step 2a (transfer document, Part IV, §22, row of 27 November 2026, T6.2) |

WPH coefficients were declared in STL but never implemented; they are out of the scope of ESTEL.

The rules of §2.3 and §2.4 replace these patterns of STL:

- **One entry point per object.** `estel.STOperator(data, ...)` replaces STL's `data.get_ST_op()`; STL's `data.get_wavelet_op()` has no public counterpart.
- **Class names in PEP 8.** STL's `ST_Operator` and `ST_Statistics` become `STOperator` and `STStatistics`, and STL's tensor-product operator becomes `STOperatorTensorProd`. The method `apply` keeps STL's name.
- **The convolution history is plan data.** STL keeps a mutable `conv_history` list on each data object, to know which convolutions were applied and derive the border crop from it; ESTEL's `STPlan` computes the crop width of every level once.
- **One way to set an option.** In STL, `ST_Operator.__init__` and `apply` accept the same options (`norm`, `iso`, `flatten`, `compute_PS`, …), with `None` meaning "inherit from the constructor": two ways to set each option. ESTEL sets each option in one place only (rule A6).
- **No class-name comparisons.** STL has three checks of the form `type(x).__name__ == "STL_2D_Kernel_Torch"`; the one in the v1.6.0 cross-spectrum operator rejects 1D and tensor-product data. ESTEL uses `isinstance`, or a capability the object declares, and an AST check forbids the comparison (§2.4).
- **No reassignment of `__class__`.** STL's tensor-product class reassigns `__class__` at every instantiation. ESTEL composes instead, and an AST check forbids the assignment (§2.4).
- **Masks are static,** as in STL: a mask and its reweighting maps are computed once, when the operator is built.

The words borrowed from STL that the reference still uses are in B.7.

### B.4 The parity report

*Parity* is the equality of results between ESTEL and STL on the same inputs, within a tolerance. ESTEL 1.0.0 was checked against STL by a harness, `tools/stl_parity/`, in the repository but never shipped nor imported by ESTEL. Its container image pins each STL commit of B.1, healpix-analyse `aac5e26` and PyTorch 2.15.0 (CPU), the version of ESTEL's `uv.lock`, and runs STL in float64. The parity cases of `tools/stl_parity/cases/` ran once in it and wrote STL's results as fixtures, `tests/parity/fixtures/*.npz`; `MANIFEST.json` records for each the case, the STL branch and commit, the image ID, the parameters, torch's default dtype and the file's SHA-256. The parity tests of `tests/parity/` compared ESTEL with the fixtures, in float64, without Docker: the same full-grid shapes, the NaN positions exactly, values within rtol 1e-10 (1e-5 in float32, a secondary check), with atol = 0.1 × rtol × max\|expected\|; the first-order gradients of a loss; the first iterations of a synthesis in 2D and on HEALPix. They ran on every pull request, except the tests marked slow, which ran in the full tier only (on `main`, nightly and with the `full-ci` label): the synthesis comparisons (`tests/parity/test_synthesis.py`) and a few large cases, among them the two full HEALPix skies at `nside` 16 of `tests/parity/test_statistics_healpix.py`. The cases cover a matrix of geometries (1D, 2D, HEALPix, 2D+1D, 2D+1D+1D at small size) crossed with the options: pbc on and off, masks, cross channels, each normalisation, each reduction, each 2D spectrum estimator, each low-pass setting of tensor products. Until #289, the benchmark (`make bench`) ran STL in the same image and checked ESTEL's 2D runs against it. The tensor-product and HEALPix cases ran on ESTEL only: the benchmark never checked them against STL, the parity tests did (`bench/README.md`). Since #289, `make bench` runs natively by default, and checks every run against `main`, or against the oracle with `BENCH_CHECK=oracle` (§6.3). A comparison with STL's times, measured beside ESTEL in the parity container, stays opt-in (`make bench BENCH_ENV=container`). The figures of [§10.6](10_later_developments.md#106-where-time-and-memory-go) come from counts and from tests on a NumPy reconstruction of STL's loop, validated against the fixtures (identical kernels, statistics equal to STL's to 1e-7). The parity report, [`docs/validation/stl_parity.md`](../validation/stl_parity.md), is signed off by the three CODEOWNERS. The harness image is not archived (decision of 1 December 2026): the comparison is reproducible from `tools/stl_parity/Dockerfile` and the pinned commits, while the pinned packages stay available, and the CODEOWNERS sign off knowing it. The parity tests and the harness belong to step 1 and are retired after 1.0.0; their fixtures stay frozen, a protected path (§5.3). The protocol in full is in the transfer document, Part II, §14.

### B.5 Where the first reference values come from

1. The `_spec` oracle produced the reference values (§4.2), in float64, with `tools/make_reference.py`, on the inputs of the parity cases that produce statistics; the partial skies of HEALPix were left out (`docs/maths.md`, OP-110; transfer document, Part IV, §22, row of 30 November 2026, "The reference cases").
2. The same cases were run through STL and compared with the oracle, which checked the oracle itself.
3. The three CODEOWNERS signed off the parity report, [`docs/validation/stl_parity.md`](../validation/stl_parity.md).
4. The reference values were frozen with the 1.0.0 tag, at `STATISTICS_REFERENCE = 0`: the counter names them, and becomes 1 with the first change of a value after 1.0.0 (decision of 3 December 2026, [decisions.md](decisions.md)).

The reference inputs are seeded synthetic fields, plus two turbulence maps of STL's test data, `data/test/Turb_6.npy` of STL-Dev `master` at `8eaf769`: maps 0 and 1, each averaged over 4 × 4 blocks to 64 × 64, which keeps them periodic, in the case `statistics_default_2d` (§5.1; transfer document, Part IV, §22, row of 30 November 2026, "The public data of the references").

### B.6 Tools and standards

- Python Array API standard: [data-apis.org/array-api](https://data-apis.org/array-api/latest/).
- array-api-compat: [github.com/data-apis/array-api-compat](https://github.com/data-apis/array-api-compat).
- optax L-BFGS: [optax.readthedocs.io](https://optax.readthedocs.io/en/latest/api/generated/optax.lbfgs.html).
- import-linter: [import-linter.readthedocs.io](https://import-linter.readthedocs.io/).
- PEP 541, package index name retention: [peps.python.org/pep-0541](https://peps.python.org/pep-0541/).

### B.7 Borrowed terms

A term borrowed from STL, the predecessor library, is marked as such wherever the reference uses it, and listed here (§2.4.1, rule 10; decision of 1 December 2026, [decisions.md](decisions.md)). The marker is the literal text "(STL's word)", right after the term. `tools/check_retired_names.py` accepts a term of rule 10 only in what it reads as prose, and only when the marker follows the term within 120 characters, on the same line. It reads as prose every line of a text file, except in Python, where only the comments and the strings are prose (`_segments`). So in Markdown a backticked identifier is prose, and the marker allows it. In Python code, and in the names of definitions, modules, files and directories, the terms of rule 10 are retired, whatever follows them.

| Borrowed term | What ESTEL says |
| --- | --- |
| "planar" (STL's word) | "Cartesian" for 1D and 2D grids; "single-domain" for what is not a tensor product; "2D" where only 2D grids are meant |
| "single geometry" (STL's word), a synonym of "planar" (STL's word) | as for "planar" (STL's word) |
| "plain geometry" (STL's word), a synonym of "planar" (STL's word) | as for "planar" (STL's word) |
| "vanilla ScatCov" (STL's word), STL's name for its statistics (`ATTRIBUTED_PHRASES` of `tools/check_retired_names.py`) | "the statistics": mean, var and S1 to S4 (M-MOM, M-S1 to M-S4) |

One closed exception holds in identifiers: the four benchmark labels of step 1, `planar-periodic`, `planar-masked`, `planar-cross` and `planar-open`, keep the word (§2.4.1, rule 7). Each text where the word was replaced has its row in `tools/renamed_names.toml` (task T7.11; transfer document, Part IV, §22, row of 27 November 2026, T7.11).
