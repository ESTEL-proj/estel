<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## 9. ESTEL 1.0.0

ESTEL 1.0.0 is the frozen skeleton of [§1.2](01_principles.md#12-a-library-maintained-by-agents): its public interface, its class structure and its scattering loop, with every value checked and signed off by humans, and its reference values frozen at `STATISTICS_REFERENCE = 0`. This section gives what it computes (§9.1), the interfaces it reserves for later steps (§9.2), its package tree (§9.3) and the tags that describe its functions (§9.4). Its sources, with their frozen commits, are in [Appendix B.1](appendix_b_provenance.md#b1-sources-and-frozen-commits). It stores its statistics in the compact layout, built in 1.0.0 and described in [§10.5](10_later_developments.md#105-the-compact-layout), beside the later developments that build on it.

### 9.1 Scope

| Area | In 1.0.0 | Later (register cards) |
| --- | --- | --- |
| Geometry | `Data1D`, `Data2D`, `DataHealpix`, `DataTensorProd` with 1D and 2D blocks | HEALPix blocks in tensor products (LF9) |
| Data | batch, multi-channel, cross-channel matrix, pbc per block, static NaN masks in 1D, 2D and HEALPix | NaN masks in tensor products (LF8) |
| Wavelets | 2D bump-steerable 5×5; 1D analytic wavelet of `Data1D` (L = 1 by default, kernel (1, 5), M-WAV-1D), with its conjugate (L = 2) in tensor products; HEALPix gauge-oriented kernels; smoothing kernel (the anti-aliasing filter of the downsampling) | wavelet optimisation (LF22) |
| Low-pass | φ and box term in tensor products, S1/S2 only | low-pass in every geometry and in S3/S4 (LF6) |
| Statistics | the families `mean`, `var`, `S1` to `S4`; normalisation; iso, angular\_fourier, scale\_cosine; selection | canonical coefficient set (LF20); reductions on tensor products redefined (LF26) |
| Storage | the compact layout ([§10.5](10_later_developments.md#105-the-compact-layout)): one real buffer holding every coefficient ESTEL computes and only those, real entries as one float, the conjugate duplicates kept; full-grid views built on demand, behind accessors that do not depend on storage | packing of the conjugate duplicates, with the canonical set (LF20) |
| Spectra | 2D only: four estimators (`fft`, `pbc_mask`, `nan_mask`, `pbc_nan_mask`) with automatic selection. With the default `compute_PS=None`, 2D data get the spectrum and the other geometries leave it out; on them, only `compute_PS=True` raises a clear error | 1D and tensor-product spectra (LF10, into which LF23 was merged); HEALPix spectra (LF24); the four estimators in every geometry (LF10); positive non-periodic estimator (LF7) |
| Synthesis | periodic fields only, 2D and full-sky HEALPix (the latter without the prefilter and without the spectrum, maths OP-77): from maps or stats, `mean_field`, `running_shape` (2D fields only: refused on HEALPix data, maths OP-101), `n_batch`, Gaussian start; the built-in L-BFGS of PyTorch; checkpoints | non-periodic and masked syntheses (LF47); Rust L-BFGS (LF3); coarse-to-fine, per-iteration filtering, ensembles (LF12) |
| Backends and engines | PyTorch; JAX experimental (every primitive, tested on every PR, not covered by the 1.0.0 guarantees); float32 default, float64 path; Python engine only | JAX stable, with its synthesis optimiser (LF1); Rust engine (LF3); MPI (LF4) |
| Differentiation | first and second order through PyTorch autograd, tested in float64 | second order in the Rust engine (LF15) |
| Utilities | none | plotting and diagnostics, then their extension to every geometry; improvements, `gaussianise`, surrogates (LF11) |

**HEALPix in 1.0.0.** The convolution and the downsampling on the sphere are computed with index and weight tables built in NumPy, and applied with `gather_weighted` and `segment_sum`, so they work on every backend. HEALPix spectra are not in 1.0.0 (LF24), so ESTEL 1.0.0 has no spherical harmonic transform (SHT). Where the tables come from, and the test-only dependency that cross-checks them, are in [Appendix B.2](appendix_b_provenance.md#b2-code-ported-and-its-licence).

### 9.2 Interfaces reserved for later steps

| Reserved interface | In 1.0.0 | Used later by |
| --- | --- | --- |
| L0 protocol and backend registry | PyTorch; `"jax"` registered as experimental, with a warning | the JAX backend ([§10.3](10_later_developments.md#103-the-jax-backend)) |
| `engine=` argument, engine registry and protocol, `diff_order` | only `"python"`, order 2 | the Rust engine ([§10.4](10_later_developments.md#104-the-rust-engine)) |
| `STStatistics` accessors (`select`, `to_vector`, `full_grid`) | backed by the compact layout ([§10.5](10_later_developments.md#105-the-compact-layout)), the full-grid tensors being views built on demand | the canonical set (LF20, [§10.5.8](10_later_developments.md#1058-the-canonical-set)), with no API change |
| `DataHealpix(cell_ids=…, partition=…)` | `partition=None` only: the whole sky, or the partial sky of `cell_ids`; any other value raises a clear error (LF34) | MPI in process ([§10.4.3](10_later_developments.md#1043-mpi)) |
| `_global_sum`, internal: the hook between the weighted pixel sums of the means and their division, called by both loops: for single-domain data once per level, on its stacked sums; for tensor products once per scale of each layer, on its stacked sums, and once on the sum of the field before its centring (issue #17) | identity | MPI in process, as an MPI Allreduce with a sum ([§10.4.3](10_later_developments.md#1043-mpi)) |
| `estel.io`, with a versioned schema | ESTEL format | the JSON formats of the Rust code ([§10.4.3](10_later_developments.md#1043-mpi)) |
| `spectrum_method=` of `STOperator` for 1D and HEALPix data | accepted names, raising a clear error that names LF23 or LF24 | LF10 (into which LF23 was merged), used for 1D data since its engine; LF24 |
| `compute_PS=` of `STOperatorTensorProd` | `None` (the default) or `False` only; `True` raises a clear error that names LF23 | LF10 (into which LF23 was merged), used since its engine for tensor products, by default |

Each reserved interface has a test in 1.0.0 that exercises its trivial implementation, so it cannot rot before it is used.

### 9.3 Package tree

The tree of ESTEL 1.0.0. Items marked `(step 2)` are created later; items marked `(reserved)` exist in 1.0.0 with a trivial implementation (§9.2). LFn and Wn refer to the cards of the register of later features ([§10.1](10_later_developments.md#101-the-register-of-later-features)). Each `AGENTS.md` of a directory has a `CLAUDE.md` beside it ([§8.1](08_context_files.md#81-mirrored-files)).

```text
estel/                             # one repository for Python and Rust (transfer document,
│                                  # Part IV, §22, C11)
├── AGENTS.md                      # canonical agent context (§8.1)
├── CLAUDE.md                      # "@AGENTS.md" import + Claude-specific notes
├── README.md  LICENSE  NOTICE     # the licence and its notice (§1.5)
├── CHANGELOG.md                   # the release notes, one entry per version (§7.1)
├── .gitignore  .python-version    # .python-version: 3.12, the Python of CI and of make check; the nightly run tests 3.11, the minimum (§1.6)
├── pyproject.toml  uv.lock        # PROTECTED: minimum versions and the lock file (§1.6)
├── Makefile                       # PROTECTED: make check, check-full, check-tools, mirrors-fix, …
├── .readthedocs.yaml              # PROTECTED: the build of docs/user/
├── .github/
│   ├── copilot-instructions.md    # generated mirror of AGENTS.md
│   ├── CODEOWNERS                 # protected paths → the three maintainers
│   ├── dependabot.yml
│   └── workflows/                 # tier0.yml; the checks of a PR that read its description or
│                                  # labels, pr-description.yml, pr-approvals.yml, test-changes.yml
│                                  # (§5.3), and its full tier, full-tier.yml; release.yml;
│                                  # tier1-gpu.yml after 1.0.0 (§6.2); rust-wheels.yml (step 2)
├── .claude/skills/                # PROTECTED: the skills of Claude Code sessions on this repository
├── api/
│   └── manifest.json              # PROTECTED: machine-readable public API
├── assets/logo/
├── changes/                       # one fragment per pull request, with its version impact (§7.2)
├── docs/
│   ├── maths.md                   # PROTECTED: exact formulas, each with an M- ID
│   ├── maths_step2.md             # PROTECTED: the mathematics proposed for step 2 (§10.7)
│   ├── reference/                 # PROTECTED: this reference
│   ├── transfer/                  # PROTECTED: the transfer document, archived at 1.0.0
│   ├── register/                  # PROTECTED: the register of later features, one card
│   │                              # per entry, its view and its decision log
│   ├── policy/                    # PROTECTED: VERSIONING.md, PR_POLICY.md, TOLERANCES.md
│   ├── agents/                    # architecture, jax_rules, differentiation, testing,
│   │   │                          # review_rules, storage
│   │   └── tuning/                # (step 2, W4) synthesis, scales_and_memory,
│   │                              # masks_and_borders, power_spectrum
│   └── user/                      # guides and API reference
├── src/estel/
│   ├── __init__.py                # public namespace = api/manifest.json
│   ├── _config.py                 # global backend, dtype, device defaults
│   ├── _reference.py              # PROTECTED: STATISTICS_REFERENCE, SYNTHESIS_REFERENCE (§7.1)
│   ├── backend/                   # L0: the only code importing torch / jax; AGENTS.md
│   │   ├── _protocol.py  _registry.py  _checks.py
│   │   ├── torch/                 # _primitives.py, _optim.py (L-BFGS)
│   │   └── jax/                   # _primitives.py (experimental); _optim.py (optax) in step 2, LF1
│   ├── engines/                   # AGENTS.md; _protocol.py, _registry.py (reserved); the Python
│   │   │                          # engine is estel.functional.scattering itself
│   │   └── rust.py                # (step 2, LF3) adapter to the estel-rust wheel
│   ├── data/                      # _base.py (Data), _cartesian.py, _healpix.py,
│   │                              # _tensor_prod.py, _masks.py, _moments.py, _static.py
│   ├── wavelets/                  # _operator.py (what every geometry shares), _banks_cartesian.py,
│   │                              # _banks_healpix.py, _tables_healpix.py (the index and weight
│   │                              # tables, §9.1), _pixels_healpix.py, _operator_healpix.py,
│   │                              # _operator_tensor_prod.py, _checks.py (the checks of every
│   │                              # geometry)
│   ├── scattering/                # _plan.py, _filters.py, _operator.py (STOperator and
│   │                              # STOperatorTensorProd), _loop.py (what both loops share,
│   │                              # the hook _global_sum), _loop_single_domain.py,
│   │                              # _tensor_prod.py, _loop_tensor_prod.py
│   ├── statistics/                # _statistics.py, _grid.py, _reductions.py, _normalization.py,
│   │                              # _layout.py (the compact layout, §10.5), _arrays.py
│   ├── spectra/                   # _estimators.py (the plan, filters and estimators, 2D), _bins.py
│   ├── synthesis/                 # _api.py, _loss.py, _init.py, _checkpoints.py
│   ├── functional/                # pure functions: _scattering.py (scattering(), public),
│   │                              # _loss.py (the loss of the syntheses)
│   ├── io/                        # _schema.py: the versioned schema, used by STStatistics.save
│   │                              # and load; _files.py: the one writer of the npz archives
│   │                              # (save and the checkpoints); the JSON formats of the Rust
│   │                              # code (step 2)
│   ├── diagnostics/               # (step 2, LF11) _describe.py, _filters.py
│   │                              # (frequency_response, aliasing); to come:
│   │                              # estimate_memory, littlewood_paley, energy_partition
│   ├── plot/                      # (step 2, LF11) _coefficients.py, _spectrum.py,
│   │                              # _nyquist_filter.py, _figures.py (what they share)
│   ├── utils/                     # (step 2, LF11)
│   └── _spec/                     # PROTECTED: the NumPy float64 oracle: common.py (what every
│                                  # geometry shares), cartesian.py, healpix.py, tensor_prod.py,
│                                  # spectra.py (the 2D spectra); AGENTS.md
├── rust/                          # (step 2, LF3, LF5) Cargo workspace (§10.4)
│   ├── AGENTS.md                  # local rules: review rules A5, B2, C6, D8, E4
│   ├── estel-core/  estel-gpu/  estel-mpi/
│   ├── estel-sht/                 # Rust SHT and anafast (LF5)
│   └── estel-py/                  # PyO3 binding
├── packages/                      # (step 2) maturin builds of the estel-rust (optional) and
│                                  # estel-sht wheels, released with estel, same version
├── tests/
│   ├── reference/                 # PROTECTED: reference values + MANIFEST.sha256; AGENTS.md
│   ├── tolerances.toml            # PROTECTED
│   ├── _tolerances.py             # PROTECTED: reads tolerances.toml
│   ├── conftest.py                # PROTECTED: the tiers and the backends of the tests (§5.4)
│   ├── api/  backend/  geometry/  scattering/  statistics/  spectra/  synthesis/
│   ├── spec/  invariance/  differentiation/  consistency/  reserved/  bench/  tools/
│   ├── parity/                    # frozen with the archive (Appendix B.4); fixtures/ PROTECTED
│   └── engines/                   # (step 2) engine parity
├── bench/                         # the benchmark, outside CI (§6.3): README.md, cases.toml, its
│                                  # harness (python -m bench), its container, results/,
│                                  # reports/ (one report per optimisation), RESULTS.md
│                                  # (generated from reports/ by tools/bench_reports.py)
└── tools/                         # PROTECTED: the code of the guards (§5.3)
    ├── api_manifest.py  check_layers.py  import_contracts.py  check_agent_mirrors.py
    ├── check_maths_ids.py  check_identifiers.py  check_retired_names.py  renamed_names.toml
    ├── check_docstrings.py  check_orientations.py  check_test_changes.py  check_workflows.py
    ├── check_reference_manifest.py  check_changelog.py  prove_unchanged.py  register.py
    ├── ci_scope.py  bench_reports.py  clean_worktrees.py  version_impact.py
    ├── check_protected_paths.py   # checks which protected paths a pull request touches (§5.3)
    ├── make_reference.py          # regenerates tests/reference (human-run)
    └── stl_parity/                # frozen with the archive (Appendix B.4), not shipped
```

### 9.4 Tags

A tag names the role of a function. The comments of the code cite them, for example "tag N" for the code that builds a plan.

| Tag | Meaning |
| --- | --- |
| **F** | Frontend: public, listed in `api/manifest.json`, frozen within a major |
| **I** | Internal Python, backend-neutral (L1 or L2) |
| **G** | Geometry hook: declared by the mother class `Data` and overridden by a subclass — the *only* methods subclasses override |
| **P** | Primitive: implemented once per backend in `estel/backend/<name>/` (L0) |
| **N** | NumPy-only plan construction: static, runs once when an operator is built |
| **R** | Reference implementation in `estel/_spec`: NumPy float64, the oracle |

Names tagged I or N live in private modules or start with an underscore, and class names follow PEP 8 ([§2.3](02_architecture.md#23-object-model)).
