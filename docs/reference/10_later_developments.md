<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## 10. Later developments

This section describes what comes after 1.0.0, so that each development starts from an agreed design rather than from an agent's improvisation, on the interfaces 1.0.0 reserves ([§9.2](09_version_1.md#92-interfaces-reserved-for-later-steps)). What it describes is not in 1.0.0. Each item lands on `main` as the new behaviour when it is done, and ships in the next 1.x release; step 2b ends with ESTEL 2.0.0. Each release drops the previous defaults at once ([§10.2](#102-steps-2a-2b-and-3); §7.1). The phases of step 2a order its items ([§10.1](#101-the-register-of-later-features)); the order of the others is not fixed.

The compact layout ([§10.5](#105-the-compact-layout)) is the exception: it is built in 1.0.0. It is described here because the later optimisations ([§10.6](#106-where-time-and-memory-go)) and the canonical set ([§10.5.8](#1058-the-canonical-set)) build on it.

### 10.1 The register of later features

The register gathers everything still to implement after 1.0.0. It lives in the repository, in [`docs/register/`](../register/README.md):

- **One card per entry**, `docs/register/<ID>.md`, with its step, its phase, its status and what it still has to decide. The entries keep their identifiers: LFn for a later feature, Wn for deferred work that is not a feature.
- **A view generated from the cards**, `docs/register/README.md`, written by `tools/register.py` (`make register`). It also gives the rules of the register. `make check` fails when a card is invalid or the view is out of date.
- **The decision log of the register**, [`docs/register/decisions.md`](../register/decisions.md), which also holds the decisions on the later steps.

An entry that is abandoned or merged into another loses its card and leaves a row in a decision log, so every citation of it stays valid.

A new capability enters ESTEL only through its card (`AGENTS.md`, golden rule 11). Something found during work that belongs to a later step (2a, 2b or 3) becomes a new card with `step = "queue"` and `status = "decision"`, the next free LF number, and optionally a suggested step in its body: placing it is a human decision. An agent never changes the step, phase, status or content of an existing card unless its task names that card (golden rule 16).

### 10.2 Steps 2a, 2b and 3

Step 2 has two parts (§1.3). The field `step` of each card of the register ([§10.1](#101-the-register-of-later-features)) places its entry, by the criterion of the decision log of the register (`docs/register/decisions.md`):

1. **Step 2a: the mathematics corrected and stabilised.** The changes of values that make the statistics what they should be: centred covariances (LF33), the low-pass filter in every family (LF6), the canonical set of coefficients (LF20), complete and correct reductions (LF32, LF26), and the other corrections that the open points of `docs/maths.md` sent to the register; with them, the benchmark of step 2 (LF62).
2. **Step 2b: the advanced optimisations.** The joint design of the smoothing kernel and the wavelets, with the Littlewood–Paley condition and exact invariance (LF22, LF25; [§10.7.10](#10710-joint-design-of-the-smoothing-kernel-and-the-wavelets)), and the Rust engine (LF3).

Every entry of step 2, in step 2a as in step 2b, lands on `main` as the new behaviour when it is done, and ships in the next release, a 1.x minor; step 2b ends with ESTEL 2.0.0 (§7.1). Each release drops the previous defaults at once. A pull request that changes values regenerates the references and bumps `STATISTICS_REFERENCE`, with CODEOWNER approval as every change of reference (`AGENTS.md`, golden rules 1 and 2). So users may see the statistics change in several 1.x releases; step 2a is done when its last entry has shipped. **Step 3** holds the long-term developments.

### 10.3 The JAX backend

#### 10.3.1 Scope

The whole Python engine — L1, L2, synthesis, utilities — runs on JAX, with `jax.jit`, `jax.vmap` and differentiation to second order, on CPU, GPU and TPU. Users choose it with `estel.set_backend("jax")`; nothing else in their code changes.

#### 10.3.2 What 1.0.0 already guarantees

- The functional rules of §3.1, checked by AST rules and by running the whole test suite on the experimental JAX backend.
- Static plans built in NumPy (§2.2.2).
- Data objects and statistics registered as pytrees.
- No backend import outside L0 (§2.4).

The JAX backend is therefore the implementation of the L0 protocol in `estel/backend/jax/`, plus its optimizer, with no change elsewhere. Any change it would require in L1 or L2 reveals a breach of the rules of 1.0.0 and is fixed as a bug.

#### 10.3.3 Points specific to JAX

- **float64.** `jax_enable_x64` is switched on by `set_default_dtype("float64")`, before the first JAX computation.
- **Compile time.** Loops over levels are unrolled when JAX traces the code. Compile time is measured for every benchmark case, with a budget; the tensor products with many levels are the cases to watch.
- **Optimizer.** `optax.lbfgs` with `optax.scale_by_zoom_linesearch`. Trajectories differ from PyTorch's, so synthesis references are kept per backend, with cross-backend statistical criteria.
- **Determinism.** `XLA_FLAGS=--xla_gpu_deterministic_ops=true` in the GPU tests, set when they run, in tier 1, which is not set up yet ([§6.1](06_ci.md#61-tiers)).
- **Tolerances.** A PyTorch-vs-JAX row in `tests/tolerances.toml` (§5.2).

#### 10.3.4 HEALPix on JAX

The HEALPix convolution and downsampling already run on every backend ([§9.1](09_version_1.md#91-scope)): they apply index and weight tables built in NumPy (stencils and decimation tables) with `gather_weighted` and `segment_sum`, two primitives of the L0 protocol that the JAX backend implements. What remains for HEALPix on JAX is part of LF1, into which LF2 was merged: the HEALPix tests on JAX in float32 and float64, to second order, and the peak memory of `gather_weighted` on the HEALPix cases of the benchmark. HEALPix spectra are not part of it: they come with the Rust anafast ([§10.4.4](#1044-healpix-spectra-in-rust), LF24).

#### 10.3.5 Exit criteria

- The conformance suite passes on JAX, in float32 and float64.
- Every reference test passes on JAX within its tolerances.
- The differentiation tests pass in both modes, to second order.
- Compile times are within their benchmark budgets.

### 10.4 The Rust engine

The Rust engine runs the whole computation of the statistics and of their gradient in compiled code, on CPU, on GPU and across MPI ranks. It follows the decisions taken on its integration note and those of 12 November 2026 (transfer document, Part IV, §22):

- **One repository.** The Rust code moves into the ESTEL repository, under `rust/`, and is called "rust", not "native".
- **An engine, not a backend.** It replaces the whole computation behind the Python frontend (§2.2.4).
- **Capabilities declared.** It computes only the configurations it declares, and ESTEL works without it.

The source of the Rust code and the integration note are in [Appendix B.1](appendix_b_provenance.md#b1-sources-and-frozen-commits).

#### 10.4.1 What the Rust code is

The Rust code computes mean, var and S1–S4, and their exact gradient through hand-written VJPs, block by block, so that memory is bounded by a block or by one rank's share of the sky. It runs on CPU, on GPU (CUDA) and across MPI ranks; 1, 2 and 4 ranks agree to 1e-15. It has about 31,000 lines of Rust, under the MIT licence.

When the engine is integrated (LF3), its crates enter the repository under `rust/`, as one Cargo workspace:

| Crate in ESTEL | Content |
| --- | --- |
| `rust/estel-core` | HEALPix geometry, convolution and adjoint, block-wise forward and reverse passes, 2D periodic engine, masks, SHT spectra with VJP, L-BFGS with strong Wolfe line search. Pure Rust, float64 |
| `rust/estel-gpu` | CUDA versions of the same engines, with cuFFT and cuBLAS loaded at run time |
| `rust/estel-mpi` | Domain decomposition, halo exchange, distributed synthesis: binaries first, then in process ([§10.4.3](#1043-mpi)) |
| `rust/estel-py` | A PyO3 binding, in place of the versioned C ABI of the original code (forward pass, VJP, checkpoint and restore, L-BFGS, spectrum engines, device-pointer variants) |

The applications of the original code (a command-line tool, an ensemble driver, a diffusion model, a paper) are not carried over.

At `nside` 128, with 4 members on one A100, the Rust code takes 0.106 s and 2.2 GB per evaluation, or 0.885 s and 0.58 GB in its low-memory mode. Another PyTorch implementation of the same statistics, with automatic differentiation, takes 1.229 s and 19.8 GB on that case. The README of the Rust code reports both figures, and [Appendix B.1](appendix_b_provenance.md#b1-sources-and-frozen-commits) names its source. ESTEL's Python engine was not measured on that case ([§10.4.6](#1046-the-scope-of-the-rust-engine-re-examined)).

#### 10.4.2 Integration rules

- **One repository (revised).** The Rust crates move into the ESTEL repository, under `rust/`, as one Cargo workspace ([§9.3](09_version_1.md#93-package-tree)). maturin builds two wheels from `packages/`: `estel-rust`, optional (`pip install estel[rust]`), and `estel-sht`, required ([§10.4.4](#1044-healpix-spectra-in-rust)). Both are released with `estel`, with the same version number, so they can never drift apart. A PyO3 binding (`rust/estel-py`) replaces the versioned C ABI of the original code. ESTEL imports `estel_rust` only under `src/estel/engines/`, and installs and passes every test without it.
- **Engine, not backend.** The Rust code replaces the whole computation behind the Python frontend; it is not split into L0 primitives, which would lose its block-wise algorithm, its hand-written gradients and MPI (§2.2.4).
- **Capabilities.** The engine declares geometries, L, kernel sizes, gauges, dtypes, masks, cross channels, devices and differentiation order. It computes in float64 by default, even when ESTEL's default is float32, unless float32 is requested explicitly; `describe()` shows it, so this is never a silent cast.
- **Differentiation.** The engine has `diff_order=1`. Second order is written by hand in Rust later (LF15) — a JVP of the forward pass and a JVP of the VJP — and then passes the tests of §3.2.2 against the Python engine in float64.
- **Purity.** The forward pass returns the values and an opaque residual (a checkpoint for HEALPix, the pyramid for 2D); the VJP takes it back. Handles are cached per plan and device, guarded by a lock.
- **Plan mapping.** The engine's coefficient order, exported as JSON, is mapped once onto ESTEL's statistics by a static gather. The `has_fewer_convolutions` variant is not carried over, so the engine computes only coefficients that ESTEL defines.
- **Same numbers.** The engine passes the reference tests of every configuration it claims, at float64 tolerances, plus a VJP parity test against the Python engine (relative 1e-10). It never produces reference values; its own fixtures are an independent check.
- **Devices and memory.** Zero-copy float64 NumPy views on CPU; CUDA device pointers of PyTorch tensors on GPU; JAX through host memory until an XLA FFI binding exists. `estimate_memory()` asks the engine for its peak.
- **Determinism.** Bit-identical results for a fixed thread count, block size and device; its own row in the tolerances.
- **Optimizer.** The Rust L-BFGS is exposed through `lbfgs(..., impl="rust")`, tested against `torch.optim.LBFGS` on a fixed problem, and is the default synthesis optimizer when the engine is selected.
- **Version impact.** Adding the engine or a configuration is a minor; making it the default for a configuration is a minor gated by a tier-2 benchmark. The intended end state: the engine is the default wherever it covers a configuration and wins the benchmark, and the Python engine stays the readable implementation, the second-order path and the fallback. An engine change that moves values outside tolerance is a bug in the engine, never a reason to regenerate references.
- **CI.** Tier 0 builds the CPU wheel and runs the reference and VJP tests with `engine="rust"`; tier 1, once set up, runs the GPU build. Review rules A5, B2, C6, D8 and E4 apply in `rust/`, whose local `AGENTS.md` holds them. The binding and the capability schema are protected paths.
- **Growth.** Every new capability follows three steps: the mathematics first (`maths.md`, `_spec`, the Python engine); then the engine declares the capability and passes its parity tests; then it ships as a minor, and becomes a default once the benchmark shows the gain. A change of mathematics updates the oracle, the Python engine and the Rust engine in the same pull request; the Rust code follows the PyTorch version, never the reverse.

#### 10.4.3 MPI

Distributed memory is one reason the engine is written in Rust. Each rank holds a contiguous NESTED range of the sky and the matching slice of the pyramid. Statistics are global — one `Allreduce` per level — and identical on every rank. Scaling of one evaluation (statistics and gradient), as measured on the Rust code ([Appendix B.1](appendix_b_provenance.md#b1-sources-and-frozen-commits)):

| Case | Ranks | Time per evaluation | Parallel efficiency |
| --- | --- | --- | --- |
| nside 1024, L = 2, Irene (EPYC 7H12) | 128 → 512 cores | 30.2 s → 8.9 s | 0.85 |
| nside 1024, L = 2, one EPYC 9655 node | 24 → 192 cores | 60.9 s → 10.2 s | 0.75 |
| nside 2048, L = 4, Tesla T4 GPUs | 2 → 3 GPUs | 474 s → 114 s | superlinear: the sky fits in device memory |

ESTEL integrates MPI in two stages:

1. **Out of process (1.x).** Distributed runs use the binaries of the Rust code under `mpirun` or Slurm. ESTEL reads and writes their plan, statistics and map formats through `estel.io`, so that a target can be prepared and a result checked in ESTEL.
2. **In process.** ESTEL runs under `mpirun` with mpi4py, an optional dependency. Each rank holds a `DataHealpix` slice (`partition=`, the partition of the Rust code: contiguous NESTED ranges, coarsest levels replicated). `scattering()` returns the global statistics on every rank, and the VJP the rank's slice of the gradient. Because 1.0.0 reserves `partition` and the `_global_sum` hook ([§9.2](09_version_1.md#92-interfaces-reserved-for-later-steps)), this stage needs no API change. A test checks that 1, 2 and 4 ranks agree within 1e-13.

#### 10.4.4 HEALPix spectra in Rust

The engine's `SpectrumEngine` is a differentiable anafast: auto, cross and spin-s spectra (EE, BB, EB), with masks, forward and VJP, on CPU and GPU (spin 0 on the device). It matches `healpy.anafast(..., iter=0)` and `healpy.map2alm_spin`, which are its tests.

- **It becomes the HEALPix spectrum method of ESTEL (LF24)**, hidden behind `estel.spectra`: users call the ESTEL API, on PyTorch or JAX arrays, and never see Rust.
- **A separate, required wheel.** The anafast code is independent of the scattering engine, so it lives in its own crate, `rust/estel-sht`, and its own wheel, `estel-sht`, which ESTEL requires once HEALPix spectra exist. The scattering engine `estel-rust` stays optional. Binary wheels are built in tier 0 for Linux (x86\_64, aarch64), macOS (arm64) and Windows.
- **No HEALPix spectra in 1.0.0.** 1.0.0 has spectra for 2D data only ([§9.1](09_version_1.md#91-scope)). HEALPix spectra arrive with LF24.

Measured on the Rust code, on one map, nside 256, `lmax = 511` (their source: [Appendix B.1](appendix_b_provenance.md#b1-sources-and-frozen-commits)):

| Setting | healpy forward | Rust forward | Rust forward + VJP |
| --- | --- | --- | --- |
| Spin 0, 20 CPU threads | 0.026 s | 0.022 s | 0.038 s |
| Spin 2, 20 CPU threads | 0.043 s | 0.030 s | 0.077 s |
| Spin 0, 1 CPU thread | 0.036 s | 0.073 s | 0.143 s |
| Spin 0, 5 masks, Tesla T4 | — | 0.099 s | 0.191 s |

#### 10.4.5 Capability roadmap of the Rust engine

| Capability | Rust engine today | Status |
| --- | --- | --- |
| HEALPix full sky, masks as weights, cross channels | yes | done |
| 2D, `pbc=True` | yes | done |
| 2D, `pbc=False` (border crop) | no | next, in development (LF18) |
| Low-pass filters in S3/S4 ([§10.7.1](#1071-low-pass-filters-everywhere-including-s3s4)) | no | to implement in Rust, in sync with PyTorch (LF6) |
| Tensor products (2D+1D, HEALPix blocks) | no | planned (LF17) |
| float32 | no | opt-in, to implement (LF16) |
| Second order | no | by hand, later (LF15) |
| MPI, distributed sky (HEALPix) | through the binaries | in process from ESTEL: step 3 (LF4) |
| HEALPix anafast: auto, cross, spin s, masks, VJP | yes (GPU for spin 0) | exposed through `estel.spectra` (LF5, LF24); spin s on GPU later |

A generated capability matrix, `docs/engines.md`, comes with the engine: built from the engine's declaration and the Python engine's registry, it shows for each configuration which paths exist and which is the default.

#### 10.4.6 The scope of the Rust engine, re-examined

**What it brings** ([§10.4.1](#1041-what-the-rust-code-is)): at `nside` 128, 0.106 s and 2.2 GB, against 1.229 s and 19.8 GB for another PyTorch implementation with automatic differentiation. ESTEL's Python engine was not measured there. The gain comes from a hand-written adjoint, which does not keep the intermediate maps, and from compiled loops.

**What changes.** Three changes bring part of that gain to the Python engine without a hand-written adjoint: the Gram form, in place in 1.0.0 ([§10.5.3](#1053-level-wise-gram-products)); level-wise gradients (LF36), tried on CPU without gain and measured again on GPU (LF62); and, if accepted, the strided second layer (LF38). The Python engine then keeps second-order derivatives, both backends and every geometry, which the Rust engine has only in part ([§10.4.5](#1045-capability-roadmap-of-the-rust-engine)).

**Proposal (LF3, "To decide").** Do not decide the scope of the Rust engine now. After the reorganisation of the first releases of step 2, measure the Python engine against the Rust code on the same cases, in time and in peak memory. Then decide what the Rust engine is for: the candidates are CPU clusters with MPI, the spherical harmonic transform (`estel-sht`, which nothing else replaces), and whatever gap remains on GPU.

**What it asks of 1.0.0:** nothing. The engine interface 1.0.0 reserves ([§9.2](09_version_1.md#92-interfaces-reserved-for-later-steps)) fits any of these outcomes.

### 10.5 The compact layout

Unlike the rest of §10, the compact layout is built in 1.0.0: 1.0.0 stores the statistics in it, behind accessors that do not depend on the storage (transfer document, Part II, §12.7). It is described here because the optimisations of §10.6 and the canonical set of §10.5.8 build on it. The full-grid storage is a view built on demand ([§10.5.5](#1055-full-grid-views)).

The principle: **compute on structured arrays, store in a flat compact buffer, and never mix the two.** The conversion between them is a static gather whose indices are built once, in NumPy, with the plan.

#### 10.5.1 Where the predictable NaNs come from

The full-grid view of S4 has the shape `(Nb, Nc, Nc, *J, *J, *J, *L, *L, *L)`, complex, with NaN where no coefficient exists; in tensor products each scale and orientation axis is one axis per block. Four things make most of that grid empty:

1. **Scale order.** Only `j1 ≤ j2 ≤ j3` is filled: about 1/6 of `J³` per block.
2. **Partial order on multi-indices.** In tensor products the order holds componentwise, so the fill ratio is the *product* over blocks.
3. **Low-pass entries have no orientation.** Their `L − 1` other orientation entries stay NaN.
4. **Everything is complex in the grid**, even the families that are real by construction: mean, var, S1, auto-S2, the diagonal of S4.

Per batch element and channel, in float32, for the sizes of Table 1 of the STOC deliverable ([Appendix B.1](appendix_b_provenance.md#b1-sources-and-frozen-commits)):

| Data | Full-grid entries | Useful coefficients | Full-grid storage | Compact storage | Ratio |
| --- | --- | --- | --- | --- | --- |
| 2D, J = 4, L = 4 | 4,394 | 1,476 | 35 kB | 9 kB | 3.9× |
| 2D+1D space–depth, J = (4, 2), L = (4, 2) | 266,482 | 43,052 | 2.1 MB | 0.3 MB | 7.6× |
| 2D+1D space–time, J = (4, 6), L = (4, 2) | 7,115,314 | 587,324 | 57 MB | 4.3 MB | 13× |
| 2D+1D+1D, J = (4, 6, 2), L = (4, 2, 2) | 453,578,018 | 18,513,572 | 3.6 GB | 138 MB | 26× |

These counts include the low-pass filters in S1/S2 only. Almost all of the saving comes from dropping the NaN positions; storing real entries as one float and removing conjugate duplicates add about 7% more.

#### 10.5.2 Two representations

|  | Compute representation | Storage representation |
| --- | --- | --- |
| Used by | convolution, downsampling, mask propagation, Gram products | loss, normalisation, reductions, I/O, plots |
| Shape | per level: `(B, n_slots, *spatial_at_level)`, structured and static | one array `(B, n_floats)`, real dtype |
| Lifetime | inside `scattering()` only | `STStatistics` |
| NaN | never: masks are weight arrays | never: absent entries are not stored |

The storage buffer is **real**: complex entries are stored as consecutive (re, im) pairs, real entries as one float. One real buffer makes the loss, the normalisation and the reductions plain elementwise or sparse-linear operations on every backend, and keeps the optimizers working on real vectors.

#### 10.5.3 Level-wise Gram products

**What a Gram matrix is.** Given a set of vectors v\_1 … v\_n, their Gram matrix collects all pairwise inner products: G\_st = ⟨v\_s, v\_t⟩. A covariance matrix is the Gram matrix of centred vectors. Here each "vector" is one filtered field at a given resolution level — one *slot*: a channel, a scale, an orientation — and the inner product is the mean over valid pixels of v\_s · conj(v\_t). Computing a whole Gram matrix at a level is a single matrix product, which replaces thousands of separate covariance calls.

The loop is organised by **level** (the output resolution), not by coefficient. At each level it stacks a few structured arrays and takes one batched Gram product per family:

| Family at level `j` | Stack, at the resolution of level `j` | Product |
| --- | --- | --- |
| S1 | `\|W_{j,l} x_c\|` | weighted mean over pixels |
| S2 | `V = W_{j,l} x_c`, slots `(c, l)` | `G = ⟨V_s · conj(V_t)⟩`, Hermitian over channels |
| S3 (j2 = j) | `V`, and `U = W_{j,l2} \|W_{j1,l1} x_c\|` for every slot `(c, j1, l1)` with `j1 ≤ j` | cross Gram `⟨V · conj(U)⟩`, sharing `l2` |
| S4 (j3 = j) | `U = W_{j,l3} \|W_{j1,l1} x_c\|` for every slot `(c, j1, l1)` with `j1 ≤ j` | `G = ⟨U_s · conj(U_t)⟩` per `l3`, Hermitian in `(s, t)` |

- **Low-pass filters are slots.** φ is a pseudo-scale with one orientation, so low-pass terms in any statistic add rows to the slot tables and need no separate code path.
- **Tensor products change only the slot tables and the level list.**
- **One weight map per level** folds mask propagation and border crop together.

A static gather then keeps the canonical entries and writes them into their segment of the buffer; the segments are assembled with one `concat`. There is no preallocation and no in-place write.

This gives a few large products instead of many small ones, which suits GPUs and keeps the JAX trace short: 48 levels for 2D+1D+1D, against about 10⁵ coefficient triples. The full Gram also computes the lower triangle and the incomparable pairs, up to about twice the necessary products. Block-triangular products, which group slots by `j1`, bring no gain on CPU ([`bench/reports/step1.md`](../../bench/reports/step1.md), "Tried without gain").

Each second-layer mean is a contraction over pixels: one matrix product per level and band orientation. The band orientation is the leading axis of the second-layer maps, so that no copy is needed. Against covariances taken one by one, the Gram form lowers the memory of the computation by 39 to 49 %, every value unchanged within the tolerances ([`bench/reports/step1.md`](../../bench/reports/step1.md); transfer document, Part III, §19.14).

#### 10.5.4 `Layout` and `Segment`

The two classes of `src/estel/statistics/_layout.py`, as 1.0.0 defines them (docstrings shortened to comments):

```python
@dataclass(frozen=True, eq=False)
class Segment:                    # the chunks of one family at one level, contiguous in the buffer
    family: str                   # "mean" | "var" | "S1" | "S2" | "S3" | "S4" | "PS"
    level: Level                  # output level: (d,), a multi-index in tensor products
    index_names: tuple[str, ...]  # the axes of the family's full grid: chunk axes, then orientations
    chunks: NDArray[np.int32]     # (n_chunks, n_chunk_axes): channel pair and scales of each chunk, static
    orientations: tuple[int, ...] # the dense shape of the orientations of every chunk
    offset: int                   # first float in the buffer
    n_floats: int
    first_chunk: int              # the position of its first chunk among those of its family

@dataclass(frozen=True, eq=False)
class Layout:                     # hashable: usable as a JAX static argument
    grids: tuple[FamilyGrid, ...] # the full-grid view of each family, with its chunks
    segments: tuple[Segment, ...]
    n_floats: int
    schema_version: int
    def full_grid_shape(self, name): ...  # the shape of the full-grid view, after the batch axis
    def entries(self, name): ...          # the coordinates of the entries, computed on demand
```

The gathers from the Gram products to the segments are static maps of the same module (`gather_single_domain`, `gather_tensor_prod`), built from the layout and the plan.

The entries are stored by chunks: one per channel pair and scale combination, holding the dense array of its orientations, which always exists in full (a block of a tensor product taken at its low-pass scale keeps its orientation 0 only, a smaller chunk). The layout keeps one small row per chunk, never a table per coefficient, and computes the coordinates of an entry on demand, so selection, plotting and full-grid views need neither the full-grid tensor nor a table the size of the coefficients. Which entries of a chunk take one float (the auto terms, the diagonal of S4) depends only on the kind of the chunk.

#### 10.5.5 Full-grid views

`stats.full_grid("S4")` builds, with `scatter_to_grid`, the tensor on the complete grid of indices, with NaN at the positions where no coefficient exists. In 1.0.0 the conjugate duplicates are stored ([§10.5.8](#1058-the-canonical-set)); once the canonical set of LF20 drops them, the view rebuilds them by conjugation. It serves humans, plots and comparisons with 1.0.x results. It is never called inside `scattering()`, and a test asserts it.

#### 10.5.6 Reductions as static linear maps

Normalisation (for a fixed reference), `iso`, `angular_fourier` and `scale_cosine` are linear in the coefficients. Each is precomputed in NumPy as a static map that acts chunk by chunk, on the dense orientations of every chunk (`iso`; `angular_fourier`, one orientation axis at a time) or across chunks (`scale_cosine`, the normalisation), with tables that grow with the number of chunks and of orientations, never with the number of coefficients; it returns a new layout. They are therefore differentiable, compilable and backend-neutral.

#### 10.5.7 What the compact layout does not solve

The layout removes the waste in the *output*. For large tensor products the limit is the *intermediate* stacks: at the 2D+1D+1D size of Table 1 (128 × 128 × 512 × 32 ≈ 2.7·10⁸ pixels), the first layer alone, with 16 complex orientations, takes about 34 GB in float32. `estimate_memory()`, which comes with the diagnostics (LF11), reports the peak beforehand, and a clear error is raised beyond a budget. The level-organised loop is the natural unit for streaming later (LF19), and the Rust engine already bounds memory by block for HEALPix and 2D ([§10.4](#104-the-rust-engine)).

#### 10.5.8 The canonical set

1.0.0 stores, at `j1 = j2`, both `(l1, l2)` and `(l2, l1)`, which are complex conjugates, and both channel orders `(a, b)` and `(b, a)`. A Hermitian-packed layout stores each pair once. Since the loss sums squares over stored coefficients, the duplicates count twice in 1.0.0. Two options:

- (a) keep the set of 1.0.0 as canonical, with packing as a pure storage choice and duplicates weighted twice in the loss;
- (b) make the non-redundant set canonical.

Option (a) keeps the losses of 1.0.0; option (b) is cleaner and changes reference values (the next 1.x minor). Option (b) was decided on 24 November 2026 (LF20, step 2a). The gather of the Rust engine ([§10.4.2](#1042-integration-rules)) must produce it.

#### 10.5.9 Where the conversion is written

The conversion between the two representations is written once, in shared Python on a few generic primitives of the L0 protocol (`take`, `gather_weighted`, `segment_sum`, `concat`), unless that costs clearly in numerical efficiency. It is written in `src/estel/statistics/_layout.py` (the layout, the gathers from the Gram products, the maps between buffers and the full-grid views) and `src/estel/statistics/_grid.py` (the full grid of each family and its chunks); the loops read the rows of their Gram products into the chunks in `src/estel/scattering/_loop.py`.

### 10.6 Where time and memory go

What the computation costs, and the optimisations left for step 2, by leverage.

#### 10.6.1 The cost of the computation

A count of real multiplications per pixel of the input, for the 2D loop with K = 5 (a complex kernel on a real map is two real convolutions of 25 taps). The counts come from a NumPy reconstruction of the 2D loop, not from measurements on ESTEL's loop; how they were obtained is in [Appendix B.4](appendix_b_provenance.md#b4-the-parity-report).

| | L = 4 | L = 8 |
| --- | --- | --- |
| Convolutions | 1,690 | 6,210 |
| Covariances (S3 and S4) | 720 | 5,290 |
| Share of level 0 in the convolutions | 59 % | 58 % |
| Share of level 0 in the covariances | 45 % | 44 % |
| Second-layer maps alive at level 0 | 32 reals per pixel | 128 |

Three facts follow, and they hold for any J, since each level has a quarter of the pixels of the previous one:

1. **The finest level decides.** More than half of the time is spent at level 0, and the largest arrays live there. An optimisation of the coarse levels gains little.
2. **One term dominates.** The second convolution at the same scale as the first (j₂ = j, the modulus of scale j filtered again at scale j) costs L² convolutions at level 0: 800 of the 1,690 multiplications per pixel, and all 32 reals per pixel of second-layer maps there.
3. **Convolutions outweigh covariances** for L = 4; they are equal for L = 8. The covariances cost more in practice than this count says, because they run as many small operations with temporary arrays.

With gradients, automatic differentiation keeps every intermediate map: about 75 reals per pixel for L = 4 in the reconstruction, the maps alone. ESTEL on PyTorch keeps more, about 250 reals per pixel, counted on 24 December 2026 (card [LF62](../register/LF62.md), question 4), which is 2 kB per pixel in float64: a 4096² field needs about 33 GB for one batch element.

Two more facts, which the count does not show:

4. **Covariances taken one by one make temporaries larger than the maps.** An S4 covariance built as a product of shape (L, L, L, pixels) in complex, then multiplied by the weights, takes 256 reals per pixel at level 0, against 32 for the maps it combines (measured: 3 to 8 times the memory of those maps), and sets the peak of the loop. The Gram form of 1.0.0 ([§10.5.3](#1053-level-wise-gram-products)) builds no such temporary.
5. **In a synthesis, the gradient computation holds more than the optimiser.** L-BFGS keeps `history_size` pairs of vectors of the size of the field: 100 reals per pixel with the default of 50. One loss with its gradient holds about 250 at its peak in 2D (L = 4), and in 2D+1D (L = (4, 2)) 3,061 at 32 × 32 × 16 and 3,678 at 64 × 64 × 32, in the bytes PyTorch allocates in float32 (24 December 2026; card [LF62](../register/LF62.md), question 4; HEALPix and JAX not counted): the history is about 30 % of the sum in 2D and 3 % in 2D+1D.

#### 10.6.2 Optimisations, by leverage

The proposals are entries of the register ([§10.1](#101-the-register-of-later-features)): their effect is in the section "Why" of their card, their step in its field `step`. By decreasing leverage:

- **Change what is computed.** The largest effect, and each is first a scientific question, since it changes values: the strided second layer (LF38), the strict scale order (LF35), pruned plans (LF37), the canonical set (LF20), a scale cut-off (LF40).
- **Compute the same numbers differently.** The Gram form and the other reorganisations of 1.0.0, and those tried without gain, are summed up in [`bench/reports/step1.md`](../../bench/reports/step1.md) (transfer document, Part III, §19.14). What remains is in its sections "Deferred" and "Tried without gain": per-scale convolutions, and the trials on tensor products, measured again on x86 Linux and GPU by the benchmark of step 2 (LF62); a first-order gradient (LF46), which the syntheses were found to take already (23 December 2026, confirmed by the maintainer on 30 December 2026); the gain of the contraction form of the HEALPix convolution beyond CPU (LF82).
- **Memory.** Level-wise gradients (LF36). The L-BFGS history: the default stays at 50 pairs (`history_size=50`; transfer document, Part II, §15.2, T6.1): a shorter one ends higher, and saves next to nothing in 2D+1D, and 17 % of the allocated memory in 2D with 20 pairs (LF62, question 4; 24 December 2026, confirmed by the maintainer on 30 December 2026).
- **The HEALPix tables.** 1.0.0 builds them in NumPy with the plan (transfer document, Part II, §15.2, T5.1 and T5.7). What remains: the tables cached on disk, so that a new process does not build them again (LF72), and a cheaper gradient of the HEALPix convolution (LF73).
- **Scale out.** Partitioned execution (LF34), coarse-to-fine synthesis (LF12), the scope of the Rust engine ([§10.4.6](#1046-the-scope-of-the-rust-engine-re-examined); LF3).

Each optimisation, kept or not, writes its results in `bench/reports/<ID>.md`, named after its card. The view [`bench/RESULTS.md`](../../bench/RESULTS.md) is generated from these reports and lists them ([`bench/README.md`](../../bench/README.md#reports)).

#### 10.6.3 What does not pay

- **Separable kernels.** The 5 × 5 kernels along the axes are nearly of rank 1 (99.2 % of their energy), but the diagonal ones need rank 3 for the same accuracy: 30 taps instead of 25. No gain at K = 5.
- **A scale cut-off for speed.** See LF40: it reduces the number of coefficients, not the time.
- **Optimising the coarse levels.** They are a small share of everything.
- **Float64 accumulation with the present sums.** Tested: float32 statistics differ from float64 ones by 1e-7 to 1.5e-6 with or without it; the error is in the maps. It matters only inside the Gram form, where it is a rule (M-GRAM).
- **A separable smoothing kernel in 1.0.0.** The 6 × 6 smoothing table of 1.0.0 is separable only to 2e-8 (OP-59). With 12 taps instead of 36, the values move beyond the float64 tolerances of 1.0.0 ([§5.2](05_tests.md#52-tolerances)): it is a change of reference values. In step 2 it is a small gain on a small share, about 3 % of the loop.

### 10.7 New mathematics

Each item below changes what ESTEL computes, and has its card in the register. An item of step 2a is written ahead in [`docs/maths_step2.md`](../maths_step2.md), with its `M-` IDs, and moves to `docs/maths.md` and `_spec` when it is implemented (§4.1). Each item lands on `main` as the new behaviour when it is done, with a bump of `STATISTICS_REFERENCE` when it changes values, and ships in the next 1.x release ([§10.2](#102-steps-2a-2b-and-3)).

#### 10.7.1 Low-pass filters everywhere, including S3/S4

- **Decision.** The low-pass filter φ is used for all coefficients, including S3 and S4, and in every geometry — not only in tensor products, as in 1.0.0 (LF6).
- **Two possible extensions to S3/S4**, from §5 of the STOC deliverable ([Appendix B.1](appendix_b_provenance.md#b1-sources-and-frozen-commits)):
  - *restricted*: the low-passed field enters S3/S4 only as one extra scale, adding 0.3–3.5% coefficients;
  - *all combinations*: φ may replace any of the wavelets ψ\_j1, ψ\_j2, ψ\_j3, in each block independently, adding 38–112%.
- **Why "all combinations" grows so much.** Each block gains one scale (J becomes J + 1), and S4 counts triples of scales: for a block with J = 2 the number of triples goes from 4 to 10. These factors multiply across blocks, so blocks with few scales dominate the increase. The single orientation of φ tempers it somewhat.
- **"All coefficients" corresponds to "all combinations"**, decided on 23 November 2026 (LF6): φ may replace any wavelet of S3 and S4, as a first or as the last filter, in each block independently, the mixed scales of tensor products included. Counted with the formulas of `docs/maths.md`, M-IDX-TENSORPROD (φ as the scale J\_a of each block, with one orientation), which reproduce the totals of the STOC deliverable (1,474; 587,324; 18,513,572): plain 2D with J = 4 and L = 4 gains 196 coefficients, 1,474 → 1,670 (+13.3%; the restricted set, the low-pass filter as the last filter only, would add 178, +12.1%, not the 0.3–3.5% quoted above); 2D+1D gains 38.2%, and 2D+1D+1D 111.8%. In tensor products, a restricted set, the fully low-passed field alone (+2.4% and +0.9%), is LF66, in step 3.
- **Consequences.** A new default changes reference values, so it bumps `STATISTICS_REFERENCE`. The Rust engine implements the same terms in sync with PyTorch. In 2D the coefficient count goes from 1,474 to 1,476 for the S1/S2 terms alone (transfer document, Part IV, §22, G1).

#### 10.7.2 Positive spectrum estimator for non-periodic data

The estimators of 1.0.0 for non-periodic data return no negative auto bin: an auto bin of `pbc_mask` is a weighted sum of squares (`docs/maths.md`, M-PS-2D, OP-21). LF7 is closed without a new estimator (23 December 2026, confirmed by the maintainer on 30 December 2026). What remains is the leak of the borders and of missing pixels on steep spectra: LF88.

#### 10.7.3 NaN masks in tensor products

First for separable masks, then for general ones. The choice to make: the product of per-block valid weights, or the observed-pixel mask with per-block border crops. They differ when the mask varies along another block (LF8).

#### 10.7.4 HEALPix blocks in tensor products

The HEALPix geometry supplies the same hooks as a Cartesian block (`_conv`, `_downsample`, `_crop_weights`) along its pixel axis. Its gauge orientations enter the product orientation index like 2D orientations do. A new geometry, hence a major version (LF9; whether it stays a major: [LF81](../register/LF81.md)).

#### 10.7.5 Spectrum estimators in N dimensions

The four estimators of 1.0.0 (`fft`, `pbc_mask`, `nan_mask`, `pbc_nan_mask`; their origin in [Appendix B.1](appendix_b_provenance.md#b1-sources-and-frozen-commits)) and their automatic selection, generalised from the last two axes of 2D data to the axes of any block (LF10). 1.0.0 computes the power spectrum of 2D data only. Data of every other geometry got the same error. Since the engine of LF10 for 1D data, 1D data have the four estimators, by default (`docs/maths.md`, M-PS-1D), and since its engine for tensor products so have these, with one bin axis per block (M-PS-TENSORPROD); the error stays for HEALPix data (LF24) (`spectrum_only_cartesian`, `src/estel/spectra/_estimators.py`).

#### 10.7.6 Wavelet optimisation

The wavelet bank will be optimised later, rather than adding new families (such as Morlet). The criteria — localisation, Littlewood–Paley flatness, kernel size, cost — are to be agreed, and a change of bank changes values, so it bumps `STATISTICS_REFERENCE` and ships in a 1.x minor (LF22; [§7.1](07_versioning.md#71-version-numbers)).

#### 10.7.7 Canonical set and gradients through the reference

The canonical set is decided with LF20 ([§10.5.8](#1058-the-canonical-set)). Gradients through the reference are decided: they follow from the normalisation (`docs/maths.md`, OP-18), which matters for implicit differentiation when the target itself depends on the parameters.

#### 10.7.8 Exact translation invariance

The downsampling of 1.0.0 uses a 6×6 anti-aliasing kernel with asymmetric padding (2 pixels before, 3 after) and a stride of 2 (`docs/maths.md`, M-DOWN, OP-2). The kernel's centre and the sampling grid are probably locked, so a shift of the field by one pixel does not shift the statistics' inputs by half a pixel at the next level, and exact translation invariance is lost; 1.0.0 does not test it (§5.1). LF25 removes the grid locking — a centred kernel, or a polyphase scheme — provided the Littlewood–Paley property and the other constraints still hold, and then adds translation invariance to the invariance tests.

#### 10.7.9 The partial order of tensor-product scales

ESTEL 1.0.0 orders the multi-index scales of a tensor product componentwise (`docs/maths.md`, M-IDX-TENSORPROD): j ≤ j′ when j\_a ≤ j′\_a in every block. So pairs such as (0, 2) and (1, 1) — finer in space, coarser in time — are not comparable and give no S3 or S4 coefficient. LF27 examines whether these interactions carry useful information on the STOC test cases. If they do, it defines which incomparable pairs to add, with their cost in coefficients, as a change of reference values.

#### 10.7.10 Joint design of the smoothing kernel and the wavelets

LF6, LF22 and LF25 are one design problem: the pair (s, ψ). With φ\_J realised as the cascade of the smoothing kernels, the Littlewood–Paley sum Λ equals 1 everywhere as soon as the per-level energy partition P does (`docs/maths.md`, "Filters and scales"); a dedicated low-pass kernel only acts on the last octave and cannot make up for losses between scales. The design requirements:

1. **Energy partition.** P = 1 at every level, within a tolerance set when the design is made, with both signs counted and an explicit gain convention (OP-33).
2. **Bounded aliasing.** At each downsampling, the energy that the smoothing kernel lets through above half the Nyquist frequency, which folds back, stays below a set fraction. Requirements 1 and 2 pull in opposite directions; they are compatible only if the wavelets capture the whole upper half of the band.
3. **First octave and corners.** A decision for the frequencies that no wavelet covers: the first octave and, in 2D, the corners of the frequency square. Either a residual high-frequency band, or a deficit that is documented.
4. **Centred kernels,** so that the downsampling grid does not lock (LF25, OP-2).
5. **Rotations.** In 2D, with L even, a rotation of the field by π/2 shifts the orientations by L/2, those of the last wavelet that leave [0, π) coming back conjugated (`docs/maths.md`, M-RED-ISO, OP-5); the statistics must then match within a tolerance set when the design is made. The kernels of 1.0.0 miss it by 3e-3 to 9e-3 (OP-58). A CI test checks it, beside the invariances of §5.1.
6. **A smoothing kernel that sums to 1.** The 2D smoothing kernel of 1.0.0 sums to 1.00000004 (OP-59), so the constant shift of 2D data with a mask holds only to about 1e-9 per unit of the constant (§5.1); with a kernel summing to 1, that invariance is tested too.

At the last level, the low-pass filter is applied without the final downsampling (LF6). Measured on the kernels of 1.0.0 (OP-32), the 1D pair already nearly meets requirement 1; the 2D pair is anisotropic and leaves the corners uncovered. The three diagnostics of LF11 (energy partition, Littlewood–Paley sum, aliasing; transfer document, Part II, §12.10) are the measurements on which these requirements are checked.

#### 10.7.11 Centred covariances

The scattering covariances are covariances (`docs/maths.md`, "Moments and covariances"); 1.0.0 computes raw second moments (OP-36). Step 2 computes covariances (LF33), with the rules below. Their order of priority is numerical efficiency first, then simplicity.

1. **Centred at the least cost.** Cov(A, B) = M2(A, B) − M1(A) conj(M1(B)). For the band-pass maps, whose mean is small (OP-36), the raw moments are computed as in 1.0.0, each first moment once per map and per distinct window of its pairs (rule 4), and the correction is applied to the arrays of coefficients, without building centred maps. For the maps that end with a low-pass filter this subtraction can lose precision in single precision (`docs/maths_step2.md`, M-COV): these maps are centred first, with a mean computed in float64, then corrected for their small residual mean, which keeps the centring exact on whatever windows LF57 sets (LF33, decided on 23 November 2026). When the last filter is a low-pass filter, the first moments are already known: M1(φ\_J ⋆ |W\_j x|) is S1(j), up to window effects.
2. **Only where needed, decided by the plan.** A covariance is not centred when the plan can prove that one argument has M1 = 0: its last filter is band-pass, and the window is the whole periodic domain without mask. Otherwise it is centred. So periodic data without mask and without low-pass terms keep the values and the cost of 1.0.0; any term ending with a low-pass filter is centred; with non-periodic borders or with masks, every covariance is centred.
3. **Band-pass kernels sum to zero, by requirement.** Every band-pass kernel is built with a zero sum, and its construction fails if this does not hold within rounding. Rule 2 relies on it: it is a guarantee of the filter bank, not a property looked up kernel by kernel.
4. **One window per pair.** Each covariance runs over the window of its pair, the intersection of the windows of its two maps, as in 1.0.0, and its two first moments M1 over the same window as its M2, so that centring is exact. A map's window depends on its history only, so a level has few windows: its means are one more product of the maps with the 0/1 windows of the level, and the correction is element-wise on the level's Gram product ([§10.5.3](#1053-level-wise-gram-products)). It replaces one window per level, which a single badly masked map emptied for every covariance of its level (LF33, 14 December 2026).
5. **A fast path for non-periodic data without mask,** a common case in optimisations: the window is a rectangle, taken as a slice of the arrays, with no weight map.
6. **No `center` option.** Every covariance is centred on its own means, wherever the plan cannot prove a zero mean (rule 2), and gradients flow through these means. The raw moments of 1.0.0 (`none`) are not kept (decision "Versions" of 20 November 2026, `docs/register/decisions.md`); centring on the first moments of a reference (`ref`) waits for a use (LF33, decided on 23 November 2026). `norm` is unchanged.
7. **The mean of the data** is removed first and stored apart, explicitly, by default; with `standardize`, the data are also divided by their standard deviation (transfer document, Part IV, §22, R-A10). If it is not removed, every term ending with a low-pass filter, S1 included, is centred explicitly: this is never left implicit.

The measured sizes of the forgotten term are in OP-36.
