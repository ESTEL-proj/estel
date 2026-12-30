<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## 2. Architecture

### 2.1 Layers

The engine layer hands each computation to one engine. Inside the Python engine, each layer calls only the one below it, and the static plan feeds L1 and L2. The oracle produces the reference values that the outputs of every engine are tested against.

- **Frontend.** The public API, frozen within a major version by `api/manifest.json`: data classes, operators, statistics, synthesis, utilities.
- **Engine layer.** Chooses which engine runs the whole computation, from `engine=` and the capabilities each engine declares (§2.2.4). Every engine returns the same `STStatistics` and must reproduce the same reference values.
- **Python engine** (`engine="python"`, the only one until the Rust engine, in step 2b), made of three layers:
  - **L2, skeleton.** The scattering loop, statistics, reductions and synthesis driver, in plain Python, backend-neutral.
  - **L1, geometry.** Written once on top of L0. Each `Data` subclass provides a small set of geometry hooks; the mother class holds everything else. The generic `WaveletOperator` is the only caller of the hooks of filtering and downsampling (`_conv`, `_downsample`, `_crop_weights`), and their forms along given axes (`_conv_along`, `_downsample_along`, `_crop_weights_along`) are called only inside `estel.data`: everything that depends on the wavelets and on the levels of the pyramid reaches L2 through it (§2.3).
  - **L0, primitives.** About twenty functions, in `src/estel/backend/`, checked by its conformance suite (§2.2.1): the only code that imports a backend. PyTorch, and JAX as an experimental backend, chosen with `set_backend()`.
- **Rust engine** (`engine="rust"`, step 2b). The Rust engine ([§10.4](10_later_developments.md#104-the-rust-engine)) runs the whole computation by itself, for the configurations it declares. It has no L2, L1 or L0, and uses neither PyTorch nor JAX operations. It is an engine rather than a backend on purpose (§2.2.4).
- **Static plan.** Everything that depends only on shapes and parameters, built once in NumPy when an operator is constructed, and used by every engine. Masks of missing data and their reweighting maps are part of it (§2.3).
- **The oracle `_spec`.** A naive, slow, float64 NumPy transcription of `maths.md`, independent of the library. Reference values come from it (§4.2).

There are therefore two independent choices, at two levels:

| Choice | Set with | Options | Decides |
| --- | --- | --- | --- |
| Engine | `engine=` | `"python"`, `"rust"` | who runs the whole computation |
| Backend | `set_backend()` | `"torch"`, `"jax"` | who runs the elementary operations of the Python engine |

### 2.2 Multi-backend strategy

Running one library on several backends is the most critical design point of ESTEL. Three mechanisms make it possible, and the rules of §2.4 and §3.1 keep them intact.

#### 2.2.1 The primitive layer (L0)

The primitives are written against the Python Array API standard, through `array-api-compat`, plus the extensions the standard lacks: convolution along chosen axes, padding modes, weighted gathers, sums by segment, random keys, differentiation helpers, built-in optimizers. Their contracts are listed in the transfer document (Part II, §12.3). They live in `src/estel/backend/`:

| File | Content | Step |
| --- | --- | --- |
| `_protocol.py` | A `typing.Protocol` listing every primitive, with its shapes, dtypes and edge cases in the docstring. This file is the contract | 1 |
| `_registry.py` | `get_backend()`, `set_backend()`, and the lookup from an array to its backend, to detect mixing | 1 |
| `_checks.py` | The argument checks of every primitive, written once for every backend; imports no backend | 1 |
| `torch/` | PyTorch implementation, including the HEALPix operations ([§9.1](09_version_1.md#91-scope)) and the `torch.optim.LBFGS` wrapper | 1 |
| `jax/` | JAX implementation (experimental in 1.0.0); `optax.lbfgs` in step 2a (LF1) | 1 |

`tests/backend/` holds a **conformance suite**. Each primitive is compared with a NumPy float64 implementation on random inputs, every padding mode, real and complex values, odd sizes, and gradients. Adding a backend means passing this suite; the rest of the library needs no change.

#### 2.2.2 Static plans

At construction, an operator builds an `STPlan` in NumPy: scale and orientation index sets, wavelet and low-pass kernels, crop widths per level, mask footprints, spectrum bins, HEALPix stencils. The plan is immutable and hashable. In PyTorch it simply avoids recomputation; in JAX it is a compile-time constant, which is what allows `jax.jit` to compile the whole computation. Large arrays of the plan are passed to the computation as arguments, never baked in as constants.

#### 2.2.3 Backend selection

- **A global default, read when an operator is built.** `estel.set_backend("jax")` sets the default; every operator records the backend it was built with.
- **Mixing raises an error.** A torch tensor passed to a JAX-built operator raises a `TypeError` whose message says how to fix it, as every other error of ESTEL.
- **Inputs are converted at the boundary.** `Data` constructors accept NumPy and backend arrays and convert them to the current backend. They never convert silently from one backend to another.

#### 2.2.4 Engines

- **Two engines, one protocol.** Every engine implements the same protocol: a forward pass that returns the statistics, and a backward pass (VJP) for gradients. The Python engine (L2 + L1 + L0) is always available. The Rust engine ([§10.4](10_later_developments.md#104-the-rust-engine)) arrives in step 2b. In 1.0.0, `engine=` accepts only `"python"`; the argument, the registry and the protocol are reserved and tested.
- **Why the Rust code is an engine, not a backend.** A backend only provides elementary operations, whose compositions PyTorch or JAX differentiate automatically. Rewriting those operations in Rust would require a Rust automatic-differentiation system, and would lose what makes the Rust engine fast: it runs the whole algorithm by blocks, with fused operations, a hand-written gradient of the whole chain, and MPI. The Rust code therefore replaces the whole computation, behind the same Python frontend (transfer document, Part IV, §22, review of 12 November 2026).
- **Selection.** `STOperator(..., engine="auto" | "python" | "rust")`. With `"auto"`, ESTEL uses, for each configuration, the engine designated as its default: the Python engine, unless a benchmark-gated minor version has promoted the Rust one (§7.1). With `"rust"`, an unsupported configuration raises `EngineUnsupportedError`, naming the unsupported option. In 1.0.0, `"auto"` and `"rust"` are reserved names: both raise `EngineUnsupportedError`, which says to use `engine="python"`, the default.
- **Capability declaration.** When it is registered, an engine declares what it computes, in an `EngineCapabilities`: its name, its differentiation order (`diff_order`), and the geometries, dtypes and devices it supports. The Python engine covers everything ESTEL defines.
- **Purity at the boundary.** The forward pass returns the values and an opaque residual; the VJP takes the residual back. Nothing relies on state hidden inside an engine.
- **Same numbers.** Every engine passes the reference tests for every configuration it claims; the Rust engine also passes a parity test of its gradients against the Python engine. No engine produces reference values: they come from the oracle.
- **Differentiation order.** Declared by each engine (§3.2.4).

#### 2.2.5 Roll-out

| Stage | Engines (`engine=`) | Backends of the Python engine (`set_backend()`) | Precision |
| --- | --- | --- | --- |
| 1.0.0 | Python engine only; engine layer and protocol reserved | PyTorch; JAX experimental: every L0 primitive, tested on every PR, selectable with a warning, not covered by the 1.0.0 guarantees; syntheses on JAX later | float32 default, float64 path |
| Step 2a | Python engine | JAX stable, with its synthesis optimiser ([§10.3](10_later_developments.md#103-the-jax-backend)) | as in 1.0.0 |
| Step 2b | + Rust engine: the `estel-rust` wheel, built from `rust/` in the same repository; CPU and GPU, with MPI ([§10.4](10_later_developments.md#104-the-rust-engine)) | as in step 2a | Rust engine: float64 default, float32 opt-in |
| Later | any engine that passes the engine parity tests ([§5.1](05_tests.md#51-test-families)) | any backend that passes the conformance suite | — |

### 2.3 Object model

- **A `Data` object is data plus static metadata.** It holds the array and its geometry metadata (pbc, cell ids, block structure). It is registered as a pytree: the array is its only leaf, everything else is static. The same object therefore works in PyTorch and inside `jax.jit`.
- **Masks are static.** A mask of missing data and its reweighting maps are computed once, when the operator is built, and stay fixed for every forward and backward pass. They belong to the static plan and reach the computation as constant arrays. What is forbidden is only to detect missing values, or to choose an estimator, during the computation (§3.1, rule 3).
- **The convolution history is plan data, not data state.** The sequence of convolutions is fixed by the operator, so the `STPlan` computes the crop width of every level once. A data object carries only immutable metadata, which JAX treats as compile-time constants; the levels are tracked by the computation, not by the data.
- **An operator is a frozen plan plus a pure function.** `STOperator(...)` builds the plan and the backend arrays (kernels, masks). `op.apply(data, ref=None, *, norm="self", ref_batch_mean=False)` calls `estel.functional.scattering(data, plan, filters, ref, norm=..., ref_batch_mean=...)`, whose `norm` and `ref_batch_mean` are static, as the plan is. That pure function is what `jax.jit`, `jax.grad` and `torch.func` see, and, with L1 and L0, it makes up the Python engine. A direct call `op(data)` may be added later as a minor change (transfer document, Part IV, §22, R-A09).
- **One way to say it (review rule A6).** Every option is set in one place only: the normalisation (`norm`, `ref_batch_mean`) at each call of `apply`, so that one operator serves every normalisation (transfer document, Part IV, §22, "One operator for every normalisation"); everything else at construction. Setting the rest at construction is also what makes the plan static: a different configuration of the transform is a different operator.
- **Everything that depends on the geometry goes through the wavelet operator.** One generic `WaveletOperator` provides, level by level, the convolution by the wavelets, the downsampling, the low-pass filter, the shape of each level, and the rules of borders (M-BORDER) and of mask propagation (M-MASK). `STOperator`, its plan and its loop go through it for all of these: they see levels, maps and weights, and do not depend on the geometry. The code proper to each geometry stays in one place, the geometry hooks of its `Data` subclass and the NumPy functions that build its tables; only the wavelet operator calls its hooks of filtering and downsampling (`_conv`, `_downsample`, `_crop_weights`), which receive the static tables of the level, and their forms along given axes (`_conv_along`, `_downsample_along`, `_crop_weights_along`) are called only inside `estel.data`. Like `STOperator`, the wavelet operator is a static part, held by the plan, plus arrays, held by the filters, applied by pure functions. It is internal: ESTEL computes scattering statistics, and has no public wavelet operator (transfer document, Part IV, §22, "Wavelet operator, internal"). A tensor product composes the wavelet operators of its blocks, with multi-index levels (transfer document, Part IV, §22, "Wavelet operator").
- **One entry point per object.** `estel.STOperator(data, ...)` builds the operator of single-domain data, and `estel.STOperatorTensorProd(data, ...)` that of a tensor product.
- **Class names follow PEP 8:** CapWords, no underscore: `STOperator`, `STOperatorTensorProd`, `STStatistics`.
- **The mother class is the simple case.** `STOperator` handles a single domain (1D, 2D, HEALPix). `STOperatorTensorProd`, its subclass, redefines only its construction, `__repr__` and the kind of plan `from_statistics` takes, and inherits the rest. What depends on the kind of plan goes through a small, fixed set of internal hooks, declared by `STPlan` and implemented by `STPlanSingleDomain` and `STPlanTensorProd`: `_operator_name`, `_check_data`, `_build_filters`, `_values`, `_layout`, `_check_reference`, `_self_reference`, `_content`, `_spectrum_plan`, `_full_grid_limit` and `_select_axes`. The operator, `estel.functional.scattering` and `STStatistics` call a hook where they would otherwise branch on the class of the plan. `STStatistics` still tells a tensor product by its plan in `reduce`, whose `iso` names blocks there, and in `bin_centers`, a tuple there.

What this object model replaces is listed in Appendix [B.3](appendix_b_provenance.md#b3-what-was-not-carried-over).

#### 2.3.1 Geometries and the hierarchy of classes

ESTEL has one tree of geometries. Every family of classes follows it, and every name says which node of the tree it covers (§2.4.1).

```
(every geometry)                      bare
├── SingleDomain                      one field on one domain: not a tensor product
│   ├── Cartesian                     regular grids
│   │   ├── 1D
│   │   └── 2D
│   └── Healpix
└── TensorProd                        a product of SingleDomain blocks (Cartesian; Healpix with LF9)
```

- A geometry is a node of this tree; the leaves have the tags of `engines/_protocol.py` (`"1d"`, `"2d"`, `"healpix"`, `"tensor_prod"`), frozen in saved files.
- A geometry word names the geometry a computation acts on, a whole field or one block: `Cartesian`, `1D` and `2D` also cover the Cartesian blocks of a tensor product, and `TensorProd` names only what belongs to the product (multi-indices, joint scales, the loop over blocks, the composition).
- "1D" and "2D" always mean Cartesian: HEALPix data, though they lie on a surface, are never called 2D.
- An intermediate class of a family is created when it holds code shared by two leaves; inserting one renames no leaf.

**The hierarchy of classes.** [P] public, (i) internal; a class marked abstract cannot be built. A *brick* is a class held by a plan or by filters: the wavelet plans and filters, the bricks of the spectrum.

```
Data [P]                               root; holds the single-domain behaviour
├── DataCartesian (i)                  the hooks shared by 1D and 2D data
│   ├── Data1D [P]
│   └── Data2D [P]
├── DataHealpix [P]
└── DataTensorProd [P]                 its blocks: BlockSpecTensorProd (i)

WaveletOperator (i, abstract)          the only way to the wavelets and to the levels of the pyramid (§2.3)
├── WaveletOperatorSingleDomain (i)
└── WaveletOperatorTensorProd (i)      composes the operators of its blocks

WaveletPlan (i, abstract)
├── WaveletPlanSingleDomain (i, abstract) the fields shared by every single-domain plan, the low-pass filter included
│   ├── WaveletPlanCartesian (i)
│   └── WaveletPlanHealpix (i)
└── WaveletPlanTensorProd (i)          holds the plans of its blocks

WaveletFilters (i, abstract)           a tensor product holds a tuple of them, one per block
├── WaveletFiltersCartesian (i)
└── WaveletFiltersHealpix (i)

STPlan [P]                             the plans of STOperator and STOperatorTensorProd
├── STPlanSingleDomain (i)             holds a WaveletPlanSingleDomain and the spectrum brick
└── STPlanTensorProd (i)
STFilters [P]
├── STFiltersSingleDomain (i)
└── STFiltersTensorProd (i)

Bricks of the spectrum (i): SpectrumEstimatorPlanCartesian, SpectrumEstimatorFiltersCartesian,
SpectrumBinsCartesian, on 1D and 2D data; SpectrumEstimatorPlanTensorProd,
SpectrumEstimatorFiltersTensorProd, SpectrumBlockTensorProd, on their tensor products
```

The operators are `STOperator` [P], single-domain, and `STOperatorTensorProd` [P], its subclass; `Data` and `STOperator` are bare and single-domain, the documented exceptions of the public names to §2.4.1. The power spectrum is computed by the operators (`compute_PS`), with the bricks of the spectrum (transfer document, Part IV, §22, row of 26 November 2026, "The spectrum within `STOperator`").

**Planned classes.** Proposals of the register: the card may revise them, and its pull request turns them from planned to existing here.

| Card | Planned |
| --- | --- |
| LF10 | the four 2D estimators (their origin: [Appendix B.1](appendix_b_provenance.md#b1-sources-and-frozen-commits)) in every geometry, generalised directly ([§10.7.5](10_later_developments.md#1075-spectrum-estimators-in-n-dimensions)): the bricks of the spectrum, written once for every Cartesian grid since its engine for 1D data (`SpectrumEstimatorPlanCartesian`, which replaced the `2D` bricks, and the hook `_spectrum_grids` of `Data`), and since its engine for tensor products for every Cartesian block (`SpectrumEstimatorPlanTensorProd`, the spectrum brick of `STPlanTensorProd`) |
| LF24 | the HEALPix spectra: `SpectrumEstimatorPlanHealpix` |
| LF6 | the low-pass filter in every geometry: the low-pass fields of `WaveletPlanSingleDomain` read by every leaf; a hook `_lowpass` of `Data`, implemented by every leaf, HEALPix included |
| LF9 | HEALPix blocks in tensor products: `DataHealpix` gains the block capability and the hooks along a block's axes; the blocks of `WaveletPlanTensorProd` become `WaveletPlanSingleDomain`; names ending with a run (`…_healpix_tensor_prod`, §2.4.1) |
| LF88, LF61 | the borders and the missing pixels of the spectrum estimators, spectra on odd sizes: values and options of the Cartesian estimators; no class |
| LF8 | masks in tensor products: built in #378, the static maps of the product grid per history, `MaskMapsTensorProd` with the rules of each block, `BlockMaskRulesCartesianTensorProd`, in `estel.data._masks` beside `MaskMaps`; no class of the hierarchy; their cost, measured on the benchmark of step 2, is in the card (24 December 2026) |
| LF42 | masks per channel: a channel axis in the masks of every geometry; no class |
| LF34 | partitioned execution, every geometry (`DataHealpix(partition=…)` reserved today); no class |
| LF22 | optimised wavelets: new banks, in the module of banks of their geometry |
| LF51 | a study of kernels defined mathematically; no class |
| LF43, LF67, LF72, LF73 | on HEALPix data: an ellipsoid for the pixel centres, the edge of a partial sky, the tables cached on disk, a cheaper gradient; functions ending with `_healpix`, no class |
| LF44 | named blocks of tensor products: fields of `BlockSpecTensorProd` |
| LF75 | a real name for the HEALPix wavelet |
| W5, W6 | the notation of `docs/maths.md` and the vocabulary of the code: stems of names renamed through the table of §2.4.1 |
| W7 | the structure of `docs/maths.md`, and with it which bare maths IDs are general |
| a 3D geometry (none planned) | `Data3D` under `DataCartesian`; its bank in the Cartesian module of banks |

### 2.4 Code rules enforced in CI

Each rule is enforced by a mechanical check — `import-linter` contracts and a small AST checker in `tools/` — not by review:

| Rule | Check |
| --- | --- |
| `torch`, `jax`, `optax` imported only under `estel/backend/` | import-linter "forbidden" contract |
| `estel_rust` imported only under `estel/engines/` (step 2b) | import-linter "forbidden" contract |
| L2 never imports a `Data` subclass; it talks to the mother-class interface | import-linter contract `l2-mother-class-only`, of type `optional_forbidden` |
| Outside `estel.wavelets` and `estel.data`, nothing reaches the wavelets or the levels of the pyramid but through `WaveletOperator` (§2.3): no import of the banks of `estel.wavelets` or of the mask builders of `estel.data`, and no call to a hook of filtering or downsampling (`_conv`, `_downsample`, `_crop_weights`, and their forms along given axes, `_conv_along`, `_downsample_along`, `_crop_weights_along`) | import-linter contract; AST check |
| `estel._spec` imports NumPy only, and nothing from `estel` | import-linter contract `oracle-independence`, of type `allowlist` |
| No module of `estel` outside `estel._spec` imports `estel._spec`: the library shares no code with its oracle (§4.2). The contract does not see an import written in `estel/__init__.py` itself | import-linter contract `oracle-not-imported`, of type `optional_forbidden` |
| No `type(x).__name__ ==` comparisons, no assignment to `__class__` | AST check |
| No in-place array mutation in L1/L2, `spectra` included. The AST check catches a write into a subscript (`x[...] = ...`, `x[...] += ...`, in tuple and `for` targets too), `out=`, a method whose name ends in `_` (`.add_()`) and `inplace=` other than `False`; review (rule X3) covers the forms it cannot see, such as `x += y` on an array, `del x[...]` or `__setitem__`. The NumPy code that builds the static plan follows the rule too: it builds its arrays out of place, with `np.where` or `np.concatenate` | AST check; review (X3) |
| No contraction in L1 and L2, `spectra` included, but through the L0 primitive `matmul`, which runs at the highest precision on JAX: no `@`, and no `matmul`, `einsum`, `tensordot` or other contraction on a receiver other than NumPy and the backend (P5-06, #233) | AST check (`tools/check_layers.py`) |
| CI workflows: every action pinned to a full commit SHA with its version as a comment; every checkout with `persist-credentials: false`; an explicit top-level `permissions:` block (review rule E5); every required job runs the commands the tool lists for it, and `tier0.yml` does not run on a label (§5.3). Dependabot proposes the updates of pinned actions | `tools/check_workflows.py` |
| **Public vs internal.** Public names are exactly those listed in `api/manifest.json` and exported from `estel/__init__.py`. Internal functions live in private modules, named with a leading underscore (`spectra/_estimators.py`), with plain names inside; internal methods of public classes start with an underscore | `tools/api_manifest.py --check` fails if a name is reachable without an underscore, outside a private module, and not in the manifest |
| **Names.** Every internal name follows the tree of geometries (§2.4.1) | the rules a tool can decide: `tools/check_retired_names.py`, with the table `tools/renamed_names.toml`; the others in review |

**Why these rules, in plain terms:**

- **No class-name comparisons.** `type(x).__name__ == "Data2D"` compares the name of a class as a string. It breaks as soon as someone writes a subclass — a 1D class built on the 2D one, a tensor-product block — and the check silently rejects valid data or takes the wrong branch. The correct test is `isinstance`, or better, a capability the object declares.
- **No reassignment of `__class__`.** Changing an object's class after it is created means neither readers nor tools (type checkers, serialisation, JAX, `torch.compile`) can know what the object is. Take two hypothetical classes, `DataA` and `DataB`: an object built as a `DataA` that becomes a `DataB` when it is created is one class to its constructor and another to every reader. ESTEL composes instead: a tensor-product object holds one array and the geometry of each block, all on the same backend.
- **No in-place updates.** Writing into an existing array breaks JAX, which forbids it, and second-order differentiation in PyTorch. It also makes results depend on the order of calls.
- **No backend import outside L0.** This single rule is what keeps the JAX backend and the Rust engine possible. One stray `import torch` in the geometry code, and a JAX port becomes a rewrite.
- **Public or internal, visible in the code.** The frozen API is ESTEL's central promise, so users and agents must see from the code itself what they may rely on. A name that looks public will be used, and can then no longer change without a major version.

#### 2.4.1 Names

Every internal name follows the tree of geometries (§2.3.1). `tools/check_retired_names.py`, with the table of renamed names `tools/renamed_names.toml`, checks rules 1 and 2 (the order and the forms of geometry words), rule 3 for the names imported outside the modules of their geometry, rule 6, the lists of rule 7, the form of rule 9, the borrowed terms of rule 10, and rule 11 for the literal text of the messages of `src/estel/`, the oracle left out (a message that names an internal object opens with the phrase of rule 11); the meaning of a suffix, rules 4, 5 and 8, and what rule 11 asks beyond that text (names built at run time or that read as English words, messages the tool does not follow, and whether a message that opens with the phrase is really out of reach of the public API) are checked in review (`docs/agents/review_rules.md`).

1. **Order.** `<Kind><Role><Geometry>`, the kind being what the object is about (`ST`, `Wavelet`, `Spectrum`, `Data`) and the role what it is (`Plan`, `Filters`, `Operator`, `Bins`): a class `WaveletPlanHealpix`, a function `stencils_healpix`, a constant `KERNEL_SIZE_HEALPIX`, a module `_tables_healpix.py`. The geometry is the last word, or the last run (rule 4); the other words keep their order. This holds for the definitions of `src/estel/` (the oracle included), `tests/`, `tools/` and `bench/`, methods and fields included. Two exceptions with their own form: test function names are sentences, and benchmark labels are `<geometry>-<variant>-<size>`; the four benchmark labels of step 1 keep their names (rule 7).
2. **The suffix is the smallest node of the tree that covers everything the name does**; a bare name covers every geometry. Forms: `SingleDomain`, `single_domain`, `SINGLE_DOMAIN`; `Cartesian`, `cartesian`, `CARTESIAN`; `1D`, `1d`, `2D`, `2d`; `Healpix`, `healpix`, `HEALPIX`; `TensorProd`, `tensor_prod`, `TENSOR_PROD`; in maths IDs `HEALPIX`, `TENSORPROD`; in labels and anchors `tensor-prod`. Never abbreviated, and no other spelling: the abbreviations of HEALPix and of the tensor product, and the tensor product written in full, are retired in every identifier, test names, file names and labels included; the tool lists them (`RETIRED_WORDS` in `tools/check_retired_names.py`).
3. **Modules.** A module is either of one geometry (its path names it) or bare. A name defined in a module of one geometry carries that geometry if and only if it is used outside the modules of that geometry; inside them the module says it. A name of a bare module that covers only part of the tree says which part. A method that overrides another keeps its name. In `tests/`, `tools/` and `bench/`, rules 1, 2 and 10 apply, and names fixed by another program (`pytestmark`, the fixtures of `conftest.py`, the interface of the parity cases) never change.
4. **Two geometries.** A final run, from the block to the product (`orientations_healpix_tensor_prod`); blocks of several geometries in the order of the data, joined by `_`.
5. **Roles are bases.** A type that generic code names in its annotations is a base of the hierarchy; a concrete class of one geometry is never the type of another.
6. **An old name never has two meanings at once.** It comes back with a new meaning only after it has disappeared entirely: renamed by script in one commit, its absence checked by the tool on that commit, then reintroduced by hand in a later commit; the table records both steps.
7. **Closed lists only.** No list of exempted project names. The tool holds commented lists: the names of the published HEALPix convention (Górski et al. 2005: `nest2xyf`, `xyf2nest`, `xyf2ang`, `ring2nest`), never a code source (§1.5, F23); package names (`healpix_analyse`, healpy, healpix-geo, `optax`); names fixed by another program; history (the archived decision log, transfer document, Part IV, §22; `docs/register/decisions.md`, `changes/`, `bench/results/`); the predecessor library's own names, cited by the text, and the reserved public `plot.nyquist_filter` (transfer document, Part II, §12.10); the four benchmark labels of step 1; `INSTRUMENTS` (the tool of names, its table, the proof and their tests, which name old names on purpose); `RESERVED_MODULES` (the modules an import contract names that do not exist yet: `estel_rust`, `optax`, `estel.diagnostics`, each with its reason). A new entry in any of them needs the maintainer's approval (transfer document, Part IV, §22, row of 27 November 2026).
8. **"geometry"** names a node of the tree, and, in the fixed phrases "L1 geometry" and "geometry hooks", the layer and the hooks a geometry provides; the tables of pixels are "tables" or "stencils", and the shapes of the levels of the pyramid are "levels".
9. **Maths IDs** read `M-<TOPIC>[-<VARIANT>]*[-<GEOMETRY>]*`, the geometry in the forms of rule 2 (`1D`, `2D`, `HEALPIX`, `TENSORPROD`), digits in a topic only for named quantities (S1 to S4, W1). Which bare IDs are general is decided with the structure of `docs/maths.md` (W7). An ID defined in `docs/maths_step2.md` takes this form when it enters `docs/maths.md`.
10. **Borrowed terms.** A term borrowed from the predecessor library is retired in identifiers and paths. In prose it survives only in a quote, marked as such. Appendix B lists it, with the words ESTEL uses instead. The marker and the list of borrowed terms are in Appendix [B.7](appendix_b_provenance.md#b7-borrowed-terms) (decision of 1 December 2026, [decisions.md](decisions.md)).
11. **Messages** name public names only. A message that only an inconsistency of ESTEL can trigger opens with "an internal inconsistency of ESTEL: report it as a bug, with …"; after that phrase it may name internal objects, for the developer who fixes it.
