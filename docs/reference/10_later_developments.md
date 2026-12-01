<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## 10. Later developments

<!-- E: from Part III (its opening paragraph); edit: "Nothing in this part is implemented before 1.0.0" becomes the rule after 1.0.0 (each item lands on main as the new behaviour when done, ships in the next 1.x release, drops the previous defaults at once; step 2b ends with 2.0.0); the compact layout (§10.5) is the exception, built in 1.0.0 and described here as the base of the later optimisations -->

### 10.1 The register of later features

<!-- E: from Part III §16; edit: a pointer to docs/register/ (one card per entry, the generated view, its decision log docs/register/decisions.md), without "Since 20 November 2026"; how a new card enters (golden rule 16) -->

### 10.2 Steps 2a, 2b and 3

<!-- E: from Part III §19.13; edit: "no behaviour of STL is kept" and "removes the STL parity tests it breaks" dropped (the parity tests are retired at 1.0.0); the last paragraph (the reorganisations of step 1, T2.11, T2.12, T2.15) moves to the archive -->

### 10.3 The JAX backend

<!-- U: from Part III §17 (heading only) -->

#### 10.3.1 Scope

<!-- U: from Part III §17.1 -->

#### 10.3.2 What 1.0.0 already guarantees

<!-- E: from Part III §17.2 (title "What step 1 already guarantees"); edit: "step 1" becomes "1.0.0", "from phase P1" dropped -->

#### 10.3.3 Points specific to JAX

<!-- U: from Part III §17.3 -->

#### 10.3.4 HEALPix on JAX

<!-- R: from Part III §17.4; rewrite: the HEALPix tables already run on every backend (§9.1); what remains for JAX, without `TorchGeometry` and healpix-analyse (Appendix B.2) -->

#### 10.3.5 Exit criteria

<!-- U: from Part III §17.5 -->

### 10.4 The Rust engine

<!-- R: from Part III §18 (title "The Rust engine, from STL-Dev-MPI"); rewrite: the opening paragraph states the decisions (one repository, an engine and not a backend, capabilities declared) without the name of the source repository and of the integration note, which go to Appendix B.1 -->

#### 10.4.1 What the Rust code is

<!-- R: from Part III §18.1 (title "What STL-Dev-MPI is"); rewrite: what the Rust code computes (mean, var, S1–S4 and their exact gradient through hand-written VJPs, block by block, CPU, GPU and MPI) and the table of its crates with their place in ESTEL; its origin (a port of a block-wise pyramid engine, its commit) goes to Appendix B.1 -->

#### 10.4.2 Integration rules

<!-- E: from Part III §18.2; edit: citations rewritten (Part II §11 becomes §9.3); the rules unchanged -->

#### 10.4.3 MPI

<!-- E: from Part III §18.3; edit: the reserved interfaces cited as §9.2; the table of timings kept, its source named in Appendix B.1 -->

#### 10.4.4 HEALPix spectra in Rust

<!-- E: from Part III §18.4; edit: the comparison with healpy kept; no mention of the predecessor -->

#### 10.4.5 Capability roadmap of the Rust engine

<!-- U: from Part III §18.5 -->

#### 10.4.6 The scope of the Rust engine, re-examined

<!-- R: from Part III §18.6; rewrite: the gain of a hand-written adjoint measured against automatic differentiation of the Python engine, not against the predecessor; the proposal of LF3 unchanged -->

### 10.5 The compact layout

<!-- R: from Part III §19 (title "Compact coefficient layout"); rewrite: the layout as built in 1.0.0 (T2.15), the principle (compute on structured arrays, store in a flat compact buffer, never mix the two) unchanged; "STL's full-grid storage, used until then" becomes "the full-grid storage, a view built on demand" -->

#### 10.5.1 Where the predictable NaNs come from

<!-- R: from Part III §19.1; rewrite: the shape of a full-grid S4 stated as ESTEL's full-grid view, not as the predecessor's allocation; the four sources of waste unchanged -->

#### 10.5.2 Two representations

<!-- U: from Part III §19.2 -->

#### 10.5.3 Level-wise Gram products

<!-- U: from Part III §19.3 -->

#### 10.5.4 `Layout` and `Segment`

<!-- E: from Part III §19.4; edit: the code block checked against the code of 1.0.0 -->

#### 10.5.5 Full-grid views

<!-- U: from Part III §19.5 -->

#### 10.5.6 Reductions as static linear maps

<!-- U: from Part III §19.6 -->

#### 10.5.7 What the compact layout does not solve

<!-- U: from Part III §19.7 -->

#### 10.5.8 The canonical set

<!-- R: from Part III §19.8; rewrite: the conjugate duplicates and the two channel orders described as what 1.0.0 stores; options (a) and (b) without "STL's set"; the decision stays with LF20 (step 2a) -->

#### 10.5.9 Where the conversion is written

<!-- E: from Part III §19.9; edit: "it comes with the compact layout, in step 1 (Part II §15.2)" becomes "it is written in" the modules of 1.0.0 -->

### 10.6 Where time and memory go

<!-- new: groups Part III §19.10 and §19.11, the measurements and the optimisations left for step 2 -->

#### 10.6.1 The cost of the computation

<!-- R: from Part III §19.10 (title "Where time and memory go"); rewrite: the counts kept, measured on ESTEL's loop (the italic note on "a NumPy reconstruction of STL's loop" goes to Appendix B.4) -->

#### 10.6.2 Optimisations, by leverage

<!-- E: from Part III §19.11; edit: "The Gram form and the trials of phase P3, done in step 1 (§19.14)" becomes a pointer to the archive (docs/transfer/part3.md, §19.14) -->

#### 10.6.3 What does not pay

<!-- U: from Part III §19.11, "What does not pay" -->

### 10.7 New mathematics

<!-- E: from Part III §20; edit: a pointer to docs/maths_step2.md, where each item of step 2a is written ahead with its M- IDs, then moves to docs/maths.md and _spec when it is implemented (§4.1); the subsections keep the design of each item and its card -->

#### 10.7.1 Low-pass filters everywhere, including S3/S4

<!-- E: from Part III §20.1; edit: "not only in tensor products, as in STL" becomes "not only in tensor products, as in 1.0.0"; the STOC deliverable cited from Appendix B.1 -->

#### 10.7.2 Positive spectrum estimator for non-periodic data

<!-- U: from Part III §20.2 -->

#### 10.7.3 NaN masks in tensor products

<!-- U: from Part III §20.3 -->

#### 10.7.4 HEALPix blocks in tensor products

<!-- U: from Part III §20.4 -->

#### 10.7.5 Spectrum estimators in N dimensions

<!-- E: from Part III §20.5; edit: "the v1.6.0 estimators" become "the four estimators of 1.0.0" (their origin in Appendix B.1); "the class-name check that today rejects 1D and tensor-product data" replaced by the error 1.0.0 raises (LF23) -->

#### 10.7.6 Wavelet optimisation

<!-- U: from Part III §20.6 -->

#### 10.7.7 Canonical set and gradients through the reference

<!-- E: from Part III §20.7; edit: §19.8 becomes §10.5.8 -->

#### 10.7.8 Exact translation invariance

<!-- R: from Part III §20.8; rewrite: the downsampling of 1.0.0 (M-DOWN, OP-2) described as ESTEL's, not as the predecessor's -->

#### 10.7.9 The partial order of tensor-product scales

<!-- R: from Part III §20.9; rewrite: the componentwise order as ESTEL 1.0.0 defines it (M-IDX-TENSORPROD), not as the predecessor's -->

#### 10.7.10 Joint design of the smoothing kernel and the wavelets

<!-- U: from Part III §20.10 -->

#### 10.7.11 Centred covariances

<!-- R: from Part III §20.11; rewrite: "STL computes raw second moments" becomes "1.0.0 computes raw second moments (OP-36)"; the rules unchanged -->
