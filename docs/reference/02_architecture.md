<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## 2. Architecture

<!-- U: from Part I §2 -->

### 2.1 Layers

<!-- E: from Part I §2.1; edit: "the only one in step 1" becomes "the only one until the Rust engine (step 2b)"; the Rust engine is "the Rust engine (§10.4)", without the name of the repository it comes from; the citation of the inventory of primitives (Part II §12.3) becomes `src/estel/backend/` and its conformance suite -->

### 2.2 Multi-backend strategy

<!-- U: from Part I §2.2 -->

#### 2.2.1 The primitive layer (L0)

<!-- E: from Part I §2.2.1; edit: the row `torch/` cites the HEALPix operations as §9.1, not as "of step 1 (Part II §9.3)" -->

#### 2.2.2 Static plans

<!-- U: from Part I §2.2.2 -->

#### 2.2.3 Backend selection

<!-- U: from Part I §2.2.3 -->

#### 2.2.4 Engines

<!-- E: from Part I §2.2.4; edit: the Rust engine cited as §10.4, "arrives in step 2b"; "Why the Rust code is an engine, not a backend" says what makes the Rust engine fast without naming the repository it comes from -->

#### 2.2.5 Roll-out

<!-- E: from Part I §2.2.5; edit: the row "Step 1 (1.0.0)" becomes "1.0.0" (what ships), the row "Step 2" splits into 2a (JAX stable, §10.3) and 2b (Rust engine, §10.4) -->

### 2.3 Object model

<!-- R: from Part I §2.3; rewrite: each bullet states ESTEL's rule alone: masks are static (not "as in STL"); the convolution history is plan data; an operator is a frozen plan plus a pure function; one way to say each option (review rule A6); geometry through the wavelet operator; one entry point per object, `estel.STOperator(data, ...)`; class names in PEP 8; the mother class is the simple case, with the hooks of the subclass named here instead of cited from Part II §12.6. The contrasts with the predecessor (`data.get_ST_op()`, `ST_Operator`, `conv_history`, options set twice) go to Appendix B.3 -->

#### 2.3.1 Geometries and the hierarchy of classes

<!-- E: from Part I §2.3.1; edit: drop the history of phase P7 (first paragraph); the tree, the tables and the exceptions unchanged; the row LF10 cites §10.7.5 -->

### 2.4 Code rules enforced in CI

<!-- E: from Part I §2.4; edit: "No class-name comparisons" and "No reassignment of `__class__`" keep the rule and its reason, with a neutral example instead of the predecessor's class names; the review IDs (P5-06, …) and issue numbers kept -->

#### 2.4.1 Names

<!-- E: from Part I §2.4.1; edit: drop "(both from T7.2)" and the phase history; rule 10 states that a term borrowed from the predecessor library is marked as such and listed in Appendix B; the literal marker and the list of borrowed terms live in Appendix B.7, not in this text (decision of 1 December 2026, decisions.md) -->
