<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## 3. Numerical coding rules

<!-- U: from Part I §3 -->

### 3.1 Functional, JAX-ready style

<!-- E: from Part I §3.1; edit: the opening paragraph in the present tense (the rules hold for L1 and L2; the JAX backend passes the conformance suite and CI runs the tests on both backends), without "from the first commit of step 1" and "from phase P1"; rule 6 without "as STL's _semicomplex_conv already does"; rule 8 states the loop rule after 1.0.0 (a reorganisation of the loop keeps every value within the tolerances of the reference values and shows its gain on the benchmark, §6.3) instead of the step-1 rule on the predecessor's loop -->

#### 3.1.1 The scattering loop without in-place updates

<!-- R: from Part I §3.1.1; rewrite: the code example keeps only ESTEL's "compute, collect, assemble" half; the opening sentence explains why preallocation and writes in place are excluded (JAX arrays are immutable; in-place writes break second order in PyTorch) without the predecessor; "every coefficient STL computes" becomes "every coefficient of the plan"; T2.12 cited as "the Gram form (§10.5.3)" -->

### 3.2 Differentiation contract

<!-- U: from Part I §3.2 -->

#### 3.2.1 Why second order

<!-- U: from Part I §3.2.1 -->

#### 3.2.2 Guarantees

<!-- E: from Part I §3.2.2; edit: the column headers "PyTorch (step 1)" and "JAX (experimental from P1)" become "PyTorch" and "JAX (experimental in 1.0.0; stable with LF1)" -->

#### 3.2.3 Implementation rules

<!-- E: from Part I §3.2.3; edit: drop the mention of the predecessor; the rules unchanged -->

#### 3.2.4 Engines and differentiation order

<!-- E: from Part I §3.2.4; edit: "The Rust engine, from STL-Dev-MPI," becomes "The Rust engine"; Part III §18.2 becomes §10.4.2 -->
