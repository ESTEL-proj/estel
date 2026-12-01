# The ESTEL reference

<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

The reference describes ESTEL on its own terms: what it computes, how it is built, the rules every change follows, and what comes after 1.0.0. With [`docs/maths.md`](../maths.md), it is what agents and users read. It replaces the transfer document ([`docs/transfer/`](../transfer/README.md)), which recorded how ESTEL 1.0.0 was built from its predecessor; the transfer document is archived in place, frozen at 1.0.0, and [MAPPING.md](MAPPING.md) gives, for each of its headings, the section of the reference it moved to.

**Status: skeleton** (task T8.2, step 1). Every file has its headings in their final numbering; under each heading, a comment names the source of its text and how it is carried over. Only the preamble and §8 are written in full. The comments read `<!-- U: from … -->` (unchanged), `<!-- E: from …; edit: … -->` (edited), `<!-- R: from …; rewrite: … -->` (rewritten without naming the predecessor) or `<!-- new: … -->`. Citations of the transfer document inside the carried text are rewritten through [MAPPING.md](MAPPING.md); "Part I, §3.1" becomes "§3.1", since §1 to §8 keep the numbering of Part I.

## Contents

| File | Section |
|---|---|
| [`00_preamble.md`](00_preamble.md) | Preamble: what ESTEL is, the multi-backend strategy, the safeguards, how to read the reference, the steps after 1.0.0 |
| [`01_principles.md`](01_principles.md) | 1\. Principles: 1.1 Purpose and scope · 1.2 A library maintained by agents · 1.3 Two-step development · 1.4 Design for what comes next · 1.5 Licensing · 1.6 Supported versions and dependencies |
| [`02_architecture.md`](02_architecture.md) | 2\. Architecture: 2.1 Layers · 2.2 Multi-backend strategy (2.2.1 The primitive layer (L0) · 2.2.2 Static plans · 2.2.3 Backend selection · 2.2.4 Engines · 2.2.5 Roll-out) · 2.3 Object model (2.3.1 Geometries and the hierarchy of classes) · 2.4 Code rules enforced in CI (2.4.1 Names) |
| [`03_numerical_rules.md`](03_numerical_rules.md) | 3\. Numerical coding rules: 3.1 Functional, JAX-ready style (3.1.1 The scattering loop without in-place updates) · 3.2 Differentiation contract (3.2.1 Why second order · 3.2.2 Guarantees · 3.2.3 Implementation rules · 3.2.4 Engines and differentiation order) |
| [`04_mathematics.md`](04_mathematics.md) | 4\. Mathematics: 4.1 `maths.md` as an executable specification · 4.2 The oracle `_spec` · 4.3 Outline of `maths.md` |
| [`05_tests.md`](05_tests.md) | 5\. Tests, reference values, tolerances: 5.1 Test families · 5.2 Tolerances · 5.3 Protection of reference values · 5.4 Test speed: the fast and the full tier |
| [`06_ci.md`](06_ci.md) | 6\. CI, GPU access, benchmarks: 6.1 Tiers · 6.2 Constrained GPU access from CI · 6.3 Benchmarks |
| [`07_versioning.md`](07_versioning.md) | 7\. Versioning and merge policy: 7.1 Version numbers · 7.2 Computing the required bump · 7.3 Merging |
| [`08_context_files.md`](08_context_files.md) | 8\. Context files for agents: 8.1 Mirrored files · 8.2 Golden rules · 8.3 Review rules · 8.4 Tuning prompts |
| [`09_version_1.md`](09_version_1.md) | 9\. ESTEL 1.0.0: 9.1 Scope · 9.2 Interfaces reserved for later steps · 9.3 Package tree · 9.4 Tags |
| [`10_later_developments.md`](10_later_developments.md) | 10\. Later developments: 10.1 The register of later features · 10.2 Steps 2a, 2b and 3 · 10.3 The JAX backend · 10.4 The Rust engine · 10.5 The compact layout · 10.6 Where time and memory go · 10.7 New mathematics |
| [`11_risks.md`](11_risks.md) | 11\. Risks: 11.1 Open risks · 11.2 Risks closed with 1.0.0 |
| [`decisions.md`](decisions.md) | Decision log of the reference, from its first draft (1 December 2026) on |
| [`appendix_a_glossary.md`](appendix_a_glossary.md) | Appendix A — Glossary |
| [`appendix_b_provenance.md`](appendix_b_provenance.md) | Appendix B — Provenance and references: B.1 Sources and frozen commits · B.2 Code ported, and its licence · B.3 What was not carried over · B.4 The parity report · B.5 Where the first reference values come from · B.6 Tools and standards · B.7 Borrowed terms |
| [`MAPPING.md`](MAPPING.md) | The headings of the transfer document, and where each moved (it quotes them, and so names the predecessor, as Appendix B does) |

The mathematics are not in this folder: [`docs/maths.md`](../maths.md) defines what ESTEL computes, with the `M-` IDs that `estel._spec` implements, and [`docs/maths_step2.md`](../maths_step2.md) holds the mathematics proposed for step 2. The register of later features is [`docs/register/`](../register/README.md). The public names are those of `api/manifest.json`; their docstrings and the API pages of the user documentation describe them, and the reference does not list them again.

## How it changes

- These files are protected paths (CODEOWNERS). They change only through pull requests that a maintainer requests and merges.
- Agents never change them on their own initiative. When an agent finds the reference ambiguous or wrong, it opens an issue (`AGENTS.md`, golden rule 10).
- A decision that changes the reference is recorded in [decisions.md](decisions.md), in the same pull request; the decisions taken before 1.0.0 stay in the archived log (`docs/transfer/part4.md`, §22).
- §1 to §11 keep their numbers: a new section takes the next free number, and a section that goes away keeps its number, with a line saying where its content went. Citations stay valid.
- The history of the reference is the git history of these files.
