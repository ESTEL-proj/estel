# Review rules for ESTEL

<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

Before opening a pull request, its author launches an independent reviewer, a fresh agent that applies
these rules to the diff (`AGENTS.md`, golden rule 17); an AI review in CI is card W10 of the register.
The review never blocks; every rule that can be checked mechanically is also a CI check (reference, §2.4
and §5.3).

These rules are written for ESTEL. Their structure and many of their ideas come from the GRID4EARTH review
rubric for healpix-geo and xdggs (github.com/GRID4EARTH/review-rules, commit `d38b775`); the IDs are kept so
that the two can be compared. Rules that only made sense for healpix-geo are dropped; rules X1 to X11 are
specific to ESTEL.

Each finding names its rule ID and a severity:

- **must-fix**: a defect, or a breach of an X rule; the PR should not merge as is;
- **should-fix**: a real problem that can be fixed in a named follow-up (rule E2);
- **suggestion**: a matter of taste or polish.

## A. API design and scope

- **A1. Keep the public namespace minimal.** Prefer one function that accepts several input shapes over
  several functions. Do not add public API without a known user. Anything public is in `api/manifest.json`.
- **A3. Match the shape of the existing API.** A new function follows the conventions of its neighbours:
  argument order and names, return types, module placement, shared parameter descriptions copied verbatim.
- **A4. Terminology.** Follow the names of `docs/maths.md` and of the reference (`docs/reference/`). For HEALPix,
  use the healpix-geo vocabulary: `depth` (not `nside`), NESTED ordering, `cell_ids`.
- **A6. One way to say it.** No redundant parameters, no aliases, no option that can be set both at
  construction and at call time (reference, §2.3).
- **A7. Backwards compatibility follows the version rules.** Within a major version the public API does not
  break (reference, §7); experimental, reserved interfaces may change through a major version.
- **A8. Respect the library boundary.** ESTEL computes scattering statistics, spectra and simple syntheses.
  Applications (component separation, inverse problems) live downstream. Point to a separate package when
  something is out of scope.
- **A9. Reuse before reimplementing.** If NumPy, the Array API, PyTorch or JAX already provide it, use it.
  Do not add a direct dependency for something an existing one already gives (reference, §1.6).
- **A10. Options are keyword-only.** Data comes first and positionally; everything else comes after `*`.
- **A11. One dtype contract.** float32 by default, float64 on request, complex results as complex; dtypes are
  fixed once, at construction, and never silently changed (reference, §3.1, rule 7).

## B. Implementation

- **B1. Validate once, at one layer.** Inputs are validated when a `Data` object or an operator is built, not
  again in every function. Validation errors say what to do next (X8).
- **B3. No optimisation without measurement.** Caching, fused kernels, avoided allocations or reorganised
  loops need a benchmark (reference, §6.3). Suggest the simple version first.
- **B4. No debug code.** No `print`, no `breakpoint`, no assertion used for debugging, no commented-out code
  "for later". Errors a user can trigger are exceptions with an actionable message.
- **B5. Dependency hygiene.** Heavy or optional packages are imported lazily, with a clear `ImportError`
  message. Every new dependency is justified in the PR; transitive dependencies are not listed.
- **B6. Remove repetition with the language's idiom.** A repeated construction becomes a helper or a default;
  a repeated helper becomes a method of the mother class.
- **B7. Change the function, don't wrap it.** When all callers are in this repository, modify the function
  instead of adding a wrapper around it.
- **B8. Correct numeric conventions.** Normalisations, index ranges and conventions follow `docs/maths.md`
  exactly, including STL's conventions reproduced in step 1 (its open points OP-n).
- **B9. Typing conventions.** Use modern annotations; do not annotate `cls`; use `Self` for the return type of
  class methods.
- **B10. Right for the reason it claims.** A result that is correct only by coincidence (a no-op
  transformation, a filter that never filters, a default that hides a mismatch) is a defect, even when the
  output is right. Name the condition under which it would break.

## C. Tests

- **C1. Group tests per function in a class** (`TestFunctionName`) once there are more than two.
- **C2. Test the unit, not the dispatcher.** Call the lowest-level public entry point; keep high-level tests
  few and small.
- **C3. Dummy data in tests signals an API problem.** An object built only to satisfy a signature suggests
  the API should change.
- **C4. Expected values.** Explicit expected values for small cases; the `_spec` oracle for full cases.
- **C5. No references to removed code.** Tests and comments do not mention superseded implementations.
- **C7. Tests assert properties of ESTEL.** A test that only checks a reference implementation (STL, healpy,
  NumPy) adds nothing, unless it says why it is there.
- **C8. Parametrize.** `pytest.mark.parametrize` with readable ids; no loops inside test bodies; fixtures only
  where they do not hide the inputs.
- **C9. Expected errors are parametrised** next to the valid cases, with `pytest.raises(..., match=...)`.
- **C10. Tolerances.** Default tolerances, or values from `tests/tolerances.toml` with a comment citing it;
  variables named `actual` and `expected`.
- **C11. Tests are as short as possible** (reference, §5.4; golden rule 13). A new test runs in under 1 second,
  on the smallest data that exercises the behaviour (for example 16 x 16 or 32 x 32 pixels, J = 2 or 3); one
  that cannot is marked `slow`, with the reason in its docstring (`Slow: ...`). Large configurations,
  second-order gradients and a second dtype for tests of logic belong to the full tier; mark `dtype` only a
  test of dtype propagation or precision. Check that no existing test already covers the behaviour. A PR that
  makes the fast tier slower by more than 10 % says why in its description, with the before and after
  times; flag it as must-fix otherwise. CI enforces the per-test budget and the total budget of the fast
  tier; this rule covers what it cannot see: data larger than needed, duplicated coverage, a misplaced mark.

## D. Documentation

- **D1. numpydoc, checked by a linter.** Do not spend review effort on docstring format; review content.
- **D2. Reference pages list, guides explain.** Explanations go to the user guide; examples go to docstrings.
- **D3. Precise terminology.** Use the terms of `docs/maths.md` and of the glossary (reference, Appendix A,
  `docs/reference/appendix_a_glossary.md`).
- **D4. Claims match what is implemented.** Do not describe more than the code does.
- **D5. Delete rather than defer.** No placeholder pages, outdated paragraphs or filler sentences.
- **D6. Structure follows the reader.** The recommended entry points come first; advanced APIs later.
- **D7. Links and credits.** Cross-reference with the documentation tool's syntax; credit ported code and
  upstream work accurately (STL, healpix-analyse, STL-Dev-MPI, `NOTICE`).
- **D9. Examples use their results.** A call whose return value is discarded reads like an in-place
  operation: assign and use it, or remove it.
- **D10. Stay within the library's competence.** Keep advice outside scattering statistics to one sentence.
- **D11. English, and no typos** in prose, headings and messages.
- **D12. Every public function has a docstring,** listing the `M-` IDs of `docs/maths.md` it implements.

## E. Pull-request hygiene

- **E1. One topic per PR, branched from `origin/main`.** Mixed PRs are split. A pull request per geometry of a
  card that changes values branches from the card's integration branch (`docs/agents/value_changes.md`).
- **E2. Name the follow-up explicitly.** Anything out of scope is called out as a separate PR or issue, with
  what it would contain.
- **E3. Merge pragmatically.** When only small issues remain, say so and merge with named follow-ups;
  unrelated CI failures are stated as unrelated.
- **E5. Workflow hygiene.** GitHub Actions pinned to a commit SHA with a version comment; checkouts with
  `persist-credentials: false`; minimal `permissions` per job.

## Rust (`rust/`, step 2)

These apply in `rust/`, whose local `AGENTS.md` repeats them:

- **A5. Type safety.** Options crossing the Python/Rust boundary are enums parsed once; internals stay
  private to the crate.
- **B2. One parallelism mechanism.** Use the crate's shared parallel-execution helper; custom parallelism
  needs profiling evidence.
- **C6. One `#[test]` per behaviour.**
- **D8. Rust doc comments describe the crate**, referring to items by crate path, not by source file.
- **E4. Package layout.** Mirrored scalar, vectorised and binding layers with identical file names; `mod.rs`
  files only list modules.

## X. ESTEL-specific rules

- **X1. Reference values.** No change to the reference values (`tests/reference/*.npz`, `MANIFEST.sha256`)
  without a bump of `STATISTICS_REFERENCE` and CODEOWNER approval (reference, §5.3 and §7.2); no value of
  `tests/tolerances.toml` raised, and no row of it removed, without the label `test-change`, which only a
  maintainer sets (reference, §5.3).
- **X2. Backend purity.** No `torch`, `jax` or `optax` import outside `src/estel/backend/`; no `estel_rust`
  import outside `src/estel/engines/`.
- **X3. Functional style.** No in-place updates in L1/L2, the NumPy plan builders included; no control flow
  on array values; static shapes (reference, §3.1).
- **X4. Second order.** The Python engine stays differentiable twice on PyTorch and JAX: safe modulus, masks as
  weights, no `custom_vjp` (reference, §3.2).
- **X5. Storage discipline.** No full-grid, NaN-filled tensor inside the computation; full-grid views are for
  output only.
- **X6. Mathematics, oracle and tests in sync.** Every `M-` ID of `docs/maths.md` has a `_spec` function and a
  test, and the reverse; an oracle function written ahead of its engine cites its ID in `docs/maths_step2.md`
  instead (`docs/agents/value_changes.md`).
- **X7. Version impact.** The declared bump matches the change (reference, §7.2).
- **X8. Actionable errors.** Every error message says what to do next.
- **X9. Step discipline.** A new capability enters only through its card in the register of later features
  (`docs/register/`), within the scope that card and its decisions set; a PR that adds a capability no card
  names, or goes beyond its card, is must-fix (reference, §1.3; `AGENTS.md`, golden rule 11).
- **X10. Public or internal.** New names are either in `api/manifest.json` or private: in a private module, or
  with a leading underscore (reference, §2.4).
- **X11. Names.** Reference, §2.4.1 gives the rule of names; `tools/check_retired_names.py` checks what a tool
  can decide. Review checks the rest: the suffix is the smallest node of the tree of geometries that covers
  what the name does, read from its body, in bare modules too (rules 2 and 3); two geometries form a final
  run, from the block to the product (rule 4); a type that generic code names is a base, never a concrete
  class of one geometry (rule 5); "geometry" names a node of the tree, tables are "tables" or
  "stencils", levels "levels" (rule 8). Rule 11: the tool refuses a literal message that names an internal
  object without the opening "an internal inconsistency of ESTEL: report it as a bug"; review checks
  what it cannot see: names built at run time (`type(self).__name__`) or that read as English words,
  messages it does not follow (a local variable, an exception a helper returns, `assert`), and
  that a message with the opening is really out of reach of the public API (a user's call reaching it
  gets public names and what to do instead).
