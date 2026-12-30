# AGENTS.md — `tests/reference/` (reference values)

<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

Read the root `AGENTS.md` first; these rules add to it.

- **Protected.** The stored inputs and outputs (`*.npz`) and `MANIFEST.sha256` need CODEOWNER approval. `MANIFEST.sha256` is checked in CI: a change to a reference file without a `STATISTICS_REFERENCE` bump fails, whatever `project.version` the pull request declares; the bump needs CODEOWNER approval and at least a minor (#339). Before 1.0.0 the change was only reported.
- **Values are regenerated only by a human**, with `tools/make_reference.py`, from the `_spec` oracle in float64. Never write, regenerate or edit a reference file yourself, and never loosen `tests/tolerances.toml`. The synthesis references of card W2 (`tests/reference/synthesis/`, with a `MANIFEST.sha256` of their own, versioned by `SYNTHESIS_REFERENCE`) are the exception to the oracle: syntheses have none, so their references come from ESTEL itself, one run per backend (PyTorch and JAX, compared each with its own), on CPU in float64, still generated only by a human with `tools/make_reference.py` (reference, §5.1). A change to one of them without a `SYNTHESIS_REFERENCE` bump fails as above.
- **If a reference test fails, stop.** Report the failing coefficients (family, indices, observed and expected values, tolerance) in an issue. A change that alters a reference value needs a `STATISTICS_REFERENCE` bump and a human decision. A task of a card that changes values follows `docs/agents/value_changes.md` instead: its pull request lists the coefficients it changes, and a maintainer regenerates the references.
- Comparisons use normalised coefficients and the tolerances of `tests/tolerances.toml`, per dtype, device class and family. The synthesis references compare the losses and the fields as they are, in float64 only, with the rows `[synthesis.float64.<device>]`.

Summary: `docs/agents/testing.md`. Source: reference, §5.1–§5.3 (`docs/reference/`).
