<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## Preamble

<!-- R: from Overview, Preamble; rewrite: written in full (T8.2), the predecessor named only in Appendix B -->

**ESTEL — Estel is a Scattering Transform Exquisite Library.** ESTEL is a Python library for **scattering-transform statistics**. These statistics summarise a field — an image, a time series, a map of the sky, a space–time cube of ocean temperature — by a few thousand numbers. Those numbers capture its textures, filaments and intermittent bursts, far beyond what a power spectrum sees. The same statistics also let one **synthesise** new fields that share them: realistic surrogates to test a method, to fill gaps in data, or to build generative models. ESTEL computes them on 1D and 2D grids, on the sphere in HEALPix, and on tensor products of 1D and 2D domains, such as space × time.

**A library maintained by agents.** ESTEL is developed largely by AI coding agents, without human review of each change. That only works because the structure is fixed in advance, every rule that can be checked by a machine is checked in CI, and the numbers the library produces are protected. Humans decide where judgement is needed: the mathematics, the reference values, major versions, the policies (§1.2).

**The multi-backend strategy.** Running one library on several computing backends — PyTorch, and JAX, experimental in 1.0.0 — and later on a compiled engine is the most critical design point of ESTEL. It rests on three mechanisms (§2.2):

1. **One thin primitive layer.** Only about twenty low-level functions touch a backend: convolution along chosen axes, padding, weighted gathers, sums by segment, random numbers, differentiation helpers. Everything above them — geometry, scattering loop, statistics, synthesis — is written once, in plain Python. Supporting a new backend means implementing these functions and passing their conformance tests.
2. **Static plans.** Everything that depends only on sizes and parameters is computed once, in NumPy, when an operator is built: wavelet kernels, border masks, index tables, stencils on the sphere. The backend then only runs arithmetic. This is what lets JAX compile the computation, and what keeps the code identical across backends.
3. **Interchangeable engines.** The whole computation is run by an *engine*, chosen with `engine=`. The **Python engine** runs the code described above, on PyTorch or JAX (chosen with `set_backend()`); it is the readable reference and covers everything. A **Rust engine**, with GPU and MPI support, comes in step 2b: it runs the whole computation by itself, for the configurations it declares (§10.4). Every engine sits behind the same public interface and must reproduce the same reference values.

The rules that make this possible — a functional style with no in-place updates, static shapes, differentiation to second order — hold for every line of code (§3).

**Safeguards.** Five devices keep an agent-maintained library trustworthy:

- a frozen public interface, checked in CI against a machine-readable manifest, `api/manifest.json` (§2.4, §7.2);
- reference values produced by an independent, deliberately simple implementation of the mathematics, the oracle `estel._spec` (§4.2, §5.1);
- a reference counter tied to those values, `STATISTICS_REFERENCE`: the same counter means the same numbers, whatever the version (§7.1);
- protected files that only humans may change (§5.3);
- the same context files for every coding agent (§8).

**How to read the reference.** Sections 1 to 8 set the rules that apply to every change: the principles, the architecture, the numerical coding rules, the mathematics and its oracle, the tests, CI, versioning and the context files of agents. Section 9 describes what ESTEL 1.0.0 contains. Section 10 describes the developments after 1.0.0, so that each starts from an agreed design rather than from an agent's improvisation. Section 11 lists the risks still open, and the decision log records every decision taken on the reference from 1.0.0 on. Appendix A explains the technical terms for non-specialists; Appendix B gives the provenance of ESTEL 1.0.0 and the references. The mathematics are in [`docs/maths.md`](../maths.md), with the `M-` IDs that the oracle implements; the public names are documented by their docstrings.

**After 1.0.0.** ESTEL 1.0.0 is the end of step 1: a frozen skeleton, every value checked and signed off by humans, `STATISTICS_REFERENCE = 1`. The development continues in three steps (§1.3, §10.2):

- **Step 2a — the mathematics corrected and stabilised.** The changes of values that make the statistics what they should be — centred covariances, the low-pass filter in every family, a canonical set of coefficients, complete reductions — with a benchmark properly developed and a stable JAX backend.
- **Step 2b — the advanced optimisations.** The joint design of the smoothing kernel and the wavelets, and the Rust engine, with GPU and MPI support. Step 2b ends with ESTEL 2.0.0.
- **Step 3 — the long term.** The developments left for later.

Every entry of step 2 lands on `main` as the new behaviour when it is done, and ships in the next release, a 1.x minor; each release drops the previous defaults at once. A change of values bumps `STATISTICS_REFERENCE`, with human approval (§7.1). Whatever is still to implement is a card of the register of later features, [`docs/register/`](../register/README.md), with its step, its phase and its status (§10.1); the mathematics of step 2 are written ahead in [`docs/maths_step2.md`](../maths_step2.md) (§10.7). A new capability enters ESTEL only through its card (`AGENTS.md`, golden rule 11).
