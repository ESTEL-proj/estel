<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## 1. Principles

### 1.1 Purpose and scope

- **What ESTEL does.** It computes scattering-transform statistics and provides simple built-in syntheses. Each synthesis function links to a tuning guide (§8.4), from W4 (step 2b). Deeper customisation happens in the user's own code, through the public API, never by changing library defaults.
- **What ESTEL does not do.** Component separation, inverse problems and other applications live in separate repositories that depend on ESTEL (review rule A8: respect the library boundary). ESTEL gives them what they need — in particular statistics differentiable to second order (§3.2) — as a stable public API.
- **Real-space wavelets only.** ESTEL uses wavelet kernels in pixel space. Fourier transforms over pixels appear in three places only: the spectrum estimators of 1D and 2D data and of their tensor products (`spectra/`, and their oracle `_spec/spectra.py`); the Nyquist prefilter of 2D syntheses (`data/_cartesian.py`, called from `synthesis/_api.py`); and the construction of the 1D and 2D kernels, in NumPy, once, when an operator is built (`wavelets/_banks_cartesian.py`, and in the oracle `_spec/cartesian.py`). The `angular_fourier` reduction is a discrete Fourier transform over orientations, not over pixels.

### 1.2 A library maintained by agents

- Changes are written mostly by AI coding agents, and merged without a human review of their code, once every check passes and a maintainer gives the go (§7.3).
- The skeleton — public interface, class structure, scattering loop — is fixed in the repository. It changes only through a human-approved major version.
- Humans step in where judgement is needed: major versions, reference values, mathematics, policy files, benchmark thresholds.

### 1.3 Two-step development

- **Step 1 ends with ESTEL 1.0.0.** Every value of 1.0.0 is checked, and its reference values are generated and signed off by humans, and frozen at `STATISTICS_REFERENCE = 0`. How they were checked is in [Appendix B.4](appendix_b_provenance.md#b4-the-parity-report).
- **What comes after 1.0.0 is documented before it starts** ([§10](10_later_developments.md#10-later-developments)), and the interfaces it needs are reserved in 1.0.0 ([§9.2](09_version_1.md#92-interfaces-reserved-for-later-steps)).
- **Step 2 has two parts, then step 3.** Step 2a corrects and stabilises the mathematics, with a benchmark properly developed; step 2b brings the advanced optimisations and the Rust engine, and ends with ESTEL 2.0.0. Each entry ships, as the new behaviour, in the next 1.x release once it is done, and each release drops the previous defaults at once (§7.1). Step 3 holds the long-term developments. [§10.2](10_later_developments.md#102-steps-2a-2b-and-3) gives the detail.
- **Step discipline.** After 1.0.0, a new capability enters ESTEL only through its card in the register of later features, [`docs/register/`](../register/README.md) ([§10.1](10_later_developments.md#101-the-register-of-later-features)), and ships as the new behaviour once done (`AGENTS.md`, golden rule 11).

### 1.4 Design for what comes next

- Every interface a planned feature will need exists in 1.0.0, minimal and tested, even when its only implementation is trivial — for example the `_global_sum` hook, which does nothing without MPI ([§9.2](09_version_1.md#92-interfaces-reserved-for-later-steps)).
- Storage, backend and engine choices stay invisible to users: changing them never changes a public signature.
- A reserved interface that turns out unnecessary is removed in a major version, not left to decay.

### 1.5 Licensing

- **ESTEL is released under Apache-2.0.** It is permissive, like JAX, optax and healpix-analyse, and adds an explicit patent grant: each contributor licenses the patents their contribution needs, and anyone who sues claiming ESTEL infringes a patent loses that licence. The repository holds `LICENSE` and `NOTICE`; `pyproject.toml` declares `license = "Apache-2.0"` and `license-files = ["LICENSE", "NOTICE"]`. Funding contracts are checked for any licence they require.
- **Ported code.** Code that ESTEL ports is released under Apache-2.0 within ESTEL ([Appendix B.2](appendix_b_provenance.md#b2-code-ported-and-its-licence)). The licence of the Rust code reused in step 2 is settled when that code enters ESTEL ([§10.4](10_later_developments.md#104-the-rust-engine)).
- **Dependencies stay permissive.** Runtime dependencies are MIT, BSD or Apache-2.0, as all of them are today. GPL code is never imported by the package nor ported into it: healpy (GPL-2) remains a test-only cross-check of the oracle, and the JAX backend does not use jax-healpy (GPL-3).
- **Rust wheels (step 2).** `estel-rust` wheels statically link their Rust crates, and so redistribute them: `cargo-deny` in CI rejects copyleft crates, `cargo-about` generates the third-party notices shipped in each wheel, and no GPL compiled library (FFTW, ducc0) is linked. Dual MIT OR Apache-2.0, the Rust convention, stays an option if the crates are published on crates.io.
- **Contributions** are accepted under Apache-2.0 with a DCO sign-off checked in CI, so that the origin of every change stays traceable. The check is set up before pull requests are opened to anyone but the administrators, at the latest at the end of step 2 (card W8; transfer document, Part IV, §22, P0-01).

### 1.6 Supported versions and dependencies

- **Minimum versions**, confirmed on 12 November 2026: Python 3.11, NumPy 2.0, PyTorch 2.6 and array-api-compat 1.12 (raised from 1.11 on 3 December 2026: with 1.11 and PyTorch 2.6 to 2.11 the gradients are wrong, with no error); JAX 0.5 for the experimental backend, as an optional extra (`estel[jax]`), and optax 0.2.4 in step 2; xarray 2024.7, the first release after NumPy 2.0, for `STStatistics.to_xarray` alone, as another optional extra (`estel[xarray]`; LF13, proposed on 30 December 2026); matplotlib 3.9, the first series built for NumPy 2.0, for the figures of `estel.plot` alone, as a third one (`estel[plot]`; LF11, proposed on 30 December 2026). All were released in 2025 or earlier, so the 2025 versions of the scientific Python stack are supported.
- **Ranges and a lock file.** `pyproject.toml` declares minimum versions, with an upper bound only for dependencies that often break their API (for example `torch>=2.6,<3`). A lock file pins exact versions for CI and for generating reference values. Updating it is a PR like any other, and must leave reference values unchanged.
- **As few dependencies as possible, and none on young research code.** What ESTEL needs from small research packages is ported into ESTEL, with attribution, rather than imported. Such packages may only appear as pinned, test-only dependencies, used to cross-check a port. healpix-analyse is the first case ([Appendix B.2](appendix_b_provenance.md#b2-code-ported-and-its-licence)).
