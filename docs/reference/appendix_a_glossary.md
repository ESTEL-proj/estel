<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## Appendix A — Glossary

The technical terms of the reference, for readers who are not specialists. The term "parity" is explained with the provenance of 1.0.0 ([Appendix B.4](appendix_b_provenance.md#b4-the-parity-report)).

| Term | Meaning |
| --- | --- |
| Scattering-transform statistics | Numbers that summarise a field from its responses to wavelets of several scales and orientations, and from the interactions between those responses |
| S1, S2, S3, S4 | The families of statistics: mean modulus and energy of the wavelet responses (S1, S2), and correlations between scales (S3, S4) |
| Wavelet | A filter that selects a band of scales and an orientation (M-WAV-2D, M-WAV-1D, M-WAV-HEALPIX) |
| Smoothing kernel | s, the filter of one downsampling step (M-SMOOTH-2D, M-SMOOTH-1D) |
| Low-pass filter (φ) | φ\_J, the filter that keeps only the scales larger than those of the wavelets, the effective filter of scale J (M-LP); realised in 1.0.0 as the cascade of the smoothing kernels; never used for s |
| Box term | The statistics of the low-passed field, with its mean removed |
| Tensor product, block | A field defined on several domains at once (space × time, space × depth); each domain is a block, with its own wavelets |
| pbc | Periodic boundary conditions: whether a domain wraps around |
| NaN mask | The set of missing pixels, handled as weights |
| Channel | One of the Nc fields analysed together, the second axis of the data (Nb, Nc, …); `cross_matrix` selects the pairs of channels (M-DATA-2D, M-CHAN) |
| Orientation | One of the L directions of the 2D wavelets, θ\_ℓ = πℓ/L + π/2, ℓ = 0 … L−1, in [π/2, 3π/2): ESTEL's convention (M-WAV-2D, OP-22) |
| HEALPix | The pixelisation of the sphere into 12 · nside² pixels of equal area, nside = 2^depth, in NESTED order; ESTEL's argument is `depth` (M-DATA-HEALPIX) |
| Power spectrum (PS) | The energy of a 2D field in radial bins of frequency, for each pair of channels (M-PS-2D) |
| Standardisation | Each map centred and scaled by its masked mean and standard deviation before the transform, on by default in ESTEL (M-STD) |
| Normalisation, reference | The statistics divided by scales taken from a reference, the var, the auto S2 and the auto spectra of each channel: of the statistics themselves with `norm="self"`, stored or passed with `norm="ref"`, none with `norm="none"` (M-NORM) |
| Synthesis | Generating a new field whose statistics match a target |
| Backend | The numerical library that runs the computation: PyTorch, JAX |
| Primitive (L0) | One of the twenty-odd low-level functions every backend must provide |
| Array API standard | A common interface for array libraries in Python, which ESTEL uses through `array-api-compat` |
| Static plan | Everything computed once, in NumPy, when an operator is built |
| Pytree | A JAX notion: a structure whose arrays JAX can trace through, the rest being fixed metadata |
| `jit` | Just-in-time compilation of a whole computation (JAX) |
| VJP, JVP | Vector–Jacobian product (reverse mode, gradients) and Jacobian–vector product (forward mode) |
| Hessian-vector product (HVP) | A second-order derivative applied to a vector, without forming the Hessian |
| Implicit differentiation | Differentiating the solution of an optimisation problem with respect to its parameters, through the implicit function theorem |
| L-BFGS | A quasi-Newton optimiser, used for syntheses |
| Gram matrix | The matrix of all pairwise inner products of a set of vectors; a covariance matrix is one |
| Full-grid view | The statistics laid out on the complete grid of indices, with NaN where no coefficient exists. Built by scatter\_to\_grid |
| Compact layout | Storage of the statistics as one flat buffer holding only the existing coefficients |
| Oracle (`_spec`) | A deliberately simple implementation of the mathematics, independent of the library, that produces reference values |
| Reference values | Stored outputs of fixed inputs, which the library must reproduce within tolerance |
| Engine | An implementation of the whole computation behind the ESTEL API: the Python engine (built on PyTorch or JAX) or the Rust engine |
| MPI | Message Passing Interface: a standard for computing across many processes or machines |
| ABI | Application binary interface: the binary contract between ESTEL and a compiled engine |
| Wheel | A built Python package, possibly containing compiled code |
| CODEOWNERS | A GitHub file naming who must approve changes to given paths |
| Major, minor, patch | The three numbers of a version (major.minor.patch), with the meanings of §7.1 |
| Reference counters | STATISTICS\_REFERENCE and SYNTHESIS\_REFERENCE: two integers, never reset, bumped whenever statistics or reference synthesis trajectories change; the same number means the same values (§7.1) |
| Public / internal | Public names are those of api/manifest.json, frozen within a major version; everything else lives in a private module or starts with an underscore, and may change (§2.4) |
| Geometry | The kind of domain a field lives on, a node of the tree of §2.3.1: single-domain (Cartesian, 1D or 2D, and HEALPix) or tensor product (a product of single-domain blocks) |
| Single-domain | Data on one domain, Cartesian or HEALPix: not a tensor product. A tensor product of one block is still a tensor product; the blocks of a tensor product are single-domain |
| Cartesian | The regular grids of 1D and 2D data; "1D" and "2D" always mean Cartesian. "Cartesian product" (of index sets) and "Cartesian direction" keep their usual meaning |
| Pixel | One point of the grid on which a field is given, and of each level of its pyramid. The word comes from 2D images, and ESTEL uses it in every geometry because its meaning is clear to every reader: a point of a 1D series, a HEALPix pixel of the sphere (a cell in healpix-geo's vocabulary, numbered by `cell_ids`), a point of the product grid of a tensor product. ESTEL never says "sample" or "cell" for it (decision of 20 December 2026) |
