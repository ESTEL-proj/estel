# maths.md — Mathematics of step 1

<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[Back to the reference](reference/README.md)

**Status:** the mathematics of ESTEL 1.0.0, 3 December 2026, and the entries defined since: M-MASK-TENSORPROD, missing data in tensor products (LF8, 11 December 2026); M-CROP, the border crop of non-periodic means (LF57, 14 December 2026); M-WIN and M-COV, the windows and the centred covariances (LF33, 15 December 2026); M-LOWPASS, the low-pass filter in every family (LF6, 17 December 2026); M-CANON, the canonical coefficient set (LF20, 23 December 2026); M-S1-EPS, the ε of the cross S1 relative to each map (LF28, 23 December 2026); M-DOWN-MASK-LINEAR, the masks through linear downsamplings (LF52, 24 December 2026); M-PS-1D, the power spectrum of 1D data (LF10, 24 December 2026); M-PS-FREQ, the bins of the spectrum at the physical frequency of each mode (LF49, 24 December 2026 in 2D, 29 December 2026 in 1D); M-RED-CONJUGATION, the reductions consistent with the conjugation of the orientations across π (LF32, 30 December 2026), and `iso` on tensor products (LF26, 30 December 2026); M-ORIENT-TENSORPROD, the orientations of the blocks of a tensor product (LF63, 30 December 2026); M-PS-TENSORPROD, the power spectrum of tensor products (LF10, 30 December 2026). Sections 1 (2D, reviewed against `master`) and 2 (1D), but for these entries, are written from the STL code by reading it, and checked numerically by the oracle `estel._spec`, which agrees with ESTEL to the parity tolerance (task T2.6); ESTEL itself agrees with STL's fixtures. Section 3 (tensor products) is checked against STL's code (task T3.0), and numerically by the oracle, which agrees with STL's parity fixtures to the parity tolerance (tasks T3.3 and T3.4). Section 4 (HEALPix) is checked against STL's code, and numerically where it says so (task T5.0), its scattering loop against that of `master` and against section 1 (task T5.2). Section 1.9 (the power spectrum) is checked against STL's code, entry by entry, and numerically in the parity container (task T4.0). Section 5 (syntheses) is checked against STL's code for periodic syntheses, and numerically where it says so (task T6.0), and for full-sky HEALPix syntheses without the prefilter and without the spectrum (task T5.2); its non-periodic and masked parts come after 1.0.0 (reference, §10.1, LF47). It has no oracle: the syntheses are validated against STL's trajectory and by their own tests (task T6.1; transfer document, Part IV, §22).

**Role of this file.** This file is the reference version of the mathematics of step 1; it changes only through pull requests that a maintainer requests and merges.

**Scope.** Step 1 (transfer): 2D, 1D, tensor products, HEALPix and syntheses. The definitions proposed for step 2 are in `docs/maths_step2.md`.

**Sources.**

- 2D, scattering statistics and power spectra: STL-Dev `master` at `8eaf769` (v1.6.0: `STL_2D_Kernel_Torch.py`, `ST_Operator.py`, `ST_Statistics.py`, `torch_backend.py`, `CS_operator_2D_Kernel_Torch`).
- 1D: STL-Dev `2D+1D` at `8f51143` (`STL_1D_Kernel_Torch.py`, and the classes it inherits from in that branch). For the 2D scattering statistics the two branches compute the same values (their code was compared function by function); `master` is the reference.
- Tensor products: STL-Dev `2D+1D` at `8f51143` (`Tensor_Product_Kernel_Torch.py`, `ST_Operator_Tensor_Product.py`, `ST_Statistics.py`).
- HEALPix: STL-Dev `HealpixUpdate` at `90eb1a9` (`STL_Healpix_Kernel_Torch.py`, `TorchGeometry.py`, `ST_Operator.py`, `ST_Statistics.py`, `Synthesis.py`), with healpix-analyse at `aac5e26` (`convol.py`, `down.py`).
- Syntheses: STL-Dev `master` at `8eaf769` (`Synthesis.py`); for the HEALPix path, STL-Dev `HealpixUpdate` at `90eb1a9` (`Synthesis.py`).

**Rule.** In step 1 this tab describes what STL computes, including choices that look accidental. Points that need a decision are marked **⚠ OP-n** and listed in the sub-section of open points of each section: §1.11 (2D), §2.6 (1D), §3.10 (tensor products), §4.6 (HEALPix) and §5.9 (syntheses). Each entry gives the definition, its conventions, the STL function it comes from (**Source**), the oracle function that will implement it (**Oracle**, in `estel._spec`) and the tests that use it. An entry that ESTEL defines after 1.0.0 has no STL source, and says so in its status; M-MASK-TENSORPROD is the first.

## Contents of this tab

- [1. 2D](#1-2d)
  - [1.0 Notation — M-NOT](#10-notation--m-not) · [1.1 Data — M-DATA-2D](#11-data--m-data-2d) · [1.2 Wavelets](#12-wavelets) — [M-CONV](#m-conv--convolution-is-a-correlation), [M-WAV-2D](#m-wav-2d--bump-steerable-wavelets) · [1.3 Downsampling](#13-downsampling) — [M-SMOOTH-2D](#m-smooth-2d--smoothing-kernel), [M-DOWN](#m-down--downsampling-without-mask), [M-DOWN-MASK](#m-down-mask--downsampling-with-missing-data) · [1.4 Masks of the scattering layers — M-MASK](#14-masks-of-the-scattering-layers--m-mask) · [1.5 Borders — M-BORDER](#15-borders--m-border) · [1.6 Moments and first layer](#16-moments-and-first-layer) — [M-MEAN](#m-mean--masked-mean), [M-MOM](#m-mom--mean-and-var), [M-STD](#m-std--standardisation), [M-W1](#m-w1--first-layer) · [1.7 Scattering statistics — vanilla ScatCov](#17-scattering-statistics--vanilla-scatcov) — [M-S1](#m-s1), [M-S2](#m-s2), [M-S3](#m-s3), [M-S4](#m-s4), [M-CHAN](#m-chan--storage-of-channel-pairs) · [1.8 Normalisation and reductions](#18-normalisation-and-reductions) — [M-ORDER](#m-order--order-of-the-operations-of-apply), [M-NORM](#m-norm), [M-RED-ISO](#m-red-iso--isotropy), [M-RED-ANG](#m-red-ang--angular-fourier-transform), [M-RED-SCALE](#m-red-scale--scale-cosine-transform), [M-FLAT](#m-flat--flattening) · [1.9 Power spectrum — M-PS-2D (from master, v1.6.0)](#19-power-spectrum--m-ps-2d-from-master-v160) · [1.10 Defaults — M-DEF](#110-defaults--m-def) · [1.11 Open points found in the 2D code](#111-open-points-found-in-the-2d-code) · [1.12 Border crop — M-CROP](#112-border-crop--m-crop) · [1.13 Windows — M-WIN](#113-windows--m-win) · [1.14 Centred covariances — M-COV](#114-centred-covariances--m-cov) · [1.15 Low-pass filter in every family — M-LOWPASS](#115-low-pass-filter-in-every-family--m-lowpass) · [1.16 Canonical coefficient set — M-CANON](#116-canonical-coefficient-set--m-canon) · [1.17 The ε of the cross S1 — M-S1-EPS](#117-the-ε-of-the-cross-s1--m-s1-eps) · [1.18 Masks through linear downsamplings — M-DOWN-MASK-LINEAR](#118-masks-through-linear-downsamplings--m-down-mask-linear) · [1.19 Bins at the physical frequency of each mode — M-PS-FREQ](#119-bins-at-the-physical-frequency-of-each-mode--m-ps-freq) · [1.20 Reductions and the conjugation across π — M-RED-CONJUGATION](#120-reductions-and-the-conjugation-across-π--m-red-conjugation) · [1.21 A mask per batch element — M-MASK-BATCH](#121-a-mask-per-batch-element--m-mask-batch)
- [2. 1D](#2-1d)
  - [2.0 Data — M-DATA-1D](#20-data--m-data-1d) · [2.1 Wavelets — M-WAV-1D](#21-wavelets--m-wav-1d) · [2.2 Downsampling](#22-downsampling) — [M-SMOOTH-1D](#m-smooth-1d--smoothing-kernel) · [2.3 Masks, borders, moments and first layer](#23-masks-borders-moments-and-first-layer) · [2.4 Scattering statistics, normalisation and reductions](#24-scattering-statistics-normalisation-and-reductions) · [2.5 Defaults — M-DEF-1D](#25-defaults--m-def-1d) · [2.6 Open points found in the 1D code](#26-open-points-found-in-the-1d-code) · [2.7 Power spectrum — M-PS-1D](#27-power-spectrum--m-ps-1d)
- [3. Tensor products](#3-tensor-products)
  - [3.0 Notation — M-NOT-TENSORPROD](#30-notation--m-not-tensorprod)
  - [3.1 Data — M-DATA-TENSORPROD](#31-data--m-data-tensorprod)
  - [3.2 First layer — M-W1-TENSORPROD](#32-first-layer--m-w1-tensorprod)
  - [3.3 Low-pass filter — M-LP](#33-low-pass-filter--m-lp)
  - [3.4 Index sets — M-IDX-TENSORPROD](#34-index-sets--m-idx-tensorprod)
  - [3.5 Statistics — M-S-TENSORPROD](#35-statistics--m-s-tensorprod)
  - [3.6 Borders — M-BORDER-TENSORPROD](#36-borders--m-border-tensorprod)
  - [3.7 Normalisation and reductions — M-NORM-TENSORPROD](#37-normalisation-and-reductions--m-norm-tensorprod)
  - [3.8 Defaults — M-DEF-TENSORPROD](#38-defaults--m-def-tensorprod)
  - [3.9 Counts](#39-counts)
  - [3.10 Open points found in the tensor-product code](#310-open-points-found-in-the-tensor-product-code)
  - [3.11 Missing data — M-MASK-TENSORPROD](#311-missing-data--m-mask-tensorprod)
  - [3.12 Orientations of the blocks — M-ORIENT-TENSORPROD](#312-orientations-of-the-blocks--m-orient-tensorprod)
  - [3.13 Power spectrum — M-PS-TENSORPROD](#313-power-spectrum--m-ps-tensorprod)
- [4. HEALPix](#4-healpix)
  - [4.0 Data — M-DATA-HEALPIX](#40-data--m-data-healpix)
  - [4.1 Convolution — M-CONV-HEALPIX](#41-convolution--m-conv-healpix)
  - [4.2 Wavelet — M-WAV-HEALPIX](#42-wavelet--m-wav-healpix)
  - [4.3 Downsampling — M-DOWN-HEALPIX](#43-downsampling--m-down-healpix)
  - [4.4 Masks and borders — M-MASK-HEALPIX](#44-masks-and-borders--m-mask-healpix)
  - [4.5 Defaults — M-DEF-HEALPIX](#45-defaults--m-def-healpix)
  - [4.6 Open points found in the HEALPix code](#46-open-points-found-in-the-healpix-code)
- [5. Syntheses](#5-syntheses)
  - [5.1 Target — M-SYN-TARGET](#51-target--m-syn-target)
  - [5.2 Running field — M-SYN-INIT](#52-running-field--m-syn-init)
  - [5.3 Nyquist pre-filter — M-SYN-NYQ](#53-nyquist-pre-filter--m-syn-nyq)
  - [5.4 Loss — M-SYN-LOSS](#54-loss--m-syn-loss)
  - [5.5 Optimiser — M-SYN-LBFGS](#55-optimiser--m-syn-lbfgs)
  - [5.6 Result — M-SYN-OUT](#56-result--m-syn-out)
  - [5.7 Operators — M-SYN-OPS](#57-operators--m-syn-ops)
  - [5.8 What ESTEL adds](#58-what-estel-adds)
  - [5.9 Open points found in the synthesis code](#59-open-points-found-in-the-synthesis-code)
  - [5.10 Preconditioning — M-SYN-PRECOND](#510-preconditioning--m-syn-precond)

## 1. 2D

### 1.0 Notation — M-NOT

- **Field.** x\[b, c, n\], with batch index b = 0 … N\_b−1, channel c = 0 … N\_c−1, and pixel n = (n₁, n₂) with 0 ≤ nᵢ < Nᵢ. A pixel is one point of the grid, in every geometry: 1D, 2D, HEALPix and tensor products (reference, Appendix A, "Pixel"). Axis 1 is the first array axis (rows), axis 2 the second (columns).
- **Resolution level.** d ≥ 0; level d has Nᵢ / 2ᵈ pixels per axis. x⁽ᵈ⁾ is x downsampled d times (§1.3).
- **Scales and orientations.** J scales, j = 0 … J−1; L orientations, ℓ = 0 … L−1. Scale j is computed at level d = j (§1.2). Since LF6, 2D, 1D and HEALPix data have one more scale, j = J, the low-pass filter, with ℓ = 0 only, at level J−1 (M-LOWPASS).
- **Valid-pixel mean** of an array a with invalid mask m (True = invalid), computed after the border crop of §1.5:

```latex
\langle a \rangle_m = \frac{\sum_{n:\ \neg m[n]} a[n]}{\#\{n : \neg m[n]\}}
```

- **Complex conjugate** z̄; modulus |z|.

**Filters and scales.**

- s: the smoothing kernel, the filter of one downsampling step (M-SMOOTH-2D, M-SMOOTH-1D).
- S\_d: the cumulated smoothing of d downsampling steps, Ŝ\_d(ω) = ŝ(ω) ŝ(2ω) ⋯ ŝ(2^(d−1) ω), up to the sampling of each step.
- ψ\_ℓ: a wavelet kernel, applied at a given level. ψ\_(j,ℓ): the effective wavelet seen from full resolution, ψ̂\_(j,ℓ)(ω) = ψ̂\_ℓ(2^d ω) Ŝ\_d(ω), with d = j the level of scale j.
- φ\_J: the low-pass filter, the effective filter of scale J. In STL and in 1.0.0, φ̂\_J = Ŝ\_d with d = J. A dedicated low-pass kernel φ may replace this realisation (LF6); there is none in 1.0.0.
- Λ: the Littlewood–Paley sum, Λ(ω) = |φ̂\_J(ω)|² + ½ Σ\_(j,ℓ) (|ψ̂\_(j,ℓ)(ω)|² + |ψ̂\_(j,ℓ)(−ω)|²). Both signs of ω are counted because the wavelets are analytic. Λ = 1 everywhere would mean that the coefficients keep all the energy of the data.
- Per-level energy partition: P(ω) = |ŝ(ω)|² + ½ Σ\_ℓ (|ψ̂\_ℓ(ω)|² + |ψ̂\_ℓ(−ω)|²). If P = 1 at every level, then Λ = 1 follows by cascade, with φ̂\_J = Ŝ\_d and d = J. A dedicated φ only acts on the last octave: it cannot make up for a partition that differs from 1 at the intermediate levels.

**Moments and covariances.**

- M1(A) = ⟨A⟩\_w: the first moment, the mean of A over a window w (the valid pixels after the border crop).
- M2(A, B) = ⟨A conj(B)⟩\_w: the raw second moment.
- Cov(A, B) = M2(A, B) − M1(A) conj(M1(B)): the covariance, with M1 and M2 on the same window.
- The scattering covariances are covariances by definition: S2 = Cov(W\_{j,ℓ} x, W\_{j,ℓ} x), S3 = Cov(ψ\_{ℓ₃} ⋆ |W\_{j₂,ℓ₂} x|, W\_{j₃,ℓ₃} x) and S4 = Cov(ψ\_{ℓ₃} ⋆ |W\_{j₁,ℓ₁} x|, ψ\_{ℓ₃} ⋆ |W\_{j₂,ℓ₂} x|), with ψ at scale j3. S1 = M1(|W\_{j,ℓ} x|) is a first moment. STL, and ESTEL 1.0.0, compute the raw moments M2 instead (OP-36); the two are equal when M1 of one argument is zero.
- Zero-mean property: a band-pass kernel sums to zero, so a field filtered by it has M1 = 0 exactly when w is the whole periodic domain, without mask. This does not hold with a cropped border or a mask. It does not hold either when the last filter is the low-pass filter φ\_J: M1(φ\_J ⋆ |W\_{j,ℓ} x|) is S1(j), and M1(φ\_J ⋆ x) is the mean of the data.

**Notation to harmonise (W5, issue #71).** The review of 16 November 2026 found the 17 problems below in the notation of this file, each with a recommendation. Only R-N10 is decided and applied (T2.18); the others are the card W5. The full text of the remarks, and a single table of symbols proposed in their place (R-N18), are in issue #71. This table goes once the notation is decided and applied.

| Remark | What collides | Recommendation |
| --- | --- | --- |
| R-N01 | φ is an angle and the low-pass filter | keep φ for the low-pass filter; write the angle ϑ |
| R-N02 | c has four meanings: the channel index, the width factor (2.5), the constant c\_L and the bin centre c\_b | keep c for the channel; κ for the width factor, a\_L for the constant; rename the bin centre with the spectra |
| R-N03 | S is the statistics and the cumulated smoothing (S\_d, Ŝ\_d) | write the cumulated smoothing s⁽ᵈ⁾, as x⁽ᵈ⁾ |
| R-N04 | w is a kernel and a window; W and W\_b exist too | keep w for the window; write a generic kernel g |
| R-N05 | two notations for one mean, ⟨a⟩\_m and ⟨A⟩\_w; m has three meanings | one notation, ⟨·⟩\_w; keep m for the mask; write a kernel offset t |
| R-N06 | σ has three meanings: the normalisation, the standard deviation of the data and the width of a bin | keep σ for the standard deviation; write √(S2ʳᵉᶠ) in M-NORM |
| R-N07 | b is the batch index and the spectral bin | keep b for the batch; rename the bin index with the spectra |
| R-N08 | N is the size of the data and the design grid (256) | write the design grid M |
| R-N09 | ω is an integer mode and an angular frequency | ω is always an angular frequency; write the integer mode ν |
| R-N10 | j is a scale and a resolution level | j is a scale, d a level, everywhere; applied (T2.18) |
| R-N11 | three notations for the conjugate | z̄ in displayed formulas, `conj(·)` in text; never \* |
| R-N12 | "layer" is the layers of the architecture and the number of wavelet convolutions | keep "layer" for the architecture; write "scattering order 0, 1, 2"; not "depth" |
| R-N13 | W, U and D are used before they are defined; S3 and S4 are defined twice | define them once, in the notation section; one definition per statistic |
| R-N14 | the indices of the reductions (ℓ₁, ℓ₂, δ; k for a harmonic) | rewrite them with the numbering decided (transfer document, Part IV, §22, R-A01); write a harmonic h |
| R-N15 | ψ̂\_ℓ is the design profile and the transform of the kernel | write the design profile Ψ\_ℓ; ψ\_ℓ is the kernel, ψ̂\_ℓ its transform |
| R-N16 | "kernel", "filter" and "wavelet" are sometimes used for one another | say it once: a kernel is applied at one level; a filter is the effective object seen from full resolution; a wavelet is a band-pass kernel or filter |
| R-N17 | the conventions of the conjugate and of the direction of the scales differ between the papers | state both in the notation section, with the correspondence to Cheng et al. and Mousset et al. |

### 1.1 Data — M-DATA-2D

- **Shape.** Arrays are `(Nb, Nc, N1, N2)`; a 2D array is promoted to `(1, 1, N1, N2)`, a 3D one to `(1, Nc, N1, N2)`. Data must be real.
- **Size.** N₁ and N₂ must be divisible by 2^(J−1). The constraint comes from the downsampling of the scattering loop, which goes down to level d = J−1 and raises an error at any step with an odd size; nothing pads or resizes the input beforehand. The spectrum itself accepts any size, even or odd (OP-20, closed by LF61); but it needs J ≥ 2 (OP-93), for which this constraint asks for even sizes, so `STOperator` still computes no spectrum on an odd size (OP-97). The default J can violate the constraint for sizes that are not powers of two: for N = 200, J = 5 requires divisibility by 16. **⚠ OP-8** On 2D and 1D data, a periodic axis must also hold more than 2^J pixels, that is at least 3 at the level J−1 (since LF6): on 2 pixels the low-pass map is constant (M-LOWPASS, "Realisation"), and the smoothing, which pads its axis by 2 and 3 pixels (M-DOWN), would need more than one wrap. On a tensor product, each periodic block has the same limit, more than 2^(J\_a) pixels, since every block has its low-pass filter (M-LP). ESTEL refuses a shorter periodic axis when the operator is built, with the largest J that fits, as it does for OP-8.
- **Periodicity.** `pbc` is a boolean per field. The data class allows `pbc=None`, but every convolution requires a boolean, so the scattering transform fails on `pbc=None`, while the spectrum operator treats `None` as periodic. **⚠ OP-4**
- **Missing data.** A boolean mask (True = missing), one map of shape `(N1, N2)` shared by the batch, or, since LF54, one per batch element, `(Nb, N1, N2)`; the channels of an element share its map. If none is given, it is read from the NaN of the data, element by element (M-MASK-BATCH). In STL and in ESTEL 1.0.0 there is a single map, `mask_full_res`, detected on a single 2D map only. **⚠ OP-26** (closed)
- **Source:** `Base_DataClass`, `STL_2D_Kernel_Torch`, `ST_Operator.apply`, `get_wavelet_op`.

### 1.2 Wavelets

#### M-CONV — "Convolution" is a correlation

STL's spatial filtering uses `torch.nn.functional.conv2d`, which computes a **cross-correlation**, without flipping the kernel. With p = ⌊K/2⌋ and ã the array a padded by p pixels on each side:

```latex
(w \star a)[n] = \sum_{m} w[m]\, \tilde a[n + m - p]
```

The padding is **circular** if `pbc=True`, **replicate** (edge values repeated) if `pbc=False`. The output keeps the input size.

- A complex kernel applied to a real array is computed as two real correlations (real and imaginary parts).
- **Consequence.** For the Hermitian kernels of the next entry (ψ\[−m\] = conj(ψ\[m\])) and a real field, the correlation equals the complex conjugate of the true convolution. Moduli are unchanged; the imaginary parts of cross-S2, S3 and S4 have the opposite sign to the textbook convolution definition. ESTEL reproduces the correlation. **⚠ OP-1**
- **Source:** `WaveletOperator2Dkernel_torch._conv2d_circular`, `_semicomplex_conv2d_circular`, `_get_padding_mode`.

#### M-WAV-2D — Bump-steerable wavelets

**In Fourier space**, on an N × N grid with N = 256 (a constant, independent of the data size), with integer frequencies ω = (ω₁, ω₂), ωᵢ ∈ \[−N/2, N/2):

- **Orientation of filter ℓ:** θ\_ℓ = πℓ/L + π/2. The rotated frequency is q = ω R(θ\_ℓ) (row vector times the rotation matrix), so filter ℓ responds to frequencies along the direction θ\_ℓ measured from axis 1. Orientation 0 therefore responds to oscillations along axis 2. **⚠ OP-22**
- **Radial part.** Two constants:
  - ξ₀ = N/(2√2), that is 1/(2√2) ≈ 0.354 cycles per pixel;
  - c = 2.5, the width factor.

The relative distance to ξ₀ is

```latex
r = \frac{\lvert \lVert q \rVert - \xi_0 \rvert}{\xi_0}
```

and the radial bump is

```latex
B(r) = \exp\Big(-\frac{c\,r^2}{1 - c\,r^2}\Big) \ \text{if } r < c^{-1/2}, \qquad B(r) = 0 \ \text{otherwise}
```

- **Angular part.** With φ the angle of q: A(φ) = cos^(L−1) φ if |φ| < π/2, 0 otherwise. The filter is one-sided (analytic).
- **Normalisation.**

```latex
\hat\psi_\ell = \frac{B \cdot A}{\max \lvert B \cdot A \rvert} \cdot \frac{c_L}{c_4}, \qquad c_L = \frac{2^{L-1}\,(L-1)!}{\sqrt{L\,(2(L-1))!}}
```

- **Width factor.** c = 2.5 was tuned so that the Littlewood–Paley sum is flat for L = 4 only. **⚠ OP-9**

**In pixel space**, a single K × K kernel per orientation, K = 5 (odd):

1. inverse FFT of ψ̂\_ℓ, centred (`fftshift`);
2. crop to the central K × K pixels;
3. subtract the kernel's mean, so that each kernel sums to 0;
4. no renormalisation after the crop. **⚠ OP-10**
5. in STL, steps 1 to 4 run at torch's default dtype, float32 unless changed (`torch.fft.fftfreq` is called without a dtype), and the kernel is cast to complex128 afterwards. ESTEL builds the kernel in float64; the parity harness runs STL with float64 as torch's default dtype (transfer document, Part II, §14.2). **⚠ OP-31**

Only the finest scale (j = 0) is built. Coarser scales are obtained by applying the same kernel to downsampled data (§1.3), so the effective filter at scale j is the cascade "smooth and downsample d = j times, then ψ\_ℓ".

- **Morlet.** `WType="Morlet"` is also available in STL's kernel class (built the same way from a Gaussian bank). **⚠ OP-24**
- **Rotations and energies.** The kernels of orientations ℓ and ℓ + L/2 are not rotations of each other by 90 degrees: on STL's own kernels (L = 4) they differ by 4.8e-3 (ℓ = 0) and 1.9e-3 (ℓ = 1), relative to the largest coefficient. The design grid has the frequency −N/2 and not +N/2, and the bump reaches the edge of the grid; setting that unpaired frequency to zero makes the rotation exact. The energies Σ |ψ\_ℓ|² also differ by 3.2 % between the orientations along the axes and the others. **⚠ OP-58**
- **Source:** `_build_wavelet_kernel_from_ifft_crop`, `_build_bump_steerable_wavelet_kernel`. The Fourier-space bank comes from `WaveletOperator2D_FFT_torch.bump_steerable_bank` and `bump_steerable_2d`, in the Fourier-space class that ESTEL does not transfer: these two functions must be ported into `wavelets/banks.py`. **⚠ OP-23**
- **Oracle:** `spec_wavelets_2d(L, K)`. **Tests:** kernel values against STL; Littlewood–Paley sum of the effective filters (CI).

### 1.3 Downsampling

#### M-SMOOTH-2D — Smoothing kernel

The smoothing kernel is the anti-aliasing filter applied before each downsampling (M-DOWN, M-DOWN-MASK). It is a fixed 6 × 6 kernel ("cropped raised cosine, bandwidth 0.71, beta 0.35"), symmetric and separable to 2e-8; as STL writes it, it sums to 1.00000004 (**⚠ OP-59**):

|  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- |
| 0.00238073 | −0.00275097 | −0.02402609 | −0.02402609 | −0.00275097 | 0.00238073 |
| −0.00275097 | 0.0031788 | 0.0277626 | 0.0277626 | 0.0031788 | −0.00275097 |
| −0.02402609 | 0.0277626 | 0.2424694 | 0.2424694 | 0.0277626 | −0.02402609 |
| (rows 4–6 mirror rows 3–1) |  |  |  |  |  |

- The constructor argument `sigma_smooth` exists but has **no effect**: the kernel is hard-coded. **⚠ OP-25**
- **Source:** `_get_smooth_kernel` (the 2×2, 3×3 and 5×5 alternatives in the code are disabled).
- **Terminology.** The smoothing kernel s is the filter of one downsampling step. The low-pass filter φ\_J (M-LP) is the effective filter of scale J. STL realises φ\_J as the cascade of the smoothing kernels of J downsamplings, which is the realisation that closes the energy sum of the pyramid; a dedicated low-pass kernel φ remains possible (LF6, LF22). In ESTEL, "low-pass filter" always means φ\_J, never s.

#### M-DOWN — Downsampling without mask

One step, from level d to d+1, where x̃⁽ᵈ⁾ is x⁽ᵈ⁾ padded by **2 pixels before and 3 after** on each axis (circular or replicate, as in M-CONV), keeping one pixel in two on each axis (stride 2), with s the smoothing kernel (M-SMOOTH-2D):

```latex
x^{(d+1)}[n] = \sum_{m_1, m_2 = 0}^{5} s[m]\ \tilde x^{(d)}[2n + m]
```

Several levels are reached by repeating the step.

- Because the smoothing kernel has an even size, the padding is asymmetric, and a comment in the code questions it. Each step may shift the grid by half a pixel. **⚠ OP-2**
- Complex arrays are downsampled part by part (real and imaginary).
- **Source:** `_downsample_tensor`, `downsample`.

#### M-DOWN-MASK — Downsampling with missing data

This is the rule of STL and of ESTEL 1.0.0. Since LF52, M-DOWN-MASK-LINEAR (§1.18) replaces it on 2D, 1D and HEALPix data: no threshold between the steps, and one τ. The blocks of tensor products keep it (M-MASK-TENSORPROD).

With a mask, each step is "normalised": invalid input pixels are set to 0, the result is computed as in M-DOWN, then multiplied by a reweighting map:

```latex
x^{(d+1)} = \big(\text{M-DOWN of } x^{(d)} \cdot \mathbb 1_{\text{valid}}\big) \cdot \frac{1}{1 - f^{(d+1)}}
```

where f⁽ᵈ⁺¹⁾ is the fraction of invalid input contributing to each output pixel: the invalid mask of x⁽ᵈ⁾, after its own thresholding, as 0/1, downsampled with the same smoothing kernel; it is not the fraction f⁽ᵈ⁾ downsampled again.

- **Threshold.** An output pixel is declared invalid if f > τ, with τ = 0.33 (`downsample_nan_weight_threshold`). **⚠ OP-12**
- **Invalid output pixels** are filled with `replace_nan_value`, NaN by default; the code notes that this breaks back-propagation. ESTEL uses weights instead of NaN values; statistics only read valid pixels, so the values are unchanged. **⚠ OP-27**
- **Two families of maps.** The fractions are precomputed for the field itself ("smooth" maps, from the full-resolution mask) and for first-layer data convolved at scale j ("wavelet" maps, from the layer-1 mask of §1.4), for every target level, and for both padding modes.
- **Source:** `_build_reweighting_maps_and_scattering_layer_masks`, `downsample`.

### 1.4 Masks of the scattering layers — M-MASK

Let E be the K × K support of the wavelets (all ones), shared by all orientations.

- **Layer 0:** the full-resolution mask m⁽⁰⁾; at level d > 0, the pixels whose missing fraction exceeds τ (M-DOWN-MASK-LINEAR since LF52; in 1.0.0, the invalid pixels after thresholded downsampling, M-DOWN-MASK).
- **Layer 1** (data convolved once, at scale j, level d = j): an output pixel is invalid if the wavelet support E touches an invalid input pixel, that is m₁⁽ᵈ⁾ = (E ⋆ m⁽ᵈ⁾) > 0.
- **Layer 2** (first convolved at scale j₂, at level d = j₂; modulus; downsampled to level d = j₃; convolved again at scale j₃): m₂ = (E ⋆ m) > 0, where m is the layer-1 mask at level d = j₃ if j₂ = j₃, or the invalid pixels at level d = j₃ of the chain that starts from the layer-1 mask of scale j₂ (M-DOWN-MASK-LINEAR since LF52; in 1.0.0, that mask downsampled and thresholded at every step), otherwise.
- **Covariances** use the union of the masks of their two arguments, or the larger one when one contains the other. **⚠ OP-35**
- **Source:** `_build_reweighting_maps_and_scattering_layer_masks`, `_find_mask`, `cov`.

### 1.5 Borders — M-BORDER

Without periodicity, pixels near the borders are contaminated by the padding, and are removed before every mean. The border width β (pixels on each side, at the current level) depends on the convolution history of the data. The default method is **fully flexible**:

- **no convolution, or `pbc=True`:** β = 0;
- **one convolution at scale j**, data at level d: β = ⌈ 2^(j−d) · ⌊K/2⌋ ⌉;
- **two convolutions** at j₂ then j₃, data at level d: β₁ = ⌈ 2^(j₂−j₃) · ⌊K/2⌋ ⌉, then β = ⌈ 2^(j₃−d) · (β₁ + ⌊K/2⌋) ⌉.

The two other methods in the code (`largest_scale_second_layer`, `layer_flexible`) are not the default. A covariance uses the larger border of its two arguments. If the border is too large for the array, that is if 2β ≥ min N at that level, it is reduced to ⌊(min N − 1)/2⌋, with a warning: printed once by STL, a `UserWarning` in ESTEL. **⚠ OP-13**

Since LF57, the non-periodic means of 2D and 1D data and of the blocks of tensor products use M-CROP (§1.12) instead.

- **Source:** `_get_crop_border_size_fully_flexible`, `_crop`, `mean`, `cov`.

### 1.6 Moments and first layer

#### M-MEAN — Masked mean

⟨a⟩\_m as in M-NOT: the sum over valid pixels divided by their number, after the border crop. If no pixel is valid, STL divides by zero and the coefficient is NaN. ESTEL keeps this NaN, decided statically: the masks and the borders tell, when the operator is built, which means have no valid pixel. These coefficients are not computed; they are NaN in the full grid, like the structural NaN, with no division 0/0 and so no NaN in gradients, and `to_vector` leaves them out. ESTEL warns once, when the operator is built, listing them, and raises an error only if a whole family has no computable coefficient. **⚠ OP-3**

- **Source:** `torch_backend.maskmean`, `WaveletOperator2Dkernel_torch.mean`.

#### M-MOM — mean and var

```latex
\text{mean}_{b,c} = \langle x_{b,c} \rangle, \qquad \text{var}_{b,c} = \langle x_{b,c}\, \bar x_{b,c} \rangle = \langle x_{b,c}^2 \rangle
```

- `var` is **not centred**: it is the second moment, not the variance, unless the data was standardised first (`standardize=True`: off by default in STL, on by default in ESTEL, OP-120). The same holds for every "covariance" in STL: `cov(a, b)` = ⟨a · conj(b)⟩, without subtracting means. **⚠ OP-11**
- Since LF33, the data mean is removed first (M-COV, "The data mean, first"): `var` is the variance of the field over its valid pixels, and `mean` keeps its values.
- With standardisation (`standardize=True`): see M-STD.
- **Source:** `ST_Operator.apply`, `cov`, `standardize`.

#### M-STD — Standardisation

With `standardize=True` (off by default in STL, on by default in ESTEL: OP-120), the field is centred and scaled before the transform, for each batch element and channel, with the masked mean ⟨·⟩ of M-MEAN:

```latex
\mu_{b,c} = \langle x_{b,c} \rangle, \qquad \sigma_{b,c}^2 = \big\langle (x_{b,c} - \mu_{b,c})^2 \big\rangle, \qquad x'_{b,c} = \frac{x_{b,c} - \mu_{b,c}}{\sigma_{b,c}}
```

- The field is centred first, then σ² is the second moment of the centred field: this is the one place where STL computes a true variance.
- Population normalisation: divided by the number of valid pixels, not minus one.
- A map of zero variance has σ = 0, and its standardised field, hence its statistics, are NaN, as in STL with `standardize=True`: no special case. With ESTEL's default `standardize=True`, a constant map gives NaN statistics; `standardize=False` computes them (OP-120).
- μ and σ are kept with the statistics (`mean_pre_std`, `std_pre_std`).
- **Over the batch** (`standardize="batch"`, ESTEL, since LF58; decision of 25 November 2026). The maps of the batch are draws of one process, and one μ and one σ per channel serve them all:

```latex
\mu_c = \frac{1}{N_b} \sum_b \langle x_{b,c} \rangle, \qquad \sigma_c^2 = \frac{1}{N_b} \sum_b \big\langle (x_{b,c} - \mu_c)^2 \big\rangle, \qquad x'_{b,c} = \frac{x_{b,c} - \mu_c}{\sigma_c}
```

  The maps keep their differences of mean and of amplitude: σ² holds the spread of the means, each map keeps a `mean` of its own, and the raw `var` of the maps, each about its own mean (M-COV), averages to 1 less that spread. What follows the standardisation is what follows without it (`standardize=False`), on x′. For one map the two standardisations are the same. The statistics of a map then depend on the others of its batch, so it is never the default. It exists in every geometry, tensor products included, and is that of the target of a synthesis with `mean_field=True` (M-SYN-TARGET). STL's function has it as its option `mean_field`, which its operator never uses and its syntheses do. **Checked** (`tests/scattering/test_standardize_batch.py`, float64): on three maps of two channels of different means and amplitudes, the statistics are those of `standardize=False` on the maps standardised in NumPy by the formula above, to 1e-10, on 2D data, periodic and open with missing pixels, on 1D and HEALPix data and on a 2D+1D product.
- The inverse, used by the syntheses: x = x′ σ + μ.
- **Source:** `WaveletOperator2Dkernel_torch.standardize`, `unstandardize`; `ST_Operator.apply`.

#### M-W1 — First layer

At each scale j, on the field downsampled to level d = j:

```latex
W_{j,\ell}\, x_c = \psi_\ell \star x_c^{(d)}, \qquad U_{j,\ell}\, x_c = \lvert W_{j,\ell}\, x_c \rvert
```

### 1.7 Scattering statistics — vanilla ScatCov

All means below are masked means at the level of the data (§1.6), with the border of §1.5. Channel pairs (c₁, c₂) are those of `cross_matrix` (STL's `compute_cross_matrix`), by default the upper triangle c₁ ≤ c₂. Storage conventions are in M-CHAN. The scales below are those of the wavelets; since LF6, on 2D, 1D and HEALPix data, they run to J, the low-pass filter taking the place of ψ at the scale J: M-LOWPASS gives these terms and the counts.

#### M-S1

- **Auto** (c₁ = c₂ = c): S1\[c, c, j, ℓ\] = ⟨ |W\_{j,ℓ} x\_c| ⟩.
- **Cross** (c₁ < c₂), with z\_c = W\_{j,ℓ} x\_c and, since LF28, an ε relative to each map, ε\_c = η ⟨|z\_c|⟩ with η = 10⁻⁸ (M-S1-EPS, §1.17, which gives the mean, the safe division where |z\_c| + ε\_c vanishes, and the derivatives):

```latex
S_1[c_1,c_2,j,\ell] = \Big\langle \frac{z_{c_1}}{(\lvert z_{c_1}\rvert + \varepsilon_{c_1})^{1/2}}\ \overline{\frac{z_{c_2}}{(\lvert z_{c_2}\rvert + \varepsilon_{c_2})^{1/2}}} \Big\rangle
```

For c₁ = c₂ this formula reduces to the auto term, up to a factor 1 − O(η); this defines what a cross-channel S1 means. In 1.0.0, as in STL, ε was the constant 10⁻⁸ for every map, which broke the scaling of the cross S1 (**OP-16**; ESTEL differs from STL here since LF28).

- **Source:** `ST_Operator.apply` (the scattering loop); `STL_2D_Kernel_Torch.divide(epsilon=1e-8, pow=0.5)`, for the form of the ratio; the relative ε is ESTEL's (M-S1-EPS).

#### M-S2

- **Auto:** S2\[c, c, j, ℓ\] = ⟨ |W\_{j,ℓ} x\_c|² ⟩.
- **Cross:** S2\[c₁, c₂, j, ℓ\] = ⟨ W\_{j,ℓ} x\_{c₁} · conj(W\_{j,ℓ} x\_{c₂}) ⟩.
- Since LF33, a covariance where the plan cannot prove a zero mean (M-COV).

#### M-S3

For j₂ ≤ j₃ (**including** j₂ = j₃), with D\_{j₂→j₃} the downsampling from the level of scale j₂ to the level of scale j₃ (M-DOWN, or M-DOWN-MASK-LINEAR with a mask):

```latex
S_3[c_1,c_2,j_2,j_3,\ell_2,\ell_3] = \Big\langle \big(\psi_{\ell_3} \star D_{j_2\to j_3} U_{j_2,\ell_2} x_{c_1}\big)\ \overline{W_{j_3,\ell_3}\, x_{c_2}} \Big\rangle
```

- Both channel orders are computed separately. **⚠ OP-14**
- STL's own comments call these indices (j₁, j₂), while the code uses (j₂, j₃); this tab follows the code. **⚠ OP-15**
- Since LF33, a covariance where the plan cannot prove a zero mean (M-COV).

#### M-S4

For j₁ ≤ j₂ ≤ j₃:

```latex
S_4[c_1,c_2,j_1,j_2,j_3,\ell_1,\ell_2,\ell_3] = \Big\langle \big(\psi_{\ell_3} \star D_{j_1\to j_3} U_{j_1,\ell_1} x_{c_1}\big)\ \overline{\big(\psi_{\ell_3} \star D_{j_2\to j_3} U_{j_2,\ell_2} x_{c_2}\big)} \Big\rangle
```

- Since LF33, a covariance where the plan cannot prove a zero mean (M-COV).

#### M-CHAN — Storage of channel pairs

- **S1 and S2:** only c₁ ≤ c₂ is filled; (c₂, c₁) stays NaN, since it is the conjugate.
- **S3 and S4:** both (c₁, c₂) and (c₂, c₁) are computed and stored.
- Conjugate duplicates at j₁ = j₂ inside S4 are also stored. This is the canonical-set question, LF20. **⚠ OP-14** Since LF20 they are not: the canonical set keeps one entry of each group (M-CANON, §1.16), and the full grid, which this entry describes, rebuilds the others.
- **Storage type.** S1 to S4 are stored as complex numbers, including the auto S1 and S2, which are real; `mean` and `var` are real.
- **Spectrum.** PS is stored as S1 and S2: c₁ ≤ c₂ only, (c₂, c₁) NaN, complex numbers with a null imaginary part; inside the scattering operator it has the pairs of the statistics, and STL's spectrum operator alone defaults to the auto spectra only (§1.9). **⚠ OP-94**
- **Channels without auto-statistics.** A channel whose diagonal entry of `cross_matrix` is False, but which appears in a cross pair, has no auto S1 or S2. With `norm="none"` its statistics are computed; `norm="self"` and `norm="ref"` raise before computing. A channel in no pair at all is an error. **⚠ OP-30**
- **Default pairs.** When `cross_matrix` (STL's `compute_cross_matrix`) is not given, STL's code uses the upper triangle of the Nc × Nc matrix: every pair c₁ ≤ c₂, so all auto and all cross terms. STL's docstring says "auto-statistics only"; ESTEL follows the code. **⚠ OP-38**
- **Source:** `_compute_and_store_cross_cov` (`redundant_channels`), `ST_Operator.apply`.

**Sihao variant** (`has_fewer_convolutions=True`): not transferred.

### 1.8 Normalisation and reductions

#### M-ORDER — Order of the operations of `apply`

1. promotion of the array to `(Nb, Nc, …)`, and channel pairs from `cross_matrix`;
2. standardisation, if asked (M-STD);
3. `mean` and `var` (M-MOM), on the possibly standardised field;
4. the scattering loop: S1 to S4 (M-S1 to M-S4);
5. the power spectrum, if asked, on the same field;
6. normalisation (M-NORM);
7. reductions, in this order and only if asked: `iso`, `angular_fourier`, `scale_cosine` (STL's `to_iso`, `to_angular_ft`, `to_scale_ft`);
8. flattening, if asked (M-FLAT).

- With standardisation, `mean` is 0 and `var` is 1 up to rounding, by construction.
- Since LF33, the data mean is removed at step 2 whatever `standardize` says, `mean` keeping its value (M-COV, "The data mean, first"); the power spectrum (step 5) reads the field as in 1.0.0.
- **Source:** `ST_Operator.apply`, `_finalize_compute`.

#### M-NORM

With `norm="self"` (STL's `store_ref`; the default), the reference is the statistics being computed, and it is **stored in the operator** (`var_ref`, `S2_ref_sqrt_chan_diag`, `PS_ref_sqrt_chan_diag`) and kept for later calls. Each new call with `norm="self"` recomputes it and replaces the stored one, with a printed message. With `norm="ref"` (STL's `load_ref`), the reference stored in the operator is used, unless one is passed to `apply`; it is an error if none exists. The typical use: `norm="self"` on the target, then `norm="ref"` on the fields compared with it, so that all are normalised by the same reference. With `ref_batch_mean=True` (STL's `norm_batch_mean`), the reference is first averaged over the batch; the default is `ref_batch_mean=False`, as in STL, whose `ST_Operator.apply` passes False:

```latex
\sigma_c(j,\ell) = \sqrt{S_2^{\text{ref}}[c,c,j,\ell]}, \qquad \text{var}^{\text{ref}} = \text{var}
```

| Statistic | Divided by |
| --- | --- |
| var | var\_ref |
| mean | not normalised |
| S1\[c₁, c₂, j, ℓ\] | √(σ\_{c₁}(j, ℓ) · σ\_{c₂}(j, ℓ)) |
| S2\[c₁, c₂, j, ℓ\] | σ\_{c₁}(j, ℓ) · σ\_{c₂}(j, ℓ) |
| S3\[c₁, c₂, j₂, j₃, ℓ₂, ℓ₃\] | σ\_{c₁}(j₂, ℓ₂) · σ\_{c₂}(j₃, ℓ₃) |
| S4\[c₁, c₂, j₁, j₂, j₃, ℓ₁, ℓ₂, ℓ₃\] | σ\_{c₁}(j₁, ℓ₁) · σ\_{c₂}(j₂, ℓ₂) |
| PS\[c₁, c₂, b\] | σᴾˢ\_{c₁}(b) · σᴾˢ\_{c₂}(b), with σᴾˢ\_c(b) = √PS\_ref\[c, c, b\] (checked, §1.9) |

Since LF6, on 2D, 1D and HEALPix data, the reference holds the low-pass scale J too, σ\_c(J, 0) (M-LOWPASS, "Normalisation").

**Other values of `norm`.** `norm="none"` (STL's `vanilla`) computes the statistics without any normalisation. In STL, `norm` is given to the constructor or to `apply`, and must be given: `None` in both the constructor and `apply` is an error. With `norm="self"`, passing a reference to `apply` is an error.

**In ESTEL** (task T2.19; transfer document, Part IV, §22, "One operator for every normalisation"), `norm` and `ref_batch_mean` are arguments of `apply` only, and of `estel.functional.scattering`, chosen at each call: `norm="self"` and `ref_batch_mean=False` by default. One operator serves every normalisation, as STL's one operator applied with STL's `store_ref`, then with STL's `load_ref`. `norm="self"` stores the reference in the operator, replacing the one it held with a warning; `norm="ref"` uses the reference passed as `ref`, else the one the operator holds, and without either is an error that says to call `apply` with `norm="self"` first or to pass `ref`; `norm="none"` stores and reads nothing. A `ref` with `norm="self"` or `norm="none"` is an error, and so is `ref_batch_mean=True` with another `norm` than `"self"`, on which it has no effect. The statistics record the `norm` and the `ref_batch_mean` they were computed with.

**The spectrum alone.** ESTEL computes the power spectrum within `STOperator` and `STOperatorTensorProd` only (`compute_PS`; decisions of 26 November 2026 on #191), normalised as above, with the same `norm` and `ref_batch_mean` as the scattering statistics. STL's spectrum operator alone normalises nothing, as `norm="none"`: its values are those of the family PS of `STOperator` with `norm="none"` and the same J.

**Order of operations.** `apply` normalises first, then applies, in this order and only if requested, `iso`, `angular_fourier`, `scale_cosine` and the flattening. Normalising after any reduction is an error.

Gradients through the reference follow from the mode (LF21, closed; OP-18): with `norm="self"` the reference is part of the computation and gradients flow through it; with `norm="ref"` it is a constant, through which no gradient flows. STL's gradient through a `norm="self"` reference is non-finite from J ≥ 2; ESTEL's is finite. **⚠ OP-121**

- **Source:** `ST_Statistics.to_norm`, `_normalize_scatcov`, `_get_sqrt_chan_diag`.

#### M-RED-ISO — Isotropy

This entry and the two after it act on the wavelet terms; what they do with a filter at the low-pass scale J, since LF6, is in M-LOWPASS, "Reductions".

- **S1, S2:** averaged over ℓ.
- **S3 and S4:** averaged over the first orientation, at fixed orientation differences modulo L:

```latex
S_3^{\text{iso}}[\dots,\delta] = \frac{1}{L} \sum_{\ell_3 - \ell_2 \equiv \delta\ (\mathrm{mod}\ L)} S_3[\dots,\ell_2,\ell_3], \qquad S_4^{\text{iso}}[\dots,\delta_2,\delta_3] = \frac{1}{L} \sum_{\ell_1} S_4[\dots,\ell_1, \ell_1+\delta_2, \ell_1+\delta_3]
```

- **Conjugation.** The orientations cover \[0, π). For a real field, the filter at ℓ + L (rotated by π) gives the conjugate response: W\_{ℓ+L} x = conj(W\_ℓ x). The sums above mix no value with a conjugate of another: each orientation of the last wavelet appears once in each sum, and only the orientations of the arms wrap, which the modulus makes periodic with no conjugate (tested against STL to 1e-18). What is true is narrower: a rotation of the field by a multiple of π/L brings one orientation of the last wavelet back conjugated, so the real parts of the reduced S3 and S4 are invariant and their imaginary parts are not. **⚠ OP-5** Since LF32, `iso` keeps the real parts alone, those of the cross S1 and S2 included, and on 1D data the orientation 0 (M-RED-CONJUGATION, §1.20).
- **Source:** `to_iso`.

#### M-RED-ANG — Angular Fourier transform

An orthonormal discrete Fourier transform over the orientation axes of S3 and S4 (`norm="ortho"`), keeping the first `angular_harmonics` (STL's `harmonics_angle`) harmonics. The default is L, so nothing is truncated, despite a code comment mentioning "zeroth, first and second harmonic". **⚠ OP-17** After `iso` it acts on the orientation differences: δ for S3, δ₂ and δ₃ for S4. The same periodicity question as M-RED-ISO applies: since LF32, without `iso`, the orientation of the last filter is transformed over the 2L orientations of \[0, 2π) (M-RED-CONJUGATION, §1.20).

- **Source:** `to_angular_ft`.

#### M-RED-SCALE — Scale cosine transform

Only after `iso`. The scales of S4 are reparametrised as (j₁, a, b) with j₂ = j₁ + a and j₃ = j₁ + b, 0 ≤ a ≤ b < `dj` (default and maximum J); those of S3 as (j₂, a) with j₃ = j₂ + a, 0 ≤ a < `dj`. An orthonormal DCT-II along the first scale (j₁ for S4, j₂ for S3) is applied:

```latex
F[k, j] = \alpha_k \cos\Big(\frac{k\pi (j + 1/2)}{J}\Big), \qquad \alpha_0 = \sqrt{1/J},\ \alpha_{k>0} = \sqrt{2/J}
```

Missing entries are set to 0 for the transform; afterwards, a harmonic is NaN wherever the entry at the same position was missing, as STL does: (k, a, b) where (j₁ = k, a, b) was missing for S4, (k, a) where (j₂ = k, a) was missing for S3; the first `scale_harmonics` (STL's `harmonics_scale`) harmonics (default J) are kept.

- **Source:** `to_scale_ft`.

#### M-FLAT — Flattening

Flattening builds one vector from the statistics.

- **Order:** `mean`, `var`, S1, S2, S3, S4, then PS if it was computed (checked, §1.9); within each family, the order of the stored tensor (row-major).
- **Missing entries:** the NaN entries are removed (`keepnans=False`, the default): the structural NaN, the means with no valid pixel, and, since LF33, those over a single one (M-COV, "The window").
- **Batch:** by default the batch axis is flattened with the rest. With `keep_batch_dim=True`, the result is `(Nb, n)`, and the NaN must be at the same positions for every batch element. With `mean_along_batch=True`, every family is first averaged over the batch.
- **Complex values:** two forms. With `flatten_complex=False`, the default, a complex vector, with `mean` and `var` cast to complex. With `flatten_complex=True`, a real vector: each complex coefficient becomes two reals (real part, imaginary part), except in S1, S2 and PS, of which only the real part is kept. Their imaginary part is null for the auto terms and for every PS, a cross PS being real (OP-19, closed): the imaginary part of the cross-channel terms of S1 and S2 is dropped too. **⚠ OP-37**
- **`mask_st`:** an optional boolean array over the flattened vector; True keeps a coefficient. Its length must be the vector's.
- **Which form is used where.** In 1.0.0, `to_vector` of ESTEL is the real form, and the syntheses use the complex form, as STL's, with `mean_along_batch` set by their `mean_field` (M-SYN-LOSS). The two forms do not carry the same information for cross-channel S1 and S2. **⚠ OP-39** Since LF20, `to_vector` of statistics that are not reduced and the vector of the loss are one vector, that of the canonical set (M-CANON, §1.16, "The vector"): the order, the missing entries, the batch and `mask_st` are those of this entry; an entry real by construction gives one real, any other two, the cross-channel S1 and S2 included. Since LF32, so is `to_vector` of reduced statistics, on their own canonical set (M-RED-CONJUGATION, §1.20, "The vector"); ESTEL no longer uses the two forms of this entry, which the oracle keeps for STL's vectors.

- **Source:** `to_flatten`.

### 1.9 Power spectrum — M-PS-2D (from master, v1.6.0)

**Status:** checked against STL's code, entry by entry, and numerically in the parity container where an entry says so (task T4.0, 23 November 2026). The options ESTEL keeps were decided by the maintainer on #148 (transfer document, Part IV, §22); those not kept are described below, marked "not transferred", and listed in reference, Appendix B.3. ESTEL's oracle comes with T4.2, the spectrum as a family of `STStatistics` with T4.4, the operator with T4.1.

**Since LF49**, ESTEL evaluates the windows of 2D data at the physical frequency of each mode (M-PS-FREQ, §1.19), which replaces the radial frequencies of this section, their N\_k and P(k), and the cut at N\_max; the rest of the section holds. What follows describes STL and ESTEL 1.0.0.

**Numerical checks.** They ran in the parity container (environment `master`, PyTorch 2.15.0, float64). The reference evaluates the formulas of this section in NumPy, apart from STL's code: it uses the full complex FFT rather than STL's half-plane layout, SciPy's Bessel function J₀ and `quad`, and builds every window, border and mask itself. It is compared with `CS_operator_2D_Kernel_Torch.apply` on five sizes, 16 × 16, 32 × 32, 32 × 16, 16 × 32 and 64 × 32 (default J), with two maps of one channel and two maps of two correlated channels (every pair c₁ ≤ c₂), fields of non-zero mean; for the estimators with missing data, the maps miss a block of 12 pixels and one isolated pixel. Every estimator runs with the log-Gaussian bins, and with the legacy bins at 16 × 16 and 32 × 16; the non-periodic ones with each mask and each crop mode. In every case the spectrum differs from the reference by at most 1.2e-15 of the largest value of its channel pair. "Checked" below names what a check adds to this comparison.

#### Frequencies and bins

- **Fourier modes and radial frequencies.** A Fourier mode is the vector of integers 𝐤 = (k₁, k₂), in mode units, with k₁ ∈ {−⌊N₁/2⌋, …, ⌈N₁/2⌉ − 1} and k₂ ∈ {0, …, ⌊N₂/2⌋} (the half plane of the real FFT along the last axis). The radial frequency is the scalar k, in the same units: the mode 𝐤 belongs to the radial frequency k = round(|𝐤|) = round(√(k₁² + k₂²)) (never a tie: a sum of two squares of integers is never the square of a half-integer), and the radial frequencies are the integers k = 0 … N\_max, with N\_max = ⌊min(N₁, N₂)/2⌋; modes with round(|𝐤|) > N\_max are dropped. A mode enters every formula below through round(|𝐤|), not through its exact modulus. Every frequency of this section (k, k\_min, k\_max, c\_b, and the edges, whose logarithms are e\_b) is in mode units. **Cycles per pixel.** A frequency k is k / (2 N\_max) cycles per pixel, that is k / N for an even square image of side N. STL computes in cycles per pixel, from 0 to 0.5: its `k_min`, `k_max` and `bin_centers` are k\_min / (2 N\_max), k\_max / (2 N\_max) and c\_b / (2 N\_max); the windows, n\_b and the borders do not depend on the unit, since only ln k − ln c\_b and k\_max / k\_min enter them. For an odd side N, 2 N\_max = N − 1: the mode k has the frequency k / N cycles per pixel, and this unit, kept on odd sizes so that the centres do not depend on the size, gives k / (N − 1); k\_max = N\_max / √2 is then ξ₀ (N − 1) / N cycles per pixel, just below the centre ξ₀ of the scale 0 ("Range"). The border β\_b of `pbc_mask`, whose kernel g\_b is evaluated with the same frequencies k / (2 N\_max), is likewise, on an odd side N, that of a side N − 1 (LF61). For a rectangular image this mixes mode numbers of two different lengths, so the binning is not isotropic: a mode (k₁, 0) of the longer axis counts as the radial frequency k₁, that is k₁ / min(N₁, N₂) cycles per pixel, although its frequency is k₁ / max(N₁, N₂). **⚠ OP-6**
- **Range.** The J of the operator, given or by default (⌊log₂ min(N₁, N₂)⌋ − 2, M-DEF, equal to ⌊log₂ N\_max⌋ − 1 on every size, even or odd), sets the band of the spectrum as it sets the scales of the scattering statistics, as in STL; J\_min = 0 by default. The coupling is by design: the 2D wavelets are centred on ξ₀ = 1/(2√2) cycles per pixel (M-WAV-2D), scale j on ξ₀ / 2^j, and with J\_min = 0 the spectrum spans k\_max = ξ₀ to k\_min = ξ₀ / 2^(J − 1) cycles per pixel, the centres of the scales 0 to J − 1 (decisions of 26 November 2026 on #191, second version). STL requires 0 ≤ J\_min ≤ J − 2 (a `ValueError` at construction), so J ≥ 2 with the spectrum. **⚠ OP-93**

```latex
k_{\min} = \frac{N_{\max}}{\sqrt2\, 2^{J-1}}, \qquad k_{\max} = \frac{N_{\max}}{\sqrt2\, 2^{J_{\min}}}
```

- **Number of bins:** n\_b = max(4, round(3 log₂(k\_max / k\_min))) = max(4, round(3 (J − 1 − J\_min))) by default, about 3 per octave.
- **Checked:** for a 64 × 64 field, the scattering operator with J not given, 3, 4 and 5 builds its spectrum with J = 4, 3, 4, 5 and n\_b = 9, 6, 9, 12; with J\_min = 1, n\_b = 6, k\_min = 2.83 and k\_max = 11.31 (STL's 0.0442 and 0.1768 cycles per pixel); with n\_b given (7), it is used. A scattering operator with J = 1 fails (OP-93).
- **Log-Gaussian windows** (`gaussian_rings`, the default). The edges e\_0 … e\_{n\_b} are evenly spaced in ln k from ln k\_min to ln k\_max; the centre of bin b is ln c\_b = (e\_b + e\_{b+1}) / 2, and the width of every bin is Δ = e\_{b+1} − e\_b. For the radial frequencies k ≥ 1:

```latex
W_b(k) = \exp\Big(-\frac{(\ln k - \ln c_b)^2}{2\Delta^2}\Big), \qquad W_b(0) = 0
```

  The windows have no compact support: every bin has a positive weight at every non-zero frequency.
- **Legacy windows** (`binning_type="legacy"`): the Littlewood-Paley windows of STL v1.x, of compact support, computed by numerical quadrature (`scipy.integrate.quad`) once per bin and radial frequency; a bin can then hold no Fourier mode (source `_build_legacy_bin_masks`). **⚠ OP-95** **Not transferred** (decision of the maintainer on #148): ESTEL builds the log-Gaussian windows only.
- **Checked:** the log-Gaussian windows and centres equal the reference to 1.2e-15, the legacy ones to 3.3e-16.
- **Bin normalisation:** Z\_b = Σ\_k N\_k W\_b(k), where N\_k is the number of Fourier modes 𝐤 with round(|𝐤|) = k: in STL's half-plane layout, every column counted twice except the zero column and, when N₂ is even, the Nyquist column, which is the number of such modes in the full plane. When N₂ is odd, the last column of the half plane, k₂ = (N₂ − 1)/2, is not a Nyquist column: its mirror, k₂ = −(N₂ − 1)/2, is another mode of the full plane, and it is counted twice, as every column but the zero column (LF61). **Checked:** N\_k equals the count of the full plane exactly; on odd sizes too (15 × 17, 16 × 17, 17 × 16, 17 × 17, 33 × 33: ESTEL's N\_k, counted on the half plane, equals the oracle's, counted on the full plane; LF61, 23 December 2026).

#### Estimators

All use the orthonormal 2D FFT, x̂ = FFT2(x) / √(N₁N₂), on the half plane of the last axis (`rfft2`). **Only the real part** of cross-spectra is computed, and nothing is lost: the average of a cross-spectrum of real fields over a radial frequency is real. For a real field x̂(−𝐤) = conj(x̂(𝐤)), and 𝐤 and −𝐤 belong to the same radial frequency, so their two terms of a sum over it are conjugates, and add to twice their real part; a mode that is its own opposite modulo the sizes, the zero mode and the Nyquist modes of an even size, gives one real term. The `fft` estimator counts each mode of the half plane with its weight w\_𝐤, so its real part is the sum over the full plane; the band maps of the other three estimators are real. The phase between two channels along a direction, which no average over a radial frequency holds, would be another statistic (decision of 20 November 2026; LF53). **Checked** on the full plane: the sums of x̂\_{c₁} conj(x̂\_{c₂}) over each radial frequency have an imaginary part below 1e-12 of the largest of them, on two channels shifted against each other, whose modes one by one are complex, and the band maps computed with the complex inverse FFT are real to the same tolerance. **⚠ OP-19** (closed)

**`fft`** (periodic, no missing data): the radial spectrum is, with w\_𝐤 the half-plane weight of the mode (2, or 1 for the zero and Nyquist columns),

```latex
P(k) = \frac{1}{N_k} \sum_{\mathbf{k}:\ \mathrm{round}(|\mathbf{k}|) = k} w_{\mathbf{k}}\, \mathrm{Re}\big(\hat x_{c_1}(\mathbf{k})\, \overline{\hat x_{c_2}(\mathbf{k})}\big)
```

then binned:

```latex
PS_b = \frac{\sum_k N_k W_b(k)\, P(k)}{Z_b}
```

- **Checked:** to 6.9e-16 with the log-Gaussian windows and 4.1e-16 with the legacy ones. STL also computes it on odd sizes, and agrees with the reference there (31 × 32, 32 × 31, 33 × 33: 3.3e-16); ESTEL's estimators did not in 1.0.0, and do since LF61 (OP-20, below).

**Band maps**, used by the next three estimators:

```latex
f_b = \mathrm{FFT2}^{-1}_{\text{ortho}}\Big(\hat x(\mathbf{k})\, \sqrt{W_b(\mathrm{round}(|\mathbf{k}|))}\Big), \qquad \sqrt{W_b} = 0\ \text{for}\ \mathrm{round}(|\mathbf{k}|) > N_{\max}
```

computed with the inverse real FFT (`irfft2`) given the sizes (N₁, N₂) of the data, so that a band map has the shape of its data, on even and odd sizes (specified with LF61; ESTEL's estimators already gave the sizes in 1.0.0, behind the refusal below). The half plane alone does not tell the width: its last axis has K\_x = ⌊N₂/2⌋ + 1 modes for N₂ = 2(K\_x − 1) and for N₂ = 2 K\_x − 1, and STL's `irfft2`, called without the sizes, takes the even one, 2(K\_x − 1). In STL, for an odd last size, the band maps therefore have N₂ − 1 columns and the three estimators fail with a `RuntimeError` (a shape mismatch); an odd N₁ runs. In 1.0.0 ESTEL required even sizes for every estimator, `fft` included, and raised a clear error at construction on an odd size, where STL computes `fft` on any size (decision of the maintainer on #148). LF61 removes that refusal, in ESTEL and in its oracle, and changes no computation: every estimator of ESTEL accepts even and odd sizes, with the formulas of this section as they are: on the full plane nothing depends on the parity of the sizes, and on the half plane only the weight of the last column does ("Bin normalisation"). **⚠ OP-20** (closed) **Checked:** the band maps computed on the full plane are real to 1.2e-15; in STL, (32, 31) and (33, 33) fail as written, (31, 32) runs. On 15 × 17, 16 × 17, 17 × 16, 17 × 17 and 33 × 33 (J = 2, two maps of two channels, 4 and 3 bins, each estimator forced, those with missing data on maps that miss 19 pixels), the four estimators of ESTEL, on the half plane, equal the oracle, on the full plane, to 1.8e-15 of the largest value of the spectrum, and each band map has the shape of its data (LF61, 23 December 2026). **Through `STOperator`**, an odd size still has no spectrum: the spectrum needs J ≥ 2 ("Range", OP-93), and the scattering statistics computed with it then need even sizes (M-DATA-2D, "Size", OP-8). On an odd size, `STOperator` raises the error of OP-8 at J ≥ 2 and that of OP-93 at J = 1, and both say to crop or pad the data to even sizes; that of OP-93 says so on an odd size only, where a larger J is no way out. **⚠ OP-97**

**`pbc_mask`** (non-periodic):

```latex
PS_b = \frac{N_{\text{pix}}}{\sum_n M_b[n]}\ \frac{1}{Z_b} \sum_n M_b[n]\, f_{b,c_1}[n]\, f_{b,c_2}[n]
```

- **The border mask** M\_b, of border β\_b pixels, at n = (n₁, n₂):
  - `"hard"` (the default): M\_b[n] = 1 if β\_b ≤ n₁ < N₁ − β\_b and β\_b ≤ n₂ < N₂ − β\_b, else 0;
  - `"smooth"`: M\_b[n] = ∏ᵢ ½ (1 − cos(π min(min(nᵢ, Nᵢ − 1 − nᵢ) / β\_b, 1))), a raised cosine, null on the outermost pixels; M\_b = 1 if β\_b = 0. **Not transferred** (decision of the maintainer on #148); the non-periodic estimator is redesigned later (LF7).
- **The border** β\_b is the radius that holds **60 %** of the energy of g\_b, the kernel of bin b in pixel space: the 2D inverse Fourier transform of the radial window W\_b, a Hankel transform, evaluated at the integer radii ρ = 0 … N\_max (in pixels) by a Riemann sum over the radial frequencies (in cycles per pixel, the frequency k / (2 N\_max) and the step 1 / (2 N\_max)):

```latex
g_b(\rho) = \frac{\pi}{2 N_{\max}^2} \sum_{k=0}^{N_{\max}} W_b(k)\, k\, J_0\Big(\frac{\pi \rho k}{N_{\max}}\Big), \qquad
Q_b(\rho) = \int_0^\rho 2\pi \rho'\, g_b(\rho')^2\, d\rho'
```

  Q\_b is the cumulative trapezoidal rule on the integer radii, Q\_b(0) = 0; β\_b is the smallest ρ with Q\_b(ρ) ≥ 0.60 Q\_b(N\_max), and 0 for a bin whose window is null on the grid (Q\_b = 0). The fraction is that of the energy within ρ ≤ N\_max, not of the total, and it is computed from W\_b, whereas each band map carries √W\_b. **⚠ OP-96** (reproduced in 1.0.0; its fix belongs with LF7.) The fraction 0.60 (`energy_fraction`) is not reachable from the constructor. **⚠ OP-21**
- **The Bessel function J₀.** STL computes it with `torch.special.bessel_j0`. NumPy has no Bessel function J₀, and SciPy is not a dependency of ESTEL: ESTEL implements the Bessel function J₀ in NumPy, within the plan, without adding SciPy (decision of the maintainer on #148). Its argument π ρ k / N\_max runs from 0 to π N\_max, about 804 at 512 pixels, so a power series alone does not do. Required accuracy: an absolute error of at most 1e-12 on that range, computed in float64 in the plan whatever the dtype of the data. SciPy's `scipy.special.j0` gives the same borders as STL. STL's `torch.special.bessel_j0` is itself accurate to only 3.8e-7 in float64 on [2.76, 14.37] (PyTorch 2.15.0); the borders do not depend on it, their margin being 3.2e-5 (below).
- **Crop modes:** `flexible_crop` (the default) uses β\_b for bin b, `largest_crop` uses max\_b β\_b for every bin. `largest_crop` is **not transferred** (decision of the maintainer on #148), for the same reason as the smooth mask (LF7): ESTEL uses β\_b for bin b.
- **Checked:** the borders equal the reference in 229 configurations: sizes 16 to 512, every J from 2 to log₂ N + 1 and every J\_min, both kinds of windows. In none of them does Q\_b(ρ) / Q\_b(N\_max) come closer to 0.60 than 3.2e-5, at any radius: an error of 1e-12 on the Bessel function J₀ leaves every border unchanged. The borders are not monotone in b: [4, 3, 3, 3] at 16 × 16, [5, 4, 3, 3, 2, 3] at 32 × 32 (default J); [13, 13, 10, 17, 16, 7, 10, 8, 6, 5, 4, 3, 3, 2, 3] at 64 × 64 with J = 6. Their largest value is about 0.3 N\_max at the default J (10, 19, 38 and 75 pixels at 64, 128, 256 and 512), and up to 0.75 N\_max at 16 × 16 (legacy windows: [5, 5, 5, 6]). The spectrum equals the reference to 8.6e-16 for each mask and each crop mode.
- **An empty border.** A bin whose border covers the whole image (2 β\_b ≥ min(N₁, N₂), so that M\_b is null everywhere) has nothing to average: ESTEL raises a `ValueError` at construction for `pbc_mask` and `pbc_nan_mask`, where STL divides 0 by 0 (decision of 29 November 2026, P4-06). It happens only on very small images with many bins (8 × 8, J = 2, 30 bins).

**`nan_mask`** (periodic, missing data):

- each map (each batch element and channel) has its missing pixels filled with the mean of its pixels valid in that map, then is band-filtered; STL accepts missing pixels that differ per map, ESTEL one mask per batch element, shared by its channels (M-DATA-2D, M-MASK-BATCH) **⚠ OP-98**;
- a pixel is observed only if it is valid in every batch element and channel, in STL and in ESTEL 1.0.0, or in its own batch element, since LF54 (M-MASK-BATCH, "The spectrum"); the estimate sums over these pixels only:

```latex
PS_b = \frac{N_{\text{pix}}}{N_{\text{obs}}}\ \frac{1}{Z_b} \sum_{n\ \text{observed}} f_{b,c_1}[n]\, f_{b,c_2}[n]
```

- no observed pixel raises a `ValueError`.

The filling leaks into neighbouring pixels through the filtering. **⚠ OP-7** **Checked:** to 9.5e-16; on data without missing pixels it equals `fft` to 6.4e-16.

**`pbc_nan_mask`** (non-periodic, missing data): as `pbc_mask`, with M\_b multiplied by the observed mask O (as in `nan_mask`) in the sum and in its prefactor, N\_pix / Σ\_n M\_b[n] O[n]; a bin whose product is null everywhere raises a `ValueError`. **Checked:** to 1.1e-15, for each mask and each crop mode.

**Data with missing pixels** given to `fft` or `pbc_mask` raise a `ValueError` at `apply`. **Checked:** a scattering operator built on data without NaN fails so on data with NaN. In ESTEL the missing pixels are static, known when the operator is built: the error comes at construction. **⚠ OP-98**

#### Choice of estimator

Automatic, when the operator is built, from the example data. `pbc=None` counts as periodic (compare OP-4). The scattering operator's `spectrum_method` overrides it.

| Data | Estimator |
| --- | --- |
| NaN present, `pbc=False` | `pbc_nan_mask` |
| NaN present, otherwise | `nan_mask` |
| no NaN, `pbc=False` | `pbc_mask` |
| no NaN, otherwise | `fft` |

- **Checked:** the four rows, with `pbc` True, None and False; `spectrum_method="pbc_mask"` on periodic data gives `pbc_mask`.

#### Channel pairs and layout

- **Shape** (Nb, Nc, Nc, n\_b), stored as complex numbers (complex128 in float64) whose imaginary part is exactly 0, as S1 and S2 (M-CHAN).
- **Pairs.** Only c₁ ≤ c₂ is computed, for the pairs that `cross_matrix` holds; the other entries, (c₂, c₁) included, are NaN. The spectrum is real and symmetric in the two channels: PS\[c₂, c₁\] would equal PS\[c₁, c₂\].
- **Default pairs.** Inside the scattering operator, the spectrum has the pairs of the scattering statistics (M-CHAN; default: every pair c₁ ≤ c₂). STL's spectrum operator alone defaults to the auto spectra only. In ESTEL, `cross_matrix=None` means every pair c₁ ≤ c₂ on `STOperator`, and one matrix selects the pairs of the scattering statistics and of the spectrum alike (decision of the maintainer on #148); STL's operator alone, with its auto spectra, is reached by passing `cross_matrix=numpy.eye(Nc, dtype=bool)`. **⚠ OP-94**
- **Checked:** NaN exactly at c₁ > c₂, auto spectra only by default; the scattering operator's spectrum equals, bit for bit, that of the spectrum operator with the upper triangle, for the four estimators (32 × 32 periodic and not, with and without missing pixels; 32 × 16 non-periodic).

#### In the scattering operator

- **Construction.** STL's scattering operator always builds its spectrum operator, even with `compute_PS=False`, passing it J when J is given, and `n_bins`, `spectrum_method` and `Jmin` when they are given. **⚠ OP-93** ESTEL's `STOperator` builds its spectrum only when `compute_PS=True`, over the band of its J, given or by default (see "Range"); ESTEL has no spectrum operator alone (decisions of 26 November 2026 on #191). J = 1 with `compute_PS=False` is accepted, and with `compute_PS=True` a J < 2 + J\_min raises a clear error at construction, which says to pass `compute_PS=False` or to use larger data. When the spectrum is not computed (`compute_PS=False`, or data without one: HEALPix data), a value of `n_bins`, `Jmin` or `spectrum_method` other than its default raises a clear error, which says that these options act only with `compute_PS=True` (decisions of the maintainer on #148).
- **Field.** The spectrum is computed on the field at full resolution, after the standardisation when `standardize` is set (M-STD). **Checked:** with `standardize=True` it equals the spectrum of the standardised field to 2.5e-16, and differs from that of the raw field by 93 % of its largest value.
- **Normalisation** (M-NORM): σᴾˢ\_c(b) = √PS\_ref\[c, c, b\], per batch element, or of the batch mean of PS\_ref\[c, c, b\] with `ref_batch_mean=True`. A channel without auto spectrum cannot be normalised: `norm="self"` and `norm="ref"` raise (OP-30). **Checked:** `norm="self"`, `norm="self"` with the batch mean and `norm="ref"` on another field give the formula bit for bit; the stored reference has shape (Nb, Nc, n\_b), and (1, Nc, n\_b) with the batch mean.
- **Reductions.** `iso`, `angular_fourier` and `scale_cosine` leave the spectrum as it is (read in `to_iso`, `to_angular_ft`, `to_scale_ft`).
- **Flattening** (M-FLAT): the spectrum comes last, after S4. **Checked:** for the five cases above, the complex vector ends with the finite entries of PS in row-major order, and the real vector with their real parts (one real number each).

#### Options

Decided by the maintainer on #148 (transfer document, Part IV, §22). Every option is set at construction; STL's per-call overrides of `apply` (`spectrum_method`, `get_crop_border_size_method`, `pbc_mask_type`) are not transferred.

| Option | ESTEL | Default | STL |
| --- | --- | --- | --- |
| number of bins | `n_bins` | `None`: max(4, round(3 (J − 1 − J\_min))) | `n_bins` |
| J | `J` of `STOperator`, the same for the scales and the band of the spectrum | `None`: ⌊log₂ min(N₁, N₂)⌋ − 2 (M-DEF) | `J` |
| J\_min | `Jmin` of `STOperator` | 0, with 0 ≤ J\_min ≤ J − 2 | `Jmin` |
| estimator | `spectrum_method` of `STOperator` | `"auto"`: the choice above | `spectrum_method` |
| channel pairs | `cross_matrix` | `None`: every pair c₁ ≤ c₂ (OP-94) | `compute_cross_spectrum_matrix`, default the auto spectra |
| spectrum in the scattering statistics | `compute_PS` of `STOperator` and of `STOperatorTensorProd`, at construction only | True for 2D data, and for 1D data and tensor products since LF10 (M-PS-1D, M-PS-TENSORPROD) | `compute_PS`, also in `apply` |
| reference of `norm="ref"` | `apply(data, ref=…)` | — | `PS_ref_sqrt_chan_diag` |
| bin centres c\_b | `STStatistics.bin_centers`, the coordinate of the axis `bin` of `"PS"`, in cycles per pixel as STL: c\_b / (2 N\_max), which is c\_b itself since LF49 (§1.19) | — | `bin_centers`, in cycles per pixel: c\_b / (2 N\_max) |
| fraction of the border energy | fixed at 0.60 (OP-21) | — | `energy_fraction` of `estimate_pbc_border_crop` |

Not transferred: the legacy windows (`binning_type="legacy"`), `largest_crop`, the smooth mask (`pbc_mask_type="smooth"`), the per-call overrides; `build_pbc_mask` is internal to the plan; `plot_cross_spectrum` goes with STL's plotting utilities (reference, §9.1); `device` and `dtype` are those of ESTEL's backend.

- **Source (master, `8eaf769`):** `CS_operator_2D_Kernel_Torch` (`__init__`, `_build_fft_index`, `_build_bin_windows`, `_build_log_gaussian_bin_masks`, `_build_legacy_bin_masks`, `estimate_pbc_border_crop`, `build_pbc_mask`, `_build_hard_pbc_mask`, `_build_smooth_pbc_mask`, `apply`, `_cross_pk`, `_bin_pk`, `_apply_fft`, `_apply_pbc_mask`, `_apply_nan_mask`, `_apply_pbc_nan_mask`); `STL_2D_Kernel_Torch.get_CS_op`; `ST_Operator.__init__`, `ST_Operator.apply`; `ST_Statistics.to_norm`, `_get_sqrt_chan_diag`, `to_flatten`.

### 1.10 Defaults — M-DEF

| Parameter | Default |
| --- | --- |
| J | ⌊log₂ min(N₁, N₂)⌋ − 2 (can violate the size constraint, OP-8) |
| L | 4 |
| K (kernel size) | 5 |
| Wavelet type | bump-steerable |
| Low-pass scale | none in STL; in ESTEL the scale J, always, since LF6 (M-LOWPASS) |
| τ (NaN threshold) | 0.33 |
| Border method | fully flexible |
| `norm` | `"self"` (STL's `store_ref`), with `ref_batch_mean=False` (STL's `norm_batch_mean`); in ESTEL, arguments of `apply`, not of the constructor (M-NORM) |
| `compute_PS` | True |
| `cross_matrix` (STL's `compute_cross_matrix`) | upper triangle (all pairs c₁ ≤ c₂) |
| `standardize` | False in STL; True in ESTEL (OP-120) |
| `replace_nan_value` | NaN |
| PS estimator | automatic, from `pbc` and the missing pixels of the example data (§1.9) |
| PS range | J, the J of the operator, J\_min = 0 |
| PS binning | log-Gaussian, n\_b = max(4, round(3 (J − 1 − J\_min))), about 3 bins per octave |

### 1.11 Open points found in the 2D code

**Rule for these open points.** In 1.0.0, ESTEL reproduces STL wherever STL gives a result, problems included; most open points are fixed afterwards, each as a traced change. Where STL gives no usable value (OP-8), ESTEL raises a clear error instead; a mean with no valid pixel (OP-3) gives a NaN coefficient, as in STL.

**Status of a point.** Each table gives it: `reproduced`, ESTEL reproduces STL in 1.0.0, the point included; `differs`, ESTEL does otherwise, and the proposal or the entry says how; `open`, still to decide, by the task or the entry of the register that the proposal names; `later (LFn)`, deferred to the register (reference, §10.1); `closed`, no longer a point. A point stays in its table whatever its status.

Grouped in three categories: (A) points that affect values or correctness, (B) conventions to document, (C) transfer and API points.

#### A. Values and correctness

| # | Point | Proposal | Status |
| --- | --- | --- | --- |
| OP-1 | Filtering is a correlation, not a convolution; complex coefficients are the conjugates of the textbook definition | reproduce, document | reproduced |
| OP-2 | Even-sized smoothing kernel with asymmetric padding (2/3): possible half-pixel shift per level, questioned by a `TODO` | reproduce for parity; revisit in a major | reproduced |
| OP-3 | Masked mean divides by zero when no pixel is valid | revised: the coefficient is NaN, as in STL, decided statically by the plan; ESTEL warns once, listing such coefficients, and raises only if a whole family is empty | reproduced |
| OP-4 | `pbc=None` breaks the scattering transform but means "periodic" for spectra | require an explicit boolean in ESTEL | differs |
| OP-5 | `iso` and `angular_fourier` average over orientations that cover \[0, π): the real parts of the reduced S3 and S4 are invariant under rotations by multiples of π/L, their imaginary parts are not | closed by LF32: `iso` returns the real parts only, and `angular_fourier` without `iso` transforms the last filter over \[0, 2π) (M-RED-CONJUGATION, §1.20) | differs |
| OP-6 | Radial binning of the spectrum is not isotropic for rectangular images | reproduced and documented in 1.0.0, without restricting the tests to square images; removed by LF49, which bins each mode at its physical frequency (M-PS-FREQ) | closed |
| OP-7 | `nan_mask` fills missing pixels with the mean before filtering, leaking near mask edges | reproduce, document; better estimator in step 2 | reproduced |
| OP-8 | The default J does not ensure that the sizes are divisible by 2^(J−1), so the default operator can fail on sizes that are not powers of two | decided: ESTEL rejects the combination at construction with a clear message; STL fails here, so parity is not concerned | differs |
| OP-31 | STL builds its wavelet kernels at torch's default dtype, float32 unless changed, although the rest of its computation is in float64; its kernels therefore have float32 precision | ESTEL builds them in float64; the parity harness runs STL with float64 as torch's default dtype (transfer document, Part II, §14.2) | differs |
| OP-35 | STL computes S3 on the layer-2 mask alone, assuming it contains the layer-1 mask; for some masked 1D data the assumption fails and STL's S3 is NaN | ESTEL uses the union of the two masks, as the formula defines; both agree wherever STL gives a value | differs |
| OP-58 | The 2D kernels are not rotations of each other (5e-3 at 90 degrees, from the unpaired frequency −N/2 of the design grid), and their energies differ by 3.2 % between axes and diagonals | reproduce; a requirement of the joint design (reference, §10.7.10) | reproduced |
| OP-59 | The 2D smoothing table sums to 1.00000004 and is separable only to 2e-8; a mean is multiplied by that sum at each downsampling | reproduce; a separable kernel is a change of values, for step 2 | reproduced |
| OP-60 | With missing data and J ≥ 2, the gradient of STL's statistics with respect to the field is NaN at the valid pixels, although every statistic is finite: at every valid pixel of the benchmark case `planar-masked` (512 × 512, J = 7, non-periodic, 10.1 % missing: 235 584 pixels of 235 584), and 0 at the missing ones. The cause is the default `replace_nan_value=NaN` of `ST_Operator` (OP-27): after each downsampling, `downsample` writes NaN in the coarse pixels declared invalid (M-DOWN-MASK). These pixels go through the wavelet convolution, the modulus (`modulus`, `data.array.abs()`) and the products of `cov`, and `maskmean` then removes them from the mean with `torch.where(~mask, x, 0.0)`. In the backward pass that `where` sends them a zero gradient, which the modulus and the products multiply by a NaN local derivative (the sign of a NaN, or the NaN factor): 0 × NaN = NaN, first in the backward pass of `abs`, and the transposed convolutions and downsamplings spread it to the valid pixels. The values are not concerned. With `replace_nan_value=None`, which STL's syntheses pass, or 0, STL's statistics are the same bit for bit and its gradient is finite, equal to ESTEL's to 4e-16 of its largest value on that case (T2.16) | ESTEL keeps a finite gradient: it uses weights, never NaN values (OP-27, M-MEAN); where STL's gradient is NaN, ESTEL's is compared with STL run with `replace_nan_value=None` | differs |
| OP-61 | A reduced border (OP-13) biases the coarsest non-periodic means. On a 64 × 64 field with J = 5 the level of scale 4 has 4 × 4 pixels: the border of M-BORDER (2 pixels for S1 and S2, more for S3 and S4) is too large and is reduced to 1 pixel, so the mean runs over 2 × 2 pixels that the padding still reaches. Measured on a stationary log-normal process, the same periodic fields read with `pbc=False` and with `pbc=True` (512 seeded draws, raw statistics, L = 4): at j = 4 the non-periodic S2 is 18.8 to 24.7 % below the periodic one according to the orientation (7.5 to 11.5 standard errors of the paired difference), and S1 10.2 to 13.7 % below; 446 of the 2 064 real numbers of S3 and S4 whose mean is at scale 4 are beyond 6.1 standard errors as well, the threshold of the test, and no coefficient of the finer scales is (largest 2.8). STL gives the same values on the same fields (`master`, parity container: equal to ESTEL to 5e-16 of the largest coefficient), so the gap is a property of STL's estimator. At 128 × 128 and 256 × 256 with J = 5, the means with a reduced border keep less than a quarter of the pixels of their level, and no gap is seen on the others (64 draws; at 128 × 128 the non-periodic means of scale 4, with a full border of 2 pixels on an 8 × 8 level, stay within 2.1 standard errors with 256 draws, on six seeds). `tests/consistency/` kept the case as its positive control (T2.16) until LF57 | reproduce in step 1. For step 2: a mean whose border cannot be cropped in full is not computed (a NaN coefficient with one warning, as a mean with no valid pixel, OP-3), or J is limited so that every level holds its border. A less conservative border crop, tuned so that no mean is too small or empty, is to test too (LF57). Since LF57, M-CROP (§1.12) replaces the reduction on 2D and 1D data: at 64 × 64 with J = 5 the means of scale 4 are NaN, and `tests/consistency/` tests that the gap is gone | differs |
| OP-62 | Two formulas take a scale for the level at which it is computed, which is exact in 1.0.0, where d = j: the border of M-BORDER, β = ⌈ 2^(j−d) · ⌊K/2⌋ ⌉ after one convolution, β₁ = ⌈ 2^(j₂−j₃) · ⌊K/2⌋ ⌉ and β = ⌈ 2^(j₃−d) · (β₁ + ⌊K/2⌋) ⌉ after two, whose exponents are differences of levels written with scales; and the size condition of M-DATA-2D, divisible by 2^(J−1), the level of the last scale. When a scale is no longer computed at its own level (voices, LF41), both read the level of the scale from the plan, where T2.18 put it (issue #115) | keep in 1.0.0, where d = j; write them with the level of the scale when it differs | later (LF41) |
| OP-121 | STL's gradient through a `norm="self"` (STL's `store_ref`) reference is non-finite at every pixel as soon as J ≥ 2, although its statistics and the loss are finite. STL fills its full grids with NaN where no coefficient exists (`ST_Operator.py:455-469`), and `_normalize_scatcov` divides the whole grids of S3 and S4, structural NaN included, by products of `S2_ref_sqrt_chan_diag` (`ST_Statistics.py:175`, `:179`), which STL's `store_ref` keeps in the computation: the backward pass of the division multiplies the zero cotangent of a dropped NaN entry by that NaN (0 · NaN) and carries the NaN into the reference, then into every pixel (measured on STL `master` 8eaf769, float64, from 32 × 32 with J = 3; `norm="none"` is finite) | ESTEL keeps a finite gradient: its compact layout stores no structural coefficient and its normalisation divides only the coefficients that exist; checked against central differences on the default path (`tests/differentiation/test_scattering.py`; decision of 29 November 2026, P2B-11) | differs |

#### B. Conventions to document

| # | Point | Proposal | Status |
| --- | --- | --- | --- |
| OP-9 | Width factor 2.5 tuned for L = 4 only: the valid range of L to set | reproduce in 1.0.0; a robust definition of the width factor for every L, tested, in step 2 (LF50) | reproduced |
| OP-10 | Kernels cropped to 5×5 and centred, not renormalised; effective filters are cascades | reproduce, document; LF51 | reproduced |
| OP-11 | `var` and every STL "covariance" are non-centred second moments (OP-36) | reproduce, document; changed in step 2 (LF33). Since LF33, `var` is the variance and S2, S3 and S4 are covariances where the plan cannot prove a zero mean (M-COV, §1.14) | differs |
| OP-12 | NaN threshold τ = 0.33 in 2D, 0.5 in 1D; reweighting 1/(1−f); a pixel whose missing fraction equals τ exactly is decided by the last bit of the smoothing kernel: ESTEL reproduces STL's correctly rounded smoothing kernel (`math.fsum`), and in float32 such ties may be decided differently from STL | reproduce, document; LF52. Since LF52, M-DOWN-MASK-LINEAR (§1.18) has one τ = 0.33 on 2D, 1D and HEALPix data, applied once to the fraction of a level, which the plan computes in float64 whatever the dtype; the blocks of tensor products keep 0.33 and 0.5 | differs |
| OP-13 | Borders too large for the array are reduced, with a warning | reproduce, document; its effect is measured in OP-61. Since LF57, M-CROP (§1.12) replaces the reduction on 2D and 1D data and on the blocks of tensor products: a mean whose crop leaves no pixel is NaN (OP-3) | differs |
| OP-14 | S1/S2 store c₁ ≤ c₂ only, S3/S4 both orders; conjugate duplicates (LF20) | reproduce; LF20. Since LF20, the canonical set stores no duplicate (M-CANON, §1.16) | differs |
| OP-15 | Scale indices of S3 named (j₁, j₂) in STL's comments, (j₂, j₃) in the code | document; ESTEL numbers the wavelets in the order they are applied (transfer document, Part IV, §22, R-A01) | reproduced |
| OP-16 | Definition of cross-channel S1, with ε = 10⁻⁸ | reproduce; LF28. Since LF28, M-S1-EPS (§1.17) replaces the constant with an ε relative to each map, η = 10⁻⁸ times its mean modulus: the cross S1 scales as the auto S1 | differs |
| OP-17 | `angular_fourier` (STL's `to_angular_ft`) keeps all L harmonics by default, contrary to a code comment | reproduce, document. Since LF32, without `iso` on 2D and HEALPix data, all is 2L along the last filter (M-RED-CONJUGATION, §1.20) | reproduced |
| OP-18 | Gradients through the normalisation reference: decided, they follow from the mode (LF21, closed): with `norm="self"` the reference is part of the computation and gradients flow through it; with `norm="ref"` it is a constant | decided: nothing else to design | closed |
| OP-19 | Only the real part of cross-spectra is kept | nothing to keep: averaged over a radial frequency, a cross-spectrum of real fields is real, so the part left out is null (M-PS-2D, "Estimators"; decision of 20 November 2026, LF53) | closed |
| OP-20 | The spectrum code requires even sizes (inverse FFT width): the three band-map estimators fail when the last size is odd; STL computes `fft` on any size (§1.9) | decided on #148: in 1.0.0 the spectrum required even sizes for every estimator, `fft` included, with a clear error at construction. ESTEL's band maps were already computed with the sizes of the data given to the inverse FFT, and its N\_k already counted the last column of an odd width twice: LF61 specifies both (§1.9, "Band maps", "Bin normalisation") and removes the refusal, so that every estimator accepts even and odd sizes; STL gives no value for the three band-map estimators on an odd last size, so parity is not concerned. What is left, the sizes of the scattering loop, is OP-97 | closed |
| OP-21 | Spectrum border mask at 60 % of the point-spread energy, hard by default | reproduce; LF7 | reproduced |
| OP-22 | Orientation convention: θ\_ℓ = πℓ/L + π/2 from axis 1 | reproduce, document; a change of convention is card LF80 | reproduced |
| OP-30 | A channel with cross statistics but no auto statistics (no diagonal entry in `cross_matrix`) has no normalisation scale: STL's normalised cross statistics are NaN, with a warning | ESTEL raises before computing with `norm="self"` and `norm="ref"`, naming the channels; `norm="none"` computes them (decision of 29 November 2026, transfer document, Part II, §9.2); step 2 may compute the missing auto statistics for the reference instead (LF79) | differs |
| OP-32 | The per-level energy partition P of STL's kernels is only close to 1. Measured on the 5-tap kernels: in 1D, within 0.1 of 1 up to ω = 3π/4, falling to 0.23 at the Nyquist frequency; in 2D (L = 4, J = 5, with φ\_J), Λ lies between 0.22 and 1.76 in the disc of radius π, is anisotropic (more energy on the diagonals than on the axes), and is close to 0 in the corners of the frequency square | reproduce, document; LF22 | reproduced |
| OP-33 | Gain convention: the analytic wavelets have a maximum gain of 1, so on real data they measure half the energy of their band; Λ counts both signs to compensate. Normalised statistics do not depend on it | reproduce, document | reproduced |
| OP-34 | Tensor products (M-LP): the low-pass filter of a block is dropped, with a warning, when the block size is not divisible by 2^(J\_a), because STL obtains it by one more downsampling than the coarsest wavelet | reproduce, document; LF6. Since LF6, every block has its low-pass filter, whatever its sizes (M-LOWPASS) | differs |
| OP-36 | STL computes raw second moments, not covariances; its `cov` has a `remove_mean` argument that was never implemented. This is exact for periodic 2D and 1D data and tensor products without mask. Otherwise the forgotten term M1(A)·conj(M1(B)), relative to the covariance, measured on a test field (orders of magnitude): from 1e-6 at j = 0 to 1e-2 at the coarsest scale for non-periodic data; about ten times more with a mask covering 20 % of the pixels; of order 1 for any term whose last filter is a low-pass filter | reproduce, document; LF33. Since LF33, M-COV (§1.14) subtracts it where the plan cannot prove a zero mean | differs |
| OP-37 | When flattening to a real vector, STL keeps only the real part of S1, S2 and PS, assuming they are real; this holds for the auto terms and for PS (OP-19), but the imaginary part of the cross-channel terms of S1 and S2 is dropped, with the information it carries | reproduce, document; LF53. With the canonical set, `to_vector` of statistics that are not reduced holds both parts of the cross-channel S1 and S2 (M-CANON, §1.16, "The vector"); that of reduced statistics holds the parts that are not null by construction (M-RED-CONJUGATION, §1.20) | differs |
| OP-38 | Default of `cross_matrix` (STL's `compute_cross_matrix`): STL's code computes every pair c₁ ≤ c₂; its docstring says auto statistics only. ESTEL follows the code | follow STL's code | reproduced |
| OP-39 | The real flattening drops the imaginary part of the cross-channel S1 and S2; STL's syntheses use the complex flattening, which keeps it, so `to_vector` and the synthesis loss do not see the same coefficients | reproduce: the synthesis loss keeps the complex form and `to_vector` stays as it is (transfer document, Part IV, §22, "The vector of the synthesis loss"). Since LF20, `to_vector` and the loss are one vector, that of the canonical set (M-CANON, §1.16, "The vector") | differs |
| OP-96 | The border of the non-periodic spectrum (§1.9) is computed from the point-spread function of W\_b, whereas each band map carries √W\_b; its 60 % are of the energy within ρ ≤ N\_max, not of the total; the borders are not monotone in the bin (64 × 64, J = 6: 13, 13, 10, 17, 16, 7, …) | reproduced in 1.0.0 (decision on #148); its fix belongs with LF7 | reproduced |

#### C. Transfer and API

| # | Point | Proposal | Status |
| --- | --- | --- | --- |
| OP-23 | The bump-steerable bank lives in STL's Fourier-space class; port it to `wavelets/banks.py` | ported to `wavelets/_banks_cartesian.py` (T2.2) | closed |
| OP-24 | STL's kernel class also offers Morlet wavelets, decided: not transferred; a general optimisation of the wavelets comes later (LF22) | not transferred | closed |
| OP-25 | `sigma_smooth` has no effect: drop it from the API | dropped from the API | differs |
| OP-26 | A missing-data mask must be one 2D map, shared by all batch elements and channels; auto-detection fails on batched examples | reproduced in 1.0.0; since LF54, one mask per batch element on 2D, 1D and HEALPix data, given or read from the NaN of the batch (M-MASK-BATCH). A mask shared by the batch gives the values of before. Masks per channel are LF42; a tensor product keeps one mask (M-MASK-TENSORPROD) | closed |
| OP-27 | Missing pixels are filled with NaN during downsampling by default, which breaks gradients; ESTEL uses weights, with identical values, verified by parity cases with masks from phase P2 | ESTEL uses weights | differs |
| OP-93 | STL's scattering operator always builds its spectrum operator, even with `compute_PS=False`, and that operator requires 0 ≤ J\_min ≤ J − 2: every 2D scattering operator with J = 1 fails at construction (`ValueError`), the default one of an 8 × 8 image included. ESTEL's `STOperator` accepts J = 1 with `compute_PS=False` | decided on #148: ESTEL builds the spectrum only when it computes it, and raises a clear error at construction when `compute_PS=True` and J < 2 + J\_min, saying to pass `compute_PS=False` or to use larger data, on 1D data and in each block of a tensor product too since LF10 (M-PS-1D, M-PS-TENSORPROD); STL gives no value there, so parity is not concerned | differs |
| OP-94 | The default channel pairs of the spectrum: inside STL's scattering operator, those of the statistics (every pair c₁ ≤ c₂, M-CHAN); STL's spectrum operator alone, the auto spectra only | decided on #148: `cross_matrix=None` means every pair c₁ ≤ c₂ on `STOperator`, for the statistics and the spectrum alike; the parity cases pass the matrix explicitly | differs |
| OP-95 | The legacy windows of the spectrum (§1.9), the Littlewood-Paley windows of STL v1.x, have compact support: when J is large or J\_min > 0, a bin holds no Fourier mode, Z\_b = 0 and its coefficient is NaN (0 / 0), with a border of 0. Checked: 44 of 229 configurations (16 to 128 pixels, every J and J\_min), for example 32 × 32 with J = 5 or 64 × 64 with J = 6 (one bin each); never at the default J with J\_min = 0 | decided on #148: the legacy windows are not transferred (reference, Appendix B.3) | closed |
| OP-97 | Sizes: the spectrum required even sizes in 1.0.0 (OP-20), the scattering loop requires sizes divisible by 2^(J−1) (OP-8). How to accept sizes as general as possible for every statistic | the spectrum: every size since LF61 (OP-20, closed). The scattering loop: open. Until then `STOperator` computes no spectrum on an odd size (LF87), since the spectrum needs J ≥ 2 (OP-93): it refuses J = 1 by OP-93 and J ≥ 2 by OP-8 | open |
| OP-98 | The missing pixels of the spectrum: STL's spectrum operator reads them from the NaN of each map at `apply`, so that they may differ per batch element and channel, and `fft` or `pbc_mask` fail at `apply` on data with NaN. ESTEL's missing pixels are one static mask shared by every map (M-DATA-2D, OP-26): data whose missing pixels differ per map are out of reach (the configuration `nan_per_map` of `spectrum_2d`: given the union of its missing pixels, ESTEL equals the oracle to 1.2e-15, and STL's values differ by up to 29 %), and a forced `fft` or `pbc_mask` with missing pixels raises at construction | ESTEL keeps one static mask in 1.0.0 (PR #161); since LF54, one per batch element (M-MASK-BATCH, "The spectrum"); not one per channel | differs |
| OP-120 | STL's operators do not standardise by default (`standardize=False`): `var` is then a second moment, and the statistics depend on the mean and the scale of the field | decided on 25 November 2026 (transfer document, Part IV, §22, "One operator for every normalisation"): ESTEL standardises by default, `standardize=True` on `STOperator` and `STOperatorTensorProd` (M-STD, M-DEF); the spectrum, computed on the standardised field (M-ORDER), changes too by default; a map of zero variance gives NaN statistics, as STL with `standardize=True`; STL's values are reached with `standardize=False`, which the parity tests pass | differs |

### 1.12 Border crop — M-CROP

**Status:** defined by ESTEL (LF57), so this entry has no STL source. Decided: the policy on 23 November 2026, the rule on 24 November 2026, the shape of the windows on 11 December 2026 (`docs/register/decisions.md`). For the means of non-periodic data, it replaces the widths of M-BORDER and M-BORDER-TENSORPROD and their reduction (OP-13, OP-61). ESTEL computes it on 2D and 1D data and on the blocks of tensor products since LF57; along a block at its low-pass scale, the widths of M-LOWPASS, "Windows", since LF60.

**Where.** Every non-periodic axis: 2D and 1D data with `pbc=False`, and each non-periodic block of a tensor product, block by block. A periodic axis has no border, as in 1.0.0; HEALPix data have none (M-MASK-HEALPIX).

**The padded fraction.** For a map at level d, f\[n\] ∈ \[0, 1\] is the share of its value at pixel n that comes from the padding. The plan computes it in NumPy, in float64, from the kernels:

- the field at level 0: f = 0 on every pixel; a pixel of the padding counts 1, whatever the padding mode;
- an operation with a kernel k, the smoothing kernel of a downsampling (M-DOWN) or a wavelet ψ\_ℓ at its level (M-CONV): f\_out = (|k| ⋆ f̃\_in) / Σ\_m |k\[m\]|, the correlation of that operation, with its offsets and its stride, applied to the moduli |k\[m\]| of the taps, f̃\_in being f\_in padded as the operation pads its input (⌊K/2⌋ pixels on each side for M-CONV, 2 before and 3 after for M-DOWN), each pixel of the padding counting 1; a downsampling keeps one pixel in two, as M-DOWN does;
- the modulus leaves f unchanged;
- one fraction per map: the largest over all its orientation indices (ℓ for a first-layer map; ℓ₂ and ℓ₃ for a second-layer map).

The low-pass filter is not counted: on 2D and 1D data, and along each block of a tensor product, the window of a map that ends with it is that of M-LOWPASS, "Windows". The mask is not counted either: the invalid pixels follow M-MASK and M-MASK-TENSORPROD, apart from the border.

**The crop.** ε = 0.05, a constant of ESTEL, not an option. The window of a map is a rectangle: the level without β pixels on each side of each axis, β the smallest width such that f ≤ ε on the whole rectangle. One width per map, for all its sides and axes; in a tensor product one width β\_a per block, from the fraction along the axes of block a, computed from the history of that block alone.

**A mean** runs over the window of its map; for a pair, over the intersection of the two windows, the larger width in each block; with missing data, over that window without the invalid pixels (M-MASK, M-MASK-TENSORPROD, M-MEAN). A window with no pixel leaves the mean empty: its coefficient is NaN, not computed, with one warning (M-MEAN, OP-3). No width is reduced to fit the level: the reduction of OP-13 is removed. With centring (LF33), a covariance and its two means run over the window of its pair (M-WIN).

**Values, with the kernels of 1.0.0** (2D, the study of issue #158): 2 px for W\_j x at its level; for ψ ⋆ U\_j₂ at the level of j₃, 3 px when j₃ − j₂ ≤ 1 and 2 px otherwise, where M-BORDER gives 2, then 4, 3 and 3. In 1D (the oracle, 128 pixels, J = 5): 2 px for W\_j x; for ψ ⋆ U\_j₂ at the level of j₃, 3 px when j₃ = j₂ and 2 px otherwise.

**Checked by** the widths above, reproduced by the oracle at 128² with J = 5 and L = 4, and a 1D case derived by hand from the taps of M-SMOOTH-1D and M-WAV-1D, written in its test; and by ESTEL against the oracle, on the window of every mean of 2D and 1D data and of tensor products, with and without a mask (`tests/scattering/test_crop_oracle.py`, `tests/scattering/test_masks_oracle_tensor_prod.py`).

**Changes values?** On non-periodic data only, and in a tensor product along its non-periodic blocks: the S3 and S4 whose width changes (3 px instead of 4 at j₃ = j₂; 2 px instead of 3 at j₃ − j₂ ≥ 2, and in 1D at j₃ − j₂ = 1 too), and every mean whose border OP-13 reduced, now NaN or over its new window. In 2D and 1D, and in tensor products, S1, S2, mean and var keep their values where no border was reduced. Periodic data: no change.

**Open.** ε to measure again when LF22 changes the kernels (the study's range: 0.04 to 0.07, on one process, J = 5, L = 4); the crop of the low-pass scale, chosen for now (M-LOWPASS, "Windows"), with LF60.

- **Source:** none in STL; the card LF57 and its decisions of 23 and 24 November and 11 December 2026 (`docs/register/decisions.md`), and the study of issue #158.

### 1.13 Windows — M-WIN

**Status:** defined by ESTEL (LF33), so this entry has no STL source. Decided (reference, §10.7.11, rules 4 and 5; LF33: one window per pair, 14 December 2026); moved from `docs/maths_step2.md` §6.1 on 15 December 2026. ESTEL computes it since LF33. This entry makes it precise.

A window w is the set of pixels of a level that enter a mean, with |w| their number. A mean is ⟨a⟩\_w = Σ\_{n ∈ w} a\[n\] / |w|.

- **Three kinds,** decided by the plan:
  - **full:** every pixel; the mean is a plain sum. Periodic data, and HEALPix data, partial skies included (M-MASK-HEALPIX), without mask.
  - **slice:** a rectangle, the level minus a border of β pixels on each side, or of two widths after a low-pass filter (M-LOWPASS, "Windows"); the mean is a sum over a slice of the array. Data with a border (M-CROP), without mask.
  - **weights:** a 0/1 map. Data with a mask.
- **One window per pair** for the covariances (M-COV, "The window"), as in 1.0.0: the window of a covariance of two maps is the rectangle of the larger of their two widths of M-CROP (at each end, after a low-pass filter: M-LOWPASS), in each block of a tensor product, without the invalid pixels of either map (M-MASK, OP-35; M-MASK-TENSORPROD). Its second moment and its two means run over it. S2 runs over the window of its map, that of S1.
- **Few windows per level.** A map's window depends on its history only, not on its orientation or its channel: a level has the window of its band map and one per arm scale j₁, and, since LF6, the level J−1 of 2D, 1D and HEALPix data as many again for the low-pass band (M-LOWPASS).
- **Changes values?** No: these are the windows of 1.0.0 (M-GRAM of `docs/maths_step2.md`, "Rules"), with the widths of M-CROP since LF57. The centring of M-COV changes values, not the windows.

### 1.14 Centred covariances — M-COV

**Status:** defined by ESTEL (LF33), so this entry has no STL source. Decided (reference, §10.7.11; LF33: the method and `center`, 23 November 2026; completed 11 December 2026); moved from `docs/maths_step2.md` §6.2 on 15 December 2026. ESTEL computes it since LF33. This entry gives the formulas, and what the plan centres.

At a level, let A₁, …, A\_P be the maps whose moments are needed, and w the window of the pair (i, k) ("The window", below). With

```latex
m_i = \langle A_i \rangle_w, \qquad G_{ik} = \langle A_i\, \overline{A_k} \rangle_w
```

the covariance is

```latex
C_{ik} = G_{ik} - m_i\, \overline{m_k}
```

- **Rule.** C\_ik = G\_ik, with no correction, when the plan proves that m\_i = 0 or m\_k = 0 ("What the plan centres", below). Otherwise the correction is applied.
- **Cost.** The plan computes the mean of a map once per distinct window among its pairs, then applies an element-wise correction on arrays of coefficients:
  - on a periodic domain, and on HEALPix data, partial skies included, without mask, every window is the whole level: one mean per map, and none for a map whose mean the plan proves zero ("What the plan centres");
  - on data with a border, without mask, the windows are rectangles that differ only by their widths at each end: 2 or 3 pixels on every side with the kernels of 1.0.0, and, at the level J−1, (0, 1) for X, (0, 2) for Φ U\_J and (β, β) for the arms (M-LOWPASS, "Windows"): one mean per map and per pair of widths, as slices, without weights (rule 5), the larger window's sum being the smaller one's plus a frame;
  - with a mask, one product of the maps, each set to zero outside its own window, with the 0/1 windows of the level, which are few ("Few windows per level", M-WIN). Measured with NumPy at 512² with J = 7, L = 4 and a mask: about 15 % of the level's Gram products, 2 % of the forward pass **[to verify]** on PyTorch and JAX (LF62).
- **Numerical stability.** The correction subtracts two close numbers when the mean dominates the fluctuations. Measured in float32, on the maps that end with a low-pass filter:

| Field | (second moment) / (covariance) | coefficients corrected, float32 sums | coefficients corrected, float64 sums | maps centred first, float32 |
| --- | --- | --- | --- | --- |
| lognormal, red spectrum | 2 to 4 | 3e-7 | 9e-8 | 9e-8 |
| white noise, 1024² | up to 2,170 | 2e-4 | 8e-8 | 8e-8 |
| white noise, 2048², J = 5 | up to 550 | 8e-5 | 4e-8 | 4e-8 |

  (errors relative to the scale of the covariance.) So the method of reference, §10.7.11, rule 1 is mixed (decided, 23 November 2026; LF33), the most efficient that keeps the precision:
  - band-pass maps with a border or a mask, and those of HEALPix data: the mean is small, the coefficients are corrected;
  - maps that end with a low-pass filter: the maps are centred, with a mean computed in float64, then corrected for their small residual mean, which keeps the centring exact on whatever windows LF57 sets. They live at the coarsest level, so this is free.
- **Bias.** The estimator is biased by a factor of order 1 − 1/N\_eff, with N\_eff the number of independent samples in w. It is not corrected.
- **Gradients.** They flow through m.
- **Statistics.** S2\[j, ℓ\] = C between the band map and itself; S3\[j₁, ℓ₁; j, ℓ\] = C between an arm and the band map; S4 = C between two arms. S1 is a first moment and is unchanged.
- **Orders of magnitude** of the correction relative to the covariance: OP-36.
- **The data mean, first** (reference, §10.7.11, rule 7). The mean μ of each map of the data over its valid pixels (M-MEAN) is removed before the transform, whatever `standardize` says. It is removed twice, since in single precision μ is rounded at the scale of the data: the mean of x − μ, zero in exact arithmetic, is removed in turn, and is not counted in μ. With `standardize=False`, μ is kept as the statistic `mean`; with `standardize=True`, the field is also divided by σ, μ and σ are kept as `mean_pre_std` and `std_pre_std`, and `mean`, that of the standardised field, is 0 up to rounding, as M-STD and M-ORDER say: `mean` keeps its values of 1.0.0. `var` is then the variance of the field over its valid pixels (OP-11). There is no option to keep the mean in (`center`, 23 November 2026), so every term whose last filter is a low-pass filter starts from a centred field. The power spectrum reads the field as in 1.0.0: after the standardisation, not centred when `standardize=False`.
- **What the plan centres** (reference, §10.7.11, rule 2). A covariance of A\_i and A\_k takes no correction when the plan proves m\_i = 0 or m\_k = 0; otherwise it is corrected. The plan proves m = 0 for a map whose last filter is a wavelet: on 2D and 1D data, when its window is the whole level of a periodic domain without mask; on a tensor product, when one block whose last filter is a wavelet is periodic and the map has no mask, since the sum along that block vanishes whatever the windows of the others (OP-42). It proves m = 0 too for the low-pass map of the field, Φ x, on a periodic domain without mask, its window the whole level: the field is centred first, and each step of the smoothing keeps a zero sum, since the even and the odd taps of the smoothing kernel have the same sum (measured: 1/2 each in 1D, and in 2D along each axis); on a tensor product, when every block is periodic and the map has no mask. On HEALPix data it proves nothing: the stencils turn with the gauge and interpolate between pixels, so a wavelet map of a centred field keeps a small mean even on the full sky (measured on 64 maps: in the median, 10⁻³ of its standard deviation at `nside` 16 and 2·10⁻² at `nside` 4 for a white noise, 7·10⁻³ and 8·10⁻² for a smooth field, and up to 0.2 for one map at `nside` 4), and every S2, S3 and S4 there is corrected. So periodic 2D and 1D data, and tensor products, without mask and without low-pass terms keep S1 to S4 of 1.0.0, and their cost; with a non-periodic axis or a mask, and on HEALPix data, every S2, S3 and S4 is corrected; every other term whose last filter is a low-pass filter is corrected, in every geometry. S1, auto and cross (OP-16), takes no correction of its own: the auto S1 is the mean of a modulus ⟨|A|⟩, and the cross S1 extends it to pairs of channels, so that a correction would make the auto S1 something other than ⟨|A|⟩. At a scale whose last filter is a low-pass filter, though, the map is centred first over its window (above), unless the plan proves its mean zero, so that its S1 reads ⟨|X − ⟨X⟩|⟩, as the S1 of the low-pass scale of tensor products in 1.0.0 (M-LP, OP-42); a map whose last filter is a wavelet is never centred. On a tensor product, a map's last filter is a low-pass filter only when it is in every block: a mixed scale, with a wavelet in one block, is a wavelet map, whose mean is small (M-LP, "Mixed scales"), and its S1 is not centred.
- **Zero sums** (reference, §10.7.11, rule 3). Every band-pass kernel sums to zero: the construction of a bank fails when |Σ k| > 10⁻¹² max |k| for one of its kernels. The kernels of 1.0.0 sum to zero within 10⁻¹⁶ of Σ |k| (the 2D kernels at L = 1, 2 and 4, the 1D wavelet, the HEALPix kernel).
- **The window** (M-WIN; reference, §10.7.11, rule 4). Each covariance runs over the window of its pair, its second moment G and its two means alike, so that the correction uses the same pixels as the moment it corrects: m\_{i|k} = ⟨A\_i⟩ over the window of the pair (i, k), and C\_ik = G\_ik − m\_{i|k} conj(m\_{k|i}). A map has one mean per window of its partners. S2 runs over the window of its map, that of S1; S1, which takes no correction, keeps the window of its own map (M-CROP). An empty window leaves its means empty: NaN, not computed, with one warning (M-MEAN, OP-3). A window of one pixel leaves its coefficients out in the same way, with a warning of its own: each mean is the pixel itself, so a covariance would be 0 whatever the data, and S1 would be the value of a single pixel, too noisy to be worth computing. So S1 and S2, which share the window of their map, are always computed or left out together, whatever the last filter of the map and whatever the normalisation; every other coefficient that M-NORM divides by an S2 left out is left out once normalised. One window per pair was decided on 14 December 2026, in place of one window per level, which a single badly masked arm emptied for every covariance of its level; the rule of one pixel, on 16 December 2026.
- **Changes values?** Not for periodic 2D and 1D data and tensor products without mask and without low-pass terms, but `var` when `standardize=False` and the mean of the data is not zero. Elsewhere yes: the correction, HEALPix data included; the windows are those of 1.0.0, with the widths of M-CROP.
- **Checked by** a direct NumPy covariance of the oracle's maps over each window, (A − m\_A)(B − m\_B)\*, against the corrected Gram form; by x → x + c leaving every statistic but `mean` unchanged in every geometry, borders and masks included; and by the wavelet terms of S1 to S4 of periodic 2D and 1D data and tensor products without mask equal to those of 1.0.0; and by ESTEL against the oracle on 2D and 1D data (`tests/scattering/test_centring.py`), on tensor products (`tests/scattering/test_centring_tensor_prod.py`) and on HEALPix data (`tests/scattering/test_centring_healpix.py`).

### 1.15 Low-pass filter in every family — M-LOWPASS

**Status:** defined by ESTEL (LF6), so this entry has no STL source. Decided (LF6; reference, §10.7.1, §10.7.10, §10.7.11): the combinations, the half-pixel shift and the plan on 23 November 2026; the low-pass filter in every geometry, its masks and its reductions on 14 December 2026; the crop of the low-pass filter on non-periodic data on 17 December 2026, for now (LF60, which stays open); moved from `docs/maths_step2.md` §6.4 on 17 December 2026. ESTEL computes it in every geometry since LF6. A dedicated kernel φ stays open.

- **Index.** In every geometry, the low-pass filter is the scale j = J, after the wavelets j = 0 … J−1, with one orientation, stored at index 0; the other orientation entries of that scale are NaN. 2D, 1D and HEALPix data always have it, with no argument to remove it; in a tensor product, each block a always has the scale j\_a = J\_a, with no argument to remove it either (M-LP).
- **Realisation.** The smoothing kernel s applied at level J−1, **without the final downsampling** (decided, 13 November 2026). For a map y at level J−1, with ỹ the map padded as M-DOWN pads it (2 pixels before and 3 after on each axis, circular or replicate):

```latex
\Phi\, y\,[n] = \sum_{m} s[m]\ \tilde y[n + m]
```

  that is M-DOWN without the stride: Φ y has the size of level J−1. s is M-SMOOTH-2D in 2D and M-SMOOTH-1D in 1D; complex maps are smoothed part by part. The effective filter of the scale J is that of STL's cascade, sampled at every pixel of level J−1: its means run over four times more pixels than at level J in 2D, twice more in 1D. The sizes keep the divisibility of M-DATA-2D and M-DATA-1D (N divisible by 2^(J−1)), and a periodic axis must hold at least 3 pixels at level J−1 (M-DATA-2D, "Size"): on 2 pixels the 6 taps of s wrap around the axis, so that each output reads each of the two pixels with a total weight of 1/2 (the even and the odd taps of s have the same sum). X is then constant, equal to the mean of the map it smooths, and every covariance at the scale J would be 0 whatever the data. On a larger axis a few of them can still be 0 whatever the data; the plan leaves them out ("Terms that are 0 whatever the data", below).
- **HEALPix.** Φ is the smoothing of M-DOWN-HEALPIX without its decimation: for each pixel n₀ of level J−1, the mean of the pixels of level J−1 within ρ of n₀, with the Gaussian weights of M-DOWN-HEALPIX, ρ = 3 pixel sizes of level J−1 and σ = ρ / 2, renormalised over the available pixels on a partial sky (OP-50). Φ y has the pixels of level J−1. J keeps the range it has without a low-pass filter: X is not constant even at `nside` 1, where Φ reads 11 of the 12 pixels. On a partial sky nothing marks the edge (OP-50, LF67), and the low-pass terms feel it more than the wavelet terms: at `nside` 16 with J = 3, on one base face, a cap of 35° and half the sky, S2\[J\] is 1.1 to 2.6 times that of the full-sky X on the same pixels, where S2 at j = 0 is 0.9 to 1.0 times its full-sky value.
- **Tensor products.** Along block a, Φ⁽ᵃ⁾ is the smoothing of that block at level J\_a − 1, with no further downsampling: the level of block a at its low-pass scale is J\_a − 1, where 1.0.0 has J\_a. So a block's sizes need only be divisible by 2^(J\_a − 1), as its wavelets already require, and every block has its low-pass filter: OP-34 is removed. A periodic block holds at least 3 pixels at level J\_a − 1, as 2D and 1D data do ("Realisation"): on 2 pixels Φ⁽ᵃ⁾ would be the plain mean along the block. A scale that mixes it with wavelets of other blocks smooths along block a the complex result of the earlier blocks, in block order, as M-W1-TENSORPROD and M-LP do.
- **With a mask.** On 2D, 1D and HEALPix data, since LF52, Φ is the last step of a chain of M-DOWN-MASK-LINEAR (§1.18, "The low-pass filter"): the missing fraction and the numerator of the field, or of the modulus of scale j₁, go through the downsamplings to level J−1 and through Φ, with one threshold, τ = 0.33, after Φ and none before; Φ U\_J is a chain of one step from the invalid pixels of X. Along a block of a tensor product, Φ is one step of M-DOWN-MASK without the stride: the invalid pixels of y are set to 0, and Φ of the result is multiplied by 1/(1 − f), with f = Φ m the share of invalid input at each output pixel, m the invalid 0/1 mask of y; an output pixel is invalid where f > τ\_a (M-MASK-TENSORPROD). The mask of y is then that of its layer, thresholded at every step.
- **Maps.** With the mean of the data removed first (M-COV, "The data mean, first"):
  - the low-pass map X = Φ x⁽ᴶ⁻¹⁾, at level J−1;
  - its first-layer map U\_J = |X − ⟨X⟩|, centred over the window of S1\[J\] (M-COV, "What the plan centres"), unless the plan proves ⟨X⟩ = 0;
  - the arms of the low-pass band: Φ D\_{j₁→J−1} U\_{j₁,ℓ₁} x for j₁ < J (D the identity when j₁ = J−1), and Φ U\_J for j₁ = J, the low-pass filter as a first filter. The arms of a wavelet band j < J are those of 1.0.0: since j₁ ≤ j, no low-pass filter enters them.
- **Statistics,** all centred, their last filter being a low-pass filter (M-COV):

```latex
S_1[J] = \langle U_J \rangle, \qquad S_2[J] = \mathrm{Cov}(X, X)
```
```latex
S_3[j_1,\ell_1; J] = \mathrm{Cov}\big(\Phi\, D\, U_{j_1,\ell_1} x,\ X\big)\ (j_1 < J), \qquad S_3[J; J] = \mathrm{Cov}\big(\Phi\, U_J,\ X\big)
```
```latex
S_4[j_1,\ell_1,j_2,\ell_2; J] = \mathrm{Cov}\big(\Phi\, D\, U_{j_1,\ell_1} x,\ \Phi\, D\, U_{j_2,\ell_2} x\big)\ (j_1 \le j_2 < J), \quad S_4[j_1,\ell_1,J; J] = \mathrm{Cov}\big(\Phi\, D\, U_{j_1,\ell_1} x,\ \Phi\, U_J\big), \quad S_4[J,J;J] = \mathrm{Cov}\big(\Phi\, U_J,\ \Phi\, U_J\big)
```

  Cross-channel terms as M-S1 to M-S4 and M-CHAN. Since j₁ ≤ j₂ ≤ j₃, the low-pass filter as a first filter (the arm Φ U\_J) occurs only with a low-pass filter after it. In a tensor product these hold block by block: the filter of scale j in block a is ψ⁽ᵃ⁾ at a wavelet scale and Φ⁽ᵃ⁾ at j\_a = J\_a, and M-S-TENSORPROD applies with D\_{j₂→j₃} bringing block a to the level of j₃,ₐ in that block (J\_a − 1 at its low-pass scale). A map whose last filter is a low-pass filter in some blocks and a wavelet in another is a wavelet map (M-COV): its S1 is not centred.
- **Which combinations** (decided, 23 November 2026; LF6). All combinations: the low-pass filter may replace any wavelet of S3 and S4, as the last filter or as a first filter, in each block independently, the mixed scales of tensor products included (OP-43 removed). In 2D, 1D and HEALPix: S1 and S2 at every j ≤ J; S3 at j₂ ≤ j₃ ≤ J; S4 at j₁ ≤ j₂ ≤ j₃ ≤ J; every filter at J with its one orientation. In a tensor product: M-IDX-TENSORPROD with j₃ ∈ 𝒥 in place of 𝒥\_w. Per channel pair, with L orientations, a single domain has

```latex
n_{S_1} = n_{S_2} = JL + 1, \quad n_{S_3} = L^2 \tfrac{J(J+1)}{2} + JL + 1, \quad n_{S_4} = L^3 \tfrac{J(J+1)(J+2)}{6} + L^2 \tfrac{J(J+1)}{2} + JL + 1
```

  and a tensor product the product over its blocks of these numbers, each with its J\_a and L\_a. Plain 2D with J = 4 and L = 4: 17, 17, 177 and 1,457, with `mean` and `var` 1,670 (1,474 in 1.0.0); the 2D+1D and 2D+1D+1D cases of the STOC deliverable (§5) count 38.2 % and 111.8 % more coefficients than their wavelet scales alone (811,678 against 587,266, and 39,203,270 against 18,512,898: the counts of §3.9 with λ\_a = 1 and with λ\_a = 0, `mean` and `var` included). The fully low-passed field alone in tensor products is LF66.
- **Storage.** The full-grid tensors gain the scale J on each scale axis: S1 and S2 `(Nb, Nc, Nc, J+1, L)`, S3 `(…, J+1, J+1, L, L)`, S4 `(…, J+1, J+1, J+1, L, L, L)`; in a tensor product, J′\_a = J\_a + 1 on every scale axis of block a. `STStatistics` keeps its interface (transfer document, Part III, §19.12, point 6); `to_vector` keeps the low-pass terms.
- **Windows** (decided for now, 17 December 2026; LF60). A periodic axis has no border. On a non-periodic axis, Φ spoils mostly the last pixel of its output: there the second of the two central taps of s falls on a padded pixel. So the window of a map whose last filter along the axis is Φ loses β pixels at the start and max(β, q) at the end, with q the number of times Φ was applied along the axis, and β the width of M-CROP of the map without its Φ, 0 for a map that no wavelet has filtered along the axis:
  - X = Φ x⁽ᴶ⁻¹⁾: 0 at the start, 1 at the end; this is the window of S1\[J\] and S2\[J\], and that over which U\_J is centred;
  - Φ U\_J: 0 at the start, 2 at the end;
  - the arms Φ D U\_{j₁} of a wavelet scale j₁ < J: β on both sides, since their width is at least 1 with the kernels of 1.0.0: the pixel that Φ spoils is already out of the window.

  In a tensor product this holds block by block, from the history of each block alone; a block whose last filter is a wavelet keeps its width of M-CROP. The low-pass maps are maps of level J−1, and their S2, S3 and S4 run over the windows of their pairs (M-WIN; M-COV, "The window"), without the invalid pixels of a mask. Φ is not counted by the share of the padded values, as M-CROP counts every other operation: at the default J, where the level J−1 has 8 pixels per axis, that count leaves out 100 of the 254 low-pass coefficients of a 128 × 128 map, and a count by the support leaves out all of them. What the rule leaves, and what could improve it, is in the report of LF60's card.
- **Terms that are 0 whatever the data** (decided, 17 December 2026). S3\[J; J\], S4\[j₁, ℓ₁, J; J\] and S4\[J, J; J\] share the arm Φ U\_J. Where Φ U\_J is constant over the window of a pair whatever the data, the covariance of that pair is 0 whatever the data: the plan leaves it out, NaN and not computed, with a warning, as a window of one pixel (M-COV, "The window"). The plan decides it when the operator is built, without the data: it computes Φ U\_J from 64 random maps, drawn from a seed of its own, of level J−1 without missing values and, since LF52, fields of level 0 with them on 1D, 2D and HEALPix data (M-DOWN-MASK-LINEAR, §1.18), and leaves out a pair where Φ U\_J varies over its window by less than 10⁻⁶ of its largest absolute value there, for every map. A map of level J−1 may take any values without missing values, and with them the field may take any values on its valid pixels, where the numerator that reaches level J−1 may not: a term it leaves out is 0 for every input. The oracle decides it apart, on 64 random fields of its own, in every geometry: from the covariances themselves on 1D and 2D data and on tensor products; on HEALPix data, from Φ U\_J itself, constant over the window of the pair on every field, since there a covariance can also be 0 whatever the data through its other arm, which the rule leaves in (the maintainer's decision of 18 December 2026; LF86). Measured before LF52 on 1,407 configurations of 2D and 1D data, it happened in 1D only: where X − ⟨X⟩ spans a single direction over the pixels that Φ reads on the window of the pair, for example when X or x⁽ᴶ⁻¹⁾ has two valid pixels, and on a periodic axis of 4 pixels at level J−1, where Φ leaves X a single frequency, whose modulus has period 2. Since LF52, in 23,593 random configurations of 1D and 2D data, 14,277 of them with missing values, and in 22,556 more with missing values (24 December 2026), the only such terms with missing values were on that axis of 4 pixels, where 1/(1 − f) after Φ is the same at every pixel, for example with missing pixels half a period apart; the single direction was not met beyond the windows of one pixel. The same rule holds in every geometry.
- **Normalisation.** M-NORM, the reference holding the scale J: σ\_c(J, 0) = √S2\_ref\[c, c, J, 0\], and every S3 and S4 with a filter at J is divided as M-NORM's table says. In a tensor product the low-pass scales of the reference serve S3 and S4 too.
- **Reductions** (decided, 14 December 2026; kept by LF32). They act on the wavelet terms as in 1.0.0, and since LF32 as M-RED-CONJUGATION (§1.20) says. A filter at J has no orientation to reduce: `iso` averages a term over the orientations of its wavelets only, at fixed differences between those orientations (so S1\[J\] and S2\[J\] are unchanged, and S3\[j₁; J\] is the mean of S3\[j₁, ℓ₁; J\] over ℓ₁), the reduced value stored at the difference 0; `angular_fourier` keeps, along the orientation axis of a filter at J, its harmonic 0, which equals the term; `scale_cosine` transforms over the wavelet scales, as in 1.0.0, and keeps the terms with a filter at J as they are, at one more entry of its harmonic axis, the last. With H harmonics kept and the differences of scales up to dj, that entry holds S3\[J − a; J\] at (H, a) and S4\[J − b, J − b + a; J\] at (H, a, b), for 0 ≤ a ≤ b ≤ dj. So the harmonic axis has H + 1 entries, and the axes a and b have dj + 1, the last of which only the terms at J reach; every other entry is NaN.
- **The half-pixel shift** (decided, 23 November 2026; LF6). The smoothing kernel has an even size, so Φ y is shifted by half a pixel with respect to y (OP-2). For a mean this has no effect on a periodic domain; with a window, the outputs that read the padding are 2 at the start of each axis and 3 at the end, so a crop of the same width on both sides either keeps a contaminated pixel or drops a clean one. The 6-tap kernel and the padding of M-DOWN, 2 before and 3 after, are kept without the final downsampling: no periodic mean moves, and with a window the crop counts each side apart (LF60). Centred kernels come with LF25 (step 2b).
- **Changes values?** Yes: new coefficients in every geometry. In tensor products, the low-pass terms of 1.0.0 change too: their level is J\_a − 1 instead of J\_a. The wavelet terms keep the values that LF57 and LF33 give them.
- **Checked by** S2\[J\] on periodic data equal to the variance of Φ x⁽ᴶ⁻¹⁾ computed apart in NumPy; x → x + c leaving every low-pass term unchanged, masks included; the counts above; case F of M-LP (a block of size 12 with J = 3) with its low-pass filter and no warning.
- **Open: a dedicated kernel φ.** It remains possible (reference, §10.7.10); the plan describes the realisation.

### 1.16 Canonical coefficient set — M-CANON

*Since LF20, in every geometry (§2.4 for 1D data, §3.7 and §3.9 for tensor products). The canonical set and the rule of `to_vector` were decided on 24 November 2026 (LF20); the entry was completed on 23 December 2026 (LF20, task 1), under the maintainer's mandate of that day: its choices are proposed rows of `docs/register/decisions.md`, to be confirmed. It moved here from `docs/maths_step2.md`, §6.5, with the engine of each geometry. The oracle: `spec_canonical_sets`, `spec_canonical_counts` and `spec_flatten_canonical` of `estel._spec.common`, with one function per geometry.*

Among the coefficients that ESTEL computes since LF6 (M-S1 to M-S4, M-CHAN, M-LOWPASS, M-IDX-TENSORPROD), some equal another one, or its conjugate, whatever the real data. The canonical set keeps one entry of each such group. It is what is computed, stored, returned by `to_vector` and summed in the synthesis loss; `full_grid` rebuilds the other entries from it. The groups are those of the statistics before M-NORM, and the normalisation keeps them: an entry and its conjugate or copy are divided by the same real numbers. The constants that `norm="self"` makes, an auto S2 equal to 1, are not such groups.

- **Decided on 24 November 2026 (LF20):** the non-redundant set is canonical: at j₁ = j₂, S4 keeps ℓ₁ ≤ ℓ₂ for an auto term and one channel order for a cross pair; 1D with L = 2 and products of 1D blocks only keep one of two conjugate orientations; the losses change. `to_vector` returns the canonical set: one real for an entry real by construction (auto S1, S2 and PS; the diagonal of S4, c₁ = c₂, j₁ = j₂, ℓ₁ = ℓ₂; every term whose last filter is low-pass in every block, Φ being real), two for any other, as the `is_complex` of a segment. Its squared norm is the complex loss of M-SYN-LOSS on the canonical set.
- **Notation.** That of tensor products (M-NOT-TENSORPROD), in every geometry: a scale j and an orientation ℓ have one entry per block, and 2D, 1D and HEALPix data are one block. In the scale j, block a is at a wavelet scale if j\_a < J\_a, and at its low-pass scale if j\_a = J\_a, with ℓ\_a = 0 (M-LOWPASS, "Index"). A filter, and its scale, are real when every block is at its low-pass scale: Φ is real. The indices of S3 are (j₂, ℓ₂; j₃, ℓ₃) and those of S4 (j₁, ℓ₁, j₂, ℓ₂; j₃, ℓ₃), the last filter last (M-S3, M-S4).
- **Three symmetries.** They are identities, with any mask and any border, and hold to rounding in floating point: the masks, the windows, the weights and the smoothing kernels are real and do not depend on the orientations, and the window of a pair of maps does not depend on their order (M-WIN).
  1. *The Hermitian symmetry of S4.* S4\[c₁, c₂; j₁, ℓ₁, j₂, ℓ₂; j₃, ℓ₃\] is the conjugate of S4\[c₂, c₁; j₂, ℓ₂, j₁, ℓ₁; j₃, ℓ₃\], centred or not (M-COV). Since j₁ ≤ j₂, both exist only at j₁ = j₂: at j₁ ≠ j₂ the entry of (c₂, c₁) is the conjugate of an entry that is not computed, so both channel orders stay. S3 has no such symmetry: its two arguments play different roles.
  2. *Conjugate orientations.* A 1D block with L\_a = 2 holds a filter and its conjugate, ψ₁ = conj(ψ₀) (M-WAV-1D). A scale j is *paired* when it has at least one block at a wavelet scale and each of them is such a block. For a paired scale, let σℓ be ℓ with ℓ\_a replaced by 1 − ℓ\_a in every block at a wavelet scale: the filter of (j, σℓ) is the conjugate of that of (j, ℓ), the other blocks holding the real Φ. On real data W\_{j,σℓ} x = conj(W\_{j,ℓ} x) and U\_{j,σℓ} x = U\_{j,ℓ} x, and the filter of (j, σℓ) applied to a real map gives the conjugate of what that of (j, ℓ) gives. So, in every family, σ on the orientation of the last filter (ℓ of S1 and S2, ℓ₃ of S3 and S4) gives the conjugate entry, and σ on the orientation of a first filter (ℓ₂ of S3, ℓ₁ and ℓ₂ of S4) gives the same entry. With the orientations of 1.0.0, no other filter has its conjugate among the filters: the orientations of a 2D block and the gauges of HEALPix data cover \[0, π) (M-RED-ISO, "Conjugation"), and a 1D block with L\_a = 1 has one filter; M-ORIENT-TENSORPROD (§3.12) adds the 2D blocks over \[0, 2π).
  3. *Real filters.* When the last filter is real, both arguments of the statistic are real, and so is the entry: S1 and S2 at the scale with the low-pass filter in every block, cross-channel terms included, and every S3 and S4 whose j₃ is that scale. For such an S4, symmetry 1 is an equality.
- **The set.** An entry that ESTEL computes is canonical when it meets the rule of the orientations and that of its family:
  - *orientations, every family:* at a paired scale, the orientation of each filter has ℓ\_a = 0 in the first block at a wavelet scale; at any other scale, every orientation is kept;
  - *`mean`, `var`, PS:* every entry; PS at c₁ ≤ c₂, as in M-CHAN;
  - *S1, S2:* c₁ ≤ c₂, as in M-CHAN;
  - *S3:* both channel orders;
  - *S4, j₁ ≠ j₂:* both channel orders, every (ℓ₁, ℓ₂);
  - *S4, j₁ = j₂, auto term:* ℓ₁ ≤ ℓ₂, in the order of the grid: lexicographic, the first block first;
  - *S4, j₁ = j₂, cross pair:* c₁ < c₂ only, with every (ℓ₁, ℓ₂).

  The conventions keep the first index in the order the layout already uses: ℓ\_a = 0 of a pair of orientations, ℓ₁ ≤ ℓ₂, and c₁ < c₂ as S1, S2 and PS.
- **Rebuilding an entry left out.** In this order: each orientation that is not kept is replaced by σ of it, with a conjugation for the last filter and none for a first filter; then, at j₁ = j₂ in S4, if c₁ > c₂, or c₁ = c₂ and ℓ₁ comes after ℓ₂, (c₁, ℓ₁) and (c₂, ℓ₂) are exchanged, with a conjugation. The entry is the kept entry so reached, conjugated when the number of conjugations is odd; for a real entry a conjugate is a copy. `full_grid` does this, and so do the normalisation, the reductions and `select`, which read an entry left out through its kept entry.
- **Real entries.** Real by construction: `mean` and `var`; the auto S1 and S2; PS; the diagonal of S4 (c₁ = c₂, j₁ = j₂, ℓ₁ = ℓ₂); every entry whose last filter is real (symmetry 3). Every other kept entry is complex. A real entry is stored as one number, and its imaginary part is 0 in the full grid.
- **The vector.** `to_vector` returns the canonical set: the families in the order of M-FLAT (`mean`, `var`, S1, S2, S3, S4, PS), each in the row-major order of its full grid, without the entries that are not computed (M-FLAT, "Missing entries"); one real for an entry real by construction, two for any other, its real part then its imaginary part. So the cross-channel S1 and S2 give both parts, but at the real scale, where they are real (LF53; OP-37), and the diagonal of S4 one real, where 1.0.0 gives a null imaginary part too. The squared Euclidean norm of the vector is the sum of the squared moduli of the canonical entries: the loss of M-SYN-LOSS, with its weights, is the squared distance between two such vectors, so `to_vector` and the loss are one vector (OP-39). Each group of equal entries counts once in it, where the loss of 1.0.0 counts each of its entries.
- **Cross-channel S1 and S2 (LF53).** For a pair c₁ < c₂, S1 and S2 are complex at every scale but the real one. Their imaginary part holds the phase between the two channels: it is null when they are equal, and in general not when one is a shifted copy of the other (a shift of half the size leaves it null). The form of 1.0.0 leaves it out (OP-37); the vector above holds it, by the rule of "The vector": a cross pair gives S1 and S2 two reals at each kept entry and one at the real scale, 2JL + 1 each in 2D where the form of 1.0.0 gives JL + 1, so the vector grows by JL reals per family and per cross pair (16 for J = 4 and L = 4, 32 for S1 and S2 together). With one channel this rule changes nothing. The loss of a synthesis read both parts in 1.0.0 already (M-SYN-LOSS, "Vector"): this rule changes `to_vector` alone, and `to_vector` and the loss now see the same coefficients (OP-39). A cross PS gives one real: averaged over a radial frequency, a cross-spectrum of real fields is real (M-PS-2D, "Estimators"; OP-19, closed). LF53 has no oracle function of its own: its vector is `spec_flatten_canonical`. **Checked by** the oracle's tests (`tests/spec/test_cross_channel.py`), on periodic 2D data, the other geometries sharing the rule and the function: with one channel, the S1 and S2 of the vector are those of M-FLAT's real form; with a channel that is a shifted copy of the other, the imaginary parts of the cross S1 and S2 are in the vector and are not null, and they are null to rounding when the two channels are equal; the squared distance of the S1 and S2 of two vectors equals the sum of the squared moduli of M-FLAT's complex form, which the real form of 1.0.0 misses by the squared imaginary parts of the cross terms; the cross-spectrum summed over the full plane is real.
- **2D and HEALPix.** No scale is paired, the orientations of 2D data and the gauges of HEALPix data covering \[0, π). The set is that of M-LOWPASS without the entries of S4 at j₁ = j₂ that have ℓ₁ > ℓ₂ (auto term) or c₁ > c₂ (cross pair). Per channel, with T = J (J + 1) / 2:

```latex
n_{S_4}^{\text{canon}} = L^3 \tfrac{J(J+1)(J+2)}{6} + L^2\, T + JL + 1 - \tfrac{L(L-1)}{2}\,(L\, T + J)
```

  and a cross pair leaves out L³ T + J L² + 1 of the S4 entries of its two orders. S1, S2 and S3 keep the counts of M-LOWPASS.
- **1D.** With L = 1, as above with L = 1: only the order (c₂, c₁) of a cross S4 at j₁ = j₂ is left out. With L = 2 every wavelet scale is paired: only ℓ = 0 is kept, in every family, and the canonical set is that of L = 1, with its values (LF32, question 2; OP-40).
- **Counts.** Scale by scale, with n(j) the number of orientations of the scale j, the product of L\_a over its blocks at a wavelet scale, and r(j) the number kept, n(j) / 2 at a paired scale and n(j) at any other:
  - S1 and S2 at j: r(j) of n(j);
  - S3 at j₂ ≤ j₃: r(j₂) r(j₃) of n(j₂) n(j₃), in each channel order;
  - S4 at j₁ ≤ j₂ ≤ j₃, j₁ ≠ j₂: r(j₁) r(j₂) r(j₃) of n(j₁) n(j₂) n(j₃), in each channel order;
  - S4 at j₁ = j₂ ≤ j₃: r(j₁) (r(j₁) + 1) / 2 · r(j₃) for an auto term, r(j₁)² r(j₃) for a cross pair, in one channel order.

  A kept entry gives one real when j₃ is real, for the auto S1 and S2, and for the r(j₁) r(j₃) diagonal entries of an auto S4 at j₁ = j₂; two otherwise. For one channel, `mean` and `var` included, and for one cross pair, its two orders together (the rows of tensor products are in §3.9):

| Geometry | J | L | computed since LF6 | canonical | reals of `to_vector` | a cross pair: computed, canonical, reals |
| --- | --- | --- | --- | --- | --- | --- |
| 2D, HEALPix | 4 | 4 | 1,670 | 1,406 | 2,446 | 3,302, 2,597, 4,869 |
| 2D, HEALPix | 6 | 4 | 4,358 | 3,818 | 6,898 | 8,662, 7,221, 13,765 |
| 2D, HEALPix | 8 | 4 | 8,966 | 8,054 | 14,870 | 17,862, 15,429, 29,701 |
| 2D, HEALPix | 6 | 8 | 31,558 | 26,686 | 50,654 | 63,014, 51,877, 101,253 |
| 1D | 4 | 1 | 62 | 62 | 82 | 110, 95, 153 |
| 1D | 4 | 2 | 278 | 62 | 82 | 534, 95, 153 |
| 1D | 6 | 2 | 670 | 128 | 184 | 1,310, 210, 355 |

  In plain 2D with J = 4 and L = 4, S4 goes from 1,457 to 1,193 entries, and the vector from the 3,304 reals of 1.0.0's form (two for every entry of S3 and S4, one for the others) to 2,446. The set leaves out 11 to 18 % of an auto S4 and 15 to 24 % of the S4 of a cross pair (J = 4 to 8, L = 4). On the wavelet terms alone, those of 1.0.0, the counts are 1,474 and 1,234 for J = 4 and L = 4, of which S4 1,280 and 1,040, and the shares 11 to 19 % and 15 to 25 %: the numbers of LF20's card, and the canonical set that M-STRICT counts from.
- **Reduced statistics.** The reductions (M-RED-ISO, M-RED-ANG, M-RED-SCALE; M-LOWPASS, "Reductions") are linear maps of the coefficients: they read an entry left out through its kept entry, as `full_grid` does. A reduced family has symmetries of its own: which of its entries are kept, and which are real, is written in M-RED-CONJUGATION (§1.20), "The canonical set of reduced statistics" and "The vector", for 2D, 1D and HEALPix data (LF32: the real parts of `iso`, the harmonics h ≤ L / 2), with its oracle, `spec_canonical_sets_reduced`, and in its part "Tensor products (LF26)" for `iso` on tensor products, with `spec_canonical_sets_iso_tensor_prod`. This entry and its oracle define the canonical set and the vector of the statistics that are not reduced.
- **Selections.** `select` keeps the canonical set where an entry left out is selected with the entry it is read from: along the scales, and for one channel pair c₁ ≤ c₂, whose selection is the canonical set of that pair. Two selections hold more, each entry rebuilt from its kept entry: one along the orientations holds every entry selected; one that takes the order c₁ > c₂ of a cross S4 at j₁ = j₂ holds the entries of that order, at the orientations kept. The vector of a selection has one real for an entry real by construction and two for any other (proposed on 23 December 2026, `docs/register/decisions.md`).
- **What the engine computes.** The loop takes one Gram product per scale j₃ and band orientation (M-GRAM, `docs/maths_step2.md`), which holds every entry. It does not read the chunks of the order c₁ > c₂ of a cross S4 at j₁ = j₂. Every other chunk is read and divided whole, and the entries it leaves out are dropped when the statistics are stored: ℓ₁ > ℓ₂ of an auto S4 at j₁ = j₂, and, at a paired scale, whose two orientations are still convolved, every entry with an orientation that is not kept. Reading the kept entries alone, and convolving one orientation of a pair alone, are later optimisations, which change no value. The normalisation likewise divides whole chunks, rebuilt, and stores the kept entries.
- **Changes values?** No coefficient changes: a kept entry has the value it had. `full_grid` returns the same tensors to rounding: a kept entry bit for bit, and an entry left out, rebuilt from its kept entry, within rounding of the value that was computed apart (5e-17 of the largest coefficient of its family in the oracle's tests), with an imaginary part exactly 0 where the entry is real by construction. What changes: which entries are computed and stored, `to_vector`, its length and its entries, hence the loss of a synthesis, and the saved files (schema version 3).
- **Checked by** the tests of the oracle, on seeded data in every geometry (2D, 1D with L = 1 and L = 2, HEALPix, and the products 2D+1D, 1D+2D, 1D+1D with L = (2, 2), (2, 1) and (1, 2), and 1D+1D+1D; periodic and not, with a mask, two channels, without normalisation and with `norm="ref"`):
  - each entry left out equals the entry rebuilt as above, to rounding (`[rounding.float64]` of `tests/tolerances.toml`; found: at most 5e-17 of the largest coefficient of its family), with its NaN at the same places, and the imaginary part of each entry real by construction is null to 1e-12 of that coefficient;
  - the values of the kept entries of a family are distinct, up to a conjugation, beyond the same tolerance: with the check above, two entries are equal if and only if they are in one group, so nothing kept repeats another entry, and nothing more could be left out;
  - the closed forms of the counts equal the numbers of entries of the sets built one by one, on these cases, and give the table above (its row with L = 8 is computed outside the tests, which keep L ≤ 4);
  - the squared distance between the vectors of two fields equals the sum over the canonical entries of the squared moduli of their differences, with the weights of M-SYN-LOSS, and equals the same sum over the full set with each entry divided by the size of its group.

  And by the tests of the engine against the oracle, in every geometry: the full grids and `to_vector`; and on 2D and 1D data and tensor products the entries stored and their counts, `to_vector` with `mask_st`, and the vector of the loss, with a mask, two channels and a partial `cross_matrix`, with and without normalisation.

### 1.17 The ε of the cross S1 — M-S1-EPS

**Status:** defined by ESTEL (LF28), so this entry has no STL source but the form of the ratio (M-S1). Decided on 24 November 2026 (question 1, answer (b)): an ε relative to each channel, scale and orientation replaces ε = 10⁻⁸ in M-S1 (OP-16): η times the mean modulus of the same map, with its mask and its border, computed where the auto S1 is not stored, with η = 10⁻⁸ and the safe division. Proposed in a row of `docs/register/decisions.md` of 23 December 2026, under the maintainer's mandate of that day, to be confirmed: the mean taken for each map of the batch, one η for float32 and float64, ε\_c differentiated, the branch of the safe division, and the one more global sum of a partitioned run. Moved from `docs/maths_step2.md` §6.14 on 23 December 2026. ESTEL computes it in every geometry since LF28.

**Definition.** For a pair of channels c₁ < c₂, at a scale j and an orientation ℓ, let z\_c be the map of channel c whose modulus the auto S1 averages there ("The map and its mean", below), and ⟨·⟩ the mean of that S1:

```latex
\varepsilon_c(j,\ell) = \eta\, \big\langle \lvert z_c \rvert \big\rangle, \qquad \eta = 10^{-8}
```

```latex
r_c = \begin{cases} z_c\, (\lvert z_c\rvert + \varepsilon_c)^{-1/2} & \text{where } \lvert z_c\rvert + \varepsilon_c > 0 \\ 0 \cdot z_c & \text{elsewhere} \end{cases}
\qquad
S_1[c_1,c_2,j,\ell] = \big\langle r_{c_1}\, \overline{r_{c_2}} \big\rangle
```

This is the cross S1 of M-S1, for c₁ < c₂. The auto S1, and every other family, do not read ε.

- **The map and its mean.** z\_c is W\_{j,ℓ} x\_c at a wavelet scale. At a scale whose last filter is a low-pass filter it is the map as M-COV and M-LOWPASS centre it, X − ⟨X⟩ where it is centred. On a tensor product it is the map of each scale, the mixed scales included (M-S-TENSORPROD); on HEALPix data, that of each orientation. The mean is that of the auto S1 of the same scale: over its window, with its mask and its border (M-WIN), so that ε\_c(j, ℓ) is η times the auto S1 of channel c at (j, ℓ) before any normalisation (M-ORDER, step 4). It is taken for each map of the batch, never over the batch, whatever `ref_batch_mean`: the statistics of a map do not depend on the other maps of its batch.
- **One η** for float32 and float64.
- **Channels without auto statistics** (M-CHAN, OP-30). ⟨|z\_c|⟩ is computed for every channel of a cross pair, and stored only where the auto S1 is.
- **The safe division.** |z\_c| + ε\_c vanishes at a pixel of the window only if ε\_c = 0, that is if the map z\_c is null over the whole window: a null channel, or a channel whose map vanishes at that scale and orientation. There r\_c = 0 · z\_c, by a double `where` as for the safe modulus (reference, §3.2.3, rule 3): with p = (|z\_c| + ε\_c > 0), r\_c = where(p, z\_c / sqrt(where(p, |z\_c| + ε\_c, 1)), 0 · z\_c). The branch 0 · z\_c is 0 where z\_c is finite and NaN where it is NaN, so a NaN map gives NaN. The cross S1 of a null map is then 0, with derivatives 0: a convention of the double `where`, the function having no derivative there ("Derivatives"), so that a synthesis that starts from a null channel gets no gradient from its cross S1.
- **Covariance.** For a > 0, x\_c → a x\_c multiplies z\_c and ε\_c by a, hence r\_c by √a: the cross S1 of a pair is multiplied by √a when one of its channels is scaled and by a when both are, and the cross S1 normalised with `norm="self"` (M-NORM) is unchanged. For a < 0, r\_c is multiplied by −√|a|: the cross S1 is multiplied by −√|a| when one channel is scaled and by |a| when both are, and with `norm="self"` it changes sign in the first case. In floating point these hold to rounding, as long as |z\_c|² neither underflows nor overflows in the safe modulus, as for the auto S1. For c₁ = c₂ the formula gives the auto S1 up to a factor 1 − O(η).
- **Derivatives.** ε\_c is differentiated as the rest of the computation, with no stop-gradient, so that the gradient computed is that of the cross S1 as defined. The cross S1 is homogeneous of degree 1/2 in each of its two channels, so its gradient with respect to x\_c grows as a^(−1/2) when the channel is scaled by a → 0: the bound ε\_c^(−1/2) on the first derivative of r\_c holds for a given field, not uniformly near a null channel. The second derivative of z (|z| + ε)^(−1/2) is not continuous at z = 0: along a line through 0 it jumps from +ε^(−3/2) to −ε^(−3/2), as with ε = 10⁻⁸ in 1.0.0, and the safe modulus gives a finite value there.
- **Partitioned sums** (maths_step2 M-PART). The summand of the cross S1 depends on a global sum, so the cross S1 is no longer a ratio of two sums over the pixels: ε\_c needs the global mean of |z\_c| before the sums of the cross S1 are formed. That is one more `_global_sum` per scale that has cross pairs, on the sums of the moduli, and, in a run that streams over the parts, a second pass over them at that scale, or its maps z\_c kept until the sum is known.
- **Changes values?** The cross S1 only. Against 1.0.0 the change depends on the amplitude of the maps, since the ε of 1.0.0 is absolute: of the order of 10⁻⁸ over the amplitude of z\_c, so 2·10⁻⁸ to 2·10⁻⁷ of the largest coefficient on fields of unit scale (measured), and 1 to 8 % on fields of amplitude 10⁻⁶. On fields of unit scale this is far above the float64 tolerances of the reference values (rtol 5·10⁻¹⁴ for S1) and below the float32 ones (rtol 8·10⁻⁵).
- **Measured** on 23 December 2026, with a prototype in the loop of the library, before the oracle (2D, 1D, a product 2D+1D and HEALPix at `nside` 4, with and without a mask). The scaling law for a = 10⁻⁶ and 10⁶ holds to 1.1·10⁻¹⁵ in float64 and 2.9·10⁻⁷ in float32, the level of the auto S1 in the same runs, where ε = 10⁻⁸ is off by 1 to 8 % at a = 10⁻⁶. The bias against η → 0 is 0.9 to 1.0 η. The gradient and a Hessian-vector product are finite in float32 and float64, on generic fields, with pixels where z = 0 and with a null channel. Euler's identity for one channel c of the pair, Σ\_n x\_c\[n\] ∂S/∂x\_c\[n\] = S/2, the sum over the pixels n, holds to 2·10⁻¹⁶, and to 3·10⁻⁹ with ε\_c held constant (one case, periodic 2D). The oracle, written after the prototype and apart from it, agrees in float64 on its own maps and windows (open 2D with a mask, periodic 1D, a product 2D+1D, HEALPix at `nside` 4 with a mask; the mixed scales and the low-pass scale included): the scaling law for a = 10⁻⁶ and 10⁶ to 3·10⁻¹⁶, where ε = 10⁻⁸ is off by 1.3 to 6.4 % at a = 10⁻⁶; a change of 2·10⁻⁸ to 7·10⁻⁸ of the largest coefficient against the ε of 1.0.0; a bias against η → 0 of 0.80 to 1.15 η. It equals a sum written pixel by pixel, and two closed forms: for two plane waves of one frequency, of moduli A and B, the second ahead of the first by the phase φ, √(A B) e^(−iφ) / (1 + η); to first order in η, S(η) − S(0) = −(η/2) ⟨r\_{c₁} conj(r\_{c₂}) (⟨|z\_{c₁}|⟩/|z\_{c₁}| + ⟨|z\_{c₂}|⟩/|z\_{c₂}|)⟩ with r at η = 0, which is why the bias is of the order of η and not η exactly.
- **Checked by** the oracle's own tests above (`tests/spec/test_cross_s1_relative.py`); the engine against the oracle in every geometry; the scaling of the cross S1, one channel scaled and both, for a = 10⁻⁶ and 10⁶ in float32 and float64 (`tests/invariance/test_invariances.py`); Euler's identity for each channel of a pair, to rounding, which fails with ε\_c held constant (`tests/differentiation/test_scattering.py`); the first and second derivatives, finite and 0 on a null map, of the division alone (`tests/geometry/test_moments.py`) and of the cross S1, for a null channel and for a field whose map vanishes at pixels, on PyTorch and JAX (`tests/differentiation/test_scattering.py`).
- **Open.** A variant measured in the same study and not taken: r\_c = z\_c (|z\_c|² + ε\_c²)^(−1/4), with the same ε\_c. It has the same covariance, a bias of η² in place of η, and a second derivative that is continuous at z = 0; it departs from STL's form and from the decision of 24 November 2026, and is left to the maintainer.

### 1.18 Masks through linear downsamplings — M-DOWN-MASK-LINEAR

**Status:** defined by ESTEL (LF52), so this entry has no STL source. Option (d) of LF52's question 1, proposed by the maintainer on 10 December 2026; chosen in a proposed row of `docs/register/decisions.md` of 23 December 2026, under the maintainer's mandate of that day, to be confirmed. Moved from `docs/maths_step2.md`, §6.15, on 24 December 2026, where its ID was M-DOWN-MASK with a 2: the ID of an entry of this file has no such digit (reference, §2.4.1, rule 9). It replaces, on 2D, 1D and HEALPix data, the threshold at every step of M-DOWN-MASK and its two values of τ. ESTEL computes it on these data since LF52; tensor products keep M-DOWN-MASK (M-MASK-TENSORPROD), and what this entry says of them is a proposal (LF52, task 5).

**Definition.** Let y be a map at level d₀, m its invalid pixels, 1 where y is missing and 0 elsewhere, as in M-MASK, and D the step of M-DOWN, without mask. For d > d₀:

```latex
f^{(d)} = D^{\,d-d_0}(m), \qquad y^{(d)} = \frac{D^{\,d-d_0}\big((1-m)\, y\big)}{1 - f^{(d)}}
```

and a pixel of level d is invalid where

```latex
f^{(d)} > \tau, \qquad \tau = 0.33
```

f is the missing fraction, the invalid map downsampled as a 0/1 map, and the numerator of y⁽ᵈ⁾ is the map downsampled with its missing pixels set to 0. No threshold is applied between the steps: the fraction and the numerator go down the levels as they are, one step of D at a time. At an invalid pixel y⁽ᵈ⁾ is 0, and no mean reads it.

- **Which maps.** The field at level 0, with the mask of the data; and each first-layer modulus U\_j at level j, with its layer-1 mask (M-MASK), which is 0 or 1: a new chain starts from it, to every level above j.
- **One τ,** 0.33, where 1.0.0 has 0.33 in 2D and on HEALPix and 0.5 in 1D (OP-12). A fraction equal to τ is valid, as in 1.0.0. The plan computes f, the invalid pixels and the map 1/(1 − f) on the valid ones in float64, whatever the dtype of the data.
- **The first step is that of M-DOWN-MASK,** exactly, with that τ: at d = d₀ + 1, f is its fraction and y⁽ᵈ⁾ its value. A map with no missing pixel has f = 0 at every level, and y⁽ᵈ⁾ is then M-DOWN. This is why the fraction is that of the invalid map, not one minus the downsampled valid map: the 2D smoothing kernel sums to 1.00000004 (OP-59), so the two differ by 4·10⁻⁸ per step. The two rules differ from the second step on: M-DOWN-MASK downsamples again the thresholded mask and the reweighted values, this entry m and (1 − m) y themselves.
- **f is not a share.** With the negative taps of the Cartesian smoothing kernels f leaves \[0, 1\]: −0.16 to 1.19 on the masks of the study of 10 December 2026. At a valid pixel 1 − f ≥ 1 − τ, and the division is safe; at an invalid one 1 − f can vanish or be negative. So what goes down the levels is the numerator, not y: an invalid pixel still feeds the next level, through the numerator and the fraction.
- **Layer masks** (M-MASK). A convolved pixel is invalid when the wavelet support E touches an invalid pixel, the invalid pixels of a level being those of the rule above. The weights of the means stay 0 or 1: M-MEAN, M-WIN and M-COV are unchanged (question 2 of LF52: the rule of 1.0.0).
- **The low-pass filter** on 2D and 1D data. Φ (M-LOWPASS, "With a mask") is one more linear step, without the stride. For X = Φ x⁽ᴶ⁻¹⁾ and for an arm Φ D U\_{j₁}, the chain of the field, or of U\_{j₁}, goes on through Φ, with one threshold after Φ and none before it. U\_J = |X − ⟨X⟩| lives at level J − 1 with the invalid pixels of X, which are 0 or 1: a new chain starts from it for Φ U\_J, as from a layer-1 mask.
- **Terms that are 0 whatever the data** (M-LOWPASS). With a mask, what reaches level J − 1 is a numerator, which few valid pixels leave with fewer directions than the level has pixels: the plan draws its 64 random maps as fields, at level 0, and brings them down as the loop does; without a mask it draws them at level J − 1, as before.
- **HEALPix.** The same rule with the Gaussian weights of M-DOWN-HEALPIX, which are positive and renormalised over the available pixels, so that f stays in \[0, 1\] there; τ keeps its value. Its Φ (M-LOWPASS, "HEALPix") is one more linear step, with one threshold after it, as on 2D and 1D data. Measured on the full sky ("Measured with the oracle"), not on a partial sky.
- **Tensor products,** proposed, not computed, and **[to verify]**: only the masks were measured, on 10 December 2026, not the statistics. The fraction and the numerator go through the downsamplings of every block, which act on different axes and commute, and one τ applies to the fraction of the product: the masks do not depend on the order of the blocks (the same fraction in either order to 2·10⁻¹⁵). It would replace, in M-MASK-TENSORPROD, the thresholds τ\_a of the blocks, the mask steps T\_a and F\_a, and their interleaved order ("Order"), which LF8 keeps until then (decision of 10 December 2026). "Separable masks" would no longer hold as written: for a mask that is a union of per-block masks, the fraction of the product is close to 1 − ∏\_a (1 − f\_a), which is not thresholded block by block (0.2 missing along each of two blocks is valid in each and gives 0.36, invalid, on the product), so the masks of the levels would no longer be unions of per-block masks, nor the number of valid pixels a product of per-block counts. With a mask, the loop would then downsample along every block before it convolves: 1.26 to 1.36 times the work, counted that day; without a mask nothing changes. Until then, a tensor product of one block with a mask does not have the values of its geometry (OP-82) beyond what the two rules share.
- **Changes values?** Yes, with a mask: from the second downsampling on in 2D and on HEALPix, Φ counting as one; from the first in 1D, through τ. Tensor products do not change.
- **Measured** on 23 December 2026, with the oracle's maps and its two mask functions replaced; periodic 2D at 128² (64 draws) and 256² (32 draws) and 1D at 128 and 256 (64 draws), J = 5; the process and the paired z of `tests/consistency`; four masks: five holes, strips 1 to 3 pixels wide, 20 % and 2 % of scattered pixels; the wavelet scales only. The prototype divided by the downsampled valid map, which differs from 1 − f by the sum of the 2D kernel (OP-59), 4·10⁻⁸ per step: far below what the study resolves. No |z| is beyond the threshold of the test: the largest is 4.27 for 6.1 with 64 draws, and 6.89 for 7.07 with 32 draws. In 2D at 128², on the coefficients both rules compare, the RMS of masked − periodic is equal to or below that of 1.0.0 for the holes and the strips (up to 30 % smaller at scale 2 under the strips), and within a few percent under 2 % of scattered pixels, except S1 and S2 at scale 4 there, 20 % larger where both are below 1 % of the value. Under the strips it keeps 88 and 100 % of the pixels at scales 3 and 4, where 1.0.0 keeps 21 % and none; under 20 % of scattered pixels it computes scales 3 and 4, where 1.0.0 computes no scale. In 1D nothing is beyond the threshold under either rule; 1.0.0, with τ = 0.5, has S2 up to 16 % too high (z = 5.5) under 20 % of scattered pixels. Continuous weights (option (b) of LF52) have the smallest RMS in most rows, but S1 and S2 too high by 0.3 to 10 % in 2D under rule (b) of its question 2 (|z| up to 33 at 128²), and S2 by 5 to 27 % under rule (a).
- **Measured with the oracle** on 23 December 2026, its statistics computed with the maps of the rule (LF52, task 3), the low-pass scale included: the process, the masks, the paired z and the criterion of the study (a coefficient is compared when its mean keeps a quarter of its level), other draws, J = 5, the largest |z| at the wavelet scales and at the low-pass scale.
  - Periodic 2D at 128², 64 draws, threshold 6.1: 4.68 and 4.28 (M-DOWN-MASK: 4.68 and 5.52). At the low-pass scale the rule keeps every pixel under the strips and under 20 % of scattered pixels, where M-DOWN-MASK keeps 38 and 92 %.
  - Periodic 2D at 256², 32 draws, threshold 7.07: at the wavelet scales one coefficient is beyond it, under both rules alike, S1 at scale 1 under 2 % of scattered pixels, at 7.72 (0.42 % too high; S2 there 6.83, 0.88 % too high): the bias of the first step ("Limits"), which the study had at 6.89 on its draws. The low-pass scale is at 5.51 at most under the rule; M-DOWN-MASK has 7.90 there, on S4\[1, 1; J\] under the same mask.
  - Periodic 1D at 256, 64 draws: 3.56 and 4.73. Under 20 % of scattered pixels no wavelet term is compared there: the first layer keeps 24, 5, 14, 9 and 0 % of the pixels at scales 0 to 4, where M-DOWN-MASK keeps 24, 41, 83, 81 and 62 %. At 128, where level J − 1 has 8 pixels: two low-pass terms are beyond 6.1 under 20 % of scattered pixels, S3\[3; J\] at 6.79 and S4\[3, 3; J\] at 7.25, 84 and 88 % below their periodic values; both hold the arm Φ D U₃, whose layer-1 mask leaves 6 of the 16 pixels of level 3, and their windows hold 2 of the 8 pixels, the least that the criterion compares (8 under M-DOWN-MASK): a covariance centred over two pixels. M-DOWN-MASK has 5.61 at most under that mask, on S3\[0; J\]. Under the three other masks the rule has 4.20 and 2.79 at most.
  - HEALPix, full sky at `nside` 16, J = 3, L = 4, 64 draws; the field is a white noise smoothed three times by Φ, exponentiated as the process of the study; five discs (5.6 % missing), 20 % and 2 % of scattered pixels: 4.37 and 4.12 (M-DOWN-MASK: 4.37 and 3.78). Under 20 % of scattered pixels the rule keeps every pixel of level 2, where M-DOWN-MASK keeps 45 %.
- **Limits.** The first step, which this rule shares with 1.0.0, has a small bias of its own: at 256² under 2 % of scattered pixels, S1 and S2 at scale 1 are 0.3 and 0.65 % too high (z = 6.9 and 5.6), from the coarse pixels kept with up to a third of their input missing. In 1D, τ = 0.33 leaves fewer pixels than τ = 0.5: nothing is compared at scales 1 and 2 under 20 % of scattered pixels (N = 128), the RMS of S2 at scale 4 under five holes is 0.82 where 1.0.0 has 0.17 (N = 256), and the study of 10 December 2026 found no valid pixel at the second time scale under whole missing hours. One process and one seed of masks.
- **Checked by** the oracle's own tests (`tests/spec/test_mask_linear.py`), and the engine against the oracle in 1D, 2D and on HEALPix data, masks, windows and statistics.
- **Open.** Its cost in the loop (LF52, task 7); the statistics of tensor products under the rule, and HEALPix on a partial sky; whether a term of the low-pass band is kept when its window holds very few pixels, a question on the window as much as on this rule (1D at 128 under 20 % of scattered pixels, "Measured with the oracle"); on a tensor product, how Φ⁽ᵃ⁾ at a mixed scale enters the chain: on the fraction and the numerator before the wavelets of the other blocks, or in block order on the convolved map as a new chain.

### 1.19 Bins at the physical frequency of each mode — M-PS-FREQ

**Status:** defined by ESTEL (LF49), so this entry has no STL source; ESTEL computes it on 2D and 1D data since LF49's engine, and in the blocks of tensor products since LF10's (M-PS-TENSORPROD, §3.13). Decided on 25 November 2026 (question 1, answer (b)): W\_b is evaluated at each mode's physical frequency, with no radial index and no rounding. Proposed in rows of `docs/register/decisions.md` of 23 and 24 December 2026, under the maintainer's mandate of 23 December 2026, to be confirmed: the modes kept, the band and the centres in cycles per pixel, the borders unchanged, and the same rule on 1D data, every mode kept. Moved from `docs/maths_step2.md` §6.19 on 24 December 2026, and its part on 1D data ("1D data", below) on 29 December 2026; what the rule becomes in the blocks of tensor products is in §3.13. What follows is written for 2D data.

**What it replaces in M-PS-2D** (§1.9): "Fourier modes and radial frequencies"; the unit of "Range" and the variable of "Log-Gaussian windows"; "Bin normalisation", with N\_k; the radial spectrum P(k) of `fft`; √W\_b(round(|𝐤|)) in "Band maps", with its cut at N\_max; and the expression of `bin_centers` in "Options". Everything else holds as written there: J, J\_min and the number of bins, the borders, the three band estimators, the filling, the choice of estimator, the errors, the channel pairs, "In the scattering operator" and the other options. Cross-spectra are real for the reason M-PS-2D gives: 𝐤 and −𝐤 have the same frequency, f(−𝐤) = f(𝐤), hence the same weight, and their two terms are conjugate for real fields.

**Definition.**

- **Modes, and their weight on the half plane.** On the full plane, 𝐤 = (k₁, k₂) with kᵢ ∈ {−⌊Nᵢ/2⌋, …, ⌈Nᵢ/2⌉ − 1}. The half plane of the real FFT along the last axis has k₂ ∈ {0, …, ⌊N₂/2⌋}, and a mode there has the weight w\_𝐤 = 1 for k₂ = 0 and, when N₂ is even, for k₂ = N₂/2, and w\_𝐤 = 2 otherwise, the last column of an odd N₂ included. Every sum below runs over the full plane; on the half plane each term is multiplied by w\_𝐤, in Z\_b and in PS\_b alike.
- **Frequency of a mode,** in cycles per pixel:

```latex
f(\mathbf{k}) = \sqrt{\Big(\frac{k_1}{N_1}\Big)^2 + \Big(\frac{k_2}{N_2}\Big)^2}
```

  exact: no radial index and no rounding. Two modes of the same frequency on the two axes of a rectangular image, (k, 0) and (0, k N₂ / N₁), have the same weight in every bin (OP-6, closed).
- **Modes kept.** Those with f ≤ 1/2: the disk of ½ cycle per pixel, where the coverage of the wavelets ends, which is the cut of the synthesis pre-filter (LF64, decision of 25 November 2026). It is tested in integers, 4 (k₁² N₂² + k₂² N₁²) ≤ N₁² N₂², so that a mode on the circle is kept whatever the rounding: the Nyquist modes of the axes of an even size, and a few others, as (±6, ±8) and (±8, ±6) at 20 × 20. In float64 a test on f gives the same modes for every size from 8 to 128; in float32 it does not (59 × 120, 85 × 88 and 118 × 120, 4 modes each). The other modes, in the corners of the plane, have W\_b = 0 in every bin. M-PS-2D keeps round(|𝐤|) ≤ N\_max: 843 modes where the disk has 795 at 32 × 32, 852 where it has 1,595 at 32 × 64, and the same 861 at 33 × 33.
- **Range, bins, windows.** In cycles per pixel, with ξ₀ = 1/(2√2): f\_min = ξ₀ / 2^(J−1) and f\_max = ξ₀ / 2^(J\_min), the numbers that M-PS-2D writes k\_min / (2 N\_max) and k\_max / (2 N\_max). J by default is ⌊log₂ min(N₁, N₂)⌋ − 2 (M-DEF), and the number of bins that of M-PS-2D; the edges are evenly spaced in ln f from ln f\_min to ln f\_max, ln c\_b is the middle of the bin b and Δ its width. For a kept mode with f > 0:

```latex
W_b(\mathbf{k}) = \exp\Big(-\frac{(\ln f(\mathbf{k}) - \ln c_b)^2}{2\Delta^2}\Big), \qquad Z_b = \sum_{\mathbf{k}} W_b(\mathbf{k})
```

  and W\_b(𝟎) = 0. `bin_centers` is c\_b itself, already in cycles per pixel: the numbers of 1.0.0, which are now the frequencies of the modes on every size, where the unit of M-PS-2D reads k / (N − 1) on an odd side (LF61).
- **Estimators.** `fft`: PS\_b = (1/Z\_b) Σ\_𝐤 W\_b(𝐤) Re(x̂\_{c₁}(𝐤) conj(x̂\_{c₂}(𝐤))). The band maps of the three others are FFT2⁻¹(x̂ √W\_b(𝐤)), and their weighted means those of M-PS-2D, over this Z\_b.
- **The borders** β\_b are unchanged, value for value. With N\_max = ⌊min(N₁, N₂)/2⌋, the sum of M-PS-2D reads W\_b at the frequencies k / (2 N\_max), k = 0 … N\_max, at the radii ρ = 0 … N\_max: N\_max sets there the number of steps of a quadrature on \[0, 1/2\] and the number of radii, and nothing else. OP-96 is kept.
- **1D data.** M-PS-1D (§2.7) with the frequency f = |k₁| / N of the mode k₁, exact on every size, where M-PS-1D reads |k₁| / (2 ⌊N/2⌋): the same number on an even N, so that the spectrum of M-PS-1D changes there by rounding at most, and k / N in place of k / (N − 1) on an odd N. Every mode is kept, since f ≤ 1/2. The windows are those above at this f, W\_b(0) = 0, and Z\_b = Σ\_{k₁} W\_b(k₁) over the N modes; on the half line k₁ = 0 … ⌊N/2⌋ of the real FFT, the weight is 1 for k₁ = 0 and, when N is even, for k₁ = N/2, and 2 otherwise. `fft` is PS\_b = (1/Z\_b) Σ\_{k₁} W\_b(k₁) Re(x̂\_{c₁}(k₁) conj(x̂\_{c₂}(k₁))), and the band maps are FFT⁻¹(x̂ √W\_b(k₁)). The band, the number of bins and `bin_centers` do not change, nor do the borders, which are those of M-PS-1D, their windows read at the frequencies k / (2 N\_max), nor anything else of M-PS-1D.
- **Tensor products.** Each block has the frequency of its geometry on its own sizes, and the low-pass bin of a block is read at it too: M-PS-TENSORPROD (§3.13), so that every frequency of every Cartesian spectrum is a physical frequency.
- **Changes values?** Yes: every 2D spectrum of 1.0.0, for each estimator, rectangular images through the binning, square images through the rounding removed; with it the reference σᴾˢ of M-NORM, the end of the flattened vectors, the loss of the 2D syntheses that hold the spectrum and the start of these syntheses (M-SYN-INIT, "The grid", for running fields that are not square). The borders, the number of bins and `bin_centers` do not change, nor any other family. On 1D data, the spectra on an odd N only, a window moving by up to 0.08 at N = 33: 1.0.0 had no 1D spectrum, and `STOperator` computes none on an odd N (OP-97), so no value that it gives changes beyond rounding.
- **Measured** on 23 December 2026, in float64, on the expected binned spectrum of a power law f⁻³, Σ\_𝐤 W\_b(𝐤) f(𝐤)⁻³ / Z\_b, with the default number of bins. **Rectangles, at J = 3:** a 32 × 64, a 32 × 48 and a 32 × 128 image agree with a 32 × 32 one within 0.08 % in every bin, where M-PS-2D is off by a factor 3.0 to 3.1, 1.9, and 10.8 to 12.4: the numbers of the decision of 25 November 2026, reproduced. Without the cut at ½ cycle per pixel they agree within 0.08 % too: at 32 × 32 and J = 3, 3.4 % of the Z\_b of the last bin would lie beyond it, and less than 0.4 % of any other. **Squares:** the rounding of 1.0.0 removed (the mode (1, 1), of frequency 1.41 / N, counted at 1 / N) moves that expected spectrum by +14 % in the lowest bin and +0.5 to +4.5 % elsewhere at 32 × 32 with its default J = 3, and by +11.5 % and +0.2 to +7.5 % at 16 × 16 with its default J = 2. It moves the lowest bins more when J is one above the default, where they reach the first modes: +45, +24, +12 and +14 % in the four lowest bins, at 16 × 16 (J = 3), 32 × 32 (J = 4) and 64 × 64 (J = 5). A white spectrum has the expectation 1 in every bin under both rules: the rule moves the bins of a field through the slope of its spectrum. The borders equal those of M-PS-2D on 16 × 16, 32 × 32, 64 × 64, 33 × 33, 32 × 64, 17 × 16 and 48 × 32, and the centres in cycles per pixel are equal to rounding. **An odd 1D axis,** on 24 December 2026, on the same power law with the default bins: M-PS-1D reads the mode k₁ too high by the factor N / (N − 1), and the rule lowers every bin by about 1 − ((N − 1) / N)³: 14 to 17 % at N = 17, 8 to 9 % at 33, 4 to 5 % at 65 and 2 to 3 % at 129.
- **Oracle:** `spec_spectra_frequency_2d`, `spec_spectrum_bins_frequency_2d`, `spec_mode_frequencies_2d`; `spec_spectra_frequency_1d`, `spec_spectrum_bins_frequency_1d`; `spec_apply` takes the spectra of 2D and 1D data from them. `spec_spectra_2d`, the rule of 1.0.0 and of STL, stays, compared with STL's fixtures. **Checked:** the four estimators of ESTEL equal the oracle through `STOperator` on 16 × 16, 16 × 24 and 32 × 32 pixels, periodic or not, with and without missing pixels, and on 15 × 17 and 16 × 17 through the bricks of the spectrum, in float64 and float32, and on 1D data as M-PS-1D says; the tables equal the oracle's on squares, rectangles, 1D axes and odd sizes, the modes kept on the circle of ½ cycle per pixel and the borders exactly (`tests/spectra/test_bins.py`). On 64 draws of Gaussian fields of one spectral density, 1/(k₀² + f²) with k₀ = 1/64, the binned spectra of 32 × 64 and 32 × 32 fields agree in every bin within their statistical error, where the rule of 1.0.0 is off by a factor of about 2 (`tests/spectra/test_stoperator.py`).

### 1.20 Reductions and the conjugation across π — M-RED-CONJUGATION

**Status:** the reductions of 2D, 1D and HEALPix data since LF32; `iso` on tensor products, since LF26, is at the end of the entry. Decided on 25 November 2026 (LF32, OP-5, OP-40): the real parts of `iso`, `iso` in 1D and `angular_fourier` without `iso`. Completed on 23 December 2026, under the maintainer's mandate of that day: the cross S1 and S2, the low-pass terms of LF6, and the canonical set of the reduced statistics with its vector, whose choices are proposed rows of `docs/register/decisions.md`, to be confirmed. Moved from `docs/maths_step2.md`, §6.7, on 30 December 2026, where its ID ended with a digit, which the ID of an entry of this file does not (reference, §2.4.1, rule 9). The oracle: `spec_iso_conjugation`, `spec_angular_fourier_conjugation` and `spec_canonical_sets_reduced` of `estel._spec.common`. M-RED-ISO and M-RED-ANG stay the definitions of STL, which this entry completes.

The orientations ℓ = 0 … L−1 cover \[0, π). For a real field, extend them to ℓ ∈ ℤ: a filter turned by π gives the conjugate response.

- **Band orientation:** W\_{j,ℓ+L} x = conj(W\_{j,ℓ} x), and ψ\_{ℓ+L} ⋆ u = conj(ψ\_ℓ ⋆ u) for a real u.
- **Arm orientation:** U\_{j₁,ℓ₁+L} = U\_{j₁,ℓ₁}: the modulus removes the conjugation, so an arm orientation is defined modulo L, with no conjugate.

**What STL computes,** and ESTEL computed until LF32. M-RED-ISO sums the coefficients whose orientation differences are equal modulo L. Each band orientation ℓ = 0 … L−1 appears once in such a sum, and only arm orientations wrap. It is therefore the average over the band orientation, with arm orientations relative to the band:

```latex
S_3^{\text{iso}}[\delta] = \frac{1}{L} \sum_{\ell=0}^{L-1} S_3[j_1, \ell - \delta; j, \ell], \qquad
S_4^{\text{iso}}[\delta_2, \delta_3] = \frac{1}{L} \sum_{\ell=0}^{L-1} S_4[j_1, \ell - \delta_3, j_2, \ell - \delta_3 + \delta_2; j, \ell]
```

Tested: this agrees with STL's loops to 1e-18. No value is mixed with a conjugate of another.

**What is and is not invariant.** A rotation of the field by π/L shifts every orientation by one, and the band orientation that passes L comes back conjugated: one term of the sum is replaced by its conjugate.

- The **real part** of the average is invariant under rotations by multiples of π/L.
- The **imaginary part** is not: it depends on which half-plane of orientations is called \[0, π). For a field whose statistics are invariant under a rotation by π, its expectation is zero.
- **Measured** on a lognormal field turned by 90 degrees (128², J = 3): the real parts change by 3e-3, which is the defect of the kernels themselves (transfer document, Part IV, R-N19), and the imaginary parts by more than their own size. The imaginary parts are about a tenth of the real parts.

**Decided on 25 November 2026 (LF32, question 1).** `iso` returns the real parts only, of the reduced S3 and S4 and of the reduced cross S1 and S2: the average over the 2L band orientations of \[0, 2π), invariant under rotations by π/L. It halves the reduced S3 and S4, and removes from a loss a term that is noise for isotropic fields and is not invariant in any case. It is a change of values.

**The reductions since LF32.** They come after the normalisation, in the order `iso`, `angular_fourier`, `scale_cosine` (M-ORDER). Below, Ŝ is a coefficient with the orientation of its last filter taken over the 2L orientations of \[0, 2π): Ŝ\[…, ℓ₃ + L\] = conj(S\[…, ℓ₃\]) for 0 ≤ ℓ₃ < L, the orientations of the first filters staying modulo L.

- **`iso`, 2D and HEALPix data.** The average over the 2L orientations of the last filter, the first filters at fixed differences of orientations: the real part of the average of M-RED-ISO.

```latex
S_3^{\text{iso}}[\delta] = \frac{1}{2L} \sum_{\ell=0}^{2L-1} \hat S_3[j_2, \ell - \delta; j_3, \ell] = \mathrm{Re}\, \frac{1}{L} \sum_{\ell=0}^{L-1} S_3[j_2, \ell - \delta; j_3, \ell]
```
```latex
S_4^{\text{iso}}[\delta_2, \delta_3] = \mathrm{Re}\, \frac{1}{L} \sum_{\ell=0}^{L-1} S_4[j_1, \ell - \delta_3, j_2, \ell - \delta_3 + \delta_2; j_3, \ell], \qquad S_{1,2}^{\text{iso}}[c_1, c_2, j] = \mathrm{Re}\, \frac{1}{L} \sum_{\ell=0}^{L-1} S_{1,2}[c_1, c_2, j, \ell]
```

  δ, δ₂ and δ₃ run over 0 … L − 1: a first filter turned by π has the same modulus, so a difference of orientations is defined modulo L. The cross-channel S1 and S2 are conjugated when their filter turns by π, as a last filter is (M-S1, M-S2): they give their real parts; the auto S1 and S2 are real already. Every reduced entry is real, and the layout is that of M-RED-ISO. On HEALPix data the L orientations are gauges that cover \[0, π) (M-CONV-HEALPIX, "Orientations are gauges"): the same sums, and "a rotation by π/L" means its action on the coefficients, every orientation shifted by one and the orientation of the last filter that passes L conjugated, not a rotation of the sphere.
- **The low-pass terms** (M-LOWPASS, "Reductions"). A filter at J has no orientation, and a term whose last filter is at J is real (M-CANON, "Real filters"): no orientation of a last filter to average over. Such a term is averaged over the orientations of its first filters, at fixed differences between them, the reduced value stored at the difference 0, as M-LOWPASS says: S1\[J\] and S2\[J\] unchanged, S3\[j₂; J\] the mean over ℓ₂, S4\[j₁, j₂; J\] the mean over ℓ₁ at fixed δ₂ = ℓ₂ − ℓ₁.
- **1D data** (LF32, question 2; OP-40). There is no rotation. With L = 1, `iso` and `angular_fourier` change no value, and the statistics stay complex (M-WAV-1D). With L = 2, ℓ = 1 is the conjugate filter: its entries are conjugates or copies of those of ℓ = 0, which the canonical set leaves out (M-CANON, "1D"). So `iso` gives the statistics of ℓ = 0, those of L = 1, in the layout of `iso` with one orientation; `angular_fourier`, with or without `iso`, gives them too, S1 and S2 included: nothing is averaged and nothing is transformed. An operator built on 1D data with L = 2, never on the 1D blocks of a tensor product, emits a UserWarning: "L = 2 on real 1D data gives the statistics of L = 1 (ℓ = 1 is the conjugate filter); use L = 1. L = 2 is for the 1D blocks of tensor products." An average over the time reversal of a 1D block, which would give real parts, is a choice of `iso` on tensor products ("Tensor products (LF26)", below), not the `iso` of 1D data.
- **`angular_fourier` after `iso`.** The orthonormal discrete Fourier transform of M-RED-ANG over the L differences of orientations, δ for S3, δ₂ and δ₃ for S4. The reduced values are real: the harmonics h and −h, taken along every axis at once, are conjugates, so that S3 keeps h ≤ L / 2.
- **`angular_fourier` without `iso`, 2D and HEALPix data** (LF32, question 3). Along the orientation of a first filter, the transform of M-RED-ANG over its L orientations. Along the orientation of the last filter, the same transform over the 2L orientations of \[0, 2π), orthonormal over 2L:

```latex
S_3^{\text{ang}}[h_2, h_3] = \frac{1}{\sqrt{L \cdot 2L}} \sum_{\ell_2=0}^{L-1} \sum_{\ell_3=0}^{2L-1} \hat S_3[\ell_2, \ell_3]\ e^{-2\pi i\, (h_2 \ell_2 / L\ +\ h_3 \ell_3 / 2L)}, \qquad 0 \le h_2 < L,\ 0 \le h_3 < 2L
```

  and S4 the same with ℓ₁, ℓ₂ and ℓ₃. Since Ŝ\[ℓ₃ + L\] is the conjugate of Ŝ\[ℓ₃\], the sum over ℓ₃ is that of S + (−1)^h₃ conj(S) over the L orientations: an even harmonic h₃ = 2k is √2 times the harmonic k of M-RED-ANG of the real parts of the coefficients, and an odd harmonic carries their imaginary parts alone. A rotation by π/L shifts every orientation by one in Ŝ, with no other change: it multiplies the harmonic (h₂, h₃) by exp(−2πi (h₂ / L + h₃ / 2L)), and that of S4 by the same phase with h₁ and h₂. S1 and S2 are not transformed, as in M-RED-ANG. A filter at J keeps its harmonic 0, which equals the term (M-LOWPASS).
- **Harmonics kept.** `angular_harmonics` keeps the harmonics h < `angular_harmonics` along each transformed axis; by default all of them, L along the axis of a first filter or of a difference of orientations, 2L along that of the last filter without `iso` (OP-17).
- **`scale_cosine`** is that of M-RED-SCALE and M-LOWPASS, unchanged: it acts along the first scale, after `iso`, on real values in 2D and on HEALPix data.
- **The canonical set of reduced statistics.** A reduced family is a canonical set as M-CANON defines it for the statistics that are not reduced: among its entries, some equal another one, its conjugate or its opposite, whatever the real data, and one entry of each group is kept. The groups are those that these identities link, alone or in a chain:
  1. *Real parts.* `iso` on 2D and HEALPix data gives real entries.
  2. *A real sequence.* After `iso` and `angular_fourier`, the harmonics h and −h, along every axis at once, are conjugates.
  3. *The conjugation across π.* With `angular_fourier` alone, the harmonics (h₂, h₃) and (−h₂, −h₃) of S3 are conjugates, with the opposite sign when h₃ is odd; (h₁, h₂, h₃) and (−h₁, −h₂, −h₃) of S4 likewise. −h is taken modulo L for a first filter and modulo 2L for the last one.
  4. *The Hermitian symmetry of S4 at j₁ = j₂* (M-CANON, "Three symmetries") exchanges the two channels and the two first filters. After `iso`, the entries (δ₂, δ₃) of (c₁, c₂) and (−δ₂, δ₃ − δ₂) of (c₂, c₁) are equal. After `iso` and `angular_fourier`, so are the harmonics (h₂, h₃) and (−h₂ − h₃, h₃). With `angular_fourier` alone, (h₁, h₂, h₃) of (c₁, c₂) is (h₂, h₁, h₃) of (c₂, c₁), with the opposite sign when h₃ is odd. `scale_cosine` transforms along j₁ at fixed j₂ − j₁ and keeps these identities: j₁ = j₂ is a = 0 of its layout.
  5. *S1, S2 and 1D data.* As in M-CANON: the auto S1 and S2, and the S1 and S2 of the scale J, are real; on 1D data, every entry whose last filter is at J is real, and S4 at j₁ = j₂ is the conjugate of the entry with the two channels exchanged.

  Along the axis of a filter at J, the only entry is 0 and −0 = 0. An entry that a chain links to itself with a conjugation is real; with a conjugation and the opposite sign, its real part is null; with the opposite sign alone, it is null whatever the data, and it is left out. The last two occur with `angular_fourier` alone: an auto S4 at j₁ = j₂ is null at h₁ = h₂ with h₃ odd, the imaginary part of S4 being antisymmetric in (ℓ₁, ℓ₂); and for an odd L the entry with h₃ = L and the harmonic 0 of each first filter is its own conjugate with the opposite sign, so its real part is null. A group keeps its first entry in the row-major order of the reduced grid, among those that `angular_harmonics` leaves. For `iso`, that is: at j₁ = j₂, for an auto term, δ₂ < L / 2 with every δ₃, and for δ₂ = L / 2 (an even L), δ₃ < L / 2; for a cross pair, c₁ < c₂ with every (δ₂, δ₃).
- **Rebuilding an entry left out.** Each entry left out has one kept entry, its source, and is that entry, conjugated, with the opposite sign, or both; an entry null by construction is 0. `full_grid` of reduced statistics does this.
- **The vector.** That of M-CANON, "The vector", on the reduced grids: `mean`, `var`, then S1 to S4 and PS, each in the row-major order of its reduced grid, the kept entries only, without the entries that are not computed; two reals for a kept entry, its real part then its imaginary part, and one where a part is null by construction: the real part of a real entry, the imaginary part of an entry whose real part is null. After `iso` on 2D and HEALPix data every entry gives one real. With every harmonic kept, a Fourier transform loses nothing: the vector after `angular_fourier` alone has the length of the vector of the statistics that are not reduced, and the vector after `iso` and `angular_fourier` that of the vector after `iso`.
- **Counts.** After `iso` on 2D and HEALPix data, per channel, with T = J (J + 1) / 2 and Q = J (J + 1) (J + 2) / 6: S1 and S2 keep J + 1 entries each, S3 keeps L T + J + 1, and S4

```latex
n_{S_4}^{\text{iso}} = L^2\, Q + L\, T + J + 1 - \tfrac{L(L-1)}{2}\, T - \big(L - \lfloor L/2 \rfloor - 1\big)\, J
```

  the last two terms being what the symmetry at j₁ = j₂ leaves out: L (L − 1) / 2 of the L² pairs (δ₂, δ₃) for a wavelet as the last filter, and L − ⌊L / 2⌋ − 1 of the L differences δ₂ for a last filter at J. A cross pair leaves out L² T + J L + 1 of the S4 entries of its two orders. For 2D and HEALPix data with J = 4 and L = 4, `mean` and `var` included, for one channel and for one cross pair, its two orders together:

| Reductions | canonical entries | reals of `to_vector` | a cross pair: canonical, reals |
| --- | --- | --- | --- |
| none (M-CANON) | 1,406 | 2,446 | 2,597, 4,869 |
| `iso` | 358 | 358 | 653, 653 |
| `iso`, `angular_fourier` | 252 | 358 | 437, 653 |
| `iso`, `scale_cosine` | 358 | 358 | 653, 653 |
| `iso`, `angular_fourier`, `scale_cosine` | 252 | 358 | 437, 653 |
| `angular_fourier` | 1,370 | 2,446 | 2,645, 4,869 |

  The vector of `iso` goes from the 832 reals of 1.0.0's form (two for each of the 45 entries of S3 and of the 365 of S4, one for the others) to 358. With `angular_fourier` alone the reduced grids hold 3,110 entries per channel, the last filter having 2L harmonics, of which 160 are null by construction. On 1D data the counts are those of M-CANON for L = 1, whatever the reductions, with every harmonic kept and the default `dj`: 62 entries and 82 reals for J = 4.
- **Changes values?** Yes. `iso`: the reduced S3 and S4 and the reduced cross S1 and S2 lose their imaginary parts, their real parts keeping their values. `angular_fourier` after `iso` transforms real values where 1.0.0 transforms complex ones; without `iso`, the axis of the last filter has 2L harmonics, the even ones √2 times those of the real parts. On 1D data with L = 2, both give the statistics of L = 1. `scale_cosine` changes through `iso` alone. The vectors of the reduced statistics change, in length and in entries. The statistics that are not reduced do not change.
- **What the engine computes.** Each reduction is one linear map, chunk by chunk, that reads an entry left out through its kept entry and writes the kept entries alone; the loop is unchanged, and on 1D data with L = 2 it still convolves both orientations (M-CANON, "What the engine computes"). In `full_grid`, S1 to S4 stay complex arrays, their imaginary parts 0 where an entry is real. `angular_harmonics` goes from 1 to L, or to 2L without `iso` on 2D and HEALPix data. A selection of reduced statistics follows M-CANON, "Selections": one of channels that takes the order c₁ > c₂ of a cross S4 at j₁ = j₂ stores the entries of that order, one per group within it, and one along the angles stores every entry selected. Statistics reduced after a selection of channels store the entries of that order too, unless their two channel axes hold the same channels in the same order. `angular_harmonics` can leave out the entry that an entry of the order c₁ > c₂ is read from, (−h₂ − h₃, h₃) after `iso`: that entry is then the first of its group and is stored.
- **Checked by** the tests of the oracle (`tests/spec/test_reductions_conjugation.py`), on seeded data in 2D with L = 4 and L = 3 (periodic and not, with a mask and `norm="ref"`, a cross pair alone), in 1D with L = 1 and L = 2 and on HEALPix with a mask, two channels:
  - `iso` equals the average over the 2L orientations of the last filter, summed entry by entry on the grids extended by conjugation, to rounding (`[rounding.float64]` of `tests/tolerances.toml`); it is unchanged, to rounding, by the action of a rotation by π/L on the coefficients, where the imaginary parts of the average of 1.0.0 change by more than a tenth of their size; its low-pass terms equal the averages over the first filters, summed entry by entry;
  - on 1D data, `iso` and `angular_fourier` with L = 2 equal those with L = 1 on the same data, to rounding, and their sets are the same;
  - `angular_fourier` without `iso` equals NumPy's orthonormal FFT of the grids extended by conjugation; the transform of the real parts alone has null odd harmonics of the last filter and the even ones of the whole, and that of the imaginary parts the reverse; a rotation by π/L multiplies each harmonic by the phase above; the terms whose last filter is at J, with and without `iso`, equal the FFT over the axes of their wavelets alone;
  - for each reduction and each case, each entry left out equals its source, conjugated or with the opposite sign as the set says, with its NaN at the same places, the kept entry of a group is its first in the row-major order, by the rule above for `iso`, and the parts null by construction are null, to rounding (found: at most 1.3e-15 of the largest coefficient of the family);
  - the kept entries of a family have distinct values, up to a conjugation and a sign, and no part of a kept entry is null unless the set says so, beyond the same tolerance (found: the closest two differ by 7e-8 of the largest kept entry of the family, and the smallest part is 2e-6 of it): nothing kept repeats another entry, and nothing more could be left out. After `scale_cosine` this is checked on the cases with no missing entry: M-RED-SCALE sets a missing entry to 0 for its transform, and a harmonic can then be null by its weights alone (found in 1D, non-periodic with a mask, J = 3: S3\[0; 1\] is missing and S3\[1; 2\] has the weight cos(π/2) in the harmonic 1), which is no symmetry of the family;
  - the vector rebuilds every entry of the reduced grids; the counts of `iso` equal the closed forms above, the table above is that of the sets built entry by entry, and the vectors have the lengths that an invertible transform keeps.

  And by the tests of the engine against the oracle in the three geometries, with a mask, two channels and L from 1 to 4: the reduced grids, the vectors, and the entries stored, those of the oracle's sets, whatever the harmonics kept (`tests/statistics/test_reductions.py`; `tests/spec/test_statistics.py`, `test_scattering_healpix.py`).

#### Tensor products (LF26)

*In the register as LF26 (OP-44); `iso` on products decided on 25 November 2026. Written on 29 December 2026 (LF26, task 2), under the maintainer's mandate of 23 December 2026: what the decisions leave open is in proposed rows of `docs/register/decisions.md`, to be confirmed. ESTEL computes it since LF26's engine (30 December 2026). The oracle: `spec_iso_tensor_prod`, `spec_iso_blocks_tensor_prod`, `spec_canonical_sets_iso_tensor_prod` and `spec_canonical_counts_iso_tensor_prod` of `estel._spec.tensor_prod`. `angular_fourier` and `scale_cosine` on products are LF68 (step 3): they keep the error of OP-44.*

- **The blocks averaged** (decided). `iso=False` averages over no block; `iso=True` over the rotations of every 2D block, each rotated independently of the others, and over nothing in the 1D blocks; a sequence of positions over exactly those blocks, a 2D block over its rotations and a 1D block over time reversal. With a 1D block in the sequence, `reduce` emits a UserWarning: "averaging block a over time reversal drops the direction of propagation; its imaginary parts are lost." A position is an integer between 0 and B − 1, not a boolean, and appears once; an empty sequence averages over no block.
- **Orientations over the full turn.** Let N\_a = 2 L\_a for a 2D block and N\_a = 2 for a 1D block, and write the orientation of a filter with m\_a ∈ {0, …, N\_a − 1} in each block that it takes at a wavelet scale: ψ⁽ᵃ⁾ at m\_a + N\_a / 2 is the conjugate of ψ⁽ᵃ⁾ at m\_a (M-ORIENT-TENSORPROD, "The kernels over \[0, 2π)"; M-WAV-1D). Let πm be m with N\_a / 2 added, modulo N\_a, in every block at a wavelet scale. The filter πm is the conjugate of the filter m, the low-pass filters of the other blocks being real, so on real data

```latex
W_{j,\pi m}\, x = \overline{W_{j,m}\, x}, \qquad U_{j,\pi m}\, x = U_{j,m}\, x
```

  A coefficient is unchanged when a first filter goes from m to πm, and conjugated when the last one does. The full grids hold the axis of block a over n\_a = N\_a entries, or over n\_a = N\_a / 2 when the block carries one sign of frequency; with the convention of M-ORIENT-TENSORPROD one block does, and exactly one of m and πm is in the grids at a scale that takes this block at a wavelet scale. So every coefficient Ŝ over the full turn is read on the full grids.
- **What a turn does.** A rotation of the 2D block a by π / L\_a adds 1 to m\_a in every filter that takes block a at a wavelet scale; time reversal of the 1D block a adds 1 modulo 2. In the block with one sign, an orientation that passes its last value comes back to the first **with every other block at a wavelet scale turned to its opposite sign**, and the filter conjugated. In 2D+1D, a rotation of space by π turns ψ ⊗ θ into conj(ψ) ⊗ θ, the conjugate of ψ ⊗ conj(θ): the other direction of propagation. In 2D data there is no other block, and only the conjugation remains.
- **The average.** With A the blocks averaged, and G the turns g = (g\_a), a ∈ A, 0 ≤ g\_a < N\_a, a block counting only where the first filter takes it at a wavelet scale (elsewhere no filter does, since j₁ ≤ j₂ ≤ j₃):

```latex
S_4^{\text{iso}}[j_1,j_2,j_3;\ m_1, m_2, m_3] = \frac{1}{|G|} \sum_{g \in G} \hat S_4[j_1,j_2,j_3;\ m_1 + g,\ m_2 + g,\ m_3 + g], \qquad m_{1,a} = 0\ \ (a \in A)
```

  where m + g adds g\_a, modulo N\_a, in the blocks of A that the filter takes at a wavelet scale; S1, S2 and S3 likewise with one and two filters. It is after the normalisation (M-ORDER). By construction it is unchanged by a turn of any block of A, acting on the coefficients.
- **M-RED-ISO block by block is not this average.** Taking the orientations of the first 2D block modulo L\_a, as in 2D, without turning the other blocks, mixes the two directions of propagation. In 2D+1D with J = (2, 2) and L = (4, 2), at the wavelet scales, normalised by their own S2, the root mean square of the difference with the average above is 0.2 to 1.9 times that of the values, in S3 and in S4, real and imaginary parts apart: measured outside the tests, over four draws of two fields of 16 × 16 × 16 pixels, periodic, a white noise and the exponential of a white noise whose modes with k₀ ω < 0 are multiplied by 0.2 (k₀ the frequency along the first axis of space, ω that of time).
- **Layout.** The orientation axes of the first filter (ℓ of S1 and S2, ℓ₂ of S3, ℓ₁ of S4) lose the blocks of A. Those of the other filters keep every block, with their lengths n\_a: in a block of A they hold the difference of orientation with the first filter, elsewhere the orientation. With one 2D block this is the layout of M-RED-ISO. In 2D+1D with `iso=True`, S1 and S2 end with the axis (ℓ₁ᴅ), S3 with (ℓ₂,₁ᴅ, δ₂ᴅ, ℓ₃,₁ᴅ) and S4 with (ℓ₁,₁ᴅ, δ₂,₂ᴅ, ℓ₂,₁ᴅ, δ₃,₂ᴅ, ℓ₃,₁ᴅ). In the block with one sign, a difference runs over 0 … N\_a / 2 − 1 only: the others are given by πm₂ or πm₃. A filter at the low-pass scale of a block has the index 0 there, as in M-LOWPASS, "Reductions".
- **Where the direction of propagation is.** With `iso=True` and one 1D block, time reversal conjugates every reduced coefficient: a rotation by π in space gives every filter its conjugate but for the direction in time. So the real parts do not know the direction of propagation, and the imaginary parts carry it. After time reversal is averaged too, `iso=(0, 1)`, every coefficient is real, which is what the warning says.
- **Real entries.** Half a turn in every block of A conjugates an entry whose wavelets are all in blocks of A. So, when A holds every block, every reduced entry is real and the arrays are real. Otherwise, real are: the entries whose first filter has all its wavelets in blocks of A, those whose last filter is real (M-CANON), the auto S1 and S2, and the entries of an auto S4 at j₁ = j₂ that the symmetries below link to themselves with a conjugation.
- **One block.** A product of one 2D block has the `iso` of 2D data, above, bit for bit, since it applies the same reduction. A product of one 1D block with `iso=True` has the statistics of L = 1, as 1D data; its time reversal, `iso=(0,)`, gives their real parts. On two 1D blocks or more, `iso=True` averages over nothing and changes nothing: its canonical set is that of M-CANON, which already leaves out the duplicates.
- **The filters needed.** When two blocks or more carry one sign only (L\_a = 1 in a 1D block beside a 2D block, L\_a = 1 in two 1D blocks, or two 2D blocks with the orientations of 1.0.0), some filters are not computed: with n such blocks at a wavelet scale, only one product in 2^(n−1) is. An average over one of these blocks needs the others: it raises an error that says to use the orientations of M-ORIENT-TENSORPROD and L\_a = 2 in every 1D block, or, with 1D blocks alone, in every one but one. An average over the other blocks alone does not need them, and is allowed.
- **Canonical set.** The rule of M-CANON on the reduced grids: one entry of each group is kept, the first in the row-major order. The groups are those that these identities link, each followed by the turn that brings the first filter back to 0 in the blocks of A:
  1. m to πm for one filter: a copy for a first filter, a conjugate for the last;
  2. the Hermitian symmetry of S4 at j₁ = j₂: the two channels and the two first filters exchanged, a conjugate;
  3. an entry whose last filter is real, and an auto S1 or S2, is its own conjugate.

  For example, in 2D+1D with `iso=True`, where both filters are wavelets in both blocks, S3\[s₂, δ, s₃\], with s₂ and s₃ the orientations in time, is the conjugate of S3\[1 − s₂, δ, 1 − s₃\], and the canonical set leaves out one of the two. The vector is that of M-CANON, "The vector": one real for a real entry, two for any other.
- **Counts.** With A(j) the blocks of A that j takes at a wavelet scale, W(j) all its blocks at a wavelet scale, r(j) the number of filters kept at the scale j (M-CANON, "Counts", with n\_a for L\_a), |G| = ∏ N\_a over A(j₁), and h = 2 if W(j₁) is not empty and is in A, 1 otherwise, j₁ being here the scale of the first filter of any family:
  - S1 and S2: h r(j) / |G|; S3: h r(j₂) r(j₃) / |G| in each channel order; S4 at j₁ ≠ j₂: n = h r(j₁) r(j₂) r(j₃) / |G| in each channel order; S4 at j₁ = j₂, cross pair: n in one channel order;
  - S4 at j₁ = j₂, auto term: (n + r(j₁) r(j₃) f / |G|) / 2, where f counts the turns that, after the exchange of the two first filters, leave entries unchanged. With q = 2^|A(j₁) ∖ W(j₃)|, f is q; plus q if W(j₃) is not empty and is in A; plus 2^|W(j₁)| if W(j₃) is empty, W(j₁) is not empty and is in A, and N\_a is a multiple of 4 in each of its blocks;
  - an entry gives one real if it is real, two otherwise. All of a group of scales are real when h = 2 or W(j₃) is empty, and so are the auto S1 and S2. In the other groups an auto S4 at j₁ = j₂ gives (r(j₁)² r(j₃) + r(j₁) r(j₃) q′) / |G| reals, with q′ = q if W(j₃) is not empty and is in A, 0 otherwise.

  With the default L of M-ORIENT-TENSORPROD, for one channel, `mean` and `var` included:

| Blocks | J | `iso` | canonical entries | reals of `to_vector` | not reduced (M-CANON): entries, reals |
| --- | --- | --- | --- | --- | --- |
| 2D | 4 | `True` | 358 | 358 | 1,406, 2,446 |
| 2D+1D | (4, 6) | `True` | 89,404 | 174,268 | 711,528, 1,390,464 |
| 2D+1D | (4, 6) | `(0, 1)` | 89,404 | 89,404 | the same |
| 2D+1D+1D | (4, 6, 2) | `True` | 4,360,468 | 8,649,254 | 34,843,340, 69,135,262 |
| 2D+1D+1D | (4, 6, 2) | `(0, 1, 2)` | 2,231,935 | 2,231,935 | the same |
| 2D+2D | (2, 2) | `True` | 15,318 | 15,318 | 484,766, 949,262 |

  In 2D+1D, `iso=(0, 1)` keeps as many entries as `iso=True`, and drops their imaginary parts.
- **Changes values?** No value of 1.0.0: these reductions raise the error of OP-44 there.
- **Checked by** the tests of the oracle (`tests/spec/test_reductions_tensor_prod.py`), on seeded data of two channels, in 2D+1D (periodic with J = (1, 2); not periodic in time, with a mask, L = (3, 2) and `norm="ref"`), 1D+2D, 2D+1D+1D, 2D+2D and 1D+1D, with fifteen choices of `iso`, to rounding (`[rounding.float64]` of `tests/tolerances.toml`):
  - the action of a turn of one block, written on the full grids apart from the oracle: `iso` is unchanged by that of each averaged block, and equals the mean of the full grids over the turns, read where the first filter is at 0; `iso=True` is changed by time reversal, and conjugated by it with one 1D block;
  - on 2D+1D data at the wavelet scale of both blocks, S3 and S4 equal sums over the 2 L₀ × 2 product kernels of the full turn, each map being computed with its own kernel in Fourier space, none read as the conjugate of another;
  - on a periodic 2D+1D field, `iso=True` is unchanged when the field is turned by π in space and conjugated when it is reversed in time, and `iso=(0, 1)` is unchanged by both, but for S3\[J\_a; J\_a\] and S4\[j\_a, J\_a; J\_a\] along the block read backwards, with j\_a < J\_a. There the two arguments of the covariance went through Φ⁽ᵃ⁾ a different number of times, each shifting the map by half a pixel (M-LOWPASS, "The half-pixel shift"): it is a property of the smoothing kernel, not of the average, and centred kernels would remove it (LF25);
  - one 2D block and one 1D block give the `iso` of their geometry, the sum above taken for one 2D block giving it to rounding, with the same canonical set;
  - each entry left out equals its kept entry or its conjugate; the kept entries are distinct, and none is real unless its set says so, both read on two maps at once; with no block averaged the set is that of M-CANON; the closed forms count the sets, and give the table above.
- **Not covered here:** `iso` on data turned by an angle other than π, whose defect is that of the kernels ("What is and is not invariant").
- **What the engine computes.** One gather per pattern of a chunk, the blocks that each of its filters takes at a wavelet scale, each output entry reading one entry per combination of turns, one scale j₃ at a time; it computes every reduced entry of a chunk and stores the kept ones. The layout holds the pattern of each kind of chunk; the entry that each entry is read from is derived from it on demand. Measured on PyTorch, on the CPU of a laptop, in float32, for one map of one channel: in 2D+1D with J = (4, 6), 0.05 s and 27 MiB above the 5 MiB of the statistics; in 2D+1D+1D with J = (4, 6, 2), 2.9 s and 0.8 GiB above the 264 MiB of the statistics, for 8,649,254 reals. **Checked:** the engine against the oracle, grids, entries stored and vectors, in 2D+1D, 1D+2D, 2D+1D+1D, 2D+2D, 1D+1D and one block (`tests/statistics/test_iso_tensor_prod.py`).

### 1.21 A mask per batch element — M-MASK-BATCH

**Status:** since LF54, on 2D, 1D and HEALPix data; it closes OP-26 there. What the card left open is proposed in the row of `docs/register/decisions.md` of 30 December 2026, under the maintainer's mandate of 23 December 2026, to be confirmed. Moved from `docs/maths_step2.md`, §6.20, on 30 December 2026. The oracle: `spec_apply_batch_cartesian` and `spec_apply_batch_healpix` (`src/estel/_spec/`).

- **The mask.** The missing pixels m\_e of the batch element e = 1 … Nb, one map of the spatial shape per element, shared by its channels. `mask` is one map `(*spatial)`, shared by the batch as in 1.0.0, or one per element, `(Nb, *spatial)`. Without `mask`, the NaN of the data are the missing pixels, element by element, whatever Nb and Nc: a batch and several channels no longer need `mask`. NaN that differ between the channels of one element, and a mask with a channel axis, raise an error that names LF42; NaN outside the mask given raise one too, as before. Masks per element that are all equal are the one shared map, and a shared map gives the values of today, bit for bit. Tensor products keep one mask for the batch (M-MASK-TENSORPROD).
- **Statistics.** Each element's statistics are those of that element alone, under m\_e. Every definition with a mask is read element by element: the valid pixels of M-MEAN; the standardisation of each map (M-STD); the fraction, the numerator, the threshold and the layer masks of M-DOWN-MASK-LINEAR and M-MASK, one chain per element, with the same τ; the window of a pair (M-WIN), over which G and the two means of M-COV run, and the ε of the cross S1 (M-S1-EPS); the terms that are 0 whatever the data (M-LOWPASS). The border widths (M-CROP) do not depend on the mask and stay common to the batch. The batch independence of the statistics (reference, §5.1) therefore holds with masks per element.
- **What the plan proves** (M-COV) is said once for the batch: the mean of a wavelet map is proved zero only on a periodic domain where no element has a missing pixel. In a batch with masks a complete element takes the correction too, which for it is 0 to rounding.
- **Which elements have a coefficient.** Let w\_{e,k} be the window of the mean of the coefficient k in the element e. The element *has* k when M-MEAN, M-COV ("The window") and M-LOWPASS ("Terms that are 0 whatever the data") compute it for that element alone: h\_{e,k} = 1, and 0 otherwise. This h, before the normalisation, depends on the masks only: it is static, known when the operator is built.
  - **Once normalised** (M-NORM), a coefficient also needs the σ that divide it. An S2 can be left out where an S3 or an S4 that it divides is computed, their windows being others (M-COV, "The window"): 3 of 4,790 random masks, on 1D data of 16 to 64 pixels and 2D data of 16 × 16 (independent review of this entry). So the statistics as they are normalised have an h of their own, made from the first one and from the table of the σ that the reference holds, both static: it is known when `apply` is called, with its `norm`, `ref` and `ref_batch_mean`. h\_{e,k} becomes 0 there wherever the row of the reference that divides the element lacks one of the σ of k: its own row with `norm="self"`, which is what the element alone gives; the one row of the batch with `ref_batch_mean`, which has every σ that one element has at least; the row of `ref` with `norm="ref"`. With `ref_batch_mean` or `ref`, an element can then have coefficients that it lacks alone with `norm="self"`, divided by the σ of the others. Below, h is that of the statistics as they are normalised; the means that make the reference take h before the normalisation.
  - A coefficient that an element does not have is NaN for that element in the full grid, and there only. A coefficient that no element has is left out, as in 1.0.0.
  - `to_vector` holds, family by family, every element in turn, the coefficients that the element has. Its length is Σ\_e n\_e, n\_e being the number of reals that h leaves to the element (with `norm="self"` and without `ref_batch_mean`, that of the element alone), and it holds no NaN. The vectors of two elements can have different lengths, so nothing gives them as the rows of one array: `keep_batch_dim` raises, as the oracle's does.
  - An element that has no coefficient of a whole family before the normalisation raises an error that names it, when the operator is built, as that element alone does (OP-3): it is then left out of the batch by the user. An element whose every pixel is missing is refused earlier, by `Data`, as today, and named. ESTEL warns once for the others, when the operator is built, with the number of coefficients that each element lacks before the normalisation.
- **Means over the batch,** `ref_batch_mean` (M-NORM), `mean_field` (M-SYN-LOSS) and every other: over the elements that have the coefficient, with equal weights,

```latex
\overline{C}_k = \frac{\sum_e h_{e,k}\, C_{e,k}}{\sum_e h_{e,k}}
```

  and `standardize="batch"` (M-STD, "Over the batch") likewise, every element having a mean: μ\_c = (1/Nb) Σ\_e ⟨x\_{e,c}⟩ and σ\_c² = (1/Nb) Σ\_e ⟨(x\_{e,c} − μ\_c)²⟩, each ⟨·⟩ over the valid pixels of its element. The weights are not the numbers of valid pixels: each element is one draw of the process, as with one mask, and the number of pixels behind a mean changes with the scale, so there is no one weight per element.
- **The spectrum** (M-PS-2D, M-PS-1D, M-PS-FREQ). The observed pixels are those of the element, O\_e = 1 − m\_e, in place of those valid in every batch element; N\_obs and the prefactor of `pbc_nan_mask`, N\_pix / Σ\_n M\_b\[n\] O\_e\[n\], are per element, and each map is filled with its own mean, as today. The estimator is one for the batch: `nan_mask` or `pbc_nan_mask` as soon as one element has a missing pixel. A complete element then has the values it has alone, with `fft` or `pbc_mask`, to rounding: over all the pixels, Σ\_n f\_{b,c₁}\[n\] f\_{b,c₂}\[n\] is the sum of `fft` over the modes (Parseval). A bin without an observed pixel in one element raises, as for that element alone, and names it.
- **Changes values?** No: data with one mask, or none, keep theirs. New data are accepted.

**The rule for a coefficient that some elements lack.** The other rule is to keep only what every element has: one rectangular vector per batch, and no table h. Measured on 30 December 2026 on batches of 8 random masks, the missing pixels being the lowest values of a field of spectrum f⁻³, with ESTEL on each element alone (default J and L, 3 draws; the entries of the full grids, 1,670 at 64 × 64 and 128 on 256 pixels without a mask):

| data | masks | an element alone | in every element | in one at least |
| --- | --- | --- | --- | --- |
| 64 × 64, periodic | 8 of 10 % | 927 | 713 | 1,019 |
| | 8 of 30 % | 536 | 363 | 750 |
| | 7 of 10 %, 1 of 70 % | 816 | 75 | 1,019 |
| 64 × 64, open | 8 of 10 % | 786 | 505 | 1,067 |
| | 7 of 10 %, 1 of 70 % | 677 | 67 | 1,067 |
| 256, open | 8 of 10 % | 95 | 79 | 117 |
| | 7 of 10 %, 1 of 70 % | 88 | 38 | 117 |

  Keeping what every element has would lose, in this table, 17 to 36 % of what an element has alone under eight masks of 10 %, and 57 to 91 % when one element of the eight is mostly missing. The statistics of an element would then depend on the others, against the batch independence and against the card's "Done when". What the rule taken costs: the table h, a vector whose length depends on the masks, and means over the batch that run over 1 to Nb elements from one coefficient to the next, so with uneven noise.

**Equal weights.** For white fields of N₁ and N₂ valid pixels, the variance of the mean with equal weights over that of the mean over the pooled pixels is (N₁ + N₂)² / (4 N₁ N₂): a standard deviation larger by 1, 6 and 25 % when the second element has ¾, ½ and ¼ of the pixels of the first (measured on 4,000 draws: 1, 6 and 25 %).

**What the engine computes.** One loop over the batch, with the weights of every element.

- **The plan** holds the plan of each element alone, `elements`, equal masks sharing one, and, for the batch, the means that one element has at least, each with the window and the number of pixels of every element, `(Nb, *level)` and `(Nb,)`. An element that lacks a mean has an empty window there and the denominator 1. The h before the normalisation is what these plans hold: their layouts. An operator built with masks per element applies to batches of the same masks only; with a shared mask the batch size stays free, and the plan, its key and the computation are those of before.
- **The shapes of the weights.** A mask broadcasts over the channels and the orientations: the valid pixels of the field and the reweighting maps 1/(1 − f) are `(Nb, 1, *level)`, with one more axis of length 1 per orientation axis; the distinct windows of a scale `(D, Nb, *level)`, two windows being the same when they are in every element; the denominators of the chunks `(Nb, n)`; the counts of the pairs of windows of the centring `(Nb, D, D)`.
- **Which coefficients.** The loop gives a rectangular buffer, `(Nb, n)`, of the coefficients that one element has at least; where h\_{e,k} = 0 the number is finite and means nothing. Each element then takes the coefficients of its own plan, and its statistics are held as those of an element alone: normalised, reduced, selected, saved and flattened element by element, then assembled. A coefficient that an element lacks is in none of its arrays, so nothing multiplies it by h, and no square root nor division reads a missing S2: that is the place of the `where` that a rectangular buffer would need before the root of σ, whose gradient at 0 is NaN. The NaN are written by `full_grid` alone.
- **The means over the batch** are taken on the rectangular buffer: Σ\_e over the elements that have the coefficient, the others set to 0 by a `where`, over their number. The reference of `ref_batch_mean` is read from this mean, S2 before its root, as from one map.
- **`norm="self"` and `norm="ref"`:** the reference of a batch with masks per element holds one row per element, each with its own table of the σ present. It normalises a batch of the same Nb, with masks or without; the statistics of complete data normalised by it have the coefficients of its rows. A reference of one row, or of Nb rows from data with one mask, normalises a batch with masks per element.
- **The spectrum.** The border masks M\_b, `(n_b, *spatial)`, once for the batch, none for `nan_mask`; O, `(Nb, 1, 1, *spatial)`; the prefactors, `(Nb, n_b)`; √W\_b, common.
- **`Data`:** `data.mask` is `(*spatial)` or `(Nb, *spatial)`; `data[b]` selects the masks with the maps, `None` when the elements selected are complete.
- **Not computed:** the vector of the synthesis loss, and the syntheses from such statistics, raise an error that names LF47.
- **Cost.** Measured on PyTorch, in float32, on the CPU of a laptop. The gradient of a loss on 4 maps of 128 × 128 pixels, one thread, CPU time, medians of 4 processes: 86 ms without a mask and 105 to 106 ms with one shared mask, as before LF54, and 120 ms with one mask per element. For 32 elements of 256 × 256 pixels (J = 6), each missing 10 %: the operator is built in 0.9 s in place of 0.1 s; its arrays take 95 MiB in place of 10, for 8 MiB of data; its plan keeps 178 MiB of host memory, the float64 maps of each element alone and those of the batch. What follows the loop runs element by element, on one thread, and weighs on small maps: at 64 × 64 pixels, without gradient, a call with its vector takes 1.3 to 2.1 times that with one shared mask for 16 to 160 masks, from one measurement to the next on a busy machine, and twice as long on one thread. The plan goes with its operator on PyTorch; on JAX the compiled loop keeps it, as every plan. On JAX what follows the loop is dispatched element by element, and its maps are compiled once per distinct set of coefficients: for 16 maps of 64 × 64 a call takes 0.24 s in place of 0.07 s once compiled, and the first call takes longer with the number of masks.

- **Checked by** the oracle's own tests (`tests/spec/test_mask_batch.py`): each element against the element alone, on 2D, 1D and HEALPix data, periodic and open, with two channels, reduced or not, spectra included (the oracle being written element by element, this checks how it assembles them); a shared mask bit for bit; an element that has S3 but not the S2 that divides it, under the three normalisations; and, as an independent check, `mean`, `var`, S1, S2, S3 and the `nan_mask` spectrum of a periodic batch of one channel written at once with the weights above, from the kernels alone. That last check leaves out S4, the low-pass scale, several channels and the normalisation. **The engine** (`tests/scattering/test_batch_masks.py`) against this oracle, to rounding, on the three geometries, with two channels, the spectra, the three normalisations, `ref_batch_mean` and `standardize="batch"`; its reductions, selections and files against each element alone; a shared mask bit for bit, whatever its form; and its gradients, to second order on both backends (`tests/differentiation/`).
- **Open.** Masks per channel (LF42) and tensor products. Syntheses with missing data (LF47) will need the loss over h: the target's coefficients are averaged over the elements that have them, and compared where the running fields have them too.

## 2. 1D

**Source:** STL-Dev `2D+1D` at `8f51143`, the only branch with 1D data. The 1D classes inherit almost everything from the 2D classes of that branch; this section only states what differs. Every entry of section 1 not mentioned below applies to 1D data with a single spatial axis: a pixel is n with 0 ≤ n < N, and every orientation axis has size L.

### 2.0 Data — M-DATA-1D

- **Shape.** Arrays are `(Nb, Nc, N)`. A 1D array is promoted to `(1, 1, N)`. A 2D array is read as the keyword `leading_axis` of `Data1D` says (LF55): with `"batch"` it is `(Nb, N)`, Nb maps of one channel, promoted to `(Nb, 1, N)`; with `"channel"` it is `(Nc, N)`, the Nc channels of one map, promoted to `(1, Nc, N)`. Without the keyword, a 2D array is promoted to `(1, Nc, N)`, its first axis read as channels, not as a batch, as in STL and in ESTEL 1.0.0, and ESTEL warns, naming the keyword and its two values. The keyword names the first axis of a 2D array only: with a 1D or a 3D array, whose axes need no name, it raises. The other geometries have no such keyword: there a single leading axis is the channels (M-DATA-2D, M-DATA-TENSORPROD, M-DATA-HEALPIX), without a warning, and a batch is given with both leading axes. **⚠ OP-29**
- **Size.** N must be divisible by 2^(J−1), and exceed 2^J with `pbc=True`, as in M-DATA-2D, for the same reasons (**⚠ OP-8**).
- **Default J.** J = ⌊log₂ N⌋ − 2, computed by the data class (`get_wavelet_op`), as in 2D. Only the 1D wavelet operator, called directly, requires J.
- **Periodicity and missing data.** As in M-DATA-2D. The missing-data mask is one 1D array of shape `(N,)`, shared by the batch, or one per batch element, `(Nb, N)` (M-MASK-BATCH; OP-26, closed).
- **Spectrum.** STL computes a 1D power spectrum by default (`compute_PS=True`, with its `CS_operator_1D_Kernel_Torch`). ESTEL 1.0.0 had none (reference, §9.1), and its 1D statistics were compared with STL's without it. Since LF10 ESTEL computes one by default, with the estimators of M-PS-2D (M-PS-1D); its values are not those of `2D+1D`, whose bins and non-periodic estimator are older.
- **Source:** `STL_1D_Kernel_Torch`, `get_wavelet_op` (inherited), `ST_Operator.apply`.

### 2.1 Wavelets — M-WAV-1D

**Filtering** is the correlation of M-CONV along the single axis (`conv1d`), with circular or replicate padding of ⌊K/2⌋ pixels on each side; a complex kernel on real data is two real correlations.

**In Fourier space**, on a grid of N = 256 points (a constant, independent of the data size), with integer frequencies ω ∈ {−N/2, …, N/2 − 1} and centre ξ₀ = N/2:

```latex
\hat\psi(\omega) = \exp\Big(-\frac{r^2}{1 - r^2}\Big) \ \text{if } r < 1, \qquad \hat\psi(\omega) = 0 \ \text{otherwise}, \qquad r = \frac{\lvert \omega - \xi_0 \rvert}{\xi_0}
```

- **Differences with M-WAV-2D.** No width factor (c = 1 instead of 2.5), no angular part, no normalisation (neither by the maximum nor by c_L/c_4).
- **Position of the bump.** ξ₀ = N/2 is the Nyquist frequency. The bump's support, 0 < ω < N, meets the grid only for 1 ≤ ω ≤ N/2 − 1: the filter is the lower half of a bump whose maximum, at Nyquist, is not on the grid. It vanishes at negative frequencies, so it is analytic. **⚠ OP-28**
- **In pixel space:** as in M-WAV-2D, a single kernel of K = 5 taps: inverse FFT, centred (`fftshift`), cropped to the central K taps, mean subtracted, not renormalised (**⚠ OP-10**), cast to complex. As in 2D, STL builds it at torch's default dtype (**⚠ OP-31**). The bank is computed for J scales, but only j = 0 is used; coarser scales come from downsampling, as in 2D.
- **Orientations.** L = 1 by default; L ∈ {1, 2}. With L = 2 the second filter is the conjugate of the first, ψ₁ = conj(ψ₀), which covers the negative frequencies; tensor products use L = 2 for their 1D blocks. On real data W₁x = conj(W₀x), so the L = 2 statistics are redundant there: an operator built with L = 2 on 1D data warns, and `iso` and `angular_fourier` give the statistics of L = 1 (M-RED-CONJUGATION, §1.20, since LF32; OP-40). With L = 1 they change nothing, and OP-5 does not arise.
- **Morlet.** Also available in the 1D class; not transferred (**⚠ OP-24**).
- **Source:** `WaveletOperator1Dkernel_torch.bump_steerable_1d`, `bump_steerable_bank`, `_build_wavelet_kernel_from_ifft_crop`, `__init__`; `_conv_circular` (inherited).
- **Oracle:** `spec_wavelets_1d(L, K)`. **Tests:** kernel values against STL, for L = 1 and L = 2.

### 2.2 Downsampling

#### M-SMOOTH-1D — Smoothing kernel

The 1D smoothing kernel, the anti-aliasing filter applied before each downsampling, is the third row of the 2D table of M-SMOOTH-2D divided by its sum (0.49241182), the correctly rounded sum of the row (`math.fsum`; OP-12):

```text
s = [-0.04879268, 0.05638086, 0.49241182, 0.49241182, 0.05638086, -0.04879268]
```

It sums to 1 exactly. The 2D smoothing kernel of M-SMOOTH-2D is s ⊗ s to 2e-8 relative, the precision of STL's literals (for example 0.49241182² = 0.2424694; OP-59). The code doubts this choice in a `TODO`; this shows that s is the 1D factor of the 2D kernel, up to that precision.

**Downsampling** with this kernel:

- **Without a mask:** M-DOWN along one axis: padding 2 before and 3 after (**⚠ OP-2**), stride 2.
- **With a mask:** in 1.0.0, M-DOWN-MASK along one axis, with the threshold **τ = 0.5** in 1D (`downsample_nan_weight_threshold=0.5`), instead of 0.33 in 2D (**⚠ OP-12**). Since LF52, M-DOWN-MASK-LINEAR (§1.18), with τ = 0.33 as in 2D; a 1D block of a tensor product keeps M-DOWN-MASK and τ = 0.5 (M-MASK-TENSORPROD).
- `sigma_smooth` has no effect, as in 2D (**⚠ OP-25**).
- **Source:** `WaveletOperator1Dkernel_torch._get_smooth_kernel`, `__init__`; `_downsample_tensor`, `downsample` (inherited).

### 2.3 Masks, borders, moments and first layer

M-MASK, M-BORDER, M-MEAN, M-MOM and M-W1 apply unchanged, with E the support of K = 5 taps and one axis: the fully flexible border widths use ⌊K/2⌋ = 2, and the border is cropped at both ends of the axis.

- **Source:** `_build_reweighting_maps_and_scattering_layer_masks`, `_get_crop_border_size_fully_flexible`, `_crop`, `mean`, `cov` (inherited, written for any number of axes).

### 2.4 Scattering statistics, normalisation and reductions

M-S1 to M-S4, M-CHAN, M-NORM, M-RED-ISO, M-RED-ANG, M-RED-SCALE, M-FLAT and M-LOWPASS apply unchanged, with ℓ ∈ {0, …, L − 1}, but `iso` and `angular_fourier`, which keep ℓ = 0 alone since LF32 (M-RED-CONJUGATION, §1.20, "1D data"). The full-grid shapes are S1 and S2 `(Nb, Nc, Nc, J+1, L)`, S3 `(Nb, Nc, Nc, J+1, J+1, L, L)` and S4 `(Nb, Nc, Nc, J+1, J+1, J+1, L, L, L)`, J without the low-pass scale, as in STL; with the default L = 1, every orientation axis has size 1. With the spectrum (M-PS-1D), the normalisation has the PS term of M-NORM, and the vectors end with PS (M-FLAT), as in 2D; without it they have neither.

**Canonical set in 1D.** M-CANON (§1.16) applies. With L = 1, only the order (c₂, c₁) of a cross S4 at j₁ = j₂ is left out. With L = 2, ℓ = 1 is the conjugate filter (M-WAV-1D): every wavelet scale keeps ℓ = 0 alone, in every family, and the full grid rebuilds ℓ = 1, as the conjugate for the last filter and as a copy for a first filter. The canonical set, and the vector of `to_vector`, are then those of L = 1, with its values.

**Reductions in 1D.** `iso`, `angular_fourier` and `scale_cosine` apply to 1D statistics as to 2D ones. With L = 1, `iso` and `angular_fourier` change no value. With L = 2, ℓ = 1 is the conjugate filter, not a rotation: since LF32 both give the statistics of L = 1 (M-RED-CONJUGATION, §1.20, "1D data"), where `iso` of 1.0.0 averaged a coefficient with the one built on the conjugate filter, whose meaning was not established. **⚠ OP-40** (closed) `scale_cosine` requires `iso` first, in 1D as in 2D.

- **Source:** `ST_Operator._compute_ST_loop`, `_finalize_compute`; `ST_Statistics` (`2D+1D`).

### 2.5 Defaults — M-DEF-1D

| Parameter | Default |
| --- | --- |
| J | ⌊log₂ N⌋ − 2 (can violate the size constraint, OP-8) |
| L | 1 (2 for the 1D blocks of tensor products) |
| K (kernel size) | 5 |
| Wavelet type | bump-steerable |
| τ (NaN threshold) | 0.5 in STL and in ESTEL 1.0.0; 0.33 since LF52, as in 2D (M-DOWN-MASK-LINEAR); a 1D block of a tensor product keeps 0.5 (M-MASK-TENSORPROD) |
| Border method | fully flexible |
| `compute_PS` | True (M-PS-1D), as in STL; unavailable for 1D data in ESTEL 1.0.0 |
| `norm`, `ref_batch_mean`, `standardize` | as in M-DEF: `standardize` False in STL, True in ESTEL (OP-120) |
| Other parameters | as in M-DEF |

### 2.6 Open points found in the 1D code

The rule of §1.11 applies. OP-2, OP-8, OP-10, OP-12, OP-24, OP-25 and OP-26 also concern 1D data, as noted above.

| # | Point | Proposal | Status |
| --- | --- | --- | --- |
| OP-28 | The 1D wavelet is centred on the Nyquist frequency, so only the lower half of its bump exists on the grid; it has no width factor and no normalisation, unlike the 2D wavelet | reproduce; examine with the wavelet optimisation (LF22). The 1D wavelet is the upper half of a two-channel bank whose lower half is the smoothing kernel: their per-level energy partition is within 0.1 of 1 up to 3π/4 (OP-32) | reproduced |
| OP-29 | A 2D array given as 1D data is read as `(Nc, N)`, not `(Nb, N)` | reproduce, document. Since LF55, the keyword `leading_axis` of `Data1D` names the axis, `"batch"` or `"channel"`; without it the array is still read as `(Nc, N)`, with a warning (M-DATA-1D, "Shape") | reproduced |
| OP-40 | With L = 2 in 1D, `iso` averages a coefficient with its counterpart on the conjugate filter; the meaning is not established | closed by LF32: `iso` and `angular_fourier` with L = 2 give the statistics of L = 1 (M-RED-CONJUGATION, §1.20, "1D data") | differs |

### 2.7 Power spectrum — M-PS-1D

**Status:** defined by ESTEL (LF10), so this entry has no STL source; ESTEL computes it since LF10's engine for 1D data. Tensor products are M-PS-TENSORPROD (§3.13). Decided on 25 November 2026: the four estimators of M-PS-2D generalised directly, `compute_PS` True by default. Proposed in rows of `docs/register/decisions.md` of 23 December 2026, under the maintainer's mandate of that day, to be confirmed: N\_max, the band and the bins read on the one axis; the border from the 1D kernel of the bin; no low-pass bin. No value of 1.0.0 changes: 1D data had no spectrum there.

**Definition.** M-PS-2D (§1.9) with one axis. Every sentence of M-PS-2D that this entry does not restate holds as written, with the axis of size N in place of the two axes.

**Since LF49**, ESTEL evaluates the windows at the physical frequency |k₁| / N of each mode (M-PS-FREQ, §1.19, "1D data"), which on an odd N replaces the frequency k / (N − 1) of this section; the rest of the section holds. On an even N the two are the same number.

- **Fourier modes and radial frequencies.** A mode is the integer k₁ ∈ {−⌊N/2⌋, …, ⌈N/2⌉ − 1}; its radial frequency is k = |k₁|, an integer from 0 to N\_max = ⌊N/2⌋. No mode is dropped and nothing is rounded. A frequency k is k / (2 N\_max) cycles per pixel, as in M-PS-2D; on an odd N this unit reads k / (N − 1) (LF61), which M-PS-FREQ replaces by the exact k / N (§1.19).
- **Range.** The J of the operator, given or by default (⌊log₂ N⌋ − 2, M-DEF-1D, equal to ⌊log₂ N\_max⌋ − 1), sets the band as in M-PS-2D, with the same formulas: k\_min = N\_max / (√2 · 2^(J − 1)) and k\_max = N\_max / (√2 · 2^(J\_min)), that is ξ₀ / 2^(J − 1) to ξ₀ / 2^(J\_min) cycles per pixel with ξ₀ = 1/(2√2). J\_min = 0 by default, and 0 ≤ J\_min ≤ J − 2 (OP-93). The 2D band is tied to the centre ξ₀ of the 2D wavelets; the 1D wavelet is designed on the Nyquist frequency (M-WAV-1D, OP-28), but its kernel of 5 taps responds most at 0.3456 cycles per pixel ("Measured"), within 2.2 % of ξ₀: the coupling of M-PS-2D, "Range", holds for 1D data with the same constant.
- **Number of bins, windows.** n\_b = max(4, round(3 (J − 1 − J\_min))) by default; the edges, the centres c\_b, the width Δ and the log-Gaussian windows W\_b(k) of M-PS-2D, at the integers k = 1 … N\_max, W\_b(0) = 0.
- **Bin normalisation.** Z\_b = Σ\_k N\_k W\_b(k), with N\_k the number of modes of radial frequency k: 1 for k = 0, 1 for the Nyquist mode k = N/2 of an even N, 2 otherwise.
- **Estimators.** The orthonormal 1D FFT, x̂ = FFT(x) / √N; N\_pix = N. `fft`: P(k) = (1/N\_k) Σ\_{|k₁| = k} Re(x̂\_{c₁}(k₁) conj(x̂\_{c₂}(k₁))) and PS\_b = Σ\_k N\_k W\_b(k) P(k) / Z\_b. The band maps f\_b = FFT⁻¹(x̂(k₁) √W\_b(|k₁|)), computed given the size N, so that a band map has the size of its data. `pbc_mask`, `nan_mask` and `pbc_nan_mask`: the formulas of M-PS-2D with the sums over the N pixels, the hard mask M\_b\[n\] = 1 if β\_b ≤ n < N − β\_b and 0 otherwise, and the observed pixels O of the one mask of the data (M-DATA-1D).
- **The border** β\_b is the radius that holds 60 % of the energy of g\_b, the kernel of bin b in pixel space, as in M-PS-2D. In one dimension the kernel is the inverse discrete Fourier transform of the window on a periodic axis of 2 N\_max pixels, a cosine sum where M-PS-2D has a Hankel transform:

```latex
g_b(\rho) = \frac{1}{2 N_{\max}} \sum_{k=0}^{N_{\max}} \nu_k\, W_b(k) \cos\Big(\frac{\pi \rho k}{N_{\max}}\Big), \qquad
Q_b(\rho) = \int_0^\rho 2\, g_b(\rho')^2\, d\rho'
```

  with ν\_k = 1 for k = 0 and k = N\_max, 2 otherwise, at the integer radii ρ = 0 … N\_max. Q\_b is the cumulative trapezoidal rule on those radii, Q\_b(0) = 0; β\_b is the smallest ρ with Q\_b(ρ) ≥ 0.60 Q\_b(N\_max), and 0 when Q\_b(N\_max) = 0. The weight 2 of Q\_b is the measure of the two points at distance ρ, where M-PS-2D has the circle 2πρ. Nothing is approximated: g\_b is the kernel of W\_b on an axis of even N, and Q\_b(N\_max) is its whole energy on the periodic axis, Σ\_n g\_b\[n\]², so that the fraction is of the total; in M-PS-2D it is of the energy within ρ ≤ N\_max (OP-96). The window is W\_b, where the band maps carry √W\_b, as in M-PS-2D (OP-96, kept). On an odd N the border is that of a side N − 1, as in M-PS-2D (LF61).
- **An empty border.** A bin with 2 β\_b ≥ N has nothing to average: `pbc_mask` and `pbc_nan_mask` raise at construction, as in M-PS-2D. No such bin was found on a 1D axis ("Measured"): the rule is kept for the bins it may meet.
- **Choice of estimator, channel pairs, layout.** The table of M-PS-2D; the shape (Nb, Nc, Nc, n\_b) and the pairs of M-PS-2D.
- **No low-pass bin.** 1D data alone have the n\_b bins above, as 2D data: the low-pass bin of M-PS-TENSORPROD exists only in a product of two blocks or more.
- **In the scattering operator.** As M-PS-2D: the spectrum of the field after the standardisation, its normalisation σᴾˢ (M-NORM), the reductions that leave it as it is, its place after S4 in the flattened vectors (M-FLAT), and the options `n_bins`, `Jmin` and `spectrum_method` of `STOperator`. `compute_PS` is True by default on 1D data (decision of 25 November 2026). As on 2D data, an operator whose J is below 2 + J\_min then raises a clear error that says to pass `compute_PS=False` or to use longer data (OP-93): by default, 1D data of fewer than 16 pixels (J = 1).
- **Changes values?** No value of 1.0.0: its 1D statistics had no spectrum, and `compute_PS=True` raised. The statistics of 1D data computed by default gain the family `PS`. Three cases that 1.0.0 computed without a spectrum now raise by default, as 2D data do, with a message that says to pass `compute_PS=False`: data of 8 to 15 pixels, whose default J is 1; J = 1 given, whatever the size, which every odd size needs (OP-8, OP-97); and non-periodic data with so many missing pixels that a bin has no observed pixel inside its border (`pbc_nan_mask`). To confirm with the decision of 25 November 2026.
- **Measured** on 23 December 2026, in float64, with the oracle's kernels and windows. The modulus of the Fourier transform of the 1D kernel of 5 taps (M-WAV-1D, L = 1) peaks at 0.3456 cycles per pixel, with its half-power band from 0.233 to 0.456; the four 2D kernels (L = 4) peak at 0.350 to 0.351 (along the axes) and 0.3466. The borders at the default J: \[3, 3, 3, 2\] at N = 16, \[5, 4, 3, 3, 2, 2\] at N = 32, \[9, 7, 6, 5, 4, 3, 3, 2, 2\] at N = 64, where M-PS-2D gives \[4, 3, 3, 3\], \[5, 4, 3, 3, 2, 3\] and \[10, 8, 6, 5, 4, 3, 3, 2, 3\] on the square images of the same side. In 147 configurations (nine sizes N from 16 to 512, every J from 2 to ⌊log₂ N⌋ and every J\_min), no Q\_b(ρ) / Q\_b(N\_max) comes closer to 0.60 than 1.7·10⁻⁴, and the largest border is 0.875 N\_max. No border covers its axis: on an odd N none can (β\_b ≤ N\_max < N/2), and none does in 1,140 configurations (N = 8, 9, 12, 16, 17, 24, 32, 33, 48 and 64, every J from 2 to ⌊log₂ N⌋ + 1 and every J\_min, with 1, 2, 3, 4, 6, 8, 12, 20, 30 and 40 bins), where the largest is 0.875 N\_max again (N = 16, J = 4, 12 bins). A plain Riemann sum over the radial frequencies, the literal 1D form of the sum of M-PS-2D (ν\_k = 2 for every k), gives the same borders in 111 of them and a border of 1 in place of 2 for the last bin in the other 36; it counts the frequencies 0 and N\_max twice, which matters for a window that holds the zero frequency (M-PS-TENSORPROD). At N = 32 a bin holds the equivalent of 5.3 to 15.9 modes, (Σ\_k N\_k W\_b)² / Σ\_k N\_k W\_b², where a 32 × 32 image has 63 to 553; two neighbouring bins overlap by 0.77 to 0.78 (the normalised scalar product of their windows over the modes), as in 2D (0.77 to 0.80).
- **Oracle:** `spec_spectra_1d`, `spec_spectrum_bins_1d`, `spec_borders_1d`; since LF49 `spec_apply` takes the spectrum of 1D data from `spec_spectra_frequency_1d` (M-PS-FREQ), equal to `spec_spectra_1d` to rounding on an even N. **Checked:** the four estimators of ESTEL equal `spec_spectra_frequency_1d` on 16 to 64 pixels, periodic or not, with and without missing pixels, and on 17 and 33 pixels through the bricks of the spectrum, `STOperator` taking even sizes only with the spectrum (OP-97), in float64 and float32; the borders are equal; the derivatives are checked to second order on PyTorch and JAX.
- **Open.** The spectral coverage chosen from the data rather than tied to J (the "To decide" of LF10's registered text): the number and the width of the bins of a short axis, where the lowest bins hold about 5 modes each; kept as in M-PS-2D here, so that 1D and 2D spectra share one rule. The non-periodic estimator and its border are redesigned with LF7 and LF88, in every geometry.

## 3. Tensor products

**Status:** checked against STL's code, entry by entry, and numerically in the parity container where an entry says so (task T3.0, 17 November 2026). Checked numerically by the oracle `estel._spec`, which agrees with STL's parity fixtures to the parity tolerance (tasks T3.3 and T3.4). ESTEL's operator, and its tests against the oracle and the fixtures, come with T3.2.

**Source:** STL-Dev `2D+1D` at `8f51143`: `Tensor_Product_Kernel_Torch.py`, `ST_Operator_Tensor_Product.py`, `ST_Statistics.py`, and what they call in `ST_Operator.py` (`apply`, `_finalize_compute`) and in the block operators (`STL_2D_Kernel_Torch.py`, `STL_1D_Kernel_Torch.py`). Entries of sections 1 and 2 not mentioned here apply block by block.

**Numerical checks.** They ran in the parity container (environment `2d1d`, PyTorch 2.15.0, float64), with `compute_PS=False`. The reference is an evaluation of the formulas of this section written apart from STL's loop: it takes from STL only the kernels of the block operators and their convolution and downsampling along one block, brings a field to its level in every block first, then applies the block convolutions. It is compared with the statistics of `ST_Operator_TensorProd`, without normalisation, on seven cases, with two maps of two channels unless said:

| Case | Blocks | Sizes | Periodic | J |
| --- | --- | --- | --- | --- |
| A | 2D, 1D | 16 × 16, 16 | yes, yes | (2, 2) |
| B | 2D, 1D | 16 × 16, 16 | no, no | (2, 2) |
| C | 2D, 1D | 16 × 16, 8 | yes, no | default: (2, 1) |
| D | 2D, 1D, 1D | 16 × 16, 8, 16 | no, yes, no | default: (2, 1, 2) |
| E | 1D, 2D | 16, 16 × 16 | no, yes | (2, 2) |
| F | 2D, 1D | 16 × 16, 12 | yes, yes | (2, 3): no low-pass filter in block 1 |
| G | 2D, 1D | 32 × 16, 32 | no, no | (3, 3); one map, one channel |

In the seven cases, S1, S2, S3 and S4 have their NaN at the same entries as the reference, and differ from it by at most 1.2e-15 of the largest coefficient of the family. "Checked" below names what a check adds to this comparison.

### 3.0 Notation — M-NOT-TENSORPROD

- **Blocks.** A tensor-product field has B blocks, a = 0 … B−1. Block a is a Cartesian geometry of section 1 (2D) or 2 (1D), with its own sizes N⁽ᵃ⁾, periodicity `pbc[a]`, number of scales J\_a and number of orientations L\_a. L = L₀ ⋯ L\_{B−1} is the number of product orientations.
- **Multi-indices.** A scale is j = (j₀, …, j\_{B−1}), an orientation ℓ = (ℓ₀, …, ℓ\_{B−1}), a level d = (d₀, …, d\_{B−1}). x⁽ᵈ⁾ is the field downsampled d\_a times along block a, by M-DOWN along the axes of that block (M-SMOOTH-2D or M-SMOOTH-1D); the downsamplings of different blocks act on different axes and commute; with a mask their thresholds do not, and the order is that of M-MASK-TENSORPROD.
- **Level of a scale.** The level of scale j is the multi-index d: d\_a = j\_a downsamplings along block a for a wavelet, J\_a − 1 for the low-pass filter of block a since LF6 (M-LOWPASS; J\_a in 1.0.0, M-LP).
- **Partial order.** j ≤ j′ means j\_a ≤ j′\_a for every block a. It is a partial order: two scales may be incomparable (M-IDX-TENSORPROD).
- **Block convolution.** ⋆\_a is the filtering of M-CONV or of §2.1 along the axes of block a only, with the padding of that block (circular if `pbc[a]`, replicate otherwise).

### 3.1 Data — M-DATA-TENSORPROD

- **Shape.** Arrays are `(Nb, Nc, *N⁽⁰⁾, …, *N⁽ᴮ⁻¹⁾)`: the spatial axes of the blocks, in block order, with no axis between them. An array with the spatial axes only is promoted to `(1, 1, …)`, one with a single leading axis to `(1, Nc, …)`. Data must be real.
- **Structure.** The list of block geometries is part of the data: for example `[2D, 1D]` for space and time, `[2D, 1D, 1D]` for space, depth and time. STL accepts any list of 2D and 1D blocks, in any order: `[1D, 2D]`, `[1D, 1D]`, `[2D, 2D]` and a single block also run. **⚠ OP-82**
- **Size.** Each size of block a must be divisible by 2^(J\_a−1), as in M-DATA-2D, block by block. ESTEL checks it when the operator is built, with the bound of M-DATA-2D, "Size", on a periodic block (**⚠ OP-8**).
- **J and L.** Lists with one entry per block; an entry `None`, or no list at all, gives the default of the block. **⚠ OP-83**
- **Default J.** J\_a = ⌊log₂ min N⁽ᵃ⁾⌋ − 2, for each block. A short block gets few scales: 8 time steps give J = 1.
- **Default L.** The default of each block's geometry: 4 for a 2D block; **2 for a 1D block**, not 1 as for 1D data alone (M-WAV-1D). A 1D block accepts L = 1 or 2, as in section 2. Since LF63, when every block is 1D the first has L = 1 by default, and a 2D block after the first has 2 L\_a orientations, over \[0, 2π) (M-ORIENT-TENSORPROD, §3.12); what follows in this section for STL keeps L = 2 and L\_a.
- **Periodicity.** One boolean per block. Without it, the first convolution fails (**⚠ OP-4**).
- **Missing data.** One map on the product grid, given as `mask` (a boolean array of the spatial shape, or a list with one entry per block) or read from the NaN of a single map (M-MASK-TENSORPROD). STL does not support them: an operator built from data that hold a NaN, or with a mask, fails at construction, the operator of the first block raising a `NotImplementedError` whose message asks for a 2D mask; the `NotImplementedError` written in the covariance of the tensor-product operator is never reached. **⚠ OP-41** An operator built from data without NaN and applied to data that hold one raises nothing: every statistic is NaN. **⚠ OP-80**
- **Checked:** the default J of a 1D block is 1, 1, 2, 2, 3, 4 for N = 8, 12, 16, 31, 32, 64, and that of a 32 × 8 block is 1; the defaults of a 32 × 32 × 8 field are J = (3, 1) and L = (4, 2), and L = 1 for 1D data alone; arrays of shape (16, 16, 16) and (3, 16, 16, 16) give statistics with (Nb, Nc) = (1, 1) and (1, 3); a size 12 with J = 3 runs and a size 10 fails in the downsampling (`ValueError`); the three cases of missing data behave as written (0 finite value out of 33,938 in the third).
- **Source:** `STL_TensorProd_Kernel_Torch`, `get_wavelet_op`; `Wavelet_Operator_TensorProd_Kernel_Torch.__init__`; `ST_Operator.apply`.

### 3.2 First layer — M-W1-TENSORPROD

The wavelet of scale j and orientation ℓ is the product of the block wavelets. It is applied block after block, in block order, on the field brought to level d = j:

```latex
W_{j,\ell}\, x_c = \psi^{(B-1)}_{\ell_{B-1}} \star_{B-1} \Big( \cdots \big( \psi^{(0)}_{\ell_0} \star_0 x_c^{(d)} \big) \cdots \Big), \qquad U_{j,\ell}\, x_c = \lvert W_{j,\ell}\, x_c \rvert
```

- **Block wavelets.** The kernels of the blocks are those of sections 1 and 2: one kernel of K = 5 taps per axis and per block, the same at every level (M-WAV-2D; M-WAV-1D with L = 2).
- **One modulus, after all the blocks.** The intermediate results are complex: the second and later block convolutions filter a complex array with a complex kernel, which STL does in one complex convolution. In ESTEL this is four real convolutions (reference, §3.1, rule 6); complex-to-complex convolutions, tried with T3.5, gained less (transfer document, Part III, §19.14).
- **Orientation axes.** One per block, placed in block order in front of the spatial axes: `(Nb, Nc, L₀, …, L_{B−1}, spatial axes)`.
- **Why L = 2 in 1D blocks.** The product of analytic wavelets covers one sign combination of the block frequencies. With L\_a = 2 in a 1D block, its conjugate filter gives the other sign, so the products cover every combination that differs for a real field. This holds with exactly one 2D block; M-ORIENT-TENSORPROD (§3.12) gives the rule for any product.
- **How STL reaches it.** STL does not bring the field to level d = j first. It filters along block 0 a field at level d₀ = j₀ in block 0 and at level 0 in the other blocks, downsamples the complex result along block 1 to level d₁ = j₁ (M-DOWN, on the real and the imaginary parts), filters along block 1, and so on: the result of the blocks 0 … a is kept and serves every scale that starts with (j₀, …, j\_a). A downsampling along a block and a filtering along another act on different axes and commute exactly, with circular and with replicate padding: STL's values are those of the formula up to rounding. With a mask, the values are defined by this order (M-MASK-TENSORPROD).
- **Order of the blocks.** Convolutions along different axes commute exactly in theory; in floating point their order changes the rounding. STL's order is block 0 first. ESTEL's dispatch along axes is compared with STL's values at the parity tolerance in T3.2.
- **Checked:** the kernels of the blocks of a `[2D, 1D]` operator are bit for bit those of the 2D operator and of the 1D operator with L = 2, whose second kernel is the conjugate of the first. The comparison of the seven cases, in which the reference follows the formula and STL its own order, bounds the effect of the order of the operations by 1.2e-15. With the blocks exchanged (`[2D, 1D]` on a field, `[1D, 2D]` on the same field with its axes permuted; periodic and not), S1 to S4 agree to 1.0e-15 and are not bit for bit equal.
- **Source:** `Wavelet_Operator_TensorProd_Kernel_Torch.apply`, `downsample`; `ST_Operator_TensorProd._compute_ST_loop` (`l_data_multi_res`, `data_l1`).

### 3.3 Low-pass filter — M-LP

In STL, with `lowpass="ST"` (its default), each block may contribute a low-pass filter φ⁽ᵃ⁾\_J besides its wavelets.

- **Since LF6,** M-LOWPASS (§1.15) defines the low-pass filter of tensor products, and this entry describes that of 1.0.0. Every block has its low-pass filter, whatever its sizes (OP-34), at level J\_a − 1 instead of J\_a; it enters S3 and S4 (OP-43), and has a crop of its own along a non-periodic block (OP-81). What stays as written below: the index J\_a and its one orientation, S1 and S2 at the mixed scales and at the scale with the low-pass filter in every block, with X at the level (J₀ − 1, …, J\_{B−1} − 1).
- **No `lowpass` in ESTEL** (decided, 19 December 2026). `STOperatorTensorProd` has no `lowpass` argument, as `STOperator`: every block always has its low-pass filter, as with STL's `"ST"`, and an operator built with `lowpass`, whatever its value, raises a `TypeError` that names this decision (`docs/register/decisions.md`). The spectrum of a product has a low-pass bin in every block, with no argument either (M-PS-TENSORPROD, LF10).
- **Index.** The low-pass filter of block a is the scale j\_a = J\_a, after its wavelets j\_a = 0 … J\_a − 1. It has one orientation, stored at index 0; the other orientation entries are NaN.
- **Realisation.** The cascade of the smoothing kernels: the field at level d\_a = J\_a along block a, with no further computation; with a mask, each step of the cascade is a step of M-DOWN-MASK (M-MASK-TENSORPROD). In a scale that mixes it with wavelets of earlier blocks, it is the complex result of these blocks that is downsampled to level d\_a = J\_a (M-W1-TENSORPROD).
- **Existence.** Block a has a low-pass filter only if each of its sizes is divisible by 2^(J\_a), one more downsampling than its wavelets need. Otherwise STL warns (`UserWarning`) and gives the block no low-pass filter; there is then no scale with the low-pass filter in every block. **⚠ OP-34**
- **Mixed scales.** A scale with the low-pass filter in some blocks and a wavelet in at least one other is a zero-mean filter on a periodic domain, because of its wavelet factor. S1 and S2 are computed as for the wavelets, without centring; since LF33, S2 is corrected where the plan cannot prove a zero mean (M-COV).
- **The scale with the low-pass filter in every block** is the only filter without zero mean. With X the field at level d = (J₀, …, J\_{B−1}):

```latex
S_1 = \big\langle \lvert X - \langle X \rangle \rvert \big\rangle, \qquad S_2 = \big\langle \lvert X - \langle X \rangle \rvert^2 \big\rangle
```

  S2 is then the variance of the coarse-grained field. This is the only centred covariance of STL. ⟨·⟩ runs over every pixel of X, periodic or not (M-BORDER-TENSORPROD); with a mask, over its valid pixels (M-MASK-TENSORPROD). Since LF33, X is centred first only where the plan cannot prove its mean zero, and S2 is then corrected for its residual mean (M-COV). **⚠ OP-42**
- **Cross-channel terms.** As M-S1 and M-S2, on the filtered field of the scale; for the scale with the low-pass filter in every block, on X − ⟨X⟩.
- **No low-pass term in S3 and S4.** They are expected to nearly vanish when their last filter contains a low-pass filter, and are not computed. Since j₁ ≤ j₂ ≤ j₃ componentwise and the low-pass filter is the coarsest scale of its block, this removes every S3 and S4 that involves a low-pass filter. The wavelet scales are computed as without low-pass filters. **⚠ OP-43**
- **Other values of `lowpass`.** In STL, `"PS"` adds a low-pass bin to the power spectrum, `("ST", "PS")` both, `None` neither; `True` and `False` are read as `"ST"` and `None`, and any other value raises a `ValueError`. ESTEL 1.0.0 took `"ST"` or `None`; ESTEL takes none of them since 19 December 2026 (above).
- **Checked:** in the cases with a low-pass filter in every block, S2 of the last scale equals the variance of X over all its pixels, computed apart, to 8.4e-16; S1 at a low-pass scale holds one value at orientation 0 of that block and NaN at the others. The mean of a mixed scale, relative to the mean of its modulus, is below 8.1e-17 when every block is periodic (A, F) and reaches 2 to 7 % when one is not (B, C, D, E, G). Case F: a size 12 with J = 3 gives the warning, the flags (yes, no), S1 of shape `(…, 3, 3, 4, 2)` and no centred scale. In STL, with `lowpass=None`, S1 and S2 are bit for bit the wavelet scales of the `"ST"` run, and S3 and S4 are bit for bit the same; `True`, `False`, `"PS"` and `("ST", "PS")` give the flags and the shapes of `"ST"`, `None`, `None` and `"ST"`.
- **Source:** `ST_Operator_TensorProd.__init__`, `_scales_S1_S2`, `_compute_ST_loop`; `Wavelet_Operator_TensorProd_Kernel_Torch.lowpass`, `lowpass_dg`.

### 3.4 Index sets — M-IDX-TENSORPROD

- **Wavelet scales:** 𝒥\_w = {j : 0 ≤ j\_a ≤ J\_a − 1 for every a}, J₀ ⋯ J\_{B−1} scales.
- **All scales:** 𝒥 = {j : 0 ≤ j\_a ≤ J′\_a − 1}, with J′\_a = J\_a + 1 if block a has a low-pass filter, J\_a otherwise.
- **S1 and S2:** every j ∈ 𝒥.
- **S3:** j₃ ∈ 𝒥 and j₂ ≤ j₃ (componentwise, equality included); j₃ ∈ 𝒥\_w in 1.0.0 (M-LP).
- **S4:** j₃ ∈ 𝒥 and j₁ ≤ j₂ ≤ j₃; j₃ ∈ 𝒥\_w in 1.0.0.

**The partial order, written out.**

- **Definition.** For two scales, j ≤ j′ if and only if j\_a ≤ j′\_a in every block a: j′ is at least as coarse as j in every block. The relation is reflexive, antisymmetric and transitive.
- **Not total.** With two blocks or more, some scales are incomparable: neither (0, 1) ≤ (1, 0) nor (1, 0) ≤ (0, 1). In space and time, (0, 1) is finer in space and coarser in time than (1, 0): there is no S3 between these two scales, in either direction, and no S4 that holds both.
- **A product of block index sets.** (j₂, j₃) is a pair of S3 if and only if j₂,ₐ ≤ j₃,ₐ in every block, and (j₁, j₂, j₃) a triple of S4 if and only if j₁,ₐ ≤ j₂,ₐ ≤ j₃,ₐ in every block. The index set of a tensor product is therefore the Cartesian product of the index sets of its blocks (sections 1 and 2, with their low-pass scale when the blocks have one), for S3 and for S4.
- **Sizes.** S3 has ∏ₐ J′\_a (J′\_a + 1) / 2 pairs of scales, out of (∏ₐ J′\_a)²; S4 has ∏ₐ J′\_a (J′\_a + 1)(J′\_a + 2) / 6 triples, out of (∏ₐ J′\_a)³. For the wavelet scales alone of J = (2, 2): 4 scales, 9 pairs out of 16, 16 triples out of 64. The pairs with j₃ = (1, 1) are the four j₂; with j₃ = (0, 1), j₂ ∈ {(0, 0), (0, 1)}; with j₃ = (1, 0), j₂ ∈ {(0, 0), (1, 0)}; with j₃ = (0, 0), j₂ = (0, 0).
- **Low-pass scales.** The low-pass scale of a block is above each of its wavelet scales, and, since LF6, enters the pairs and the triples as they do (M-LOWPASS); in 1.0.0 it entered none (M-LP).
- **Enumeration.** The loops enumerate each set in lexicographic order, the last block varying fastest. Lexicographic order extends the partial order: j ≤ j′ implies that j comes first, so every j₂ ≤ j₃ has been met when j₃ is reached. The order has no effect on the values.
- **Storage.** The full-grid tensors have one scale axis per block and per filter (M-S-TENSORPROD); the entries outside the sets are NaN.
- **One block.** For B = 1 this is the index set of sections 1 and 2, their low-pass scale included (M-LOWPASS, M-LP; OP-82).
- **Checked:** the finite entries of S1 to S4 are those of the sets, entry by entry, in the seven cases. Their numbers per channel pair equal the formulas of §3.9 for (16, 16, 16) with J = (2, 2): 45, 45, 576, 8,192; (32, 32, 16) with J = (3, 2): 65, 65, 1,152, 20,480; (16, 16, 12) with J = (2, 3) and no low-pass filter in block 1: 54, 54, 1,152, 20,480; (16, 16, 8, 16) with J = (2, 1, 2): 135, 135, 2,304, 65,536. In STL, a tensor product of one 2D block with `lowpass=None` gives bit for bit the statistics of the 2D operator (16 × 16, periodic). In ESTEL, a tensor product of one block gives the statistics of its Cartesian geometry, the low-pass scale included, to the tolerances of parity (open and periodic, 2D and 1D; OP-82), without missing values, and since LF52 with them only where the two mask rules agree (M-DOWN-MASK-LINEAR).
- **Source:** `_compute_ST_loop` (`J_range`, `j3_range`, `j2_range`, `is_lowpass`).

*Whether the componentwise order is the right one is LF27. The names of the indices follow the rule decided in the review of 16 November 2026 (transfer document, Part IV, R-A01): j₃ is the wavelet applied last.*

### 3.5 Statistics — M-S-TENSORPROD

M-S1 to M-S4 with multi-indices. D\_{j₂→j₃} downsamples block by block (M-DOWN along each block), and the second wavelet transform is the full tensor wavelet of scale j₃:

```latex
S_3[c_1,c_2,j_2,j_3,\ell_2,\ell_3] = \Big\langle \big( W_{j_3,\ell_3}\, D_{j_2\to j_3} U_{j_2,\ell_2} x_{c_1} \big)\ \overline{W_{j_3,\ell_3}\, x_{c_2}} \Big\rangle
```

```latex
S_4[c_1,c_2,j_1,j_2,j_3,\ell_1,\ell_2,\ell_3] = \Big\langle \big( W_{j_3,\ell_3}\, D_{j_1\to j_3} U_{j_1,\ell_1} x_{c_1} \big)\ \overline{\big( W_{j_3,\ell_3}\, D_{j_2\to j_3} U_{j_2,\ell_2} x_{c_2} \big)} \Big\rangle
```

Here W\_{j₃,ℓ₃} applied to a field already at level d = j₃ means the block convolutions of M-W1-TENSORPROD without further downsampling.

- **`mean` and `var`.** M-MOM over the spatial axes of all the blocks together, without border; the standardisation M-STD likewise. With a mask, over the observed pixels (M-MASK-TENSORPROD).
- **S1 and S2.** M-S1 and M-S2 on U\_{j,ℓ}, for every scale of 𝒥; the low-pass scales follow M-LP.
- **Centring.** Since LF33, S2, S3 and S4 are covariances where the plan cannot prove a zero mean, scale by scale (M-COV).
- **How STL reaches the second layer.** As for the first layer (M-W1-TENSORPROD), STL interleaves the downsamplings and the block convolutions: the modulus U\_{j₂} is brought along block 0 to the level of scale j₃ in that block and filtered along block 0, the complex result is downsampled along block 1 and filtered along block 1, and so on, and the result of the blocks 0 … a serves every j₃ that starts with the same indices. The values are those of the formulas up to rounding, without a mask; with one, this order defines them (M-MASK-TENSORPROD).
- **Shapes** of the full-grid tensors, with one scale axis and one orientation axis per block:

| Family | Shape |
| --- | --- |
| S1, S2 | `(Nb, Nc, Nc, J′₀ … J′_{B−1}, L₀ … L_{B−1})` |
| S3 | `(Nb, Nc, Nc, J′₀ … (j₂), J′₀ … (j₃), L₀ … (ℓ₂), L₀ … (ℓ₃))` |
| S4 | `(Nb, Nc, Nc, (j₁), (j₂), (j₃), (ℓ₁), (ℓ₂), (ℓ₃))`, each group with one axis per block, J′\_a scales along block a |

- **A correction in the frozen commit.** Before `8f51143`, S4 paired the orientations of ψ₁ and ψ₂ in every block but the first, instead of combining them: its entries with ℓ₁ ≠ ℓ₂ in those blocks were copies. The commit fixes it. Parity is with `8f51143` only.
- **Channel pairs, the cross S1, storage:** as M-S1 and M-CHAN. S1 and S2 are stored as complex numbers, with a null imaginary part for the auto terms.
- **The variant with fewer convolutions** raises `NotImplementedError` in the tensor-product loop, after the S1 and S2 of the first scale; it is not transferred.
- **Checked:** the comparison of the seven cases covers S1 to S4, auto and cross-channel, entry by entry, hence the place of every scale and orientation axis and the S4 of the frozen commit. For a 32 × 32 × 8 field with the defaults, the shapes are S1 and S2 `(1, 1, 1, 4, 2, 4, 2)`, S3 `(1, 1, 1, 3, 1, 3, 1, 4, 2, 4, 2)` and S4 `(1, 1, 1, 3, 1, 3, 1, 3, 1, 4, 2, 4, 2, 4, 2)`. With `standardize=True`, `mean` is 2e-17 and `var` − 1 is 2e-16.
- **Source:** `_compute_ST_loop` (`data_l1m`, `data_l1m_multi_res`, `data_l1m_l2`); `ST_Operator.apply`.

### 3.6 Borders — M-BORDER-TENSORPROD

- Each block has its own border width, computed by M-BORDER (or its 1D form) from the convolution history and the level of that block alone: 0 if the block is periodic.
- **In a non-periodic block,** with ⌊K/2⌋ = 2: β\_a = 2 for a first-layer field at a wavelet scale; β\_a = ⌈2^(j₂,ₐ − j₃,ₐ) · 2⌉ + 2 for a second-layer field, that is 4, 3, 3, … for j₃,ₐ − j₂,ₐ = 0, 1, 2, …
- **The low-pass filter is not a convolution** in this count: along a block taken at its low-pass scale, β\_a = 0, although each step of the cascade pads the block by replication. The field X of M-LP and the data (`mean`, `var`) have no border in any block. **⚠ OP-81**
- A covariance uses, block by block, the larger border of its two arguments.
- The crop removes the border of block a along the axes of block a.
- A border too large for a block (2β\_a ≥ the smallest size of the block at that level) is reduced as in M-BORDER, block by block, with one printed warning for the operator (OP-13).
- Since LF57, the non-periodic means of the blocks use M-CROP (§1.12) instead, without reduction; along a block at its low-pass scale, since LF60, the widths of M-LOWPASS, "Windows" (OP-81).
- **Checked:** the reference of the cases B, C, D, E and G computes its borders from the rules above, the reduction included (it occurs in each of them: a border of 4 on 8 pixels becomes 3), and agrees with STL to 1.2e-15.
- **Source:** `_get_crop_border_size_from_children`, `_crop`, `cov`; `mean`, `square_mean` (inherited from the 2D operator).

### 3.7 Normalisation and reductions — M-NORM-TENSORPROD

- **Reference.** As in M-NORM: the square root of the channel diagonal of S2, with the shape of S2 without one channel axis, `(Nb, Nc, J′₀ …, L₀ …)`; it holds the low-pass scales, and NaN where S2 does.
- **Normalisation:** M-NORM with multi-indices. S1 and S2 are normalised at every scale of 𝒥; the normalised auto S2 of the scale with the low-pass filter in every block is 1 with `norm="self"`. S3 and S4 are normalised at every scale of 𝒥 too, since LF6: the low-pass scales of the reference serve them (M-LOWPASS). S3 is divided by the reference of (c₁, j₂, ℓ₂) times that of (c₂, j₃, ℓ₃); S4 by that of (c₁, j₁, ℓ₁) times that of (c₂, j₂, ℓ₂).
- **Reductions:** `iso`, `angular_fourier` and `scale_cosine` are written for one scale and one orientation axis per layer. On tensor-product statistics, STL's `to_iso` and `to_scale_ft` raise a `TypeError`, and so does `to_angular_ft` with its default number of harmonics; asked through the operator, the error comes after the whole computation. Two cases are not clean failures: `to_iso` has already averaged S1 and S2 over their last orientation axis when it fails, and `to_angular_ft` with an integer number of harmonics runs, as a Fourier transform over the last two (S3) or three (S4) orientation axes, which belong to different blocks. ESTEL raises a clear error, but for `iso`, which it defines since LF26 (M-RED-CONJUGATION, §1.20, "Tensor products (LF26)"). **⚠ OP-44**
- **Flattening:** M-FLAT applies unchanged. Since LF20, the vector is that of the canonical set (M-CANON, §1.16, "The vector").
- **Canonical set.** M-CANON (§1.16) applies, with multi-indices. ℓ₁ ≤ ℓ₂ of an auto S4 at j₁ = j₂ is the order of the grid: lexicographic, the first block first. A scale is paired when its blocks at a wavelet scale are all 1D blocks with L\_a = 2:
  - in a product of such 1D blocks, every scale but the real one;
  - in a product with a 2D block, the scales that take every 2D block at its low-pass scale: their 1D blocks then hold a filter and its conjugate alone.

  At a scale with a 2D block over \[0, π) at a wavelet scale nothing is paired: there the two orientations of a 1D block give the two sign combinations that differ for a real field (M-W1-TENSORPROD, "Why L = 2 in 1D blocks"). The convention of LF63 for products of 1D blocks, L = 1 in the first of them, removes the pairs of the scales that take that block at a wavelet scale, and leaves those that take it at its low-pass scale. A 2D block with its orientations over \[0, 2π), which every 2D block after the first has with LF63, holds each filter and its conjugate too: M-ORIENT-TENSORPROD (§3.12), "Canonical set". A real entry is one whose last filter is the low-pass filter in every block, or one of the others that M-CANON lists; the mixed scales are complex. The counts are in §3.9.
- **`select`** is an empty method in STL (it returns 1), and nothing names the blocks.
- **Checked** (16 × 16 × 16, J = (2, 2), block 0 not periodic, two maps of two channels): the reference has shape `(2, 2, 3, 3, 4, 2)`, and `(1, 2, 3, 3, 4, 2)` with the batch mean; the normalised S1 to S4 equal those computed without normalisation, divided as written, bit for bit; the normalised S2 of the centred scale is 1 − 2e-16. The five outcomes of the reductions are those written; `to_flatten` returns 8,860 complex coefficients for one map of one channel (33,938 with the NaN).
- **Source:** `ST_Statistics._normalize_scatcov`, `to_norm`, `to_iso`, `to_angular_ft`, `to_scale_ft`, `to_flatten`, `select`.

### 3.8 Defaults — M-DEF-TENSORPROD

| Parameter | Default |
| --- | --- |
| J\_a | ⌊log₂ min N⁽ᵃ⁾⌋ − 2 |
| L\_a | 4 for a 2D block, 2 for a 1D block; in ESTEL since LF63, 1 for the first block when every block is 1D, and 2 L\_a orientations in a 2D block after the first (M-ORIENT-TENSORPROD) |
| K (kernel size) | 5 in every block |
| Wavelet type | bump-steerable in every block |
| Border method | fully flexible in every block |
| `lowpass` | `"ST"` in STL; no such argument in ESTEL, every block having its low-pass filter (M-LP) |
| `norm`, `ref_batch_mean` | as in M-DEF, arguments of `apply` in ESTEL |
| `standardize` | as in M-DEF: False in STL, True in ESTEL (OP-120) |
| `compute_PS` | True, as in STL (M-PS-TENSORPROD); unavailable for tensor products in ESTEL 1.0.0 |
| Masks | none, or one map on the product grid (M-MASK-TENSORPROD) |
| Other parameters | those of each block's geometry (M-DEF, M-DEF-1D) |

**Checked:** an operator built with no argument on a 32 × 32 × 8 field has these values.

### 3.9 Counts

**What STL computes.** Per map and per channel pair, with λ\_a = 1 if block a has a low-pass filter and 0 otherwise, and L = ∏ₐ L\_a:

| Family | Coefficients computed | Entries of the full-grid tensor |
| --- | --- | --- |
| S1, S2 | ∏ₐ (J\_a L\_a + λ\_a) | ∏ₐ (J\_a + λ\_a) L\_a |
| S3 | L² ∏ₐ J\_a (J\_a + 1) / 2 | L² ∏ₐ J\_a² |
| S4 | L³ ∏ₐ J\_a (J\_a + 1)(J\_a + 2) / 6 | L³ ∏ₐ J\_a³ |

Checked against the finite entries of STL's tensors (M-IDX-TENSORPROD). For 16 × 16 × 16 with J = (2, 2): 8,192 coefficients of S4 in a tensor of 32,768.

**What ESTEL computes since LF6** (M-LOWPASS): S1 and S2 as above; S3 ∏ₐ (L\_a² J\_a (J\_a + 1) / 2 + λ\_a (J\_a L\_a + 1)) and S4 ∏ₐ (L\_a³ J\_a (J\_a + 1)(J\_a + 2) / 6 + λ\_a (L\_a² J\_a (J\_a + 1) / 2 + J\_a L\_a + 1)), with λ\_a = 1 in every block (M-LP); the full-grid tensors have J′\_a = J\_a + λ\_a in place of J\_a. For one channel, `mean` and `var` included: 811,678 for J = (4, 6) and L = (4, 2); 39,203,270 for J = (4, 6, 2) and L = (4, 2, 2).

**The canonical set, since LF20** (M-CANON, §1.16, "Counts"). For one channel, `mean` and `var` included, and for one cross pair, its two orders together:

| Geometry | J | L | computed since LF6 | canonical | reals of `to_vector` | a cross pair: computed, canonical, reals |
| --- | --- | --- | --- | --- | --- | --- |
| 2D+1D | (2, 2) | (4, 2) | 16,398 | 12,236 | 22,688 | 32,702, 23,472, 45,327 |
| 2D+1D | (4, 6) | (4, 2) | 811,678 | 711,528 | 1,390,464 | 1,622,910, 1,406,194, 2,780,707 |
| 2D+1D+1D | (4, 6, 2) | (4, 2, 2) | 39,203,270 | 34,843,340 | 69,135,262 | 78,404,326, 69,406,549, 138,269,445 |
| 1D+1D | (4, 6) | (2, 2) | 118,894 | 15,612 | 28,692 | 237,550, 29,884, 57,319 |

The row 1D+1D has the L of 1.0.0; with the default L of LF63, (1, 2), and for two 2D blocks, the counts are in §3.12. In 2D+1D with J = (4, 6), the Hermitian symmetry alone leaves 752,230 entries, and the paired scales, those with the 2D block at its low-pass scale, remove 40,702 more.

**Non-redundant coefficients.** For reference, the number of non-redundant coefficients of the STOC deliverable (Table 1): 2D, 1,474; 2D+1D space and time, 587,324; 2D+1D+1D, 18,513,572. S4 holds nearly all of them. The full-grid tensors allocate 3.9, 13 and 26 times more (reference, §10.5.1). These numbers are quoted, not derived here.

---

### 3.10 Open points found in the tensor-product code

The rule of §1.11 applies. OP-3, OP-4, OP-8, OP-12, OP-13, OP-26, OP-27, OP-34 and OP-35 also concern tensor products, as noted above and in M-MASK-TENSORPROD. OP-80 to OP-83 come from the check of T3.0.

| # | Point | Proposal | Status |
| --- | --- | --- | --- |
| OP-41 | Missing data are not supported in tensor products: the construction fails in the operator of the first block, with a `NotImplementedError` that asks for a 2D mask | ESTEL computes them, with masks as weights (LF8, M-MASK-TENSORPROD) | differs |
| OP-42 | The only centred statistics of STL are S1 and S2 of the scale with the low-pass filter in every block; the mixed scales rely on the zero mean of a wavelet factor, exact only on a periodic domain (OP-36). Measured: the mean of a mixed scale is 2 to 7 % of the mean of its modulus when a block is not periodic, on 16 to 32 pixels | reproduce; LF33. Since LF33, M-COV (§1.14) corrects S2, S3 and S4 at every scale where the plan cannot prove a zero mean, the mixed scales included, whose S1 is not centred | differs |
| OP-43 | No S3 or S4 involves a low-pass filter; they are assumed to nearly vanish | reproduce; LF6. Since LF6, S3 and S4 hold the low-pass filter of each block, all combinations (M-LOWPASS) | differs |
| OP-44 | The reductions are not defined on tensor-product statistics. In STL they raise a `TypeError`, after the computation; `to_iso` fails with S1 and S2 already averaged over one axis, and `to_angular_ft` with an integer number of harmonics returns a transform over orientation axes of different blocks, without error | ESTEL raises a clear error, before the computation, for `angular_fourier` and `scale_cosine` (LF68); `iso` is defined since LF26 (M-RED-CONJUGATION, §1.20) | differs |
| OP-57 | `conv_history = [[]] * nblock` makes every block share one list. Closed (T3.0): no value depends on it. STL never modifies these lists in place, it replaces them; with one list per block given explicitly, S1 to S4 are bit for bit the same (case B) | nothing to reproduce | closed |
| OP-80 | An operator built from data without NaN and applied to data that hold a NaN returns NaN for every statistic, without error; with the spectrum, the spectrum raises a `ValueError` | ESTEL reads the NaN of a single map as its mask when the data are built (M-MASK-TENSORPROD); an operator applied to data that hold a NaN outside their mask returns NaN for every statistic, as STL (decision of the maintainer on #23, 23 November 2026, which replaces the OP-80 part of transfer document, Part IV, §22, Q12), and so does the spectrum (M-PS-TENSORPROD) | differs |
| OP-81 | Along a block taken at its low-pass scale the border is 0, also when the block is not periodic: the cascade of smoothing kernels, padded by replication at each step, is not counted as a convolution. The variance of the coarse-grained field and the mixed scales therefore use pixels that the padding has reached | reproduce; examine with LF6 and LF33; LF60. Since LF6, along a block at its low-pass scale, the widths of M-LOWPASS, "Windows" | differs |
| OP-82 | STL accepts a tensor product of one block. With `lowpass=None` its statistics are bit for bit those of the Cartesian geometry of the block; with the default `lowpass="ST"`, S1 and S2 have one more scale. J and L are then lists of one entry | ESTEL accepts one block, in 1.0.0 and after. Its statistics are those of the Cartesian geometry of the block, the low-pass scale of M-LOWPASS included, not STL's; ESTEL has no `lowpass` argument (M-LP). With missing values this no longer holds since LF52: the block keeps the masks of 1.0.0 (M-DOWN-MASK), its geometry has those of M-DOWN-MASK-LINEAR (§1.18), until LF52's task 5 | differs |
| OP-83 | Arguments of the operator. A block shorter than 8 pixels has a default J of 0, and the construction fails with an `IndexError` in the kernel code. A list J that holds `None` is completed in place: the caller's list is modified. An integer J raises a `TypeError`, an integer L an `AssertionError` | ESTEL validates the arguments at construction, with clear errors, and leaves the caller's objects unchanged | differs |

### 3.11 Missing data — M-MASK-TENSORPROD

**Status:** defined by ESTEL (LF8): STL does not support missing data in tensor products (OP-41), so this entry has no STL source. Decided: the observed-pixel mask with per-block border crops, M-MASK on the product support (LF8, question 1, answer (b), 25 November 2026; reference, §10.7.3), and the rules below (10 December 2026). ESTEL computes every mask of this entry (LF8, issue #357), a mean with no valid pixel left out as M-MEAN and OP-3 say.

**Notation.** Ω\_d is the product grid at the multi-level d (M-NOT-TENSORPROD). A mask m is a 0/1 map on Ω\_d, 1 = invalid. For block a: s\_a its smoothing kernel (M-SMOOTH-2D or M-SMOOTH-1D); τ\_a its threshold, 0.33 for a 2D block (M-DOWN-MASK) and 0.5 for a 1D block (M-SMOOTH-1D); E\_a the box of K = 5 ones on each axis of the block.

**Data.** The mask m⁽⁰⁾ is one map on Ω\_0, shared by every batch element and channel (OP-26). `mask` is a boolean array of the spatial shape `(*N⁽⁰⁾, …, *N⁽ᴮ⁻¹⁾)`, or a list with one entry per block, each a boolean array of the shape of that block or `None`, read as their union on the product grid: m⁽⁰⁾\[n\] = 1 if p\_a\[n\_a\] = 1 for some block a. With two blocks or more, a bare array of the shape of one block is refused, with a message that shows the list form. Without `mask`, the NaN of the array are read as the mask only for a single map, Nb = Nc = 1, whatever their pattern on the product grid, as in M-DATA-2D in 1.0.0; a mask per batch element, which 2D, 1D and HEALPix data have since LF54 (M-MASK-BATCH), is not defined on a tensor product. NaN outside a given mask raise an error, as for 2D data. A mask with no missing pixel is a mask: `data.mask` is that map, the values equal those without a mask to rounding, and ESTEL warns when the data are built, advising to pass no mask. The missing pixels are set to 0 before anything else, standardisation included: x ← (1 − m⁽⁰⁾) x (OP-27).

**The operations of the loop, with a mask.** Each map y carries its mask m.

- **Downsampling along block a,** from d to d + e\_a (e\_a: 1 at block a, 0 elsewhere): M-DOWN-MASK along the axes of block a. With D\_a the step of M-DOWN along the axes of block a (kernel s\_a, the padding of block a), applied to the 0/1 map m as to the data:

```latex
f = \mathrm{D}_a\, m, \qquad m' = \mathbb 1[f > \tau_a], \qquad y' = (1 - m')\, \frac{\mathrm{D}_a\big((1 - m)\, y\big)}{1 - f}
```

  A pixel with f = τ\_a exactly is valid (OP-12). In time this is common, since the first three taps of the 1D kernel, and its last three, sum to 0.5; m being a 0/1 map at every step, that sum is exactly 0.5 in every order of the additions, in float64 and in float32, so the tie does not depend on rounding. f depends on the coordinates of every block: the reweighting maps 1/(1 − f), 0 on m′, are maps of the product grid, one per step and per history of the map, built by the plan. T\_a m = 𝟙\[D\_a m > τ\_a\] denotes the mask part of the step. LF52 may replace these thresholds by one threshold on the fraction of the product (M-DOWN-MASK-LINEAR, "Tensor products").
- **Convolution along block a** (⋆\_a): an output whose block-wavelet support touches an invalid pixel is invalid (M-MASK), the mask padded along block a as the data (circular if `pbc[a]`, replicate otherwise):

```latex
y' = \psi^{(a)}_{\ell_a} \star_a y, \qquad m' = \Delta_a m = \mathbb 1\big[(E_a \star_a m) > 0\big]
```

- **Modulus:** the mask is unchanged. **Product of two maps** (a covariance): the union of their masks (M-MASK, OP-35).

**Order.** The masks follow the operations of each map in the order of the loop, M-W1-TENSORPROD ("How STL reaches it") and M-S-TENSORPROD ("How STL reaches the second layer"): block 0 first; along each block, its downsamplings, then its convolution, before the next block. The order of the blocks is part of the definition: with the thresholds, T\_a and T\_b do not commute for a ≠ b, nor Δ\_a and T\_b, so the values with a mask depend on it.

**Layer 0** (the field at the multi-level d): m⁽ᵈ⁾ = T\_{B−1}^(d\_{B−1}) ⋯ T\_0^(d\_0) m⁽⁰⁾.

**Layer 1** (W\_{j,ℓ} x, every j ∈ 𝒥, M-IDX-TENSORPROD):

```latex
\mu_0 = m^{(0)}, \qquad \mu_{a+1} = \Delta_a\, T_a^{\,j_a}\, \mu_a \quad (a = 0 \dots B-1), \qquad m_1(j) = \mu_B
```

  Along a block at its low-pass scale, j\_a = J\_a, Φ⁽ᵃ⁾ takes the place of the wavelet after J\_a − 1 downsamplings (M-LOWPASS, since LF6): Δ\_a T\_a^(j\_a) becomes F\_a T\_a^(J\_a − 1), with F\_a m = 𝟙\[Φ⁽ᵃ⁾ m > τ\_a\] the mask part of a step of M-DOWN-MASK without its stride.

**Layer 2** (the arm D\_{j₂→j₃} U\_{j₂,ℓ₂} x filtered at j₃, for j₂ ≤ j₃, j₃ ∈ 𝒥):

```latex
\nu_0 = m_1(j_2), \qquad \nu_{a+1} = \Delta_a\, T_a^{\,j_{3,a} - j_{2,a}}\, \nu_a \quad (a = 0 \dots B-1), \qquad m_2(j_2, j_3) = \nu_B
```

  Along a block where j₃,ₐ = J\_a, Δ\_a T\_a^(j₃,ₐ − j₂,ₐ) becomes F\_a T\_a^(J\_a − 1 − d₂,ₐ), with d₂,ₐ = min(j₂,ₐ, J\_a − 1) the level of j₂ along that block: none of its downsamplings is left when j₂,ₐ is J\_a − 1 or J\_a. For B = 1 these are the layers of M-MASK, with those of M-LOWPASS, under the rule of 1.0.0 (M-DOWN-MASK), which 1D and 2D data no longer follow since LF52.

**Windows.** A mean at the level d, of one map or of a pair, has a border β\_a along each block (M-CROP since LF57: from the history of that block alone, the larger of the two for a pair, never reduced; along a block whose last filter is the low-pass filter, the widths of M-LOWPASS, "Windows", which differ at the start and at the end of an axis, each the larger of the two for a pair) and an invalid set m (the union of the two for a pair). With C\_a block a at the level d\_a without its border at both ends of each of its axes, and C = C\_0 × ⋯ × C\_{B−1}, the window is w = C ∖ m, a 0/1 map of weights:

```latex
\langle a \rangle_w = \frac{\sum_{n \in C,\ m[n] = 0} a[n]}{\#\{n \in C : m[n] = 0\}}
```

  The crop and the mask are kept apart: β\_a depends on the history and the level only, never on m.

| Mean | Invalid set m | Border |
| --- | --- | --- |
| `mean`, `var`, μ and σ of M-STD | m⁽⁰⁾ | none |
| S1, S2 at j ∈ 𝒥 | m₁(j) | that of j\_a along each block |
| ⟨X⟩, the centring of the scale with the low-pass filter in every block | m₁(J) | that of its S1 and S2 |
| S3 at (j₂, j₃) | m₂(j₂, j₃) ∪ m₁(j₃) | per block, the larger of the two |
| S4 at (j₁, j₂, j₃) | m₂(j₁, j₃) ∪ m₂(j₂, j₃) | per block, the larger of the two |

**Moments and standardisation.** M-MOM and M-STD over Ω\_0 ∖ m⁽⁰⁾, population normalisation. After standardisation the missing pixels hold −μ/σ; no valid output reads them: a downsampling multiplies them by 0, and a convolution marks invalid every output whose support holds one.

**Low-pass filter** (M-LOWPASS). At the scale with the low-pass filter in every block, X − ⟨X⟩\_w, w the window of its S1 and S2: no statistic reads a missing pixel.

**Empty windows.** As M-MEAN and OP-3: a coefficient whose window has no pixel is NaN in the full grid, decided by the plan; it is not computed, `to_vector` leaves it out, one warning lists such coefficients when the operator is built, and an error is raised only if a whole family has no computable coefficient. Since LF33, a window of one pixel leaves its coefficients out in the same way, with a warning of its own (M-COV, "The window").

**Separable masks.** When m⁽⁰⁾ is the union of masks p\_a each on one block, as the list form of `mask` gives, every mask above is the union of the masks of p\_a under M-MASK and M-DOWN-MASK on the geometry of block a, with τ\_a and E\_a, each constant along the other blocks. Along a block b, at fixed coordinates of the other blocks, the mask is either p\_b's or constant: a constant mask is left unchanged, since Δ\_b reads one value and D\_b m = m Σ s\_b, with Σ s\_b = 1 in 1D and 1.00000004 in 2D (OP-59), above τ\_b where m = 1 and 0 elsewhere. The factors (1 − m) and 1/(1 − f) are then products of functions of one block each and commute with the operations along the other blocks: the order of the blocks changes no value, and |w| = ∏\_a #(C\_a ∖ m\_a), the product of per-block valid weights. A mask on one block only, constant along the others, is the case of one p\_a.

- **Values of 1.0.0.** Unchanged without a mask: this entry is a new capability (OP-41, OP-80). In 1.0.0's rule, a tensor product of one block with the mask of `Data2D` or `Data1D` gives their statistics, to rounding, on the coefficients both compute (OP-82); since LF52 `Data2D` and `Data1D` follow M-DOWN-MASK-LINEAR (§1.18), and the comparison is with the oracle under the rule of 1.0.0.
- **Checked:** by the oracle (`tests/spec/test_mask_tensor_prod.py`): masks derived by hand on two 1D blocks, a transcription pixel by pixel on a mask that varies along a 1D block, and the closed forms of one block and of separable masks; and by ESTEL against the oracle, on masks separable and varying along each block, its masks, the maps of its steps, its windows and its statistics (`tests/scattering/test_masks_oracle_tensor_prod.py`). These checks follow the order of the loop; the reference of the "Numerical checks" of this section, which brings a field to its level in every block first, holds without a mask only.
- **Source:** none in STL (OP-41); the card LF8 and its decisions of 25 November and 10 December 2026 (`docs/register/decisions.md`).

### 3.12 Orientations of the blocks — M-ORIENT-TENSORPROD

**Status:** defined by ESTEL after 1.0.0 (LF63), with no STL source; decided on 24 and 25 November 2026. Written on 23 December 2026, under the maintainer's mandate of that day; what the decisions leave open is a proposed row of `docs/register/decisions.md`, to be confirmed. Here since its engine, 30 December 2026.

**Why.** On a real field, a filter and its conjugate give conjugate responses, with the same modulus: they are one filter for the statistics. Each block wavelet covers one sign of the frequencies of its block, so with one wavelet ψ⁽ᵃ⁾ per block there are 2^(B−1) distinct products, one per choice of ψ⁽ᵃ⁾ or conj ψ⁽ᵃ⁾ in each block, up to a conjugation of the whole product. In 1.0.0 a 2D block has its orientations over \[0, π), one of the two signs, and a 1D block has both with L\_a = 2 (M-W1-TENSORPROD, "Why L = 2 in 1D blocks"). With one 2D block, each distinct product is computed once. With n₂ ≥ 2 of them, only one in 2^(n₂−1) is: ψ⁽⁰⁾ ⊗ ψ⁽¹⁾ is computed and ψ⁽⁰⁾ ⊗ conj ψ⁽¹⁾ never. With 1D blocks alone, each is computed twice.

- **The convention** (decided, 25 November 2026). Exactly one block carries one sign of frequency, and every other block carries both:
  - the first 2D block has its L\_a orientations over \[0, π), as in M-WAV-2D;
  - every other 2D block has 2 L\_a orientations over \[0, 2π);
  - a 1D block has L\_a = 2;
  - when every block is 1D, the first has L\_a = 1 and the others L\_a = 2.
- **L stays a number per half turn.** L\_a is the number of orientations of a 2D block over \[0, π), whether they cover it or \[0, 2π): the kernels keep the angular width of M-WAV-2D for L\_a, and the default stays L\_a = 4.
- **The kernels over \[0, 2π).** For 0 ≤ ℓ < L\_a, ψ\_ℓ is that of M-WAV-2D, and ψ\_{ℓ+L\_a} = conj(ψ\_ℓ): the kernel turned by π (M-RED-ISO, "Conjugation"). The two definitions agree, ψ\_ℓ\[−n\] = conj(ψ\_ℓ\[n\]), to 5e-17 of the largest value of the kernel for L\_a = 1 to 4. The windows are those of L\_a, a kernel and its conjugate having the same moduli (M-CROP), and the masks do not depend on the orientations.
- **Orientation axes.** In the full grids, the axis of block a has 2 L\_a entries for a block over \[0, 2π) and L\_a for any other, for each filter: ℓ of S1 and S2, ℓ₂ and ℓ₃ of S3, ℓ₁, ℓ₂ and ℓ₃ of S4. The entries ℓ\_a < L\_a of a block over \[0, 2π) are those of 1.0.0, with their values. A block at its low-pass scale has one orientation, at index 0, as before (M-LOWPASS, "Index").
- **A given L.** The convention is that of the defaults for the 1D blocks, whose L a user may give as before, 1 or 2 (M-DATA-TENSORPROD); an entry `None` gives the default. Each distinct product is computed once when exactly one block carries one sign. With a 2D block, L\_a = 1 in a 1D block misses products. With 1D blocks alone, L\_a = 1 in more than one of them misses some, L\_a = 1 in any single one covers each once, and L\_a = 2 in all of them computes each twice, which the canonical set removes. For the 2D blocks it is not an option: a second 2D block always covers \[0, 2π).
- **Statistics, normalisation, masks:** M-S-TENSORPROD, M-LOWPASS, M-COV, M-NORM-TENSORPROD and M-MASK-TENSORPROD unchanged, with these orientations.
- **Canonical set** (M-CANON). A block over \[0, 2π) holds each filter and its conjugate, as a 1D block with L\_a = 2 does. With n\_a the length of its axis, σ takes ℓ\_a to ℓ\_a + n\_a / 2 modulo n\_a, which for a 1D block is 1 − ℓ\_a. A scale is paired when each of its blocks at a wavelet scale is such a block, and keeps the orientations with ℓ\_a < n\_a / 2 in the first of them. So nothing is paired at a scale that takes the first 2D block at a wavelet scale; the scales that take it at its low-pass scale are paired, but the real one, with every block at its low-pass scale, and those that take a 1D block with L\_a = 1 at a wavelet scale. The counts are those of M-CANON, "Counts", with n\_a in place of L\_a.
- **Counts.** With the default L\_a, for one channel, `mean` and `var` included:

| Blocks | J | Orientation axes, 1.0.0 → here | computed, 1.0.0 → here | canonical, 1.0.0 → here | reals of `to_vector`, 1.0.0 → here |
| --- | --- | --- | --- | --- | --- |
| 2D+1D | (4, 6) | (4, 2), unchanged | 811,678, unchanged | 711,528, unchanged | 1,390,464, unchanged |
| 2D+2D | (2, 2) | (4, 4) → (4, 8) | 101,382 → 718,662 | 77,694 → 484,766 | 149,230 → 949,262 |
| 2D+2D | (3, 3) | (4, 4) → (4, 8) | 573,222 → 4,186,454 | 485,418 → 3,237,298 | 947,850 → 6,394,514 |
| 1D+1D | (4, 6) | (2, 2) → (1, 2) | 118,894 → 20,662 | 15,612, unchanged | 28,692, unchanged |
| 1D+1D+1D | (2, 2, 2) | (2, 2, 2) → (1, 2, 2) | 122,814 → 25,896 | 15,078, unchanged | 27,568, unchanged |

  "1.0.0" is here its orientations, with the low-pass terms of LF6. With two 2D blocks the first layer doubles at the scales that take the second at a wavelet scale, and the canonical set grows by 6.2 to 6.7 times, S4 having up to 8 times more orientations. With 1D blocks alone, 4.7 to 5.8 times fewer coefficients are computed for the same canonical set.
- **Changes values?** For tensor products with two or more 2D blocks: new coefficients, those of 1.0.0 keeping their values. With 1D blocks alone: the default L of the first block, hence the shape of the full grids, no value of the canonical set. No change for one 2D block with 1D blocks, nor for one block, but the default L of a product of one 1D block, 1 in place of 2, as for 1D data alone.
- **Checked by** the tests of the oracle (`tests/spec/test_orientations_tensor_prod.py`):
  - the filters that the oracle applies, read from its response to an impulse, hold every product of a wavelet of each block, or its conjugate, exactly once up to a conjugation of the whole, on eleven cases, among them 2D+2D, 2D+2D+1D, 1D+2D+2D, 2D+2D+2D, 1D+1D and 1D+1D+1D; with the orientations of 1.0.0, half of those of 2D+2D are missing and each of those of 1D+1D is there twice;
  - on a periodic 2D+2D field of two channels, S1 (auto), S2, S3 and S4 at the wavelet scale equal means of maps filtered with 4D product kernels in Fourier space;
  - the entries of 1.0.0 keep their values in 2D+2D, normalised by their own statistics and with a non-periodic block, to rounding, and every value is the same bit for bit in 2D+1D;
  - each entry that the canonical set leaves out equals its kept entry, the kept entries are distinct, and the closed forms count them, in 2D+2D (periodic; not periodic with a mask), 2D+2D+1D and 1D+2D+2D; the table above.
- **The engine** equals the oracle (`tests/scattering/test_orientations_tensor_prod.py`) in 2D+2D (periodic; with an open block; with a mask), 1D+2D+2D, 1D+1D and 1D, on every family and the vector; and on periodic 2D+2D data, normalised by the reference of another field, and saved then loaded.
- **Cost in the engine,** with these orientations over that with those of 1.0.0, default L, one map of one channel, periodic, `norm="self"` and `to_vector`; CPU time on one thread, the smaller of two runs after a first one, and peak memory above that of the operator (PyTorch 2.15 on an Apple M1 Pro, float32, on a loaded machine: ratios, whose last row, which computes the same, gives the noise):

| Data | J | reals | forward: time, memory | with the gradient: time, memory |
| --- | --- | --- | --- | --- |
| 2D+2D, 8 × 8 × 8 × 8 | (1, 1) | 8,514 → 46,730, × 5.5 | × 2.5, × 3.6 | × 2.3, × 3.0 |
| 2D+2D, 8 × 8 × 8 × 8 | (2, 2) | 149,230 → 949,262, × 6.4 | × 3.5 (0.14 → 0.48 s), × 5.7 (56 → 318 MiB) | × 2.8 (0.42 → 1.15 s), × 3.1 (239 → 730 MiB) |
| 2D+2D, 8 × 8 × 16 × 16 | (1, 2) | 36,532 → 217,860, × 6.0 | × 3.4, × 3.8 | × 3.2, × 3.5 |
| 1D+1D, 64 × 256 | (4, 6) | 28,692, unchanged | × 0.54, × 0.43 | × 0.44, × 0.45 |
| 2D+1D, 16 × 16 × 32, unchanged by this entry | (2, 3) | 53,358, unchanged | × 0.89, × 0.79 | × 0.92, × 1.13 |

  The growth is that of two 2D blocks, alone or with 1D blocks. With three, whose S4 can have 64 times more orientations, `to_vector` goes from 708,716 to 26,233,508 reals at J = (1, 1, 1), 37 times, and from 50,142,226 to 2,301,919,858 at J = (2, 2, 2), 46 times (closed forms, not run).

  The operator still convolves both filters of a pair at a paired scale and keeps one, as with 1D blocks (M-CANON): it computes them all, and stores the canonical set.
- **Source:** none in STL; the card LF63 and its decisions (`docs/register/decisions.md`). **Oracle:** `spec_apply_tensor_prod`, `spec_full_turn_blocks_tensor_prod`, `spec_default_orientations_tensor_prod`, `spec_orientation_axes_tensor_prod`, and the argument `full_turn` of the canonical sets.

### 3.13 Power spectrum — M-PS-TENSORPROD

**Status:** defined by ESTEL (LF10), so this entry has no STL source; ESTEL computes it since LF10's engine for tensor products, with the frequencies of M-PS-FREQ from the start (LF49, task 6). Decided on 25 November 2026: the four estimators of M-PS-2D generalised directly, periodicity per block, the estimators with missing data on the product grid, `compute_PS` True by default; on 19 December 2026: no `lowpass` argument. Proposed in rows of `docs/register/decisions.md` of 23, 24 and 30 December 2026, under the maintainer's mandate of 23 December 2026, to be confirmed: N\_max, J and the bins read per block; the joint bins as products of block windows; the border of each block from its own kernel; a low-pass bin in every block of a product of two blocks or more, with no argument; one block as the geometry of its block; the frequencies of M-PS-FREQ in the blocks, the modes of a 2D block beyond ½ cycle per pixel left out of every joint bin; the names of the options. Moved from `docs/maths_step2.md`, §6.17 and §6.19, on 30 December 2026. No value of 1.0.0 changes: tensor products had no spectrum there.

**Notation.** That of M-NOT-TENSORPROD: B blocks, a = 0 … B − 1, block a a 2D or a 1D geometry with its sizes N⁽ᵃ⁾, its periodicity and its J\_a. A Fourier mode of the product is 𝐤 = (𝐤⁽⁰⁾, …, 𝐤⁽ᴮ⁻¹⁾), one part per block; f\_a is the frequency of 𝐤⁽ᵃ⁾ in block a, in cycles per pixel, by M-PS-FREQ (§1.19) on the sizes of the block: √((k₁/N₁)² + (k₂/N₂)²) for a 2D block, |k₁| / N for a 1D block.

**Definition.**

- **Bins of a block.** Block a has the bins of M-PS-FREQ for its geometry, read on its own sizes: N\_max⁽ᵃ⁾ = ⌊min N⁽ᵃ⁾ / 2⌋; its band from the J\_a of the operator, given or by default (M-DATA-TENSORPROD), and its J\_min⁽ᵃ⁾, with 0 ≤ J\_min⁽ᵃ⁾ ≤ J\_a − 2 in every block (OP-93); its number of bins n\_b⁽ᵃ⁾ = max(4, round(3 (J\_a − 1 − J\_min⁽ᵃ⁾))) by default; its windows W⁽ᵃ⁾\_b(f\_a), null at f\_a = 0; its Z⁽ᵃ⁾\_b, the sum of the window over the modes of the block; its borders β⁽ᵃ⁾\_b. A 2D block keeps its modes with f\_a ≤ ½ cycle per pixel, tested in integers, and leaves the others out of every joint bin; a 1D block keeps every mode. Nothing is shared between blocks: two blocks of different sizes or dimensions have different N\_max, bands and numbers of bins.
- **The low-pass bin of a block.** In a product of two blocks or more, each block has one more bin, before its n\_b⁽ᵃ⁾ bins: a Gaussian of the frequency centred on 0, equal to 1/2 where the first bin is 1/2 on its low-frequency side. With c\_0 the centre of the first of the n\_b⁽ᵃ⁾ bins of the block, Δ the width of its bins in ln f and h = √(2 ln 2), at the modes that the block keeps:

```latex
W_\varphi(f) = \exp\Big(-\frac{f^2}{2\sigma^2}\Big), \qquad \sigma = \frac{c_0\, e^{-h\Delta}}{h}
```

  It holds the zero frequency, W\_φ(0) = 1. Z\_φ is its sum over the modes of the block; its centre is the frequency 0; its border β\_φ is that of the block's rule applied to W\_φ read at the frequencies k / (2 N\_max), k = 0 … N\_max, as for the other bins (M-PS-FREQ, "The borders"): the Hankel sum of M-PS-2D in a 2D block, where the factor k removes the zero frequency, and the cosine sum of M-PS-1D in a 1D block. The low-pass bin has the index 0 of the block, the lowest frequency first, and the bins of the geometry follow at 1 … n\_b⁽ᵃ⁾: block a has n′\_a = n\_b⁽ᵃ⁾ + 1 bins. It is the window of STL-Dev `2D+1D` (`lowpass_bin`). No argument asks for it or removes it, as no argument removes the low-pass filter of a block (M-LP): the product of the other bins alone never sees the modes whose frequency is near 0 in one block, for example the part of a space-time field that is constant in time.
- **One block.** A product of one block has no low-pass bin: its bins, its spectrum and its shape are those of the geometry of its block on the same data (M-PS-2D or M-PS-1D, with M-PS-FREQ), as its scattering statistics are (OP-82; since LF52 without missing values only: the spectrum, which has no downsampling, is that of the geometry with them too). The low-pass bin exists to cover what a product of bins leaves out, and one block leaves nothing out of a product.
- **Joint bins.** A bin of the product is b = (b\_0, …, b\_{B−1}), one bin per block. Its window is the product of the block windows, null where a 2D block has f\_a > ½:

```latex
W_b(\mathbf{k}) = \prod_a W^{(a)}_{b_a}(f_a), \qquad Z_b = \sum_{\mathbf{k}} W_b(\mathbf{k})
```

  the sum over every mode of the full transform. **The mean is left out** of the one bin that holds it: for the bin b = (0, …, 0) with the low-pass bin in every block, W\_b(𝟎) = 0. So Z\_b = ∏\_a Z⁽ᵃ⁾\_{b\_a} for every bin, and ∏\_a Z⁽ᵃ⁾\_φ − 1 for b = (0, …, 0): every bin is a weighted mean of the periodogram, equal to 1 in every bin for a field whose modes all have |x̂|² = 1. STL-Dev `2D+1D` removes the mean from the data of that bin and keeps it in the normalisation, ∏\_a Z⁽ᵃ⁾\_φ, which lowers the bin by the factor 1 − 1/∏\_a Z⁽ᵃ⁾\_φ ("Measured").
- **Estimators.** x̂ is the orthonormal FFT over every spatial axis of the product, and N\_pix its number of pixels. Only the real part of cross spectra is computed (OP-19).
  - `fft`: PS\_b = (1/Z\_b) Σ\_𝐤 W\_b(𝐤) Re(x̂\_{c₁}(𝐤) conj(x̂\_{c₂}(𝐤))).
  - The band maps f\_b = FFT⁻¹(x̂ √W\_b), computed given the sizes of the data.
  - `pbc_mask`: PS\_b = N\_pix / Σ\_n M\_b\[n\] · (1/Z\_b) Σ\_n M\_b\[n\] f\_{b,c₁}\[n\] f\_{b,c₂}\[n\], with M\_b the product, over the cropped blocks, of the hard mask of block a, of border β⁽ᵃ⁾\_{b\_a} along the axes of that block (both axes of a 2D block). The cropped blocks are the non-periodic ones (decision of 25 November 2026, question 2): a periodic block keeps all its pixels. When every block is periodic and the estimator was asked for by name, every block is cropped, as M-PS-2D crops periodic data given to `pbc_mask`.
  - `nan_mask`: each map has its missing pixels filled with the mean of its valid pixels, then is band-filtered; O is the pixels of the product grid valid in every batch element and channel (the one mask of M-MASK-TENSORPROD), and PS\_b = N\_pix / N\_obs · (1/Z\_b) Σ\_{n ∈ O} f\_{b,c₁}\[n\] f\_{b,c₂}\[n\].
  - `pbc_nan_mask`: as `pbc_mask`, with M\_b O in place of M\_b, after the same filling.
- **On the half plane** of the real FFT along the last axis of the data, the weight w\_𝐤 is that of the last axis of the whole product, applied once to the joint window and never block by block: with k the frequency number along that axis and N its size, 1 for k = 0 and, when N is even, for k = N/2, and 2 otherwise.
- **Errors.** As M-PS-2D: data with missing pixels given to `fft` or `pbc_mask`; no observed pixel; a border that covers a cropped block, 2 β⁽ᵃ⁾\_b ≥ min N⁽ᵃ⁾, for `pbc_mask` and `pbc_nan_mask`; a joint bin whose M\_b O is null everywhere, for `pbc_nan_mask`. All are known when the operator is built.
- **Choice of estimator.** The table of M-PS-2D, the data counting as periodic when every block is: `pbc_mask` or `pbc_nan_mask` as soon as one block is not periodic (decision of 25 November 2026), `fft` or `nan_mask` otherwise. One estimator for the product.
- **Shape and pairs.** (Nb, Nc, Nc, n′\_0, …, n′\_{B−1}), one bin axis per block in block order, complex with a null imaginary part; the pairs c₁ ≤ c₂ of the scattering statistics, the other entries NaN (M-PS-2D, "Channel pairs and layout").
- **In the scattering operator.** The spectrum of the field after the standardisation; σᴾˢ\_c(b) = √PS\_ref\[c, c, b\] for each joint bin b (M-NORM); in the flattened vectors it comes last, its joint bins in row-major order (M-CANON, "The vector"). `iso`, the reduction defined on tensor products (LF26; M-RED-CONJUGATION, "Tensor products"), leaves it as it is, as in M-PS-2D. `STOperatorTensorProd` takes `n_bins` and `Jmin`, each one value for every block or a list with one entry per block (an entry `None` of `n_bins` is the default of the block), and `spectrum_method`, one name for the product; no argument for the low-pass bins. `n_bins` does not count the low-pass bin. `bin_centers` has one array per block, in cycles per pixel, whose first entry is 0, the low-pass bin, in a product of two blocks or more. `compute_PS` is True by default (decision of 25 November 2026): a product with a block whose J\_a is below 2 + J\_min⁽ᵃ⁾ then raises a clear error that names the block and says to pass `compute_PS=False` or to use a longer block (OP-93); by default, a block shorter than 16 pixels (J\_a = 1).
- **Changes values?** No value of 1.0.0: `compute_PS=True` raised on tensor products. The statistics of a tensor product computed by default gain the family `PS`, or the error above for a block shorter than 16 pixels, where 1.0.0 computed its statistics without a spectrum.
- **How ESTEL computes it.** The windows are products over the blocks, so the sums over the modes and the band maps are taken one block after the other, and no table holds every joint bin at every mode. The values are those of the formulas above to rounding.
- **Oracle:** `spec_spectra_frequency_tensor_prod`, `spec_spectrum_bins_frequency_tensor_prod`, `spec_lowpass_window_frequency_tensor_prod`, `spec_spectrum_method_tensor_prod`; `spec_apply_tensor_prod` takes the spectrum from them with `compute_PS`. `spec_spectra_tensor_prod` and its bins keep the definition first written for LF10, with the frequencies of M-PS-2D and M-PS-1D in the blocks, which ESTEL never computed. **Checked:** by the oracles' own tests: a product of one block equals the spectrum of its geometry for each estimator; a field that is the product of a field per block has, for `fft`, the product of the spectra of its factors in every joint bin without a low-pass bin; a product of cosines has its closed form; a field with |x̂|² = 1 at every mode has 1 in every joint bin; without missing pixels `nan_mask` equals `fft`, and `pbc_mask` crops only the blocks that are not periodic; two modes of the same frequency on the two axes of a rectangular 2D block have the same weight in every joint bin. ESTEL equals the oracle for each estimator on products of one to three blocks of 16 to 33 pixels, even, odd and rectangular, periodic or not, with and without missing pixels, with options per block, in float64 and float32 (`tests/spec/test_spectra_operator_tensor_prod.py`), and through `STOperatorTensorProd` with the standardisation, over the batch too (M-STD), the normalisation and the vector, on two 2D blocks too, on whose orientations (M-ORIENT-TENSORPROD) the spectrum does not depend; its derivatives are checked to second order (`tests/differentiation/test_tensor_prod.py`).
- **Measured** on 23 December 2026, in float64, on blocks of even size, with the frequencies of M-PS-2D and M-PS-1D, in modes: σ is proportional to k\_min, 0.726 k\_min with three bins per octave, 0.755 k\_min with the 4 bins of J\_a = 2. For a block whose N\_max is a power of two, at its default J\_a and number of bins, k\_min = 2√2 and σ is 2.14 modes at J\_a = 2 and 2.05 at J\_a ≥ 3, in a 2D and in a 1D block; the numbers that follow are for such blocks. At J\_a = 3, W\_φ = 1, 0.89, 0.62, 0.34, 0.15 at k = 0 … 4, and Z\_φ = 28.1 in a 2D block and 5.15 in a 1D block (32 pixels). The borders of the low-pass bin are 2, 3, 5 pixels in a 2D block of side 16, 32, 64 and 1, 2, 3 in a 1D block of the same length, below those of the first bins (5 and 5 at 32 pixels); a plain Riemann sum would give 2, 3, 4 in the 1D block (M-PS-1D, "Measured"). On 16 × 16 × 16, 32 × 32 × 32 and 32 × 16 × 32, ∏\_a Z⁽ᵃ⁾\_φ is 162, 144 and 156: STL's value of the bin b = (0, …, 0) is lower than this entry's by 0.6 to 0.7 %. **Compared with STL-Dev `2D+1D`** (`8f51143`, `CS_Operator_TensorProd_Kernel_Torch`), once, on periodic 16 × 16 × 16 data of two channels without missing values, STL run natively in float64, not in the parity container: STL's spectrum equals the joint-bin formula above evaluated on STL's own block windows to 5.1·10⁻¹⁶ of the largest value, with and without its low-pass bins, once the mean is kept in the normalisation of b = (0, …, 0) as STL does; with the mean left out, that one bin differs by its factor (0.99736 there, with STL's windows). The values themselves are not comparable: `2D+1D` predates v1.6.0 and bins the exact frequency over the band 0.5 / 2^(J−1) to 0.5 cycles per pixel with max(1, 3 (J − 1 − J\_min)) bins, where ESTEL has the band ξ₀ / 2^(J−1) to ξ₀ with max(4, …) bins: 3 bins centred on 0.28 to 0.45 cycles per pixel at J = 2, against 4 centred on 0.19 to 0.32; and its non-periodic estimator is the older one (the band map times the field, a border at 10 % of the kernel's peak).
- **Measured, the frequencies of M-PS-FREQ,** on 24 December 2026, on a power law f⁻³ of the total frequency f = √(Σ\_a f\_a²), with the default bins, against the frequencies of M-PS-2D and M-PS-1D in the blocks. **A rectangular 2D block:** the joint bins of 32 × 64 × 32 against those of 32 × 32 × 32, at J = (3, 3), agree within 0.1 % in the 48 bins that are not low-pass in both blocks, where the frequencies of M-PS-2D are off by a factor 1.05 to 2.8. The bin that is low-pass in both blocks keeps a factor 1.49 (2.4 before): the longer side brings modes of lower frequency into it, (0, ±1) at 1/64 cycle per pixel, which this spectrum weighs most. It is a property of the data, not of the binning, and how far it reaches depends on the spectrum: with a law that is a product over the blocks, f₀⁻³ f₁⁻³, null where one of them is 0, the 6 bins that are low-pass in the 2D block only keep a factor 2.2 as well. **A square 2D block:** on 32 × 32 × 32 the rule moves the joint bins by +0.3 to +11.5 %, the rounding removed. **An odd 1D axis:** M-PS-FREQ, "Measured".
- **Cost,** measured on 30 December 2026 on PyTorch, on the CPU of a laptop (4 threads, float32), on one map of a 2D and a 1D block, both open, with the default options: 0.28 s with the spectrum against 0.27 s without on 32 × 32 × 32 (49 joint bins), 3.7 s for both on 64 × 64 × 64 (100 joint bins); with the gradient, 0.67 s for both and 8.5 s against 10.4 s, a scatter of the measure. The spectrum adds nothing measurable to the scattering loop, whose S4 dominates, nor to the peak memory of the process, 5.1 GiB on the second case. On three open 1D blocks of 32 pixels (343 joint bins), in float64 and with the default number of threads, 0.85 s with the spectrum and 0.79 s without, the smallest of six runs of `apply` each on a busy machine, where the runs scatter from 0.8 to 2.5 s (the independent review). Not measured: a GPU, the memory with three blocks.
- **Open.** A low-pass bin on 2D and 1D data alone, and in a product of one block, which would change the shape of every 2D spectrum; whether the low-pass window should follow the low-pass filter φ\_J of the block rather than the first bin; the number of joint bins, ∏\_a n′\_a (49 at J = (3, 3), 343 with a third such block), and a coarser default for products, with the benchmark of step 2 (LF62); the spectral coverage tied to J in every block, as in M-PS-1D, "Open".

## 4. HEALPix

**Status:** 17 November 2026 (task T5.0); the scattering loop on 24 November 2026 (task T5.2); the interpolation of M-CONV-HEALPIX, step 3, written as a definition and checked against healpy on 24 November 2026 (task T5.4, the oracle). Every entry is checked against the code of STL `HealpixUpdate` and of healpix-analyse, and numerically, in the parity container, where an entry says "Checked": the data conventions, the wavelet, the convolution on the full sky and on a partial sky, the gauges, the downsampling, the masks and the defaults. The numerical checks run in float64, at `nside` 8 and 16 (64 for the gauges), with `ellipsoid="sphere"` and the cache of healpix-analyse disabled unless said; their references are written in NumPy from the definitions below, with healpy for the pixel centres and the bilinear interpolation. The scattering loop of `HealpixUpdate` is checked against that of `master` and against section 1 (T5.2, "Scattering loop" below). Not checked: the angular spectrum (LF24). The model of STL-Dev-MPI's `CLAUDE.md` §3 (commit `d397650`) was read, not run, and agrees with this section: the bilinear interpolation of the 4 nearest pixels, the gauge `"cosmo"`, the decimation by a Gaussian of radius 3 fine pixels with σ = radius / 2 and weights of sum 1, dg(j) = j by default, and the form of S1 to S4; its patch-local engine with hand-written reverse passes is not transferred in step 1 (reference, Appendix B.3; T5.1).

**Source:** STL-Dev `HealpixUpdate` at `90eb1a9` (`STL_Healpix_Kernel_Torch.py`), and healpix-analyse at `aac5e26` (`convol.py`, `down.py`, `healpix_interp.py`), which holds the definitions of the convolution and of the downsampling. `TorchGeometry.py` of the same branch reproduces that geometry in vectorised code, for a sphere and the gauges `"phi"` and `"cosmo"` only; it is the code ESTEL ports (reference, Appendix B.2). The scattering loop, the statistics, the normalisation, the reductions and the flattening are those of section 1, read from `ST_Operator.py` and `ST_Statistics.py` of the same branch (T5.2); since LF6, ESTEL adds the low-pass scale J of M-LOWPASS, which STL does not compute on HEALPix data.

**Scattering loop** (task T5.2). `ST_Operator.py` of `HealpixUpdate` differs from that of `master` by 116 changed lines, `ST_Statistics.py` by 7. Block by block:

| Changed block | Does the loop reach it? | Can it change a value? |
| --- | --- | --- |
| `wavelet_op_kwargs`, a new constructor argument passed to `get_wavelet_op` | at construction | only through the options it carries, five of which change S1 to S4: `ellipsoid` and `conv_cache_dir` (OP-45, OP-46), `gauge_type`, `nan_aware_stats` (with NaN and no mask) and `down_kwargs` (the decimation); none is transferred (reference, Appendix B.3). Without it, the operator is the default one |
| `spectrum_method` renamed `power_spectrum_method`; the spectrum operator built only with `compute_PS=True`, and an error at `apply` if the spectrum is asked without one | no: spectrum only | no value of S1 to S4 |
| ten new methods (`build_plan`, `apply_pyramid`, `apply_patched`, `apply_local` and their reverse passes): the pyramid engine (reference, Appendix B.3) | no: `apply` calls none of them | no |
| two new fields of `ST_Statistics`, `data_example` and `pix_shape`, filled by `apply` | yes | no: the syntheses read them, the statistics do not |
| six hunks holding eight index expressions of the loop: `x[:, c, :, :, :]` becomes `x[:, c]`, `x[:, :, None, :, :, :]` becomes `x[:, :, None]`, and so on (three of them in the variant with fewer convolutions, not transferred: STL l. 682, 709, 710) | yes | no: on 2D arrays the trailing axes are implicit and the result is the same. This change is what lets the loop run on one pixel axis |
| an assertion message, a comment translated | — | no |

What the loop calls outside these files changes in the same way: `torch_backend.maskmean` accepts any set of trailing axes (`dim=-1` on HEALPix, the same sums for `(-2, -1)`), and the base data class infers `N0` through `_infer_N0` (the trailing axes for 2D data, `nside` for HEALPix).

**Checked, the two loops.** The `ST_Operator.py` of `master`, loaded in the environment of `HealpixUpdate`, and that of `HealpixUpdate`, on the same 2D kernel, give the same statistics bit for bit (difference 0), at 32 × 32, J = 3: periodic, two maps of two channels; non-periodic; a mask of 42 NaN; without normalisation, and with `norm="self"` followed by `iso`, `angular_fourier` and `scale_cosine`. On HEALPix data the loop of `master` raises `IndexError` (too many indices) at the first S1.

**Checked, the loop against section 1.** A reference written in NumPy from section 1 (M-MEAN to M-S4, M-CHAN, with the second moments of STL, before LF33), fed with the tables of `HealpixUpdate`'s own wavelet operator: its healpix-analyse convolutions and decimations (`_get_conv`, `_get_down`), its masks and its reweighting maps. The masked downsampling is that of M-DOWN-MASK, and the means are taken over the masks of M-MASK, the union for every covariance. The normalisation, the reductions and the flattening of the reference are those of the oracle `estel._spec` (M-NORM to M-FLAT), applied to its statistics. Seven cases, with L = 4, the sphere, the cache disabled and `compute_PS=False`:

| Case | Sky | `nside` | Maps × channels | J | Missing data, pairs |
| --- | --- | --- | --- | --- | --- |
| A | full | 8 | 2 × 1 | 2 | — |
| B | full | 16 | 1 × 1 | 3 | — |
| C | disc of 357 pixels (`cell_ids`) | 16 | 1 × 1 | 3 | — |
| D | full | 16 | 1 × 1 | 3 | 90 NaN, the mask inferred |
| E | full | 8 | 2 × 2 | 2 | every pair c₁ ≤ c₂ |
| F | full | 8 | 1 × 2 | 2 | `cross_matrix` without the auto statistics of channel 0 |
| G | full | 16 | 1 × 2 | 3 | the 90 pixels of D, the mask given |

In each case the comparison covers:

- the statistics without normalisation, and with `standardize=True`, with `mean_pre_std` and `std_pre_std`;
- `norm="self"` and `norm="ref"` (a second field normalised by the reference of the first), each with and without `ref_batch_mean`;
- `iso`; `angular_fourier`; `iso` with `angular_fourier` and `scale_cosine`; `iso` with `scale_cosine`;
- the four vectors of `to_flatten` (complex and real, with and without `mean_along_batch`).

S1 to S4, `var` and the vectors have their NaN at the same entries as the reference, and differ from it by at most 1.0e-15 of the largest coefficient of the family; `mean` differs by at most 6e-17. With missing data (D, G), STL takes the covariance S3 over the mask of its deeper argument (M-MASK), and the reference over the union: they agree, so the layer-2 mask of (j₂, j₃) contains the layer-1 mask of j₃ there. The NaN of the field enter the first convolution as they are, and in D and G reach no mean; with other masks a weight at the level of rounding can carry one into a statistic (OP-102).

**Source of the loop:** `ST_Operator.__init__`, `apply`; `ST_Statistics.__init__`; `torch_backend.maskmean`; `Base_DataClass._infer_N0`.

### 4.0 Data — M-DATA-HEALPIX

- **Shape.** Arrays are `(Nb, Nc, Npix)`: one pixel axis. A 1D array is promoted to `(1, 1, Npix)` and a 2D array to `(1, Nc, Npix)`, as in M-DATA-2D.
- **Ordering.** NESTED, required by the downsampling.
- **Resolution.** `nside`, a power of 2, at full resolution; level d has `nside / 2^d`. In healpix-geo vocabulary, the depth is log₂ `nside`; healpix-analyse calls it `level`. For a full sky, `nside` is read from Npix = 12 `nside`²; for a partial sky it must be given.
- **Coverage.** `cell_ids`, the NESTED indices of the pixels, or the full sky when they are not given. `pbc` means "full sky": True when the map has 12 `nside`² pixels, False for a partial sky. A partial sky of 12 n² pixels given without `nside` is taken for a full sky of `nside` = n. **⚠ OP-91**
- **Order of `cell_ids`.** Ascending. With `cell_ids` in another order, healpix-analyse returns the values of the convolution in a wrong order and reads the input of the downsampling in a wrong order, without an error. **⚠ OP-90**
- **Default J:** max(1, ⌊log₂ `nside`⌋ − 1): the coarsest level has `nside` = 4 (for `nside` ≥ 4). This is not the Cartesian default.
- **Missing data.** One mask of shape `(Npix,)`, shared by the batch, or one per batch element, `(Nb, Npix)`, given or read from the NaN of the data (M-MASK-BATCH; OP-26, closed). STL has one mask, detected on a single map only (a batch raises an error).
- **Means.** Every pixel has the same weight (HEALPix pixels have equal areas): ⟨·⟩ is the plain mean over the pixels, or over the valid pixels (M-MEAN).
- **Checked:** J = 1, 1, 2, 3, 4 for `nside` = 2, 4, 8, 16, 32; `pbc` True for a full sky and False for a disc; a map of 47 pixels without `nside` raises, and a disc of 48 = 12 × 2² pixels without `nside` becomes a full sky of `nside` 2; the mask is inferred from the NaN of one 1D map (17 pixels), and a `(2, Npix)` example with NaN raises; for one map of `nside` 8 the statistics have the shapes of section 1 with J = 2, L = 4 (`mean` `(1, 1)`, S1 `(1, 1, 1, 2, 4)`, S4 `(1, 1, 1, 2, 2, 2, 4, 4, 4)`), those of STL; since LF6, ESTEL's have J + 1 entries on each scale axis (M-LOWPASS).
- **Source:** `STL_Healpix_Kernel_Torch` (`__post_init__`, `_infer_N0`, `get_wavelet_op`), `ST_Operator.apply`.

### 4.1 Convolution — M-CONV-HEALPIX

The convolution brings the data to a fixed stencil, rotated at each pixel.

1. **Stencil.** A K × K grid of points around the North Pole, K = 5, with offsets (u, v) ∈ {−2, …, 2}²; in the flattened stencil, v runs along the first axis and u along the second, p = (v + 2) K + (u + 2). The point (u, v) is at colatitude √(u² + v²)·α and azimuth atan2(v, u), with α = √(4π / (12 `nside`²)), the mean pixel size at the current level.
2. **Rotation.** For pixel k, at colatitude θ\_k and longitude φ\_k, and gauge g = 0 … L−1, the stencil is carried by R = R\_gauge(α\_g) · R\_z(φ\_k) · R\_y(θ\_k). R\_z R\_y carries the pole to the pixel, the u axis of the stencil onto e\_θ (towards the south) and the v axis onto e\_φ (towards the east). R\_gauge turns around the pixel's own direction, counter-clockwise seen from outside the sphere, by the angle

```latex
\alpha_g = \alpha_{\text{base}} + s\,\frac{\pi g}{L}
```

   so that the u axis of gauge g is cos α\_g · e\_θ + sin α\_g · e\_φ. With the default gauge `"cosmo"`: α\_base = −φ\_k and s = +1 in the northern hemisphere (θ\_k ≤ π/2, the equator included); α\_base = +φ\_k and s = −1 in the southern one. With the gauge `"phi"`: α\_base = 0 and s = +1.
3. **Interpolation.** The value of the field at each rotated point (θ, φ) is the bilinear interpolation of 4 pixels read on the rings of HEALPix (`get_interpol`, on the sphere); the 4 weights sum to 1. The rings r = 1 … 4 `nside` − 1 run from north to south; ring r, at colatitude θ\_r, holds N\_r pixels at the longitudes φ\_r + 2πk/N\_r, k = 0 … N\_r − 1 (Górski et al. 2005): N\_r = 4r in the northern cap (r < `nside`), 4 `nside` in the equatorial belt, 4(4 `nside` − r) in the southern cap; cos θ\_r = 1 − r²/(3 `nside`²) in the northern cap, 4/3 − 2r/(3 `nside`) in the belt (`nside` ≤ r ≤ 3 `nside`), and cos θ\_r = −cos θ\_{4 nside − r} in the southern cap; φ\_r = π/N\_r on the rings shifted by half a pixel (the caps, and the rings of the belt with r − `nside` even), 0 on the others. In the RING ordering of HEALPix, the pixels of each ring come in this order, ring after ring.
   - **On a ring**, the point reads the two pixels whose longitudes enclose φ: with t = (φ − φ\_r) N\_r / 2π, φ taken in \[0, 2π), the pixels k = ⌊t⌋ and k + 1, modulo N\_r, with the weights 1 − (t − ⌊t⌋) and t − ⌊t⌋: linear in longitude.
   - **Between two rings**, θ\_r ≤ θ < θ\_{r+1}: the two pixels of each ring, the weights of ring r multiplied by 1 − w and those of ring r + 1 by w, with w = (θ − θ\_r)/(θ\_{r+1} − θ\_r): linear in colatitude, not in cos θ.
   - **Near a pole**, θ < θ\_1: the North Pole takes the mean of the 4 pixels of ring 1, and the point is interpolated between the pole and ring 1, with w = θ/θ\_1: the two pixels of ring 1 that enclose φ get w (1 − (t − ⌊t⌋)) + (1 − w)/4 and w (t − ⌊t⌋) + (1 − w)/4, the two others (1 − w)/4 each. On or south of the last ring, θ ≥ θ\_{4 nside − 1}, the same with the South Pole and w = (π − θ)/(π − θ\_{4 nside − 1}).
   - The edges of the base faces need no rule of their own: the rings run round the whole sphere.
   - **Checked** (task T5.4): the oracle's weights equal those of healpy 1.20.1, `get_interp_weights(nest=True)`, as linear functionals (the weight of each pixel, summed over the 4 slots), to 1.8e-14 at `nside` 16, 5.7e-14 at `nside` 32 and 2.3e-13 at `nside` 64, on the test points at `nside` 1 to 32: 200 uniform points, 50 points north of 1.5 θ\_1 and their mirrors in the south, the poles, the pixel centres, every ring colatitude, and the boundaries of the base faces (the meridians φ = kπ/4 and cos θ = ±2/3). A larger set (2000 uniform points, 300 within 0.3 rad of each pole) gave the same agreement once. Where a point falls on a pixel longitude or on a ring, a zero weight may sit on another pixel (OP-92).
4. **Sum.** y\[g, k\] = Σ\_p W\[p\] · x\_interp\[g, k, p\], over the K² stencil points p, with W the kernel of M-WAV-HEALPIX. There is no bias.

- **Shapes.** `(Nb, Nc, Npix)` gives `(Nb, Nc, L, Npix)`, complex; every map is convolved on its own. A complex input is not supported (STL raises); the second layer convolves a modulus, which is real.
- **Orientations are gauges.** The stencil turns, the kernel does not: L is the number of gauges, covering \[0, π).
- **The gauge `"cosmo"`.** Its u axis of gauge 0 is cos φ · e\_θ − sin φ · e\_φ in the north and cos φ · e\_θ + sin φ · e\_φ in the south. It is regular at both poles: around the North Pole the u axis tends to the Cartesian direction +x, around the South Pole to −x. It is discontinuous across the equator: at longitude φ, the u axes of gauge g on the two sides make the angle 2φ − 2πg/L, so the orientations agree, as directions modulo π, at four longitudes only. The southern frame is the mirror image of the northern one through the equatorial plane, with u reversed: for a map mirrored through the equator, the convolution at the mirrored pixel is the complex conjugate of the convolution of the map (ψ\[−u, v\] is the conjugate of ψ\[u, v\]), so its modulus is the same. The pixels of the equatorial ring follow the northern rule and do not have this symmetry. The gauge `"phi"` is singular at the two poles. **⚠ OP-47**
- **Partial sky.** A neighbour that is not in `cell_ids` is dropped, and so is a neighbour whose interpolation weight is below 10⁻¹², the threshold of the support test of M-MASK-HEALPIX. The weights of the remaining neighbours of that stencil point are renormalised to sum to 1 exactly, with no floor on their sum. A stencil point with no remaining neighbour takes the neighbours of the stencil centre instead: it reads the value of the pixel itself. Nothing is cropped, and nothing marks the pixels whose stencil is truncated. **⚠ OP-50** On the full sky the threshold changes nothing beyond rounding. On a partial sky, STL drops only the neighbours outside `cell_ids`, so at a stencil point that falls on a pixel longitude or on a ring its values depend on its rounding. **⚠ OP-110**
- **Pixel centres** are computed by healpix-geo on an ellipsoid, `"WGS84"` by default: the Earth, not a sphere. The longitudes are unchanged; the latitude of a centre becomes the geodetic latitude whose authalic latitude is that of the sphere, at most 0.128° away (at ±45°). It is then used as a latitude on the unit sphere: the rotation, the stencil and the interpolation are those of the sphere. With `ellipsoid="sphere"` the centres are those of HEALPix. **⚠ OP-45**
- **Precision.** healpix-analyse casts the kernel through float32, whatever the dtype of the operator: the kernel used differs from that of M-WAV-HEALPIX by 5e-8 of its largest modulus, and its sum is 9e-9 instead of 0. Its disk cache, enabled by default in STL, stores the interpolation weights in float32: the first operator of a geometry computes them in float64, and every later one, in the same process or not, reads them back in float32. **⚠ OP-46**
- **Checked** (sphere, cache disabled): STL's `apply` equals steps 1 to 4 written in NumPy with the float32 kernel, to 2e-14 of the largest modulus (`nside` 8 and 16, full sky), and to 4e-8 with the float64 kernel; on a disc of 154 pixels (`nside` 16), to 9e-15 with the partial-sky rule above without the threshold of OP-110, where 121 pixels have a truncated stencil and 1320 of the 15400 stencil points have no neighbour; on the pixels with a complete stencil the partial sky equals the full sky (4e-16), on the others the relative rms difference is 0.48 for a white noise. The rotation matrices of healpix-analyse equal the formula of step 2 to 1e-15, for `"phi"` and `"cosmo"`. Gauge `"cosmo"` at `nside` 64: around each pole the u axis of gauge 0 is within 0.52° of ±x; across the equator the angle is 2φ − 2πg/L to 1.2° (rings 2 `nside` ± 1), from 1.2° to 180°; mirror relation to 4e-14 off the equatorial ring, not on it. With the default `"WGS84"`: `apply` equals the same formula with the WGS84 centres to 2e-14, and differs from the sphere by a relative rms of 2.0 % (`nside` 8) and 4.2 % (`nside` 16) for a white noise. With the cache enabled, a second operator has the weights of the first cast through float32 (difference 3e-8), and S3 and S4 change by up to 2.5e-7 in relative value.
- **Source:** healpix-analyse `HealPixConv`, `_build_rotation_matrices`, `_local_kernel_grid`, `_get_interp_weights`, `_bind_support_batched`, `healpix_interp.get_interp_weights`; `WaveletOperatorHealpixKernel_torch.apply`, `_get_conv`.

### 4.2 Wavelet — M-WAV-HEALPIX

One complex kernel on the stencil offsets (u, v) of M-CONV-HEALPIX, with u the offset along the second stencil axis:

```latex
\psi[u, v] = \exp\Big(-\frac{u^2 + v^2}{2}\Big)\, \exp\Big(i\,\frac{\pi u}{2}\Big)
```

then the mean is subtracted, and the kernel is divided by Σ |ψ|, taken after the subtraction.

- A Gaussian envelope, of width 1 pixel, times a plane wave along u, of period 4 pixels: a Morlet-like kernel, not the bump-steerable wavelet of M-WAV-2D. Its normalisation (the sum of the moduli) is not that of the 2D kernels (none). A comment in STL plans to align the two. **⚠ OP-48**
- ψ\[−u, v\] is the conjugate of ψ\[u, v\], and ψ\[u, −v\] = ψ\[u, v\].
- The same kernel serves every level and every gauge. The real and imaginary parts are two output channels of one convolution.
- STL's two wavelet types, `"HealpixWavelet"` (the default) and `"Morlet"`, give this same kernel.
- **Checked:** STL's kernel equals the formula to 3e-19; its sum is 5e-17 and the sum of its moduli is 1; the two symmetries hold to 3e-20; both wavelet types give it; the kernel that the convolution uses is its cast through float32 (M-CONV-HEALPIX).
- **Source:** `WaveletOperatorHealpixKernel_torch._wavelet_kernel`.

### 4.3 Downsampling — M-DOWN-HEALPIX

One step takes level d to d + 1. The coarse pixels are the NESTED parents of the fine ones, in ascending order. For a coarse pixel of centre n₀, with γ the angular distance from n₀ to the centre of a fine pixel:

```latex
x^{(d+1)}[n_0] = \frac{\sum_{\gamma \le \rho} e^{-\gamma^2 / 2\sigma^2}\, x^{(d)}[n]}{\sum_{\gamma \le \rho} e^{-\gamma^2 / 2\sigma^2}}
```

- **Radius:** ρ = 3 fine pixel sizes, a pixel size being √(4π / N\_pix) at the fine level, with N\_pix that of the full sky. **Width:** σ = ρ / 2.
- The sums run over every fine pixel within ρ of n₀, not only over the 4 children. On the full sky, with d the depth of the fine level (log₂ of its `nside`), that is 22 to 24 fine pixels at d = 1, 26 to 28 at d = 2, 27 to 30 at d = 3, 26 to 32 at d = 4, 25 to 32 at d = 5 and 24 to 32 at d = 6 to 9. The 4 children carry 0.33 to 0.34 of the weight at d = 1, and 0.28 to 0.31 at the larger depths (measured in T5.4, every coarse pixel, d = 1 to 9). The weights sum to 1 for each coarse pixel.
- **Partial sky.** Only the available fine pixels enter the sums, and the weights are renormalised over them; the coarse pixels are the parents of the available fine pixels. A coarse pixel can be computed from a few fine pixels: nothing marks it. **⚠ OP-50**
- This is the smoothing of HEALPix: a Gaussian of the distance, not the 6-tap kernel of M-SMOOTH-2D. **⚠ OP-49**
- **Pixel centres:** as in M-CONV-HEALPIX, on `"WGS84"` by default; γ is then the distance on the unit sphere between the points whose latitudes are the WGS84 ones. **⚠ OP-45**
- Several levels are reached by repeating the step. Complex arrays are downsampled part by part (real and imaginary).
- healpix-analyse has two fallbacks that a full sky and the partial skies checked here never reach: if every fine pixel within ρ has a zero weight, uniform weights over the available ones; if none is available, the value 0, with a warning.
- STL's `_smooth_kernel` (a K × K Gaussian) serves a separate smoothing function, `apply_smooth`, which the scattering loop does not call; neither does it call the plain average of the 4 children (`smooth=False`) nor the max-pooling of healpix-analyse. They are not transferred.
- **With a mask:** since LF52, M-DOWN-MASK-LINEAR (§1.18, "HEALPix"), with this step in place of M-DOWN. In 1.0.0, as M-DOWN-MASK, with this step in place of M-DOWN: the invalid pixels are set to 0, each step is multiplied by the reweighting map 1/(1 − f), with f the invalid 0/1 mask of the level decimated by this step, and a coarse pixel is invalid if f > τ, with τ = 0.33; the invalid pixels of the result are NaN.
- **Checked** (sphere): the matrix of `HealPixDown` equals the formula written in NumPy to 6e-16 (`nside` 16 to 8 and 8 to 4); STL's `downsample` applies it to each map (4e-15), two levels are the step repeated (7e-16), and a complex array is downsampled part by part (9e-16). On a disc of 154 fine pixels: 44 coarse pixels, the sorted parents, computed from 10 to 32 fine pixels each, equal to the formula restricted to the available pixels (2e-16); 29 of the 44 differ from the full-sky values. With the default `"WGS84"`: the matrix equals the same formula with the WGS84 latitudes (3e-16) and differs from that of the sphere by up to 1.1e-2 per weight. With a mask (`nside` 16, a disc of 94 NaN, two levels): equal to M-DOWN-MASK to 7e-16, NaN at the same pixels; the largest f kept is 0.326.
- **Source:** healpix-analyse `HealPixDown._build_smooth_matrix`; `WaveletOperatorHealpixKernel_torch._down_one_level`, `_downsample_masked`.

### 4.4 Masks and borders — M-MASK-HEALPIX

- **Masks of the layers:** as M-MASK, with the decimation of M-DOWN-HEALPIX and with "the wavelet support touches an invalid pixel" read as: a convolution of the invalid 0/1 map with a kernel of ones over the stencil (M-CONV-HEALPIX) is above 10⁻¹² for at least one of the L gauges. The support of a pixel is therefore the set of pixels that the interpolation reads, over the K² stencil points and the L gauges.
- **Weights at the level of rounding.** The support test leaves valid a pixel that reads an invalid one with a weight below 10⁻¹²; with STL's default `replace_nan_value=NaN` that pixel gets NaN in the statistics. ESTEL's masks are weights, and its values stay finite. **⚠ OP-102**
- **Reweighting maps:** 1/(1 − f), with 1 − f not below 10⁻⁸, and 0 on the invalid pixels; one family for the field and one for the first-layer data convolved at scale j, with f the missing fraction of the chain at the level (M-DOWN-MASK-LINEAR).
- **Covariances:** as M-MASK: the mask of the deeper layer; at equal depth with different histories, the union.
- **Borders:** none, β = 0, on the full sky and on a partial sky alike. The edge of a partial sky is not cropped: the pixels whose stencil or whose decimation is truncated (M-CONV-HEALPIX, M-DOWN-HEALPIX) enter every mean. **⚠ OP-50**
- **A second way to handle NaN** exists in STL, `nan_aware_stats`, which uses `nanmean` without precomputed masks. It is not transferred: ESTEL has one way, masks as weights.
- **Checked** (`nside` 16, J = 3, a disc of 94 NaN, sphere): the masks of STL equal those of M-MASK rebuilt in NumPy from the stencil and the decimation above, for layer 0 (94, 26 and 9 invalid pixels at levels 0, 1, 2), layer 1 (244, 112, 70), the downsampled layer 1 and layer 2 (from 95 to 460); the test "above 10⁻¹²" selects the same pixels as "a neighbour of positive weight is invalid"; the reweighting maps equal 1/(1 − f) to 1e-15; the masked mean is the sum over the valid pixels divided by their number (5e-18); the border is 0 with a mask and on a partial sky, where the mean runs over all the pixels.
- **Source:** `_build_masks`, `_support_mask`, `_reweight_from_fraction`, `_find_mask`, `cov`, `_get_crop_border_size_zero`.

### 4.5 Defaults — M-DEF-HEALPIX

| Parameter | Default |
| --- | --- |
| J | max(1, ⌊log₂ `nside`⌋ − 1) |
| L (number of gauges) | 4 |
| K (stencil size) | 5 |
| Wavelet | `"HealpixWavelet"`; envelope of width 1 pixel, period 4 pixels |
| Gauge | `"cosmo"` |
| Ellipsoid | `"WGS84"` in STL (OP-45) |
| Cache of the interpolation weights | enabled in STL, in float32 (OP-46) |
| τ (NaN threshold) | 0.33 |
| Border | none |
| Decimation | radius 3 pixels, σ = radius / 2, weights of sum 1 |
| Low-pass scale | none in STL; in ESTEL the scale J, always, since LF6 (M-LOWPASS) |
| `compute_PS` | True in STL: the angular spectrum; unavailable for HEALPix in ESTEL 1.0.0 (LF24) |
| `norm`, `ref_batch_mean` | as in M-DEF, arguments of `apply` in ESTEL |
| `standardize` | as in M-DEF: False in STL, True in ESTEL (OP-120) |

- **Checked:** the wavelet operator that STL builds by default has L = 4, K = 5, the gauge `"cosmo"`, the ellipsoid `"WGS84"`, τ = 0.33, the cache enabled, no option passed to the decimation and a border of 0.

### 4.6 Open points found in the HEALPix code

The rule of §1.11 applies. OP-90 to OP-92 come from the check of T5.0; the check of the scattering loop (T5.2) found none; OP-102 comes from the review of T5.2 and T5.3; OP-110 from the oracle of T5.4 and the port of T5.1, decided on #165; OP-111 from the review of T5.5, decided on #166. OP-45 is decided: ESTEL computes on the sphere only. OP-46, OP-50 and OP-90 to OP-92 were decided on 24 November 2026 (transfer document, Part IV, §22).

| # | Point | Proposal | Status |
| --- | --- | --- | --- |
| OP-45 | The pixel centres are computed on the WGS84 ellipsoid by default: their latitudes are geodetic latitudes (at most 0.128° from those of the sphere), used as latitudes of a sphere by a convolution and a decimation that are otherwise spherical. A convolution changes by a relative rms of 2 % (`nside` 8) to 4 % (`nside` 16) for a white noise. The code ESTEL ports (`TorchGeometry`) supports the sphere only | ESTEL on the sphere only, and the parity harness runs STL with `ellipsoid="sphere"` | differs |
| OP-46 | healpix-analyse casts the kernel through float32 (5e-8 of its largest modulus; its sum becomes 9e-9) and caches its interpolation weights in float32: with the cache, enabled by default, the first operator of a geometry has float64 weights and the later ones float32 weights (S3 and S4 change by up to 2.5e-7). The decimation is in float64 | ESTEL builds the kernel and its tables in float64, then casts them to the dtype of the data, as the Cartesian kernels (OP-31); the parity harness runs healpix-analyse with its cache disabled and its kernel kept in float64 (transfer document, Part II, §14.2) | differs |
| OP-47 | The gauge `"cosmo"` is regular at the poles and discontinuous across the equator, where the orientations of the two sides differ by 2φ − 2πg/L; the southern frame is the mirror image of the northern one, so the moduli are symmetric under a mirror through the equator, except on the equatorial ring. The reading of the draft (singular at the poles) was that of the gauge `"phi"` | reproduce; document | reproduced |
| OP-48 | The HEALPix wavelet is not the 2D one (Gaussian times plane wave, divided by the sum of moduli), so coefficients are not comparable between geometries | reproduce; LF22 | reproduced |
| OP-49 | The decimation is a Gaussian of radius 3 pixels and σ = radius/2, over 22 to 32 fine pixels, depending on the depth (M-DOWN-HEALPIX), of which the 4 children carry 0.28 to 0.34 of the weight; it is not the Cartesian smoothing kernel | reproduce; reference, §10.7.10 | reproduced |
| OP-50 | No border is cropped on a partial sky. At the edge, the convolution renormalises its interpolation weights over the available pixels and replaces a stencil point without any available pixel by the pixel itself; the decimation renormalises over the available fine pixels. These pixels enter every mean (on a disc of 154 pixels at `nside` 16: 121 pixels with a truncated stencil, a relative rms difference of 0.48 from the full-sky values) | reproduce, document; a treatment of the edge later (LF67) | later (LF67) |
| OP-90 | `cell_ids` must be in ascending order: otherwise the convolution of healpix-analyse (and of `TorchGeometry`) returns its values permuted once more by the inverse sort order, and the decimation reads its input as if it were sorted; no error is raised (measured: differences of the order of the values) | ESTEL requires `cell_ids` strictly increasing, with a clear error at construction (transfer document, Part II, §12.4) | differs |
| OP-91 | A partial sky of 12 n² pixels given without `nside` is taken for a full sky of `nside` = n | ESTEL infers `depth` on a full sky only, and requires it whenever `cell_ids` is given (transfer document, Part II, §12.4) | differs |
| OP-92 | The gather tables of `TorchGeometry` equal those of healpix-analyse as linear operators (to 1e-13, and the outputs to 2e-14), not entry by entry: about 1 % of the index entries differ (10924 of 1228800 at `nside` 16). The entries that differ lie in groups of 4 neighbours equal as linear functionals (3121 groups at `nside` 16, to 1.3e-13): a rotated point falls on a pixel centre or a ring boundary and a zero weight fills an arbitrary slot, or the same neighbours come in another order | the tables are compared as operators (T5.1) | closed |
| OP-102 | With STL's default `replace_nan_value=NaN`, the invalid pixels of a level hold NaN. A valid pixel whose interpolation reads an invalid pixel with a weight at the level of rounding, below the 10⁻¹² of the support test (M-MASK-HEALPIX; the zero weights of OP-92), is not masked but gets NaN: in S1 and S2, and through the normalisation in S3 and S4. Found by the review of #171: at `nside` 16, level 1, pixel 188 reads pixel 167 with a weight of 8.6e-16 at gauge 2 (T5.3 gives the numbers on #164). The same happens at level 0, through the NaN of the field itself, which `replace_nan_value` does not reach: on a disc of 359 pixels at `nside` 16 with 2 missing pixels, the valid pixel 60 reads the missing pixel 39 with a weight of 1.87e-15 at gauge 2 | ESTEL uses masks as weights and gives finite values; the parity fixtures run STL with `replace_nan_value=None`, the setting STL's own syntheses pass, as for OP-60 (decision on #163), and apply STL's operator, built on the field with its NaN, to the field with 0 at the missing pixels, so that STL never computes on NaN (decision on #164) | differs |
| OP-110 | On a partial sky, STL's rule of M-CONV-HEALPIX is not decided by the weights alone where a stencil point falls on a pixel longitude or on a ring. One of its 4 weights is zero in exact arithmetic and a few 1e-17 after rounding, and which pixel holds it is arbitrary (OP-92). When the pixels of non-zero weight are not in `cell_ids` and the pixel of rounding weight is, the point reads that pixel with the weight 1, or reads the pixel itself, depending on the rounding (STL's `TorchGeometry` and healpix-analyse differ there by 8.9e-3). Found by the oracle of T5.4 on the fixtures of T5.3, and by the port of T5.1, on the meridians φ = 0 and π/4. **Ill-conditioned rows** (decision 2 on #165): a (gauge, pixel) row of the convolution is ill-conditioned when one of its stencil points has no neighbour in `cell_ids` with a weight of at least 10⁻¹², while one of its 4 neighbours, in `cell_ids` or not, has a weight below 10⁻¹²; the definition does not depend on which slot the rounding gives the near-zero weight. With the threshold, against the fixtures of T5.3: on the disc of 50 pixels at `nside` 8, 16 rows of 200 are ill-conditioned and 4 of them differ from STL, all at pixel 307, by up to 0.148 of the largest modulus; on the disc of 209 pixels at `nside` 16, 14 rows of 836 are ill-conditioned and 7 differ, at pixels 60, 1219, 1231, 2291 and 2300, by up to 0.051. No other row differs (to 1.8e-14), and the full sky is not affected. The threshold applies to the support test of the masks too (M-MASK-HEALPIX): a neighbour below 10⁻¹² is absent there as well, so several weights each below it no longer add up past it, as they can in STL (a rare case; the masks of the fixtures of T5.3 are unchanged) | ESTEL applies the threshold of M-CONV-HEALPIX: a neighbour of weight below 10⁻¹² counts as absent. STL's values at these points are set by its rounding, so the parity on a partial sky leaves out the ill-conditioned rows, and the statistics of a partial sky are compared with the oracle only (decision on #165). The edge of a partial sky is redefined later (LF67) | differs |
| OP-111 | STL accepts `cell_ids` that cover the whole sphere at the given `nside`, 12 · 4^depth of them, and treats them as a full sky (checked in the parity container: `nside` 8 with `cell_ids` 0 to 767 gives `pbc` True and the statistics of the full sky, difference 0) | ESTEL refuses them with a clear error that says to omit `cell_ids` for a full sky (review rule A6: a full sky has one way to be said); no value changes, since the same statistics are obtained without `cell_ids`; precedent OP-20 (decision on #166) | differs |


## 5. Syntheses

**Status:** 17 November 2026 (task T6.0). For periodic syntheses, the only ones of 1.0.0 (transfer document, Part IV, §22, "Periodic syntheses only in 1.0.0"; LF47), every entry is checked against STL's code (`Synthesis.py` and what it calls), and numerically, in the parity container, where an entry says "Checked": the Nyquist pre-filter, the start, the target, the weights and the value of the loss, the result, the operators and the settings passed to L-BFGS. The comparison of whole syntheses comes with T6.1. The non-periodic and masked parts are not checked; they are marked "after 1.0.0 (reference, §10.1, LF47)". For full-sky HEALPix syntheses, without the prefilter and without the spectrum (OP-77), every entry is checked against the code of `HealpixUpdate`, and numerically where its HEALPix item says "Checked" (task T5.2, 24 November 2026).

**Source:** STL-Dev `master` at `8eaf769`, `Synthesis.py`; for HEALPix, STL-Dev `HealpixUpdate` at `90eb1a9`, `Synthesis.py`. A synthesis looks for a field u whose statistics match those of a target. Step 1 does not compare synthesised fields with STL's (transfer document, Part II, §14.3), except in the one comparison of T6.1; this section fixes the definitions.

**Levels.** `Synthesis.py` has two levels. The user-level functions (`synthesize_from_maps`, `synthesize_from_stats`) build the operators (M-SYN-OPS) and call the mid-level ones (`optimize_from_maps`, `optimize_from_stats`), which build the target, the running field and the loss, and call L-BFGS. Two defaults differ between the levels: the seed (26 at the user level, none at the mid level) and the spectrum (in the loss at the user level, not at the mid level of `optimize_from_maps`). This section gives the user level.

**HEALPix** (task T5.2). `Synthesis.py` of `HealpixUpdate` differs from that of `master` by 869 changed lines (814 added, 55 removed), ignoring the CRLF line endings of `master`'s file. Most of them are two new syntheses by patches, not transferred (reference, Appendix B.3; decision on #163). In the functions of the two levels above, the changes only carry the geometry, and the formulas do not change:

- the number of pixel axes is read from the data (`NDIM_PIX`, one on HEALPix) instead of being 2;
- the fields of the synthesis are built from the target, or from the statistics' copy of the data (`new_like`), so that they carry its `nside` and its `cell_ids`;
- from statistics, the shape of the running field is read from `pix_shape`, Npix on HEALPix, instead of `N0`;
- the prefilter goes through the data type (`apply_bandlimit`): on a full HEALPix sky, a round trip through the spherical-harmonic transform; on a partial sky, nothing (OP-77);
- `synthesize_from_maps` takes `compute_PS` (None by default), decides it before any spectrum operator is built, and raises an error for `compute_PS=True` on data with NaN.

One change is not one of geometry: `synthesize_from_maps` of `HealpixUpdate` fixes OP-56 (`_contains_nan(init_running)`), while `synthesize_from_stats` keeps it (`init_running.isnan.any()`).

The numerical checks run in float64, in the parity container, on full skies at `nside` 8 (J = 2, L = 4), with `prefilter_Nyquist=False` and `compute_PS=False`. The optimisation is replaced by the identity unless said. They run on the sphere with the cache disabled: the defaults of the HEALPix wavelet operator are changed at run time for this purpose, since the user level gives no other way (M-SYN-OPS). They also run with STL's defaults where said.

### 5.1 Target — M-SYN-TARGET

From maps:

1. The target is promoted to `(Nb, Nc, …)` as in M-DATA-2D: a 3D array is one map of Nc channels, `(1, Nc, N1, N2)`, never a batch.
2. If it has no NaN and `prefilter_Nyquist=True` (the default), it is filtered by M-SYN-NYQ, before the standardisation: STL, and ESTEL 1.0.0. Since LF59 (decision of 25 November 2026) ESTEL does not filter the target: its statistics are those of the maps as given ("The target is not pre-filtered", below).
3. It is standardised (M-STD) with `mean_field` (True by default). With `mean_field=True`, one μ and one σ per channel serve the whole batch (formula below; `standardize="batch"` of M-STD): μ is the batch mean of the means, and σ² the batch mean of the second moments of the fields centred by that μ, so σ is the square root of a mean of variances, not a mean of standard deviations. With `mean_field=False`, μ and σ are those of M-STD, per map, and the number of running fields must be Nb.
4. Its statistics are computed on the standardised field, without a second standardisation, with the spectrum, with `norm="self"` and `ref_batch_mean=mean_field` (STL's `store_ref` and `norm_batch_mean`). The batch mean of its `mean` is then 0 and that of its `var` is 1, up to rounding. On 2D data `var` is not in the loss since LF59 (M-SYN-LOSS), and σ is a convenience scale: it has no effect on the result. This `var` is the normalised one (M-NORM). Since LF33, the raw `var` is the variance of each map about its own mean (M-COV): with `mean_field=True` and targets of different means, its batch mean is below 1, by the variance of the standardised means, and each running field takes the variance of a target about its own mean, not σ².
5. They are reweighted (M-SYN-LOSS) and flattened, with `mean_along_batch=mean_field`.

```latex
\mu_c = \frac{1}{N_b} \sum_b \langle x_{b,c} \rangle, \qquad \sigma_c^2 = \frac{1}{N_b} \sum_b \big\langle (x_{b,c} - \mu_c)^2 \big\rangle \qquad (\texttt{mean\_field=True})
```

From statistics: the target is a statistics object computed beforehand with `norm="self"`. Its normalisation, its `ref_batch_mean` and its standardisation are those the caller chose. In STL and in ESTEL 1.0.0, with `standardize=True`, each map was standardised on its own (M-STD), whatever `mean_field`. The synthesis only reweights and flattens it (step 5). **⚠ OP-72**

**In ESTEL since LF58** (decisions of 25 November 2026) there is one path: a synthesis from maps computes the statistics of the maps, `STOperator(data, J, standardize="batch").apply(data, norm="self", ref_batch_mean=True)` with `mean_field=True`, `standardize=True` and `ref_batch_mean=False` without it, and is the synthesis from these statistics. One target gives one trajectory and one result, whichever entry takes it, provided the statistics have the J and the number of bins of the entry from maps (M-SYN-OPS): these are the defaults of `STOperator` for running fields of the target's shape and the default J; with another `running_shape`, or with J given, the number of bins, and J with a smaller shape, are those that the manifest of the synthesis from the maps says. From statistics of several maps that were not standardised over the batch, or that were normalised by a reference of each map (`ref_batch_mean=False`, the default of `apply`), with `mean_field=True`, ESTEL warns, says how to compute them, and runs on them as they are. With a reference per map, which only `nbatch` = Nb can use, the field i is normalised by the reference of the map i, so it is tied to that map, which `mean_field` does not mean: from three white maps of amplitudes 0.5, 1.5 and 4 (32 × 32, three fields, 20 iterations), the fields have the standard deviations 0.46, 1.39 and 3.44, where the synthesis from the maps gives 2.12, 2.21 and 2.20. With `mean_field=False` nothing warns: each field is compared with its own map, and other settings than those of the entry from maps (`standardize=True`, `ref_batch_mean=False`) change the units and the weights of the loss, not what it is 0 on. They can slow the convergence. On the three maps above, with `standardize` True or `"batch"` and either reference, the fields have after 20 iterations the standard deviations 0.44 to 0.52, 1.38 to 1.45 and 3.49 to 3.54, for 0.49, 1.54 and 3.94. With `standardize="batch"` and a reference per map, 2D maps of the same amplitudes and of means −1.01, 1.55 and 4.05 give fields of means 1.33, 1.52 and 1.72 after 20 iterations and −1.05, 1.55 and 4.09 after 100; and at `nside` 8, a map of standard deviation 4.13 gives 2.51 after 20 iterations and 3.52 after 100, where the settings of the entry from maps give 4.04 and 4.13. With one map and `standardize=True` it does not warn: that is the standardisation over its batch (M-STD). Each covariance stays centred on the means of its own map (M-COV; LF85).

- **Checked, one path** (`tests/synthesis/test_entries.py`, float64): the same losses from maps and from their statistics, to 1e-12, and the same fields, for 1 and 3 targets, `mean_field` True and False, 1 and 2 channels (16 × 16, J = 2); measured, the two runs are equal bit for bit, over 10 iterations, in those 8 cases with the spectrum and without it. Against ESTEL before LF58, a synthesis from maps moves by rounding only (1e-13 on the losses of the eight reference configurations from maps).
- STL reweights the target's statistics in place. From statistics, the object of the caller is therefore modified: S3 and S4 stay multiplied by their weights, `mean_pre_std` and `std_pre_std` are replaced by their batch means if `mean_field=True`, and `compute_PS` is set to False if the spectrum is not used. A second synthesis from the same object has another target. **⚠ OP-70**
- **Checked** (32 × 32, J = 3, L = 4; 1, 2 and 3 targets; 1 and 2 channels; `mean_field` True and False): μ and σ as above (3 targets of different amplitudes: STL 1.857454, the formula 1.857454, the mean of the standard deviations 1.728709); |mean| ≤ 2.4e-17 and var = 1 exactly for one target; after one synthesis from statistics, the caller's S3 and S4 are multiplied by 3.5 and 12.25, and a second call starts from a loss of 1.6e2 instead of 0.96.
- **HEALPix.** As above, with one pixel axis: a target `(Npix,)` is `(1, 1, Npix)`, `(Nc, Npix)` is `(1, Nc, Npix)`, and `(Nb, Nc, Npix)` stays a batch. The means of the standardisation are plain means over the pixels (M-DATA-HEALPIX).
  - **Checked** (1, 2 and 3 targets; 1 and 2 channels; `mean_field` True and False): μ and σ are those of the formula above. For 3 targets of different amplitudes, STL's σ is 2.142642, and so is the formula's; the mean of the standard deviations is 1.993640. For one target, |mean| is 6.9e-18 and var − 1 is −1.1e-16. After one synthesis from statistics, the caller's S3 are multiplied by 3.5 (OP-70).
- **The target is not pre-filtered** (ESTEL, LF59), on a 2D grid of any shape since LF64. The running field has no power beyond the Nyquist disc (M-SYN-LOSS, "The projection"), and no statistic of the loss is meant to see it there: the wavelets do not cover the corners (OP-32) and the bins of the spectrum read the modes of the disc only (M-PS-FREQ). The 5 × 5 wavelets and the smoothing kernel, cropped in pixel space, respond slightly beyond the disc, so the statistics of a target with power in its corners carry a small contribution that the running field can only imitate, with more power inside the disc. Statistics outside the loss, the PDF for instance, are compared with the pre-filtered target.
  - **Measured** (24 December 2026, float64, before LF49, whose bins no longer read the modes just outside the disc). *In the loss:* the loss of the pre-filtered target against the target as given is 2·10⁻⁶ to 5·10⁻³ of the loss between two realisations (18 targets: Gaussian and lognormal, index 0 to 4, 32 × 32 to 128 × 128), the most on white targets, a tenth to three quarters of what 100 iterations leave there; coefficient by coefficient the shift is at most 0.6 of the scatter between realisations. *In the result* (64 × 64, 100 iterations, three seeds, with the spectrum): the variance inside the disc over the target's, for a target as given and for the same target pre-filtered by the caller, is 1.06 and 1.01 (Gaussian, index 0), 1.10 and 1.03 (lognormal, 0), 1.06 and 1.01 (lognormal, 1), 1.02 and 1.01 (lognormal, 2), 1.006 and 1.000 (Gaussian, 2), with a scatter of 0.003 to 0.012. The excess is at the smallest scales: at the radial frequencies 24 to 31 of 32 the power is 18 and 23 % above the target's on the two white targets, 7 and 8 % once pre-filtered. The convergence is the same.
  - **A target that is not square** was still pre-filtered between LF59 and LF64 (proposed decision of 24 December 2026), because the cut of 1.0.0 (OP-54) removed on the longer axis frequencies that the wavelets and S2 see. With the cut of LF64 the reason is gone, and so is the exception. **Measured** (29 December 2026, float64, J = 3, 100 iterations, with the spectrum, one Gaussian target per seed, three seeds): the variance of the synthesis inside the physical disc over the target's, for a target as given, and in brackets for a target pre-filtered by the caller, is

    | shape | index 0 | index 2 |
    | --- | --- | --- |
    | 32 × 64 | 1.07 to 1.09 (1.02 to 1.04) | 1.01 to 1.02 (1.00 to 1.01) |
    | 64 × 32 | 1.07 to 1.09 (1.02 to 1.04) | 1.00 to 1.01 (0.99 to 1.00) |
    | 32 × 128 | 1.07 (1.00 to 1.01) | 0.99 to 1.01 (0.99 to 1.00) |
    | 32 × 32 | 1.05 to 1.11 (1.01 to 1.06) | 1.00 to 1.03 (1.00 to 1.02) |

    A rectangle behaves as a square: what is left is the contribution of the corners, above. With the cut of 1.0.0, in the same runs, a target as given took 1.68 to 1.69 times its variance inside that cut at 32 × 64 and 2.59 to 2.68 at 32 × 128 (index 0), 1.11 to 1.12 and 1.27 to 1.32 (index 2); and with the target pre-filtered by it, the synthesis had 0.48 to 0.51 and 0.25 to 0.26 of the target's variance inside the physical disc (index 0), 0.86 to 0.90 and 0.73 to 0.77 (index 2): the scales that the cut removed on the longer axis.
  - So the contribution of the corners is small in the loss, and about one point of variance at index 2, and not negligible in the power of the smallest scales of a target of index 0 or 1. The decision of 25 November 2026 foresees that the target can then be filtered where the filter is defined; the maintainer has not settled it with these numbers (card LF59, "To decide"). Until then, a caller who wants it gives the pre-filtered maps.
- **Source:** `optimize_from_maps`, `optimize_from_stats`, `standardize`.

### 5.2 Running field — M-SYN-INIT

- **Shape:** `(nbatch, Nc, …)`, with the target's spatial shape unless `running_shape` is given.
- **Start, in STL and in ESTEL 1.0.0:** a Gaussian white noise w of unit variance, or `init_running` if given; then M-SYN-NYQ, if `prefilter_Nyquist=True`. ESTEL always pre-filters a 2D start, with no switch (OP-122).
- **Start, in ESTEL since LF59** (card LF59; proposed decision of 24 December 2026, `docs/register/decisions.md`). A start that is given (`init`) is used as it is, then pre-filtered, as above. The Gaussian start is the same white noise w, of the same seed, no longer used as it is: on 2D data it is coloured by a power law fitted on the target, on its binned spectrum when the loss holds it ("Power law") and on its S2 otherwise ("Without a spectrum"), then pre-filtered (M-SYN-NYQ); on HEALPix data it is scaled to the variance of the target ("On HEALPix data"). A white start on a target of steep spectrum spends its first iterations removing the small scales and building the large ones ("Measured"). The manifest of a run says which start it used, with β and ln A of each channel (`manifest["start"]`).
- **Power law.** For each channel, with PS\_b the binned auto spectrum of the standardised target (M-PS-2D with M-PS-FREQ; the square of σᴾˢ of the target's reference, M-NORM: its batch mean with `ref_batch_mean`, that of each map otherwise) and f\_b = c\_b the centres of its n\_b bins in cycles per pixel, the start has the spectrum P(f) = A f^(−β):

```latex
\beta = \min\Big(-\frac{\sum_b (\ln f_b - \overline{\ln f})\,(\ln PS_b - \overline{\ln PS})}{\sum_b (\ln f_b - \overline{\ln f})^2},\; 4\Big), \qquad
M_b(\beta) = \frac{1}{Z_b} \sum_{\mathbf{k} \neq 0\ \text{kept}} W_b(\mathbf{k})\, |\mathbf{f}(\mathbf{k})|^{-\beta}, \qquad
\ln A = \max_b \big(\ln PS_b - \ln M_b(\beta)\big)
```

```latex
\hat u_0(\mathbf{k}) = \sqrt{A}\; |\mathbf{f}(\mathbf{k})|^{-\beta/2}\; \hat w(\mathbf{k}) \quad (\mathbf{k} \neq 0), \qquad \hat u_0(0) = \hat w(0), \qquad |\mathbf{f}(\mathbf{k})| = \sqrt{(k_1/N_1)^2 + (k_2/N_2)^2}
```

  - **The index** β is the least-squares slope of ln PS\_b on ln f\_b over the bins, each bin with the same weight; the bars are means over the bins. It is at most 4, the steepest index of the study below: the law is extended beyond the bins, down to the lowest frequency of the grid, and the spectrum of a smooth target, which is no power law, has a slope of 7 or more over the bins, which would put there a power that the target does not have ("Measured", "A smooth target"). With the index held at 4, A is still the smallest amplitude that puts the law at or above every bin.
  - **The lift.** M\_b(β) is the binned spectrum (the `fft` estimator of M-PS-FREQ, written on the full plane, with its windows W\_b and normalisations Z\_b) expected of a Gaussian field of spectrum |𝐟|^(−β) after the pre-filter: the sum runs over the modes that M-SYN-NYQ keeps, all within the ½ cycle per pixel of M-PS-FREQ, the zero mode left out. A is the smallest amplitude for which the binned spectrum expected of the start, A M\_b(β), is at least PS\_b in every bin: it equals PS\_b in one bin and exceeds it in the others, with no margin beyond. The start is therefore never below the target's spectrum as the loss sees it: the normalised spectrum of the start, PS\_b(u₀) / PS\_b, which the loss compares with 1, is at least 1 in expectation in every bin. It is the maintainer's choice of 23 December 2026: a start above the target's spectrum at every scale, from which the synthesis removes power, in the spirit of a maximum-entropy model. The lift is on the bins, the smooth curve that the loss constrains, not on the periodogram of the target, whose sample noise it would follow: at one radial frequency the target's power can exceed the start's ("Measured"). Below the first bin and above the last, where the bins do not reach (f\_min and f\_max of M-PS-FREQ), nothing is compared: the start has there the power of the law extended, which nothing guarantees to be above the target's.
  - **The grid.** The bins, their windows and the modes kept are those of the running fields. Their centres in cycles per pixel are those of the target's bins at equal J, J\_min and n\_b (M-PS-FREQ), so the index β is the same on running fields of another shape (`running_shape`), where M\_b(β), and with it A, is computed on their grid. Since LF64 the modes kept are, but for the zero mode, those that the bins read, on a grid of any shape (M-SYN-NYQ), so that no bin is partly empty: with β = 0, 2 and 3 and J = 3, M\_b on 32 × 48, 32 × 64 and 32 × 128 pixels is its value at 32 × 32 within 0.07 % in every bin. With the cut of 1.0.0 (OP-54), 796 of the 1,595 modes at 32 × 64, the last bin held 0.82, 0.56 and 0.21 of that value (β = 2).
  - **Channels and batch.** One law per channel, from its auto spectrum; the channels of w are independent, so the start has no cross-spectrum. With a reference per map (`ref_batch_mean=False`), one law per running field. In the manifest, β and ln A are nested lists of shape (N\_r, N\_c): one entry per row of the target's reference (one row with `ref_batch_mean`) and per channel.
  - **The zero mode** of the start is that of w: the mean of the start is not fitted.
  - **Its variance** is not 1: it is that of the law inside the disc, above the target's by the lift and by the power the law puts on the scales that the bins do not reach. Nothing else bounds it than the index, at most 4: measured, 1.0 to 2.8 times the target's on the targets of the study, 4 to 6 times on smooth targets at 64 × 64, and 34 times on the same at 128 × 128 ("A smooth target").
  - When a bin of the target's spectrum is not positive, where no logarithm exists, the start is that of "On HEALPix data", pre-filtered.
- **Without a spectrum** in the loss, on 2D data (`compute_PS=False`, statistics that hold no spectrum), the law is read from S2 (LF59; proposed decision of 24 December 2026). With S2\[j\] the auto S2 of the target averaged over the orientations (the squares of σ of its reference, M-NORM; one orientation at the low-pass scale J), and G\_j(𝐤) what the scale j reads of a mode of unit power, the start has the spectrum P(f) = A f^(−β), as with the spectrum, with

```latex
M_j(\beta) = \frac{1}{N_1 N_2} \sum_{\mathbf{k} \neq 0\ \text{kept}} G_j(\mathbf{k})\, |\mathbf{f}(\mathbf{k})|^{-\beta}, \qquad
\text{slope}_{0 \le j < J}\big(\ln S_2[j] - \ln M_j(\beta)\big) = 0, \qquad
\ln A = \max_{0 \le j \le J} \big(\ln S_2[j] - \ln M_j(\beta)\big)
```

```latex
G_j(\mathbf{k}) = \prod_{i<j} \big|\hat s(2^i \mathbf{f})\big|^2 \; \frac{1}{L} \sum_\ell \big|\hat\psi_\ell(2^j \mathbf{f})\big|^2 \quad (j < J), \qquad
G_J(\mathbf{k}) = \prod_{i<J} \big|\hat s(2^i \mathbf{f})\big|^2
```

  with ŝ and ψ̂\_ℓ the transfer functions of the smoothing kernel and of the wavelets (M-SMOOTH-2D, M-WAV-2D). M\_j(β) is the S2 expected of a Gaussian field of spectrum |𝐟|^(−β) inside the disc: the aliases of each downsampling add in power, since its modes are independent. The slope is the least-squares one over the wavelet scales. The index is held between −4 and 4, the nearer bound when the slope vanishes outside: 4 as with the spectrum; below −4 the highest frequencies dominate M\_j at every scale, and S2 no longer tells one index from another. It is found by bisection, and is 0 with J = 1, where no slope exists. The bisection takes the slope to fall as β grows. With the cut of LF64 it does, over 33 indices from −4 to 4, on grids whose shorter side is 16, 32 or 64, at aspect ratios 1, 2, 4 and 8, for every J from 2 to log₂ of that side less one, and at 128 × 128 with J = 6: the index of an exact law is read to 1e-3. From J = 7 it fails near −4: 0.20 to 0.23 off at J = 7 on 256 × 256, 256 × 512, 256 × 1,024 and 512 × 512, and 0.64 at J = 8 on 512 × 512. (With the cut of 1.0.0, OP-54, it also failed near the bounds on long grids, by up to 0.78.) A is computed for the index found, so the lift holds in every case: only the start and the filter are a little less well suited. A is the smallest amplitude for which the S2 expected of the start is at least the target's at every scale, the low-pass scale included, which holds the largest scales; it equals it at one. The preconditioning takes the same law (M-SYN-PRECOND).
  - **It replaces the fallback** of 25 November 2026 on 2D data, a band-limited white noise whose variance inside the disc is the target's, "from S2 with LF6's low-pass term": the amplitude still comes from S2 with its low-pass term, `var_ref` enters nowhere, and the start has the target's slope besides. That fallback is what the law gives with J = 1.
  - **Measured** (24 December 2026, float64). Over 400 Gaussian fields of 32 × 32 pixels (J = 3) of index 0, 2 and 4, the mean S2 is 0.99 to 1.00 times A M\_j(β) at every scale, within 1.5 standard errors. The index read from S2 and the one of the spectrum, at 64 × 64: 0.18 and 0.18, 2.12 and 2.16, 3.07 and 3.16, 4.00 and 4.00 on Gaussian targets of index 0, 2, 3 and 4; within 0.21 of each other on 16 targets (64 × 64 and 128 × 128, Gaussian and lognormal). Syntheses without the spectrum at 64 × 64, one per target, from this law with its preconditioning, against the white noise of the target's variance without one, loss after 10 / 30 / 100 iterations: 3.0 / 0.90 / 0.36 against 5.2 / 1.8 / 0.47 (Gaussian, index 0); 4.3 / 0.94 / 0.34 against 12.9 / 2.8 / 0.41 (lognormal, index 0); 14.6 / 1.9 / 0.55 against 20.7 / 2.3 / 0.60 (lognormal, 2); 16.6 / 3.1 / 1.04 against 57 / 5.9 / 1.07 (lognormal, 3); 4.0 / 1.4 / 0.77 against 48.7 / 13.2 / 0.90 (Gaussian, 4).
- **On HEALPix data,** and on 2D data when a value the law is fitted on is not positive: the white noise w, pre-filtered where the geometry has a pre-filter, then multiplied by one factor per channel, so that the variance of the batch about its mean equals the variance of the target (the batch scaled together, not each field: decision of 25 November 2026):

```latex
u_0 = s_c\, P(w), \qquad s_c^2 = \frac{\overline{v_c}}{\frac{1}{n}\sum_{i=1}^{n} \big\langle (P(w)_{i,c} - m_c)^2 \big\rangle}, \qquad m_c = \frac{1}{n} \sum_{i=1}^{n} \big\langle P(w)_{i,c} \big\rangle
```

  with P the pre-filter, n the number of running fields (`n_batch`), ⟨·⟩ the mean over the pixels, and v̄\_c the mean of `var_ref` (M-NORM) over the rows of the target's reference. From maps, v̄\_c is 1 for a single target, or with `mean_field=False`; with `mean_field=True` and targets of different means it is below 1 (M-SYN-TARGET, item 4), and the start has that variance. The fields keep their fluctuations about the batch. `var_ref` is the right quantity on HEALPix data, where `var` stays in the loss (M-SYN-LOSS, "Families").
  - **The centring** is that of the pooled variance of M-SYN-TARGET, about the mean of the batch m\_c, not about the mean of each field, which is what `var` measures since LF33 (M-COV): with several running fields the mean of their own variances is below v̄\_c by the variance of their means, about 1 % at 16 × 16 (0.1511 for 0.1526 with two fields). It is the batch scaled together, as decided.
- **Measured** (study of LF59 and LF70, 23 and 24 December 2026; the engine's loss and L-BFGS, float64; its report, scripts and raw results are outside the repository, with the notes of the autonomous run: `LF59-LF70.md`, `lf59_lf70_study.py`, `lf59_lf70_tables.py`, `lf59_smooth_target.py`; before LF49, with the binning of M-PS-2D, whose rounding moves the lowest bin of a steep spectrum by about 14 %: not measured again): 40 periodic targets, Gaussian fields g of spectrum k^(−β) and exp(g), β = 0, 2, 3 and 4, at 64 × 64 (J = 4, 3 seeds) and 128 × 128 (J = 5, 2 seeds), L = 4, 300 iterations each, one running field. The level of reference is the loss between the target and an independent realisation of its process (the median over 16 of them).
  - **The white start** on Gaussian targets of index 4 starts at 2,000 (64 × 64) and 65,000 (128 × 128) times that level, and needs 66 and 140 evaluations of the loss to come to a tenth of it; **the power law** starts at 1 to 2 times that level and needs 29 and 52. At index 3: 33 and 44 evaluations against 17 and 23. At index 2: 19 and 22 against 14 and 14. At index 0 the two starts need the same evaluations, within 3. On the exponentials of such fields, at index 4: 27 and 48 against 17 and 38.
  - **The lift costs nothing:** the fitted law without it needs the same evaluations, within 2. **A margin does not help:** a start with twice the lifted power needs up to 76 % more evaluations on white targets (41 against 23 at 128 × 128), and fewer on one group of targets only, by 1.
  - **The spectral start** of 25 November 2026 (the binned spectrum itself, interpolated in ln k between the bin centres and constant beyond them) has, on targets of index 3 and 4, 0.10 to 0.51 of the variance of the target: the bins start at k\_min = N\_max / (√2 · 2^(J−1)), so it lacks the largest scales. It needs 52 and 98 evaluations on the Gaussian targets of index 4.
  - **The fit.** β is 0.02, 1.99, 2.97 and 3.95 for the Gaussian targets at 64 × 64 (−0.00, 1.98, 2.98, 3.97 at 128 × 128), and the lift multiplies the amplitude of the fit by 1.05 to 1.28. Against the periodogram of the target, one radial frequency at a time, the lifted law is below it at 18 to 43 % of the radial frequencies, by a factor 0.71 at worst on average over a group of targets; with twice its power it is above at every radial frequency.
  - **A smooth target**, which is no power law: six Gaussian blobs of width 3 pixels on 64 × 64 pixels, alone or with a white noise of 10⁻³ (three targets, measured after the independent review of this entry). The slope over the bins is 7.2 to 7.5. With that index the start has 600 to 1,300 times the variance of the target, and the loss after 10 iterations is 2.4·10⁶ to 1.9·10⁷, where the white start gives 2.6·10⁴ to 8.7·10⁴; after 100 iterations, 116 to 4,400 against 17 to 56. With the index held at 4: 2.0·10³ to 6.1·10³ after 10 iterations, 8 to 34 after 100. Held at 3: 3.0·10³ to 9.1·10³, and 15 to 42; at 5: 1.1·10⁴ to 4.5·10⁴, and 10 to 27; at 6: 5.8·10⁴ to 1.9·10⁵, and 17 to 108. After 300 iterations every start is at 0.6 to 4. Hence the index at most 4. The 40 targets above were run without this bound: three of them have a slope above 4 (4.05, 4.15 and 4.24), which it brings to 4. **The bound does not settle every smooth target:** the same blobs on 128 × 128 pixels (two targets; slope 5.2 and 5.4) have a spectrum curved over the bins, so the law, lifted above every bin, is far above it at the low frequencies: with the index held at 4 the start has 34 times the variance of the target, and the loss is above that of the white start, 5.0·10⁵ and 4.3·10⁴ after 10 iterations against 8.1·10⁴ and 6.0·10³, 113 and 11 after 100 against 36 and 5.4, 2.4 and 1.6 after 300 against 1.1 and 1.0 (held at 3: 2.0·10⁴ and 1.1·10⁴ after 10 iterations, 46 and 8.1 after 100). On such targets the start of this entry alone is slower than the white start; with the preconditioning of card LF70, which builds on this start, the synthesis is faster than from the white start on all five smooth targets. Targets whose spectrum is neither a power law nor smooth (a break, a peak) were not measured.
- **Not standardised.** The running field is in the standardised units of the target, and it is never standardised itself: the loss compares its `mean` with 0 and, but on 2D data since LF59, its `var` with 1 (M-SYN-LOSS). In STL and in ESTEL 1.0.0, after the pre-filter, the start has a variance below 1, close to the fraction of modes that the filter keeps (M-SYN-NYQ). **⚠ OP-73**
- **Missing data:** the missing pixels of the running field are set to 10¹⁰, and their gradient is set to 0 at every iteration, so they never move; they are NaN in the result. **⚠ OP-53** After 1.0.0 (reference, §10.1, LF47).
- **Randomness:** STL seeds the global generator of PyTorch (`seed`, 26 by default in the user-level functions, no seeding by default in the mid-level ones), then draws the whole batch in one call, `torch.randn((nbatch, Nc, N1, N2))`, in the dtype and on the device of the running operator; nothing else is drawn between the seeding and this call. ESTEL uses explicit keys (reference, §3.1, rule 5). **⚠ OP-55**
- **Taper.** An earlier list of open points mentioned a Tukey taper of the Gaussian start on non-periodic axes. STL's syntheses at the frozen commits apply none; the only cosine taper is the border mask of the spectrum estimator. **[to verify]** whether it comes from another code base (STL-Dev-MPI) and should be reproduced. After 1.0.0 (reference, §10.1, LF47).
- **Checked** (same cases as M-SYN-TARGET): the start of a default synthesis of STL is the pre-filter of `torch.randn((nbatch, Nc, N1, N2))` drawn after `torch.manual_seed(26)`, to 8.9e-16; its variance is 0.77 to 0.78 at 32 × 32, where the filter keeps 795 modes of 1024.
- **Checked, the start of LF59** (`tests/synthesis/test_start.py`, float64): on bins that follow A f\_b^(−β) exactly, the fitted index is β to 1e-12, and on any bins it is the least-squares slope; with M-PS-FREQ written on the full plane, A M\_b(β) is at least PS\_b in every bin and equals it in one, to 1e-12 (32 × 32 with J = 3, 16 × 24 with J = 2). On a red target of 32 × 32 pixels, the start of a synthesis equals the definition above, mode by mode, to 1e-11 of its largest mode, with no power beyond the disc, and A M\_b(β) is at least the binned spectrum of the standardised target, computed by the operator, with equality in one bin to 1e-10. Without a spectrum, on two maps of two channels of 16 × 16 pixels (J = 2) with a reference per map, the gains G\_j are measured mode by mode through the operator, as the S2 of cosines averaged over two phases, with no use of its kernels: the S2 so expected of the start has the target's slope over the wavelet scales and is at least the target's at every scale, with equality at one, to 1e-9, and the start equals the definition mode by mode to 1e-11. The same at 16 × 24. A single scale gives the index 0; indices of 2.5 and −3 are found to 1e-9, and 7 and −90 give the bounds 4 and −4. On HEALPix data (`nside` 4, 1 and 2 running fields) the variance of the start is the target's to 1e-12, and, for three targets of different means, the batch mean of `var_ref`, below 0.5. Bins of slope 7 give the index 4, with the law meeting them at the first bin. With a reference per map, two maps of two channels at 32 × 32 and running fields of 16 × 16 pixels have four laws, each lifted on the grid of the running fields to 1e-10. The manifest says `power_law` (2D, with the spectrum or without it), `white` (HEALPix) or `given`; a resumed run repeats what its checkpoint holds, and says `unknown` for a checkpoint that holds nothing of the start, with the same losses. A given start is unchanged. Not tested: a target with a bin, or an S2, that is not positive.
- **HEALPix.** Shape `(nbatch, Nc, Npix)`. From maps, on a full sky without a mask, PyTorch's generator draws other numbers between the seeding and the start. healpix-analyse's convolution (`HealPixConv`) draws its learnable weights when it is built (`kaiming_uniform_`, L × 2 × K² = 200 uniform numbers), and `set_kernel` then overwrites them. STL builds each convolution at its first use, and the target's statistics build the J convolutions of the target operator after the seeding. So, from maps, the start is drawn after J × 200 uniform draws. From statistics, the running operator builds its convolutions after the start, which is then drawn right after the seeding, as above. With a mask, the convolutions that build the masks run when the operator is built, before the seeding (#164). **⚠ OP-99** In ESTEL since LF59, the Gaussian start on HEALPix data is that of "On HEALPix data": the white noise, scaled to the variance of the target, with no pre-filter (OP-77).
  - **Checked:** from maps, in the six cases of M-SYN-LOSS, the start equals `torch.randn((nbatch, Nc, Npix))` drawn after `torch.manual_seed(26)` and J × 200 uniform draws (difference 0). A `randn` right after the seeding differs from it by up to 5.3. From statistics, the start equals that plain `randn` (difference 0).
- **Source:** `ScatteringMatchModel.__init__`, `optimize_from_maps`, `optimize_from_stats`.

### 5.3 Nyquist pre-filter — M-SYN-NYQ

In the 2D Fourier plane, with integer frequencies (k₁, k₂), where kᵢ runs over the Nᵢ values of the discrete Fourier transform (−Nᵢ/2 included when Nᵢ is even), the modes beyond ½ cycle per pixel, (k₁/N₁)² + (k₂/N₂)² > 1/4, are set to 0 (ESTEL, since LF64; decision of 25 November 2026):

```latex
\hat y(k_1, k_2) = \hat x(k_1, k_2)\; \mathbb 1\Big[4\,\big(k_1^2 N_2^2 + k_2^2 N_1^2\big) \le N_1^2 N_2^2\Big]
```

- **A disc in physical frequency,** the same cut in every direction whatever the shape: an ellipse in mode numbers. It is where the coverage of the wavelets ends, since the same kernel serves both axes. The modes kept are those that the bins of the spectrum read, with the mean (M-PS-FREQ, "Modes kept"): 1,595 of 2,048 at 32 × 64.
- **In integers,** as written, so that a mode on the circle is kept whatever the rounding.
- The modes on the circle are kept: (±N₁/2, 0) and (0, ±N₂/2) for even sides, and at some sizes others off the axes, as (±6, ±8) and (±8, ±6) at 20 × 20. The mode 0 is kept, so the mean is unchanged.
- The set of kept modes is symmetric under k → −k, so the filtered field is real; STL takes the real part of the inverse transform. The filter is a projection: applying it twice changes nothing.
- It acts on the last two axes, on every batch element and channel alike.
- In ESTEL since LF59 it acts on the running field only, at its start (M-SYN-INIT) and at every evaluation of the loss (M-SYN-LOSS, "The projection"), and never on the target (M-SYN-TARGET). The disc is the scale space of the synthesis model: the only scales where the running field has power, and those the loss constrains, by S2, the spectrum and `mean`. LF59 also foresees the filter as a kernel, a convolution in pixel space, with which "no power beyond the disc" would hold approximately only: not implemented.
- It removes the corners of the frequency square, which no wavelet covers (OP-32). It keeps a fraction of the modes that tends to π/4 for a large field, whatever its shape: 195 of 256 at 16 × 16, 795 of 1024 at 32 × 32.
- **STL and ESTEL 1.0.0** cut at the mode number of the shorter side on both axes, k₁² + k₂² > (min(N₁, N₂)/2)²: on the longer axis of a rectangular field, at a lower spatial frequency. **⚠ OP-54** On a square field it is the same set of modes, as written.
- **What changes on square fields** (proposed decision of 29 December 2026, `docs/register/decisions.md`). ESTEL 1.0.0 computed its test on float64 frequencies, `fftfreq(N, d=1/N)`, whose rounding lost modes on the circle, which its definition keeps, at 35 of the sizes from 1 to 1,024: 98, 196, 206, 214, 322, 374, 392, 394, 412, 428, 474, 478, 498, 506, 644, 694, 748, 778, 784, 788, 824, 834, 850, 856, 886, 948, 956, 958, 982, 996, 998, 1002, 1006, 1012 and 1018. At 98 the frequency −49 is −49.000000000000014, and (−49, 0) and (0, −49) were removed; at 374, 394, 748, 778, 788, 850 and 1,018, modes off the axes too. The integer test keeps them. At these sizes the values of a synthesis change: at 98 × 98 (J = 2, one white target and one of index 2), the field after 20 iterations moves by 3.2 % and 1.1 % of its standard deviation. At every other square size up to 1,024, powers of two among them, the modes kept are the same, and the values with them, bit for bit.
- **Checked, STL and ESTEL 1.0.0:** against their definition written in NumPy, on 16 × 16, 32 × 32, 16 × 24, 24 × 16, 15 × 15, 15 × 20 and a `(2, 3, 16, 16)` batch: largest difference 8.9e-16. Modes on the circle kept and corners removed (16 × 16); idempotent to 5e-16; mean unchanged to 3e-17; on 16 × 24, the largest kept mode number on the long axis is 8.
- **Checked, ESTEL since LF64** (`tests/synthesis/test_start.py`): against the definition above written in exact fractions, on 16 × 16, 20 × 20, 32 × 32, 16 × 24, 24 × 16, 15 × 15, 15 × 20 and 12 × 40, to 1e-13; on 16 × 24, 295 modes, up to the Nyquist mode of each axis; the modes of the bins of the spectrum, on five shapes; the modes of 1.0.0 on square sizes of 15, 16, 20, 32 and 64; the modes on the circle at 98 and 196. 22 syntheses of square fields of 15 to 64 pixels per side (float32 and float64, with and without the spectrum, several channels and maps, from maps and from statistics) are bit-identical before and after LF64.
- **HEALPix.** `HealpixUpdate` band-limits HEALPix maps through the spherical-harmonic transform of healpix-analyse, not by this filter; ESTEL synthesises full-sky HEALPix fields without a prefilter, and without the spectrum in the loss. **⚠ OP-77** With `prefilter_Nyquist=True`, the data type does the band-limit (`apply_bandlimit`): `HEALPixSHT.map2alm`, then `alm2map`, on a full sky only. A partial sky is returned unchanged. Not checked numerically: it is out of the scope of 1.0.0.
- **Source:** `apply_nyquist_filter`.

### 5.4 Loss — M-SYN-LOSS

With Φ(u) the flattened statistics of the running field, computed with `norm="ref"` (STL's `load_ref`) and the target's reference, without standardisation, and with w the weights:

```latex
\mathcal L(u) = \sum_i \big\lvert w_i\, \Phi_i(u) - w_i\, \Phi_i(x_{\text{target}}) \big\rvert^2
```

- **Families.** Φ holds `mean`, `var`, S1, S2, S3, S4 and, in the periodic case, PS (M-SYN-OPS), in the order of M-FLAT, without the structural NaN. `mean` and `var` are in the loss: they are what ties the mean and the variance of the running field to those of the standardised target. **In ESTEL since LF59, `var` is out of the loss on 2D data** (decision of 25 November 2026), with the weight 0, and stays in the statistics. It was the only statistic of the loss that sees beyond the Nyquist disc, where the running field now has no power ("The projection"); inside the disc the power is constrained by S2 in every wavelet band and at the low-pass scale, and by the spectrum, and the zero mode by `mean`. **On HEALPix data `var` stays in the loss** (proposed decision of 24 December 2026): ESTEL has no band limit there before LF24 (OP-77), and `var` is all that holds the scales the wavelets do not see.
  - **Measured** (24 December 2026, float64). *2D*, 64 × 64, 200 iterations, five targets of index 0 to 4, with and without the spectrum: without `var` the loss, as a share of the loss between two realisations, is the same at 10, 30, 100 and 200 iterations within 11 % either way, and the variance inside the disc moves by 0 to 3 points (0.94 to 1.02 of the target's with `var`, 0.91 to 1.03 without). *HEALPix*, `nside` 16, 200 iterations: from a white start of three times the target's amplitude, on a white target, the result has 1.00 times the target's variance with `var` and 1.62 times without, with the same loss (0.037 and 0.031); on a red target, 1.01 and 1.12.
- **The projection** (ESTEL, LF59; decision of 25 November 2026). On 2D data the loss is computed on a field with no power beyond the disc at every evaluation: 𝓛(P(u)), with P the pre-filter of M-SYN-NYQ. With the preconditioning (M-SYN-PRECOND), which applies whenever the power law exists, its filter is 0 beyond the disc and does it at no further cost; without it, P is applied, one pair of FFTs per evaluation. In ESTEL 1.0.0 the start alone was filtered, and the gradients leaked beyond the disc through the 5 × 5 wavelets and the smoothing kernel, cropped in pixel space: measured, 5·10⁻⁴ to 1.3·10⁻² of the variance of the field after 100 iterations from a white start (64 × 64, three targets, with the spectrum), and up to 2.5·10⁻² without the spectrum. HEALPix fields have no pre-filter and are not projected.
- **Weights.** w = 1, except 3.5 for S3 and 3.5² for S4 (`adhoc_weights`, the default). They multiply the statistics of both fields before the flattening, so a difference in S3 counts with 3.5² in the loss, and one in S4 with 3.5⁴. **⚠ OP-51** ESTEL always applies them, with no switch (OP-122). On 2D data it also gives `var` the weight 0 ("Families"); the manifest of a run holds the weights.
- **Vector.** The complex form of M-FLAT; |·| is the complex modulus. Since |z|² = (Re z)² + (Im z)², the loss is the squared Euclidean norm of a complete real vector: the real and the imaginary parts of every coefficient, those of S1, S2 and PS included. `to_vector` of ESTEL stays STL's `to_flatten(flatten_complex=True)`, as in STL (transfer document, Part IV, §22, "The vector of the synthesis loss"): it leaves out the imaginary parts of S1, S2 and PS, which are null for the auto terms and not for the cross-channel terms of S1 and S2. With one channel the two vectors give the same loss; with cross-channel terms they do not, and the loss of 1.0.0 is the complete one. **⚠ OP-39** Since LF20, the statistics being the canonical set, Φ holds the canonical coefficients, and the loss is the squared distance between two vectors of `to_vector`, weighted (M-CANON, §1.16, "The vector"): each group of equal coefficients counts once, where the loss of 1.0.0 counts each of its entries, so the value of the loss and the trajectory of L-BFGS change. The losses, the variances of the results and the numbers of evaluations measured in this section for LF59 and LF70 are those of the loss before LF20 and LF49, but where dated 29 December 2026: not measured again.
- **Gradient.** STL writes |z|² as `abs() ** 2`; PyTorch's gradient of it is 0 at z = 0, as that of (Re z)² + (Im z)².
- **Batch.** With `mean_field=True`, every family is averaged over the batch, for the target and for the running fields, before the comparison: the number of running fields need not be that of the targets. With `mean_field=False`, the sum also runs over the batch, and the two numbers must be equal.
- **From statistics.** In STL and in ESTEL 1.0.0, when the target is given as statistics rather than as fields, the same loss, divided by the target's Nb (not by `nbatch`) if `mean_field=True`. The factor does not move the minimum, but it scales the gradient, hence the first step of L-BFGS and what its tolerances mean. **⚠ OP-71** **Since LF58** (decision of 25 November 2026) ESTEL never divides it: the loss is the formula above from statistics as from maps.
- **The intensive loss** (LF58; decision of 25 November 2026) is the loss divided by the number of real terms it sums, so that syntheses with other scales, orientations, channels or families compare: the length of the vector ("Vector"), without `var` where its weight is 0, times Nb without `mean_field`. 1,225 terms at 32 × 32 with one channel, J = 3, L = 4 and the spectrum; 4,877 with two channels. A result gives it for each iteration (`intensive_losses`), and its manifest the number of terms (`n_terms`). The weights are in it: it is not a mean squared error of the coefficients.
  - **Its reference level** is the sample noise of the statistics, its value between two independent draws of the process of the target. **Measured** (30 December 2026, float64, one running field, 23 configurations: Gaussian fields of index 0 to 4 and exponentials of such fields, 32 × 32 to 128 × 128, one and two channels, with and without the spectrum; full skies at `nside` 8 and 16, a white noise plus one coarser by a level, and their exponentials; 10 other draws each): the median over the draws is 6·10⁻³ to 3·10⁻² for the Gaussian 2D fields, 9·10⁻³ to 3·10⁻² on the sphere, and 0.08 to 2 for the exponential 2D fields, whose draws differ by up to 10² when one holds a rare peak; the smallest of all draws is 5·10⁻³.
  - **Typical values,** in the same runs: 6·10⁻⁴ to 1.3·10⁻² after 10 iterations, 2·10⁻⁴ to 2.7·10⁻³ after 30, 4·10⁻⁵ to 1.2·10⁻³ after 100, 1·10⁻⁵ to 1·10⁻³ after 200. So, as a guide: **above about 10⁻² the synthesis has likely not converged**, being as far from the target as another draw of a Gaussian process; **below about 10⁻³ it likely fits the target's own sample noise**, being closer to it, by a factor of about 5 or more, than any draw measured. For a strongly non-Gaussian process the level between draws is higher: compute it for the process, when several draws exist.
- **Checked** (same cases as M-SYN-TARGET): the value STL gives to L-BFGS at the start equals the formula above, computed from statistics obtained without `Synthesis.py`, to 5e-16 relative in the four cases from maps (for one target: 5.3935191911, on 768 complex coefficients: 1, 1, 12, 12, 96, 640 and 6 for `mean`, `var`, S1, S2, S3, S4 and PS) and to 3e-16 in the two from statistics, with the division by Nb. Without the weights the loss would be 2.51 instead of 5.39. With two channels: the complex form (3038 coefficients) and the complete real vector (6076) give the same loss to 1e-16, and `to_flatten(flatten_complex=True)` (5982) a loss 4.9 % smaller; with one channel the two agree to 2e-16. The gradient at the start is finite.
- **HEALPix.** The same loss, `var` included in ESTEL too ("Families"). Φ holds `mean`, `var`, S1 to S4, without PS (`compute_PS=False`, OP-77).
  - **Checked** on six cases from maps:
    - one target in a batch of 1, and in a batch of 2;
    - 3 targets for 2 running fields;
    - 2 targets with `mean_field=False`;
    - one target of 2 channels;
    - 2 targets of 2 channels with `mean_field=False`.

    The value STL gives to L-BFGS at the start equals the formula, computed from statistics obtained without `Synthesis.py`, to 8e-16 relative. For one channel at `nside` 8 there are 322 complex coefficients: 1, 1, 8, 8, 48 and 256 for `mean`, `var`, S1, S2, S3 and S4. The check from statistics (`mean_field` True and False) agrees to 0, with the division by Nb. With two channels, the complex form (1268 coefficients) and the complete real vector (2536) give the same loss (5.647983115), and `to_flatten(flatten_complex=True)` (2484) gives 4.9595, 12 % less. The gradient at the start is finite. With the target operator's settings, the loss at the standardised target itself is 0.
- **Source:** `ScatteringMatchModel.forward`, `reweight`, `optimize_from_maps`, `optimize_from_stats`.

### 5.5 Optimiser — M-SYN-LBFGS

L-BFGS of PyTorch (`torch.optim.LBFGS`), in one call of `step`, on one parameter: the whole running batch `(nbatch, Nc, N1, N2)`. In ESTEL since LF70, on 2D data where the power law of the target exists (M-SYN-PRECOND, "When it applies"), that parameter is the variable v of M-SYN-PRECOND, of the same shape, of which the running batch is a filtered copy; the settings below are unchanged.

| Setting | Value |
| --- | --- |
| step size (`lr`) | 1.0 |
| `max_iter` | 100 |
| `history_size` | 50 |
| line search | strong Wolfe |
| `tolerance_grad` | 10⁻¹² |
| `tolerance_change` | 10⁻¹⁵ |
| function evaluations (`max_eval`) | not passed: PyTorch's default, ⌊5 × `max_iter` / 4⌋, 125 for 100 |

- `lr`, `max_iter` and `history_size` are arguments of the synthesis functions, with these defaults; the line search and the two tolerances are fixed in `optimize_lbfgs`.
- **Stopping.** PyTorch stops at the first of: `max_iter` iterations, `max_eval` evaluations of the loss, or one of the two tolerances. The cap on evaluations can come first: with `max_iter=7`, a run stopped after 4 iterations and 8 evaluations. The number STL prints as "iterations of synthesis" is the number of evaluations of the loss. **⚠ OP-74**
- These are the values that the `lbfgs` primitive of ESTEL leaves open (issue #28).
- **Checked:** the settings of the optimiser that a default `synthesize_from_maps` builds (PyTorch 2.15.0) are those of the table, with `max_eval` = 125, and 8, 12 and 37 for `max_iter` = 7, 10 and 30; one parameter of shape `(2, 1, 32, 32)` for two running fields, one call of `step`; a default run made 100 iterations and 104 evaluations, and STL printed 104.
- **HEALPix.** `optimize_lbfgs` is the same in `HealpixUpdate`.
  - **Checked:** a HEALPix synthesis from maps with `max_iter=7` builds L-BFGS with the settings of the table and `max_eval` = 8. It ran 8 evaluations of the loss, and STL printed 8. The loss went from 1.42 to 0.34, and the result is finite.
- **Source:** `optimize_lbfgs`.

### 5.6 Result — M-SYN-OUT

The optimised field is de-standardised, x = u σ + μ (M-STD), its missing pixels are set to NaN (after 1.0.0: reference, §10.1, LF47), and axes are removed.

- **In ESTEL since LF58** one rule serves both entries: μ and σ are those removed from the target (M-SYN-TARGET), one pair per channel if `mean_field=True`, one per map otherwise. From statistics standardised map by map with `mean_field=True`, a case that warns, μ is the batch mean of the μ of the maps, and σ the square root of the batch mean of their σ² (proposed decision of 30 December 2026): the variance of the result is then the mean of the variances of the targets, each about its own mean, as on the one path. **Measured** (three targets of 32 × 32 pixels, index 2, 100 iterations, two fields), the variance of the result over that mean: 0.94 to 0.97 on the one path; 0.97 with this rule; 0.63 with the mean of the σ, the rule of 1.0.0, for amplitudes 0.5, 1.5 and 4; with the pooled σ of M-STD, which adds the spread of the means, 1.13 for targets of means 0, 0.5 and 1 and of amplitude 1, and 1.40 for targets of means −1, 0.5 and 3 and of amplitudes 0.5, 1.5 and 4.
- **From maps, in STL and in ESTEL 1.0.0:** μ and σ are those of the target (M-SYN-TARGET): of the filtered target if it was pre-filtered, one pair per channel if `mean_field=True`, one per map otherwise.
- **From statistics, in STL and in ESTEL 1.0.0:** only if the statistics were computed with `standardize=True`; μ and σ are then `mean_pre_std` and `std_pre_std`, averaged over the batch if `mean_field=True`. Here σ is a mean of standard deviations, unlike from maps. **⚠ OP-72**
- **Axes, in ESTEL since LF58** (decision of 25 November 2026): those of the array the target was given as, with `nbatch` in place of the batch axis.

  | target | `nbatch` = 1 | `nbatch` > 1 |
  | --- | --- | --- |
  | (N₁, N₂) | (N₁, N₂) | (nbatch, N₁, N₂) |
  | (Nc, N₁, N₂) | (Nc, N₁, N₂) | (nbatch, Nc, N₁, N₂) |
  | (Nb, Nc, N₁, N₂) | (1, Nc, N₁, N₂) | (nbatch, Nc, N₁, N₂) |

  HEALPix data are the same with one pixel axis. The `Data` object records the leading axes of the array it was built from, a static field, and the statistics record those of their data, in their files too, so an array, the object built from it and its statistics give the same axes (proposed decision of 30 December 2026: a `Data` target kept its channel axis until then, decision on #169). Statistics from a file that does not say have both axes.
- **Axes, in STL and in ESTEL 1.0.0.** The batch axis is removed if `nbatch` = 1. The channel axis is removed, from maps, if the target was given as a 2D array, and kept otherwise, even with one channel; from statistics, if Nc = 1. **⚠ OP-75**
- **Checked:** with the optimisation replaced by the identity, the result equals u σ + μ with μ and σ recomputed from the definitions above, to 2e-15 (from maps: five cases; from statistics: `mean_field` True and False). Shapes from maps: a `(N, N)` target gives `(N, N)` for `nbatch` = 1 and `(2, N, N)` for 2; `(1, N, N)` gives `(1, N, N)`; `(3, 1, N, N)` with `nbatch` = 2 gives `(2, 1, N, N)`. From statistics with Nc = 1 and `nbatch` = 2: `(2, N, N)`.
- **From statistics without standardisation.** With `mean_field=True`, the default, statistics computed with `standardize=False` make the synthesis fail before it starts. STL averages `mean_pre_std` over the batch, but that field is `None`, so it raises `AttributeError`. This holds in both branches: `master` on a 2D field, `HealpixUpdate` on a HEALPix field. In STL, the rule above, no de-standardisation, is reached only with `mean_field=False`. ESTEL follows the rule above whatever `mean_field`, as it does since T6.1: the field is returned in the units of the statistics, on 2D and HEALPix data alike. It does not reproduce STL's failure, a recorded exception to transfer document, Part II, §9.2 (decision on #163). **⚠ OP-100**
- **HEALPix.** The same rules, with one pixel axis. The result is built on the target's geometry (`new_like`). In ESTEL a HEALPix target is given as a `DataHealpix`, which kept its channel axis until LF58, like every `Data` target (decision on #169; OP-75); it now follows the array it was built from ("Axes").
  - **Checked:** with the optimisation replaced by the identity, the result equals u σ + μ to 1.3e-15, in the six cases of M-SYN-LOSS and from statistics with `mean_field` True and False. Shapes from maps:
    - `(Npix,)` gives `(Npix,)` for `nbatch` = 1, and `(2, Npix)` for 2;
    - `(2, Npix)`, two channels, gives `(2, Npix)` for `nbatch` = 1;
    - `(3, 1, Npix)` with `nbatch` = 2 gives `(2, 1, Npix)`.

    From statistics with Nc = 1 and `nbatch` = 2: `(2, Npix)`.
- **Source:** `optimize_from_maps`, `optimize_from_stats`, `unstandardize`.

### 5.7 Operators — M-SYN-OPS

The user-level functions build two operators, one for the target and one for the running field, so that each has its own mask (after 1.0.0: reference, §10.1, LF47). In the periodic case without missing data the two are distinct objects with the same settings.

**In ESTEL** (task T2.19), where the normalisation is chosen at each call of `apply` (M-NORM), one operator serves both when the running field passes the check of the target's plan (the same shape, `pbc` and mask), as STL's two operators with the same settings would: `apply` on the target with `norm="self"` and `ref_batch_mean` equal to `mean_field`, then on the running field with `norm="ref"` and the reference it stored. With another `running_shape` (2D only, OP-101), the running field has an operator of its own, since a plan is static for one shape; it receives the target's reference through `ref`. The running field is never standardised, as in STL. Since LF58 the target's operator standardises (M-SYN-TARGET), so the two differ by `standardize`, on which neither the filters nor the rest of the plan depend: the running operator is that of the target with `standardize=False`, and nothing is built twice (an operator at `nside` 64 takes 13 to 19 s to build). From statistics, one running operator is built and given their reference. The values are those of STL's two operators.

- **J.** For each, the default J (M-DEF) minus 1 if the field is not periodic; the synthesis uses the smaller of the two. **⚠ OP-52** After 1.0.0 (reference, §10.1, LF47). In the periodic case, J is the default of M-DEF; it is passed explicitly to both operators, and sets the band of their spectrum (M-PS-2D). From statistics, J is that of the target's statistics.
- **Other settings.** From maps, the user-level function passes only J, the number of bins and `has_fewer_convolutions`: L, the wavelet type and the kernel size are the defaults of M-DEF. From statistics, the running operator takes J, the number of bins and `has_fewer_convolutions` from the target's statistics, but not L nor the wavelet type: statistics computed with another L than the default make the synthesis fail on a shape mismatch. **⚠ OP-76**
- **Spectrum.** Used in the loss only if neither field has NaN: always in the periodic case of 1.0.0, with the `fft` estimator (M-PS-2D). The number of bins is the smaller of the two fields' defaults. From statistics, also only if the target's statistics hold a spectrum; the running operator then takes J and the number of bins of the target's statistics, and in STL not J\_min. **⚠ OP-76**
- **Reference.** The target operator's reference (`var_ref`, `S2_ref_sqrt_chan_diag` and, with the spectrum, `PS_ref_sqrt_chan_diag`) is copied into the running operator; from statistics, it is read from the target's statistics.
- **Checked** (targets of 32 × 32, 64 × 32 and 48 × 48, periodic): both operators have J = 3 (the default), L = 4, bump-steerable wavelets, 6 bins over the band of J = 3, the `fft` estimator and the spectrum in the loss; they are two objects, and the running one holds the target's three reference arrays; the seed is 26, the pre-filter on, the weights 3.5 and 12.25. From statistics computed with J = 2: the running operator has J = 2, the same 4 bins and the target's reference. From statistics computed with L = 8: STL raises a size error (4 against 8).
- **HEALPix.**
  - **What the user level passes.** On a full sky, J is the default of M-DEF-HEALPIX. From maps, the user level passes J, `has_fewer_convolutions` and `compute_PS`, and the number of bins only with the spectrum: L, the wavelet type and K are the defaults of M-DEF-HEALPIX. The running operator also gets `replace_nan_value=None`. With `compute_PS=False`, no spectrum operator is built. With `compute_PS=None`, the default, a full sky without NaN has the spectrum in the loss (the angular spectrum, 14 bins at `nside` 8), which ESTEL leaves out (OP-77).
  - **No `wavelet_op_kwargs`.** STL's user-level syntheses build their operators without `wavelet_op_kwargs`, from maps and from statistics alike. On HEALPix they therefore always run on the `"WGS84"` ellipsoid with healpix-analyse's cache on, and nothing changes it. From statistics, this holds even when the statistics were computed with other settings: the running operator, like L in OP-76, does not take the ellipsoid or the cache settings of the statistics. With the cache, when the disk cache holds no entry for this geometry (M-CONV-HEALPIX), the target operator computes its interpolation weights in float64, and the running operator reads them back from the cache in float32 (OP-46): at the standardised target, the loss is 1.1e-15 instead of 0 (`nside` 8). This is a precision of OP-45 and OP-46, not a new open point. ESTEL computes on the sphere (OP-45), and the comparison of T5.3 and T5.8 calls the mid level with operators built on the sphere and without the cache.
  - **`running_shape` fails on HEALPix.** A running field of another resolution is wrapped in the target's geometry (`new_like` in `ScatteringMatchModel`), which then fails; `synthesize_from_stats(..., running_shape=(3072,))` fails the same way. ESTEL refuses `running_shape` on HEALPix data with a clear error in 1.0.0, and keeps it for 2D data (decision on #163). **⚠ OP-101**
  - **Checked:** in the six cases of M-SYN-LOSS, both operators have J = 2, L = 4, the wavelet type `"HealpixWavelet"` and `compute_PS=False`, with no spectrum operator. They are two objects, and the running one holds the target's `var_ref` and `S2_ref_sqrt_chan_diag`. The seed is 26 and the weights are 3.5 and 12.25. With STL's defaults, both operators are on `"WGS84"` with the cache on, and so is the running operator from statistics. A target at `nside` 8 with `running_shape=(3072,)` raises `ValueError: Expected 768 pixels, got 3072.`, from maps and from statistics (statistics of `nside` 8).
- **Source:** `synthesize_from_maps`, `synthesize_from_stats`.

### 5.8 What ESTEL adds

Checkpoints (transfer document, Part II, §9.2 and §12.9): the state of the optimiser, the running field and the seed are saved every `checkpoint_every` iterations, and a run resumed from a checkpoint continues the same trajectory on the same device. Since LF59 a checkpoint also says what the start was (M-SYN-INIT), which the manifest of a resumed run repeats. Since LF70, where the preconditioning applies, it also holds the variable that L-BFGS optimises, v of M-SYN-PRECOND, beside the running field, with what rebuilds its filter, and its format is 2. No STL counterpart.

### 5.9 Open points found in the synthesis code

The rule of §1.11 applies. OP-39 also concerns syntheses; for the loss it is closed (transfer document, Part IV, §22, "The vector of the synthesis loss"; M-SYN-LOSS). OP-70 to OP-76 come from the check of T6.0, and OP-99 to OP-101 from that of T5.2.

| # | Point | Proposal | Status |
| --- | --- | --- | --- |
| OP-51 | Weights 3.5 for S3 and 3.5² for S4 in the loss, without a stated reason | reproduce as the default; document; LF56 | reproduced |
| OP-52 | The syntheses use the default J minus 1 for non-periodic fields | reproduce. After 1.0.0 (reference, §10.1, LF47) | later (LF47) |
| OP-53 | Missing pixels of the running field are set to 10¹⁰ and frozen | ESTEL uses weights: the pixels are never read; to verify that the trajectory is unchanged. After 1.0.0 (reference, §10.1, LF47) | later (LF47) |
| OP-54 | The Nyquist pre-filter uses the radius of the shorter side for rectangular fields | reproduced in 1.0.0; removed by LF64, which cuts at ½ cycle per pixel on both axes (M-SYN-NYQ) | closed |
| OP-55 | Global seed, and a default seed of 26 in the user-level functions | ESTEL takes an explicit seed, 0 by default; no global seed | differs |
| OP-56 | In `synthesize_from_maps`, the default `prefilter_Nyquist` calls `init_running.isnan.any()`, which fails when an initial field is given | ESTEL computes the intended value. After 1.0.0 (reference, §10.1, LF47) | later (LF47) |
| OP-70 | A synthesis from statistics modifies the caller's statistics in place: S3 and S4 stay multiplied by their weights, `mean_pre_std` and `std_pre_std` are replaced by their batch means, `compute_PS` can be set to False; a second synthesis from the same object has another target (measured: a starting loss of 1.6e2 instead of 0.96) | ESTEL is functional and leaves its inputs unchanged: the first synthesis is reproduced, not the effect on later ones; confirmed | differs |
| OP-71 | From statistics with `mean_field=True`, the loss is divided by the target's Nb; from maps it is not. The minimum is the same, the trajectory of L-BFGS is not | reproduced in 1.0.0; removed by LF58: the loss is never divided (M-SYN-LOSS) | closed |
| OP-72 | The standardisation differs between the two entries. From maps with `mean_field=True`: one μ and one σ for the batch, σ the square root of the mean variance, on the filtered target. From statistics: each map standardised on its own when the statistics were computed, never filtered, and the result de-standardised with the batch means of μ and of σ | reproduced in 1.0.0; removed by LF58: one path, the statistics of the maps standardised over the batch (M-SYN-TARGET, M-SYN-OUT) | closed |
| OP-73 | The running field is never standardised, and the pre-filter leaves the start with a variance near π/4 (0.78 at 32 × 32) against a target `var` of 1 | the Gaussian start differs since LF59 (M-SYN-INIT, "Start, in ESTEL since LF59"): a power law fitted on the target's spectrum, or on its S2, and lifted above it, or, on HEALPix data, a white noise with the variance of the target; on 2D data `var` is out of the loss too (M-SYN-LOSS). A given start, and the running field, never standardised, are reproduced | differs |
| OP-74 | PyTorch's cap on evaluations, ⌊5 × `max_iter` / 4⌋, can stop a run before `max_iter` iterations; STL prints the number of evaluations as "iterations" | reproduce the cap; ESTEL names the two counts apart | reproduced |
| OP-75 | From maps the channel axis of the result is removed only if the target was a 2D array; from statistics, whenever Nc = 1 | reproduced in 1.0.0, for a target given as an array; one rule for both entries since LF58: the axes of the target (M-SYN-OUT) | closed |
| OP-76 | `synthesize_from_stats` builds the running operator with the default L and wavelet type, whatever those of the target's statistics: it fails for statistics computed with another L. With the spectrum it takes J and the number of bins of the statistics, not J\_min: from statistics computed with J\_min > 0, the running spectrum has other bins than the target's, and the synthesis runs without error (checked on 24 November 2026: J\_min 1 for the target, 0 for the running operator) | ESTEL takes every setting of the operator from the statistics, J\_min of the spectrum included; confirmed | differs |
| OP-77 | On HEALPix data, `HealpixUpdate` band-limits the target and the start of a synthesis through the spherical-harmonic transform of healpix-analyse (`HEALPixSHT.map2alm`, then `alm2map`), and puts the angular power spectrum in the loss by default (`compute_PS=None`, True without NaN); ESTEL 1.0.0 ports neither the transform nor the HEALPix spectra (reference, §9.1; LF24) | ESTEL synthesises full-sky HEALPix fields without the prefilter and without the spectrum; the comparison with STL runs `HealpixUpdate` with `prefilter_Nyquist=False` and `compute_PS=False` (T5.2, T5.8); both come with a spherical-harmonic transform (LF24) | differs |
| OP-99 | On HEALPix, on a full sky without a mask, a synthesis from maps draws its start after other numbers of PyTorch's global generator. Each `HealPixConv` draws its learnable weights when it is built (`kaiming_uniform_`, 200 numbers for L = 4 and K = 5), and `set_kernel` then overwrites them. The target operator builds its J convolutions after the seeding, so the start depends on how many convolutions were built before it (measured: a plain `randn` after the seed differs from STL's start by up to 5.3). From statistics, the start follows the seeding directly | ESTEL takes an explicit key (OP-55). The comparison of T5.8 starts from STL's start, stored by T5.3 (#164) | differs |
| OP-100 | `synthesize_from_stats` with `mean_field=True`, the default, fails on statistics computed with `standardize=False`: it averages `mean_pre_std`, which is `None` (`AttributeError`), in `master` (2D) and `HealpixUpdate` (HEALPix) alike. With `mean_field=False` the field is returned without de-standardisation (M-SYN-OUT; read from the code) | ESTEL keeps its behaviour since T6.1 (M-SYN-OUT): it de-standardises only statistics that were standardised (`standardize=True`, or `"batch"` since LF58), and otherwise returns the field in the units of the statistics, whatever `mean_field`, on 2D and HEALPix data alike. STL's failure is not reproduced: a recorded exception to transfer document, Part II, §9.2 (decision on #163) | differs |
| OP-101 | On HEALPix, `running_shape` (a running field of another resolution) fails: the running field is wrapped in the target's geometry (`new_like`). Measured: a target at `nside` 8 with `running_shape=(3072,)` raises `ValueError: Expected 768 pixels, got 3072.`, from maps and from statistics alike. STL has no working HEALPix synthesis at another depth | ESTEL keeps `running_shape` for 2D fields, and refuses it on HEALPix data with a clear error in 1.0.0: STL never computes a HEALPix synthesis at another depth (transfer document, Part II, §9.2; golden rule 11; decision on #163) | differs |
| OP-122 | STL's synthesis functions have the switches `prefilter_Nyquist` (the Nyquist pre-filter, `True` by default) and `adhoc_weights` (the weights 3.5 for S3 and 3.5² for S4, the default) | ESTEL has neither switch: it always applies the pre-filter to 2D running fields, at every evaluation since LF59, and no longer to the target (M-SYN-TARGET, M-SYN-NYQ; not to HEALPix fields, OP-77), and always applies the weights (OP-51). A switch would be a new capability (`AGENTS.md`, golden rule 11) | differs |

### 5.10 Preconditioning — M-SYN-PRECOND

**Status:** ESTEL only, since LF70 (card LF70; proposed decision of 24 December 2026, `docs/register/decisions.md`). STL has no counterpart: its L-BFGS optimises the running field itself (M-SYN-LBFGS).

On 2D data, L-BFGS does not optimise the running field u but a variable v of the same shape, of which u is a filtered copy:

```latex
u = \mathcal F^{-1}\big(A\; \mathcal F(v)\big), \qquad
A(\mathbf{k}) = \begin{cases}
\sqrt{A_{\text{law}}}\;\, s\;\, |\mathbf{f}(\mathbf{k})|^{-(\beta - \beta_0)/2} & \mathbf{k} \neq 0 \text{ kept by M-SYN-NYQ} \\
1 & \mathbf{k} = 0 \\
0 & \mathbf{k} \text{ not kept}
\end{cases}, \qquad
s^2 = \frac{1}{N_1 N_2} \sum_{\mathbf{k} \neq 0\ \text{kept}} |\mathbf{f}(\mathbf{k})|^{-\beta_0}, \qquad \beta_0 = 2
```

- **β and A\_law** are the index, at most 4, and the amplitude of the power law of the target (M-SYN-INIT, "Power law"), one pair per channel, and per running field with a reference per map; |𝐟| is the frequency in cycles per pixel, on the grid of the running fields.
- **The loss is unchanged.** It is 𝓛(u) of M-SYN-LOSS, computed on u = F⁻¹(A F(v)): the statistics are those of u, and the target, its reference and the weights are the same. Only the variable of L-BFGS changes: the gradient with respect to v is the gradient with respect to u filtered by A, which is real and even. The settings of M-SYN-LBFGS are unchanged.
- **The start** is v₀ = F⁻¹(F(u₀) / A) on the modes kept, and 0 on the others, with u₀ the pre-filtered start of M-SYN-INIT, Gaussian or given: F⁻¹(A F(v₀)) is u₀. For the Gaussian start, v₀ is the white noise of the seed with the spectrum |𝐟|^(−β₀) / s², a Gaussian field of index β₀ and unit expected variance: this is what s is for; its zero mode is that of the white noise, as that of u₀ (A is 1 there). The factor √A\_law s is one number per channel: it sets the scale of v, hence the first step of L-BFGS and what its two tolerances mean, which are now in the units of v (as M-SYN-LOSS, "From statistics", says of a factor on the loss).
- **The result** is u = F⁻¹(A F(v)) of the last iterate, de-standardised as in M-SYN-OUT.
- **Beyond the disc.** A is 0 on the modes that the pre-filter removes: u has no power there at any evaluation, to rounding, whatever L-BFGS does to v. This is the projection of the running field that LF59 decided on 25 November 2026 ("the loss is computed on P(v)"; M-SYN-LOSS, "The projection").
- **Why β₀ = 2.** Each statistic of the loss is divided by its value on the target (M-NORM), so the loss counts relative errors, band by band. A band of scale j averages N\_j modes of power P\_j each. For a term (Σ |û\_k|² / (N\_j P\_j) − 1)² of that band, the Gauss-Newton curvature has one eigenvalue that is not zero, 8 / (N\_j P\_j), along the collective direction of the band, its own modes scaled together; along a single mode it is smaller by N\_j. In two dimensions N\_j goes as k\_j², so this curvature in u goes as k^(β−2) for a target of spectrum k^(−β): the same at every scale for β = 2, equal power per octave, larger on the small scales for a steeper target, and on the large scales for a white one. With A proportional to k^(−(β−2)/2) that curvature in v is the same at every scale, whatever β. It is an argument on orders of magnitude, for one kind of term and one direction per band, not a proof; "Measured" is the evidence, white targets included. The same argument gives β₀ = d in d dimensions; only d = 2 was measured.
- **When it applies.** Whenever the power law of M-SYN-INIT exists: 2D data, with the law fitted on the spectrum when the loss holds it and on S2 otherwise (since LF59), every value it is fitted on positive; with the Gaussian start as with a given one. Otherwise (HEALPix data, or a value that is not positive) L-BFGS optimises u, projected on the disc on 2D data (M-SYN-LOSS, "The projection"). There is no switch. The manifest of a run says which (`manifest["preconditioning"]`: the kind `"none"`, or `"power_law"` with β, ln A\_law and β₀).
- **Checkpoints** (§5.8) hold u, as before, under `field`, for whoever reads the running field of a checkpoint, and v under `variable`, with β, ln A\_law and β₀, from which a resumed run rebuilds A without fitting again; the state of L-BFGS they hold is that of v. Their format is 2, so that a version of ESTEL before LF70, which reads format 1 and would resume that state on u, refuses them. A checkpoint that holds no variable, on HEALPix data for instance, resumes with u as its variable. Whatever its format, a checkpoint resumes only on the loss of its run: it holds the weights of that loss and the hash of the vector of the target. So a checkpoint written before LF20, which changes that vector (M-SYN-LOSS, "Vector"), is refused in every geometry; on 2D data the error also names the weights, `var` having left the loss with LF59. A checkpoint written before LF58, on no released version for those that the above does not refuse, is refused too: it does not hold the number of terms of its loss, and that loss, from statistics, could be divided by the number of target maps (OP-71), or, on some 2D fields, be computed with the cut before LF64 (M-SYN-NYQ). So no checkpoint of format 1 resumes any more.
- **Values,** as of LF70; since LF59 read the law from S2, the same holds of the 2D syntheses without the spectrum. The trajectory of every 2D synthesis with the spectrum in the loss changes, from the Gaussian start as from a start that is given: the given start is still used as it is (M-SYN-INIT), but L-BFGS then follows another path. Of the synthesis references (card W2), the eight configurations of `synthesis_2d` change, after LF59 changed them; those of `synthesis_healpix` do not change with LF70. They are regenerated by a maintainer, with `SYNTHESIS_REFERENCE` bumped. No comparison with STL breaks: the losses and fields of whole syntheses are no longer compared since LF33, nor the counts of the 2D case with the spectrum since LF6.
- **Cost:** one pair of FFTs per evaluation of the loss, and one at each checkpoint. Measured per evaluation, on one thread: 2.3·10⁻² s against 2.2·10⁻² s at 64 × 64, and 0.110 s against 0.108 s at 128 × 128, 2 to 5 % more.
- **Measured** (the study and the 40 targets of M-SYN-INIT, "Measured", run before the index was bounded at 4, which three of them exceed by 0.05 to 0.24; every run from the Gaussian start of LF59, 300 iterations). The evaluations of the loss before it first comes to a tenth of the loss between the target and an independent realisation of its process, at 64 × 64 / 128 × 128, without the variable and with it for four values of β₀:

| target | no variable | β₀ = 0 | β₀ = 1 | β₀ = 2 | β₀ = 3 |
| --- | --- | --- | --- | --- | --- |
| Gaussian, index 0 | 22 / 23 | 22 / 21 | 18 / 18 | 17 / 16 | 19 / 19 |
| Gaussian, index 2 | 14 / 14 | 23 / 21 | 17 / 16 | 14 / 14 | 16 / 22 |
| Gaussian, index 3 | 17 / 23 | 22 / 20 | 17 / 16 | 14 / 16 | 17 / 25 |
| Gaussian, index 4 | 29 / 52 | 23 / 24 | 18 / 19 | 15 / 16 | 17 / 20 |
| exponential, index 0 | 29 / 47 | 28 / 48 | 18 / 25 | 13 / 17 | 14 / 20 |
| exponential, index 2 | 13 / 13 | 27 / 28 | 16 / 16 | 14 / 14 | 14 / 21 |
| exponential, index 3 | 14 / 16 | 20 / 27 | 13 / 13 | 11 / 10 | 14 / 18 |
| exponential, index 4 | 17 / 38 | 20 / 29 | 11 / 16 | 10 / 11 | 9 / 15 |

  - With β₀ = 2 every target needs 10 to 17 evaluations, whatever its index and its size, where it needs 13 to 52 without the variable; β₀ = 2 is the best of the four values, or within one evaluation of the best, in each of the 16 groups of targets.
  - The loss after 100 iterations, at 128 × 128, without the variable and with β₀ = 2: 35.4 and 1.46 for the exponential targets of index 4 (91 from the white start of 1.0.0), 1.28 and 0.55 for the Gaussian targets of index 4, 0.52 and 0.30 for the white Gaussian targets, 0.36 and 0.35 at index 2, where A is a constant.
  - After 300 iterations, the distance to the target in units of the scatter between realisations, on S1, S2, S3 and S4 (the RMS over each family, averaged over the targets): 0.52, 0.27, 0.45 and 0.64 without the variable, 0.22, 0.10, 0.34 and 0.50 with it, at 128 × 128; 0.13, 0.05, 0.19, 0.30 and 0.12, 0.05, 0.18, 0.27 at 64 × 64.
  - **The engine as it is** (`estel.synthesize_from_maps` after LF59 and LF70, 64 × 64, one run per target), against the prototype of the study and the white start of 1.0.0, loss after 10 / 30 / 100 iterations. The engine draws its white noise with its own key, the prototype with NumPy's generator: the two runs of a target differ as two seeds do (for the Gaussian targets of index 3, the three seeds of the prototype have a geometric mean of 0.84 after 30 iterations, where the first, quoted here, has 0.64), so the figures agree in order of magnitude, not digit for digit: 2.65 / 0.94 / 0.39 for a Gaussian target of index 3 (2.21 / 0.64 / 0.29; 18.3 / 2.49 / 0.46); 2.16 / 0.58 / 0.20 at index 0 (2.24 / 0.61 / 0.20; 3.71 / 1.04 / 0.30); 34.9 / 5.2 / 1.5 for an exponential target of index 4 (21 / 4.8 / 2.1; 268 / 77 / 3.8).
  - **The smooth targets** of M-SYN-INIT, "A smooth target" (three, 64 × 64), whose index is held at 4, with the engine as it is: 1.0·10³ to 2.1·10³ after 10 iterations, 7 to 14 after 30, 0.5 to 1.8 after 100 and 0.07 to 0.9 after 300, where the white start of 1.0.0 gives 2.6·10⁴ to 8.7·10⁴, 670 to 1,010, 17 to 56 and 1.5 to 4, and the start of LF59 without the variable 2.0·10³ to 6.1·10³, 440 to 670, 8 to 34 and 1.7 to 2.7. On the two at 128 × 128, where the start of LF59 alone is slower than the white start: 1.9·10³ and 520 after 10 iterations, 61 and 35 after 30, 2.7 and 1.9 after 100, 0.7 and 0.5 after 300, where the white start gives 8.1·10⁴ and 6.0·10³, 1,460 and 430, 36 and 5.4, 1.1 and 1.0.
- **Not taken**, and measured in the same study:
  - **A = √PS\_target**, that is β₀ = 0, the card as registered on 25 November 2026, with which a white v gives the start of LF59: it needs more evaluations than no variable on every target of index 2 (21 to 28 against 13 to 14) and in three groups of four at index 3, and gains only at index 4: a white variable is itself badly conditioned in two dimensions.
  - **The target filtered, the result filtered back** (the maintainer's words of 23 December 2026): the target filtered by k^((β−β₀)/2), synthesised in that space on the statistics of the filtered maps, and the result filtered by the inverse. It is another model: its statistics are those of the filtered field. To β₀ = 2 it converges in its own space as the variable above does on the loss of the target as given (Gaussian targets of index 4 at 128 × 128, loss over the reference level of its space after 10, 30 and 100 iterations: 0.086, 0.025 and 0.010; the variable: 0.11, 0.032 and 0.015). Brought back, its fields are 1.8 to 4 times further from the target on S1 to S4 than those of the variable (0.42, 0.28, 0.69 and 0.90 at 128 × 128), still within the scatter between realisations, and closer on the spectrum above the last bin centre. To β₀ = 0, white, it is slower (0.15, 0.055, 0.017) and 2.2 to 6.7 times further (1.03, 0.58, 1.06, 1.26). The orders of magnitude of the statistics that the loss compares do not depend on the space, since they are divided by the target's: the medians of log₁₀ of the normalised S1, S3 and S4 are the same within 0.1 in the three spaces; the raw S2 span 0.05 to 0.2 decades over the scales in the space of index 2, against up to 2.3 for the targets as given and 1.7 to 2.4 in the white space.
- **Checked** (`tests/synthesis/test_precond.py`, float64; `tests/synthesis/test_definitions.py` for the loss): A equals the definition above, written in NumPy, to 1e-12 (16 × 16 and 16 × 24, two channels), is 1 at the zero mode, 0 on the modes that the pre-filter removes, and a constant on the others for β = 2. At the Gaussian start, v₀ is the white noise of the seed with the spectrum |𝐟|^(−2) / s², to 1e-11 of its largest mode, and F⁻¹(A F(v₀)) is u₀ to 1e-12. After a run of `max_iter` 8 from a white start that is given, the field has no power beyond the disc, to 1e-12 of its largest mode, and the last loss of the run is 𝓛 of M-SYN-LOSS at that field, to 1e-9. The loss handed to L-BFGS, at the variable it is handed, is the formula of M-SYN-LOSS at F⁻¹(A F(v)). With a reference per map, two maps of two channels have four filters, and the fields of a short run have no power beyond the disc. A checkpoint holds u under `field`, equal to F⁻¹(A F(v)) of its `variable` to 1e-12, and, the last one, the result before its de-standardisation; a run resumed from a checkpoint follows the same trajectory, bit for bit; a checkpoint without a variable resumes on the trajectory of a run without it; a checkpoint whose manifest and arrays disagree on the variable is refused.
- **Source:** none in STL.
