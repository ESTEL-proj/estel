# maths_step2.md — Mathematics proposed for step 2

<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[Back to the reference](reference/README.md) · [Mathematics of step 1](maths.md)

**Status:** proposals, 16 November 2026. Step 2 is described in prose in the specification (reference, §10.5 and §10.7); this file gives the definitions that an implementation and an oracle need. Nothing here is decided unless one of the decision logs records it (transfer document, Part IV, §22, or, from 20 November 2026, `docs/register/decisions.md`), and nothing here describes what ESTEL 1.0.0 computes: that is `docs/maths.md`.

**Role of this file.** Like `docs/maths.md`, it changes only through pull requests that a maintainer requests and merges. Its IDs are defined here; `tools/check_maths_ids.py` checks those of `docs/maths.md`, and those of this file that an oracle function cites ahead of its engine, which then need a test (`docs/agents/value_changes.md`); it accepts an ID of this file that an entry of `docs/maths.md` cites.

**Conventions.**

- **Notation:** that of `docs/maths.md`, with the blocks "Filters and scales" and "Moments and covariances" of its §1.0.
- **Each entry says** what is decided, what is proposed, and what is open. An entry marked **new** is not yet in the register of later features (reference, §10.1). References R-… point to the review of 16 November 2026 in transfer document, Part IV.
- **Numbers** come from counts and from tests on a NumPy reconstruction of STL's loop. The reconstruction is validated: its kernels are identical to those of the parity fixtures, and its statistics agree with STL's to 1e-7 on the periodic fixture. Timings are from NumPy on one CPU core: they compare forms of a computation, they do not predict PyTorch or JAX on a GPU. **[to verify]** marks what a benchmark or the parity container must confirm.
- **Every entry changes values** with respect to 1.0.0, unless stated: each is a traced change of `STATISTICS_REFERENCE`.

## Contents

- 6.1: M-WIN, moved to `docs/maths.md`, §1.13, on 15 December 2026
- 6.2: M-COV, moved to `docs/maths.md`, §1.14, on 15 December 2026
- [6.3 Gram form — M-GRAM](#63-gram-form--m-gram)
- 6.4: M-LOWPASS, moved to `docs/maths.md`, §1.15, on 17 December 2026
- 6.5: M-CANON, moved to `docs/maths.md`, §1.16, §2.4, §3.7 and §3.9, on 23 and 24 December 2026
- [6.6 Strict scale order — M-STRICT](#66-strict-scale-order--m-strict)
- 6.7: M-RED-CONJUGATION, moved to `docs/maths.md`, §1.20, on 30 December 2026
- [6.8 Partitioned sums — M-PART](#68-partitioned-sums--m-part)
- [6.9 Level-wise gradients — M-GRAD](#69-level-wise-gradients--m-grad)
- [6.10 Requirements on the filters — M-FB](#610-requirements-on-the-filters--m-fb)
- [6.11 Strided second layer — M-STRIDE](#611-strided-second-layer--m-stride)
- 6.12: M-MASK-TENSORPROD, moved to `docs/maths.md`, §3.11, on 11 December 2026
- 6.13: M-CROP, moved to `docs/maths.md`, §1.12, on 14 December 2026
- 6.14: M-S1-EPS, moved to `docs/maths.md`, §1.17, on 23 December 2026
- 6.15: M-DOWN-MASK-LINEAR, moved to `docs/maths.md`, §1.18, on 24 December 2026
- 6.16: M-PS-1D, moved to `docs/maths.md`, §2.7, on 24 December 2026
- [6.17 Power spectrum of tensor products — M-PS-TENSORPROD](#617-power-spectrum-of-tensor-products--m-ps-tensorprod)
- [6.18 Orientations of the blocks of a tensor product — M-ORIENT-TENSORPROD](#618-orientations-of-the-blocks-of-a-tensor-product--m-orient-tensorprod)
- [6.19 Bins at the physical frequency of each mode, 1D axes and tensor products — M-PS-FREQ](#619-bins-at-the-physical-frequency-of-each-mode-1d-axes-and-tensor-products--m-ps-freq); its part on 2D data moved to `docs/maths.md`, §1.19, on 24 December 2026

---

## 6.3 Gram form — M-GRAM

*Done in step 1 (transfer document, Part II, §15.2, T2.12). This entry defines it.*

Fix a band at scale j, computed at level d = j, and one band orientation ℓ. Let the rows of the matrix A ∈ ℂ^(P × n) be the arms: the P = (j + 1) L maps ψ\_ℓ ⋆ D\_{j₁→j} U\_{j₁,ℓ₁} for j₁ ≤ j and all ℓ₁, each with its n pixels flattened. Let b ∈ ℂⁿ be the band map W\_{j,ℓ} x, and W the diagonal matrix of the window weights. Then

```latex
G = \frac{A\, W\, A^{\mathsf H}}{\lvert w \rvert}, \qquad g = \frac{A\, W\, \overline{b}}{\lvert w \rvert}
```

hold every S4 and every S3 of that band and orientation: S4\[j₁, ℓ₁, j₂, ℓ₂; j, ℓ\] = G at the rows (j₁, ℓ₁) and (j₂, ℓ₂), and S3\[j₁, ℓ₁; j, ℓ\] = g at the row (j₁, ℓ₁).

- **One matrix product** per level and band orientation replaces the loops over (j₁, j₂) and the broadcast over (ℓ₁, ℓ₂). With a full or slice window, W is absent.
- **G is Hermitian:** only its upper triangle is computed and stored (M-CANON).
- **Centring** is an element-wise correction, G\_ik − m\_{i|k} conj(m\_{k|i}), the means over the window of each pair from one more product, of the maps set to zero outside their windows with the 0/1 windows of the level (M-COV, `docs/maths.md` §1.14).
- **Channels.** For a pair (c₁, c₂), G = A\_{c₁} W A\_{c₂}^H / |w|.
- **Gradient.** For a real loss whose derivative with respect to G is Θ, the derivative with respect to A is (Θ + Θ^H) A W / |w|: one more matrix product (M-GRAD).
- **Changes values?** No: the same numbers, up to the order of the sums (2e-15 in the test below). With a tolerance, not a reference change.
- **Measured,** NumPy on one CPU core, 256² pixels, L = 4, the S4 of one band:

| Form | time, 4 arms | extra memory | time, 12 arms | extra memory |
| --- | --- | --- | --- | --- |
| present: broadcast product of shape (L, L, L, n), times the weights, then a sum | 49 ms | 8.0 × the maps | 261 ms | 3.0 × |
| the same without the weights | 20 ms | 5.0 × | 113 ms | 1.7 × |
| Gram | 3.2 ms | 0.25 × | 14 ms | 0.25 × |

- **Rules.**
  - **Layout:** the band orientation is the leading axis of the second-layer maps; the arms of one orientation then form the matrix A without a copy.
  - **Windows:** STL's window for a pair is the intersection of the windows of its two maps: the union of their masks, and the larger of their two borders. With every map set to zero outside its own window, the product A A^H sums each pair over that intersection, and the number of its pixels is the product M M^T of the 0/1 windows M of the maps. So G = (A A^H) / (M M^T), element by element, reproduces STL's per-pair windows exactly, masks and borders included, which are the windows of M-WIN (`docs/maths.md` §1.13); a pair with no valid pixel gives NaN, as in STL (OP-3).
  - **Single precision:** one product over all the pixels accumulates in the precision of the data. Relative error of a mean in float32: 2e-8 at 16,000 pixels, 2e-6 at 4 million, against 1e-8 for the pairwise sum used today. Products by blocks of pixels, added in float64, stay at 3e-9 at every size. The Gram form is computed by blocks.
- **Tensor products:** the present form has one operation per triple of scales, 22,400 for 2D+1D+1D with J = (6, 4, 4), each with a temporary of 4,096 numbers per pixel. The Gram form is a prerequisite there, used from the start (transfer document, Part II, §15.2, T3.2).
- Measured on CPU in step 1 (transfer document, Part III, §19.14); **[to verify]** on GPU (LF62).

## 6.6 Strict scale order — M-STRICT

***Proposal of the review of 16 November 2026: entry LF35 of the register.***

STL computes the second layer for j₁ ≤ j₂ ≤ j, **equality with the band included**: the modulus of scale j is filtered again at the same scale j. The proposal is the set j₁ ≤ j₂ **<** j, and j₁ < j for S3.

- **In the papers.** Cheng et al. (2024) require the second wavelet to be at a strictly lower frequency than both arms in S4, and allow equality in S3. Mousset et al. (2024) write j₁ ≤ j₂ ≤ j₃.
- **Why it matters numerically.** The second convolution at the same scale happens at the level of that scale, the finest for j = 0. In a count of multiplications per pixel (K = 5, L = 4):

| Index set | convolutions | covariances | total | second-layer maps to keep |
| --- | --- | --- | --- | --- |
| STL, j₂ ≤ j | 1,690 | 720 | 2,410 | 57 reals per pixel, of which 32 at level 0 |
| strict, j₂ < j | 620 | 180 | 800 | 14 reals per pixel, none at level 0 |

  The cost is divided by three and the memory by four. Level 0 keeps only the first layer.
- **Number of coefficients:** 51 to 70 % of the canonical set, for J = 4 to 8.
- **What is lost, measured.** Magnitudes normalised by √(S2 S2), medians over lognormal and Gaussian test fields (256², J = 5, L = 4):

| Coefficients | lognormal | Gaussian |
| --- | --- | --- |
| S3, j₁ = j (dropped) | 0.036 | 0.003 |
| S3, j₁ < j (kept) | 0.103 | 0.004 |
| S4, one arm at the band scale (dropped) | 0.0047 | 0.0005 |
| S4, both arms at the band scale (dropped) | 0.0038 | 0.0030 |
| S4, both arms finer (kept) | 0.0135 | 0.0007 |

  The dropped S3 terms and the dropped S4 terms with one arm at the band scale are about a third of the kept ones, and ten times their Gaussian level: they carry non-Gaussian information. Their magnitude does not depend on the orientation difference, so keeping one orientation is not a middle way.
- **Position.** A trade-off, not a candidate default. M-STRIDE gives the same gain and drops nothing. The two combine, to a factor of about 6, for the cases that need it, after a validation on syntheses.
- **Changes values?** It removes coefficients; those kept are unchanged.

## 6.8 Partitioned sums — M-PART

***Proposal of the review of 16 November 2026: entry LF34 of the register.*** *It would cover LF4 (MPI) and LF19 (memory beyond one device).*

Every statistic is a ratio of two sums over pixels. Split the domain Ω of a level into parts Ω\_p:

```latex
\langle a \rangle_w = \frac{\sum_p \sum_{n \in \Omega_p \cap w} a[n]}{\lvert w \rvert}
```

- **Exact.** The sums over parts add up to the sum over the domain; |w| is global and known by the plan. The internal `_global_sum` is the point where the parts are added.
- **Halo.** To compute a map on Ω\_p, a part needs the field on a halo around it. For a map at level d, the halo at full resolution grows like 2^d times the kernel sizes: about 2^d (3 + β\_d) pixels on each side, from the smoothing kernels down to level d and the wavelet borders there.
- **Two regimes.** At fine levels the halo is thin compared with a part: the parts are processed independently. At coarse levels the halo reaches the size of a part, but the maps of the whole domain are small: from a level d\* on, the pyramid is gathered and processed as one piece. In the cost model of M-STRICT, level 0 alone is 59 % of the convolutions.
- **One mechanism, four uses:** a field larger than the memory of one device (streaming over parts), several GPUs, MPI, and HEALPix at high resolution, where the gather tables themselves do not fit (transfer document, Part II, §15.2, T5.1).
- **Open:** the choice of d\*, the handling of masks across parts, and the gradient, which needs the adjoint of the halo exchange.

## 6.9 Level-wise gradients — M-GRAD

***Proposal of the review of 16 November 2026: entry LF36 of the register.*** *It would bring to the Python engine what the Rust engine does (reference, §10.4.1).*

A synthesis needs the gradient of a loss of the statistics with respect to the field. Automatic differentiation keeps every intermediate map until the backward pass: in reals per pixel, for L = 4, about 57 for the second-layer maps, 11 for the first layer and 7 for the moduli brought to coarser levels.

- **Structure.** The statistics of band (j, ℓ) depend on the field only through the maps of level d = j. With the Gram form, the derivative of the loss with respect to those maps is one matrix product (M-GRAM).
- **Proposal.** Keep only the pyramids of the field and of the moduli; for each level and band orientation, recompute its second layer, form its contribution to the gradient, and release it. The second-layer maps are never all in memory.
- **Order of magnitude:** from about 75 to about 25 reals per pixel, a factor of 3, at the price of a second forward computation of the second layer. This counts the maps kept, not the temporary arrays of the present loop, which are larger and which M-GRAM removes first. With M-STRIDE the second-layer maps are four times smaller, and the gains combine.
- **Not counted here:** the history of L-BFGS, 100 reals per pixel with STL's default of 50 pairs (transfer document, Part II, §15.2, T6.1).
- **Means.** `torch.utils.checkpoint` and `jax.checkpoint` recompute a block during the backward pass; no hand-written adjoint is needed, so the rule "no `custom_vjp` in the Python engine" (reference, §3.2) holds. Second-order derivatives stay available.
- **[to verify]** by a benchmark of peak memory and time, against the figures of STL-Dev-MPI (19.8 GB against 2.2 GB at `nside` 128).

## 6.10 Requirements on the filters — M-FB

*Decided as requirements (reference, §10.7.10). This entry gives the quantities to measure; they are the three diagnostics of transfer document, Part II, §12.10.*

With ŝ the transform of the smoothing kernel, and E(ω) = ½ Σ\_ℓ (|ψ̂\_ℓ(ω)|² + |ψ̂\_ℓ(−ω)|²) the energy response of the wavelets of one level:

- **Energy partition:** P(ω) = |ŝ(ω)|² + E(ω). Requirement: |P − 1| ≤ ε\_P on the band of the level.
- **Aliasing:** the fraction of the transmitted energy that folds back at a downsampling, for a field of flat spectrum:

```latex
a = \frac{\int_{\lVert \omega \rVert_\infty > \pi/2} \lvert \hat s(\omega) \rvert^2\, d\omega}{\int \lvert \hat s(\omega) \rvert^2\, d\omega}
```

  Requirement: a ≤ ε\_a.
- **Littlewood–Paley sum:** Λ of `docs/maths.md`, with the low-pass filter. If P = 1 at every level, Λ = 1.
- **Coverage:** the set where E + |ŝ|² is below a threshold at level 0: the first octave and, in 2D, the corners.
- **Values for STL's kernels** (OP-32): in 1D, |P − 1| ≤ 0.1 up to 3π/4, and P falls to 0.23 at the Nyquist frequency; |ŝ|² is 0.47 at π/2, where the aliasing requirement wants 0 and the partition requirement 0.4. In 2D, Λ lies between 0.22 and 1.76 in the disc and near 0 in the corners.
- **Open:** ε\_P and ε\_a, the gain convention (OP-33), and whether a residual high-frequency band is added.

## 6.11 Strided second layer — M-STRIDE

***Proposal of the review of 16 November 2026: entry LF38 of the register.*** *The strongest lever on cost that keeps every coefficient.*

**Definition.** For band j, computed at level d = j, let Γ be the grid of level d + 1: one pixel in two per axis of level d. The arms and the band map are evaluated on Γ only, and the means run over Γ ∩ w:

```latex
S_4[j_1,\ell_1,j_2,\ell_2; j,\ell] = \big\langle (\psi_\ell \star D U_{j_1,\ell_1} x)\ \overline{(\psi_\ell \star D U_{j_2,\ell_2} x)} \big\rangle_{\Gamma \cap w}
```

and the same for S3. The convolution ψ\_ℓ ⋆ is computed at the positions of Γ only, with its input at level d. The first layer, S1 and S2 are unchanged.

- **Why it is sound.** A mean is the zero frequency of a product. Sampling the product on Γ adds its components at the frequencies π along each axis, which for a stationary field have random phases: an error with zero mean, not a bias.
- **Cost,** in multiplications per pixel (K = 5, L = 4):

| | convolutions | covariances | total | second-layer maps |
| --- | --- | --- | --- | --- |
| STL | 1,690 | 720 | 2,410 | 57 reals per pixel |
| strided second layer | 620 | 180 | 800 | 14 |
| strided, with the strict order (M-STRICT) | 355 | 45 | 400 | 3.6 |

  In 1D the second layer costs half instead of a quarter.
- **Error, measured** (normalised by √(S2 S2), medians):

| Field | coefficient | error of the strided mean | scatter between realisations |
| --- | --- | --- | --- |
| lognormal, S3 | 0.055 | 0.0031 | 0.023 |
| lognormal, S4 | 0.0062 | 0.00034 | 0.0031 |
| Gaussian, S3 | 0.0028 | 0.0006 | 0.0025 |
| Gaussian, S4 | 0.0008 | 0.00005 | 0.0003 |

  The error is 4 to 9 times smaller than the scatter; added in quadrature it raises the standard deviation of the estimator by 1 to 3 %.
- **No bias.** On the positive terms (the variance of an arm), the mean signed relative error is −0.009 ± 0.037 at 128² and 0.0000 ± 0.011 at 512².
- **Scaling.** The ratio of the error to the scatter is 0.11 at 128² and 0.14 at 512²: the error shrinks with the size of the field as the scatter does.
- **Limits.** The values change. A target and a running field must use the same setting. The test fields are stationary with power-law spectra: **[to verify]** on fields with strong small-scale structure, and on syntheses.
- **Open.** Whether it is an option or the default of step 2; whether the stride applies to S3 as to S4; its interplay with the windows (Γ ∩ w with a mask).

## 6.17 Power spectrum of tensor products — M-PS-TENSORPROD

*In the register as LF10 (its task 1, for tensor products). Decided: generalised directly, periodicity per block, the estimators with missing data on the product grid, `compute_PS` True by default (25 November 2026); no `lowpass` argument (19 December 2026). Proposed in rows of `docs/register/decisions.md` of 23 December 2026, under the maintainer's mandate of that day, to be confirmed: N\_max, J and the bins read per block; the joint bins as products of block windows; the border of each block from its own kernel; a low-pass bin in every block of a product of two blocks or more, with no argument; one block as the geometry of its block. Its oracle, `spec_spectra_tensor_prod` (`src/estel/_spec/spectra.py`), is written ahead of its engine. No value of 1.0.0 changes: tensor products had no spectrum there.*

**Notation.** That of M-NOT-TENSORPROD: B blocks, a = 0 … B − 1, block a a 2D or a 1D geometry with its sizes N⁽ᵃ⁾, its periodicity and its J\_a. A Fourier mode of the product is 𝐤 = (𝐤⁽⁰⁾, …, 𝐤⁽ᴮ⁻¹⁾), one part per block; k\_a is the radial frequency of 𝐤⁽ᵃ⁾ in block a: round(|𝐤⁽ᵃ⁾|) for a 2D block (M-PS-2D), |k₁| for a 1D block (M-PS-1D).

**Definition.**

- **Bins of a block.** Block a has the frequencies and the bins of M-PS-2D (a 2D block) or of M-PS-1D (a 1D block), read on its own sizes: N\_max⁽ᵃ⁾ = ⌊min N⁽ᵃ⁾ / 2⌋; its band from the J\_a of the operator, given or by default (M-DATA-TENSORPROD), and its J\_min⁽ᵃ⁾, with 0 ≤ J\_min⁽ᵃ⁾ ≤ J\_a − 2 in every block (OP-93); its number of bins n\_b⁽ᵃ⁾ = max(4, round(3 (J\_a − 1 − J\_min⁽ᵃ⁾))) by default; its windows W⁽ᵃ⁾\_b(k), its N\_k⁽ᵃ⁾ and Z⁽ᵃ⁾\_b; its borders β⁽ᵃ⁾\_b. Nothing is shared between blocks: two blocks of different sizes or dimensions have different N\_max, bands and numbers of bins.
- **The low-pass bin of a block.** In a product of two blocks or more, each block has one more bin, before its n\_b⁽ᵃ⁾ bins: a Gaussian of the frequency centred on 0, equal to 1/2 where the first bin is 1/2 on its low-frequency side. With c\_0 the centre of the first of the n\_b⁽ᵃ⁾ bins of the block, Δ the width of its bins in ln k and h = √(2 ln 2):

```latex
W_\varphi(k) = \exp\Big(-\frac{k^2}{2\sigma^2}\Big), \qquad \sigma = \frac{c_0\, e^{-h\Delta}}{h}, \qquad k = 0 \ldots N_{\max}
```

  It holds the zero frequency, W\_φ(0) = 1. Z\_φ = Σ\_k N\_k W\_φ(k); its centre is the frequency 0; its border β\_φ is that of the block's rule applied to W\_φ: the Hankel sum of M-PS-2D in a 2D block, where the factor k removes the zero frequency, and the cosine sum of M-PS-1D in a 1D block. The low-pass bin has the index 0 of the block, the lowest frequency first, and the bins of M-PS-2D or M-PS-1D follow at 1 … n\_b⁽ᵃ⁾: block a has n′\_a = n\_b⁽ᵃ⁾ + 1 bins. It is the window of STL-Dev `2D+1D` (`lowpass_bin`), in mode units. No argument asks for it or removes it, as no argument removes the low-pass filter of a block (M-LP): the product of the other bins alone never sees the modes whose frequency is near 0 in one block, for example the part of a space-time field that is constant in time.
- **One block.** A product of one block has no low-pass bin: its bins, its spectrum and its shape are those of M-PS-2D or M-PS-1D on the same data, as its scattering statistics are those of the geometry of its block (OP-82; since LF52 without missing values only). The low-pass bin exists to cover what a product of bins leaves out, and one block leaves nothing out of a product.
- **Joint bins.** A bin of the product is b = (b\_0, …, b\_{B−1}), one bin per block. Its window is the product of the block windows, null where k\_a > N\_max⁽ᵃ⁾ in a 2D block (M-PS-2D):

```latex
W_b(\mathbf{k}) = \prod_a W^{(a)}_{b_a}(k_a), \qquad Z_b = \sum_{\mathbf{k}} W_b(\mathbf{k})
```

  the sum over every mode of the full transform. **The mean is left out** of the one bin that holds it: for the bin b = (0, …, 0) with the low-pass bin in every block, W\_b(𝟎) = 0. So Z\_b = ∏\_a Z⁽ᵃ⁾\_{b\_a} for every bin, and ∏\_a Z⁽ᵃ⁾\_φ − 1 for b = (0, …, 0): every bin is a weighted mean of the periodogram, equal to 1 in every bin for a field whose modes all have |x̂|² = 1. STL-Dev `2D+1D` removes the mean from the data of that bin and keeps it in the normalisation, ∏\_a Z⁽ᵃ⁾\_φ, which lowers the bin by the factor 1 − 1/∏\_a Z⁽ᵃ⁾\_φ ("Measured").
- **Estimators.** x̂ is the orthonormal FFT over every spatial axis of the product, and N\_pix its number of pixels. Only the real part of cross spectra is computed (OP-19).
  - `fft`: PS\_b = (1/Z\_b) Σ\_𝐤 W\_b(𝐤) Re(x̂\_{c₁}(𝐤) conj(x̂\_{c₂}(𝐤))).
  - The band maps f\_b = FFT⁻¹(x̂ √W\_b), computed given the sizes of the data.
  - `pbc_mask`: PS\_b = N\_pix / Σ\_n M\_b\[n\] · (1/Z\_b) Σ\_n M\_b\[n\] f\_{b,c₁}\[n\] f\_{b,c₂}\[n\], with M\_b the product, over the cropped blocks, of the hard mask of block a, of border β⁽ᵃ⁾\_{b\_a} along the axes of that block (both axes of a 2D block). The cropped blocks are the non-periodic ones (decision of 25 November 2026, question 2): a periodic block keeps all its pixels. When every block is periodic and the estimator was asked for by name, every block is cropped, as M-PS-2D crops periodic data given to `pbc_mask`.
  - `nan_mask`: each map has its missing pixels filled with the mean of its valid pixels, then is band-filtered; O is the pixels of the product grid valid in every batch element and channel (the one mask of M-MASK-TENSORPROD), and PS\_b = N\_pix / N\_obs · (1/Z\_b) Σ\_{n ∈ O} f\_{b,c₁}\[n\] f\_{b,c₂}\[n\].
  - `pbc_nan_mask`: as `pbc_mask`, with M\_b O in place of M\_b, after the same filling.
- **Errors.** As M-PS-2D: data with missing pixels given to `fft` or `pbc_mask`; no observed pixel; a border that covers a cropped block, 2 β⁽ᵃ⁾\_b ≥ min N⁽ᵃ⁾, for `pbc_mask` and `pbc_nan_mask`; a joint bin whose M\_b O is null everywhere, for `pbc_nan_mask`. All are known when the operator is built.
- **Choice of estimator.** The table of M-PS-2D, the data counting as periodic when every block is: `pbc_mask` or `pbc_nan_mask` as soon as one block is not periodic (decision of 25 November 2026), `fft` or `nan_mask` otherwise. One estimator for the product.
- **Shape and pairs.** (Nb, Nc, Nc, n′\_0, …, n′\_{B−1}), one bin axis per block in block order, complex with a null imaginary part; the pairs c₁ ≤ c₂ of the scattering statistics, the other entries NaN (M-PS-2D, "Channel pairs and layout").
- **In the scattering operator** (proposed for the engine, LF10's tasks 3 and 5). The spectrum of the field after the standardisation; σᴾˢ\_c(b) = √PS\_ref\[c, c, b\] for each joint bin b (M-NORM); the reductions leave it as it is; in the flattened vectors it comes last, its joint bins in row-major order (M-FLAT). `STOperatorTensorProd` takes `n_bins` and `Jmin`, each an integer for every block or a list with one entry per block, as J and L (M-DATA-TENSORPROD), and `spectrum_method`, one name for the product; no argument for the low-pass bins. `bin_centers` has one coordinate per block, in cycles per pixel, c\_b / (2 N\_max⁽ᵃ⁾), and 0 for the low-pass bin. `compute_PS` is True by default (decision of 25 November 2026): a product with a block whose J\_a is below 2 + J\_min⁽ᵃ⁾ then raises a clear error that names the block and says to pass `compute_PS=False` or to use a longer block (OP-93); by default, a block shorter than 16 pixels (J\_a = 1).
- **Changes values?** No value of 1.0.0: `compute_PS=True` raised on tensor products. The statistics of a tensor product computed by default gain the family `PS`, or the error above for a block shorter than 16 pixels, where 1.0.0 computed its statistics without a spectrum.
- **Checked** by the oracle's tests: a product of one block equals M-PS-2D or M-PS-1D for each estimator; a field that is the product of a field per block has, for `fft`, the product of the spectra of its factors in every joint bin without a low-pass bin; a product of cosines has its closed form; a field with |x̂|² = 1 at every mode has 1 in every joint bin; without missing pixels `nan_mask` equals `fft`, and `pbc_mask` crops only the blocks that are not periodic.
- **Measured** on 23 December 2026, in float64. σ is proportional to k\_min: 0.726 k\_min with three bins per octave, 0.755 k\_min with the 4 bins of J\_a = 2. For a block whose N\_max is a power of two, at its default J\_a and number of bins, k\_min = 2√2 and σ is 2.14 modes at J\_a = 2 and 2.05 at J\_a ≥ 3, in a 2D and in a 1D block; the numbers that follow are for such blocks. At J\_a = 3, W\_φ = 1, 0.89, 0.62, 0.34, 0.15 at k = 0 … 4, and Z\_φ = 28.1 in a 2D block and 5.15 in a 1D block (32 pixels). The borders of the low-pass bin are 2, 3, 5 pixels in a 2D block of side 16, 32, 64 and 1, 2, 3 in a 1D block of the same length, below those of the first bins (5 and 5 at 32 pixels); a plain Riemann sum would give 2, 3, 4 in the 1D block (M-PS-1D, "Measured"). On 16 × 16 × 16, 32 × 32 × 32 and 32 × 16 × 32, ∏\_a Z⁽ᵃ⁾\_φ is 162, 144 and 156: STL's value of the bin b = (0, …, 0) is lower than this entry's by 0.6 to 0.7 %. **Compared with STL-Dev `2D+1D`** (`8f51143`, `CS_Operator_TensorProd_Kernel_Torch`), once, on periodic 16 × 16 × 16 data of two channels without missing values, STL run natively in float64, not in the parity container: STL's spectrum equals the joint-bin formula above evaluated on STL's own block windows to 5.1·10⁻¹⁶ of the largest value, with and without its low-pass bins, once the mean is kept in the normalisation of b = (0, …, 0) as STL does; with the mean left out, that one bin differs by its factor (0.99736 there, with STL's windows). The values themselves are not comparable: `2D+1D` predates v1.6.0 and bins the exact frequency over the band 0.5 / 2^(J−1) to 0.5 cycles per pixel with max(1, 3 (J − 1 − J\_min)) bins, where M-PS-2D bins the rounded radial frequency over ξ₀ / 2^(J−1) to ξ₀ with max(4, …) bins: 3 bins centred on 0.28 to 0.45 cycles per pixel at J = 2, against 4 centred on 0.19 to 0.32; and its non-periodic estimator is the older one (the band map times the field, a border at 10 % of the kernel's peak).
- **Open.** A low-pass bin on 2D and 1D data alone, and in a product of one block, which would change the shape of every 2D spectrum; whether the low-pass window should follow the low-pass filter φ\_J of the block rather than the first bin; the number of joint bins, ∏\_a n′\_a (49 at J = (3, 3), 343 with a third such block), each a band map for the three estimators that have them: its cost, and a coarser default for products, with the benchmark of step 2 (LF62); the spectral coverage tied to J in every block, as in M-PS-1D, "Open"; a 2D block of unequal sides bins its modes as M-PS-2D does until LF49.

## 6.18 Orientations of the blocks of a tensor product — M-ORIENT-TENSORPROD

*In the register as LF63; decided on 24 and 25 November 2026 (LF63). Written on 23 December 2026, under the maintainer's mandate of that day; what the decisions leave open is a proposed row of `docs/register/decisions.md`, to be confirmed. Its oracle is written ahead of its engine: `spec_apply_tensor_prod(..., covering=True)`, `spec_full_turn_blocks_tensor_prod`, `spec_default_orientations_tensor_prod` and `spec_orientation_axes_tensor_prod` of `estel._spec.tensor_prod`, and the argument `full_turn` of the canonical sets (M-CANON).*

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
- **Not measured:** the time and the memory of the engine with these orientations.
## 6.19 Bins at the physical frequency of each mode, 1D axes and tensor products — M-PS-FREQ

*In the register as LF49. The entry for 2D data moved to `docs/maths.md`, §1.19, on 24 December 2026, with its engine. This part, proposed in the row of `docs/register/decisions.md` of 23 December 2026, under the maintainer's mandate of that day, to be confirmed, says what the rule becomes on the other Cartesian grids that have a spectrum. Its oracle, `spec_spectra_frequency_1d` and `spec_spectra_frequency_tensor_prod` (`src/estel/_spec/spectra.py`; LF49, task 5), is written ahead of its engine (task 6).*

- **1D axes and tensor products** (M-PS-1D, `docs/maths.md`, §2.7, which ESTEL computes; M-PS-TENSORPROD, whose engine is to come). A 1D mode k₁ has the frequency |k₁| / N, and its windows are read there: the values of M-PS-1D on an even N, where 2 N\_max = N, and the exact frequency on an odd N. Every 1D mode is kept, since |k₁| / N ≤ 1/2. In a tensor product, the radial frequency k\_a of each block becomes its frequency f\_a by this entry (a 2D block as 2D data, `docs/maths.md` §1.19, on its own sizes, its modes beyond ½ cycle per pixel left out of every joint bin), and the low-pass bin of the block is W\_φ(f\_a) = exp(−f\_a² / (2σ²)) at the modes the block keeps, with σ = c₀ e^(−hΔ) / h in cycles per pixel, c₀ being the centre of the first of its n\_b bins. The Z of each bin of a block is the sum of its window over the modes of the block, Z\_φ included, with no N\_k; `bin_centers` is c\_b itself, in cycles per pixel, and 0 for the low-pass bin. Everything else is that of M-PS-1D and M-PS-TENSORPROD: the joint bins, the mean left out of the bin that is low-pass in every block, the estimators, the crops per block, the choice of estimator, the errors, the shape and the pairs. **On the half plane** of the real FFT along the last axis of the data, the weight w\_𝐤 is that of the last axis of the whole product, applied once to the joint window and never block by block: with k the frequency number along that axis and N its size, 1 for k = 0 and, when N is even, for k = N/2, and 2 otherwise. For 1D data that axis is the only one. The borders of a 1D axis and those of the low-pass bins stay those of M-PS-1D and M-PS-TENSORPROD, their windows read at the frequencies k / (2 N\_max) as those of 2D data. Every frequency of every Cartesian spectrum is then a physical frequency.
- **Changes values?** Yes, where LF10 has landed first, as it has on 1D data: 1D spectra on an odd N (a window moves by up to 0.08 at N = 33; on an even N they change by rounding only), and the spectra of tensor products with a 2D block or an odd 1D axis. `STOperator` computes no spectrum on an odd N yet (OP-97), so no 1D value that it gives changes.
- **Measured on these geometries,** on 24 December 2026, on the power law f⁻³ of the entry for 2D data, with the default bins; in a product f is there the total frequency of the mode, √(Σ\_a f\_a²). **An odd axis:** M-PS-1D reads the mode k₁ at |k₁| / (N − 1), too high by the factor N / (N − 1), and the rule lowers every bin by about 1 − ((N − 1) / N)³: 14 to 17 % at N = 17, 8 to 9 % at 33, 4 to 5 % at 65 and 2 to 3 % at 129. **A rectangular 2D block:** the joint bins of 32 × 64 × 32 against those of 32 × 32 × 32, at J = (3, 3), agree within 0.1 % in the 48 bins that are not low-pass in both blocks, where M-PS-TENSORPROD is off by a factor 1.05 to 2.8. The bin that is low-pass in both blocks keeps a factor 1.49 (2.4 before): the longer side brings modes of lower frequency into it, (0, ±1) at 1/64 cycle per pixel, which this spectrum weighs most. It is a property of the data, not of the binning, and how far it reaches depends on the spectrum: with a law that is a product over the blocks, f₀⁻³ f₁⁻³, null where one of them is 0, the 6 bins that are low-pass in the 2D block only keep a factor 2.2 as well. **A square 2D block:** on 32 × 32 × 32 the rule moves the joint bins by +0.3 to +11.5 %, the rounding removed.
- **Open.** Nothing for 1D data. For tensor products, whether this part lands with the engine of LF10, so that their spectra change once, or after it.
