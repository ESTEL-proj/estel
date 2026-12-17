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

- [6.1 Windows — M-WIN](#61-windows--m-win)
- [6.2 Centred covariances — M-COV](#62-centred-covariances--m-cov)
- [6.3 Gram form — M-GRAM](#63-gram-form--m-gram)
- [6.4 Low-pass filter in every family — M-LOWPASS](#64-low-pass-filter-in-every-family--m-lowpass)
- [6.5 Canonical coefficient set — M-CANON](#65-canonical-coefficient-set--m-canon)
- [6.6 Strict scale order — M-STRICT](#66-strict-scale-order--m-strict)
- [6.7 Isotropic reduction and conjugation — M-ISO2](#67-isotropic-reduction-and-conjugation--m-iso2)
- [6.8 Partitioned sums — M-PART](#68-partitioned-sums--m-part)
- [6.9 Level-wise gradients — M-GRAD](#69-level-wise-gradients--m-grad)
- [6.10 Requirements on the filters — M-FB](#610-requirements-on-the-filters--m-fb)
- [6.11 Strided second layer — M-STRIDE](#611-strided-second-layer--m-stride)
- 6.12: M-MASK-TENSORPROD, moved to `docs/maths.md`, §3.11, on 11 December 2026
- [6.13 Border crop — M-CROP](#613-border-crop--m-crop)

---

## 6.1 Windows — M-WIN

*Decided (reference, §10.7.11, rules 4 and 5; LF33: one window per pair, 14 December 2026). This entry makes it precise.*

A window w is the set of pixels of a level that enter a mean, with |w| their number. A mean is ⟨a⟩\_w = Σ\_{n ∈ w} a\[n\] / |w|.

- **Three kinds,** decided by the plan:
  - **full:** every pixel; the mean is a plain sum. Periodic data without mask.
  - **slice:** a rectangle, the level minus a border of β pixels on each side; the mean is a sum over a slice of the array. Non-periodic data without mask.
  - **weights:** a 0/1 map. Data with a mask.
- **One window per pair** for the covariances (M-COV, "The window"), as in 1.0.0: the window of a covariance of two maps is the rectangle of the larger of their two widths of M-CROP, in each block of a tensor product, without the invalid pixels of either map (M-MASK, OP-35; M-MASK-TENSORPROD). Its second moment and its two means run over it. S2 runs over the window of its map, that of S1.
- **Few windows per level.** A map's window depends on its history only, not on its orientation or its channel: a level has the window of its band map and one per arm scale j₁.
- **Changes values?** No: these are the windows of 1.0.0 (M-GRAM, "Rules"), with the widths of M-CROP since LF57. The centring of M-COV changes values, not the windows.

## 6.2 Centred covariances — M-COV

*Decided (reference, §10.7.11; LF33: the method and `center`, 23 November 2026; completed 11 December 2026). This entry gives the formulas, and what the plan centres.*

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
  - on a periodic domain without mask, every window is the whole level: one mean per map, and none for a map whose mean the plan proves zero ("What the plan centres");
  - on non-periodic data without mask, the windows are rectangles that differ only by their width (2 or 3 pixels with the kernels of 1.0.0): one mean per map and per width, as slices, without weights (rule 5), the larger window's sum being the smaller one's plus a frame;
  - with a mask, one product of the maps, each set to zero outside its own window, with the 0/1 windows of the level, which are few ("Few windows per level", M-WIN). Measured with NumPy at 512² with J = 7, L = 4 and a mask: about 15 % of the level's Gram products, 2 % of the forward pass **[to verify]** on PyTorch and JAX (LF62).
- **Numerical stability.** The correction subtracts two close numbers when the mean dominates the fluctuations. Measured in float32, on the maps that end with a low-pass filter:

| Field | (second moment) / (covariance) | coefficients corrected, float32 sums | coefficients corrected, float64 sums | maps centred first, float32 |
| --- | --- | --- | --- | --- |
| lognormal, red spectrum | 2 to 4 | 3e-7 | 9e-8 | 9e-8 |
| white noise, 1024² | up to 2,170 | 2e-4 | 8e-8 | 8e-8 |
| white noise, 2048², J = 5 | up to 550 | 8e-5 | 4e-8 | 4e-8 |

  (errors relative to the scale of the covariance.) So the method of reference, §10.7.11, rule 1 is mixed (decided, 23 November 2026; LF33), the most efficient that keeps the precision:
  - band-pass maps with a border or a mask: the mean is small, the coefficients are corrected;
  - maps that end with a low-pass filter: the maps are centred, with a mean computed in float64, then corrected for their small residual mean, which keeps the centring exact on whatever windows LF57 sets. They live at the coarsest level, so this is free.
- **Bias.** The estimator is biased by a factor of order 1 − 1/N\_eff, with N\_eff the number of independent samples in w. It is not corrected.
- **Gradients.** They flow through m.
- **Statistics.** S2\[j, ℓ\] = C between the band map and itself; S3\[j₁, ℓ₁; j, ℓ\] = C between an arm and the band map; S4 = C between two arms. S1 is a first moment and is unchanged.
- **Orders of magnitude** of the correction relative to the covariance: OP-36.
- **The data mean, first** (reference, §10.7.11, rule 7). The mean μ of each map of the data over its valid pixels (M-MEAN) is removed before the transform, whatever `standardize` says. With `standardize=False`, μ is kept as the statistic `mean`; with `standardize=True`, the field is also divided by σ, μ and σ are kept as `mean_pre_std` and `std_pre_std`, and `mean`, that of the standardised field, is 0 up to rounding, as M-STD and M-ORDER say: `mean` keeps its values of 1.0.0. `var` is then the variance of the field over its valid pixels (OP-11). There is no option to keep the mean in (`center`, 23 November 2026), so every term whose last filter is a low-pass filter starts from a centred field.
- **What the plan centres** (reference, §10.7.11, rule 2). A covariance of A\_i and A\_k takes no correction when the plan proves m\_i = 0 or m\_k = 0; otherwise it is corrected. The plan proves m = 0 for a map whose last filter is a wavelet: on 2D and 1D data, when its window is the whole level of a periodic domain without mask; on a tensor product, when one block whose last filter is a wavelet is periodic and the map has no mask, since the sum along that block vanishes whatever the windows of the others (OP-42). It proves m = 0 too for the low-pass map of the field, Φ x, on a periodic domain without mask, its window the whole level: the field is centred first, and each step of the smoothing keeps a zero sum, since the even and the odd taps of the smoothing kernel have the same sum (measured: 1/2 each in 1D, and in 2D along each axis); on a tensor product, when every block is periodic and the map has no mask. On HEALPix data it proves nothing: the stencils turn with the gauge and interpolate between pixels, so a wavelet map of a centred field keeps a small mean even on the full sky (measured on white noise: 10⁻³ to 2·10⁻² of its standard deviation at `nside` 4 to 16), and every S2, S3 and S4 there is corrected. So periodic 2D and 1D data, and tensor products, without mask and without low-pass terms keep S1 to S4 of 1.0.0, and their cost; with a non-periodic axis or a mask, and on HEALPix data, every S2, S3 and S4 is corrected; every other term whose last filter is a low-pass filter is corrected, in every geometry. S1, auto and cross (OP-16), takes no correction of its own: the auto S1 is the mean of a modulus ⟨|A|⟩, and the cross S1 extends it to pairs of channels, so that a correction would make the auto S1 something other than ⟨|A|⟩. At a scale whose last filter is a low-pass filter, though, the map is centred first over its window (above), unless the plan proves its mean zero, so that its S1 reads ⟨|X − ⟨X⟩|⟩, as the S1 of the low-pass scale of tensor products in 1.0.0 (M-LP, OP-42); a map whose last filter is a wavelet is never centred. On a tensor product, a map's last filter is a low-pass filter only when it is in every block: a mixed scale, with a wavelet in one block, is a wavelet map, whose mean is small (M-LP, "Mixed scales"), and its S1 is not centred.
- **Zero sums** (reference, §10.7.11, rule 3). Every band-pass kernel sums to zero: the construction of a bank fails when |Σ k| > 10⁻¹² Σ |k| for one of its kernels. The kernels of 1.0.0 sum to zero within 10⁻¹⁶ of Σ |k| (the 2D kernels at L = 1, 2 and 4, the 1D wavelet, the HEALPix kernel).
- **The window** (M-WIN; reference, §10.7.11, rule 4). Each covariance runs over the window of its pair, its second moment G and its two means alike, so that the correction uses the same pixels as the moment it corrects: m\_{i|k} = ⟨A\_i⟩ over the window of the pair (i, k), and C\_ik = G\_ik − m\_{i|k} conj(m\_{k|i}). A map has one mean per window of its partners. S2 runs over the window of its map, that of S1; S1, which takes no correction, keeps the window of its own map (M-CROP). An empty window leaves its means empty: NaN, not computed, with one warning (M-MEAN, OP-3). A window of one pixel leaves its coefficients out in the same way, with a warning of its own: each mean is the pixel itself, so a covariance would be 0 whatever the data, and S1 would be the value of a single pixel, too noisy to be worth computing. So S1 and S2, which share the window of their map, are always computed or left out together, whatever the last filter of the map and whatever the normalisation; every other coefficient that M-NORM divides by an S2 left out is left out once normalised. One window per pair was decided on 14 December 2026, in place of one window per level, which a single badly masked arm emptied for every covariance of its level; the rule of one pixel, on 16 December 2026.
- **Changes values?** Not for periodic 2D and 1D data and tensor products without mask and without low-pass terms, but `var` when `standardize=False` and the mean of the data is not zero. Elsewhere yes: the correction, HEALPix data included; the windows are those of 1.0.0, with the widths of M-CROP.
- **Checked by** a direct NumPy covariance of the oracle's maps over each window, (A − m\_A)(B − m\_B)\*, against the corrected Gram form; by x → x + c leaving every statistic but `mean` unchanged in every geometry, borders and masks included; and by the statistics of periodic data without mask equal to those of 1.0.0.

## 6.3 Gram form — M-GRAM

*Done in step 1 (transfer document, Part II, §15.2, T2.12). This entry defines it.*

Fix a band at scale j, computed at level d = j, and one band orientation ℓ. Let the rows of the matrix A ∈ ℂ^(P × n) be the arms: the P = (j + 1) L maps ψ\_ℓ ⋆ D\_{j₁→j} U\_{j₁,ℓ₁} for j₁ ≤ j and all ℓ₁, each with its n pixels flattened. Let b ∈ ℂⁿ be the band map W\_{j,ℓ} x, and W the diagonal matrix of the window weights. Then

```latex
G = \frac{A\, W\, A^{\mathsf H}}{\lvert w \rvert}, \qquad g = \frac{A\, W\, \overline{b}}{\lvert w \rvert}
```

hold every S4 and every S3 of that band and orientation: S4\[j₁, ℓ₁, j₂, ℓ₂; j, ℓ\] = G at the rows (j₁, ℓ₁) and (j₂, ℓ₂), and S3\[j₁, ℓ₁; j, ℓ\] = g at the row (j₁, ℓ₁).

- **One matrix product** per level and band orientation replaces the loops over (j₁, j₂) and the broadcast over (ℓ₁, ℓ₂). With a full or slice window, W is absent.
- **G is Hermitian:** only its upper triangle is computed and stored (M-CANON).
- **Centring** is an element-wise correction, G\_ik − m\_{i|k} conj(m\_{k|i}), the means over the window of each pair from one more product, of the maps set to zero outside their windows with the 0/1 windows of the level (M-COV).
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
  - **Windows:** STL's window for a pair is the intersection of the windows of its two maps: the union of their masks, and the larger of their two borders. With every map set to zero outside its own window, the product A A^H sums each pair over that intersection, and the number of its pixels is the product M M^T of the 0/1 windows M of the maps. So G = (A A^H) / (M M^T), element by element, reproduces STL's per-pair windows exactly, masks and borders included, which are the windows of M-WIN; a pair with no valid pixel gives NaN, as in STL (OP-3).
  - **Single precision:** one product over all the pixels accumulates in the precision of the data. Relative error of a mean in float32: 2e-8 at 16,000 pixels, 2e-6 at 4 million, against 1e-8 for the pairwise sum used today. Products by blocks of pixels, added in float64, stay at 3e-9 at every size. The Gram form is computed by blocks.
- **Tensor products:** the present form has one operation per triple of scales, 22,400 for 2D+1D+1D with J = (6, 4, 4), each with a temporary of 4,096 numbers per pixel. The Gram form is a prerequisite there, used from the start (transfer document, Part II, §15.2, T3.2).
- Measured on CPU in step 1 (transfer document, Part III, §19.14); **[to verify]** on GPU (LF62).

## 6.4 Low-pass filter in every family — M-LOWPASS

*Decided (LF6; reference, §10.7.1, §10.7.10, §10.7.11): the combinations, the half-pixel shift and the plan on 23 November 2026; the low-pass filter in every geometry, its masks and its reductions on 14 December 2026. The crop of the low-pass filter on non-periodic data on 17 December 2026, for now (LF60, which stays open). A dedicated kernel φ stays open.*

- **Index.** In every geometry, the low-pass filter is the scale j = J, after the wavelets j = 0 … J−1, with one orientation, stored at index 0; the other orientation entries of that scale are NaN. 2D, 1D and HEALPix data always have it, with no argument to remove it; in a tensor product, each block a has the scale j\_a = J\_a with `lowpass="ST"`, as in M-LP.
- **Realisation.** The smoothing kernel s applied at level J−1, **without the final downsampling** (decided, 13 November 2026). For a map y at level J−1, with ỹ the map padded as M-DOWN pads it (2 samples before and 3 after on each axis, circular or replicate):

```latex
\Phi\, y\,[n] = \sum_{m} s[m]\ \tilde y[n + m]
```

  that is M-DOWN without the stride: Φ y has the size of level J−1. s is M-SMOOTH-2D in 2D and M-SMOOTH-1D in 1D; complex maps are smoothed part by part. The effective filter of the scale J is that of STL's cascade, sampled at every pixel of level J−1: its means run over four times more pixels than at level J in 2D, twice more in 1D. No size constraint is added: the data keep that of M-DATA-2D and M-DATA-1D (N divisible by 2^(J−1)).
- **HEALPix.** Φ is the smoothing of M-DOWN-HEALPIX without its decimation: for each pixel n₀ of level J−1, the mean of the pixels of level J−1 within ρ of n₀, with the Gaussian weights of M-DOWN-HEALPIX, ρ = 3 pixel sizes of level J−1 and σ = ρ / 2, renormalised over the available pixels on a partial sky (OP-50). Φ y has the pixels of level J−1.
- **Tensor products.** Along block a, Φ⁽ᵃ⁾ is the smoothing of that block at level J\_a − 1, with no further downsampling: the level of block a at its low-pass scale is J\_a − 1, where 1.0.0 has J\_a. So a block's sizes need only be divisible by 2^(J\_a − 1), as its wavelets already require, and every block has its low-pass filter: OP-34 is removed. A scale that mixes it with wavelets of other blocks smooths along block a the complex result of the earlier blocks, in block order, as M-W1-TENSORPROD and M-LP do.
- **With a mask.** Φ is one step of M-DOWN-MASK without the stride: the invalid samples of y are set to 0, and Φ of the result is multiplied by 1/(1 − f), with f = Φ m the share of invalid input at each output sample, m the invalid 0/1 mask of y; an output sample is invalid where f > τ (τ = 0.33 in 2D and on HEALPix, 0.5 in 1D; OP-12). The mask of y is that of its layer: m⁽ᴶ⁻¹⁾ for the field; for an arm D U\_{j₁}, the layer-1 mask of scale j₁ brought to level J−1 and thresholded, as M-MASK does for layer 2.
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

  and a tensor product the product over its blocks of these numbers, each with its J\_a and L\_a. Plain 2D with J = 4 and L = 4: 17, 17, 177 and 1,457, with `mean` and `var` 1,670 (1,474 in 1.0.0); the 2D+1D and 2D+1D+1D cases of the STOC deliverable (§5) gain 38.2 % and 111.8 %. The fully low-passed field alone in tensor products is LF66.
- **Storage.** The full-grid tensors gain the scale J on each scale axis: S1 and S2 `(Nb, Nc, Nc, J+1, L)`, S3 `(…, J+1, J+1, L, L)`, S4 `(…, J+1, J+1, J+1, L, L, L)`; in a tensor product, J′\_a = J\_a + 1 on every scale axis of block a. `STStatistics` keeps its interface (transfer document, Part III, §19.12, point 6); `to_vector` keeps the low-pass terms.
- **Windows** (decided for now, 17 December 2026; LF60). A periodic axis has no border. On a non-periodic axis, Φ spoils mostly the last pixel of its output: there the second of the two central taps of s falls on a padded sample. So the window of a map whose last filter along the axis is Φ loses β pixels at the start and max(β, q) at the end, with q the number of times Φ was applied along the axis, and β the width of M-CROP of the map without its Φ, 0 for a map that no wavelet has filtered along the axis:
  - X = Φ x⁽ᴶ⁻¹⁾: 0 at the start, 1 at the end; this is the window of S1\[J\] and S2\[J\], and that over which U\_J is centred;
  - Φ U\_J: 0 at the start, 2 at the end;
  - the arms Φ D U\_{j₁} of a wavelet scale j₁ < J: β on both sides, since their width is at least 1 with the kernels of 1.0.0: the pixel that Φ spoils is already out of the window.

  In a tensor product this holds block by block, from the history of each block alone; a block whose last filter is a wavelet keeps its width of M-CROP. The low-pass maps are maps of level J−1, and their S2, S3 and S4 run over the windows of their pairs (M-WIN; M-COV, "The window"), without the invalid pixels of a mask. Φ is not counted by the share of the padded values, as M-CROP counts every other operation: at the default J, where the level J−1 has 8 pixels per axis, that count leaves out 100 of the 254 low-pass coefficients of a 128 × 128 map, and a count by the support leaves out all of them. What the rule leaves, and what could improve it, is in the report of LF60's card.
- **Normalisation.** M-NORM, the reference holding the scale J: σ\_c(J, 0) = √S2\_ref\[c, c, J, 0\], and every S3 and S4 with a filter at J is divided as M-NORM's table says. In a tensor product the low-pass scales of the reference serve S3 and S4 too.
- **Reductions,** until LF32 revisits them (decided, 14 December 2026). They act on the wavelet terms as in 1.0.0. A filter at J has no orientation to reduce: `iso` averages a term over the orientations of its wavelets only, at fixed differences between those orientations (so S1\[J\] and S2\[J\] are unchanged, and S3\[j₁; J\] is the mean of S3\[j₁, ℓ₁; J\] over ℓ₁), the reduced value stored at the difference 0; `angular_fourier` keeps, along the orientation axis of a filter at J, its harmonic 0, which equals the term; `scale_cosine` transforms over the wavelet scales and keeps the terms with a filter at J as they are, NaN in no harmonic.
- **The half-pixel shift** (decided, 23 November 2026; LF6). The smoothing kernel has an even size, so Φ y is shifted by half a pixel with respect to y (OP-2). For a mean this has no effect on a periodic domain; with a window, the outputs that read the padding are 2 at the start of each axis and 3 at the end, so a crop of the same width on both sides either keeps a contaminated pixel or drops a clean one. The 6-tap kernel and the padding of M-DOWN, 2 before and 3 after, are kept without the final downsampling: no periodic mean moves, and with a window the crop counts each side apart (LF60). Centred kernels come with LF25 (step 2b).
- **Changes values?** Yes: new coefficients in every geometry. In tensor products, the low-pass terms of 1.0.0 change too: their level is J\_a − 1 instead of J\_a. The wavelet terms keep the values that LF57 and LF33 give them.
- **Checked by** S2\[J\] on periodic data equal to the variance of Φ x⁽ᴶ⁻¹⁾ computed apart in NumPy; x → x + c leaving every low-pass term unchanged, masks included; the counts above; case F of M-LP (a block of size 12 with J = 3) with its low-pass filter and no warning.
- **Open: a dedicated kernel φ.** It remains possible (reference, §10.7.10); the plan describes the realisation.

## 6.5 Canonical coefficient set — M-CANON

*In the register as LF20; the canonical set and the rule of `to_vector` decided on 24 November 2026 (LF20). This entry lists the redundancies and counts them; the sets of every family in every geometry are still to write (LF20, task 1).*

- **Hermitian symmetry of S4.** S4\[c₁, c₂; j₁, ℓ₁, j₂, ℓ₂; j, ℓ\] is the conjugate of S4\[c₂, c₁; j₂, ℓ₂, j₁, ℓ₁; j, ℓ\]. For an auto term (c₁ = c₂), the full-grid tensor of STL stores both (ℓ₁, ℓ₂) and (ℓ₂, ℓ₁) at j₁ = j₂: (j + 1) L (L − 1) / 2 duplicates per band and orientation. The diagonal entries, j₁ = j₂ and ℓ₁ = ℓ₂, are real.
- **S1 and S2,** auto terms: real. Cross terms: (c₁, c₂) and (c₂, c₁) are conjugates, already stored once.
- **S3 and S4, cross terms:** both channel orders are computed in STL (OP-14). With the Hermitian symmetry, one order of S4 suffices only at j₁ = j₂: at j₁ < j₂, the entry of (c₂, c₁) is the conjugate of an entry with j₁ > j₂, which is not computed, so both orders stay. The duplicates of a cross pair are 3/(2(J + 2)) of its S4, 15 to 25 % for J = 4 to 8. S3 has no such symmetry: its two arguments play different roles.
- **Counts,** auto terms, one channel:

| J, L | STL (non-NaN) | canonical | of which S4: STL, canonical |
| --- | --- | --- | --- |
| 4, 4 | 1,474 | 1,234 | 1,280, 1,040 |
| 6, 4 | 3,970 | 3,466 | 3,584, 3,080 |
| 8, 4 | 8,322 | 7,458 | 7,680, 6,816 |
| 6, 8 | 30,114 | 25,410 | 28,672, 23,968 |

  The first line is the count of the STOC deliverable (Table 1), which is STL's count, duplicates included. The canonical set removes 11 to 19 % of S4.
- **Decided on 24 November 2026 (LF20):** the non-redundant set is canonical: at j₁ = j₂, S4 keeps ℓ₁ ≤ ℓ₂ for an auto term and one channel order for a cross pair; 1D with L = 2 and products of 1D blocks only keep one of two conjugate orientations; the losses change. `to_vector` returns the canonical set: one real for an entry real by construction (auto S1, S2 and PS; the diagonal of S4, c₁ = c₂, j₁ = j₂, ℓ₁ = ℓ₂; every term whose last filter is low-pass in every block, Φ being real), two for any other, as the `is_complex` of a segment. Its squared norm is the complex loss of M-SYN-LOSS on the canonical set.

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

## 6.7 Isotropic reduction and conjugation — M-ISO2

*In the register as LF32 (OP-5). A test shows that STL's definition needs no change; its imaginary part is dropped, decided on 25 November 2026 (LF32).*

The orientations ℓ = 0 … L−1 cover \[0, π). For a real field, extend them to ℓ ∈ ℤ: a filter turned by π gives the conjugate response.

- **Band orientation:** W\_{j,ℓ+L} x = conj(W\_{j,ℓ} x), and ψ\_{ℓ+L} ⋆ u = conj(ψ\_ℓ ⋆ u) for a real u.
- **Arm orientation:** U\_{j₁,ℓ₁+L} = U\_{j₁,ℓ₁}: the modulus removes the conjugation, so an arm orientation is defined modulo L, with no conjugate.

**What STL computes.** M-RED-ISO sums the coefficients whose orientation differences are equal modulo L. Each band orientation ℓ = 0 … L−1 appears once in such a sum, and only arm orientations wrap. It is therefore the average over the band orientation, with arm orientations relative to the band:

```latex
S_3^{\text{iso}}[\delta] = \frac{1}{L} \sum_{\ell=0}^{L-1} S_3[j_1, \ell - \delta; j, \ell], \qquad
S_4^{\text{iso}}[\delta_2, \delta_3] = \frac{1}{L} \sum_{\ell=0}^{L-1} S_4[j_1, \ell - \delta_3, j_2, \ell - \delta_3 + \delta_2; j, \ell]
```

Tested: this agrees with STL's loops to 1e-18. No value is mixed with a conjugate of another.

**What is and is not invariant.** A rotation of the field by π/L shifts every orientation by one, and the band orientation that passes L comes back conjugated: one term of the sum is replaced by its conjugate.

- The **real part** of the average is invariant under rotations by multiples of π/L.
- The **imaginary part** is not: it depends on which half-plane of orientations is called \[0, π). For a field whose statistics are invariant under a rotation by π, its expectation is zero.
- **Measured** on a lognormal field turned by 90 degrees (128², J = 3): the real parts change by 3e-3, which is the defect of the kernels themselves (transfer document, Part IV, R-N19), and the imaginary parts by more than their own size. The imaginary parts are about a tenth of the real parts.

**Decided on 25 November 2026 (LF32, question 1).** `iso` returns the real parts only, of the reduced S3 and S4 and of the reduced cross S1 and S2: the average over the 2L band orientations of \[0, 2π), invariant under rotations by π/L. It halves the reduced S3 and S4, and removes from a loss a term that is noise for isotropic fields and is not invariant in any case. It is a change of values. LF32's questions 2 and 3 (1D with L = 2; `angular_fourier` without `iso`) are decided in its card, and are still to write here (LF32, task 1).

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

## 6.13 Border crop — M-CROP

*Decided (LF57: the policy on 23 November 2026, the rule on 24 November 2026, the shape of the windows on 11 December 2026). For the means of non-periodic data, it replaces the widths of M-BORDER and M-BORDER-TENSORPROD and their reduction (OP-13, OP-61).*

**Where.** Every non-periodic axis: 2D and 1D data with `pbc=False`, and each non-periodic block of a tensor product, block by block. A periodic axis has no border, as in 1.0.0; HEALPix data have none (M-MASK-HEALPIX).

**The padded fraction.** For a map at level d, f\[n\] ∈ \[0, 1\] is the share of its value at pixel n that comes from the padding. The plan computes it in NumPy, in float64, from the kernels:

- the field at level 0: f = 0 on every sample; a sample of the padding counts 1, whatever the padding mode;
- an operation with a kernel k, the smoothing kernel of a downsampling (M-DOWN) or a wavelet ψ\_ℓ at its level (M-CONV): f\_out = (|k| ⋆ f̃\_in) / Σ\_m |k\[m\]|, the correlation of that operation, with its offsets and its stride, applied to the moduli |k\[m\]| of the taps, f̃\_in being f\_in padded as the operation pads its input (⌊K/2⌋ samples on each side for M-CONV, 2 before and 3 after for M-DOWN), each sample of the padding counting 1; a downsampling keeps one sample in two, as M-DOWN does;
- the modulus leaves f unchanged;
- one fraction per map: the largest over all its orientation indices (ℓ for a first-layer map; ℓ₂ and ℓ₃ for a second-layer map).

The low-pass filter is not counted: the scale with the low-pass filter of a block keeps its border of M-BORDER-TENSORPROD (OP-81) until LF60. The mask is not counted either: the invalid pixels follow M-MASK and M-MASK-TENSORPROD, apart from the border.

**The crop.** ε = 0.05, a constant of ESTEL, not an option. The window of a map is a rectangle: the level without β pixels on each side of each axis, β the smallest width such that f ≤ ε on the whole rectangle. One width per map, for all its sides and axes; in a tensor product one width β\_a per block, from the fraction along the axes of block a, computed from the history of that block alone.

**A mean** runs over the window of its map; for a pair, over the intersection of the two windows, the larger width in each block; with missing data, over that window without the invalid pixels (M-MASK, M-MASK-TENSORPROD, M-MEAN). A window with no pixel leaves the mean empty: its coefficient is NaN, not computed, with one warning (M-MEAN, OP-3). No width is reduced to fit the level: the reduction of OP-13 is removed. With centring (LF33), the common window of a level (M-WIN) takes the largest width of the maps of that level.

**Values, with the kernels of 1.0.0** (2D, the study of issue #158): 2 px for W\_j x at its level; for ψ ⋆ U\_j₂ at the level of j₃, 3 px when j₃ − j₂ ≤ 1 and 2 px otherwise, where M-BORDER gives 2, then 4, 3 and 3; the common window of M-WIN, 3 px instead of 4. In 1D (the oracle, 128 samples, J = 5): 2 px for W\_j x; for ψ ⋆ U\_j₂ at the level of j₃, 3 px when j₃ = j₂ and 2 px otherwise; the common window, 3 px.

**Checked by** the widths above, reproduced by the oracle at 128² with J = 5 and L = 4, and a 1D case derived by hand from the taps of M-SMOOTH-1D and M-WAV-1D, written in its test.

**Changes values?** On non-periodic data only: the S3 and S4 whose width changes (3 px instead of 4 at j₃ = j₂; 2 px instead of 3 at j₃ − j₂ ≥ 2, and in 1D at j₃ − j₂ = 1 too), and every mean whose border OP-13 reduced, now NaN or over its new window. In 2D and 1D, S1, S2, mean and var keep their values where no border was reduced. Periodic data: no change.

**Open.** ε to measure again when LF22 changes the kernels (the study's range: 0.04 to 0.07, on one process, J = 5, L = 4); the crop of the low-pass scale, with LF60.
