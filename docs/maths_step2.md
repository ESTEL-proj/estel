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
- [6.5 Canonical coefficient set — M-CANON](#65-canonical-coefficient-set--m-canon)
- [6.6 Strict scale order — M-STRICT](#66-strict-scale-order--m-strict)
- [6.7 Isotropic reduction and conjugation — M-ISO2](#67-isotropic-reduction-and-conjugation--m-iso2)
- [6.8 Partitioned sums — M-PART](#68-partitioned-sums--m-part)
- [6.9 Level-wise gradients — M-GRAD](#69-level-wise-gradients--m-grad)
- [6.10 Requirements on the filters — M-FB](#610-requirements-on-the-filters--m-fb)
- [6.11 Strided second layer — M-STRIDE](#611-strided-second-layer--m-stride)
- 6.12: M-MASK-TENSORPROD, moved to `docs/maths.md`, §3.11, on 11 December 2026
- 6.13: M-CROP, moved to `docs/maths.md`, §1.12, on 14 December 2026
- [6.14 The ε of the cross S1 — M-S1-EPS](#614-the-ε-of-the-cross-s1--m-s1-eps)
- [6.15 Masks through linear downsamplings — M-DOWN-MASK2](#615-masks-through-linear-downsamplings--m-down-mask2)
- 6.16: M-PS-1D, moved to `docs/maths.md`, §2.7, on 24 December 2026
- [6.17 Power spectrum of tensor products — M-PS-TENSORPROD](#617-power-spectrum-of-tensor-products--m-ps-tensorprod)
- [6.18 Orientations of the blocks of a tensor product — M-ORIENT-TENSORPROD](#618-orientations-of-the-blocks-of-a-tensor-product--m-orient-tensorprod)
- [6.19 Bins at the physical frequency of each mode — M-PS-FREQ](#619-bins-at-the-physical-frequency-of-each-mode--m-ps-freq)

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

## 6.5 Canonical coefficient set — M-CANON

*In the register as LF20; the canonical set and the rule of `to_vector` decided on 24 November 2026 (LF20). Completed on 23 December 2026 (LF20, task 1), under the maintainer's mandate of that day: the set of every family in every geometry, with the low-pass terms of LF6. Its choices are proposed rows of `docs/register/decisions.md`, to be confirmed. Its oracle is written ahead of its engine: `spec_canonical_sets`, `spec_canonical_counts` and `spec_flatten_canonical` of `estel._spec.common`, with one function per geometry.*

Among the coefficients that ESTEL computes since LF6 (M-S1 to M-S4, M-CHAN, M-LOWPASS, M-IDX-TENSORPROD), some equal another one, or its conjugate, whatever the real data. The canonical set keeps one entry of each such group. It is what is computed, stored, returned by `to_vector` and summed in the synthesis loss; `full_grid` rebuilds the other entries from it. The groups are those of the statistics before M-NORM, and the normalisation keeps them: an entry and its conjugate or copy are divided by the same real numbers. The constants that `norm="self"` makes, an auto S2 equal to 1, are not such groups.

- **Decided on 24 November 2026 (LF20):** the non-redundant set is canonical: at j₁ = j₂, S4 keeps ℓ₁ ≤ ℓ₂ for an auto term and one channel order for a cross pair; 1D with L = 2 and products of 1D blocks only keep one of two conjugate orientations; the losses change. `to_vector` returns the canonical set: one real for an entry real by construction (auto S1, S2 and PS; the diagonal of S4, c₁ = c₂, j₁ = j₂, ℓ₁ = ℓ₂; every term whose last filter is low-pass in every block, Φ being real), two for any other, as the `is_complex` of a segment. Its squared norm is the complex loss of M-SYN-LOSS on the canonical set.
- **Notation.** That of tensor products (M-NOT-TENSORPROD), in every geometry: a scale j and an orientation ℓ have one entry per block, and 2D, 1D and HEALPix data are one block. In the scale j, block a is at a wavelet scale if j\_a < J\_a, and at its low-pass scale if j\_a = J\_a, with ℓ\_a = 0 (M-LOWPASS, "Index"). A filter, and its scale, are real when every block is at its low-pass scale: Φ is real. The indices of S3 are (j₂, ℓ₂; j₃, ℓ₃) and those of S4 (j₁, ℓ₁, j₂, ℓ₂; j₃, ℓ₃), the last filter last (M-S3, M-S4).
- **Three symmetries.** They are identities, with any mask and any border, and hold to rounding in floating point: the masks, the windows, the weights and the smoothing kernels are real and do not depend on the orientations, and the window of a pair of maps does not depend on their order (M-WIN).
  1. *The Hermitian symmetry of S4.* S4\[c₁, c₂; j₁, ℓ₁, j₂, ℓ₂; j₃, ℓ₃\] is the conjugate of S4\[c₂, c₁; j₂, ℓ₂, j₁, ℓ₁; j₃, ℓ₃\], centred or not (M-COV). Since j₁ ≤ j₂, both exist only at j₁ = j₂: at j₁ ≠ j₂ the entry of (c₂, c₁) is the conjugate of an entry that is not computed, so both channel orders stay. S3 has no such symmetry: its two arguments play different roles.
  2. *Conjugate orientations.* A 1D block with L\_a = 2 holds a filter and its conjugate, ψ₁ = conj(ψ₀) (M-WAV-1D). A scale j is *paired* when it has at least one block at a wavelet scale and each of them is such a block. For a paired scale, let σℓ be ℓ with ℓ\_a replaced by 1 − ℓ\_a in every block at a wavelet scale: the filter of (j, σℓ) is the conjugate of that of (j, ℓ), the other blocks holding the real Φ. On real data W\_{j,σℓ} x = conj(W\_{j,ℓ} x) and U\_{j,σℓ} x = U\_{j,ℓ} x, and the filter of (j, σℓ) applied to a real map gives the conjugate of what that of (j, ℓ) gives. So, in every family, σ on the orientation of the last filter (ℓ of S1 and S2, ℓ₃ of S3 and S4) gives the conjugate entry, and σ on the orientation of a first filter (ℓ₂ of S3, ℓ₁ and ℓ₂ of S4) gives the same entry. With the orientations of 1.0.0, no other filter has its conjugate among the filters: the orientations of a 2D block and the gauges of HEALPix data cover \[0, π) (M-RED-ISO, "Conjugation"), and a 1D block with L\_a = 1 has one filter; M-ORIENT-TENSORPROD adds the 2D blocks over \[0, 2π).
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
- **Rebuilding an entry left out.** In this order: each orientation that is not kept is replaced by σ of it, with a conjugation for the last filter and none for a first filter; then, at j₁ = j₂ in S4, if c₁ > c₂, or c₁ = c₂ and ℓ₁ comes after ℓ₂, (c₁, ℓ₁) and (c₂, ℓ₂) are exchanged, with a conjugation. The entry is the kept entry so reached, conjugated when the number of conjugations is odd; for a real entry a conjugate is a copy. `full_grid` does this.
- **Real entries.** Real by construction: `mean` and `var`; the auto S1 and S2; PS; the diagonal of S4 (c₁ = c₂, j₁ = j₂, ℓ₁ = ℓ₂); every entry whose last filter is real (symmetry 3). Every other kept entry is complex.
- **The vector.** `to_vector` returns the canonical set: the families in the order of M-FLAT (`mean`, `var`, S1, S2, S3, S4, PS), each in the row-major order of its full grid, without the entries that are not computed (M-FLAT, "Missing entries"); one real for an entry real by construction, two for any other, its real part then its imaginary part. So the cross-channel S1 and S2 give both parts, but at the real scale, where they are real (LF53; OP-37), and the diagonal of S4 one real, where 1.0.0 gives a null imaginary part too. The squared Euclidean norm of the vector is the sum of the squared moduli of the canonical entries: the loss of M-SYN-LOSS, with its weights, is the squared distance between two such vectors, so `to_vector` and the loss are one vector (OP-39). Each group of equal entries counts once in it, where the loss of 1.0.0 counts each of its entries.
- **Cross-channel S1 and S2 (LF53).** For a pair c₁ < c₂, S1 and S2 are complex at every scale but the real one. Their imaginary part holds the phase between the two channels: it is null when they are equal, and in general not when one is a shifted copy of the other (a shift of half the size leaves it null). The form of 1.0.0 leaves it out (OP-37); the vector above holds it, by the rule of "The vector": a cross pair gives S1 and S2 two reals at each kept entry and one at the real scale, 2JL + 1 each in 2D where the form of 1.0.0 gives JL + 1, so the vector grows by JL reals per family and per cross pair (16 for J = 4 and L = 4, 32 for S1 and S2 together). With one channel this rule changes nothing. The loss of a synthesis already reads both parts (M-SYN-LOSS, "Vector"): this rule changes `to_vector` alone, after which `to_vector` and the loss see the same coefficients (OP-39). A cross PS gives one real: averaged over a radial frequency, a cross-spectrum of real fields is real (`docs/maths.md`, M-PS-2D, "Estimators"; OP-19, closed). LF53 has no oracle function of its own: its vector is `spec_flatten_canonical`. **Checked by** the oracle's tests (`tests/spec/test_cross_channel.py`), on periodic 2D data, the other geometries sharing the rule and the function: with one channel, the S1 and S2 of the vector are those of M-FLAT's real form; with a channel that is a shifted copy of the other, the imaginary parts of the cross S1 and S2 are in the vector and are not null, and they are null to rounding when the two channels are equal; the squared distance of the S1 and S2 of two vectors equals the sum of the squared moduli of M-FLAT's complex form, which the real form of 1.0.0 misses by the squared imaginary parts of the cross terms; the cross-spectrum summed over the full plane is real.
- **2D and HEALPix.** No scale is paired. The set is that of M-LOWPASS without the entries of S4 at j₁ = j₂ that have ℓ₁ > ℓ₂ (auto term) or c₁ > c₂ (cross pair). Per channel, with T = J (J + 1) / 2:

```latex
n_{S_4}^{\text{canon}} = L^3 \tfrac{J(J+1)(J+2)}{6} + L^2\, T + JL + 1 - \tfrac{L(L-1)}{2}\,(L\, T + J)
```

  and a cross pair leaves out L³ T + J L² + 1 of the S4 entries of its two orders. S1, S2 and S3 keep the counts of M-LOWPASS.
- **1D.** With L = 1, as above with L = 1: only the order (c₂, c₁) of a cross S4 at j₁ = j₂ is left out. With L = 2 every wavelet scale is paired: only ℓ = 0 is kept, in every family, and the canonical set is that of L = 1, with its values (LF32, question 2; OP-40).
- **Tensor products.** The rules above, with multi-indices. A scale is paired when its blocks at a wavelet scale are all 1D blocks with L\_a = 2:
  - in a product of such 1D blocks, every scale but the real one;
  - in a product with a 2D block, the scales that take every 2D block at its low-pass scale: their 1D blocks then hold a filter and its conjugate alone.

  At a scale with a 2D block over \[0, π) at a wavelet scale nothing is paired: there the two orientations of a 1D block give the two sign combinations that differ for a real field (M-W1-TENSORPROD, "Why L = 2 in 1D blocks"). The convention of LF63 for products of 1D blocks, L = 1 in the first of them, removes the pairs of the scales that take that block at a wavelet scale, and leaves those that take it at its low-pass scale. A 2D block with its orientations over \[0, 2π), which every 2D block after the first has with LF63, holds each filter and its conjugate too: M-ORIENT-TENSORPROD, "Canonical set".
- **Counts.** Scale by scale, with n(j) the number of orientations of the scale j, the product of L\_a over its blocks at a wavelet scale, and r(j) the number kept, n(j) / 2 at a paired scale and n(j) at any other:
  - S1 and S2 at j: r(j) of n(j);
  - S3 at j₂ ≤ j₃: r(j₂) r(j₃) of n(j₂) n(j₃), in each channel order;
  - S4 at j₁ ≤ j₂ ≤ j₃, j₁ ≠ j₂: r(j₁) r(j₂) r(j₃) of n(j₁) n(j₂) n(j₃), in each channel order;
  - S4 at j₁ = j₂ ≤ j₃: r(j₁) (r(j₁) + 1) / 2 · r(j₃) for an auto term, r(j₁)² r(j₃) for a cross pair, in one channel order.

  A kept entry gives one real when j₃ is real, for the auto S1 and S2, and for the r(j₁) r(j₃) diagonal entries of an auto S4 at j₁ = j₂; two otherwise. For one channel, `mean` and `var` included, and for one cross pair, its two orders together:

| Geometry | J | L | computed since LF6 | canonical | reals of `to_vector` | a cross pair: computed, canonical, reals |
| --- | --- | --- | --- | --- | --- | --- |
| 2D, HEALPix | 4 | 4 | 1,670 | 1,406 | 2,446 | 3,302, 2,597, 4,869 |
| 2D, HEALPix | 6 | 4 | 4,358 | 3,818 | 6,898 | 8,662, 7,221, 13,765 |
| 2D, HEALPix | 8 | 4 | 8,966 | 8,054 | 14,870 | 17,862, 15,429, 29,701 |
| 2D, HEALPix | 6 | 8 | 31,558 | 26,686 | 50,654 | 63,014, 51,877, 101,253 |
| 1D | 4 | 1 | 62 | 62 | 82 | 110, 95, 153 |
| 1D | 4 | 2 | 278 | 62 | 82 | 534, 95, 153 |
| 1D | 6 | 2 | 670 | 128 | 184 | 1,310, 210, 355 |
| 2D+1D | (2, 2) | (4, 2) | 16,398 | 12,236 | 22,688 | 32,702, 23,472, 45,327 |
| 2D+1D | (4, 6) | (4, 2) | 811,678 | 711,528 | 1,390,464 | 1,622,910, 1,406,194, 2,780,707 |
| 2D+1D+1D | (4, 6, 2) | (4, 2, 2) | 39,203,270 | 34,843,340 | 69,135,262 | 78,404,326, 69,406,549, 138,269,445 |
| 1D+1D | (4, 6) | (2, 2) | 118,894 | 15,612 | 28,692 | 237,550, 29,884, 57,319 |

  In plain 2D with J = 4 and L = 4, S4 goes from 1,457 to 1,193 entries, and the vector from the 3,304 reals of 1.0.0's form (two for every entry of S3 and S4, one for the others) to 2,446. The set leaves out 11 to 18 % of an auto S4 and 15 to 24 % of the S4 of a cross pair (J = 4 to 8, L = 4). On the wavelet terms alone, those of 1.0.0, the counts are 1,474 and 1,234 for J = 4 and L = 4, of which S4 1,280 and 1,040, and the shares 11 to 19 % and 15 to 25 %: the numbers of LF20's card, and the canonical set that M-STRICT counts from. In 2D+1D with J = (4, 6), the Hermitian symmetry alone leaves 752,230 entries, and the paired scales, those with the 2D block at its low-pass scale, remove 40,702 more.
- **Reduced statistics.** The reductions (M-RED-ISO, M-RED-ANG, M-RED-SCALE; M-LOWPASS, "Reductions") are linear maps of the coefficients: they read an entry left out through its kept entry, as `full_grid` does, and give the values they gave. A reduced family has symmetries of its own: which of its entries are kept, and which are real, is written in M-ISO2, "The canonical set of reduced statistics" and "The vector", for 2D, 1D and HEALPix data (LF32: the real parts of `iso`, the harmonics h ≤ L / 2), with its oracle, `spec_canonical_sets_reduced`, and in M-ISO2, "Tensor products (LF26)", for `iso` on tensor products, with `spec_canonical_sets_iso_tensor_prod`. This entry and its oracle define the canonical set and the vector of the statistics that are not reduced; until the engine of LF32 follows M-ISO2, the vector of reduced statistics is that of M-FLAT, as in 1.0.0.
- **Changes values?** No coefficient changes: a kept entry has the value it had. `full_grid` returns the same tensors to rounding: a kept entry bit for bit, and an entry left out, rebuilt from its kept entry, within rounding of the value that was computed apart (5e-17 of the largest coefficient of its family in the oracle's tests). What changes: which entries are computed and stored, `to_vector`, its length and its entries, hence the loss of a synthesis, and the saved files.
- **Checked by** the tests of the oracle, on seeded data in every geometry (2D, 1D with L = 1 and L = 2, HEALPix, and the products 2D+1D, 1D+2D, 1D+1D with L = (2, 2), (2, 1) and (1, 2), and 1D+1D+1D; periodic and not, with a mask, two channels, without normalisation and with `norm="ref"`):
  - each entry left out equals the entry rebuilt as above, to rounding (`[rounding.float64]` of `tests/tolerances.toml`; found: at most 5e-17 of the largest coefficient of its family), with its NaN at the same places, and the imaginary part of each entry real by construction is null to 1e-12 of that coefficient;
  - the values of the kept entries of a family are distinct, up to a conjugation, beyond the same tolerance: with the check above, two entries are equal if and only if they are in one group, so nothing kept repeats another entry, and nothing more could be left out;
  - the closed forms of the counts equal the numbers of entries of the sets built one by one, on these cases, and give the table above (its row with L = 8 is computed outside the tests, which keep L ≤ 4);
  - the squared distance between the vectors of two fields equals the sum over the canonical entries of the squared moduli of their differences, with the weights of M-SYN-LOSS, and equals the same sum over the full set with each entry divided by the size of its group.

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

*In the register as LF32 (OP-5, OP-40). A test shows that STL's definition needs no change; its imaginary part is dropped, decided on 25 November 2026 (LF32), with `iso` in 1D and `angular_fourier` without `iso`. Completed on 23 December 2026 (LF32, task 1), under the maintainer's mandate of that day: those two decisions written, the cross S1 and S2, the low-pass terms of LF6, and the canonical set of the reduced statistics with its vector. Its choices are proposed rows of `docs/register/decisions.md`, to be confirmed. Its oracle is written ahead of its engine: `spec_iso_conjugation`, `spec_angular_fourier_conjugation` and `spec_canonical_sets_reduced` of `estel._spec.common`. It is for 2D, 1D and HEALPix data; `iso` on tensor products is at the end of the entry, "Tensor products (LF26)".*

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
- **Checked by** the tests of the oracle (`tests/spec/test_reductions_conjugation.py`), on seeded data in 2D with L = 4 and L = 3 (periodic and not, with a mask and `norm="ref"`, a cross pair alone), in 1D with L = 1 and L = 2 and on HEALPix with a mask, two channels:
  - `iso` equals the average over the 2L orientations of the last filter, summed entry by entry on the grids extended by conjugation, to rounding (`[rounding.float64]` of `tests/tolerances.toml`); it is unchanged, to rounding, by the action of a rotation by π/L on the coefficients, where the imaginary parts of the average of 1.0.0 change by more than a tenth of their size; its low-pass terms equal the averages over the first filters, summed entry by entry;
  - on 1D data, `iso` and `angular_fourier` with L = 2 equal those with L = 1 on the same data, to rounding, and their sets are the same;
  - `angular_fourier` without `iso` equals NumPy's orthonormal FFT of the grids extended by conjugation; the transform of the real parts alone has null odd harmonics of the last filter and the even ones of the whole, and that of the imaginary parts the reverse; a rotation by π/L multiplies each harmonic by the phase above; the terms whose last filter is at J, with and without `iso`, equal the FFT over the axes of their wavelets alone;
  - for each reduction and each case, each entry left out equals its source, conjugated or with the opposite sign as the set says, with its NaN at the same places, the kept entry of a group is its first in the row-major order, by the rule above for `iso`, and the parts null by construction are null, to rounding (found: at most 1.3e-15 of the largest coefficient of the family);
  - the kept entries of a family have distinct values, up to a conjugation and a sign, and no part of a kept entry is null unless the set says so, beyond the same tolerance (found: the closest two differ by 7e-8 of the largest kept entry of the family, and the smallest part is 2e-6 of it): nothing kept repeats another entry, and nothing more could be left out. After `scale_cosine` this is checked on the cases with no missing entry: M-RED-SCALE sets a missing entry to 0 for its transform, and a harmonic can then be null by its weights alone (found in 1D, non-periodic with a mask, J = 3: S3\[0; 1\] is missing and S3\[1; 2\] has the weight cos(π/2) in the harmonic 1), which is no symmetry of the family;
  - the vector rebuilds every entry of the reduced grids; the counts of `iso` equal the closed forms above, the table above is that of the sets built entry by entry, and the vectors have the lengths that an invertible transform keeps.

### Tensor products (LF26)

*In the register as LF26 (OP-44); `iso` on products decided on 25 November 2026. Written on 29 December 2026 (LF26, task 2), under the maintainer's mandate of 23 December 2026: what the decisions leave open is in proposed rows of `docs/register/decisions.md`, to be confirmed. Its oracle is written ahead of its engine: `spec_iso_tensor_prod`, `spec_iso_blocks_tensor_prod`, `spec_canonical_sets_iso_tensor_prod` and `spec_canonical_counts_iso_tensor_prod` of `estel._spec.tensor_prod`. `angular_fourier` and `scale_cosine` on products are LF68 (step 3): they keep the error of OP-44.*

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
- **Not covered here:** `iso` on data turned by an angle other than π, whose defect is that of the kernels ("What is and is not invariant"); the warning, which is the engine's.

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

## 6.14 The ε of the cross S1 — M-S1-EPS

*In the register as LF28. Decided on 24 November 2026 (question 1, answer (b)): an ε relative to each channel, scale and orientation replaces ε = 10⁻⁸ in M-S1 (OP-16): η times the mean modulus of the same map, with its mask and its border, computed where the auto S1 is not stored, with η = 10⁻⁸ and the safe division. Proposed in a row of `docs/register/decisions.md` of 23 December 2026, under the maintainer's mandate of that day, to be confirmed: the mean taken for each map of the batch, one η for float32 and float64, ε\_c differentiated, the branch of the safe division, and the one more global sum of a partitioned run. Its oracle is written ahead of its engine, `spec_cross_s1_summand` of `estel._spec.common` (LF28's task 2); no statistic of the oracle or of the library uses it yet (LF28's task 3).*

**Definition.** For a pair of channels c₁ < c₂, at a scale j and an orientation ℓ, let z\_c be the map of channel c whose modulus the auto S1 averages there ("The map and its mean", below), and ⟨·⟩ the mean of that S1:

```latex
\varepsilon_c(j,\ell) = \eta\, \big\langle \lvert z_c \rvert \big\rangle, \qquad \eta = 10^{-8}
```

```latex
r_c = \begin{cases} z_c\, (\lvert z_c\rvert + \varepsilon_c)^{-1/2} & \text{where } \lvert z_c\rvert + \varepsilon_c > 0 \\ 0 \cdot z_c & \text{elsewhere} \end{cases}
\qquad
S_1[c_1,c_2,j,\ell] = \big\langle r_{c_1}\, \overline{r_{c_2}} \big\rangle
```

It replaces the formula of M-S1 for c₁ < c₂. The auto S1, and every other family, are unchanged.

- **The map and its mean.** z\_c is W\_{j,ℓ} x\_c at a wavelet scale. At a scale whose last filter is a low-pass filter it is the map as M-COV and M-LOWPASS centre it, X − ⟨X⟩ where it is centred. On a tensor product it is the map of each scale, the mixed scales included (M-S-TENSORPROD); on HEALPix data, that of each orientation. The mean is that of the auto S1 of the same scale: over its window, with its mask and its border (M-WIN), so that ε\_c(j, ℓ) is η times the auto S1 of channel c at (j, ℓ) before any normalisation (M-ORDER, step 4). It is taken for each map of the batch, never over the batch, whatever `ref_batch_mean`: the statistics of a map do not depend on the other maps of its batch.
- **One η** for float32 and float64.
- **Channels without auto statistics** (M-CHAN, OP-30). ⟨|z\_c|⟩ is computed for every channel of a cross pair, and stored only where the auto S1 is.
- **The safe division.** |z\_c| + ε\_c vanishes at a pixel of the window only if ε\_c = 0, that is if the map z\_c is null over the whole window: a null channel, or a channel whose map vanishes at that scale and orientation. There r\_c = 0 · z\_c, by a double `where` as for the safe modulus (reference, §3.2.3, rule 3): with p = (|z\_c| + ε\_c > 0), r\_c = where(p, z\_c / sqrt(where(p, |z\_c| + ε\_c, 1)), 0 · z\_c). The branch 0 · z\_c is 0 where z\_c is finite and NaN where it is NaN, so a NaN map gives NaN. The cross S1 of a null map is then 0, with derivatives 0: a convention of the double `where`, the function having no derivative there ("Derivatives"), so that a synthesis that starts from a null channel gets no gradient from its cross S1.
- **Covariance.** For a > 0, x\_c → a x\_c multiplies z\_c and ε\_c by a, hence r\_c by √a: the cross S1 of a pair is multiplied by √a when one of its channels is scaled and by a when both are, and the cross S1 normalised with `norm="self"` (M-NORM) is unchanged. For a < 0, r\_c is multiplied by −√|a|: the cross S1 is multiplied by −√|a| when one channel is scaled and by |a| when both are, and with `norm="self"` it changes sign in the first case. In floating point these hold to rounding, as long as |z\_c|² neither underflows nor overflows in the safe modulus, as for the auto S1. For c₁ = c₂ the formula gives the auto S1 up to a factor 1 − O(η).
- **Derivatives.** ε\_c is differentiated as the rest of the computation, with no stop-gradient, so that the gradient computed is that of the cross S1 as defined. The cross S1 is homogeneous of degree 1/2 in each of its two channels, so its gradient with respect to x\_c grows as a^(−1/2) when the channel is scaled by a → 0: the bound ε\_c^(−1/2) on the first derivative of r\_c holds for a given field, not uniformly near a null channel. The second derivative of z (|z| + ε)^(−1/2) is not continuous at z = 0: along a line through 0 it jumps from +ε^(−3/2) to −ε^(−3/2), as with ε = 10⁻⁸ in 1.0.0, and the safe modulus gives a finite value there.
- **Partitioned sums** (M-PART). The summand of the cross S1 depends on a global sum, so the cross S1 is no longer a ratio of two sums over the pixels: ε\_c needs the global mean of |z\_c| before the sums of the cross S1 are formed. That is one more `_global_sum` per scale that has cross pairs, on the sums of the moduli, and, in a run that streams over the parts, a second pass over them at that scale, or its maps z\_c kept until the sum is known.
- **Changes values?** The cross S1 only. Against 1.0.0 the change depends on the amplitude of the maps, since the ε of 1.0.0 is absolute: of the order of 10⁻⁸ over the amplitude of z\_c, so 2·10⁻⁸ to 2·10⁻⁷ of the largest coefficient on fields of unit scale (measured), and 1 to 8 % on fields of amplitude 10⁻⁶. On fields of unit scale this is far above the float64 tolerances of the reference values (rtol 5·10⁻¹⁴ for S1) and below the float32 ones (rtol 8·10⁻⁵): under the prototype, the reference tests that went red in the fast tier were all float64.
- **Measured** on 23 December 2026, with a prototype in the loop of the library, not in the oracle (2D, 1D, a product 2D+1D and HEALPix at `nside` 4, with and without a mask). The scaling law for a = 10⁻⁶ and 10⁶ holds to 1.1·10⁻¹⁵ in float64 and 2.9·10⁻⁷ in float32, the level of the auto S1 in the same runs, where ε = 10⁻⁸ is off by 1 to 8 % at a = 10⁻⁶. The bias against η → 0 is 0.9 to 1.0 η. The gradient and a Hessian-vector product are finite in float32 and float64, on generic fields, with pixels where z = 0 and with a null channel. Euler's identity for one channel c of the pair, Σ\_n x\_c\[n\] ∂S/∂x\_c\[n\] = S/2, the sum over the pixels n, holds to 2·10⁻¹⁶, and to 3·10⁻⁹ with ε\_c held constant (one case, periodic 2D). The second-order tests of the repository that have a cross pair pass on JAX. The oracle, written after the prototype and apart from it, agrees in float64 on its own maps and windows (open 2D with a mask, periodic 1D, a product 2D+1D, HEALPix at `nside` 4 with a mask; the mixed scales and the low-pass scale included): the scaling law for a = 10⁻⁶ and 10⁶ to 3·10⁻¹⁶, where ε = 10⁻⁸ is off by 1.3 to 6.4 % at a = 10⁻⁶; a change of 2·10⁻⁸ to 7·10⁻⁸ of the largest coefficient against M-S1; a bias against η → 0 of 0.94 to 1.15 η. It equals a sum written pixel by pixel, and two closed forms: for two plane waves of one frequency, of moduli A and B, the second ahead of the first by the phase φ, √(A B) e^(−iφ) / (1 + η); to first order in η, S(η) − S(0) = −(η/2) ⟨r\_{c₁} conj(r\_{c₂}) (⟨|z\_{c₁}|⟩/|z\_{c₁}| + ⟨|z\_{c₂}|⟩/|z\_{c₂}|)⟩ with r at η = 0, which is why the bias is of the order of η and not η exactly. Float32 and the derivatives are not the oracle's: **[to verify]** by the tests of the engine (LF28, "Done when").
- **Open.** A variant measured in the same study and not taken: r\_c = z\_c (|z\_c|² + ε\_c²)^(−1/4), with the same ε\_c. It has the same covariance, a bias of η² in place of η, and a second derivative that is continuous at z = 0; it departs from STL's form and from the decision of 24 November 2026, and is left to the maintainer.

## 6.15 Masks through linear downsamplings — M-DOWN-MASK2

*In the register as LF52. Option (d) of its question 1, proposed on 10 December 2026; chosen in a proposed row of `docs/register/decisions.md` of 23 December 2026, under the maintainer's mandate of that day, to be confirmed. It replaces the threshold at every step of M-DOWN-MASK, and its two values of τ. Its oracle is written ahead of its engine for 2D, 1D and HEALPix data (LF52's task 3): the chain of a map, `spec_downsample_linear_cartesian` and `spec_downsample_linear_healpix` of `estel._spec`, and the maps of the statistics under the rule; no statistic of the oracle or of the library uses them yet (LF52's tasks 4 and 5).*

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
- **One τ** for every geometry, 0.33, where 1.0.0 has 0.33 in 2D and on HEALPix and 0.5 in 1D (OP-12). A fraction equal to τ is valid, as in 1.0.0. The plan computes f, the invalid pixels and the map 1/(1 − f) on the valid ones in float64, whatever the dtype of the data.
- **The first step is that of M-DOWN-MASK,** exactly: at d = d₀ + 1, f is its fraction and y⁽ᵈ⁾ its value. A map with no missing pixel has f = 0 at every level, and y⁽ᵈ⁾ is then M-DOWN. This is why the fraction is that of the invalid map, not one minus the downsampled valid map: the 2D smoothing kernel sums to 1.00000004 (OP-59), so the two differ by 4·10⁻⁸ per step. The two rules differ from the second step on: M-DOWN-MASK downsamples again the thresholded mask and the reweighted values, this entry m and (1 − m) y themselves.
- **f is not a share.** With the negative taps of the Cartesian smoothing kernels f leaves \[0, 1\]: −0.16 to 1.19 on the masks of the study of 10 December 2026. At a valid pixel 1 − f ≥ 1 − τ, and the division is safe; at an invalid one 1 − f can vanish or be negative. So what goes down the levels is the numerator, not y: an invalid pixel still feeds the next level, through the numerator and the fraction.
- **Layer masks** (M-MASK): unchanged. A convolved pixel is invalid when the wavelet support E touches an invalid pixel, the invalid pixels of a level being those of the rule above. The weights of the means stay 0 or 1: M-MEAN, M-WIN and M-COV are unchanged (question 2 of LF52: the rule of 1.0.0).
- **The low-pass filter** on 2D and 1D data, proposed; measured since ("Measured with the oracle"), with one case left open in 1D ("Open"). Φ (M-LOWPASS, "With a mask") is one more linear step, without the stride. For X = Φ x⁽ᴶ⁻¹⁾ and for an arm Φ D U\_{j₁}, the chain of the field, or of U\_{j₁}, goes on through Φ, with one threshold after Φ and none before it. U\_J = |X − ⟨X⟩| lives at level J − 1 with the invalid pixels of X, which are 0 or 1: a new chain starts from it for Φ U\_J, as from a layer-1 mask.
- **HEALPix,** proposed; measured since on the full sky ("Measured with the oracle"), not on a partial sky. The same rule with the Gaussian weights of M-DOWN-HEALPIX, which are positive and renormalised over the available pixels, so that f stays in \[0, 1\] there; τ keeps its value. Its Φ (M-LOWPASS, "HEALPix") is one more linear step, with one threshold after it, as on 2D and 1D data.
- **Tensor products,** proposed and **[to verify]**: only the masks were measured, on 10 December 2026, not the statistics. The fraction and the numerator go through the downsamplings of every block, which act on different axes and commute, and one τ applies to the fraction of the product: the masks do not depend on the order of the blocks (the same fraction in either order to 2·10⁻¹⁵). It replaces, in M-MASK-TENSORPROD, the thresholds τ\_a of the blocks, the mask steps T\_a and F\_a, and their interleaved order ("Order"), which LF8 keeps until this entry is implemented (decision of 10 December 2026). "Separable masks" no longer holds as written: for a mask that is a union of per-block masks, the fraction of the product is close to 1 − ∏\_a (1 − f\_a), which is not thresholded block by block (0.2 missing along each of two blocks is valid in each and gives 0.36, invalid, on the product), so the masks of the levels are no longer unions of per-block masks, nor the number of valid pixels a product of per-block counts. With a mask, the loop then downsamples along every block before it convolves: 1.26 to 1.36 times the work, counted that day; without a mask nothing changes.
- **Changes values?** Yes, with a mask, in every geometry: from the second downsampling on in 2D and on HEALPix; from the first in 1D, through τ; on tensor products, as in its block for a mask that lies on one block only and is constant along the others, and from the first step that mixes two blocks for any other mask, separable or not.
- **Measured** on 23 December 2026, with the oracle's maps and its two mask functions replaced; periodic 2D at 128² (64 draws) and 256² (32 draws) and 1D at 128 and 256 (64 draws), J = 5; the process and the paired z of `tests/consistency`; four masks: five holes, strips 1 to 3 pixels wide, 20 % and 2 % of scattered pixels; the wavelet scales only. The prototype divided by the downsampled valid map, which differs from 1 − f by the sum of the 2D kernel (OP-59), 4·10⁻⁸ per step: far below what the study resolves. No |z| is beyond the threshold of the test: the largest is 4.27 for 6.1 with 64 draws, and 6.89 for 7.07 with 32 draws. In 2D at 128², on the coefficients both rules compare, the RMS of masked − periodic is equal to or below that of 1.0.0 for the holes and the strips (up to 30 % smaller at scale 2 under the strips), and within a few percent under 2 % of scattered pixels, except S1 and S2 at scale 4 there, 20 % larger where both are below 1 % of the value. Under the strips it keeps 88 and 100 % of the pixels at scales 3 and 4, where 1.0.0 keeps 21 % and none; under 20 % of scattered pixels it computes scales 3 and 4, where 1.0.0 computes no scale. In 1D nothing is beyond the threshold under either rule; 1.0.0, with τ = 0.5, has S2 up to 16 % too high (z = 5.5) under 20 % of scattered pixels. Continuous weights (option (b) of LF52) have the smallest RMS in most rows, but S1 and S2 too high by 0.3 to 10 % in 2D under rule (b) of its question 2 (|z| up to 33 at 128²), and S2 by 5 to 27 % under rule (a).
- **Measured with the oracle** on 23 December 2026, its statistics computed with the maps of the rule (LF52, task 3), the low-pass scale included: the process, the masks, the paired z and the criterion of the study (a coefficient is compared when its mean keeps a quarter of its level), other draws, J = 5, the largest |z| at the wavelet scales and at the low-pass scale.
  - Periodic 2D at 128², 64 draws, threshold 6.1: 4.68 and 4.28 (M-DOWN-MASK: 4.68 and 5.52). At the low-pass scale the rule keeps every pixel under the strips and under 20 % of scattered pixels, where M-DOWN-MASK keeps 38 and 92 %.
  - Periodic 2D at 256², 32 draws, threshold 7.07: at the wavelet scales one coefficient is beyond it, under both rules alike, S1 at scale 1 under 2 % of scattered pixels, at 7.72 (0.42 % too high; S2 there 6.83, 0.88 % too high): the bias of the first step ("Limits"), which the study had at 6.89 on its draws. The low-pass scale is at 5.51 at most under the rule; M-DOWN-MASK has 7.90 there, on S4\[1, 1; J\] under the same mask.
  - Periodic 1D at 256, 64 draws: 3.56 and 4.73. Under 20 % of scattered pixels no wavelet term is compared there: the first layer keeps 24, 5, 14, 9 and 0 % of the pixels at scales 0 to 4, where M-DOWN-MASK keeps 24, 41, 83, 81 and 62 %. At 128, where level J − 1 has 8 pixels: two low-pass terms are beyond 6.1 under 20 % of scattered pixels, S3\[3; J\] at 6.79 and S4\[3, 3; J\] at 7.25, 84 and 88 % below their periodic values; both hold the arm Φ D U₃, whose layer-1 mask leaves 6 of the 16 pixels of level 3, and their windows hold 2 of the 8 pixels, the least that the criterion compares (8 under M-DOWN-MASK): a covariance centred over two pixels. M-DOWN-MASK has 5.61 at most under that mask, on S3\[0; J\]. Under the three other masks the rule has 4.20 and 2.79 at most.
  - HEALPix, full sky at `nside` 16, J = 3, L = 4, 64 draws; the field is a white noise smoothed three times by Φ, exponentiated as the process of the study; five discs (5.6 % missing), 20 % and 2 % of scattered pixels: 4.37 and 4.12 (M-DOWN-MASK: 4.37 and 3.78). Under 20 % of scattered pixels the rule keeps every pixel of level 2, where M-DOWN-MASK keeps 45 %.
- **Limits.** The first step, which this rule shares with 1.0.0, has a small bias of its own: at 256² under 2 % of scattered pixels, S1 and S2 at scale 1 are 0.3 and 0.65 % too high (z = 6.9 and 5.6), from the coarse pixels kept with up to a third of their input missing. In 1D, τ = 0.33 leaves fewer pixels than τ = 0.5: nothing is compared at scales 1 and 2 under 20 % of scattered pixels (N = 128), the RMS of S2 at scale 4 under five holes is 0.82 where 1.0.0 has 0.17 (N = 256), and the study of 10 December 2026 found no valid pixel at the second time scale under whole missing hours. One process and one seed of masks.
- **Open.** Its cost in the loop (LF52, task 7); the statistics of tensor products under the rule, and HEALPix on a partial sky; whether a term of the low-pass band is kept when its window holds very few pixels, a question on the window as much as on this rule (1D at 128 under 20 % of scattered pixels, "Measured with the oracle"); on a tensor product, how Φ⁽ᵃ⁾ at a mixed scale enters the chain: on the fraction and the numerator before the wavelets of the other blocks, or in block order on the convolved map as a new chain; the item of LF52's "Done when" on float32 and float64.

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
- **One block.** A product of one block has no low-pass bin: its bins, its spectrum and its shape are those of M-PS-2D or M-PS-1D on the same data, as its scattering statistics are those of the geometry of its block (OP-82). The low-pass bin exists to cover what a product of bins leaves out, and one block leaves nothing out of a product.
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
## 6.19 Bins at the physical frequency of each mode — M-PS-FREQ

*In the register as LF49. Decided on 25 November 2026 (question 1, answer (b)): W\_b is evaluated at each mode's physical frequency, with no radial index and no rounding. Proposed in a row of `docs/register/decisions.md` of 23 December 2026, under the maintainer's mandate of that day, to be confirmed: the modes kept, the band and the centres in cycles per pixel, the borders unchanged, and what the rule becomes on 1D axes and in the blocks of tensor products. Its oracle, `spec_spectra_frequency_2d`, `spec_spectra_frequency_1d` and `spec_spectra_frequency_tensor_prod` (`src/estel/_spec/spectra.py`), is written ahead of its engine.*

**What it replaces in M-PS-2D:** "Fourier modes and radial frequencies"; the unit of "Range" and the variable of "Log-Gaussian windows"; "Bin normalisation", with N\_k; the radial spectrum P(k) of `fft`; √W\_b(round(|𝐤|)) in "Band maps", with its cut at N\_max; and the expression of `bin_centers` in "Options". Everything else holds as written there: J, J\_min and the number of bins, the borders, the three band estimators, the filling, the choice of estimator, the errors, the channel pairs, "In the scattering operator" and the other options. Cross-spectra are real for the reason M-PS-2D gives: 𝐤 and −𝐤 have the same frequency, f(−𝐤) = f(𝐤), hence the same weight, and their two terms are conjugate for real fields.

**Definition.**

- **Modes, and their weight on the half plane.** On the full plane, 𝐤 = (k₁, k₂) with kᵢ ∈ {−⌊Nᵢ/2⌋, …, ⌈Nᵢ/2⌉ − 1}. The half plane of the real FFT along the last axis has k₂ ∈ {0, …, ⌊N₂/2⌋}, and a mode there has the weight w\_𝐤 = 1 for k₂ = 0 and, when N₂ is even, for k₂ = N₂/2, and w\_𝐤 = 2 otherwise, the last column of an odd N₂ included. Every sum below runs over the full plane; on the half plane each term is multiplied by w\_𝐤, in Z\_b and in PS\_b alike.
- **Frequency of a mode,** in cycles per pixel:

```latex
f(\mathbf{k}) = \sqrt{\Big(\frac{k_1}{N_1}\Big)^2 + \Big(\frac{k_2}{N_2}\Big)^2}
```

  exact: no radial index and no rounding. Two modes of the same frequency on the two axes of a rectangular image, (k, 0) and (0, k N₂ / N₁), have the same weight in every bin (OP-6, which this entry closes once implemented).
- **Modes kept.** Those with f ≤ 1/2: the disk of ½ cycle per pixel, where the coverage of the wavelets ends, which is the cut of the synthesis pre-filter (LF64, decision of 25 November 2026). It is tested in integers, 4 (k₁² N₂² + k₂² N₁²) ≤ N₁² N₂², so that a mode on the circle is kept whatever the rounding: the Nyquist modes of the axes of an even size, and a few others, as (±6, ±8) and (±8, ±6) at 20 × 20. In float64 a test on f gives the same modes for every size from 8 to 128; in float32 it does not (59 × 120, 85 × 88 and 118 × 120, 4 modes each). The other modes, in the corners of the plane, have W\_b = 0 in every bin. M-PS-2D keeps round(|𝐤|) ≤ N\_max: 843 modes where the disk has 795 at 32 × 32, 852 where it has 1,595 at 32 × 64, and the same 861 at 33 × 33.
- **Range, bins, windows.** In cycles per pixel, with ξ₀ = 1/(2√2): f\_min = ξ₀ / 2^(J−1) and f\_max = ξ₀ / 2^(J\_min), the numbers that M-PS-2D writes k\_min / (2 N\_max) and k\_max / (2 N\_max). J by default is ⌊log₂ min(N₁, N₂)⌋ − 2 (M-DEF), and the number of bins that of M-PS-2D; the edges are evenly spaced in ln f from ln f\_min to ln f\_max, ln c\_b is the middle of the bin b and Δ its width. For a kept mode with f > 0:

```latex
W_b(\mathbf{k}) = \exp\Big(-\frac{(\ln f(\mathbf{k}) - \ln c_b)^2}{2\Delta^2}\Big), \qquad Z_b = \sum_{\mathbf{k}} W_b(\mathbf{k})
```

  and W\_b(𝟎) = 0. `bin_centers` is c\_b itself, already in cycles per pixel: the numbers of 1.0.0, which are now the frequencies of the modes on every size, where the unit of M-PS-2D reads k / (N − 1) on an odd side (LF61).
- **Estimators.** `fft`: PS\_b = (1/Z\_b) Σ\_𝐤 W\_b(𝐤) Re(x̂\_{c₁}(𝐤) conj(x̂\_{c₂}(𝐤))). The band maps of the three others are FFT2⁻¹(x̂ √W\_b(𝐤)), and their weighted means those of M-PS-2D, over this Z\_b.
- **The borders** β\_b are unchanged, value for value. With N\_max = ⌊min(N₁, N₂)/2⌋, the sum of M-PS-2D reads W\_b at the frequencies k / (2 N\_max), k = 0 … N\_max, at the radii ρ = 0 … N\_max: N\_max sets there the number of steps of a quadrature on \[0, 1/2\] and the number of radii, and nothing else. OP-96 is kept.
- **1D axes and tensor products** (M-PS-1D, `docs/maths.md`, §2.7, which ESTEL computes; M-PS-TENSORPROD, whose engine is to come). A 1D mode k₁ has the frequency |k₁| / N, and its windows are read there: the values of M-PS-1D on an even N, where 2 N\_max = N, and the exact frequency on an odd N. Every 1D mode is kept, since |k₁| / N ≤ 1/2. In a tensor product, the radial frequency k\_a of each block becomes its frequency f\_a by this entry (a 2D block as above, on its own sizes, its modes beyond ½ cycle per pixel left out of every joint bin), and the low-pass bin of the block is W\_φ(f\_a) = exp(−f\_a² / (2σ²)) at the modes the block keeps, with σ = c₀ e^(−hΔ) / h in cycles per pixel, c₀ being the centre of the first of its n\_b bins. The Z of each bin of a block is the sum of its window over the modes of the block, Z\_φ included, with no N\_k; `bin_centers` is c\_b itself, in cycles per pixel, and 0 for the low-pass bin. Everything else is that of M-PS-1D and M-PS-TENSORPROD: the joint bins, the mean left out of the bin that is low-pass in every block, the estimators, the crops per block, the choice of estimator, the errors, the shape and the pairs. **On the half plane** of the real FFT along the last axis of the data, the weight w\_𝐤 is that of the last axis of the whole product, applied once to the joint window and never block by block: with k the frequency number along that axis and N its size, 1 for k = 0 and, when N is even, for k = N/2, and 2 otherwise. For 1D data that axis is the only one. The borders of a 1D axis and those of the low-pass bins stay those of M-PS-1D and M-PS-TENSORPROD, their windows read at the frequencies k / (2 N\_max) as above. Every frequency of every Cartesian spectrum is then a physical frequency.
- **Changes values?** Yes. Every 2D spectrum, for each estimator: rectangular images through the binning, square images through the rounding removed. And, where LF10 has landed first: 1D spectra on an odd N (a window moves by up to 0.08 at N = 33; on an even N they change by rounding only), and the spectra of tensor products with a 2D block or an odd 1D axis. The borders, the number of bins and `bin_centers` do not change.
- **Measured** on 23 December 2026, in float64, on the expected binned spectrum of a power law f⁻³, Σ\_𝐤 W\_b(𝐤) f(𝐤)⁻³ / Z\_b, with the default number of bins. **Rectangles, at J = 3:** a 32 × 64, a 32 × 48 and a 32 × 128 image agree with a 32 × 32 one within 0.08 % in every bin, where M-PS-2D is off by a factor 3.0 to 3.1, 1.9, and 10.8 to 12.4: the numbers of the decision of 25 November 2026, reproduced. Without the cut at ½ cycle per pixel they agree within 0.08 % too: at 32 × 32 and J = 3, 3.4 % of the Z\_b of the last bin would lie beyond it, and less than 0.4 % of any other. **Squares:** the rounding of 1.0.0 removed (the mode (1, 1), of frequency 1.41 / N, counted at 1 / N) moves that expected spectrum by +14 % in the lowest bin and +0.5 to +4.5 % elsewhere at 32 × 32 with its default J = 3, and by +11.5 % and +0.2 to +7.5 % at 16 × 16 with its default J = 2. It moves the lowest bins more when J is one above the default, where they reach the first modes: +45, +24, +12 and +14 % in the four lowest bins, at 16 × 16 (J = 3), 32 × 32 (J = 4) and 64 × 64 (J = 5). A white spectrum has the expectation 1 in every bin under both rules: the rule moves the bins of a field through the slope of its spectrum. The borders equal those of M-PS-2D on 16 × 16, 32 × 32, 64 × 64, 33 × 33, 32 × 64, 17 × 16 and 48 × 32, and the centres in cycles per pixel are equal to rounding.
- **Measured on the other geometries,** on 24 December 2026, on the same power law, f⁻³, with the default bins; in a product f is there the total frequency of the mode, √(Σ\_a f\_a²). **An odd axis:** M-PS-1D reads the mode k₁ at |k₁| / (N − 1), too high by the factor N / (N − 1), and the rule lowers every bin by about 1 − ((N − 1) / N)³: 14 to 17 % at N = 17, 8 to 9 % at 33, 4 to 5 % at 65 and 2 to 3 % at 129. **A rectangular 2D block:** the joint bins of 32 × 64 × 32 against those of 32 × 32 × 32, at J = (3, 3), agree within 0.1 % in the 48 bins that are not low-pass in both blocks, where M-PS-TENSORPROD is off by a factor 1.05 to 2.8. The bin that is low-pass in both blocks keeps a factor 1.49 (2.4 before): the longer side brings modes of lower frequency into it, (0, ±1) at 1/64 cycle per pixel, which this spectrum weighs most. It is a property of the data, not of the binning, and how far it reaches depends on the spectrum: with a law that is a product over the blocks, f₀⁻³ f₁⁻³, null where one of them is 0, the 6 bins that are low-pass in the 2D block only keep a factor 2.2 as well. **A square 2D block:** on 32 × 32 × 32 the rule moves the joint bins by +0.3 to +11.5 %, the rounding removed.
- **Open.** Nothing for 2D and 1D data: on 1D data the engine comes after that of LF10, and changes the spectra of odd sizes only, which `STOperator` does not compute (OP-97). For tensor products, whether it lands with the engine of LF10, so that their spectra change once, or after it.
