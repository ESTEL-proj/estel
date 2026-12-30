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
- [6.7 `iso` on tensor products — M-RED-CONJUGATION](#67-iso-on-tensor-products--m-red-conjugation); its part on 2D, 1D and HEALPix data moved to `docs/maths.md`, §1.20, on 30 December 2026
- [6.8 Partitioned sums — M-PART](#68-partitioned-sums--m-part)
- [6.9 Level-wise gradients — M-GRAD](#69-level-wise-gradients--m-grad)
- [6.10 Requirements on the filters — M-FB](#610-requirements-on-the-filters--m-fb)
- [6.11 Strided second layer — M-STRIDE](#611-strided-second-layer--m-stride)
- 6.12: M-MASK-TENSORPROD, moved to `docs/maths.md`, §3.11, on 11 December 2026
- 6.13: M-CROP, moved to `docs/maths.md`, §1.12, on 14 December 2026
- 6.14: M-S1-EPS, moved to `docs/maths.md`, §1.17, on 23 December 2026
- 6.15: M-DOWN-MASK-LINEAR, moved to `docs/maths.md`, §1.18, on 24 December 2026
- 6.16: M-PS-1D, moved to `docs/maths.md`, §2.7, on 24 December 2026
- 6.17: M-PS-TENSORPROD, moved to `docs/maths.md`, §3.13, on 30 December 2026
- 6.18: M-ORIENT-TENSORPROD, moved to `docs/maths.md`, §3.12, on 30 December 2026
- 6.19: M-PS-FREQ, moved to `docs/maths.md`, §1.19 (2D and 1D data, on 24 and 29 December 2026) and §3.13 (tensor products, on 30 December 2026)
- [6.20 A mask per batch element — M-MASK-BATCH](#620-a-mask-per-batch-element--m-mask-batch)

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

## 6.7 `iso` on tensor products — M-RED-CONJUGATION

*The entry on 2D, 1D and HEALPix data moved to `docs/maths.md`, §1.20, on 30 December 2026 (LF32), with its notations, its definitions and "What is and is not invariant"; what `iso` becomes on tensor products (LF26) stays here until its engine.*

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
- **One block.** A product of one 2D block has the `iso` of 2D data (`docs/maths.md`, §1.20), bit for bit, since it applies the same reduction. A product of one 1D block with `iso=True` has the statistics of L = 1, as 1D data; its time reversal, `iso=(0,)`, gives their real parts. On two 1D blocks or more, `iso=True` averages over nothing and changes nothing: its canonical set is that of M-CANON, which already leaves out the duplicates.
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

## 6.20 A mask per batch element — M-MASK-BATCH

*New; in the register as LF54. It closes OP-26 on 2D, 1D and HEALPix data once its engine is written. What the card leaves open is proposed in the row of `docs/register/decisions.md` of 30 December 2026, under the maintainer's mandate of 23 December 2026, to be confirmed. Its oracle, `spec_apply_batch_cartesian` and `spec_apply_batch_healpix` (`src/estel/_spec/`), is written ahead of its engine.*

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
- **The spectrum** (M-PS-2D, M-PS-1D, M-PS-FREQ). The observed pixels are those of the element, O\_e = 1 − m\_e, in place of those "valid in every batch element and channel"; N\_obs and the prefactor of `pbc_nan_mask`, N\_pix / Σ\_n M\_b\[n\] O\_e\[n\], are per element, and each map is filled with its own mean, as today. The estimator is one for the batch: `nan_mask` or `pbc_nan_mask` as soon as one element has a missing pixel. A complete element then has the values it has alone, with `fft` or `pbc_mask`, to rounding: over all the pixels, Σ\_n f\_{b,c₁}\[n\] f\_{b,c₂}\[n\] is the sum of `fft` over the modes (Parseval). A bin without an observed pixel in one element raises, as for that element alone, and names it.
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

**What the engine needs.**

- **Static, in the plan and its key:** Nb; the masks of every level and layer, `(Nb, *level)`; the windows; h before the normalisation, `(Nb, n)`, and the counts Σ\_e h\_{e,k}. The h of normalised statistics is static too, but belongs to the statistics, whose layout holds it, as the layout that `normalize` returns today: it is made at the call, from the plan's and from the reference's table. An operator built with masks per element applies to batches of the same Nb and the same masks only; with a shared mask, the batch size stays free, and nothing changes.
- **The shapes of the weights.** A mask broadcasts over the channels and the orientations: the valid pixels of the field and of the reweighting maps 1/(1 − f), `(Nb, 1, *level)` against `(Nb, Nc, *level)`, with one more axis of length 1 per orientation axis; the distinct windows of a scale, `(D, Nb, *level)`, two windows being the same when they are in every element; the denominators, one per element and chunk, `(Nb, n)` for `(n,)`, and the counts of the pairs of windows of the centring, with the same leading axis Nb. A window of an element is no rectangle as soon as one element has a missing pixel: the slices of the plan without mask are not used.
- **No division by zero.** The compact layout holds the coefficients that one element has at least. An empty window has the denominator 1. That is not enough to make a coefficient 0 where h\_{e,k} = 0: h is also 0 over a window of one pixel, where S1 is the value of that pixel, and for the terms that are 0 whatever the data; and the windows of the two maps of a pair, which the Gram product takes, can each hold pixels that their intersection does not. So the stored value is multiplied by h, or taken through a `where` on it, which makes it and its gradient 0. The normalisation replaces S2 by 1 where an element lacks it, **before** the square root that gives σ: the gradient of √0, replaced afterwards, is NaN. The NaN are written by `full_grid` alone, from h; `to_vector`, the means over the batch and the reductions read h.
- **The reductions** of an element follow its own h, as for that element alone.
- **The spectrum:** the table of today, `(n_b, *spatial)`, holds the border mask, the observed pixels and the prefactor in one array. It is split: the border masks M\_b, `(n_b, *spatial)`, or their sides, once for the batch; O, `(Nb, 1, *spatial)`; and the prefactors, `(Nb, n_b)`. The table √W\_b of the modes does not depend on the mask and stays common.
- **`norm="ref"`:** a reference holds one row, or Nb, and says for each row which scales it has: the table of the σ present, one for the reference today, gains the axis of the rows. A coefficient whose σ the reference lacks is not stored today, NaN in the full grid and out of `to_vector` (OP-3); element by element, h becomes 0 there for the elements that this row normalises.
- **`Data`:** `data.mask` is `(*spatial)` or `(Nb, *spatial)`; `data[b]` selects the masks with the maps. The files of statistics hold the mask as it is; loading builds the plan again from an example of one map today, and needs one of Nb maps, the leading axis of the mask.
- **Memory.** The masks, windows and reweighting maps grow with Nb. Measured in float32 on the filters of ESTEL under one mask of 10 %, the spectrum apart: 7.1 maps of the data at 256 × 256 (J = 6), 7.2 at `nside` 32, 12.7 on 4,096 pixels in 1D; O adds one. At 256 × 256 a batch of 32 elements then holds about 70 MB of them, for 8 MB of data: 8 numbers per pixel beside the 250 that a loss and its gradient take (LF62), 3 % more. The plan keeps float64 copies of the windows and reweighting maps, about twice that. The table of the spectrum must be split as said above: as it is, one per element, it alone would add 15 maps, 27 on 4,096 pixels in 1D.

- **Checked by** the oracle's own tests (`tests/spec/test_mask_batch.py`): each element against the element alone, on 2D, 1D and HEALPix data, periodic and open, with two channels, reduced or not, spectra included (the oracle being written element by element, this checks how it assembles them); a shared mask bit for bit; an element that has S3 but not the S2 that divides it, under the three normalisations; and, as an independent check, `mean`, `var`, S1, S2, S3 and the `nan_mask` spectrum of a periodic batch of one channel written at once with the weights above, from the kernels alone. That last check leaves out S4, the low-pass scale, several channels and the normalisation.
- **Open.** Masks per channel (LF42) and tensor products. Syntheses with missing data (LF47) will need the loss over h: the target's coefficients are averaged over the elements that have them, and compared where the running fields have them too.
