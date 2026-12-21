+++
id = "pr408-cost"
title = "What the value changes of #408 cost"
pr = 417
date = 2026-12-20
machine = "apple-m1-pro"
verdict = "baseline"
results = ["bench/results/2026-12-20-apple-m1-pro-compare.json", "bench/results/2026-12-20-apple-m1-pro-compare-2.json", "bench/results/2026-12-20-apple-m1-pro.json"]
current = "bench/results/2026-12-20-apple-m1-pro.json"
+++

## What this report is

A measure of the current state after #408 (LF57, LF33, LF6 and LF60: the border crop M-CROP, the
windows of each pair M-WIN, the centred covariances M-COV, the low-pass filter in every family
M-LOWPASS and the crop of its terms), which changed the statistics and added coefficients. It
says what users will feel, and where the extra time goes. Between #408 (`214bb58`) and B
(`6d550f1`), only the oracle changes in `src/`: B against A is the cost of #408's engine alone.

The decision, the maintainer's, on 20 December 2026: this measure is accepted as a `baseline`,
and its native run becomes the current performance. It decides no optimisation.

## How it was measured

- **Machine:** the Apple M1 Pro of the baseline of 1.0.0 (10 cores, 32 GiB), macOS 26.6.2, on AC
  power, Low Power Mode off, otherwise idle. Python 3.11.18, NumPy 2.4.6, PyTorch 2.15.0,
  JAX 0.10.2.
- **Comparison:** `make bench BENCH_CHECK=oracle BENCH_ARGS="--compare 5f1a188 origin/main
  --rounds 3"`: A = `5f1a188` (`main` before #408), B = `6d550f1` (`origin/main`), the seven
  cases of `bench/cases.toml`, PyTorch, CPU, float32, 4 threads, one warm-up and five timed runs
  per measure, 3 alternating rounds of fresh processes. B is checked against the oracle: every
  statistic within `[rounding.float32]` (at most 0.23 of the tolerance, S3 of `planar-open`). It
  took 7 minutes.
- **Noise floor:** not measured again. That of the comparison mode is about ±2.5 % (reference,
  §6.3, "Comparisons"), measured with `main` against `main` on the Apple M3 of step 1; a single
  round can be 5 to 20 % off. On this M1 Pro, the native run below pairs `main` and the working
  tree at the same commit, one round of a commit against itself: ratios 0.97 to 1.04 on the
  forward pass, 0.97 to 1.02 with the gradient, 0.88 to 1.06 on the build.
- **Sandbox:** every measured process printed `OMP: Warning #179: Function Can't set size of /tmp
  file failed`: the session's sandbox kept libomp from writing its registration file in `/tmp`,
  and libomp fell back to another way of registering. It should not change the timings.
- **Current run:** one plain `make bench` of B on a clean tree,
  `bench/results/2026-12-20-apple-m1-pro.json`, the figures of the current performance.
- **Profiles** (not part of the benchmark, and not in the repository: scripts of the measuring
  session): at A and at B, on `2d-default-256` and `tensor-prod-2d1d-64`, a `cProfile` of the
  first build in a fresh process; wall-clock timers around the functions of the loop, with
  exclusive time, on five forward passes and five gradients; PyTorch's profiler on three
  gradients; and B without the centring (the corrections of M-COV and the centring of the
  low-pass maps replaced by the identity, the same coefficients), which gives the cost of the
  centring by difference. The same at the sizes of the fast tier (32 × 32 and 64 × 64, J = 3 and
  4; 2D+1D 16 × 16 × 8 and 32 × 32 × 16). All in float32, with 4 threads, in one process.

## The ratios B / A

The median of the 3 rounds and its range; below 1, B gains.

| case | coefficients A → B | build | forward | forward + gradient | memory (peak − baseline) | peak once built | peak memory |
|---|---|---|---|---|---|---|---|
| planar-periodic | 11,706 → 12,720 (+8.7 %) | 1.29 (0.83–1.32) | 1.01 (0.97–1.03) | 1.04 (0.99–1.05) | 0.97 (0.92–0.99) | 0.99 | 0.98 |
| planar-masked | 7,090 → 7,656 (+8.0 %) | 3.20 (3.09–3.30) | 1.11 (1.10–1.19) | 1.22 (1.05–1.26) | 1.01 (1.01–1.11) | 1.20 | 1.01 |
| planar-cross | 31,508 → 34,602 (+9.8 %) | 1.32 (1.29–1.37) | 1.05 (1.02–1.07) | 1.01 (1.00–1.07) | 1.01 (1.00–1.03) | 1.01 | 1.01 |
| planar-open | 11,706 → 12,720 (+8.7 %) | 5.77 (5.63–7.34) | 1.11 (1.01–1.15) | 1.13 (1.03–1.19) | 1.04 (1.04–1.07) | 1.46 | 1.03 |
| tensor-prod-2d1d-64 | 212,720 → 334,668 (+57 %) | 1.54 (1.50–1.56) | 1.16 (1.14–1.19) | 1.17 (1.13–1.19) | 1.07 (1.06–1.14) | 1.01 | 1.07 |
| healpix-masked-64 | 2,922 → 3,312 (+13 %) | 0.99 (0.99–1.04) | 1.04 (0.81–1.06) | 0.98 (0.67–1.00) | 1.02 (1.01–1.16) | 1.02 | 1.01 |
| 2d-default-256 | 7,905 → 8,679 (+9.8 %) | 2.83 (2.45–4.13) | 1.12 (1.10–1.41) | 1.30 (1.28–1.33) | 1.02 (1.00–1.04) | 1.04 | 1.01 |

In absolute terms (medians of the rounds), B takes longer than A by:

- **the forward pass:** 1 to 13 ms on the four Cartesian cases of 512 × 512 and 256 × 256 pixels
  (56 to 86 ms at A), 5 ms on `2d-default-256` (33 ms), 113 ms on the tensor product (0.73 s);
- **with the gradient:** 0 to 41 ms on those four cases (0.16 to 0.25 s), 28 ms on
  `2d-default-256` (92 ms), 0.38 s on the tensor product (1.97 s);
- **the build:** its large ratios are small times: 0.01 s more on periodic data, 0.08 s at
  256 × 256 and 0.19 s at 512 × 512 without periodicity, 0.02 s on the tensor product.

The memory of the computation moves by at most 7 % (the tensor product, with 57 % more
coefficients). HEALPix moves within the noise.

What a user feels: on 2D data at the benchmark's sizes, from within the noise to 12 % more time
for the statistics and to 30 % for the gradient, the most on the default path of `STOperator`
(standardisation, norm="self"), with 8 to 10 % more coefficients; on a 2D+1D tensor product,
16 to 17 % more time for 57 % more coefficients.

**Against the block it replaces.** The block of current performance moves by more than these
ratios: on the tensor product, from 0.639 to 0.814 s on the forward pass (+27 %) and from 1.725
to 2.338 s with the gradient (+36 %), where #408 accounts for 1.16 and 1.17. A itself is 0 to
14 % above the block of 1.0.0 on the forward pass (+14 % on the tensor product, whose engine
changed between 1.0.0, `4049b66`, and `5f1a188`), and a single native run differs from the
medians of the comparison (the gradient of `healpix-masked-64`, 1.149 s against 1.051 s; the
build of `planar-masked`, 0.321 s against 0.272 s). A difference from the block of 1.0.0 is not
#408's cost alone; the ratios above are.

## Where the time goes

### The build

The first build in a fresh process is what the benchmark times. At B it adds:

- **The crop widths of M-CROP** (`wavelets._operator.crop_widths_cartesian`), computed in NumPy
  float64 at full resolution by a loop over the taps of each kernel
  (`_fraction_step_cartesian`): nearly all of the extra build of non-periodic 2D data, about
  0.08 s at 256 × 256 and 0.2 s at 512 × 512. It is cached per configuration (`lru_cache`, 32
  entries): a second build of the same configuration takes as long as at A (31 ms against 29 ms
  at 256 × 256, 32 against 31 at 512 × 512). Its temporary float64 fractions are probably the
  higher peak once built of `planar-open` and `planar-masked` (+0.1 GiB; not profiled).
- **The static check of the terms that are 0 whatever the data** (`_zero_terms`): 11 to 13 ms, of
  which about 10 ms import `numpy.random` (once per process, A never imports it); the 64 random
  maps and the check itself take 1 to 2 ms.
- **Larger plan tables** (layout, index sets, windows of each pair) for the extra coefficients:
  a few ms, about 10 ms on the tensor product.

### The forward pass and the gradient: `2d-default-256`

Single process, medians of five runs (A: forward 33 ms, gradient 94 ms; B: 38 ms and 120 ms).

| share of the extra time | forward (+4.9 ms, +15 %) | gradient (+26.5 ms, +28 %) |
|---|---|---|
| the centring of M-COV (B without it, by difference) | 3.3 ms, about 2/3 | 18.7 ms, about 70 % |
| the low-pass scale J: its arms Φ U\_j₂, its band map X, their Gram products and chunks | about 1.2 ms, about 1/4 | about 2 ms in the forward part, more in the backward |
| more chunks to gather, divide and pack; the spectrum | about 1 ms | the rest |

- **The new coefficients** (the low-pass terms of S3 and S4, about 9.8 % of the count) cost about
  4 % of A's forward time: the low-pass scale works at the coarsest level, on few pixels.
- **The centring** costs more than the new coefficients: the means of each map over each window
  of the level (`_loop.window_sums`), the correction of the Gram products in
  `_loop.second_layer_sums`, that of S2 (`_loop.first_layer_centring`), and the low-pass maps
  centred first in float64 (`_loop.centred_first`). Each is a small operation, repeated per scale,
  and its backward is several more: PyTorch's profiler shows the extra gradient time in `add`,
  `copy_`, `fill_`, `sum`, `view`, `select`, `slice_backward`, `index_add` (about +15 ms
  together), while the matrix products (`bmm`) grow by only 1.5 ms. The cost is in the number of
  operations, not in arithmetic.

### The forward pass and the gradient: `tensor-prod-2d1d-64`

A: forward 0.72 s, gradient 2.02 s; B: 0.81 s and 2.36 s.

- **The new coefficients** (the low-pass terms in each block, +57 % of the count) take nearly all
  of the extra forward time, +90 ms (+13 %): about 53 ms to bring and filter the extra arms
  along the blocks, 25 ms of Gram products at the scales with a low-pass filter in a block, and
  about 10 ms to gather and pack the extra chunks. In the gradient the same work shows as more
  matrix products and convolutions, in self time per gradient: `bmm` +77 ms,
  `_slow_conv2d_backward` and `convolution_backward` +74 ms, `_nnpack_spatial_convolution`
  +49 ms. This is real arithmetic, below its share of the count.
- **The centring** is under 1 ms of the forward pass. In the gradient, B without centring is
  74 ms faster, 3 % of 2.36 s, within the run-to-run noise of a single process: not resolved.
- **The build** adds 20 ms, the check of the terms that are 0 whatever the data and larger
  tables.

## What the fast tier saw

Its tests are small: there, #408 costs 1.3 to 2.2 times, and **not because of the build**. At the
sizes of the fast tier, B against A (warm build, then medians of five runs, one process):

| configuration | coefficients | build | forward | forward + gradient | share of the centring in the extra time (forward, gradient) |
|---|---|---|---|---|---|
| 2D 32 × 32, J = 3, open | 1,498 → 1,744 | 0.96 | 1.82 (2.8 → 5.2 ms) | 2.15 (10 → 22 ms) | 55 %, 55 % |
| same, default path | 1,504 → 1,750 | 1.05 | 1.87 | 1.98 | 40 %, 39 % |
| 2D 64 × 64, J = 4, open | 2,914 → 3,304 | 1.12 | 1.59 | 1.81 | 58 %, 58 % |
| 2D 32 × 32, J = 3, periodic | 1,498 → 1,744 | 1.01 | 1.78 | 1.68 | 19 %, 21 % |
| 2D+1D 16 × 16 × 8 | 17,628 → 32,704 | 1.09 | 1.53 | 1.77 | about 0, 11 % |
| 2D+1D 32 × 32 × 16 | 43,396 → 77,240 | 1.08 | 1.34 | 1.43 | 14 %, about 0 |

The warm build costs the same (25 to 30 ms at A and B): the crop widths are cached per
configuration, and cost little at these sizes. The extra time of the forward pass and the
gradient is a nearly fixed number of small operations per scale (the centring's means and
corrections, the low-pass scale), so their cost does not shrink with the pixels: +2.3 ms on a
forward pass of 2.8 ms at 32 × 32, but +4.9 ms on 33 ms at 256 × 256. On non-periodic 2D data,
the centring is about half of it; on periodic data, where the mean of the band map is proved
zero, and on tensor products, most of it is the low-pass terms, whose count grows by 86 % on the
smallest 2D+1D. A test that takes a gradient at these sizes sees about twice the time.

These configurations were measured in float32, with 4 threads, in one process; the fast tier
runs mostly in float64, in pytest-xdist workers (since #414), and some of its tests take second
derivatives. That may explain the 1.5 to 3 times its tests showed against 1.3 to 2.2 here; it
was not measured.

## On JAX

The same comparison with `--backend jax` (`bench/results/2026-12-20-apple-m1-pro-compare-2.json`,
JAX 0.10.2, 3 rounds; JAX's CPU threads are not fixed, so its noise floor is not that of
PyTorch). B is within the oracle's tolerances there too. The first calls are the medians of the
3 rounds.

| case | forward | forward + gradient | memory (peak − baseline) | peak memory | first call of the operator, A → B (s) | first gradient, A → B (s) |
|---|---|---|---|---|---|---|
| planar-periodic | 1.00 (0.97–1.00) | 1.04 (1.03–1.04) | 1.00 | 1.00 | 0.76 → 0.85 | 2.46 → 3.01 |
| planar-masked | 1.12 (1.00–1.20) | 1.17 (1.13–1.21) | 1.32 | 1.28 | 0.70 → 1.20 | 2.26 → 4.26 |
| planar-cross | 0.99 (0.96–1.09) | 1.02 (0.95–1.06) | 1.07 | 1.06 | 0.79 → 0.91 | 2.52 → 3.33 |
| planar-open | 1.22 (1.20–1.25) | 1.24 (1.14–1.27) | 1.34 | 1.30 | 0.77 → 1.35 | 2.63 → 4.51 |
| tensor-prod-2d1d-64 | 1.18 (1.16–1.43) | 1.10 (1.04–1.28) | 1.13 | 1.13 | 2.39 → 3.88 | 7.41 → 11.84 |
| healpix-masked-64 | 0.97 (0.93–0.98) | 1.13 (1.10–1.24) | 1.09 | 1.09 | 0.73 → 1.16 | 1.73 → 3.13 |
| 2d-default-256 | 1.20 (1.06–1.28) | 1.25 (1.25–1.29) | 1.34 | 1.28 | 0.90 → 1.46 | 2.75 → 4.63 |

Once compiled, JAX costs 0.97 to 1.25 times as long, as PyTorch does; the forward pass of HEALPix
is faster in every round. What grows is the compilation: the first call of the operator takes
1.1 to 1.7 times as long, and the first gradient 1.2 to 1.9 times (+0.6 to +4.4 s), since the
centring and the low-pass terms add operations to trace. The memory of the computation grows
more than on PyTorch, up to +34 % on the non-periodic 2D cases. On the small data of the fast
tier, where compiling is most of a JAX test, the compilation is probably what a JAX test sees;
that was not measured.

## Not measured here

- **Where the time goes on JAX:** the comparison only; no profile of JAX's compilation, and no
  run at the sizes of the fast tier.
- **GPUs**, and STL (the native run has no STL).
- **The profiles** are single processes: their shares are approximations, good to a few tenths of
  a millisecond on the 2D cases; the share of the centring in the gradient of the tensor product
  is below the noise.
