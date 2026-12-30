+++
id = "step1"
title = "The optimisations of step 1"
pr = 0
date = 2026-11-29
machine = "apple-m3"
verdict = "history"
results = [
    "bench/results/2026-11-17-apple-m3-2.json",
    "bench/results/2026-11-17-apple-m3-3.json",
    "bench/results/2026-11-17-apple-m3-4.json",
    "bench/results/2026-11-17-apple-m3-5.json",
    "bench/results/2026-11-17-apple-m3-6.json",
    "bench/results/2026-11-17-apple-m3-compare.json",
    "bench/results/2026-11-17-apple-m3-compare-2.json",
    "bench/results/2026-11-17-apple-m3-compare-3.json",
    "bench/results/2026-11-17-apple-m3-compare-4.json",
    "bench/results/2026-11-17-apple-m3-compare-5.json",
    "bench/results/2026-11-17-apple-m3-compare-6.json",
    "bench/results/2026-11-17-apple-m3-compare-7.json",
    "bench/results/2026-11-17-apple-m3-compare-8.json",
    "bench/results/2026-11-17-apple-m3-compare-9.json",
    "bench/results/2026-11-17-apple-m3-compare-10.json",
    "bench/results/2026-11-17-apple-m3-compare-11.json",
    "bench/results/2026-11-22-apple-m3-compare.json",
    "bench/results/2026-11-22-apple-m3-compare-2.json",
    "bench/results/2026-11-22-apple-m3-compare-3.json",
    "bench/results/2026-11-23-apple-m3-compare.json",
    "bench/results/2026-11-23-apple-m3-compare-2.json",
    "bench/results/2026-11-23-apple-m3-compare-3.json",
    "bench/results/2026-11-23-apple-m3-compare-4.json",
    "bench/results/2026-11-23-apple-m3-compare-5.json",
    "bench/results/2026-11-23-apple-m3-compare-6.json",
    "bench/results/2026-11-23-apple-m3-compare-7.json",
    "bench/results/2026-11-23-apple-m3-compare-8.json",
    "bench/results/2026-11-23-apple-m3-compare-9.json",
    "bench/results/2026-11-23-apple-m3-compare-10.json",
    "bench/results/2026-11-23-apple-m3-compare-11.json",
    "bench/results/2026-11-23-apple-m3-compare-12.json",
    "bench/results/2026-11-23-apple-m3-compare-13.json",
    "bench/results/2026-11-25-apple-m3.json",
    "bench/results/2026-11-25-apple-m3-2.json",
    "bench/results/2026-11-25-apple-m3-compare.json",
    "bench/results/2026-11-25-apple-m3-compare-2.json",
    "bench/results/2026-11-25-apple-m3-compare-3.json",
    "bench/results/2026-11-25-apple-m3-compare-4.json",
    "bench/results/2026-11-25-apple-m3-compare-5.json",
    "bench/results/2026-11-25-apple-m3-compare-6.json",
    "bench/results/2026-11-25-apple-m3-compare-7.json",
    "bench/results/2026-11-25-apple-m3-compare-8.json",
    "bench/results/2026-11-28-apple-m3-compare.json",
]
current = ""
+++

## What this report is

The history of the optimisations of step 1, written on 2 December 2026 so that the view
[`bench/RESULTS.md`](../RESULTS.md) lists them. Until then each optimisation entered the table of
Part III, §19.14 of the transfer document, archived at 1.0.0:
[`docs/transfer/part3.md`, §19.14](../../docs/transfer/part3.md#1914-results-of-the-optimisations-of-step-1).
The archive holds the figures, the cases and the conditions of each measure; the pull requests
hold the rest. This report only sums them up, by pull request.

Every measure was made with the benchmark of step 1 (transfer document, Part I, §6.3), on CPU
(Apple M3, `apple-m3`), on PyTorch unless said, most in the comparison mode against `main`. The
benchmark of step 2 (LF62) is to confirm these conclusions on x86 Linux and on GPU.

Its verdict is `history`, a summary written after the fact, dated by the last optimisation it
sums up (#248, 29 November 2026). It sets no current performance (`current = ""`): the code has
changed much since these runs, and the current figures come with the baseline measured at the
release of 1.0.0.

## Kept

- **The Gram form of the second layer** (T2.12, #95): the memory of the computation 39 to 49 %
  lower.
- **Small optimisations** (T2.13, #96): the loop compiled on JAX (2 to 15 times faster); plain
  sums for the means without a mask.
- **The compact coefficient layout** (T2.15, #132): times and memory within the noise, the
  output 3.7 to 6.7 times smaller; `angular_fourier` applied one orientation axis at a time.
- **The layout stored by chunks** (T3.7, #141): the static arrays of the layout and its
  normalisation from 139,520 to 2,067 elements on 2D data with J = 5, the benchmark within the
  noise.
- **Tensor products** (T3.5, #146; study on issue #128): `conv_axes` along one axis without its
  slow `conv1d` path, `pad` by slices, one real call per filtering of a real map.
- **HEALPix** (T5.7, #183; study on issue #168): the stencils and the support test built by
  batches, the stencils gathered by batches, the tables of a level built once in a masked
  operator, the kernel folded into the stencil tables. At `nside` 128 against `main`: the build
  from 58 to 26 s, the peak memory from 11.9 to 5.6 GiB.
- **The final review of step 1**: the neighbours of the HEALPix stencils looked up once (P5-02,
  #227); the L-BFGS driver of PyTorch computing the loss and its gradient once per point (P6-01,
  #228); the HEALPix convolution gathering each pixel once (P5-01, #230); the band estimators of
  the spectrum in the Gram form (P4-01, #229); the second-layer products moved into their chunks
  in one step (P3-02, #231); the small static tables kept as backend arrays by `constant()`
  (P2B-02, #248).

## Tried without gain

- In T2.13 (#96): half of the Gram product, slices inside the Gram form, kernels as constants.
- Level-wise gradients (LF36, issue #92).
- In T3.2 (#143): block-triangular Gram products, another order of the blocks.
- In T3.5 (#146): `conv3d` for two filtered axes, one call for the complex intermediate maps of
  tensor products, complex-to-complex convolutions, STL's `swapaxes`.
- In the final review of step 1: one stacked downsampling of the moduli per level (P2A-02);
  `jnp.pad` on JAX (P1-01); `view_as_complex` on PyTorch (P3-01); and the decomposition of the
  gain of #230 (P1-03), carried into step 2 by the card LF82.

## Deferred

- Per-scale convolutions and the measures on x86 and GPU (LF62, issue #91); a first-order
  gradient (LF46), which the syntheses were found to take already (its card, 23 December 2026,
  confirmed by the maintainer on 30 December 2026).
- From T3.5 (issue #128), with LF62: one call for the complex intermediate maps of tensor
  products on JAX, `conv3d` for large batches, the order of the downsampling in tensor products.
- From T5.7 (issue #168): the HEALPix tables cached on disk (LF72); a cheaper gradient of the
  HEALPix convolution (LF73); HEALPix on JAX (LF2, now part of LF1).
- Decided in T5.7: the decimation is not batched further. Its build already is, by 16384 coarse
  pixels, and its gathered values are its output, 1 to 3 % of the time of a convolution.

## Results

`results` lists the files of `bench/results/` that the pull requests of transfer document, Part
III, §19.14 committed, as git records them: #95, #96, #132, #141, #146, #183 and #231. The pull
requests #143, #227, #228, #229, #230 and #248 committed none: their measures are in their
descriptions. The files of the benchmark itself (T2.11, #94), of its fourth case (T2.14, #97) and
of the change of STL's operator for OP-60 (#123) judge no optimisation, and are not listed.
