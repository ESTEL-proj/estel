+++
id = "LF8"
title = "NaN masks in tensor products"
category = "New feature"
step = "2a"
phase = "2a.3"
status = "in-progress"
decide = []
depends = []
changes_values = "no (new capability); minor"
issue = 357
+++

## Goal

Tensor-product data with missing values: `DataTensorProd` takes a mask, an array of the spatial shape or a list of per-block masks, or a single map with NaN, where 1.0.0 raises at construction (OP-41, OP-80), and the statistics are computed with masks as weights, as on 2D, 1D and HEALPix data: gaps in space–time data. The definition covers any mask on the product grid (M-MASK-TENSORPROD); the engine takes a mask on the 2D block first, then general masks (reference, §10.7.3). The NaN-aware spectra of tensor products (`nan_mask`, `pbc_nan_mask`) are LF10's, which waits for this entry.

## Decisions

- 25 November 2026, Pablo Richard: this entry moves from step 2b to step 2a, phase 2a.3 (spectra and masks), with LF10's question 3: LF10 keeps the NaN-aware estimators on tensor products, and depends on this entry (`docs/register/decisions.md`).
- 25 November 2026, Pablo Richard: the observed-sample mask with per-block border crops (question 1, answer (b), reference, §10.7.3): M-MASK on the product support. A pixel is invalid when the support E₀ × … × E\_{B−1} of its product wavelet touches a missing sample; each downsampling along block a thresholds the invalid fraction along that block, with its τ (M-DOWN-MASK: 0.33 in 2D, 0.5 in 1D), and the order of the blocks is part of the definition (block order, as STL's loop, M-W1-TENSORPROD), since with the threshold the masked downsamplings along two blocks no longer commute; a covariance takes the union of the masks of its arguments; the borders are cropped per block (M-BORDER-TENSORPROD), apart from the mask. No statistic reads a missing sample, whatever the mask. The product of per-block valid weights (answer (a)) gives the same weights on a separable mask, and lets in pixels that read a missing sample when the mask varies along another block (28 % of (b)'s invalid pixels of the first layer, on 32 × 32 × 32 with a disc of radius 4 moving one pixel per time step, in a NumPy check). Its per-block storage is kept as an optimisation of (b) for the plans whose mask is separable, with the same values, only if the benchmark of step 2 (LF62) shows its gain (`docs/register/decisions.md`).
- 10 December 2026, Pablo Richard: the oracle comes before the engine, and tasks 1 to 3 are done in one run of pull requests: the definition; the oracle, for any mask; the first case, a mask on the 2D block, from pull request #353; the means with no valid pixel left out of the compact layout of tensor products; general masks. Task 4 waits for LF62. The masks follow the operations of each map in the order of the loop of 1.0.0, interleaved: block after block, in block order, the downsamplings along a block, then its convolution. Bringing every map to its level by all its downsamplings first is not kept; linear downsamplings of every block with one threshold on the product go to LF52 as an option. A mean with no valid pixel is NaN in the full grid, left out of the vector, as M-MEAN and OP-3 say for every geometry. The scale with the low-pass filter in every block is centred over its valid pixels, the window of its S1 and S2, and the last step of the low-pass filter is thresholded like the others, with τ\_a. A mask with no missing pixel is kept as a mask, with a warning when the data are built, in every geometry. `mask` is a boolean array of the spatial shape, or a list with one entry per block, a mask of the shape of that block or `None`, read as their union; a bare array of the shape of one block is refused. The NaN of the array are read as the mask for a single map only, Nb = Nc = 1; batched data follow LF54. Each mean has its own window, the union of the masks of its arguments; the common window of M-WIN comes with LF33. A fraction equal to τ\_a is valid, as in 1.0.0 (OP-12; measured: the engine and the oracle agree on every tie). The definition is M-MASK-TENSORPROD, in `docs/maths_step2.md` (`docs/register/decisions.md`).

- 24 December 2026, proposed under the maintainer's mandate of 23 December 2026, confirmed by the maintainer on 30 December 2026: the per-block storage of separable masks is not taken up again (task 4). The first case of this card (#353) had one, for a mask constant in time; #378 replaced it with maps of the product grid, and recorded the cost of the change on 64 × 64 × 128 with J = (4, 4): 106 MB more held by the operator, and `apply` from 3.25 to 3.45 s, 6 %, the only direct comparison of the two. What it could save was measured on 2D+1D data of 64 × 64 × 32 with J = (4, 3) and L = (4, 2), non-periodic, 5.3 % of the pixels missing in holes constant in time (PyTorch, CPU, float32, 4 threads). The operator holds 31 MiB, 11 of tensors and 20 of the NumPy arrays of its plan, mostly float64, against 1 without a mask: 1.7 % of what one forward pass with the gradient needs, for which PyTorch allocates 1,782 MiB, and 8 % of a forward pass alone (374 MiB). A masked run is not slower than an unmasked one: 2.06 s against 2.18 with the gradient, 0.72 s for both without it; a mask that moves by a pixel per time step takes 2.06 s. The build raises the resident memory by 0.09 GiB, against 3.2 GiB for the gradient after it. These gains, for separable masks only, do not pay for a second path in the plan and in the loop, with its own tests. One map: with a batch or channels, which share the masks, their share is smaller. Not measured: a GPU, 2D+1D+1D data.

## Inputs

- Read: maths M-MASK-TENSORPROD, the definition; reference, §10.7.3; maths M-DATA-TENSORPROD ("Missing data"), M-NOT-TENSORPROD, M-W1-TENSORPROD, M-BORDER-TENSORPROD, M-MASK, M-DOWN-MASK, M-SMOOTH-1D (τ = 0.5), M-MEAN; OP-3, OP-12, OP-26, OP-35, OP-41, OP-80, OP-82; maths_step2 M-WIN; reference, §3.2.3 (rule 4); transfer document, Part IV, §22, the row Q12 of 18 November 2026; the cards LF10, LF33, LF52, LF54, LF62.
- Modules: `src/estel/data/_tensor_prod.py` (the errors that name LF8; `_downsample`, without maps), `src/estel/data/_cartesian.py` (its error on tensor products), `src/estel/wavelets/_operator_tensor_prod.py`, the tensor-product plan and loop of `src/estel/scattering/` (`_tensor_prod.py`, `_loop_tensor_prod.py`), `src/estel/_spec/tensor_prod.py`, `tests/geometry/test_tensor_prod.py`, `tests/scattering/test_operator_tensor_prod.py`, `bench/_cases.py` (masks refused on tensor products); the prototype of pull request #353, a mask on the 2D block.

## Tasks

LF52, in the same phase, may replace the thresholds by continuous weights, along each block, or by linear downsamplings of every block with one threshold on the product, an option it records.
1. [human] Done on 10 December 2026: M-MASK-TENSORPROD in `docs/maths_step2.md`, the masks of the layers on the product support, the downsampling of the mask along each block with its τ, in the order of the loop, the reweighting maps, the covariances, the windows with the per-block borders, and the shapes of the mask that `DataTensorProd` takes; `api/manifest.json` records its signature only, which does not change.
2. The oracle: masks in `src/estel/_spec/tensor_prod.py`, without mask today, for any mask on the product grid (M-MASK-TENSORPROD), with its masks and windows among its outputs, and its tests.
3. The engine, in pull requests in this order: the first case, a mask on the 2D block, constant along the other blocks, from pull request #353; the means with no valid pixel left out of the compact layout of tensor products, NaN in the full grid (M-MEAN, OP-3); general masks, with the masks and the reweighting maps of the product grid per step and per history. `DataTensorProd` takes `mask` as an array of the spatial shape or a list with one entry per block, or reads the NaN of a single map; the errors that name LF8 removed, but the refusal of a bare array of the shape of one block and of NaN in batched data (LF54); the plan builds the masks and the reweighting maps, and the loop uses them as weights; `changes/<PR>.minor.md`. Each of these pull requests compares the engine's masks and windows with the oracle's directly, layer by layer and level by level: no test compares them today. The warning for a mask with no missing pixel, on `Data2D`, `Data1D` and `DataHealpix`, is a pull request of its own.
4. The cost of a mask on the 2D+1D cases of the benchmark of step 2 (LF62). Done on CPU on 24 December 2026: the case `tensor-prod-2d1d-masked-64`, and the per-block storage of a separable mask not taken up again (the decision of that day). A GPU is left to the session of LF62.

## Done when

On 2D+1D data of 16 × 16 × 16 with J = (2, 2), periodic and not, with a separable mask and with a mask that varies in time, every statistic matches the oracle in float64; a product of one block gives the statistics of `Data2D` or `Data1D` with the same mask, to rounding, on the coefficients both compute (OP-82); the masks of every layer and level and the window of every mean equal the oracle's; a mask given as a list gives the statistics of the same mask given as an array; a mean with no valid pixel is NaN in the full grid and left out of the vector; data with NaN or a mask no longer raise in tensor products, but for a bare array of the shape of one block and for NaN in batched data; the second-order and JAX tests pass with a mask; values without a mask unchanged (the reference tests pass without regeneration).

## Feature

NaN masks in tensor products

## Why

gaps in space–time data

## Builds on (reserved in 1.0.0)

masks as weights

## To decide

—

## Details

Reference, §10.7.3

## Source

—

## Step before 20 November 2026

?
