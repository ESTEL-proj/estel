# Hand-over: the strided second layer on `main`, for the STOC syntheses (branch `stoc-stride-main`)

Written 22 December 2026 by the session `stoc-stride-main`, on the brief
`review-v1.0.0/brief-stride-port-stoc.md`, which the maintainer approved that day. It replaces the
hand-over of the prototype (`origin/claude/stoc-stride-dcbd3d`, of 7 December 2026, on `main`
`ce55072`).

This branch is **not for a pull request**: card LF38 (`docs/register/LF38.md`) is in step 2b with
the status `decision`, so the stride cannot enter `main` (golden rule 11). The branch exists so
that the STOC launcher can install it by name.

## For the STOC launcher

- Install: `ESTEL_REF=stoc-stride-main`. Base: `origin/main` `c78975e` (#423, 21 December 2026).
- Switch on: `ESTEL_SECOND_LAYER_STRIDE=2`. Floor: `ESTEL_STRIDE_MIN_POINTS`, 256 by default, at
  least 2. Both are read each time an operator is built. With the first unset or 1, every plan,
  filter and value is that of `main`, bit for bit.
- `ESTEL_DROP_S4_DIAGONAL` is not on this branch (card LF35): setting it does nothing.
- The statistics of a strided operator cannot be saved (`STStatistics.save` raises), and HEALPix
  has no stride.
- At construction, one `UserWarning` names the band scales the floor leaves on the full grid,
  with their smallest counts; `operator.plan.strided_scales` lists the strided ones.
- **Build the target's operator and the running field's with the same variables.** The layout
  does not change with the stride, so the statistics of a strided and of a full operator
  subtract without an error, and so do those of two operators whose floors decide differently:
  nothing checks it. Compare `plan.strided_scales` of the two when their masks differ.
- With the variable exported, no HEALPix operator can be built in that process.

## What was ported, and how

A fresh branch from `origin/main`, with the design of the prototype applied again on today's
loop: not a merge. Since `ce55072` the windows, the centring, the low-pass scale and the masks
of tensor products rewrote the places where the prototype's diff applied, so its seven conflicts
had no resolution line by line. The convolution hooks, the options module and the idea of the
tensor-product loop (chains kept per stride) are the prototype's; the plans are new.

**One rule for both geometries.** The plan first decides, on the full grid, the means that are
computed, exactly as `main` does. Then, per band scale j3, it computes the windows of the second
layer once more on Γ, the even positions of every spatial axis of the level of j3, and counts,
for every S3 and S4 mean of j3 that is computed, its pixels on Γ. If the smallest count reaches
the floor, j3 is strided: its windows, rectangles, counts and denominators are those of Γ, and
the loop computes its arms at stride 2 and reads its band map on Γ. Otherwise j3 keeps the full
grid, untouched, and is listed for the warning. So **the layout never changes with the stride**:
the same means are left out with and without it (no pixel, one pixel, 0 whatever the data).

File by file:

- `src/estel/scattering/_options.py` (new): `SecondLayerOptions(stride, min_points)`, read from
  the environment or from a `use(...)` block; its docstring states the rules below.
- `src/estel/data/_base.py`, `_cartesian.py`, `_healpix.py`, `_tensor_prod.py`: the hook `_conv`
  takes `stride` (Cartesian: `Backend.conv_axes(..., stride=)`, which L0 already had; HEALPix
  raises).
- `src/estel/wavelets/_operator.py`: `apply(..., stride=)`. `_operator_tensor_prod.py`:
  `convolve(..., stride=, strided=)`, and `downsample` and `lowpass` take `strided=`: inside a
  strided chain the shape is checked along the block of the step alone, since the blocks before
  it are on Γ. Without these arguments the checks are those of `main`.
- `src/estel/scattering/_plan.py`: `_apply_stride_single_domain` (the weights of S3 and S4 on Γ,
  the floor, the window of the band map on Γ), `_warn_unstrided`, `_check_saveable`; the fields
  `options`, `strided_scales`, `stride_of` of the single-domain plan; `CentringSingleDomain.strided`;
  `STPlanTensorProd.options` and `strided_scales`. The key of a plan holds the option only when
  the stride is on: a default plan has the key of `main`.
- `src/estel/scattering/_tensor_prod.py`: `scale_windows(j3, level, arms, of_maps, stride)`, one
  function for the windows of a scale on the full grid and on Γ (crops of the blocks, windows of
  the product grid with a mask, rectangles and counts of the centring, the windows over which
  the low-pass arms are centred first); `SecondLayerScale.stride`; `LoopTensorProd.unstrided`.
- `src/estel/scattering/_loop.py`: `subsample`, and `_SUBSAMPLE_BY_SLICING`, which makes the
  loops compute the full convolution and slice it, for the tests.
- `src/estel/scattering/_loop_single_domain.py`: the stride of j3 in `_second_layer` and in
  `_lowpass_arms`.
- `src/estel/scattering/_loop_tensor_prod.py`: `_second_layer` keeps `groups` and `chains` per
  stride; `_leaf` reads the band map on Γ.
- `tests/scattering/test_second_layer_options.py`: see "Checks".
- `bench/stride_error_table.py` (new): the error table of check 3, kept on the branch.
- `bench/reports/LF38.md`: the prototype's report, with a section on this port;
  `bench/RESULTS.md` regenerated by `make bench-reports`.

## How the stride meets what `main` gained

1. **Windows per pair (M-WIN).** Every map of a strided band scale is set to zero outside its
   own window on Γ, so a pair is summed over Γ ∩ w, w the window of its pair, and its denominator
   is the number of pixels of Γ ∩ w. Γ is the even positions of each axis of the level, whatever
   the mask and the borders: it has the same origin for two operators with different masks.
2. **Centred covariances (M-COV).** Where the full grid corrects a covariance (a mask, an open
   border, a low-pass arm: the STOC case everywhere), the strided band scale does too, and the
   two means that centre it run over the same Γ ∩ w, so the centring is exact on its window.
   **Where the plan of the full grid proves a mean zero and takes no correction** (a wavelet as
   last filter on periodic data without mask; in a tensor product without mask, a periodic
   block with a wavelet), **the strided band scale takes none either: the proof of the full
   grid is carried to Γ**, as on the prototype. Decision of the maintainer, 23 December 2026
   ("Drop it"), on the question the first version of this port left open: it corrected those
   scales on Γ, where the mean is not exactly zero (the sum of a wavelet map over the even
   positions of a periodic axis does not vanish). Measured on periodic 2D data (128², J = 5,
   L = 4, 8 realisations, float64, `norm="self"`): that correction moved S3 by 1.3·10⁻⁶ to
   3.2·10⁻⁵ and S4 by 1.6·10⁻⁷ to 3.7·10⁻⁶, 0.3 to 3.9 % of the error of the stride, both
   readings equally far from the full grid, for 5 to 9 % of the time (the orchestrator's
   measure). **One consequence:** at a strided band scale, a mask that hides nothing, which
   corrects every covariance, no longer equals no mask to rounding; the two differ by the
   products of the means of the maps over Γ (tested: under 2 % of the largest S4 on 32 × 32
   white noise, and equal to rounding at the scales left on the full grid).
3. **The low-pass filter in S3 and S4 (M-LOWPASS).** A band scale whose last filter is Φ, in a
   block or in every block, follows the same rule as the others: the floor decides, on the
   windows of its pairs. Φ is computed on the level, then read on Γ (the smoothing of a level is
   cheap beside its wavelets, and its maps with a mask are those of `main`); the arms of the
   scale with the low-pass filter everywhere are centred first over their own window on Γ, their
   mean in double precision, then corrected as the others. The S3 of that scale follows the
   full grid: not corrected where its band map has a proved zero mean (periodic data without
   mask), which holds on Γ too, since the even and the odd taps of the smoothing have the same
   sum.
4. **Terms that are 0 whatever the data (`_zero_terms.py`)** are decided on the full grid, as on
   `main`, and left out with the stride: a term left out without the stride is left out with it.
5. **Means without a valid pixel, or with one (#376, M-COV "The window").** They are decided on
   the full grid and left out with the stride. No other mean is ever left out: a strided band
   scale keeps at least the floor in each of its windows, and the floor is at least 2 points.
   This is why the lowest floor is 2 where the prototype took 1: over one point a mean is no
   covariance. No difference of layout was found between the stride and the full grid in any
   case run (the tests compare the NaN of the full grids and the lists of the plan).
6. **Masks in tensor products (M-MASK-TENSORPROD).** With a mask the windows are maps of the
   product grid, and the floor counts the valid pixels of Γ in each: for the STOC mask, constant
   along time, the valid pixels of Γ in the 2D block times the points of Γ in the 1D block. The
   maps of a downsampling step (M-DOWN-MASK), maps of the product grid per arm, are read on Γ
   along the blocks a chain has already been strided along: a step along block a acts along
   block a alone, so this is exact.
7. **One periodic and one open block (`pbc=[True, False]`).** Nothing special: the crops of the
   open block are subsampled with the windows. Without a mask, the periodic block proves the
   means of its wavelet scales zero on the full grid, and so on Γ (point 2); with the STOC mask
   nothing is proved and every covariance is corrected.
8. **Two operators with different masks.** The floor stays per operator, as on the prototype;
   nothing decides the strided scales once for both. See "The STOC case" for what each strides.

## Checks

All on this laptop (Apple M1 Pro, macOS, CPU), on the final head unless said.

1. **The default path, bit for bit.**
   - `make check`: see "State" below.
   - `make bench BENCH_CASE=planar-periodic` against `origin/main` `c78975e`, both variables
     unset: see "State" below.
   - Beyond the brief: the buffer, a loss and its gradient of nine configurations (2D periodic,
     open, masked; 1D; HEALPix; four tensor products, two with a mask and `pbc=[True, False]`),
     in float32 and float64, on PyTorch and on JAX, from this branch and from an extract of
     `origin/main`: 54 arrays per backend, 0 differ, largest difference 0.0.
2. **The test module**, `tests/scattering/test_second_layer_options.py`, 54 tests in the full
   tier, on PyTorch and on JAX. What it holds:
   - the option: defaults, environment, refusals, the key of a default plan (that of `main`),
     HEALPix, saving;
   - the convolution at stride 2 against the full one sliced, per geometry and per block;
   - **the reference of the strided statistics**: the loop of the full grid itself, run with the
     windows of the strided band scales restricted to Γ (the maps computed on the whole level,
     set to zero outside Γ ∩ w, sums, means and denominators over Γ ∩ w). Nothing of the stride
     enters it. Fourteen cases to rounding, among them time × space with a coast and
     `pbc=[True, False]` with the default floor (mixed strides under every prefix) and with the
     lowest floor (the low-pass scales strided), a 16 × 16 case with 42 means left out, cases
     without mask against a mask that hides nothing (periodic and open), a level of odd size,
     the 2D block first with two channels, a mask that varies along both blocks, and 1D data.
     Since the decision of 23 December 2026 (point 2 above), a case without mask no longer
     equals its mask that hides nothing where the full grid proves the means zero: the reference
     therefore takes its centring rule, scale by scale, from the default plan of the case itself
     (no correction where that plan takes none), and the comparison stays to rounding;
   - the layout: S1, S2, mean and var bit for bit those of the default, the NaN of S3 and S4
     the same, the lists of means left out the same;
   - the windows and denominators of Γ in both plans; on periodic data without mask, no
     correction at a strided scale in either geometry, and the size of what a mask that hides
     nothing then changes; the counts of the floor with a mask in a tensor product;
   - the floor: the warning and its counts, and the band scales below it equal to the default
     bit for bit, on a periodic product and on the masked time × space case;
   - first order (JVP against central differences) on masked 2D and on masked time × space with
     mixed strides; second order (HVP), marked slow.
3. **The statistics against the scatter**: `python -m bench.stride_error_table`, 16 × 64 × 64,
   blocks `[Data1D, Data2D]`, `pbc=[True, False]`, J = (2, 3), L = (2, 4), a synthetic coast (871
   pixels of 4,096 missing), 16 realisations, float64, floor 256, statistics normalised by
   `norm="self"`. Strided: the six band scales with a spatial scale 0 or 1; on the full grid: the
   six others (24 to 120 points). Medians over the coefficients of each band scale:

   | Field | Coefficient | j3 (time, space) | Points on Γ | Error | Scatter | Error / scatter |
   | --- | --- | --- | --- | --- | --- | --- |
   | Gaussian | S3 | (0, 0) / (1, 0) / (2, 0) | 4560 / 2280 / 2280 | 0.00015 / 0.00026 / 0.00061 | 0.00061 / 0.0011 / 0.0029 | 0.25 / 0.24 / 0.21 |
   | Gaussian | S3 | (0, 1) / (1, 1) / (2, 1) | 672 / 336 / 336 | 0.00045 / 0.00077 / 0.0019 | 0.0015 / 0.0025 / 0.0063 | 0.30 / 0.30 / 0.31 |
   | Gaussian | S4 | (0, 0) / (1, 0) / (2, 0) | 4560 / 2280 / 2280 | 4.2e-06 / 8e-06 / 5.9e-05 | 2e-05 / 3.7e-05 / 0.00024 | 0.20 / 0.22 / 0.25 |
   | Gaussian | S4 | (0, 1) / (1, 1) / (2, 1) | 672 / 336 / 336 | 1.2e-05 / 2.3e-05 / 0.00017 | 4.7e-05 / 8.6e-05 / 0.00057 | 0.26 / 0.27 / 0.29 |
   | lognormal | S3 | (0, 0) / (1, 0) / (2, 0) | 4560 / 2280 / 2280 | 0.00026 / 0.00044 / 0.002 | 0.00099 / 0.0016 / 0.0063 | 0.27 / 0.27 / 0.32 |
   | lognormal | S3 | (0, 1) / (1, 1) / (2, 1) | 672 / 336 / 336 | 0.00069 / 0.0011 / 0.0048 | 0.0022 / 0.0037 / 0.013 | 0.31 / 0.31 / 0.36 |
   | lognormal | S4 | (0, 0) / (1, 0) / (2, 0) | 4560 / 2280 / 2280 | 6.4e-06 / 1.1e-05 / 0.00017 | 2.8e-05 / 4.5e-05 / 0.00065 | 0.23 / 0.25 / 0.27 |
   | lognormal | S4 | (0, 1) / (1, 1) / (2, 1) | 672 / 336 / 336 | 1.8e-05 / 2.9e-05 / 0.00048 | 6.8e-05 / 0.00011 / 0.0016 | 0.26 / 0.28 / 0.30 |

   The error is 0.20 to 0.36 of the scatter, where the 2D tables of the prototype gave 0.11 to
   0.18: Γ keeps one point in eight of a 2D+1D level, one in four of a 2D one. The time scale 2
   is the low-pass scale of the time block. The band scales left on the full grid have an error
   of 0. **The gradient** of the loss of a synthesis (the squared distance between the
   normalised statistics of two realisations), strided against full: over every family, a
   relative distance of 0.006 (Gaussian) and 0.001 (lognormal), cosine 1.0000; over S3 and S4
   alone, 0.040 and 0.003, cosine 0.9992 and 1.0000.
4. **The band scales left on the full grid at the STOC size**: see the next section.

## The STOC case: 32 × 256², `J=[4, 4]`, `L=[2, 4]`, two channels, float32, `pbc=[True, False]`

The plans were built on this laptop, without a forward pass (2 s each), with the real coast:
`np.isnan` of the first map of `STOC/data/SST_sim_fulltime.npy`, 25,650 pixels of 65,536 missing,
the mask `[None, coast]`, `cross_matrix` [[1, 1], [0, 1]], floor 256. No mean is left out (no
pixel, one pixel, zero) with either mask.

| Operator | Strided | On the full grid, with the smallest count on Γ |
| --- | --- | --- |
| Target: the coast mask | 20 of the 25 scales | (2, 3): 160; (3, 3): 80; (3, 4): 146; (4, 3): 80; (4, 4): 146 |
| Running field: the coast eroded by the notebook's disk of radius 4 (22,481 missing) | the same 20 | (2, 3): 184; (3, 3): 92; (3, 4): 168; (4, 3): 92; (4, 4): 168 |

Scales are (time, space); 4 is the low-pass scale of a block. **The two operators stride the
same scales, and Γ has the same origin in both** (the even positions of each axis). The strided
scale closest to the floor is (2, 4), with 292 points (336 with the eroded mask); the next ones
are (1, 3) with 320 and (1, 4) with 584. So the answer holds for this size and this mask only:
with a mask constant along time, the counts follow the number of hours (half the hours would
bring (2, 4) and (1, 3) below 256), and the two operators could then differ near the floor. The warning of each operator says
what it leaves; `STOC_COAST_EROSION` is 0 by default since 22 December 2026, so the driver then
has one operator.

## The independent review

A fresh subagent, on `9957e82`, 23 December 2026, with the diff of `src`, `tests` and
`bench/stride_error_table.py` against `origin/main`, the brief's sections "What the port is" and
"Checks", the STOC brief's points 1 to 5, M-STRIDE, M-WIN, M-COV, M-LOWPASS, M-MASK-TENSORPROD,
`docs/agents/review_rules.md` and the working rules; it did not read this file. **No must-fix:**
it found no wrong value, no default path that moves and no crash.

What it confirmed, by reading and by its own runs:

- **The default path**: `scale_windows` equals the code of `origin/main` it replaces, line by
  line, at stride 1; 30 configurations on PyTorch and 16 on JAX, float32 and float64, values,
  every array of the plans and the keys: 0 different.
- **The counts of the floor**: recomputed from the full-grid windows of the default plan for
  every S3 and S4 pair kept, on 7 cases and 2 or 3 floors (coast, scattered mask, no mask, the 2D
  block first, 2D, 1D): the strided scales, the denominators, the counts of the warning and the
  means left out all match.
- **The centring on Γ ∩ w**: no mean taken over other pixels than its covariance, no covariance
  of a strided scale left uncorrected, low-pass arms and periodic data without mask included.
- **The loop of a tensor product**: 21 cases against the reference over Γ, with masks varying
  along every block in both orders, three blocks, odd levels; no stale chain, the scales left on
  the full grid bit for bit.
- **The layout**: decided on the full grid before the stride; the same NaN and vector shapes in
  every run.

Its findings, and what was done:

1. *Should-fix: the JAX fast tier gained 13 tests and 15 s* (the class mark on the
   differentiation tests). Fixed: the mark is on the 2D JVP alone, and the second statistics
   test no longer runs the marked 2D case; the JAX fast tier keeps the convolution tests, one
   2D reference case and one 2D JVP.
2. *Should-fix: behaviours without a test that could fail* (the maps of the steps read on Γ
   where they vary along the strided block, the 2D block first with a mask, 1D statistics, a
   mask varying along both blocks). Fixed: four cases added to the reference test
   (`space-time-coast`, with two channels; `time-space-gap`; `1d-open-gap`; `1d-pbc`); the
   reviewer had run them and they agreed.
3. *Should-fix: the floor test asserted less than its docstring.* Fixed: it now recomputes,
   from the full-grid windows of the default plan, the pixels of Γ of every S3 and S4 pair, and
   compares them with the denominators of each strided scale, with the count of the warning for
   each scale left on the full grid, and with the product "points of Γ in time × valid pixels
   of Γ in space".
4. *Polish: `_SUBSAMPLE_BY_SLICING` is a test-only switch in the loops.* Kept: it is the
   prototype's check of the strided convolution inside the whole loop, which the brief asks to
   port; it is read only at a strided band scale.
5. *Polish: `crop` and `count` got a second cache entry in the default path.* Fixed: one cache
   whatever the way the stride is passed.
6. *Polish: the message of `DataHealpix._conv`.* Fixed: it is an internal inconsistency, since
   the plan refuses HEALPix first, and says so.
7. *Polish: silent fallbacks to full-grid windows in the single-domain plan.* Fixed: a mean of
   a strided band scale, or its band map, without a pixel on Γ raises when the plan is built.
8. *Polish: texts that said more than the code* (the bench script on the scales left on the
   full grid, its division by zero with one realisation, a test comment on the floor of the
   JVP case, a parameter with one value, docstrings citing `main` and this file). Fixed; the
   JVP of the tensor product now goes through a strided downsampling step (32 pixels, floor 64).
9. *Polish: the `repr` of a default plan shows the new fields.* Left: no value, key or test
   depends on it, and the option belongs in the `repr` of a strided plan.
10. *For the requester*: see "For the STOC launcher" (two operators must be built with the same
    variables; saving raises; no HEALPix operator with the variable exported).
11. *A note on the reading of the floor*: the count is on Γ along every block, time included
    (8 × 32 × 32 with the coast, j3 = (0, 1): 80 = 4 points of Γ in time × 20 valid pixels of Γ
    in space), as on the prototype, where the count of a tensor product is the product of the
    per-block counts on Γ. The brief's "times the points of the 1D block" is read so.

## Not done, not verified

- **No GPU run.** Time, memory and the syntheses with the stride on this branch are not
  measured; the maintainer runs them on Datarmor. The A100 figures of `bench/reports/LF38.md`
  are the prototype's, on values that differ (centring, low-pass scales, masks).
- **The checkerboard.** S3 and S4 read on one pixel in two could leave a pattern at the pixel
  scale free (STOC brief): not looked at here; it needs a synthesis.
- **The cost of a prefix read at both strides.** Under one prefix of the time block, the fine
  spatial scales are strided and the coarse ones are not, so the time block is filtered at both
  strides for every prefix, as on the prototype. One convolution would do: the strided result
  is the full one read on Γ, to rounding. Not done, to keep the prototype's design, whose time
  the A100 runs measured.
- **Float32 on a GPU.** The tests of the stride run in float64 (rounding against the reference
  over Γ); float32 runs the same code, and the default path was compared in both.
- **No new independent review** for the change of 23 December 2026 (the proof of the full grid
  carried to Γ): it removes the special case of the strided scales from the centring rule, in
  two places, and brings both plans back to the rule of `main` on that point.

## To resume

    uv run --locked pytest tests/scattering/test_second_layer_options.py --tier full
    ESTEL_TEST_BACKEND=jax uv run --locked pytest tests/scattering/test_second_layer_options.py --tier full
    make check
    git fetch origin
    make bench BENCH_CASE=planar-periodic     # options off: 0.0 against origin/main; delete the result file it writes
    python -m bench.stride_error_table        # the table of check 3 (about 10 minutes on a laptop)
    python -m bench.stride_error_table --mask <cube.npy> --origin <row,col>   # with the coast of a cube
    python tools/check_protected_paths.py --base origin/main

The counts at the STOC size came from a 60-line script of the session's scratchpad: it builds the
two `DataTensorProd` (zeros, the mask above and its erosion), builds
`STOperatorTensorProd(data, [4, 4], [2, 4], standardize=False, cross_matrix=...)` inside
`estel.scattering._options.use(stride=2)`, and prints `plan.strided_scales` and
`plan.loop.unstrided`.

## State

23 December 2026. The session was paused on 22 December 2026 at the maintainer's request, before
the review, and resumed the next day; `origin/main` had not moved (`c78975e`).

First pushed at `cdb8e01` (`make check` green there: 2,818 tests on PyTorch, 300 on JAX, every
check tool), after the independent review of `9957e82` and its answers in `7f17f7b`.

Then the maintainer's decision of 23 December 2026 on the centring (point 2 of "How the stride
meets what `main` gained"): the proof of the full grid is carried to Γ. The commit that holds
this text makes that change, in `_plan.py` (`_centring_single_domain`), `_tensor_prod.py`
(`scale_windows`), the docstring of `_options.py` and the test module. On it:

- **`make check`**: run whole on this commit; the session's report gives its summary.
- **The default path**: the nine configurations compared again with `origin/main` `c78975e` on
  PyTorch, float32 and float64, values and gradients: 54 arrays, 0 differ. The bench check
  (`make bench BENCH_CASE=planar-periodic`: 0.0e+00 on every family and the gradient) ran on
  `5c8da39` and was not run again.
- **The test module**, full tier: 54 tests pass on PyTorch and on JAX.
- **`python tools/check_protected_paths.py --base origin/main`**: none.
- **The STOC case does not change**: it has a mask, where nothing is proved and every
  covariance of a strided scale stays centred on Γ ∩ w. The counts at 32 × 256² are those above.
- **The error table of check 3 does not change** either (a mask); the figures on periodic 2D
  data of `bench/reports/LF38.md` are the prototype's, which took this reading.

Pushed with `git push origin stoc-stride-main`. Open: the GPU runs on Datarmor.

The scripts of the session that are not on the branch (the counts at the STOC size, the dumps
that compare the default path with `origin/main`, the two readings of the centring, the levels
of odd size) are copied beside the brief, outside the repository's history:
`/Users/richard/Developer/estel/review-v1.0.0/stoc-stride-main-scratch/` (`stoc_counts.py
<cube.npy> 4`, `dump_default.py <root> <out.npz> <torch|jax>` then `compare_default.py`,
`two_readings.py`, `odd.py` with `PYTHONPATH=<worktree>`, `smoke.py`).
