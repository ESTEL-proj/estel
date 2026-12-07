# Hand-over: the floor on the strided second layer (branch `claude/stoc-stride-dcbd3d`)

Written 7 December 2026 by the session `stoc-stride`, while its checks were running. The two commits
before this one (7633ac9, 8428e69, on origin/main ce55072) hold the two prototype options of the
second layer, reviewed and checked (`make check` green, bench against main: 0.0); the shared note
`side-session-notes/.../stoc-stride-prototype.md` of the orchestrator holds their measurements.

## What the floor does (decision of the maintainer, 7 December 2026)

With `ESTEL_SECOND_LAYER_STRIDE=2`, a band scale j3 is strided only if every S3 and S4 mean of j3
keeps at least `ESTEL_STRIDE_MIN_POINTS` points (256 by default) on the strided grid Γ ∩ w: in a
tensor product the product of the per-block counts, with a mask the valid pixels of Γ. Below the
floor, j3 is computed on the full grid, bit for bit as without the option, and the operator warns
once at construction, naming the band scales left unstrided with their smallest counts. No cap on j.
The diagonal option is unchanged.

Where it is implemented:

- `src/estel/scattering/_options.py`: `SecondLayerOptions.min_points` (validated, in `_key`),
  `MIN_POINTS_VARIABLE = "ESTEL_STRIDE_MIN_POINTS"` read by `from_environment`, `use(..., min_points=)`.
- `src/estel/scattering/_plan.py`: `_apply_stride_single_domain` (the counts per j3 from the
  subsampled windows, the strided scales, the ones below), `_warn_unstrided` (one `UserWarning`,
  shared by both geometries), the field `STPlanSingleDomain.strided_scales` and `stride_of(j3)`;
  `_second_layer_windows_single_domain` takes the stride of its band scale; the tensor-product
  builder warns from `loop.unstrided`; `STPlanTensorProd.strided_scales` (a property of the loop).
- `src/estel/scattering/_tensor_prod.py`: `SecondLayerScale.stride` per wavelet scale, decided from
  the smallest S3 or S4 window on Γ (`points`), `LoopTensorProd.unstrided`.
- `src/estel/scattering/_loop_single_domain.py`: `stride = plan.stride_of(j3)`.
- `src/estel/scattering/_loop_tensor_prod.py`: `_second_layer_grams` keeps its chains per stride:
  the wavelet scales that share a prefix of their scale but not their stride are filtered at both
  strides along the shared blocks (`groups` and `chains` keyed by the stride, `strides_under`); the
  leaf takes the stride of its scale; `_leaf` subsamples the band map with `info.stride`.
- `tests/scattering/test_second_layer_options.py`: `STRIDE_ALL` (floor 1) for the small cases,
  `FLOOR` (default) for the mixed ones: `2d-floor` (32 × 32 periodic: j3 = 0 strided, j3 = 1 not)
  and `tensor-prod-floor` (16 × 16 × 8 periodic, J = (2, 2): (0, 0) strided, the others not) in the
  equality test; `TestFloor` (the strided scales, the warning and its counts, the unstrided scales
  equal to the default bit for bit, a lower floor, no warning without the option); the environment
  variable and its validation; a JVP through a prefix filtered at both strides.

## State of the checks (updated in the final commit of 7 December 2026)

- Done: the new test module passes on PyTorch and JAX in the full tier (45 tests); `make check`
  green on the final head (fast tiers 2094 tests on torch, 302 on jax); `make bench
  BENCH_CASE=planar-periodic` with the options off: every family and the gradient differ by 0.0
  from origin/main ce55072 (the default path unchanged).
- The independent review of the diff since 8428e69 (a fresh subagent with the diff, the maintainer's
  decision, `docs/agents/review_rules.md` and the working rules): seven findings, addressed in the
  final commit. (1) must-fix: the two floor tests indexed the j2 axis of the full grids where they
  meant j3 (the grids have a batch axis first), so the "unstrided scale equals the default" check
  looked at the wrong axis: fixed (axes 4 and 5 in 2D, 7 leading slices in the tensor product).
  (2) the chain of block 0 was downsampled and concatenated twice when two strides share one
  group of arms: the chains are now shared between strides whose groups are one object. (3) the
  environment variable is parsed with `isdecimal`, so a non-ASCII digit gets the message that
  names it. (4) the floor enters the plan's key only with the stride, so two stride-1 plans with
  different floors are equal. (5) a common accessor of the stride for both plans: left as is,
  polish. (6) the JVP through a prefix filtered at both strides takes 0.15 s. (7) a dead `is`
  branch removed. The reviewer confirmed the default path bit-for-bit unchanged and the counts
  (Γ ∩ w with a mask, the product of the per-block counts), and noted that "the window of its
  means" is implemented as the smallest S3 or S4 window of the band scale, a conservative reading
  for the maintainer to confirm.

## Measurements with the floor (128 × 128, J = 5, L = 4, 16 realisations, float64, floor 256)

Per band scale j3, medians over the coefficients of the normalised S3 and S4 (√(S2 S2)): the
smallest window on Γ, the error of the strided mean, the scatter between realisations, their ratio.

Non-periodic: strided j3 = 0 and 1 (3600 and 784 points); j3 = 2 (144 points), 3 (16) and 4 (1) on
the full grid, with the warning.

| Field | coefficient | j3 | points on Γ | error | scatter | error / scatter |
| --- | --- | --- | --- | --- | --- | --- |
| lognormal | S3 | 0 | 3600 | 0.00051 | 0.0029 | 0.18 |
| lognormal | S3 | 1 | 784 | 0.0011 | 0.0067 | 0.17 |
| lognormal | S4 | 0 | 3600 | 4.4e-05 | 0.00035 | 0.12 |
| lognormal | S4 | 1 | 784 | 0.00012 | 0.00079 | 0.15 |
| Gaussian | S3 | 0 | 3600 | 0.00035 | 0.0021 | 0.17 |
| Gaussian | S3 | 1 | 784 | 0.00083 | 0.0047 | 0.17 |
| Gaussian | S4 | 0 | 3600 | 3.1e-05 | 0.00026 | 0.12 |
| Gaussian | S4 | 1 | 784 | 7.9e-05 | 0.00053 | 0.15 |

Periodic: strided j3 = 0, 1 and 2 (4096, 1024 and 256 points); j3 = 3 (64) and 4 (16) on the full grid.

| Field | coefficient | j3 | points on Γ | error | scatter | error / scatter |
| --- | --- | --- | --- | --- | --- | --- |
| lognormal | S3 | 0 / 1 / 2 | 4096 / 1024 / 256 | 0.00045 / 0.00085 / 0.0014 | 0.0026 / 0.0061 / 0.0097 | 0.18 / 0.14 / 0.15 |
| lognormal | S4 | 0 / 1 / 2 | 4096 / 1024 / 256 | 3.8e-05 / 8.5e-05 / 0.00014 | 0.00034 / 0.00069 / 0.0012 | 0.11 / 0.12 / 0.12 |
| Gaussian | S3 | 0 / 1 / 2 | 4096 / 1024 / 256 | 0.00027 / 0.00059 / 0.0011 | 0.0019 / 0.0043 / 0.0082 | 0.15 / 0.14 / 0.13 |
| Gaussian | S4 | 0 / 1 / 2 | 4096 / 1024 / 256 | 2.7e-05 / 5.6e-05 / 9.0e-05 | 0.00024 / 0.00048 / 0.00073 | 0.11 / 0.12 / 0.12 |

The unstrided band scales have an error of 0 (bit for bit the default). The ratio error / scatter is
0.11 to 0.18 at every strided band scale, periodic or not, where the first table without the floor
reached 0.27 on open borders: the floor removes the windows of a few pixels, as intended.

2D+1D+1D 32 × 32 × 32 × 16, J = (2, 2, 1), L = (4, 2, 2), pbc False, float32, 4 CPU threads, median
of 3, fresh processes: with the floor 256, 2.05 s forward, 3.85 s forward + gradient, peak 4.04 GiB
(options off: 5.61 s, 25.2 s, 18.95 GiB; floor 1, every band scale strided: 2.04 s, 4.14 s, 4.03 GiB).
At that size the floor leaves most band scales on the full grid (the warning lists them: every j3
but those whose smallest window keeps 256 points on Γ), yet the time is that of the fully strided run:
the finest band scales, the only costly ones, are the ones above the floor.

## To resume

    cd <worktree>
    uv run --locked pytest tests/scattering/test_second_layer_options.py --tier full
    ESTEL_TEST_BACKEND=jax uv run --locked pytest tests/scattering/test_second_layer_options.py --tier full
    make check
    make bench BENCH_CASE=planar-periodic      # options off: must find 0.0 against main; delete the results file it writes
    ESTEL_SECOND_LAYER_STRIDE=2 PYTHONPATH=src .venv/bin/python <scratch>/time_4d.py 3   # the 4D case; the script is in the session's scratchpad, 60 lines, easy to rewrite from the STOC benchmark script

The error-table script (`error_table_j3.py`, in the session's scratchpad) builds two operators on
128 × 128 fields (lognormal and Gaussian red noise, 16 seeds), normalises S3 by √(S2 S2) of its two
scales and S4 likewise, and reports per j3 the median error of the strided mean, the median scatter
between realisations and their ratio.
