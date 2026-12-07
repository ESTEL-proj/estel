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

## State of the checks at the time of this note

- Done: the new test module passes on PyTorch and JAX in the full tier (45 tests), `ruff check`.
- Running or not done when this note was written (see the next commit and its update of this note):
  `make check` on this head; the error tables per band scale with the floor (periodic and
  non-periodic 128 × 128, J = 5, L = 4); the 2D+1D+1D 32 × 32 × 32 × 16 timing with the floor
  (most band scales fall under it at that size: only (0, 0, 0) can reach 256 points); the bench
  against main with the options off; the independent review of the diff since 8428e69 and its fixes.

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
