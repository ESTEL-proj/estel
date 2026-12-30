# Benchmark of ESTEL

A few clear cases at a realistic size, run **outside CI**, that judge each optimisation of step 1
(T2.12 to T2.15) before and after (reference, §3.1, rule 8 and
[§6.3](../docs/reference/06_ci.md#63-benchmarks); transfer document, Part II, §15.2, task T2.11).
A reorganisation belongs to step 1 only if every value stays within the parity tolerance with STL
and this benchmark shows its gain. The cases of step 2 (card
[LF62](../docs/register/LF62.md)) judge the changes of step 2 in the same way.

## Cases

[`cases.toml`](cases.toml) holds them. All are on CPU, in float32, one batch element. Those of
step 1, all but `2d-default-256`, run without power spectrum, without standardisation
(`standardize=False`, as STL), with `norm="none"`. The first four and `2d-default-256` are 2D:

| Case | Field | J, L | Borders | Missing pixels |
| --- | --- | --- | --- | --- |
| `planar-periodic` | 512 × 512, one channel | 7, 4 | periodic | none |
| `planar-masked` | 512 × 512, one channel | 7, 4 | non-periodic | 10.1 %, five square holes of sides 112 to 24 |
| `planar-cross` | 256 × 256, two channels with their cross terms | 6, 4 | periodic | none |
| `planar-open` | 512 × 512, one channel | 7, 4 | non-periodic | none |
| `tensor-prod-2d1d-64` | 2D+1D, 64 × 64 × 32, one channel (ESTEL only) | (4, 3), (4, 2) | periodic | none |
| `healpix-masked-64` | HEALPix full sky, `nside` 64, 49,152 pixels, one channel (ESTEL only) | 5, 4 | none (full sky, `pbc = true`) | 10.0 %, five discs of radii 21° to 10° |
| `2d-default-256` | 256 × 256, one channel, the default path of `STOperator` | 6, 4 | non-periodic | none |

**The cases of step 2** (LF62, task 2): each geometry at a small and a medium size, on the
default path of its operator, with one channel and the default J and L of the geometry.
`2d-default-256` is the small 2D case. The sizes of the STOC deliverable are those of its script
`bench_timings.py`, outside the repository.

| Case | Field | J, L | Borders | What it stands for |
| --- | --- | --- | --- | --- |
| `1d-default-1024`, `1d-default-4096` | 1D | 8, 1 and 10, 1 | non-periodic | 1D series, with their spectrum |
| `2d-default-512` | 512 × 512 | 7, 4 | non-periodic | 2D maps, with their spectrum |
| `healpix-default-32`, `healpix-default-64` | full sky, `nside` 32 and 64 | 4, 4 and 5, 4 | none | HEALPix maps |
| `tensor-prod-2d1d-default-32` | 32 × 32 × 16 | (3, 2), (4, 2) | non-periodic | space and time, small |
| `tensor-prod-2d1d-default-64` | 64 × 64 × 32 | (4, 3), (4, 2) | non-periodic | the 2D+1D data that the STOC deliverable times, with half its time steps |
| `tensor-prod-2d1d-masked-64` | the same, four square holes in space, constant in time, 5.3 % of the pixels | (4, 3), (4, 2) | non-periodic | the cost of a mask in space-time data (LF8) |
| `tensor-prod-2d1d1d-default-16` | 16 × 16 × 8 × 8 | (2, 1, 1), (4, 2, 2) | non-periodic | its 2D+1D+1D data, with half the points on each axis |
| `2d-synthesis-64` | 64 × 64, turbulence | 4, 4 | periodic | a synthesis, 100 iterations |
| `2d-synthesis-256` | 256 × 256 | 6, 4 | periodic | a synthesis, 100 iterations |

**The public fields** (LF62, question 1). The cost of ESTEL does not depend on the values of the
field, so the fields are seeded, but for one case with `source = "turbulence"`: the small
synthesis, since the iterations of a synthesis depend on its target (the medium one, of a seeded
field, is there for its time per iteration). It
reads the two 64 × 64 turbulence maps already stored with the reference values
(`tests/reference/statistics_default_2d.npz`; reference, Appendix B.5), whose checksum `make check`
verifies: nothing is downloaded.

**The syntheses**. A case with `synthesis_iterations` also runs `synthesize_from_maps` from its
field, with that `max_iter`, the start drawn with its `seed`, the J of the case and every other setting at its
default, after the other measures. It records the time per iteration and per evaluation of the
loss (the time of the whole call, the operator and the target's statistics included, over their
number), the losses, and the peak memory of the process after it, which tells something of the
synthesis only when it exceeds that of the other measures (`synthesis_*`). `--compare` judges the
time per evaluation. The losses must be
finite and the last below the first; the loss after the first iteration must equal that of `main`
within 1e-3 of it (recorded only with `BENCH_CHECK=oracle`: the oracle has no synthesis); the
final losses are recorded, since two trajectories of L-BFGS drift apart. On JAX, the time of the
call holds the compilation of the run; a tree older than LF1, where JAX has no L-BFGS, says that the
synthesis was not measured.

**The default path** (finding P2B-04 of the final review of step 1). A case with
`defaults = true` runs its operator with its defaults: the standardisation on, applied with
`norm="self"` and, on 1D and 2D data, the power spectrum on. On the cases of ESTEL only, the checks also
compare `var_raw` and `S2_raw`, the variance and S2 before the normalisation: with one channel they
are 1 once normalised, whatever the field, so that a wrong standardisation or a wrong amplitude of
the wavelets would not show. The rest
of this paragraph is about 2D data. STL runs the same, with `compute_PS=True`,
`standardize=True` and `norm="store_ref"`. The case names the estimator of its spectrum
(`spectrum_method`, here `pbc_mask`), and each run stops if its library chooses another, so
that a change of the automatic choice cannot change silently what is timed. The checks against
STL, `main` and the oracle compare the spectrum twice: `PS`, as the statistics hold it, and
`PS_raw`, the spectrum of the standardised field without normalisation, computed after the
timed calls (ESTEL's `apply(norm="none")`, STL's `apply(norm="vanilla", standardize=True)`).
`PS_raw` is the one that checks its values: with one channel, `norm="self"` divides the spectrum
by its own reference, so `PS` is 1 at every bin on both sides (maths.md M-NORM), and the
spectrum's terms of the vector and of the loss are about 0, so the comparison of the gradient
does not see the spectrum's backward pass either. It is non-periodic, where the spectrum's
estimator costs about a fifth of the forward pass at 256 × 256 and above, against under 1 % on
a periodic field; the reasons for its size are in `cases.toml`.

**Tensor products** (task T3.2, issue #23). A case with `blocks` (for example
`blocks = ["2D", "1D"]`, `shape = [N, N, T]`) is a tensor product, with one `J`, `L` and `pbc` per
block, run through `STOperatorTensorProd`. It is measured on **ESTEL only**: STL is not run on it,
neither in the container nor as a reference, so its check against STL is replaced by the parity
tests of `tests/parity/test_tensor_prod.py`, and its results say so (`check`). It is compared
with `main` (and, with `--compare`, B with A) only when that commit has `STOperatorTensorProd`;
`--compare` with a commit before T3.2 stops with an error naming the case. The first case,
`tensor-prod-2d1d` (32 × 32 × 16, J = (3, 2)), was replaced by `tensor-prod-2d1d-64` with task
T3.5 (issue #128), once the slow path of `conv_axes` along a 1D block was gone; its results stay
in `results/`.

**HEALPix** (task T5.7, issue #168). A case with `geometry = "healpix"` is a full sky of
`shape = [12 · 4^depth]` pixels, with `pbc = true`, which the harness requires and which means a full
sky (`DataHealpix.pbc`; a partial sky is not a case), in the NESTED ordering, run through `STOperator` on
`DataHealpix`, with its missing pixels in discs of the angular radii `mask_discs` (in degrees),
centred on directions drawn by a seeded draw, without overlap. Like a tensor product it is
measured on **ESTEL only**: its check against STL is replaced by that against the oracle
(`BENCH_CHECK=oracle`; `tests/spec/test_scattering_healpix.py`), since STL has no centred
covariances (LF33), its results say so (`check`), and STL's
HEALPix times come with the benchmark of step 2 (LF62). It is compared with `main`, and with
`--compare`, only when that commit has `STOperator` on HEALPix data (T5.6). Its masks make the
operator build its tables for the support test as well as for the filters, so that path is
measured.

The fields are seeded: the exponential of a Gaussian field with a power-law spectrum
([`_cases.py`](_cases.py)), over every axis for a tensor product. On HEALPix, with no
spherical-harmonic transform and no healpy (test-only, reference, §1.5): a Gaussian white noise
averaged three times over the pixels whose centres lie within two pixel sizes of each pixel
centre, standardised, then exponentiated; the pixel centres come from `estel`, imported only when
the inputs are written, natively. The process that runs the benchmark writes the inputs of a case once,
and every measured process reads the same file.

Cases are added, not edited: changing one makes the earlier results incomparable.

## What is measured

Each case runs in a process of its own ([`worker.py`](worker.py)), which measures:

- **build**: the construction of the operator, timed once, apart (`build_seconds`), and the peak
  resident memory of the process once it is built (`build_peak_rss_bytes`): on HEALPix the build
  of the tables can set the peak of the whole process (task T5.7);
- **forward**: `STOperator.apply(data)`, the operator being built before;
- **forward + gradient**: the loss L = ‖`to_vector`(S(x)) − t‖² and its gradient with respect to
  the field, with t the statistics of a second seeded field;
- **peak memory**: the peak resident memory of the process (`ru_maxrss`) after both, the backward
  pass included. It counts the interpreter and the imported libraries;
- **compile time**: the first call of the forward pass and of the gradient, minus the median of
  their later calls (`forward_compile_seconds`, `gradient_compile_seconds`): on JAX, the
  compilation, which the report prints; on PyTorch, the cost of a first call;
- **synthesis**: on the cases that ask for one, its time per iteration (section "Cases");
- **baseline memory**: the resident memory of the process once the library and the inputs are
  loaded, just before the operator is built. The table shows the peak minus the baseline, the
  memory of the computation itself, which compares between STL and ESTEL.

Times are wall times: one warm-up run, then the median of 5 runs; every run is kept in the
results. The number of threads is fixed (`threads` in `cases.toml`, 4) and recorded.

STL runs the same cases and the same loss through its own functions ([`_stl.py`](_stl.py)):
`ST_Operator.apply` with `norm="vanilla"` (`norm="store_ref"` and `standardize=True` on the
default path), `to_flatten(flatten_complex=True)`, `backward`. It
computes in the dtype of its input, float32 here, and stores S1 to S4 in complex128.

## Environments

- **`container`**, on request (`BENCH_ENV=container`): the parity container
  ([`tools/stl_parity/`](../tools/stl_parity/README.md), STL `master`) with ESTEL installed in the
  same Python environment ([`Dockerfile`](Dockerfile)): STL and ESTEL on the same interpreter,
  NumPy and PyTorch, so that their times compare. `make bench BENCH_ENV=container` rebuilds this
  image from the working tree before each run.
- **`native`**, the default: ESTEL on this machine, in the environment of `uv.lock`, with no
  Docker. Each case is measured
  twice here, one after the other: the ESTEL of `main` (`estel (main)` in the table), then the
  working tree. `main` is `origin/main` (`--main REF` names another commit): its `src/` is
  exported once to `bench/results/.work/`, with no checkout, and the same worker imports it. Run
  `git fetch origin` first.

The image is `linux/amd64`. On an arm64 host (Apple silicon) the container is emulated: its times
compare STL with ESTEL, not with the native run, and the results say so (`emulated`).

## Correctness

No gain can come from a wrong computation: every ESTEL run of the working tree is checked before
its times are kept, its statistics against `main` or the oracle and its gradient against `main`'s
or, against the oracle, for finiteness, and `make bench` fails otherwise, and writes no result. It
also refuses, before measuring anything, a native run that nothing would check: with `--main ""`,
or a commit that cannot run the case, and without `BENCH_CHECK=oracle` or, for a 2D case, the
container beside it.

Each run is checked against `main` when the change alters no statistic, and otherwise against the
oracle (decision of the maintainer, 2 December 2026).

**Against `main`, by default** (`BENCH_CHECK=main`), for an optimisation that changes no value.
The native run is compared with the ESTEL of `main`, measured just before it on the same inputs
(transfer document, Part II, §15.2, T2.12 to T2.15): each family in its full-grid shape and the flat
vector, same shape, NaN at the same positions, values within the float32 parity tolerances of
transfer document, Part II, §14.3 (`assert_parity` of
[`tests/parity/_compare.py`](../tests/parity/_compare.py)); and the gradient of the loss within
max |g − g_main| ≤ 1e-4 × max |g_main|, every value finite. An optimisation of step 1 changes
no value beyond the parity tolerance (reference, §3.1, rule 8), and until the 2D syntheses exist
(T6.1) this comparison is what validates its gradients. `main` itself is checked by CI, whose
reference tests compare it with the oracle. The measured differences are printed, each relative to
the largest value of `main`, and recorded with the run (`check_main`).

**Against the oracle, in place of `main`** (`BENCH_CHECK=oracle`), for a change that alters
values: it updates `docs/maths.md` and the oracle `estel._spec` in the same pull request
(AGENTS.md, rule 4), and differs from `main` by design. The oracle computes the statistics of the
same inputs in float64, as it computes the reference values (`raw_statistics` of
[`tools/make_reference.py`](../tools/make_reference.py)), and each ESTEL run of the working tree
is compared with them on normalised coefficients ([`_oracle.py`](_oracle.py)), as the reference
tests compare ([`tests/reference/_compare.py`](../tests/reference/_compare.py)): both divided by
the reference of M-NORM of the oracle's statistics, same shape, NaN at the same positions, and
|actual − expected| ≤ atol × max |expected| + rtol |expected| with the row `[rounding.<dtype>]`
of [`tests/tolerances.toml`](../tests/tolerances.toml), `mean`'s atol relative to the largest
value it averages (the field, standardised on the default path). These are the rows of the tests
against a float64 computation on inputs other than the reference ones
([`docs/agents/testing.md`](../docs/agents/testing.md), "Tolerances"; the operators against the
oracle in `tests/scattering/test_operator.py`): the rows `[reference.*]` are calibrated on the
reference inputs alone. On the default path the statistics, normalised by ESTEL itself, and
their flat vector are compared as they are, `PS_raw` is divided by the oracle's reference, and
`var_raw` and `S2_raw` are compared with the oracle's as they are;
the other cases compute no normalisation, and their flat vector, whose coefficients are not
normalised, is not compared with the oracle. The oracle has no gradient: the gradient of the
loss must be finite at every pixel, which does not depend on `main`, and fails the run
otherwise. `main` is still measured, and its differences from the working tree, statistics and
gradient, are printed and recorded (`check_main`, with `enforced` false and the arrays beyond the
tolerances in `beyond_tolerance`), but `make bench` does not fail on them: they are the only
information on the gradient's values in this mode, for the pull request to explain. The same
holds for STL's statistics, where they exist. The largest share of each tolerance used (1 is the
tolerance) is printed, and recorded with the run (`check_oracle`) with the time of the oracle,
which runs once per case, in the process of `make bench`, before the measured ones. On an Apple
M1 Pro, on battery and in Low Power Mode, it took 0.4 to 0.7 s on each 2D case, 3.0 s on
`tensor-prod-2d1d-64` and 26.5 s on `healpix-masked-64`. The slowest of step 2 is `1d-default-4096`,
33 to 57 s, whose spectrum the oracle computes as a direct sum.

**Against STL, where its statistics exist** (reference, §6.3; step 1 only: STL parity retires at
1.0.0). A container run measures STL beside ESTEL and compares every ESTEL run with it: each
family in STL's full-grid shape and the flat vector, same shape, NaN at the same positions, values
within the float32 tolerances of transfer document, Part II, §14.3, as against `main`. STL's results
stay in `bench/results/.work/` (ignored by git), and a later native run on inputs with the same
digest is compared with them too. Without them it is not, and its results say so (`check`): their
absence is no error. With `BENCH_CHECK=oracle` the comparison is recorded, not enforced (`enforced`,
`beyond_tolerance`), as against `main`. Tensor products, HEALPix and 1D data are measured on ESTEL only
(see the cases).

Since LF20 the flat vector is that of the canonical set (`docs/maths.md`, M-CANON), not STL's
flattening: STL's vector has another length and its loss is another sum, so a comparison with STL
needs `BENCH_CHECK=oracle`, under which these differences are recorded and not enforced, and the
difference of the gradients below is no longer an error of ESTEL.

The gradient of the loss is compared with STL's too. Transfer document, Part II, §14.3 sets no
float32 tolerance for it, so the largest difference, relative to STL's largest gradient, is
recorded with each run (`gradient_relative_error`) and not enforced. STL's operator is built with
`replace_nan_value=None`, as STL's syntheses build it: with its default, NaN, the coarse pixels
declared invalid hold NaN values, and its gradient on `planar-masked` is NaN at every valid pixel
although its statistics are finite (`docs/maths.md`, OP-60). With `None` its statistics are the
same bit for bit and its gradient is finite. On the default path (`2d-default-256`) STL's
gradient is non-finite at every pixel (P2B-11): its full grids hold NaN where no coefficient
exists, and `store_ref` divides them by a reference that is part of the computation, so the
backward pass meets 0 · NaN; ESTEL stores no such coefficient, and its gradient there is checked
against finite differences instead (`tests/differentiation/test_scattering.py`). Whenever STL's
gradient has a non-finite value, the comparison of the gradient is marked impossible in the
results (`gradient`: "impossible (STL's gradient non-finite)", with `stl_gradient_not_finite` of
`stl_gradient_pixels` pixels and no `gradient_relative_error`), and the report says so in one
line per case, with the count of non-finite values of ESTEL's gradient beside STL's
(`estel_gradient_not_finite`, recorded with every check); nothing is compared on the other
pixels.

## Commands

From the repository root, natively: no Docker and no STL. Run `git fetch origin` first, since the
working tree is compared with `origin/main`:

```bash
make bench
```

Before and after an optimisation, run it twice in a row on AC power, so that `main` and the
working tree alternate (main, branch, main, branch), and commit the results. On this kind of
machine the times vary by about 15 % from one run to the next: a gain in time is one above about
20 %.

One case:

```bash
make bench BENCH_CASE=planar-periodic
```

A change that alters values, checked against the oracle instead of `main`, whose differences are
printed and recorded without failing the run:

```bash
make bench BENCH_CHECK=oracle
```

STL beside ESTEL, in the parity container: it needs Docker (`CONTAINER=podman` works too) and
the parity image. `BENCH_ENV="container native"` runs both environments in turn, and the native
run is then compared with the STL statistics the container run stored:

```bash
make parity-image
make bench BENCH_ENV=container
```

Other options go through `BENCH_ARGS` (`uv run python -m bench --help`): `--backend jax` runs
ESTEL on JAX, natively. On JAX the computation is compiled at its first call: every run records
the time of the very first call of the operator (`first_apply_seconds`, made on the second field
when the run is built), which holds the compilation of the forward pass, and the time of the
first call of each measure (`forward_first_seconds`, `gradient_first_seconds`), the second of
which holds the compilation of the gradient, apart from the timed calls. JAX has no setting for the number of
threads of its CPU computations: its times are not at the `threads` of the cases file.

## On a GPU

`make bench` times the CPU. [`gpu_timings.py`](gpu_timings.py) times the same cases on an NVIDIA
GPU, by hand, on a machine with the CUDA build of PyTorch (no `make` target, no container):

```bash
python -m bench.gpu_timings          # the GPU columns, each measure checked against the oracle
python -m bench.gpu_timings --cpu    # and the CPU columns of that machine
python -m bench.gpu_timings --quick  # small versions of the rows, to try the script
```

The rows are the seven cases of step 1 in `cases.toml` as the file defines them (those of step 2
come with the harness on GPU, LF62, task 3), and three larger 2D rows
of the table of [`docs/user/gpu.md`](../docs/user/gpu.md) (1024² and 2048² periodic, a batch of
16 fields of 512²), in float32 and float64. Each measure runs in a fresh process and is timed
as above (build, forward, forward + gradient: one warm-up, the median of 5), with
`torch.cuda.synchronize()` after every call; the peak GPU memory is read twice, as
`torch.cuda.max_memory_allocated` and `max_memory_reserved`. After the timed runs the statistics
and the gradient of the last runs are checked as `BENCH_CHECK=oracle` checks them (section
"Correctness"); on the three larger rows, which no harness check covers, the oracle gets 60 s,
else the row is recorded as not checked. The results go to
`results/<date>-<gpu>-gpu.json`; the report [`gpu-a100-2026-12-21`](reports/gpu-a100-2026-12-21.md)
is the first.

## Comparing two commits

An optimisation is judged against the commit before it (task T2.13, issue #91):

```bash
make bench BENCH_ARGS="--compare origin/main HEAD"
```

measures the two commits A and B natively, each exported like `main` above, in `--rounds` rounds
(5): a round measures A then B, the next one B then A, every measure in a fresh process (warm-up,
then the timed runs, their median). Per round and case it takes the ratios B / A of the time of
the build, of the forward time, of the time with the gradient, of the memory of the computation
(peak minus baseline), of the peak memory once the operator is built and of the peak memory, and,
on a case with a synthesis, of its time per evaluation of the loss, and
it prints their median and their range over the rounds, with the measures whose ratio is below 1
in every round and those above 1.05 in some round (the times of the forward pass and of the
gradient, the memory of the computation and the time of a synthesis: the build is printed, not read by this criterion,
since on 2D cases it takes milliseconds and its ratios are noise). B is checked against the
statistics and the gradient of A, as against `main` above, or, with `BENCH_CHECK=oracle`,
against the oracle, its differences with A recorded without failing; every run is compared with
STL's statistics where a container run stored them for the same inputs. The results go to
`results/<date>-<machine>-compare.json`. It needs no container.

Run it once with A = B to see the noise floor of the comparison on the machine: a ratio inside
that range shows nothing.

It also names the significant gains (`significant_gain`): the measures whose median ratio is at
most 1 / the factor of [`thresholds.toml`](thresholds.toml), 2 for the times and 2 for the memory
of the computation. Such a gain earns a minor version (`docs/policy/VERSIONING.md`), on the
decision of a maintainer (the label `bench`); a smaller one is still a gain. The file is
protected: humans choose the factors (reference, §6.3; LF62, question 2). Both commits are
measured in the same session, so the thresholds hold no absolute time.

`make bench` prints a table and writes `results/<date>-<machine>.json`: the description of each
environment (CPU model and cores, memory, OS, Python and library versions, image), the ESTEL
commit, the settings, the cases, and every run. `<machine>` comes from the CPU model
(`--machine` names it otherwise); a result is never overwritten, a second one on the same day
takes the suffix `-2`. Commit the results of a run made on a clean tree, with the pull request of
the optimisation they judge, before and after, and its report (section "Reports" below).

On macOS the results record the power source and Low Power Mode (`power`), and `make bench` warns
when the machine is on battery or in Low Power Mode: such times are slower by a factor of about
two and do not compare with the others.

If a case does not fit in memory, or a process runs for more than 45 minutes, `make bench` stops:
report what was measured on the task's issue, so that the maintainer resizes the case.

## Reports

Each optimisation, kept or not, writes its results in a report of its own,
`bench/reports/<ID>.md`, named after its card of the register (`docs/register/<ID>.md`): a
report whose name is a register identifier is that card's report, and the card links to it. The
view [`RESULTS.md`](RESULTS.md) lists every report and shows the current performance;
`tools/bench_reports.py` generates it from the reports. Before these reports, the results
entered the table of Part III, §19.14 of the transfer document, archived at 1.0.0; the report
[`step1.md`](reports/step1.md) sums it up.

A report starts with a front matter in TOML between two lines `+++`, as a card of the register
does:

- **`id`**: the name of the file: the card's identifier (`LF36`), or, for a report without a
  card, a name that is not a register identifier (`step1`).
- **`title`**: at most 8 words.
- **`pr`**: the number of the pull request of the optimisation; 0 until it has one.
- **`date`**: the date the report is accepted, a TOML date, unquoted (`date = 2026-12-02`).
  It orders the reports, and the most recently accepted `baseline` or `kept` report gives the
  block of current performance.
- **`machine`**: the machine of its runs, as `make bench` names it (`machine` in the results,
  for example `apple-m3`).
- **`verdict`**: `baseline` (a measure of the current state, such as that of a release), `kept`,
  `no gain`, `deferred`, or `history` (a summary written after the fact, such as `step1.md`).
- **`results`**: the files of `bench/results/` that back the report, from the repository root.
- **`current`**: required for a report whose verdict is `baseline` or `kept`, which supersedes
  the current figures: the one native run of `make bench`, made on a clean tree and listed in
  `results`, that gives the figures of the current performance once the report is accepted.
  `""` for every other verdict, `history` included: those change nothing there.

Then free text: what was tried, how it was measured (the cases, the rounds, the noise floor of
`main` against `main`), the ratios, and the decision.

After adding or changing a report, run `make bench-reports` and commit the view with the report
and its results; `make check` fails when a report is invalid or a copy is out of date. The
current performance comes from the `current` run of the most recently accepted report (by
`date`) whose verdict is `baseline` or `kept`; until the baseline of 1.0.0 there is none. It is
one block, written the same into `RESULTS.md` and into every other Markdown file of the
repository that holds its two marker lines, the HTML comments `current-performance:begin` and
`current-performance:end` (the exact lines are in `RESULTS.md`): the root `README.md` and the
reference document of ESTEL will hold it from 1.0.0. Edit around the block, never inside it.

## Tests

`tests/bench/` runs the harness on tiny cases (32 × 32, J = 2; a tensor product; a HEALPix
sky at `nside` 4; a 1D field; a synthesis) in the fast tier, so that it cannot rot. The real cases never run in CI, and there is no GitHub workflow for the benchmark.
The fast tier checks that `bench/thresholds.toml` is well formed, and applies no threshold: nothing
gates a merge on a time (reference, §6.2).
