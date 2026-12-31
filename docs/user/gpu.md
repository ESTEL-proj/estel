# GPUs

ESTEL runs on NVIDIA GPUs through PyTorch, with the same code and the same results as on the CPU,
up to rounding, and in float32 on [the GPU of a Mac](#the-gpu-of-a-mac). On HEALPix, the results
also vary slightly from one run to the next on CUDA, where PyTorch's `index_add` does not fix the
order of its additions
([`docs/policy/TOLERANCES.md`](https://github.com/ESTEL-proj/estel/blob/main/docs/policy/TOLERANCES.md)).
This page says how to choose the device and the precision, what ESTEL does with
TF32, and what to expect of the performance.

## The device

The default device is `"cuda"` when PyTorch sees a CUDA device, `"cpu"` otherwise. Operators and
data are built on it; {py:func}`~estel.set_default_device` changes it:

```python
import estel

estel.set_default_device("cuda:1")  # or "cpu", or "cuda"
```

ESTEL keeps this default itself, and never changes PyTorch's own (`torch.set_default_device`).
Statistics computed on a GPU stay there; {py:meth}`~estel.STStatistics.load` puts statistics
read from a file on the default device.

## The precision

ESTEL computes in float32 by default, and in float64 after
{py:func}`~estel.set_default_dtype`:

```python
estel.set_default_dtype("float64")
```

**float32 is IEEE float32 on a GPU too.** PyTorch lets NVIDIA GPUs run float32 convolutions in
TF32 by default, a format that keeps about 3 significant digits: on an A100, ESTEL's float32
statistics then differed from the float64 ones by 4.7 to 10 times the starting float32 tolerance
of the tests (rtol 1e-4). So the first
operator built on a CUDA device in float32 switches TF32 off for the whole process, for cuDNN's
convolutions and CUDA's matrix products, and says so once with a warning that gives the
statements to switch it back on. ESTEL changes nothing afterwards: running those statements after
building that operator opts back in. Reduced precision as an option, judged on the quality of the
syntheses, is a proposal of the register, to be decided after 1.0.0 (card
[LF84](https://github.com/ESTEL-proj/estel/blob/main/docs/register/LF84.md)).

The reference values of the tests can be checked on a GPU, with their own tolerances, calibrated
on an NVIDIA A100 with PyTorch; CI has no GPU
([`docs/policy/TOLERANCES.md`](https://github.com/ESTEL-proj/estel/blob/main/docs/policy/TOLERANCES.md)).
The experimental JAX backend was not measured on a GPU.

## The GPU of a Mac

PyTorch reaches the GPU of a Mac with Apple silicon through its device `"mps"`. ESTEL uses it only
when asked; the default device stays the CPU:

```python
estel.set_default_device("mps")
```

- **float32 only.** PyTorch has no float64 on this device. Data built after
  `set_default_dtype("float64")`, or statistics saved in float64, raise an error that says to go
  back to float32 or to the CPU.
- **Two sums lose their double precision.** In float32, ESTEL adds the blocks of 16,384 pixels of
  the second-layer products, and takes the mean of the maps that end with the low-pass filter, in
  float64. On this device both are in float32. On the CPU, taking them so does not raise the error
  of the statistics, which comes from the other float32 operations.
- **PyTorch only.** The JAX backend does not have this device.
- **Not in CI.** Its tolerances are calibrated on an Apple M1 Pro. On a Mac, from a checkout,
  `ESTEL_TEST_MPS=1 pytest tests/backend/test_mps.py` compares the statistics with those of the
  CPU in float64, and `python -m bench.mps_timings` times both devices in about a minute.
- **Use PyTorch 2.15 or later.** With an older one, gradients, and so syntheses, can be wrong on
  this device without any error: this was seen in PyTorch 2.10, and fixed in March 2026. ESTEL is
  checked with 2.15, and gives one warning with an older one.
- **What to put on it:** 2D fields from 256² on, HEALPix maps and films. Statistics with the gradient
  of a loss, on an Apple M1 Pro, one run on 31 December 2026, the CPU's time over the GPU's: 1.1 for
  a 2D field of 128², 1.9 at 256², 3.4 at 512², 3.9 at 1024²; 4.0 and 5.2 for HEALPix maps of depth 5
  and 6; 1.8 and 2.4 for films of 64² × 32 and 128² × 32; 1.8 for a synthesis of 100 iterations at
  256². 1D series gain little: 0.8 at 4,096 pixels, 1.0 to 1.3 at 65,536, 1.4 at 524,288. The
  figures are in the card
  [LF102](https://github.com/ESTEL-proj/estel/blob/main/docs/register/LF102.md).
- **Memory.** PyTorch keeps the memory it frees on this device for later: after the statistics of a
  film of 128² × 32 with their gradient, whose arrays held 7.2 GiB at the most, it kept 17.7 GiB.
  `torch.mps.empty_cache()` gives back what no array uses. To bound it, call
  `torch.mps.set_per_process_memory_fraction(fraction)` first: beyond that fraction of the memory
  that Metal recommends for the machine, PyTorch raises an out-of-memory error.

## Performance

`make bench` does not time GPUs ([Performance](performance.md); card
[LF62](https://github.com/ESTEL-proj/estel/blob/main/docs/register/LF62.md)). The figures below
are indicative: one round, measured on 21 December 2026 on one NVIDIA
A100-SXM4-80GB of the Datarmor cluster (Ifremer), PyTorch 2.15 and CUDA 13.2, ESTEL at commit
`1a14986`, by [`bench/gpu_timings.py`](https://github.com/ESTEL-proj/estel/blob/main/bench/gpu_timings.py)
(`python -m bench.gpu_timings`), which waits for the GPU after every call. The rows are the seven
cases of step 1 in [`bench/cases.toml`](https://github.com/ESTEL-proj/estel/blob/main/bench/cases.toml),
named as the file names them, and three larger 2D ones. Each time is the forward pass and the
gradient of a loss, as `make bench` times them, the median of 5 runs after one warm-up. The
results and the report, which gives the other measures (the forward pass alone, the build of the
operator, the peak memory reserved), are
[`bench/results/2026-12-21-nvidia-a100-sxm4-80gb-gpu.json`](https://github.com/ESTEL-proj/estel/blob/main/bench/results/2026-12-21-nvidia-a100-sxm4-80gb-gpu.json)
and [`bench/reports/gpu-a100-2026-12-21.md`](https://github.com/ESTEL-proj/estel/blob/main/bench/reports/gpu-a100-2026-12-21.md).
Each measure was checked against the oracle, as `BENCH_CHECK=oracle` checks the CPU runs; all
passed but the two of the 2048² row, whose oracle was too slow to wait for.

The CPU figures are those of `make bench`, on the [Performance](performance.md) page, from an
Apple M1 Pro: the CPU of the node was not timed. For the cases it runs there, in float32, the A100
is 1.7 to 2.2 times faster on the 2D cases at 512² and below, and 7 and 11 times faster on the
tensor product and on HEALPix; it is not faster on `2d-default-256` (0.143 s against 0.119 s). The
two machines differ, so these ratios are indicative too.

| Case | float32 | float64 | GPU memory, float32 / float64 |
| --- | --- | --- | --- |
| `planar-periodic`: 2D, 512², periodic | 0.111 s | 0.101 s | 0.34 / 0.68 GiB |
| 2D, 1024², periodic | 0.249 s | 0.196 s | 1.4 / 2.7 GiB |
| 2D, 2048², periodic | 0.861 s | 0.637 s | 5.5 / 10.9 GiB |
| 2D, a batch of 16 fields of 512² | 0.143 s | 0.431 s | 6.4 / 12.7 GiB |
| `healpix-masked-64`: HEALPix, depth 6 (49,152 pixels), masked | 0.104 s | 0.102 s | 0.48 / 0.90 GiB |
| `tensor-prod-2d1d-64`: tensor product, 64² × 32 | 0.332 s | 0.316 s | 2.3 / 4.6 GiB |
| `planar-masked`: 2D, 512², 10 % masked | 0.165 s | 0.144 s | 0.39 / 0.78 GiB |
| `planar-cross`: 2D, 256², two channels with their cross terms | 0.101 s | 0.099 s | 0.20 / 0.39 GiB |
| `planar-open`: 2D, 512², not periodic | 0.163 s | 0.152 s | 0.39 / 0.77 GiB |
| `2d-default-256`: 2D, 256², the default path | 0.143 s | 0.139 s | 0.12 / 0.24 GiB |

The memory is the peak that PyTorch has allocated on the device during the forward pass with the
gradient (`torch.cuda.max_memory_allocated`); the memory PyTorch's allocator reserved is 1.0 to 1.3
times larger.

What they say:

- **Batches cost little on a GPU, in float32.** One field of 512² takes 0.111 s, and 16 of them
  take 0.143 s: the time of these rows hardly depends on the size of the field or on the batch. In float64, 16 fields take
  0.431 s, 4.3 times one. Compute the statistics of many fields at once, along the batch axis.
- **On an A100, float64 is as fast as float32 for one field, and slower in batches.** For one
  field, float64 takes 2 to 26 % less time than float32 on every row (26 % at 2048², 21 % at
  1024²), and half the time on the forward pass alone at 1024² and 2048² (the report). In
  float64, ESTEL's sums over pixels are one matrix product; in float32, they are cut into blocks of
  16,384 pixels whose products are added in double precision (`gram_sum`, in
  `estel/data/_moments.py`). Switching TF32 back on did not change the speed in a measure of
  2 December 2026, before the changes of #408, not made again (card
  [LF84](https://github.com/ESTEL-proj/estel/blob/main/docs/register/LF84.md)). For a batch of 16
  fields, float32 is 3.0 times faster. float32 halves the memory. On GPUs whose float64 is much
  slower than their float32, as on most gaming and workstation cards, float32 is expected to be
  faster in every case; this was not measured.
- **Building a HEALPix operator runs on the CPU.** Its tables are computed in NumPy: 8.1 s at
  depth 6 on that node, before the first call. Build an operator once, and apply it many
  times.
- **Since 2 December 2026, the same rows take longer on a GPU, most on HEALPix and the tensor
  product, then on fields of 512².**
  Against the figures of 2 December 2026, before #408 (commit `c5dced9`, a script that was not
  kept, so the comparison is indicative), the three cases common to both take 1.3 times as long
  (512²), 1.6 times (tensor product) and 1.9 times (HEALPix), and the larger 2D rows 1.03 to 1.2
  times. #408 changed the statistics and added coefficients; the report does not separate it from
  the other commits in between, and has the ratios.
