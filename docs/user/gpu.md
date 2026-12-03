# GPUs

ESTEL runs on NVIDIA GPUs through PyTorch, with the same code and the same results as on the CPU,
up to rounding. On HEALPix, the results also vary slightly from one run to the next on CUDA,
where PyTorch's `index_add` does not fix the order of its additions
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

## Performance

`make bench` does not time GPUs yet ([Performance](performance.md); card
[LF62](https://github.com/ESTEL-proj/estel/blob/main/docs/register/LF62.md)). The figures below
are indicative: measured on 2 December 2026 on one NVIDIA A100-SXM4-80GB of the Datarmor cluster
(Ifremer), PyTorch 2.15 and CUDA 13.2, ESTEL at commit `c5dced9`, by a script outside the
repository that waits for the GPU after every call: three cases of
[`bench/cases.toml`](https://github.com/ESTEL-proj/estel/blob/main/bench/cases.toml),
`planar-periodic`, `healpix-masked-64` and `tensor-prod-2d1d-64`, and three larger 2D ones. Each
time is the forward pass and the gradient of a loss, the median of 5 runs; the CPU columns are an
Apple M1 Pro with 4 threads, timed by the same script, so that the columns compare. They differ
from the figures of `make bench` on the [Performance](performance.md) page, which times the same
cases its own way: for `healpix-masked-64` in float32, 1.05 s there, and 1.3 to 1.5 s with this
script, from one day to another.

| Case | float32, GPU | float32, CPU | float64, GPU | float64, CPU | GPU memory, float32 / float64 |
| --- | --- | --- | --- | --- | --- |
| 2D, 512², periodic | 0.084 s | 0.224 s | 0.078 s | 0.323 s | 0.34 / 0.72 GiB |
| 2D, 1024², periodic | 0.227 s | 0.831 s | 0.174 s | 1.44 s | 1.4 / 2.8 GiB |
| 2D, 2048², periodic | 0.837 s | 3.43 s | 0.613 s | 10.8 s | 5.4 / 10.9 GiB |
| 2D, a batch of 16 fields of 512² | 0.121 s | 4.85 s | 0.412 s | 12.4 s | 6.4 / 12.7 GiB |
| HEALPix, depth 6 (49,152 pixels), masked | 0.054 s | 1.52 s | 0.053 s | 1.55 s | 0.59 / 0.95 GiB |
| Tensor product, 64² × 32 | 0.208 s | 1.67 s | 0.196 s | 2.67 s | 2.0 / 4.3 GiB |

What they say:

- **Batches cost little on a GPU.** One field of 512² takes 0.084 s, and 16 of them take
  0.121 s: a single small field leaves most of the GPU idle. Compute the statistics of many
  fields at once, along the batch axis.
- **On an A100, float64 is as fast as float32 for one field, and slower in batches.** For one
  field, float64 is as fast as float32 or faster, up to 27 % less time at 2048². In float64,
  ESTEL's sums over pixels are one matrix product; in float32, they are cut into blocks of 16,384
  pixels whose products are added in double precision (`gram_sum`, in `estel/data/_moments.py`).
  Switching TF32 back on did not change the speed (card
  [LF84](https://github.com/ESTEL-proj/estel/blob/main/docs/register/LF84.md)). For a batch of 16
  fields, float32 is 3.4 times faster.
  float32 always halves the memory. On GPUs whose float64 is much slower than their float32, as
  on most gaming and workstation cards, float32 is expected to be faster in every case; this was
  not measured.
- **Building a HEALPix operator runs on the CPU.** Its tables are computed in NumPy: 7.7 s at
  depth 6 on that node, before the first call. Build an operator once, and apply it many
  times.
