# Install

ESTEL needs Python 3.11 or later, NumPy 2.0 or later and PyTorch 2.6 or later. Install it from
PyPI:

```bash
pip install estel
```

pip installs PyTorch from PyPI if it is missing. For a CPU-only build or a build for a given CUDA
version, install PyTorch first, as [its instructions](https://pytorch.org/get-started/locally/)
say; pip then keeps it.

The experimental JAX backend needs JAX and, for syntheses, optax, whose L-BFGS it runs. The extra
`jax` installs both:

```bash
pip install "estel[jax]"
```

With jaxlib 0.10.2, on some x86-64 CPUs without AVX-512 (seen on the AMD EPYC 7763), a float32
computation on the JAX backend can crash the Python process with a segmentation fault ("Fatal
Python error: Segmentation fault"). The crash is inside XLA, not in ESTEL. There are two ways out:

- Use Python 3.12 or later, where jaxlib 0.12.0.1 installs and does not crash. On Python
  3.11 the newest jaxlib is 0.10.2.
- On Python 3.11, switch off XLA's YNN fusion with a flag, set before JAX starts. Put it first in
  `XLA_FLAGS`: XLA stops reading the variable at the first word without `--`.

  ```bash
  export XLA_FLAGS="--xla_cpu_experimental_ynn_fusion_type= $XLA_FLAGS"
  ```

ESTEL does not set this flag itself. The details are in
[issue #416](https://github.com/ESTEL-proj/estel/issues/416).

The extra `xarray` installs xarray, which {py:meth}`~estel.STStatistics.to_xarray` alone needs:

```bash
pip install "estel[xarray]"
```

The extra `plot` installs matplotlib, which the [figures](plots.md) of `estel.plot` alone need:

```bash
pip install "estel[plot]"
```

The version of `main`, between releases, installs from the repository:

```bash
pip install "estel @ git+https://github.com/ESTEL-proj/estel"
```

## From a clone

The development environment is managed with [uv](https://docs.astral.sh/uv/). In a clone of the
repository, `uv sync` creates it in `.venv`, with the tools of the tests; on Linux it takes the
CPU-only build of PyTorch.

```bash
git clone https://github.com/ESTEL-proj/estel
cd estel
uv sync
```
