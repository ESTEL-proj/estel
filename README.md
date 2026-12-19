<!-- The banner of the home page of the documentation: the logo, the name and the acronym, as an image, since GitHub allows no larger text than a heading. <picture> shows the version of the reader's theme on GitHub; PyPI keeps the <img>, the light version on its white page. Absolute links only: this file is also the description of the package on PyPI. The image has a width and no height, so that it keeps its proportions when GitHub narrows it, and no link around it: in a link, GitHub moves the <img> out of the <picture>, which then always shows the light version. -->
<picture>
<source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ESTEL-proj/estel/main/assets/logo/estel-logo-dark-transparent.svg">
<img alt="ESTEL: Estel is a Scattering Transform Exquisite Library" width="640" src="https://raw.githubusercontent.com/ESTEL-proj/estel/main/assets/logo/estel-logo-light.svg">
</picture>

[![PyPI](https://img.shields.io/pypi/v/estel.svg)](https://pypi.org/project/estel/)
[![Python](https://img.shields.io/pypi/pyversions/estel.svg)](https://pypi.org/project/estel/)
[![CI](https://github.com/ESTEL-proj/estel/actions/workflows/tier0.yml/badge.svg?branch=main)](https://github.com/ESTEL-proj/estel/actions/workflows/tier0.yml)
[![Documentation](https://readthedocs.org/projects/estel/badge/?version=stable)](https://estel.readthedocs.io/en/stable/)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](https://github.com/ESTEL-proj/estel/blob/main/LICENSE)

<!-- The block between the two markers below is also the top of the home page of the documentation, docs/user/index.md, which includes it: write it for both, with absolute links. -->
<!-- shared with the documentation: begin -->

ESTEL (Estel is a Scattering Transform Exquisite Library) computes scattering-transform statistics
of fields: their mean and variance, the scattering statistics S1 to S4 and, on 2D grids, the power
spectrum. It works on 1D and 2D grids, on tensor products of them and on the HEALPix sphere, with
optional masks and several channels, and it synthesises fields whose statistics match those of
target maps. The statistics are differentiable with respect to the data. ESTEL runs on PyTorch, on
CPU and GPU, and on an experimental JAX backend.

**A synthesis.** From a Gaussian noise to a field with the statistics of a 64 × 64 map of
turbulence: 100 iterations of L-BFGS, in float32, a few seconds. The GIF was made on a CPU, by the
lines under it.

<!-- Made by assets/demo/make_demo.py (make demo), which tests/synthesis/test_demo.py checks: when the statistics or the synthesis change, make demo writes the GIFs again. As for the banner: <picture> shows the GIF of the reader's theme on GitHub, PyPI keeps the <img>; absolute links, a width and no height, no link around it. The documentation shows the two GIFs by the theme of its own switch (docs/user/conf.py, adapt_files_outside_the_site). -->
<picture>
<source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ESTEL-proj/estel/main/assets/demo/synthesis-dark.gif">
<img alt="A synthesis by ESTEL: the initial noise, the running field from iteration 1 to 100, the final synthesis and the target map of turbulence" width="912" src="https://raw.githubusercontent.com/ESTEL-proj/estel/main/assets/demo/synthesis-light.gif">
</picture>

```python
import io
import urllib.request

import numpy as np
import estel

# Turbulence map 0 of ESTEL's reference inputs, 64 x 64
url = "https://raw.githubusercontent.com/ESTEL-proj/estel/main/tests/reference/statistics_default_2d.npz"
target = np.load(io.BytesIO(urllib.request.urlopen(url).read()))["turbulence.input.field"][0, 0]
init = np.random.default_rng(0).standard_normal(target.shape).astype(np.float32)
result = estel.synthesize_from_maps(target, init=init)
field = result.field  # the final synthesis, 64 x 64
```

**Status.** 1.0.0, the first release, ends step 1, the transfer of STL: ESTEL reproduces STL's
results ([the parity report](https://github.com/ESTEL-proj/estel/blob/main/docs/validation/stl_parity.md)),
and its reference values are frozen. What comes next is the
[roadmap](https://estel.readthedocs.io/en/stable/roadmap.html).

**Install.** ESTEL needs Python 3.11 or later:

```bash
pip install estel
```

For a CPU-only build of PyTorch or a given CUDA version, see
[Install](https://estel.readthedocs.io/en/stable/install.html); `pip install "estel[jax]"` adds the
experimental JAX backend. Questions and problems go to
[the issues](https://github.com/ESTEL-proj/estel/issues).

**A first computation.** The scattering statistics of a 2D field:

```python
import numpy as np
import estel

data = estel.Data2D(np.random.default_rng(0).standard_normal((32, 32)), pbc=True)
stats = estel.STOperator(data, J=3, L=4).apply(data)
stats.full_grid("S2").shape  # torch.Size([1, 1, 1, 4, 4])
```

**Performance.** The current performance on the CPU: the
[Performance](https://estel.readthedocs.io/en/stable/performance.html) page explains it, and the
[GPUs](https://estel.readthedocs.io/en/stable/gpu.html) page gives figures on an NVIDIA A100.

<!-- current-performance:begin, generated by tools/bench_reports.py from bench/reports/; do not edit, run make bench-reports -->
Measured on 2026-12-03 on `apple-m1-pro` (Apple M1 Pro, 10 cores, macOS-26.6.2-arm64-arm-64bit); backend `torch` 2.15.0, float32, cpu, 4 threads; ESTEL at commit `4049b66747fa`. From the report `bench/reports/v1.0.0.md` and its run `bench/results/2026-12-03-apple-m1-pro.json`. Times in seconds: the build of the operator timed once, the forward pass and the forward pass with the gradient the medians of their timed runs; the peak memory is that of the process (`bench/README.md`, "What is measured").

| Case | Build (s) | Forward (s) | Forward + gradient (s) | Peak memory (GiB) |
| --- | ---: | ---: | ---: | ---: |
| `planar-periodic` | 0.037 | 0.075 | 0.233 | 1.02 |
| `planar-masked` | 0.085 | 0.080 | 0.233 | 0.98 |
| `planar-cross` | 0.036 | 0.056 | 0.170 | 0.65 |
| `planar-open` | 0.036 | 0.080 | 0.266 | 0.98 |
| `tensor-prod-2d1d-64` | 0.039 | 0.639 | 1.725 | 3.06 |
| `healpix-masked-64` | 4.696 | 0.177 | 1.053 | 1.35 |
| `2d-default-256` | 0.044 | 0.030 | 0.088 | 0.53 |
<!-- current-performance:end -->

<!-- shared with the documentation: end -->

## Documentation

The documentation is at [estel.readthedocs.io](https://estel.readthedocs.io/en/stable/):

- [Install](https://estel.readthedocs.io/en/stable/install.html): pip, the GPU builds of PyTorch, the
  JAX extra and a development clone;
- [Quickstart](https://estel.readthedocs.io/en/stable/quickstart.html): the statistics of a 2D
  field, and a synthesis;
- [Mathematics](https://estel.readthedocs.io/en/stable/maths.html): the definitions behind every
  statistic;
- [API reference](https://estel.readthedocs.io/en/stable/api.html): every public name;
- [Reference](https://estel.readthedocs.io/en/stable/reference/index.html): the ESTEL reference
  document, how ESTEL is built and the rules every change follows. With the mathematics, it is the
  specification of ESTEL;
- [Performance](https://estel.readthedocs.io/en/stable/performance.html): the current performance,
  and the report of each optimisation;
- [Roadmap](https://estel.readthedocs.io/en/stable/roadmap.html): what comes after 1.0.0, the
  register of later features;
- [Changelog](https://estel.readthedocs.io/en/stable/changelog.html): the release notes.

## Contributing

Most changes are written by coding agents. Contributors, human or agent, start with
[`AGENTS.md`](https://github.com/ESTEL-proj/estel/blob/main/AGENTS.md), the
[reference document](https://estel.readthedocs.io/en/stable/reference/index.html) and the page
[Contributing](https://estel.readthedocs.io/en/stable/contributing.html).

## Licence

Apache-2.0: see [`LICENSE`](https://github.com/ESTEL-proj/estel/blob/main/LICENSE) and
[`NOTICE`](https://github.com/ESTEL-proj/estel/blob/main/NOTICE).
