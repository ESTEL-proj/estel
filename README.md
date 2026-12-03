<!-- The banner of the home page of the documentation: the logo, the name and the acronym, as an image, since GitHub allows no larger text than a heading. <picture> shows the version of the reader's theme on GitHub; PyPI keeps the <img>, the light version on its white page. Absolute links only: this file is also the description of the package on PyPI. The image has a width and no height, so that it keeps its proportions when GitHub narrows it, and no link around it: in a link, GitHub moves the <img> out of the <picture>, which then always shows the light version. -->
<picture>
<source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ESTEL-proj/estel/main/assets/logo/estel-logo-dark-transparent.svg">
<img alt="ESTEL: Estel is a Scattering Transform Exquisite Library" width="640" src="https://raw.githubusercontent.com/ESTEL-proj/estel/main/assets/logo/estel-logo-light.svg">
</picture>

[![CI](https://github.com/ESTEL-proj/estel/actions/workflows/tier0.yml/badge.svg?branch=main)](https://github.com/ESTEL-proj/estel/actions/workflows/tier0.yml)
[![Documentation](https://readthedocs.org/projects/estel/badge/?version=latest)](https://estel.readthedocs.io/en/latest/)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](https://github.com/ESTEL-proj/estel/blob/main/LICENSE)

<!-- The block between the two markers below is also the top of the home page of the documentation, docs/user/index.md, which includes it: write it for both, with absolute links. -->
<!-- shared with the documentation: begin -->

ESTEL (Estel is a Scattering Transform Exquisite Library) computes scattering-transform statistics
of fields: their mean and variance, the scattering statistics S1 to S4 and, on 2D grids, the power
spectrum. It works on 1D and 2D grids, on tensor products of them and on the HEALPix sphere, with
optional masks and several channels, and it synthesises fields whose statistics match those of
target maps. The statistics are differentiable with respect to the data. ESTEL runs on PyTorch, on
CPU and GPU, and on an experimental JAX backend.

**Status.** Pre-1.0. ESTEL is in step 1, the transfer of STL: it reproduces STL's results, and
1.0.0, its first release, marks parity with STL.

**Install.** ESTEL needs Python 3.11 or later. Until its first release, install it from its
repository:

```bash
pip install "estel @ git+https://github.com/ESTEL-proj/estel"
```

**A first computation.** The scattering statistics of a 2D field:

```python
import numpy as np
import estel

data = estel.Data2D(np.random.default_rng(0).standard_normal((32, 32)), pbc=True)
stats = estel.STOperator(data, J=3, L=4).apply(data)
stats.full_grid("S2").shape  # torch.Size([1, 1, 1, 3, 4])
```

<!-- shared with the documentation: end -->

## Documentation

The documentation is at [estel.readthedocs.io](https://estel.readthedocs.io/en/latest/):

- [Install](https://estel.readthedocs.io/en/latest/install.html): pip, the GPU builds of PyTorch, the
  JAX extra and a development clone;
- [Quickstart](https://estel.readthedocs.io/en/latest/quickstart.html): the statistics of a 2D
  field, and a synthesis;
- [Mathematics](https://estel.readthedocs.io/en/latest/maths.html): the definitions behind every
  statistic;
- [API reference](https://estel.readthedocs.io/en/latest/api.html): every public name;
- [Reference](https://estel.readthedocs.io/en/latest/reference/index.html): the ESTEL reference
  document, how ESTEL is built and the rules every change follows. With the mathematics, it is the
  specification of ESTEL;
- [Performance](https://estel.readthedocs.io/en/latest/performance.html): the current performance,
  and the report of each optimisation;
- [Roadmap](https://estel.readthedocs.io/en/latest/roadmap.html): what comes after 1.0.0, the
  register of later features;
- [Changelog](https://estel.readthedocs.io/en/latest/changelog.html): the release notes.

## Contributing

Most changes are written by coding agents. Contributors, human or agent, start with
[`AGENTS.md`](https://github.com/ESTEL-proj/estel/blob/main/AGENTS.md), the
[reference document](https://estel.readthedocs.io/en/latest/reference/index.html) and the page
[Contributing](https://estel.readthedocs.io/en/latest/contributing.html).

## Licence

Apache-2.0: see [`LICENSE`](https://github.com/ESTEL-proj/estel/blob/main/LICENSE) and
[`NOTICE`](https://github.com/ESTEL-proj/estel/blob/main/NOTICE).
