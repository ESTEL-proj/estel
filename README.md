<!-- The banner, as on the home page of the documentation: the square logo, which suits light and dark backgrounds alike, then the name and the acronym in text, so that they follow the reader's theme. The badges sit beside the logo, so that the column is as tall as it; PyPI drops the clear of <br>. Absolute links only: this file is also the description of the package on PyPI. The logo has a width and no height, else GitHub puts a grey tile behind it. -->
<a href="https://estel.readthedocs.io/"><img align="left" width="164" alt="" src="https://raw.githubusercontent.com/ESTEL-proj/estel/main/assets/logo/estel-logo-square.svg"></a>

<h1>ESTEL</h1>

<p><b>E</b>stel is a <b>S</b>cattering <b>T</b>ransform <b>E</b>xquisite <b>L</b>ibrary</p>

<p>
<a href="https://github.com/ESTEL-proj/estel/actions/workflows/tier0.yml"><img alt="CI" src="https://github.com/ESTEL-proj/estel/actions/workflows/tier0.yml/badge.svg?branch=main"></a>
<a href="https://estel.readthedocs.io/en/latest/"><img alt="Documentation" src="https://readthedocs.org/projects/estel/badge/?version=latest"></a>
<a href="https://github.com/ESTEL-proj/estel/blob/main/LICENSE"><img alt="Licence: Apache-2.0" src="https://img.shields.io/badge/licence-Apache--2.0-blue.svg"></a>
</p>

<br clear="left">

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
