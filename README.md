# ESTEL

ESTEL (Estel is a Scattering Transform Exquisite Library) computes scattering-transform statistics
of fields: their mean and variance, the scattering statistics S1 to S4 and, on 2D grids, the power
spectrum. It works on 1D and 2D grids, on tensor products of them and on the HEALPix sphere, with
optional masks and several channels, and it synthesises fields whose statistics match those of
target maps. The statistics are differentiable with respect to the data.

**Status.** Pre-1.0. ESTEL is in step 1, the transfer of STL: it reproduces STL's results, and
1.0.0 marks parity with STL. It runs on PyTorch; the JAX backend is experimental.

## Install

ESTEL needs Python 3.11 or later. Until its first release, install it from this repository:

```bash
pip install "estel @ git+https://github.com/ESTEL-proj/estel"
```

## Example

```python
import numpy as np
import estel

data = estel.Data2D(np.random.default_rng(0).standard_normal((32, 32)), pbc=True)
stats = estel.STOperator(data, J=3, L=4).apply(data)
stats.full_grid("S2").shape
```

## Documentation

The user documentation is in
[`docs/user/`](https://github.com/ESTEL-proj/estel/blob/main/docs/user/index.md):
[install](https://github.com/ESTEL-proj/estel/blob/main/docs/user/install.md),
[quickstart](https://github.com/ESTEL-proj/estel/blob/main/docs/user/quickstart.md),
[API](https://github.com/ESTEL-proj/estel/blob/main/docs/user/api.md) and
[mathematics](https://github.com/ESTEL-proj/estel/blob/main/docs/user/maths.md). The reference
document, [`docs/reference/`](https://github.com/ESTEL-proj/estel/blob/main/docs/reference/README.md),
describes how ESTEL is built and the rules every change follows; with
[`docs/maths.md`](https://github.com/ESTEL-proj/estel/blob/main/docs/maths.md), it is the
specification of ESTEL.

## Contributing

Most changes are written by coding agents. Contributors, human or agent, start with
[`AGENTS.md`](https://github.com/ESTEL-proj/estel/blob/main/AGENTS.md), the reference document
[`docs/reference/`](https://github.com/ESTEL-proj/estel/blob/main/docs/reference/README.md) and
[`docs/user/contributing.md`](https://github.com/ESTEL-proj/estel/blob/main/docs/user/contributing.md).

## Licence

Apache-2.0: see [`LICENSE`](https://github.com/ESTEL-proj/estel/blob/main/LICENSE) and
[`NOTICE`](https://github.com/ESTEL-proj/estel/blob/main/NOTICE).
