# Examples

One page per geometry, each with its code and its outputs: the code runs at every build of the
documentation. The [quickstart](../quickstart.md) covers a periodic 2D field and a synthesis.
The examples run on the CPU, since their figures read the arrays with NumPy; on a GPU, move an
array to the CPU first (`.cpu()` on PyTorch).

- [1D signals](1d.md): a signal with long-range correlations, then with a gap.
- [2D fields with missing pixels](2d.md): a field that is not periodic, with holes, and its power
  spectrum.
- [The HEALPix sphere](healpix.md): a field on the sphere with a missing base pixel, and a
  synthesis on the full sky.
- [Tensor products](tensor_prod.md): an image in time, a 2D block and a 1D block.

```{toctree}
:hidden:

1d
2d
healpix
tensor_prod
```
