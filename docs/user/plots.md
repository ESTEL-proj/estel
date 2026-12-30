---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Plots

`estel.plot` draws the statistics, alone or several on one figure: a target and its synthesis, for
example. Each function returns a matplotlib figure, to change or to save, and never displays it
itself: `plt.show()` does. matplotlib is an optional dependency: `pip install "estel[plot]"`.

| Function | What it draws | On which data |
| --- | --- | --- |
| {py:func}`~estel.plot.coefficients` | one family, S1 to S4, mean or var, reduced or not | every geometry |
| {py:func}`~estel.plot.spectrum` | the power spectrum | 1D and 2D data and their tensor products |
| {py:func}`~estel.plot.nyquist_filter` | what the pre-filter of a synthesis removes | 2D data |

The code runs at every build of the documentation, and the outputs shown are its outputs.

## A target and its synthesis

A field that is not Gaussian, four syntheses of it, and their statistics. The syntheses are
normalised by the reference of the target, so that the two compare:

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np

import estel

estel.set_default_device("cpu")
rng = np.random.default_rng(0)
f = np.hypot(np.fft.fftfreq(64)[:, None], np.fft.fftfreq(64)[None, :])
f[0, 0] = 1.0
gaussian = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) / f).real
field = np.exp(0.7 * gaussian / gaussian.std())

data = estel.Data2D(field, pbc=True)
operator = estel.STOperator(data, J=3, L=4)
target = operator.apply(data)
result = estel.synthesize_from_maps(field, n_batch=4, max_iter=30, st_kwargs={"J": 3})
fields = estel.Data2D(result.field[:, None], pbc=True)
synthesis = operator.apply(fields, target, norm="ref")

estel.plot.coefficients({"target": target, "synthesis": synthesis}, "S3")
plt.show()
```

There is one group of points per pair of scales, j2 and j3, and the orientations inside it. The
real and the imaginary parts have a panel each. A batch is drawn by its mean, with the standard
deviation of its elements as error bars; `batch=0` draws its first element instead. A coefficient
that does not exist has no place on the axis: it is never drawn as 0. When elements of the batch are
NaN, everywhere or at some points, the legend says it.

Reduced statistics have fewer points, and the axis names what is left, here the differences of
orientation:

```{code-cell} ipython3
both = {"target": target.reduce(iso=True), "synthesis": synthesis.reduce(iso=True)}
estel.plot.coefficients(both, "S4")
plt.show()
```

For a family with many coefficients, {py:meth}`~estel.STStatistics.select` some first: a scale
that it keeps has its original number on the axis.

```{code-cell} ipython3
both = {"target": target.select("S4", j1=[0], j2=[1]), "synthesis": synthesis.select("S4", j1=[0], j2=[1])}
estel.plot.coefficients(both, "S4")
plt.show()
```

## The power spectrum

With the default `norm="self"`, a spectrum is divided by itself, and is 1 in every bin. The
statistics to draw are those without normalisation, and without standardisation if the amplitude
matters:

```{code-cell} ipython3
raw = estel.STOperator(data, J=3, standardize=False)
both = {"target": raw.apply(data, norm="none"), "synthesis": raw.apply(fields, norm="none")}
estel.plot.spectrum(both)
plt.show()
```

On a tensor product the frequency of one block, the first by default, is along x, and there is one
panel per bin of the other. The low-pass bin of a block, at the frequency 0, is drawn apart, on the
left. Here an image in time, whose power falls with both frequencies:

```{code-cell} ipython3
g = np.fft.fftfreq(32)
r = np.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
r[0, 0, 0] = 1.0
cube = np.fft.ifftn(np.fft.fftn(rng.standard_normal((32, 32, 32))) / r).real
movie = estel.DataTensorProd(cube, [estel.Data2D, estel.Data1D], pbc=[True, True])
operator = estel.STOperatorTensorProd(movie, [2, 2], [1, 2], standardize=False)
estel.plot.spectrum(operator.apply(movie, norm="none"))
plt.show()
```

## The pre-filter of the 2D syntheses

A 2D synthesis has no power beyond 1/2 cycle per pixel, the circle
([M-SYN-NYQ](maths.md#53-nyquist-pre-filter--m-syn-nyq)). This figure says how much of a map lies
there, in the corners of the Fourier plane:

```{code-cell} ipython3
estel.plot.nyquist_filter(data)
plt.show()
```
