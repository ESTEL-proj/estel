---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# The HEALPix sphere

The statistics of a field on the sphere, in the HEALPix pixelisation, with missing pixels, then
a synthesis on the full sky. The code runs at every build of the documentation.

## A field on the sphere

HEALPix divides the sphere into 12 base pixels, each divided into 4 at every depth: at depth 4,
12 × 4⁴ = 3072 pixels. ESTEL takes the NESTED ordering, in which the pixels of a base pixel are
consecutive and pixel `p` at one depth is inside pixel `p // 4` at the depth above. That gives a
field with structure at every scale, without any coordinate: a noise drawn at each depth, spread
to the pixels it contains.

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

import estel

estel.set_default_device("cpu")  # the figures read the arrays with NumPy, on the CPU
rng = np.random.default_rng(2)
depth = 4
npix = 12 * 4**depth
pixels = np.arange(npix)
sky = np.zeros(npix)
for level in range(depth + 1):
    noise = rng.standard_normal(12 * 4**level)
    sky += 0.7 ** (depth - level) * noise[pixels // 4 ** (depth - level)]
npix
```

{py:class}`~estel.DataHealpix` infers the depth from the number of pixels of a full sky. Its mask
marks the missing pixels: here the whole base pixel 5, a twelfth of the sky.

```{code-cell} ipython3
missing = (pixels // 4**depth) == 5
data = estel.DataHealpix(sky, missing)
operator = estel.STOperator(data, J=3)
stats = operator.apply(data, norm="none")
{family: tuple(stats.full_grid(family).shape) for family in ["S1", "S2", "S3"]}
```

On the sphere the wavelets have `L = 4` orientations by default, as in 2D: here they are gauges,
the directions of the wavelet at each pixel. The operator computes the same families, with one
more index than `J` on each scale axis: the last scale is the low-pass filter, a Gaussian
smoothing of the coarsest level, with a single orientation, so the grid holds NaN at the others.
The power spectrum of HEALPix data is not in ESTEL 1.0.0.

## A synthesis on the full sky

{py:func}`~estel.synthesize_from_maps` takes a full-sky target, without missing pixels, and
synthesises a field with its statistics. A short run, of 20 iterations of L-BFGS:

```{code-cell} ipython3
target = estel.DataHealpix(sky)
result = estel.synthesize_from_maps(target, max_iter=20, st_kwargs={"J": 3})

fig, ax = plt.subplots(figsize=(5, 2.6))
ax.semilogy(np.asarray(result.losses), "o-")
ax.set_xlabel("iteration")
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.set_ylabel("loss")
plt.show()
```

The S1 of the synthesised field against that of the target, without standardisation or
normalisation, averaged over the orientations that exist; the last scale is the low-pass filter:

```{code-cell} ipython3
raw = estel.STOperator(target, J=3, standardize=False)
synthesised = estel.DataHealpix(np.asarray(result.field).reshape(npix))


def s1_of(field):
    s1 = raw.apply(field, norm="none").full_grid("S1")[0, 0, 0].real
    return np.nanmean(np.asarray(s1), axis=-1)


target_s1, synthesis_s1 = s1_of(target), s1_of(synthesised)

fig, ax = plt.subplots(figsize=(5, 2.6))
ax.plot(target_s1, "o-", label="target")
ax.plot(synthesis_s1, "s--", label="synthesis")
ax.set_xlabel("scale j")
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.set_ylabel("S1, mean over orientations")
ax.legend()
plt.show()
```
