---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Tensor products

A field whose axes belong to different geometries: here an image that moves in time, a 2D block
and a 1D block. The code runs at every build of the documentation.

## An image in time

A smooth 32 × 32 image that drifts by 2 pixels per step over 16 steps, with noise added at each
step. After 16 steps it has moved by its own width, so the sequence is periodic in time as in
space:

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np

import estel

estel.set_default_device("cpu")  # the figures read the arrays with NumPy, on the CPU
rng = np.random.default_rng(3)
size, steps = 32, 16
k = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None, :])
k[0, 0] = 1.0
image = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((size, size))) / k**1.5, s=(size, size))
image = (image - image.mean()) / image.std()
movie = np.stack(
    [np.roll(image, 2 * step, axis=1) + 0.2 * rng.standard_normal((size, size)) for step in range(steps)],
    axis=-1,
)

fig, axes = plt.subplots(1, 4, figsize=(10, 2.6))
for ax, step in zip(axes, [0, 5, 10, 15]):
    ax.imshow(movie[:, :, step], cmap="viridis")
    ax.set_title(f"step {step}")
    ax.set_axis_off()
plt.show()
```

{py:class}`~estel.DataTensorProd` takes the array with its blocks, in the order of the axes, and
one boundary condition per block. Missing values go in `mask`, a boolean array of the spatial
shape or a list with one entry per block, read as their union, for example `mask=[land, None]`
for a land mask shared by every time step; a mask may vary along every block, a storm in space
and time. The masks of a tensor product go down the scales by another rule than those of
{py:class}`~estel.Data1D` and {py:class}`~estel.Data2D`, so with missing values a tensor product
of a single block does not give the statistics of its 1D or 2D data from scale 2 on: with 5 % of
scattered pixels missing, S2 differs by 1 to 12 %, and by far more under gaps, tens of percent at
the coarse scales. This movie has no missing value:

```{code-cell} ipython3
data = estel.DataTensorProd(movie, [estel.Data2D, estel.Data1D], pbc=[True, True])
data.shape
```

## The statistics

{py:class}`~estel.STOperatorTensorProd` takes one `J` and one `L` per block, here the defaults
`L = 4` for the image and `L = 2` for time. Its scales are multi-indices: S1 to S4 have one
scale axis per block and per filter, each with one more index than `J` for the low-pass scale,
then one orientation axis per block and per filter. The low-pass scale has a single
orientation, so the grid holds NaN at the others.

```{code-cell} ipython3
operator = estel.STOperatorTensorProd(data, J=[3, 3])
stats = operator.apply(data, norm="none")
{family: tuple(stats.full_grid(family).shape) for family in ["S1", "S2", "S3", "S4"]}
```

S1 over the scales of the image and of time, averaged over the orientations that exist; the last
index of each axis is its low-pass scale:

```{code-cell} ipython3
s1 = np.nanmean(np.asarray(stats.full_grid("S1")[0, 0, 0].real), axis=(-2, -1))

fig, ax = plt.subplots(figsize=(4, 3.2))
shown = ax.imshow(s1, cmap="viridis", origin="lower")
ax.set_xticks(range(s1.shape[1]))
ax.set_yticks(range(s1.shape[0]))
ax.set_xlabel("scale of time")
ax.set_ylabel("scale of the image")
fig.colorbar(shown)
plt.show()
```
