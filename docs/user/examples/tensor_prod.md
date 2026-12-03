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

A 32 × 32 image that drifts by one pixel per step over 16 steps, with noise added at each step:

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np

import estel

rng = np.random.default_rng(3)
size, steps = 32, 16
image = rng.standard_normal((size, size))
movie = np.stack(
    [np.roll(image, step, axis=1) + 0.3 * rng.standard_normal((size, size)) for step in range(steps)],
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
one boundary condition per block:

```{code-cell} ipython3
data = estel.DataTensorProd(movie, [estel.Data2D, estel.Data1D], pbc=[True, True])
data.shape
```

## The statistics

{py:class}`~estel.STOperatorTensorProd` takes one `J` and one `L` per block. Its scales are
multi-indices: S1 has one scale axis per block, each with one more index than `J` for the
low-pass scale, then one orientation axis per block.

```{code-cell} ipython3
operator = estel.STOperatorTensorProd(data, J=[3, 3])
stats = operator.apply(data, norm="none")
{family: tuple(stats.full_grid(family).shape) for family in ["S1", "S2"]}
```

S1 over the scales of the image and of time, averaged over the orientations:

```{code-cell} ipython3
s1 = stats.full_grid("S1")[0, 0, 0].real.mean(axis=(-2, -1))

fig, ax = plt.subplots(figsize=(4, 3.2))
shown = ax.imshow(s1, cmap="viridis", origin="lower")
ax.set_xlabel("scale of time")
ax.set_ylabel("scale of the image")
fig.colorbar(shown)
plt.show()
```
