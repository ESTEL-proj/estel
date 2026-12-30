---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Diagnostics

`estel.diagnostics` says what an operator computes and what its filters see. Its functions read no
data, and return NumPy arrays and Python numbers. The code runs at every build of the
documentation, and the outputs shown are its outputs.

| Function | What it returns | On which operators |
| --- | --- | --- |
| {py:func}`~estel.diagnostics.describe` | the levels, the numbers of coefficients, their memory | every geometry, and statistics |
| {py:func}`~estel.diagnostics.frequency_response` | the Fourier transform of the filters | 1D and 2D data and their tensor products |
| {py:func}`~estel.diagnostics.aliasing` | the energy that a downsampling folds back | 1D and 2D data and their tensor products |

## What an operator computes

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np

import estel

estel.set_default_device("cpu")
data = estel.Data2D(np.random.default_rng(0).standard_normal((64, 64)), pbc=True)
operator = estel.STOperator(data, J=4, L=4)
estel.diagnostics.describe(operator)
```

The numbers of coefficients are those of the canonical set
([M-CANON](maths.md#116-canonical-coefficient-set--m-canon)), and `reals` sums to the length of
{py:meth}`~estel.STStatistics.to_vector`. `describe` takes statistics too, after `select` for
example. After `reduce` it counts what is stored, which is not what `to_vector` holds.

## The filters in Fourier space

A wavelet of scale j is one small kernel, applied to the map downsampled j times. Seen from full
resolution, it is that kernel cascaded through the downsamplings. On a 1D signal, the wavelets of
each scale and the low-pass filter:

```{code-cell} ipython3
signal = estel.Data1D(np.random.default_rng(0).standard_normal(256), pbc=True)
response = estel.diagnostics.frequency_response(estel.STOperator(signal, J=4), 512)
order = np.argsort(response["frequency"])
frequency = response["frequency"][order]

fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
for j, wavelet in enumerate(response["wavelets"][:, 0]):
    ax.plot(frequency, np.abs(wavelet[order]) ** 2, label=f"wavelet, j = {j}")
ax.plot(frequency, np.abs(response["lowpass"][order]) ** 2, "k--", label="low-pass, j = 4")
ax.set_xlabel("frequency (cycles per pixel)")
ax.set_ylabel("squared modulus of the response")
ax.legend(fontsize=8)
plt.show()
```

The wavelet is designed to respond to one sign of the frequency; cut to 5 taps, the kernel keeps a
small response to the other one, near the edge. The bumps of the coarser wavelets on that side are
mostly frequencies that the downsamplings before them fold back, because the smoothing that comes
first does not remove them entirely. ESTEL filters by correlation
([M-CONV](maths.md#m-conv--convolution-is-a-correlation)): the mode f of a map is multiplied by the
response at −f.

## What a downsampling folds back

For a field of flat spectrum, the fraction of the energy let through by the smoothing kernel that
one downsampling folds back:

```{code-cell} ipython3
estel.diagnostics.aliasing(operator, 256)
```
