# Code structure

How the code of ESTEL is organised, for users who want to know what happens behind
{py:class}`~estel.STOperator` and for contributors. The diagram below is drawn from the code at
every build of the documentation: when a class is added, moved or renamed, it follows.

## The classes, by family and geometry

```{estel-structure}
```

Each row is a family of classes, in the order of the computation; each column a geometry. A
class sits in the column its name gives, and a line joins it to the class of its family it
derives from: the classes follow a tree of geometries, from the classes that hold for every
geometry to those of a single domain, of Cartesian grids, then 1D, 2D, HEALPix and tensor
products ([§2.3](reference/02_architecture.md) of the reference). Under the name of a row are the
families its code uses. The highlighted classes are public: they link to the
[API reference](api.md). The others are internal, and link to their code on GitHub; hover over a
class to read its description.

## From data to statistics

- **Data.** A {py:class}`~estel.Data` object holds a field with its geometry: the array, its
  boundary conditions and its mask. {py:class}`~estel.Data1D` and {py:class}`~estel.Data2D` are
  Cartesian grids, {py:class}`~estel.DataHealpix` the sphere, {py:class}`~estel.DataTensorProd` a
  product of Cartesian blocks.
- **Wavelets.** For each geometry, a wavelet plan computes, in NumPy, everything that depends
  only on the shape, the boundary conditions and the mask: the scales, the borders, the weights of
  the means, the HEALPix tables. The wavelet filters are the arrays of the wavelets on the
  backend.
- **The scattering operator.** {py:class}`~estel.STOperator` builds, once, the static plan of the
  computation, {py:class}`~estel.STPlan`, from the wavelet plan, and its filters,
  {py:class}`~estel.STFilters`. {py:meth}`~estel.STOperator.apply` then runs the scattering loop on
  any data of the same geometry: convolutions, moduli and means, scale by scale.
- **The statistics.** The loop returns an {py:class}`~estel.STStatistics`, which stores every
  coefficient once, in a compact layout, and gives the families as full grids
  ({py:meth}`~estel.STStatistics.full_grid`), reductions and flat vectors.
- **The synthesis.** {py:func}`~estel.synthesize_from_maps` and
  {py:func}`~estel.synthesize_from_stats` optimise a field until its statistics match a target,
  and return a {py:class}`~estel.SynthesisResult`.

## The layers

Underneath, the code is in layers, and a layer imports only those below it
([§2.1](reference/02_architecture.md#21-layers) of the reference):

| Layer | Where | What |
| --- | --- | --- |
| Public API | `estel` | the names of the [API reference](api.md) |
| Engines | `estel.engines` | the engines that run the loop: the Python engine in 1.0.0 |
| L2, the skeleton | `estel.scattering`, `estel.statistics`, `estel.synthesis`, `estel.spectra`, `estel.functional` | the scattering loop, the statistics, the synthesis, the spectra |
| L1, the geometry | `estel.data`, `estel.wavelets` | data, masks, wavelets and their static plans |
| L0, the primitives | `estel.backend` | the operations on arrays, for PyTorch and the experimental JAX backend |

Only L0 imports PyTorch or JAX, so the rest of the code runs unchanged on either backend.
