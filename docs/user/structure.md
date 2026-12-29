# Code structure

How the code of ESTEL is organised, for users who want to know what happens behind
{py:class}`~estel.STOperator` and for contributors. The diagram below is drawn from the code at
every build of the documentation: a class added to a family, moved to another geometry or
renamed appears where it belongs. A new family, or a family whose first class is renamed, is
given by hand in the list of the extension that draws it, `docs/user/_ext/estel_structure.py`.

## The classes, by family and geometry

```{estel-structure}
```

Each row is a family of classes, in the order of the computation; each column a geometry. A
class sits in the column its name gives, and a line joins it to the class of its family it
derives from: the classes follow a tree of geometries, from the classes that hold for every
geometry to those of a single domain, of Cartesian grids, then 1D, 2D, HEALPix and tensor products
([§2.3.1](reference/02_architecture.md#231-geometries-and-the-hierarchy-of-classes) of the
reference). {py:class}`~estel.Data` and {py:class}`~estel.STOperator` are the two exceptions the
reference names: each is both the class of every geometry and the class of a single domain, so
they sit under "All geometries". The spectrum, on 1D and 2D data and their tensor products, has its own classes.

Under the name of a row are the families its code uses: those whose classes are named in the code
of its classes, of their bases, and of the functions of their modules, the scattering loop for
the operator. The highlighted classes are public, and link to the [API reference](api.md); the
others are internal, and link to their code on GitHub. Hover over a class to read its
description.

## From data to statistics

- **Data.** A {py:class}`~estel.Data` object holds a field with its geometry: the array, its
  boundary conditions and its mask. {py:class}`~estel.Data1D` and {py:class}`~estel.Data2D` are
  Cartesian grids, {py:class}`~estel.DataHealpix` the sphere, {py:class}`~estel.DataTensorProd` a
  product of Cartesian blocks.
- **Wavelets.** For each geometry, a wavelet plan computes, in NumPy, everything that depends
  only on the shape, the boundary conditions and the mask: the scales, the borders, the weights of
  the means, the HEALPix tables. The wavelet filters are the arrays of the wavelets on the
  backend. The wavelet operator applies the wavelet transform with them; the scattering loop
  builds one.
- **The scattering operator.** {py:class}`~estel.STOperator` builds, once, the static plan of the
  computation, {py:class}`~estel.STPlan`, from the wavelet plan, and its filters,
  {py:class}`~estel.STFilters`, with those of the spectrum on Cartesian data and their tensor products.
  {py:meth}`~estel.STOperator.apply` then runs the scattering loop on data of the same shape,
  boundary conditions and mask: convolutions, moduli and means, scale by scale.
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
| Files | `estel.io` | the files of saved statistics, used by L2 |
| L1, the geometry | `estel.data`, `estel.wavelets` | data, masks, wavelets and their static plans |
| L0, the primitives | `estel.backend` | the operations on arrays, for PyTorch and the experimental JAX backend |

Only L0 imports PyTorch or JAX, so the rest of the code runs unchanged on either backend.
