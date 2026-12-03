{.estel-home}
# ESTEL

% The hero stands in for the title above: the full logo, inlined, from the master
% assets/logo/estel-logo-light.svg (see the comment in _static/estel-hero.svg).

```{raw} html
:file: _static/estel-hero.svg
:class: estel-hero
```

% The presentation, the status, the install line and the first computation are the README's,
% between its two markers, so that the two pages say the same: change them in README.md.

```{include} ../../README.md
:start-after: <!-- shared with the documentation: begin -->
:end-before: <!-- shared with the documentation: end -->
```

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Install
:link: install
:link-type: doc

Install ESTEL and PyTorch.
:::

:::{grid-item-card} Quickstart
:link: quickstart
:link-type: doc

Statistics of a 2D field, and a synthesis.
:::

:::{grid-item-card} Examples
:link: examples/index
:link-type: doc

One page per geometry: 1D, 2D with missing pixels, HEALPix, tensor products.
:::

:::{grid-item-card} Mathematics
:link: maths
:link-type: doc

The definitions behind every statistic.
:::

:::{grid-item-card} API reference
:link: api
:link-type: doc

Every public name.
:::

:::{grid-item-card} Reference
:link: reference/index
:link-type: doc

How ESTEL is built, and the rules every change follows.
:::

:::{grid-item-card} Code structure
:link: structure
:link-type: doc

The classes by family and geometry, drawn from the code.
:::

:::{grid-item-card} GPUs
:link: gpu
:link-type: doc

The device, the precision, TF32 and performance.
:::

:::{grid-item-card} Performance
:link: performance
:link-type: doc

The current performance, and the report of each optimisation.
:::

:::{grid-item-card} Roadmap
:link: roadmap
:link-type: doc

What comes after 1.0.0: the register of later features.
:::

:::{grid-item-card} Changelog
:link: changelog
:link-type: doc

The release notes.
:::

:::{grid-item-card} Contributing
:link: contributing
:link-type: doc

How changes to ESTEL are made.
:::
::::

```{toctree}
:hidden:

install
guide
maths
api
Reference <reference/index>
performance
roadmap
changelog
contributing
```
