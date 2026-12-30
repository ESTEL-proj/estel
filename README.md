# Figures of chunk 12 (LF10, LF26): the spectrum of tensor products, and iso on them

Never merged. Shown by the pull request of `main-12-spectra-iso-products`.

- `spectrum.png`: the joint spectrum of a known process, estimated over true, bin by bin.
- `films.png`: `iso` on films of expanding rings, on the same films backwards, and turned in space.
- `numbers.json`: every number behind them (the slope f^-4 too), and the cost of the spectrum.
- `compute.py`: the numbers; `make_figures.py`: the figures.
- `exact_bias.py`: the expected spectrum of films open in time over the true one, without drawing a film,
  for longer and longer parent films (docs/maths.md, 3.13, "Bias"); its output is `exact_bias.txt`.

There is no "before": `main` raises an error for both. From a checkout of the branch, after
`uv sync --all-extras`:

    uv run --with matplotlib python make_figures.py --compute   # several minutes on a busy laptop
    uv run --with matplotlib python make_figures.py             # draws again from numbers.json

**The process of `spectrum.png`.** 64 Gaussian films (seeds 0 to 63) of 32 x 32 pixels and 32 steps, of
spectral density (1/64^2 + kx^2 + ky^2 + (w + kx)^2)^(-b/2), frequencies in cycles per pixel and per step:
an isotropic law in f^-b seen while it moves by one pixel per step along x. The open films are cut from
periodic ones twice as long along each open axis. The true value of a bin is the average of the density
over the window of the bin, written in `compute.py` from docs/maths.md, 3.13, without ESTEL, on the modes
of the film they are cut from. Missing pixels: 5 % at random, one mask (seed 5).

**The films of `films.png`.** 48 periodic films (seeds 0 to 47) of 24 x 24 pixels and 24 steps, 10 drops
each, at random places and times: a ring that expands by 0.8 pixel per step and fades in 6 steps.
J = (2, 2), default L, each film normalised by its own S2.
