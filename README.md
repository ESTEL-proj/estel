# Figures of chunk 6 (LF52): masks through linear downsamplings, before and after

This branch holds figures and their script only. It is never merged.

From a clone of ESTEL:

```bash
git fetch origin main-05-relative-epsilon main-06-masks-linear figures/chunk-06
```

```bash
git show origin/figures/chunk-06:make_figures.py > /tmp/make_figures.py
```

```bash
uv run --with matplotlib python /tmp/make_figures.py
```

It writes `valid_pixels.png`, `errors.png` and `numbers.json`, the numbers drawn, beside the script.

Three more scripts print the other numbers that the pull request, the card and `docs/maths.md` quote.
They run with ESTEL of the branch `main-06-masks-linear`, each in about a minute or less:

- `study1d.py N OUT.json`: 1D, the threshold 0.5 against 0.33 at N pixels (256, 1024, 16384);
- `study2d.py smooth`: smooth 2D fields, before and after; `study2d.py product`: tensor products of
  one block against their geometry;
- `z1d.py`: the paired z of the consistency test, in 1D.
