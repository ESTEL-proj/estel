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
