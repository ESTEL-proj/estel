# Figure of chunk 5 (LF28): the cross-channel S1 when a field changes units

This branch holds a figure and its script only. It is never merged.

From a clone of ESTEL:

```bash
git fetch origin main-05-relative-epsilon figures/chunk-05
```

```bash
git show origin/figures/chunk-05:make_figure.py > /tmp/make_figure.py
```

```bash
uv run --with matplotlib python /tmp/make_figure.py
```

It writes `cross_s1_units.png` and `cross_s1_units.json`, the numbers drawn, beside the script.
