# Figure of chunk 8: syntheses on PyTorch and on JAX

Never merged. `chunk08_losses.py` makes `chunk08_losses.png` and `chunk08_losses.md`, from a checkout
of ESTEL that holds the chunk (branch `main-08-syntheses-jax`); its docstring says what is measured:

```bash
uv run --with matplotlib python chunk08_losses.py
```

`run_parts.py` runs the same parts three at a time, without the plot.

The JSON files are the runs of the figure, the `common-*.npz` those from the same starts on both backends:
measured on the merge of chunk 7 into chunk 8 (`STATISTICS_REFERENCE` 5: the loss holds chunks 4 to 7), on
an Apple M1 Pro, 30 December 2026, macOS, Python 3.12.16, PyTorch 2.15.0, JAX 0.12.0.1, optax 0.2.9. The
machine was shared with other sessions: the times are CPU times on one thread, not wall times. The commit
before this one holds the same runs with the loss of `main` before chunks 4 to 7 (c78975e).
