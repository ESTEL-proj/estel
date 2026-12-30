# Figure of chunk 8: syntheses on PyTorch and on JAX

Never merged. `chunk08_losses.py` makes `chunk08_losses.png` and `chunk08_losses.md`, from a checkout
of ESTEL that holds the chunk (branch `main-08-syntheses-jax`); its docstring says what is measured:

```bash
uv run --with matplotlib python chunk08_losses.py
```

The JSON files are the runs of the figure, the `common-*.npz` those from the same starts on both backends: Apple M1 Pro, 30 December 2026, macOS, Python 3.12.16, PyTorch
2.15.0, JAX 0.12.0.1, optax 0.2.9. The machine was loaded by other sessions: the times are CPU times on
one thread, not wall times.
