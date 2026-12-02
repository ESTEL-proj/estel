# Functional, JAX-ready style

Summary of the reference, [§3.1 — Functional, JAX-ready style](../reference/03_numerical_rules.md#31-functional-jax-ready-style). The reference is authoritative.

These rules apply to L1 and L2 from the first commit of step 1. From phase P1, ESTEL also has an experimental JAX backend for L0, in `src/estel/backend/jax/`, which passes the same conformance suite as PyTorch, and CI runs the whole test suite on both backends, in parallel jobs, on every merge to `main`, nightly and on a PR labelled `full-ci`; other PRs run the JAX smoke subset (reference, §5.4). Any PyTorch idiom that settles into L1 or L2 therefore fails at once. JAX is opt-in and experimental in 1.0.0 (§2.2.5).

## Rules

1. **Functional code only.** Build per-level results in Python lists, then `concat` or `stack`. No preallocation filled by index, no `out=`, no `inplace=`, in the NumPy code that builds the plan as well.
2. **Static shapes.** Index sets, crop widths, stencils, bins and mean denominators live in the `STPlan`, built in NumPy and passed as a static argument.
3. **No decisions on array values in traced code.** No `if x.isnan().any()`, `.item()`, `float(x)`, `print(x)`. NaN detection and estimator selection happen at construction; their masks and maps are static plan data.
4. **Large constants are arguments**, not closures: kernels, masks and stencils are passed in `arrays`.
5. **Explicit randomness.** Every random function takes a key or a seed (`make_key(seed)`).
6. **Complex convolutions are real convolutions**: real arithmetic, kernels stored as real pairs; the rule does not fix the number of calls.
7. **float32 by default, float64 on request.** No hard-coded float64 constant, no silent dtype change; plan arrays are cast to the operator's dtype at construction; tests run in both dtypes.
8. **Short Python loops.** JAX unrolls them. Loops run over scales and levels, never over coefficients. A reorganisation of the loop that makes the computation faster or lighter is accepted if every value stays within the tolerances of the reference values and the benchmark shows its gain; one that changes values is a change of the statistics, under golden rule 1 of `AGENTS.md` and §7.1 of the reference (reference, §3.1, rule 8).
9. **Data and statistics are pytrees** (arrays as leaves, metadata static).

## The scattering loop without in-place updates ([§3.1.1](../reference/03_numerical_rules.md#311-the-scattering-loop-without-in-place-updates))

```python
# STL: preallocate, then write in place  — do not do this
S4 = torch.full((Nb, Nc, Nc, J, J, J, L, L, L), nan)
for j3 in range(J): ...
    S4[:, :, :, j1, j2, j3] = cov(U[j1, j3], U[j2, j3])

# ESTEL: compute, collect, assemble
values = [cov_sum_valid(u[j1, j3], u[j2, j3], weights[j3]) / count[j3]
          for (j1, j2, j3) in plan.s4_triples]     # static list, built in NumPy
s4 = xp.stack(values, axis=-1)
x_coarse = geometry.downsample(x, level)           # new object; x untouched
```

- Every step returns a value; data objects are never modified (`with_array`).
- The values of the loop go to the compact buffer once, at the end, by a static gather built with the plan ([storage.md](storage.md)); full-grid views are built on demand with `scatter_to_grid`, outside the computation.
- **Missing data are weights:** means are `sum(w * x) / sum(w)` with `w` in {0, 1}, never `x[mask]` or `nanmean`; the denominators come from the plan.

See also [differentiation.md](differentiation.md): the same rules keep second-order derivatives correct in PyTorch.
