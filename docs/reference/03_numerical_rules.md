<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## 3. Numerical coding rules

### 3.1 Functional, JAX-ready style

These rules apply to L1 and L2. ESTEL has an experimental JAX backend for L0, in `src/estel/backend/jax/`, which passes the same conformance suite as PyTorch, and CI runs the whole test suite on both backends, in parallel jobs: on every merge to `main`, nightly, and on PRs labelled `full-ci`; other PRs run the JAX smoke subset of §5.4. Any PyTorch idiom that settles into L1 or L2 therefore fails at once. JAX is opt-in and experimental in 1.0.0 (§2.2.5). The rules are copied into `docs/agents/jax_rules.md`.

1. **Functional code only.** Build per-level results in Python lists (§3.1.1), then `concat` or `stack` them. No preallocation filled by index, no `out=`, no `inplace=`. This applies to the NumPy code that builds the static plan as well, though it runs once, at construction: one rule, checked everywhere in L1 and L2 (§2.4).
2. **Static shapes.** Everything shape-related — index sets, crop widths, stencils, bins — lives in the `STPlan`, built in NumPy and passed as a static argument.
3. **No decisions on array values inside traced code.** No `if x.isnan().any()`, no `.item()`, no `float(x)`, no `print(x)`. NaN detection and estimator selection happen when the `Data` object or the operator is constructed; the masks and reweighting maps they produce are then static data of the plan (§2.3).
4. **Large constants are arguments, not closures.** Kernels, masks and stencils are passed as arrays to the computation (`filters` in `scattering(data, plan, filters)`), so they are not baked into the compiled program. Baking small kernels in as compiled constants was tried before 1.0.0 and brought no gain (transfer document, Part III, §19.14).
5. **Explicit randomness.** Every random function takes a key or a seed (`make_key(seed)`).
6. **Complex convolutions are real convolutions.** The arithmetic stays real and kernels are stored as real pairs; the rule does not fix the number of calls. A complex kernel on a real map is one real call, the real and imaginary parts of the kernel stacked; on the complex intermediate map of a tensor product (maths M-W1-TENSORPROD), four real calls. Complex-to-complex convolutions were tried before 1.0.0 and gained less (transfer document, Part II, §15.2, T3.5; Part III, §19.14).
7. **float32 by default, float64 on request.** Every computation must run in float32, the default, as well as in float64: no hard-coded float64 constant, no silent change of dtype; kernels, masks and plan arrays are cast to the operator's dtype when it is built, and the tests run in both. `set_default_dtype("float64")` enables float64 on every backend; on JAX it switches on `jax_enable_x64`, and raises an error if JAX already ran in float32 in that process.
8. **Short Python loops, for JAX.** JAX unrolls Python loops when it traces the code, so their length drives compile time. The benchmark measures compile time. 1.0.0 sets no budget for it; card LF62 adds one in step 2a, in `bench/thresholds.toml` ([§6.3](06_ci.md#63-benchmarks)). The loops run over scales and levels, never over coefficients. The structure of the scattering loop limits memory and avoids recomputation, especially for tensor products. A reorganisation of the loop that makes the computation faster or lighter is accepted if every value stays within the tolerances of the reference values (§5.2) and the benchmark shows its gain (§6.3). A reorganisation that changes values is a change of the statistics: it follows golden rule 1 of `AGENTS.md` and §7.1.
9. **Data and statistics are pytrees.** `Data` and `STStatistics` are registered as pytrees (arrays as leaves, metadata static), so that `jax.vmap` and `jax.jit` accept them.

#### 3.1.1 The scattering loop without in-place updates

Preallocating a tensor and then writing into it is excluded: JAX forbids it, because its arrays are immutable, and in PyTorch it breaks second-order differentiation. ESTEL writes the loop so that every step *returns* a value instead of modifying one: compute, collect, assemble.

```python
# compute, collect, assemble
values = [cov_sum_valid(u[j1, j3], u[j2, j3], weights[j3]) / count[j3]
          for (j1, j2, j3) in plan.s4_triples]     # static list, built in NumPy
s4 = xp.stack(values, axis=-1)                     # one array, no write
x_coarse = geometry.downsample(x, level)           # a new object; x is untouched
```

- **Every step returns a value.** Results are collected in Python lists and stacked once. The loops run over the static index sets of the plan — scales and levels, a few dozen iterations — so JAX unrolls them when it traces the code.
- **Data objects are never modified.** Downsampling and filtering return new objects (`with_array`). This does not keep old arrays alive: once nothing refers to them, their memory is freed; under `jax.jit` the compiler reuses buffers itself; and when gradients are needed, autograd keeps the intermediate arrays in either style. Peak memory is measured on the benchmark cases (§6.3).
- **The statistics are gathered once, at the end, into the compact buffer.** One static gather, whose indices are built in NumPy with the plan, places the stacked values of the loop in the compact layout: every coefficient of the plan and only those, with no NaN ([§10.5](10_later_developments.md#105-the-compact-layout)). No full-grid tensor is built in the computation. The full-grid view, with NaN where no coefficient exists, is built on demand for `full_grid` by one out-of-place primitive, `scatter_to_grid(values, index, shape, fill)` (transfer document, Part II, §12.3; [§10.5.5](10_later_developments.md#1055-full-grid-views)).
- **Missing data are weights.** Means are computed as `sum(w * x) / sum(w)` with w equal to 0 or 1, never as `x[mask]` or `nanmean`, so that every shape stays fixed. The denominators `sum(w)` depend only on the static masks, so they are computed once, in the plan.

The cost is negligible. Under `jax.jit`, the compiler reuses memory itself; in PyTorch, stacking costs one copy at the end, small beside the convolutions. The second-layer means are computed by contraction, in the Gram form ([§10.5.3](10_later_developments.md#1053-level-wise-gram-products)), instead of building the full product first, which lowers the memory peak further.

This style is required in L1 and L2, and the JAX backend runs it: it is also what keeps second-order derivatives correct in PyTorch, and what makes results independent of the order of calls.

### 3.2 Differentiation contract

#### 3.2.1 Why second order

Most uses of ESTEL need only gradients. A synthesis adjusts a field until its statistics match a target, and needs the derivative of a loss with respect to the field: first order.

Downstream repositories go further. In component separation, for example, one solves an optimisation problem — find the maps that best explain the observations — and then wants to know how that solution moves when a parameter changes: a noise level, a foreground model, a prior. Solving again for every parameter value is too costly. The implicit function theorem gives the answer from the solution itself. For θ\*(φ) = argmin over θ of L(θ, φ):

```latex
\frac{d\theta^*}{d\phi} = -\left[\frac{\partial^2 L}{\partial\theta^2}\right]^{-1} \frac{\partial^2 L}{\partial\theta\,\partial\phi}
```

Computing this requires products of the Hessian — the matrix of second derivatives — with vectors, and mixed second derivatives. ESTEL therefore guarantees derivatives of order two of its statistics. This changes nothing in the formulas; it only forbids a few implementation shortcuts (§3.2.3).

#### 3.2.2 Guarantees

| Guarantee | PyTorch | JAX (experimental in 1.0.0; stable with LF1) | Test |
| --- | --- | --- | --- |
| VJP (reverse mode) of `scattering`, `loss` | autograd | `jax.vjp` | `gradcheck`, `check_grads(order=1)` |
| JVP (forward mode) | `torch.func.jvp` | `jax.jvp` | `check_grads(modes=("fwd",))` |
| Second order (Hessian-vector products, mixed derivatives) | double backward (`create_graph=True`), `torch.func` | `jax.jvp(jax.grad(...))` | `gradgradcheck`, `check_grads(order=2, modes=("fwd", "rev"))` |
| Implicit differentiation, end to end |  |  | a small argmin problem; implicit gradient vs finite differences |

All these tests run in **float64** on small inputs, one reason the float64 path stays; the gradients of PyTorch and JAX are also compared with each other, in float64 and float32 (card W3; §5.2).

#### 3.2.3 Implementation rules

1. **No `custom_vjp` in the Python engine.** It removes forward mode in JAX. If a custom rule is ever needed there, use `custom_jvp`, which JAX transposes for reverse mode. Engines are the one sanctioned exception (§3.2.4).
2. **No in-place operations in PyTorch** inside L1 and L2: they break double backward. The §2.4 check covers this.
3. **Safe modulus.** |z| has an infinite second derivative at z = 0, and exact zeros do occur (zero-filled masked pixels, padding). The rule is `r = sqrt(where(m, |z|², 1)); |z| = where(m, r, 0 · |z|²)` with `m = |z|² > 0`, the *double-where* pattern, which keeps NaN out of the gradients of the branch not taken. The branch `0 · |z|²` is 0, with zero first and second derivatives, wherever z is finite, and NaN where z is NaN, as `abs`: a NaN input is not turned into 0 (transfer document, Part II, §15.2, T2.19). Values are unchanged, so reference values are unaffected. The same care applies to the regularised division `z / sqrt(|z| + ε)` of the cross S1 terms, whose ε is relative to each map, 1e-8 times its mean modulus, and vanishes with a null one (LF28; `docs/maths.md`, M-S1-EPS): with `p = |z| + ε > 0`, it is `where(p, z / sqrt(where(p, |z| + ε, 1)), 0 · z)`.
4. **Masks are weights**, never boolean indexing or `nanmean`, for the same reason.
5. **The reference follows the normalisation** (`docs/maths.md`, OP-18): with `norm="self"` the reference is part of the computation and gradients flow through it; with `norm="ref"` it is a constant, through which no gradient flows.

*Technical note on rule 3 — why a single `where` is not enough:* `where(cond, a, b)` evaluates both branches on the whole array and only then selects element by element, and automatic differentiation propagates through both, multiplying the derivative of the discarded branch by 0. A branch that is singular where it is discarded — `sqrt` or `abs` at 0 — therefore still injects 0 × NaN = NaN into the gradient. `where(m, abs(z), 0)` fixes the value but not the gradient; the inner `where` makes the input of `sqrt` safe everywhere, so that every branch has finite derivatives on the whole array.

#### 3.2.4 Engines and differentiation order

- **Every engine declares a differentiation order** (`diff_order`). The Python engine has order 2, on PyTorch and on JAX.
- **Order-1 engines serve synthesis and first-order losses.** The Rust engine has hand-written VJPs that are not themselves differentiable, so it declares order 1. A request for a JVP, a Hessian-vector product or a double backward then raises an error pointing to `engine="python"`.
- **Wrapping.** At order 1, an engine is wrapped with `jax.custom_vjp` or a `torch.autograd.Function` marked `once_differentiable`. At order 2, it provides a JVP and a differentiable VJP, so both modes compose.
- **Roadmap.** Second order is guaranteed for the Python engine, on PyTorch and JAX. For the Rust engine it is written by hand later (LF15, [§10.4.2](10_later_developments.md#1042-integration-rules)). Until then, implicit differentiation goes through the Python engine. Whether `engine="auto"` should route second-order requests to the Python engine automatically is decided with the Rust engine ([§10.1](10_later_developments.md#101-the-register-of-later-features), LF3).
