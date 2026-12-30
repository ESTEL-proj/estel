# Differentiation contract

Summary of the reference, [§3.2 — Differentiation contract](../reference/03_numerical_rules.md#32-differentiation-contract). The reference is authoritative.

## Why second order ([§3.2.1](../reference/03_numerical_rules.md#321-why-second-order))

Synthesis needs only gradients. Downstream implicit differentiation (dθ\*/dφ = −[∂²L/∂θ²]⁻¹ ∂²L/∂θ∂φ) needs Hessian-vector products and mixed second derivatives, so ESTEL guarantees order two for its statistics. This changes no formula; it only forbids some shortcuts.

## Guarantees ([§3.2.2](../reference/03_numerical_rules.md#322-guarantees))

| Guarantee | PyTorch | JAX (experimental) | Test |
| --- | --- | --- | --- |
| VJP of `scattering`, `loss` | autograd | `jax.vjp` | `gradcheck`, `check_grads(order=1)` |
| JVP | `torch.func.jvp` | `jax.jvp` | `check_grads(modes=("fwd",))` |
| Second order | double backward, `torch.func` | `jax.jvp(jax.grad(...))` | `gradgradcheck`, `check_grads(order=2, modes=("fwd", "rev"))` |
| Implicit differentiation, end to end | | | small argmin problem vs finite differences |

All these tests run in float64 on small inputs. One more, in the full tier, compares the gradients of PyTorch and JAX with each other, in float64 and float32 (card W3; `tests/differentiation/test_jax.py`).

## Implementation rules ([§3.2.3](../reference/03_numerical_rules.md#323-implementation-rules))

1. **No `custom_vjp` in the Python engine** (it removes JAX forward mode). If a custom rule is needed, use `custom_jvp`.
2. **No in-place operations** in L1 and L2: they break double backward.
3. **Safe modulus, double `where`:** `m = |z|² > 0; r = sqrt(where(m, |z|², 1)); |z| = where(m, r, 0 · |z|²)`. A single `where` fixes the value but not the gradient (0 × NaN = NaN from the discarded branch). The branch `0 · |z|²` is 0 with zero derivatives wherever z is finite, and keeps a NaN z NaN, as `abs` does (a constant map, standardised, gives NaN statistics). Same care for the regularised division of the cross S1, `z / sqrt(|z| + ε)`, whose ε is relative to each map and vanishes with a null one: `p = |z| + ε > 0`, then `where(p, z / sqrt(where(p, |z| + ε, 1)), 0 · z)` (maths.md M-S1-EPS).
4. **Masks are weights**, never boolean indexing or `nanmean`.
5. **The reference follows the normalisation:** with `norm="self"` gradients flow through the reference; with `norm="ref"` it is a constant (maths.md OP-18).

## Engines ([§3.2.4](../reference/03_numerical_rules.md#324-engines-and-differentiation-order))

Every engine declares `diff_order`. The Python engine has order 2 on PyTorch and JAX. An order-1 engine (the Rust engine of step 2) raises an error pointing to `engine="python"` when asked for a JVP, a Hessian-vector product or a double backward.
