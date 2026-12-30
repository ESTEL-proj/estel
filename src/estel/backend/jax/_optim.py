"""L-BFGS on JAX: ``optax.lbfgs`` with ``optax.scale_by_zoom_linesearch`` (reference, §10.3.3;
transfer document, Part II, §12.3; maths.md M-SYN-LBFGS; LF1).

optax gives one iteration, ``update``: the L-BFGS direction from the correction pairs it keeps,
then a zoom line search along it, which evaluates the loss and its gradient at each point it
tries. The driver runs it one iteration at a time, compiled once (``jax.jit``), so that it can
record the loss after each iteration, count the evaluations, stop, and hand back a state that
resumes the same run (synthesis checkpoints, transfer document, Part II, §12.9).

The settings of M-SYN-LBFGS that optax has are passed to it: the step size ``lr``
(``learning_rate``, the step the line search tries first) and ``history_size``
(``memory_size``). The line search is the one ``optax.lbfgs`` takes by default: at most
:data:`LINE_SEARCH_STEPS` evaluations, the first at a step of 1. The settings optax does not
have are the driver's, checked between iterations, in this order:

* the largest gradient component at the current iterate is at most ``tolerance_grad``;
* the last step, ``max |x_new - x|``, is at most ``tolerance_change``;
* the last change of loss is below ``tolerance_change``;
* the evaluations of the loss reach ``max_eval``;
* ``max_iter`` iterations are done.

A run stopped by one of the first three is converged. So is a run whose line search returns a
point where the loss is above the loss of the current iterate, or no step at all: that step is
not taken, the run stops at the current iterate, and the losses never increase. optax's line
search alone would take such a step, in two cases: when its 20 evaluations find no point of
sufficient decrease (a direction that is not a descent, a loss that the dtype no longer
resolves, a loss that is not finite along the direction), it steps to the last point it tried;
and its approximate decrease criterion accepts a point whose loss is above the current one by
up to 10⁻⁶ of it. The state of a converged run says so (``"converged"``), and a call that
resumes from it returns at once. A loss or a gradient that is not finite
at the starting point raises.

Each point is evaluated once: the loss and the gradient at the point a line search accepts are
kept in optax's state, where the next iteration reads them, and a resumed run reads them from
the state it is given, so its starting point is not evaluated again.

The state handed back is optax's state as NumPy arrays (``estel.backend._protocol.LbfgsState``),
each leaf under its own name (:data:`_LEAVES`), so that a caller can save it; a resumed run
rebuilds it on the device of its starting point, value for value. With JAX's 64-bit mode on,
optax keeps some scalars of a float32 run in float64 and counts in int64, and its trajectory
differs in the last digits from that of the mode off: a float32 run resumes in the mode it was
written in.

JAX traces ``fun`` when it compiles the iteration, and then no longer calls it. A new run
compiles; the compiled iteration is then kept for as long as ``fun`` lives, held weakly, for the
calls that resume that run, one per checkpoint, which compile nothing. So ``fun`` is read once
per run: what it reads besides ``x`` is fixed for the run and its resumed calls.

This is the optimizer's driver, not traced computation: it may read values to stop.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax  # type: ignore[import-untyped]

from .._protocol import LbfgsResult, LbfgsState

BACKEND = "jax"

LINE_SEARCH_STEPS = 20
"""The evaluations one line search may make: the default of ``optax.lbfgs`` (PyTorch's strong
Wolfe search stops after 25)."""

TESTED_OPTAX = "0.2.9"
"""The version of optax in ``uv.lock``, whose state :data:`_LEAVES` names: the version an error
advises when another optax keeps another state."""

# The leaves of the state of optax.lbfgs, in the order jax.tree_util flattens them: those of
# scale_by_lbfgs (the iteration count, the iterate and the gradient before the last step, the
# correction pairs and their weights), then those of scale_by_zoom_linesearch (the step it
# found, the loss and the gradient there, and what it reports).
_LEAVES = (
    "count",
    "params",
    "updates",
    "diff_params_memory",
    "diff_updates_memory",
    "weights_memory",
    "learning_rate",
    "value",
    "grad",
    "num_linesearch_steps",
    "decrease_error",
    "curvature_error",
)


class _Compiled(NamedTuple):
    """The solver of one loss and one pair of settings, and its two compiled functions."""

    solver: Any
    evaluate: Callable[[jax.Array], tuple[jax.Array, jax.Array]]
    """x ↦ the loss and its gradient at x."""
    step: Callable[[jax.Array, Any], tuple[jax.Array, Any, tuple[jax.Array, ...]]]
    """(x, state) ↦ the next iterate, its state, and what the driver reads to stop: the loss
    there, the largest gradient component, the largest step component, and the evaluations
    the line search made."""


# The compiled functions of the last run of each loss alive, by id(fun), then by
# (lr, history_size).
_COMPILED: dict[int, dict[tuple[float, int], _Compiled]] = {}


def lbfgs(
    fun: Callable[[jax.Array], jax.Array],
    x0: jax.Array,
    *,
    lr: float,
    max_iter: int,
    max_eval: int | None,
    history_size: int,
    tolerance_grad: float,
    tolerance_change: float,
    state: LbfgsState | None = None,
    checked: Callable[[Callable[..., Any]], Callable[..., jax.Array]],
) -> LbfgsResult:
    """``Backend.lbfgs`` on JAX; ``checked`` wraps ``fun`` into a function that checks its value
    is a real 0-d array."""
    # PyTorch's evaluation budget for max_iter iterations (its default max_eval).
    budget = max_iter * 5 // 4 if max_eval is None else max_eval
    if max_iter < 1 or history_size < 1 or budget < 1:
        raise ValueError(
            f"max_iter ({max_iter}), history_size ({history_size}) and max_eval ({budget}) must "
            "be at least 1."
        )
    if state is not None and (not isinstance(state, dict) or state.get("backend") != BACKEND):
        found = state.get("backend") if isinstance(state, dict) else type(state).__name__
        raise TypeError(
            f"state comes from {found!r}, not from a JAX L-BFGS run. Pass the state of a "
            "result of this backend's lbfgs, or None to start a new run."
        )
    empty = jnp.zeros((0,), dtype=x0.dtype, device=x0.device)
    if state is not None and state.get("converged"):
        # The run stopped on one of its tolerances: a single call would have stopped there.
        return LbfgsResult(x=x0, state=dict(state), losses=empty, n_evals=0, converged=True)

    solver, evaluate, step = _compiled(fun, checked, float(lr), history_size, state is None)
    # JAX compiles a function again when an argument changes its type or its placement. optax
    # starts what its line search reports as weakly typed scalars, placed on no device in
    # particular, and returns them strongly typed, on the device of x: the first iterate and
    # the first state take the types and the placement of those an iteration returns, so that
    # the iteration compiles once.
    x = jax.device_put(x0, x0.device)
    new_run = jax.tree_util.tree_map(lambda leaf: _on_device_of(x, leaf), solver.init(x))
    _check_leaves(new_run)
    used = 0
    if state is None:
        value, grad = evaluate(x)
        used = 1  # the evaluation at x0
        optax_state = (*new_run[:-1], new_run[-1]._replace(value=value, grad=grad))
    else:
        optax_state = _state_from_numpy(state, new_run, x)
    loss = float(optax_state[-1].value)
    grad_max = float(jnp.max(jnp.abs(optax_state[-1].grad)))
    if not (math.isfinite(loss) and math.isfinite(grad_max)):
        raise ValueError(
            f"at the starting point of L-BFGS the loss is {loss} and its largest derivative "
            f"{grad_max}, and one of them is not a finite number: the run cannot start there. "
            "Look for values so large that the loss overflows, in "
            "the start (init, in a synthesis) or in the target; or compute in float64 "
            '(estel.set_default_dtype("float64")).'
        )

    losses: list[jax.Array] = []
    converged = grad_max <= tolerance_grad
    for _ in range(0 if converged else max_iter):
        new_x, new_state, (new_value, new_grad_max, step_max, evals) = step(x, optax_state)
        used += int(evals)
        new_loss = float(new_value)
        if not new_loss <= loss or not float(step_max) > 0.0:
            # A loss above the current one, +∞ included, or NaN, or a step of 0 or NaN (0 times
            # a direction that is not finite): the step is not taken. A loss of -∞ is below the
            # current one: its step is taken.
            converged = True
            break
        change = abs(new_loss - loss)
        x, optax_state, loss = new_x, new_state, new_loss
        losses.append(new_value)
        if (
            float(new_grad_max) <= tolerance_grad
            or float(step_max) <= tolerance_change
            or change < tolerance_change
        ):
            converged = True
            break
        if used >= budget:
            break

    return LbfgsResult(
        x=x,
        state={**_state_to_numpy(optax_state), "converged": converged},
        losses=jnp.stack(losses).astype(x0.dtype) if losses else empty,
        n_evals=used,
        converged=converged,
    )


# ---------------------------------------------------------------------- the compiled iteration


def _compiled(
    fun: Callable[[jax.Array], jax.Array],
    checked: Callable[[Callable[..., Any]], Callable[..., jax.Array]],
    lr: float,
    history_size: int,
    new_run: bool,
) -> _Compiled:
    """The compiled functions of ``fun`` with these settings: built by a new run, which reads
    ``fun`` again, then read by the calls that resume it, for as long as ``fun`` lives. A
    ``fun`` that takes no weak reference is compiled at each call."""
    settings = (lr, history_size)
    try:
        alive = weakref.ref(fun)
    except TypeError:
        return _compile(lambda: fun, checked, lr, history_size)
    key = id(fun)
    if key not in _COMPILED:
        _COMPILED[key] = {}
        weakref.finalize(fun, _COMPILED.pop, key, None)
    if new_run or settings not in _COMPILED[key]:
        _COMPILED[key][settings] = _compile(alive, checked, lr, history_size)
    return _COMPILED[key][settings]


def _compile(
    alive: Callable[[], Callable[[jax.Array], jax.Array] | None],
    checked: Callable[[Callable[..., Any]], Callable[..., jax.Array]],
    lr: float,
    history_size: int,
) -> _Compiled:
    solver = optax.lbfgs(
        learning_rate=lr,
        memory_size=history_size,
        linesearch=optax.scale_by_zoom_linesearch(
            max_linesearch_steps=LINE_SEARCH_STEPS, initial_guess_strategy="one"
        ),
    )

    def loss(x: jax.Array) -> jax.Array:
        fun = alive()
        if fun is None:  # traced only inside lbfgs, which holds fun
            raise RuntimeError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                "The loss of an L-BFGS run on JAX was traced after it was deleted (_optim.py)."
            )
        return checked(fun)(x)

    def step(x: jax.Array, state: Any) -> tuple[jax.Array, Any, tuple[jax.Array, ...]]:
        def loss_in_dtype(point: jax.Array) -> jax.Array:
            # In JAX's 64-bit mode optax's line search computes its trial points in float64
            # whatever the dtype of x: the loss is computed at the point in the dtype of x,
            # the value the next iterate takes.
            return loss(point.astype(x.dtype))

        search = state[-1]
        updates, new_state = solver.update(
            search.grad, state, x, value=search.value, grad=search.grad, value_fn=loss_in_dtype
        )
        new_x = optax.apply_updates(x, updates)
        found = new_state[-1]
        read = (
            found.value,
            jnp.max(jnp.abs(found.grad)),
            jnp.max(jnp.abs(new_x - x)),
            found.info.num_linesearch_steps,
        )
        return new_x, new_state, read

    return _Compiled(solver, jax.jit(jax.value_and_grad(loss)), jax.jit(step))


# ---------------------------------------------------------------------- the state as NumPy


def _state_to_numpy(optax_state: Any) -> LbfgsState:
    """optax's state as a flat dict of NumPy arrays, one per leaf, under the names of
    :data:`_LEAVES`."""
    out: LbfgsState = {"backend": BACKEND}
    for name, leaf in zip(_LEAVES, jax.tree_util.tree_leaves(optax_state), strict=True):
        out[name] = np.array(leaf)
    return out


def _check_leaves(optax_state: Any) -> None:
    """Raise unless optax's state has the leaves :data:`_LEAVES` names: checked on the state of
    a new run, before anything is computed."""
    count = len(jax.tree_util.tree_leaves(optax_state))
    if count != len(_LEAVES):
        raise RuntimeError(
            f"optax {optax.__version__} keeps {count} arrays in the state of optax.lbfgs, "
            f"where ESTEL reads {len(_LEAVES)}: ESTEL does not support this version of optax "
            f"yet. Install optax {TESTED_OPTAX}, which it is tested with (pip install "
            f"'optax=={TESTED_OPTAX}'), and report it on the issue tracker of ESTEL."
        )


def _state_from_numpy(state: LbfgsState, like: Any, x0: jax.Array) -> Any:
    """The inverse of :func:`_state_to_numpy`, on the device of ``x0``: ``like`` is the state
    of a new run from ``x0`` with the same settings, whose structure, shapes and dtypes the
    arrays of ``state`` must have."""
    expected, structure = jax.tree_util.tree_flatten(like)
    leaves = []
    for name, new in zip(_LEAVES, expected, strict=True):
        stored = state.get(name)
        if not isinstance(stored, np.ndarray) or (stored.shape, stored.dtype) != (
            new.shape,
            new.dtype,
        ):
            what = (
                f"shape {stored.shape} and dtype {stored.dtype}"
                if isinstance(stored, np.ndarray)
                else "no array"
            )
            raise ValueError(
                f"state holds {what} for {name!r}, where a run from this x0 with "
                f"history_size={int(expected[3].shape[0])} keeps shape {new.shape} and dtype "
                f"{new.dtype}. Resume with the x of the result the state comes from, with the "
                "history_size and the dtype of its run, and with JAX's 64-bit mode as it was in "
                "that run (optax keeps other dtypes for a float32 run when it is on); or pass "
                "None to start a new run."
            )
        leaves.append(_on_device_of(x0, stored))
    return jax.tree_util.tree_unflatten(structure, leaves)


def _on_device_of(x: jax.Array, leaf: Any) -> jax.Array:
    """``leaf`` as an array of its own dtype, strongly typed, placed on the device of ``x``."""
    placed: jax.Array = jax.device_put(jnp.asarray(leaf, dtype=leaf.dtype), x.device)
    return placed
