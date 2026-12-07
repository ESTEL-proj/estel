"""The L0 contract: every primitive a backend provides (reference, §2.2.1; transfer document, Part
II, §12.3).

This file is the contract of the primitive layer. Each backend (``torch/``, and ``jax/`` as an
experimental backend from P1) implements :class:`Backend`, and the conformance suite of
``tests/backend/`` checks every implementation against NumPy float64. L1 and L2 reach a backend
only through this protocol, never by importing ``torch`` or ``jax``.

Every primitive documents, in this order:

* **Shapes:** input and output shapes;
* **Dtypes:** accepted dtypes and the dtype of the result;
* **Values:** what is computed; where values matter for the statistics, the entry of
  ``docs/maths.md`` it implements (``M-...``);
* **Gradients:** what is differentiable, and to which order;
* **Edge cases:** what is rejected, with which error, and what is not checked.

General rules, which every primitive follows unless its docstring says otherwise:

* **Pure and out of place.** No primitive modifies its inputs; outputs never share mutable
  state with them. Nothing here keeps state between calls, except
  :meth:`Backend.register_pytree`, which adds to the process-wide pytree registry of the
  backend's library.
* **No silent dtype change.** Floating inputs of one call share one dtype (float32 or float64,
  or the matching complex64 or complex128); a mismatch raises ``TypeError``. The result has
  that dtype unless the docstring says otherwise. No primitive promotes float32 to float64.
* **No decision on array values.** Primitives branch on shapes, dtypes and static arguments
  only, never on the values of an array (reference, §3.1, rule 3), so they can be traced by
  ``jax.jit``. Index arrays are therefore not range-checked here: the NumPy code that builds
  the static plan validates them once, at construction.
* **Axes** are Python ints; negative values count from the end, as in NumPy.
* **Errors** say what to do next (golden rule 8).
* **Differentiation.** Primitives are differentiable with respect to their floating array
  inputs, to second order (reference, §3.2), unless the docstring says otherwise. Integer and
  boolean arrays, shapes and static arguments carry no gradient.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from types import ModuleType
from typing import Any, Literal, NamedTuple, Protocol, TypeAlias

Array: TypeAlias = Any
"""An array of the backend: ``torch.Tensor`` in step 1, ``jax.Array`` in the JAX backend."""

Key: TypeAlias = Any
"""An opaque, immutable random key, made by :meth:`Backend.make_key`."""

Device: TypeAlias = Any
"""A device of the backend, or its name (``"cpu"``, ``"cuda:0"``); ``None`` is the default."""

DType = Literal["float32", "float64", "complex64", "complex128", "int32", "int64", "bool"]
"""Dtypes are named by strings, the same on every backend."""

PadMode = Literal["circular", "replicate", "zeros"]

Primals: TypeAlias = tuple[Array, ...]


LbfgsState: TypeAlias = dict[str, Any]
"""The state of an L-BFGS run, as :meth:`Backend.lbfgs` returns it: a flat ``dict`` whose
values are NumPy arrays (``numpy.ndarray``, 0-d included) and Python scalars (``int``,
``float``, ``str``, ``bool``), so that a caller can save it as it is (synthesis checkpoints,
transfer document, Part II, §12.9) and pass it back after loading. Its keys and their meaning belong
to the backend; the key ``"backend"`` names it."""


class LbfgsResult(NamedTuple):
    """What :meth:`Backend.lbfgs` returns."""

    x: Array
    """The last iterate, with the shape and dtype of ``x0``."""
    state: LbfgsState
    """The optimizer state (:data:`LbfgsState`); passing it back to ``lbfgs`` continues the
    same run."""
    losses: Array
    """The loss after each iteration, shape ``(n_iter,)``, dtype of ``x0``."""
    n_evals: int
    """The evaluations of the loss counted against ``max_eval`` in this call: those of the
    line searches, and, in a new run, the evaluation at ``x0`` (maths.md M-SYN-LBFGS,
    OP-74). It can exceed ``max_eval`` by the evaluations of the last iteration."""
    converged: bool
    """Whether the run stopped on a tolerance (``tolerance_grad``, ``tolerance_change``, or
    a direction that is not a descent), rather than on ``max_iter`` or ``max_eval``; a call
    that resumes a converged run returns at once."""


class Backend(Protocol):
    """The primitives of one backend. Implemented once per backend, nowhere else."""

    @property
    def name(self) -> str:
        """The backend's name, as accepted by ``estel.set_backend``: ``"torch"`` or ``"jax"``."""
        ...

    # ------------------------------------------------------------ namespace and conversion

    @property
    def xp(self) -> ModuleType:
        """The Array API namespace of the backend, from ``array_api_compat.array_namespace``.

        Shapes:
            As in the Array API standard (elementwise operations, reductions, ``reshape``,
            ``concat``, ``stack``, ``where``, ``take``, and the ``fft`` extension).
        Dtypes:
            As in the Array API standard; float32, float64, complex64 and complex128 are all
            supported.
        Values:
            As in the Array API standard. The values that matter for the statistics use it as
            follows: masked means are ``sum(w * a) / sum(w)`` with weights ``w`` in {0, 1}
            (M-MEAN, M-NOT), never boolean indexing; the spectra use the orthonormal
            ``fft.rfft2`` (``norm="ortho"``, M-PS-2D); the angular transform uses the
            orthonormal ``fft.fft`` (M-RED-ANG).
        Gradients:
            Every function of the namespace used by L1 and L2 is differentiable to second
            order on real and complex inputs, except at the points where the function itself
            is not (``sqrt`` and ``abs`` at 0: use the safe modulus of
            ``docs/agents/differentiation.md``).
        Edge cases:
            The namespace also exposes in-place and ``out=`` forms; L1 and L2 must not use
            them (AST check, reference, §2.4). Missing extensions (padding modes, convolution
            along axes, weighted gathers, segment sums, grids, keys, differentiation,
            optimizers) are the other primitives of this protocol.
        """
        ...

    def asarray(self, np_array: Any, dtype: DType, device: Device = None) -> Array:
        """Move a NumPy array (plans, kernels, masks, data) to the backend.

        Shapes:
            Same shape as ``np_array``; 0-d arrays stay 0-d.
        Dtypes:
            The result has exactly ``dtype``, which is required: nothing is inferred. Casting
            towards a lower precision of the same kind (float64 to float32) rounds to nearest,
            as ``numpy.ndarray.astype``. Casting towards a wider kind (bool to int to float to
            complex) is allowed.
        Values:
            ``np_array.astype(dtype)``, on ``device`` (the backend's default device if
            ``None``). The result never shares memory with ``np_array``.
        Gradients:
            None: the result is a constant (a leaf).
        Edge cases:
            ``np_array`` must be a ``numpy.ndarray``; anything else raises ``TypeError``
            (convert backend arrays at the Data boundary instead). Casting towards a
            narrower kind (complex to float, float to int, anything to bool) raises
            ``TypeError``, since it would drop information silently. On the JAX backend,
            float64, complex128 and int64 need JAX's process-wide 64-bit mode
            (``jax_enable_x64``), which the backend never switches itself; without it they
            raise ``TypeError``, as does ``random_normal`` in float64.
        """
        ...

    def to_numpy(self, x: Array) -> Any:
        """Copy a backend array to a NumPy array on the host.

        Shapes:
            Same shape as ``x``.
        Dtypes:
            The NumPy dtype matching ``x`` (float32 stays float32).
        Values:
            The values of ``x``, detached from any computation graph and copied to host
            memory; the result never shares memory with ``x``.
        Gradients:
            None. For boundaries only (results, I/O, plots): never call it inside the
            computation of the statistics, which must stay traceable.
        Edge cases:
            None.
        """
        ...

    # ------------------------------------------------------------ filtering

    def pad(
        self, x: Array, widths: Sequence[tuple[int, int]], axes: Sequence[int], mode: PadMode
    ) -> Array:
        """Pad ``x`` along ``axes`` (absent from the Array API).

        Shapes:
            ``widths[i] = (before, after)`` for axis ``axes[i]``; along that axis the length N
            becomes ``before + N + after``. Other axes are unchanged.
        Dtypes:
            Real or complex floating; the result has the dtype of ``x``.
        Values:
            With ``i`` the index in the padded axis and ``N`` its original length:

            * ``"circular"``: ``y[i] = x[(i - before) mod N]``;
            * ``"replicate"``: ``y[i] = x[clip(i - before, 0, N - 1)]`` (edge values repeated);
            * ``"zeros"``: ``y[i] = x[i - before]`` inside, 0 outside.

            The scattering transform pads by ``⌊K/2⌋`` on each side, circular if ``pbc=True``
            and replicate otherwise (M-CONV), and by 2 before and 3 after for the
            smoothing kernel s (M-SMOOTH-2D, M-DOWN). Complex arrays are padded like their
            real and imaginary parts.
        Gradients:
            Linear in ``x``: the gradient sums the cotangents of all copies of each input
            entry.
        Edge cases:
            ``len(widths) != len(axes)``, repeated axes or negative widths raise
            ``ValueError``. For ``"circular"`` each width must be at most N (a single wrap,
            as in STL, whose padding refuses larger widths); a larger one raises
            ``ValueError``: reject the configuration when the plan is built. ``"circular"`` and
            ``"replicate"`` on an axis of length 0 raise ``ValueError``. Zero widths are
            allowed and return a copy of ``x``.
        """
        ...

    def conv_axes(
        self, x: Array, k: Array, axes: Sequence[int], stride: int | Sequence[int] = 1
    ) -> Array:
        """Valid real correlation of ``x`` with the kernels ``k`` along ``axes``.

        Applied directly along a block's axes, without moving them, and batched over every
        other axis of ``x``.

        Shapes:
            ``axes`` are d contiguous, increasing axes of ``x`` with lengths
            ``N_1 … N_d``. ``k`` has shape ``(*O, K_1, …, K_d)``: zero or more leading
            kernel axes ``O`` (for example the L orientations), then the kernel support.
            ``stride`` is one int for every axis or one per axis. The result has shape
            ``x.shape[:axes[0]] + O + (M_1, …, M_d) + x.shape[axes[-1] + 1:]``, with
            ``M_i = (N_i - K_i) // s_i + 1``: the kernel axes are inserted just before the
            first filtered axis.
        Dtypes:
            ``x`` and ``k`` are real and share one floating dtype.
        Values:
            A cross-correlation without padding and without flipping the kernel::

                y[..., o, n, ...] = Σ_m k[o, m] · x[..., s·n + m, ...]

            with ``n``, ``m`` and ``s·n`` multi-indices over the d axes. Padding is a
            separate call to :meth:`pad`. Padding by ``⌊K/2⌋`` then correlating gives the
            filtering of M-CONV (M-W1); padding by (2, 3) then correlating with the
            smoothing kernel at stride 2 gives one downsampling step (M-DOWN). This is a
            correlation, not a convolution (OP-1): it reproduces STL.
        Gradients:
            Bilinear in ``x`` and ``k``; differentiable with respect to both, to any order.
        Edge cases:
            Complex ``x`` or ``k`` raises ``TypeError``: a complex correlation is two real
            calls, made in L1 (M-CONV; reference, §3.1, rule 6). ``k.ndim < d``,
            non-contiguous or repeated axes, a stride below 1, or ``N_i < K_i`` raise
            ``ValueError``.
        """
        ...

    # ------------------------------------------------------------ contraction

    def matmul(self, a: Array, b: Array) -> Array:
        """The matrix product of ``a`` and ``b``, at the full precision of their dtype.

        Every contraction of L1 and L2 goes through this primitive (``tools/check_layers.py``
        forbids there ``@`` and every other contraction, ``xp.matmul`` included), so that none
        runs at a reduced precision: on accelerators, JAX computes a float32 product in bfloat16
        or TF32 passes unless asked for the highest precision (finding P5-06 of the final
        review).

        Shapes:
            As ``matmul`` of the Array API: ``a`` is ``(..., P, K)`` and ``b`` ``(..., K, Q)``,
            both with at least two axes; the leading axes broadcast; the result is
            ``(..., P, Q)``.
        Dtypes:
            ``a`` and ``b`` share one floating dtype, real or complex; the result has it.
        Values:
            ``y[..., p, q] = Σ_k a[..., p, k] · b[..., k, q]``, no conjugation. On JAX, with
            ``precision=lax.Precision.HIGHEST``, as :meth:`conv_axes`; on PyTorch, the plain
            product, in IEEE float32 on CUDA too: the backend switches TF32 off for its
            convolutions and matrix products when an operator is built for CUDA in float32
            (``ensure_full_precision`` of the backend module; LF62, question 3). On CPU both are
            the product of the default precision, bit for bit. The Gram products of the
            second layer (M-S3, M-S4) and the projections of the spectrum (M-PS-2D) use it.
        Gradients:
            Bilinear in ``a`` and ``b``; differentiable with respect to both, to any order.
        Edge cases:
            Inputs with fewer than two axes, contracted lengths that differ, or leading axes that
            do not broadcast raise ``ValueError``; mixed dtypes and integer or boolean arrays
            raise ``TypeError``.
        """
        ...

    # ------------------------------------------------------------ sparse operations

    def gather_weighted(
        self, x: Array, axis: int, index: Array, weight: Array, *, batch_rows: int | None = None
    ) -> Array:
        """Apply a sparse matrix, stored in padded CSR form, along ``axis``.

        Used for the HEALPix stencils and decimation of step 1 (reference, §9.1), and for the
        static linear maps on the compact buffer of the statistics, the reductions (reference,
        §10.5.6).

        Shapes:
            ``weight`` has the shape ``(P, Q, M)``: for each output pixel ``p`` and stencil
            entry ``q``, ``M`` (input position, weight) pairs. ``index`` has the same shape,
            or ``(P, 1, M)``: one set of ``M`` positions per row, shared by its ``Q`` entries,
            each gathered once (the real and imaginary parts of a complex stencil, as real
            pairs). The result replaces ``axis`` of ``x`` by the two axes ``(P, Q)``.
        Dtypes:
            ``x`` and ``weight`` are real and share one floating dtype; ``index`` is int32 or
            int64.
        Values:
            ``y[..., p, q, ...] = Σ_m weight[p, q, m] · x[..., index[p, q, m], ...]``, with
            ``index[p, 0, m]`` for every ``q`` when the index is shared.
            Rows with fewer than ``M`` entries are padded with weight 0 and any in-range
            index.
        Gradients:
            Bilinear in ``x`` and ``weight``; differentiable with respect to both, to any
            order. None with respect to ``index``.
        Batches:
            ``batch_rows``, internal (task T5.7, issue #168): the rows ``p`` computed at once.
            The gathered values ``(..., P, Q, M)`` are then never materialised whole, only
            ``batch_rows`` rows of them at a time. The values are those of one batch, exactly
            when the primitive runs on its own; inside a compiled program (``jax.jit``) the
            compiler may order the sums of a row differently, to rounding. The gradient with
            respect to ``x`` sums the batches' contributions, equal to one batch's to rounding.
            ``None`` (the default): every row at once.
        Edge cases:
            Shape or dtype mismatches raise ``ValueError`` or ``TypeError``; ``batch_rows``
            below 1 raises ``ValueError``. Index values are
            not checked (they are plan data, validated when the plan is built). A padding
            entry still reads ``x`` at its index, so a NaN there gives ``0 · NaN = NaN``:
            missing data must be weights, not NaN (M-DOWN-MASK, OP-27).
        """
        ...

    def segment_sum(self, x: Array, axis: int, segment_ids: Array, num_segments: int) -> Array:
        """Sum the entries of ``x`` along ``axis`` by segment.

        Used for bin averages (radial bins of the spectra), HEALPix parent binning and
        reductions.

        Shapes:
            ``segment_ids`` has shape ``(x.shape[axis],)``. The result replaces ``axis`` by
            an axis of length ``num_segments``.
        Dtypes:
            ``x`` is real or complex floating; ``segment_ids`` is int32 or int64.
        Values:
            ``y[..., s, ...] = Σ_{i: segment_ids[i] = s} x[..., i, ...]``; an empty segment
            gives 0. The order of summation is unspecified. Assigning each FFT mode to its
            radial index and summing is the first step of the radial spectrum (M-PS-2D).
        Gradients:
            Linear in ``x``: the gradient of entry ``i`` is the cotangent of its segment.
        Edge cases:
            Ids are not checked; they must lie in ``[0, num_segments)``, which the plan
            ensures. ``num_segments < 0`` raises ``ValueError``.
        """
        ...

    def scatter_to_grid(
        self,
        values: Array,
        index: Sequence[Array],
        shape: Sequence[int],
        fill: float = float("nan"),
    ) -> Array:
        """Build a new array on the complete grid of indices, out of place.

        Builds the full-grid view of the statistics on demand, for ``STStatistics.full_grid``,
        from the entries of the compact buffer at their static positions (reference, §3.1.1;
        reference, §10.5.5). Never called inside the computation.

        Shapes:
            ``index`` holds d integer arrays of shape ``(n,)``, one coordinate per grid axis;
            ``shape`` has length d. ``values`` has shape ``(*B, n)``; the result has shape
            ``(*B, *shape)``.
        Dtypes:
            Real or complex floating; the result has the dtype of ``values``. ``fill`` is
            converted to that dtype; for a complex dtype it becomes ``fill + 0j``.
        Values:
            ``y[..., index[0][i], …, index[d-1][i]] = values[..., i]``, and ``fill`` (NaN by
            default) at every other position. Coefficients that STL leaves as NaN, such as
            the (c₂, c₁) entries of S1 and S2, are positions absent from ``index`` (M-CHAN).
        Gradients:
            Linear in ``values``; nothing flows from the ``fill`` positions.
        Edge cases:
            Positions must be distinct and inside ``shape``; this is not checked here (plan
            data). Mismatched lengths raise ``ValueError``.
        """
        ...

    # ------------------------------------------------------------ complex values

    def complex_to_real_pairs(self, z: Array) -> Array:
        """Store complex values as trailing (real, imaginary) pairs.

        Shapes:
            ``(...)`` to ``(..., 2)``.
        Dtypes:
            complex64 to float32, complex128 to float64.
        Values:
            ``r[..., 0] = Re z``, ``r[..., 1] = Im z``.
        Gradients:
            Linear; differentiable to any order.
        Edge cases:
            A real ``z`` raises ``TypeError``.
        """
        ...

    def real_pairs_to_complex(self, r: Array) -> Array:
        """The inverse of :meth:`complex_to_real_pairs`.

        Shapes:
            ``(..., 2)`` to ``(...)``.
        Dtypes:
            float32 to complex64, float64 to complex128.
        Values:
            ``z = r[..., 0] + 1j · r[..., 1]``.
        Gradients:
            Linear; differentiable to any order.
        Edge cases:
            A complex ``r`` raises ``TypeError``; a last axis of length other than 2 raises
            ``ValueError``.
        """
        ...

    # ------------------------------------------------------------ differentiation

    def stop_gradient(self, x: Array) -> Array:
        """Block derivatives through ``x``.

        Shapes:
            Same as ``x``.
        Dtypes:
            Same as ``x``.
        Values:
            The values of ``x``.
        Gradients:
            All derivatives of the result with respect to ``x`` are zero, at every order
            (``x.detach()`` in PyTorch, ``jax.lax.stop_gradient`` in JAX).
        Edge cases:
            None.
        """
        ...

    def value_and_grad(self, fn: Callable[..., Array]) -> Callable[..., tuple[Array, Array]]:
        """Value and gradient of a real scalar function, with respect to its first argument.

        Shapes:
            ``fn(x, *args)`` returns a 0-d array. The returned function ``g(x, *args)``
            returns ``(fn(x, *args), ∂fn/∂x)``, the gradient with the shape of ``x``.
        Dtypes:
            ``x`` and the value are real floating; the gradient has the dtype of ``x``.
        Values:
            The derivative of ``fn`` at ``x``, by reverse-mode differentiation; the
            conformance suite checks it against finite differences in float64.
        Gradients:
            ``g`` is itself differentiable once more (second order, through :meth:`hvp`).
        Edge cases:
            A complex ``x`` or a complex or non-scalar value raises ``TypeError`` or
            ``ValueError``: PyTorch and JAX use different conventions for complex
            derivatives, so convert complex outputs with :meth:`complex_to_real_pairs`
            first.
        """
        ...

    def value_and_grad_first_order(
        self, fn: Callable[..., Array]
    ) -> Callable[..., tuple[Array, Array]]:
        """Value and gradient of a real scalar function that ends the computation (LF46).

        For a loss whose gradient is not differentiated again, as in a synthesis: the
        gradient is taken without building the graph of its own computation, which
        lowers the peak memory with the gradient on PyTorch (``torch.autograd.grad``
        without ``create_graph``, against the composable :meth:`value_and_grad`). On JAX,
        where the gradient is a value and not a graph, it is :meth:`value_and_grad`.

        Shapes:
            As :meth:`value_and_grad`.
        Dtypes:
            As :meth:`value_and_grad`.
        Values:
            Those of :meth:`value_and_grad`, value and gradient: the same reverse-mode
            derivative; the conformance suite checks them against each other. A ``fn`` that
            does not depend on ``x`` has a zero gradient.
        Gradients:
            None beyond the first order: callers do not differentiate ``g`` nor call it under
            a function transform. On PyTorch the value and the gradient carry no graph
            (``grad_fn`` is ``None``), and ``torch.func`` transforms raise; on JAX ``g`` is
            differentiable, which is not guaranteed. Use :meth:`value_and_grad` for implicit
            differentiation and the second order.
        Edge cases:
            As :meth:`value_and_grad`. On PyTorch, a call under ``torch.inference_mode``,
            which records no graph, raises ``RuntimeError`` (``torch.no_grad`` is fine).
        """
        ...

    def vjp(
        self, fn: Callable[..., Array], *primals: Array
    ) -> tuple[Array, Callable[[Array], Primals]]:
        """Vector-Jacobian product (reverse mode).

        Shapes:
            Returns ``(out, vjp_fn)`` with ``out = fn(*primals)``; ``vjp_fn(cotangent)``,
            with a cotangent of the shape of ``out``, returns one array per primal, with its
            shape.
        Dtypes:
            Primals, ``out`` and cotangents are real floating, of one dtype.
        Values:
            ``vjp_fn(c)[i] = cᵀ · ∂out/∂primals[i]``.
        Gradients:
            ``vjp_fn`` is differentiable once more (second order, reference, §3.2).
        Edge cases:
            Complex primals or outputs raise ``TypeError``: convert them with
            :meth:`complex_to_real_pairs` first (the conventions of PyTorch and JAX for
            complex cotangents differ).
        """
        ...

    def jvp(
        self, fn: Callable[..., Array], primals: Primals, tangents: Primals
    ) -> tuple[Array, Array]:
        """Jacobian-vector product (forward mode).

        Shapes:
            ``tangents`` has one array per primal, with its shape. Returns
            ``(fn(*primals), tangent_out)``, ``tangent_out`` with the shape of the output.
        Dtypes:
            Primals, tangents and outputs are real floating, of one dtype.
        Values:
            ``tangent_out = Σ_i ∂out/∂primals[i] · tangents[i]``.
        Gradients:
            Differentiable once more (second order).
        Edge cases:
            As :meth:`vjp`; a length mismatch between primals and tangents raises
            ``ValueError``.
        """
        ...

    def hvp(self, fn: Callable[[Array], Array], x: Array, v: Array) -> Array:
        """Hessian-vector product of a real scalar function.

        Shapes:
            ``fn(x)`` is 0-d; ``v`` and the result have the shape of ``x``.
        Dtypes:
            Real floating, the dtype of ``x``.
        Values:
            ``(∂²fn/∂x²) · v``, used for implicit differentiation (reference, §3.2.1).
        Gradients:
            Not required beyond this.
        Edge cases:
            As :meth:`value_and_grad`.
        """
        ...

    def jit(
        self, fn: Callable[..., Any], static_argnames: Sequence[str] = ()
    ) -> Callable[..., Any]:
        """Compile ``fn`` where the backend can.

        Shapes:
            Unchanged.
        Dtypes:
            Unchanged.
        Values:
            Identical to ``fn`` up to the backend's rounding for fused operations. The
            identity in PyTorch (returns ``fn``); ``jax.jit`` in the JAX backend.
        Gradients:
            Unchanged.
        Edge cases:
            Arguments named in ``static_argnames`` must be hashable (the plan is).
        """
        ...

    # ------------------------------------------------------------ randomness

    def make_key(self, seed: int) -> Key:
        """Make a random key from an integer seed (reference, §3.1, rule 5).

        Shapes:
            Not applicable: the key is opaque.
        Dtypes:
            Not applicable.
        Values:
            The same seed gives the same key. The key is immutable and independent of any
            global random state.
        Gradients:
            None.
        Edge cases:
            ``seed`` must be an int in ``[0, 2**63)``; anything else raises ``ValueError``.
            There is no key-splitting primitive: make several independent draws from several
            seeds.
        """
        ...

    def random_normal(self, key: Key, shape: Sequence[int], dtype: DType) -> Array:
        """Independent standard normal samples.

        Shapes:
            ``shape``.
        Dtypes:
            ``dtype``, float32 or float64.
        Values:
            Samples of N(0, 1). The same key, shape, dtype and device give the same values;
            the key is not consumed, and the global random state is neither read nor
            changed. Different backends give different values for the same seed: synthesis
            references are kept per backend (reference, §10.3).
        Gradients:
            None: the result is a constant.
        Edge cases:
            A complex or integer ``dtype`` raises ``TypeError``.
        """
        ...

    # ------------------------------------------------------------ optimization

    def lbfgs(
        self,
        fun: Callable[[Array], Array],
        x0: Array,
        *,
        lr: float = 1.0,
        max_iter: int = 100,
        max_eval: int | None = None,
        history_size: int = 50,
        tolerance_grad: float = 1e-12,
        tolerance_change: float = 1e-15,
        state: LbfgsState | None = None,
    ) -> LbfgsResult:
        """Minimise ``fun`` with the backend's built-in L-BFGS (maths.md M-SYN-LBFGS).

        ``torch.optim.LBFGS(line_search_fn="strong_wolfe")`` in PyTorch; ``optax.lbfgs`` in
        step 2 (LF1), until which the experimental JAX backend raises ``NotImplementedError``;
        the Rust L-BFGS when the Rust engine is selected (reference, §10.4.2).

        Shapes:
            ``fun(x)`` is 0-d, ``x`` with the shape of ``x0``. See :class:`LbfgsResult`.
        Dtypes:
            ``x0`` and the loss are real floating, of one dtype.
        Values:
            The settings and their defaults are those of STL's ``optimize_lbfgs`` (maths.md
            M-SYN-LBFGS; decision of the maintainer on issue #28): step size ``lr`` 1.0, at
            most ``max_iter`` iterations (100), a strong Wolfe line search, ``history_size``
            correction pairs (50), and an early stop when the largest gradient component falls
            to ``tolerance_grad`` (1e-12) or the change of loss or step below
            ``tolerance_change`` (1e-15). ``max_eval`` caps the evaluations of the loss of the
            call; ``None`` is PyTorch's default, ⌊5 x ``max_iter`` / 4⌋, which STL keeps
            (OP-74). As in PyTorch, the cap is checked between iterations only, so a run can
            exceed it by the evaluations of its last iteration (STL does the same). ``state``
            from a previous result resumes that run with its history: the iterates of a run
            made of several calls, each passing on the state of the
            last, with ``max_iter`` and ``max_eval`` split between them, are those of a single
            call (synthesis checkpoints, transfer document, Part II, §12.9). In a resumed call the
            evaluation at the starting point re-reads the end of the previous call and is not
            counted; a call that resumes a run stopped by a tolerance returns at once, with no
            iteration. ``None`` starts a new run. Trajectories differ between backends.
        Gradients:
            ``fun`` is differentiated by the backend; the result itself is not
            differentiable.
        Edge cases:
            ``x0`` is not modified. ``max_iter < 1``, ``history_size < 1`` or ``max_eval < 1``
            raise ``ValueError``; a ``state`` from another backend raises ``TypeError``.
        """
        ...

    # ------------------------------------------------------------ pytrees

    def register_pytree(
        self,
        cls: type,
        flatten: Callable[[Any], tuple[Sequence[Any], Hashable]],
        unflatten: Callable[[Any, tuple[Any, ...]], Any],
    ) -> None:
        """Register ``cls`` as a pytree node of the backend (reference, §3.1, rule 9; task T2.9).

        Data and statistics are pytrees, arrays as leaves and metadata static, so that the
        transformations of the backend accept them and return them: ``jax.jit`` and
        ``jax.vmap`` take a ``Data`` object and give one back. L1 and L2 do not call this
        directly: they call ``estel.backend._registry.register_pytree``, which registers the
        class on every backend, now on those loaded and later on the others.

        Shapes:
            ``flatten(obj)`` returns ``(children, aux)``: ``children`` the arrays of ``obj``
            (or nested pytrees), in a fixed order, ``aux`` its static metadata.
            ``unflatten(aux, children)``, with ``children`` a tuple of the same length,
            returns a new object of ``cls``. The order of arguments of ``unflatten`` is
            JAX's, on every backend.
        Dtypes:
            Not applicable: the children keep their dtypes.
        Values:
            Afterwards, the tree utilities of the backend see an instance of ``cls`` as the
            node ``(children, aux)``: ``jax.tree_util.register_pytree_node`` on JAX, so that
            ``jax.jit``, ``jax.vmap`` and JAX's differentiation accept it;
            ``torch.utils._pytree.register_pytree_node`` on PyTorch (imported when this is
            called, falling back to its older name ``_register_pytree_node``), so that
            ``torch.utils._pytree`` and ``torch.func`` accept it. Nothing else changes:
            arrays, values and the other primitives behave as before.
        Gradients:
            Flow through the children only; ``aux`` carries none.
        Edge cases:
            Process-wide and irreversible: call it at set-up, never inside the computation.
            Registration is per exact class; a subclass needs its own call. ``aux`` must be
            hashable and compare by value, since JAX caches compiled functions by it: wrap an
            array of the metadata (a NumPy mask) in an object that does. ``unflatten`` must
            neither check nor compute on ``children``: the backend calls it with tracers,
            batched arrays and placeholder objects. A ``cls`` that is not a class raises
            ``TypeError``; a class already registered with the backend's library raises
            ``ValueError``. On PyTorch, whose pytree module is private, a version without
            either registration function raises ``RuntimeError`` saying what to do; the rest
            of the backend still works.
        """
        ...
