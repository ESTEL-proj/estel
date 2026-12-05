"""What the conformance suite cannot say without naming JAX (task T1.3, issue #10).

The backend-neutral checks are in ``test_conformance.py``; these pin the JAX choices: ``jit``
is ``jax.jit`` and every primitive traces under it (reference, §3.1), and the primitives that
contract or gather give the eager values at the shapes of the statistics too (finding P5-05 of
the final review); every contraction of the
statistics runs at ``Precision.HIGHEST`` (finding P5-06); 64-bit dtypes need JAX's
64-bit mode, which the backend never switches itself; keys work for every seed, whatever the
64-bit mode; ``register_pytree`` registers with ``jax.tree_util``, so that ``jax.vmap`` maps
over the children (task T2.9).

Collected only when ``ESTEL_TEST_BACKEND=jax``, which switches the 64-bit mode on at start.
"""

from __future__ import annotations

import sys
import warnings
from typing import Any

import jax
import numpy as np
import pytest

import estel
from estel.backend._protocol import Backend, DType
from estel.backend.jax._primitives import JaxBackend, _backends_started
from tests._tolerances import COMPLEX
from tests.backend.test_conformance import (
    LINEAR_CASES,
    Linear,
    assert_close,
    draw,
    register_pair,
)

# What the conformance suite cannot say without naming JAX: part of the JAX smoke subset.
pytestmark = pytest.mark.jax_smoke


def test_satisfies_the_protocol() -> None:
    backend: Backend = JaxBackend()  # checked by mypy
    assert backend.name == "jax"


def test_jit_is_jax_jit(dtype: DType) -> None:
    backend = JaxBackend()
    traces = []

    def f(a: Any) -> Any:
        traces.append(1)
        return backend.xp.sin(a)

    jitted = backend.jit(f)
    x = backend.asarray(np.ones(3), dtype)
    jitted(x)
    jitted(x)
    assert len(traces) == 1, "jit must compile once and reuse the trace"


@pytest.mark.parametrize("case", LINEAR_CASES, ids=lambda case: case.name)
def test_every_primitive_traces_under_jit(case: Linear, dtype: DType) -> None:
    """Reference, §3.1: no Python decision on array values, so jax.jit gives the eager values."""
    backend = JaxBackend()
    x = draw(case.shape, dtype, 1)
    jitted = backend.jit(lambda a: case.apply(backend, a, dtype))
    assert_close(backend, jitted(backend.asarray(x, dtype)), case.reference(x, dtype), dtype)


def test_jit_with_static_arguments_traces_a_composite(dtype: DType) -> None:
    """The §3.1.1 pattern: pad, correlate, masked mean, stack, scatter to the full grid."""
    backend = JaxBackend()
    xp = backend.xp
    x = backend.asarray(draw((2, 8, 8), dtype, 40), dtype)
    k = backend.asarray(draw((3, 3, 3), dtype, 41), dtype)
    w = backend.asarray((np.random.default_rng(42).random((8, 8)) > 0.3).astype(float), dtype)
    index = [backend.asarray(np.array([0, 1, 2]), "int64")]

    def statistics(a: Any, levels: int) -> Any:
        means = []
        for _ in range(levels):
            y = backend.conv_axes(backend.pad(a, [(1, 1), (1, 1)], [1, 2], "circular"), k, [1, 2])
            means.append(xp.sum(w * y, axis=(-2, -1)) / xp.sum(w))
        stacked = xp.stack(means, axis=-1)[..., 0, :]
        return backend.scatter_to_grid(stacked, index, (4,))

    eager = statistics(x, levels=3)
    traced = backend.jit(statistics, static_argnames=("levels",))(x, levels=3)
    assert_close(backend, traced, backend.to_numpy(eager).astype(np.float64), dtype)


# ------------------------------------------------------------------ compiled at realistic shapes

NPIX = 192  # one HEALPix level, nside 4
ROWS = 4 * NPIX  # its stencil rows: L = 4 orientations of each pixel
STENCIL = 16  # entries per row: fewer than a folded stencil has, enough for P x M >= 768
_rng = np.random.default_rng(50)
SHARED_INDEX = _rng.integers(0, NPIX, size=(ROWS, 1, STENCIL))
FULL_INDEX = _rng.integers(0, NPIX, size=(ROWS, 2, STENCIL))
PARENTS = _rng.permutation(np.arange(ROWS) // 4)  # 4 children per parent pixel, in any order


def _realistic(backend: Backend, case: str, dtype: DType) -> tuple[Any, list[Any]]:
    """The function of ``case`` and its arguments: a primitive that contracts or gathers, at the
    shapes of the statistics: two leading axes (batch, channel), then a HEALPix level of nside 4
    (its stencil rows, or the nside-8 children it gathers as parents) or a 32 x 32 image with
    L = 4."""

    def real(shape: tuple[int, ...], seed: int) -> Any:
        return backend.asarray(draw(shape, dtype, seed), dtype)

    shared = backend.asarray(SHARED_INDEX, "int64")
    if case == "gather-weighted-shared-index":
        return lambda x, w: backend.gather_weighted(x, 2, shared, w), [
            real((1, 3, NPIX), 51),
            real((ROWS, 2, STENCIL), 52),
        ]
    if case == "gather-weighted-shared-index-batched":
        return lambda x, w: backend.gather_weighted(x, 2, shared, w, batch_rows=NPIX), [
            real((1, 3, NPIX), 51),
            real((ROWS, 2, STENCIL), 52),
        ]
    if case == "gather-weighted-full-index":
        full = backend.asarray(FULL_INDEX, "int64")
        return lambda x, w: backend.gather_weighted(x, 2, full, w), [
            real((1, 3, NPIX), 51),
            real((ROWS, 2, STENCIL), 52),
        ]
    if case == "segment-sum":
        parents = backend.asarray(PARENTS, "int64")
        return lambda x: backend.segment_sum(x, 2, parents, NPIX), [real((1, 3, ROWS), 53)]
    if case == "conv-axes":
        return lambda x, k: backend.conv_axes(x, k, [2, 3]), [
            real((1, 3, 36, 36), 54),
            real((4, 5, 5), 55),
        ]
    if case == "conv-axes-stride-2":
        return lambda x, k: backend.conv_axes(x, k, [2, 3], stride=2), [
            real((1, 3, 37, 37), 56),
            real((6, 6), 57),
        ]
    # A Gram product of the second layer: J · L = 16 complex maps of a level.
    left = draw((1, 3, 16, ROWS), dtype, 58) + 1j * draw((1, 3, 16, ROWS), dtype, 59)
    right = draw((1, 3, ROWS, 16), dtype, 60) - 1j * draw((1, 3, ROWS, 16), dtype, 61)
    return lambda a, b: backend.complex_to_real_pairs(backend.matmul(a, b)), [
        backend.asarray(left, COMPLEX[dtype]),
        backend.asarray(right, COMPLEX[dtype]),
    ]


@pytest.mark.slow
@pytest.mark.parametrize(
    "case",
    [
        "gather-weighted-shared-index",
        "gather-weighted-shared-index-batched",
        "gather-weighted-full-index",
        "segment-sum",
        "conv-axes",
        "conv-axes-stride-2",
        "matmul",
    ],
)
def test_compiled_equals_eager_at_realistic_shapes(case: str, dtype: DType) -> None:
    """``jax.jit`` gives the eager values of the primitives that contract or gather, at the
    shapes of the statistics (finding P5-05 of the final review).

    ``test_every_primitive_traces_under_jit`` compiles the conformance cases, a few entries
    each. Under ``jax.jit`` in float32, XLA on CPU (jax 0.10.2) miscompiled the broadcast form
    of ``gather_weighted`` with a shared index (errors of the order of the values) only from two
    leading axes and about 768 gathered entries (P x M) on; at these shapes, both shared-index
    cases fail on that form. ``test_gather_weighted_shared_index_compiled`` guards that form at
    the smallest shape that fails; this test adds the batched and full-index paths and the
    other three primitives. The tolerance is that of the dtype's rounding (reference, §5.2;
    ``tests/_tolerances.py``): the compiled program may sum in another order.

    Slow: only float32 can show the miscompile, and the fast tier of JAX runs float64 only:
    there its 7 cases would add about 1 s of compilation and check nothing.
    """
    backend = JaxBackend()
    fn, args = _realistic(backend, case, dtype)
    expected = backend.to_numpy(fn(*args)).astype(np.float64)  # not compiled
    actual = backend.jit(fn)(*args)
    assert_close(backend, actual, expected, dtype)


class TestSixtyFourBitMode:
    """The backend never switches ``jax_enable_x64``; it says how to (issue #10)."""

    @pytest.mark.parametrize("wide", ["float64", "complex128", "int64"])
    def test_wide_dtypes_need_it(self, wide: DType) -> None:
        backend = JaxBackend()
        with jax.enable_x64(False), pytest.raises(TypeError, match="jax_enable_x64"):
            backend.asarray(np.ones(3, dtype=wide), wide)

    def test_random_float64_needs_it(self) -> None:
        backend = JaxBackend()
        with jax.enable_x64(False), pytest.raises(TypeError, match="JAX_ENABLE_X64=1"):
            backend.random_normal(backend.make_key(1), (3,), "float64")

    def test_float32_works_without_it(self) -> None:
        backend = JaxBackend()
        with jax.enable_x64(False):
            x = backend.asarray(np.ones((2, 3)), "float32")
            index = [backend.asarray(np.array([0, 2]), "int32")]
            grid = backend.scatter_to_grid(x[:, :2], index, (3,), fill=0.0)
            assert backend.to_numpy(grid).dtype == np.float32
            big = backend.random_normal(backend.make_key(2**63 - 1), (4,), "float32")
            assert backend.to_numpy(big).dtype == np.float32

    def test_the_backend_never_switches_it(self) -> None:
        with jax.enable_x64(False):
            backend = JaxBackend()
            backend.asarray(np.ones(3), "float32")
            assert not jax.config.read("jax_enable_x64")  # type: ignore[no-untyped-call]


def test_keys_use_all_64_bits_of_the_seed() -> None:
    backend = JaxBackend()
    low = backend.to_numpy(backend.random_normal(backend.make_key(5), (8,), "float32"))
    high = backend.to_numpy(backend.random_normal(backend.make_key(5 + 2**32), (8,), "float32"))
    assert not np.array_equal(low, high)


def test_lbfgs_names_its_step() -> None:
    backend = JaxBackend()
    assert backend.not_provided == frozenset({"lbfgs"})
    with pytest.raises(NotImplementedError, match="torch backend"):
        backend.lbfgs(
            lambda x: x,
            backend.asarray(np.zeros(2), "float32"),
            max_iter=1,
            history_size=1,
            tolerance_grad=0.0,
            tolerance_change=0.0,
        )


@pytest.mark.serial
@pytest.mark.parametrize("missing", ["module", "function"])
def test_without_the_private_jax_check(missing: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """If JAX drops ``backends_are_initialized``, the check that ``enable_float64`` makes says so;
    the backend still works.

    Serial: it switches a process-wide setting, removing a module of JAX from ``sys.modules`` or
    a function from that module for the time of the test."""
    import jax._src.xla_bridge as xla_bridge

    if missing == "module":
        monkeypatch.setitem(sys.modules, "jax._src.xla_bridge", None)
    else:
        monkeypatch.delattr(xla_bridge, "backends_are_initialized")
    backend = JaxBackend()
    with pytest.raises(RuntimeError, match="could not check whether JAX has started"):
        _backends_started('set_default_dtype("float64")', "Set JAX_ENABLE_X64=1 instead")
    assert backend.to_numpy(backend.asarray(np.ones(2), "float32")).sum() == 2.0


def test_asarray_takes_device_names(dtype: DType) -> None:
    backend = JaxBackend()
    x = backend.asarray(np.ones(3), dtype, device="cpu")
    assert x.devices() == {jax.devices("cpu")[0]}
    with pytest.raises(ValueError, match="not available to JAX"):
        backend.asarray(np.ones(3), dtype, device="cpu:99")


class TestRegisterPytree:
    """``register_pytree`` is ``jax.tree_util.register_pytree_node`` (task T2.9)."""

    def test_jax_tree_util_sees_the_children(self, dtype: DType) -> None:
        backend = JaxBackend()
        pair = register_pair(backend)
        a, b = backend.asarray(np.ones(3), dtype), backend.asarray(np.zeros(2), dtype)
        leaves, treedef = jax.tree_util.tree_flatten(pair(a, b, "label"))
        assert leaves == [a, b]
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
        assert type(rebuilt) is pair
        assert rebuilt.label == "label"

    def test_vmap_maps_over_the_children(self, dtype: DType) -> None:
        backend = JaxBackend()
        pair = register_pair(backend)
        a, b = draw((4, 3), dtype, 1), draw((4,), dtype, 2)
        out = jax.vmap(lambda p: pair(p.a * p.b, p.b, p.label))(
            pair(backend.asarray(a, dtype), backend.asarray(b, dtype), "label")
        )
        assert type(out) is pair
        assert out.label == "label"
        assert_close(backend, out.a, a * b[:, None], dtype)


# ------------------------------------------------------------------ precision of contractions


def _dot_generals(jaxpr: Any) -> list[Any]:
    """The ``dot_general`` equations of ``jaxpr`` and of every jaxpr nested in it."""
    found = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "dot_general":
            found.append(eqn)
        for param in eqn.params.values():
            for sub in param if isinstance(param, tuple | list) else (param,):
                inner = getattr(sub, "jaxpr", sub)
                if hasattr(inner, "eqns"):
                    found += _dot_generals(inner)
    return found


def _small_operator(case: str) -> tuple[estel.Data, Any]:
    field = np.random.default_rng(0).standard_normal
    data: estel.Data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # defaults of small configurations
        if case == "2d-fft-spectrum":
            data = estel.Data2D(field((16, 16)), pbc=True)
            return data, estel.STOperator(data, 2, 4)
        if case == "2d-masked-band-spectrum":
            array = field((16, 16))
            array[3:6, 4:7] = np.nan
            data = estel.Data2D(array, pbc=False)
            return data, estel.STOperator(data, 2, 4)
        if case == "healpix":
            data = estel.DataHealpix(field((12 * 4**2,)))
            return data, estel.STOperator(data, 2)
        blocks = [estel.Data2D, estel.Data1D]
        data = estel.DataTensorProd(field((1, 1, 8, 8, 8)), blocks, pbc=[True, True])
        return data, estel.STOperatorTensorProd(data, [2, 2], [4, 2])


# The contraction each case must reach, by the shape of the output of its ``dot_general`` (JAX
# drops the batch axes of length 1, here Nb = 1) and whether it is complex: the projection of the
# fft estimator (Nb, n_pairs, n_b), the Gram form of the band estimators (n_b, Nc, Nc), and the
# Gram products of the second layer (complex), so that a site dropped from the primitive cannot
# hide behind the contractions of another (``gather_weighted``'s own ``einsum`` on HEALPix). The
# HEALPix convolution has no contraction outside ``gather_weighted``: its kernel is folded into
# the stencils (finding P5-03).
SITES: dict[str, list[tuple[tuple[int, ...], bool]]] = {
    "2d-fft-spectrum": [((1, 1, 4), False), ((4, 8, 8), True)],
    "2d-masked-band-spectrum": [((4, 1, 1), False), ((4, 4, 4), True)],
    "healpix": [((4, 8, 8), True)],
    "tensor-prod": [((8, 32, 32), True)],
}


@pytest.mark.parametrize("case", sorted(SITES))
def test_every_contraction_runs_at_the_highest_precision(case: str) -> None:
    """Every ``dot_general`` of the statistics and of their gradient carries
    ``Precision.HIGHEST``, so that no contraction runs in bfloat16 or TF32 passes on an
    accelerator: L1 and L2 contract only through the primitive ``matmul`` (finding P5-06). Each
    case first finds the contractions of its sites (``SITES``): the Gram products of the second
    layer, and the spectrum's projection and Gram form."""
    data, operator = _small_operator(case)

    def loss(x: Any) -> Any:
        return jax.numpy.sum(operator.apply(data.with_array(x)).to_vector() ** 2)

    dots = _dot_generals(jax.make_jaxpr(jax.value_and_grad(loss))(data.array).jaxpr)
    outputs = [eqn.outvars[0].aval for eqn in dots]
    found = {(tuple(a.shape), bool(np.issubdtype(a.dtype, np.complexfloating))) for a in outputs}
    missing = [site for site in SITES[case] if site not in found]
    assert not missing, (
        f"{case}: contractions not traced, (shape, complex): {missing}. Either the case no longer "
        "reaches its site, or the site no longer calls backend.matmul: update SITES or "
        "_small_operator, or route the site through the primitive."
    )
    highest = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)
    loose = [str(eqn) for eqn in dots if eqn.params["precision"] != highest]
    assert not loose, f"{case}: contractions below the highest precision: {loose[:3]}"
