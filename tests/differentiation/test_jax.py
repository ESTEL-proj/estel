"""``jax.test_util.check_grads`` of the scattering statistics, to second order in forward and
reverse mode (task T2.7, issue #19; reference, §3.2.2).

``check_grads(order=2, modes=("fwd", "rev"))`` compares the JVP and the VJP of
``estel.functional.scattering`` (every coefficient that exists,
``tests/differentiation/_cases.py``), and those of their own derivatives, with central finite
differences along random directions, in float64. Collected only on JAX; ``test_torch.py`` is
the PyTorch counterpart.

``test_statistics_and_gradient_equal_pytorch`` compares the two backends with each other (card W3),
in one process: ESTEL switches between them, and JAX's 64-bit mode, which this run has, changes
nothing on PyTorch. It runs here only, since a run on PyTorch would compute the same two results.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from estel import _config
from estel.backend._protocol import Backend
from tests._tolerances import BACKENDS
from tests.differentiation._cases import (
    CASES,
    SPECTRUM_CASES,
    Case,
    SpectrumCase,
    scattering_function,
    spectrum_function,
)
from tests.differentiation._cross_backend import CONFIGURATIONS, statistics_and_gradient

FLOAT64_ONLY = ("2d+1d-mask",)
"""The configurations compared in float64 only. Here the gradient of one cross S1, low-pass in time,
is badly conditioned: in float32 the two backends differ by 0.9 of the tolerance, too little a
margin for another machine, PyTorch is 1.6 and JAX 2.5 times the tolerance from the float64
gradient, and in float64 they agree to 0.02 of theirs: neither is wrong
(``docs/policy/TOLERANCES.md``, "PyTorch against JAX"). In float32, tensor products with a mask are
compared by ``2d+1d-mask-ps``."""


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_check_grads_to_second_order(case: Case, backend: Backend) -> None:
    """The step of the finite differences, 1e-5, is a tenth of JAX's default: the cross S1 of the
    low-pass scale, z / √|z| of a real map (M-S1, M-LOWPASS), bends so much near zero that the
    default step truncates the second-order difference beyond the tolerance, which stays JAX's.

    Slow: second-order derivatives through the whole loop, in both modes, on a backend that
    compiles each operation on first use (reference, §5.4)."""
    data, function = scattering_function(backend, case)

    compiled = jax.jit(function)  # eagerly, JAX compiles every operation of every order

    def of_any_array(array: Any) -> Any:
        return compiled(jnp.asarray(array))  # check_grads evaluates its differences on NumPy

    check_grads(of_any_array, (data.array,), order=2, modes=("fwd", "rev"), eps=1e-5)  # type: ignore[no-untyped-call]


@pytest.mark.slow
@pytest.mark.parametrize("case", SPECTRUM_CASES, ids=lambda case: case.name)
def test_check_grads_of_the_spectrum(case: SpectrumCase, backend: Backend) -> None:
    """The power spectrum (maths.md §1.9, §2.7; T4.1, T4.6, LF10), through ``STOperator`` with the
    spectrum, J = 2, to second order in both modes.

    Slow: second-order derivatives on a backend that compiles each operation on first use
    (reference, §5.4); the full tier only, as the decisions of T4.1 ask."""
    data, function = spectrum_function(backend, case)
    compiled = jax.jit(function)

    def of_any_array(array: Any) -> Any:
        return compiled(jnp.asarray(array))

    check_grads(of_any_array, (data.array,), order=2, modes=("fwd", "rev"))  # type: ignore[no-untyped-call]


# ---------------------------------------------------------------------- against PyTorch (card W3)


def _assert_equal_backends(
    name: str, dtype: _config.FloatDType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The vector of the statistics and the gradient of the loss of configuration ``name`` within
    ``[backends.<dtype>]`` of ``tests/tolerances.toml`` (reference, §5.2, "PyTorch vs JAX"). For
    the gradient, which is no normalised coefficient, ``atol`` is relative to its largest value."""
    rtol, atol = BACKENDS[dtype]
    found = statistics_and_gradient(name, dtype, monkeypatch)
    for what, expected, actual in zip(
        ("statistics", "gradient"), found["torch"], found["jax"], strict=True
    ):
        assert expected.dtype == actual.dtype == np.dtype(dtype)
        size = float(np.abs(expected).max())
        assert size > 0.0
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=rtol,
            atol=atol * size if what == "gradient" else atol,
            err_msg=f"{name}, {dtype}: the {what} of JAX (actual) and PyTorch (desired) differ. "
            "Compare each with the oracle (estel._spec) or, for a gradient, with finite "
            "differences in float64, and report which one is wrong; do not loosen the tolerance.",
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "real"),
    [
        (name, real)
        for name in CONFIGURATIONS
        for real in ("float64", "float32")
        if real == "float64" or name not in FLOAT64_ONLY
    ],
)
def test_statistics_and_gradient_equal_pytorch(
    name: str, real: _config.FloatDType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The statistics, with and without the spectrum, and the gradient of a loss of them, on every
    geometry, with a mask, and with a mask per batch element and ``iso`` where
    ``CONFIGURATIONS`` says, in both dtypes: the run restricted to float32
    (``ESTEL_TEST_DTYPE=float32``) collects no test of this directory.

    Slow: JAX compiles the whole loop and its gradient, 5 s for the smallest case on an empty cache,
    as in CI, and up to 15 s (reference, §5.4)."""
    _assert_equal_backends(name, real, monkeypatch)
