"""``jax.test_util.check_grads`` of the scattering statistics, to second order in forward and
reverse mode (task T2.7, issue #19; reference, §3.2.2).

``check_grads(order=2, modes=("fwd", "rev"))`` compares the JVP and the VJP of
``estel.functional.scattering`` (every coefficient that exists,
``tests/differentiation/_cases.py``), and those of their own derivatives, with central finite
differences along random directions, in float64. Collected only on JAX; ``test_torch.py`` is
the PyTorch counterpart.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import pytest
from jax.test_util import check_grads

from estel.backend._protocol import Backend
from tests.differentiation._cases import (
    CASES,
    SPECTRUM_CASES,
    Case,
    SpectrumCase,
    scattering_function,
    spectrum_function,
)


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
