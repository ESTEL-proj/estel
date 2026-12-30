"""The configurations on which PyTorch and JAX are compared with each other, and what each backend
computes for them: the statistics, and the gradient of a loss of them (card W3, task 1).

A configuration is a function of the data array, built anew on each backend: the data, the plan,
the filters and the reference are those that the backend computes itself, from the same NumPy
arrays. The loss is ``Σᵢ (vᵢ - tᵢ)²``, with ``v`` the vector of the statistics of the field and
``t`` that of another field, computed once, on PyTorch, and given to both: its gradient is the
vector-Jacobian product of ``v`` with ``2 (v - t)``.

``CONFIGURATIONS`` covers every geometry, 1D, 2D, HEALPix and ``[2D, 1D]``, each with a mask; with
a mask per batch element where data take one (M-MASK-BATCH: not tensor products); with ``iso``,
except in 1D; and with the power spectrum where there is one (not on HEALPix).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import estel
from estel import Data, Data1D, Data2D, DataHealpix, DataTensorProd, STOperatorTensorProd, _config
from estel.backend import _registry
from estel.backend._protocol import Backend
from tests.differentiation._cases import (
    CASES,
    SPECTRUM_CASES,
    Case,
    Function,
    SpectrumCase,
    data_of,
    normalisation_of,
    operator_of,
    scattering_function,
    spectrum_function,
)

Build = Callable[[Backend], tuple[Data, Function]]
"""The data and the function of their array, on the backend given, which is the current one."""


def _statistics(case: Case) -> Build:
    return lambda backend: scattering_function(backend, case)


def _spectrum(case: SpectrumCase) -> Build:
    return lambda backend: spectrum_function(backend, case)


def _iso(case: Case) -> Build:
    """The vector of the statistics of ``case`` reduced with ``iso=True``."""

    def build(backend: Backend) -> tuple[Data, Function]:
        data = data_of(case)
        operator = operator_of(case, data)

        def function(array: Any) -> Any:
            stats = estel.functional.scattering(
                data.with_array(array), operator.plan, operator.filters, **normalisation_of(case)
            )
            return stats.reduce(iso=True).to_vector()

        return data, function

    return build


def _tensor_prod(
    shape: tuple[int, int, int],
    scales: list[int],
    masked: bool = False,
    spectrum: bool = False,
    iso: bool = False,
) -> Build:
    """The vector of the statistics of ``[2D, 1D]`` data of two channels, ``norm="self"``: the 2D
    block open, or, ``masked``, both blocks periodic with a 2 x 2 hole that moves one pixel per
    time step."""

    def build(backend: Backend) -> tuple[Data, Function]:
        field = np.random.default_rng(0).standard_normal((1, 2, *shape)) + 0.2
        mask = None
        if masked:
            mask = np.zeros(shape, dtype=bool)
            for k in range(shape[2]):
                mask[5:7, [(9 + k) % shape[1], (10 + k) % shape[1]], k] = True
        data = DataTensorProd(field, [Data2D, Data1D], mask, pbc=[masked, True])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # OP-3
            operator = STOperatorTensorProd(
                data, scales, [2, 2], standardize=False, compute_PS=spectrum
            )

        def function(array: Any) -> Any:
            stats = estel.functional.scattering(
                data.with_array(array), operator.plan, operator.filters, norm="self"
            )
            return (stats.reduce(iso=True) if iso else stats).to_vector()

        return data, function

    return build


_CASES = {case.name: case for case in CASES}
_SPECTRA = {case.name: case for case in SPECTRUM_CASES}
_MASKS_HEALPIX = Case("healpix-masks", DataHealpix, (2, 1, 192), True, "each", depth=2)
_MASKS_2D = Case("2d-masks", Data2D, (2, 1, 16, 16), True, "each", options={"L": 2})

CONFIGURATIONS: dict[str, Build] = {
    **{
        name: _statistics(_CASES[name])
        for name in (
            "1d-pbc",
            "1d-open-mask-cross-self",
            "1d-masks-cross-self",
            "2d-open-cross-ref",
            "2d-open-mask-standardize-self",
            "2d-masks-standardize-batch-mean",
            "healpix-partial-mask-self",
        )
    },
    "healpix-masks": _statistics(_MASKS_HEALPIX),
    **{
        name: _spectrum(_SPECTRA[name])
        for name in (
            "ps-pbc-mask-cross-none",
            "ps-pbc-nan-mask-ref",
            "ps-1d-pbc-nan-masks-batch-mean",
        )
    },
    "ps-masks": _spectrum(SpectrumCase("ps-masks", (2, 1, 16, 16), pbc=True, masked="each")),
    "2d-masks-iso": _iso(_MASKS_2D),
    "healpix-masks-iso": _iso(_MASKS_HEALPIX),
    "2d+1d-open-iso": _tensor_prod((8, 8, 4), [2, 1], iso=True),
    "2d+1d-mask": _tensor_prod((16, 16, 4), [2, 1], masked=True),
    "2d+1d-mask-ps": _tensor_prod((16, 16, 16), [2, 2], masked=True, spectrum=True),
}
"""``ps-*`` and ``*-ps`` have the power spectrum with the scattering statistics; ``*-masks*`` one
mask per batch element, ``*-mask*`` one mask, except in ``ps-pbc-mask-cross-none``, where
``pbc-mask`` is the estimator of the spectrum of open data without missing pixels."""


def statistics_and_gradient(
    name: str, dtype: _config.FloatDType, monkeypatch: pytest.MonkeyPatch
) -> dict[str, tuple[NDArray[Any], NDArray[Any]]]:
    """Per backend, the vector of the statistics of configuration ``name`` and the gradient of the
    loss with respect to the data array, computed in ``dtype``."""
    monkeypatch.setattr(_config, "_dtype", dtype)
    target: NDArray[Any] | None = None
    found = {}
    for backend_name in ("torch", "jax"):
        monkeypatch.setattr(_registry, "_current", backend_name)
        backend = _registry.current_backend()
        data, function = CONFIGURATIONS[name](backend)
        if target is None:
            other = np.random.default_rng(1).standard_normal(tuple(data.array.shape)) + 0.2
            target = np.asarray(backend.to_numpy(function(backend.asarray(other, dtype))))
        found[backend_name] = _on(backend, function, data.array, backend.asarray(target, dtype))
    return found


def _on(backend: Backend, function: Function, x: Any, t: Any) -> tuple[NDArray[Any], NDArray[Any]]:
    def value_and_gradient(x: Any, t: Any) -> tuple[Any, Any]:
        value, pullback = backend.vjp(function, x)
        return value, pullback(2 * (value - t))[0]

    value, gradient = backend.jit(value_and_gradient)(x, t)
    return np.asarray(backend.to_numpy(value)), np.asarray(backend.to_numpy(gradient))
