"""The checks shared by the banks and the tables of every geometry (reference, §2.3.1; decision on
#197), and the one integer check of the arguments of ESTEL above ``estel.data``.

NumPy only, run once when an operator is built (tag N of reference, §9.4). A bare module: what it
holds serves every geometry, single-domain data, Cartesian and HEALPix, and tensor products.
The modules of ``estel.wavelets`` import from it, and so do ``estel.spectra``,
``estel.statistics`` and ``estel.synthesis`` for :func:`_is_int`; it imports nothing from
``estel``, so that the banks import it without a cycle.

* :func:`_is_int`: an integer, Python or NumPy, and not a bool;
* :func:`_check_n_orientations`: L, an integer ≥ 1, as STL accepts (transfer document, Part II,
  §12.5);
* :func:`_check_zero_sum`: every band-pass kernel sums to zero within rounding (reference,
  §10.7.11, rule 3).
"""

from __future__ import annotations

from numbers import Integral
from typing import Any, TypeGuard

import numpy as np
from numpy.typing import NDArray

_ZERO_SUM_RTOL = 1e-12
"""A band-pass kernel passes the zero-sum check when |sum| <= this times max|kernel|, in float64
(reference, §10.7.11, rule 3)."""


def _is_int(value: object) -> TypeGuard[int | np.integer[Any]]:
    """Whether ``value`` is an integer, a Python or NumPy one, and not a bool: the one integer
    check of the arguments of ESTEL above ``estel.data``."""
    return isinstance(value, Integral) and not isinstance(value, bool)


def _check_n_orientations(value: object) -> int:
    """L as an int: an integer ≥ 1, as STL accepts (transfer document, Part II, §12.5)."""
    if not _is_int(value):
        raise TypeError(f"L={value!r}: the number of orientations is an integer ≥ 1, such as L=4.")
    n = int(value)
    if n < 1:
        raise ValueError(
            f"L={n}: the number of orientations is at least 1; the default is 4 in 2D, 1 in 1D "
            "and 4 gauges on HEALPix data."
        )
    return n


def _check_zero_sum(kernels: NDArray[np.complexfloating], ndim: int, name: str) -> None:
    """Raise unless every band-pass kernel sums to zero within rounding.

    ``kernels`` holds one kernel per index of its leading axis, over its last ``ndim`` axes. Each
    must satisfy |sum| <= 1e-12 max|kernel|, computed in float64 (reference, §10.7.11, rule 3: the
    centring rule of step 2 relies on this guarantee of the filter bank).
    """
    axes = tuple(range(-ndim, 0))
    values = np.asarray(kernels, dtype=np.complex128)
    sums = np.abs(values.sum(axis=axes)).reshape(-1)
    peaks = np.abs(values).max(axis=axes).reshape(-1)
    for index, (total, peak) in enumerate(zip(sums, peaks, strict=True)):
        if not total <= _ZERO_SUM_RTOL * peak:
            raise ValueError(
                f"{name}: kernel {index} is not zero-sum: |sum| = {total:.3e} exceeds "
                f"{_ZERO_SUM_RTOL:g} x max|kernel| = {_ZERO_SUM_RTOL * peak:.3e}. Every "
                "band-pass kernel must sum to zero (reference, §10.7.11, rule 3); subtract its "
                "mean "
                "in float64 after the crop."
            )
