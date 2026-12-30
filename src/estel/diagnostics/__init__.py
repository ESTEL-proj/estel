"""Diagnostics of operators and statistics (register card LF11; transfer document, Part II, §12.10).

``estel.diagnostics.describe(obj)`` sums up an operator or statistics: levels, numbers of
coefficients, size in memory. ``estel.diagnostics.frequency_response(op, N)`` gives the Fourier
transform of the filters as seen from full resolution, and ``estel.diagnostics.aliasing(op, N)``
the fraction of the energy that a downsampling folds back.

They return NumPy arrays and Python numbers, and read no data.
"""

from ._describe import describe
from ._filters import aliasing, frequency_response

__all__ = ["aliasing", "describe", "frequency_response"]
