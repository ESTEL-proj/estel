"""The pure loss of the syntheses (reference, §9.3; transfer document, Part II, §12.9; maths.md
M-SYN-LOSS; task T6.1).

Internal (tag I of transfer document, Part II, §12.9): the synthesis driver (``estel.synthesis``)
calls it on the vectors of the loss (``STStatistics._to_loss_vector``), weighted beforehand: the
real vectors of the canonical set (maths.md M-CANON, "The vector"), or the complex vectors of
M-FLAT where the statistics are not the canonical set.
"""

from __future__ import annotations

from typing import Any

from ..backend._registry import backend_object_of


def loss(values: Any, target_values: Any) -> Any:
    """Σᵢ |values_i - target_values_i|², a real 0-d array (maths.md M-SYN-LOSS).

    ``values`` and ``target_values`` are arrays of one shape and dtype, the flattened statistics
    of the running field and of the target: real, the canonical set with the real and imaginary
    parts of its complex coefficients (M-CANON, "The vector"), or complex. The squared modulus of
    a complex difference is taken as (Re z)² + (Im z)², the squared Euclidean norm of the complete
    real vector: its value is STL's ``(s - t).abs() ** 2`` summed, and its gradient is 0 where
    z = 0, as PyTorch's gradient of STL's form.
    """
    backend = backend_object_of(values)
    xp = backend.xp
    difference = values - target_values
    if xp.isdtype(difference.dtype, "complex floating"):
        difference = backend.complex_to_real_pairs(difference)
    return xp.sum(difference * difference)
