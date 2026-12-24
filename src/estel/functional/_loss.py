"""The pure loss of the syntheses (reference, §9.3; transfer document, Part II, §12.9; maths.md
M-SYN-LOSS; task T6.1).

Internal (tag I of transfer document, Part II, §12.9): the synthesis driver (``estel.synthesis``)
calls it on the vectors of the loss (``STStatistics._to_loss_vector``), weighted beforehand: the
real vectors of the canonical set (maths.md M-CANON, "The vector").
"""

from __future__ import annotations

from typing import Any

from ..backend._registry import backend_object_of


def loss(values: Any, target_values: Any) -> Any:
    """Σᵢ |values_i - target_values_i|², a real 0-d array (maths.md M-SYN-LOSS).

    ``values`` and ``target_values`` are arrays of one shape and dtype, the flattened statistics
    of the running field and of the target: real, the canonical set with the real and imaginary
    parts of its complex coefficients (M-CANON, "The vector"). The squared distance of two such
    vectors is the sum of (Re z)² + (Im z)² over the differences z of the coefficients, whose
    gradient is 0 where z = 0, as PyTorch's gradient of STL's ``(s - t).abs() ** 2``.
    """
    backend = backend_object_of(values)
    xp = backend.xp
    difference = values - target_values
    return xp.sum(difference * difference)
