"""The loss a synthesis minimises (maths.md M-SYN-LOSS; transfer document, Part II, §12.9; task
T6.1).

:class:`Objective` holds what is fixed during a run: the running data's metadata, the plan
and filters of the running operator, the target's reference and its flattened statistics.
Called on the running field u, it computes the statistics of u with ``norm="ref"`` and the
target's reference, the power spectrum last when the plan holds it, weights S3 and S4 and,
on 2D data, leaves ``var`` out (weight 0, LF59), flattens them as the vector of the loss
(``STStatistics._to_loss_vector``: the real vector of the canonical set, maths.md M-CANON) and
returns the pure loss of ``estel.functional``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..data._base import Data
from ..functional._loss import loss
from ..functional._scattering import compute
from ..scattering._filters import STFilters
from ..scattering._plan import STPlan
from ..statistics._normalization import _NormReference
from ..statistics._statistics import STStatistics

WEIGHTS: dict[str, float] = {"S3": 3.5, "S4": 3.5**2}
"""STL's ``adhoc_weights``, the default weights of the loss (M-SYN-LOSS, OP-51)."""


def weights_of(geometry: type[Data]) -> dict[str, float]:
    """The weights of the loss for fields of ``geometry``, 1 for the families it does not name
    (M-SYN-LOSS, "Weights", "Families"). On 2D data ``var`` is out of the loss, with the weight 0
    (LF59): the running field has no power beyond the Nyquist disc, the only scales that ``var``
    alone sees. On HEALPix data nothing limits the band of the running field
    before LF24, and ``var`` stays in the loss."""
    return {**WEIGHTS, "var": 0.0} if geometry._geometry == "2d" else dict(WEIGHTS)


def flatten(stats: STStatistics, mean_field: bool) -> Any:
    """The weighted statistics as the vector that the loss compares
    (``STStatistics._to_loss_vector``; M-CANON, "The vector"), with the weights of their geometry
    (:func:`weights_of`), averaged over the batch with ``mean_field`` (M-SYN-LOSS, "Batch")."""
    return stats._to_loss_vector(
        mean_along_batch=mean_field,
        weights=weights_of(stats._plan.geometry),
    )


@dataclass(frozen=True, eq=False)
class Objective:
    """u ↦ Σᵢ |w Φᵢ(u) - w Φᵢ(target)|² (M-SYN-LOSS): one loss for both entries, not divided by
    the number of target maps (LF58, OP-71)."""

    template: Data
    """The running data: ``u`` replaces its array (``Data.with_array``)."""
    plan: STPlan
    """The plan of the running operator, applied with ``norm="ref"``."""
    filters: STFilters
    reference: _NormReference
    """The target's reference (``var_ref``, ``S2_ref_sqrt_chan_diag`` and, with the spectrum,
    ``PS_ref_sqrt_chan_diag``), a constant."""
    target: Any
    """The target's flattened, weighted statistics, a constant."""
    mean_field: bool

    @property
    def n_terms(self) -> int:
        """The number of real terms the loss sums: the length of its vector without the families of
        weight 0, ``var`` on 2D data, one real per channel, and per map without ``mean_field``.
        The intensive loss is the loss divided by it (M-SYN-LOSS, "The intensive loss")."""
        zero = sum(1 for weight in weights_of(type(self.template)).values() if weight == 0)
        rows = 1 if self.mean_field else self.template.n_batch
        return int(self.target.shape[0]) - zero * rows * self.template.n_channels

    def __call__(self, u: Any) -> Any:
        stats = compute(
            self.template.with_array(u), self.plan, self.filters, self.reference, norm="ref"
        )
        return loss(flatten(stats, self.mean_field), self.target)
