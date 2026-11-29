"""Statistics built from a raw buffer made outside the scattering loop, for the tests (final
review of step 1, P2B-03): the layout, the normalisation and the reference checks of the path
after the loop, without computing a loop.

``estel.functional.scattering`` checks the reference before its loop and calls
``statistics._statistics.finish`` itself; :func:`statistics_of` checks the same arguments for a
buffer the test writes, then calls ``finish``.
"""

from __future__ import annotations

from typing import Any

from estel.backend import _registry
from estel.scattering._plan import STPlan
from estel.statistics._normalization import _NormReference
from estel.statistics._statistics import STStatistics, check_normalization, finish


def statistics_of(
    buffer: Any,
    plan: STPlan,
    reference: _NormReference | None = None,
    standardization: tuple[Any, Any] | None = None,
    *,
    norm: str = "none",
    ref_batch_mean: bool = False,
) -> STStatistics:
    """The statistics of a raw buffer, ``(Nb, n_floats)`` in the layout of the loop of ``plan``,
    normalised by ``norm`` and ``ref_batch_mean`` (maths.md M-NORM, M-NORM-TENSORPROD), from a
    buffer made outside the loop: its arguments checked, the ``norm="ref"`` reference among them
    (``STPlan._check_reference``), then ``finish``."""
    backend_name = _registry.backend_of(buffer)
    if backend_name is None:
        raise TypeError("statistics_of takes a buffer of a backend, not a NumPy array.")
    layout = plan._layout()
    if tuple(buffer.shape[1:]) != (layout.n_floats,):
        raise ValueError(
            f"the buffer has shape {tuple(buffer.shape)}, and the layout of these statistics "
            f"holds {layout.n_floats} floats per batch element."
        )
    check_normalization(norm, ref_batch_mean)
    if norm == "ref":
        if reference is None:
            raise ValueError(
                'norm="ref" needs a reference: pass ref=, statistics computed with '
                'norm="self" (maths.md M-NORM).'
            )
        plan._check_reference(reference, int(buffer.shape[0]), buffer.dtype)
    elif reference is not None:
        raise ValueError(f'norm="{norm}" takes no reference (maths.md M-NORM).')
    return finish(buffer, plan, reference, standardization, norm, ref_batch_mean)
