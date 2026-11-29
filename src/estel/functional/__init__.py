"""Pure functions behind the operators.

``estel.functional.scattering(data, plan, filters, ref=None)`` is the pure function behind
``STOperator.apply``, the power spectrum included, public for users of ``jit``, ``grad`` and
``vmap`` and for downstream implicit differentiation.
"""

from ._scattering import scattering

__all__ = ["scattering"]
