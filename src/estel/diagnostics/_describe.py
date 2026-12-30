"""``diagnostics.describe``: what an operator computes, or statistics hold, read from the static
plan and the layout (register card LF11), in every geometry."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..scattering._operator import STOperator
from ..scattering._plan import STPlanTensorProd
from ..statistics._arrays import dtype_name
from ..statistics._grid import FamilyGrid
from ..statistics._layout import Layout
from ..statistics._statistics import STStatistics, _applied


def describe(obj: STOperator | STStatistics) -> dict[str, Any]:
    """A summary of an operator, or of statistics, as a dict of Python values: what it is built
    for, its levels, how many coefficients it computes, and the memory they take.

    The numbers of coefficients are those stored for one element of the batch, every channel pair
    included: the canonical set (maths.md M-CANON), without the coefficients that equal another one
    or its conjugate. When the elements of the batch have their own missing pixels, they may
    have different coefficients, and each number is a list with one entry per element.

    The memory is that of the statistics alone, not of their computation, whose arrays are far
    larger: about 250 real numbers per pixel for one loss and its gradient on 2D data with
    L = 4.

    Parameters
    ----------
    obj : STOperator or STStatistics
        The operator, ``STOperatorTensorProd`` included, or the statistics, after ``select`` and
        ``reduce`` if they were applied.

    Returns
    -------
    dict
        ``geometry``, and ``blocks`` on a tensor product; ``spatial_shape``, ``n_channels``,
        ``pbc``, ``missing_pixels`` (whether there are any); ``J``, ``L`` and ``standardize``;
        ``levels``, the spatial shape of the data at each level, from full resolution (one list per
        block on a tensor product); ``coefficients`` and ``reals``, the number of coefficients of
        each family and that of the real numbers they take, one or two each, whose sum is the
        length of ``to_vector`` for one element; ``output_bytes``, the memory of these reals;
        ``backend`` and ``dtype``; for an operator ``engine``; for statistics ``n_batch``,
        ``norm`` and ``reductions``.
    """
    plan: Any
    dtype: str
    if isinstance(obj, STOperator):
        plan, dtype = obj._plan, obj._dtype
        elements = tuple(p._layout() for p in plan.elements)
        layouts = elements or (plan._layout(),)
        own: dict[str, Any] = {"engine": obj._engine}
    elif isinstance(obj, STStatistics):
        plan, dtype = obj._plan, dtype_name(obj._buffer)
        # One mask per batch element (LF54): the statistics of each element.
        elements = tuple(e._layout for e in getattr(obj, "_elements", ()))
        layouts = elements or (obj._layout,)
        own = {
            "n_batch": len(elements) or int(obj._buffer.shape[0]),
            "norm": obj._norm,
            "reductions": _applied(obj._reductions, plan) or "none",
        }
    else:
        raise TypeError(
            f"diagnostics.describe: pass an STOperator, an STOperatorTensorProd or STStatistics; "
            f"got {type(obj).__name__}."
        )

    def each(numbers: list[int]) -> int | list[int]:
        return numbers if elements else numbers[0]

    product = isinstance(plan, STPlanTensorProd)
    wavelets = plan.wavelets.blocks if product else (plan.wavelets,)
    levels = [[tuple(map(int, shape)) for shape in w.level_shapes] for w in wavelets]
    itemsize = int(np.dtype(dtype).itemsize)
    names = layouts[0].names
    return {
        "geometry": plan.geometry.__name__,
        **({"blocks": [g.__name__ for g in plan.block_geometries]} if product else {}),
        "spatial_shape": tuple(map(int, plan.spatial_shape)),
        "n_channels": int(plan.n_channels),
        "pbc": plan.pbc,
        "missing_pixels": plan.wavelets.mask is not None and bool(plan.wavelets.mask.any()),
        "J": plan.J,
        "L": plan.L,
        "standardize": plan.standardize,
        "levels": levels if product else levels[0],
        "coefficients": {n: each([_n_stored(x.grid(n)) for x in layouts]) for n in names},
        "reals": {n: each([_n_floats(x, n) for x in layouts]) for n in names},
        "output_bytes": each([x.n_floats * itemsize for x in layouts]),
        "backend": obj._backend,
        "dtype": dtype,
        **own,
    }


def _n_floats(layout: Layout, name: str) -> int:
    start, stop = layout.span(name)
    return int(stop - start)


def _n_stored(grid: FamilyGrid) -> int:
    """The number of coefficients that the chunks of ``grid`` store, counted per kind of chunk,
    never entry by entry."""
    per_kind = [
        int(grid.stored_in(grid.kind_shape(k), np.array([k])).sum())
        for k in range(grid.real.shape[0])
    ]
    counts = np.bincount(grid.kinds, minlength=len(per_kind))
    return sum(n * int(c) for n, c in zip(per_kind, counts, strict=True))
