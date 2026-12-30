"""The statistics as an xarray ``Dataset``, for inspection (register card LF13; transfer document,
Part II, §12.7): what :meth:`~estel.STStatistics.to_xarray` returns.

One variable per family, its full grid (``STStatistics.full_grid``) in NumPy, on the batch axis and
the named axes of the family (``_grid.FamilyGrid.axes``, the names of ``select``). xarray is an
optional dependency, imported here alone and only when the export is asked for (reference, §2.4).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .._reference import STATISTICS_REFERENCE
from ..backend import _registry
from . import _layout as compact
from ._arrays import dtype_name

if TYPE_CHECKING:
    import xarray

    from ._statistics import STStatistics

BATCH_AXIS = "batch"
"""The name of the batch axis, first in every variable; it has no coordinate, as ``select`` does
not act on it."""


def _import_xarray() -> Any:
    """xarray, or an ``ImportError`` that says how to install it."""
    try:
        import xarray
    except ImportError as error:
        if (error.name or "").split(".")[0] != "xarray":
            raise
        raise ImportError(
            "STStatistics.to_xarray needs xarray, which is not installed. Install it with "
            "pip install 'estel[xarray]', or read the statistics with full_grid or to_vector."
        ) from error
    return xarray


def _check_size(statistics: STStatistics) -> None:
    """Raise when the families of the statistics of a tensor product would take together more than
    ``full_grid`` builds for one of them (``STPlan._full_grid_limit``), before any is built."""
    limit = statistics._plan._full_grid_limit
    if limit is None:
        return
    buffer = statistics._buffer
    itemsize = int(np.dtype(dtype_name(buffer)).itemsize)
    sizes = {
        grid.name: compact.full_grid_bytes(
            statistics._layout, grid.name, int(buffer.shape[0]), itemsize
        )
        for grid in statistics._grids
    }
    total = sum(sizes.values())
    if total > limit:
        largest = max(sizes, key=lambda name: sizes[name])
        raise ValueError(
            f"to_xarray(): the full grids of these statistics of a tensor product would take "
            f"{total / 1024**3:.2f} GiB, {largest} alone {sizes[largest] / 1024**3:.2f} GiB, more "
            f"than the {limit / 1024**3:.0f} GiB that ESTEL builds for a tensor product. Select "
            "what to inspect first, for example select(family=['S1', 'S2']).to_xarray() or "
            "select(channel=(a, b)), or use to_vector(), which holds the coefficients alone."
        )


def _attributes(statistics: STStatistics, reductions: str) -> dict[str, Any]:
    """What the statistics are, as strings, integers and lists of integers, which NetCDF 3 too
    accepts (it refuses a list of strings), and the counter of the ESTEL that exports them."""
    plan: Any = statistics._plan
    blocks = getattr(plan, "block_geometries", None)

    def per_block(value: Any) -> Any:
        return value if blocks is None else list(value)

    return {
        "geometry": plan.geometry.__name__,
        **({} if blocks is None else {"blocks": ", ".join(block.__name__ for block in blocks)}),
        "J": per_block(plan.J),
        "L": per_block(plan.L),
        "standardize": str(plan.standardize),  # a string: NetCDF has no boolean attribute
        "norm": statistics._norm,
        "reductions": reductions or "none",
        "statistics_reference": STATISTICS_REFERENCE,
    }


def _bin_centers(statistics: STStatistics) -> dict[str, Any]:
    """The centres of the bins of the power spectrum as second coordinates of its axes, none
    without them: ``bin_centers`` along ``bin``; on a tensor product those of each block along its
    own axis, ``bin_centers[0]`` along ``bin[0]``, …"""
    axes = [
        axis
        for grid in statistics._grids
        if grid.name == "PS"
        for axis in grid.axes
        if axis.startswith("bin")
    ]
    if not axes:
        return {}
    centers = statistics.bin_centers
    per_axis = centers if isinstance(centers, tuple) else (centers,)
    return {
        axis.replace("bin", "bin_centers", 1): (axis, np.array(c), {"units": "cycles per pixel"})
        for axis, c in zip(axes, per_axis, strict=True)
    }


def to_dataset(statistics: STStatistics, reductions: str) -> xarray.Dataset:
    """The ``Dataset`` of :meth:`~estel.STStatistics.to_xarray`; ``reductions`` names those that
    were applied, on a tensor product with the blocks averaged, empty for none."""
    xr = _import_xarray()
    _check_size(statistics)
    backend = _registry.backend_named(statistics._backend)
    variables: dict[str, Any] = {}
    coordinates: dict[str, Any] = {}
    for grid in statistics._grids:
        values = np.asarray(backend.to_numpy(statistics.full_grid(grid.name)))
        variables = {**variables, grid.name: ((BATCH_AXIS, *grid.axes), values)}
        # The original positions along each axis, which ``select`` changes: the same in every
        # family that has the axis, since a selection along it leaves the others out.
        coordinates = {
            **coordinates,
            **{
                axis: np.asarray(positions, dtype=np.int64)
                for axis, positions in zip(grid.axes, grid.coords, strict=True)
            },
        }
    coordinates = {**coordinates, **_bin_centers(statistics)}
    dataset: xarray.Dataset = xr.Dataset(
        variables, coords=coordinates, attrs=_attributes(statistics, reductions)
    )
    return dataset
