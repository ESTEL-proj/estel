"""``plot.spectrum``: the power spectrum of 1D and 2D data (register card LF11; the successor of
STL's ``plot_cross_spectrum``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ..statistics._statistics import STStatistics
from ._figures import (
    Curve,
    common_title,
    draw,
    family_values,
    finish,
    import_pyplot,
    named_statistics,
    of_batch,
    over_batch,
    positive,
    set_yscale,
    unit,
    y_scale,
)

if TYPE_CHECKING:
    import matplotlib.figure


def spectrum(
    stats: STStatistics | Mapping[str, STStatistics],
    *,
    channel: Sequence[int] | None = None,
    batch: int | None = None,
    yscale: str | None = None,
) -> matplotlib.figure.Figure:
    """The power spectrum of one or several statistics on the same axes, against the centres of
    its bins, in cycles per pixel: the family ``"PS"`` against ``STStatistics.bin_centers``.

    With ``norm="self"`` a spectrum is divided by itself, and the auto spectra are 1 in every bin:
    compute the statistics with ``norm="none"`` to see them, or those of a synthesis with
    ``norm="ref"`` to see its ratio to the target. By default the operator divides each map by its
    standard deviation: a difference of amplitude shows only with ``standardize=False`` as well.
    The spectra of HEALPix data and of tensor products are not in ESTEL yet.

    It needs matplotlib, an optional dependency: ``pip install 'estel[plot]'``.

    Parameters
    ----------
    stats : STStatistics or dict of str to STStatistics
        The statistics, or up to 8 of them by label. Each curve is at its own bins.
    channel : sequence of int or None
        The channel pair ``(a, b)``: an auto spectrum for a = b, a cross spectrum otherwise.
        ``None`` is ``(0, 0)``.
    batch : int or None
        One element of the batch. By default, the mean over the batch, with the standard
        deviation of its elements as error bars when it has several.
    yscale : str or None
        A scale of matplotlib, ``"linear"``, ``"log"`` or ``"symlog"``. By default, logarithmic
        when the values are positive and span a factor of 10, and linear otherwise: a cross
        spectrum may be negative. ``"log"`` leaves out the values that are not positive;
        ``"symlog"`` keeps them.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, managed by pyplot: ``plt.show()`` displays it, ``plt.close(figure)`` frees it.
    """
    named = named_statistics(stats, "spectrum")
    centers = {label: s.bin_centers for label, s in named.items()}
    of_unit = unit(named, "PS", "spectrum")
    values = {label: family_values(s, "PS", channel, "spectrum") for label, s in named.items()}
    title = common_title(values, "spectrum")
    curves: list[tuple[NDArray[np.float64], Curve]] = []
    for label, found in centers.items():
        order = np.argsort(found)
        # Real for every pair (maths.md M-PS-2D).
        kept = of_batch(values[label].values, batch, "spectrum")
        real, _ = over_batch(label, kept[..., order], values[label].exists[order])
        curves.append((found[order], real))

    plt = import_pyplot("spectrum")
    figure, axis = plt.subplots(figsize=(6.4, 4), layout="constrained")
    drawn = [curve for _, curve in curves]
    scale = y_scale(yscale, drawn, log=True)
    if scale == "log":
        drawn = positive(drawn)
    for rank, ((frequency, _), curve) in enumerate(zip(curves, drawn, strict=True)):
        draw(axis, frequency, curve, rank, 4.5, nested=True)
    set_yscale(axis, scale, drawn)
    _frequency_axis(axis, curves[0][0])
    axis.set_xlabel("frequency (cycles per pixel)")
    axis.set_ylabel(f"PS [{of_unit}]")
    finish(figure, [axis], title)
    result: matplotlib.figure.Figure = figure
    return result


def _frequency_axis(axis: Any, centers: NDArray[np.float64]) -> None:
    """The logarithmic axis of the frequencies, with a tick per octave from 1/2 cycle per pixel
    down, or at the ``centers`` of the bins when these are less than three."""
    axis.set_xscale("log")
    low, high = axis.get_xlim()
    ticks = [t for t in (0.5 / 2**n for n in range(40)) if low <= t <= high]
    if len(ticks) < 3:
        ticks = [float(c) for c in centers]
    ticks = ticks[:: max(1, -(-len(ticks) // 6))]
    axis.set_xticks(ticks, [f"{t:.3g}" for t in ticks])
    axis.set_xticks([], minor=True)
    axis.tick_params(axis="x", labelsize=8)
