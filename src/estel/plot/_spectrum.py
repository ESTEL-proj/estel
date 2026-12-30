"""``plot.spectrum``: the power spectrum of 1D and 2D data and of their tensor products (register
card LF11; the successor of STL's ``plot_cross_spectrum``)."""

from __future__ import annotations

import itertools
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
    set_yscale,
    unit,
)

if TYPE_CHECKING:
    import matplotlib.figure


def spectrum(
    stats: STStatistics | Mapping[str, STStatistics],
    *,
    channel: Sequence[int] | None = None,
    block: int = 0,
    batch: int | None = None,
    yscale: str | None = None,
) -> matplotlib.figure.Figure:
    """The power spectrum of one or several statistics on the same axes, against the centres of
    its bins, in cycles per pixel: the family ``"PS"`` against ``STStatistics.bin_centers``.

    On a tensor product, the frequency of ``block`` is along x, and there is one panel per bin of
    the other blocks, all with the same axes. The low-pass bin of a block, at the frequency 0, has
    no place on a logarithmic axis: it is drawn apart, on the left, with the label 0.

    With ``norm="self"`` a spectrum is divided by itself, and the auto spectra are 1 in every bin:
    compute the statistics with ``norm="none"`` to see them, or those of a synthesis with
    ``norm="ref"`` to see its ratio to the target. By default the operator divides each map by its
    standard deviation: a difference of amplitude shows only with ``standardize=False`` as well.
    The spectrum of HEALPix data is not in ESTEL yet.

    It needs matplotlib, an optional dependency: ``pip install 'estel[plot]'``.

    Parameters
    ----------
    stats : STStatistics or dict of str to STStatistics
        The statistics, or up to 8 of them by label. Each curve is at its own bins; the blocks of
        tensor products other than ``block`` have the same ones.
    channel : sequence of int or None
        The channel pair ``(a, b)``: an auto spectrum for a = b, a cross spectrum otherwise.
        ``None`` is ``(0, 0)``.
    block : int
        On a tensor product, the position of the block whose frequency is along x.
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
    centers = {label: _centers(s) for label, s in named.items()}
    first = next(iter(centers.values()))
    if isinstance(block, bool) or not isinstance(block, int | np.integer):
        raise TypeError(f"plot.spectrum(block={block!r}): pass the position of a block.")
    if not 0 <= block < len(first):
        raise ValueError(
            f"plot.spectrum(block={block}): these statistics have {len(first)} block(s); pass a "
            f"position between 0 and {len(first) - 1}."
        )
    others = [c for a, c in enumerate(first) if a != block]
    for label, found in centers.items():
        rest = [c for a, c in enumerate(found) if a != block]
        if len(rest) != len(others) or not all(
            a.shape == b.shape and np.allclose(a, b) for a, b in zip(rest, others, strict=True)
        ):
            raise ValueError(
                f"plot.spectrum: {label!r} and {next(iter(centers))!r} have other blocks, or other "
                "bins along the blocks that make the panels. Compute them with the same blocks, J, "
                "Jmin and n_bins."
            )
    of_unit = unit(named, "PS", "spectrum")
    values = {label: family_values(s, "PS", channel, "spectrum") for label, s in named.items()}
    title = common_title(values, "spectrum")
    # One row of ``joint`` per panel; along x, the bins in the order of their frequency.
    joint = list(itertools.product(*(range(c.size) for c in others)))
    curves: list[tuple[NDArray[np.float64], Curve]] = []
    for label, found in centers.items():
        order = np.argsort(found[block])
        moved = np.moveaxis(values[label].values, 1 + block, -1)
        # Real for every pair (maths.md M-PS-2D).
        kept = of_batch(moved, batch, "spectrum")
        real, _ = over_batch(label, kept.reshape(kept.shape[0], len(joint), -1)[..., order])
        curves.append((found[block][order], real))

    plt = import_pyplot("spectrum")
    columns = min(len(joint), 4)
    rows = -(-len(joint) // columns)
    single = len(joint) == 1
    figure, grid = plt.subplots(
        rows,
        columns,
        sharex=True,
        sharey=True,
        squeeze=False,
        figsize=(6.4, 4) if single else (1 + 2.6 * columns, 1.2 + 2 * rows),
        layout="constrained",
    )
    axes = list(grid.flat)
    for unused in axes[len(joint) :]:
        unused.set_visible(False)
    axes = axes[: len(joint)]
    zero = _place_of_zero([frequency for frequency, _ in curves])
    for panel, (axis, bins) in enumerate(zip(axes, joint, strict=True)):
        for rank, (frequency, curve) in enumerate(curves):
            _curve(axis, frequency, _row(curve, panel), rank, zero, 4.5 if single else 3.5)
        others_at = [a for a in range(len(first)) if a != block]
        axis.set_title(
            ", ".join(
                f"block {a}: " + (f"{c[b]:.3g}" if c[b] > 0 else "0 (low-pass)")
                for a, c, b in zip(others_at, others, bins, strict=True)
            ),
            fontsize=9,
        )
    set_yscale(axes[0], yscale, [curve for _, curve in curves], log=True)
    _frequency_axis(axes, curves[0][0], zero)
    for axis in axes[-columns:]:  # the last panel of each column, under which nothing is drawn
        axis.tick_params(axis="x", labelbottom=True)
    for axis in axes:
        if axis.get_subplotspec().is_first_col():
            axis.set_ylabel(f"PS [{of_unit}]")
    where = f"frequency of the block {block}" if len(first) > 1 else "frequency"
    if single:
        axes[0].set_xlabel(f"{where} (cycles per pixel)")
    else:
        figure.supxlabel(
            f"{where} (cycles per pixel); above each panel, that of the other block"
            f"{'s' if len(others) > 1 else ''}",
            fontsize=10,
        )
    finish(figure, axes, title)
    result: matplotlib.figure.Figure = figure
    return result


def _centers(stats: STStatistics) -> tuple[NDArray[np.float64], ...]:
    """The centres of the bins, one array per block, one for data that are no product."""
    found = stats.bin_centers
    return found if isinstance(found, tuple) else (found,)


def _row(curve: Curve, panel: int) -> Curve:
    return Curve(
        curve.label,
        curve.center[panel],
        None if curve.spread is None else curve.spread[panel],
    )


def _place_of_zero(frequencies: list[NDArray[np.float64]]) -> float | None:
    """Where the bin of frequency 0 is drawn on the logarithmic axis, an octave below the first
    positive centre; ``None`` without such a bin."""
    joined = np.concatenate(frequencies)
    if (joined > 0).all():
        return None
    return float(np.min(joined[joined > 0])) / 2


def _curve(
    axis: Any,
    frequency: NDArray[np.float64],
    curve: Curve,
    rank: int,
    zero: float | None,
    size: float,
) -> None:
    """``curve`` against ``frequency``, its point of frequency 0 at ``zero`` and not joined."""
    n_zero = int((frequency == 0).sum())
    x = np.insert(np.where(frequency > 0, frequency, zero or np.nan), n_zero, np.nan)
    draw(
        axis,
        x,
        Curve(
            curve.label,
            np.insert(curve.center, n_zero, np.nan),
            None if curve.spread is None else np.insert(curve.spread, n_zero, np.nan),
        ),
        rank,
        size,
    )


def _frequency_axis(axes: list[Any], centers: NDArray[np.float64], zero: float | None) -> None:
    """The logarithmic axis of the frequencies that the panels share, with a tick per octave from
    1/2 cycle per pixel down, or at the ``centers`` of the bins when these are less than three, and
    one for the frequency 0."""
    axis = axes[0]
    axis.set_xscale("log")
    low, high = axis.get_xlim()
    ticks = [t for t in (0.5 / 2**n for n in range(40)) if low <= t <= high]
    if zero is not None:
        ticks = [t for t in ticks if t > 1.3 * zero]
    if len(ticks) < 3:
        positive = centers[centers > 0]
        # All of them have no room in a small panel: its first and its last.
        ticks = [float(c) for c in (positive if len(axes) == 1 else positive[[0, -1]])]
    ticks = ticks[:: max(1, -(-len(ticks) // 6))]
    labels = [f"{t:.3g}" for t in ticks]
    for panel in axes:
        panel.set_xticks(
            ticks if zero is None else [zero, *ticks], labels if zero is None else ["0", *labels]
        )
        panel.set_xticks([], minor=True)
        if zero is not None:
            panel.axvline(zero * 2**0.5, color="0.6", linewidth=0.8, linestyle=":")
        panel.tick_params(axis="x", labelsize=8)
