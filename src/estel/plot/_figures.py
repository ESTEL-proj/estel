"""What the figures of ``estel.plot`` share: the lazy import of matplotlib, the statistics compared
on one figure with their styles and labels, and the average over the batch."""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..statistics._grid import FamilyGrid
from ..statistics._statistics import STStatistics

STYLES = (
    ("#257de0", "o"),
    ("#f47230", "s"),
    ("#00b894", "^"),
    ("#f2a600", "D"),
    ("#ee7fac", "v"),
    ("#008a17", "P"),
    ("#6a4ce2", "X"),
    ("#ec4647", "*"),
)
"""The colour and the marker of each of the statistics compared, in order: colours whose neighbours
stay apart for the common forms of colour blindness, and a marker so that none rests on colour."""

QUADRATIC = ("var", "S2", "S3", "S4", "PS")
"""The families of degree 2 in the data; ``mean`` and ``S1`` are of degree 1."""


def faint(axis: Any, opacity: float) -> tuple[Any, float]:
    """The colour of the labels of ``axis``, that of the style in use, at ``opacity``: a grey on a
    light background and on a dark one."""
    return axis.xaxis.label.get_color(), opacity


def import_pyplot(function: str) -> Any:
    """``matplotlib.pyplot``, or an ``ImportError`` that says how to install matplotlib."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        if (error.name or "").split(".")[0] != "matplotlib":
            raise
        raise ImportError(
            f"estel.plot.{function} needs matplotlib, which is not installed. Install it with "
            "pip install 'estel[plot]'."
        ) from error
    return plt


def named_statistics(stats: Any, function: str) -> dict[str, STStatistics]:
    """The statistics to draw by label, the empty label for statistics given alone."""
    found = {"": stats} if isinstance(stats, STStatistics) else stats
    if not isinstance(found, Mapping) or not all(
        isinstance(s, STStatistics) for s in found.values()
    ):
        raise TypeError(
            f"plot.{function}: pass STStatistics, or a dict of them by label to compare them, for "
            f"example {{'target': stats, 'synthesis': others}}; got {type(stats).__name__}."
        )
    if not 1 <= len(found) <= len(STYLES):
        raise ValueError(
            f"plot.{function}: a figure compares 1 to {len(STYLES)} statistics, got {len(found)}."
        )
    if found is stats and any(not str(label) or str(label)[0] == "_" for label in found):
        raise ValueError(
            f"plot.{function}: the labels {list(found)} are written in the legend; give each a "
            "name that does not start with '_', which matplotlib leaves out."
        )
    named = {str(label): s for label, s in found.items()}
    if len(named) < len(found):
        raise ValueError(f"plot.{function}: two labels of {list(found)} read the same; rename one.")
    return named


def position(name: str, value: Any, size: int, function: str) -> int:
    """``value``, an integer between 0 and ``size - 1``, or an error that says so."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"plot.{function}({name}={value!r}): pass an integer.")
    if not 0 <= value < size:
        raise IndexError(
            f"plot.{function}({name}={value}): there {'is' if size == 1 else 'are'} {size}; pass a "
            f"position between 0 and {size - 1}."
        )
    return int(value)


class FamilyValues(NamedTuple):
    """One family of one channel pair, on its full grid."""

    values: NDArray[Any]
    """``(Nb, *shape)``, NaN where no coefficient exists."""
    axes: tuple[str, ...]
    """The names of the axes after the batch axis, without the channels of a pair."""
    coords: tuple[tuple[int, ...], ...]
    """The original positions along each axis."""
    n_chunk_axes: int
    """How many of :attr:`axes`, the first ones, are scales; the others are orientations."""
    title: str
    """The family, its channel pair and the orientation selected alone: the same for the
    statistics compared."""
    exists: NDArray[np.bool_]
    """The coefficients that exist, whatever their value: the full grid flattened."""


def _exists(grid: FamilyGrid) -> NDArray[np.bool_]:
    """The entries of the full grid of ``grid`` that are coefficients, flattened."""
    shape = grid.chunk_shape
    found = np.zeros((int(np.prod(shape, dtype=np.int64)), grid.n_orientations), dtype=bool)
    rows = np.ravel_multi_index(tuple(grid.chunks.T), shape) if shape else np.zeros(1, dtype=int)
    found[rows] = grid.exists[grid.kinds]
    return found.reshape(-1)


_AXIS = re.compile(r"(h?)(d?)([a-z])(\d?)(\[\d+\])?")
ELL = "\N{SCRIPT SMALL L}"


def symbol(axis: str) -> str:
    """The name of an axis of the full grid as the figure writes it, with a script l for the
    orientations: ``dl2`` is the difference Δ of l2, ``hdl3`` the harmonic of Δ of l3, ``j[0]`` the
    scale of the block 0."""
    match = _AXIS.fullmatch(axis)
    if match is None:
        return axis
    harmonic, difference, letter, number, block = match.groups(default="")
    name = ("Δ" if difference else "") + (ELL if letter == "l" else letter) + number + block
    return f"harmonic of {name}" if harmonic else name


def family_values(
    stats: STStatistics, family: str, channel: Sequence[int] | None, function: str
) -> FamilyValues:
    """The values of ``family`` for ``channel``, (0, 0) for ``None``, read by the public
    ``select`` and ``full_grid``, whose messages name what to change."""
    chosen = stats.select(family)
    grid = chosen._grid(family)
    if not grid.n_chunks:
        raise ValueError(
            f"plot.{function}: these statistics hold no coefficient of {family}. Look at the "
            "scales and the channels that select kept: the scales of a coefficient are in "
            "increasing order, j1 ≤ j2 ≤ j3."
        )
    pair = ""
    if "c1" in grid.axes and "c2" in grid.axes:
        both: Any = (0, 0) if channel is None else channel
        if not isinstance(both, Sequence) or isinstance(both, str) or len(both) != 2:
            raise ValueError(f"plot.{function}(channel={channel!r}): pass a pair, channel=(a, b).")
        labels = [grid.coords[grid.axis(name)] for name in ("c1", "c2")]
        c1, c2 = (
            position("channel", c, len(x), function) for c, x in zip(both, labels, strict=True)
        )
        conjugate = bool((grid.chunks[:, :2] == (c2, c1)).all(axis=1).any())
        chosen = chosen.select(channel=(c1, c2))
        grid = chosen._grid(family)
        pair = f", channels ({labels[0][c1]}, {labels[1][c2]})"
        if not grid.n_chunks:
            raise ValueError(
                f"plot.{function}: {family} of the{pair[1:]} is not computed. "
                + (
                    f"Pass channel=({c2}, {c1}): it is its conjugate (maths.md M-CHAN)."
                    if conjugate
                    else "Pass another pair, or compute it with the cross_matrix of the operator."
                )
            )
    elif "c1" in grid.axes or "c2" in grid.axes:
        raise ValueError(
            f"plot.{function}: one channel of these statistics was dropped by select; select a "
            "pair, select(channel=(a, b)), or none, and pass channel=(a, b) here."
        )
    elif channel is not None:
        raise ValueError(
            f"plot.{function}(channel={channel!r}): {family} of these statistics has no channel "
            "pair to choose; leave channel out."
        )
    # An orientation selected alone, l=[1], is on no axis: the title names it.
    k, L = grid.n_chunk_axes, chosen._plan.L  # noqa: N806 (maths.md notation)

    def several(axis: str) -> bool:
        """Whether the data, or the block that ``axis`` names, have several orientations."""
        return (L[int(axis.split("[")[1][:-1])] if isinstance(L, tuple) else L) > 1

    turned = "".join(
        f", {symbol(a)} = {c[0]}"
        for a, c in zip(grid.axes[k:], grid.coords[k:], strict=True)
        if len(c) == 1 and several(a)
    )
    values = np.asarray(chosen._backend_object().to_numpy(chosen.full_grid(family)))
    return FamilyValues(
        values,
        grid.axes,
        grid.coords,
        grid.n_chunk_axes,
        f"{family}{pair}{turned}",
        _exists(grid),
    )


def common_title(found: Mapping[str, FamilyValues], function: str) -> str:
    """The title of the values compared, or an error when they are not the same coefficients."""
    titles = {label: v.title for label, v in found.items()}
    if len(set(titles.values())) > 1:
        raise ValueError(
            f"plot.{function}: these statistics hold different coefficients ("
            + "; ".join(f"{label}: {title}" for label, title in titles.items())
            + "). Give them the same selection."
        )
    return next(iter(titles.values()))


def unit(stats: Mapping[str, STStatistics], family: str, function: str) -> str:
    """The unit of ``family``, the same for all the statistics compared, or an error."""

    def one(s: STStatistics) -> str:
        if s._norm != "none" and family != "mean":  # M-NORM leaves the mean as it is
            return "normalised"
        data = "standardised data" if s._plan.standardize else "data"
        return f"{data}²" if family in QUADRATIC else data

    units = {label: one(s) for label, s in stats.items()}
    if len(set(units.values())) > 1:
        raise ValueError(
            f"plot.{function}: these statistics have different units ("
            + ", ".join(f"{label}: {u}" for label, u in units.items())
            + "), so their values do not compare. Compute them with the same standardize and norm, "
            "for example apply(synthesis, ref=target_stats, norm='ref') against a target with "
            "norm='self', or norm='none' for both."
        )
    return next(iter(units.values()))


class Curve(NamedTuple):
    """The values of one of the statistics compared, over its batch."""

    label: str
    center: NDArray[np.float64]
    """The mean over the batch, or the one element."""
    spread: NDArray[np.float64] | None
    """The standard deviation over the batch (n - 1), NaN where fewer than two elements have the
    coefficient; ``None`` for one element."""


def of_batch(values: NDArray[Any], batch: int | None, function: str) -> NDArray[Any]:
    """The element ``batch`` of ``values``, ``(1, …)``, or all of them for ``None``."""
    if batch is None:
        return values
    kept = position("batch", batch, values.shape[0], function)
    return values[kept : kept + 1]


def over_batch(label: str, values: NDArray[Any], exists: NDArray[np.bool_]) -> tuple[Curve, Curve]:
    """The real and the imaginary parts of ``values``, ``(Nb, …)``: the mean and the standard
    deviation over the elements that have each coefficient. The label says how many elements
    there are, and where a coefficient that ``exists`` is NaN: in an element everywhere, or at some
    points, in some elements or in all of them."""
    n_batch = values.shape[0]
    present = ~np.isnan(values.reshape(n_batch, -1))
    counts = present.sum(axis=0)
    lost = bool((exists.reshape(-1) & (counts == 0)).any())
    n_valid = int(present.any(axis=1).sum())
    if not n_valid:
        label = f"{label} (every value is NaN)".strip()
    elif n_batch > 1:
        how = f"mean ± std of {n_valid}"
        if n_valid < n_batch:
            how += f" ({n_batch - n_valid} of {n_batch} all NaN)"
        if ((counts > 0) & (counts < n_valid)).any():
            how += ", fewer at some points"
        if lost:
            how += ", NaN at some points"
        label = f"{label}: {how}" if label else how
    elif lost:
        label = f"{label} (NaN at some points)" if label else "NaN at some points"

    def curve(x: NDArray[Any]) -> Curve:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # no element: NaN, not drawn
            center = np.nanmean(x, axis=0)
            spread = np.nanstd(x, axis=0, ddof=1) if n_batch > 1 else None
        return Curve(label, center, spread)

    return curve(np.real(values)), curve(np.imag(values))


def _drawn(curves: Sequence[Curve]) -> NDArray[np.float64]:
    drawn = np.concatenate([np.ravel(c.center) for c in curves])
    return drawn[~np.isnan(drawn)]


def y_scale(yscale: str | None, curves: Sequence[Curve], log: bool) -> str:
    """``yscale``; for ``None``, logarithmic if ``log`` and the values drawn are positive and span a
    factor of 10 at least, linear otherwise."""
    if yscale is not None:
        return yscale
    drawn = _drawn(curves)
    wide = drawn.size and 0 < 10 * float(np.min(drawn)) <= float(np.max(drawn))
    return "log" if log and wide else "linear"


def positive(curves: Sequence[Curve]) -> list[Curve]:
    """``curves`` without their values that are not positive, which a logarithmic axis would draw
    at the bottom of the panel, as if they were small."""
    return [c._replace(center=np.where(c.center > 0, c.center, np.nan)) for c in curves]


def set_yscale(axis: Any, yscale: str, curves: Sequence[Curve]) -> None:
    """``yscale`` along y. Values equal up to rounding, an auto S2 normalised by itself for example,
    are drawn as equal: the axis does not magnify them."""
    drawn = _drawn(curves)
    axis.set_yscale(yscale)
    if yscale == "linear" and drawn.size:
        axis.ticklabel_format(axis="y", useOffset=False)
        middle, largest = float(drawn.mean()), float(np.abs(drawn).max())
        if np.ptp(drawn) < 1e-5 * largest and all(
            c.spread is None or not (c.spread > 1e-5 * largest).any() for c in curves
        ):
            axis.set_ylim(middle - 0.1 * largest, middle + 0.1 * largest)


def draw(
    axis: Any, x: NDArray[np.float64], curve: Curve, rank: int, size: float, nested: bool
) -> None:
    """``curve`` at ``x``, in the style of the statistics ``rank``: a gap where it is NaN. The
    first statistics are on top. ``nested``, for curves at the same ``x``, each is thicker than the
    one above it, up to the fifth, so that curves that agree are all seen. The lines are thin where
    points are many, ``size`` 3 or less."""
    color, marker = STYLES[rank]
    dense = size <= 3
    wider = min(rank, 4) if nested else 0
    axis.errorbar(
        x,
        curve.center,
        yerr=curve.spread,
        label=curve.label,
        color=color,
        marker=marker,
        markersize=size + 1.6 * wider,
        linewidth=(0.7 if dense else 1.2) + 1.1 * wider,
        elinewidth=0.4 if dense else 0.9,
        capsize=0 if dense else 2,
        zorder=3 - 0.1 * rank,
    )


def finish(figure: Any, axes: Sequence[Any], title: str) -> None:
    """The title, above the panels on the left, one legend beside it when a curve has a label, a
    light grid."""
    for axis in axes:
        axis.grid(True, axis="y", color=faint(axis, 0.1), linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(title, fontsize=11, x=0.01, horizontalalignment="left")
    handles, labels = axes[0].get_legend_handles_labels()
    shown = [(h, label) for h, label in zip(handles, labels, strict=True) if label]
    if shown:
        # In inches, about: a character is 0.08 wide, the line of an entry 0.6.
        entry = 0.6 + 0.08 * max(len(label) for _, label in shown)
        room = figure.get_size_inches()[0] - 0.1 * len(title)
        columns = int(np.clip(room / entry, 1, len(shown)))
        rows = -(-len(shown) // columns)
        figure.set_figheight(figure.get_size_inches()[1] + 0.2 * (rows - 1))
        figure.legend(
            [h for h, _ in shown],
            [label for _, label in shown],
            loc="outside upper right",
            ncols=columns,
            frameon=False,
            fontsize=9,
        )
