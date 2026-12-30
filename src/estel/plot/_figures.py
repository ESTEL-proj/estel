"""What the figures of ``estel.plot`` share: the lazy import of matplotlib, the statistics compared
on one figure with their styles and labels, and the average over the batch."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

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
    return {str(label): s for label, s in found.items()}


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
    """The family and its channel pair."""


def family_values(
    stats: STStatistics, family: str, channel: Sequence[int] | None, function: str
) -> FamilyValues:
    """The values of ``family`` for ``channel``, (0, 0) for ``None``, read by the public
    ``select`` and ``full_grid``, whose messages name what to change."""
    chosen = stats.select(family)
    axes = chosen._grid(family).axes
    title = family
    if "c1" in axes and "c2" in axes:
        c1, c2 = (chosen._grid(family).coords[axes.index(a)] for a in ("c1", "c2"))
        pair = (0, 0) if channel is None else channel
        chosen = chosen.select(channel=pair)
        title = f"{family}, channels ({c1[int(pair[0])]}, {c2[int(pair[1])]})"
    elif "c1" in axes or "c2" in axes:
        raise ValueError(
            f"plot.{function}: one channel of these statistics was dropped by select; select a "
            "pair, select(channel=(a, b)), or none, and pass channel=(a, b) here."
        )
    elif channel is not None:
        raise ValueError(
            f"plot.{function}(channel={channel!r}): {family} of these statistics has no channel "
            "pair to choose; leave channel out."
        )
    grid = chosen._grid(family)
    values = np.asarray(chosen._backend_object().to_numpy(chosen.full_grid(family)))
    return FamilyValues(values, grid.axes, grid.coords, grid.n_chunk_axes, title)


def unit(stats: Mapping[str, STStatistics], family: str, function: str) -> str:
    """The unit of ``family``, the same for all the statistics compared, or an error."""

    def one(s: STStatistics) -> str:
        if s._norm != "none":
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


def over_batch(
    label: str, values: NDArray[Any], batch: int | None, function: str
) -> tuple[Curve, Curve]:
    """The real and the imaginary parts of ``values``, ``(Nb, …)``, over the batch: the mean and
    the standard deviation of the elements that have the coefficient, or the element ``batch``."""
    n_batch = values.shape[0]
    if batch is not None:
        if isinstance(batch, bool) or not isinstance(batch, int | np.integer):
            raise TypeError(f"plot.{function}(batch={batch!r}): pass an integer or None.")
        if not 0 <= batch < n_batch:
            name = f" of {label!r}" if label else ""
            raise IndexError(
                f"plot.{function}(batch={batch}): the batch{name} has {n_batch} element(s); pass "
                "one of them, or None for the mean over the batch."
            )
        values = values[batch : batch + 1]
    elif n_batch > 1:
        label = f"{label}: mean ± std of {n_batch}" if label else f"mean ± std of {n_batch}"
    if np.isnan(values).all():
        label = f"{label} (every value is NaN)".strip()

    def curve(x: NDArray[Any]) -> Curve:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # no element: NaN, not drawn
            center = np.nanmean(x, axis=0)
            spread = np.nanstd(x, axis=0, ddof=1) if x.shape[0] > 1 else None
        return Curve(label, center, spread)

    return curve(np.real(values)), curve(np.imag(values))


def set_yscale(axis: Any, yscale: str | None, curves: Sequence[Curve], log: bool) -> None:
    """``yscale`` along y; for ``None``, logarithmic if ``log`` and the values drawn are positive
    and span a factor of 10 at least, linear otherwise."""
    if yscale is None:
        drawn = np.concatenate([np.ravel(c.center) for c in curves])
        drawn = drawn[~np.isnan(drawn)]
        wide = drawn.size and 0 < 10 * drawn.min() <= drawn.max()
        yscale = "log" if log and wide else "linear"
    axis.set_yscale(yscale)


def draw(axis: Any, x: NDArray[np.float64], curve: Curve, rank: int, size: float) -> None:
    """``curve`` at ``x``, in the style of the statistics ``rank``: a gap where it is NaN."""
    color, marker = STYLES[rank]
    axis.errorbar(
        x,
        curve.center,
        yerr=curve.spread,
        label=curve.label,
        color=color,
        marker=marker,
        markersize=size,
        linewidth=1.2 if size > 3 else 0.7,
        elinewidth=0.9 if size > 3 else 0.4,
        capsize=2 if size > 3 else 0,
    )


def finish(figure: Any, axes: Sequence[Any], title: str) -> None:
    """The title, above the panels on the left, one legend beside it when a curve has a label, a
    light grid."""
    for axis in axes:
        axis.grid(True, axis="y", color="0.9", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(title, fontsize=11, x=0.01, horizontalalignment="left")
    handles, labels = axes[0].get_legend_handles_labels()
    shown = [(h, label) for h, label in zip(handles, labels, strict=True) if label]
    if shown:
        # In inches, about: a character is 0.08 wide, the line of an entry 0.6.
        entry = 0.6 + 0.08 * max(len(label) for _, label in shown)
        room = figure.get_size_inches()[0] - 0.1 * len(title)
        figure.legend(
            [h for h, _ in shown],
            [label for _, label in shown],
            loc="outside upper right",
            ncols=int(np.clip(room / entry, 1, len(shown))),
            frameon=False,
            fontsize=9,
        )
