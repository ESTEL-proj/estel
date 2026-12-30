"""``plot.coefficients``: a family of scattering statistics, in every geometry and after every
reduction (register card LF11; the successor of STL's ``ST_Statistics.plot_coeff``).

The full grid of a family has scale axes, then orientation axes, whatever the geometry and the
reductions (``statistics/_grid.py``). The figure follows that alone: one group of points per
combination of scales, the orientations in order inside it, so that nothing here names a
geometry.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..statistics._statistics import STStatistics, _applied
from ._figures import (
    ELL,
    Curve,
    FamilyValues,
    common_title,
    draw,
    faint,
    family_values,
    finish,
    import_pyplot,
    named_statistics,
    of_batch,
    over_batch,
    positive,
    set_yscale,
    symbol,
    unit,
    y_scale,
)

if TYPE_CHECKING:
    import matplotlib.figure

FEW_POINTS = 48
"""Up to this number of points, each has its orientations written under it."""


def coefficients(
    stats: STStatistics | Mapping[str, STStatistics],
    family: str,
    *,
    channel: Sequence[int] | None = None,
    batch: int | None = None,
    yscale: str | None = None,
) -> matplotlib.figure.Figure:
    """The coefficients of one family of scattering statistics, of one or several statistics on
    the same axes: a target and its synthesis, for example.

    Along x, one group of points per combination of scales, labelled with it, and inside a group
    the orientations, the last one varying fastest; the background alternates with the first
    scale. This holds for every geometry (one scale and one orientation per block on a tensor
    product) and for reduced statistics, whose axes the label names. The real and the imaginary
    parts have a panel each; there is no imaginary panel when that part is 0 everywhere, as for
    the auto S1 and S2. The coefficients that do not exist (j1 > j2, or scales without a valid
    pixel) have no place on the axis; one that some of the statistics compared lack is a gap in
    their curves, and so is a NaN, which the legend tells.

    With ``norm="self"`` each statistics is normalised by its own S2: the auto S2 is 1. To compare
    a synthesis with its target, give it the reference of the target,
    ``operator.apply(data, target_stats, norm="ref")``, or compute both with ``norm="none"``. By
    default the operator also divides each map by its standard deviation: a difference of
    amplitude shows only with ``standardize=False`` as well.

    It needs matplotlib, an optional dependency: ``pip install 'estel[plot]'``.

    Parameters
    ----------
    stats : STStatistics or dict of str to STStatistics
        The statistics, or up to 8 of them by label, with the same axes: the same J, L, selection
        and reductions. Select one scale, one orientation or one channel pair by a list,
        ``j=[1]``, or by ``channel`` below: an integer given to ``select`` drops the axis, and the
        figure cannot say which one it was, nor refuse two that differ.
    family : str
        ``"mean"``, ``"var"``, ``"S1"``, ``"S2"``, ``"S3"`` or ``"S4"``; the power spectrum has
        its own figure, ``estel.plot.spectrum``.
    channel : sequence of int or None
        The channel pair ``(a, b)`` of S1 to S4; ``None`` is ``(0, 0)``. ``mean`` and ``var`` show
        every channel.
    batch : int or None
        One element of the batch. By default, the mean over the batch, with the standard
        deviation of its elements as error bars when it has several.
    yscale : str or None
        A scale of matplotlib, ``"linear"``, ``"log"`` or ``"symlog"``. By default, logarithmic
        for S1 and S2 when their values are positive and span a factor of 10, and linear
        otherwise. ``"log"`` leaves out the values that are not positive; ``"symlog"`` keeps them.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, managed by pyplot: ``plt.show()`` displays it, ``plt.close(figure)`` frees it.
    """
    if family == "PS":
        raise ValueError("plot.coefficients('PS'): draw the power spectrum with plot.spectrum.")
    named = named_statistics(stats, "coefficients")
    found = {label: family_values(s, family, channel, "coefficients") for label, s in named.items()}
    first = next(iter(found.values()))
    title = common_title(found, "coefficients")
    # J, L and the reductions too: the same position is a wavelet for one J and the low-pass filter
    # for another, one angle for one L and another for the other. The moments depend on neither.
    plans: dict[str, Any] = {label: s._plan for label, s in named.items()}
    grids: dict[str, Any] = {k: (v.axes, v.coords) for k, v in found.items()}
    if family not in ("mean", "var"):
        grids = {k: (*g, plans[k].J, plans[k].L, named[k]._reductions) for k, g in grids.items()}
    for label, values in found.items():
        if grids[label] != grids[next(iter(found))]:
            raise ValueError(
                f"plot.coefficients: {label!r} and {next(iter(found))!r} have different axes for "
                f"{family} ({_sizes(values, named[label])}; "
                f"{_sizes(first, named[next(iter(found))])}). Compute them with the same J and L, "
                "and give them the same selection and reductions."
            )
    of_unit = unit(named, family, "coefficients")
    kept = {label: of_batch(v.values, batch, "coefficients") for label, v in found.items()}
    groups = _groups(list(found.values()), list(kept.values()))
    parts = [
        over_batch(label, groups.taken(values), found[label].exists[groups.positions])
        for label, values in kept.items()
    ]
    curves = [list(part) for part in zip(*parts, strict=True)]
    imaginary = any((np.nan_to_num(c.center) != 0).any() for c in curves[1])
    panels = curves if imaginary else curves[:1]

    plt = import_pyplot("coefficients")
    n_points = groups.x.size
    width = float(np.clip(0.16 * n_points, 6.4, 14))
    figure, axes = plt.subplots(
        len(panels),
        1,
        sharex=True,
        squeeze=False,
        figsize=(width, 1.4 + 2.6 * len(panels)),
        layout="constrained",
    )
    panel_axes = list(axes[:, 0])
    prefixes = ("Re ", "Im ") if imaginary else ("",)
    for axis, part, prefix in zip(panel_axes, panels, prefixes, strict=True):
        scale = y_scale(yscale, part, log=family in ("S1", "S2"))
        _panel(axis, groups, positive(part) if scale == "log" else part)
        set_yscale(axis, scale, part)
        axis.set_ylabel(f"{prefix}{family} [{of_unit}]")
    note = _lowpass_note(next(iter(named.values())), first.axes[: first.n_chunk_axes], groups)
    _label_x(panel_axes[-1], groups, first, note, width)
    finish(figure, panel_axes, title)
    result: matplotlib.figure.Figure = figure
    return result


def _sizes(values: FamilyValues, stats: STStatistics) -> str:
    """J, L, the reductions and the axes with their positions, for a message."""
    plan: Any = stats._plan

    def positions(c: tuple[int, ...]) -> str:
        if len(c) > 2 and c == tuple(range(c[0], c[0] + len(c))):
            return f"{c[0]}…{c[-1]}"
        return " ".join(map(str, c)) or "none"

    axes = (f"{a} {positions(c)}" for a, c in zip(values.axes, values.coords, strict=True))
    reduced = _applied(stats._reductions)
    return ", ".join([f"J = {plan.J}", f"L = {plan.L}", *([reduced] if reduced else []), *axes])


class _Groups(NamedTuple):
    """The points along x: the coefficients that one of the statistics has, by combination of
    scales."""

    positions: NDArray[np.int64]
    """The position of each point in the flattened full grid."""
    x: NDArray[np.float64]
    """Where each point is drawn, an empty place between two groups."""
    scales: list[tuple[int, ...]]
    """The scales of each group, in their original positions."""
    spans: NDArray[np.float64]
    """``(n_groups, 2)``: the first and the last x of each group."""
    orientations: list[tuple[int, ...]]
    """The orientations of each point."""
    breaks: NDArray[np.int64]
    """The points before which a curve is interrupted."""

    def taken(self, values: NDArray[Any]) -> NDArray[Any]:
        """The points of ``values``, ``(Nb, *shape)``, as ``(Nb, n_points)``."""
        return values.reshape(values.shape[0], -1)[:, self.positions]


def _groups(found: list[FamilyValues], values: list[NDArray[Any]]) -> _Groups:
    """The groups of the coefficients that exist in one of ``found``, whatever their ``values``,
    arrays ``(Nb, *shape)`` that all have the axes of the first."""
    first = found[0]
    k = first.n_chunk_axes
    scales = list(itertools.product(*first.coords[:k]))
    orientations = list(itertools.product(*first.coords[k:]))
    exists = np.any([v.exists for v in found], axis=0)
    rows, columns = np.nonzero(exists.reshape(len(scales), len(orientations)))
    if all(np.isnan(v).all() for v in values):
        raise ValueError(
            f"plot.coefficients: every coefficient of {first.title} is NaN. Look for a NaN in the "
            "data outside the mask, or for a synthesis that diverged."
        )
    kept, group, sizes = np.unique(rows, return_inverse=True, return_counts=True)
    single = bool((sizes == 1).all())
    x = np.arange(rows.size) + (0 if single else 1) * group
    ends = np.cumsum(sizes)
    spans = np.stack([x[ends - sizes], x[ends - 1]], axis=1).astype(np.float64)
    names = [scales[int(row)] for row in kept]
    # A curve joins the orientations of a group, or, where each group is one point, the scales
    # that follow each other: those that differ by the last one only.
    starts = (ends - sizes)[1:]
    if single and first.axes[:1] != ("c",):  # nothing joins two channels
        starts = starts[[a[:-1] != b[:-1] for a, b in itertools.pairwise(names)]]
    return _Groups(
        positions=rows * len(orientations) + columns,
        x=x.astype(np.float64),
        scales=names,
        spans=spans,
        orientations=[orientations[int(c)] for c in columns],
        breaks=starts.astype(np.int64),
    )


def _panel(axis: Any, groups: _Groups, curves: list[Curve]) -> None:
    n_points = groups.x.size
    size = 4.5 if n_points <= FEW_POINTS else 2.0
    # The statistics side by side at each point, so that their error bars do not hide each other.
    step = 0.6 / len(curves) if n_points <= FEW_POINTS else 0.0
    for rank, curve in enumerate(curves):
        x = groups.x + step * (rank - (len(curves) - 1) / 2)
        broken = Curve(
            curve.label,
            np.insert(curve.center, groups.breaks, np.nan),
            None if curve.spread is None else np.insert(curve.spread, groups.breaks, np.nan),
        )
        many = n_points > FEW_POINTS
        draw(axis, np.insert(x, groups.breaks, np.nan), broken, rank, size, nested=many)
    leading = [s[0] if len(s) > 1 else None for s in groups.scales]
    shaded = False
    for value, members in itertools.groupby(range(len(leading)), key=lambda i: leading[i]):
        found = list(members)
        if shaded and value is not None:
            axis.axvspan(
                groups.spans[found[0], 0] - 0.75,
                groups.spans[found[-1], 1] + 0.75,
                color=faint(axis, 0.045),
                linewidth=0,
                zorder=0,
            )
        shaded = not shaded


def _label_x(axis: Any, groups: _Groups, values: FamilyValues, note: str, width: float) -> None:
    """The scales under each group, where there is room for them, the orientations under each
    point when they are few, and the names of both."""
    k = values.n_chunk_axes
    scales, orientations = (tuple(map(symbol, a)) for a in (values.axes[:k], values.axes[k:]))
    if all(len(c) == 1 for c in values.coords[k:]):  # one orientation: nothing to name
        orientations = ()
    few = groups.x.size <= FEW_POINTS and bool(orientations)
    names, middles = [_tuple(s) for s in groups.scales], groups.spans.mean(axis=1)
    # A character is about 0.09 inch wide, a line 0.14 inch high.
    per_inch = (groups.x[-1] - groups.x[0] + 1.5) / (width - 0.9)
    turned = bool((np.diff(middles) < per_inch * (0.09 * max(map(len, names)) + 0.05)).any())
    labelled: list[int] = []
    for i, middle in enumerate(middles):
        if not (turned and labelled) or middle - middles[labelled[-1]] >= 0.14 * per_inch:
            labelled = [*labelled, i]
    points = [_tuple(o) for o in groups.orientations] if few else []
    axis.set_xticks(middles[labelled], [names[i] for i in labelled])
    axis.tick_params(
        axis="x",
        length=0,
        labelsize=7.5 if turned else 9,
        labelrotation=90 if turned else 0,
        # Below the orientations, which are turned when they are several.
        pad=4 + (0 if not few else 12 if len(orientations) == 1 else 5 * max(map(len, points))),
    )
    if few:
        axis.set_xticks(groups.x, points, minor=True)
        # The scales are in the middle of their group, where a point may be: keep its label.
        axis.xaxis.remove_overlapping_locs = False
        axis.tick_params(
            axis="x",
            which="minor",
            length=2,
            labelsize=7,
            labelcolor=faint(axis, 0.6),
            labelrotation=90 if len(orientations) > 1 else 0,
        )
    text = _named(scales) if scales else ""
    if orientations:
        where = "above, in grey" if few else "inside a group, the last one fastest"
        text += f"\n{_named(orientations)} {where}"
    if len(labelled) < len(names):
        text += f"\n({len(labelled)} of the {len(names)} groups are labelled)"
    axis.set_xlabel((text + (f"\n{note}" if note else "")).strip(), fontsize=9)
    axis.set_xlim(groups.x[0] - 0.75, groups.x[-1] + 0.75)


def _named(symbols: tuple[str, ...]) -> str:
    """What the axes ``symbols``, scales or orientations, are, with their names."""
    first, names = symbols[0], ", ".join(symbols)
    plural = "s" if len(symbols) > 1 else ""
    if first == "k":  # scale_cosine
        plural = "s" if len(symbols) > 2 else ""
        return f"harmonic k along the scales, scale difference{plural} {', '.join(symbols[1:])}"
    if any(s.startswith("harmonic") for s in symbols):
        return names
    if all(s.startswith("Δ") for s in symbols):
        return f"orientation difference{plural} {names}"
    if first.startswith(ELL):
        return f"orientation{plural} {names}"
    return f"{'channel' if first == 'c' else 'scale'}{plural} {names}"


def _tuple(values: tuple[int, ...]) -> str:
    return ",".join(map(str, values))


def _lowpass_note(stats: STStatistics, scales: tuple[str, ...], groups: _Groups) -> str:
    """Which position of the axes ``scales`` is the low-pass filter, when one is drawn."""
    J: Any = getattr(stats._plan, "J", None)  # noqa: N806 (maths.md notation)
    lowpass: Any = getattr(stats._plan, "lowpass_blocks", None)
    if lowpass is None:
        lowpass = getattr(stats._plan, "has_lowpass", False)
    if any(a.startswith("j") for a in scales):
        if isinstance(J, tuple):
            held = [
                f"j[{a}] = {n}"
                for a, n in enumerate(J)
                if lowpass[a] and _drawn(groups, [s.endswith(f"[{a}]") for s in scales], n)
            ]
            return f"{', '.join(held)}: the low-pass filter of the block" if held else ""
        if lowpass and _drawn(groups, [True] * len(scales), J):
            return f"j = {J}: the low-pass filter"
        return ""
    cosine = stats._reductions.scale_cosine
    if cosine and lowpass and _drawn(groups, [s == "k" for s in scales], cosine[0]):
        # The entry of k after the harmonics (maths.md M-LOWPASS).
        return f"k = {cosine[0]}: the terms whose last filter is the low-pass filter"
    return ""


def _drawn(groups: _Groups, axes: list[bool], scale: int) -> bool:
    """Whether a group has ``scale`` along one of the scale axes marked in ``axes``."""
    return any(j == scale and on for s in groups.scales for j, on in zip(s, axes, strict=True))
