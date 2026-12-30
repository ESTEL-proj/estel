"""The figures of the pages "1D signals" and "2D fields" of the documentation: when the power
spectrum is right.

    uv run python assets/spectrum/make_figure.py

reads ``spectrum_1d.csv`` and ``spectrum_2d.csv`` and writes ``spectrum_1d.svg`` and
``spectrum_2d.svg``, all beside it, with the standard library alone. The pages,
``docs/user/examples/1d.md`` and ``2d.md``, put the SVG in their HTML, so that its text and its
lines take the colours of the theme (``docs/user/_static/estel.css``, ``.estel-spectrum``); the
colours written in the files are those of the light theme, for a file seen on its own.

``make_tables.py`` computes the tables, and says what their columns are and how the data are drawn.
It is not run at each build of the documentation: it draws 12,000 signals and 8,000 maps.

**What the figures leave out of the tables.** The data that are not periodic and have missing pixels
too, worse than the other cases in most bins on steep spectra, and, in 2D, the pixels missing one by
one: the pages give their largest errors in words. In 2D, the slope -1, where nothing leaks. How far
one signal, or one map, falls alone from the mean: in the captions, for periodic data. The standard
errors, at most 8 % of the mean on the curves drawn, less than the height of a marker.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRONG, MUTED, GRID = "#222832", "#48566b", "#d1d5da"

# The cases drawn, in the order of the legend: (its class, colour, marker). The colours are those
# of the light theme; estel.css holds both themes. The marker, in a box of side 8 centred on 0,
# tells the cases apart without the colours.
CASES = (
    ("periodic", "#257de0", '<circle r="2.6"/>'),
    ("open", "#f47230", '<path d="M-2.5-2.5h5v5h-5z"/>'),
    ("missing", "#00b894", '<path d="M0-3.2 3.1 2.4h-6.2z"/>'),
)

# The layout, in units of the viewBox.
WIDTH, HEIGHT = 760, 306
LEFT, TOP, BOTTOM = 52, 62, 254  # the first panel's left side; the top and bottom of the panels
PANEL, STEP = 192, 236  # the width of a panel, and from one to the next: the rest holds the factors
BETWEEN = 14  # the least height from one factor to the next


@dataclass(frozen=True)
class Figure:
    """What changes from one figure to the other."""

    name: str  # of its table and of its file
    cases: tuple[str, str, str]  # the column ``case``, in the order of ``CASES``
    legend: tuple[str, str, str]
    slopes: tuple[str, str, str]  # the column ``slope``: the true spectrum falls as f^-slope
    f_range: tuple[float, float]
    f_ticks: tuple[float, ...]
    ratio_range: tuple[float, float]
    ratio_ticks: tuple[int, ...]
    alt: str


FIGURES = (
    Figure(
        name="spectrum_1d",
        cases=("periodic", "not periodic", "periodic + missing pixels"),
        legend=("periodic", "not periodic", "periodic, 10 % of the pixels missing"),
        slopes=("1", "2", "3"),
        f_range=(0.005, 0.4),
        f_ticks=(0.01, 0.1),
        ratio_range=(0.5, 600.0),
        ratio_ticks=(1, 10, 100),
        alt=(
            "The spectrum given by ESTEL divided by the true one, against the frequency, in three "
            "panels: true slopes -1, -2 and -3. Periodic signals stay at 1 in the three. Signals "
            "that are not periodic are at 1 at the slope -1, 1.1 to 1.2 at -2, and rise from 4 to "
            "160 at -3. Periodic signals with missing pixels are between 0.8 and 1.05 at -1, and "
            "rise from 0.9 to 4.7 at -2 and from 1 to 400 at -3."
        ),
    ),
    Figure(
        name="spectrum_2d",
        cases=("periodic", "not periodic", "periodic + square holes"),
        legend=("periodic", "not periodic", "periodic, five square holes"),
        slopes=("2", "3", "4"),
        f_range=(0.02, 0.4),
        f_ticks=(0.03, 0.1, 0.3),
        ratio_range=(0.7, 40.0),
        ratio_ticks=(1, 3, 10, 30),
        alt=(
            "The spectrum given by ESTEL divided by the true one, against the frequency, in three "
            "panels: true slopes -2, -3 and -4. Periodic maps stay at 1 in the three. At the slope "
            "-2 the other maps are within 4 % of 1. At -3, maps that are not periodic are 1.2 "
            "times too high but in the last bin, and periodic maps with five square holes rise "
            "from 1 to 1.16. At -4, maps that are not periodic rise from 3.5 to 26 and fall to 2 "
            "in the last bin, and periodic maps with holes rise from 1.1 to 4.8."
        ),
    ),
)


def read_table(name: str) -> dict[tuple[str, str], list[tuple[float, float]]]:
    """(slope, case): the (frequency, mean ratio) of its bins, by increasing frequency."""
    curves: dict[tuple[str, str], list[tuple[float, float]]] = {}
    with (HERE / f"{name}.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            point = (float(row["frequency"]), float(row["mean"]))
            curves.setdefault((row["slope"], row["case"]), []).append(point)
    return curves


def scale(value: float, bounds: tuple[float, float], start: float, end: float) -> float:
    """The place of ``value`` between ``start`` and ``end``, on a logarithmic axis."""
    low, high = bounds
    if not low <= value <= high:
        raise ValueError(f"{value} is outside the axis {bounds} of the figure: widen it.")
    return start + (end - start) * math.log(value / low) / math.log(high / low)


def text(x: float, y: float, words: str, anchor: str = "start", strong: bool = False) -> str:
    """A text in the strong or the muted ink of the page."""
    ink = f'class="strong" fill="{STRONG}"' if strong else f'fill="{MUTED}"'
    return f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" {ink}>{words}</text>'


def line(figure: Figure, kind: str, colour: str, points: str) -> str:
    """A curve, a marker on each of its points."""
    marker = f"url(#{figure.name.replace('_', '-')}-{kind})"
    ends = " ".join(f'marker-{end}="{marker}"' for end in ("start", "mid", "end"))
    return (
        f'<polyline class="{kind}" stroke="{colour}" stroke-width="1.8" {ends} points="{points}"/>'
    )


def factors(figure: Figure, right: float, largest: list[float]) -> list[str]:
    """The largest value of each curve that is too high by more than a tenth, at its height or
    under the one before, on the right of the panel."""
    out, y = [], -math.inf
    for ratio in sorted((r for r in largest if r > 1.1), reverse=True):
        y = max(y + BETWEEN, scale(ratio, figure.ratio_range, BOTTOM, TOP) + 4)
        words = f"{ratio:.3g}" if ratio < 2 else f"{float(f'{ratio:.2g}'):g}"
        out.append(text(right + 3, round(y, 1), f"{words}\N{MULTIPLICATION SIGN}", strong=True))
    return out


def panel(figure: Figure, left: float, slope: str, curves: dict) -> list[str]:
    """One true slope: its axes, its curves and their factors."""
    right = left + PANEL
    out = [text(left, TOP - 10, f"true slope \N{MINUS SIGN}{slope}", strong=True)]
    for ratio in figure.ratio_ticks:
        y = scale(ratio, figure.ratio_range, BOTTOM, TOP)
        ink = f'class="axis" stroke="{MUTED}"' if ratio == 1 else f'stroke="{GRID}"'
        out.append(f'<path {ink} d="M{left:g} {y:.1f}H{right:g}"/>')
    out.append(f'<path class="axis" stroke="{MUTED}" d="M{left:g} {BOTTOM}H{right:g}"/>')
    for f in figure.f_ticks:
        x = scale(f, figure.f_range, left, right)
        out.append(f'<path class="axis" stroke="{MUTED}" d="M{x:.1f} {BOTTOM}v4"/>')
        out.append(text(round(x, 1), BOTTOM + 17, f"{f:g}", "middle"))
    drawn = list(zip(figure.cases, CASES, strict=True))
    for case, (kind, colour, _) in reversed(drawn):  # the reference case, periodic, on top
        places = (
            (scale(f, figure.f_range, left, right), scale(r, figure.ratio_range, BOTTOM, TOP))
            for f, r in curves[slope, case]
        )
        out.append(line(figure, kind, colour, " ".join(f"{x:.1f},{y:.1f}" for x, y in places)))
    largest = [max(ratio for _, ratio in curves[slope, case]) for case in figure.cases]
    return out + factors(figure, right, largest)


def draw(figure: Figure) -> str:
    curves = read_table(figure.name)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
        f'aria-label="{figure.alt}" font-family="sans-serif" font-size="14" fill="none">',
        f"<!-- Made by assets/spectrum/make_figure.py from {figure.name}.csv: change them, not "
        "this file. docs/user/_static/estel.css gives it the colours of the page's theme. -->",
        "<defs>",
    ]
    for kind, colour, shape in CASES:
        out.append(
            f'<marker id="{figure.name.replace("_", "-")}-{kind}" class="{kind}" '
            'viewBox="-4 -4 8 8" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" '
            f'fill="{colour}">{shape}</marker>'
        )
    out.append("</defs>")
    x = float(LEFT)
    for (kind, colour, _), words in zip(CASES, figure.legend, strict=True):
        out.append(line(figure, kind, colour, f"{x:g},14 {x + 12:g},14 {x + 24:g},14"))
        out.append(text(x + 32, 18, words))
        x += 32 + 7.2 * len(words) + 24  # about the width of a letter
    for ratio in figure.ratio_ticks:
        y = scale(ratio, figure.ratio_range, BOTTOM, TOP)
        out.append(text(LEFT - 8, round(y + 4, 1), f"{ratio}", "end"))
    exact = scale(1, figure.ratio_range, BOTTOM, TOP)
    out.append(text(LEFT + 4, round(exact - 10, 1), "1: exact"))
    middle = (TOP + BOTTOM) / 2
    out.append(
        f'<text transform="translate(14 {middle:g})rotate(-90)" text-anchor="middle" '
        f'fill="{MUTED}">spectrum / true spectrum</text>'
    )
    for i, slope in enumerate(figure.slopes):
        out.extend(panel(figure, LEFT + i * STEP, slope, curves))
    out.append(text(LEFT + STEP + PANEL / 2, HEIGHT - 8, "frequency (cycles per pixel)", "middle"))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    for figure in FIGURES:
        path = HERE / f"{figure.name}.svg"
        path.write_text(draw(figure), encoding="utf-8")
        print(f"{path.name}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
