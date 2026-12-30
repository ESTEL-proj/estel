"""The figure of the page "1D signals" of the documentation: when the power spectrum is right.

    uv run python assets/spectrum/make_figure.py

reads ``spectrum_1d.csv`` and writes ``spectrum_1d.svg``, both beside it, with the standard library
alone. The page, ``docs/user/examples/1d.md``, puts the SVG in its HTML, so that its text and its
lines take the colours of the theme (``docs/user/_static/estel.css``, ``.estel-spectrum``); the
colours written in the file are those of the light theme, for the file seen on its own.

**The table.** It is not computed here, nor at each build of the documentation: it takes 12,000
signals. Each row is one bin of the spectrum, of centre ``frequency`` in cycles per pixel, for one
true spectrum f^-``slope`` and one kind of signal, ``case``. ``mean`` is the mean over 1,000 signals
of the spectrum ESTEL gives divided by the true one, averaged over the bin as maths.md M-PS-1D says;
``standard_error`` is that of this mean; ``p16`` and ``p84`` are the percentiles of the same ratio
over the signals, that is how far one signal alone falls.

- The signals are Gaussian, of 512 pixels. Those that are not periodic are cut from a periodic axis
  16 times longer, and given with ``pbc=False``.
- The missing pixels are 10 % of the signal, one gap of 5 % and 5 % scattered, at 10 random places
  for 100 signals each; the standard error is then that of the 10 means.
- The spectrum is that of ``STOperator`` at its defaults, but ``standardize=False``.

The script that computed it on 30 December 2026, with its seeds (about 20 s on a laptop), is
https://github.com/ESTEL-proj/estel/blob/0d0c7200a803066666faaf5f4af1536838a509c7/spectrum_1d.py
Compute it again when the estimators of the spectrum change.

**What the figure leaves out.** The signals that are neither periodic nor complete, which are worse
than both: the caption of the page gives their numbers. The standard errors, at most 8 % of the
mean, less than the height of a marker.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = HERE / "spectrum_1d.csv"
FIGURE = HERE / "spectrum_1d.svg"

# The cases drawn, in the order of the legend: (case of the table, its class, colour, marker). The
# colours are those of the light theme; estel.css holds both themes. The marker, in a box of side
# 8 centred on 0, tells the cases apart without the colours.
CASES = (
    ("periodic", "periodic", "#257de0", '<circle r="2.6"/>'),
    ("not periodic", "open", "#f47230", '<path d="M-2.5-2.5h5v5h-5z"/>'),
    ("periodic + missing pixels", "missing", "#00b894", '<path d="M0-3.2 3.1 2.4h-6.2z"/>'),
)
LEGEND = ("periodic", "not periodic", "periodic, 10 % of the pixels missing")
SLOPES = ("1", "2", "3")  # the column ``slope``: the true spectrum falls as f^-slope
STRONG, MUTED, GRID = "#222832", "#48566b", "#d1d5da"

# The layout, in units of the viewBox.
WIDTH, HEIGHT = 760, 306
LEFT, TOP, BOTTOM = 52, 62, 254  # the first panel's left side; the top and bottom of the panels
PANEL, STEP = 192, 236  # the width of a panel, and from one to the next: the rest holds the factors
F_RANGE, RATIO_RANGE = (0.005, 0.4), (0.5, 600.0)
ALT = (
    "The spectrum given by ESTEL divided by the true one, against the frequency, in three panels: "
    "true slopes -1, -2 and -3. Periodic signals stay at 1 in the three. Signals that are not "
    "periodic are at 1 at the slope -1, 1.1 to 1.2 at -2, and rise from 4 to 160 at -3. Periodic "
    "signals with missing pixels are between 0.8 and 1.05 at -1, and rise from 0.9 to 4.7 at -2 "
    "and from 1 to 400 at -3."
)


def read_table() -> dict[tuple[str, str], list[tuple[float, float]]]:
    """(slope, case): the (frequency, mean ratio) of its bins, by increasing frequency."""
    curves: dict[tuple[str, str], list[tuple[float, float]]] = {}
    with TABLE.open(encoding="utf-8") as file:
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


def height(ratio: float) -> float:
    return scale(ratio, RATIO_RANGE, BOTTOM, TOP)


def text(x: float, y: float, words: str, anchor: str = "start", strong: bool = False) -> str:
    """A text in the strong or the muted ink of the page."""
    ink = f'class="strong" fill="{STRONG}"' if strong else f'fill="{MUTED}"'
    return f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" {ink}>{words}</text>'


def line(kind: str, colour: str, points: str) -> str:
    """A curve, a marker on each of its points."""
    ends = " ".join(f'marker-{end}="url(#spectrum-1d-{kind})"' for end in ("start", "mid", "end"))
    return (
        f'<polyline class="{kind}" stroke="{colour}" stroke-width="1.8" {ends} points="{points}"/>'
    )


def panel(left: float, slope: str, curves: dict) -> list[str]:
    """One true slope: its axes, its curves and the factor of the last bin of those that are
    wrong there by more than a tenth."""
    right = left + PANEL
    out = [text(left, TOP - 10, f"true slope \N{MINUS SIGN}{slope}", strong=True)]
    for ratio in (1, 10, 100):
        y = height(ratio)
        ink = f'class="axis" stroke="{MUTED}"' if ratio == 1 else f'stroke="{GRID}"'
        out.append(f'<path {ink} d="M{left:g} {y:.1f}H{right:g}"/>')
    out.append(f'<path class="axis" stroke="{MUTED}" d="M{left:g} {BOTTOM}H{right:g}"/>')
    for f in (0.01, 0.1):
        x = scale(f, F_RANGE, left, right)
        out.append(f'<path class="axis" stroke="{MUTED}" d="M{x:.1f} {BOTTOM}v4"/>')
        out.append(text(round(x, 1), BOTTOM + 17, f"{f:g}", "middle"))
    for case, kind, colour, _ in reversed(CASES):  # the reference case, periodic, on top
        points = curves[slope, case]
        path = " ".join(f"{scale(f, F_RANGE, left, right):.1f},{height(r):.1f}" for f, r in points)
        out.append(line(kind, colour, path))
        ratio = points[-1][1]
        if abs(ratio - 1) > 0.1:
            factor = f"{ratio:.1f}" if ratio < 10 else f"{float(f'{ratio:.2g}'):g}"
            words = f"{factor}\N{MULTIPLICATION SIGN}"
            out.append(text(right + 3, round(height(ratio) + 4, 1), words, strong=True))
    return out


def main() -> None:
    curves = read_table()
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
        f'aria-label="{ALT}" font-family="sans-serif" font-size="14" fill="none">',
        "<!-- Made by assets/spectrum/make_figure.py from spectrum_1d.csv: change them, not "
        "this file. docs/user/_static/estel.css gives it the colours of the page's theme. -->",
        "<defs>",
    ]
    for _, kind, colour, shape in CASES:
        out.append(
            f'<marker id="spectrum-1d-{kind}" class="{kind}" viewBox="-4 -4 8 8" markerWidth="8" '
            f'markerHeight="8" markerUnits="userSpaceOnUse" fill="{colour}">{shape}</marker>'
        )
    out.append("</defs>")
    x = float(LEFT)
    for (_, kind, colour, _), words in zip(CASES, LEGEND, strict=True):
        out.append(line(kind, colour, f"{x:g},14 {x + 12:g},14 {x + 24:g},14"))
        out.append(text(x + 32, 18, words))
        x += 32 + 7.2 * len(words) + 24  # about the width of a letter
    for ratio in (1, 10, 100):
        out.append(text(LEFT - 8, round(height(ratio) + 4, 1), f"{ratio}", "end"))
    out.append(text(LEFT + 4, round(height(1) - 10, 1), "1: exact (all overlap)"))
    middle = (TOP + BOTTOM) / 2
    out.append(
        f'<text transform="translate(14 {middle:g})rotate(-90)" text-anchor="middle" '
        f'fill="{MUTED}">spectrum / true spectrum</text>'
    )
    for i, slope in enumerate(SLOPES):
        out.extend(panel(LEFT + i * STEP, slope, curves))
    out.append(text(LEFT + STEP + PANEL / 2, HEIGHT - 8, "frequency (cycles per pixel)", "middle"))
    out.append("</svg>")
    FIGURE.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{FIGURE.name}: {FIGURE.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
