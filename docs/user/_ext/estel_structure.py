"""The diagram of the page "Code structure": the classes of ESTEL, read from the code at every
build of the documentation.

One row per family of classes, in the order of the computation (``FAMILIES``); one column per
geometry (``GEOMETRIES``), the column of a class given by its name, which follows the tree of
geometries (reference, §2.3.1). A family holds its root and every subclass of it defined in
ESTEL; a line joins each class to the class of its family it derives from. The label of a row
names the families its classes use: those whose classes its source names. A public class
links to its entry of the API reference, an internal one to its lines on GitHub.

``.. estel-structure::`` in a page draws it, as inline SVG, styled by ``_static/estel.css``.
"""

from __future__ import annotations

import ast
import html
import importlib
import inspect
import pkgutil
import textwrap
from collections.abc import Callable
from typing import Any

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

logger = logging.getLogger(__name__)

# The families, in the order of the computation: (root class, label of the row).
FAMILIES = (
    ("estel.data._base.Data", "Data"),
    ("estel.wavelets._operator.WaveletPlan", "Wavelet plan"),
    ("estel.wavelets._operator.WaveletFilters", "Wavelet filters"),
    ("estel.wavelets._operator.WaveletOperator", "Wavelet operator"),
    ("estel.scattering._plan.STPlan", "Scattering plan"),
    ("estel.scattering._filters.STFilters", "Scattering filters"),
    ("estel.scattering._operator.STOperator", "Scattering operator"),
    ("estel.statistics._statistics.STStatistics", "Statistics"),
    ("estel.synthesis._api.SynthesisResult", "Synthesis"),
)
# The columns: (heading, the part of a class name that places it there, tried in this order).
GEOMETRIES = (
    ("All geometries", ""),
    ("Single domain", "SingleDomain"),
    ("Cartesian", "Cartesian"),
    ("1D", "1D"),
    ("2D", "2D"),
    ("HEALPix", "Healpix"),
    ("Tensor product", "TensorProd"),
)
_PLACING = ("TensorProd", "Healpix", "1D", "2D", "Cartesian", "SingleDomain")

# The drawing, in pixels.
LABEL_WIDTH, COLUMN, BOX_WIDTH, BOX_HEIGHT = 190, 124, 112, 34
HEADER, ROW, LANE = 34, 74, 9


def _import(path: str) -> type:
    module, _, name = path.rpartition(".")
    found: type = getattr(importlib.import_module(module), name)
    return found


def _estel_classes() -> dict[str, type]:
    """Every class defined in a module of ESTEL, by name; the backends and the oracle aside."""
    import estel

    classes: dict[str, type] = {}
    for info in pkgutil.walk_packages(estel.__path__, "estel."):
        if info.name.startswith(("estel.backend", "estel._spec")):
            continue
        module = importlib.import_module(info.name)
        for name, value in vars(module).items():
            if inspect.isclass(value) and value.__module__ == module.__name__:
                classes[name] = value
    return classes


def _column(name: str) -> int:
    for part in _PLACING:
        if name.endswith(part) or part in name:
            return [g[1] for g in GEOMETRIES].index(part)
    return 0


def _lines(name: str) -> list[str]:
    """The class name on two lines, cut before its geometry, when it is long."""
    if len(name) <= 15:
        return [name]
    for part in _PLACING:
        if name.endswith(part) and len(name) > len(part):
            return [name[: -len(part)], part]
    return [name[:15], name[15:]]


def _names_in_source(objects: list[Any]) -> set[str]:
    names: set[str] = set()
    for obj in objects:
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(obj)))
        except (OSError, TypeError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
    return names


def structure(link: Callable[[type], str | None]) -> str:
    """The SVG of the diagram; ``link`` gives the address of a class, or None."""
    import estel

    classes = _estel_classes()
    roots = [(_import(path), label) for path, label in FAMILIES]
    members: list[list[type]] = []
    for root, _ in roots:
        family = [c for c in classes.values() if issubclass(c, root)]
        members.append(sorted(family, key=lambda c: (_column(c.__name__), len(c.__mro__))))
    family_of = {c: i for i, family in enumerate(members) for c in family}

    # What each family uses: the other families its source names.
    synthesis = [getattr(estel, n) for n in ("synthesize_from_maps", "synthesize_from_stats")]
    builds_on: list[list[str]] = []
    for i, family in enumerate(members):
        sources: list[Any] = list(family) + (synthesis if i == len(members) - 1 else [])
        named = _names_in_source(sources)
        used = {family_of[c] for n, c in classes.items() if n in named and c in family_of}
        builds_on.append([roots[j][1] for j in sorted(used - {i})])

    # The cells: a column of each row may hold several classes, one under the other.
    cells: list[dict[int, list[type]]] = []
    for family in members:
        row: dict[int, list[type]] = {}
        for cls in family:
            row.setdefault(_column(cls.__name__), []).append(cls)
        cells.append(row)
    heights = [max(len(c) for c in row.values()) * (BOX_HEIGHT + 2 * LANE) + 2 * LANE for row in cells]
    heights = [max(ROW, h, 62 + 13 * len(names)) for h, names in zip(heights, builds_on, strict=True)]
    width = LABEL_WIDTH + COLUMN * len(GEOMETRIES)
    height = HEADER + sum(heights)

    out = [
        f'<svg class="estel-structure" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="The classes of ESTEL by family and geometry">'
    ]
    for k, (heading, _) in enumerate(GEOMETRIES):
        x = LABEL_WIDTH + COLUMN * k + COLUMN / 2
        out.append(f'<text class="geometry" x="{x}" y="{HEADER - 12}">{heading}</text>')
    boxes: dict[type, tuple[float, float]] = {}
    top = HEADER
    for i, ((root, label), row) in enumerate(zip(roots, cells, strict=True)):
        band = "band-even" if i % 2 == 0 else "band-odd"
        out.append(f'<rect class="{band}" x="0" y="{top}" width="{width}" height="{heights[i]}"/>')
        out.append(f'<text class="family" x="10" y="{top + 24}">{html.escape(label)}</text>')
        if builds_on[i]:
            out.append(f'<text class="builds-on" x="10" y="{top + 42}">uses:</text>')
            for n, name in enumerate(builds_on[i]):
                out.append(
                    f'<text class="builds-on" x="18" y="{top + 56 + 13 * n}">{html.escape(name)}</text>'
                )
        for k, classes_here in row.items():
            for n, cls in enumerate(classes_here):
                x = LABEL_WIDTH + COLUMN * k + (COLUMN - BOX_WIDTH) / 2
                y = top + LANE * 2 + n * (BOX_HEIGHT + 2 * LANE)
                boxes[cls] = (x, y)
        top += heights[i]

    # The lines of inheritance, under the boxes: to a child one column on, straight; further,
    # through the lane under the boxes for a child of the root, over them deeper down.
    for family in members:
        for cls in family:
            parents = [b for b in cls.__mro__[1:] if b in boxes and b in family]
            if not parents:
                continue
            parent = parents[0]
            (px, py), (cx, cy) = boxes[parent], boxes[cls]
            depth = sum(1 for b in cls.__mro__[1:] if b in family)
            if cy == py and cx - px <= COLUMN + 1:
                path = f"M{px + BOX_WIDTH},{py + BOX_HEIGHT / 2} H{cx}"
            elif depth == 1:
                lane = max(py, cy) + BOX_HEIGHT + LANE
                path = (
                    f"M{px + BOX_WIDTH / 2},{py + BOX_HEIGHT} V{lane} "
                    f"H{cx + BOX_WIDTH / 2} V{cy + BOX_HEIGHT}"
                )
            else:
                lane = min(py, cy) - LANE
                path = f"M{px + BOX_WIDTH / 2},{py} V{lane} H{cx + BOX_WIDTH / 2} V{cy}"
            out.append(f'<path class="inherits" d="{path}"/>')

    for cls, (x, y) in boxes.items():
        public = getattr(estel, cls.__name__, None) is cls
        doc = (inspect.getdoc(cls) or "").split("\n\n")[0].replace("\n", " ")
        title = html.escape(f"{'estel.' if public else cls.__module__ + '.'}{cls.__name__}: {doc}")
        lines = _lines(cls.__name__)
        text = "".join(
            f'<tspan x="{x + BOX_WIDTH / 2}" dy="{0 if n == 0 else 13}">{html.escape(part)}</tspan>'
            for n, part in enumerate(lines)
        )
        y_text = y + BOX_HEIGHT / 2 + 4 - 6.5 * (len(lines) - 1)
        box = (
            f'<rect class="{"public" if public else "internal"}" x="{x}" y="{y}" '
            f'width="{BOX_WIDTH}" height="{BOX_HEIGHT}" rx="5"/>'
            f'<text class="{"public" if public else "internal"}" y="{y_text}">{text}</text>'
        )
        address = link(cls)
        group = f"<title>{title}</title>{box}"
        if address:
            group = f'<a href="{html.escape(address)}">{group}</a>'
        out.append(f"<g>{group}</g>")
    out.append("</svg>")
    return "\n".join(out)


class StructureDirective(SphinxDirective):
    """``.. estel-structure::``: the diagram of the classes of ESTEL."""

    def run(self) -> list[nodes.Node]:
        resolve = self.config.linkcode_resolve
        here = self.env.docname
        depth = here.count("/")

        def link(cls: type) -> str | None:
            import estel

            if getattr(estel, cls.__name__, None) is cls:
                name = f"estel.{cls.__name__}"  # one page per public name: api/<name>.html
                return f"{'../' * depth}api/{name}.html#{name}"
            found: str | None = resolve("py", {"module": cls.__module__, "fullname": cls.__name__})
            return found

        try:
            svg = structure(link)
        except (ImportError, AttributeError) as error:
            logger.warning(
                "The diagram of the code structure could not be drawn (%s: %s). A family root "
                "of FAMILIES in docs/user/_ext/estel_structure.py was renamed or moved: give "
                "its new path there.",
                type(error).__name__,
                error,
                location=(self.env.docname, self.lineno),
            )
            return []
        return [nodes.raw("", f'<div class="estel-structure-figure">{svg}</div>', format="html")]


def setup(app: Sphinx) -> dict[str, Any]:
    app.add_directive("estel-structure", StructureDirective)
    return {"parallel_read_safe": True}
