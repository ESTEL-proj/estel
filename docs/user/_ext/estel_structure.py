"""The diagram of the page "Code structure": the classes of ESTEL, read from the code at every
build of the documentation.

One row per family of classes, in the order of the computation (``FAMILIES``); one column per
geometry (``GEOMETRIES``), the column of a class given by its name, which follows the tree of
geometries (reference, §2.3.1). A family holds its roots and every subclass of them defined in
ESTEL; a line joins each class to the class of its family it derives from. The label of a row
names the families its code uses: the families whose classes are named in the source of its
classes, of their bases defined in ESTEL, of the functions of their modules, and of the modules
of ``MORE_SOURCES``. A public class links to its page of the API reference, an internal one to
its lines on GitHub.

``.. estel-structure::`` in a page draws it, as inline SVG at its own size, styled by
``_static/estel.css``.
"""

from __future__ import annotations

import ast
import html
import importlib
import inspect
import pkgutil
import re
import textwrap
from collections.abc import Callable
from types import ModuleType
from typing import Any

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

logger = logging.getLogger(__name__)

# The families, in the order of the computation: (label of the row, its root classes).
FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Data", ("estel.data._base.Data",)),
    ("Wavelet plan", ("estel.wavelets._operator.WaveletPlan",)),
    ("Wavelet filters", ("estel.wavelets._operator.WaveletFilters",)),
    ("Wavelet operator", ("estel.wavelets._operator.WaveletOperator",)),
    ("Scattering plan", ("estel.scattering._plan.STPlan",)),
    ("Scattering filters", ("estel.scattering._filters.STFilters",)),
    (
        "Spectrum",
        (
            "estel.spectra._bins.SpectrumBinsCartesian",
            "estel.spectra._estimators.SpectrumEstimatorPlanCartesian",
            "estel.spectra._estimators.SpectrumEstimatorFiltersCartesian",
            "estel.spectra._tensor_prod.SpectrumBlockTensorProd",
            "estel.spectra._tensor_prod.SpectrumEstimatorPlanTensorProd",
            "estel.spectra._tensor_prod.SpectrumEstimatorFiltersTensorProd",
        ),
    ),
    ("Scattering operator", ("estel.scattering._operator.STOperator",)),
    ("Statistics", ("estel.statistics._statistics.STStatistics",)),
    ("Synthesis", ("estel.synthesis._api.SynthesisResult",)),
)
# Code a family runs that is outside the modules of its classes: the loop of the scattering
# operator; the public functions of the synthesis.
MORE_SOURCES = {
    "Scattering operator": (
        "estel.scattering._loop",
        "estel.scattering._loop_single_domain",
        "estel.scattering._loop_tensor_prod",
    ),
    "Synthesis": ("estel.synthesis._api",),
}
# The columns: (heading, the part of a class name that places a class there).
GEOMETRIES = (
    ("All geometries", ""),
    ("Single domain", "SingleDomain"),
    ("Cartesian", "Cartesian"),
    ("1D", "1D"),
    ("2D", "2D"),
    ("HEALPix", "Healpix"),
    ("Tensor product", "TensorProd"),
)
# The parts tried in this order: a name holding several takes the first.
_PLACING = ("TensorProd", "Healpix", "1D", "2D", "Cartesian", "SingleDomain")

# The drawing, in pixels.
LABEL_WIDTH, COLUMN, BOX_WIDTH, BOX_HEIGHT = 190, 124, 112, 34
HEADER, ROW, LANE = 34, 74, 9


class StructureError(Exception):
    """A family root of ``FAMILIES`` that cannot be imported."""


def _import(path: str) -> type:
    module, _, name = path.rpartition(".")
    try:
        found: type = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as error:
        raise StructureError(f"{path}: {type(error).__name__}: {error}") from error
    return found


def _estel_modules() -> list[ModuleType]:
    """Every module of ESTEL, the backends and the oracle aside."""
    import estel

    return [
        importlib.import_module(info.name)
        for info in pkgutil.walk_packages(estel.__path__, "estel.")
        if not info.name.startswith(("estel.backend", "estel._spec"))
    ]


def _column(name: str) -> int:
    for part in _PLACING:
        if part in name:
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


def _plain(docstring: str) -> str:
    """The first paragraph of a docstring without its reStructuredText markup."""
    text = docstring.split("\n\n")[0].replace("\n", " ")
    text = re.sub(r":[a-z]+:`~?([^`<]*?)(?:\s*<[^>]*>)?`", lambda m: m[1].split(".")[-1], text)
    return text.replace("``", "")


def _names_in(objects: list[Any], unread: list[str]) -> set[str]:
    """The names an object's source uses; an object whose source cannot be read goes to
    ``unread``."""
    names: set[str] = set()
    for obj in objects:
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(obj)))
        except (OSError, TypeError, SyntaxError) as error:
            unread.append(f"{getattr(obj, '__name__', obj)} ({type(error).__name__})")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
    return names


def structure(link: Callable[[type], str | None]) -> tuple[str, list[str], list[str]]:
    """The SVG of the diagram, the files it was read from, and the sources it could not read.
    ``link`` gives the address of a class, or None."""
    import estel

    modules = _estel_modules()
    classes = [
        value
        for module in modules
        for value in vars(module).values()
        if inspect.isclass(value) and value.__module__ == module.__name__
    ]
    labels = [label for label, _ in FAMILIES]
    members: list[list[type]] = []
    for _, paths in FAMILIES:
        roots = tuple(_import(path) for path in paths)
        family = [c for c in classes if issubclass(c, roots)]
        members.append(sorted(family, key=lambda c: (_column(c.__name__), len(c.__mro__))))
    family_of = {c: i for i, family in enumerate(members) for c in family}
    by_name: dict[str, list[type]] = {}
    for cls in family_of:
        by_name.setdefault(cls.__name__, []).append(cls)

    # What each family uses: the families named by its code.
    unread: list[str] = []
    files: set[str] = set()
    uses: list[list[str]] = []
    for i, family in enumerate(members):
        sources: list[Any] = []
        for cls in family:
            sources.append(cls)
            sources += [
                base
                for base in cls.__mro__[1:]
                if base.__module__.startswith("estel.") and base not in family_of
            ]
        family_modules = {importlib.import_module(c.__module__) for c in family}
        family_modules |= {importlib.import_module(m) for m in MORE_SOURCES.get(labels[i], ())}
        for module in family_modules:
            files.add(inspect.getfile(module))
            sources += [
                f
                for f in vars(module).values()
                if inspect.isfunction(f) and f.__module__ == module.__name__
            ]
        named = _names_in(sources, unread)
        used = {family_of[c] for name in named for c in by_name.get(name, [])}
        uses.append([labels[j] for j in sorted(used - {i})])

    # The cells: a column of a row may hold several classes, one under the other.
    cells: list[dict[int, list[type]]] = []
    for family in members:
        row: dict[int, list[type]] = {}
        for cls in family:
            row.setdefault(_column(cls.__name__), []).append(cls)
        cells.append(row)
    stacked = [max(len(c) for c in row.values()) for row in cells]
    heights = [
        max(ROW, n * (BOX_HEIGHT + 2 * LANE) + 2 * LANE, 62 + 13 * len(names))
        for n, names in zip(stacked, uses, strict=True)
    ]
    width = LABEL_WIDTH + COLUMN * len(GEOMETRIES)
    height = HEADER + sum(heights)

    out = [
        f'<svg class="estel-structure" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="group" '
        f'aria-label="The classes of ESTEL by family and geometry">'
    ]
    for k, (heading, _) in enumerate(GEOMETRIES):
        x = LABEL_WIDTH + COLUMN * k + COLUMN / 2
        out.append(f'<text class="geometry" x="{x}" y="{HEADER - 12}">{heading}</text>')
    boxes: dict[type, tuple[float, float]] = {}
    top = float(HEADER)
    for i, (label, row) in enumerate(zip(labels, cells, strict=True)):
        band = "band-even" if i % 2 == 0 else "band-odd"
        out.append(
            f'<rect class="{band}" x="0" y="{top}" width="{width}" height="{heights[i]}"/>'
        )
        out.append(f'<text class="family" x="10" y="{top + 24}">{html.escape(label)}</text>')
        if uses[i]:
            out.append(f'<text class="builds-on" x="10" y="{top + 42}">uses:</text>')
            for n, name in enumerate(uses[i]):
                y_name = top + 56 + 13 * n
                escaped = html.escape(name)
                out.append(f'<text class="builds-on" x="18" y="{y_name}">{escaped}</text>')
        for k, here in row.items():
            for n, cls in enumerate(here):
                x = LABEL_WIDTH + COLUMN * k + (COLUMN - BOX_WIDTH) / 2
                boxes[cls] = (x, top + LANE * 2 + n * (BOX_HEIGHT + 2 * LANE))
        top += heights[i]

    # The lines of inheritance, under the boxes: to a child one column on, straight; further,
    # through the lane under the boxes for a child of a root, over them deeper down.
    for family in members:
        for cls in family:
            parents = [b for b in cls.__mro__[1:] if b in boxes and b in family]
            if not parents:
                continue
            (px, py), (cx, cy) = boxes[parents[0]], boxes[cls]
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
        kind = "public" if public else "internal"
        name = f"estel.{cls.__name__}" if public else f"{cls.__module__}.{cls.__name__}"
        title = html.escape(f"{name}: {_plain(inspect.getdoc(cls) or '')}")
        lines = _lines(cls.__name__)
        text = "".join(
            f'<tspan x="{x + BOX_WIDTH / 2}" dy="{0 if n == 0 else 13}">{html.escape(part)}</tspan>'
            for n, part in enumerate(lines)
        )
        y_text = y + BOX_HEIGHT / 2 + 4 - 6.5 * (len(lines) - 1)
        group = (
            f"<title>{title}</title>"
            f'<rect class="{kind}" x="{x}" y="{y}" width="{BOX_WIDTH}" '
            f'height="{BOX_HEIGHT}" rx="5"/>'
            f'<text class="{kind}" y="{y_text}">{text}</text>'
        )
        address = link(cls)
        if address:
            group = f'<a href="{html.escape(address)}" aria-label="{html.escape(name)}">{group}</a>'
        out.append(f"<g>{group}</g>")
        files.add(inspect.getfile(cls))
    out.append("</svg>")
    return "\n".join(out), sorted(files), unread


class StructureDirective(SphinxDirective):
    """``.. estel-structure::``: the diagram of the classes of ESTEL."""

    def run(self) -> list[nodes.Node]:
        import estel

        resolve = self.config.linkcode_resolve
        depth = self.env.docname.count("/")

        def link(cls: type) -> str | None:
            if getattr(estel, cls.__name__, None) is cls:
                name = f"estel.{cls.__name__}"  # one page per public name: api/<name>.html
                return f"{'../' * depth}api/{name}.html#{name}"
            found: str | None = resolve("py", {"module": cls.__module__, "fullname": cls.__name__})
            return found

        try:
            svg, files, unread = structure(link)
        except StructureError as error:
            logger.warning(
                "The diagram of the code structure cannot be drawn: the family root %s was "
                "renamed or moved. Give its new path in FAMILIES, in "
                "docs/user/_ext/estel_structure.py.",
                error,
                location=(self.env.docname, self.lineno),
            )
            return []
        if unread:
            logger.warning(
                "The diagram of the code structure could not read the source of %s, so its "
                "lists of what each family uses may miss some.",
                ", ".join(unread),
                location=(self.env.docname, self.lineno),
            )
        for path in files:  # a change of the code draws the diagram again
            self.env.note_dependency(path)
        return [nodes.raw("", f'<div class="estel-structure-figure">{svg}</div>', format="html")]


def setup(app: Sphinx) -> dict[str, Any]:
    app.add_directive("estel-structure", StructureDirective)
    return {"parallel_read_safe": True}
