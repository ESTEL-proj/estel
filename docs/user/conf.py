"""Sphinx configuration of the user documentation of ESTEL (make docs; .readthedocs.yaml)."""

from __future__ import annotations

import contextlib
import os
import posixpath
import re
import subprocess
import sys
from importlib.metadata import version as _version
from pathlib import Path
from typing import Any

from docutils.nodes import Element
from sphinx.addnodes import pending_xref
from sphinx.application import Sphinx
from sphinx.environment import BuildEnvironment
from sphinx.util import logging

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GITHUB = "https://github.com/ESTEL-proj/estel"
sys.path.insert(0, str(HERE / "_ext"))

from estel_api import source_lines  # noqa: E402  (in _ext/, on the path from the line above)

# ---------------------------------------------------------------- project

project = "ESTEL"
author = "Erwan Allys, Jean-Marc Delouis, Pablo Richard, Daniel Tibi"
# As NOTICE.
copyright = (
    "2026, Erwan Allys, Jean-Marc Delouis, Pablo Richard, Daniel Tibi and the ESTEL contributors"
)
release = version = _version("estel")

# ---------------------------------------------------------------- extensions

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "numpydoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.linkcode",  # the [source] links of the API reference: linkcode_resolve below
    "sphinx_design",
    "sphinx_copybutton",
    "estel_api",  # _ext/estel_api.py: the API reference, from api/manifest.json
    "estel_structure",  # _ext/estel_structure.py: the diagram of the page structure, from the code
]
exclude_patterns = ["_build", "_ext"]

# MyST: Markdown pages, and the anchors of headings down to ####: those of docs/maths.md, and
# those the pages of the reference document link to, from one page to another.
# attrs_block: a class on a block, such as estel-home on the section of index.md, whose title
# the hero stands in for (_static/estel.css).
myst_enable_extensions = ["colon_fence", "attrs_block"]
myst_heading_anchors = 4

# myst_nb: the notebooks run at build time, their outputs cached; an error fails the build.
nb_execution_mode = "cache"
nb_execution_raise_on_error = True
nb_execution_timeout = 120
nb_execution_show_tb = True
nb_merge_streams = True

# autodoc and autosummary: _ext/estel_api.py writes the pages, autosummary only lists them.
autosummary_generate = False
# numpydoc: the pages list the members of the manifest; numpydoc's own tables would list them all.
numpydoc_show_class_members = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
}

# ---------------------------------------------------------------- HTML

html_theme = "pydata_sphinx_theme"
html_title = "ESTEL"
# The logos are those of the repository, assets/logo/, copied into _static/ with no copy here.
html_static_path = ["_static", "../../assets/logo"]
html_css_files = ["estel.css"]
html_theme_options = {
    # The square logo, on light and dark backgrounds alike, then the name.
    "logo": {
        "text": "ESTEL",
        "image_light": "../../assets/logo/estel-logo-square.svg",
        "image_dark": "../../assets/logo/estel-logo-square.svg",
    },
    "icon_links": [
        {"name": "GitHub", "url": GITHUB, "icon": "fa-brands fa-github", "type": "fontawesome"},
    ],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    # The sections of the top bar before "More": Install to Roadmap; Changelog and Contributing
    # under "More".
    "header_links_before_dropdown": 7,
    # The page structure gives its width to its diagram: no table of contents on its right.
    "secondary_sidebar_items": {"**": ["page-toc", "sourcelink"], "structure": []},
}

# ---------------------------------------------------------------- source links


def _commit() -> str:
    """The commit being built, so that the lines of the links are those of the documented code:
    the one Read the Docs names, else the HEAD of git, else main."""
    commit = os.environ.get("READTHEDOCS_GIT_COMMIT_HASH", "")
    if not commit:
        with contextlib.suppress(OSError):  # no git
            git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True)
            commit = git.stdout.decode() if git.returncode == 0 else ""
    return commit.strip() or "main"


SOURCE = f"{GITHUB}/blob/{_commit()}"


def linkcode_resolve(domain: str, info: dict[str, str]) -> str | None:
    """sphinx.ext.linkcode: the [source] link of a documented Python name, to the lines of its
    definition on GitHub (source_lines, in _ext/estel_api.py). A name it cannot locate is a
    warning, so an error in `make docs`."""
    if domain != "py":
        return None
    name = f"{info['module']}.{info['fullname']}"
    try:
        path, start, end = source_lines(info["module"], info["fullname"])
    except Exception as error:  # every failure is reported, whatever its type
        logger.warning(
            "No source link for %s (%s: %s). Define it in src/estel/ with a def, a class or an "
            "assignment, or teach source_lines in docs/user/_ext/estel_api.py to find it.",
            name,
            type(error).__name__,
            error,
            type="estel",
            subtype="source",
        )
        return None
    return f"{SOURCE}/{path}#L{start}-L{end}"


# ---------------------------------------------------------------- included files

# The files of the repository that are pages of the site, each included by its page, and the
# page: a link to one of them, from another included file, stays in the site. Every file of the
# reference document, docs/reference/, is a page of the section reference/.
SITE_PAGES = {
    "docs/maths.md": "maths",
    "docs/reference/README.md": "reference/index",
    **{
        f"docs/reference/{path.name}": f"reference/{path.stem}"
        for path in sorted((REPO / "docs" / "reference").glob("*.md"))
        if path.name != "README.md"
    },
    "bench/RESULTS.md": "performance",
    "docs/register/README.md": "roadmap",
    "CHANGELOG.md": "changelog",
}

# A Markdown link: its target, unless it is an anchor of the page or a URL with a scheme.
_RELATIVE_LINK = re.compile(r"\]\((?!#|[A-Za-z][A-Za-z0-9+.-]*:)([^)\s]+)\)")
# The opening fence of a block of LaTeX, as GitHub renders formulas.
_LATEX_FENCE = re.compile(r"^```latex[ \t]*$", re.MULTILINE)
# A fence of a code block, opening or closing.
_FENCE = re.compile(r"^(`{3,}|~{3,})")
# The first lines of a file of docs/reference/: its link back to the contents.
_BACK_TO_CONTENTS = "[The reference](README.md)"
# A <picture> of the README, written for GitHub: a <source> for the dark theme, then the <img>
# of the light theme, which PyPI keeps.
_PICTURE = re.compile(
    r'<picture>\s*<source media="\(prefers-color-scheme: dark\)" srcset="(?P<dark>[^"]+)">\s*'
    r'<img alt="(?P<alt>[^"]*)" width="(?P<width>\d+)" src="(?P<light>[^"]+)">\s*</picture>'
)
# A file of the repository as the README links it.
_RAW = "https://raw.githubusercontent.com/ESTEL-proj/estel/main/"


def _pictures_for_the_theme(text: str, here: str) -> str:
    """``text`` with each ``<picture>`` of ``_PICTURE`` turned into two images that carry the
    classes ``only-light`` and ``only-dark`` of pydata_sphinx_theme, whose switch of themes a
    ``<picture>`` would not follow (it reads the reader's system setting). An image linked on
    ``main`` that the checkout holds is taken from the checkout, so that the site shows the files
    of the commit it is built from."""

    def image(url: str, alt: str, width: str, theme: str) -> str:
        path = url.removeprefix(_RAW)
        if url.startswith(_RAW) and (REPO / path).is_file():
            url = posixpath.relpath(path, posixpath.join("docs/user", here))
        return f"```{{image}} {url}\n:alt: {alt}\n:width: {width}px\n:class: only-{theme}\n```"

    def both(match: re.Match[str]) -> str:
        alt, width = match["alt"], match["width"]
        light = image(match["light"], alt, width, "light")
        return f"{light}\n\n{image(match['dark'], alt, width, 'dark')}"

    return _PICTURE.sub(both, text)


def _headings_raised(text: str) -> str | None:
    """``text`` with every heading one level up, when its first heading is of level 2, as in
    most files of the reference document, which GitHub shows under the title of the reference;
    otherwise None. Code blocks are left as they are."""
    lines, fence, first = [], "", 0
    for line in text.split("\n"):
        mark = _FENCE.match(line)
        if mark and not fence:
            fence = mark[1]
        elif fence and line.startswith(fence):
            fence = ""
        elif not fence and line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            first = first or level
            line = line[1:] if level > 1 else line
        lines.append(line)
    return "\n".join(lines) if first == 2 else None


def _without_back_link(text: str) -> str:
    """``text`` without its link back to the contents of the reference: the navigation of the
    site gives it."""
    return "\n".join(line for line in text.split("\n") if line.strip() != _BACK_TO_CONTENTS)


def adapt_files_outside_the_site(
    app: Sphinx, relative_path: Path, parent_docname: str, content: list[str]
) -> None:
    """A file included from outside the site, such as ``docs/maths.md``, is written for GitHub:
    its relative links point to the files of the repository. A link to a file that is a page of
    the site (``SITE_PAGES``) becomes a link to that page, its anchor kept; any other, a link to
    the file on GitHub. Its ```` ```latex ```` blocks become ```` ```{math} ```` blocks, which
    MathJax renders. A file of the reference document loses its link back to the contents, which
    the navigation of the site gives; when it starts at a heading of level 2, its headings go one
    level up, so that its page has a title. A ``<picture>`` with a GIF for each theme, as in the
    README, becomes two images that follow the theme's switch (``_pictures_for_the_theme``)."""
    source = (Path(app.srcdir) / relative_path).resolve()
    if source.is_relative_to(Path(app.srcdir).resolve()):
        return
    path = source.relative_to(REPO).as_posix()
    base = posixpath.dirname(path)
    # MyST gives parent_docname without its folder: the page being read has it.
    here = posixpath.dirname(app.env.current_document.docname) or "."

    def retarget(match: re.Match[str]) -> str:
        # MyST reads a link of included text from the page that includes it.
        link, _, anchor = match[1].partition("#")
        target = posixpath.normpath(posixpath.join(base, link))
        anchor = f"#{anchor}" if anchor else ""
        page = SITE_PAGES.get(target)
        if page is not None:
            return f"]({posixpath.relpath(page, here)}.md{anchor})"
        return f"]({GITHUB}/blob/main/{target}{anchor})"

    text = content[0]
    if path.startswith("docs/reference/"):
        text = _without_back_link(text)
        text = _headings_raised(text) or text
    text = _pictures_for_the_theme(text, here)
    content[0] = _LATEX_FENCE.sub("```{math}", _RELATIVE_LINK.sub(retarget, text))


def check_site_pages(app: Sphinx) -> None:
    """Every page of ``SITE_PAGES`` exists and includes its file, so that no file of the
    reference document is left out of the site; a page missing, or including another file, is a
    warning, so an error in `make docs`."""
    for target, page in SITE_PAGES.items():
        source = Path(app.srcdir) / f"{page}.md"
        relative = posixpath.relpath(target, posixpath.join("docs/user", posixpath.dirname(page)))
        if not source.is_file():
            logger.warning(
                "%s has no page in the site: write docs/user/%s.md, holding the directive "
                "```{include} %s, and list the page in a toctree.",
                target,
                page,
                relative,
                type="estel",
                subtype="pages",
            )
            continue
        directive = rf"^```\{{include\}}\s+{re.escape(relative)}\s*$"
        if not re.search(directive, source.read_text(encoding="utf-8"), re.MULTILINE):
            logger.warning(
                "docs/user/%s.md does not include %s: its page in the site must hold the "
                "directive ```{include} %s.",
                page,
                target,
                relative,
                type="estel",
                subtype="pages",
            )


# ---------------------------------------------------------------- cross-references


def require_page_references(
    app: Sphinx, env: BuildEnvironment, node: pending_xref, contnode: Element
) -> None:
    """A Python role written in a page of the site, such as {py:class}`~estel.STOperator`,
    must name a documented object: an unresolved one is a warning, so an error in `make docs`.

    nitpicky would check the docstrings too, which cite private names (``_build_filters``,
    ``STPlanSingleDomain``) that the site does not document. Runs after intersphinx (priority 900)."""
    source = Path((node.source or "").partition(":")[0])
    if node.get("refdomain") == "py" and source.suffix == ".md" and source.is_relative_to(HERE):
        logger.warning(
            "%s reference target not found: %s. A page names a public name of "
            "api/manifest.json, in full (estel.STOperator, estel.STStatistics.full_grid).",
            node["reftype"],
            node["reftarget"],
            location=node,
            type="ref",
        )


def setup(app: Sphinx) -> dict[str, Any]:
    app.connect("builder-inited", check_site_pages)
    app.connect("include-read", adapt_files_outside_the_site)
    app.connect("missing-reference", require_page_references, priority=900)
    return {"parallel_read_safe": True}
