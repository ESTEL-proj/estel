"""The package version, ``estel.__version__`` (transfer document, Part II, §12.2; finding DOC-02 of
the final review).

It is read from the metadata of the installed package, so it is compared here with the version
that ``pyproject.toml`` declares, the source the metadata is built from.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import estel

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_the_version_is_the_one_pyproject_declares() -> None:
    declared = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["version"]
    assert estel.__version__ == declared
