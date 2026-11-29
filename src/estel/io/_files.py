"""The one writer of the ``.npz`` archives ESTEL writes (final review of step 1, P2B-06): the
files of ``STStatistics.save`` (``_schema.write``) and the checkpoints of the syntheses
(``synthesis._checkpoints``), whose formats and versions stay their own."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Mapping
from typing import Any

import numpy as np


def write_npz(path: str | os.PathLike[str], members: Mapping[str, Any]) -> None:
    """Write the arrays ``members`` as one ``.npz`` archive at the exact path ``path``, without
    pickle, through ``<path>.partial``, renamed onto ``path`` once complete (``os.replace``): an
    interrupted write leaves ``path`` as it was, never a truncated archive, and removes its
    partial file."""
    target = os.fspath(path)
    partial = target + ".partial"
    try:
        with open(partial, "wb") as handle:
            np.savez(handle, **members)
        os.replace(partial, target)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.remove(partial)
        raise
