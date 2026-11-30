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
    """Write the arrays ``members`` as one ``.npz`` archive at the exact path ``path``, through
    ``<path>.partial``, renamed onto ``path`` once complete (``os.replace``).

    A write that fails or is interrupted in this process (an exception, ``KeyboardInterrupt``)
    leaves ``path`` as it was, never a truncated archive, and removes the partial file it opened;
    nothing is synced to disk, so a power loss may still lose the new archive. The rename makes
    ``path`` a new file: a symbolic link at ``path`` is replaced, not followed, and the file takes
    the default mode. The members are NumPy arrays; the readers load them without pickle."""
    target = os.fspath(path)
    partial = target + ".partial"
    try:
        handle = open(partial, "wb")  # noqa: SIM115 (closed below, before the rename)
    except (FileNotFoundError, NotADirectoryError) as error:
        directory = os.path.dirname(os.path.abspath(target))
        raise type(error)(
            error.errno,
            f"cannot write {target}: the directory {directory} does not exist (or a file stands "
            "in its path). Create it first, or write to an existing directory",
            target,
        ) from error
    try:
        with handle:
            np.savez(handle, **members)
        os.replace(partial, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(partial)
        raise
