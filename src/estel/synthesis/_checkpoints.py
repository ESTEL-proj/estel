"""Synthesis checkpoints (transfer document, Part II, §9.2 and §12.9; maths.md §5.8; task T6.1).

A checkpoint is one ``.npz`` file, written without pickle: the running field u (in the
standardised units of the target, M-SYN-INIT), the loss after each iteration so far, the
optimizer state of ``Backend.lbfgs`` (its NumPy arrays under ``state.<name>``, its Python
scalars in the manifest), and a JSON manifest: the format, the settings of the run, which a
resumed run must share, the iterations and evaluations done, the seed of the start and, since
LF59, what the start was (``start``, as the manifest of a run reports it).

Since LF70, where the preconditioning applies, L-BFGS optimises a variable v, of which u is
a filtered copy (M-SYN-PRECOND): the file then also holds v, under ``variable``, which a
resumed run takes up with the optimizer state, and its manifest what rebuilds the filter
(``preconditioning``). ``field`` stays u, for whoever reads the running field of a
checkpoint. A file that holds no ``variable``, as those of HEALPix data, resumes on u. The files
written before LF58, those of format 1 among them, are refused by the settings a run must share
with its checkpoint: they do not say the number of terms of their loss, which could be divided by
the number of target maps.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..backend._protocol import LbfgsState
from ..io._files import write_npz

FORMAT = 2
"""The version of the checkpoint format written: 2 since LF70, whose optimizer state can be
that of the variable v of M-SYN-PRECOND, so that a version of ESTEL that knows only format 1,
which would resume that state on u, refuses the file."""
READ_FORMATS = (1, 2)
"""The formats this version reads: a file of format 1 holds no ``variable``."""
_STATE = "state."
_MANIFEST = "manifest"
_VARIABLE = "variable"


@dataclass(frozen=True)
class Checkpoint:
    """What a checkpoint file holds."""

    field: NDArray[Any]
    """u, ``(n_batch, Nc, N1, N2)`` on 2D data and ``(n_batch, Nc, Npix)`` on HEALPix data, in the
    standardised units of the target."""
    losses: NDArray[Any]
    """The loss after each iteration so far."""
    state: LbfgsState
    """The optimizer state, to resume the run: that of :attr:`variable` when there is one."""
    meta: dict[str, Any]
    """The settings of the run, ``n_iter``, ``n_evals``, ``seed``, ``start`` and
    ``preconditioning``."""
    variable: NDArray[Any] | None = None
    """v of M-SYN-PRECOND, of the shape of :attr:`field`, when L-BFGS optimises it (``meta``
    then holds a ``preconditioning`` of the kind ``power_law``); ``None`` when it optimises u."""


def path_for(directory: str | os.PathLike[str], n_iter: int) -> Path:
    """The file of the checkpoint after ``n_iter`` iterations."""
    return Path(directory) / f"checkpoint_{n_iter:06d}.npz"


def save(path: Path, checkpoint: Checkpoint) -> None:
    """Write ``checkpoint`` to ``path``, atomically (``io._files.write_npz``): an interrupted
    write never leaves a truncated checkpoint."""
    state = checkpoint.state
    scalars = {k: v for k, v in state.items() if not isinstance(v, np.ndarray)}
    manifest = {"format": FORMAT, "meta": checkpoint.meta, "state": scalars}
    arrays: dict[str, NDArray[Any]] = {
        "field": checkpoint.field,
        "losses": checkpoint.losses,
        **({} if checkpoint.variable is None else {_VARIABLE: checkpoint.variable}),
        **{_STATE + k: v for k, v in state.items() if isinstance(v, np.ndarray)},
        _MANIFEST: np.array(json.dumps(manifest, sort_keys=True)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    write_npz(path, arrays)


def load(path: str | os.PathLike[str]) -> Checkpoint:
    """Read the checkpoint at ``path``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"resume_from={str(path)!r}: no such file. Pass a checkpoint file written by a "
            "synthesis with checkpoint_dir, such as <checkpoint_dir>/checkpoint_000010.npz."
        )
    try:
        with np.load(path, allow_pickle=False) as stored:
            manifest = json.loads(str(stored[_MANIFEST]))
            arrays = {name: stored[name] for name in stored.files}
    except (OSError, ValueError, KeyError) as error:
        raise ValueError(
            f"resume_from={str(path)!r} is not a synthesis checkpoint ({error}). Pass a file "
            "written by a synthesis with checkpoint_dir."
        ) from error
    if manifest.get("format") not in READ_FORMATS:
        raise ValueError(
            f"{path} has checkpoint format {manifest.get('format')!r}; this version of ESTEL "
            f"reads the formats {list(READ_FORMATS)}. Resume it with the version of ESTEL that "
            "wrote it."
        )
    state: LbfgsState = {
        **manifest["state"],
        **{k[len(_STATE) :]: v for k, v in arrays.items() if k.startswith(_STATE)},
    }
    return Checkpoint(
        field=arrays["field"],
        losses=arrays["losses"],
        state=state,
        meta=manifest["meta"],
        variable=arrays.get(_VARIABLE),
    )
