"""The check of the demonstration of the README (``assets/demo/``): it says when the GIF must be
made again.

The demonstration is a synthesis of the turbulence map, 100 iterations on CPU in float32 from an
explicit start (``assets/demo/make_demo.py``). Its last iterations amplify rounding about 10⁴
times, so its final map cannot be checked across machines; its first 20 iterations can. A run
of 20 iterations is, bit for bit, those first 20 iterations on one machine, and any change of the
statistics, of the loss or of L-BFGS moves them from iteration 1. The test runs it with the
script's own call, and compares the map at iteration 20 and the first 20 losses with
``assets/demo/iteration_20.npz``, which ``make demo`` writes with the GIF.

Slow: twenty iterations of L-BFGS on the 64 x 64 map of the demonstration, which a smaller map
would not check (0.44 s of wall time and 0.56 s of CPU on an Apple M1 Pro, close to the 1 s of a
fast-tier test; not measured on CI's runners). It runs on PyTorch in float32, whatever the dtype
of the run; on the JAX backend, which has no L-BFGS before step 2 (LF1), it checks the error a
synthesis raises there instead, as ``tests/synthesis/test_api.py`` does.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import estel
from estel import _config
from estel.backend import _registry
from estel.backend._protocol import Backend

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "assets" / "demo" / "make_demo.py"

# Provisional tolerances, until the maintainer measures another machine (a GPU and an x86 CPU on
# Datarmor) and sets them by the rule of docs/policy/TOLERANCES.md, the largest spread x 10. They
# are about 50 times the largest spread measured on one machine, an Apple M1 Pro, where the
# rounding of the start moved the map at iteration 20 by 2e-6; a change of the statistics moved it
# by 0.9, and the losses by 24 to 72 %.
MAP_RTOL = 1e-4
"""The map at iteration 20: ‖a - b‖ / ‖b - mean(b)‖, b the stored map; relative to the stored
map with its mean removed, since its mean, 20.3, is 80 times its standard deviation."""
LOSSES_RTOL = 1e-4
"""The first 20 losses, each relative to the stored one."""

REMAKE = (
    "The demonstration of the README is out of date: the statistics or the synthesis changed. "
    "Run `make demo` in this pull request, which makes assets/demo/synthesis.gif and "
    "assets/demo/iteration_20.npz again, and commit both files."
)


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_demo", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demonstration_is_up_to_date(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first 20 iterations of the demonstration are those stored with its GIF."""
    demo = _script()
    if "lbfgs" in getattr(backend, "not_provided", frozenset()):
        with pytest.raises(NotImplementedError, match="torch backend"):
            estel.synthesize_from_maps(demo.target_map(), max_iter=1)
        return
    monkeypatch.setattr(_config, "_dtype", "float32")
    monkeypatch.setattr(_registry, "_device", "cpu")
    result = demo.synthesize(demo.CHECK_ITER)
    field = np.asarray(backend.to_numpy(result.field), dtype=np.float64)
    with np.load(demo.CHECK) as stored:
        stored_field = np.asarray(stored["field"], dtype=np.float64)
        stored_losses = np.asarray(stored["losses"], dtype=np.float64)

    assert result.n_iter == stored_losses.shape[0] == demo.CHECK_ITER, REMAKE
    distance = np.linalg.norm(field - stored_field) / np.linalg.norm(
        stored_field - stored_field.mean()
    )
    assert distance <= MAP_RTOL, f"{REMAKE} The map at iteration 20 moved by {distance:.3g}."
    losses = np.asarray(result.losses, dtype=np.float64)
    worst = float(np.max(np.abs(losses - stored_losses) / np.abs(stored_losses)))
    assert worst <= LOSSES_RTOL, f"{REMAKE} The first 20 losses moved by up to {worst:.3g}."
