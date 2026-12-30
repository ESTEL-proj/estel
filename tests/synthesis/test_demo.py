"""The check of the demonstration of the README (``assets/demo/``): it says when its GIFs must be
made again.

The demonstration is a synthesis of the turbulence map and one of smooth blobs, 100 iterations on
CPU in float32 from the default start (``assets/demo/make_demo.py``). The check runs that of the
turbulence map alone, the same call as the other. It does not replay the float32 run: in
float32, L-BFGS takes another path from its first step on another machine (the map at iteration
20 of CI's x86 runner was 0.069 from that of an Apple M1 Pro, as far as a float64 run), so no
tolerance separates rounding from a real change. It runs the same call in float64 for 11
iterations, where rounding moves the map by about 1e-15 and a small change of the statistics or
of the step of L-BFGS by 1e-3 or more (measured on PR #403), and compares the number of
iterations, the map at iteration 11 and the 11 losses with ``assets/demo/check.npz``, which
``make demo`` writes with the GIFs. The run takes ``max_iter=12``: L-BFGS also stops at
⌊5 x ``max_iter`` / 4⌋ evaluations of the loss (M-SYN-LBFGS), and in float64 ``max_iter=11``
stops after 9 iterations, ``max_iter=12`` (15 evaluations) after 11, those of a longer run (10
until LF59 and LF70).

Eleven iterations see no change of a default that acts later, such as ``history_size`` (50): the
check also compares the defaults of ``synthesize_from_maps`` that the demonstration relies on
with those stored by ``make demo``. It does not see a change that acts on the blobs alone, such as
one of the bound of the index (M-SYN-INIT), which the turbulence map does not reach: run
``make demo`` by hand after such a change.

It runs in the fast tier, so that a pull request that changes the statistics or the synthesis
fails before it merges, and its author runs ``make demo``. It runs on PyTorch in float64,
whatever the dtype of the run, on the 64 x 64 map of the demonstration, which a smaller map would
not check. On the JAX backend it compares the defaults only: the demonstration and its stored run
are PyTorch's, and the L-BFGS of JAX, optax's, takes another path from the first line search
(reference, §10.3.3; measured on LF1: 12 iterations where PyTorch makes 10). The syntheses of each
backend get their own references with card W2.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from estel import _config
from estel.backend import _registry
from estel.backend._protocol import Backend

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "assets" / "demo" / "make_demo.py"

# Provisional tolerances, kept here and not in tests/tolerances.toml by the maintainer's decision
# of 19 December 2026, until the maintainer measures another machine (a GPU and an x86 CPU on
# Datarmor) and sets them by the rule of docs/policy/TOLERANCES.md, the largest spread x 10. On
# an Apple M1 Pro, in float64: a start moved by one ulp moved the map at iteration 10 by 8e-16,
# and relative noise of 1e-10 at every evaluation by 1.6e-10; |W x|^1.001 moved it by 1.7e-3,
# a step size of 0.99 by 9.4e-3.
MAP_RTOL = 1e-9
"""The map at iteration 11: ‖a - b‖ / ‖b - mean(b)‖, b the stored map; relative to the stored
map with its mean removed, since its mean, 20.3, is 80 times its standard deviation."""
LOSSES_RTOL = 1e-9
"""The 11 losses, each relative to the stored one."""

REMAKE = (
    "The demonstration of the README is out of date: the statistics or the synthesis changed. "
    "Run `make demo` in this pull request, which makes assets/demo/synthesis-light.gif, "
    "assets/demo/synthesis-dark.gif and assets/demo/check.npz again, and commit the three files."
)


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_demo", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demonstration_is_up_to_date(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """The defaults, the map at iteration 11 and the 11 losses of the demonstration's call in
    float64 are those stored with its GIFs; on another backend than PyTorch, the defaults only."""
    demo = _script()
    with np.load(demo.CHECK) as stored:
        expected = np.asarray(stored["field"], dtype=np.float64)
        expected_losses = np.asarray(stored["losses"], dtype=np.float64)
        expected_settings = json.loads(str(stored["settings"]))
    settings = json.loads(json.dumps(demo.defaults()))
    both = settings.keys() & expected_settings.keys()
    one_side = settings.keys() ^ expected_settings.keys()  # a keyword added or removed
    changed = sorted(one_side | {k for k in both if settings[k] != expected_settings[k]})
    assert not changed, f"{REMAKE} Defaults of synthesize_from_maps changed: {', '.join(changed)}."
    if backend.name != "torch":
        return  # the stored run is PyTorch's: another L-BFGS takes another path (module docstring)

    monkeypatch.setattr(_config, "_dtype", demo.CHECK_DTYPE)
    monkeypatch.setattr(_registry, "_device", "cpu")
    result = demo.synthesize(demo.CHECK_MAX_ITER)
    actual = np.asarray(backend.to_numpy(result.field), dtype=np.float64)
    assert result.n_iter == expected_losses.shape[0] == demo.CHECK_ITER, REMAKE
    distance = np.linalg.norm(actual - expected) / np.linalg.norm(expected - expected.mean())
    assert distance <= MAP_RTOL, f"{REMAKE} The map at iteration 11 moved by {distance:.3g}."
    losses = np.asarray(result.losses, dtype=np.float64)
    worst = float(np.max(np.abs(losses - expected_losses) / np.abs(expected_losses)))
    assert worst <= LOSSES_RTOL, f"{REMAKE} The 11 losses moved by up to {worst:.3g}."
