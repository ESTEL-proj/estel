"""The synthesis references: ESTEL's syntheses against the runs stored in
``tests/reference/synthesis/`` (card W2; reference, §5.1, the row "Synthesis", §5.2 and §7.1;
``tests/reference/AGENTS.md``).

``tools/make_reference.py``, which a maintainer runs, writes one file per case of
``tools/synthesis_reference.py``: per configuration, the target maps, what the synthesis is
given, the settings its manifest reports, and, from each backend on CPU in float64, the loss
after each of its first iterations, the fields after them and its two counts. Syntheses
have no oracle (reference, §5.1), so these references come from ESTEL itself, per backend;
``SYNTHESIS_REFERENCE`` versions them. Each test runs one configuration again, on its stored
target and with its stored parameters (``synthesis_reference.synthesize``), and compares:

* the settings and the two counts, which must be equal;
* the losses and the fields, with ``assert_within`` of ``tests/reference/_compare.py``: same
  shape, ``|actual - expected| <= atol + rtol |expected|``, with the tolerances of
  ``[synthesis.float64.<device>]`` of ``tests/tolerances.toml`` for the family (``losses``,
  ``field``).

**In float64 only**, whatever the dtype of the run: a float32 run leaves the float64 trajectory
within a few iterations (measured from the same start: the loss by up to 18 %), so no tolerance
separates rounding from a real change (``docs/policy/TOLERANCES.md``, "The synthesis
references"), as for the demonstration of the README (``tests/synthesis/test_demo.py``).

**Per backend.** The run is compared with the stored run of its own backend, never with that of
the other: their optimisers take other paths and their seeds draw other starts (reference,
§10.3.1). A file that holds no run of a backend fails there, and says that a maintainer
generates it: one command writes the runs of every backend
(``synthesis_reference.BACKENDS``).

The largest errors of each comparison are recorded as those of the reference values
(``test_reference._record_errors``, with the table ``synthesis``): a run of the full tier ends
with their lines ``REFERENCE_ERRORS``, from which the tolerances are calibrated on CI.

Two tests run in the fast tier and run no synthesis: the files of the directory are those of the
cases, with their configurations and parameters, and they hold a run of every backend.

Slow: each other test runs a synthesis of about 12 evaluations of the loss and its gradient, on
32 x 32 pixels with J = 3 or on 768 HEALPix pixels with J = 2, 0.2 to 1 s on PyTorch and 5 to 20 s
on JAX, nearly all of it compilation; these are the cases of card W2, which a smaller size would
not be, and the reference outputs run in the full tier (reference, §5.1, the row "Synthesis").

If a test fails, stop: report the configuration and the values its message names in an issue;
never regenerate a reference file or loosen ``tests/tolerances.toml``. A card that changes the
syntheses follows ``docs/agents/value_changes.md``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import synthesis_reference
from estel import _config
from estel.backend._protocol import Backend
from make_reference import parameters_of
from tests._tolerances import synthesis_tolerance
from tests.reference._compare import Tolerance, assert_within
from tests.reference.test_reference import _device, _directory, _load, _record_errors

pytestmark = pytest.mark.maths(
    "M-SYN-TARGET",
    "M-SYN-INIT",
    "M-SYN-NYQ",
    "M-SYN-LOSS",
    "M-SYN-LBFGS",
    "M-SYN-OUT",
    "M-SYN-OPS",
)
DTYPE = synthesis_reference.DTYPE
REPORT = (
    "Stop: report the configuration and these values in an issue; never regenerate a synthesis "
    "reference or loosen tests/tolerances.toml (tests/reference/AGENTS.md). If your task is a "
    "card that changes the syntheses, follow docs/agents/value_changes.md."
)


def _params() -> list[Any]:
    """Every configuration of every case of ``synthesis_reference.CASES``."""
    return [
        pytest.param(case, config, id=f"{case}-{config}")
        for case, entry in synthesis_reference.CASES.items()
        for config in entry.configs
    ]


def test_the_files_are_those_of_the_cases() -> None:
    """The directory holds one file per case of ``synthesis_reference.CASES`` and no other, and
    each file the configurations of its case, with their parameters: a case or a configuration
    taken out of the tables does not leave a file that nothing compares. In the fast tier: it
    runs no synthesis."""
    directory = _directory() / synthesis_reference.SUBDIRECTORY
    files = sorted(path.stem for path in directory.glob("*.npz"))
    assert files == sorted(synthesis_reference.CASES), (
        f"{directory} holds {files}, the cases are {sorted(synthesis_reference.CASES)}. {REPORT}"
    )
    for case, entry in synthesis_reference.CASES.items():
        stored = parameters_of(_load(directory, case))["configs"]
        assert tuple(stored) == entry.configs, f"{case}: the configurations differ. {REPORT}"
        for config in entry.configs:
            given = {key: value for key, value in stored[config].items() if key != "settings"}
            assert given == synthesis_reference.parameters(case, config), (
                f"{case} {config}: the stored parameters are not those of "
                f"tools/synthesis_reference.py. {REPORT}"
            )


def test_the_files_hold_a_run_of_every_backend() -> None:
    """Each configuration of each file has a run of every backend of
    ``synthesis_reference.BACKENDS``. In the fast tier, on PyTorch: without it, a file generated
    without JAX is seen by the slow tests on JAX alone, in the full tier."""
    directory = _directory() / synthesis_reference.SUBDIRECTORY
    missing = [
        f"{case} {config} {name}"
        for case, entry in synthesis_reference.CASES.items()
        for config in entry.configs
        for name in synthesis_reference.BACKENDS
        if sorted(synthesis_reference.stored_values(_load(directory, case), config, name))
        != ["counts", "field", "losses"]
    ]
    assert not missing, (
        f"{len(missing)} runs are missing from the synthesis references, first {missing[:3]}. A "
        "maintainer generates them with python tools/make_reference.py "
        f"{' '.join(synthesis_reference.CASES)} (card W2); an agent never does."
    )


@pytest.mark.slow
@pytest.mark.parametrize(("case", "config"), _params())
def test_synthesis_equals_the_reference(
    case: str,
    config: str,
    backend: Backend,
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
) -> None:
    """The settings, the counts, the losses and the fields of one configuration equal the
    stored run of this backend, in float64."""
    monkeypatch.setattr(_config, "_dtype", DTYPE)
    records: list[dict[str, Any]] = []
    record_property("reference_errors", records)
    arrays = _load(_directory() / synthesis_reference.SUBDIRECTORY, case)
    stored = parameters_of(arrays)["configs"][config]
    expected = synthesis_reference.stored_values(arrays, config, backend.name)
    assert sorted(expected) == ["counts", "field", "losses"], (
        f"{case} {config}: the reference file holds no run of the {backend.name} backend. A "
        f"maintainer generates it with python tools/make_reference.py {case} (card W2); an agent "
        "never does."
    )
    maps = synthesis_reference.stored_target(arrays, config)
    result = synthesis_reference.synthesize(stored, maps)
    field = np.asarray(backend.to_numpy(result.field))
    actual = synthesis_reference.values_of(result, field)

    settings, reference = synthesis_reference.settings_of(result), stored["settings"]
    changed = {
        key: (settings.get(key), reference.get(key))
        for key in sorted(settings.keys() | reference.keys())
        if key not in settings or key not in reference or settings[key] != reference[key]
    }
    assert not changed, (
        f"{case} {config}: the settings of the run differ from the reference's, (now, "
        f"reference): {changed}. {REPORT}"
    )
    assert actual["counts"].tolist() == expected["counts"].tolist(), (
        f"{case} {config}: the run made {actual['counts'].tolist()} iterations and evaluations "
        f"of the loss, the reference {expected['counts'].tolist()}. {REPORT}"
    )
    for family in ("losses", "field"):
        label = f"{case} {config} {backend.name}.{family}"
        _assert_reference(actual[family], expected[family], label, family, records)


def _assert_reference(
    actual: NDArray[Any],
    expected: NDArray[Any],
    label: str,
    family: str,
    records: list[dict[str, Any]],
) -> None:
    """Assert that ``actual`` equals the stored ``expected`` within the tolerances of
    ``[synthesis.float64.<device>]`` for ``family`` and the device class of the run; the largest
    errors of the comparison are recorded, pass or fail."""
    device = _device()
    rtol, atol = synthesis_tolerance(device, family)
    tolerance = Tolerance(rtol, atol, f"synthesis, {DTYPE}, {device}")

    def record(largest: dict[str, Any]) -> None:
        _record_errors(label, family, DTYPE, tolerance, largest, records, "synthesis")

    assert_within(
        actual, expected, tolerance, label, against="reference", then=REPORT, record=record
    )
