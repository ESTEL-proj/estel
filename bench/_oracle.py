"""The oracle's statistics of a benchmark case, for ``make bench BENCH_CHECK=oracle``.

An optimisation that changes values updates ``docs/maths.md`` and the oracle ``estel._spec`` in
the same pull request (AGENTS.md, rule 4), and its runs are checked against the oracle's values
on the same inputs. Nothing here is new: the oracle is called as the reference values call it
(``_oracle`` of ``tools/make_reference.py``), in float64, on the inputs of the case cast from
their dtype, without normalisation; the reference of M-NORM of its statistics
(``make_reference.reference_of``) normalises both sides (``make_reference.normalize``); and the
comparison is that of the reference tests (``assert_reference`` of
``tests/reference/test_reference.py``), with the tolerances of ``tests/tolerances.toml`` for the
dtype of the run, the device class and the family (Part I, §5.2).

The modules of ``tools/`` are imported as pytest imports them (``pythonpath`` of
``pyproject.toml``): ``tools/`` is put on the path when the oracle is first asked for.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bench._cases import FAMILIES, Case, Inputs
from estel._spec import common

TOOLS = Path(__file__).resolve().parent.parent / "tools"
# The variable of tests/reference/test_reference.py that names the file where its comparisons
# append their largest errors, for the calibration of the tolerances.
CALIBRATION = "ESTEL_REFERENCE_ERRORS"


def _tools_on_path() -> None:
    """``tools/`` on the path, as pytest's ``pythonpath`` puts it: ``make_reference`` and the
    modules that ``tests/reference/test_reference.py`` imports from there."""
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))


@dataclass(frozen=True)
class Oracle:
    """The oracle's values of a case, keyed as an ESTEL run stores them (``bench/_estel.py``)
    and normalised by ``reference``, the reference of M-NORM of the oracle's statistics;
    ``parameters``, what the oracle was given; ``seconds``, the time it took."""

    expected: dict[str, NDArray[Any]]
    reference: dict[str, NDArray[Any]]
    parameters: dict[str, Any]
    seconds: float


def parameters(case: Case) -> dict[str, Any]:
    """What ``make_reference._oracle`` is given for ``case``: the operator of
    ``bench/_estel.py``, every pair of channels (``cross_matrix=None``). A tensor product keeps
    ESTEL's default low-pass, ``"ST"``; the default path (``defaults``) standardises and
    computes the spectrum with its defaults, the estimator chosen by the oracle as ESTEL
    chooses it."""
    if case.healpix:
        return {
            "geometry": "healpix", "nside": 2**case.depth, "J": case.J, "L": case.L,
            "standardize": False,
        }  # fmt: skip
    if case.tensor_prod:
        return {
            "geometry": "tensor_prod", "blocks": list(case.blocks), "pbc": list(_seq(case.pbc)),
            "J": list(_seq(case.J)), "L": list(_seq(case.L)), "lowpass": "ST",
            "standardize": False,
        }  # fmt: skip
    return {
        "geometry": "2d", "pbc": bool(case.pbc), "J": case.J, "L": case.L,
        "standardize": case.defaults, "compute_PS": case.defaults,
        "spectrum": {"Jmin": 0, "n_bins": None, "method": "auto"},
    }  # fmt: skip


def _seq(value: Any) -> tuple[Any, ...]:
    return tuple(value) if isinstance(value, tuple | list) else (value,)


def _float64(array: Any) -> NDArray[Any]:
    """``array`` in float64 or complex128, as the reference tests compare ESTEL's values."""
    found = np.asarray(array)
    return found.astype(np.complex128 if np.iscomplexobj(found) else np.float64)


def oracle_statistics(case: Case, inputs: Inputs) -> Oracle:
    """The oracle's values on the inputs of ``case``, keyed as an ESTEL run stores them: the
    families, divided by the oracle's reference; on the default path also ``PS``, ``PS_raw``
    (the same normalised spectrum: ``PS_raw`` is divided by that reference before it is
    compared) and the flat vector of the normalised statistics (M-FLAT). Without normalisation
    (every case but the default path) the vector holds coefficients that are not normalised,
    which the tolerances of the reference values are not for (Part I, §5.2): it is not
    compared with the oracle, only with ``main``."""
    _tools_on_path()
    from make_reference import _oracle, normalize, reference_of

    p = parameters(case)
    start = time.perf_counter()
    raw = _oracle(p, _float64(inputs.field), inputs.mask, None)
    seconds = time.perf_counter() - start
    if case.tensor_prod:
        p["scales"] = [int(j) for j in raw["J"]]
    reference = {key: np.asarray(value) for key, value in reference_of(raw).items()}
    normalised = normalize(raw, reference, p)
    expected = {name: np.asarray(normalised[name]) for name in FAMILIES}
    if case.defaults:
        expected.update(PS=np.asarray(normalised["PS"]), PS_raw=np.asarray(normalised["PS"]))
        expected["vector"] = common.spec_flatten(normalised, flatten_complex=True)
    return Oracle(expected, reference, p, seconds)


def as_compared(case: Case, actual: dict[str, NDArray[Any]], oracle: Oracle) -> dict[str, Any]:
    """The arrays of an ESTEL run as they are compared with ``oracle.expected``, in float64:
    the statistics without normalisation divided by the oracle's reference, as the reference
    tests divide ESTEL's runs ``raw``; those of the default path, normalised by ESTEL itself
    (``norm="self"``), as they are, and ``PS_raw`` divided by the oracle's reference."""
    _tools_on_path()
    from make_reference import normalize

    if case.defaults:
        compared = {name: _float64(actual[name]) for name in oracle.expected if name != "PS_raw"}
        spectrum = {"PS": _float64(actual["PS_raw"])}
        compared["PS_raw"] = normalize(spectrum, oracle.reference, oracle.parameters)["PS"]
        return compared
    raw = {name: _float64(actual[name]) for name in FAMILIES}
    normalised = normalize(raw, oracle.reference, oracle.parameters)
    return {name: normalised[name] for name in FAMILIES}


def assert_reference(
    actual: NDArray[Any],
    expected: NDArray[Any],
    label: str,
    family: str,
    dtype: str,
    found: list[dict[str, Any]],
) -> None:
    """``assert_reference`` of ``tests/reference/test_reference.py``: same shape, NaN at the
    same positions, ``|actual - expected| <= atol + rtol |expected|`` with the tolerances of
    ``tests/tolerances.toml``; the largest errors of the comparison appended to ``found``.

    ``ESTEL_REFERENCE_ERRORS`` is unset meanwhile: the file it names collects the errors of the
    reference inputs alone, which calibrate the tolerances (docs/policy/TOLERANCES.md), and
    the benchmark's inputs are not among them."""
    _tools_on_path()
    from tests.reference.test_reference import assert_reference as compare

    calibration = os.environ.pop(CALIBRATION, None)
    try:
        compare(actual, expected, label, family, dtype, found)
    finally:
        if calibration is not None:
            os.environ[CALIBRATION] = calibration
