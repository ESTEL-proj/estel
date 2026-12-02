"""The oracle's statistics of a benchmark case, for ``make bench BENCH_CHECK=oracle``.

An optimisation that changes values updates ``docs/maths.md`` and the oracle ``estel._spec`` in
the same pull request (AGENTS.md, rule 4), and its runs are checked against the oracle's values
on the same inputs. The oracle is called as the reference values call it (``_oracle`` of
``tools/make_reference.py``), in float64, on the inputs of the case cast from their dtype,
without normalisation, and the reference of M-NORM of its statistics
(``make_reference.reference_of``) normalises both sides (``make_reference.normalize``), so that
the comparison is on normalised coefficients (Part I, §5.2). The benchmark's inputs are not the
reference inputs, on which the rows ``[reference.*]`` of ``tests/tolerances.toml`` are
calibrated: the comparison is that of the tests against a float64 computation on other inputs,
with the row ``[rounding.<dtype>]`` (``docs/agents/testing.md``, "Tolerances"; as
``tests/scattering/test_operator.py`` compares the operator with the oracle): ``|actual -
expected| <= atol x max |expected| + rtol |expected|``, ``mean``'s ``atol`` relative to the
largest value it averages; same shape and NaN at the same positions, as the reference tests
require (:func:`compare`).

The modules of ``tools/`` are imported as pytest imports them (``pythonpath`` of
``pyproject.toml``): ``tools/`` is put on the path when the oracle is first asked for.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from tests._tolerances import ROUNDING

from bench._cases import FAMILIES, Case, Inputs
from estel._spec import common

TOOLS = Path(__file__).resolve().parent.parent / "tools"


def _tools_on_path() -> None:
    """``tools/`` on the path, as pytest's ``pythonpath`` puts it: ``make_reference`` and the
    modules it imports from there."""
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))


@dataclass(frozen=True)
class Oracle:
    """The oracle's values of a case, keyed as an ESTEL run stores them (``bench/_estel.py``)
    and normalised by ``reference``, the reference of M-NORM of the oracle's statistics;
    ``parameters``, what the oracle was given; ``mean_scale``, the largest modulus of the values
    that ``mean`` averages (the field, standardised when the case standardises it), to which
    its ``atol`` is relative; ``seconds``, the time the oracle took."""

    expected: dict[str, NDArray[Any]]
    reference: dict[str, NDArray[Any]]
    parameters: dict[str, Any]
    mean_scale: float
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
    which the comparison on normalised coefficients is not for (Part I, §5.2): it is not
    compared with the oracle."""
    _tools_on_path()
    # Follow-up, tracked outside this change: a public name for this call of the oracle in
    # tools/make_reference.py (a protected path: CODEOWNER approval).
    from make_reference import _oracle, normalize, reference_of

    p = parameters(case)
    field = _float64(inputs.field)
    start = time.perf_counter()
    raw = _oracle(p, field, inputs.mask, None)
    seconds = time.perf_counter() - start
    if case.tensor_prod:
        p["scales"] = [int(j) for j in raw["J"]]
    reference = {key: np.asarray(value) for key, value in reference_of(raw).items()}
    normalised = normalize(raw, reference, p)
    expected = {name: np.asarray(normalised[name]) for name in FAMILIES}
    if case.defaults:
        expected.update(PS=np.asarray(normalised["PS"]), PS_raw=np.asarray(normalised["PS"]))
        expected["vector"] = common.spec_flatten(normalised, flatten_complex=True)
    averaged = field
    if "mean_pre_std" in raw:  # standardised (M-STD): mean averages the standardised field
        spatial = (None,) * (field.ndim - 2)
        mean, std = (
            np.asarray(raw[key])[(..., *spatial)] for key in ("mean_pre_std", "std_pre_std")
        )
        averaged = (field - mean) / std
    modulus = np.abs(averaged)
    if inputs.mask is not None:
        modulus = modulus[..., ~inputs.mask]
    return Oracle(expected, reference, p, float(modulus.max()), seconds)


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


def compare(
    actual: NDArray[Any], expected: NDArray[Any], dtype: str, scale: float | None = None
) -> float | None:
    """Compare ``actual`` with the oracle's ``expected``: same shape, NaN at the same positions,
    and elsewhere ``|actual - expected| <= atol x scale + rtol |expected|`` (complex moduli),
    with ``(rtol, atol)`` of ``[rounding.<dtype>]`` in ``tests/tolerances.toml`` and ``scale``
    the largest modulus of ``expected`` unless given. Raises ``AssertionError``, naming the
    worst coefficient, otherwise. Returns the largest share of the tolerance used, ``|actual -
    expected| / (atol x scale + rtol |expected|)`` (1 is the tolerance), or None when nothing
    is compared."""
    rtol, atol = ROUNDING[dtype]
    if actual.shape != expected.shape:
        raise AssertionError(f"shape {actual.shape}, the oracle's is {expected.shape}")
    nan_actual, nan_expected = np.isnan(actual), np.isnan(expected)
    if not np.array_equal(nan_actual, nan_expected):
        positions = np.argwhere(nan_actual != nan_expected)
        first = [tuple(int(i) for i in q) for q in positions[:5]]
        raise AssertionError(
            f"NaN positions differ from the oracle's at {len(positions)} indices, first {first}"
        )
    valid = ~nan_expected
    if not valid.any():
        return None
    got, want = actual[valid], expected[valid]
    # 1.0 where the array is zero, as the tests that read [rounding] scale their atol.
    largest = (float(np.abs(want).max()) if scale is None else scale) or 1.0
    error = np.abs(got.astype(np.complex128) - want)
    allowed = atol * largest + rtol * np.abs(want)
    share = error / np.maximum(allowed, 1e-300)
    failing = ~(error <= allowed)
    if failing.any():
        worst = int(np.argmax(np.where(failing, share, -1.0)))
        index = tuple(int(i) for i in np.argwhere(valid)[worst])
        raise AssertionError(
            f"{int(failing.sum())} of {int(valid.sum())} coefficients differ beyond atol "
            f"{atol:g} x {largest:.3g} + rtol {rtol:g} x |oracle| ([rounding.{dtype}] of "
            f"tests/tolerances.toml); worst at {index}: ESTEL {actual[index]}, oracle "
            f"{expected[index]}, difference {error[worst]:.3g}, allowed {allowed[worst]:.3g}"
        )
    return float(share.max())
