"""The calibration of ``[mps.float32]`` of ``tests/tolerances.toml`` on the GPU of a Mac (LF102), by
the rule of ``docs/policy/TOLERANCES.md``: every reference input, the largest error, x 10.

Run by hand, from the root of a checkout on a Mac; it writes nothing, neither a reference file nor
the tolerances::

    uv run --locked python -m bench.mps_calibration          # on MPS
    uv run --locked python -m bench.mps_calibration --cpu    # on the CPU, to try the script

It computes in float32, twice, every configuration of ``tests/reference/`` compared in float32,
with the data, the operators and the comparison of ``tests/reference/test_reference.py``, against
the stored values, which it only reads; and the inputs of ``tests/backend/test_mps.py``, the test
that reads the row, against the CPU in float64. For each family it prints the largest share of the
starting values, the pair the rule gives and where the share occurs; then the row, and the families
above the starting value (rtol 1e-4, atol 1e-6), which a maintainer decides (rule 4).
Exit status: 0 when every configuration ran, 1 without MPS, 2 when one failed to run or has NaN at
other positions.
"""

from __future__ import annotations

import math
import platform
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tests.reference._compare import Tolerance, assert_within

import estel
from estel.backend import _registry

TOOLS = Path(__file__).resolve().parents[1] / "tools"
RUNS = 2
STARTING = (1e-4, 1e-6)
"""The starting values of float32 (reference, §5.2), which the rule does not exceed by itself."""
INPUTS = ("2D", "2D masked", "1D", "HEALPix", "2D+1D", "2D large")
"""The data of ``tests/backend/test_mps.py``."""

Found = dict[tuple[str, str], dict[str, Any]]
"""``(family, comparison)`` -> the largest errors of the comparison."""


def _compare(actual: Any, expected: Any, label: str, family: str, found: Found) -> str | None:
    """Record the errors of one comparison; the message when shapes or NaN positions differ. A
    value beyond the starting tolerance is recorded, not an error: its share says so."""
    before = len(found)
    try:
        assert_within(
            actual,
            expected,
            Tolerance(*STARTING, "the starting values"),
            label,
            against="reference",
            then="",
            record=lambda largest: found.__setitem__((family, label), largest),
        )
    except AssertionError as error:
        return str(error) if len(found) == before else None
    return None


def _references(found: Found) -> list[str]:
    """Every configuration of the reference files compared in float32; what failed."""
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    from tests.reference import test_reference as reference

    from make_reference import CASES, parameters_of, stored_inputs, stored_reference, stored_values

    failed: list[str] = []
    for case, entry in CASES.items():
        arrays = reference._load(reference.DIRECTORY, case)
        for config in entry.configs:
            if (case, config) in reference.FLOAT64_ONLY:
                continue
            stored = stored_reference(arrays, config)
            parameters = parameters_of(arrays)["configs"][config]
            try:
                values, own = reference._estel(parameters, stored_inputs(arrays, config), stored)
            except (RuntimeError, NotImplementedError, TypeError) as error:
                failed.append(f"{case} {config}: {type(error).__name__}: {error}")
                continue
            pairs = [(k, values[k], v) for k, v in stored_values(arrays, config).items()]
            pairs += [(f"reference.{k}", own[k], v) for k, v in stored.items()]
            for key, actual, expected in pairs:
                label = f"{case} {config} {key}"
                family = "reference" if key.startswith("reference.") else reference._family(key)
                message = _compare(actual, expected, label, family, found)
                failed += [message] if message else []
    return failed


def _inputs_of_the_test(device: str, found: Found) -> list[str]:
    """The data of the test of MPS, on ``device`` in float32 against the CPU in float64."""
    from tests.backend.test_mps import _data

    failed: list[str] = []
    for name in INPUTS:
        vectors = []
        for where, dtype in ((device, "float32"), ("cpu", "float64")):
            estel.set_default_device(where)
            estel.set_default_dtype(dtype)  # type: ignore[arg-type]
            data, build = _data(name)
            vectors.append(build().apply(data).to_vector().cpu().double().numpy())
        message = _compare(vectors[0], vectors[1], f"test_mps {name}", "vector", found)
        failed += [message] if message else []
    return failed


def _rounded_up(value: float) -> float:
    """``value`` rounded up to one significant digit."""
    exponent = math.floor(math.log10(value))
    digit = math.ceil(round(value / 10**exponent, 9))
    return float(f"{digit}e{exponent}")


def _pair(share: float) -> tuple[float, float]:
    """The pair the rule gives (rule 2): ten times the share, in units of the starting values."""
    rtol = _rounded_up(10 * share * STARTING[0]) if share else 0.0
    return rtol, rtol * STARTING[1] / STARTING[0]


def _rows(shares: dict[str, float]) -> None:
    """Print the pair the rule gives for the row, from the families that do not exceed the starting
    value, and those that do, for a maintainer to decide (rule 4). Those far below the row take no
    sub-table (rule 3): the one test that reads the row compares flat vectors."""
    above = [f for f, share in shares.items() if _pair(share)[0] > STARTING[0] * (1 + 1e-9)]
    others = {f: share for f, share in shares.items() if f not in above}
    if others:
        worst = max(others, key=lambda f: others[f])
        rtol, atol = _pair(others[worst])
        print(f"\nthe row, from {worst}: rtol {rtol:.0e}, atol {atol:.0e}")
    if above:
        print(
            f"above the starting value: {', '.join(above)}. A maintainer decides whether the row "
            "takes that value or leaves these families out (rule 4)."
        )


def main() -> int:
    arguments = sys.argv[1:]
    if set(arguments) - {"--cpu"}:
        print(f"unknown arguments {arguments}: the only option is --cpu.")
        return 2
    device = "cpu" if "--cpu" in arguments else "mps"
    if device == "mps" and not torch.backends.mps.is_available():
        print("PyTorch sees no MPS device here; add --cpu to try the script on the CPU.")
        return 1
    warnings.simplefilter("ignore")
    print(
        f"macOS {platform.mac_ver()[0]}, {platform.machine()}, Python {platform.python_version()}, "
        f"NumPy {np.__version__}, PyTorch {torch.__version__}, device {device}, float32"
    )
    print(f"shares of the starting values: rtol {STARTING[0]:g}, atol {STARTING[1]:g}")
    runs: list[Found] = []
    failed: list[str] = []
    for i in range(RUNS):
        start = time.perf_counter()
        found: Found = {}
        estel.set_default_device(device)
        estel.set_default_dtype("float32")
        assert _registry.default_device() == device
        failed += _references(found) + _inputs_of_the_test(device, found)
        runs.append(found)
        print(
            f"run {i + 1}: {len(found)} comparisons, {time.perf_counter() - start:.0f} s",
            flush=True,
        )
    keys = runs[0].keys() & runs[1].keys()
    moved = sum(runs[0][k]["used"] != runs[1][k]["used"] for k in keys)
    print(f"comparisons whose share differs between the two runs: {moved}\n")

    largest: dict[str, tuple[float, str]] = {}
    for run in runs:
        for (family, label), errors in run.items():
            at = tuple(errors["used_at"])
            where = (
                f"{label} {at}: |error| {errors['used_error']:.2g}, "
                f"|reference| {errors['used_reference']:.2g}"
            )
            if family not in largest or errors["used"] > largest[family][0]:
                largest[family] = (errors["used"], where)
    print(f"{'family':17}{'share':>9}  {'rtol, atol':16}where")
    for family, (share, where) in largest.items():
        rtol, atol = _pair(share)
        print(f"{family:17}{share:9.2g}  {f'{rtol:.0e}, {atol:.0e}':16}{where}")
    _rows({family: share for family, (share, _) in largest.items()})
    for message in dict.fromkeys(failed):  # once, though both runs fail
        print(f"FAILED {message}")
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
