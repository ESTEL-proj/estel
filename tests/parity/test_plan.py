"""Parity of the plan's means with STL: borders, crops, masks and denominators (task T2.3,
issue #15; maths.md M-BORDER, M-MASK, M-MEAN).

Compares ``estel.scattering._plan.build_plan_single_domain`` with the fixtures ``plan_2d`` (STL
`master`) and ``plan_1d`` (STL `2D+1D`), which record, for every mean of STL's loop, the border
STL's border method returns, the number of pixels its ``maskmean`` divides by, and (for the
configurations marked ``"weights"``) the pixels it averages, in the order of STL's loops (the cases'
docstrings, ``tools/stl_parity/cases/plan_2d.py``). The comparison is exact: borders and counts are
integers, weights 0 or 1.

Where STL divides by zero (a count of 0), the coefficient is NaN, in STL and in ESTEL (maths.md
M-MEAN, OP-3): the test checks that the plan lists exactly those means as empty, leaves them
without weights, and computes every other one with STL's denominator.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data, Data1D, Data2D
from estel.scattering._plan import STPlanSingleDomain, build_plan_single_domain
from estel.wavelets._operator import MeanWeights, border_width_cartesian
from tests.parity._compare import compares, load_fixture, read_manifest

CASES: dict[str, type[Data2D] | type[Data1D]] = {"plan_2d": Data2D, "plan_1d": Data1D}
pytestmark = pytest.mark.maths("M-BORDER", "M-MASK", "M-MEAN")


def _parameters(case: str) -> dict[str, Any]:
    parameters: dict[str, Any] = read_manifest()[f"{case}.npz"]["parameters"]
    return parameters


def _configs() -> list[tuple[str, str]]:
    return [(case, name) for case in sorted(CASES) for name in _parameters(case)["configs"]]


def _family(key: Any) -> str:
    """The family whose means a key of the plan holds: ``"mean"`` for mean and var, the family of
    its first item otherwise (``"S1"`` for S1 and S2)."""
    return "mean" if key == "moments" else str(key[0])


def _compared(case: str, name: str, key: Any) -> bool:
    """Whether the mean ``key`` of ``name`` is still compared with STL: neither its family nor
    the mean itself removed (``compares``)."""
    return compares(case, name, _family(key)) and compares(case, name, key)


def _stl_order(J: int) -> list[tuple[str, tuple[tuple[int, ...], ...], int, Any]]:  # noqa: N803
    """The means of the fixtures, in STL's loop order: (label, histories, level, plan key)."""
    order: list[tuple[str, tuple[tuple[int, ...], ...], int, Any]] = [
        ("mean and var", ((),), 0, "moments")
    ]
    for j3 in range(J):
        order.append((f"S1 and S2 (j={j3})", ((j3,),), j3, ("S1", j3)))
        for j2 in range(j3 + 1):
            order.append((f"S3 (j2={j2}, j3={j3})", ((j2, j3), (j3,)), j3, ("S3", j2, j3)))
            for j1 in range(j2 + 1):
                key = ("S4", j1, j2, j3)
                order.append((f"S4 (j1={j1}, j2={j2}, j3={j3})", ((j1, j3), (j2, j3)), j3, key))
    return order


def _lookup(plan: STPlanSingleDomain, key: Any) -> MeanWeights:
    if key == "moments":
        return plan.moments
    family, *index = key
    if family == "S1":
        return plan.first_layer[index[0]]
    if family == "S3":
        return plan.s3[(index[0], index[1])]
    return plan.s4[(index[0], index[1], index[2])]


def _data(case: str, name: str, fixture: dict[str, NDArray[Any]]) -> tuple[Data, int]:
    config = _parameters(case)["configs"][name]
    cls = CASES[case]
    shape = (config["N"],) * cls.ndim
    mask = None if config["mask"] is None else fixture[f"mask_{config['mask']}"] > 0
    return cls(np.zeros(shape), mask=mask, pbc=config["pbc"]), config["J"]


def _build(data: Data, J: int, L: int) -> STPlanSingleDomain:  # noqa: N803
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-13, checked in tests/scattering
        return build_plan_single_domain(data, J, L)


@pytest.mark.parametrize(("case", "name"), _configs())
def test_borders_equal_stl(case: str, name: str) -> None:
    """M-BORDER: the border of each mean, before the reduction of OP-13, is STL's. Since LF57 no
    mean of ESTEL takes it: the means of 1D and 2D data and of the blocks of tensor products take
    M-CROP; ``border_width_cartesian`` stays as STL's rule, which this fixture records."""
    fixture = load_fixture(case)
    data, n_scales = _data(case, name, fixture)
    kernel_size = _parameters(case)["K"]
    expected = fixture[f"{name}_border"]
    pbc = data.pbc
    assert isinstance(pbc, bool)  # Cartesian data: one boolean
    got = [
        max(border_width_cartesian(h, level, kernel_size, pbc) for h in histories)
        for _, histories, level, _ in _stl_order(n_scales)
    ]
    np.testing.assert_array_equal(np.asarray(got, dtype=np.float64), expected)


@pytest.mark.parametrize(("case", "name"), _configs())
def test_denominators_and_weights_equal_stl(case: str, name: str) -> None:
    """M-MEAN: the means where STL divides by zero are the plan's empty means (OP-3); every
    other denominator, and the averaged pixels where stored, are STL's. The means whose windows
    changed on purpose (``compares``: those of S3 and S4 on open data since M-CROP, and the S1
    and S2 mean of scale 3 of the open configurations, now empty) are not compared; every other
    mean is."""
    fixture = load_fixture(case)
    parameters = _parameters(case)
    data, n_scales = _data(case, name, fixture)
    order = _stl_order(n_scales)
    counts = fixture[f"{name}_count"]
    assert len(counts) == len(order)
    plan = _build(data, n_scales, parameters["L"])
    # The means of STL's loop with their counts, then the compared ones only.
    means = [(entry[3], int(count)) for entry, count in zip(order, counts, strict=True)]
    compared = [(key, count) for key, count in means if _compared(case, name, key)]
    empty = {key for key, count in compared if count == 0}
    listed = {
        *(("S1", j) for j in plan.empty_scales),
        *(("S3", *p) for p in plan.empty_s3_pairs),
        *(("S4", *t) for t in plan.empty_s4_triples),
    }
    assert {key for key in listed if _compared(case, name, key)} == empty
    for key in empty:
        with pytest.raises(KeyError):
            _lookup(plan, key)
    got = [(key, _lookup(plan, key)) for key, count in compared if count > 0]
    found = np.asarray([w.denominator for _, w in got])
    np.testing.assert_array_equal(found, [count for _, count in compared if count > 0])
    if not parameters["configs"][name]["weights"]:
        return
    for level in range(n_scales):
        # The fixture stacks the averaged pixels of every mean of STL with a pixel at this level.
        stored = [key for key, count in means if count > 0 and _lookup_level(key) == level]
        expected = dict(zip(stored, fixture[f"{name}_weights_{level}"], strict=True))
        for key, weights in got:
            if weights.level == level:
                np.testing.assert_array_equal(weights.weights, expected[key], str(key))


def _lookup_level(key: Any) -> int:
    """The level of the mean ``key`` in 1.0.0, that of the scale of its last convolution."""
    return 0 if key == "moments" else int(key[-1])


def test_fixtures_exercise_the_cases_they_are_for() -> None:
    """The fixtures are useful only if they reduce some borders (OP-13), mask some pixels, and
    hold configurations where STL divides by zero (OP-3) and where it does not."""
    for case in CASES:
        fixture = load_fixture(case)
        configs = _parameters(case)["configs"]
        # Without mask, a reduced border shows as a count above the crop of the border itself.
        open_counts, open_borders = fixture["open_count"], fixture["open_border"]
        order = _stl_order(configs["open"]["J"])
        n, ndim = configs["open"]["N"], CASES[case].ndim
        full = [
            float((n // 2**level - 2 * border) ** ndim) if n // 2**level > 2 * border else -1.0
            for (_, _, level, _), border in zip(order, open_borders, strict=True)
        ]
        assert any(f != c for f, c in zip(full, open_counts, strict=True)), case
        assert any(np.any(fixture[f"{name}_count"] == 0) for name in configs), case
        stored = [name for name in configs if configs[name]["weights"]]
        assert stored, case
        assert all(np.all(fixture[f"{name}_count"] > 0) for name in stored), case
