"""Parity of ``STOperatorTensorProd`` with STL on tensor products (task T3.2, issue #23; transfer
document, Part II, §14.3, §14.4; maths.md M-DATA-TENSORPROD, M-W1-TENSORPROD, M-LP,
M-IDX-TENSORPROD, M-S-TENSORPROD, M-BORDER-TENSORPROD, M-NORM-TENSORPROD; OP-30, OP-34, OP-42,
OP-43, OP-81, OP-82).

The fixtures of T3.4 (STL `2D+1D` at ``8f51143``):

* ``scattering_tensor_prod``: the vanilla statistics of every configuration, STL's
  ``lowpass="ST"`` and ``None``; ESTEL's operator, which has no ``lowpass`` (M-LP), runs with
  ``norm="none"`` on the stored field, with the other parameters the manifest records;
* ``statistics_tensor_prod``: the normalised statistics of three runs (``norm="self"``,
``norm="ref"`` by
  the first one's reference, ``norm="self"`` with ``ref_batch_mean``), their references and the
  two flat vectors; ESTEL's operators are built with STL's ``standardize=False``.

What ESTEL changed on purpose since (LF57, LF33) is no longer compared (``_compare.REMOVED``): the
synthesis loss and its gradient (``gradient_tensor_prod``), which hold ``var``, not at all.

Every comparison is in float64, with the tolerances of transfer document, Part II, §14.3: same
full-grid shapes, NaN at the same positions, values within rtol 1e-10 and atol 0.1 x rtol x max|STL|
(for ``mean``, its scale is the standard deviation of the data). STL interleaves the downsamplings
and the block convolutions as ESTEL does (M-W1-TENSORPROD); the second layer is summed as a Gram
product (M-GRAM): the difference is rounding.
"""

from __future__ import annotations

import warnings
from functools import cache
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data1D, Data2D, DataTensorProd, STOperatorTensorProd, STStatistics, _config
from estel.backend import _registry
from tests.parity._compare import (
    SINGLE,
    assert_parity,
    compares,
    full_grid,
    load_fixture,
    read_manifest,
    wavelet_terms_tensor_prod,
    without_changed_s2,
    without_cross_s1,
    without_removed_means,
)

pytestmark = pytest.mark.maths(
    "M-DATA-TENSORPROD",
    "M-W1-TENSORPROD",
    "M-LP",
    "M-IDX-TENSORPROD",
    "M-S-TENSORPROD",
    "M-BORDER-TENSORPROD",
    "M-NORM-TENSORPROD",
)
GEOMETRIES = {"2D": Data2D, "1D": Data1D}
FAMILIES = ("S1", "S2", "S3", "S4")
MODES = {"ST": "st", None: "none"}
SLOW = ("D",)  # three blocks: 1.5 s of CPU on one thread


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parity runs in float64 (transfer document, Part II, §14.3)."""
    monkeypatch.setattr(_config, "_dtype", "float64")


@cache
def _arrays(case: str) -> dict[str, NDArray[Any]]:
    return load_fixture(case)


def _parameters(case: str) -> dict[str, Any]:
    parameters: dict[str, Any] = read_manifest()[f"{case}.npz"]["parameters"]
    return parameters


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _data(field: NDArray[np.float64], blocks: list[str], pbc: list[bool]) -> DataTensorProd:
    return DataTensorProd(field, [GEOMETRIES[b] for b in blocks], pbc=pbc)


def _operator(data: DataTensorProd, J: Any, **options: Any) -> STOperatorTensorProd:  # noqa: N803
    with warnings.catch_warnings():
        # OP-3, tested in tests/scattering: the means that the crop leaves without pixels.
        warnings.filterwarnings("ignore", r".*mean\(s\) have (no|a single) pixel left", UserWarning)
        # STL's standardize=False (OP-120), unless the case standardises; without the
        # spectrum, which the fixtures do not hold (LF10).
        fixed = {"standardize": False, "compute_PS": False}
        return STOperatorTensorProd(data, J, **{**fixed, **options})


def _scattering_runs() -> list[Any]:
    return [
        pytest.param(
            name,
            lowpass,
            id=f"{name}-{MODES[lowpass]}",
            # The runs of one configuration in one worker: they share _run.
            marks=(
                pytest.mark.xdist_group(f"parity_tensor_prod_{name}"),
                *((pytest.mark.slow,) if name in SLOW else ()),
            ),
        )
        for name, config in _parameters("scattering_tensor_prod")["configs"].items()
        for lowpass in config["lowpass"]
    ]


@cache
def _run(name: str) -> STStatistics:
    """ESTEL's statistics of a configuration of ``scattering_tensor_prod``, computed once for both
    of STL's settings. The tests read them and never change them."""
    parameters = _parameters("scattering_tensor_prod")
    config = parameters["configs"][name]
    case = parameters["cases"][config["case"]]
    matrix = config.get("cross_matrix")
    field = _arrays("scattering_tensor_prod")[f"{name}_field"]
    data = _data(field, case["blocks"], case["pbc"])
    return _operator(
        data,
        case["J"],
        # STL's default, 2 in every 1D block, where ESTEL has 1 in the first of 1D blocks alone
        # (M-ORIENT-TENSORPROD).
        L=[4 if b == "2D" else 2 for b in case["blocks"]],
        standardize=config.get("standardize", False),
        cross_matrix=None if matrix is None else np.array(matrix, dtype=bool),
    ).apply(data, norm="none")


@pytest.mark.parametrize(("name", "lowpass"), _scattering_runs())
def test_statistics_equal_stl(name: str, lowpass: str | None) -> None:
    """``scattering_tensor_prod``: mean, var and S1 to S4 of each configuration, and the moments
    removed by ``standardize``, equal STL's runs with each of its low-pass settings ``lowpass``.
    ESTEL has no ``lowpass`` (maths.md M-LP): its one run, with the low-pass filter of every
    block, is compared with both, at STL's scales; in STL the wavelet scales of ``lowpass=None``
    are bit for bit those of ``"ST"``, and so are S3 and S4. But what ESTEL changed on purpose
    (``_compare.REMOVED``): on open blocks, S3 and S4, and the S1 and S2 means that the crop of
    M-CROP leaves empty (LF57), which are NaN in ESTEL; ``var``, and the S2 of the scales the
    plan corrects (LF33, M-COV).

    Slow: case D, three blocks (2D + 1D + 1D), takes 1.5 s of CPU on one thread; it runs in the
    full tier only."""
    config = _parameters("scattering_tensor_prod")["configs"][name]
    arrays = _arrays("scattering_tensor_prod")
    stats = _run(name)
    prefix = f"{name}_{MODES[lowpass]}"
    scale = float(np.sqrt(np.max(arrays[f"{prefix}_var"])))
    assert_parity(_numpy(stats.full_grid("mean")), arrays[f"{prefix}_mean"], scale=scale)
    if compares("scattering_tensor_prod", name, "var"):
        assert_parity(_numpy(stats.full_grid("var")), arrays[f"{prefix}_var"])
    for family in ("S1", "S2"):
        grid = full_grid(arrays, f"{prefix}_{family}")
        found = wavelet_terms_tensor_prod(_numpy(stats.full_grid(family)), grid)
        found, grid = (
            without_removed_means(g, "scattering_tensor_prod", name) for g in (found, grid)
        )
        if family == "S2":
            found, grid = (
                without_changed_s2(g, "scattering_tensor_prod", name) for g in (found, grid)
            )
        else:  # the cross S1 is no longer STL's (LF28; M-S1-EPS)
            found, grid = without_cross_s1(found), without_cross_s1(grid)
        assert_parity(found, grid)
    for family in ("S3", "S4"):
        if compares("scattering_tensor_prod", name, family):
            grid = full_grid(arrays, f"{name}_st_{family}")
            assert_parity(wavelet_terms_tensor_prod(_numpy(stats.full_grid(family)), grid), grid)
    if config.get("standardize", False):
        assert stats._standardization is not None
        for key, removed in zip(
            ("mean_pre_std", "std_pre_std"), stats._standardization, strict=True
        ):
            assert_parity(_numpy(removed), arrays[f"{prefix}_{key}"])
    else:
        assert stats._standardization is None


@pytest.mark.parametrize("operator_runs", ["store-load", "store_batch_mean"])
def test_normalised_statistics_equal_stl(operator_runs: str) -> None:
    """``statistics_tensor_prod``: the three runs and the references of the two ``norm="self"``
    runs (``S2_ref_sqrt_chan_diag``) equal STL's (maths.md M-NORM-TENSORPROD), but what LF33
    changed (``_compare.REMOVED``): ``var``, which ``norm="self"`` still sets to 1, its reference,
    S1 and S2 at the one scale the plan corrects, and the flat vectors. As in STL, the first two
    runs are one operator, applied with ``norm="self"`` then ``norm="ref"`` (STL's ``store_ref``
    then ``load_ref``), whose stored reference normalises the other field; the third is a new
    operator (task T2.19). One operator per test (``operator_runs``), each under 0.3 s of CPU."""
    parameters = _parameters("statistics_tensor_prod")
    arrays = _arrays("statistics_tensor_prod")
    blocks, pbc, J = parameters["blocks"], parameters["pbc"], parameters["J"]  # noqa: N806
    field = _data(arrays["field"], blocks, pbc)
    operator = _operator(field, J)
    runs: dict[str, STStatistics] = {}
    if operator_runs == "store-load":
        runs["store"] = operator.apply(field, norm="self")
        runs["load"] = operator.apply(_data(arrays["other_field"], blocks, pbc), norm="ref")
    else:
        runs["store_batch_mean"] = operator.apply(field, ref_batch_mean=True)
    for run, stats in runs.items():
        var_ref = arrays[
            "store_batch_mean_var_ref" if run == "store_batch_mean" else "store_var_ref"
        ]
        scale = float(np.sqrt(np.max(arrays[f"{run}_var"] * var_ref)))
        assert_parity(_numpy(stats.full_grid("mean")), arrays[f"{run}_mean"], scale=scale)
        if run == "store":
            assert_parity(_numpy(stats.full_grid("var")), arrays["store_var"])
        grids = {f: (_numpy(stats.full_grid(f)), full_grid(arrays, f"{run}_{f}")) for f in FAMILIES}
        if run != "load":
            assert stats._reference is not None
            s2_ref = full_grid(arrays, f"{run}_s2_ref")
            grids["s2_ref"] = (_numpy(stats._reference.s2_sqrt), s2_ref)
        for family, (found, expected) in grids.items():
            # LF6: at STL's scales, the low-pass entries of S3 and S4 left out.
            found = wavelet_terms_tensor_prod(found, expected, 2 if family == "s2_ref" else 3)
            if family in ("S1", "S2", "s2_ref"):
                found, expected = (
                    without_removed_means(g, "statistics_tensor_prod", SINGLE)
                    for g in (found, expected)
                )
            if family == "S1":  # the cross S1 is no longer STL's (LF28; M-S1-EPS)
                found, expected = without_cross_s1(found), without_cross_s1(expected)
            assert_parity(found, expected)
