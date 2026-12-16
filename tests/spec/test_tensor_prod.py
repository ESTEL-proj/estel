"""The oracle of tensor products against STL's parity fixtures (task T3.3, issue #126; maths.md
section 3; reference, §4.2 and §5.1; transfer document, Part II, §12.11 and §14.3).

The fixtures of T3.4 (``scattering_tensor_prod``, ``statistics_tensor_prod``, STL `2D+1D` at
``8f51143``) hold STL's statistics of tensor-product fields. The oracle ``spec_apply_tensor_prod``
runs on the same fields, with the parameters the manifest records, and every stored array is
compared with ``assert_parity``: same full-grid shape, NaN at the same positions, values within the
float64 tolerances of transfer document, Part II, §14.3 (for ``mean``, atol = 0.1 x rtol x
sqrt(max(var))). The oracle brings the field to the level of a scale in every block first, STL
interleaves the downsamplings and the block convolutions (M-W1-TENSORPROD): the difference is
rounding.

Every test runs in the fast tier, except case D of ``scattering_tensor_prod`` (three blocks), which
runs in the full tier.

A disagreement is a finding about ``docs/maths.md`` or about the oracle: do not change the
oracle, a fixture or a tolerance to make a test pass; report the M- ID, the configuration and
the coefficients on the issue.
"""

from __future__ import annotations

import inspect
from functools import cache
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel._spec import cartesian, common
from estel._spec import tensor_prod as spec
from tests.parity._compare import (
    assert_parity,
    compares,
    full_grid,
    load_fixture,
    read_manifest,
    without_removed_means,
)

pytestmark = pytest.mark.maths(
    "M-NOT-TENSORPROD",
    "M-DATA-TENSORPROD",
    "M-W1-TENSORPROD",
    "M-LP",
    "M-IDX-TENSORPROD",
    "M-S-TENSORPROD",
    "M-BORDER-TENSORPROD",
    "M-NORM-TENSORPROD",
    "M-DEF-TENSORPROD",
    "M-MOM",
    "M-STD",
    "M-CHAN",
    "M-FLAT",
)
GRIDS = ("S1", "S2", "S3", "S4")
# M-DATA-TENSORPROD: the number of spatial axes of a block.
AXES = {"2D": 2, "1D": 1}
MODES = {"ST": "st", None: "none"}
SLOW = ("D",)


@cache
def _arrays(case: str) -> dict[str, NDArray[Any]]:
    return load_fixture(case)


def _parameters(case: str) -> dict[str, Any]:
    parameters: dict[str, Any] = read_manifest()[f"{case}.npz"]["parameters"]
    return parameters


def _scattering_runs() -> list[Any]:
    out = []
    for name, config in _parameters("scattering_tensor_prod")["configs"].items():
        for lowpass in config["lowpass"]:
            marks = (pytest.mark.slow,) if name in SLOW else ()
            out.append(pytest.param(name, lowpass, id=f"{name}-{MODES[lowpass]}", marks=marks))
    return out


@pytest.mark.parametrize(("name", "lowpass"), _scattering_runs())
def test_scattering_equals_the_fixture(name: str, lowpass: str | None) -> None:
    """``mean``, ``var``, S1 to S4 as stored (S1 and S2 only with ``lowpass=None``), and the
    moments of the standardisation, of each configuration of ``scattering_tensor_prod``, without
    normalisation; but what the crop of M-CROP changes on open blocks since LF57: S3 and S4
    there, and the S1 and S2 means it leaves empty, which are NaN in the oracle.

    Slow: case D, three blocks, about 0.8 s of CPU locally and over 1 s on CI.
    """
    parameters = _parameters("scattering_tensor_prod")
    config = parameters["configs"][name]
    case = parameters["cases"][config["case"]]
    arrays = _arrays("scattering_tensor_prod")
    prefix = f"{name}_{MODES[lowpass]}"
    out = spec.spec_apply_tensor_prod(
        arrays[f"{name}_field"],
        [AXES[block] for block in case["blocks"]],
        case["pbc"],
        case["J"],
        lowpass=lowpass,
        norm="none",
        standardize=config.get("standardize", False),
        cross_matrix=config.get("cross_matrix"),
    )
    scale = float(np.sqrt(np.max(arrays[f"{prefix}_var"])))
    assert_parity(out["mean"], arrays[f"{prefix}_mean"], scale=scale)
    assert_parity(out["var"], arrays[f"{prefix}_var"])
    for family in GRIDS if lowpass == "ST" else ("S1", "S2"):
        # Not what LF57 changed on purpose (``tests/parity/_compare.REMOVED``): S3 and S4 of the
        # open blocks, and the S1 and S2 means that the crop leaves empty, NaN in both here.
        if compares("scattering_tensor_prod", name, family):
            grid = full_grid(arrays, f"{prefix}_{family}")
            grid = without_removed_means(grid, "scattering_tensor_prod", name)
            assert_parity(out[family], grid)
    if config.get("standardize", False):
        for key in ("mean_pre_std", "std_pre_std"):
            assert_parity(out[key], arrays[f"{prefix}_{key}"])


def test_normalised_statistics_equal_the_fixture() -> None:
    """The three runs of ``statistics_tensor_prod`` (``norm="self"``, ``norm="ref"`` with its
    reference, ``norm="self"`` with ``ref_batch_mean``), their references and the two flat vectors:
    the real one from ``spec_apply_tensor_prod(..., flatten=True)``, the complex one from
    ``spec_flatten``."""
    parameters = _parameters("statistics_tensor_prod")
    arrays = _arrays("statistics_tensor_prod")
    options = {
        "blocks": [AXES[block] for block in parameters["blocks"]],
        "pbc": parameters["pbc"],
        "J": parameters["J"],
        "lowpass": parameters["lowpass"],
        "standardize": False,  # as STL computed the fixture (OP-120)
    }
    store = spec.spec_apply_tensor_prod(arrays["field"], norm="self", flatten=True, **options)
    runs = {
        "store": store,
        "load": spec.spec_apply_tensor_prod(
            arrays["other_field"], norm="ref", ref=store["reference"], **options
        ),
        "store_batch_mean": spec.spec_apply_tensor_prod(
            arrays["field"], norm="self", ref_batch_mean=True, **options
        ),
    }
    for run, out in runs.items():
        # The raw var of the run, from the expected side: its normalised var times var_ref.
        var_ref = arrays[
            "store_batch_mean_var_ref" if run == "store_batch_mean" else "store_var_ref"
        ]
        scale = float(np.sqrt(np.max(arrays[f"{run}_var"] * var_ref)))
        assert_parity(out["mean"], arrays[f"{run}_mean"], scale=scale)
        assert_parity(out["var"], arrays[f"{run}_var"])
        for family in GRIDS:
            assert_parity(out[family], full_grid(arrays, f"{run}_{family}"))
        if run != "load":
            assert_parity(out["reference"]["var"], arrays[f"{run}_var_ref"])
            assert_parity(out["reference"]["sigma"], full_grid(arrays, f"{run}_s2_ref"))
    assert_parity(common.spec_flatten(store, flatten_complex=False), arrays["vector_complex"])
    assert_parity(store["vector"], arrays["vector_real"])


@pytest.mark.parametrize(
    ("ndim", "shape", "pbc"),
    [
        pytest.param(2, (16, 16), True, id="2d"),
        pytest.param(1, (16,), False, id="1d"),
        pytest.param(1, (16,), True, id="1d-periodic"),
    ],
)
def test_one_block_equals_the_cartesian_oracle(
    ndim: int, shape: tuple[int, ...], pbc: bool
) -> None:
    """With ``lowpass=None``, a tensor product of one block is its Cartesian geometry (OP-82):
    same families, same full grids, the 1D block with its tensor default L = 2. On open data,
    since LF33, the oracle of 1D and 2D data is centred (M-COV), and so S1, normalised by the
    centred S2, to S4 differ, that of tensor products not until LF33's pull request for tensor
    products: the test asserts it, family by family, until then."""
    field = np.random.default_rng(12).standard_normal((2, *shape))
    out = spec.spec_apply_tensor_prod(field, [ndim], [pbc], [2], lowpass=None, norm="self")
    assert out["L"] == [4 if ndim == 2 else 2]
    expected = cartesian.spec_apply(field, ndim, pbc, None, 2, out["L"][0], norm="self")
    for family in ("mean", "var", *GRIDS):
        if not pbc and family in GRIDS:
            assert out[family].shape == expected[family].shape, family
            np.testing.assert_array_equal(np.isnan(out[family]), np.isnan(expected[family]), family)
            with pytest.raises(AssertionError, match="coefficients differ"):
                assert_parity(out[family], expected[family])
        else:
            assert_parity(out[family], expected[family])


def _with_nan() -> NDArray[np.float64]:
    """Two channels, one NaN: since LF8 the NaN of a single map are its mask
    (M-MASK-TENSORPROD, ``tests/spec/test_mask_tensor_prod.py``), those of batched data are
    refused (LF54)."""
    field = np.random.default_rng(13).standard_normal((2, 8, 8, 8))
    field[0, 0, 0, 0] = np.nan
    return field


@pytest.mark.parametrize(
    ("array", "J", "L", "match"),
    [
        pytest.param(_with_nan(), None, None, "mask of a single map only", id="nan-OP-80"),
        pytest.param(np.zeros((8, 8, 6)), [1, 3], None, "not divisible", id="size-OP-8"),
        pytest.param(np.zeros((8, 8, 8)), 1, None, "one entry per block", id="int-J"),
        pytest.param(np.zeros((8, 8, 8)), np.int64(1), None, "one entry per block", id="numpy-J"),
        pytest.param(np.zeros((8, 8, 8)), None, np.int64(2), "one entry per block", id="numpy-L"),
    ],
)
def test_invalid_data_raise(array: NDArray[Any], J: Any, L: Any, match: str) -> None:  # noqa: N803
    """A NaN in batched data without mask (OP-80 until LF8; since LF8, M-MASK-TENSORPROD and
    LF54: the NaN of a single map are its mask), a size not divisible by 2^(J_a - 1) (OP-8), and
    a J or L that is not a list, a NumPy integer included (OP-83), raise a ``ValueError``."""
    with pytest.raises(ValueError, match=match):
        spec.spec_data_tensor_prod(array, [2, 1], [True, True], J, L)


@pytest.mark.maths("M-DEF-TENSORPROD")
def test_the_oracle_applies_its_own_defaults() -> None:
    """``spec_apply_tensor_prod`` called without ``lowpass``, ``norm``, ``ref_batch_mean`` or
    ``standardize`` takes the defaults of M-DEF-TENSORPROD, as ``spec_defaults_tensor_prod``
    lists them."""
    defaults = spec.spec_defaults_tensor_prod([2, 1], (8, 8, 8))
    parameters = inspect.signature(spec.spec_apply_tensor_prod).parameters
    for name in ("lowpass", "norm", "ref_batch_mean", "standardize"):
        assert parameters[name].default == defaults[name], name


def test_caller_lists_and_defaults() -> None:
    """The caller's lists J and L are left unchanged (OP-83), and their ``None`` entries take the
    default of the block (M-DEF-TENSORPROD)."""
    field = np.random.default_rng(13).standard_normal((8, 8, 8))
    scales, orientations = [None, 1], [None, None]
    x, n_scales, n_orient, _ = spec.spec_data_tensor_prod(
        field, [2, 1], [True, False], scales, orientations
    )
    assert scales == [None, 1]
    assert orientations == [None, None]
    assert (x.shape, n_scales, n_orient) == ((1, 1, 8, 8, 8), [1, 1], [4, 2])
