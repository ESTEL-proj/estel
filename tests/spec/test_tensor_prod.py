"""The oracle of tensor products against STL's parity fixtures (task T3.3, issue #126; maths.md
section 3; reference, §4.2 and §5.1; transfer document, Part II, §12.11 and §14.3).

The fixtures of T3.4 (``scattering_tensor_prod``, ``statistics_tensor_prod``, STL `2D+1D` at
``8f51143``) hold STL's statistics of tensor-product fields. The oracle ``spec_apply_tensor_prod``
runs on the same fields, with the parameters the manifest records, and every stored array that
ESTEL has not changed on purpose since (LF57, LF33; ``tests/parity/_compare.REMOVED``) is compared
with ``assert_parity``: same full-grid shape, NaN at the same positions, values within the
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
from collections.abc import Sequence
from functools import cache
from typing import Any
from unittest import mock

import numpy as np
import pytest
from numpy.typing import NDArray

from estel._spec import cartesian, common
from estel._spec import tensor_prod as spec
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
SLOW = (("D", None), ("D", "ST"), ("A", "ST"))
"""The slow runs, as pairs of a configuration and STL's ``lowpass``: both runs of D, and A-st
(``test_scattering_equals_the_fixture`` says why)."""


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
            # The runs of one configuration in one worker: they share _oracle_first_layer.
            marks: tuple[Any, ...] = (pytest.mark.xdist_group(f"spec_tensor_prod_{name}"),)
            marks += (pytest.mark.slow,) if (name, lowpass) in SLOW else ()
            out.append(pytest.param(name, lowpass, id=f"{name}-{MODES[lowpass]}", marks=marks))
    return out


INDEX_SETS = spec.spec_index_sets_lowpass_tensor_prod


def _oracle(name: str, second_layer: bool) -> dict[str, Any]:
    """The oracle on the field of the configuration ``name`` of ``scattering_tensor_prod``,
    without normalisation, with its parameters, computing only what the test compares: the
    first-layer maps, S1 and S2 at STL's scales, the wavelet scales of every block (those
    ``wavelet_terms_tensor_prod`` keeps; the S1 and S2 of the low-pass scales are removed,
    ``_compare.REMOVED``), their grids staying NaN at the low-pass scales; S3 and S4 at STL's
    scales with ``second_layer``, at none without. For the run, the index sets that
    ``spec_statistics_lowpass_tensor_prod`` and its windows read
    (``spec_index_sets_lowpass_tensor_prod``) keep those scales only: every coefficient computed
    takes the same steps as in the whole run, and the same value, bit for bit (no map of a
    wavelet scale reads one of a low-pass scale)."""

    def index_sets(J: Sequence[int], flags: Sequence[bool]) -> dict[str, list[Any]]:  # noqa: N803
        sets = INDEX_SETS(J, flags)

        def wavelet(j: tuple[int, ...]) -> bool:
            return all(j_a < J_a for j_a, J_a in zip(j, J, strict=True))

        def kept(scales: tuple[tuple[int, ...], ...]) -> bool:
            return second_layer and all(map(wavelet, scales))

        return {
            "all": [j for j in sets["all"] if wavelet(j)],
            **{f: [s for s in sets[f] if kept(s)] for f in ("S3", "S4")},
        }

    parameters = _parameters("scattering_tensor_prod")
    config = parameters["configs"][name]
    case = parameters["cases"][config["case"]]
    with mock.patch.object(spec, "spec_index_sets_lowpass_tensor_prod", index_sets):
        return spec.spec_apply_tensor_prod(
            _arrays("scattering_tensor_prod")[f"{name}_field"],
            [AXES[block] for block in case["blocks"]],
            case["pbc"],
            case["J"],
            # STL's default, 2 in every 1D block, where ESTEL has 1 in the first of 1D blocks
            # alone (M-ORIENT-TENSORPROD).
            [spec.ORIENTATIONS[AXES[block]] for block in case["blocks"]],
            norm="none",
            standardize=config.get("standardize", False),
            cross_matrix=config.get("cross_matrix"),
        )


@cache
def _oracle_first_layer(name: str) -> dict[str, Any]:
    """``_oracle(name, False)``, without S3 and S4, computed once for both runs of a
    configuration where they compare none. The tests read it and never change it."""
    return _oracle(name, False)


@pytest.mark.parametrize(("name", "lowpass"), _scattering_runs())
def test_scattering_equals_the_fixture(name: str, lowpass: str | None) -> None:
    """``mean``, ``var``, S1 to S4 as stored (S1 and S2 only for STL's ``lowpass=None``), and the
    moments of the standardisation, of each configuration of ``scattering_tensor_prod``, without
    normalisation; but what ESTEL changed on purpose (``tests/parity/_compare.REMOVED``): on open
    blocks, S3 and S4, and the S1 and S2 means that the crop of M-CROP leaves empty (LF57), which
    are NaN in the oracle; ``var``, and the S2 of the scales M-COV corrects (LF33); the S1 and S2
    of the scales with a low-pass filter (LF6). The oracle computes only what is compared
    (``_oracle``): S3 and S4 at STL's scales, since LF6 computes them at every scale of J' (A-st
    took 0.71 s of CPU with them all, 0.42 s with these; G-st 0.70 s, 0.04 s without them), and
    the first layer, S1 and S2 at the wavelet scales, those of the low-pass scales being removed
    (A-st 0.35 s alone; what is left, the arms and S3 and S4 at STL's scales, is compared).
    ``lowpass`` is the setting of STL's run in the fixture: the oracle has no such argument (M-LP),
    and its wavelet scales are those of STL's ``lowpass=None`` and ``"ST"`` alike, bit for bit in
    STL (M-LP, "Checked"). Where S3 and S4 are not compared, its run is the same for both STL
    runs of the configuration, and computed once (``_oracle_first_layer``).

    Slow: case D, three blocks, which took about 0.8 s of CPU locally and over 1 s on CI while
    the oracle computed its S3 and S4, which it does not compare; without them it takes under
    0.4 s, and whether it returns to the fast tier is the maintainer's call. And A-st, whose
    oracle computes S3 and S4 at STL's scales, which it compares, uncached (``_oracle``, not
    ``_oracle_first_layer``): 0.42 s of CPU locally, but 1.0 to 1.2 s on CI, in one process as
    in pytest-xdist workers (decided by the maintainer on 20 December 2026). A-none stays in the
    fast tier.
    """
    parameters = _parameters("scattering_tensor_prod")
    config = parameters["configs"][name]
    arrays = _arrays("scattering_tensor_prod")
    prefix = f"{name}_{MODES[lowpass]}"
    second_layer = lowpass == "ST" and any(
        compares("scattering_tensor_prod", name, f) for f in ("S3", "S4")
    )
    out = _oracle(name, True) if second_layer else _oracle_first_layer(name)
    scale = float(np.sqrt(np.max(arrays[f"{prefix}_var"])))
    assert_parity(out["mean"], arrays[f"{prefix}_mean"], scale=scale)
    if compares("scattering_tensor_prod", name, "var"):
        assert_parity(out["var"], arrays[f"{prefix}_var"])
    for family in GRIDS if lowpass == "ST" else ("S1", "S2"):
        if compares("scattering_tensor_prod", name, family):
            grid = full_grid(arrays, f"{prefix}_{family}")
            if not second_layer:
                # STL's low-pass scales, which the oracle did not compute: all removed.
                grid = without_removed_means(grid, "scattering_tensor_prod", name)
                inside = tuple(slice(n) for n in np.shape(out[family]))
                beyond = np.ones(grid.shape, dtype=bool)
                beyond[inside] = False
                assert np.isnan(grid[beyond]).all()
                grid = grid[inside]
            found = wavelet_terms_tensor_prod(out[family], grid)  # LF6: STL's scales
            if family in ("S1", "S2"):
                found, grid = (
                    without_removed_means(g, "scattering_tensor_prod", name) for g in (found, grid)
                )
            if family == "S2":
                found, grid = (
                    without_changed_s2(g, "scattering_tensor_prod", name) for g in (found, grid)
                )
            if family == "S1":  # the cross S1 is no longer STL's (LF28; M-S1-EPS)
                found, grid = without_cross_s1(found), without_cross_s1(grid)
            assert_parity(found, grid)
    if config.get("standardize", False):
        for key in ("mean_pre_std", "std_pre_std"):
            assert_parity(out[key], arrays[f"{prefix}_{key}"])


def _normalised_options() -> dict[str, Any]:
    parameters = _parameters("statistics_tensor_prod")
    return {
        "blocks": [AXES[block] for block in parameters["blocks"]],
        "pbc": parameters["pbc"],
        "J": parameters["J"],
        "standardize": False,  # as STL computed the fixture (OP-120)
    }


@cache
def _store() -> dict[str, Any]:
    """The run ``store`` of ``statistics_tensor_prod``, computed once: the run ``load`` takes its
    reference. The tests read it and never change it. Without the vector, which they do not
    compare."""
    field = _arrays("statistics_tensor_prod")["field"]
    return spec.spec_apply_tensor_prod(field, norm="self", **_normalised_options())


def _normalised_run(run: str) -> dict[str, Any]:
    arrays = _arrays("statistics_tensor_prod")
    if run == "store":
        return _store()
    if run == "load":
        reference = _store()["reference"]
        return spec.spec_apply_tensor_prod(
            arrays["other_field"], norm="ref", ref=reference, **_normalised_options()
        )
    return spec.spec_apply_tensor_prod(
        arrays["field"], norm="self", ref_batch_mean=True, **_normalised_options()
    )


@pytest.mark.xdist_group("spec_statistics_tensor_prod")  # the runs share _store()
@pytest.mark.parametrize("run", ["store", "load", "store_batch_mean"])
def test_normalised_statistics_equal_the_fixture(run: str) -> None:
    """Each of the three runs of ``statistics_tensor_prod`` (``norm="self"``, ``norm="ref"`` with
    the reference of the first, ``norm="self"`` with ``ref_batch_mean``) and the references of
    the two ``norm="self"`` runs, but what LF33 changed (``tests/parity/_compare.REMOVED``):
    ``var``, which ``norm="self"`` still sets to 1, its reference, S1 and S2 at the one scale
    M-COV corrects, and the two flat vectors (``test_flattening_follows_the_fixture``). One run
    per test, each under 0.3 s of CPU; the run ``store`` is computed once (``_store``)."""
    arrays = _arrays("statistics_tensor_prod")
    out = _normalised_run(run)
    # The raw var of the run, from the expected side: its normalised var times var_ref.
    var_ref = arrays["store_batch_mean_var_ref" if run == "store_batch_mean" else "store_var_ref"]
    scale = float(np.sqrt(np.max(arrays[f"{run}_var"] * var_ref)))
    assert_parity(out["mean"], arrays[f"{run}_mean"], scale=scale)
    if run == "store":
        assert_parity(out["var"], arrays["store_var"])
    grids = {f: (out[f], full_grid(arrays, f"{run}_{f}")) for f in GRIDS}
    if run != "load":
        grids["s2_ref"] = (out["reference"]["sigma"], full_grid(arrays, f"{run}_s2_ref"))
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


def test_flattening_follows_the_fixture() -> None:
    """The flattening still follows STL (M-FLAT): STL's grids of the run ``store`` of
    ``statistics_tensor_prod``, flattened by ``spec_flatten``, give STL's two flat vectors."""
    arrays = _arrays("statistics_tensor_prod")
    stl = {
        **{f: arrays[f"store_{f}"] for f in ("mean", "var")},
        **{f: full_grid(arrays, f"store_{f}") for f in GRIDS},
    }
    assert_parity(common.spec_flatten(stl, flatten_complex=False), arrays["vector_complex"])
    assert_parity(common.spec_flatten(stl, flatten_complex=True), arrays["vector_real"])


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
    """A tensor product of one block is its Cartesian geometry (OP-82): same families, same full
    grids, the low-pass scale of M-LOWPASS included (M-LP), and the same default L, 1 for a 1D
    block alone (M-ORIENT-TENSORPROD)."""
    field = np.random.default_rng(12).standard_normal((2, *shape))
    out = spec.spec_apply_tensor_prod(field, [ndim], [pbc], [2], norm="self")
    assert out["L"] == [4 if ndim == 2 else 1]
    expected = cartesian.spec_apply(field, ndim, pbc, None, 2, out["L"][0], norm="self")
    for family in ("mean", "var", *GRIDS):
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
    """``spec_apply_tensor_prod`` called without ``norm``, ``ref_batch_mean`` or ``standardize``
    takes the defaults of M-DEF-TENSORPROD, as ``spec_defaults_tensor_prod`` lists them; it has
    no ``lowpass`` (M-LP)."""
    defaults = spec.spec_defaults_tensor_prod([2, 1], (8, 8, 8))
    parameters = inspect.signature(spec.spec_apply_tensor_prod).parameters
    assert "lowpass" not in parameters
    assert "lowpass" not in defaults
    for name in ("norm", "ref_batch_mean", "standardize"):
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
