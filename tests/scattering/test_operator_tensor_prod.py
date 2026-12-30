"""``STOperatorTensorProd``: its construction, its errors, and what it shares with
``STOperator`` (task T3.2, issue #23; transfer document, Part II, §12.6; maths.md M-DATA-TENSORPROD,
M-DEF-TENSORPROD, M-LP, M-IDX-TENSORPROD, M-CROP, OP-3, OP-8, OP-34, OP-41, OP-82, OP-83).

The values are compared with STL in ``tests/parity/test_tensor_prod.py`` and with the oracle in
``tests/spec/test_operator_tensor_prod.py``; these tests check the operator itself: a tensor
product of one block gives the statistics of its Cartesian geometry (OP-82),
``estel.functional.scattering`` is ``apply``, ``from_statistics`` rebuilds the operator, a wrong
reference is refused before the loop, and the arguments are validated at construction with errors
that say what to do.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import estel
from estel import Data1D, Data2D, DataTensorProd, STOperator, STOperatorTensorProd, _config
from estel.backend import _registry
from estel.functional import _scattering
from estel.scattering._plan import STPlanTensorProd
from estel.statistics._layout import gather_tensor_prod, layout_tensor_prod
from estel.wavelets._operator_tensor_prod import WaveletOperatorTensorProd
from tests.parity._compare import assert_parity

pytestmark = [
    pytest.mark.maths("M-DATA-TENSORPROD", "M-DEF-TENSORPROD", "M-LP", "M-IDX-TENSORPROD"),
    # OP-3: the crop leaves some means of these small open blocks empty; tested below.
    pytest.mark.filterwarnings("ignore:.*have no pixel left:UserWarning"),
]


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _field(shape: tuple[int, ...], seed: int = 0) -> NDArray[np.float64]:
    values: NDArray[np.float64] = np.random.default_rng(seed).standard_normal(shape) + 0.2
    return values


def _space_time(shape: tuple[int, ...] = (1, 1, 8, 8, 8), seed: int = 0) -> DataTensorProd:
    return DataTensorProd(_field(shape, seed), [Data2D, Data1D], pbc=[True, False])


@pytest.mark.parametrize(
    ("cls", "shape", "L", "pbc"),
    [
        pytest.param(Data2D, (2, 2, 16, 16), 4, False, id="2D"),
        pytest.param(Data1D, (1, 2, 32), 2, False, id="1D"),
        pytest.param(Data2D, (2, 2, 16, 16), 4, True, id="2D-periodic"),
        pytest.param(Data1D, (1, 2, 32), 2, True, id="1D-periodic"),
    ],
)
def test_one_block_is_the_cartesian_geometry(
    cls: type[estel.Data],
    shape: tuple[int, ...],
    L: int,  # noqa: N803
    pbc: bool,
) -> None:
    """A tensor product of one block gives the statistics of its Cartesian geometry (maths.md
    OP-82, M-IDX-TENSORPROD, "One block"), open and periodic, with cross channels,
    ``norm="self"`` and the standardisation: on every coefficient, the low-pass terms of
    M-LOWPASS included and the terms 0 whatever the data left out alike, since LF6, and on the
    power spectrum, which has no low-pass bin then (M-PS-TENSORPROD, "One block")."""
    field = _field(shape)
    plain = cls(field, pbc=pbc)
    product = DataTensorProd(field, [cls], pbc=[pbc])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3
        expected = STOperator(plain, 2, L)
        operator = STOperatorTensorProd(product, [2], [L])
    reference, stats = expected.apply(plain), operator.apply(product)
    for family in ("mean", "var", "S1", "S2", "S3", "S4", "PS"):
        expected_grid = _numpy(reference.full_grid(family))
        assert_parity(_numpy(stats.full_grid(family)), expected_grid)


def test_functional_scattering_is_apply() -> None:
    """``estel.functional.scattering`` takes the plan and the filters of a tensor product: one
    pure function for both geometries, equal to ``apply``."""
    data = _space_time((2, 2, 8, 8, 8))
    operator = STOperatorTensorProd(data, compute_PS=False)
    stats = operator.apply(data)
    found = estel.functional.scattering(data, operator.plan, operator.filters)
    np.testing.assert_array_equal(_numpy(found.to_vector()), _numpy(stats.to_vector()))


def test_from_statistics_rebuilds_the_operator(tmp_path: Any) -> None:
    """``from_statistics`` gives the operator of statistics computed, saved and loaded, with
    the reference they were normalised with; ``STOperator.from_statistics`` points to it."""
    data = _space_time((1, 1, 8, 8, 8))
    stats = STOperatorTensorProd(data, [2, 1], compute_PS=False).apply(data)
    path = tmp_path / "stats.npz"
    stats.save(path)
    loaded = estel.STStatistics.load(path)
    rebuilt = STOperatorTensorProd.from_statistics(loaded)
    assert rebuilt.plan == stats._plan
    assert (rebuilt.J, rebuilt.L) == ((2, 1), (4, 2))
    with pytest.warns(UserWarning, match="replaces the reference"):
        again = rebuilt.apply(data)
    np.testing.assert_array_equal(_numpy(again.to_vector()), _numpy(stats.to_vector()))
    with pytest.raises(ValueError, match=r"use STOperatorTensorProd.from_statistics"):
        STOperator.from_statistics(stats)
    single_domain = STOperator(Data2D(_field((1, 1, 16, 16)), pbc=True), 2, compute_PS=False)
    with pytest.raises(ValueError, match=r"use STOperator.from_statistics"):
        STOperatorTensorProd.from_statistics(
            single_domain.apply(Data2D(_field((1, 1, 16, 16)), pbc=True))
        )
    expected = "STOperatorTensorProd(J=[2, 1], L=[4, 2], compute_PS=False, standardize=True"
    assert expected in repr(rebuilt)


def test_a_wrong_reference_is_refused_before_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``norm="ref"``, a reference of other blocks, J or low-pass flags, or of single-domain
    statistics, is refused before the loop runs (issue #23, decisions, point 4)."""
    data = _space_time()
    operator = STOperatorTensorProd(data, [2, 1], compute_PS=False)
    other = STOperatorTensorProd(data, [1, 1], compute_PS=False).apply(data)
    single_domain = STOperator(Data2D(_field((1, 1, 16, 16)), pbc=True), 2, compute_PS=False)
    stats_single_domain = single_domain.apply(Data2D(_field((1, 1, 16, 16)), pbc=True))

    def no_loop(name: str) -> Any:
        raise AssertionError("the loop ran before the reference was checked")

    monkeypatch.setattr(_scattering, "_loop", no_loop)
    with pytest.raises(ValueError, match=r"J = \[1, 1\] \(the operator has \[2, 1\]\)"):
        operator.apply(data, ref=other, norm="ref")
    with pytest.raises(ValueError, match=r"comes from single-domain statistics"):
        operator.apply(data, ref=stats_single_domain, norm="ref")
    with pytest.raises(ValueError, match=r'norm="ref" needs a reference'):
        operator.apply(data, norm="ref")


@pytest.mark.parametrize(
    "case",
    [
        "single-domain plan, filters of a product",
        "plan of a product, single-domain filters",
        "wavelets",
    ],
)
def test_parts_of_another_geometry_are_refused(case: str) -> None:
    """The plan and the filters of two operators, one single-domain and one of a tensor product, are
    refused with a ``TypeError`` (``STPlan._check_data``), and so is single-domain data given to the
    wavelet operator of a tensor product (``WaveletOperatorTensorProd.from_parts``; #144)."""
    product = _space_time()
    single_domain = Data2D(_field((1, 1, 8, 8)), pbc=True)
    with warnings.catch_warnings():
        # OP-3: the means that the crop leaves without pixels on these small blocks.
        warnings.filterwarnings("ignore", r".*mean\(s\) have (no|a single) pixel left", UserWarning)
        of_product = STOperatorTensorProd(product, [1, 1], compute_PS=False)
    of_single_domain = STOperator(single_domain, 1, compute_PS=False)
    if case == "wavelets":
        plan = of_product.plan
        assert isinstance(plan, STPlanTensorProd)
        with pytest.raises(TypeError, match=r"WaveletOperatorTensorProd takes a DataTensorProd"):
            WaveletOperatorTensorProd.from_parts(single_domain, plan.wavelets)
        return
    data, plan, filters = (
        (single_domain, of_single_domain.plan, of_product.filters)
        if case.startswith("single-domain")
        else (product, of_product.plan, of_single_domain.filters)
    )
    with pytest.raises(TypeError, match=r"the plan and the filters come from different operators"):
        estel.functional.scattering(data, plan, filters)


def test_arguments_are_checked_at_construction() -> None:
    """The errors of maths.md §3.1 and §3.10, at construction, saying what to do: single-domain
    data, every pixel missing (OP-3), J and L per block (OP-83), the
    sizes (OP-8), and data that differ from the plan when applied."""
    data = _space_time()
    with pytest.raises(TypeError, match=r"for 1D and 2D data, use STOperator"):
        STOperatorTensorProd(Data2D(_field((1, 1, 16, 16)), pbc=True))
    with pytest.raises(ValueError, match=r"every pixel is missing"):
        DataTensorProd(np.full((8, 8, 8), np.nan), [Data2D, Data1D], pbc=[True, True])
    with pytest.raises(TypeError, match=r"compute_PS=1: pass True, False or None"):
        STOperatorTensorProd(data, compute_PS=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"one J per block"):
        STOperatorTensorProd(data, 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"pass one per block"):
        STOperatorTensorProd(data, [2])
    with pytest.raises(ValueError, match=r"divisible by 2\^\(J_1-1\) = 16"):
        STOperatorTensorProd(data, [1, 5])
    with pytest.raises(ValueError, match=r"L = 1 or L = 2"):
        STOperatorTensorProd(data, None, [4, 3])
    J = [2, None]  # noqa: N806
    assert STOperatorTensorProd(data, J, compute_PS=False).J == (2, 1)
    assert J == [2, None]  # the caller's list is not completed in place (OP-83)
    operator = STOperatorTensorProd(data, compute_PS=False)
    with pytest.raises(ValueError, match=r"build a new STOperatorTensorProd"):
        operator.apply(DataTensorProd(_field((1, 1, 8, 8, 8)), [Data2D, Data1D], pbc=[True, True]))
    with pytest.raises(ValueError, match=r"Build a new\s+STOperatorTensorProd"):
        operator.apply(_space_time((1, 2, 8, 8, 8)))


@pytest.mark.parametrize("value", ["ST", None, True, False, "PS"])
def test_lowpass_is_refused_with_the_decision(value: object) -> None:
    """``STOperatorTensorProd`` has no ``lowpass`` since 19 December 2026: every block always has
    its low-pass filter (maths.md M-LP, M-LOWPASS). Any value, the former default ``"ST"``
    included, raises a ``TypeError`` that names the decision and says what to do, rather than
    Python's message on an unexpected argument; the signature has no ``lowpass``."""
    data = _space_time()
    with pytest.raises(TypeError, match=r"no lowpass since 19 December 2026.*Remove the argument"):
        STOperatorTensorProd(data, lowpass=value)  # type: ignore[call-arg]
    parameters = inspect.signature(STOperatorTensorProd).parameters
    assert list(parameters) == list(inspect.signature(STOperator).parameters)


def test_every_block_has_its_lowpass_filter_and_empty_means_warn() -> None:
    """A block whose sizes are not divisible by 2^J_a, 12 pixels with J = 3, has its low-pass
    filter, without a warning (maths.md M-LOWPASS, "Tensor products": OP-34 removed); a crop
    that leaves no pixel to a mean is never reduced (M-CROP, OP-13 removed): the mean is NaN,
    with one warning for the operator that lists it (OP-3)."""
    data = DataTensorProd(_field((1, 1, 8, 8, 12)), [Data2D, Data1D], pbc=[True, True])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        operator = STOperatorTensorProd(data, [2, 3], compute_PS=False)
    plan = operator.plan
    assert isinstance(plan, STPlanTensorProd)
    assert plan.lowpass_blocks == (True, True)
    assert tuple(operator.apply(data).full_grid("S1").shape[3:]) == (3, 4, 4, 2)
    open_data = DataTensorProd(_field((1, 1, 8, 8, 8)), [Data2D, Data1D], pbc=[False, False])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        open_operator = STOperatorTensorProd(open_data, [2, 2], compute_PS=False)
    assert not [w for w in caught if "too small for a border crop" in str(w.message)]
    empty = [w for w in caught if "have no pixel left" in str(w.message)]
    assert len(empty) == 1
    # At j3 = (1, 1) the 1D block has 4 pixels, fewer than twice the width of any arm.
    open_plan = open_operator.plan
    assert isinstance(open_plan, STPlanTensorProd)
    assert ((0, 0), (1, 1)) in open_plan.empty_s3_pairs
    # Both warnings point at the line that builds the operator.
    assert empty[0].filename == __file__


def test_tables_of_the_loop_grow_with_the_chunks() -> None:
    """The index and denominator tables of the loop, in the plan (``STPlanTensorProd.loop``), and
    of its gather (``gather_tensor_prod``) hold one entry per chunk of a segment, and the packs
    of S3 and S4 one row per kind of chunk, never one per coefficient (issue #23, decisions,
    point 4): here 2D + 1D + 1D, 16⁴, J = (2, 2, 2), 1,158,958 floats. The crops are the only
    pixel arrays, of the shape of one block. The operator is built, not applied."""
    data = DataTensorProd(
        np.zeros((1, 1, 16, 16, 16, 16)), [Data2D, Data1D, Data1D], pbc=[True, False, True]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        operator = STOperatorTensorProd(data, [2, 2, 2], compute_PS=False)
    plan = operator.plan
    assert isinstance(plan, STPlanTensorProd)
    loop = plan.loop
    n_chunks = sum(
        s.s3_rows.size + s.s4_rows.size + s.s3_denominators.size + s.s4_denominators.size
        for s in loop.second_layer
    )
    # One per run of segments of S3 or S4 of one orientation shape.
    gather = gather_tensor_prod(plan)
    packs = (*gather.s3_packs, *gather.s4_packs)
    # The runs with equal tables of the floats within a chunk share one array: counted once.
    within = {id(p.within): p.within.size for p in packs}
    tables = n_chunks + sum(within.values()) + sum(p.kinds.size + p.starts.size for p in packs)
    n_floats = layout_tensor_prod(plan).n_floats  # 1,158,958
    # 54,100 here: the chunks of S3 and S4 (rows and denominators), and their packs, whose
    # table of the floats within a chunk is one row of the orientations of each kind, at most
    # L³ = 4,096, shared by the runs of the scales j3 (M-LOWPASS: one per orientation shape).
    assert tables < n_floats / 20
    for second in loop.second_layer:
        for a, crops in enumerate(second.arm_crops):
            if crops is not None:
                assert crops.shape[0] == len(second.arms)
                assert crops.ndim == 1 + len(plan.wavelets.axes[a])
