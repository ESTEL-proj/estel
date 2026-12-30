"""The orientations of the blocks of a tensor product in the engine (maths.md M-ORIENT-TENSORPROD;
register card LF63), against the oracle: products with two 2D blocks, whose blocks after the first
2D one have their orientations over [0, 2π), and products of 1D blocks, whose first has L = 1 by
default. ``tests/spec/test_orientations_tensor_prod.py`` checks the oracle.

The other products, of one 2D block with 1D blocks, keep their orientations: the other tests of
tensor products and their references hold them.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data1D, Data2D, DataTensorProd, STOperatorTensorProd, STStatistics, _config
from estel._spec import tensor_prod as spec
from estel.backend import _registry
from estel.scattering._plan import build_statistics_plan_tensor_prod
from estel.statistics._grid import grids_tensor_prod
from estel.wavelets import _operator_tensor_prod
from estel.wavelets._operator_tensor_prod import build_wavelet_plan_tensor_prod
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-ORIENT-TENSORPROD")
GEOMETRIES = {2: Data2D, 1: Data1D}


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _field(seed: int, *spatial: int) -> NDArray[np.float64]:
    x = np.random.default_rng(seed).standard_normal((2, 2, *spatial)) + 0.3
    x[:, 1] = 0.6 * x[:, 0] + 0.8 * x[:, 1]
    return x


def _data(field: Any, blocks: tuple[int, ...], pbc: list[bool], mask: Any = None) -> DataTensorProd:
    return DataTensorProd(field, [GEOMETRIES[b] for b in blocks], mask, pbc=pbc)


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _close(actual: Any, expected: Any) -> None:
    rtol, atol = ROUNDING["float64"]
    scale = float(np.nanmax(np.abs(expected)))
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * scale, equal_nan=True)


def _hole(shape: tuple[int, ...], pixel: tuple[int, ...]) -> NDArray[np.bool_]:
    out = np.zeros(shape, dtype=bool)
    out[pixel] = True
    return out


@pytest.mark.parametrize(
    ("blocks", "spatial", "pbc", "J", "L", "mask", "norm"),
    [
        pytest.param(
            (2, 2), (4, 4, 4, 4), [True, True], [1, 1], [2, 2], None, "none", id="2d-2d"
        ),
        # The crop of an open block over [0, 2π), normalised; its widths are those of L_a
        # (test_the_windows_are_those_of_the_orientations_over_half_a_turn).
        pytest.param(
            (2, 2), (4, 4, 8, 8), [True, False], [1, 2], [1, 3], None, "self", id="2d-2d-open"
        ),
        pytest.param(
            (2, 2), (4, 4, 8, 8), [True, False], [1, 1], [2, 1],
            _hole((4, 4, 8, 8), (1, 2, 3, 4)), "self", id="2d-2d-mask",
        ),
        pytest.param(
            (1, 2, 2), (4, 4, 4, 4, 4), [True] * 3, [1, 1, 1], [2, 1, 1], None, "self",
            id="1d-2d-2d",
        ),
        pytest.param((1, 1), (8, 16), [True, False], [1, 2], None, None, "self", id="1d-1d"),
        pytest.param((1,), (16,), [True], [2], None, None, "self", id="1d"),
    ],
)  # fmt: skip
def test_the_statistics_are_those_of_the_oracle(
    blocks: tuple[int, ...],
    spatial: tuple[int, ...],
    pbc: list[bool],
    J: list[int],  # noqa: N803 (maths.md notation)
    L: list[int] | None,  # noqa: N803
    mask: Any,
    norm: str,
) -> None:
    """Every family, on its full grid with 2 L_a orientations along a 2D block after the first,
    NaN at the same places, and the vector of the canonical set. One channel on three blocks:
    ``test_three_blocks_standardized_cross_matrix`` of ``tests/spec/test_operator_tensor_prod.py``
    checks the cross terms of three blocks, 1D, 2D and 1D."""
    field = _field(1, *spatial)[:, : 1 if len(blocks) == 3 else 2]
    data = _data(field, blocks, pbc, mask)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the means that the crop leaves empty
        stats = STOperatorTensorProd(data, J, L, compute_PS=False).apply(data, norm=norm)
    expected = spec.spec_apply_tensor_prod(
        field if mask is None else np.where(mask, 0.0, field),
        blocks, pbc, J, L, mask=mask, norm=norm, flatten=True,
    )  # fmt: skip
    for family in ("var", "S1", "S2", "S3", "S4"):
        _close(_numpy(stats.full_grid(family)), expected[family])
    # The vector holds the mean too, 0 to rounding after the standardisation.
    _close(_numpy(stats.to_vector()), expected["vector"])


@pytest.mark.parametrize(
    ("blocks", "L", "axes"),
    [
        ((2, 1), (4, 2), (4, 2)),
        ((2, 2), (4, 4), (4, 8)),
        ((1, 2, 2), (2, 4, 4), (2, 4, 8)),
        ((1, 1), (1, 2), (1, 2)),
        ((1,), (1,), (1,)),
    ],
    ids=str,
)
def test_the_default_orientations_and_the_axes_of_the_full_grid(
    blocks: tuple[int, ...],
    L: tuple[int, ...],  # noqa: N803 (maths.md notation)
    axes: tuple[int, ...],
) -> None:
    """L of the plan, the number over [0, π) of a 2D block, and the lengths of the orientation
    axes, as the docstring of ``STOperatorTensorProd`` gives them."""
    spatial = (4,) * sum(blocks)
    data = _data(np.zeros((1, 1, *spatial)), blocks, [True] * len(blocks))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # terms 0 whatever the data, 4 pixels
        plan = build_statistics_plan_tensor_prod(data, [1] * len(blocks))
    assert plan.L == L
    assert plan.orientations == axes
    for grid in grids_tensor_prod(plan)[2:]:
        assert grid.orientations == axes * {"S1": 1, "S2": 1, "S3": 2, "S4": 3}[grid.name]


def test_the_second_half_of_the_bank_is_the_conjugate_of_the_first() -> None:
    """ψ_{l + L_a} = conj(ψ_l), the kernel turned by π, for the blocks over [0, 2π) alone."""
    data = _data(np.zeros((1, 1, 4, 4, 4, 4)), (2, 2), [True, True])
    first, second = build_wavelet_plan_tensor_prod(data, [1, 1], [3, 3]).blocks
    half = first.bank()
    assert half.shape[0] == 3
    np.testing.assert_array_equal(second.bank(), np.concatenate([half, np.conj(half)]))
    assert first != second  # one more parameter in the identity of the plan


def test_the_windows_are_those_of_the_orientations_over_half_a_turn() -> None:
    """The crop widths of a block over [0, 2π) are those of its L_a kernels, not of the kernels of
    2 L_a orientations, whose angular width differs. J = 3 and L = 4 is the smallest case where
    they differ, 1 and 2 pixels for the modulus of the scale 1 at the last level, 2, where the
    low-pass filter reads it; no array is computed."""
    data = _data(np.zeros((1, 1, 16, 16, 16, 16)), (2, 2), [False, False])
    first, second = build_wavelet_plan_tensor_prod(data, [3, 3], [4, 4]).blocks
    assert (first.full_turn, second.full_turn) == (False, True)
    histories = [((j,), level) for j in range(3) for level in {j, 2}] + [
        ((i, j), j) for j in range(3) for i in range(j + 1)
    ]
    widths = [[block.crop_width(*h) for h in histories] for block in (first, second)]
    assert widths[0] == widths[1]


@pytest.mark.parametrize(
    ("family", "norm"), [(None, "self"), (None, "none"), ("var", "self")], ids=str
)
def test_a_file_with_other_orientations_is_refused(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, family: str | None, norm: str
) -> None:
    """A file records L_a alone: the length of its orientation axes tells that a 2D block after
    the first did not cover the same turn, without a reference too, and that of sigma in a
    selection of var. The rule is changed here for the loading, which computes no statistics and
    leaves nothing in a cache."""
    data = _data(_field(4, 4, 4, 4, 4), (2, 2), [True, True])
    stats = STOperatorTensorProd(data, [1, 1], [1, 1], compute_PS=False).apply(data, norm=norm)
    path = tmp_path / "statistics.npz"
    (stats if family is None else stats.select(family=family)).save(path)
    monkeypatch.setattr(
        _operator_tensor_prod, "full_turn_blocks_tensor_prod", lambda n: (False,) * len(n)
    )
    with pytest.raises(ValueError, match=r"other orientations.*\[1, 1\].*Compute the statistics"):
        STStatistics.load(path)


@pytest.mark.parametrize("family", ["S4", ["S2", "S3"], "var"], ids=str)
@pytest.mark.parametrize("blocks", [(2, 1), (2, 2)], ids=str)
def test_a_selection_without_s1_is_saved_and_loaded(
    tmp_path: Any, blocks: tuple[int, ...], family: Any
) -> None:
    """The check of the orientations of a file reads the families that it holds."""
    data = _data(_field(5, *(4,) * sum(blocks)), blocks, [True, True])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # terms 0 whatever the data, 4 pixels
        operator = STOperatorTensorProd(data, [1, 1], [1, 1], compute_PS=False)
        stats = operator.apply(data).select(family=family)
    path = tmp_path / "statistics.npz"
    stats.save(path)
    loaded = STStatistics.load(path)
    np.testing.assert_array_equal(_numpy(loaded.to_vector()), _numpy(stats.to_vector()))


def test_a_reference_and_a_file_of_two_2d_blocks(tmp_path: Any) -> None:
    """The reference holds sigma over the 2 L_a orientations: ``norm="ref"`` on another field is
    that of the oracle, and a saved file, which records L_a alone, gives the same statistics."""
    blocks, pbc, J, L = (2, 2), [True, True], [1, 1], [1, 2]  # noqa: N806
    target, field = _field(2, 4, 4, 4, 4), _field(3, 4, 4, 4, 4)
    data = _data(target, blocks, pbc)
    operator = STOperatorTensorProd(data, J, L, compute_PS=False)
    first = operator.apply(data, norm="self")
    stored = spec.spec_apply_tensor_prod(target, blocks, pbc, J, L)
    assert first._reference is not None
    _close(_numpy(first._reference.s2_sqrt), stored["reference"]["sigma"])
    stats = operator.apply(_data(field, blocks, pbc), norm="ref")
    expected = spec.spec_apply_tensor_prod(
        field, blocks, pbc, J, L, norm="ref", ref=stored["reference"]
    )
    path = tmp_path / "statistics.npz"
    stats.save(path)
    loaded = STStatistics.load(path)
    for family in ("S1", "S2", "S3", "S4"):
        _close(_numpy(stats.full_grid(family)), expected[family])
        np.testing.assert_array_equal(
            _numpy(loaded.full_grid(family)), _numpy(stats.full_grid(family))
        )
