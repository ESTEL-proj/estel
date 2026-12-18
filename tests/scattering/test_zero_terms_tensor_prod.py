"""The low-pass terms that are 0 whatever the data, in tensor products (maths.md M-LOWPASS, "Terms
that are 0 whatever the data"; LF6), as ``test_zero_terms.py`` on 1D and 2D data.

The plan decides by its check with random maps, drawn at the level of block 0's low-pass filter and
taken through the loop's own steps (``_zero_terms.zero_lowpass_pairs_tensor_prod``); on a product of
one block, the static patterns of the Cartesian geometry check it. The oracle decides independently:
it has no function of these terms for tensor products, so a term is 0 for every input when its
covariance in ``spec_statistics_lowpass_tensor_prod`` is at most 1e-10 of the largest of its family
on each of 64 random fields; on one block, ``cartesian.spec_zero_lowpass_pairs_cartesian`` too.
In products of two blocks they are rare: when LF6 was written, none was found in 1,500 random
configurations of 1D x 1D and 2D x 1D data, but the review of LF6 found one, on 1D x 1D data whose
mask leaves X 3 pixels (``CASES``, "1d-1d-mask-three-pixels").
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data1D, Data2D, DataTensorProd, STOperatorTensorProd, _config
from estel._spec import cartesian
from estel._spec import tensor_prod as spec
from estel.backend import _registry
from estel.scattering._plan import STPlanTensorProd
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-LOWPASS", "M-COV", "M-MASK-TENSORPROD")
GEOMETRIES = {2: Data2D, 1: Data1D}
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")
N_FIELDS = 64
THRESHOLD = 1e-10


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _operator(
    field: NDArray[np.float64],
    blocks: tuple[int, ...],
    pbc: tuple[bool, ...],
    mask: NDArray[np.bool_] | None,
    J: tuple[int, ...],  # noqa: N803
    L: tuple[int, ...],  # noqa: N803
) -> tuple[STOperatorTensorProd, DataTensorProd]:
    values = field if mask is None else np.where(mask, np.nan, field)
    data = DataTensorProd(values, [GEOMETRIES[n] for n in blocks], mask, pbc=list(pbc))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, M-COV and these terms
        operator = STOperatorTensorProd(data, list(J), list(L), standardize=False)
    return operator, data


def _plan(operator: STOperatorTensorProd) -> STPlanTensorProd:
    plan = operator.plan
    assert isinstance(plan, STPlanTensorProd)
    return plan


def _oracle_zero(
    shape: tuple[int, ...],
    blocks: tuple[int, ...],
    pbc: tuple[bool, ...],
    mask: NDArray[np.bool_] | None,
    J: tuple[int, ...],  # noqa: N803
    L: tuple[int, ...],  # noqa: N803
) -> set[tuple[Any, ...]]:
    """The terms of S3 and S4, ``(family, *scales)``, that the oracle finds 0 for every input:
    every orientation computed at most :data:`THRESHOLD` of the largest coefficient of its family,
    on each of :data:`N_FIELDS` random fields."""
    fields = np.random.default_rng(11).standard_normal((N_FIELDS, 1, *shape))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        stats = spec.spec_statistics_lowpass_tensor_prod(
            fields, list(blocks), list(J), list(L), list(pbc), "ST", mask, standardize=False
        )
    n_blocks, zero = len(blocks), set()
    for family, n_scales in (("S3", 2), ("S4", 3)):
        values = np.abs(stats[family][:, 0, 0])  # (fields, *scales, *orientations)
        small = values <= THRESHOLD * np.nanmax(values)
        scale_shape = values.shape[1 : 1 + n_scales * n_blocks]
        for index in np.ndindex(*scale_shape):
            at, kept = small[(slice(None), *index)], ~np.isnan(values[(slice(None), *index)])
            if kept.any() and at[kept].all():
                scales = (index[k * n_blocks : (k + 1) * n_blocks] for k in range(n_scales))
                zero.add((family, *scales))
    return zero


def _missing_20() -> NDArray[np.bool_]:
    """20 pixels, 8 to 14 valid: at J = 3, level 2 keeps two valid pixels."""
    mask = np.ones(20, dtype=bool)
    mask[8:15] = False
    return mask


def _three_pixels() -> NDArray[np.bool_]:
    """20 x 8 pixels of two 1D blocks, valid where pixels 8 to 15 of block 0 meet pixels 0 and 1
    of block 1: at J = (3, 2), X keeps 3 pixels and the pair windows of its arm 2."""
    valid = np.zeros((20, 8), dtype=bool)
    valid[8:16, 0:2] = True
    return ~valid


def _hole_8_8() -> NDArray[np.bool_]:
    """8 x 8 pixels of two 1D blocks, a pixel missing at two times."""
    mask = np.zeros((8, 8), dtype=bool)
    mask[2, 3] = mask[5, 6] = True
    return mask


CASES = [
    pytest.param(
        (8,), (1,), (True,), None, (2,), (1,),
        {("S3", (2,), (2,)), *(("S4", (j,), (2,), (2,)) for j in range(3))},
        id="1d-periodic-four-pixels",
    ),
    pytest.param(
        (20,), (1,), (False,), _missing_20(), (3,), (1,),
        {("S3", (3,), (3,)), ("S4", (0,), (3,), (3,))},
        id="1d-open-two-pixels",
    ),
    pytest.param((8, 8), (2,), (True,), None, (2,), (2,), set(), id="2d-every-term"),
    pytest.param(
        (8, 8), (1, 1), (True, True), None, (2, 2), (1, 1), set(), id="1d-1d-four-pixels-each"
    ),
    pytest.param(
        (8, 8), (1, 1), (True, False), _hole_8_8(), (2, 2), (1, 2), set(), id="1d-1d-mask"
    ),
    pytest.param(
        (8, 8, 8), (2, 1), (False, True), None, (2, 2), (2, 1), set(), id="2d-1d-four-pixels"
    ),
    pytest.param(
        (20, 8), (1, 1), (True, False), _three_pixels(), (3, 2), (2, 2),
        {
            ("S3", (3, 2), (3, 2)),
            ("S4", (0, 2), (3, 2), (3, 2)),
            ("S4", (3, 2), (3, 2), (3, 2)),
        },
        id="1d-1d-mask-three-pixels",
    ),
]  # fmt: skip
"""Products of one block, where the patterns of the Cartesian geometry hold; of two blocks whose
level J_a - 1 keeps 4 pixels along a periodic 1D block, which in 1D data makes terms 0 whatever
the data, with and without a mask, where these products have none; and a product of two blocks
whose mask leaves X 3 pixels, where three terms are 0 whatever the data (found by the review of
LF6)."""


@pytest.mark.parametrize(("shape", "blocks", "pbc", "mask", "J", "L", "zero"), CASES)
def test_the_terms_left_out_are_the_oracles(
    shape: tuple[int, ...],
    blocks: tuple[int, ...],
    pbc: tuple[bool, ...],
    mask: NDArray[np.bool_] | None,
    J: tuple[int, ...],  # noqa: N803
    L: tuple[int, ...],  # noqa: N803
    zero: set[tuple[Any, ...]],
) -> None:
    """The plan leaves out exactly ``zero``, the oracle finds the same terms 0 for every input,
    and on one block so does the oracle of the Cartesian geometry; the terms are NaN in the full
    grid, and every other coefficient equals the oracle's."""
    field = np.random.default_rng(7).standard_normal((1, 1, *shape)) + 0.3
    operator, data = _operator(field, blocks, pbc, mask, J, L)
    plan = _plan(operator)
    assert plan.loop.zero == zero
    one_pixel = set(plan.loop.one_pixel)
    assert _oracle_zero(shape, blocks, pbc, mask, J, L) - one_pixel == zero
    if len(blocks) == 1:
        found = cartesian.spec_zero_lowpass_pairs_cartesian(
            shape, blocks[0], J[0], L[0], pbc[0], mask
        )
        as_blocks = {(key[0], *((j,) for j in key[1:])) for key in found}
        assert as_blocks - one_pixel == zero
    stats = operator.apply(data, norm="none")
    expected = spec.spec_apply_tensor_prod(
        _numpy(data.array), blocks, list(pbc), J, L, mask=mask, norm="none", standardize=False
    )
    for family, *scales in zero:
        grid = _numpy(stats.full_grid(family))
        assert np.isnan(grid[(slice(None),) * 3 + tuple(j for s in scales for j in s)]).all()
        expected[family][(slice(None),) * 3 + tuple(j for s in scales for j in s)] = np.nan
    rtol, atol = ROUNDING["float64"]
    for family in FAMILIES:
        got, want = _numpy(stats.full_grid(family)), np.asarray(expected[family])
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want), family)
        finite = ~np.isnan(want)
        scale = float(np.max(np.abs(want[finite]), initial=0.0))
        np.testing.assert_allclose(
            got[finite], want[finite], rtol=rtol, atol=atol * scale, err_msg=family
        )


@pytest.mark.slow
def test_the_plan_and_the_oracle_agree_on_random_small_products() -> None:
    """On 60 random small products of two blocks, 1D x 1D and 2D x 1D, periodic and open,
    without a mask, with one on a block and with one along every block, J_a from 1 to 3: the
    plan and the oracle leave out the same terms.

    Slow: 60 operators built and as many calls to the oracle on 64 fields, about 5 s."""
    rng = np.random.default_rng(2000)
    checked = 0
    for _ in range(60):
        blocks = [(1, 1), (2, 1), (1, 2)][int(rng.integers(3))]
        J = tuple(int(rng.integers(1, 4 if n == 1 else 3)) for n in blocks)  # noqa: N806
        L = tuple(int(rng.integers(1, 3)) for _ in blocks)  # noqa: N806
        pbc = tuple(bool(rng.integers(2)) for _ in blocks)
        sizes = [
            [int(n) << (J_a - 1) for n in rng.integers(3 if p else 1, 9 if nd == 1 else 5, nd)]
            for nd, J_a, p in zip(blocks, J, pbc, strict=True)
        ]
        shape = tuple(n for s in sizes for n in s)
        if np.prod(shape) > 2048:
            continue
        mask = rng.random(shape) < rng.uniform(0.0, 0.5) if rng.random() < 0.6 else None
        if mask is not None and (not mask.any() or mask.all()):
            mask = None
        try:
            operator, _ = _operator(np.zeros((1, 1, *shape)), blocks, pbc, mask, J, L)
        except ValueError:
            continue  # too small, or no coefficient of a whole family
        plan = _plan(operator)
        oracle = _oracle_zero(shape, blocks, pbc, mask, J, L)
        assert plan.loop.zero == oracle - set(plan.loop.one_pixel), (shape, J, L, pbc)
        checked += 1
    assert checked > 30
