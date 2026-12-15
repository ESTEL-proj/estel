"""Missing values in tensor products (LF8, issue #357; maths.md M-MASK-TENSORPROD, M-MASK,
M-DOWN-MASK, M-MEAN, M-LP, OP-27): most tests on a land mask of the 2D block, shared by every
time step, and the masks that vary along any block where they matter.

(a) a mask with no missing pixel is kept, with a warning, and gives the statistics of the
unmasked data to rounding; (b) with a mask every statistic is finite, a shift of the field
leaves every statistic but the raw moments unchanged (M-MOM: ``var`` is the second moment, not
centred, OP-11), and the gradient is finite and zero at the missing pixels; (c) the blocks
exchanged; then the forms of the mask, every mask of the definition taken in each of its forms,
the errors, the means with no valid pixel, left out as on single-domain data (M-MEAN, OP-3),
and the file round trip. The masks, the windows and the values against the oracle of
M-MASK-TENSORPROD are in ``test_masks_oracle_tensor_prod.py``.

The open 2D block of 32 x 32 with J = 2 is the smallest that leaves a valid pixel to every
second-layer mean with a hole: two 5-tap supports and the crop of the second layer on a 16 x 16
level cover a 16 x 16 block whatever the hole, and the single-domain plan lists the same empty
means on the same hole (``test_an_empty_mean_is_left_out_as_on_single_domain_data``).
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import estel
from estel import Data1D, Data2D, DataTensorProd, STOperatorTensorProd, _config
from estel.backend import _registry
from estel.backend._protocol import Backend
from estel.scattering._plan import STPlanSingleDomain, STPlanTensorProd
from estel.wavelets._banks_cartesian import smoothing_kernel_cartesian
from tests._tolerances import ROUNDING

pytestmark = [
    pytest.mark.maths("M-MASK", "M-DOWN-MASK", "M-MEAN", "M-DATA-TENSORPROD"),
    # OP-3: the means that the crop of M-CROP leaves empty on the open 8-point time block.
    pytest.mark.filterwarnings("ignore:.*have no pixel left:UserWarning"),
]

N, T = 32, 8
J, L = [2, 1], [4, 2]
FAMILIES = ("S1", "S2", "S3", "S4")


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _field(shape: tuple[int, ...], seed: int = 0) -> NDArray[np.float64]:
    values: NDArray[np.float64] = np.random.default_rng(seed).standard_normal(shape) + 0.3
    return values


def _hole() -> NDArray[np.bool_]:
    """A 2 x 2 hole at a corner of the 2D block, the hole that leaves every mean a valid
    pixel on 32 x 32 with J = 2 and open borders."""
    mask = np.zeros((N, N), dtype=bool)
    mask[0:2, 0:2] = True
    return mask


def _data(field: NDArray[np.float64], mask: Any) -> DataTensorProd:
    return DataTensorProd(field, [Data2D, Data1D], mask=mask, pbc=[False, False])


def _operator(data: DataTensorProd, **options: Any) -> STOperatorTensorProd:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3
        return STOperatorTensorProd(data, J, L, standardize=False, **options)


def _vector(operator: STOperatorTensorProd, data: DataTensorProd) -> NDArray[np.float64]:
    return _numpy(operator.apply(data, norm="none").to_vector())


def _frame(margin: int = 2) -> NDArray[np.bool_]:
    """Every pixel of a 16 x 16 block missing but a square ``margin`` pixels from its edges. On
    a periodic block with J = 3, with the margin 2 (a 12 x 12 square), the S1 and S2 of the
    scales 2 and 3 of that block (3, its low-pass scale), and the S3 and S4 of j3 = 1 and 2,
    have no valid pixel, and the others have some (M-MEAN, OP-3; compared with the oracle in
    ``test_masks_oracle_tensor_prod.py``); with the margin 4 (8 x 8), no S3 has one."""
    inside = (np.arange(16) >= margin) & (np.arange(16) < 16 - margin)
    return ~(inside[:, None] & inside[None, :])


def _with_hole() -> tuple[DataTensorProd, STOperatorTensorProd]:
    """The hole of :func:`_hole`, read from the NaN of the field, which leaves every mean a
    valid pixel."""
    data = _data(np.where(_hole()[..., None], np.nan, _field((N, N, T))), None)
    return data, _operator(data)


def _with_empty_means() -> tuple[DataTensorProd, STOperatorTensorProd]:
    """The mask of :func:`_frame` on 16 x 16 x 4, both blocks periodic, J = [3, 1]: some means
    have no valid pixel, and are left out (OP-3)."""
    data = DataTensorProd(_field((16, 16, 4)), [Data2D, Data1D], [_frame(), None], pbc=[True, True])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, tested below
        operator = STOperatorTensorProd(data, [3, 1], [2, 2], standardize=False)
    return data, operator


def _moving_hole() -> NDArray[np.bool_]:
    """A 2 x 2 hole of a 16 x 16 block moving one pixel per time step over 8 time steps: a mask
    that varies along both blocks (M-MASK-TENSORPROD)."""
    mask = np.zeros((16, 16, 8), dtype=bool)
    for k in range(8):
        mask[6:8, 3 + k : 5 + k, k] = True
    return mask


def _with_moving_hole() -> tuple[DataTensorProd, STOperatorTensorProd]:
    """The mask of :func:`_moving_hole` on 16 x 16 x 8, both blocks periodic, J = [2, 1]."""
    mask = _moving_hole()
    data = DataTensorProd(
        np.where(mask, np.nan, _field((16, 16, 8))), [Data2D, Data1D], pbc=[True, True]
    )
    return data, _operator(data)


MASKED = [
    pytest.param(_with_hole, id="every mean with a pixel"),
    pytest.param(_with_empty_means, id="means with no pixel"),
    pytest.param(_with_moving_hole, id="a mask varying in time"),
]


# ---------------------------------------------------------------------- (a) no missing pixel


def test_a_mask_with_no_missing_pixel_is_kept_with_a_warning() -> None:
    """A mask with no missing pixel is a mask (M-MASK-TENSORPROD, "Data"): the constructor
    warns, saying to pass no mask; ``data.mask`` is that map, of the spatial shape; and the
    statistics, computed on the path of missing values, equal those without a mask to rounding,
    with ``to_vector`` of the same length."""
    field = _field((N, N, T))
    plain = _data(field, None)
    with pytest.warns(UserWarning, match=r"no missing pixel.*Pass no mask \(mask=None\)"):
        masked = _data(field, [np.zeros((N, N), dtype=bool), None])
    assert masked.mask is not None
    assert masked.mask.shape == (N, N, T)
    assert not masked.mask.any()
    expected = _vector(_operator(plain), plain)
    found = _vector(_operator(masked), masked)
    assert found.shape == expected.shape
    # [rounding.float64] of tests/tolerances.toml: the weights of the path of missing values
    # and the slices of the path without differ by rounding only.
    _close(found, expected, "the vector")


# ---------------------------------------------------------------------- (b) with a mask


@pytest.mark.jax_smoke
def test_masked_statistics_are_finite_and_shift_invariant() -> None:
    """With a mask, every statistic is finite; the missing values are never read (NaN, 0 or a
    huge value there give the same statistics, OP-27); and x -> x + c changes ``mean`` and
    ``var`` (the raw second moment, M-MOM, OP-11) and nothing else, to rounding: the masked
    downsampling reproduces a constant on the valid pixels (M-DOWN-MASK), and the wavelets of a
    constant are 0 where the support reads valid pixels only (M-MASK)."""
    mask = _hole()
    field = _field((N, N, T))
    data = _data(np.where(mask[..., None], np.nan, field), None)
    operator = _operator(data)
    stats = operator.apply(data, norm="none")
    vector = _numpy(stats.to_vector())
    assert np.isfinite(vector).all()
    for fill in (0.0, 1e30):
        other = _data(np.where(mask[..., None], fill, field), [mask, None])
        np.testing.assert_array_equal(_vector(operator, other), vector)
    shift = 3.0
    shifted = _data(np.where(mask[..., None], np.nan, field + shift), None)
    moved = operator.apply(shifted, norm="none")
    rtol, atol = ROUNDING["float64"]  # [rounding.float64] of tests/tolerances.toml
    np.testing.assert_allclose(
        _numpy(moved.full_grid("mean")), _numpy(stats.full_grid("mean")) + shift, rtol=rtol
    )
    # The centred scale, the low-pass filter in every block (M-LP, OP-42), is not shift
    # invariant to rounding but to the defect of the 2D smoothing kernel, which sums to
    # 1.00000004 (M-SMOOTH-2D, OP-59): the normalised downsampling reproduces a constant c as
    # c (1 + defect) at the reweighted pixels near the hole, and X - <X> moves there by a
    # quantity of the order of c x defect. No row of tests/tolerances.toml can bound it, since
    # it is a value of the definition, not rounding: the test allows c x defect, as an absolute
    # tolerance, an allowance of that order and not a proven maximum (S2, quadratic, moves by
    # up to 2 |X - <X>| times the move of X; the coefficients of that scale are 0.03 to 0.2,
    # and the moves measured, 7e-10 in S1 and 2e-10 in S2, are below 1/150 of the allowance).
    defect = abs(float(smoothing_kernel_cartesian(2).sum()) - 1.0)
    for family in FAMILIES:
        want, got = _numpy(stats.full_grid(family)), _numpy(moved.full_grid(family))
        finite = np.isfinite(want)
        assert np.array_equal(finite, np.isfinite(got))
        scale = float(np.abs(want[finite]).max())
        strict = finite.copy()
        if family in ("S1", "S2"):
            strict[..., 2, 1, :, :] = False
            loose = finite & ~strict
            np.testing.assert_allclose(
                got[loose], want[loose], rtol=0, atol=defect * shift, err_msg=family
            )
        # The wavelet scales see the defect only through the few reweighted pixels their
        # uncropped support reads: to rounding for this corner hole.
        np.testing.assert_allclose(
            got[strict], want[strict], rtol=rtol, atol=atol * scale, err_msg=family
        )


@pytest.mark.parametrize("build", MASKED)
def test_gradient_is_finite_and_zero_at_the_missing_pixels(
    backend: Backend, build: Callable[[], tuple[DataTensorProd, STOperatorTensorProd]]
) -> None:
    """The gradient of a loss of every statistic with respect to the field is finite, and zero
    at the missing pixels, whose values are never read (OP-27, reference, §3.2.3); with means
    that have no valid pixel too, which are not computed, so that no division 0/0 reaches the
    gradient (M-MEAN, OP-3)."""
    data, operator = build()
    assert data.mask is not None
    mask = data.mask
    xp = backend.xp

    def loss(array: Any) -> Any:
        vector = operator.apply(data.with_array(array), norm="none").to_vector()
        return xp.sum(vector**2)

    _, grad = backend.value_and_grad(loss)(data.array)
    found = backend.to_numpy(grad)
    assert np.isfinite(found).all()
    np.testing.assert_array_equal(found[0, 0][mask], 0.0)
    assert np.abs(found[0, 0][~mask]).max() > 0.0


# ---------------------------------------------------------------------- (c) the blocks exchanged


def _close(found: Any, expected: Any, what: str) -> None:
    rtol, atol = ROUNDING["float64"]
    scale = float(np.abs(expected).max()) or 1.0
    np.testing.assert_allclose(found, expected, rtol=rtol, atol=atol * scale, err_msg=what)


def test_the_blocks_exchanged_give_the_same_statistics() -> None:
    """``[Data1D, Data2D]`` on the field with its axes permuted, the mask on block 1, gives the
    statistics of ``[Data2D, Data1D]`` up to rounding (M-W1-TENSORPROD, "blocks exchanged";
    M-MASK-TENSORPROD, "Separable masks": a mask on one block, constant along the others, makes
    the order of the blocks change no value). This exercises the masked block after another
    block: the arms of the second layer are brought along it in one stack, each with the maps of
    its own history: J = 2 in the 1D block, block 0, gives the arms of j2_0 = 0 and 1 for each
    j2_1."""
    mask = _hole()
    field = _field((N, N, T))
    scales = [2, 2]
    first = _data(field, [mask, None])
    second = DataTensorProd(
        np.moveaxis(field, -1, 0), [Data1D, Data2D], mask=[None, mask], pbc=[False, False]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3
        stats = STOperatorTensorProd(first, scales, L, standardize=False).apply(first, norm="none")
        other = STOperatorTensorProd(second, scales[::-1], L[::-1], standardize=False).apply(
            second, norm="none"
        )
    rtol, atol = ROUNDING["float64"]
    for family, groups in (("mean", 0), ("var", 0), ("S1", 2), ("S2", 2), ("S3", 4), ("S4", 6)):
        want, got = _numpy(stats.full_grid(family)), _numpy(other.full_grid(family))
        # Each group of two block axes (a scale or an orientation per block) is swapped.
        order = [0, 1, 2, *(3 + 2 * g + i for g in range(groups) for i in (1, 0))]
        got = np.transpose(got, order) if groups else got
        finite = np.isfinite(want)
        assert np.array_equal(finite, np.isfinite(got))
        scale = float(np.abs(want[finite]).max())
        np.testing.assert_allclose(
            got[finite], want[finite], rtol=rtol, atol=atol * scale, err_msg=family
        )


_MASK_1D = np.arange(64) == 20

_UNTIL_LF33_TENSOR_PROD = ("S2", "S3", "S4")
"""The families of masked data that differ from their Cartesian geometry (OP-82): since LF33 the
covariances of 1D and 2D data are centred (M-COV), those of a tensor product not until LF33's
pull request for tensor products, which compares them again. ``mean``, ``var`` and the raw S1
still agree."""


@pytest.mark.parametrize(
    ("cls", "shape", "L", "mask", "pbc"),
    [
        pytest.param(Data2D, (N, N), 4, _hole(), False, id="2D"),
        pytest.param(Data1D, (64,), 2, _MASK_1D, False, id="1D"),
        pytest.param(Data2D, (N, N), 4, _hole(), True, id="2D-periodic"),
        pytest.param(Data1D, (64,), 2, _MASK_1D, True, id="1D-periodic"),
    ],
)
def test_one_block_with_a_mask_gives_the_statistics_of_its_geometry(
    cls: type[estel.Data],
    shape: tuple[int, ...],
    L: int,  # noqa: N803
    mask: NDArray[np.bool_],
    pbc: bool,
) -> None:
    """A tensor product of one block, ``lowpass=None``, with a mask gives the statistics of
    ``Data2D`` or ``Data1D`` with the same mask, to rounding, family by family (maths.md OP-82;
    M-MASK-TENSORPROD, "For B = 1 these are the layers of M-MASK"), on open and periodic data;
    the families of ``_UNTIL_LF33_TENSOR_PROD`` differ, and the test asserts it, family by
    family, until LF33's pull request for tensor products."""
    field = np.where(mask, np.nan, _field(shape))
    plain = cls(field, mask=mask, pbc=pbc)
    product = DataTensorProd(field, [cls], mask=mask, pbc=[pbc])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3
        expected = estel.STOperator(plain, 2, L, compute_PS=False if cls is Data2D else None)
        found = STOperatorTensorProd(product, [2], [L], lowpass=None)
    stats, reference = found.apply(product, norm="none"), expected.apply(plain, norm="none")
    for family in ("mean", "var", "S1", "S2", "S3", "S4"):
        want = _numpy(reference.full_grid(family))
        got = _numpy(stats.full_grid(family))
        assert np.array_equal(np.isnan(got), np.isnan(want)), family
        # [rounding.float64] of tests/tolerances.toml.
        if family in _UNTIL_LF33_TENSOR_PROD:
            with pytest.raises(AssertionError):
                _close(got[~np.isnan(want)], want[~np.isnan(want)], family)
        else:
            _close(got[~np.isnan(want)], want[~np.isnan(want)], family)


# ---------------------------------------------------------------------- errors and files


def _grid() -> NDArray[np.bool_]:
    """The hole of :func:`_hole` on the product grid, at every time step."""
    return np.broadcast_to(_hole()[..., None], (N, N, T)).copy()


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: _data(_field((N, N, T)), [_hole(), None]), id="list form"),
        pytest.param(
            lambda: _data(_field((N, N, T)), [_hole(), np.zeros(T, dtype=bool)]),
            id="list form with an empty 1D entry",
        ),
        pytest.param(lambda: _data(_field((N, N, T)), _grid()), id="array of the spatial shape"),
        pytest.param(lambda: _data(np.where(_grid(), np.nan, _field((N, N, T))), None), id="NaN"),
    ],
)
def test_the_forms_of_the_mask_give_the_same_data(build: Callable[[], DataTensorProd]) -> None:
    """The list form, the array of the spatial shape and the NaN of a single map give the same
    mask (M-MASK-TENSORPROD, "Data"): ``data.mask``, a read-only boolean array of the spatial
    shape; a list entry with no missing pixel on the 1D block adds nothing to the union."""
    data = build()
    assert data.mask is not None
    np.testing.assert_array_equal(data.mask, _grid())
    assert not data.mask.flags.writeable
    assert f"missing={int(_grid().sum())}" in repr(data)


def _varying_nan() -> NDArray[np.float64]:
    field = _field((N, N, T))
    field[3, 3, 0] = np.nan
    return field


def _one_d_mask() -> NDArray[np.bool_]:
    mask = np.zeros(T, dtype=bool)
    mask[2] = True
    return mask


_LIST_FORM = r"mask=\[<boolean array of shape \(32, 32\)>, None\]"


def _one_sample(size: int, at: int) -> NDArray[np.bool_]:
    found: NDArray[np.bool_] = np.arange(size) == at
    return found


def _one_pixel(size: int) -> NDArray[np.bool_]:
    mask = np.zeros((size, size), dtype=bool)
    mask[3, 3] = True
    return mask


@pytest.mark.parametrize(
    ("build", "expected", "scales"),
    [
        pytest.param(
            lambda: _data(_varying_nan(), None),
            lambda: np.isnan(_varying_nan()),
            ([2, 1], [4, 2]),
            id="NaN varying along the 1D block",
        ),
        pytest.param(
            lambda: _data(_field((N, N, T)), np.isnan(_varying_nan())),
            lambda: np.isnan(_varying_nan()),
            ([2, 1], [4, 2]),
            id="array varying along the 1D block",
        ),
        pytest.param(
            lambda: DataTensorProd(
                _field((N, N, 16)), [Data2D, Data1D], [None, _one_sample(16, 8)], pbc=[False, True]
            ),
            lambda: np.broadcast_to(_one_sample(16, 8), (N, N, 16)),
            ([2, 1], [4, 2]),
            id="entry on the 1D block",
        ),
        pytest.param(
            lambda: DataTensorProd(
                _field((N, N, 16)),
                [Data2D, Data1D],
                [_hole(), _one_sample(16, 8)],
                pbc=[False, True],
            ),
            lambda: _hole()[..., None] | _one_sample(16, 8),
            ([2, 1], [4, 2]),
            id="entries on both blocks",
        ),
        pytest.param(
            lambda: DataTensorProd(
                _field((16, 16, 8, 8)), [Data2D, Data2D], [_one_pixel(16), None], pbc=[True, True]
            ),
            lambda: np.broadcast_to(_one_pixel(16)[..., None, None], (16, 16, 8, 8)),
            ([1, 1], [2, 2]),
            id="several 2D blocks",
        ),
        pytest.param(
            lambda: DataTensorProd(
                _field((N, 16)), [Data1D, Data1D], [_one_sample(N, 5), None], pbc=[True, True]
            ),
            lambda: np.broadcast_to(_one_sample(N, 5)[:, None], (N, 16)),
            ([2, 1], [2, 2]),
            id="no 2D block",
        ),
    ],
)
def test_every_mask_of_the_definition_is_computed(
    build: Callable[[], DataTensorProd],
    expected: Callable[[], NDArray[np.bool_]],
    scales: tuple[list[int], list[int]],
) -> None:
    """Masks that are not a hole of the one 2D block constant along the others are computed
    (M-MASK-TENSORPROD, "Data"): one that varies along a 1D block, read from the NaN or given as an
    array, an entry on a 1D block, entries on two blocks (their union), and products with two 2D
    blocks or none. ``data.mask`` is the map of the spatial shape, and the statistics are finite
    and the same whatever the form of the mask: an operator built from the same mask given as an
    array, on a field without NaN, gives the same vector, bit for bit, since the missing values
    are never read (OP-27). The sizes leave a valid pixel to every family: one missing time step,
    dilated by two supports of 5 samples, covers a series of 8."""
    data = build()
    assert data.mask is not None
    np.testing.assert_array_equal(data.mask, expected())
    field = np.where(data.mask, 0.0, _numpy(data.array))
    as_array = DataTensorProd(field, list(data.blocks), data.mask.copy(), pbc=list(data.pbc))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3
        operator = STOperatorTensorProd(data, *scales, standardize=False)
        other = STOperatorTensorProd(as_array, *scales, standardize=False)
    vector = _vector(operator, data)
    assert np.isfinite(vector).all()
    np.testing.assert_array_equal(_vector(other, as_array), vector)


@pytest.mark.parametrize(
    ("build", "error", "match"),
    [
        pytest.param(
            lambda: _data(_field((N, N, T)), _hole()),
            ValueError,
            r"has the shape of one block.*" + _LIST_FORM,
            id="bare array of one block's shape",
        ),
        pytest.param(
            lambda: _data(_field((N, N, T)), np.zeros((N, T), dtype=bool)),
            ValueError,
            r"spatial shape of the array is \(32, 32, 8\)\. Pass an array of shape",
            id="array of another shape",
        ),
        pytest.param(
            lambda: _data(_field((N, N, T)), [_hole()]),
            ValueError,
            r"list of length 1.*for 2 block\(s\)",
            id="list of another length",
        ),
        pytest.param(
            lambda: _data(_field((N, N, T)), [None, np.zeros(N, dtype=bool)]),
            ValueError,
            r"mask\[1\] has shape \(32,\), but block 1 \(Data1D\) has shape \(8,\)",
            id="list entry of another shape",
        ),
        pytest.param(
            lambda: _data(_field((N, N, T)), [np.zeros((N, N)), None]),
            TypeError,
            r"pass a boolean array",
            id="entry not boolean",
        ),
        pytest.param(
            lambda: _data(np.where(_hole()[..., None], np.nan, _varying_nan()), [_hole(), None]),
            ValueError,
            r"1 NaN outside the mask",
            id="NaN outside the list form",
        ),
        pytest.param(
            lambda: _data(_varying_nan(), np.broadcast_to(_hole()[..., None], (N, N, T)).copy()),
            ValueError,
            r"1 NaN outside the mask",
            id="NaN outside the array",
        ),
        pytest.param(
            lambda: _data(_field((N, N, T)), [np.ones((N, N), dtype=bool), None]),
            ValueError,
            r"every pixel is missing",
            id="every pixel missing",
        ),
        pytest.param(
            lambda: _data(np.where(_hole()[..., None], np.nan, _field((2, 1, N, N, T))), None),
            ValueError,
            r"2 batch element\(s\).*" + _LIST_FORM,
            id="NaN of several maps",
        ),
        pytest.param(
            lambda: STOperatorTensorProd(
                DataTensorProd(
                    _field((16, 16, 4)), [Data2D, Data1D], [_frame(4), None], pbc=[True, True]
                ),
                [3, 1],
                [2, 2],
            ),
            ValueError,
            r"no S3 coefficient can be computed.*\(maths.md M-MEAN, OP-3\)\. Use a smaller J",
            id="no S3 with a valid pixel",
        ),
    ],
)
def test_the_mask_is_checked_at_construction(
    build: Callable[[], Any], error: type[Exception], match: str
) -> None:
    """A mask of a wrong form (a bare array of the shape of one block among them), NaN outside the
    mask, a mask with no valid pixel and NaN in several maps (LF54) raise, saying what to do
    (M-MASK-TENSORPROD, "Data"; OP-3, OP-26); and the operator raises when a whole family has no
    mean with a valid pixel (M-MEAN, OP-3; M-MASK-TENSORPROD, "Empty windows")."""
    with pytest.raises(error, match=match):
        build()


def test_an_empty_mean_is_left_out_as_on_single_domain_data() -> None:
    """A hole in the middle of a 32 x 32 open block with J = 2 leaves no pixel to three
    second-layer means (M-MEAN, OP-3): the single-domain plan and the tensor-product plan, the 1D
    block at its scale 0, both warn once, naming the same means, and leave them out: NaN in the
    full grid, every other coefficient finite, and a finite vector (maths.md M-MASK-TENSORPROD,
    "Empty windows")."""
    mask = np.zeros((N, N), dtype=bool)
    mask[14:17, 14:18] = True
    listed = (
        r"3 mean\(s\) have no pixel left.*: S3 \(j2={0}, j3={1}\); "
        r"S4 \(j1={2}, j2={0}, j3={1}\); "
    )
    single = listed.format(1, 1, 0) + r"S4 \(j1=1, j2=1, j3=1\)\. Use a smaller J"
    with pytest.warns(UserWarning, match=single):
        plan = estel.STOperator(
            Data2D(_field((N, N)), mask=mask, pbc=False), 2, 4, compute_PS=False
        ).plan
    assert isinstance(plan, STPlanSingleDomain)
    data = _data(_field((N, N, T)), [mask, None])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        operator = STOperatorTensorProd(data, J, L, standardize=False)
    found = [str(w.message) for w in caught if "have no pixel left" in str(w.message)]
    assert len(found) == 1
    scales = (re.escape(str(j)) for j in ((1, 0), (1, 0), (0, 0)))
    assert re.search(listed.format(*scales), found[0])
    product = operator.plan
    assert isinstance(product, STPlanTensorProd)
    assert product.empty_scales == ()
    assert product.empty_s3_pairs == tuple(((j2, 0), (j3, 0)) for j2, j3 in plan.empty_s3_pairs)
    assert product.empty_s4_triples == tuple(
        tuple((j, 0) for j in t) for t in plan.empty_s4_triples
    )
    stats = operator.apply(data, norm="none")
    assert np.isfinite(_numpy(stats.to_vector())).all()
    # Per pair of 2D scales (the 1D block at its scale 0), whether each S3 and S4 exists: j2 ≤ j3
    # (j1 ≤ j2 ≤ j3) and not empty; the full grid is finite there and NaN elsewhere.
    s3 = _numpy(stats.full_grid("S3"))[0, 0, 0][:, 0, :, 0]
    s4 = _numpy(stats.full_grid("S4"))[0, 0, 0][:, 0, :, 0, :, 0]
    computed_3 = set(plan.s3_pairs) - set(plan.empty_s3_pairs)
    computed_4 = set(plan.s4_triples) - set(plan.empty_s4_triples)
    exists_3 = np.array([[(j2, j3) in computed_3 for j3 in range(2)] for j2 in range(2)])
    exists_4 = np.array(
        [[[(j1, j2, j3) in computed_4 for j3 in range(2)] for j2 in range(2)] for j1 in range(2)]
    )
    np.testing.assert_array_equal(np.isfinite(s3).all(axis=(2, 3, 4, 5)), exists_3)
    np.testing.assert_array_equal(np.isnan(s3).all(axis=(2, 3, 4, 5)), ~exists_3)
    np.testing.assert_array_equal(np.isfinite(s4).all(axis=(3, 4, 5, 6, 7, 8)), exists_4)
    np.testing.assert_array_equal(np.isnan(s4).all(axis=(3, 4, 5, 6, 7, 8)), ~exists_4)


def _another_hole() -> NDArray[np.bool_]:
    mask = _hole()
    return np.where(np.arange(N)[:, None] + np.arange(N)[None, :] == 10, True, mask)


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: _data(_field((N, N, T)), None), id="no mask"),
        pytest.param(lambda: _data(_field((N, N, T)), [_another_hole(), None]), id="another mask"),
        pytest.param(lambda: Data2D(_field((N, N)), mask=_hole(), pbc=False), id="2D data"),
    ],
)
def test_the_operator_refuses_data_of_another_mask(build: Callable[[], Any]) -> None:
    """Data with another mask, or none, and data of another geometry are refused by the
    operator built for a mask, saying to build a new operator."""
    operator = _operator(_data(_field((N, N, T)), [_hole(), None]))
    with pytest.raises(
        ValueError, match=r"the same mask of missing values.*new STOperatorTensorProd"
    ):
        operator.apply(build())


@pytest.mark.parametrize("build", MASKED)
def test_a_file_keeps_the_mask(
    tmp_path: Any, build: Callable[[], tuple[DataTensorProd, STOperatorTensorProd]]
) -> None:
    """The statistics saved and loaded rebuild an operator with the mask, written as
    ``plan__mask`` of the spatial shape (schema version 2), which gives the same vector; with
    means that have no valid pixel, the file holds the same statistics without them, read back
    without a warning, NaN at the same places of the full grid (M-MEAN, OP-3)."""
    data, operator = build()
    stats = operator.apply(data, norm="none")
    path = tmp_path / "stats.npz"
    stats.save(path)
    with np.load(path) as archive:
        np.testing.assert_array_equal(archive["plan__mask"], data.mask)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        loaded = estel.STStatistics.load(path)
    np.testing.assert_array_equal(_numpy(loaded.to_vector()), _numpy(stats.to_vector()))
    np.testing.assert_array_equal(
        _numpy(loaded.full_grid("S4")), _numpy(stats.full_grid("S4")), strict=True
    )
    rebuilt = STOperatorTensorProd.from_statistics(loaded)
    assert isinstance(rebuilt, STOperatorTensorProd)
    assert isinstance(rebuilt.plan, STPlanTensorProd)
    assert rebuilt.plan == stats._plan
    np.testing.assert_array_equal(rebuilt.plan.mask, data.mask)
    np.testing.assert_array_equal(_vector(rebuilt, data), _numpy(stats.to_vector()))
