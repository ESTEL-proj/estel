"""The low-pass filter of every block in the statistics of tensor products (maths.md M-LOWPASS;
LF6), as ``test_lowpass.py`` on 1D and 2D data: what the tests of each module do not check.

Elsewhere: ESTEL against the oracle, in ``test_centring_tensor_prod.py`` (without a mask) and
``test_masks_oracle_tensor_prod.py`` (with one); a product of one block against its Cartesian
geometry, in ``test_operator_tensor_prod.py``; the windows, in ``test_crop_oracle.py``; the limit on
J and the block of 12 pixels, in ``test_operator.py`` and ``test_operator_tensor_prod.py``; the
terms 0 whatever the data, in ``test_zero_terms_tensor_prod.py``; the gradients, with a mask, in
``tests/differentiation/test_tensor_prod.py``.
"""

from __future__ import annotations

import itertools
import math
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data1D, Data2D, DataTensorProd, STOperatorTensorProd, STStatistics, _config
from estel.backend import _registry
from estel.scattering._plan import build_statistics_plan_tensor_prod
from estel.statistics import _grid
from estel.wavelets._banks_cartesian import smoothing_kernel_cartesian
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-LOWPASS")
GEOMETRIES = {2: Data2D, 1: Data1D}
SCALE_AXES = {"S1": 1, "S2": 1, "S3": 2, "S4": 3}
"""The number of scale axes of each family, then as many orientation axes, one of each per
block."""


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _statistics(data: DataTensorProd, J: list[int], L: list[int]) -> STStatistics:  # noqa: N803
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3: tested with the plan
        operator = STOperatorTensorProd(data, J, L, standardize=False, compute_PS=False)
    return operator.apply(data, norm="none")


# ---------------------------------------------------------------------- the coefficients


@pytest.mark.parametrize(
    ("shape", "J", "L", "with_lowpass", "without"),
    [
        pytest.param((24, 24, 96), [4, 6], [4, 2], 811_678, 587_266, id="2d-1d"),
        pytest.param((24, 24, 96, 6), [4, 6, 2], [4, 2, 2], 39_203_270, 18_512_898, id="2d-1d-1d"),
    ],
)
def test_the_counts_of_the_card(
    shape: tuple[int, ...],
    J: list[int],  # noqa: N803
    L: list[int],  # noqa: N803
    with_lowpass: int,
    without: int,
) -> None:
    """The coefficients of one channel, ``mean`` and ``var`` included, from the grids of the
    layout and without computing the statistics (maths.md §3.9): 811,678 for J = (4, 6) and
    L = (4, 2), 38.2 % more than the wavelet scales alone; 39,203,270 for J = (4, 6, 2) and
    L = (4, 2, 2), 111.8 % more. Periodic blocks of the smallest sizes the limit on J accepts.
    The count of the wavelet scales alone is that of the formula of maths.md §3.9 with
    λ_a = 0, since no plan leaves the low-pass filters out (M-LP)."""
    geometries = [Data2D, *[Data1D] * (len(J) - 1)]
    data = DataTensorProd(np.zeros((1, 1, *shape)), geometries, pbc=[True] * len(J))
    plan = build_statistics_plan_tensor_prod(data, J, L=L)
    count = sum(
        int(np.count_nonzero(grid.exists, axis=1)[grid.kinds].sum())
        for grid in _grid.grids_tensor_prod(plan)
    )
    assert count == with_lowpass
    s1 = math.prod(j * n for j, n in zip(J, L, strict=True))
    s3 = math.prod(n**2 * j * (j + 1) // 2 for j, n in zip(J, L, strict=True))
    s4 = math.prod(n**3 * j * (j + 1) * (j + 2) // 6 for j, n in zip(J, L, strict=True))
    assert 2 + 2 * s1 + s3 + s4 == without
    gain = {"2d-1d": 38.2, "2d-1d-1d": 111.8}[f"2d{'-1d' * (len(J) - 1)}"]
    assert round(100 * (with_lowpass / without - 1), 1) == gain


def _smooth(x: NDArray[np.float64], axes: tuple[int, ...]) -> NDArray[np.float64]:
    """The smoothing of the block of ``axes``, Σ_m s[m] x[n - 2 + m] along each of them, on
    periodic data (M-DOWN)."""
    kernel = np.asarray(smoothing_kernel_cartesian(len(axes)))
    out: NDArray[np.float64] = np.zeros(x.shape)
    for m in itertools.product(range(6), repeat=len(axes)):
        out += kernel[m] * np.roll(x, [2 - i for i in m], axes)
    return out


def test_s1_and_s2_are_those_of_the_smoothed_field() -> None:
    """On periodic 2D x 1D data, S2 at the scale with the low-pass filter in every block is the
    variance of X, and S1 the mean of |X|, with X written here with NumPy: along each block, its
    J_a - 1 downsamplings, one pixel in two kept after the smoothing, then the smoothing Φ⁽ᵃ⁾
    without the stride (M-LOWPASS, "Tensor products")."""
    J = (2, 2)  # noqa: N806
    field = np.random.default_rng(0).standard_normal((1, 1, 16, 16, 8)) + 0.3
    stats = _statistics(DataTensorProd(field, [Data2D, Data1D], pbc=[True, True]), [*J], [4, 2])
    x = field[0, 0] - field.mean()
    for axes, J_a in (((0, 1), J[0]), ((2,), J[1])):  # noqa: N806
        for _ in range(J_a - 1):
            x = _smooth(x, axes)[tuple(slice(None, None, 2 if i in axes else 1) for i in range(3))]
        x = _smooth(x, axes)
    rtol, _ = ROUNDING["float64"]
    s1, s2 = (_numpy(stats.full_grid(f))[0, 0, 0, J[0], J[1], 0, 0] for f in ("S1", "S2"))
    np.testing.assert_allclose(s2, np.mean(x**2), rtol=rtol)
    np.testing.assert_allclose(s1, np.mean(np.abs(x)), rtol=rtol)
    np.testing.assert_allclose(np.mean(x**2), np.var(x), rtol=rtol)


def _lowpass_terms(grid: NDArray[Any], family: str, J: list[int]) -> NDArray[np.bool_]:  # noqa: N803
    """True on the coefficients of ``family`` with the low-pass filter of some block in one of
    their scales."""
    n_blocks = len(J)
    scales = grid.shape[3 : 3 + SCALE_AXES[family] * n_blocks]
    at = np.zeros(scales, dtype=bool)
    for index in np.ndindex(*scales):
        at[index] = any(index[i] == J[i % n_blocks] for i in range(len(index)))
    shaped = at.reshape(1, 1, 1, *scales, *(1,) * (grid.ndim - 3 - len(scales)))
    return np.broadcast_to(shaped, grid.shape)


def test_a_constant_changes_no_low_pass_term() -> None:
    """x → x + c leaves every low-pass term unchanged, every coefficient of S1 to S4 with the
    low-pass filter of some block in one of its scales, with a mask that varies along both
    blocks, the 2D block open and the 1D block periodic: the data mean is removed first (M-COV).
    The low-pass filter reads a constant that the wavelets do not."""
    shape, J = (16, 16, 8), [2, 2]  # noqa: N806
    mask = np.zeros(shape, dtype=bool)
    for k in range(8):
        mask[5:7, 4 + k : 6 + k, k] = True
    field = np.random.default_rng(1).standard_normal((1, 2, *shape))
    base, moved = (
        _statistics(DataTensorProd(field + c, [Data2D, Data1D], mask, pbc=[False, True]), J, [4, 2])
        for c in (0.0, 5.0)
    )
    rtol, atol = ROUNDING["float64"]
    for family in SCALE_AXES:
        want, got = _numpy(base.full_grid(family)), _numpy(moved.full_grid(family))
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want), family)
        kept = np.isfinite(want) & _lowpass_terms(want, family, J)
        assert kept.any()
        scale = np.abs(want[kept]).max()
        np.testing.assert_allclose(got[kept], want[kept], rtol=rtol, atol=atol * scale)


# ---------------------------------------------------------------------- single precision


@pytest.mark.slow
@pytest.mark.maths("M-LOWPASS", "M-COV")
def test_the_low_pass_terms_in_single_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    """S2 and every S4 at the scale with the low-pass filter in every block, in float32 against
    float64, on a periodic white noise of mean 0.5 on 2D x 1D data: the gap of each coefficient,
    relative to it for S2 and to the variances of its two arms for S4, within
    ``[rounding.float32]``. The arms of that scale are the low-pass filter of a modulus, whose
    mean over their window dominates their fluctuations: they are centred first (M-COV,
    "Numerical stability"), and their raw moments corrected would lose 7.0e-4 here, beyond the
    tolerance, against 1.2e-6 (measured when LF6 was written, with ``_loop.centred_first``
    replaced by the identity).

    Slow: two operators on 64 x 64 x 64 pixels with J = (4, 4) and L = (4, 2), in two
    precisions, 13 s of CPU."""
    J = [4, 4]  # noqa: N806
    field = np.random.default_rng(2).standard_normal((1, 1, 64, 64, 64)) + 0.5
    found: dict[str, dict[str, NDArray[Any]]] = {}
    for dtype in ("float64", "float32"):
        monkeypatch.setattr(_config, "_dtype", dtype)
        stats = _statistics(DataTensorProd(field, [Data2D, Data1D], pbc=[True, True]), J, [4, 2])
        found[dtype] = {f: _numpy(stats.full_grid(f))[0, 0, 0] for f in ("S2", "S4")}
    rtol, _ = ROUNDING["float32"]
    want, got = found["float64"], found["float32"]
    at = (J[0], J[1], 0, 0)
    assert abs(got["S2"][at] - want["S2"][at]) <= rtol * abs(want["S2"][at])
    # S4[j1, j2, J; l1, l2, 0], the blocks of each scale and orientation side by side: the rows
    # (j1, l1) and the columns (j2, l2) of one matrix, whose diagonal is the variance of each arm.
    n = (J[0] + 1) * (J[1] + 1) * 4 * 2
    s4 = want["S4"][:, :, :, :, J[0], J[1], :, :, :, :, 0, 0]
    s4 = s4.transpose(0, 1, 4, 5, 2, 3, 6, 7).reshape(n, n)
    s4_32 = got["S4"][:, :, :, :, J[0], J[1], :, :, :, :, 0, 0]
    s4_32 = s4_32.transpose(0, 1, 4, 5, 2, 3, 6, 7).reshape(n, n)
    diagonal = np.diagonal(s4).real
    error = np.abs(s4_32 - s4) / np.sqrt(np.outer(diagonal, diagonal))
    assert np.isfinite(error).any()
    assert np.nanmax(error) <= rtol
