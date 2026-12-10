"""Missing values in tensor products, the first case of LF8 (issue #357): a mask on the 2D
block, constant along every 1D block (maths_step2.md M-MASK-TENSORPROD; maths.md M-MASK,
M-DOWN-MASK, M-MEAN, M-LP, OP-27), as a land mask shared by every time step and depth level.

(a) a mask with no missing pixel is kept, with a warning, and gives the statistics of the
unmasked data to rounding; (b) with a mask every statistic is finite, a shift of the field
leaves every statistic but the raw moments unchanged (M-MOM: ``var`` is the second moment, not
centred, OP-11), and the gradient is finite and zero at the missing pixels; (c) an independent
check of the means: the tensor-product wavelet operator reassembled in NumPy from the
single-domain 2D masked operator and the 1D operator, level by level, the low-pass steps written
from M-DOWN and M-DOWN-MASK, and every mean recomputed as a weighted mean over the valid pixels
of its window; the blocks exchanged; then the forms of the mask, the errors and the file round
trip.

The open 2D block of 32 x 32 with J = 2 is the smallest that leaves a valid pixel to every
second-layer mean with a hole: two 5-tap supports and a border of 4 on a 16 x 16 level (OP-13)
cover a 16 x 16 block whatever the hole, and the single-domain plan lists the same empty means
on the same hole (``test_an_empty_mean_is_refused``).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import estel
from estel import Data1D, Data2D, DataTensorProd, STOperatorTensorProd, _config
from estel._config import default_device
from estel.backend import _registry
from estel.backend._protocol import Backend, DType
from estel.data._cartesian import DataCartesian
from estel.data._masks import downsample_step_cartesian
from estel.scattering._plan import STPlanTensorProd
from estel.wavelets._banks_cartesian import smoothing_kernel_cartesian
from estel.wavelets._operator import WaveletOperatorSingleDomain, border_width_cartesian
from tests._tolerances import ROUNDING

pytestmark = [
    pytest.mark.maths("M-MASK", "M-DOWN-MASK", "M-MEAN", "M-DATA-TENSORPROD"),
    # OP-13 on the open 8-point time block.
    pytest.mark.filterwarnings("ignore:.*too small for a border crop:UserWarning"),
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
        warnings.simplefilter("ignore", UserWarning)  # OP-13
        return STOperatorTensorProd(data, J, L, standardize=False, **options)


def _vector(operator: STOperatorTensorProd, data: DataTensorProd) -> NDArray[np.float64]:
    return _numpy(operator.apply(data, norm="none").to_vector())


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
    assert masked._mask_block == 0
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
    assert data._mask_block == 0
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


def test_gradient_is_finite_and_zero_at_the_missing_pixels(backend: Backend) -> None:
    """The gradient of a loss of every statistic with respect to the field is finite, and zero
    at the missing pixels, whose values are never read (OP-27, reference, §3.2.3)."""
    mask = _hole()
    field = _field((N, N, T))
    data = _data(np.where(mask[..., None], np.nan, field), None)
    operator = _operator(data)
    xp = backend.xp

    def loss(array: Any) -> Any:
        vector = operator.apply(data.with_array(array), norm="none").to_vector()
        return xp.sum(vector**2)

    _, grad = backend.value_and_grad(loss)(data.array)
    found = backend.to_numpy(grad)
    assert np.isfinite(found).all()
    np.testing.assert_array_equal(found[0, 0][mask], 0.0)
    assert np.abs(found[0, 0][~mask]).max() > 0.0


# ---------------------------------------------------------------------- (c) the means, in NumPy


def _as_backend(backend: Backend, a: NDArray[Any]) -> Any:
    dtype: DType = "complex128" if np.iscomplexobj(a) else "float64"
    return backend.asarray(np.ascontiguousarray(a), dtype, default_device())


def _along_2d(backend: Backend, fn: Callable[[Any], Any], a: NDArray[Any]) -> NDArray[Any]:
    """``fn``, a function of the 2D wavelet operator on ``(1, C, m, m)``, applied along the
    2D block of ``a``, ``(*lead, m, m, t)``: the time axis and the leading axes form the
    channels. The result is ``(*extra, *lead, m', m', t)``, ``extra`` the axes ``fn`` adds."""
    *lead, m, _, t = a.shape
    x = np.moveaxis(a, -1, 0).reshape(1, -1, m, m)
    y = np.asarray(backend.to_numpy(fn(_as_backend(backend, x))))
    extra = tuple(y.shape[1:-3])
    y = y.reshape(*extra, t, *lead, y.shape[-2], y.shape[-1])
    return np.moveaxis(y, len(extra), -1)


def _along_1d(backend: Backend, fn: Callable[[Any], Any], a: NDArray[Any]) -> NDArray[Any]:
    """``fn``, a function of the 1D wavelet operator on ``(1, C, t)``, applied along the time
    block of ``a``, ``(*lead, m, m, t)``: the result is ``(*extra, *lead, m, m, t')``."""
    *lead, m, _, t = a.shape
    y = np.asarray(backend.to_numpy(fn(_as_backend(backend, a.reshape(1, -1, t)))))
    extra = tuple(y.shape[1:-2])
    return y.reshape(*extra, *lead, m, m, y.shape[-1])


def _down(a: NDArray[Any], s: NDArray[np.float64], n_axes: int) -> NDArray[Any]:
    """M-DOWN (plain) on the last ``n_axes`` spatial axes of ``a``, map by map."""
    lead = a.shape[: a.ndim - n_axes]
    flat = a.reshape(-1, *a.shape[a.ndim - n_axes :])
    out = np.stack([downsample_step_cartesian(sl, s, False) for sl in flat])
    return out.reshape(*lead, *out.shape[1:])


def _crop(
    geometry: type[DataCartesian], shape: tuple[int, ...], level: int, border: int
) -> NDArray[np.float64]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-13
        return geometry._crop_weights_along(shape, level, border, owner="test")


def _mean(values: NDArray[Any], w2d: NDArray[np.float64], w1d: NDArray[np.float64]) -> Any:
    """The weighted mean over the last three axes, the 2D window times the 1D window."""
    window = w2d[:, :, None] * w1d[None, None, :]
    return (values * window).sum(axis=(-3, -2, -1)) / window.sum()


def _close(found: Any, expected: Any, what: str) -> None:
    rtol, atol = ROUNDING["float64"]
    scale = float(np.abs(expected).max()) or 1.0
    np.testing.assert_allclose(found, expected, rtol=rtol, atol=atol * scale, err_msg=what)


def test_means_equal_a_numpy_reassembly_of_the_single_domain_operators(backend: Backend) -> None:
    """The first layer (mean, var, every S1 and S2, the low-pass scales and the centred scale
    included) and one S3 and one S4 scale of a masked 2D+1D product, 32 x 32 x 8, J = (2, 1),
    L = (4, 2), open in both blocks, with a hole: recomputed in NumPy from the single-domain 2D
    masked operator (``Data2D``, M-MASK, M-DOWN-MASK) and the 1D operator applied block after
    block (M-W1-TENSORPROD, M-S-TENSORPROD), the low-pass steps written from M-DOWN and
    M-DOWN-MASK, each mean a weighted mean over the valid pixels of its window: the 2D validity
    of its level times the border crops of both blocks (M-MEAN, M-BORDER-TENSORPROD), the union
    of the masks for a covariance."""
    mask = _hole()
    field = _field((1, N, N, T))  # one channel, no batch axis in the NumPy arrays
    data = _data(np.where(mask[None, ..., None], np.nan, field), None)
    stats = _operator(data).apply(data, norm="none")
    k = 5
    two_d = WaveletOperatorSingleDomain(Data2D(np.zeros((N, N)), mask=mask, pbc=False), 2, 4)
    one_d = WaveletOperatorSingleDomain(Data1D(np.zeros(T), pbc=False), 1, 2)
    plan2 = two_d.plan
    s2, s1 = smoothing_kernel_cartesian(2), smoothing_kernel_cartesian(1)

    def invalid(history: tuple[int, ...], level: int) -> NDArray[np.bool_]:
        return np.asarray(plan2.invalid(history, level), dtype=bool)

    def valid2(history: tuple[int, ...], level: int) -> NDArray[np.float64]:
        return (~invalid(history, level)).astype(np.float64)

    def crop2(history: tuple[int, ...], level: int) -> NDArray[np.float64]:
        return _crop(Data2D, (N, N), level, border_width_cartesian(history, level, k, False))

    def crop1(history: tuple[int, ...], level: int) -> NDArray[np.float64]:
        return _crop(Data1D, (T,), level, border_width_cartesian(history, level, k, False))

    # The field, 0 at the missing pixels (OP-27), at the levels 0, 1 and 2 (the low-pass level)
    # of the 2D block: two normalised steps (M-DOWN-MASK), the last written here from the
    # thresholded fraction of invalid input, with the threshold 0.33 of 2D data.
    x0 = np.where(mask[None, ..., None], 0.0, field)
    x1 = _along_2d(backend, lambda a: two_d.downsample(a, 0, ()), x0)
    invalid1 = invalid((), 1)
    fraction = downsample_step_cartesian(invalid1.astype(np.float64), s2, False)
    invalid2 = fraction > 0.33
    reweight2 = np.where(invalid2, 0.0, 1.0 / (1.0 - np.where(invalid2, 0.0, fraction)))
    x2 = _down(np.moveaxis(x1 * ~invalid1[None, ..., None], -1, -3), s2, 2)  # (1, t, 8, 8)
    x2 = np.moveaxis(x2, -3, -1) * reweight2[None, ..., None]  # (1, 8, 8, t)
    levels = {0: x0, 1: x1}

    # mean and var: every valid pixel, no border (M-MOM, M-MEAN).
    ones_t, sea = np.ones(T), (~mask).astype(np.float64)
    _close(_numpy(stats.full_grid("mean"))[0, 0], _mean(x0, sea, ones_t), "mean")
    _close(_numpy(stats.full_grid("var"))[0, 0], _mean(x0 * x0, sea, ones_t), "var")

    # The first layer: every scale (j0, j1), the low-pass scales (2, ·) and (·, 1) included.
    s1_grid, s2_grid = _numpy(stats.full_grid("S1")), _numpy(stats.full_grid("S2"))
    w0: NDArray[Any]
    for j0 in (0, 1, 2):
        if j0 < 2:
            # (L0, 1, m, m, t)
            w0 = _along_2d(backend, lambda a, j=j0: two_d.apply(a, j), levels[j0])  # type: ignore[misc]
            w2d = valid2((j0,), j0) * crop2((j0,), j0)
        else:
            w0 = x2[None]  # one orientation, the field at the low-pass level (M-LP)
            w2d = (~invalid2).astype(np.float64)
        for j1 in (0, 1):
            if j1 < 1:
                w = _along_1d(backend, lambda a: one_d.apply(a, 0), w0)  # (L1, L0', 1, m, m, t)
                w1d = crop1((0,), 0)
            else:
                w = _down(w0, s1, 1)[None]  # (1, L0', 1, m, m, t / 2), plain M-DOWN in time
                w1d = np.ones(T // 2)
            if j0 == 2 and j1 == 1:  # the centred scale, X - <X> over its valid pixels (OP-42)
                w = w - _mean(w, w2d, w1d)[..., None, None, None]
            n_l1, n_l0 = w.shape[0], w.shape[1]
            s1_found = _mean(np.abs(w), w2d, w1d)[:, :, 0].T  # (l0, l1)
            s2_found = _mean(np.abs(w) ** 2, w2d, w1d)[:, :, 0].T
            _close(s1_grid[0, 0, 0, j0, j1, :n_l0, :n_l1], s1_found, f"S1 {(j0, j1)}")
            _close(s2_grid[0, 0, 0, j0, j1, :n_l0, :n_l1], s2_found, f"S2 {(j0, j1)}")
            if j1 == 0 and j0 == 1:
                band = w  # W_{(1, 0)} x, (L1, L0, 1, 16, 16, t): the band map of j3 = (1, 0)
            if j1 == 0 and j0 == 0:
                u = np.abs(w)  # U_{(0, 0)} x at level (0, 0)

    # The second layer at j3 = (1, 0), j2 = j1 = (0, 0): U_{(0, 0)} brought along the 2D block
    # with the maps of first-layer data convolved at scale 0 (M-DOWN-MASK), then filtered block
    # after block at j3; the window of a covariance is the larger border and the union of the
    # masks of its two arguments, block by block (M-MASK, M-BORDER-TENSORPROD).
    brought = _along_2d(backend, lambda a: two_d.downsample(a, 0, (0,)), u)
    v = _along_2d(backend, lambda a: two_d.apply(a, 1), brought)  # (L3_0, L1, L0, 1, 16, 16, t)
    v = _along_1d(backend, lambda a: one_d.apply(a, 0), v)  # (L3_1, L3_0, l2_1, l2_0, 1, m, m, t)
    arm2, band2 = valid2((0, 1), 1), valid2((1,), 1)
    w2d_s3 = np.minimum(arm2, band2) * _crop(
        Data2D,
        (N, N),
        1,
        max(border_width_cartesian((0, 1), 1, k, False), border_width_cartesian((1,), 1, k, False)),
    )
    w1d_s3 = _crop(
        Data1D,
        (T,),
        0,
        max(border_width_cartesian((0, 0), 0, k, False), border_width_cartesian((0,), 0, k, False)),
    )
    s3_found = np.empty((4, 2, 4, 2), dtype=np.complex128)  # (l2_0, l2_1, l3_0, l3_1)
    for l3_1 in range(2):
        for l3_0 in range(4):
            product = v[l3_1, l3_0, :, :, 0] * np.conj(band[l3_1, l3_0, 0])[None, None]
            s3_found[:, :, l3_0, l3_1] = _mean(product, w2d_s3, w1d_s3).T
    _close(_numpy(stats.full_grid("S3"))[0, 0, 0, 0, 0, 1, 0], s3_found, "S3")

    w2d_s4 = arm2 * _crop(Data2D, (N, N), 1, border_width_cartesian((0, 1), 1, k, False))
    w1d_s4 = _crop(Data1D, (T,), 0, border_width_cartesian((0, 0), 0, k, False))
    s4_found = np.empty((4, 2, 4, 2, 4, 2), dtype=np.complex128)  # (l1, l2, l3), each (l_0, l_1)
    for l3_1 in range(2):
        for l3_0 in range(4):
            arms = v[l3_1, l3_0, :, :, 0]  # (l_1, l_0, m, m, t)
            for l1_1 in range(2):
                for l1_0 in range(4):
                    product = arms[l1_1, l1_0][None, None] * np.conj(arms)
                    s4_found[l1_0, l1_1, :, :, l3_0, l3_1] = _mean(product, w2d_s4, w1d_s4).T
    _close(_numpy(stats.full_grid("S4"))[0, 0, 0, 0, 0, 0, 0, 1, 0], s4_found, "S4")


def test_the_blocks_exchanged_give_the_same_statistics() -> None:
    """``[Data1D, Data2D]`` on the field with its axes permuted, the mask on block 1, gives the
    statistics of ``[Data2D, Data1D]`` up to rounding (M-W1-TENSORPROD, "blocks exchanged";
    M-MASK-TENSORPROD, "Separable masks": a mask on one block, constant along the others, makes
    the order of the blocks change no value). This exercises the masked block after another
    block: its maps broadcast over the trailing axes, and the arms of the second layer are
    brought along it piece by piece, with several arms per piece: J = 2 in the 1D block, block
    0, gives the arms of j2_0 = 0 and 1 in each piece of j2_1."""
    mask = _hole()
    field = _field((N, N, T))
    scales = [2, 2]
    first = _data(field, [mask, None])
    second = DataTensorProd(
        np.moveaxis(field, -1, 0), [Data1D, Data2D], mask=[None, mask], pbc=[False, False]
    )
    assert second._mask_block == 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-13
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
    mask (M-MASK-TENSORPROD, "Data"), held as the map of the 2D block: ``data.mask`` is that map
    broadcast to the spatial shape, a read-only view that holds no array of the spatial shape
    (its stride along the 1D block is 0), and a list entry with no missing pixel on the 1D block
    adds nothing to the union."""
    data = build()
    assert data._mask_block == 0
    assert data.mask is not None
    np.testing.assert_array_equal(data._mask_map, _hole())
    np.testing.assert_array_equal(data.mask, _grid())
    assert not data.mask.flags.writeable
    assert data.mask.strides[-1] == 0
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
_NOT_YET = r"does not compute yet.*on the 2D block \(block 0\).*LF8, issue #357"


@pytest.mark.parametrize(
    ("build", "error", "match"),
    [
        pytest.param(
            lambda: _data(_varying_nan(), None),
            NotImplementedError,
            r"the mask read from the NaN of the array varies along the 1D block.*" + _NOT_YET,
            id="NaN varying along the 1D block",
        ),
        pytest.param(
            lambda: _data(_field((N, N, T)), np.isnan(_varying_nan())),
            NotImplementedError,
            r"the mask varies along the 1D block.*" + _NOT_YET,
            id="array varying along the 1D block",
        ),
        pytest.param(
            lambda: _data(_field((N, N, T)), [None, _one_d_mask()]),
            NotImplementedError,
            r"missing values on block\(s\) \[1\].*" + _NOT_YET,
            id="entry on the 1D block",
        ),
        pytest.param(
            lambda: _data(_field((N, N, T)), [_hole(), _one_d_mask()]),
            NotImplementedError,
            r"missing values on block\(s\) \[1\].*" + _NOT_YET,
            id="entries on both blocks",
        ),
        pytest.param(
            lambda: DataTensorProd(
                _field((8, 8, 8, 8)),
                [Data2D, Data2D],
                [np.eye(8, dtype=bool), None],
                pbc=[True, True],
            ),
            NotImplementedError,
            r"2 2D block\(s\).*LF8, issue #357",
            id="several 2D blocks",
        ),
        pytest.param(
            lambda: DataTensorProd(
                _field((T, T)), [Data1D, Data1D], [_one_d_mask(), None], pbc=[True, True]
            ),
            NotImplementedError,
            r"0 2D block\(s\).*LF8, issue #357",
            id="no 2D block",
        ),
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
    ],
)
def test_the_mask_is_checked_at_construction(
    build: Callable[[], Any], error: type[Exception], match: str
) -> None:
    """Every mask this first case of LF8 does not compute raises ``NotImplementedError``,
    naming LF8 and issue #357 and what is accepted today; a mask of a wrong form, NaN outside
    the mask, a mask with no valid pixel and NaN in several maps raise, saying what to do
    (M-MASK-TENSORPROD, "Data"; OP-3, OP-26, OP-41)."""
    with pytest.raises(error, match=match):
        build()


def test_an_empty_mean_is_refused_with_the_single_domain_list() -> None:
    """A hole in the middle of a 32 x 32 open block with J = 2 leaves no pixel to three
    second-layer means (OP-3): the single-domain plan warns and leaves them out; the
    tensor-product plan, whose layout has no empty chunk yet (pull request 4 of the run of
    LF8, issue #357), refuses them, naming the same means and the issue."""
    mask = np.zeros((N, N), dtype=bool)
    mask[14:17, 14:18] = True
    with pytest.warns(UserWarning, match=r"S3 \(j2=1, j3=1\); S4 \(j1=0, j2=1, j3=1\)"):
        estel.STOperator(Data2D(_field((N, N)), mask=mask, pbc=False), 2, 4, compute_PS=False)
    refused = r"3 mean\(s\).*S3 \(j2=\(1, 0\), j3=\(1, 0\)\).*issue #357.*smaller J"
    with pytest.raises(ValueError, match=refused):
        _operator(_data(_field((N, N, T)), [mask, None]))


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


def test_a_file_keeps_the_mask(tmp_path: Any) -> None:
    """The statistics saved and loaded rebuild an operator with the mask, written as
    ``plan__mask`` of the spatial shape (schema version 2), which gives the same vector."""
    data = _data(_field((N, N, T)), [_hole(), None])
    operator = _operator(data)
    stats = operator.apply(data, norm="none")
    path = tmp_path / "stats.npz"
    stats.save(path)
    with np.load(path) as archive:
        np.testing.assert_array_equal(archive["plan__mask"], data.mask)
    rebuilt = STOperatorTensorProd.from_statistics(estel.STStatistics.load(path))
    assert isinstance(rebuilt, STOperatorTensorProd)
    assert isinstance(rebuilt.plan, STPlanTensorProd)
    assert rebuilt.plan == stats._plan
    np.testing.assert_array_equal(rebuilt.plan.mask, data.mask)
    np.testing.assert_array_equal(_vector(rebuilt, data), _numpy(stats.to_vector()))
