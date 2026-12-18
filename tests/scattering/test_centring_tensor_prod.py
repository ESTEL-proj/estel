"""The centring of the statistics of tensor products (maths.md M-COV, M-WIN; LF33), as
``test_centring.py`` on 1D and 2D data.

- **The regimes of the plan, scale by scale** (M-COV, "Cost", "What the plan centres"): a scale
  with a wavelet along a periodic block takes no mean without a mask, the values and the cost of
  1.0.0; with every such block open, the windows of the means are rectangles, at most one per
  combination of the widths of the blocks; with a mask, the distinct 0/1 windows of the level.
- **ESTEL against the oracle** (``tensor_prod.spec_apply_tensor_prod``, centred since LF33),
  without a mask: every block open, one periodic and one open, every block periodic, on
  1D x 1D, 2D x 1D and three blocks, with the low-pass filter of M-LOWPASS. With a mask:
  ``test_masks_oracle_tensor_prod.py``. One block: ``test_operator_tensor_prod.py``.
- **Windows of one pixel** (M-COV, "The window"): a wavelet scale, a mixed scale, the low-pass
  scale and a pair, left out as in the oracle, beside means with no pixel.
- **A shift** of open data changes ``mean`` only; with a mask: ``test_masks_tensor_prod.py``.
- **Single precision**: the corrections in float32 against float64, in the full tier.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data1D, Data2D, DataTensorProd, STOperatorTensorProd, _config
from estel._spec import tensor_prod as spec
from estel.backend import _registry
from estel.scattering._plan import STPlanTensorProd
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-COV", "M-WIN", "M-LP", "M-S-TENSORPROD")
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")
GEOMETRIES = {2: Data2D, 1: Data1D}


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _data(
    shape: tuple[int, ...],
    blocks: tuple[int, ...],
    pbc: tuple[bool, ...],
    mask: Any = None,
    shift: float = 0.7,
) -> DataTensorProd:
    """A seeded field of nonzero mean, ``(Nb, Nc, *spatial)``, NaN at the missing samples."""
    field = np.random.default_rng(4).standard_normal(shape) + shift
    if mask is not None:
        field = np.where(mask, np.nan, field)
    return DataTensorProd(field, [GEOMETRIES[n] for n in blocks], mask=mask, pbc=list(pbc))


def _operator(
    data: DataTensorProd,
    J: list[int],  # noqa: N803
    L: list[int],  # noqa: N803
    **options: Any,
) -> STOperatorTensorProd:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, M-COV: tested below
        return STOperatorTensorProd(data, J, L, **{"standardize": False, **options})


def _plan(operator: STOperatorTensorProd) -> STPlanTensorProd:
    plan = operator.plan
    assert isinstance(plan, STPlanTensorProd)
    return plan


def _missing(shape: tuple[int, ...], *samples: tuple[int, ...]) -> NDArray[np.bool_]:
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(np.array(samples).T)] = True
    return mask


# ---------------------------------------------------------------------- the regimes of the plan


def test_a_periodic_block_proves_the_means_of_its_wavelet_scales() -> None:
    """One block periodic, the other open, no mask: no mean is taken at a scale with a wavelet
    in the periodic block, the plan holds no window for it and the filters no table; the scales
    with the low-pass filter in the periodic block are corrected, S2 and the second layer, and
    the scale with the low-pass filter in every block centred then corrected. With every block
    periodic, only the second layer of that scale is, since its arms smooth a modulus
    (M-LOWPASS)."""
    shape, J = (1, 1, 16, 16), [2, 2]  # noqa: N806
    operator = _operator(_data(shape, (1, 1), (True, False)), J, [2, 2])
    loop = _plan(operator).loop
    lowpass_0 = {(2, 0), (2, 1), (2, 2)}
    assert {second.j3 for second in loop.second_layer if second.means is not None} == lowpass_0
    assert set(operator.filters.centring) == lowpass_0  # type: ignore[attr-defined]
    assert {s.scale for s in loop.first_layer if s.corrected} == lowpass_0
    assert {s.scale for s in loop.first_layer if s.centred} == {(2, 2)}
    periodic = _plan(_operator(_data(shape, (1, 1), (True, True)), J, [2, 2])).loop
    assert {s.j3 for s in periodic.second_layer if s.means is not None} == {(2, 2)}
    assert not any(s.corrected or s.centred for s in periodic.first_layer)


def test_open_blocks_take_their_means_over_rectangles() -> None:
    """Every block open, no mask: every S2 is corrected, and the windows of the means of a
    level are distinct rectangles, whose counts are the sizes of their intersections; at the
    wavelet scales, at most one per combination of the widths of the blocks (M-CROP: 2 or 3
    pixels at both ends; those of the low-pass filter differ at the two ends, M-LOWPASS)."""
    loop = _plan(_operator(_data((1, 1, 16, 16), (1, 1), (False, False)), [2, 2], [2, 2])).loop
    assert all(s.corrected for s in loop.first_layer)
    n_windows = []
    for second in loop.second_layer:
        means = second.means
        assert means is not None
        assert second.windows is None
        assert len(means.boxes) == len(set(means.boxes))
        np.testing.assert_array_equal(
            means.counts,
            [
                [
                    math.prod(
                        max(0, min(stop, end) - max(start, begin))
                        for (start, stop), (begin, end) in zip(box, other, strict=True)
                    )
                    for other in means.boxes
                ]
                for box in means.boxes
            ],
        )
        if any(j == 2 for j in second.j3):
            continue
        widths = [tuple(start for start, _ in box) for box in means.boxes]
        assert all(set(w) <= {2, 3} for w in widths)
        n0, n1 = (16 >> d for d in second.level)
        assert means.boxes == tuple(((a, n0 - a), (b, n1 - b)) for a, b in widths)
        n_windows.append(len(widths))
    assert max(n_windows) == 4


def test_masked_data_take_their_means_with_the_distinct_windows() -> None:
    """With a mask, every scale is corrected, also with periodic blocks, and the means of a
    level are those over its distinct 0/1 windows, which depend on the history of a map only:
    fewer than the maps, one per arm and the band map, each with every orientation and channel."""
    mask = _missing((16, 16), (5, 3), (6, 3))
    loop = _plan(_operator(_data((1, 2, 16, 16), (1, 1), (True, True), mask), [2, 2], [2, 2])).loop
    assert all(s.corrected for s in loop.first_layer)
    for second in loop.second_layer:
        means, windows = second.means, second.windows
        assert means is not None
        assert windows is not None
        assert means.boxes == ()
        assert len({w.tobytes() for w in windows}) == len(windows) <= len(second.arms) + 1
        expected = [[float((a * b).sum()) for b in windows] for a in windows]
        np.testing.assert_array_equal(means.counts, expected)


# ---------------------------------------------------------------------- ESTEL against the oracle


def _assert_equal(stats: Any, expected: dict[str, Any], families: tuple[str, ...]) -> None:
    """Equal to the rounding of ``[rounding.float64]``, the largest value of each family the
    scale of its atol (of ``mean``, the standard deviation of the field), NaN at the same
    positions."""
    rtol, atol = ROUNDING["float64"]
    spread = float(np.sqrt(np.max(np.abs(expected["var"]))))
    for family in families:
        got, want = _numpy(stats.full_grid(family)), np.asarray(expected[family])
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want), family)
        finite = ~np.isnan(want)
        scale = spread if family == "mean" else float(np.max(np.abs(want[finite])))
        np.testing.assert_allclose(
            got[finite], want[finite], rtol=rtol, atol=atol * scale, err_msg=family
        )


@pytest.mark.parametrize(
    ("shape", "blocks", "pbc", "J", "L", "lowpass", "norm"),
    [
        pytest.param(
            (1, 2, 16, 16), (1, 1), (False, False), (2, 2), (2, 2), "ST", "self",
            id="1d-1d-open-cross",
        ),
        pytest.param(
            (2, 1, 16, 16), (1, 1), (True, False), (2, 2), (2, 2), "ST", "none",
            id="1d-1d-one-periodic",
        ),
        pytest.param(
            (1, 2, 16, 16), (1, 1), (True, True), (2, 2), (2, 2), "ST", "none",
            id="1d-1d-periodic-cross",
        ),
        pytest.param(
            (1, 1, 16, 16, 16), (2, 1), (False, False), (2, 2), (2, 2), None, "none",
            id="2d-1d-open",
        ),
        # Another number of orientations in each block, without a mask: those with one are in
        # test_masks_oracle_tensor_prod.py. Every S3 and S4 is corrected, and none left out.
        pytest.param(
            (1, 1, 8, 16, 16), (1, 2), (False, False), (1, 2), (2, 4), "ST", "none",
            id="1d-2d-open-l-2-4",
        ),
        # LF6: the low-pass filter of every block in S3 and S4, the 2D block periodic and the
        # 1D block open; then three blocks, J = 1 in each.
        pytest.param(
            (1, 1, 16, 16, 8), (2, 1), (True, False), (2, 2), (4, 2), "ST", "self",
            id="2d-1d-one-periodic",
        ),
        pytest.param(
            (1, 1, 8, 8, 8, 8), (2, 1, 1), (False, True, False), (1, 1, 1), (2, 2, 2), "ST",
            "none", id="2d-1d-1d-mixed",
        ),
    ],
)  # fmt: skip
def test_the_statistics_equal_the_oracle(
    shape: tuple[int, ...],
    blocks: tuple[int, ...],
    pbc: tuple[bool, ...],
    J: tuple[int, ...],  # noqa: N803
    L: tuple[int, ...],  # noqa: N803
    lowpass: str | None,
    norm: str,
) -> None:
    """``mean``, ``var`` and S1 to S4 of ESTEL equal those of the oracle, centred as M-COV
    says. With J = 2 in a block, a level has arms of two widths, so that a pair's window differs
    from its maps' own."""
    data = _data(shape, blocks, pbc)
    stats = _operator(data, list(J), list(L), lowpass=lowpass).apply(data, norm=norm)
    expected = spec.spec_apply_tensor_prod(
        _numpy(data.array), blocks, list(pbc), J, L, lowpass=lowpass, norm=norm, standardize=False
    )
    _assert_equal(stats, expected, FAMILIES)


def test_the_mean_of_an_arm_in_s3_runs_over_the_window_of_the_pair() -> None:
    """One periodic 1D block of 32 samples, J = 3, the samples 7, 8 and 10 missing: at j3 = 2 the
    map of the arm j2 = 0 keeps 3 samples, 2 of them in the window of W_2 x, so that its mean
    over its own window, in place of that of the pair (M-WIN), would change S3 by a large part."""
    mask = _missing((32,), (7,), (8,), (10,))
    data = _data((1, 1, 32), (1,), (True,), mask)
    operator = _operator(data, [3], [2], lowpass=None)
    means = _plan(operator).loop.second((2,)).means
    assert means is not None
    assert means.band_window is not None
    own = means.counts[means.arm_windows[0]]  # the samples of that map in each window
    kept = [own[means.arm_windows[0]], own[means.band_window]]
    assert kept == [3, 2], "precondition of the case"
    expected = spec.spec_apply_tensor_prod(
        _numpy(data.array), (1,), [True], [3], [2], mask=mask, lowpass=None, norm="none",
        standardize=False,
    )  # fmt: skip
    _assert_equal(operator.apply(data, norm="none"), expected, FAMILIES)


# ---------------------------------------------------------------------- windows of one pixel

ONE_PIXEL = [
    # The window of W_(0,0) x keeps one sample; 24 means keep none (5 before LF6 for tensor
    # products, whose S3 and S4 hold the low-pass filter of each block).
    pytest.param(
        (1, 2, 8, 8),
        (True, True),
        [2, 1],
        ((1, 1), (3, 3), (5, 0), (6, 6), (7, 4)),
        (("S1", (0, 0)),),
        24,
        id="wavelet-scale",
    ),
    # The low-pass filter of block 0 and a wavelet along block 1; 56 means keep none. Since LF6
    # the low-pass filter of a block smooths at the level of its last wavelet scale, so the mask
    # of 1.0.0's case, (8, 4) with 6 missing pixels, leaves no window of one pixel: this one was
    # found by a search over random masks.
    pytest.param(
        (1, 2, 8, 6),
        (True, True),
        [2, 1],
        tuple(
            (row, column)
            for row, columns in {
                0: (2, 3, 4),
                1: (5,),
                2: (2, 3, 5),
                3: (0, 2, 4),
                4: (0, 1, 2, 4, 5),
                5: (2, 3),
                6: (2, 4),
                7: (3, 5),
            }.items()
            for column in columns
        ),
        (("S1", (2, 0)),),
        56,
        id="mixed-scale",
    ),
    # One pair only, of two maps with more.
    pytest.param(
        (1, 1, 16, 16),
        (False, False),
        [2, 2],
        ((12, 1), (13, 7)),
        (("S4", (0, 0), (1, 1), (1, 1)),),
        0,
        id="pair",
    ),
    # No mask: X keeps one sample of its level, 8 / 2², its window (0, 1) along each open block
    # (M-LOWPASS, "Windows"); 510 means keep none (146 before LF6 for tensor products).
    pytest.param(
        (1, 2, 8, 8),
        (False, False),
        [3, 3],
        (),
        (("S1", (3, 3)),),
        510,
        id="low-pass-scale",
    ),
]


@pytest.mark.parametrize(("shape", "pbc", "J", "missing", "one_pixel", "n_empty"), ONE_PIXEL)
def test_the_means_over_one_pixel_are_left_out_as_in_the_oracle(
    shape: tuple[int, ...],
    pbc: tuple[bool, ...],
    J: list[int],  # noqa: N803
    missing: tuple[tuple[int, ...], ...],
    one_pixel: tuple[tuple[Any, ...], ...],
    n_empty: int,
) -> None:
    """Over a window of one pixel (M-COV, "The window"), S1 and S2 together, S3 and S4 are not
    computed: named by the plan and by a warning of their own, beside that of the means with no
    pixel, absent from the vector, NaN in the full grid exactly where the oracle has NaN, with
    what ``norm="self"`` divides by them; the other coefficients equal the oracle's, and the
    gradient is finite."""
    data = _data(shape, (1, 1), pbc, _missing(shape[2:], *missing) if missing else None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        operator = STOperatorTensorProd(data, J, [2, 2], standardize=False)
    plan = _plan(operator)
    assert plan.one_pixel == one_pixel
    assert len(plan.loop.empty) == n_empty
    messages = [str(w.message) for w in caught]
    assert len(messages) == 1 + int(n_empty > 0)
    assert messages[-1].startswith("1 mean(s) have a single pixel left")
    assert all(w.filename == __file__ for w in caught)

    stats = operator.apply(data, norm="self")
    assert np.isfinite(_numpy(stats.to_vector())).all()
    expected = spec.spec_apply_tensor_prod(
        _numpy(data.array), (1, 1), list(pbc), J, [2, 2], mask=data.mask, standardize=False
    )
    _assert_equal(stats, expected, FAMILIES)
    ((name, *scales),) = one_pixel
    for family in ("S1", "S2") if name == "S1" else (name,):
        grid = _numpy(stats.full_grid(family))
        assert np.isnan(grid[(slice(None),) * 3 + tuple(j for s in scales for j in s)]).all()

    backend = _registry.current_backend()
    other = _operator(data, J, [2, 2])

    def loss(array: Any) -> Any:
        return backend.xp.sum(other.apply(data.with_array(array)).to_vector() ** 2)

    _, gradient = backend.value_and_grad(loss)(data.array)
    assert np.isfinite(_numpy(gradient)).all()


# ---------------------------------------------------------------------- a shift


def test_a_shift_of_open_data_changes_the_mean_only() -> None:
    """x -> x + c leaves every statistic but ``mean`` unchanged, the low-pass scales included
    (M-COV, "The data mean, first")."""
    data, moved = (_data((1, 2, 16, 16), (1, 1), (False, False), shift=c) for c in (0.0, 3.0))
    operator = _operator(data, [2, 2], [2, 2])
    expected = {f: _numpy(operator.apply(data, norm="none").full_grid(f)) for f in FAMILIES}
    stats = operator.apply(moved, norm="none")
    _assert_equal(stats, expected, FAMILIES[1:])
    np.testing.assert_allclose(_numpy(stats.full_grid("mean")), expected["mean"] + 3.0, rtol=1e-12)


# ---------------------------------------------------------------------- single precision


@pytest.mark.slow
@pytest.mark.parametrize("masked", [False, True], ids=["open", "open-mask"])
def test_float32_corrections_stay_within_the_float32_tolerance(
    monkeypatch: pytest.MonkeyPatch, masked: bool
) -> None:
    """The statistics in float32 against float64 on a white noise of 1024 x 1024, the field of
    M-COV's table ("Numerical stability"), as the product of two open 1D blocks with J = 5, without
    and with a mask, so that every S2, S3 and S4 is corrected, the low-pass scales included: the
    error of each family, relative to its largest value, within ``[rounding.float32]``.

    Slow: two operators on 1024 x 1024 pixels with J = 5 in each block, in two precisions."""
    mask = None
    if masked:
        mask = np.zeros((1024, 1024), dtype=bool)
        mask[100:180, 600:700] = True
        mask[500:520, 50:90] = True
    found: dict[str, dict[str, NDArray[Any]]] = {}
    for dtype in ("float64", "float32"):
        monkeypatch.setattr(_config, "_dtype", dtype)
        data = _data((1, 1, 1024, 1024), (1, 1), (False, False), mask)
        stats = _operator(data, [5, 5], [1, 1]).apply(data, norm="none")
        found[dtype] = {f: _numpy(stats.full_grid(f)) for f in FAMILIES}
    rtol, _ = ROUNDING["float32"]
    for family in FAMILIES[1:]:
        want, got = found["float64"][family], found["float32"][family]
        finite = ~np.isnan(want)
        error = np.max(np.abs(got[finite] - want[finite])) / np.max(np.abs(want[finite]))
        assert error <= rtol, (family, error)
