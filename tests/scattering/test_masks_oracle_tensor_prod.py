"""Missing values in tensor products against the oracle of M-MASK-TENSORPROD
(``docs/maths.md``; LF8, issue #357): every mask of the entry, on the product grid, compared with
``estel._spec.tensor_prod``.

- **Masks and maps.** The mask of the field at every level, of the first layer at every scale
  and of the second layer at every pair, as the plan builds them for the history of each map
  (``WaveletPlanTensorProd.mask_maps``), equal the oracle's maps (``spec_masks_tensor_prod``)
  exactly; and the maps of every downsampling step the loop takes (``LoopTensorProd.first_steps``,
  ``second_steps``: the field and the first-layer data brought down along each block, each
  low-pass filter, a step without its stride since LF6, every arm of the second layer), the
  valid pixels exactly and the reweighting to rounding, equal those of the oracle's steps,
  composed in the order of the entry (``spec_mask_down_tensor_prod``,
  ``spec_mask_conv_tensor_prod``).
- **Windows.** The window of every mean (mean and var, S1 and S2, the centring of the scale with
  the low-pass filter in every block, S3, S4), from the engine's 0/1 maps of the product grid,
  equals the oracle's exactly, and each denominator is its number of pixels; a window with no
  pixel is that of a mean the plan leaves out.
- **Statistics.** Every family equals ``spec_apply_tensor_prod(..., mask=...)`` in float64.
- **Means with no pixel** (M-MEAN, OP-3): the plan leaves out exactly the means whose oracle
  window is empty, warns once naming them, and its vector equals the oracle's.

The configurations: a hole of the one 2D block, constant along the 1D blocks (``CASES``);
general masks on 2D+1D data of 16 x 16 x 16 with J = (2, 2), the card's "Done when", periodic
and not, separable and varying in time, a mask on the 1D block alone, and a mask for which the
order of layer 2 matters (``GENERAL``); and masks that leave some means without a pixel
(``EMPTY_CASES``). The last test checks that the configurations reach what a kind mask would not.

Comparisons of two float64 computations use ``[rounding.float64]`` of ``tests/tolerances.toml``,
atol relative to the largest expected value. A disagreement is a finding: change neither the
engine nor the oracle to make them agree (``src/estel/_spec/AGENTS.md``); report it on #357.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data1D, Data2D, DataTensorProd, STOperatorTensorProd, _config
from estel._spec import cartesian
from estel._spec import tensor_prod as spec
from estel.backend import _registry
from estel.scattering._plan import STPlanTensorProd
from estel.scattering._tensor_prod import arm_order, lexicographic, lowpass_pattern
from tests._crop_tensor_prod import crop_widths_tensor_prod, lowpass_windows_tensor_prod
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-MASK-TENSORPROD", "M-MASK", "M-DOWN-MASK", "M-MEAN", "M-CROP")
GEOMETRIES = {2: Data2D, 1: Data1D}
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")
Bool = NDArray[np.bool_]
Steps = tuple[tuple[str, int], ...]


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _close(actual: Any, expected: Any, what: str, scale: float | None = None) -> None:
    """Equal to float64 rounding, ``[rounding.float64]`` of ``tests/tolerances.toml``, atol
    relative to ``scale``, by default the largest expected value; NaN at the same positions."""
    rtol, atol = ROUNDING["float64"]
    expected = np.asarray(expected)
    finite = np.abs(expected[~np.isnan(expected)])
    if scale is None:
        scale = float(finite.max()) if finite.size else 1.0
    np.testing.assert_allclose(
        actual, expected, rtol=rtol, atol=atol * scale, equal_nan=True, err_msg=what
    )


# ---------------------------------------------------------------------- the configurations


class Case(NamedTuple):
    """One configuration: the blocks (their numbers of axes, in order), the spatial shape, the
    ``pbc``, J and L of each block, the number of channels, ``standardize``,
    ``norm``, the mask on the product grid, the entries of its list form (``mask`` is then given
    as a list, else as the array of the spatial shape), and the number of batch elements."""

    blocks: tuple[int, ...]
    shape: tuple[int, ...]
    pbc: tuple[bool, ...]
    J: tuple[int, ...]
    L: tuple[int, ...]
    channels: int
    standardize: bool
    norm: str
    grid: Bool
    entries: tuple[Bool | None, ...] | None = None
    batch: int = 1

    @property
    def mask(self) -> Any:
        return list(self.entries) if self.entries is not None else self.grid.copy()


def _on_grid(block_map: Bool, blocks: Sequence[int], a: int, shape: Sequence[int]) -> Bool:
    """A map of block ``a`` on the product grid of spatial shape ``shape``, constant along the
    other blocks (``blocks``, their numbers of axes)."""
    before, after = sum(blocks[:a]), sum(blocks[a + 1 :])
    shaped = np.reshape(block_map, (*(1,) * before, *block_map.shape, *(1,) * after))
    return np.broadcast_to(shaped, tuple(shape))


def _case(*settings: Any, mask: Any, batch: int = 1) -> Case:
    """A :class:`Case` of the settings of the fields before the mask, with ``mask`` the array
    of the spatial shape or the list form (one entry per block, their union)."""
    blocks, shape = settings[0], settings[1]
    if isinstance(mask, list):
        maps = [_on_grid(m, blocks, a, shape) for a, m in enumerate(mask) if m is not None]
        grid = np.any(maps, axis=0).copy()
        return Case._make((*settings, grid, tuple(mask), batch))
    return Case._make((*settings, np.asarray(mask, dtype=bool), None, batch))


def _hole_case(*settings: Any, hole: Bool, listed: bool, batch: int = 1) -> Case:
    """A case with ``hole`` on the one 2D block, constant along the others, as a list or as the
    array of the spatial shape."""
    blocks, shape = settings[0], settings[1]
    m = blocks.index(2)
    if listed:
        return _case(*settings, mask=[hole if a == m else None for a in range(len(blocks))])
    return _case(*settings, mask=_on_grid(hole, blocks, m, shape).copy(), batch=batch)


def _edge_hole_16() -> Bool:
    """Two missing pixels on the edge of a 16 x 16 periodic block, at opposite corners, which
    are neighbours across the wrap: the supports of the convolutions (5 x 5 boxes) and of the
    downsamplings wrap around them. Each gives f ≤ 0.25 < 0.33 on the first step, so that no
    invalid pixel reaches the level 1 of the field: one would cover the whole 8 x 8 level once
    dilated twice in the second layer, and leave S3 and S4 without a valid pixel."""
    hole = np.zeros((16, 16), dtype=bool)
    hole[0, 0] = hole[15, 15] = True
    return hole


def _corner_hole_32() -> Bool:
    """A 7 x 6 hole at a corner of a 32 x 32 open block: it survives to the level 2 (8 x 8) of
    the low-pass filter, and leaves a valid pixel to every window with J = 2."""
    hole = np.zeros((32, 32), dtype=bool)
    hole[25:32, 26:32] = True
    return hole


def _side_hole_32() -> Bool:
    """A 3 x 2 hole near a side of a 32 x 32 open block, for J = 3 on that block: it reaches the
    level 1 (16 x 16), so that the first-layer data of scale 0 are brought down two levels and
    the arms of the second layer along the 2D block are brought several levels, several arms per
    stack. Near the side, its dilations leave a pixel to the 2 x 2 window that the crop of M-CROP
    leaves at level 2 (8 x 8), where the two pairs of some S4 have different widths (3 and 2
    pixels); a hole in the middle covers it."""
    hole = np.zeros((32, 32), dtype=bool)
    hole[3:6, 27:29] = True
    return hole


def _frame_16() -> Bool:
    """Every pixel of a 16 x 16 periodic block missing but a 12 x 12 square: with J = 3 on that
    block, the S1 and S2 of its scale 2, and the S3 and S4 of j3 = 1 and 2, have no valid pixel,
    and those of j3 = 0 have some. Its low-pass scale 3, at level 2 since LF6, keeps 4 pixels,
    and some of its S3 and S4 too; ``_square_16`` leaves it none."""
    hole = np.ones((16, 16), dtype=bool)
    hole[2:14, 2:14] = False
    return hole


def _square_16() -> Bool:
    """Every pixel of a 16 x 16 periodic block missing but a 9 x 9 square, off the centre: with
    J = 3 on that block, the window of X, at its level 2 (4 x 4) since LF6, has no valid pixel,
    so that the centred scale with the low-pass filter in every block is among the means with no
    pixel, with the S1 and S2 of the scales 1 and 2 of that block; the S1 and S2 of its scale 0,
    and the S3 and S4 of j3 = 0 (4 pixels), keep their windows. The 12 x 12 square of
    ``_frame_16`` leaves X 4 pixels at level 2."""
    hole = np.ones((16, 16), dtype=bool)
    hole[2:11, 2:11] = False
    return hole


def _disc_in_time(radius: int) -> Bool:
    """A disc of 16 x 16 moving one pixel per time step, over 16 time steps: a mask that
    varies along the 1D block and along the 2D block, a storm in space and time."""
    rows, columns = np.mgrid[:16, :16]
    found: Bool = np.stack(
        [(rows - 8) ** 2 + (columns - 2 - k) ** 2 <= radius**2 for k in range(16)], axis=-1
    )
    return found


def _corner_in_time() -> Bool:
    """A 2 x 2 hole at the corner of a 16 x 16 open block, moving along one edge over the 16
    time steps, with a period of 4: on open blocks a larger mask that varies in time leaves no S3
    with a valid pixel at this size (the border crops of both blocks grow with depth)."""
    mask = np.zeros((16, 16, 16), dtype=bool)
    for k in range(16):
        mask[0:2, k % 4 : k % 4 + 2, k] = True
    return mask


def _land_16() -> Bool:
    hole = np.zeros((16, 16), dtype=bool)
    hole[3:6, 4:7] = True
    return hole


def _two_pixels() -> Bool:
    """Two missing pixels of 16 x 16 x 16, at (8, 2, 2) and (8, 7, 5): a mask with which the
    order of layer 2 matters (M-MASK-TENSORPROD, "Order"). The convolution along the 2D block
    and the downsampling along the 1D block do not commute: brought down along both blocks
    before their convolutions, the arms would have other masks (found by the second independent
    review of #378)."""
    mask = np.zeros((16, 16, 16), dtype=bool)
    mask[8, 2, 2] = mask[8, 7, 5] = True
    return mask


def _time_step(t: int, at: int) -> Bool:
    found: Bool = np.arange(t) == at
    return found


EMPTY_CASES = {
    "2d-1d, means with no pixel, list": _hole_case(
        (2, 1), (16, 16, 4), (True, True), (3, 1), (2, 2), 1, True, "self",
        hole=_frame_16(), listed=True,
    ),
    "1d-2d, means with no pixel, array": _hole_case(
        (1, 2), (4, 16, 16), (True, True), (1, 3), (2, 2), 1, True, "self",
        hole=_frame_16(), listed=False,
    ),
    "2d-1d, the window of X with no pixel, list": _hole_case(
        (2, 1), (16, 16, 4), (True, True), (3, 1), (2, 2), 1, True, "self",
        hole=_square_16(), listed=True,
    ),
    "2d-1d periodic, a disc moving in time, means with no pixel": _case(
        (2, 1), (16, 16, 16), (True, True), (2, 2), (2, 2), 1, False, "none",
        mask=_disc_in_time(3),
    ),
}  # fmt: skip
"""Configurations whose plan leaves out the means with no valid pixel (M-MEAN, OP-3): in both
orders of the blocks, with the standardisation and ``norm="self"``, the window of X among them,
and under a mask that varies along every block. With L = (2, 2): the masks and the periodic
windows do not depend on L, and the cost of the vector's canonical sets grows with its cube."""

CASES = {
    "2d-1d periodic, hole on the edge, list": _hole_case(
        (2, 1), (16, 16, 8), (True, True), (2, 2), (4, 2), 1, False, "none",
        hole=_edge_hole_16(), listed=True,
    ),
    "2d-1d periodic, hole on the edge, array, two maps": _hole_case(
        (2, 1), (16, 16, 8), (True, True), (2, 2), (4, 2), 1, False, "none",
        hole=_edge_hole_16(), listed=False, batch=2,
    ),
    "2d-1d open, two channels, standardised": _hole_case(
        (2, 1), (32, 32, 8), (False, False), (2, 2), (2, 2), 2, True, "self",
        hole=_corner_hole_32(), listed=False,
    ),
    "1d-2d, standardised": _hole_case(
        (1, 2), (8, 16, 16), (False, True), (2, 2), (2, 4), 1, True, "none",
        hole=_edge_hole_16(), listed=True,
    ),
    "2d-1d-1d, standardised": _hole_case(
        (2, 1, 1), (16, 16, 8, 4), (True, False, True), (2, 1, 1), (2, 1, 1), 1, True, "none",
        hole=_edge_hole_16(), listed=True,
    ),
    "1d-2d, J = 3 on the open 2D block": _hole_case(
        (1, 2), (8, 32, 32), (True, False), (2, 3), (2, 2), 1, False, "none",
        hole=_side_hole_32(), listed=True,
    ),
    "1d-1d-2d, two blocks before the 2D block": _hole_case(
        (1, 1, 2), (4, 8, 16, 16), (True, False, True), (1, 1, 2), (1, 2, 2), 1, False, "none",
        hole=_edge_hole_16(), listed=False,
    ),
}  # fmt: skip
"""A hole of the one 2D block, constant along the 1D blocks. An open 1D block has 8 pixels:
with 4, the crop of M-CROP (2 pixels for S1 and S2, 3 for S3 and S4 at its level 0) would
leave no pixel to a whole family, and the plan refuses such a configuration (M-MEAN, OP-3). The
1D blocks of "2d-1d-1d" have one orientation each, L = (2, 1, 1), to keep the test fast: the
cost of S3 and S4 grows with the square and the cube of the product of the L_a, and the other
cases give two orientations to their 1D blocks, but the first of "1d-1d-2d"."""

GENERAL = {
    "2d-1d periodic, separable, list": _case(
        (2, 1), (16, 16, 16), (True, True), (2, 2), (4, 2), 1, False, "none",
        mask=[_land_16(), _time_step(16, 5)],
    ),
    "2d-1d open, separable, list, standardised": _case(
        (2, 1), (16, 16, 16), (False, False), (2, 2), (2, 2), 1, True, "self",
        mask=[_corner_hole_32()[16:, 16:], _time_step(16, 0)],
    ),
    "2d-1d open, varying in time, array": _case(
        (2, 1), (16, 16, 16), (False, False), (2, 2), (4, 2), 1, False, "none",
        mask=_corner_in_time(),
    ),
    "2d-1d, on the 1D block alone, list": _case(
        (2, 1), (16, 16, 16), (True, False), (2, 2), (4, 2), 1, False, "none",
        mask=[None, _time_step(16, 9)],
    ),
    "1d-2d, varying along both, two channels": _case(
        (1, 2), (16, 16, 16), (True, True), (2, 2), (2, 2), 2, True, "none",
        mask=np.moveaxis(_disc_in_time(2), -1, 0).copy(),
    ),
    "2d-1d periodic, two pixels, the order of layer 2": _case(
        (2, 1), (16, 16, 16), (True, True), (2, 2), (4, 2), 1, False, "none",
        mask=_two_pixels(),
    ),
}  # fmt: skip
"""General masks (the card's "Done when"): on 2D+1D data of 16 x 16 x 16 with J = (2, 2),
periodic and not, separable and varying in time, on the 1D block alone, with the 2D block
second, where the mask varies along both blocks, and with two pixels for which the order of the
steps of layer 2 changes the masks. The open case standardised has L = (2, 2), to keep its test
of the statistics fast; the others, L = (4, 2) or (2, 2) with the 2D block second."""

WITH_STEPS: dict[str, Case] = {**CASES, **GENERAL}
"""The cases of the test of the masks and maps: every mean of these has a valid pixel."""

ALL: dict[str, Case] = {**CASES, **GENERAL, **EMPTY_CASES}

WINDOWS_GROUP = pytest.mark.xdist_group("masks_oracle_tensor_prod_windows")
"""The tests that read the oracle's windows (``_lowpass_windows``), kept in one worker so that
each case's windows are computed once."""


def _field(case: Case, seed: int = 0) -> NDArray[np.float64]:
    shape = (case.batch, case.channels, *case.shape)
    values = np.random.default_rng(seed).standard_normal(shape) + 0.3
    # The missing pixels hold NaN: neither the engine nor the oracle may read them.
    return np.where(case.grid, np.nan, values)


def _operator(case: Case) -> tuple[STOperatorTensorProd, DataTensorProd]:
    operator, data, _ = _built(case)
    return operator, data


def _built(case: Case) -> tuple[STOperatorTensorProd, DataTensorProd, list[str]]:
    """The operator of ``case``, its data, and the warnings its construction gave (OP-3)."""
    field = _field(case)
    data = DataTensorProd(
        field, [GEOMETRIES[n] for n in case.blocks], case.mask, pbc=list(case.pbc)
    )
    cross = np.ones((case.channels, case.channels), dtype=bool)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        operator = STOperatorTensorProd(
            data,
            list(case.J),
            list(case.L),
            standardize=case.standardize,
            cross_matrix=cross,
            compute_PS=False,
        )
    return operator, data, [str(w.message) for w in caught]


def _oracle_masks(case: Case) -> dict[str, Any]:
    return spec.spec_masks_tensor_prod(case.grid.copy(), case.blocks, case.pbc, case.J)


@functools.cache
def _lowpass_windows(name: str) -> dict[str, Any]:
    """The oracle's window of every mean of the case ``name``
    (``spec_windows_lowpass_tensor_prod``), with the masks of its maps from its first and second
    layers (M-LOWPASS, M-MASK-TENSORPROD), as 0/1 maps: ``"mean"``, ``"S1"``, ``"S3"``,
    ``"S4"``, the arms by (j2, j3), and ``"centre"``, that of X, its S1 (Part X4 of the texts of
    LF6); ``tests/_crop_tensor_prod.py``. Computed once per case: the tests that read it share
    the group ``WINDOWS_GROUP``, and the guard of the cases, the last of them, reads them all."""
    case = ALL[name]
    flags = spec.spec_lowpass_flags_tensor_prod(case.blocks)
    return lowpass_windows_tensor_prod(
        case.grid, case.blocks, list(case.J), list(case.L), case.pbc, flags
    )


def _plan(operator: STOperatorTensorProd) -> STPlanTensorProd:
    plan = operator.plan
    assert isinstance(plan, STPlanTensorProd)
    return plan


# ---------------------------------------------------------------------- masks and maps


def _down(a: int, n: int) -> Steps:
    return (("down", a),) * n


def _level(j_a: int, J_a: int) -> int:  # noqa: N803
    """The level of scale j_a of a block: j_a, and J_a - 1 for its low-pass filter (M-LOWPASS)."""
    return min(j_a, J_a - 1)


def _filter(a: int, j_a: int, J_a: int) -> Steps:  # noqa: N803
    """The filter of scale j_a along block a: its convolution, or its low-pass filter Φ⁽ᵃ⁾."""
    return (("conv", a),) if j_a < J_a else (("phi", a),)


def _layer1(j: tuple[int, ...], J: Sequence[int]) -> Steps:  # noqa: N803
    """The steps of W_j x, maths.md M-MASK-TENSORPROD, "Layer 1": along each block in order, the
    downsamplings to the level of j_a, then its filter, the low-pass filter at j_a = J_a, after
    J_a - 1 downsamplings (M-LOWPASS, since LF6)."""
    steps: Steps = ()
    for a, j_a in enumerate(j):
        steps = steps + _down(a, _level(j_a, J[a])) + _filter(a, j_a, J[a])
    return steps


def _layer2(j2: tuple[int, ...], j3: Sequence[int], J: Sequence[int]) -> Steps:  # noqa: N803
    """The steps of the arm j2 filtered at the scales ``j3`` of the first ``len(j3)`` blocks
    ("Layer 2"): after those of j2, along each of these blocks, the downsamplings from the level
    of j2_a to that of j3_a, then its filter."""
    return _layer1(j2, J) + tuple(
        step
        for a, j3_a in enumerate(j3)
        for step in (
            *_down(a, _level(j3_a, J[a]) - _level(j2[a], J[a])),
            *_filter(a, j3_a, J[a]),
        )
    )


def _oracle_steps(case: Case) -> Any:
    """The oracle's mask of a map with given steps, each step of M-MASK-TENSORPROD in turn, from
    m⁽⁰⁾ (``spec_mask_down_tensor_prod``, ``spec_mask_conv_tensor_prod``)."""

    @functools.cache
    def mask(steps: Steps) -> Bool:
        if not steps:
            return case.grid.copy()
        kind, a = steps[-1]
        before = mask(steps[:-1])
        if kind == "down":
            return spec.spec_mask_down_tensor_prod(before, case.blocks, a, case.pbc)[0]
        if kind == "phi":
            zeros = np.zeros(before.shape)
            found = spec.spec_smooth_masked_tensor_prod(zeros, before, case.blocks, a, case.pbc)
            assert found[1] is not None
            return found[1]
        return spec.spec_mask_conv_tensor_prod(before, case.blocks, a, case.pbc)

    return mask


def _phi_fraction(case: Case, invalid: Bool, a: int) -> Any:
    """f = Φ_a m, the share of invalid input of each output of the low-pass filter of block a
    (M-LOWPASS, "With a mask"), from the oracle's smoothing along the block."""
    smooth = functools.partial(
        cartesian.spec_smooth_cartesian, ndim=case.blocks[a], pbc=case.pbc[a]
    )
    return spec.spec_along_block_tensor_prod(invalid.astype(np.float64), case.blocks, a, smooth)


@pytest.mark.parametrize("name", list(WITH_STEPS))
def test_the_masks_and_maps_equal_the_oracle(name: str) -> None:
    """Every mask of the plan equals the oracle's, exactly: the field at every level of a scale
    (the level of the low-pass filter included), the first layer at every scale, the second
    layer at every pair. The maps of every downsampling step of the loop equal those of the
    oracle's step from the same mask, composed in the order of the entry: the valid pixels
    exactly, the reweighting 1/(1 - f), 0 on the invalid outputs, to rounding; for the second
    layer, the map of each arm of the stack, in the order of the stack."""
    case = WITH_STEPS[name]
    operator, _ = _operator(case)
    plan = _plan(operator)
    masks = plan.wavelets.mask_maps()
    assert masks is not None
    oracle, mask = _oracle_masks(case), _oracle_steps(case)
    J = case.J  # noqa: N806
    # The masks of 1.0.0's oracle (``spec_masks_tensor_prod``) where LF6 leaves them: the field
    # at the levels of the wavelets, the maps whose filters are wavelets; the others from the
    # oracle's steps, Φ⁽ᵃ⁾ included (M-LOWPASS).
    for d, expected in oracle["field"].items():
        if any(d_a >= J_a for d_a, J_a in zip(d, J, strict=True)):
            continue  # 1.0.0's level of the low-pass filter, which no map reaches since LF6
        steps = tuple(s for a, d_a in enumerate(d) for s in _down(a, d_a))
        np.testing.assert_array_equal(masks.invalid(steps), expected, f"field {d}")
    for j, expected in oracle["layer1"].items():
        if any(j_a == J_a for j_a, J_a in zip(j, J, strict=True)):
            expected = mask(_layer1(j, J))
        np.testing.assert_array_equal(masks.invalid(_layer1(j, J)), expected, f"layer 1 {j}")
    for (j2, j3), expected in oracle["layer2"].items():
        found = masks.invalid(_layer2(j2, j3, J))
        np.testing.assert_array_equal(found, expected, f"layer 2 {j2, j3}")

    def check(found: Any, steps: Steps, a: int, what: str, phi: bool = False) -> None:
        if phi:
            fraction = _phi_fraction(case, mask(steps), a)
            down = fraction > spec.THRESHOLDS[case.blocks[a]]
        else:
            down, fraction = spec.spec_mask_down_tensor_prod(mask(steps), case.blocks, a, case.pbc)
        with np.errstate(divide="ignore"):
            reweight = np.where(down, 0.0, 1.0 / (1.0 - fraction))
        np.testing.assert_array_equal(found[0], ~mask(steps), what)
        _close(found[1], reweight, what, scale=1.0)

    def heads_of(prefix: tuple[int, ...], pattern: tuple[bool, ...]) -> list[tuple[int, ...]]:
        return [h for h in arm_order(prefix) if lowpass_pattern(h, J[: len(prefix)]) == pattern]

    loop = plan.loop
    assert loop.first_steps
    assert loop.second_steps
    for (prefix, d), maps in loop.first_steps.items():
        a = len(prefix)
        check(maps, _layer1(prefix, J) + _down(a, d), a, f"first layer {prefix}, step {d}")
    for prefix, maps in loop.first_phi.items():
        a = len(prefix)
        steps = _layer1(prefix, J) + _down(a, J[a] - 1)
        check(maps, steps, a, f"first layer {prefix}, Φ", phi=True)
    for (prefix, tail, pattern, d), (valid, reweight) in loop.second_steps.items():
        a = len(prefix)
        arms = [
            (*h, k, *tail)
            for k in range(J[a])
            if _level(k, J[a]) <= d
            for h in heads_of(prefix, pattern)
        ]
        assert valid.shape[0] == len(arms)
        for i, j2 in enumerate(arms):
            steps = _layer2(j2, prefix, J) + _down(a, d - _level(j2[a], J[a]))
            check((valid[i], reweight[i]), steps, a, f"arm {j2} at {prefix, tail}, step {d}")
    for (prefix, tail, chain), (valid, reweight) in loop.second_phi.items():
        a, pattern, low = len(prefix), chain[:-1], chain[-1]
        arms = [
            (*h, k, *tail)
            for k in ((J[a],) if low else range(J[a]))
            for h in heads_of(prefix, pattern)
        ]
        assert valid.shape[0] == len(arms)
        for i, j2 in enumerate(arms):
            steps = _layer2(j2, prefix, J) + _down(a, J[a] - 1 - _level(j2[a], J[a]))
            check((valid[i], reweight[i]), steps, a, f"arm {j2} at {prefix, tail}, Φ", phi=True)
    if all(oracle["lowpass"]):
        assert loop.first_phi
        assert loop.second_phi


# ---------------------------------------------------------------------- windows


@WINDOWS_GROUP
@pytest.mark.parametrize("name", list(ALL))
def test_the_windows_equal_the_oracle(name: str) -> None:
    """The window of every mean, from the engine's 0/1 maps of the product grid, equals the
    oracle's exactly, by the table of M-MASK-TENSORPROD ("Windows") with the widths of M-CROP and
    of M-LOWPASS, "Windows" (``spec_windows_lowpass_tensor_prod``): mean and var over m⁽⁰⁾; S1
    and S2 over m₁(j) with the width of W_j x; the centring of the scale with the low-pass
    filter in every block over the window of its S1 and S2; S3
    over m₂(j₂, j₃) or m₁(j₃) and S4 over m₂(j₁, j₃) or m₂(j₂, j₃), with the larger width per
    block, as products of the windows of the arms and of the band map. Each factor equals its own
    window too: the band map over the window of S1 at j₃, each arm over its layer-2 mask with its
    width. Each denominator is the number of pixels of its window; a
    window with no pixel is that of a mean the plan leaves out (OP-3), as is one with a single
    pixel (M-COV, "The window")."""
    case = ALL[name]
    operator, _ = _operator(case)
    plan = _plan(operator)
    loop = plan.loop
    windows = _lowpass_windows(name)

    assert loop.moments_weights is not None
    np.testing.assert_array_equal(loop.moments_weights, windows["mean"])
    assert loop.moments_denominator == windows["mean"].sum()

    # Every ordered pair of S3 and S4 (cross_matrix).
    channels = [(c1, c2) for c1 in range(case.channels) for c2 in range(case.channels)]

    def shape_of(*scales: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(n for j in scales for n in plan.orientations_at(j))

    first = {f.scale: f for f in loop.first_layer}
    for j, expected in windows["S1"].items():
        if not expected.any():
            assert j in plan.empty_scales, f"S1 {j}"
            assert j not in first, f"S1 {j}"
            continue
        if expected.sum() == 1:
            assert ("S1", j) in plan.one_pixel, f"S1 {j}"
            assert j not in first, f"S1 {j}"
            continue
        scale = first[j]
        assert scale.weights is not None
        np.testing.assert_array_equal(scale.weights, expected, f"S1 {j}")
        assert scale.denominator == expected.sum(), f"S1 {j}"
        if scale.centred:
            np.testing.assert_array_equal(scale.weights, windows["centre"], "centre")

    for second in loop.second_layer:
        j3 = second.j3
        assert second.windows is not None
        assert second.band_window is not None
        heads = lexicographic(tuple(j + 1 for j in j3))
        arm = {j2: second.windows[i] for j2, i in zip(second.arms, second.arm_windows, strict=True)}
        band = second.windows[second.band_window]
        np.testing.assert_array_equal(band, windows["S1"][j3], f"band of {j3}")
        for j2 in heads:
            np.testing.assert_array_equal(arm[j2], windows["arms"][j2, j3], f"arm {j2} of {j3}")
        s3 = [windows["S3"][j2, j3] for j2 in heads]
        for j2, expected in zip(heads, s3, strict=True):
            found = arm[j2] * band
            np.testing.assert_array_equal(found, expected, f"S3 {j2, j3}")
            assert (j2, j3) in plan.empty_s3_pairs or expected.any(), f"S3 {j2, j3}"
        pairs = [(j1, j2) for j1 in heads for j2 in heads if all(np.less_equal(j1, j2))]
        s4 = [windows["S4"][j1, j2, j3] for j1, j2 in pairs]
        for (j1, j2), expected in zip(pairs, s4, strict=True):
            np.testing.assert_array_equal(arm[j1] * arm[j2], expected, f"S4 {j1, j2, j3}")
        # The denominators of the chunks, in the order of the buffer: per orientation shape, the
        # largest first, then per channel pair, the windows with two pixels or more; the order
        # c1 > c2 of S4 at j1 = j2 is not computed (maths.md M-CANON).
        shapes_3 = [shape_of(j2, j3) for j2 in heads]
        shapes_4 = [shape_of(j1, j2, j3) for j1, j2 in pairs]
        for found, kept, shapes, hermitian in (
            (second.s3_denominators, s3, shapes_3, [False] * len(s3)),
            (second.s4_denominators, s4, shapes_4, [j1 == j2 for j1, j2 in pairs]),
        ):
            expected_order: list[float] = []
            for shape in sorted(set(shapes), reverse=True):
                expected_order += [
                    float(w.sum())
                    for c1, c2 in channels
                    for w, s, same in zip(kept, shapes, hermitian, strict=True)
                    if s == shape and w.sum() > 1 and not (same and c1 > c2)
                ]
            np.testing.assert_array_equal(found, expected_order)


# ---------------------------------------------------------------------- statistics


@pytest.mark.parametrize("name", list(ALL))
def test_the_statistics_equal_the_oracle(name: str) -> None:
    """Every family, ``mean``, ``var`` and S1 to S4 in STL's full grids, equals
    ``spec_apply_tensor_prod(..., mask=...)`` in float64, with the same ``standardize``, cross
    terms and ``norm``; with ``standardize``, the moments it removes
    too. The missing pixels hold NaN in both inputs. Where a mean has no valid pixel, both are
    NaN (M-MEAN, OP-3), and its normalisation too."""
    case = ALL[name]
    operator, data = _operator(case)
    stats = operator.apply(data, norm=case.norm)
    cross = np.ones((case.channels, case.channels), dtype=bool)
    expected = spec.spec_apply_tensor_prod(
        _field(case),
        case.blocks,
        list(case.pbc),
        list(case.J),
        list(case.L),
        mask=case.mask,
        norm=case.norm,
        standardize=case.standardize,
        cross_matrix=cross,
    )
    # The mean against the size of the field, √var: standardised, it is 0 to rounding, and a
    # tolerance relative to its own size would compare two roundings.
    spread = float(np.sqrt(np.max(np.abs(expected["var"]))))
    for family in FAMILIES:
        scale = spread if family == "mean" else None
        _close(_numpy(stats.full_grid(family)), expected[family], family, scale)
    if case.standardize:
        assert stats._standardization is not None
        for key, removed in zip(
            ("mean_pre_std", "std_pre_std"), stats._standardization, strict=True
        ):
            _close(_numpy(removed), expected[key], key)


@WINDOWS_GROUP
@pytest.mark.parametrize("name", list(EMPTY_CASES))
def test_the_means_with_no_pixel_are_those_of_the_oracle(name: str) -> None:
    """The means the plan leaves out are exactly those whose oracle window has no pixel (M-MEAN,
    OP-3; M-MASK-TENSORPROD, "Empty windows"): the scales of S1 and S2, the pairs of S3 and the
    triples of S4. The operator warns once, naming each of them, and its vector, which leaves
    them out, is finite and equals the oracle's flattened vector (M-CANON); the full grids, NaN
    there, are compared with the oracle by ``test_the_statistics_equal_the_oracle``. Likewise
    the means over a single pixel, listed apart (M-COV, "The window")."""
    case = EMPTY_CASES[name]
    operator, data, caught = _built(case)
    plan = _plan(operator)
    windows = _lowpass_windows(name)
    empty = {
        family: {key for key, w in windows[family].items() if not w.any()}
        for family in ("S1", "S3", "S4")
    }
    assert set(plan.empty_scales) == empty["S1"]
    assert set(plan.empty_s3_pairs) == empty["S3"]
    assert set(plan.empty_s4_triples) == empty["S4"]
    one_pixel = {
        (family, *((key,) if family == "S1" else key))
        for family in ("S1", "S3", "S4")
        for key, w in windows[family].items()
        if w.sum() == 1
    }
    assert set(plan.one_pixel) == one_pixel
    found = [message for message in caught if "have no pixel left" in message]
    labels = [
        *(f"S1 and S2 (j={j})" for j in plan.empty_scales),
        *(f"S3 (j2={j2}, j3={j3})" for j2, j3 in plan.empty_s3_pairs),
        *(f"S4 (j1={j1}, j2={j2}, j3={j3})" for j1, j2, j3 in plan.empty_s4_triples),
    ]
    assert len(found) == 1
    assert found[0].startswith(f"{len(labels)} mean(s) have no pixel left")
    assert all(label in found[0] for label in labels)
    expected = spec.spec_apply_tensor_prod(
        _field(case),
        case.blocks,
        list(case.pbc),
        list(case.J),
        list(case.L),
        mask=case.mask,
        norm=case.norm,
        standardize=case.standardize,
        cross_matrix=np.ones((case.channels, case.channels), dtype=bool),
        flatten=True,
    )
    actual = _numpy(operator.apply(data, norm=case.norm).to_vector())
    assert np.isfinite(actual).all()
    _close(actual, np.asarray(expected["vector"]).reshape(actual.shape), "the vector")


# ---------------------------------------------------------------------- what the cases reach


def _order_matters(case: Case, oracle: dict[str, Any]) -> bool:
    """Whether some layer-2 mask of ``case`` changes when, after m₁(j2), every downsampling of
    the arm is taken before the convolutions, block after block, instead of the order of the
    entry (each block's downsamplings, then its convolution): read from the oracle's steps."""
    for (j2, j3), expected in oracle["layer2"].items():
        nu = oracle["layer1"][j2]
        for a in range(len(case.blocks)):
            for _ in range(j3[a] - j2[a]):
                nu = spec.spec_mask_down_tensor_prod(nu, case.blocks, a, case.pbc)[0]
        for a in range(len(case.blocks)):
            nu = spec.spec_mask_conv_tensor_prod(nu, case.blocks, a, case.pbc)
        if not np.array_equal(nu, expected):
            return True
    return False


def _varies(case: Case, a: int) -> bool:
    """Whether the mask of ``case`` varies along block ``a``."""
    first = sum(case.blocks[:a])
    axes = tuple(range(first, first + case.blocks[a]))
    return bool((case.grid.any(axis=axes) != case.grid.all(axis=axes)).any())


@WINDOWS_GROUP
def test_the_cases_reach_what_a_kind_mask_would_not() -> None:
    """A guard of the configurations, which reads the oracle only and nothing of ESTEL. It checks
    that the cases above reach, each in at least one case: a mask with the low-pass filter in
    every block whose field at the level of the low-pass filters, m⁽ᴶ⁻¹⁾, has an invalid pixel;
    an open 2D block where the widths of M-CROP of the two pairs (j₁, j₃) and (j₂, j₃) of some
    S4 differ along that block, the window of that S4 holding a pixel (it needs J ≥ 3 on that
    block: 3 pixels when j₃ - j₂ ≤ 1, 2 otherwise); a periodic 2D block whose hole has a
    pixel on its first and on its last row; a first downsampling of the 2D block with a
    fraction f, 0.33 < f ≤ 0.5, at some pixel; a mask that varies along a 1D block and along the
    2D block, periodic and open; a mask that varies along a 1D block only; a mask that varies
    along the second block, not along the first; means with no pixel, the centred scale among
    them (the window of X at the levels J_a - 1, M-LOWPASS, "Windows"), with every family keeping
    some, among the windows the statistics have; and a layer-2 mask that the order of the steps
    of the entry decides (M-MASK-TENSORPROD, "Order": Δ_a and T_b do not commute)."""
    reached: dict[str, list[str]] = {
        key: []
        for key in (
            "survives", "borders", "edge", "fraction", "varies periodic", "varies open",
            "1D only", "second block", "empty", "order",
        )
    }  # fmt: skip
    for name, case in ALL.items():
        m = case.blocks.index(2)
        first = sum(case.blocks[:m])
        others = tuple(i for i in range(case.grid.ndim) if not first <= i < first + 2)
        hole = np.asarray(case.grid.any(axis=others))  # the 2D pixels missing somewhere
        oracle = _oracle_masks(case)
        # The windows the statistics have, at the low-pass scales too (M-LOWPASS, "Windows").
        windows = _lowpass_windows(name)
        # Since LF6 the low-pass filter of a block smooths at its level J_a - 1 (M-LOWPASS).
        if oracle["field"][tuple(j - 1 for j in case.J)].any():
            reached["survives"].append(name)
        # The widths of M-CROP, of the pairs of the wavelet scales alone.
        _, widths = crop_widths_tensor_prod(
            case.grid.shape, case.blocks, case.J, case.L, case.pbc, oracle["lowpass"]
        )
        for j1, j2, j3 in windows["S4"]:
            if (j1, j3) not in widths or (j2, j3) not in widths:
                continue
            one, two = widths[j1, j3], widths[j2, j3]
            if not case.pbc[m] and one[m] != two[m] and windows["S4"][j1, j2, j3].any():
                reached["borders"].append(name)
                break
        if case.pbc[m] and hole[0].any() and hole[-1].any():
            reached["edge"].append(name)
        _, fraction = spec.spec_mask_down_tensor_prod(case.grid.copy(), case.blocks, m, case.pbc)
        if ((fraction > 0.33) & (fraction <= 0.5)).any():
            reached["fraction"].append(name)
        varying = [_varies(case, a) for a in range(len(case.blocks))]
        if all(varying):
            reached["varies periodic" if all(case.pbc) else "varies open"].append(name)
        if not varying[m] and any(varying):
            reached["1D only"].append(name)
        if not varying[0] and any(varying[1:]):
            reached["second block"].append(name)
        empty = {f: [w for w in windows[f].values() if not w.any()] for f in ("S1", "S3", "S4")}
        centred = "centre" in windows and not windows["centre"].any()
        if centred and all(0 < len(empty[f]) < len(windows[f]) for f in empty):
            reached["empty"].append(name)
        if _order_matters(case, oracle):
            reached["order"].append(name)
    assert all(reached.values()), reached
