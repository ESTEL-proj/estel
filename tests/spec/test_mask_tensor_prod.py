"""The oracle of missing data in tensor products, M-MASK-TENSORPROD (``docs/maths.md``; register
card LF8, task 2, issue #357), and its independent check.

The check has three parts, decided by the maintainer on 10 December 2026:

- **A. Cases derived by hand**, on a product of two 1D blocks of 8 pixels, J = (1, 1), periodic
  and not: the masks of the layers and one window as literal 0/1 arrays, the derivation from the
  entry in a comment; among them a mask that the order of the entry and the level-first order
  treat differently, and a tie f = τ_a, which is valid.
- **B. A direct transcription** of the entry in this file: the steps T_a and Δ_a, the reweighting
  and the convolutions written per output pixel, each output reading its pixels through a
  table of the padding rule, sharing nothing with the oracle but the values of the kernels, on a
  2D x 1D case whose mask varies in time: every mask and every window of
  ``spec_masks_tensor_prod``, and the means of one scale of each layer.
- **C. The cases the entry gives in closed form**: one block is the Cartesian oracle with the same
  mask (OP-82); a separable mask gives the union of the per-block masks, windows whose size is the
  product of the per-block counts, and values that do not depend on the order of the blocks.

Then the data of the entry (the two forms of ``mask``, the NaN of a single map, the refusals), a
mask with no missing pixel, an empty window, and the masks of the engine of 1.0.0 against the
oracle's for one block (issue #357, item 2). Comparisons of two float64 computations use
``[rounding.float64]`` of ``tests/tolerances.toml``, atol relative to the largest expected value.

A disagreement is a finding about the entry or the oracle: do not change the oracle or a test to
make them agree; report the case and the pixels on the issue.
"""

from __future__ import annotations

import functools
import itertools
import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data1D, Data2D
from estel._spec import cartesian
from estel._spec import tensor_prod as spec
from estel.scattering._plan import build_plan_single_domain
from tests._crop_tensor_prod import lowpass_windows_tensor_prod
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-MASK-TENSORPROD")
Bool = NDArray[np.bool_]
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")


def _close(actual: Any, expected: Any) -> None:
    """Equal to float64 rounding, ``[rounding.float64]`` of ``tests/tolerances.toml``, atol
    relative to the largest expected value; NaN at the same positions."""
    rtol, atol = ROUNDING["float64"]
    expected = np.asarray(expected)
    finite = np.abs(expected[~np.isnan(expected)])
    scale = float(finite.max()) if finite.size else 1.0
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * scale, equal_nan=True)


def _bool(rows: list[list[int]]) -> Bool:
    return np.array(rows, dtype=bool)


# ---------------------------------------------------------------------- A. cases derived by hand
#
# Two 1D blocks, axis 0 (block 0) and axis 1 (block 1), 8 pixels each; J = (1, 1) and the low-pass
# filter in both blocks, so J_all = {0, 1}², J_w = {(0, 0)}, one pair of S3. The 1D smoothing
# kernel (M-SMOOTH-1D) is s = [-0.0488, 0.0564, 0.4924, 0.4924, 0.0564, -0.0488] (rounded), and a
# downsampling step reads the pixels 2n - 2 … 2n + 3 (taps 0 … 5, OP-2):
# f[n] = Σ_m s[m] m[2n - 2 + m]. A single missing pixel gives f ≤ 0.4924 ≤ τ = 0.5 at every
# output: T_a removes it. Two adjacent missing pixels on taps (2, 3) give 0.985, on (1, 2) or
# (3, 4) 0.549: invalid. Three on taps (0, 1, 2) or (3, 4, 5) give 0.5 exactly: valid (OP-12).
# Δ_a marks invalid every output within 2 pixels of an invalid one along the block (E_a, K = 5).
#
# m⁽⁰⁾: two missing pixels, A = (2, 3) and B = (4, 4).
#
# - Layer 0: T_0 m⁽⁰⁾ and T_1 m⁽⁰⁾ see one missing pixel per line: m⁽¹'⁰⁾, m⁽⁰'¹⁾, m⁽¹'¹⁾ are
#   empty.
# - m₁(0, 0) = Δ_1 Δ_0 m⁽⁰⁾: the 5 x 5 boxes around A (rows 0-4, columns 1-5) and B (rows 2-6,
#   columns 2-6), inside the grid, so the padding plays no part.
# - m₁(1, 0) = Δ_1 T_0 m⁽⁰⁾ = Δ_1 of an empty mask: empty, 4 x 8. m₁(1, 1) = m⁽ᴶ⁾: empty, 4 x 4.
# - m₁(0, 1) = T_1 Δ_0 m⁽⁰⁾ (block 0 first, then block 1 at its low-pass scale): Δ_0 makes column 3
#   invalid on rows 0-4 and column 4 on rows 2-6. On rows 2, 3, 4 the columns 3 and 4 are both
#   invalid: output 1 reads them on taps (3, 4), 0.549; output 2 on taps (1, 2), 0.549: invalid.
#   Output 0 reads column 3 on tap 5 and output 3 column 4 on tap 0: valid. Rows 0, 1, 5, 6 hold
#   one missing pixel: valid. Columns 1 and 2 of rows 2-4 are invalid, whatever the padding
#   (output 0 reads columns -2 … 3, output 3 columns 4 … 9, valid in both paddings).
#   The level-first order, Δ_0 T_1 m⁽⁰⁾, gives an empty mask: T_1 sees one pixel per row.
# - m₂((0, 0), (0, 0)) = Δ_1 Δ_0 m₁(0, 0): the 9 x 9 boxes around A and B; that of B (rows 0-8,
#   columns 0-8) covers the grid, wrapped or clipped by the replicate padding: every pixel.
# - The window of S1 at (0, 1): m₁(0, 1), with β_0 = ⌈2⁰ · 2⌉ = 2 along block 0 (one convolution at
#   scale 0, level 0) without periodicity, 0 with it, and β_1 = 0 (low-pass block, OP-81).

HAND_MASK = np.zeros((8, 8), dtype=bool)
HAND_MASK[2, 3] = HAND_MASK[4, 4] = True
HAND_LAYER1_00 = _bool(
    [
        [0, 1, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ]
)
HAND_LAYER1_01 = _bool(
    [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 1, 1, 0],
        [0, 1, 1, 0],
        [0, 1, 1, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]
)
HAND_WINDOW_S1_01 = {
    False: np.array(
        [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 1],
            [1, 0, 0, 1],
            [1, 0, 0, 1],
            [1, 1, 1, 1],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.float64,
    ),
    True: np.array(
        [
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 0, 0, 1],
            [1, 0, 0, 1],
            [1, 0, 0, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
        ],
        dtype=np.float64,
    ),
}


@pytest.mark.parametrize("pbc", [False, True])
def test_hand_case_masks_follow_the_order_of_the_entry(pbc: bool) -> None:
    """Check A: the masks of every layer and the window of S1 at (0, 1), derived by hand in the
    comment above; m₁(0, 1) fails under the level-first order."""
    blocks, periodic = [1, 1], [pbc, pbc]
    out = spec.spec_masks_tensor_prod(HAND_MASK, blocks, periodic, [1, 1])
    empty = {shape: np.zeros(shape, dtype=bool) for shape in ((4, 8), (8, 4), (4, 4))}
    expected: dict[str, dict[Any, Bool]] = {
        "field": {
            (0, 0): HAND_MASK,
            (1, 0): empty[4, 8],
            (0, 1): empty[8, 4],
            (1, 1): empty[4, 4],
        },
        "layer1": {
            (0, 0): HAND_LAYER1_00,
            (1, 0): empty[4, 8],
            (0, 1): HAND_LAYER1_01,
            (1, 1): empty[4, 4],
        },
        "layer2": {((0, 0), (0, 0)): np.ones((8, 8), dtype=bool)},
    }
    for layer, masks in expected.items():
        assert set(out[layer]) == set(masks), layer
        for key, mask in masks.items():
            np.testing.assert_array_equal(out[layer][key], mask, f"{layer} {key}")
    np.testing.assert_array_equal(out["windows"]["S1"][0, 1], HAND_WINDOW_S1_01[pbc])
    # The level-first order, Δ_0 T_1 m⁽⁰⁾, gives another mask: this test fails under it.
    level_first = spec.spec_mask_conv_tensor_prod(
        spec.spec_mask_down_tensor_prod(HAND_MASK, blocks, 1, periodic)[0], blocks, 0, periodic
    )
    assert not level_first.any()


@pytest.mark.parametrize("pbc", [False, True])
def test_hand_case_a_tie_is_valid(pbc: bool) -> None:
    """Check A: m⁽⁰⁾ = p_1 on block 1, columns 2, 3, 4, given as a list. Along block 1, output 1
    reads them on taps (2, 3, 4), 1.041: invalid; output 2 on taps (0, 1, 2), 0.5 = τ exactly:
    valid (OP-12); outputs 0 and 3 read at most two of them on taps (4, 5) or (0), 0.0076 and
    -0.0488: valid, in both paddings. The reweighting there is 1/(1 - 0.5) = 2, and a constant
    field stays constant."""
    blocks, periodic = [1, 1], [pbc, pbc]
    mu_1 = np.zeros(8, dtype=bool)
    mu_1[2:5] = True
    invalid = spec.spec_read_mask_tensor_prod(np.zeros((1, 1, 8, 8)), blocks, [None, mu_1])
    assert invalid is not None
    np.testing.assert_array_equal(invalid, np.tile(mu_1, (8, 1)))
    down, fraction = spec.spec_mask_down_tensor_prod(invalid, blocks, 1, periodic)
    assert (fraction[:, 2] == 0.5).all()
    expected = np.tile(np.array([False, True, False, False]), (8, 1))
    np.testing.assert_array_equal(down, expected)
    masks = spec.spec_masks_tensor_prod(invalid, blocks, periodic, [1, 1])
    np.testing.assert_array_equal(masks["field"][0, 1], expected)
    constant, _ = spec.spec_downsample_masked_tensor_prod(
        np.ones((8, 8)), invalid, blocks, 1, periodic
    )
    _close(constant[:, [0, 2, 3]], np.ones((8, 3)))
    assert (constant[:, 1] == 0).all()


# ---------------------------------------------------------------------- B. a direct transcription
#
# The entry written again, per output pixel, on a 2D x 1D grid of 16 x 16 x 16: block 0 the axes
# (0, 1), periodic, four orientations, block 1 the axis 2, not periodic, two orientations. Nothing
# but the values of the kernels comes from the oracle. Each step reads, for every output n at
# once, the pixels the definition names (``_gather``, through the table ``_sources`` of the
# padding rule), and sums them with the kernel: the formula of each output. Every size is even, so
# a downsampling has N/2 outputs along each axis of its block.

B_BLOCKS = (2, 1)
B_AXES = ((0, 1), (2,))
B_SHAPE = (16, 16, 16)
B_J = (2, 2)
# The default orientations of each block, four in the 2D block and two in the 1D block, so that
# the four 2D wavelets are compared. Each of the two means tests takes about 0.1 s of CPU alone,
# first in its process, most of it the oracle's own call (issue #368).
B_L = (4, 2)
B_PBC = (True, False)
SMOOTHING = {2: cartesian.spec_smoothing_kernel_2d(), 1: cartesian.spec_smoothing_kernel_1d()}
WAVELETS = {2: cartesian.spec_wavelets_2d(B_L[0]), 1: cartesian.spec_wavelets_1d(B_L[1])}
THRESHOLD = {2: 0.33, 1: 0.5}  # τ_a, the entry's "Notation"
HALF = 2  # ⌊K/2⌋ with K = 5 (M-BORDER)
# Nine pixels scattered next to the large hole: a mask that is not a product of per-block masks.
B_SCATTERED = (
    (9, 2, 4), (9, 2, 5), (9, 3, 4), (9, 3, 5), (10, 2, 4), (10, 3, 3), (11, 2, 3), (11, 3, 4),
    (11, 4, 3),
)  # fmt: skip


def _b_mask() -> Bool:
    """The mask of check B, chosen so that the mistakes of the adversarial review of PR #360
    change what check B compares (each named):

    - a hole of 5 x 7 pixels over 5 frames, which survives two steps along each block: m⁽ᴶ⁾ is
      not empty, so the centring of the low-pass scale over its valid pixels and the window of
      its S1 and S2 are seen (E1, centring over every pixel); the field masks past one step
      depend on the order of the thresholds of the two blocks (E4);
    - a 2 x 2 hole on the wrapped edge of the periodic 2D block, rows 15 and 0: the circular
      padding of the mask's downsampling (E5);
    - a 2 x 2 hole that moves between frames 0 and 1, and nine scattered pixels beside the
      large hole: with 16 frames, the order of the second layer changes S3 and S4 at
      ((0, 0), (0, 1)) through its reweighting (E3).
    """
    mask = np.zeros(B_SHAPE, dtype=bool)
    mask[4:9, 2:9, 2:7] = True
    mask[[15, 0], 1:3, 12] = True
    mask[0:2, 3:5, 0] = True
    mask[2:4, 4:6, 1] = True
    for pixel in B_SCATTERED:
        mask[pixel] = True
    return mask


def _source(i: int, n: int, periodic: bool) -> int:
    """The pixel read at index i of an axis of n pixels: circular, or replicate (M-CONV)."""
    return i % n if periodic else min(max(i, 0), n - 1)


@functools.cache
def _sources(n: int, periodic: bool, first: int, stop: int) -> NDArray[np.int64]:
    """``_source(i + k, n, periodic)`` for every i of the axis (rows) and k in [first, stop)
    (columns): the padding rule, tabulated once per axis length."""
    table = [[_source(i + k, n, periodic) for k in range(first, stop)] for i in range(n)]
    return np.array(table)


def _gather(g: NDArray[Any], step: int, a: int, offsets: range) -> NDArray[Any]:
    """For every output n, the pixels of g at step · n + offset along each axis of block a, at n
    along the other axes: ``(*leading, *output shape, *offsets per axis of a)``, each output's
    pixels read through the padding table of its axis."""
    spatial = g.shape[-3:]
    axes = B_AXES[a]
    n_dims = 3 + len(axes)
    index: list[Any] = []
    for axis, size in enumerate(spatial):
        shape = [1] * n_dims
        shape[axis] = -1
        if axis in axes:
            # Row step · n of the table: the pixels output n reads along this axis.
            rows = slice(0, size // step * step, step)
            table = _sources(size, B_PBC[a], offsets.start, offsets.stop)[rows]
            shape[3 + axes.index(axis)] = len(offsets)
            index.append(table.reshape(shape))
        else:
            index.append(np.arange(size).reshape(shape))
    return g[(..., *index)]


def _down_b(g: NDArray[Any], a: int) -> NDArray[Any]:
    """D_a g: out[n] = Σ_m s[m] g[2n - 2 + m] along each axis of block a (M-DOWN)."""
    s = SMOOTHING[B_BLOCKS[a]]
    taps = tuple(range(-len(B_AXES[a]), 0))
    # Output n reads the input from 2n - 2 along each axis of block a.
    out: NDArray[Any] = (s * _gather(g, 2, a, range(-2, 4))).sum(axis=taps)
    return out


def _threshold_b(m: Bool, a: int) -> tuple[Bool, NDArray[np.float64]]:
    """T_a m = 1[f > τ_a] and f = D_a m."""
    f = _down_b(m.astype(np.float64), a)
    return f > THRESHOLD[B_BLOCKS[a]], f


def _box_b(m: Bool, a: int) -> Bool:
    """Δ_a m: invalid where the box E_a of K = 5 pixels along each axis of block a, centred on
    the output, holds an invalid pixel."""
    taps = tuple(range(-len(B_AXES[a]), 0))
    out: Bool = np.asarray(_gather(m, 1, a, range(-2, 3)).any(axis=taps))
    return out


def _step_b(y: NDArray[Any], m: Bool, a: int) -> tuple[NDArray[Any], Bool]:
    """y' = (1 - m') D_a((1 - m) y) / (1 - f), the reweighting 1/(1 - f) written per pixel."""
    m_out, f = _threshold_b(m, a)
    down = _down_b((1.0 - m) * y, a)
    reweight = np.zeros(m_out.shape)
    reweight[~m_out] = 1.0 / (1.0 - f[~m_out])  # 0 on m'
    return reweight * down, m_out


def _conv_b(y: NDArray[Any], a: int) -> NDArray[Any]:
    """ψ⁽ᵃ⁾_l ⋆_a y = Σ_k ψ_l[k] y[n + k - 2] along block a (M-CONV), a new orientation axis in
    front of the spatial axes."""
    psi = WAVELETS[B_BLOCKS[a]]  # (L, *taps)
    n_taps = len(B_AXES[a])
    taps = (tuple(range(-n_taps, 0)), tuple(range(1, 1 + n_taps)))
    g = _gather(y, 1, a, range(-2, 3))  # (*leading, *spatial, *taps)
    # Σ_k ψ_l[k] g[n, k] for every output n and every l: (*leading, *spatial, L).
    out: NDArray[Any] = np.moveaxis(np.tensordot(g, psi, axes=taps), -1, -4)
    return out


def _border_b(history: tuple[int, ...], level: int, periodic: bool) -> int:
    """β of M-BORDER: 0 without convolution or with periodicity; ⌈2^(j - d) · 2⌉ after one; after
    two, at j₂ then j₃, ⌈2^(j₃ - d) (⌈2^(j₂ - j₃) · 2⌉ + 2)⌉."""
    if periodic or not history:
        return 0
    if len(history) == 1:
        return math.ceil(2.0 ** (history[0] - level) * HALF)
    j2, j3 = history
    return math.ceil(2.0 ** (j3 - level) * (math.ceil(2.0 ** (j2 - j3) * HALF) + HALF))


def _crop_b(history: tuple[int, ...], level: int, periodic: bool) -> int:
    """β of M-CROP (``docs/maths.md`` §1.12, "Values") along a block of check B, at the level of
    the last scale of ``history``: 0 without convolution or with periodicity; along the open 1D
    block, 2 pixels after one convolution, and after two, at j₂ then j₃, 3 when j₃ = j₂ and 2
    otherwise. Never reduced (the reduction of OP-13 is removed)."""
    if periodic or not history:
        return 0
    if len(history) == 1:
        return 2
    return 3 if history[0] == history[1] else 2


def _window_b(m: Bool, borders: list[int], reduce: bool = True) -> NDArray[np.float64]:
    """C minus m, C each block without β_a pixels at both ends of its axes; with ``reduce``
    (M-BORDER), a border with 2β_a ≥ the smallest size of the block is reduced to
    ⌊(min - 1)/2⌋ (OP-13), and without it (M-CROP) such a border leaves no pixel."""
    reduced = []
    for a, beta in enumerate(borders):
        smallest = min(m.shape[axis] for axis in B_AXES[a])
        too_large = beta and 2 * beta >= smallest
        reduced.append((smallest - 1) // 2 if too_large and reduce else beta)
    inside = np.ones(m.shape, dtype=bool)
    for a in range(2):
        for axis in B_AXES[a]:
            shape = [1, 1, 1]
            shape[axis] = -1
            n = np.arange(m.shape[axis]).reshape(shape)
            inside &= (reduced[a] <= n) & (n < m.shape[axis] - reduced[a])
    out: NDArray[np.float64] = (inside & ~m).astype(np.float64)
    return out


Width = Callable[[tuple[int, ...], int, bool], int]


def _border1_b(j: tuple[int, ...], width: Width = _border_b) -> list[int]:
    return [width((j[a],) if j[a] < B_J[a] else (), j[a], B_PBC[a]) for a in range(2)]


def _border2_b(j2: tuple[int, ...], j3: tuple[int, ...], width: Width = _border_b) -> list[int]:
    return [width((j2[a], j3[a]), j3[a], B_PBC[a]) for a in range(2)]


def _transcribed_masks(m0: Bool, crop: bool = False) -> dict[str, Any]:
    """Every mask and window of the entry, by its formulas, every block having its low-pass
    filter here (16 and 8 are divisible by 2^J_a). The windows take the widths of M-BORDER with
    its reduction, those of ``spec_masks_tensor_prod``; with ``crop``, those of M-CROP
    (``_crop_b``), never reduced, those of the statistics since LF57."""
    memo: dict[Any, Bool] = {}
    width: Width = _crop_b if crop else _border_b

    def window(m: Bool, borders: list[int]) -> NDArray[np.float64]:
        return _window_b(m, borders, reduce=not crop)

    def t(m: Bool, a: int, times: int) -> Bool:
        for _ in range(times):
            key = ("T", a, m.shape, m.tobytes())
            if key not in memo:
                memo[key] = _threshold_b(m, a)[0]
            m = memo[key]
        return m

    def delta(m: Bool, a: int) -> Bool:
        key = ("Δ", a, m.shape, m.tobytes())
        if key not in memo:
            memo[key] = _box_b(m, a)
        return memo[key]

    every = list(itertools.product(range(B_J[0] + 1), range(B_J[1] + 1)))  # J_all
    wavelet = list(itertools.product(range(B_J[0]), range(B_J[1])))  # J_w
    pairs = [(j2, j3) for j3 in wavelet for j2 in wavelet if all(np.less_equal(j2, j3))]
    triples = [(j1, j2, j3) for j2, j3 in pairs for j1 in wavelet if all(np.less_equal(j1, j2))]
    field = {d: t(t(m0, 0, d[0]), 1, d[1]) for d in every}
    layer1 = {}
    for j in every:
        mu = m0
        for a in range(2):
            mu = t(mu, a, j[a])
            if j[a] < B_J[a]:
                mu = delta(mu, a)
        layer1[j] = mu
    layer2 = {}
    for j2, j3 in pairs:
        nu = layer1[j2]
        for a in range(2):
            nu = delta(t(nu, a, j3[a] - j2[a]), a)
        layer2[j2, j3] = nu
    first = {j: window(layer1[j], _border1_b(j, width)) for j in every}
    windows = {
        "mean": window(m0, [0, 0]),
        "centre": window(field[B_J], [0, 0]),
        "S1": first,
        "S2": first,
        "S3": {
            (j2, j3): window(
                layer2[j2, j3] | layer1[j3],
                list(np.maximum(_border2_b(j2, j3, width), _border1_b(j3, width))),
            )
            for j2, j3 in pairs
        },
        "S4": {
            (j1, j2, j3): window(
                layer2[j1, j3] | layer2[j2, j3],
                list(np.maximum(_border2_b(j1, j3, width), _border2_b(j2, j3, width))),
            )
            for j1, j2, j3 in triples
        },
    }
    return {"field": field, "layer1": layer1, "layer2": layer2, "windows": windows}


def _transcribed_field_reversed(m0: Bool, d: tuple[int, ...]) -> Bool:
    """m⁽ᵈ⁾ with the thresholds in the other order, block 1 first: T_0^(d_0) T_1^(d_1) m⁽⁰⁾, to
    show that the entry's order matters for check B's mask (E4)."""
    m = m0
    for a in (1, 0):
        for _ in range(d[a]):
            m = _threshold_b(m, a)[0]
    return m


def test_transcription_gives_every_mask_and_window() -> None:
    """Check B: every mask of the three layers and the window of every mean of
    ``spec_masks_tensor_prod`` equal the transcription, exactly, on a mask that varies in time.
    Some windows of the second layer are empty there."""
    mask = _b_mask()
    expected = _transcribed_masks(mask)
    out = spec.spec_masks_tensor_prod(mask, B_BLOCKS, B_PBC, B_J)
    for layer in ("field", "layer1", "layer2"):
        assert set(out[layer]) == set(expected[layer]), layer
        for key, value in expected[layer].items():
            np.testing.assert_array_equal(out[layer][key], value, f"{layer} {key}")
    windows = out["windows"]
    assert set(windows) == set(expected["windows"])
    for name in ("mean", "centre"):
        np.testing.assert_array_equal(windows[name], expected["windows"][name], name)
    for name in ("S1", "S2", "S3", "S4"):
        assert set(windows[name]) == set(expected["windows"][name]), name
        for key, value in expected["windows"][name].items():
            np.testing.assert_array_equal(windows[name][key], value, f"{name} {key}")
    assert not expected["windows"]["S3"][(0, 0), (1, 1)].any()  # an empty window
    assert expected["windows"]["S3"][(0, 0), (0, 0)].any()
    # The mask reaches what it is chosen for (E1, E4): m⁽ᴶ⁾ is not empty, and with the
    # thresholds of the two blocks in the other order some field mask differs.
    assert expected["field"][B_J].any()
    reversed_order = {
        d: _transcribed_field_reversed(mask, d) for d in expected["field"] if min(d) > 0
    }
    assert any(not np.array_equal(m, expected["field"][d]) for d, m in reversed_order.items())


def _transcribed_first_layer(
    x: NDArray[Any], m0: Bool, j: tuple[int, ...]
) -> tuple[NDArray[Any], Bool]:
    """W_j x and m₁(j) in the order of the entry: block 0, its downsamplings then its convolution
    and Δ_0, then block 1 with the mask so carried; the low-pass scale of a block has no
    convolution (an orientation axis of size 1, Δ the identity)."""
    y, m = x, m0
    for a in range(2):
        for _ in range(j[a]):
            y, m = _step_b(y, m, a)
        if j[a] < B_J[a]:
            y, m = _conv_b(y, a), _box_b(m, a)
        else:
            y = y[..., None, :, :, :]
    return y, m


def _transcribed_second_layer(
    u: NDArray[Any], m: Bool, j2: tuple[int, ...], j3: tuple[int, ...]
) -> NDArray[Any]:
    """W_{j₃} D_{j₂→j₃} u from u = U_{j₂} x and m₁(j₂): along each block in turn, its
    j₃,ₐ - j₂,ₐ downsamplings, then its convolution and Δ_a."""
    y = u
    for a in range(2):
        for _ in range(j3[a] - j2[a]):
            y, m = _step_b(y, m, a)
        y, m = _conv_b(y, a), _box_b(m, a)
    return y


def _mean_b(y: NDArray[Any], window: NDArray[np.float64]) -> Any:
    count = window.sum()
    return np.nan if count == 0 else (y * window).sum(axis=(-3, -2, -1)) / count


def _centred_b(y: NDArray[Any], window: NDArray[np.float64]) -> NDArray[Any]:
    """y - ⟨y⟩_w, so that the mean of a product of two such maps over w is their covariance as
    defined, ⟨(a - ⟨a⟩)(b - ⟨b⟩)*⟩ (M-COV); the oracle subtracts the product of the means."""
    found: NDArray[Any] = y - _mean_b(y, window)[..., None, None, None]
    return found


def _s4_covariance_b(left: NDArray[Any], right: NDArray[Any], window: NDArray[np.float64]) -> Any:
    """The covariance of left[l₁, l₃] and right[l₂, l₃] over w, of two arms, ``left`` ``(l1_0,
    l1_1, l3_0, l3_1, *spatial)`` and ``right`` ``(l2_0, l2_1, l3_0, l3_1, *spatial)``, for every
    l₁, l₂ and a shared l₃: ``(l1_0, l1_1, l2_0, l2_1, l3_0, l3_1)``, each map without its mean
    over w, the sum over the pixels n of left · conj(right) · w[n], divided by the count of w."""
    count = window.sum()
    if count == 0:
        return np.nan
    left, right = _centred_b(left, window), _centred_b(right, window)
    product = np.einsum("abcdxyz,efcdxyz->abefcd", left * window, np.conj(right), optimize=True)
    return product / count


@functools.cache
def _b_case() -> tuple[Bool, NDArray[Any], dict[str, Any], dict[str, Any]]:
    """Check B's mask, its data without their mean over the valid pixels (M-COV, "The data mean,
    first"), 0 at the missing ones (OP-27), the transcribed windows of the statistics, with the
    widths of M-CROP, and the oracle's statistics without standardisation or normalisation;
    computed once per process. The transcription is that of 1.0.0's low-pass filter (M-LP), so
    the statistics are those of the oracle's functions of 1.0.0, steps 1 to 4 of
    ``spec_apply_tensor_prod`` before LF6, which calls those of M-LOWPASS since."""
    mask = _b_mask()
    x = _b_field()
    windows = _transcribed_masks(mask, crop=True)["windows"]
    promoted, n_scales, n_orient, periodic = spec.spec_data_tensor_prod(
        x, list(B_BLOCKS), list(B_PBC), list(B_J), list(B_L), mask=mask
    )
    invalid = spec.spec_read_mask_tensor_prod(promoted, list(B_BLOCKS), mask)
    assert invalid is not None
    flags = spec.spec_lowpass_tensor_prod(list(B_BLOCKS), promoted.shape[2:], n_scales)
    out = spec.spec_statistics_centred_tensor_prod(
        np.where(invalid, 0.0, promoted),
        list(B_BLOCKS),
        n_scales,
        n_orient,
        periodic,
        flags,
        invalid,
        None,
        False,
    )
    return mask, (1.0 - mask) * (x - x[~mask].mean()), windows, out


def _b_field() -> NDArray[np.float64]:
    """Check B's field, before its mean is removed."""
    x: NDArray[np.float64] = np.random.default_rng(31).standard_normal(B_SHAPE)
    return x


@functools.cache
def _b_first(j: tuple[int, ...]) -> tuple[NDArray[Any], Bool]:
    """The transcribed W_j x and m₁(j) of check B's case; computed once per process."""
    mask, kept, _, _ = _b_case()
    return _transcribed_first_layer(kept, mask, j)


def test_transcription_gives_the_means_of_the_first_layer() -> None:
    """Check B: ``mean`` and ``var`` (layer 0); S1 and S2 at the scales (0, 0), (1, 0), (0, 1)
    and (1, 1), where a convolution along block 0 comes before the reweighted downsamplings along
    block 1, and at the scale with the low-pass filter in every block, centred over the valid
    pixels of a non-empty m⁽ᴶ⁾ (layer 1), of ``spec_apply_tensor_prod`` without standardisation or
    normalisation, equal the transcription to rounding; ``var`` and S2 are variances (M-COV)."""
    _, kept, windows, out = _b_case()
    _close(out["mean"][0, 0], _mean_b(_b_field(), windows["mean"]))
    _close(out["var"][0, 0], _mean_b(kept**2, windows["mean"]))

    for j in ((0, 0), (0, 1), (1, 0), (1, 1)):
        w = _b_first(j)[0]  # (L0, L1, *spatial)
        assert windows["S1"][j].any(), j
        _close(out["S1"][(0, 0, 0, *j)], _mean_b(np.abs(w), windows["S1"][j]))
        centred = _centred_b(w, windows["S1"][j])
        _close(out["S2"][(0, 0, 0, *j)], _mean_b(np.abs(centred) ** 2, windows["S1"][j]))

    low = _b_first(B_J)[0][0, 0]  # X at level J
    assert windows["centre"].any()
    assert not windows["centre"].all()  # m⁽ᴶ⁾ is not empty (E1)
    centred = low - _mean_b(low, windows["centre"])
    _close(out["S1"][(0, 0, 0, *B_J, 0, 0)], _mean_b(np.abs(centred), windows["S1"][B_J]))
    _close(out["S2"][(0, 0, 0, *B_J, 0, 0)], _mean_b(np.abs(centred) ** 2, windows["S1"][B_J]))


def test_transcription_gives_the_means_of_the_second_layer() -> None:
    """Check B: S3 and S4 at ((0, 0), (0, 1)), with a downsampling along block 1 after the
    convolution along block 0, where the order of the second layer changes the values through the
    reweighting (E3); at ((0, 1), (0, 1)); and at ((0, 0), (1, 0)), with a downsampling along block
    0; S4 of two different arms; of ``spec_apply_tensor_prod`` without standardisation or
    normalisation, equal the covariances of the transcription (M-COV) to rounding, each over the
    window of its pair, with the widths of M-CROP. S3 at
    ((0, 0), (1, 1)), whose window is empty, is NaN."""
    _, _, windows, out = _b_case()
    first = {j: _b_first(j) for j in ((0, 0), (0, 1), (1, 0))}
    arms = {}  # (l2, l3, *spatial), 2 axes each
    for j2, j3 in (((0, 0), (0, 1)), ((0, 1), (0, 1)), ((0, 0), (1, 0))):
        w2, m2 = first[j2]
        v = arms[j2, j3] = _transcribed_second_layer(np.abs(w2), m2, j2, j3)
        window3 = windows["S3"][j2, j3]
        assert window3.any(), (j2, j3)
        band = _centred_b(first[j3][0], window3)
        s3 = _mean_b(_centred_b(v, window3) * np.conj(band)[None, None], window3)
        _close(out["S3"][(0, 0, 0, *j2, *j3)], s3)
        # S4 with j₁ = j₂: the arm of j₂ against itself.
        s4 = _s4_covariance_b(v, v, windows["S4"][j2, j2, j3])
        _close(out["S4"][(0, 0, 0, *j2, *j2, *j3)], s4)
    # S4 of two different arms, j₁ = (0, 0) and j₂ = (0, 1) at j₃ = (0, 1).
    j1, j2, j3 = (0, 0), (0, 1), (0, 1)
    left, right = arms[j1, j3], arms[j2, j3]
    s4 = _s4_covariance_b(left, right, windows["S4"][j1, j2, j3])
    assert windows["S4"][j1, j2, j3].any()
    _close(out["S4"][(0, 0, 0, *j1, *j2, *j3)], s4)
    assert np.isnan(out["S3"][0, 0, 0, 0, 0, 1, 1]).all()
    # The widths of M-CROP of the transcription are those the oracle computes on this grid.
    for j2, j3 in (((0, 0), (0, 0)), ((0, 0), (0, 1)), ((0, 1), (0, 1)), ((0, 0), (1, 1))):
        found = spec.spec_crop_width_tensor_prod(
            B_SHAPE, B_BLOCKS, list(zip(j2, j3, strict=True)), j3, B_L, B_PBC
        )
        assert found == _border2_b(j2, j3, _crop_b), (j2, j3)


# ---------------------------------------------------------------------- C. closed forms


def _masks_cartesian(mu: Bool, ndim: int, pbc: bool, levels: int) -> dict[str, Any]:
    """The masks of M-MASK and M-DOWN-MASK on one Cartesian block, from the functions of the
    Cartesian oracle: the field at the levels 0 … ``levels`` - 1, layer 1 at those scales, and
    layer 2 of their pairs j₂ ≤ j₃."""

    def down(m: Bool) -> Bool:
        return cartesian.spec_downsample_masked(np.zeros(m.shape), m, ndim, pbc)[1]

    def conv(m: Bool) -> Bool:
        out = cartesian.spec_mask_conv(m, ndim, pbc)
        assert out is not None
        return out

    field = [mu]
    for _ in range(1, levels):
        field.append(down(field[-1]))
    layer1 = {j: conv(field[j]) for j in range(levels)}
    layer2 = {}
    for j2 in range(levels):
        m = layer1[j2]
        for j3 in range(j2, levels):
            if j3 > j2:
                m = down(m)
            layer2[j2, j3] = conv(m)
    return {"field": field, "layer1": layer1, "layer2": layer2}


ONE_BLOCK = [
    pytest.param(2, (16, 16), 2, 4, id="2d"),
    pytest.param(1, (32,), 3, 2, id="1d"),
]


def _one_block_mask(shape: tuple[int, ...]) -> Bool:
    """In 2D, a 2 x 2 hole, one pixel, and a hole of 2 rows by 3 columns on the taps (2, 3) x
    (0, 1, 2) of the output (5, 2) of a downsampling: 0.9848 x 0.5 = 0.4924 for the hole, and
    f = 0.4897 with the pixel (12, 2) on a negative tap of the same output; invalid with
    τ = 0.33 and valid with 0.5, so the 2D threshold is seen (E6 of the adversarial review). In
    1D, a run of three pixels, alone so that the larger of the two borders of S4
    changes its values without a mask (E2)."""
    mask = np.zeros(shape, dtype=bool)
    if len(shape) == 2:
        mask[5:7, 9:11] = True
        mask[12, 2] = True
        mask[10:12, 2:5] = True
    else:
        mask[9:12] = True
    return mask


OPEN_AND_PERIODIC = [False, True]
"""``pbc`` of the comparisons of one block with its Cartesian geometry."""


@pytest.mark.maths("M-MASK-TENSORPROD", "M-MASK", "M-DOWN-MASK")
@pytest.mark.parametrize("pbc", OPEN_AND_PERIODIC)
@pytest.mark.parametrize(("ndim", "shape", "J", "L"), ONE_BLOCK)
def test_one_block_equals_the_cartesian_oracle_with_its_mask(
    ndim: int,
    shape: tuple[int, ...],
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    pbc: bool,
) -> None:
    """Check C: a tensor product of one block with a mask is its Cartesian geometry with that mask
    (OP-82): the masks of the layers, by the functions of the Cartesian oracle (the entry: "For
    B = 1 these are the layers of M-MASK"), at the wavelet scales (``flags=[False]``), and the
    statistics of ``cartesian.spec_apply``, the low-pass scale of M-LOWPASS included (M-LP). On
    the open 1D block two means have one pixel, left out by both (M-COV, "The window")."""
    mask = _one_block_mask(shape)
    out = spec.spec_masks_tensor_prod(mask, [ndim], [pbc], [J], flags=[False])
    expected = _masks_cartesian(mask, ndim, pbc, J)
    assert set(out["field"]) == {(d,) for d in range(J)}
    for d in range(J):
        np.testing.assert_array_equal(out["field"][(d,)], expected["field"][d])
        np.testing.assert_array_equal(out["layer1"][(d,)], expected["layer1"][d])
    assert set(out["layer2"]) == {((j2,), (j3,)) for j2, j3 in expected["layer2"]}
    for (j2, j3), m in expected["layer2"].items():
        np.testing.assert_array_equal(out["layer2"][(j2,), (j3,)], m)

    field = np.random.default_rng(14).standard_normal((2, *shape))
    tensor = spec.spec_apply_tensor_prod(field, [ndim], [pbc], [J], [L], mask=mask)
    flat = cartesian.spec_apply(field, ndim, pbc, mask, J, L)
    for family in FAMILIES:
        _close(tensor[family], flat[family])


SEPARABLE_SHAPE = (16, 16, 8)
SEPARABLE_J = (2, 2)


def _separable_masks(n_times: int = 8) -> list[Bool]:
    """p_0 on the 2D block, 16 x 16, a 2 x 2 hole and one pixel; p_1 on the 1D block, one
    frame."""
    mu_0 = np.zeros((16, 16), dtype=bool)
    mu_0[5:7, 9:11] = True
    mu_0[12, 2] = True
    mu_1 = np.zeros(n_times, dtype=bool)
    mu_1[1] = True
    return [mu_0, mu_1]


def _block_window(m: Bool, beta: int) -> NDArray[np.float64]:
    """C_a minus m_a on one block, the crop of M-BORDER with its reduction (OP-13)."""
    if beta and 2 * beta >= min(m.shape):
        beta = (min(m.shape) - 1) // 2
    inside = np.zeros(m.shape, dtype=bool)
    inside[tuple(slice(beta, n - beta) for n in m.shape)] = True
    return (inside & ~m).astype(np.float64)


@pytest.mark.parametrize("pbc", [(False, False), (True, False), (False, True)])
def test_separable_mask_gives_the_union_of_the_block_masks(pbc: tuple[bool, bool]) -> None:
    """Check C ("Separable masks"): with m⁽⁰⁾ the union of p_0 on the 2D block and p_1 on the 1D
    block, every mask is the union of the masks of p_a on block a by the Cartesian oracle, each
    constant along the other block, and every window is the product of the per-block windows,
    its size the product of the per-block counts."""
    mu = _separable_masks()
    blocks, n_axes = [2, 1], (2, 1)
    invalid = spec.spec_read_mask_tensor_prod(np.zeros((1, 1, *SEPARABLE_SHAPE)), blocks, mu)
    assert invalid is not None
    out = spec.spec_masks_tensor_prod(invalid, blocks, list(pbc), list(SEPARABLE_J))
    per_block = [_masks_cartesian(mu[a], n_axes[a], pbc[a], SEPARABLE_J[a] + 1) for a in range(2)]

    def union(first: Bool, second: Bool) -> Bool:
        out: Bool = first[:, :, None] | second[None, None, :]
        return out

    def outer(first: NDArray[Any], second: NDArray[Any]) -> NDArray[Any]:
        out: NDArray[Any] = first[:, :, None] * second[None, None, :]
        return out

    def block1(a: int, j: int) -> Bool:  # layer 1 of block a, or its low-pass field
        out: Bool = per_block[a]["layer1" if j < SEPARABLE_J[a] else "field"][j]
        return out

    def beta1(a: int, j: int) -> int:
        history = (j,) if j < SEPARABLE_J[a] else ()
        return cartesian.spec_border_cartesian(history, j, pbc[a])

    def beta2(a: int, j2: int, j3: int) -> int:
        return cartesian.spec_border_cartesian((j2, j3), j3, pbc[a])

    for d, m in out["field"].items():
        np.testing.assert_array_equal(
            m, union(per_block[0]["field"][d[0]], per_block[1]["field"][d[1]]), str(d)
        )
    windows = out["windows"]
    for j, m in out["layer1"].items():
        np.testing.assert_array_equal(m, union(block1(0, j[0]), block1(1, j[1])), str(j))
        parts = [_block_window(block1(a, j[a]), beta1(a, j[a])) for a in range(2)]
        np.testing.assert_array_equal(windows["S1"][j], outer(*parts), str(j))
        assert windows["S1"][j].sum() == parts[0].sum() * parts[1].sum()
    for (j2, j3), m in out["layer2"].items():
        parts2 = [per_block[a]["layer2"][j2[a], j3[a]] for a in range(2)]
        np.testing.assert_array_equal(m, union(*parts2), str((j2, j3)))
        parts = [
            _block_window(
                parts2[a] | per_block[a]["layer1"][j3[a]],
                max(beta2(a, j2[a], j3[a]), beta1(a, j3[a])),
            )
            for a in range(2)
        ]
        np.testing.assert_array_equal(windows["S3"][j2, j3], outer(*parts), str((j2, j3)))
        assert windows["S3"][j2, j3].sum() == parts[0].sum() * parts[1].sum()
    for j1, j2, j3 in windows["S4"]:
        parts = [
            _block_window(
                per_block[a]["layer2"][j1[a], j3[a]] | per_block[a]["layer2"][j2[a], j3[a]],
                max(beta2(a, j1[a], j3[a]), beta2(a, j2[a], j3[a])),
            )
            for a in range(2)
        ]
        np.testing.assert_array_equal(windows["S4"][j1, j2, j3], outer(*parts))
        assert windows["S4"][j1, j2, j3].sum() == parts[0].sum() * parts[1].sum()
    np.testing.assert_array_equal(windows["mean"], outer(*(1.0 - m for m in mu)))
    lowpass = [per_block[a]["field"][SEPARABLE_J[a]] for a in range(2)]
    np.testing.assert_array_equal(windows["centre"], outer(*(1.0 - m for m in lowpass)))


def _exchange(stats: dict[str, Any]) -> dict[str, Any]:
    """The statistics of two blocks with the blocks exchanged: in each group of axes of S1 to
    S4 (one axis per block), the two axes swapped."""
    out = {"mean": stats["mean"], "var": stats["var"]}
    for family in ("S1", "S2", "S3", "S4"):
        x = stats[family]
        order = [0, 1, 2]
        for start in range(3, x.ndim, 2):
            order += [start + 1, start]
        out[family] = np.transpose(x, order)
    return out


@pytest.mark.parametrize(
    ("n_times", "in_time", "pbc"),
    [
        # 8 pixels in the open 1D block: with 4, the crop of M-CROP (3 pixels for S3 and S4 at
        # level 0) leaves no pixel to S3 and S4.
        pytest.param(8, False, (True, False), id="space"),
        pytest.param(16, True, (False, True), id="space-time"),
    ],
)
def test_exchanging_the_blocks_of_a_separable_mask_changes_no_value(
    n_times: int, in_time: bool, pbc: tuple[bool, bool]
) -> None:
    """Check C ("Separable masks"): the order of the blocks changes no value. ``[2D, 1D]`` on a
    field and ``[1D, 2D]`` on the same field with its axes moved, data and mask together, give
    the same statistics to rounding, the axes of each group exchanged; with a mask on the 2D
    block only (``"space"``) and on both blocks, one missing frame of 16 (``"space-time"``), S3
    and S4 having values in both. This compares the oracle with itself: it shows that the order of
    the blocks does not matter for a separable mask, not that the values are right; a mistake
    symmetric in the blocks passes it, and checks A and B are there for those (E7 of the
    adversarial review)."""
    mu_0, mu_1 = _separable_masks(n_times)
    mask = [mu_0, mu_1 if in_time else None]
    field = np.random.default_rng(15).standard_normal((16, 16, n_times))
    J = [2, 1]  # noqa: N806
    # Without standardisation: the mean of a standardised field is 0 to rounding, and the atol of
    # [rounding.float64] is relative to the largest expected value.
    options: dict[str, Any] = {"norm": "none", "standardize": False}
    first = spec.spec_apply_tensor_prod(field, [2, 1], list(pbc), J, mask=mask, **options)
    second = spec.spec_apply_tensor_prod(
        np.moveaxis(field, 2, 0), [1, 2], list(pbc[::-1]), J[::-1], mask=mask[::-1], **options
    )
    assert np.isfinite(first["S2"]).any()
    assert np.isfinite(first["S3"]).any()
    assert np.isfinite(first["S4"]).any()
    exchanged = _exchange(second)
    for family in FAMILIES:
        _close(first[family], exchanged[family])


# ---------------------------------------------------------------------- the two paths of the masks

PATHS = [
    # Two 1D blocks, the first without a low-pass filter (12 is not divisible by 2^3): mixed
    # scales pair the wavelets of block 0 with the low-pass filter of block 1, and the second
    # layer downsamples along both blocks. The order changes masks of both layers.
    pytest.param(
        [1, 1],
        (12, 16),
        [3, 2],
        (False, True),
        (1, 2, 2, 2, 2),
        ("layer1", "layer2"),
        id="1d-1d-no-lowpass-in-0",
    ),
    # 1D first, then 2D: another block order, periodic along block 0 only.
    pytest.param(
        [1, 2], (8, 16, 16), [1, 2], (True, False), (4, 6, 1, 1, 3), ("layer1",), id="1d-2d"
    ),
    # Check B's geometry with 16 frames, every block non-periodic: one mask whose order changes
    # layer 1, one whose order changes layer 2 (no chain found changes both, and their union
    # changes layer 1 only).
    pytest.param(
        [2, 1],
        (16, 16, 16),
        [2, 2],
        (False, False),
        (4, 4, 1, 2, 3),
        ("layer1",),
        id="2d-1d-layer1",
    ),
    pytest.param(
        [2, 1],
        (16, 16, 16),
        [2, 2],
        (False, False),
        (2, 5, 3, 1, 3),
        ("layer2",),
        id="2d-1d-layer2",
    ),
    # Three blocks, every block with its low-pass filter, a second-layer downsampling along
    # block 2.
    pytest.param(
        [1, 1, 1],
        (16, 16, 16),
        [1, 1, 2],
        (True, False, True),
        (4, 1, 1, 2, 2),
        ("layer1",),
        id="1d-1d-1d",
    ),
]


def _chain_mask(
    shape: tuple[int, ...], blocks: list[int], chain: tuple[int, int, int, int, int]
) -> Bool:
    """``count`` cubes of ``side`` pixels per axis, the k-th starting at ``base + k * step0`` along
    the axes of block 0 and ``base + k * step1`` along the others: a hole that moves along every
    block, so that a convolution along one block merges what a downsampling along another
    thresholds (the pattern of check A)."""
    base, step0, step1, side, count = chain
    mask = np.zeros(shape, dtype=bool)
    for k in range(count):
        start = [base + k * (step0 if axis < blocks[0] else step1) for axis in range(len(shape))]
        mask[tuple(slice(s % n, s % n + side) for s, n in zip(start, shape, strict=True))] = True
    return mask


def _level_first_masks(
    mask: Bool,
    masks: dict[str, Any],
    blocks: list[int],
    J: list[int],  # noqa: N803
    pbc: list[bool],
) -> dict[str, dict[Any, Bool]]:
    """The masks under the level-first order, every downsampling of a layer before its
    convolutions, with the oracle's steps T_a and Δ_a: layer 1 from m⁽⁰⁾, layer 2 from the
    entry's m₁(j₂), so that each layer's order is seen alone."""

    def down(m: Bool, a: int, times: int) -> Bool:
        for _ in range(times):
            m = spec.spec_mask_down_tensor_prod(m, blocks, a, pbc)[0]
        return m

    out: dict[str, dict[Any, Bool]] = {"layer1": {}, "layer2": {}}
    for j in masks["layer1"]:
        m = mask
        for a in range(len(blocks)):
            m = down(m, a, j[a])
        for a in range(len(blocks)):
            if j[a] < J[a]:
                m = spec.spec_mask_conv_tensor_prod(m, blocks, a, pbc)
        out["layer1"][j] = m
    for j2, j3 in masks["layer2"]:
        m = masks["layer1"][j2]
        for a in range(len(blocks)):
            m = down(m, a, j3[a] - j2[a])
        for a in range(len(blocks)):
            m = spec.spec_mask_conv_tensor_prod(m, blocks, a, pbc)
        out["layer2"][j2, j3] = m
    return out


@pytest.mark.parametrize(("blocks", "shape", "J", "pbc", "chain", "differs"), PATHS)
def test_the_data_path_carries_the_masks_of_the_masks_function(
    blocks: list[int],
    shape: tuple[int, ...],
    J: list[int],  # noqa: N803
    pbc: tuple[bool, ...],
    chain: tuple[int, int, int, int, int],
    differs: tuple[str, ...],
) -> None:
    """The oracle computes the layer masks twice: along the data, in
    ``spec_first_layer_masked_tensor_prod`` and ``spec_second_layer_masked_tensor_prod``, which
    the statistics use, and in ``spec_masks_tensor_prod``, which the engine's pull requests
    compare with. For every scale j of J_all, m₁(j) of the first equals ``["layer1"][j]``, and for
    every pair (j₂, j₃) of S3, m₂(j₂, j₃) of the second, from |W_{j₂} x| and m₁(j₂), equals
    ``["layer2"][j2, j3]``, exactly. The cases reach a block without low-pass filter, mixed
    scales, the low-pass scale of every block, another block order, periodic and not, and three
    blocks. Their masks are holes that move along every block, chosen so that the level-first
    order changes some mask of the layers in ``differs``: a data path in that order would fail.
    Layer 2 is listed only where a mask was found for it: m₁(j₂) is already dilated, and the
    last Δ of the layer covers what a merge adds, so in 160 masks tried per case the order of
    layer 2 changed no mask of ``[1D, 2D]`` or of three blocks. The order of layer 2 can still
    change values through the reweighting maps: check B compares that on its 2D x 1D mask, where
    it changes S3 and S4 at ((0, 0), (0, 1)), and not on ``[1D, 2D]`` or three blocks."""
    mask = _chain_mask(shape, blocks, chain)
    x = np.random.default_rng(21).standard_normal((1, 1, *shape))
    lowpass = spec.spec_lowpass_tensor_prod(blocks, shape, J)
    sets = spec.spec_index_sets_tensor_prod(J, lowpass)
    L = [spec.ORIENTATIONS[n] for n in blocks]  # noqa: N806
    masks = spec.spec_masks_tensor_prod(mask, blocks, list(pbc), J)
    assert mask.any()
    assert set(masks["layer1"]) == set(sets["all"])
    assert set(masks["layer2"]) == set(sets["S3"])
    first = {}
    for j in sets["all"]:
        w, m1 = spec.spec_first_layer_masked_tensor_prod(x, mask, blocks, j, J, L, list(pbc))
        np.testing.assert_array_equal(m1, masks["layer1"][j], f"layer 1, j = {j}")
        first[j] = (w, m1)
    for j2, j3 in sets["S3"]:
        w2, m1 = first[j2]
        _, m2 = spec.spec_second_layer_masked_tensor_prod(
            np.abs(w2), m1, blocks, j2, j3, L, list(pbc)
        )
        np.testing.assert_array_equal(m2, masks["layer2"][j2, j3], f"layer 2, {(j2, j3)}")
    # The case reaches the order: under the level-first order some mask of these layers differs.
    level_first = _level_first_masks(mask, masks, blocks, J, list(pbc))
    for layer in differs:
        changed = [
            k for k, m in level_first[layer].items() if not np.array_equal(m, masks[layer][k])
        ]
        assert changed, layer


# ---------------------------------------------------------------------- data, path without mask

DATA_SHAPE = (8, 8, 8)


def _sparse_mask() -> Bool:
    mask = np.zeros(DATA_SHAPE, dtype=bool)
    mask[1, 6, 2] = mask[5, 2, 5] = True
    return mask


@pytest.mark.parametrize("pbc", [(True, True), (False, False)])
def test_a_mask_without_missing_pixel_gives_the_statistics_without_mask(
    pbc: tuple[bool, bool],
) -> None:
    """A mask with no missing pixel is a mask: it goes through the masked path, in the order of
    the entry, and gives the statistics of the path without mask to rounding, every family, the
    reference and the vector. Two orientations in the 2D block: the masks do not depend on them,
    and with the default four the canonical sets of the vector took 1.2 s of CPU."""
    field = np.random.default_rng(16).standard_normal((2, *DATA_SHAPE))
    options: dict[str, Any] = {
        "blocks": [2, 1], "pbc": list(pbc), "J": [2, 2], "L": [2, 2], "flatten": True,
    }  # fmt: skip
    plain = spec.spec_apply_tensor_prod(field, **options)
    masked = spec.spec_apply_tensor_prod(field, mask=np.zeros(DATA_SHAPE, dtype=bool), **options)
    for family in (*FAMILIES, "mean_pre_std", "std_pre_std", "vector"):
        _close(masked[family], plain[family])
    _close(masked["reference"]["sigma"], plain["reference"]["sigma"])


def test_the_two_forms_of_mask_give_the_same_statistics() -> None:
    """``mask`` as a list of per-block masks and as their union on the product grid give the same
    statistics."""
    mu = _separable_masks(4)
    field = np.random.default_rng(17).standard_normal((2, 16, 16, 4))
    union = mu[0][:, :, None] | mu[1][None, None, :]
    options: dict[str, Any] = {"blocks": [2, 1], "pbc": [False, True], "J": [2, 1]}
    listed = spec.spec_apply_tensor_prod(field, mask=[mu[0], mu[1]], **options)
    whole = spec.spec_apply_tensor_prod(field, mask=union, **options)
    half = spec.spec_apply_tensor_prod(field, mask=[None, mu[1]], **options)
    for family in FAMILIES:
        np.testing.assert_array_equal(listed[family], whole[family])
    assert not np.array_equal(half["S1"], whole["S1"], equal_nan=True)


def test_the_nan_of_a_single_map_are_its_mask() -> None:
    """The NaN of a single map are its mask, and the values on a given mask, whatever they are,
    are set to 0 before anything else (OP-27): the NaN of the map and the mask with other values
    there give the same statistics, bit for bit. (That no valid output reads the pixels on the
    mask after the standardisation is shown by checks A to C, through the masks and the means.)"""
    mask = _sparse_mask()
    field = np.random.default_rng(18).standard_normal(DATA_SHAPE)
    with_nan = np.where(mask, np.nan, field)
    options: dict[str, Any] = {"blocks": [2, 1], "pbc": [True, False], "J": [2, 2]}
    read = spec.spec_apply_tensor_prod(with_nan, **options)
    given = spec.spec_apply_tensor_prod(np.where(mask, 1e6, field), mask=mask, **options)
    for family in FAMILIES:
        np.testing.assert_array_equal(read[family], given[family])
    assert np.isfinite(read["S2"]).any()


@pytest.mark.maths("M-MASK-TENSORPROD", "M-MEAN", "M-CANON")
def test_an_empty_window_gives_nan_left_out_of_the_vector() -> None:
    """A mean whose window is empty is NaN in the full grid (M-MEAN, OP-3), and the vector leaves
    it out: in the hand case of check A, m₂((0, 0), (0, 0)) covers the grid, so S3 and S4 at the
    wavelet scales are NaN, while S1 at (0, 1) has a value. (Since LF6, S3 and S4 hold the
    low-pass filter of each block too, M-LOWPASS; the vector keeps those that have a value.)

    S3 and S4 at the wavelet scales have here no computable coefficient. The entry ("Empty
    windows") has the engine raise an error then, and warn once for the empty coefficients; the
    oracle computes values only and leaves both to the engine (E8 of the adversarial review), so
    an engine pull request that reuses this case expects the error, not these NaN."""
    field = np.random.default_rng(19).standard_normal((8, 8))
    out = spec.spec_apply_tensor_prod(
        field, [1, 1], [False, False], [1, 1], mask=HAND_MASK, norm="none", flatten=True
    )
    assert np.isnan(out["S3"][:, :, :, :1, :1, :1, :1]).all()
    assert np.isnan(out["S4"][:, :, :, :1, :1, :1, :1, :1, :1]).all()
    assert np.isfinite(out["S1"][0, 0, 0, 0, 1, :, 0]).all()
    # The entries of the canonical set that have a value: one float for an entry real by
    # construction, two for any other (M-CANON, "The vector").
    expected = 2  # mean and var
    for family, held in spec.spec_canonical_sets_tensor_prod([1, 1], [1, 1], [2, 2]).items():
        kept = held["kept"] & np.isfinite(out[family][0])
        assert 0 < kept.sum() < np.isfinite(out[family]).sum()
        expected += int(np.where(held["real"], 1, 2)[kept].sum())
    assert out["vector"].shape == (expected,)
    assert np.isfinite(out["vector"]).all()


def _field_and_nan(shape: tuple[int, ...], where: tuple[int, ...]) -> NDArray[np.float64]:
    field = np.random.default_rng(20).standard_normal(shape)
    field[where] = np.nan
    return field


@pytest.mark.parametrize(
    ("array", "mask", "match"),
    [
        pytest.param(
            np.zeros(DATA_SHAPE),
            np.zeros((8, 8), dtype=bool),
            r"the shape \(8, 8\) of block 0, not the spatial shape \(8, 8, 8\): pass a list "
            r"with one entry per block, for example mask=\[m, None\]",
            id="bare-block-0",
        ),
        pytest.param(
            np.zeros(DATA_SHAPE),
            np.zeros(8, dtype=bool),
            r"the shape \(8,\) of block 1, .*mask=\[None, m\]",
            id="bare-block-1",
        ),
        pytest.param(
            np.zeros(DATA_SHAPE),
            np.zeros((8, 8, 4), dtype=bool),
            r"the mask has shape \(8, 8, 4\); pass a boolean array of the spatial shape",
            id="shape",
        ),
        pytest.param(
            np.zeros(DATA_SHAPE),
            [None],
            r"mask is a list of length 1; pass one entry per block \(2\)",
            id="list-length",
        ),
        pytest.param(
            np.zeros(DATA_SHAPE),
            [None, np.zeros(4, dtype=bool)],
            r"mask\[1\] has shape \(4,\); pass a boolean array of the shape \(8,\) of block 1",
            id="list-entry",
        ),
        pytest.param(
            _field_and_nan((2, *DATA_SHAPE), (0, 1, 2, 3)),
            None,
            r"NaN in a batch of 1 x 2 maps: the NaN are read as the mask of a single map only",
            id="batched-nan-LF54",
        ),
        pytest.param(
            _field_and_nan(DATA_SHAPE, (1, 2, 3)),
            _sparse_mask(),
            r"NaN outside the mask \(1 pixels\); add them to the mask",
            id="nan-outside",
        ),
    ],
)
def test_refused_masks_and_nan_raise(array: NDArray[Any], mask: Any, match: str) -> None:
    """The refusals of the entry's paragraph "Data": a bare array of the shape of one block (its
    message shows the list form), any other shape, a list of the wrong length or with an entry of
    the wrong shape, NaN in batched data without mask (LF54), and NaN outside a given mask; by
    ``spec_read_mask_tensor_prod`` and, the same, by ``spec_data_tensor_prod``."""
    x = np.asarray(array, dtype=np.float64)
    x = x.reshape((1,) * (5 - x.ndim) + x.shape)
    with pytest.raises(ValueError, match=match):
        spec.spec_read_mask_tensor_prod(x, [2, 1], mask)
    with pytest.raises(ValueError, match=match):
        spec.spec_data_tensor_prod(array, [2, 1], [True, True], mask=mask)


# ---------------------------------------------------------------------- the engine of 1.0.0

ENGINE = [
    pytest.param(2, (16, 16), Data2D, 4, id="2d"),
    pytest.param(1, (32,), Data1D, 2, id="1d"),
]


@pytest.mark.maths("M-MASK-TENSORPROD", "M-MASK", "M-DOWN-MASK", "M-MEAN", "M-CROP")
@pytest.mark.parametrize("pbc", OPEN_AND_PERIODIC)
@pytest.mark.parametrize(("ndim", "shape", "geometry", "L"), ENGINE)
def test_the_engine_masks_of_one_block_equal_the_oracle(
    ndim: int,
    shape: tuple[int, ...],
    geometry: Callable[..., Any],
    L: int,  # noqa: N803
    pbc: bool,
) -> None:
    """The masks, reweighting maps and windows that the plan of ESTEL 1.0.0 holds for ``Data2D``
    and ``Data1D`` with a mask equal those of ``spec_masks_tensor_prod`` for a product of one
    block (issue #357, item 2): the field at every level, layer 1 and layer 2 exactly; the layer
    1 masks brought down a level and the reweighting maps from the oracle's steps,
    ``spec_mask_down_tensor_prod`` (the maps to rounding); the window of every mean exactly, with
    the widths of M-CROP (``tests/_crop_tensor_prod.py``), the empty ones listed as empty, and
    those of one pixel as such (M-COV, "The window")."""
    J = 3  # noqa: N806
    mask = _one_block_mask(shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3: the empty means, checked below
        plan = build_plan_single_domain(geometry(np.zeros(shape), mask=mask, pbc=pbc), J, L)
    maps = plan.wavelets.masks
    assert maps is not None
    oracle = spec.spec_masks_tensor_prod(mask, [ndim], [pbc], [J], flags=[False])
    blocks, periodic = [ndim], [pbc]

    def step(m: Bool) -> tuple[Bool, NDArray[np.float64]]:
        down, fraction = spec.spec_mask_down_tensor_prod(m, blocks, 0, periodic)
        with np.errstate(divide="ignore"):
            return down, np.where(down, 0.0, 1.0 / (1.0 - fraction))

    np.testing.assert_array_equal(maps.full_res, oracle["field"][(0,)])
    assert set(maps.smooth_invalid) == set(range(1, J))
    for d in range(1, J):
        np.testing.assert_array_equal(maps.smooth_invalid[d], oracle["field"][(d,)])
        _close(maps.smooth_reweight[d], step(oracle["field"][(d - 1,)])[1])
    assert set(maps.layer1) == set(range(J))
    for j in range(J):
        np.testing.assert_array_equal(maps.layer1[j], oracle["layer1"][(j,)])
    expected_down = {}
    for j in range(J):
        m = oracle["layer1"][(j,)]
        for d in range(j + 1, J):
            m, reweight = step(m)
            expected_down[d, j] = m
            _close(maps.wav_reweight[d, j], reweight)
    assert set(maps.wav_invalid) == set(expected_down)
    for key, m in expected_down.items():
        np.testing.assert_array_equal(maps.wav_invalid[key], m, str(key))
    assert {(j2, j3) for j3, j2 in maps.layer2} == {(j2, j3) for (j2,), (j3,) in oracle["layer2"]}
    for (j3, j2), m in maps.layer2.items():
        np.testing.assert_array_equal(m, oracle["layer2"][(j2,), (j3,)], str((j2, j3)))

    windows = lowpass_windows_tensor_prod(
        oracle["field"][(0,)], blocks, [J], [L], periodic, oracle["lowpass"]
    )
    np.testing.assert_array_equal(plan.moments.weights, windows["mean"])
    expected_weights: dict[tuple[Any, ...], NDArray[Any]] = {
        **{("S1", j): w for (j,), w in windows["S1"].items()},
        **{("S3", j2, j3): w for ((j2,), (j3,)), w in windows["S3"].items()},
        **{("S4", j1, j2, j3): w for ((j1,), (j2,), (j3,)), w in windows["S4"].items()},
    }
    engine_weights: dict[tuple[Any, ...], NDArray[Any]] = {
        **{("S1", j): w.weights for j, w in plan.first_layer.items()},
        **{("S3", *k): w.weights for k, w in plan.s3.items()},
        **{("S4", *k): w.weights for k, w in plan.s4.items()},
    }
    empty = {key for key, w in expected_weights.items() if not w.any()}
    # Since LF33, the means over one pixel are left out too, and listed apart (M-COV).
    one_pixel = {key for key, w in expected_weights.items() if w.sum() == 1}
    # The low-pass scale J, the last of a key, is not in the windows of the oracle's masks at the
    # wavelet scales alone (flags=[False]), which it is given here (M-LOWPASS).
    engine_weights = {key: w for key, w in engine_weights.items() if key[-1] < J}
    assert {key for key in plan.one_pixel if key[-1] < J} == one_pixel
    assert set(engine_weights) == set(expected_weights) - empty - one_pixel
    engine_empty: set[tuple[Any, ...]] = {
        *(("S1", j) for j in plan.empty_scales),
        *(("S3", *p) for p in plan.empty_s3_pairs),
        *(("S4", *t) for t in plan.empty_s4_triples),
    }
    assert empty == {key for key in engine_empty if key[-1] < J}
    for key, weights in engine_weights.items():
        np.testing.assert_array_equal(weights, expected_weights[key], str(key))
