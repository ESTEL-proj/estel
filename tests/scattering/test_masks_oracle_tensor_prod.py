"""Missing values in tensor products against the oracle of M-MASK-TENSORPROD
(``docs/maths.md``; LF8, issue #357, pull request 3 of the run): the engine's first
case, a mask on the one 2D block of a product, constant along its 1D blocks, compared with
``estel._spec.tensor_prod``.

- **Masks and maps.** Every mask the plan holds (the field at every level, the first layer, the
  second layer, and the first-layer data brought down a level), as maps of the 2D block, equals
  the oracle's map of the product grid (``spec_masks_tensor_prod``) broadcast along the other
  blocks, exactly; the reweighting maps of every masked downsampling, the last step of the
  low-pass filter included, equal those of the oracle's steps (``spec_mask_down_tensor_prod``) to
  rounding.
- **Windows.** The window of every mean (mean and var, S1 and S2, the centring of the scale with
  the low-pass filter in every block, S3, S4), the outer product of the engine's per-block weights,
  equals the oracle's 0/1 map exactly, and each denominator is its number of pixels.
- **Statistics.** Every family equals ``spec_apply_tensor_prod(..., mask=...)`` in float64.

The configurations reach what a kind mask would not (each test asserts that its case holds): a
mask that survives to the coarsest level, so that the centring over the valid pixels matters; an
open 2D block large enough that the two borders of an S4 differ; a hole on the edge of a periodic
block, whose support wraps; a 2D fraction f with 0.33 < f ≤ 0.5 in a downsampling, invalid with the
threshold of 2D data and valid with that of 1D data. Two cases have the 2D block after the 1D
blocks: one with J = 3 on it, so that first-layer data are brought down two levels and the arms
of the second layer are brought along it in several pieces, the low-pass filter on; one after
two 1D blocks, the first with J = 2, so that a piece holds the arms of both blocks. One case has
a batch of two maps. Every mask of these cases leaves a valid pixel to every window.

- **Means with no pixel** (M-MEAN, OP-3; LF8, pull request 4 of the run). Two more cases, one
  in each order of the blocks, leave some means of S1 and S2 (the centred scale among them), S3
  and S4 without a valid pixel: the plan leaves out exactly the means whose oracle window is
  empty, warns once naming them, and the statistics equal the oracle's, NaN at the same places.

Comparisons of two float64 computations use ``[rounding.float64]`` of ``tests/tolerances.toml``,
atol relative to the largest expected value. A disagreement is a finding: change neither the
engine nor the oracle to make them agree (``src/estel/_spec/AGENTS.md``); report it on #357.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data1D, Data2D, DataTensorProd, STOperatorTensorProd, _config
from estel._spec import tensor_prod as spec
from estel.backend import _registry
from estel.scattering._plan import STPlanTensorProd
from estel.scattering._tensor_prod import lexicographic
from tests._tolerances import ROUNDING

pytestmark = [
    pytest.mark.maths("M-MASK-TENSORPROD", "M-MASK", "M-DOWN-MASK", "M-MEAN"),
    pytest.mark.filterwarnings("ignore:.*too small for a border crop:UserWarning"),  # OP-13
]
GEOMETRIES = {2: Data2D, 1: Data1D}
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")
Bool = NDArray[np.bool_]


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
    ``pbc``, J and L of each block, ``lowpass``, the number of channels, ``standardize``,
    ``norm``, the mask of the 2D block, whether ``mask`` is given as a list (else as an array
    of the spatial shape), and the number of batch elements."""

    blocks: tuple[int, ...]
    shape: tuple[int, ...]
    pbc: tuple[bool, ...]
    J: tuple[int, ...]
    L: tuple[int, ...]
    lowpass: str | None
    channels: int
    standardize: bool
    norm: str
    hole: Bool
    listed: bool
    batch: int = 1

    @property
    def masked(self) -> int:
        """The index of the 2D block."""
        return self.blocks.index(2)

    @property
    def grid(self) -> Bool:
        """The mask on the product grid: the hole of the 2D block, constant along the others."""
        return _on_grid(self.hole, self.blocks, self.masked, self.shape)

    @property
    def mask(self) -> Any:
        if self.listed:
            return [self.hole if a == self.masked else None for a in range(len(self.blocks))]
        return self.grid.copy()


def _on_grid(block_map: Bool, blocks: Sequence[int], a: int, shape: Sequence[int]) -> Bool:
    """A map of block ``a`` on the product grid of spatial shape ``shape``, constant along the
    other blocks (``blocks``, their numbers of axes)."""
    before, after = sum(blocks[:a]), sum(blocks[a + 1 :])
    shaped = np.reshape(block_map, (*(1,) * before, *block_map.shape, *(1,) * after))
    return np.broadcast_to(shaped, tuple(shape))


def _edge_hole_16() -> Bool:
    """Two missing samples on the edge of a 16 x 16 periodic block, at opposite corners, which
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


def _middle_hole_32() -> Bool:
    """A 3 x 2 hole inside a 32 x 32 periodic block, for J = 3 on that block: it reaches the
    level 1 (16 x 16), so that the first-layer data of scale 0 are brought down two levels and
    the arms of the second layer along the 2D block are brought piece by piece, several pieces
    per chain; it is gone at level 2 (8 x 8), where one invalid pixel would cover the level once
    dilated twice and leave S3 and S4 without a valid pixel."""
    hole = np.zeros((32, 32), dtype=bool)
    hole[10:13, 20:22] = True
    return hole


def _frame_16() -> Bool:
    """Every sample of a 16 x 16 periodic block missing but a 12 x 12 square: with J = 3 on that
    block, the S1 and S2 of its scales 2 and 3 (its low-pass scale, so that the centred scale
    with the low-pass filter in every block is among them), and the S3 and S4 of j3 = 1 and 2,
    have no valid pixel, and those of j3 = 0 have some."""
    hole = np.ones((16, 16), dtype=bool)
    hole[2:14, 2:14] = False
    return hole


EMPTY_CASES = {
    "2d-1d, means with no pixel, list": Case(
        (2, 1), (16, 16, 4), (True, True), (3, 1), (2, 2), "ST", 1, True, "self", _frame_16(),
        True,
    ),
    "1d-2d, means with no pixel, array": Case(
        (1, 2), (4, 16, 16), (True, True), (1, 3), (2, 2), "ST", 1, True, "self", _frame_16(),
        False,
    ),
}  # fmt: skip
"""Configurations whose plan leaves out the means with no valid pixel (M-MEAN, OP-3), in both
orders of the blocks, with the standardisation and ``norm="self"``."""

CASES = {
    "2d-1d periodic, hole on the edge, list": Case(
        (2, 1), (16, 16, 8), (True, True), (2, 2), (4, 2), "ST", 1, False, "none",
        _edge_hole_16(), True,
    ),
    "2d-1d periodic, hole on the edge, array, two maps": Case(
        (2, 1), (16, 16, 8), (True, True), (2, 2), (4, 2), "ST", 1, False, "none",
        _edge_hole_16(), False, 2,
    ),
    "2d-1d open, two channels, standardised": Case(
        (2, 1), (32, 32, 8), (False, False), (2, 2), (2, 2), "ST", 2, True, "self",
        _corner_hole_32(), False,
    ),
    "1d-2d, no low-pass filter, standardised": Case(
        (1, 2), (8, 16, 16), (False, True), (2, 2), (2, 4), None, 1, True, "none",
        _edge_hole_16(), True,
    ),
    "2d-1d-1d, standardised": Case(
        (2, 1, 1), (16, 16, 4, 4), (True, False, True), (2, 1, 1), (2, 2, 2), "ST", 1, True,
        "none", _edge_hole_16(), True,
    ),
    "1d-2d, J = 3 on the 2D block": Case(
        (1, 2), (8, 32, 32), (True, True), (2, 3), (2, 2), "ST", 1, False, "none",
        _middle_hole_32(), True,
    ),
    "1d-1d-2d, two blocks before the 2D block": Case(
        (1, 1, 2), (4, 4, 16, 16), (True, False, True), (2, 1, 2), (2, 2, 2), None, 1, False,
        "none", _edge_hole_16(), False,
    ),
}  # fmt: skip


def _field(case: Case, seed: int = 0) -> NDArray[np.float64]:
    shape = (case.batch, case.channels, *case.shape)
    values = np.random.default_rng(seed).standard_normal(shape) + 0.3
    # The missing samples hold NaN: neither the engine nor the oracle may read them.
    return np.where(case.grid, np.nan, values)


def _operator(case: Case) -> tuple[STOperatorTensorProd, DataTensorProd]:
    operator, data, _ = _built(case)
    return operator, data


def _built(case: Case) -> tuple[STOperatorTensorProd, DataTensorProd, list[str]]:
    """The operator of ``case``, its data, and the warnings its construction gave (OP-3,
    OP-13, OP-34)."""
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
            lowpass=case.lowpass,
            standardize=case.standardize,
            cross_matrix=cross,
        )
    return operator, data, [str(w.message) for w in caught]


def _oracle_masks(case: Case) -> dict[str, Any]:
    return spec.spec_masks_tensor_prod(
        case.grid.copy(), case.blocks, case.pbc, case.J, lowpass=case.lowpass
    )


def _plan(operator: STOperatorTensorProd) -> STPlanTensorProd:
    plan = operator.plan
    assert isinstance(plan, STPlanTensorProd)
    return plan


# ---------------------------------------------------------------------- masks and maps


@pytest.mark.parametrize("name", list(CASES))
def test_the_masks_and_maps_equal_the_oracle(name: str) -> None:
    """Every mask the engine holds, a map of the 2D block, equals the oracle's map of the product
    grid broadcast along the other blocks, exactly: the field at every level of a scale (the
    level of the low-pass filter included), the first layer at every scale, the second layer at
    every pair; the first-layer data brought down a level and the reweighting map of every
    downsampling of the 2D block (field, first-layer data, last step of the low-pass filter),
    from the oracle's steps, the maps to rounding. The other blocks hold no map."""
    case = CASES[name]
    operator, _ = _operator(case)
    wavelets = _plan(operator).wavelets
    oracle = _oracle_masks(case)
    m = case.masked
    block = wavelets.blocks[m]
    J_m = case.J[m]  # noqa: N806

    def on_grid(block_map: Any, like: Bool) -> Bool:
        return _on_grid(np.asarray(block_map, dtype=bool), case.blocks, m, like.shape)

    for b in range(len(case.blocks)):
        if b != m:
            assert wavelets.invalid(b, (), 0) is None
    for d, expected in oracle["field"].items():
        np.testing.assert_array_equal(
            on_grid(wavelets.invalid(m, (), d[m]), expected), expected, f"field {d}"
        )
    for j, expected in oracle["layer1"].items():
        found = (
            wavelets.invalid(m, (j[m],), block.scale_levels[j[m]])
            if j[m] < J_m
            else wavelets.invalid(m, (), block.lowpass_level)
        )
        np.testing.assert_array_equal(on_grid(found, expected), expected, f"layer 1 {j}")
    for (j2, j3), expected in oracle["layer2"].items():
        found = wavelets.invalid(m, (j2[m], j3[m]), block.scale_levels[j3[m]])
        np.testing.assert_array_equal(on_grid(found, expected), expected, f"layer 2 {j2, j3}")

    def step(previous: Bool) -> tuple[Bool, NDArray[np.float64]]:
        down, fraction = spec.spec_mask_down_tensor_prod(previous, case.blocks, m, case.pbc)
        with np.errstate(divide="ignore"):
            return down, np.where(down, 0.0, 1.0 / (1.0 - fraction))

    def at(scale_m: int) -> tuple[int, ...]:
        return tuple(scale_m if a == m else 0 for a in range(len(case.blocks)))

    def check(found: Any, previous: Bool, what: str) -> None:
        assert found is not None, what
        valid, reweight = found
        _, expected = step(previous)
        np.testing.assert_array_equal(on_grid(valid, previous), ~previous, what)
        _close(_on_grid(np.asarray(reweight), case.blocks, m, expected.shape), expected, what)

    for d in range(J_m - 1):
        check(block.downsample_maps(d), oracle["field"][at(d)], f"field step {d}")
    if block.has_lowpass:
        check(block.lowpass_maps(), oracle["field"][at(J_m - 1)], "last low-pass step")
    for j in range(J_m):
        previous = oracle["layer1"][at(j)]
        for d in range(j, J_m - 1):
            check(block.downsample_maps(d, (j,)), previous, f"first layer {j} step {d}")
            previous = step(previous)[0]
            np.testing.assert_array_equal(
                on_grid(wavelets.invalid(m, (j,), d + 1), previous), previous, f"{j} at {d + 1}"
            )


# ---------------------------------------------------------------------- windows


def _outer(per_block: Sequence[NDArray[Any]], blocks: Sequence[int]) -> NDArray[np.float64]:
    """The map of the product grid whose value is the product of the per-block maps."""
    found: NDArray[np.float64] = np.ones(())
    for a, w in enumerate(per_block):
        found = found[..., *(None,) * blocks[a]] * np.asarray(w, dtype=np.float64)
    return found


@pytest.mark.parametrize("name", list(CASES))
def test_the_windows_equal_the_oracle(name: str) -> None:
    """The window of every mean, the outer product of the engine's 0/1 weights per block (border
    crop, and the valid pixels along the 2D block), equals the oracle's window exactly, by the
    table of M-MASK-TENSORPROD ("Windows"): mean and var over m⁽⁰⁾; S1 and S2 over m₁(j) with the
    border of j; the centring of the scale with the low-pass filter in every block over m⁽ᴶ⁾;
    S3 over m₂(j₂, j₃) or m₁(j₃) and S4 over m₂(j₁, j₃) or m₂(j₂, j₃), with the larger border
    per block. Each factor of the Gram windows equals its own window too: the band map over
    the window of S1 at j₃, each arm over its layer-2 mask with its border. Each denominator is
    the number of pixels of its window; no window is empty."""
    case = CASES[name]
    operator, _ = _operator(case)
    plan = _plan(operator)
    loop, wavelets = plan.loop, plan.wavelets
    oracle = _oracle_masks(case)
    windows = oracle["windows"]
    blocks, m = case.blocks, case.masked

    def ones(a: int, level: int) -> NDArray[np.float64]:
        return np.ones(wavelets.blocks[a].level_shapes[level])

    assert loop.moments_weights is not None
    mean = _outer(
        [loop.moments_weights if a == m else ones(a, 0) for a in range(len(blocks))], blocks
    )
    np.testing.assert_array_equal(mean, windows["mean"])
    assert loop.moments_denominator == windows["mean"].sum()

    first = {f.scale: f for f in loop.first_layer}
    assert set(first) == set(windows["S1"])
    for j, expected in windows["S1"].items():
        scale = first[j]
        assert scale.block_weights is not None
        found = _outer(
            [
                ones(a, scale.level[a]) if w is None else w
                for a, w in enumerate(scale.block_weights)
            ],
            blocks,
        )
        np.testing.assert_array_equal(found, expected, f"S1 {j}")
        assert expected.any(), f"S1 {j}: an empty window"
        assert scale.denominator == expected.sum(), f"S1 {j}"
        if scale.centred:
            np.testing.assert_array_equal(found, windows["centre"], "centre")
    assert ("centre" in windows) == any(f.centred for f in loop.first_layer)

    s3_keys, s4_keys = set(), set()
    for second in loop.second_layer:
        j3 = second.j3
        position = {j2: i for i, j2 in enumerate(second.arms)}
        heads = lexicographic(tuple(j + 1 for j in j3))

        def arm(a: int, j2: tuple[int, ...], second: Any = second, position: Any = position) -> Any:
            crops = second.arm_crops[a]
            return ones(a, second.level[a]) if crops is None else crops[position[j2]]

        def band(a: int, second: Any = second) -> Any:
            crop = second.band_crops[a]
            return ones(a, second.level[a]) if crop is None else crop

        # Each factor of the Gram windows on its own: the band map W_{j3} x over the window of
        # S1 at j3, m₁(j₃) with the border of j₃; each arm over m₂(j₂, j₃) with its own border.
        # For these masks m₁(j₃) lies inside m₂(j₂, j₃), so the windows of S3 alone would not see
        # a band without its mask.
        band_window = _outer([band(a) for a in range(len(blocks))], blocks)
        np.testing.assert_array_equal(band_window, windows["S1"][j3], f"band of {j3}")
        for j2 in heads:
            arm_window = spec.spec_window_tensor_prod(
                oracle["layer2"][j2, j3],
                blocks,
                spec.spec_border_tensor_prod(list(zip(j2, j3, strict=True)), j3, case.pbc),
            )
            found = _outer([arm(a, j2) for a in range(len(blocks))], blocks)
            np.testing.assert_array_equal(found, arm_window, f"arm {j2} of {j3}")
        for i, j2 in enumerate(heads):
            s3_keys.add((j2, j3))
            found = _outer([arm(a, j2) * band(a) for a in range(len(blocks))], blocks)
            expected = windows["S3"][j2, j3]
            np.testing.assert_array_equal(found, expected, f"S3 {j2, j3}")
            assert expected.any(), f"S3 {j2, j3}: an empty window"
            assert second.s3_denominators[i] == expected.sum(), f"S3 {j2, j3}"
        triples = [
            (j1, j2)
            for j1 in heads
            for j2 in heads
            if all(x <= y for x, y in zip(j1, j2, strict=True))
        ]
        for i, (j1, j2) in enumerate(triples):
            s4_keys.add((j1, j2, j3))
            found = _outer([arm(a, j1) * arm(a, j2) for a in range(len(blocks))], blocks)
            expected = windows["S4"][j1, j2, j3]
            np.testing.assert_array_equal(found, expected, f"S4 {j1, j2, j3}")
            assert expected.any(), f"S4 {j1, j2, j3}: an empty window"
            assert second.s4_denominators[i] == expected.sum(), f"S4 {j1, j2, j3}"
    assert s3_keys == set(windows["S3"])
    assert s4_keys == set(windows["S4"])


# ---------------------------------------------------------------------- statistics


@pytest.mark.parametrize("name", [*CASES, *EMPTY_CASES])
def test_the_statistics_equal_the_oracle(name: str) -> None:
    """Every family, ``mean``, ``var`` and S1 to S4 in STL's full grids, equals
    ``spec_apply_tensor_prod(..., mask=...)`` in float64, with the same ``lowpass``,
    ``standardize``, cross terms and ``norm``; with ``standardize``, the moments it removes
    too. The missing samples hold NaN in both inputs. Where a mean has no valid pixel, both are
    NaN (M-MEAN, OP-3), and its normalisation too."""
    case = {**CASES, **EMPTY_CASES}[name]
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
        lowpass=case.lowpass,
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


@pytest.mark.parametrize("name", list(EMPTY_CASES))
def test_the_means_with_no_pixel_are_those_of_the_oracle(name: str) -> None:
    """The means the plan leaves out are exactly those whose oracle window has no pixel (M-MEAN,
    OP-3; M-MASK-TENSORPROD, "Empty windows"): the scales of S1 and S2, among them the centred
    scale with the low-pass filter in every block, the pairs of S3 and the triples of S4, while
    each family keeps some. The operator warns once, naming each of them, and its vector, which
    leaves them out, is finite and equals the oracle's flattened vector (M-FLAT); the full grids,
    NaN there, are compared with the oracle by ``test_the_statistics_equal_the_oracle``."""
    case = EMPTY_CASES[name]
    operator, data, caught = _built(case)
    plan = _plan(operator)
    windows = _oracle_masks(case)["windows"]
    empty = {
        family: {key for key, w in windows[family].items() if not w.any()}
        for family in ("S1", "S3", "S4")
    }
    assert set(plan.empty_scales) == empty["S1"]
    assert set(plan.empty_s3_pairs) == empty["S3"]
    assert set(plan.empty_s4_triples) == empty["S4"]
    centred = tuple(case.J)
    assert centred in empty["S1"]
    assert all(0 < len(empty[f]) < len(windows[f]) for f in ("S1", "S3", "S4"))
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
        lowpass=case.lowpass,
        norm=case.norm,
        standardize=case.standardize,
        cross_matrix=np.ones((case.channels, case.channels), dtype=bool),
        flatten=True,
    )
    actual = _numpy(operator.apply(data, norm=case.norm).to_vector())
    assert np.isfinite(actual).all()
    _close(actual, np.asarray(expected["vector"]).reshape(actual.shape), "the vector")


# ---------------------------------------------------------------------- what the cases reach


def test_the_cases_reach_what_a_kind_mask_would_not() -> None:
    """A guard of the configurations, which reads the oracle only and nothing of ESTEL. It checks
    that the cases above reach, each in at least one case: a mask with the low-pass filter in
    every block whose field at the coarsest level, m⁽ᴶ⁾, has an invalid pixel; an open 2D block
    where the borders β of the two pairs (j₁, j₃) and (j₂, j₃) of some S4 differ along that
    block, the oracle's window of that S4 holding a pixel; a periodic 2D block whose hole has a
    sample on its first and on its last row; and a first downsampling of the 2D block with a
    fraction f, 0.33 < f ≤ 0.5, at some pixel."""
    reached: dict[str, list[str]] = {"survives": [], "borders": [], "edge": [], "fraction": []}
    for name, case in CASES.items():
        m = case.masked
        oracle = _oracle_masks(case)
        if all(oracle["lowpass"]) and oracle["field"][tuple(case.J)].any():
            reached["survives"].append(name)
        for j1, j2, j3 in oracle["windows"]["S4"]:
            first = spec.spec_border_tensor_prod(list(zip(j1, j3, strict=True)), j3, case.pbc)
            second = spec.spec_border_tensor_prod(list(zip(j2, j3, strict=True)), j3, case.pbc)
            window = oracle["windows"]["S4"][j1, j2, j3]
            if not case.pbc[m] and first[m] != second[m] and window.any():
                reached["borders"].append(name)
                break
        if case.pbc[m] and case.hole[0].any() and case.hole[-1].any():
            reached["edge"].append(name)
        _, fraction = spec.spec_mask_down_tensor_prod(case.grid.copy(), case.blocks, m, case.pbc)
        if ((fraction > 0.33) & (fraction <= 0.5)).any():
            reached["fraction"].append(name)
    assert all(reached.values()), reached
