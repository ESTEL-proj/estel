"""The oracle of the orientations of the blocks of a tensor product, M-ORIENT-TENSORPROD
(``docs/maths_step2.md`` §6.18; register card LF63), written ahead of its engine
(``docs/agents/value_changes.md``), with its independent check.

- **the convention** of 25 November 2026: which 2D blocks have their orientations over [0, 2π),
  the default L, the lengths of the orientation axes (``TestConvention``);
- **the covering**: the filters that the oracle applies, read from their response to an impulse,
  hold every product of a wavelet of each block, or its conjugate, exactly once up to a global
  conjugation; those of 1.0.0 miss some with two 2D blocks, and hold each twice with 1D blocks
  alone (``TestCovering``);
- **the statistics**: S1 to S4 of a product of two 2D blocks at its wavelet scale equal a
  brute-force NumPy sum with 4D product kernels applied in Fourier space; the entries that 1.0.0
  computes keep their values (``TestStatistics``);
- **the canonical set** (M-CANON) with these orientations: each entry left out equals its kept
  entry, the kept entries are distinct, and the closed forms count them (``TestCanonicalSet``).

Nothing in the oracle's defaults uses these orientations: ``spec_apply_tensor_prod`` follows them
with ``covering=True`` only. Comparisons of two float64 computations use ``[rounding.float64]``
of ``tests/tolerances.toml``, atol relative to the largest expected value.

A disagreement is a finding about the entry or the oracle: do not change the oracle or a test to
make them agree; report the case to a maintainer (the card has no issue yet).
"""

from __future__ import annotations

import functools
import itertools
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest

from estel._spec import cartesian, common, tensor_prod
from tests._tolerances import ROUNDING

# In one worker: the tests share ``_case``, computed once per process.
pytestmark = [
    pytest.mark.maths("M-ORIENT-TENSORPROD"),
    pytest.mark.xdist_group("spec_orientations_tensor_prod"),
]
SCATTERING = ("S1", "S2", "S3", "S4")


def _close(actual: Any, expected: Any) -> None:
    """Equal to float64 rounding, ``[rounding.float64]`` of ``tests/tolerances.toml``, atol
    relative to the largest expected value; NaN at the same positions."""
    rtol, atol = ROUNDING["float64"]
    expected = np.asarray(expected)
    finite = np.abs(expected[~np.isnan(expected)])
    scale = float(finite.max()) if finite.size else 1.0
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * scale, equal_nan=True)


# ---------------------------------------------------------------------- the convention


class TestConvention:
    @pytest.mark.parametrize(
        ("blocks", "full_turn", "default", "axes"),
        [
            ((2,), [False], [4], [4]),
            ((1,), [False], [1], [1]),
            ((2, 1), [False, False], [4, 2], [4, 2]),
            ((1, 2), [False, False], [2, 4], [2, 4]),
            ((2, 1, 1), [False, False, False], [4, 2, 2], [4, 2, 2]),
            ((2, 2), [False, True], [4, 4], [4, 8]),
            ((1, 2, 2), [False, False, True], [2, 4, 4], [2, 4, 8]),
            ((2, 1, 2), [False, False, True], [4, 2, 4], [4, 2, 8]),
            ((2, 2, 2), [False, True, True], [4, 4, 4], [4, 8, 8]),
            ((1, 1), [False, False], [1, 2], [1, 2]),
            ((1, 1, 1), [False, False, False], [1, 2, 2], [1, 2, 2]),
        ],
        ids=str,
    )
    def test_orientations_of_each_block(
        self, blocks: tuple[int, ...], full_turn: list[bool], default: list[int], axes: list[int]
    ) -> None:
        assert tensor_prod.spec_full_turn_blocks_tensor_prod(blocks) == full_turn
        assert tensor_prod.spec_default_orientations_tensor_prod(blocks) == default
        assert tensor_prod.spec_orientation_axes_tensor_prod(default, full_turn) == axes


# ---------------------------------------------------------------------- the covering


def _applied_filters(blocks: Sequence[int], L: Sequence[int], full_turn: Any) -> Any:  # noqa: N803
    """The product filters that the oracle applies at the scale 0 of every block, one row per
    product orientation: the maps it gives of an impulse, periodic, on 5 pixels per axis, the
    size of a kernel."""
    n_spatial = sum(blocks)
    impulse = np.zeros((1, 1, *(5,) * n_spatial))
    impulse[(0, 0, *(2,) * n_spatial)] = 1.0
    ones = [1] * len(blocks)
    maps, _ = tensor_prod.spec_first_layer_lowpass_tensor_prod(
        impulse, None, blocks, (0,) * len(blocks), ones, L, [True] * len(blocks), full_turn
    )
    return maps.reshape(-1, 5**n_spatial)


def _signed_products(blocks: Sequence[int], L: Sequence[int]) -> Any:  # noqa: N803
    """Every product of one wavelet of each block over [0, π), or its conjugate, one row each, as
    the maps of the same impulse: each kernel read backwards (M-CONV, a correlation)."""
    rows = np.ones((1, 1), dtype=complex)
    for n_axes, n_orient in zip(blocks, L, strict=True):
        if n_axes == 2:
            half = cartesian.spec_wavelets_2d(n_orient)[:, ::-1, ::-1]
        else:
            half = cartesian.spec_wavelets_1d(1)[:, ::-1]
        signed = np.concatenate([half, np.conj(half)]).reshape(2 * half.shape[0], -1)
        rows = np.stack([np.outer(row, one).reshape(-1) for row in rows for one in signed])
    return rows


def _times_covered(blocks: Sequence[int], L: Sequence[int], full_turn: Any) -> Any:  # noqa: N803
    """For each signed product, how many of the filters applied are it or its conjugate."""
    applied = _applied_filters(blocks, L, full_turn)
    products = _signed_products(blocks, L)
    tolerance = ROUNDING["float64"][0] * np.abs(products).max()
    same = np.abs(products[:, None] - applied[None]).max(axis=-1) < tolerance
    conjugate = np.abs(products[:, None] - np.conj(applied)[None]).max(axis=-1) < tolerance
    return (same | conjugate).sum(axis=1)


class TestCovering:
    @pytest.mark.parametrize(
        ("blocks", "L"),
        [
            ((2,), (3,)),
            ((2, 1), (4, 2)),
            ((1, 2), (2, 3)),
            ((2, 2), (2, 3)),
            ((2, 2, 1), (1, 2, 2)),
            ((1, 2, 2), (2, 2, 1)),
            ((2, 1, 2), (1, 2, 1)),
            ((2, 2, 2), (1, 1, 1)),
            ((1, 1), (2, 1)),
            ((1, 1), None),
            ((1, 1, 1), None),
        ],
        ids=str,
    )
    def test_each_product_filter_is_computed_once(
        self,
        blocks: tuple[int, ...],
        L: tuple[int, ...] | None,  # noqa: N803
    ) -> None:
        L = L or tuple(tensor_prod.spec_default_orientations_tensor_prod(blocks))  # noqa: N806
        full_turn = tensor_prod.spec_full_turn_blocks_tensor_prod(blocks)
        assert (_times_covered(blocks, L, full_turn) == 1).all()

    def test_the_orientations_of_1_0_0_miss_or_repeat_filters(self) -> None:
        """Two 2D blocks over [0, π): half of the signed products are never computed. Two 1D
        blocks with L = 2: each is computed twice (LF63, "Why")."""
        two = _times_covered((2, 2), (2, 3), None)
        assert sorted(set(two.tolist())) == [0, 1]
        assert (two == 0).sum() == two.size // 2
        assert (_times_covered((1, 1), (2, 2), None) == 2).all()

    @pytest.mark.parametrize(
        ("blocks", "L"), [((1, 2), (1, 2)), ((2, 1), (2, 1)), ((1, 1), (1, 1))], ids=str
    )
    def test_one_orientation_too_few_misses_half_of_the_products(
        self,
        blocks: tuple[int, ...],
        L: tuple[int, ...],  # noqa: N803
    ) -> None:
        """L_a = 1 in a 1D block beside a 2D block, or in two 1D blocks: two blocks carry one
        sign each (M-ORIENT-TENSORPROD, "A given L")."""
        times = _times_covered(blocks, L, tensor_prod.spec_full_turn_blocks_tensor_prod(blocks))
        assert sorted(set(times.tolist())) == [0, 1]
        assert (times == 0).sum() == times.size // 2


# ---------------------------------------------------------------------- the statistics


def _field(seed: int, *spatial: int) -> Any:
    x = np.random.default_rng(seed).standard_normal((2, 2, *spatial)) + 0.5
    x[:, 1] = 0.6 * x[:, 0] + 0.8 * x[:, 1]
    return x


class TestStatistics:
    def test_two_2d_blocks_equal_a_sum_with_product_kernels(self) -> None:
        """S1 to S4 of a 2D+2D field at the wavelet scale of both blocks, J = (1, 1): each map
        is the correlation of the field, or of a modulus, with a 4D product kernel, computed in
        Fourier space; each statistic is a mean over the pixels, periodic, so that no mean of a
        wavelet map needs a correction (M-COV)."""
        L = (2, 1)  # noqa: N806
        x = _field(7, 4, 8, 8, 4)
        kernels = []
        first, second = cartesian.spec_wavelets_2d(2), cartesian.spec_wavelets_2d(1)
        for a, b in itertools.product(first, np.concatenate([second, np.conj(second)])):
            kernels.append(np.multiply.outer(a, b))
        axes = (-4, -3, -2, -1)

        def correlate(y: Any, kernel: Any) -> Any:
            wrapped = np.zeros(y.shape[-4:], dtype=complex)
            for m in np.ndindex(*kernel.shape):
                at = tuple((i - 2) % n for i, n in zip(m, wrapped.shape, strict=True))
                wrapped[at] += kernel[m]
            # Σ_m ψ[m] y[n + m]: the transform of ψ at the opposite frequency.
            transfer = np.fft.ifftn(wrapped) * wrapped.size
            return np.fft.ifftn(np.fft.fftn(y, axes=axes) * transfer, axes=axes)

        w = np.stack([correlate(x, kernel) for kernel in kernels], axis=2)  # (Nb, Nc, n, *space)
        v = np.stack([correlate(np.abs(w), kernel) for kernel in kernels], axis=3)  # (…, l2, l3)
        stats = tensor_prod.spec_apply_tensor_prod(
            x, (2, 2), [True, True], [1, 1], L, norm="none", standardize=False, covering=True
        )
        assert stats["full_turn"] == [False, True]
        n = len(kernels)
        at_wavelets = {
            family: np.asarray(stats[family])[(slice(None),) * 3 + (0, 0) * n_groups].reshape(
                2, 2, 2, *(n,) * n_groups
            )
            for family, n_groups in common.N_SCALE_AXES.items()
        }
        for c1, c2 in ((0, 0), (0, 1), (1, 1)):
            product = w[:, c1] * np.conj(w[:, c2])
            _close(at_wavelets["S2"][:, c1, c2], product.mean(axis=axes))
            if c1 == c2:
                _close(at_wavelets["S1"][:, c1, c2], np.abs(w[:, c1]).mean(axis=axes))
        for c1, c2 in itertools.product(range(2), repeat=2):
            s3 = (v[:, c1] * np.conj(w[:, c2])[:, None]).mean(axis=axes)
            _close(at_wavelets["S3"][:, c1, c2], s3)
            s4 = (v[:, c1][:, :, None] * np.conj(v[:, c2])[:, None]).mean(axis=axes)
            _close(at_wavelets["S4"][:, c1, c2], s4)

    @pytest.mark.parametrize(
        ("spatial", "J", "L", "maps"),
        [
            ((4, 4, 8, 8), [1, 2], [2, 2], slice(None)),
            # The windows are those of L_a: for 2 L_a, the width of one arm (j₂ = 1, j₃ = 3) is 2
            # pixels and not 1. It is the smallest case where they differ; one map, one channel.
            ((4, 4, 16, 16), [1, 3], [1, 4], slice(1)),
        ],
        ids=str,
    )
    def test_the_orientations_of_1_0_0_keep_their_values(
        self,
        spatial: tuple[int, ...],
        J: list[int],  # noqa: N803
        L: list[int],  # noqa: N803
        maps: slice,
    ) -> None:
        """Along a block over [0, 2π), the first L_a orientations are those of 1.0.0, in every
        family, normalised by their own statistics, over the same windows."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            x = _field(8, *spatial)[maps, maps]
            arguments: tuple[Any, ...] = (x, (2, 2), [True, False], J, L)
            old = tensor_prod.spec_apply_tensor_prod(*arguments)
            new = tensor_prod.spec_apply_tensor_prod(*arguments, covering=True)
        for family, n_groups in common.N_ORIENTATION_AXES.items():
            assert new[family].shape[-2 * n_groups :] == (L[0], 2 * L[1]) * n_groups
            _close(new[family][(..., *(slice(L[0]), slice(L[1])) * n_groups)], old[family])

    def test_one_2d_block_changes_nothing(self) -> None:
        x = _field(9, 8, 8, 8)
        arguments: tuple[Any, ...] = (x, (2, 1), [True, False], [1, 1], None)
        old = tensor_prod.spec_apply_tensor_prod(*arguments)
        new = tensor_prod.spec_apply_tensor_prod(*arguments, covering=True)
        for family in SCATTERING:
            np.testing.assert_array_equal(new[family], old[family])

    def test_products_of_1d_blocks_have_one_orientation_in_the_first(self) -> None:
        """By default; they are the entries l₀ = 0 of 1.0.0, which has both signs there."""
        x = _field(10, 8, 16)
        old = tensor_prod.spec_apply_tensor_prod(x, (1, 1), [True, False], [1, 2], norm="none")
        new = tensor_prod.spec_apply_tensor_prod(
            x, (1, 1), [True, False], [1, 2], norm="none", covering=True
        )
        assert new["L"] == [1, 2]
        for family, n_groups in common.N_ORIENTATION_AXES.items():
            _close(new[family], old[family][(..., *(slice(1), slice(None)) * n_groups)])

    @pytest.mark.parametrize(
        ("L", "expected"), [(None, [1, 2]), ([None, None], [1, 2]), ([2, None], [2, 2])], ids=str
    )
    def test_an_entry_none_of_l_is_the_default_of_its_block(
        self,
        L: Any,  # noqa: N803
        expected: list[int],
    ) -> None:
        stats = tensor_prod.spec_apply_tensor_prod(
            _field(12, 8, 8), (1, 1), [True, True], [1, 1], L, norm="none", covering=True
        )
        assert stats["L"] == expected
        assert stats["S1"].shape[-2:] == tuple(expected)


# ---------------------------------------------------------------------- the canonical set

Case = tuple[dict[str, Any], dict[str, dict[str, Any]], tuple[Any, ...]]


def _covered(
    blocks: list[int],
    spatial: tuple[int, ...],
    L: list[int],  # noqa: N803
    pbc: list[bool],
    mask: Any = None,
) -> Case:
    x = _field(23 + len(spatial), *spatial)
    ones = [1] * len(blocks)
    stats = tensor_prod.spec_apply_tensor_prod(
        x, blocks, pbc, ones, L, mask=mask, norm="none", covering=True, flatten=True
    )
    full_turn = stats["full_turn"]
    sets = tensor_prod.spec_canonical_sets_tensor_prod(blocks, ones, L, 2, None, full_turn)
    conjugate = tensor_prod.spec_conjugate_blocks_tensor_prod(blocks, L)
    return stats, sets, (ones, L, conjugate, full_turn)


def _mask(shape: tuple[int, ...], *pixels: tuple[int, ...]) -> Any:
    out = np.zeros(shape, dtype=bool)
    for pixel in pixels:
        out[pixel] = True
    return out


CASES: dict[str, Callable[[], Case]] = {
    "2d+2d": lambda: _covered([2, 2], (4, 4, 4, 4), [2, 2], [True, True]),
    "2d+2d_open_mask": lambda: _covered(
        [2, 2], (4, 4, 8, 8), [1, 2], [True, False], _mask((4, 4, 8, 8), (1, 2, 3, 4))
    ),
    "2d+2d+1d": lambda: _covered([2, 2, 1], (4, 4, 4, 4, 4), [1, 1, 2], [True, True, True]),
    "1d+2d+2d": lambda: _covered([1, 2, 2], (4, 4, 4, 4, 4), [2, 1, 1], [True, True, True]),
}


@functools.cache
def _case(name: str) -> Case:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return CASES[name]()


class TestCanonicalSet:
    @pytest.mark.parametrize("name", list(CASES))
    def test_entry_left_out_is_the_conjugate_or_the_copy_of_a_kept_entry(self, name: str) -> None:
        stats, sets, *_ = _case(name)
        for family in SCATTERING:
            x, entry = np.asarray(stats[family]), sets[family]
            assert entry["exists"].shape == x.shape[1:]
            assert not (~np.isnan(x) & ~entry["exists"][None]).any()
            flat = x.reshape(x.shape[0], -1)
            where = np.flatnonzero(entry["exists"].reshape(-1))
            kept = flat[:, entry["source"].reshape(-1)[where]]
            conjugated = entry["conjugated"].reshape(-1)[where][None]
            _close(flat[:, where], np.where(conjugated, np.conj(kept), kept))
            real = flat[:, entry["real"].reshape(-1)]
            scale = np.nanmax(np.abs(x))
            assert np.nanmax(np.abs(real.imag), initial=0.0) <= ROUNDING["float64"][1] * scale

    @pytest.mark.parametrize("name", list(CASES))
    def test_kept_entries_have_distinct_values(self, name: str) -> None:
        stats, sets, *_ = _case(name)
        for family in SCATTERING:
            x = np.asarray(stats[family])[0].reshape(-1)
            kept = x[sets[family]["kept"].reshape(-1) & ~np.isnan(x)]
            values = kept.real + 1j * np.abs(kept.imag)  # a value and its conjugate are one
            closest = np.inf
            for start in range(0, values.size, 256):  # by blocks of rows
                distances = np.abs(values[start : start + 256, None] - values[None, :])
                rows = np.arange(distances.shape[0])
                distances[rows, start + rows] = np.inf
                closest = min(closest, float(distances.min()))
            assert closest > ROUNDING["float64"][0] * np.abs(values).max(), family

    @pytest.mark.parametrize("name", list(CASES))
    def test_closed_forms_equal_the_sets(self, name: str) -> None:
        _, sets, arguments = _case(name)
        counts = common.spec_canonical_counts(*arguments)
        for family in SCATTERING:
            entry = sets[family]
            for key, found in (
                ("full", entry["exists"].sum()),
                ("kept", entry["kept"].sum()),
                ("floats", (entry["kept"] * (2 - entry["real"])).sum()),
            ):
                assert found == 2 * counts["auto"][family][key] + counts["cross"][family][key]

    @pytest.mark.parametrize("name", list(CASES))
    def test_vector_is_that_of_the_set(self, name: str) -> None:
        """``flatten=True`` with ``covering=True`` flattens the set of the grids over [0, 2π)."""
        stats, sets, *_ = _case(name)
        np.testing.assert_array_equal(
            stats["vector"], common.spec_flatten_canonical(stats, sets), strict=True
        )

    @pytest.mark.parametrize(
        ("blocks", "J", "present", "new"),
        [
            # The table of the entry: for one channel, `mean` and `var` included, the entries
            # computed, the canonical ones and the reals of `to_vector`, with the orientations of
            # 1.0.0 and with these, by default.
            ((2, 1), [4, 6], (811678, 711528, 1390464), (811678, 711528, 1390464)),
            ((2, 2), [2, 2], (101382, 77694, 149230), (718662, 484766, 949262)),
            ((2, 2), [3, 3], (573222, 485418, 947850), (4186454, 3237298, 6394514)),
            ((1, 1), [4, 6], (118894, 15612, 28692), (20662, 15612, 28692)),
            ((1, 1, 1), [2, 2, 2], (122814, 15078, 27568), (25896, 15078, 27568)),
        ],
        ids=str,
    )
    def test_counts_of_the_table(
        self,
        blocks: tuple[int, ...],
        J: list[int],  # noqa: N803
        present: tuple[int, int, int],
        new: tuple[int, int, int],
    ) -> None:
        of_1_0_0 = [tensor_prod.ORIENTATIONS[n_axes] for n_axes in blocks]
        default = tensor_prod.spec_default_orientations_tensor_prod(blocks)
        full_turn = tensor_prod.spec_full_turn_blocks_tensor_prod(blocks)
        for L, turns, expected in ((of_1_0_0, None, present), (default, full_turn, new)):  # noqa: N806
            conjugate = tensor_prod.spec_conjugate_blocks_tensor_prod(blocks, L)
            counts = common.spec_canonical_counts(J, L, conjugate, turns)["auto"]
            found = [2 + sum(counts[f][key] for f in SCATTERING) for key in counts["S1"]]
            assert tuple(found) == expected

    def test_full_turn_wants_one_entry_per_block(self) -> None:
        with pytest.raises(ValueError, match="Pass one entry per block"):
            common.spec_canonical_counts([1, 1], [2, 2], [False, False], [True])
        with pytest.raises(ValueError, match="Pass one entry per block"):
            common.spec_canonical_orientation((1, 0), (0, 1), (1, 1), (False, True), (4,))

    def test_a_1d_block_has_no_full_turn(self) -> None:
        with pytest.raises(ValueError, match="Pass full_turn False"):
            _times_covered((2, 1), (1, 2), [False, True])

    @pytest.mark.parametrize(
        ("j", "ell", "J", "conjugate", "n_orient", "expected"),
        [
            # 2D+2D with L = (4, 4), the second over [0, 2π): paired where the first is at its
            # low-pass scale; there l₁ and l₁ + 4 are conjugates, and l₁ < 4 is kept.
            ((2, 0), (0, 5), (2, 2), (False, True), (4, 8), ((0, 1), True)),
            ((2, 0), (0, 3), (2, 2), (False, True), (4, 8), ((0, 3), False)),
            ((0, 0), (1, 5), (2, 2), (False, True), (4, 8), ((1, 5), False)),
            # 2D+2D+1D with the first block at its low-pass scale: the 2D block is turned by π,
            # and the 1D block takes its other orientation.
            ((2, 0, 0), (0, 6, 1), (2, 2, 2), (False, True, True), (4, 8, 2), ((0, 2, 0), True)),
            ((2, 0, 0), (0, 2, 1), (2, 2, 2), (False, True, True), (4, 8, 2), ((0, 2, 1), False)),
            # 1D+2D+2D: the 1D block comes first.
            ((0, 2, 1), (1, 0, 3), (2, 2, 2), (True, False, True), (2, 4, 8), ((0, 0, 7), True)),
        ],
    )
    def test_kept_orientation(
        self,
        j: tuple[int, ...],
        ell: tuple[int, ...],
        J: tuple[int, ...],  # noqa: N803
        conjugate: tuple[bool, ...],
        n_orient: tuple[int, ...],
        expected: tuple[tuple[int, ...], bool],
    ) -> None:
        assert common.spec_canonical_orientation(j, ell, J, conjugate, n_orient) == expected
