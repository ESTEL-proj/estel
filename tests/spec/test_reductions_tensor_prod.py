"""The oracle of ``iso`` on tensor products, M-ISO2, "Tensor products" (``docs/maths_step2.md``
§6.7; register card LF26), written ahead of its engine (``docs/agents/value_changes.md``), with
its independent check.

The independent check is the one the card names in "Done when", and more, on seeded data:

- **the action** of a turn of one block on the coefficients, written here on the arrays: ``iso``
  is unchanged by that of each averaged block, and is the mean of the full grids over the turns;
  ``iso=True`` is changed by time reversal, ``iso`` over the time block too is not
  (``TestAction``);
- **the data**: a field turned by π in space, or reversed in time, which the kernels and the
  downsamplings follow exactly on a periodic grid (``TestData``);
- **a sum over the filters of the full turn**, each map correlated with its own product kernel in
  Fourier space, nothing being read as the conjugate of another map (``TestData``);
- **one block**: the ``iso`` of its geometry (``TestOneBlock``);
- **the canonical set**, its counts and its vector (``TestSets``).

Comparisons of two float64 computations use ``[rounding.float64]`` of ``tests/tolerances.toml``,
atol relative to the largest expected value. A disagreement is a finding about the entry or the
oracle: do not change the oracle or a test to make them agree; report the case to a maintainer
(the card has no issue yet).
"""

from __future__ import annotations

import functools
import itertools
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from estel._spec import cartesian, common, tensor_prod
from tests._tolerances import ROUNDING

# In one worker: the tests share ``_case``, ``_iso`` and ``_sets``, computed once per process.
pytestmark = [pytest.mark.maths("M-ISO2"), pytest.mark.xdist_group("spec_reductions_tensor_prod")]
SCATTERING = ("S1", "S2", "S3", "S4")


def _close(actual: Any, expected: Any) -> None:
    """Equal to float64 rounding, ``[rounding.float64]`` of ``tests/tolerances.toml``, atol
    relative to the largest expected value; NaN at the same positions."""
    rtol, atol = ROUNDING["float64"]
    expected = np.asarray(expected)
    finite = np.abs(expected[~np.isnan(expected)])
    scale = float(finite.max()) if finite.size else 1.0
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * scale, equal_nan=True)


# ---------------------------------------------------------------------- the cases


def _field(seed: int, *spatial: int) -> Any:
    """Two maps of two correlated channels, the second one a mix with a shifted copy of the first,
    so that no symmetry of the cross terms is there by chance."""
    x = np.random.default_rng(seed).standard_normal((2, 2, *spatial)) + 0.5
    x[:, 1] = 0.6 * np.roll(x[:, 0], 1, axis=-1) + 0.8 * x[:, 1]
    return x


def _mask(shape: tuple[int, ...], *pixels: tuple[int, ...]) -> Any:
    out = np.zeros(shape, dtype=bool)
    for pixel in pixels:
        out[pixel] = True
    return out


# Blocks, spatial shape, periodicity, J, L, mask, norm.
CASES: dict[str, tuple[Any, ...]] = {
    "2d+1d": ((2, 1), (4, 4, 8), [True, True], [1, 2], [2, 2], None, "none"),
    "2d+1d_open_mask": (
        (2, 1),
        (8, 8, 16),
        [True, False],
        [1, 1],
        [3, 2],
        _mask((8, 8, 16), (1, 2, 3), (5, 5, 9)),
        "ref",
    ),
    "1d+2d": ((1, 2), (8, 4, 4), [True, True], [1, 1], [2, 2], None, "none"),
    "2d+1d+1d": ((2, 1, 1), (4, 4, 4, 4), [True] * 3, [1, 1, 1], [1, 2, 2], None, "none"),
    "2d+2d": ((2, 2), (4, 4, 4, 4), [True, True], [1, 1], [2, 1], None, "none"),
    "1d+1d": ((1, 1), (8, 8), [True, True], [1, 2], [1, 2], None, "none"),
    "1d+1d_L2": ((1, 1), (8, 8), [True, True], [1, 1], [2, 2], None, "none"),
}
AVERAGES: list[tuple[str, Any]] = [
    ("2d+1d", True),
    ("2d+1d", (0, 1)),
    ("2d+1d", (1,)),
    ("2d+1d_open_mask", True),
    ("2d+1d_open_mask", (1, 0)),
    ("1d+2d", True),
    ("1d+2d", (0, 1)),
    ("2d+1d+1d", True),
    ("2d+1d+1d", (0, 2)),
    ("2d+2d", True),
    ("2d+2d", (0,)),
    ("2d+2d", (1,)),
    ("1d+1d", (0,)),
    ("1d+1d", (0, 1)),
    ("1d+1d_L2", (1,)),
]


@functools.cache
def _case(name: str) -> dict[str, Any]:
    """The full grids of a case, not reduced."""
    blocks, spatial, pbc, J, L, mask, norm = CASES[name]  # noqa: N806
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ref = None
        if norm == "ref":  # that of another field: its own would make each auto S2 equal to 1
            ref = tensor_prod.spec_apply_tensor_prod(
                _field(5, *spatial), blocks, pbc, J, L, mask=mask, covering=True
            )["reference"]
        return tensor_prod.spec_apply_tensor_prod(
            _field(17, *spatial), blocks, pbc, J, L, mask=mask, norm=norm, ref=ref, covering=True
        )


@functools.cache
def _iso(name: str, iso: Any) -> dict[str, Any]:
    return tensor_prod.spec_iso_tensor_prod(_case(name), CASES[name][0], iso)


def _act(stats: dict[str, Any], blocks: Sequence[int], a: int) -> dict[str, Any]:
    """The action on the coefficients of one step of block a: a rotation by π/L_a of a 2D block,
    time reversal of a 1D block. Every filter that is a wavelet in block a moves by one
    orientation. Past the last one of a block with one sign of frequency, it comes back to the
    first with its other blocks at the opposite sign, and the filter is conjugated: the
    coefficient too when it is the last filter."""
    J, L = stats["J"], stats["L"]  # noqa: N806
    axes = tensor_prod.spec_orientation_axes_tensor_prod(L, stats["full_turn"])
    one_sign = axes[a] == (L[a] if blocks[a] == 2 else 1)
    out = dict(stats)
    for family, n_filters in common.N_SCALE_AXES.items():
        x = np.asarray(stats[family])
        scale_shape = x.shape[3 : 3 + n_filters * len(blocks)]
        turned = np.empty_like(x)
        for scales in np.ndindex(*scale_shape):
            at = (slice(None),) * 3 + scales
            term = x[at].reshape(*x.shape[:3], *(int(np.prod(axes)),) * n_filters)
            for i in range(n_filters):
                j = scales[i * len(blocks) : (i + 1) * len(blocks)]
                if j[a] == J[a]:
                    continue
                source, conjugated = [], []
                for ell in np.ndindex(*axes):
                    moved = list(ell)
                    moved[a] = (ell[a] + 1) % axes[a]
                    past = one_sign and ell[a] + 1 == axes[a]
                    for b in range(len(blocks)):
                        if past and b != a and j[b] < J[b]:
                            moved[b] = (ell[b] + axes[b] // 2) % axes[b]
                    source.append(np.ravel_multi_index(moved, axes))
                    conjugated.append(past and i == n_filters - 1)
                term = np.take(term, source, axis=3 + i)
                if i == n_filters - 1:
                    term = np.where(conjugated, np.conj(term), term)
            turned[at] = term.reshape(x[at].shape)
        out[family] = turned
    return out


def _n_steps(stats: dict[str, Any], blocks: Sequence[int], a: int) -> int:
    return 2 * stats["L"][a] if blocks[a] == 2 else 2


# ---------------------------------------------------------------------- the action


class TestAction:
    @pytest.mark.parametrize(("name", "iso"), AVERAGES, ids=str)
    def test_iso_is_unchanged_by_a_turn_of_each_averaged_block(self, name: str, iso: Any) -> None:
        blocks, expected = CASES[name][0], _iso(name, iso)
        for a in tensor_prod.spec_iso_blocks_tensor_prod(blocks, iso):
            turned = _act(_case(name), blocks, a)
            actual = tensor_prod.spec_iso_tensor_prod(turned, blocks, iso)
            for family in SCATTERING:
                _close(actual[family], expected[family])
                # The full grids are not invariant: the average does something.
                change = np.nanmax(np.abs(turned[family] - _case(name)[family]))
                assert change > 1e-3 * np.nanmax(np.abs(_case(name)[family]))

    @pytest.mark.parametrize(("name", "iso"), AVERAGES, ids=str)
    def test_iso_is_the_mean_of_the_full_grids_over_the_turns(self, name: str, iso: Any) -> None:
        """The mean over every combination of turns, applied to the whole grids one step at a
        time; read where the first filter is at 0 in the averaged blocks."""
        blocks, stats = CASES[name][0], _case(name)
        averaged = tensor_prod.spec_iso_blocks_tensor_prod(blocks, iso)
        mean = stats
        for a in averaged:
            n, turned = _n_steps(stats, blocks, a), mean
            total = {family: np.zeros_like(stats[family]) for family in SCATTERING}
            for _ in range(n):
                total = {family: total[family] + turned[family] / n for family in SCATTERING}
                turned = _act(turned, blocks, a)
            for family in SCATTERING:  # a full turn changes nothing
                _close(turned[family], mean[family])
            mean = {**stats, **total}
        for family, n_filters in common.N_SCALE_AXES.items():
            n_scale_axes = n_filters * len(blocks)
            first = tuple(0 if a in averaged else slice(None) for a in range(len(blocks)))
            expected = mean[family][(slice(None),) * (3 + n_scale_axes) + first]
            actual = _iso(name, iso)[family]
            assert actual.shape == expected.shape
            assert np.iscomplexobj(actual) == (len(averaged) < len(blocks))
            _close(actual, expected)

    @pytest.mark.parametrize("name", ["2d+1d", "2d+1d_open_mask", "1d+2d", "2d+1d+1d"])
    def test_iso_true_keeps_the_direction_of_propagation(self, name: str) -> None:
        """Time reversal, the swap of the orientations of a 1D block, changes ``iso=True``. With
        one 1D block it conjugates it: the direction is in the imaginary parts."""
        blocks, stats, iso = CASES[name][0], _case(name), _iso(name, True)
        reversed_ = tensor_prod.spec_iso_tensor_prod(_act(stats, blocks, blocks.index(1)), blocks)
        for family in SCATTERING:
            change = np.nanmax(np.abs(reversed_[family] - iso[family]))
            assert change > 1e-2 * np.nanmax(np.abs(iso[family]))
            if blocks.count(1) == 1:
                _close(reversed_[family], np.conj(iso[family]))


# ---------------------------------------------------------------------- the data


class TestData:
    @pytest.mark.parametrize(
        ("axes", "a", "iso", "conjugated"),
        [
            ((-3, -2), 0, True, False),
            ((-1,), 1, True, True),
            ((-3, -2), 0, (0, 1), False),
            ((-1,), 1, (0, 1), False),
        ],
        ids=["space-True", "time-True", "space-(0, 1)", "time-(0, 1)"],
    )
    def test_a_field_turned_by_pi_or_reversed_in_time(
        self, axes: tuple[int, ...], a: int, iso: Any, conjugated: bool
    ) -> None:
        """On a periodic grid, the field read backwards along block a goes through the kernels
        and the downsamplings exactly: a kernel read backwards is its conjugate. So ``iso=True``
        is unchanged by a turn of π in space and conjugated by time reversal, and ``iso=(0, 1)``
        is unchanged by both.

        But where one argument of the covariance went twice through the low-pass filter of block
        a and the other once, S3[J; J] and S4[j₁, J; J]: each pass shifts the map by half a pixel
        (M-LOWPASS, "The half-pixel shift"), and the reading backwards reverses the shift between
        the two. The action on the coefficients (``TestAction``) has no such exception."""
        blocks, spatial, pbc, J, L, _, _ = CASES["2d+1d"]  # noqa: N806
        flipped = tensor_prod.spec_apply_tensor_prod(
            np.flip(_field(17, *spatial), axes), blocks, pbc, J, L, norm="none", covering=True
        )
        actual, expected = (
            tensor_prod.spec_iso_tensor_prod(flipped, blocks, iso),
            _iso("2d+1d", iso),
        )
        for family, n_filters in common.N_SCALE_AXES.items():
            change = np.nanmax(np.abs(flipped[family] - _case("2d+1d")[family]))
            assert change > 1e-2 * np.nanmax(np.abs(flipped[family]))
            shifted = np.zeros(actual[family].shape[3 : 3 + n_filters * len(blocks)], dtype=bool)
            for scales in np.ndindex(*shifted.shape):
                low = [j == J[a] for j in scales[a :: len(blocks)]]
                shifted[scales] = low in ([True, True], [False, True, True])
            found = actual[family].copy()
            wanted = np.conj(expected[family]) if conjugated else expected[family].copy()
            if n_filters > 1:
                gap = np.abs(found - wanted)[:, :, :, shifted]
                assert np.nanmax(gap) > 1e-2 * np.nanmax(np.abs(wanted[:, :, :, shifted]))
            found[:, :, :, shifted] = wanted[:, :, :, shifted] = 0.0
            _close(found, wanted)

    @pytest.mark.parametrize("iso", [True, (0, 1)], ids=str)
    def test_iso_is_a_sum_over_the_filters_of_the_full_turn(self, iso: Any) -> None:
        """2D+1D at the wavelet scale of both blocks, J = (1, 1): every product of one of the
        2 L_0 kernels over [0, 2π) with one of the two 1D kernels has its own maps, so nothing is
        read as a conjugate. S3 and S4 are means over the pixels, periodic (M-COV)."""
        n_space, n_time = 6, 2  # 2 L_0 rotations with L_0 = 3, two directions of time
        x = _field(29, 4, 4, 8)
        half, time = cartesian.spec_wavelets_2d(3), cartesian.spec_wavelets_1d(2)
        axes = (-3, -2, -1)

        def correlate(y: Any, kernel: Any) -> Any:
            wrapped = np.zeros(y.shape[-3:], dtype=complex)
            for m in np.ndindex(*kernel.shape):
                wrapped[tuple((i - 2) % n for i, n in zip(m, wrapped.shape, strict=True))] += (
                    kernel[m]
                )
            transfer = np.fft.ifftn(wrapped) * wrapped.size  # Σ_m ψ[m] y[n + m]
            return np.fft.ifftn(np.fft.fftn(y, axes=axes) * transfer, axes=axes)

        # A kernel turned by π is the kernel read backwards.
        space = np.concatenate([half, half[:, ::-1, ::-1]])
        kernels = [np.multiply.outer(a, b) for a in space for b in time]
        w = np.stack([correlate(x, kernel) for kernel in kernels], axis=2)
        v = np.stack([correlate(np.abs(w), kernel) for kernel in kernels], axis=3)
        w = w.reshape(2, 2, n_space, n_time, 4, 4, 8)
        v = v.reshape(2, 2, n_space, n_time, n_space, n_time, 4, 4, 8)  # (…, m1, s1, m3, s3)
        stats = tensor_prod.spec_apply_tensor_prod(
            x, (2, 1), [True, True], [1, 1], [3, 2], norm="none", standardize=False, covering=True
        )
        reduced = tensor_prod.spec_iso_tensor_prod(stats, (2, 1), iso)
        flips = (0,) if iso is True else (0, 1)
        n_terms = n_space * len(flips)
        firsts = (0, 1) if iso is True else (0,)
        for c1, c2 in itertools.product(range(2), repeat=2):
            s3 = np.zeros((2, len(firsts), 3, 2), dtype=complex)
            s4 = np.zeros((2, len(firsts), 3, 2, 3, 2), dtype=complex)
            for g, f in itertools.product(range(n_space), flips):
                for (i, s1), d3, s_3 in itertools.product(enumerate(firsts), range(3), range(2)):
                    last = ((g + d3) % n_space, (s_3 + f) % 2)
                    arm = v[:, c1, g, (s1 + f) % 2, *last]
                    term = arm * np.conj(w[:, c2, *last])
                    s3[:, i, d3, s_3] += term.mean(axis=axes) / n_terms
                    for d2, s_2 in itertools.product(range(3), range(2)):
                        other = v[:, c2, (g + d2) % n_space, (s_2 + f) % 2, *last]
                        term = arm * np.conj(other)
                        s4[:, i, d2, s_2, d3, s_3] += term.mean(axis=axes) / n_terms
            for family, expected in (("S3", s3), ("S4", s4)):
                n_scale_axes = 2 * common.N_SCALE_AXES[family]
                actual = reduced[family][(slice(None), c1, c2, *(0,) * n_scale_axes)]
                _close(actual.reshape(expected.shape), expected)


# ---------------------------------------------------------------------- one block


class TestOneBlock:
    @pytest.mark.parametrize("L", [1, 3, 4])
    def test_a_2d_block_has_the_iso_of_2d_data(self, L: int) -> None:  # noqa: N803
        """LF26, "Done when": LF32's reductions of the 2D statistics, bit for bit on the same
        full grids; and the sum of the products, taken for one block, gives them to rounding."""
        stats = tensor_prod.spec_apply_tensor_prod(
            _field(3, 8, 8), (2,), [True], [2], [L], norm="none", covering=True
        )
        expected = common.spec_iso_conjugation(stats, rotation=True)
        general = tensor_prod._iso_average(stats, (2,), [0])
        for family in SCATTERING:
            for iso in (True, (0,)):
                actual = tensor_prod.spec_iso_tensor_prod(stats, (2,), iso)[family]
                np.testing.assert_array_equal(actual, expected[family])
            assert not np.iscomplexobj(general[family])
            _close(general[family], expected[family])
        sets = tensor_prod.spec_canonical_sets_iso_tensor_prod((2,), [2], [L], True, 2)
        general_sets = tensor_prod._iso_sets((2,), [2], [L], [0], 2, None, None)
        for family in SCATTERING:
            for key in ("exists", "kept", "source", "conjugated", "real"):
                np.testing.assert_array_equal(general_sets[family][key], sets[family][key])

    @pytest.mark.parametrize("L", [1, 2])
    def test_a_1d_block_has_the_iso_of_1d_data(self, L: int) -> None:  # noqa: N803
        """``True`` averages nothing and gives the statistics of L = 1; its time reversal, asked
        by position, gives their real parts."""
        x = _field(4, 16)
        stats = tensor_prod.spec_apply_tensor_prod(
            x, (1,), [True], [2], [L], norm="none", covering=True
        )
        expected = common.spec_iso_conjugation(
            cartesian.spec_apply(x, 1, True, None, 2, 1, norm="none"), rotation=False
        )
        iso = tensor_prod.spec_iso_tensor_prod(stats, (1,), True)
        reversed_ = tensor_prod.spec_iso_tensor_prod(stats, (1,), (0,))
        for family, n_axes in common.N_ORIENTATION_AXES.items():
            _close(iso[family], expected[family])
            first: Any = (..., *(slice(1),) * (n_axes - 1))
            _close(reversed_[family][first], expected[family].real)
        sets = tensor_prod.spec_canonical_sets_iso_tensor_prod((1,), [2], [L], True, 2)
        wanted = common.spec_canonical_sets_reduced(2, 1, False, 2, iso=True)
        for family in SCATTERING:
            for key, value in wanted[family].items():
                np.testing.assert_array_equal(sets[family][key], value)


# ---------------------------------------------------------------------- the canonical sets


@functools.cache
def _sets(name: str, iso: Any) -> dict[str, dict[str, Any]]:
    blocks, _, _, J, L, _, _ = CASES[name]  # noqa: N806
    full_turn = tensor_prod.spec_full_turn_blocks_tensor_prod(blocks)
    return tensor_prod.spec_canonical_sets_iso_tensor_prod(
        blocks, J, L, iso, 2, full_turn=full_turn
    )


def _n_reals(entry: dict[str, Any]) -> int:
    return int((entry["kept"] * (2 - entry["real"])).sum())


class TestSets:
    @pytest.mark.parametrize(("name", "iso"), AVERAGES, ids=str)
    def test_entry_left_out_is_given_by_its_kept_entry(self, name: str, iso: Any) -> None:
        reduced, sets = _iso(name, iso), _sets(name, iso)
        for family in SCATTERING:
            x, entry = np.asarray(reduced[family]), sets[family]
            assert entry["exists"].shape == x.shape[1:]
            assert not (~np.isnan(x) & ~entry["exists"][None]).any()
            flat = x.reshape(x.shape[0], -1)
            where = np.flatnonzero(entry["exists"].reshape(-1))
            source = entry["source"].reshape(-1)[where]
            assert entry["kept"].reshape(-1)[source].all()
            assert (source <= where).all()  # the first of its group, in the row-major order
            conjugated = entry["conjugated"].reshape(-1)[where][None]
            kept = flat[:, source]
            _close(flat[:, where], np.where(conjugated, np.conj(kept), kept))
            real = flat[:, entry["real"].reshape(-1)]
            tolerance = ROUNDING["float64"][1] * np.nanmax(np.abs(x))
            assert np.nanmax(np.abs(real.imag), initial=0.0) <= tolerance

    @pytest.mark.parametrize(("name", "iso"), AVERAGES, ids=str)
    def test_kept_entries_have_distinct_values(self, name: str, iso: Any) -> None:
        """Up to a conjugation, and none is real unless its set says so: nothing more could be
        left out. Two entries are equal by a symmetry when they are on both maps: among a
        thousand real entries, two can be within the tolerance on one map by chance."""
        reduced, sets = _iso(name, iso), _sets(name, iso)
        for family in SCATTERING:
            x = np.asarray(reduced[family]).reshape(2, -1)
            present = sets[family]["kept"].reshape(-1) & ~np.isnan(x).any(axis=0)
            kept, real = x[:, present], sets[family]["real"].reshape(-1)[present]
            tolerance = ROUNDING["float64"][0] * np.abs(kept).max()
            values = kept.real + 1j * np.abs(kept.imag)
            distances = np.abs(values[:, :, None] - values[:, None, :]).max(axis=0)
            np.fill_diagonal(distances, np.inf)
            assert distances.min() > tolerance, family
            imaginary = np.abs(kept.imag[:, ~real]).max(axis=0)
            assert imaginary.min(initial=np.inf) > tolerance, family

    @pytest.mark.parametrize(("name", "iso"), AVERAGES, ids=str)
    def test_closed_forms_equal_the_sets(self, name: str, iso: Any) -> None:
        blocks, _, _, J, L, _, _ = CASES[name]  # noqa: N806
        full_turn = tensor_prod.spec_full_turn_blocks_tensor_prod(blocks)
        counts = tensor_prod.spec_canonical_counts_iso_tensor_prod(blocks, J, L, iso, full_turn)
        for family in SCATTERING:
            kept, real = _sets(name, iso)[family]["kept"], _sets(name, iso)[family]["real"]
            auto, cross = counts["auto"][family], counts["cross"][family]
            assert (kept[0, 0].sum(), (kept * (2 - real))[0, 0].sum()) == (
                auto["kept"],
                auto["floats"],
            )
            both = kept[0, 1].sum() + kept[1, 0].sum()
            assert (both, _n_reals(_sets(name, iso)[family]) - 2 * auto["floats"]) == (
                cross["kept"],
                cross["floats"],
            )

    @pytest.mark.parametrize("name", list(CASES))
    def test_no_averaged_block_gives_the_statistics_and_their_set(self, name: str) -> None:
        """``iso=()``, and ``iso=True`` on 1D blocks alone: M-CANON."""
        blocks, _, _, J, L, _, _ = CASES[name]  # noqa: N806
        full_turn = tensor_prod.spec_full_turn_blocks_tensor_prod(blocks)
        expected = tensor_prod.spec_canonical_sets_tensor_prod(blocks, J, L, 2, None, full_turn)
        iso = () if 2 in blocks else True
        for family in SCATTERING:
            np.testing.assert_array_equal(_iso(name, iso)[family], _case(name)[family])
            for key, value in expected[family].items():
                np.testing.assert_array_equal(_sets(name, iso)[family][key], value)

    @pytest.mark.parametrize("iso", [True, (0, 1)], ids=str)
    def test_the_vector_holds_the_kept_entries(self, iso: Any) -> None:
        vector = common.spec_flatten_canonical(
            _iso("2d+1d", iso), _sets("2d+1d", iso), keep_batch_dim=True
        )
        assert vector.shape == (2, 4 + sum(_n_reals(e) for e in _sets("2d+1d", iso).values()))

    @pytest.mark.parametrize(
        ("blocks", "J", "iso", "expected"),
        [
            # The table of the entry, for one channel, `mean` and `var` included: the canonical
            # entries and the reals of `to_vector`.
            ((2,), [4], True, (358, 358)),
            ((2, 1), [4, 6], True, (89404, 174268)),
            ((2, 1), [4, 6], (0, 1), (89404, 89404)),
            ((2, 1, 1), [4, 6, 2], True, (4360468, 8649254)),
            ((2, 1, 1), [4, 6, 2], (0, 1, 2), (2231935, 2231935)),
            ((2, 2), [2, 2], True, (15318, 15318)),
        ],
        ids=str,
    )
    def test_counts_of_the_table(
        self,
        blocks: tuple[int, ...],
        J: list[int],  # noqa: N803
        iso: Any,
        expected: tuple[int, int],
    ) -> None:
        L = tensor_prod.spec_default_orientations_tensor_prod(blocks)  # noqa: N806
        full_turn = tensor_prod.spec_full_turn_blocks_tensor_prod(blocks)
        counts = tensor_prod.spec_canonical_counts_iso_tensor_prod(blocks, J, L, iso, full_turn)
        found = [2 + sum(counts["auto"][f][key] for f in SCATTERING) for key in ("kept", "floats")]
        assert tuple(found) == expected


# ---------------------------------------------------------------------- the argument


class TestBlocks:
    @pytest.mark.parametrize(
        ("blocks", "iso", "expected"),
        [
            ((2, 1), False, []),
            ((2, 1), True, [0]),
            ((1, 2, 2), True, [1, 2]),
            ((1, 1), True, []),
            ((2, 1), (1, 0), [0, 1]),
            ((2, 1), [1], [1]),
            ((2, 1), (), []),
        ],
        ids=str,
    )
    def test_the_blocks_averaged(
        self, blocks: tuple[int, ...], iso: Any, expected: list[int]
    ) -> None:
        assert tensor_prod.spec_iso_blocks_tensor_prod(blocks, iso) == expected

    @pytest.mark.parametrize("iso", [(2,), (-1,), (0, 0)], ids=str)
    def test_a_position_that_is_not_a_block(self, iso: Any) -> None:
        with pytest.raises(ValueError, match="between 0 and 1"):
            tensor_prod.spec_iso_blocks_tensor_prod((2, 1), iso)

    @pytest.mark.parametrize("iso", [(True, False), [np.True_]], ids=str)
    def test_a_flag_per_block_is_refused(self, iso: Any) -> None:
        with pytest.raises(ValueError, match="not one flag per block"):
            tensor_prod.spec_iso_blocks_tensor_prod((2, 1), iso)

    @pytest.mark.parametrize(
        ("blocks", "L", "iso", "advice"),
        [
            ((2, 1), [4, 1], True, "with covering=True"),
            ((2, 2), [2, 2], True, "with covering=True"),
            ((1, 1), [1, 1], (0,), "in every 1D block but one"),
        ],
        ids=str,
    )
    def test_filters_that_are_not_computed(
        self,
        blocks: tuple[int, ...],
        L: list[int],  # noqa: N803
        iso: Any,
        advice: str,
    ) -> None:
        """Two blocks with one sign of frequency each: a turn of one of them by π needs the other
        sign of the other."""
        with pytest.raises(ValueError, match=advice):
            tensor_prod.spec_canonical_counts_iso_tensor_prod(blocks, [1, 1], L, iso)
