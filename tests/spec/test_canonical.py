"""The oracle of the canonical coefficient set, M-CANON (``docs/maths.md`` §1.16; register card
LF20), with its independent check.

The independent check is the one the card names in "Done when", and M-CANON in "Checked by", on
seeded data in every geometry:

- **each entry left out** equals the conjugate, or the copy, of the kept entry that the sets
  name, to rounding, and each entry real by construction has a null imaginary part
  (``test_entry_left_out_is_the_conjugate_or_the_copy_of_a_kept_entry``);
- **the kept entries have distinct values**, up to a conjugation, beyond the rounding
  tolerance: with the check above, two entries are equal if and only if the sets put them in
  one group, so nothing kept repeats another entry, and nothing more could be left out
  (``test_kept_entries_have_distinct_values``);
- **the counts** of the closed forms equal those of the sets built entry by entry, and the
  numbers of the table of M-CANON (``TestCounts``);
- **the vector**: its squared distance between two fields equals the complex loss of M-SYN-LOSS
  on the canonical set, computed here from the full grids (``TestVector``).

The statistics are those of the oracle of each geometry: ``spec_apply``, ``spec_apply_healpix``
and ``spec_apply_tensor_prod`` return the full grids, which do not come from the functions tested
here; only their option ``flatten``, not used here, calls them. Comparisons of two float64
computations use ``[rounding.float64]`` of ``tests/tolerances.toml``, atol relative to the largest
expected value.

A disagreement is a finding about the entry or the oracle: do not change the oracle or a test to
make them agree; report the case on the card's issue.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from estel._spec import cartesian, common, healpix, tensor_prod
from tests._tolerances import ROUNDING

# In one worker: the tests share ``_case``, computed once per process.
pytestmark = [pytest.mark.maths("M-CANON"), pytest.mark.xdist_group("spec_canonical")]
SCATTERING = ("S1", "S2", "S3", "S4")
WEIGHTS = {"S3": 3.5, "S4": 3.5**2}
"""The weights of M-SYN-LOSS."""


def _close(actual: Any, expected: Any) -> None:
    """Equal to float64 rounding, ``[rounding.float64]`` of ``tests/tolerances.toml``, atol
    relative to the largest expected value; NaN at the same positions."""
    rtol, atol = ROUNDING["float64"]
    expected = np.asarray(expected)
    finite = np.abs(expected[~np.isnan(expected)])
    scale = float(finite.max()) if finite.size else 1.0
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * scale, equal_nan=True)


# ---------------------------------------------------------------------- the cases
#
# Small fields of two correlated channels and two batch elements, in every geometry: periodic and
# not, with and without a mask. Each case is (statistics, sets, J, L, conjugate): the full grids
# of the oracle of its geometry, without normalisation unless said, and its canonical sets.


def _field(seed: int, *spatial: int) -> Any:
    x = np.random.default_rng(seed).standard_normal((2, 2, *spatial)) + 0.5
    x[:, 1] = 0.6 * x[:, 0] + 0.8 * x[:, 1]
    return x


def _mask(shape: tuple[int, ...], *pixels: tuple[int, ...]) -> Any:
    out = np.zeros(shape, dtype=bool)
    for pixel in pixels:
        out[pixel] = True
    return out


Case = tuple[dict[str, Any], dict[str, dict[str, Any]], list[int], list[int], list[bool]]


def _cartesian(
    ndim: int,
    size: int,
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    pbc: bool,
    mask: Any = None,
    norm: str = "none",
    cross_matrix: Any = None,
) -> Case:
    x = _field(11 + ndim + L, *(size,) * ndim)
    ref = None
    if norm == "ref":  # the reference of another field, as the loss of a synthesis uses it
        other = _field(5, *(size,) * ndim)  # another seed than that of x, above
        ref = cartesian.spec_apply(other, ndim, pbc, mask, J, L, norm="self")["reference"]
    stats = cartesian.spec_apply(
        x, ndim, pbc, mask, J, L, norm=norm, ref=ref, cross_matrix=cross_matrix
    )
    sets = cartesian.spec_canonical_sets_cartesian(ndim, J, L, 2, cross_matrix)
    return stats, sets, [J], [L], [ndim == 1 and L == 2]


def _tensor_prod(
    blocks: list[int],
    spatial: tuple[int, ...],
    J: list[int],  # noqa: N803
    L: list[int],  # noqa: N803
    pbc: list[bool],
    mask: Any = None,
) -> Case:
    x = _field(23 + len(spatial), *spatial)
    stats = tensor_prod.spec_apply_tensor_prod(x, blocks, pbc, J, L, mask=mask, norm="none")
    sets = tensor_prod.spec_canonical_sets_tensor_prod(blocks, J, L, 2)
    return stats, sets, J, L, tensor_prod.spec_conjugate_blocks_tensor_prod(blocks, L)


def _healpix() -> Case:
    x = _field(31, 12 * 8 * 8)
    mask = _mask((12 * 8 * 8,), (5,), (6,), (300,))
    stats = healpix.spec_apply_healpix(x, mask=mask, J=2, L=4, norm="none")
    return stats, healpix.spec_canonical_sets_healpix(2, 4, 2), [2], [4], [False]


CASES: dict[str, Callable[[], Case]] = {
    "2d_periodic": lambda: _cartesian(2, 16, 2, 4, True),
    "2d_open_mask_normalised": lambda: _cartesian(
        2, 16, 2, 4, False, _mask((16, 16), (3, 4), (3, 5), (9, 12)), norm="ref"
    ),
    "2d_cross_pair_alone": lambda: _cartesian(
        2, 16, 2, 4, True, cross_matrix=[[False, True], [False, True]]
    ),
    "1d_L1": lambda: _cartesian(1, 32, 3, 1, True),
    "1d_L2": lambda: _cartesian(1, 32, 3, 2, True),
    "1d_L2_open_mask": lambda: _cartesian(1, 32, 3, 2, False, _mask((32,), (7,), (20,))),
    "healpix_mask": _healpix,
    "2d+1d": lambda: _tensor_prod([2, 1], (8, 8, 8), [1, 1], [4, 2], [True, False]),
    "1d+2d_mask": lambda: _tensor_prod(
        [1, 2], (8, 8, 8), [1, 1], [2, 4], [False, True], _mask((8, 8, 8), (2, 3, 4), (5, 1, 1))
    ),
    "1d+1d": lambda: _tensor_prod([1, 1], (8, 16), [1, 2], [2, 2], [True, True]),
    "1d+1d_L2_L1": lambda: _tensor_prod([1, 1], (8, 8), [1, 1], [2, 1], [True, False]),
    # The convention of LF63 for products of 1D blocks: L = 1 in the first of them.
    "1d+1d_L1_L2": lambda: _tensor_prod([1, 1], (8, 8), [1, 1], [1, 2], [False, True]),
    "1d+1d+1d": lambda: _tensor_prod(
        [1, 1, 1], (8, 8, 8), [1, 1, 1], [2, 2, 2], [True, False, True]
    ),
}


@functools.cache
def _case(name: str) -> Case:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return CASES[name]()


def _rebuilt(x: Any, entry: dict[str, Any]) -> tuple[Any, Any, Any]:
    """The entries of one family that exist, as computed and as rebuilt from their kept
    entries (M-CANON, "Rebuilding an entry left out"), with their positions in the grid."""
    flat = np.asarray(x).reshape(np.shape(x)[0], -1)
    where = np.flatnonzero(entry["exists"].reshape(-1))
    source = entry["source"].reshape(-1)[where]
    conjugated = entry["conjugated"].reshape(-1)[where]
    kept = flat[:, source]
    return flat[:, where], np.where(conjugated[None], np.conj(kept), kept), where


# ---------------------------------------------------------------------- the sets


@pytest.mark.parametrize("name", list(CASES))
def test_entry_left_out_is_the_conjugate_or_the_copy_of_a_kept_entry(name: str) -> None:
    stats, sets, *_ = _case(name)
    left_out = conjugates = 0
    for family in SCATTERING:
        entry = sets[family]
        x = np.asarray(stats[family])
        assert entry["exists"].shape == x.shape[1:]
        # Nothing is computed outside the set that M-CANON starts from.
        assert not (~np.isnan(x) & ~entry["exists"][None]).any()
        actual, expected, where = _rebuilt(x, entry)
        _close(actual, expected)
        # A source is a kept entry, and a kept entry is its own source.
        flat = {key: value.reshape(-1) for key, value in entry.items()}
        assert flat["kept"][flat["source"][where]].all()
        assert (flat["source"][flat["kept"]] == np.flatnonzero(flat["kept"])).all()
        assert not (flat["kept"] & ~flat["exists"]).any()
        assert (flat["source"][~flat["exists"]] == -1).all()
        # Real by construction: a null imaginary part, and no conjugation to speak of.
        real = x.reshape(x.shape[0], -1)[:, flat["real"]]
        scale = np.nanmax(np.abs(x))
        assert np.nanmax(np.abs(real.imag), initial=0.0) <= ROUNDING["float64"][1] * scale
        assert not (flat["real"] & flat["conjugated"]).any()
        left_out += int((flat["exists"] & ~flat["kept"]).sum())
        conjugates += int(flat["conjugated"].sum())
    # Every case leaves entries out, some of them conjugates: the check is not empty.
    assert left_out > 0
    assert conjugates > 0


@pytest.mark.parametrize("name", list(CASES))
def test_kept_entries_have_distinct_values(name: str) -> None:
    """No two kept entries of a family are equal, up to a conjugation: the closest two differ by
    more than the relative tolerance within which the test above finds an entry left out equal
    to its kept entry (``[rounding.float64]``, of the largest coefficient of the family). So two
    entries are equal if and only if the sets give them the same source: no group could be
    larger."""
    stats, sets, *_ = _case(name)
    for family in SCATTERING:
        x = np.asarray(stats[family])[0].reshape(-1)
        kept = x[sets[family]["kept"].reshape(-1) & ~np.isnan(x)]
        values = kept.real + 1j * np.abs(kept.imag)  # a value and its conjugate are one
        closest = np.inf
        for start in range(0, values.size, 256):  # by blocks of rows, to stay small in memory
            distances = np.abs(values[start : start + 256, None] - values[None, :])
            rows = np.arange(distances.shape[0])
            distances[rows, start + rows] = np.inf  # not an entry with itself
            closest = min(closest, float(distances.min()))
        assert closest > ROUNDING["float64"][0] * np.abs(values).max(), family


def test_one_dimension_with_two_orientations_keeps_the_set_of_one() -> None:
    """In 1D with L = 2 only l = 0 is kept, and the kept entries are those of L = 1, with their
    values (M-CANON, "1D"; LF32, question 2)."""
    x = _field(41, 32)
    one = cartesian.spec_apply(x, 1, False, None, 3, 1, norm="none")
    two = cartesian.spec_apply(x, 1, False, None, 3, 2, norm="none")
    sets_one = cartesian.spec_canonical_sets_cartesian(1, 3, 1, 2)
    sets_two = cartesian.spec_canonical_sets_cartesian(1, 3, 2, 2)
    for family, n_axes in common.N_ORIENTATION_AXES.items():
        first: Any = (..., *(0,) * n_axes)
        assert not np.delete(sets_two[family]["kept"], 0, axis=-1).any()
        assert (sets_two[family]["kept"][first] == sets_one[family]["kept"][first]).all()
        assert (sets_two[family]["real"][first] == sets_one[family]["real"][first]).all()
    _close(
        common.spec_flatten_canonical(two, sets_two), common.spec_flatten_canonical(one, sets_one)
    )


@pytest.mark.parametrize(
    ("j", "ell", "J", "conjugate", "expected"),
    [
        # 1D with L = 2: l = 1 is the conjugate filter; the low-pass scale has l = 0 alone.
        ((0,), (1,), (3,), (True,), ((0,), True)),
        ((0,), (0,), (3,), (True,), ((0,), False)),
        ((3,), (0,), (3,), (True,), ((0,), False)),
        # 2D, HEALPix, 1D with L = 1: no conjugate among the filters.
        ((1,), (3,), (3,), (False,), ((3,), False)),
        # 2D+1D: paired only where the 2D block is at its low-pass scale.
        ((0, 1), (2, 1), (2, 2), (False, True), ((2, 1), False)),
        ((2, 1), (0, 1), (2, 2), (False, True), ((0, 0), True)),
        # 1D+1D: the first block at a wavelet scale has l = 0; every such block is turned.
        ((0, 1), (1, 0), (2, 2), (True, True), ((0, 1), True)),
        ((0, 1), (0, 1), (2, 2), (True, True), ((0, 1), False)),
        ((2, 1), (0, 1), (2, 2), (True, True), ((0, 0), True)),
        ((0, 2), (1, 0), (2, 2), (True, True), ((0, 0), True)),
        ((2, 2), (0, 0), (2, 2), (True, True), ((0, 0), False)),
        # A 1D block with L = 1 beside one with L = 2: paired where the first is low-pass.
        ((0, 0), (1, 0), (2, 2), (True, False), ((1, 0), False)),
        ((0, 2), (1, 0), (2, 2), (True, False), ((0, 0), True)),
        # The convention of LF63, L = (1, 2), has the flags of 2D+1D above: paired only where
        # the first block is at its low-pass scale.
        ((0, 1), (0, 1), (2, 2), (False, True), ((0, 1), False)),
    ],
)
def test_kept_orientation(
    j: tuple[int, ...],
    ell: tuple[int, ...],
    J: tuple[int, ...],  # noqa: N803
    conjugate: tuple[bool, ...],
    expected: tuple[tuple[int, ...], bool],
) -> None:
    assert common.spec_canonical_orientation(j, ell, J, conjugate) == expected


def test_sets_say_what_to_pass() -> None:
    for function in (common.spec_canonical_sets, common.spec_canonical_counts):
        with pytest.raises(ValueError, match="Pass one entry per block"):
            function([2, 2], [4], [False, False])
        with pytest.raises(ValueError, match="Pass conjugate False"):
            function([2], [4], [True])
    with pytest.raises(ValueError, match="Pass one entry per block"):
        common.spec_canonical_orientation((0, 1), (0,), (2, 2), (True, True))


# ---------------------------------------------------------------------- the counts


class TestCounts:
    @pytest.mark.parametrize("name", list(CASES))
    def test_closed_forms_equal_the_sets(self, name: str) -> None:
        """Two channels: twice an auto term and one cross pair, or the cross pair and one auto
        term in the case whose ``cross_matrix`` leaves out the auto term of channel 0."""
        _, sets, n_scales, n_orient, conjugate = _case(name)
        counts = common.spec_canonical_counts(n_scales, n_orient, conjugate)
        n_auto = 1 if name == "2d_cross_pair_alone" else 2
        for family in SCATTERING:
            entry = sets[family]
            found = {
                "full": entry["exists"].sum(),
                "kept": entry["kept"].sum(),
                "floats": (entry["kept"] * (2 - entry["real"])).sum(),
            }
            for key, value in found.items():
                expected = n_auto * counts["auto"][family][key] + counts["cross"][family][key]
                assert value == expected, (family, key)

    def test_periodic_data_hold_every_entry(self) -> None:
        """On periodic 2D data nothing is NaN but what does not exist: the finite entries of the
        statistics are those the counts start from, those of M-LOWPASS."""
        stats, sets, *_ = _case("2d_periodic")
        for family in SCATTERING:
            assert (~np.isnan(stats[family][0]) == sets[family]["exists"]).all()

    @pytest.mark.parametrize(
        ("J", "L", "conjugate", "auto", "cross"),
        [
            # (computed since LF6, canonical, reals of to_vector), for one channel with mean and
            # var, and for one cross pair: the table of M-CANON, "Counts", but its row with
            # L = 8, computed outside the tests (golden rule 13: L ≤ 4 here).
            ([4], [4], [False], (1670, 1406, 2446), (3302, 2597, 4869)),
            ([6], [4], [False], (4358, 3818, 6898), (8662, 7221, 13765)),
            ([8], [4], [False], (8966, 8054, 14870), (17862, 15429, 29701)),
            ([4], [1], [False], (62, 62, 82), (110, 95, 153)),
            ([4], [2], [True], (278, 62, 82), (534, 95, 153)),
            ([6], [2], [True], (670, 128, 184), (1310, 210, 355)),
            ([2, 2], [4, 2], [False, True], (16398, 12236, 22688), (32702, 23472, 45327)),
            ([4, 6], [4, 2], [False, True], (811678, 711528, 1390464), (1622910, 1406194, 2780707)),
            (
                [4, 6, 2],
                [4, 2, 2],
                [False, True, True],
                (39203270, 34843340, 69135262),
                (78404326, 69406549, 138269445),
            ),
            ([4, 6], [2, 2], [True, True], (118894, 15612, 28692), (237550, 29884, 57319)),
        ],
    )
    def test_table_of_the_entry(
        self,
        J: list[int],  # noqa: N803
        L: list[int],  # noqa: N803
        conjugate: list[bool],
        auto: tuple[int, int, int],
        cross: tuple[int, int, int],
    ) -> None:
        counts = common.spec_canonical_counts(J, L, conjugate)
        for position, key in enumerate(("full", "kept", "floats")):
            assert 2 + sum(counts["auto"][f][key] for f in SCATTERING) == auto[position]
            assert sum(counts["cross"][f][key] for f in SCATTERING) == cross[position]

    @pytest.mark.parametrize(("J", "L"), [(2, 4), (4, 4), (5, 3), (6, 1)])
    def test_single_domain_formula(self, J: int, L: int) -> None:  # noqa: N803
        """The closed form of M-CANON, "2D and HEALPix", and what a cross pair leaves out; S1, S2
        and S3 keep the counts of M-LOWPASS."""
        counts = common.spec_canonical_counts([J], [L], [False])
        pairs = J * (J + 1) // 2
        s3 = L**2 * pairs + J * L + 1
        s4 = L**3 * J * (J + 1) * (J + 2) // 6 + s3
        auto, cross = counts["auto"], counts["cross"]
        assert auto["S4"]["full"] == s4
        assert auto["S4"]["kept"] == s4 - L * (L - 1) // 2 * (L * pairs + J)
        assert cross["S4"]["kept"] == 2 * s4 - (L**3 * pairs + J * L**2 + 1)
        assert auto["S3"]["kept"] == auto["S3"]["full"] == s3
        assert auto["S1"]["kept"] == auto["S2"]["kept"] == J * L + 1


# ---------------------------------------------------------------------- the vector


def _weighted(stats: dict[str, Any]) -> dict[str, Any]:
    return {k: v * WEIGHTS.get(k, 1.0) for k, v in stats.items() if k in common.FAMILIES}


class TestVector:
    @pytest.mark.parametrize("name", list(CASES))
    def test_squared_distance_is_the_complex_loss_on_the_canonical_set(self, name: str) -> None:
        """The loss of M-SYN-LOSS between the two batch elements, three ways: the squared
        distance of their vectors; the sum over the kept entries of the squared moduli of their
        differences, from the full grids; and the same sum over every entry that exists, each
        divided by the size of its group, which does not depend on which entry is kept."""
        stats, sets, *_ = _case(name)
        weighted = _weighted(stats)
        vectors = common.spec_flatten_canonical(weighted, sets, keep_batch_dim=True)
        assert vectors.dtype == np.float64
        distance = float(((vectors[0] - vectors[1]) ** 2).sum())
        on_kept = on_groups = 0.0
        for family in common.FAMILIES:
            x = np.asarray(weighted[family])
            difference = np.abs(x[0] - x[1]).reshape(-1) ** 2
            if family not in sets:
                on_kept += difference.sum()
                on_groups += difference.sum()
                continue
            flat = {key: value.reshape(-1) for key, value in sets[family].items()}
            finite = ~np.isnan(difference)
            on_kept += difference[flat["kept"] & finite].sum()
            where = np.flatnonzero(flat["exists"] & finite)
            sizes = np.bincount(flat["source"][where], minlength=difference.size)
            on_groups += (difference[where] / sizes[flat["source"][where]]).sum()
        _close(distance, on_kept)
        _close(distance, on_groups)

    @pytest.mark.parametrize("name", ["2d_periodic", "1d+1d", "2d+1d"])
    def test_entries_in_the_order_of_the_grid(self, name: str) -> None:
        """The vector, entry by entry: the families in the order of M-FLAT, the batch flattened
        with each family, the kept entries in the row-major order of the grid, one real for an
        entry real by construction, two for any other."""
        stats, sets, *_ = _case(name)
        expected: list[float] = []
        for family in common.FAMILIES:
            x = np.asarray(stats[family])
            for b in range(x.shape[0]):
                for index in np.ndindex(*x.shape[1:]):
                    value = x[(b, *index)]
                    if family not in sets:
                        expected.append(float(value))
                    elif sets[family]["kept"][index] and not np.isnan(value):
                        expected.append(value.real)
                        if not sets[family]["real"][index]:
                            expected.append(value.imag)
        vector = common.spec_flatten_canonical(stats, sets)
        np.testing.assert_array_equal(vector, np.array(expected))
        n_floats = sum((s["kept"] * (2 - s["real"])).sum() for s in sets.values())
        assert vector.shape == (2 * (2 * 2 + n_floats),)

    def test_options_of_the_flattening(self) -> None:
        """``keep_batch_dim``, ``mean_along_batch`` and ``mask_st`` act as in M-FLAT."""
        stats, sets, *_ = _case("2d_periodic")
        rows = common.spec_flatten_canonical(stats, sets, keep_batch_dim=True)
        assert rows.shape[0] == 2
        mean = {k: np.asarray(stats[k]).mean(axis=0, keepdims=True) for k in common.FAMILIES}
        averaged = common.spec_flatten_canonical(stats, sets, mean_along_batch=True)
        np.testing.assert_array_equal(averaged, common.spec_flatten_canonical(mean, sets))
        _close(averaged, rows.mean(axis=0))
        keep = np.arange(averaged.size) % 3 == 0
        selected = common.spec_flatten_canonical(stats, sets, mean_along_batch=True, mask_st=keep)
        np.testing.assert_array_equal(selected, averaged[keep])
        with pytest.raises(ValueError, match="its length must be the vector's"):
            common.spec_flatten_canonical(stats, sets, mask_st=keep)
        with pytest.raises(ValueError, match="build the sets with the channels"):
            common.spec_flatten_canonical(stats, _case("1d_L1")[1])

    def test_spectrum_gives_one_real_per_entry(self) -> None:
        """PS, when the statistics hold it, comes last, every entry kept and real (M-CANON,
        "Real entries"; M-PS-2D, "Channel pairs and layout")."""
        x = _field(43, 16, 16)
        stats = cartesian.spec_apply(x, 2, True, None, 2, 4, norm="none", compute_PS=True)
        sets = cartesian.spec_canonical_sets_cartesian(2, 2, 4, 2)
        without = {k: v for k, v in stats.items() if k != "PS"}
        vector = common.spec_flatten_canonical(stats, sets, keep_batch_dim=True)
        head = common.spec_flatten_canonical(without, sets, keep_batch_dim=True)
        spectrum = np.asarray(stats["PS"]).reshape(2, -1)
        finite = ~np.isnan(spectrum[0])
        np.testing.assert_array_equal(vector[:, : head.shape[1]], head)
        np.testing.assert_array_equal(vector[:, head.shape[1] :], spectrum[:, finite].real)
        assert np.abs(spectrum[:, finite].imag).max() == 0.0
