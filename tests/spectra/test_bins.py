"""The bins of the power spectrum and the Bessel function J₀ of the library (task T4.1,
issue #24; LF10, LF49; maths.md §1.9, §1.19, §2.7; decision on #149).

The bins of 2D and 1D data are compared with the oracle here, and the band, the centres and the
borders of 2D data with STL's in ``tests/parity/test_spectrum.py``. Also here: J₀, which the library
implements in NumPy without SciPy and without the oracle's code, against its power series summed
exactly in ``decimal``, to the absolute 1e-12 of §1.9, on [0, 256 π] (images up to 512 pixels), at
the boundaries of its three regions (8 and 25), the first zeros, the neighbourhood of x = 5, and
points spread over the range.
"""

from __future__ import annotations

import math
import tracemalloc
from decimal import Decimal, localcontext

import numpy as np
import pytest

from estel import Data1D, Data2D
from estel._spec import spectra
from estel.spectra._bins import bessel_j0, log_gaussian_bins_cartesian

pytestmark = pytest.mark.maths("M-PS-2D")
TOLERANCE = 1e-12
"""The absolute error of J₀ that maths.md §1.9 requires."""
ZEROS = (
    2.404825557695773,
    5.520078110286311,
    8.653727912911013,
    11.79153443901428,
    14.93091770848779,
)


def _series(x: float) -> float:
    """Σ_m (-x²/4)^m / (m!)², with enough digits that the cancellation of its terms, up to about
    e^x, costs nothing."""
    with localcontext() as context:
        context.prec = int(x / math.log(10)) + 40
        quarter = -(Decimal(x) ** 2) / 4  # the exact value of the float x
        total, term, m = Decimal(0), Decimal(1), 0
        while m <= x or abs(term) > Decimal(10) ** -40:
            total += term
            m += 1
            term = term * quarter / (m * m)
        return float(total)


def test_bessel_j0_equals_its_series() -> None:
    rng = np.random.default_rng(24)
    x = np.concatenate(
        [
            [0.0, 1e-8, 0.5, 4.99, 5.0, 5.0001, 7.999, 8.0, 8.001, 24.999, 25.0, 25.001, 100.0],
            ZEROS,
            rng.uniform(0.0, 30.0, 16),
            rng.uniform(30.0, 256 * math.pi, 12),
            [256 * math.pi],
        ]
    )
    expected = np.array([_series(float(v)) for v in x])
    np.testing.assert_allclose(bessel_j0(x), expected, rtol=0, atol=TOLERANCE)
    np.testing.assert_array_equal(bessel_j0(-x), bessel_j0(x))  # J₀ is even


def test_bins_are_static_and_read_only() -> None:
    """The bins are built once per spatial shape and range, in float64, read-only: plan data."""
    bins = log_gaussian_bins_cartesian(Data2D, (32, 32), 3, 0, 6)
    assert bins is log_gaussian_bins_cartesian(Data2D, (32, 32), 3, 0, 6)
    tables = (bins.log_centers, bins.widths, bins.norm, bins.log_frequency, bins.mode_weights)
    for array in (*tables, bins.borders):
        assert not array.flags.writeable
    assert {array.dtype for array in (*tables, bins.mode_window(0))} == {np.dtype(np.float64)}


def _half_plane(table: np.ndarray, n2: int) -> np.ndarray:
    """The half plane of the real FFT of a table on the full plane, ``(..., N1, N2)``."""
    return table[..., : n2 // 2 + 1]


@pytest.mark.maths("M-PS-FREQ")
@pytest.mark.parametrize(
    ("shape", "J", "Jmin", "n_bins"),
    [
        ((32, 32), 3, 0, 6),
        ((32, 64), 3, 0, 6),
        ((48, 32), 3, 1, 4),
        ((20, 20), 2, 0, 4),
        ((15, 17), 2, 0, 4),
        ((16, 17), 2, 0, 3),
    ],
    ids=["32x32", "32x64", "48x32", "20x20", "15x17", "16x17"],
)
def test_bins_of_2d_data_equal_the_oracle(
    shape: tuple[int, int],
    J: int,  # noqa: N803
    Jmin: int,  # noqa: N803
    n_bins: int,
) -> None:
    """The tables of 2D data, on the half plane, against the oracle, on the full plane (maths.md
    §1.19): the frequency of each mode, the modes kept, those of the circle of 1/2 cycle per
    pixel included ((±6, ±8) and (±8, ±6) at 20 x 20), the centres, the window of each bin at
    each mode, Z_b, and the borders; squares, rectangles and odd sizes."""
    bins = log_gaussian_bins_cartesian(Data2D, shape, J, Jmin, n_bins)
    oracle = spectra.spec_spectrum_bins_frequency_2d(shape, J, Jmin, n_bins)
    n2 = shape[1]
    assert bins.n_max == oracle["N_max"]
    np.testing.assert_allclose(
        np.exp(bins.log_frequency), _half_plane(oracle["frequency"], n2), rtol=1e-14
    )
    np.testing.assert_array_equal(bins.mode_weights > 0, _half_plane(oracle["kept"], n2))
    assert bins.mode_weights.sum() == oracle["kept"].sum()  # the modes of the full plane
    np.testing.assert_allclose(bins.centers, oracle["centers"], rtol=1e-14)
    np.testing.assert_allclose(
        bins.mode_windows(), _half_plane(oracle["windows"], n2), rtol=1e-11, atol=1e-300
    )
    np.testing.assert_allclose(bins.norm, oracle["norm"], rtol=1e-13)
    np.testing.assert_array_equal(bins.borders, oracle["borders"])
    if shape == (20, 20):
        assert bins.mode_weights[6, 8] == bins.mode_weights[-8, 6] == 2.0


@pytest.mark.maths("M-PS-FREQ")
def test_modes_of_one_physical_frequency_have_one_weight() -> None:
    """On a 32 x 64 image, the modes (3, 0) and (0, 6), both at 3/32 cycle per pixel, and (0, 32),
    at 1/2 on the long axis, as (16, 0) on the short one, have the same weight in every bin (card
    LF49, "Done when"; OP-6)."""
    windows = log_gaussian_bins_cartesian(Data2D, (32, 64), 3, 0, 6).mode_windows()
    np.testing.assert_array_equal(windows[:, 3, 0], windows[:, 0, 6])
    np.testing.assert_array_equal(windows[:, 16, 0], windows[:, 0, 32])
    assert np.all(windows[:, 3, 0] > 0)


@pytest.mark.maths("M-PS-1D", "M-PS-FREQ")
@pytest.mark.parametrize(
    ("n", "J", "Jmin", "n_bins"),
    [
        (16, 2, 0, 4),
        (17, 2, 0, 4),
        (32, 3, 0, 6),
        (33, 3, 0, 6),
        (64, 4, 1, 6),
        (64, 6, 0, 15),
        (48, 3, 0, 12),
    ],
)
def test_bins_of_1d_data_equal_the_oracle(n: int, J: int, Jmin: int, n_bins: int) -> None:  # noqa: N803
    """The tables of 1D data, on the half line, against the oracle, on the N modes: the frequency
    k / N of each mode, exact on even and odd sizes (maths.md §1.19), every mode kept, with its
    weight, the centres, the windows, Z_b, and the borders β_b, integers that must be equal and
    are those of maths.md §2.7, their windows read at k / (2 N_max)."""
    bins = log_gaussian_bins_cartesian(Data1D, (n,), J, Jmin, n_bins)
    oracle = spectra.spec_spectrum_bins_frequency_1d((n,), J, Jmin, n_bins)
    former = spectra.spec_spectrum_bins_1d((n,), J, Jmin, n_bins)
    assert bins.n_max == oracle["N_max"]
    np.testing.assert_array_equal(bins.mode_weights, former["n_modes"])
    assert bins.mode_weights.sum() == oracle["kept"].sum() == n
    np.testing.assert_array_equal(bins.borders, oracle["borders"])
    np.testing.assert_array_equal(bins.borders, former["borders"])
    np.testing.assert_allclose(bins.centers, oracle["centers"], rtol=1e-14)
    np.testing.assert_allclose(
        bins.mode_windows(), _half_plane(oracle["windows"], n), rtol=1e-11, atol=1e-300
    )
    np.testing.assert_allclose(bins.norm, oracle["norm"], rtol=1e-13)
    np.testing.assert_allclose(np.exp(bins.log_frequency), np.arange(n // 2 + 1) / n, rtol=1e-14)


@pytest.mark.maths("M-PS-1D")
def test_bins_of_a_long_signal_take_memory_in_proportion_to_it() -> None:
    """Every operator on 1D data builds the bins by default, on signals of any length: their memory
    grows as the number of pixels times that of bins, not as its square (0.5 GB here)."""
    tracemalloc.start()
    bins = log_gaussian_bins_cartesian(Data1D, (16384,), 12, 0, 33)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 20 * bins.n_bins * bins.log_frequency.nbytes  # 43 MB
