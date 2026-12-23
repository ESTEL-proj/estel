"""The cross-channel S1 and S2 in the vector, and the cross-spectrum (register card LF53;
``docs/maths_step2.md`` M-CANON, "Cross-channel S1 and S2 (LF53)"; ``docs/maths.md`` M-PS-2D,
"Estimators", OP-19), on the oracle written ahead of its engine
(``docs/agents/value_changes.md``): LF53's vector is ``spec_flatten_canonical``.

The independent check is the one the card names in "Done when", at the level of the oracle:

- **with one channel** the S1 and S2 of the vector are those of M-FLAT's real form: the rule
  changes nothing there;
- **with a cross pair** the vector holds the imaginary parts of the cross S1 and S2, which are
  not null when one channel is a shifted copy of the other, and null when the two are equal;
- **the loss**: the squared distance of the S1 and S2 of two vectors equals the sum of the
  squared moduli of their differences, the complex form of M-FLAT that the loss of M-SYN-LOSS
  reads, and the real form of 1.0.0 misses the squared imaginary parts of the cross terms;
- **the cross-spectrum** summed over the full plane, computed here with the complex FFT, is
  real, and so are the band maps: the real part that M-PS-2D keeps is the whole of it.

Comparisons of two float64 computations use ``[rounding.float64]`` of ``tests/tolerances.toml``,
atol relative to the largest expected value. A disagreement is a finding about the entry or the
oracle: do not change the oracle or a test to make them agree; report the case on the card's
issue.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from estel._spec import cartesian, common, spectra
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-CANON", "M-PS-2D")
J, L = 2, 4
N_FIRST = J * L + 1
"""The entries of S1, or of S2, of one channel pair: JL wavelet entries and the low-pass one."""


def _close(actual: Any, expected: Any) -> None:
    """Equal to float64 rounding, ``[rounding.float64]`` of ``tests/tolerances.toml``, atol
    relative to the largest expected value."""
    rtol, atol = ROUNDING["float64"]
    scale = float(np.abs(np.asarray(expected)).max())
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * scale)


def _pair(seed: int, shift: tuple[int, int] = (1, 2), noise: float = 0.0) -> Any:
    """One periodic map of two channels, 16 x 16: the second channel is the first, shifted by
    ``shift`` pixels, plus ``noise`` times another field."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((1, 1, 16, 16)) + 0.3
    other = np.roll(base, shift, axis=(-2, -1)) + noise * rng.standard_normal(base.shape)
    return np.concatenate([base, other], axis=1)


def _statistics(x: Any) -> dict[str, Any]:
    return cartesian.spec_apply(x, 2, True, None, J, L, norm="none")


def _first_layer(vector: Any, n_channels: int, n_reals: int) -> Any:
    """The S1 and S2 of a vector of one map: after ``mean`` and ``var``, one real per channel
    each, ``n_reals`` reals per family."""
    return vector[2 * n_channels : 2 * n_channels + 2 * n_reals]


def test_one_channel_keeps_the_real_form() -> None:
    x = np.random.default_rng(3).standard_normal((1, 1, 16, 16)) + 0.3
    stats = _statistics(x)
    sets = cartesian.spec_canonical_sets_cartesian(2, J, L, 1)
    canonical = _first_layer(common.spec_flatten_canonical(stats, sets), 1, N_FIRST)
    real_form = _first_layer(common.spec_flatten(stats, flatten_complex=True), 1, N_FIRST)
    np.testing.assert_array_equal(canonical, real_form)


@pytest.mark.parametrize("family", ["S1", "S2"])
def test_shifted_copy_gives_imaginary_parts_and_the_vector_holds_them(family: str) -> None:
    stats = _statistics(_pair(5))
    sets = cartesian.spec_canonical_sets_cartesian(2, J, L, 2)
    # Two auto terms of N_FIRST reals; the cross pair: two reals at its JL wavelet entries, one
    # at the low-pass scale, where both maps are real.
    n_reals = 2 * N_FIRST + 2 * J * L + 1
    both = _first_layer(common.spec_flatten_canonical(stats, sets), 2, n_reals)
    canonical = both[:n_reals] if family == "S1" else both[n_reals:]
    grid = stats[family][0]  # (c1, c2, j, l)
    cross = grid[0, 1]
    # The phase between the channels: not null at the wavelet scales, null at the real one.
    assert np.abs(cross[:J].imag).max() > 0.1 * np.abs(cross[:J]).max()
    assert cross[J, 0].imag == 0.0
    expected: list[float] = []
    for c1, c2 in ((0, 0), (0, 1), (1, 1)):
        for j in range(J):
            for ell in range(L):
                expected.append(grid[c1, c2, j, ell].real)
                if c1 != c2:
                    expected.append(grid[c1, c2, j, ell].imag)
        expected.append(grid[c1, c2, J, 0].real)
    np.testing.assert_array_equal(canonical, np.array(expected))
    # The form of 1.0.0 holds JL reals fewer per family: the imaginary parts (OP-37).
    real_form = common.spec_flatten(stats, flatten_complex=True)
    assert _first_layer(real_form, 2, 3 * N_FIRST).size == 2 * (canonical.size - J * L)


@pytest.mark.parametrize("family", ["S1", "S2"])
def test_equal_channels_have_real_cross_terms(family: str) -> None:
    cross = _statistics(_pair(7, shift=(0, 0)))[family][0, 0, 1]
    finite = cross[~np.isnan(cross)]
    assert np.abs(finite.imag).max() <= ROUNDING["float64"][1] * np.abs(finite).max()


def test_vector_and_loss_see_the_same_cross_terms() -> None:
    """The S1 and S2 of the loss of M-SYN-LOSS between two fields, without weights: the sum of
    the squared moduli of their differences (M-FLAT's complex form). The canonical vectors give
    it; the real form of 1.0.0 misses the squared imaginary parts of the cross terms (OP-39)."""
    first, second = _statistics(_pair(11, noise=0.5)), _statistics(_pair(13, (2, 1), 0.5))
    sets = cartesian.spec_canonical_sets_cartesian(2, J, L, 2)
    n_reals = 2 * N_FIRST + 2 * J * L + 1
    complex_loss = imaginary = 0.0
    for family in ("S1", "S2"):
        difference = first[family][0] - second[family][0]
        complex_loss += float((np.abs(difference[~np.isnan(difference)]) ** 2).sum())
        cross = difference[0, 1]
        imaginary += float((cross[~np.isnan(cross)].imag ** 2).sum())
    canonical = [
        _first_layer(common.spec_flatten_canonical(s, sets), 2, n_reals) for s in (first, second)
    ]
    real_form = [
        _first_layer(common.spec_flatten(s, flatten_complex=True), 2, 3 * N_FIRST)
        for s in (first, second)
    ]
    _close(((canonical[0] - canonical[1]) ** 2).sum(), complex_loss)
    _close(((real_form[0] - real_form[1]) ** 2).sum(), complex_loss - imaginary)
    assert imaginary > 1e-3 * complex_loss


def _radial_frequencies(shape: tuple[int, int]) -> Any:
    """round(|**k**|) of each mode of the full plane, in integers (M-PS-2D, "Frequencies and
    bins"): pixel n of an axis of N pixels holds the mode n if n < N / 2, n - N otherwise, and
    round(√s) is ⌊(⌊√(4s)⌋ + 1) / 2⌋ for an integer s."""
    radial = np.zeros(shape, dtype=int)
    for n1 in range(shape[0]):
        for n2 in range(shape[1]):
            k1 = n1 if 2 * n1 < shape[0] else n1 - shape[0]
            k2 = n2 if 2 * n2 < shape[1] else n2 - shape[1]
            radial[n1, n2] = (math.isqrt(4 * (k1 * k1 + k2 * k2)) + 1) // 2
    return radial


@pytest.mark.parametrize("shape", [(16, 16), (32, 16), (16, 32)], ids=["square", "tall", "wide"])
def test_cross_spectrum_over_the_full_plane_is_real(shape: tuple[int, int]) -> None:
    """OP-19: the sum of x̂₁ conj(x̂₂) over a radial frequency of the full plane is real, since
    **k** and -**k** are both in it and give conjugate terms; mode by mode it is not. Binned, its
    real part is the spectrum of the oracle; and the band maps of the other estimators are
    real."""
    rng = np.random.default_rng(17)
    base = rng.standard_normal(shape) + 0.3
    x = np.stack([base, np.roll(base, (1, 2), axis=(0, 1)) + 0.5 * rng.standard_normal(shape)])
    bins = spectra.spec_spectrum_bins_2d(shape, 2)
    n_max, windows = bins["N_max"], bins["windows"]
    radial = _radial_frequencies(shape)  # written apart from the oracle, in integers
    x_hat = np.fft.fft2(x, norm="ortho")
    product = x_hat[0] * np.conj(x_hat[1])
    # Mode by mode the cross-spectrum is complex: the two channels are shifted.
    assert np.abs(product.imag).max() > 0.1 * np.abs(product).max()
    sums = np.array([product[radial == k].sum() for k in range(n_max + 1)])
    assert np.abs(sums.imag).max() <= ROUNDING["float64"][1] * np.abs(sums).max()
    binned = (windows * sums[None, :]).sum(axis=1) / bins["norm"]
    oracle = spectra.spec_spectra_2d(x[None], True, 2)["PS"][0, 0, 1]
    assert np.abs(oracle.imag).max() == 0.0
    _close(binned.real, oracle.real)
    # The band maps of every bin at once: (n_b, 2, N1, N2).
    roots = np.where(radial <= n_max, np.sqrt(windows[:, np.minimum(radial, n_max)]), 0.0)
    bands = np.fft.ifft2(x_hat[None] * roots[:, None], norm="ortho")
    assert np.abs(bands.imag).max() <= ROUNDING["float64"][1] * np.abs(bands).max()
