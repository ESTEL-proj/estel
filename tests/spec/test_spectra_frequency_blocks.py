"""The oracle of the power spectrum of 1D data and of tensor products, each mode binned at its
physical frequency (LF49, task 5; M-PS-FREQ: "1D data" in ``docs/maths.md``, §1.19, which the
library computes; "Tensor products", there and in §3.13, which it computes too).

The 2D part of the entry is tested in ``test_spectra_frequency.py``. Here the oracle is checked on
what is known apart from it:

- the card's "Done when": a cosine on an odd N has its closed form at the frequency |k₁| / N; in a
  product with a rectangular 2D block, two modes of the same frequency on the two axes of that
  block have the same weight in every joint bin, and the same spectrum;
- the spectra of LF10 (M-PS-1D, M-PS-TENSORPROD), which this rule must leave as they are on 1D axes
  of even size, for the four estimators, in 1D and in products of 1D blocks;
- the 2D part of the entry, which a product of one 2D block must equal;
- the 1D band estimators on an odd N, rebuilt with the windows written out in this file;
- closed forms and sums rebuilt with the windows written out in this file: a product of cosines,
  the low-pass bins included, a field with the same power in every mode, a product of fields, and
  the band estimators.

Every test runs in the fast tier, on 16 to 48 pixels per axis (8 in cases that raise).
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel._spec import spectra as spec

pytestmark = pytest.mark.maths("M-PS-FREQ")
Array = NDArray[Any]
RTOL = 1e-12
"""Float64 rounding of sums over at most 17,408 modes or pixels, with a margin."""
XI0 = 1 / (2 * math.sqrt(2))
"""ξ₀, in cycles per pixel (M-WAV-2D)."""
ESTIMATORS = [
    pytest.param("fft", True, False, id="fft"),
    pytest.param("pbc_mask", False, False, id="pbc_mask"),
    pytest.param("nan_mask", True, True, id="nan_mask"),
    pytest.param("pbc_nan_mask", False, True, id="pbc_nan_mask"),
]
"""The estimator the automatic choice takes, whether the data are periodic, and masked."""


def _assert_close(found: Any, expected: Any) -> None:
    """Same shape, NaN at the same entries, and values within RTOL of the largest expected one."""
    found, expected = np.asarray(found), np.asarray(expected)
    assert found.shape == expected.shape
    assert np.array_equal(np.isnan(found), np.isnan(expected))
    np.testing.assert_allclose(found, expected, rtol=0, atol=RTOL * np.nanmax(np.abs(expected)))


def _field(shape: tuple[int, ...], seed: int) -> Array:
    """A seeded white field of mean 0.5."""
    out: Array = np.random.default_rng(seed).standard_normal(shape) + 0.5
    return out


def _windows(shape: tuple[int, ...], J: int, lowpass: bool = False) -> Array:  # noqa: N803
    """``(n, *shape)``: the windows of a block of ``shape`` at the frequency of each of its modes,
    written out apart from the oracle, with J_min = 0 and the default number of bins: the
    log-Gaussians of M-PS-FREQ, null at f = 0 and beyond 1/2 cycle per pixel; with ``lowpass``, the
    Gaussian exp(-f² / (2 sigma²)) first, 1/2 where the first bin is 1/2 on its low side."""
    squares = np.zeros(shape)
    for axis, n in enumerate(shape):
        along = [1] * len(shape)
        along[axis] = n
        squares = squares + (np.fft.fftfreq(n) ** 2).reshape(along)
    frequency = np.sqrt(squares)
    n_bins = max(4, 3 * (J - 1))
    edges = np.linspace(np.log(XI0 / 2 ** (J - 1)), np.log(XI0), n_bins + 1)
    delta = edges[1] - edges[0]
    inside = frequency <= 0.5
    log_f = np.log(np.where(frequency > 0, frequency, 1.0))
    found = [
        np.where(
            inside & (frequency > 0),
            np.exp(-((log_f - (low + high) / 2) ** 2) / (2 * delta**2)),
            0.0,
        )
        for low, high in itertools.pairwise(edges)
    ]
    if lowpass:
        half = np.exp((edges[0] + edges[1]) / 2 - np.sqrt(2 * np.log(2)) * delta)
        found.insert(0, np.where(inside, 0.5 ** ((frequency / half) ** 2), 0.0))
    return np.stack(found)


# ---------------------------------------------------------------------- 1D data


@pytest.mark.parametrize("method", ["fft", "nan_mask"])
@pytest.mark.parametrize(("n", "mode"), [(33, 5), (33, 16), (17, 1), (32, 5)])
def test_a_cosine_has_its_closed_form_at_its_physical_frequency(
    n: int, mode: int, method: str
) -> None:
    """The card's "Done when": A cos(2π k₀ n / N + φ) holds the two modes ±k₀ with the power
    A² N / 4 each, so PS_b = A² N W_b(k₀ / N) / (2 Z_b), the windows and Z_b written out in this
    file. On an odd N M-PS-1D, which reads the mode at k₀ / (N - 1), gives another value."""
    j = 3 if n > 17 else 2
    amplitude = 1.7
    field = amplitude * np.cos(2 * np.pi * mode * np.arange(n) / n + 0.4)
    windows = _windows((n,), j)
    expected = amplitude**2 * n * windows[:, mode] / (2 * windows.sum(axis=1))
    found = spec.spec_spectra_frequency_1d(field, True, J=j, method=method)
    assert found["method"] == method
    _assert_close(found["PS"][0, 0, 0].real, expected)
    assert np.all(found["PS"].imag == 0.0)
    old = spec.spec_spectra_1d(field, True, J=j, method=method)["PS"][0, 0, 0].real
    moved = np.abs(old - expected).max() / expected.max()
    assert moved > 1e-3 if n % 2 else moved < RTOL


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="default"),
        pytest.param({"J": 5, "Jmin": 1}, id="jmin"),
        pytest.param({"J": 4, "Jmin": 1, "n_bins": 5}, id="n-bins"),
        pytest.param({"cross_matrix": np.eye(2, dtype=bool)}, id="auto-spectra"),
    ],
)
@pytest.mark.parametrize(("method", "pbc", "masked"), ESTIMATORS)
def test_an_even_axis_keeps_the_spectrum_of_m_ps_1d(
    method: str, pbc: bool, masked: bool, options: dict[str, Any]
) -> None:
    """On an even N, |k₁| / N is the frequency M-PS-1D reads: the four estimators are unchanged,
    for two maps of two channels, with J_min = 1, its default number of bins and one given, and for
    the pairs of a ``cross_matrix``."""
    field = _field((2, 2, 32), seed=5001)
    if masked:
        field[:, :, 9:11] = np.nan
        field[1, 0, 20] = np.nan  # missing in one map alone: not observed
    found = spec.spec_spectra_frequency_1d(field, pbc, **options)
    old = spec.spec_spectra_1d(field, pbc, **options)
    assert found["method"] == old["method"] == method
    _assert_close(found["PS"].real, old["PS"].real)


@pytest.mark.parametrize(("n", "J"), [(16, None), (32, None), (33, None), (17, None), (32, 4)])
def test_the_bins_of_an_axis(n: int, J: int | None) -> None:  # noqa: N803
    """The frequency |k₁| / N of each mode, every mode kept; the windows and Z_b written out in this
    file; and what the rule leaves unchanged: J, the number of bins, the borders of M-PS-1D, and the
    centres, those of M-PS-1D in cycles per pixel."""
    bins = spec.spec_spectrum_bins_frequency_1d((n,), J=J)
    np.testing.assert_allclose(bins["frequency"], np.abs(np.fft.fftfreq(n)), rtol=1e-15)
    assert bins["kept"].all()
    expected = _windows((n,), bins["J"])
    np.testing.assert_allclose(bins["windows"], expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(bins["norm"], expected.sum(axis=1), rtol=1e-12)
    old = spec.spec_spectrum_bins_1d((n,), J=J)
    assert (bins["J"], bins["n_bins"], bins["N_max"]) == (old["J"], old["n_bins"], old["N_max"])
    assert np.array_equal(bins["borders"], old["borders"])
    np.testing.assert_allclose(bins["centers"], old["centers"] / (2 * old["N_max"]), rtol=1e-14)


@pytest.mark.parametrize(("method", "pbc", "masked"), ESTIMATORS)
def test_estimators_on_an_odd_axis_rebuilt_apart(method: str, pbc: bool, masked: bool) -> None:
    """The four estimators on one map of two channels of 33 pixels, against the formulas rebuilt
    with the windows written out in this file: the weighted sum of the modes for ``fft``; for the
    others one inverse FFT per bin, the missing pixels filled with the mean of the valid ones, the
    hard mask with the border of M-PS-1D, and the prefactor N / Σ weight."""
    n = 33
    field = _field((1, 2, n), seed=5009)
    missing = np.zeros(n, dtype=bool)
    if masked:
        missing[[9, 10, 11, 20]] = True
    found = spec.spec_spectra_frequency_1d(np.where(missing, np.nan, field), pbc)
    assert found["method"] == method
    windows, borders = _windows((n,), 3), spec.spec_spectrum_bins_1d((n,))["borders"]
    filled = np.where(missing, field[..., ~missing].mean(axis=-1, keepdims=True), field)
    x_hat = np.fft.fft(filled, norm="ortho")
    expected = np.full((1, 2, 2, windows.shape[0]), np.nan)
    for b, window in enumerate(windows):
        inside = (np.arange(n) >= borders[b]) & (np.arange(n) < n - borders[b])
        weight = (~missing) * (inside if not pbc else 1.0)
        bands = np.fft.ifft(x_hat * np.sqrt(window), norm="ortho").real
        for c1, c2 in ((0, 0), (0, 1), (1, 1)):
            if method == "fft":
                power = (x_hat[0, c1] * np.conj(x_hat[0, c2])).real
                expected[0, c1, c2, b] = np.sum(window * power) / window.sum()
            else:
                total = np.sum(weight * bands[0, c1] * bands[0, c2])
                expected[0, c1, c2, b] = n / weight.sum() * total / window.sum()
    _assert_close(found["PS"].real, expected)


# ---------------------------------------------------------------------- tensor products


def test_two_modes_of_the_same_frequency_weigh_the_same_in_every_joint_bin() -> None:
    """The card's "Done when": in a product of a 16 x 32 block and a 1D block, the modes (2, 0) and
    (0, 4) of the 2D block, both at 1/8 cycle per pixel, have the same weight in every bin of the
    block, the low-pass bin included, and the fields that hold them, with one mode along the 1D
    block, the same spectrum in every joint bin, where M-PS-TENSORPROD gives them two spectra."""
    bins = spec.spec_spectrum_bins_frequency_tensor_prod((16, 32, 16), (2, 1))
    windows = bins["blocks"][0]["joint_windows"]
    assert windows.shape == (5, 16, 32)
    assert np.all(windows[:, 2, 0] > 0)
    assert np.array_equal(windows[:, 2, 0], windows[:, 0, 4])
    n1, n2, n3 = np.meshgrid(np.arange(16), np.arange(32), np.arange(16), indexing="ij")
    along_3 = np.cos(2 * np.pi * 3 * n3 / 16)
    first, second = (np.cos(2 * np.pi * phase) * along_3 for phase in (2 * n1 / 16, 4 * n2 / 32))
    pbc = (True, True)
    new = [spec.spec_spectra_frequency_tensor_prod(x, (2, 1), pbc)["PS"] for x in (first, second)]
    _assert_close(new[1].real, new[0].real)
    old = [spec.spec_spectra_tensor_prod(x, (2, 1), pbc)["PS"] for x in (first, second)]
    assert np.nanmax(np.abs(old[1] - old[0])) > 0.1 * np.nanmax(np.abs(old[0]))


@pytest.mark.parametrize(("method", "pbc", "masked"), ESTIMATORS)
def test_one_2d_block_is_the_2d_part_of_the_entry(method: str, pbc: bool, masked: bool) -> None:
    """A product of one 2D block has no low-pass bin, and equals ``spec_spectra_frequency_2d``, for
    each estimator, on a rectangular image of odd and even sizes."""
    field = _field((2, 2, 17, 32), seed=5002)
    if masked:
        field[:, :, 3:6, 9:13] = np.nan
    found = spec.spec_spectra_frequency_tensor_prod(field, (2,), (pbc,))
    alone = spec.spec_spectra_frequency_2d(field, pbc)
    assert found["bins"]["lowpass"] is False
    assert found["method"] == alone["method"] == method
    _assert_close(found["PS"].real, alone["PS"].real)


@pytest.mark.parametrize(
    ("shape", "pbc", "masked", "method"),
    [
        pytest.param((16, 32), (True, True), False, "fft", id="fft"),
        pytest.param((16, 32), (True, False), False, "pbc_mask", id="pbc_mask"),
        pytest.param((16, 32), (True, True), True, "nan_mask", id="nan_mask"),
        pytest.param((16, 32), (False, True), True, "pbc_nan_mask", id="pbc_nan_mask"),
        pytest.param((16, 16, 16), (True, False, True), False, "pbc_mask", id="three-blocks"),
    ],
)
def test_a_product_of_even_axes_keeps_its_spectrum(
    shape: tuple[int, ...], pbc: tuple[bool, ...], masked: bool, method: str
) -> None:
    """In a product of 1D blocks of even sizes nothing is rounded, and the rule changes nothing:
    the joint bins, the low-pass bins and their borders, the crops per block and the estimators are
    those of M-PS-TENSORPROD."""
    blocks = (1,) * len(shape)
    field = _field((1, 2, *shape), seed=5003)
    if masked:
        field[:, :, 5:7, 12:15] = np.nan
    found = spec.spec_spectra_frequency_tensor_prod(field, blocks, pbc)
    old = spec.spec_spectra_tensor_prod(field, blocks, pbc)
    assert found["method"] == old["method"] == method
    _assert_close(found["PS"].real, old["PS"].real)
    for new_block, old_block in zip(found["bins"]["blocks"], old["bins"]["blocks"], strict=True):
        assert np.array_equal(new_block["joint_borders"], old_block["joint_borders"])


@pytest.mark.parametrize(
    ("pbc", "masked", "method"),
    [
        pytest.param((True, True), False, "pbc_mask", id="every-block-cropped-by-name"),
        pytest.param((False, True), False, "auto", id="open-first-block"),
        pytest.param((True, True), True, "auto", id="masked"),
    ],
)
def test_options_per_block_and_pairs_of_a_product(
    pbc: tuple[bool, bool], masked: bool, method: str
) -> None:
    """Against M-PS-TENSORPROD on two 1D blocks of even sizes, what a call may choose: another J and
    J_min for each block, with the default number of bins, the pairs of ``cross_matrix``, and
    ``pbc_mask`` asked for by name on periodic data, which crops every block."""
    field = _field((2, 3, 32, 16), seed=5008)
    if masked:
        field[:, :, 5:7, 12:15] = np.nan
    options: dict[str, Any] = {
        "J": (4, 2),
        "Jmin": (1, 0),
        "method": method,
        "cross_matrix": np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1]], dtype=bool),
    }
    found = spec.spec_spectra_frequency_tensor_prod(field, (1, 1), pbc, **options)
    old = spec.spec_spectra_tensor_prod(field, (1, 1), pbc, **options)
    assert found["method"] == old["method"]
    assert found["PS"].shape == (2, 3, 3, 7, 5)
    _assert_close(found["PS"].real, old["PS"].real)


def test_the_bins_of_the_blocks_with_their_low_pass_bin() -> None:
    """The windows of each block written out in this file, its low-pass bin first, cut at 1/2
    cycle per pixel in the 2D block; Z the sum over the modes of the block; the borders those of
    M-PS-TENSORPROD; the centre of the low-pass bin 0. On a rectangular 2D block and an odd axis: at
    32 x 48 the low-pass border is 3 pixels, where the frequencies k / 48 would give 2."""
    bins = spec.spec_spectrum_bins_frequency_tensor_prod((32, 48, 33), (2, 1))
    old = spec.spec_spectrum_bins_tensor_prod((32, 48, 33), (2, 1))
    assert bins["shape"] == old["shape"] == (7, 7)
    assert bins["blocks"][0]["joint_borders"][0] == 3
    for block, former, shape in zip(bins["blocks"], old["blocks"], ((32, 48), (33,)), strict=True):
        expected = _windows(shape, block["J"], lowpass=True)
        np.testing.assert_allclose(block["joint_windows"], expected, rtol=1e-12, atol=0)
        flat = expected.reshape(expected.shape[0], -1)
        np.testing.assert_allclose(block["joint_norm"], flat.sum(axis=1), rtol=1e-12)
        assert np.array_equal(block["joint_borders"], former["joint_borders"])
        assert block["joint_centers"][0] == 0.0
        assert np.array_equal(block["joint_centers"][1:], block["centers"])


def test_spectrum_of_a_product_of_cosines() -> None:
    """cos(2π (k₁ n₁/N₁ + k₂ n₂/N₂)) cos(2π k₃ n₃/N₃) holds four modes of power N_pix / 16 each:
    PS_b = N_pix W⁽⁰⁾_{b₀} W⁽¹⁾_{b₁} / (4 Z_b) in every joint bin, the low-pass bins included, with
    the windows written out in this file and Z_b the product of their sums, less 1 for the bin
    (0, 0), which leaves the mean out. On an odd size of each block."""
    shape = (17, 32, 17)
    k1, k2, k3 = 2, -3, 1
    n1, n2, n3 = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    field = np.cos(2 * np.pi * (k1 * n1 / 17 + k2 * n2 / 32)) * np.cos(2 * np.pi * k3 * n3 / 17)
    first, second = _windows((17, 32), 2, lowpass=True), _windows((17,), 2, lowpass=True)
    norm = np.outer(first.sum(axis=(1, 2)), second.sum(axis=1))
    norm[0, 0] -= 1.0
    expected = field.size * np.outer(first[:, k1, k2], second[:, k3]) / (4 * norm)
    found = spec.spec_spectra_frequency_tensor_prod(field, (2, 1), (True, True))
    _assert_close(found["PS"][0, 0, 0].real, expected)
    forced = spec.spec_spectra_frequency_tensor_prod(field, (2, 1), (True, True), method="nan_mask")
    _assert_close(forced["PS"][0, 0, 0].real, expected)


def test_equal_power_gives_one_and_the_mean_is_left_out() -> None:
    """An impulse of height √N_pix has |x̂|² = 1 at every mode: every joint bin is 1. A constant is
    in no bin: adding one changes nothing."""
    shape, blocks, pbc = (16, 32, 17), (2, 1), (True, True)
    field = np.zeros(shape)
    field[1, 2, 3] = math.sqrt(field.size)
    found = spec.spec_spectra_frequency_tensor_prod(field, blocks, pbc)["PS"][0, 0, 0].real
    _assert_close(found, np.ones((5, 5)))
    seeded = _field(shape, seed=5004)
    first = spec.spec_spectra_frequency_tensor_prod(seeded, blocks, pbc)["PS"].real
    second = spec.spec_spectra_frequency_tensor_prod(seeded + 3.0, blocks, pbc)["PS"].real
    _assert_close(second, first)


def test_spectrum_of_a_product_of_fields_is_the_product_of_their_spectra() -> None:
    """x[n⁽⁰⁾, n⁽¹⁾] = u[n⁽⁰⁾] v[n⁽¹⁾]: for ``fft`` the joint bins without a low-pass bin are the
    products of the bins of u, by the 2D part of the entry, and of v."""
    u, v = _field((16, 32), seed=5005), _field((33,), seed=5006)
    found = spec.spec_spectra_frequency_tensor_prod(
        u[:, :, None] * v[None, None, :], (2, 1), (True, True)
    )
    ps_u = spec.spec_spectra_frequency_2d(u, True)["PS"][0, 0, 0].real
    ps_v = spec.spec_spectra_frequency_1d(v, True)["PS"][0, 0, 0].real
    _assert_close(found["PS"][0, 0, 0, 1:, 1:].real, np.outer(ps_u, ps_v))


@pytest.mark.parametrize(
    ("pbc", "masked", "method"),
    [
        pytest.param((True, False), False, "pbc_mask", id="open-1d-block"),
        pytest.param((False, True), True, "pbc_nan_mask", id="open-2d-block-masked"),
        pytest.param((True, True), True, "nan_mask", id="periodic-masked"),
    ],
)
def test_band_estimators_rebuilt_apart(pbc: tuple[bool, bool], masked: bool, method: str) -> None:
    """The band estimators on a 16 x 32 x 17 product of two channels, against the formulas rebuilt
    with the windows written out in this file: one inverse FFT per joint bin, the hard mask of each
    block that is not periodic with the border of M-PS-TENSORPROD, the observed pixels, the
    prefactor N_pix / Σ weight."""
    shape = (16, 32, 17)
    field = _field((1, 2, *shape), seed=5007)
    missing = np.zeros(shape, dtype=bool)
    if masked:
        missing[2:5, 10:16, 8:10] = True
    found = spec.spec_spectra_frequency_tensor_prod(np.where(missing, np.nan, field), (2, 1), pbc)
    assert found["method"] == method
    old = spec.spec_spectrum_bins_tensor_prod(shape, (2, 1))
    first, second = _windows((16, 32), 2, lowpass=True), _windows((17,), 2, lowpass=True)
    filled = np.where(missing, field[:, :, ~missing].mean(axis=-1)[..., None, None, None], field)
    x_hat = np.fft.fftn(filled, axes=(2, 3, 4), norm="ortho")
    index = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    expected = np.full((1, 2, 2, 5, 5), np.nan)
    for b0, b1 in np.ndindex(5, 5):
        window = first[b0][:, :, None] * second[b1][None, None, :]
        if b0 == b1 == 0:
            window[0, 0, 0] = 0.0
        weight = (~missing).astype(float)
        for block, bin_, block_axes in ((0, b0, (0, 1)), (1, b1, (2,))):
            if pbc[block]:
                continue
            border = int(old["blocks"][block]["joint_borders"][bin_])
            for axis in block_axes:
                weight = weight * (index[axis] >= border) * (index[axis] < shape[axis] - border)
        bands = np.fft.ifftn(x_hat * np.sqrt(window), axes=(2, 3, 4), norm="ortho").real
        for c1, c2 in ((0, 0), (0, 1), (1, 1)):
            total = np.sum(weight * bands[0, c1] * bands[0, c2])
            expected[0, c1, c2, b0, b1] = missing.size / weight.sum() * total / window.sum()
    _assert_close(found["PS"].real, expected)


# ---------------------------------------------------------------------- errors


@pytest.mark.parametrize(
    ("call", "message"),
    [
        pytest.param(
            lambda: spec.spec_spectra_frequency_1d(np.ones(8), True),
            r"^J=1, J_min=0.*M-PS-1D, OP-93",
            id="1d-eight-pixels",
        ),
        pytest.param(
            lambda: spec.spec_spectra_frequency_1d(np.ones(32), None),  # type: ignore[arg-type]
            "pass True or False",
            id="1d-pbc-none",
        ),
        pytest.param(
            lambda: spec.spec_spectrum_bins_frequency_1d((32,), n_bins=0),
            "positive",
            id="1d-no-bin",
        ),
        pytest.param(
            lambda: spec.spec_spectra_frequency_1d(np.r_[np.nan, np.ones(31)], True, method="fft"),
            "missing pixels",
            id="1d-nan-with-fft",
        ),
        pytest.param(
            lambda: spec.spec_spectra_frequency_1d(np.full((2, 32), np.nan), True),
            "no pixel is valid in every batch element and channel",
            id="1d-no-observed-pixel",
        ),
        pytest.param(
            lambda: spec.spec_spectra_frequency_1d(np.r_[1.0, np.full(31, np.nan)], False),
            "no observed pixel lies inside its border",
            id="1d-null-bin-of-pbc-nan-mask",
        ),
        pytest.param(
            lambda: spec.spec_spectrum_bins_frequency_tensor_prod((16, 16, 8), (2, 1)),
            r"block 1, of sizes \(8,\): J=1",
            id="product-eight-pixel-block",
        ),
        pytest.param(
            lambda: spec.spec_spectra_frequency_tensor_prod(np.ones((16, 16, 16)), (2, 1), (True,)),
            "one boolean per block",
            id="product-pbc-entries",
        ),
        pytest.param(
            lambda: spec.spec_spectra_frequency_tensor_prod(
                np.where(np.arange(16) == 3, np.nan, np.ones((16, 16))),
                (1, 1),
                (True, True),
                method="fft",
            ),
            "missing pixels",
            id="product-nan-with-fft",
        ),
        pytest.param(
            lambda: spec.spec_spectra_frequency_tensor_prod(
                np.ones((8, 8, 16)), (2, 1), (False, True), J=(2, 2), n_bins=(30, None)
            ),
            "block 0, bin 25: its border of 4 pixels covers the whole block",
            id="product-border-covers-a-block",
        ),
        pytest.param(
            lambda: spec.spec_spectra_frequency_tensor_prod(
                np.where(np.arange(16) > 0, np.nan, np.ones((16, 16))), (1, 1), (True, False)
            ),
            "no observed pixel lies inside its borders",
            id="product-null-bin-of-pbc-nan-mask",
        ),
    ],
)
def test_errors(call: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()
