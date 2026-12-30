"""The oracle of the power spectrum of 1D data (LF10; maths.md §2.7, M-PS-1D) and of tensor
products (§3.13, M-PS-TENSORPROD), with the frequencies of M-PS-2D and M-PS-1D in the blocks: the
library follows M-PS-FREQ on products (``test_spectra_operator_tensor_prod.py``). Since LF49 the
engine of 1D data is compared with ``spec_spectra_frequency_1d`` (M-PS-FREQ;
``test_spectra_operator.py``), which equals the oracle of M-PS-1D on an even size
(``test_spectra_frequency_blocks.py``).

No fixture holds these spectra: STL-Dev ``2D+1D`` predates the estimators of v1.6.0, and no
behaviour of STL is kept (``docs/register/decisions.md``, rows of 25 November 2026 on LF10). The
oracle is checked on what is known apart from it:

- closed forms: the spectrum of a cosine, of a product of cosines, of a field whose modes all
  have the same power, and of a constant;
- brute-force NumPy sums: the 1D border from the kernel of each bin computed with an inverse FFT;
  a band estimator of 1D data computed in pixel space, as a circular convolution; the joint
  windows and the non-periodic estimator of a product rebuilt with outer products;
- the 2D oracle, which STL's fixtures check (``test_spectra.py``): a product of one block is
  M-PS-2D or M-PS-1D, and the spectrum of a product of fields is the product of their spectra.

Every test runs in the fast tier, on 16 to 33 pixels per axis (64 for one border, 8 in the
cases that raise).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel._spec import spectra as spec

Array = NDArray[Any]
RTOL = 1e-12
"""Float64 rounding of sums over at most 65,536 modes or pixels (16⁴), with a margin."""


def _assert_close(found: Any, expected: Any) -> None:
    """Same shape, NaN at the same entries, and values within RTOL of the largest expected one."""
    found, expected = np.asarray(found), np.asarray(expected)
    assert found.shape == expected.shape
    assert np.array_equal(np.isnan(found), np.isnan(expected))
    scale = np.nanmax(np.abs(expected))
    np.testing.assert_allclose(found, expected, rtol=0, atol=RTOL * scale)


def _field(shape: tuple[int, ...], seed: int) -> Array:
    """A seeded white field of mean 0.5; its channels, when it has some, are independent draws."""
    out: Array = np.random.default_rng(seed).standard_normal(shape) + 0.5
    return out


# ====================================================================== 1D data: M-PS-1D


@pytest.mark.maths("M-PS-1D")
@pytest.mark.parametrize(
    ("n", "n_max", "j", "n_bins", "last"),
    [
        pytest.param(32, 16, 3, 6, 1.0, id="32"),
        pytest.param(33, 16, 3, 6, 2.0, id="33-no-nyquist-mode"),
        pytest.param(16, 8, 2, 4, 1.0, id="16"),
    ],
)
def test_bins_of_1d_data(n: int, n_max: int, j: int, n_bins: int, last: float) -> None:
    """N_max = ⌊N/2⌋, the default J = ⌊log₂ N⌋ - 2 and n_b, the band of M-PS-2D read with this
    N_max, N_k = 1 for k = 0 and for the Nyquist mode of an even N and 2 otherwise, the centres
    evenly spaced in ln k, and Z_b = Σ_k N_k W_b(k). The centres and the windows are those of
    M-PS-2D on the square image of the same side, which has the same N_max and J and which STL's
    fixtures check (``test_spectra.py``): with the default bins, and with J_min = 1 and 5 bins."""
    bins = spec.spec_spectrum_bins_1d((n,))
    for options in ({}, {"J": j + 1, "Jmin": 1, "n_bins": 5}):
        axis = spec.spec_spectrum_bins_1d((n,), **options)
        square = spec.spec_spectrum_bins_2d((n, n), **options)
        assert np.array_equal(axis["centers"], square["centers"])
        assert np.array_equal(axis["windows"], square["windows"])
        assert (axis["k_min"], axis["k_max"]) == (square["k_min"], square["k_max"])
    assert (bins["N_max"], bins["J"], bins["n_bins"]) == (n_max, j, n_bins)
    assert bins["k_min"] == pytest.approx(n_max / (math.sqrt(2) * 2 ** (j - 1)), rel=1e-15)
    assert bins["k_max"] == pytest.approx(n_max / math.sqrt(2), rel=1e-15)
    expected_modes = np.full(n_max + 1, 2.0)
    expected_modes[0], expected_modes[-1] = 1.0, last
    assert np.array_equal(bins["n_modes"], expected_modes)
    assert bins["n_modes"].sum() == n
    ratios = bins["centers"][1:] / bins["centers"][:-1]
    np.testing.assert_allclose(ratios, 2 ** ((j - 1) / n_bins), rtol=1e-14)
    assert np.all(bins["windows"][:, 0] == 0.0)
    np.testing.assert_allclose(bins["norm"], bins["windows"] @ bins["n_modes"], rtol=1e-14)


def _border_from_the_kernel(window: Array) -> int:
    """The border of a 1D window W(k), k = 0 … N_max, from its kernel computed apart, as the
    inverse FFT of the window on a periodic axis of 2 N_max pixels: the smallest radius rho within
    which lies 60 % of the whole energy Σ_n g[n]², the two pixels at the distance rho counted
    for half (the trapezoidal rule); the whole energy is Q(N_max)."""
    n_max = window.size - 1
    k = np.abs(np.rint(np.fft.fftfreq(2 * n_max) * 2 * n_max)).astype(int)
    energy = np.fft.ifft(window[k]).real ** 2  # g[n]², n = 0 … N_max - 1, -N_max … -1
    total = energy.sum()
    # The energy within the radius rho: g[0]², the pixels 0 < |n| < rho, and half of the two
    # pixels at |n| = rho; nothing at rho = 0, the whole energy at rho = N_max, where the two
    # pixels ±N_max are one.
    within = [0.0] + [
        energy[0] + 2 * energy[1:rho].sum() + energy[rho] for rho in range(1, n_max + 1)
    ]
    assert within[n_max] == pytest.approx(total, rel=1e-12)
    return next(rho for rho in range(n_max + 1) if within[rho] >= 0.60 * total)


@pytest.mark.maths("M-PS-1D")
@pytest.mark.parametrize(("n", "j"), [(32, None), (16, None), (64, 3), (33, None)])
def test_borders_of_1d_data_from_the_kernel_of_each_bin(n: int, j: int | None) -> None:
    """β_b from the kernel of each bin computed apart (``_border_from_the_kernel``). At N = 32
    the borders are [5, 4, 3, 3, 2, 2]."""
    bins = spec.spec_spectrum_bins_1d((n,), J=j)
    for b, window in enumerate(bins["windows"]):
        assert bins["borders"][b] == _border_from_the_kernel(window)
    if n == 32 and j is None:
        assert bins["borders"].tolist() == [5, 4, 3, 3, 2, 2]


@pytest.mark.maths("M-PS-TENSORPROD", "M-PS-1D")
@pytest.mark.parametrize(("n", "border_1d", "border_2d"), [(16, 1, 2), (32, 2, 3), (64, 3, 5)])
def test_border_of_the_low_pass_bin(n: int, border_1d: int, border_2d: int) -> None:
    """The border of the low-pass bin of a 1D block, whose window holds the zero frequency, from
    its kernel computed apart: 1, 2, 3 pixels at 16, 32, 64, where a sum that counted the
    frequencies 0 and N_max twice would give 2, 3, 4. That of a 2D block of the same side, by the
    Hankel sum of M-PS-2D: 2, 3, 5."""
    bins = spec.spec_spectrum_bins_tensor_prod((n, n, n), (2, 1))
    block_2d, block_1d = bins["blocks"]
    assert block_1d["joint_borders"][0] == _border_from_the_kernel(block_1d["joint_windows"][0])
    assert block_1d["joint_borders"][0] == border_1d
    assert block_2d["joint_borders"][0] == border_2d


@pytest.mark.maths("M-PS-1D")
@pytest.mark.parametrize("method", ["fft", "nan_mask"])
@pytest.mark.parametrize(("n", "mode"), [(32, 5), (33, 16), (32, 3)])
def test_spectrum_of_a_cosine_1d(n: int, mode: int, method: str) -> None:
    """A cos(2π k₀ n / N + φ) holds the two modes ±k₀ with the power A² N / 4 each:
    PS_b = A² N W_b(k₀) / (2 Z_b), for ``fft`` and for ``nan_mask`` without a missing pixel
    (its band maps are the cosine times √W_b(k₀)). At N = 33, k₀ = 16 is the last radial
    frequency and not a Nyquist mode: N_k counts both of its modes."""
    amplitude, phase = 1.7, 0.4
    field = amplitude * np.cos(2 * np.pi * mode * np.arange(n) / n + phase)
    bins = spec.spec_spectrum_bins_1d((n,))
    expected = amplitude**2 * n * bins["windows"][:, mode] / (2 * bins["norm"])
    found = spec.spec_spectra_1d(field, True, method=method)
    assert found["method"] == method
    _assert_close(found["PS"][0, 0, 0].real, expected)
    assert np.all(found["PS"].imag == 0.0)


@pytest.mark.maths("M-PS-1D")
def test_equal_power_in_every_mode_gives_one_1d() -> None:
    """An impulse of height √N has |x̂|² = 1 at every mode: every bin is 1, a weighted mean."""
    field = np.zeros(32)
    field[11] = math.sqrt(32)
    _assert_close(spec.spec_spectra_1d(field, True)["PS"][0, 0, 0].real, np.ones(6))


def _bands_in_pixel_space(filled: Array, bins: dict[str, Any]) -> Array:
    """``(n_b, N)``: the band maps of one map of even size N, each computed in pixel space as
    the circular convolution with the kernel of √W_b, f_b[n] = Σ_m h_b[m] x[n - m], with explicit
    sums over the pixels; ``h_b[m] = (1/N) Σ_k √W_b(|k|) cos(2π k m / N)``."""
    n = filled.size
    signed = np.rint(np.fft.fftfreq(n) * n)
    out = np.zeros((bins["n_bins"], n))
    for b in range(bins["n_bins"]):
        root = np.sqrt(bins["windows"][b])[np.abs(signed).astype(int)]
        kernel = [float(np.sum(root * np.cos(2 * np.pi * signed * m / n))) / n for m in range(n)]
        for pixel in range(n):
            out[b, pixel] = sum(kernel[m] * filled[(pixel - m) % n] for m in range(n))
    return out


@pytest.mark.maths("M-PS-1D")
@pytest.mark.parametrize("method", ["pbc_mask", "nan_mask", "pbc_nan_mask"])
def test_band_estimators_1d_in_pixel_space(method: str) -> None:
    """The three band estimators on one map of 32 pixels, with the band maps computed in pixel
    space, without a Fourier transform of the data: the filling with the mean of the valid
    pixels, the hard mask of border β_b, the observed pixels, and the prefactor N / Σ weight."""
    n = 32
    field = _field((n,), seed=1001)
    missing = np.zeros(n, dtype=bool)
    if method != "pbc_mask":
        missing[[9, 10, 11, 20]] = True
    data = np.where(missing, np.nan, field)
    bins = spec.spec_spectrum_bins_1d((n,))
    bands = _bands_in_pixel_space(np.where(missing, field[~missing].mean(), field), bins)
    expected = np.zeros(bins["n_bins"])
    for b in range(bins["n_bins"]):
        weight = (~missing).astype(float)
        if method != "nan_mask":
            border = int(bins["borders"][b])
            weight = weight * ((np.arange(n) >= border) & (np.arange(n) < n - border))
        expected[b] = n / weight.sum() * np.sum(weight * bands[b] ** 2) / bins["norm"][b]
    found = spec.spec_spectra_1d(data, method != "nan_mask", method=method)
    assert found["method"] == method
    _assert_close(found["PS"][0, 0, 0].real, expected)


@pytest.mark.maths("M-PS-1D")
def test_channel_pairs_and_batch_1d() -> None:
    """``(Nb, Nc, Nc, n_b)``: NaN below the diagonal and at the pairs left out; the auto spectra
    are those of each map alone; a 2D array is read as (Nc, N) (M-DATA-1D)."""
    field = _field((2, 3, 32), seed=1002)
    cross = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1]], dtype=bool)
    found = spec.spec_spectra_1d(field, True, cross_matrix=cross)["PS"]
    assert found.shape == (2, 3, 3, 6)
    assert np.array_equal(~np.isnan(found[..., 0].real), np.broadcast_to(cross, (2, 3, 3)))
    alone = spec.spec_spectra_1d(field[1, 2], True)["PS"]
    _assert_close(found[1, 2, 2].real, alone[0, 0, 0].real)
    as_channels = spec.spec_spectra_1d(field[0], True)["PS"]
    assert as_channels.shape == (1, 3, 3, 6)


@pytest.mark.maths("M-PS-1D")
@pytest.mark.parametrize(
    ("has_nan", "pbc", "expected"),
    [
        (False, True, "fft"),
        (False, False, "pbc_mask"),
        (True, True, "nan_mask"),
        (True, False, "pbc_nan_mask"),
    ],
)
def test_choice_of_estimator_1d(has_nan: bool, pbc: bool, expected: str) -> None:
    """The table of M-PS-2D, on 1D data."""
    field = _field((32,), seed=1003)
    if has_nan:
        field[14:17] = np.nan
    assert spec.spec_spectra_1d(field, pbc)["method"] == expected


# ====================================================================== tensor products


def _one_block_cases() -> list[Any]:
    cases = []
    for blocks, shape in (((2,), (16, 32)), ((1,), (32,))):
        for method, pbc, masked in (
            ("fft", True, False),
            ("pbc_mask", False, False),
            ("pbc_mask", True, False),  # asked for by name on periodic data: cropped, as in 2D
            ("nan_mask", True, True),
            ("pbc_nan_mask", False, True),
        ):
            name = f"{len(shape)}d-{method}-{'pbc' if pbc else 'open'}"
            cases.append(pytest.param(blocks, shape, method, pbc, masked, id=name))
    return cases


@pytest.mark.maths("M-PS-TENSORPROD", "M-PS-1D")
@pytest.mark.parametrize(("blocks", "shape", "method", "pbc", "masked"), _one_block_cases())
def test_one_block_is_the_geometry_of_its_block(
    blocks: tuple[int, ...], shape: tuple[int, ...], method: str, pbc: bool, masked: bool
) -> None:
    """A product of one block has no low-pass bin, and its spectrum is that of M-PS-2D (which
    STL's fixtures check) or of M-PS-1D on the same data, for each estimator (OP-82)."""
    field = _field((2, 2, *shape), seed=1004)
    if masked:
        field[(slice(None), slice(None), *(slice(3, 6) for _ in shape))] = np.nan
    product = spec.spec_spectra_tensor_prod(field, blocks, (pbc,), method=method)
    if blocks == (2,):
        alone = spec.spec_spectra_2d(field, pbc, method=method)
    else:
        alone = spec.spec_spectra_1d(field, pbc, method=method)
    assert product["bins"]["lowpass"] is False
    assert product["method"] == alone["method"] == method
    _assert_close(product["PS"].real, alone["PS"].real)
    block = product["bins"]["blocks"][0]
    assert np.array_equal(block["joint_borders"], alone["bins"]["borders"])
    assert np.array_equal(block["joint_windows"], alone["bins"]["windows"])


@pytest.mark.maths("M-PS-TENSORPROD")
def test_bins_of_a_product_are_read_per_block() -> None:
    """Blocks of different sizes and dimensions: N_max, J, the band and the number of bins of
    each block are those of its geometry alone; each has its low-pass bin at index 0, of centre
    0, a Gaussian of the frequency equal to 1 at 0 and to 1/2 at c_0 exp(-hΔ), where the first
    bin is 1/2; Z_φ = Σ_k N_k W_φ(k)."""
    bins = spec.spec_spectrum_bins_tensor_prod((32, 16, 32), (2, 1))
    assert bins["lowpass"] is True
    assert bins["shape"] == (5, 7)
    block_2d, block_1d = bins["blocks"]
    alone_2d = spec.spec_spectrum_bins_2d((32, 16))
    alone_1d = spec.spec_spectrum_bins_1d((32,))
    for block, alone in ((block_2d, alone_2d), (block_1d, alone_1d)):
        for key in ("J", "Jmin", "n_bins", "N_max", "k_min", "k_max"):
            assert block[key] == alone[key]
        assert np.array_equal(block["joint_windows"][1:], alone["windows"])
        assert np.array_equal(block["joint_norm"][1:], alone["norm"])
        assert np.array_equal(block["joint_borders"][1:], alone["borders"])
        assert block["joint_centers"][0] == 0.0
        lowpass = block["joint_windows"][0]
        assert lowpass[0] == 1.0
        delta = math.log(alone["k_max"] / alone["k_min"]) / alone["n_bins"]
        half = alone["centers"][0] * math.exp(-math.sqrt(2 * math.log(2)) * delta)
        distance = math.log(half) - math.log(alone["centers"][0])
        assert math.exp(-(distance**2) / (2 * delta**2)) == pytest.approx(0.5, rel=1e-14)
        k = np.arange(alone["N_max"] + 1)
        np.testing.assert_allclose(lowpass, 0.5 ** ((k / half) ** 2), rtol=1e-13)
        assert block["joint_norm"][0] == pytest.approx(float(lowpass @ alone["n_modes"]), rel=1e-14)
    assert (block_2d["J"], block_1d["J"]) == (2, 3)
    per_block = spec.spec_spectrum_bins_tensor_prod(
        (32, 32, 32), (2, 1), J=(3, 4), Jmin=(1, 0), n_bins=(None, 5)
    )
    assert [b["n_bins"] for b in per_block["blocks"]] == [4, 5]
    assert [b["Jmin"] for b in per_block["blocks"]] == [1, 0]
    assert per_block["shape"] == (5, 6)


def _joint_windows(bins: dict[str, Any], shape: tuple[int, ...]) -> Array:
    """``(n'_0, n'_1, N1, N2, N3)``: the joint windows of a product of a 2D and a 1D block, built
    apart with an outer product of the block windows at each mode, the mean left out of the bin
    (0, 0)."""
    n1, n2, n3 = shape
    k1 = np.rint(np.fft.fftfreq(n1) * n1)
    k2 = np.rint(np.fft.fftfreq(n2) * n2)
    radial_2d = np.rint(np.hypot(k1[:, None], k2[None, :])).astype(int)
    radial_1d = np.abs(np.rint(np.fft.fftfreq(n3) * n3)).astype(int)
    w0, w1 = (block["joint_windows"] for block in bins["blocks"])
    n_max = bins["blocks"][0]["N_max"]
    at_modes_2d = np.where(radial_2d <= n_max, w0[:, np.minimum(radial_2d, n_max)], 0.0)
    out: Array = np.einsum("axy,bz->abxyz", at_modes_2d, w1[:, radial_1d])
    out[0, 0, 0, 0, 0] = 0.0
    return out


@pytest.mark.maths("M-PS-TENSORPROD")
def test_spectrum_of_a_product_of_cosines() -> None:
    """cos(2π (k₁ n₁/N₁ + k₂ n₂/N₂)) cos(2π k₃ n₃/N₃) holds four modes of power N_pix / 16 each:
    PS_b = N_pix W⁽⁰⁾_{b₀}(round(|(k₁, k₂)|)) W⁽¹⁾_{b₁}(k₃) / (4 Z_b) in every joint bin, the
    low-pass bins included, with Z_b = Z⁽⁰⁾ Z⁽¹⁾, less 1 for the bin (0, 0) that leaves the mean
    out. ``nan_mask`` without a missing pixel gives the same."""
    shape = (16, 16, 32)
    k1, k2, k3 = 2, -1, 3
    n1, n2, n3 = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    field = np.cos(2 * np.pi * (k1 * n1 / 16 + k2 * n2 / 16)) * np.cos(2 * np.pi * k3 * n3 / 32)
    found = spec.spec_spectra_tensor_prod(field, (2, 1), (True, True))
    block_2d, block_1d = found["bins"]["blocks"]
    norm = np.outer(block_2d["joint_norm"], block_1d["joint_norm"])
    norm[0, 0] -= 1.0
    radial = round(math.hypot(k1, k2))
    expected = (
        field.size
        * np.outer(block_2d["joint_windows"][:, radial], block_1d["joint_windows"][:, k3])
        / (4 * norm)
    )
    assert found["PS"].shape == (1, 1, 1, 5, 7)
    _assert_close(found["PS"][0, 0, 0].real, expected)
    forced = spec.spec_spectra_tensor_prod(field, (2, 1), (True, True), method="nan_mask")
    _assert_close(forced["PS"][0, 0, 0].real, expected)


@pytest.mark.maths("M-PS-TENSORPROD")
@pytest.mark.parametrize(
    ("blocks", "shape"),
    [
        ((2, 1), (16, 16, 16)),
        ((1, 2), (16, 16, 16)),
        ((1, 1), (32, 16)),
        ((2, 1, 1), (16, 16, 16, 16)),
    ],
)
def test_equal_power_gives_one_and_the_mean_is_left_out(
    blocks: tuple[int, ...], shape: tuple[int, ...]
) -> None:
    """An impulse of height √N_pix has |x̂|² = 1 at every mode: every joint bin is 1, the bin with
    the low-pass bin in every block included, whose normalisation leaves the mean out as its
    window does. A constant is in no bin: adding one changes nothing."""
    pbc = (True,) * len(blocks)
    field = np.zeros(shape)
    field[(1,) * len(shape)] = math.sqrt(field.size)
    found = spec.spec_spectra_tensor_prod(field, blocks, pbc)["PS"][0, 0, 0].real
    _assert_close(found, np.ones(found.shape))
    seeded = _field(shape, seed=1005)
    first = spec.spec_spectra_tensor_prod(seeded, blocks, pbc)["PS"]
    second = spec.spec_spectra_tensor_prod(seeded + 3.0, blocks, pbc)["PS"]
    _assert_close(second.real, first.real)


@pytest.mark.maths("M-PS-TENSORPROD", "M-PS-1D")
def test_spectrum_of_a_product_of_fields_is_the_product_of_their_spectra() -> None:
    """x[n⁽⁰⁾, n⁽¹⁾] = u[n⁽⁰⁾] v[n⁽¹⁾]: x̂ = û v̂, and the windows and the normalisations are
    products, so that for ``fft`` the joint bin (b₀, b₁) without a low-pass bin is
    PS(u)_{b₀} PS(v)_{b₁}, with the spectra of M-PS-2D (which STL's fixtures check) and of
    M-PS-1D. With two 1D blocks of different sizes too."""
    u, v = _field((16, 32), seed=1006), _field((32,), seed=1007)
    found = spec.spec_spectra_tensor_prod(u[:, :, None] * v[None, None, :], (2, 1), (True, True))
    ps_u = spec.spec_spectra_2d(u, True)["PS"][0, 0, 0].real
    ps_v = spec.spec_spectra_1d(v, True)["PS"][0, 0, 0].real
    _assert_close(found["PS"][0, 0, 0, 1:, 1:].real, np.outer(ps_u, ps_v))
    w = _field((16,), seed=1008)
    found = spec.spec_spectra_tensor_prod(v[:, None] * w[None, :], (1, 1), (True, True))
    ps_w = spec.spec_spectra_1d(w, True)["PS"][0, 0, 0].real
    _assert_close(found["PS"][0, 0, 0, 1:, 1:].real, np.outer(ps_v, ps_w))


@pytest.mark.maths("M-PS-TENSORPROD")
@pytest.mark.parametrize(
    ("pbc", "masked", "method", "expected_method"),
    [
        pytest.param((True, True), False, "auto", "fft", id="periodic"),
        pytest.param((True, False), False, "auto", "pbc_mask", id="open-1d-block"),
        pytest.param((False, True), False, "auto", "pbc_mask", id="open-2d-block"),
        pytest.param((False, False), False, "auto", "pbc_mask", id="open"),
        pytest.param((True, True), True, "auto", "nan_mask", id="periodic-masked"),
        pytest.param((False, True), True, "auto", "pbc_nan_mask", id="open-2d-block-masked"),
        pytest.param((True, True), False, "pbc_mask", "pbc_mask", id="periodic-by-name"),
        pytest.param(
            (True, True), True, "pbc_nan_mask", "pbc_nan_mask", id="periodic-masked-by-name"
        ),
    ],
)
def test_estimators_of_a_product_rebuilt_apart(
    pbc: tuple[bool, bool], masked: bool, method: str, expected_method: str
) -> None:
    """The automatic choice (``pbc_mask`` or ``pbc_nan_mask`` as soon as one block is not
    periodic) and each estimator on a 16 x 16 x 16 product of two channels, against the
    formulas rebuilt apart: the joint windows by an outer product, the band maps by one inverse
    FFT per bin, the hard mask of each block that is not periodic only, along its own axes, and
    the observed pixels of the product grid. When every block is periodic and ``pbc_mask`` or
    ``pbc_nan_mask`` is asked for by name, every block is cropped."""
    shape = (16, 16, 16)
    field = _field((1, 2, *shape), seed=1009)
    missing = np.zeros(shape, dtype=bool)
    if masked:
        missing[2:5, 3:6, 8:10] = True
        missing[10, 12, 1] = True
    data = np.where(missing, np.nan, field)
    found = spec.spec_spectra_tensor_prod(data, (2, 1), pbc, method=method)
    assert found["method"] == expected_method
    cropped = [not periodic or all(pbc) for periodic in pbc]
    bins = found["bins"]
    windows = _joint_windows(bins, shape)
    filled = np.where(missing, field[:, :, ~missing].mean(axis=-1)[..., None, None, None], field)
    x_hat = np.fft.fftn(filled, axes=(2, 3, 4), norm="ortho")
    expected = np.full((1, 2, 2, *bins["shape"]), np.nan)
    pixels = np.arange(16)
    for b0 in range(bins["shape"][0]):
        for b1 in range(bins["shape"][1]):
            window = windows[b0, b1]
            if expected_method == "fft":
                weight = None
            else:
                weight = (~missing).astype(float)
                if cropped[0] and expected_method != "nan_mask":
                    border = int(bins["blocks"][0]["joint_borders"][b0])
                    inside = (pixels >= border) & (pixels < 16 - border)
                    weight = weight * inside[:, None, None] * inside[None, :, None]
                if cropped[1] and expected_method != "nan_mask":
                    border = int(bins["blocks"][1]["joint_borders"][b1])
                    weight = weight * ((pixels >= border) & (pixels < 16 - border))[None, None, :]
            bands = np.fft.ifftn(x_hat * np.sqrt(window), axes=(2, 3, 4), norm="ortho").real
            for c1, c2 in ((0, 0), (0, 1), (1, 1)):
                if weight is None:
                    power = (x_hat[0, c1] * np.conj(x_hat[0, c2])).real
                    expected[0, c1, c2, b0, b1] = np.sum(window * power) / window.sum()
                else:
                    total = np.sum(weight * bands[0, c1] * bands[0, c2])
                    expected[0, c1, c2, b0, b1] = (
                        field[0, 0].size / weight.sum() * total / window.sum()
                    )
    _assert_close(found["PS"].real, expected)
    assert np.all(found["PS"].imag[np.isfinite(found["PS"].real)] == 0.0)


@pytest.mark.maths("M-PS-TENSORPROD")
def test_periodic_blocks_are_not_cropped() -> None:
    """Without missing pixels ``nan_mask`` equals ``fft`` (Parseval); and ``pbc_mask`` with one
    block that is not periodic differs from it only through the crop of that block: with a field
    that is constant along the block that is not periodic, its band maps are too, the crop
    changes no mean, and the spectrum is that of ``fft``."""
    field = _field((16, 16, 16), seed=1010)
    periodic = spec.spec_spectra_tensor_prod(field, (2, 1), (True, True))["PS"].real
    forced = spec.spec_spectra_tensor_prod(field, (2, 1), (True, True), method="nan_mask")
    _assert_close(forced["PS"].real, periodic)
    along = np.broadcast_to(_field((16, 16, 1), seed=1011), (16, 16, 16))
    open_block = spec.spec_spectra_tensor_prod(along, (2, 1), (True, False))
    assert open_block["method"] == "pbc_mask"
    reference = spec.spec_spectra_tensor_prod(along, (2, 1), (True, True))["PS"].real
    _assert_close(open_block["PS"].real, reference)
    # Cropping the 2D block instead does change it: the field varies along that block.
    other = spec.spec_spectra_tensor_prod(along, (2, 1), (False, True))["PS"].real
    assert np.nanmax(np.abs(other - reference)) > 1e-3 * np.nanmax(np.abs(reference))


@pytest.mark.maths("M-PS-TENSORPROD")
@pytest.mark.parametrize(
    ("blocks", "shape", "pbc", "order", "masked"),
    [
        pytest.param((2, 1), (16, 32, 16), (False, True), (1, 0), False, id="2d-1d-open-2d"),
        pytest.param((2, 1), (16, 32, 16), (True, False), (1, 0), True, id="2d-1d-masked"),
        pytest.param((1, 1, 1), (16, 32, 16), (True, False, True), (1, 2, 0), False, id="1d-1d-1d"),
    ],
)
def test_the_order_of_the_blocks_permutes_the_bin_axes(
    blocks: tuple[int, ...],
    shape: tuple[int, ...],
    pbc: tuple[bool, ...],
    order: tuple[int, ...],
    masked: bool,
) -> None:
    """The same field with its blocks in another order (its axes, its blocks and their
    periodicity permuted together) has the same spectrum with its bin axes permuted, to
    rounding: for the band estimators with a block that is not periodic, with missing pixels,
    with a 2D block after a 1D block, and with three blocks."""
    field = _field(shape, seed=1012)
    if masked:
        field[2:4, 5:9, 6:8] = np.nan
    found = spec.spec_spectra_tensor_prod(field, blocks, pbc)
    assert found["method"] == ("pbc_nan_mask" if masked else "pbc_mask")
    # The spatial axes of each block, then the blocks in their new order.
    starts = np.cumsum((0, *blocks))
    axes = [list(range(starts[a], starts[a + 1])) for a in range(len(blocks))]
    moved = np.transpose(field, [axis for a in order for axis in axes[a]])
    permuted = spec.spec_spectra_tensor_prod(
        moved, [blocks[a] for a in order], [pbc[a] for a in order]
    )
    expected = np.transpose(found["PS"][0, 0, 0].real, order)
    _assert_close(permuted["PS"][0, 0, 0].real, expected)


@pytest.mark.maths("M-PS-TENSORPROD")
def test_channel_pairs_of_a_product() -> None:
    """``(Nb, Nc, Nc, n'_0, n'_1)``: NaN below the diagonal and at the pairs that ``cross_matrix``
    leaves out, the other pairs as without it; the auto spectra are those of each map alone."""
    field = _field((2, 3, 16, 16), seed=1013)
    cross = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1]], dtype=bool)
    every = spec.spec_spectra_tensor_prod(field, (1, 1), (True, False))["PS"]
    found = spec.spec_spectra_tensor_prod(field, (1, 1), (True, False), cross_matrix=cross)["PS"]
    assert found.shape == (2, 3, 3, 5, 5)
    kept = np.broadcast_to(cross[None, :, :, None, None], found.shape)
    assert np.array_equal(~np.isnan(found.real), kept)
    assert np.array_equal(found[kept], every[kept])
    alone = spec.spec_spectra_tensor_prod(field[1, 2], (1, 1), (True, False))["PS"]
    _assert_close(found[1, 2, 2].real, alone[0, 0, 0].real)


# ====================================================================== errors


def _missing_everywhere_in_one_channel() -> Array:
    field = np.ones((2, 16, 16, 16))
    field[1] = np.nan
    return field


@pytest.mark.maths("M-PS-1D", "M-PS-TENSORPROD")
@pytest.mark.parametrize(
    ("call", "message"),
    [
        pytest.param(
            lambda: spec.spec_spectrum_bins_1d((8,)), "J_min <= J - 2", id="1d-eight-pixels"
        ),
        pytest.param(lambda: spec.spec_spectrum_bins_1d((16, 16)), "not 1D", id="1d-shape"),
        pytest.param(lambda: spec.spec_spectrum_bins_1d((1,)), "at least 2 pixels", id="1d-one"),
        pytest.param(
            lambda: spec.spec_spectrum_bins_1d((32,), n_bins=0), "positive", id="1d-no-bin"
        ),
        pytest.param(
            lambda: spec.spec_spectra_1d(np.ones(32, dtype=complex), True), "real", id="1d-complex"
        ),
        pytest.param(
            lambda: spec.spec_spectra_1d(np.ones((1, 1, 1, 32)), True), "axes", id="1d-four-axes"
        ),
        pytest.param(
            lambda: spec.spec_spectra_1d(np.full((2, 32), np.nan), True),
            "no pixel is valid in every batch element and channel",
            id="1d-no-observed-pixel",
        ),
        pytest.param(
            lambda: spec.spec_spectrum_bins_tensor_prod((16, 16, 16), (2, 3)),
            "2 for a 2D block and 1 for a 1D",
            id="product-blocks",
        ),
        pytest.param(
            lambda: spec.spec_spectra_tensor_prod(np.ones((16, 16)), (2, 1), (True, True)),
            "spatial axes",
            id="product-too-few-axes",
        ),
        pytest.param(
            lambda: spec.spec_spectra_tensor_prod(
                np.ones((16, 16, 16), dtype=complex), (2, 1), (True, True)
            ),
            "real",
            id="product-complex",
        ),
        pytest.param(
            lambda: spec.spec_spectra_1d(np.r_[np.nan, np.ones(31)], True, method="fft"),
            "missing pixels",
            id="1d-nan-with-fft",
        ),
        pytest.param(
            lambda: spec.spec_spectra_1d(np.ones(32), None),  # type: ignore[arg-type]
            "pbc",
            id="1d-pbc-none",
        ),
        pytest.param(
            lambda: spec.spec_spectra_1d(np.r_[1.0, np.full(31, np.nan)], False),
            "no observed pixel lies inside its border",
            id="1d-null-bin-of-pbc-nan-mask",
        ),
        pytest.param(
            lambda: spec.spec_spectrum_bins_tensor_prod((16, 16, 8), (2, 1)),
            r"block 1, of sizes \(8,\): J=1, J_min=0",
            id="product-eight-pixel-block",
        ),
        pytest.param(
            lambda: spec.spec_spectrum_bins_tensor_prod((16, 16, 16), (2, 2)),
            "sizes of every block",
            id="product-shape",
        ),
        pytest.param(
            lambda: spec.spec_spectrum_bins_tensor_prod((16, 16, 16), (2, 1), Jmin=(0, 0, 0)),
            "one entry per block",
            id="product-jmin-entries",
        ),
        pytest.param(
            lambda: spec.spec_spectra_tensor_prod(np.ones((16, 16, 16)), (2, 1), (True,)),
            "one boolean per block",
            id="product-pbc-entries",
        ),
        pytest.param(
            lambda: spec.spec_spectra_tensor_prod(np.ones((16, 16, 16)), (2, 1), True),  # type: ignore[arg-type]
            "one boolean per block",
            id="product-pbc-not-a-list",
        ),
        pytest.param(
            lambda: spec.spec_spectra_tensor_prod(
                np.where(np.arange(16) == 3, np.nan, np.ones((16, 16, 16))),
                (2, 1),
                (True, False),
                method="pbc_mask",
            ),
            "missing pixels",
            id="product-nan-with-pbc-mask",
        ),
        pytest.param(
            lambda: spec.spec_spectra_tensor_prod(
                _missing_everywhere_in_one_channel(), (2, 1), (True, True)
            ),
            "no pixel is valid in every batch element and channel",
            id="product-no-observed-pixel",
        ),
        pytest.param(
            # The 2D block of 8 x 8 with 30 bins, as in M-PS-2D (P4-06): its bin 24 is the bin 25
            # of the block, after the low-pass bin. No 1D axis with such a border was found
            # (M-PS-1D, "An empty border").
            lambda: spec.spec_spectra_tensor_prod(
                np.ones((8, 8, 16)), (2, 1), (False, True), J=(2, 2), n_bins=(30, None)
            ),
            "block 0, bin 25: its border of 4 pixels covers the whole block",
            id="product-border-covers-a-block",
        ),
        pytest.param(
            lambda: spec.spec_spectra_tensor_prod(
                np.where(np.arange(16) > 0, np.nan, np.ones((16, 16, 16))), (2, 1), (True, False)
            ),
            "no observed pixel lies inside its borders",
            id="product-null-bin-of-pbc-nan-mask",
        ),
    ],
)
def test_errors(call: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()
