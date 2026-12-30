"""The oracle of the 2D power spectrum against STL's parity fixtures (task T4.2, issue #149;
maths.md §1.9, M-PS-2D, with M-NORM, M-FLAT and M-CHAN; reference, §4.2; transfer document, Part II,
§12.11 and §14.3).

The fixtures of T4.3 (``spectrum_2d``, ``statistics_ps_2d``, STL `master` at ``8eaf769``) hold
STL's spectra, bins and statistics with the spectrum. The oracle runs on the same fields, with
the parameters the manifest records, and every stored array is compared with ``assert_parity``:
same shape, NaN at the same positions, values within the float64 tolerances of transfer document,
Part II, §14.3 (for ``mean``, atol = 0.1 x rtol x sqrt(max(var))). The fixtures hold STL's
frequencies in cycles per pixel, the oracle's are in mode units: a frequency k is k / (2 N_max)
there.

The oracle's Bessel function J₀ is checked against its power series summed exactly, with
Python's ``decimal``, not against ``torch.special.bessel_j0``, which is off by up to 3.8e-7 in
float64 (decision of the maintainer on #149); the borders that depend on it are compared with
STL's in ``spectrum_2d``.

On odd sizes (LF61; OP-20, closed), where the fixtures hold nothing, the oracle is checked on a
field whose spectrum is known, a cosine, and on its count of modes.

Every test runs in the fast tier. In the open configurations of ``statistics_ps_2d``, S3, S4 and
the vectors, whose values LF57 changed on purpose (M-CROP), and the families LF33 changed
(M-COV: var and its reference everywhere, S1, S2 and the s2 reference open or masked, S3 and S4
masked, the vectors where one of them moves), are no longer compared with STL
(``tests/parity/_compare.py``, ``REMOVED``); the other families are.

``spec_spectra_2d`` is the oracle of 1.0.0, which bins each mode at a rounded radial frequency, as
STL: it stays compared with STL here, whole. Since LF49 the statistics (``spec_apply``) hold the
spectrum of ``spec_spectra_frequency_2d`` instead (M-PS-FREQ; ``test_spectra_frequency.py``), so
their spectrum, its reference and the vectors are no longer STL's.

A disagreement is a finding about ``docs/maths.md`` or about the oracle: do not change the
oracle, a fixture or a tolerance to make a test pass; report the configuration and the
coefficients on the issue.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from functools import cache
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel._spec import cartesian, common
from estel._spec import spectra as spec
from tests.parity._compare import (
    SCALE_AXES,
    assert_parity,
    compares,
    load_fixture,
    lowpass_in_vector,
    read_manifest,
    wavelet_terms,
    without_cross_s1,
)

pytestmark = pytest.mark.maths("M-PS-2D", "M-CHAN", "M-NORM", "M-FLAT")
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4", "PS")
SPECTRUM_OPTIONS = ("J", "Jmin", "n_bins")
BESSEL_TOLERANCE = 1e-12
"""The accuracy that maths §1.9 requires of J₀: an absolute error of at most 1e-12."""
BESSEL_ZEROS = (
    2.404825557695773,
    5.520078110286311,
    8.653727912911013,
    11.791534439014281,
    14.930917708487787,
)
"""The first five zeros of J₀."""


@cache
def _arrays(case: str) -> dict[str, NDArray[Any]]:
    return load_fixture(case)


def _configs(case: str) -> dict[str, dict[str, Any]]:
    configs: dict[str, dict[str, Any]] = read_manifest()[f"{case}.npz"]["parameters"]["configs"]
    return configs


def _cycles(frequency: Any, n_max: int) -> Any:
    """A frequency in mode units, in STL's cycles per pixel (maths §1.9)."""
    return np.asarray(frequency) / (2 * n_max)


# ---------------------------------------------------------------------- spectrum_2d


@pytest.mark.parametrize("name", list(_configs("spectrum_2d")))
def test_bins_equal_the_fixture(name: str) -> None:
    """J, J_min, n_b, k_min, k_max, N_max, the radial frequencies, N_k, the centres, the
    windows, Z_b and the borders β_b of each configuration of ``spectrum_2d``."""
    config, arrays = _configs("spectrum_2d")[name], _arrays("spectrum_2d")
    options = {key: config[key] for key in SPECTRUM_OPTIONS if key in config}
    bins = spec.spec_spectrum_bins_2d(tuple(config["shape"]), **options)
    n_max = bins["N_max"]
    scalars = np.array(
        [
            bins["J"],
            bins["Jmin"],
            bins["n_bins"],
            _cycles(bins["k_min"], n_max),
            _cycles(bins["k_max"], n_max),
            n_max,
        ]
    )
    assert_parity(scalars, arrays[f"{name}_bin_scalars"])
    assert_parity(_cycles(bins["radial_k"], n_max), arrays[f"{name}_radial_k"])
    assert np.array_equal(bins["n_modes"], arrays[f"{name}_n_modes_radial"])
    assert_parity(_cycles(bins["centers"], n_max), arrays[f"{name}_bin_centers"])
    assert_parity(bins["windows"], arrays[f"{name}_bin_windows"])
    assert_parity(bins["norm"], arrays[f"{name}_bin_norm"])
    assert np.array_equal(bins["borders"], arrays[f"{name}_crop_borders"])


@pytest.mark.parametrize("name", list(_configs("spectrum_2d")))
def test_spectra_equal_the_fixture(name: str) -> None:
    """The automatic choice and its spectrum with the auto spectra only (STL's default pairs of
    its spectrum operator, OP-94), and each estimator that accepts the field with every pair
    c1 ≤ c2 (the oracle's default), for each configuration of ``spectrum_2d``."""
    config, arrays = _configs("spectrum_2d")[name], _arrays("spectrum_2d")
    options = {key: config[key] for key in SPECTRUM_OPTIONS if key in config}
    field = arrays[f"{name}_field"]
    auto = spec.spec_spectra_2d(field, config["pbc"], **options, cross_matrix=np.eye(config["Nc"]))
    assert auto["method"] == config["auto"]
    assert auto["method"] == spec.METHODS_2D[int(arrays[f"{name}_auto_method"][0])]
    assert_parity(auto["PS"], arrays[f"{name}_auto"])
    compared = 0
    for method in spec.METHODS_2D:
        key = f"{name}_method_{method}"
        if key in arrays:
            out = spec.spec_spectra_2d(field, config["pbc"], **options, method=method)
            assert_parity(out["PS"], arrays[key])
            compared += 1
    assert compared == (2 if np.isnan(field).any() else 4)


# ---------------------------------------------------------------------- statistics_ps_2d


@pytest.mark.parametrize("name", list(_configs("statistics_ps_2d")))
def test_statistics_with_the_spectrum_equal_the_fixture(name: str) -> None:
    """For each configuration of ``statistics_ps_2d``: the estimator, the spectrum without
    normalisation of the oracle of 1.0.0 (``spec_spectra_2d``), every family of ``norm="self"``
    (STL's ``store_ref``) and of ``norm="ref"`` on the second field (``load_ref``), the reference,
    and the four flat vectors (M-FLAT); but the families and vectors whose values changed on
    purpose (``compares``), the normalised spectrum among them (LF49)."""
    config, arrays = _configs("statistics_ps_2d")[name], _arrays("statistics_ps_2d")
    J, J_PS, Jmin, n_bins = (int(v) for v in arrays[f"{name}_ps_bins"])  # noqa: N806
    assert J == J_PS
    mask = arrays[f"{name}_mask"].astype(bool) if f"{name}_mask" in arrays else None
    pbc, cross_matrix = config["pbc"], config.get("cross_matrix")
    options: dict[str, Any] = {
        "cross_matrix": cross_matrix,
        "compute_PS": True,
        "ref_batch_mean": config["norm_batch_mean"],
        "standardize": False,  # as STL computed the fixture (OP-120)
        **{key: config[key] for key in ("Jmin", "n_bins", "spectrum_method") if key in config},
    }
    target, other = arrays[f"{name}_field"], arrays[f"{name}_ref_field"]

    method = spec.spec_spectrum_method_2d(
        mask is not None, pbc, config.get("spectrum_method", "auto")
    )
    assert method == spec.METHODS_2D[int(arrays[f"{name}_ps_method"][0])]
    x, _ = cartesian.spec_data(target, 2, J, mask, pbc)
    raw = spec.spec_spectra_2d(x, pbc, J, Jmin, config.get("n_bins"), method, cross_matrix)
    assert raw["bins"]["n_bins"] == n_bins
    assert_parity(raw["PS"], arrays[f"{name}_raw_PS"])

    if cross_matrix is not None and not np.diag(np.array(cross_matrix, dtype=bool)).all():
        # A channel without its diagonal entry: STL's normalised statistics of its pairs are
        # NaN (the fixture); the oracle, as ESTEL, refuses to normalise (M-CHAN, OP-30).
        unnormalised = cartesian.spec_apply(
            target, 2, pbc, mask, config["J"], 4, norm="none", **options
        )
        message = r"needs the S2 and the power spectrum of each channel alone; channel\(s\) \[0\]"
        with pytest.raises(ValueError, match=message):
            cartesian.spec_apply(target, 2, pbc, mask, config["J"], 4, norm="self", **options)
        with pytest.raises(ValueError, match=message):
            cartesian.spec_apply(
                other, 2, pbc, mask, config["J"], 4, norm="ref",
                ref=common.spec_reference(unnormalised), **options,
            )  # fmt: skip
        return

    store = cartesian.spec_apply(target, 2, pbc, mask, config["J"], 4, norm="self", **options)
    reference = store["reference"]
    load = cartesian.spec_apply(
        other, 2, pbc, mask, config["J"], 4, norm="ref", ref=reference, **options
    )

    for prefix, out, field in (("store", store, target), ("load", load, other)):
        data, invalid = cartesian.spec_data(field, 2, J, mask, pbc)
        _, var = common.spec_moments(data, 2, invalid)
        for family in (f for f in FAMILIES if compares("statistics_ps_2d", name, f)):
            scale = float(np.sqrt(np.nanmax(var))) if family == "mean" else None
            actual, expected = out[family], arrays[f"{name}_{prefix}_{family}"]
            if family in SCALE_AXES:  # STL has no low-pass scale (LF6)
                actual = wavelet_terms(actual, expected, family)
            if family == "S1":  # the cross S1 is no longer STL's (LF28; M-S1-EPS)
                actual, expected = without_cross_s1(actual), without_cross_s1(expected)
            assert_parity(actual, expected, scale=scale)
    # The references carry the names of their families: var_ref var's, s2_ref (sigma) S2's.
    if compares("statistics_ps_2d", name, "var"):
        assert_parity(reference["var"], arrays[f"{name}_var_ref"])
    if compares("statistics_ps_2d", name, "S2"):
        s2_ref = arrays[f"{name}_s2_ref"]
        assert_parity(wavelet_terms(reference["sigma"], s2_ref, "sigma"), s2_ref)
    if compares("statistics_ps_2d", name, "PS"):
        assert_parity(reference["sigma_PS"], arrays[f"{name}_ps_ref"])

    if not compares("statistics_ps_2d", name, "vector"):
        return
    # The vectors without the terms of the low-pass scale, which STL does not compute (LF6).
    averaged = {f: store[f].mean(axis=0, keepdims=True) for f in FAMILIES}
    kept = ~lowpass_in_vector(store, FAMILIES, flatten_complex=False)
    real = ~lowpass_in_vector(store, FAMILIES)
    of_mean = ~lowpass_in_vector(averaged, FAMILIES, flatten_complex=False)
    vectors = {
        "vector": common.spec_flatten(store, mask_st=kept),
        "vector_real": common.spec_flatten(store, flatten_complex=True, mask_st=real),
        "vector_batch_mean": common.spec_flatten(store, mean_along_batch=True, mask_st=of_mean),
        "load_vector": common.spec_flatten(load, mask_st=kept),
    }
    for key, vector in vectors.items():
        assert_parity(vector, arrays[f"{name}_{key}"])


def test_statistics_without_the_spectrum_are_unchanged() -> None:
    """Without ``compute_PS``, ``spec_apply`` returns no PS, and the same statistics, reference
    and vector as with it, PS left out."""
    arrays = _arrays("statistics_ps_2d")
    field = arrays["periodic_J2_field"]
    without = cartesian.spec_apply(field, 2, True, None, 2, 4, norm="self", flatten=True)
    with_ps = cartesian.spec_apply(
        field, 2, True, None, 2, 4, norm="self", flatten=True, compute_PS=True
    )
    assert "PS" not in without
    assert "sigma_PS" not in without["reference"]
    for family in FAMILIES[:-1]:
        assert np.array_equal(without[family], with_ps[family], equal_nan=True)
    n_ps = int(np.isfinite(with_ps["PS"]).sum())
    assert np.array_equal(without["vector"], with_ps["vector"][:-n_ps])


@pytest.mark.parametrize("masked", [False, True])
def test_spectrum_is_computed_after_the_standardisation(masked: bool) -> None:
    """With ``standardize``, the spectrum of ``spec_apply`` is that of the field standardised by
    ``spec_standardize`` (maths §1.9, "Field"; decision 3 on #149): no fixture sets
    ``standardize``."""
    arrays = _arrays("statistics_ps_2d")
    name = "open_masked" if masked else "periodic"
    pbc = _configs("statistics_ps_2d")[name]["pbc"]
    mask = arrays[f"{name}_mask"].astype(bool) if masked else None
    field = arrays[f"{name}_field"]
    out = cartesian.spec_apply(
        field, 2, pbc, mask, None, 4, norm="none", standardize=True, compute_PS=True
    )
    x, invalid = cartesian.spec_data(field, 2, 3, mask, pbc)
    standardized, _, _ = common.spec_standardize(x, 2, invalid)
    assert_parity(out["PS"], spec.spec_spectra_frequency_2d(standardized, pbc)["PS"])


# ---------------------------------------------------------------------- the Bessel function J₀


def _exact_j0(x: float) -> float:
    """J₀(x) from its power series Σ_m (-x²/4)^m / (m!)², summed in decimal arithmetic with
    enough digits that the cancellation between its terms, of size up to e^x, costs nothing."""
    with localcontext() as context:
        context.prec = int(x / math.log(10)) + 40
        quarter = -(Decimal(x) ** 2) / 4
        total, term, m = Decimal(0), Decimal(1), 0
        while m < 2 or abs(term) > Decimal(10) ** -40:
            total += term
            m += 1
            term = term * quarter / (m * m)
        return float(total)


def test_bessel_j0_equals_its_series() -> None:
    """The oracle's J₀ against its power series summed exactly, to the 1e-12 of maths §1.9, on
    [0, 256 π] (images up to 512 pixels): the small arguments, the first zeros, the
    neighbourhood of x = 5, and points spread over the range."""
    rng = np.random.default_rng(149)
    x = np.concatenate(
        [
            [0.0, 1e-6, 0.5, 4.99, 5.0, 5.0001, 5.01, 14.0, 30.0],
            BESSEL_ZEROS,
            rng.uniform(0.0, 20.0, 12),
            rng.uniform(20.0, 256 * math.pi, 12),
            [256 * math.pi],
        ]
    )
    expected = np.array([_exact_j0(float(v)) for v in x])
    np.testing.assert_allclose(spec.spec_bessel_j0(x), expected, rtol=0, atol=BESSEL_TOLERANCE)


# ---------------------------------------------------------------------- odd sizes (LF61)


@pytest.mark.parametrize("method", ["fft", "nan_mask"])
@pytest.mark.parametrize(
    ("shape", "mode"),
    [
        pytest.param((15, 17), (3, -4), id="15x17"),
        # k₂ = 8 is the last column of the half plane of 17 columns, and not a Nyquist column:
        # the full plane holds its mirror, k₂ = -8.
        pytest.param((16, 17), (0, 8), id="16x17-last-column"),
    ],
)
def test_spectrum_of_a_cosine_on_an_odd_size(
    shape: tuple[int, int], mode: tuple[int, int], method: str
) -> None:
    """On an odd size (LF61; OP-20, closed), the spectrum of a cos(2π (k₁ n₁/N₁ + k₂ n₂/N₂)), which
    holds the two modes ±(k₁, k₂) with the power N_pix / 4 each, is PS_b = N_pix W_b(k) / (2 Z_b)
    with k = round(|(k₁, k₂)|): for ``fft``, and for ``nan_mask`` without a missing pixel, whose
    band maps are the cosine times √W_b(k), of the shape of the data. N_k counts both modes."""
    n1, n2 = shape
    k1, k2 = mode
    rows, cols = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
    field = np.cos(2 * np.pi * (k1 * rows / n1 + k2 * cols / n2))
    bins = spec.spec_spectrum_bins_2d(shape, J=2)
    k = round(math.hypot(k1, k2))
    assert k <= bins["N_max"]
    expected = n1 * n2 * bins["windows"][:, k] / (2 * bins["norm"])
    found = spec.spec_spectra_2d(field, True, J=2, method=method)["PS"]
    assert_parity(found[0, 0, 0].real, expected)


def test_modes_of_an_odd_size_are_those_of_the_full_plane() -> None:
    """N_k on an odd size: 17 x 17 holds every mode with round(|**k**|) ≤ N_max = 8, as 33 x 33
    does, where 16 x 16, with the same N_max, lacks those of k₁ = 8 and of k₂ = 8 (it holds the
    Nyquist modes -8 only), all of the radial frequency 8."""
    odd = spec.spec_spectrum_bins_2d((17, 17), J=2)["n_modes"]
    larger = spec.spec_spectrum_bins_2d((33, 33), J=2)["n_modes"]
    even = spec.spec_spectrum_bins_2d((16, 16), J=2)["n_modes"]
    assert np.array_equal(odd, larger[:9])
    assert np.array_equal(odd[:8], even[:8])
    assert even[8] < odd[8]
    assert odd[1] == 8  # (±1, 0), (0, ±1), (±1, ±1)


# ---------------------------------------------------------------------- errors


def _disjoint_maps() -> NDArray[np.float64]:
    """Two channels, each missing the half of the pixels that the other has, and one channel
    missing every pixel: no pixel is valid in every map."""
    field = np.ones((3, 16, 16))
    field[0, :, :8] = np.nan
    field[1, :, 8:] = np.nan
    field[2] = np.nan
    return field


def _observed_on_the_edge() -> NDArray[np.float64]:
    """One map observed on its first row only, inside no border (β_b ≥ 3 at 16 x 16)."""
    field = np.full((16, 16), np.nan)
    field[0] = 1.0
    return field


@pytest.mark.parametrize(
    ("call", "message"),
    [
        pytest.param(
            lambda: spec.spec_spectrum_bins_2d((32, 32), J=3, Jmin=2), "J_min", id="Jmin-too-large"
        ),
        pytest.param(
            lambda: spec.spec_spectra_2d(np.where(np.eye(16) > 0, np.nan, 1.0), True, method="fft"),
            "missing pixels",
            id="nan-with-fft",
        ),
        pytest.param(
            lambda: spec.spec_spectra_2d(np.zeros((16, 16)), None),  # type: ignore[arg-type]
            "pbc",
            id="pbc-none",
        ),
        pytest.param(
            lambda: spec.spec_spectra_2d(
                np.ones((2, 16, 16)), True, cross_matrix=[[True, False], [False, False]]
            ),
            "in no pair",
            id="channel-in-no-pair",
        ),
        pytest.param(
            lambda: cartesian.spec_apply(np.zeros((16, 16)), 2, True, norm="none", Jmin=1),
            "compute_PS=True",
            id="option-without-spectrum",
        ),
        pytest.param(
            lambda: cartesian.spec_apply(
                np.zeros((16, 16)), 2, True, J=1, norm="none", compute_PS=True
            ),
            "compute_PS=False",
            id="J-too-small",
        ),
        pytest.param(
            lambda: cartesian.spec_apply(np.zeros(8), 1, True, norm="none", compute_PS=True),
            r"J=1 < 2 \+ Jmin = 2.*compute_PS=False",
            id="spectrum-of-short-1d-data",
        ),
        pytest.param(
            lambda: spec.spec_spectra_2d(_disjoint_maps(), True),
            "no pixel is valid in every batch element and channel",
            id="no-observed-pixel",
        ),
        pytest.param(
            lambda: spec.spec_spectra_2d(_disjoint_maps(), False),
            "no pixel is valid in every batch element and channel",
            id="no-observed-pixel-open",
        ),
        pytest.param(
            lambda: spec.spec_spectra_2d(_observed_on_the_edge(), False),
            "no observed pixel lies inside its border",
            id="null-bin-of-pbc-nan-mask",
        ),
        pytest.param(
            # 8 x 8, J = 2, 30 bins: the border of bins 24 to 29 is N_max = 4 (P4-06).
            lambda: spec.spec_spectra_2d(np.ones((8, 8)), False, J=2, n_bins=30),
            "bin 24: its border of 4 pixels covers the whole image",
            id="border-covers-the-image",
        ),
        pytest.param(
            lambda: common.spec_normalize(
                {"PS": np.ones((1, 1, 1, 6))}, {"sigma_PS": np.ones((1, 1, 4))}
            ),
            "the same bins",
            id="reference-with-other-bins",
        ),
    ],
)
def test_errors(call: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()
