"""Spec parity of the power spectrum of 1D and 2D data: ``STOperator`` with the spectrum against
the oracle ``estel._spec.spectra`` (tasks T4.1, T4.6, issues #24, #191; LF10 for 1D data;
LF49 for the frequency of each mode of 2D data; maths.md §1.9, §1.16, §2.7, M-NORM, M-FLAT;
reference, §4.2, §5.1).

Small seeded cases, 16 x 16, 16 x 24 or 32 x 32 pixels, or 16 to 64 pixels in 1D, two channels,
every pair c₁ ≤ c₂ but where a case selects some: each estimator forced, and the automatic choice,
with and without missing pixels, periodic or not, with a J_min, a number of bins or a selection of
pairs given, through ``STOperator`` at its default J, which sets the band of the spectrum as the
oracle's default does, L = 1 (on which the spectrum does not depend) and ``norm="none"``; the
non-periodic cases with missing pixels at 32 x 32, J = 3 (decisions on #191, second version); and
the spectrum within the scattering statistics, after the standardisation, normalised by itself
(M-NORM), last in the vector (M-FLAT); and the bricks of the spectrum on odd sizes, 15 x 17, 16 x
17, 17 and 33, every estimator (LF61). Compared with ``assert_parity`` in the run's dtype: float64,
and float32 to the float32 tolerance of transfer document, Part II, §14.3.

A disagreement is a finding about ``docs/maths.md``, about the oracle or about ESTEL: report the
coefficients on an issue, change nothing to make a test pass.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data1D, Data2D, STOperator, _config
from estel._spec import cartesian as spec
from estel._spec import spectra
from estel.backend import _registry
from estel.backend._protocol import DType
from estel.scattering._plan import STPlanSingleDomain
from estel.spectra._estimators import (
    _bands_cartesian,
    build_spectrum_filters_cartesian,
    build_spectrum_plan_cartesian,
    spectrum_floats_cartesian,
)
from tests.parity._compare import assert_parity

pytestmark = [
    pytest.mark.maths("M-PS-2D", "M-PS-FREQ", "M-PS-1D", "M-NORM", "M-FLAT"),
    pytest.mark.dtype,
]
GEOMETRIES = {1: Data1D, 2: Data2D}
SPEC_SPECTRA = {1: spectra.spec_spectra_1d, 2: spectra.spec_spectra_frequency_2d}
"""The oracle of the spectrum, per number of spatial axes."""


@pytest.fixture(autouse=True)
def _run_dtype(monkeypatch: pytest.MonkeyPatch, dtype: DType) -> None:
    monkeypatch.setattr(_config, "_dtype", dtype)


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _field(shape: tuple[int, ...], seed: int = 0) -> NDArray[np.float64]:
    values: NDArray[np.float64] = np.random.default_rng(seed).standard_normal(shape) + 0.3
    return values


def _hole(shape: tuple[int, ...]) -> NDArray[np.bool_]:
    mask = np.zeros(shape, dtype=bool)
    if len(shape) == 1:
        mask[6:8] = True
        mask[12] = True
    else:
        mask[5:8, 3:9] = True
        mask[12, 2] = True
    return mask


WITHOUT_00 = np.array([[False, True], [False, True]])
"""The pairs (0, 1) and (1, 1) of two channels."""
CASES: dict[str, tuple[tuple[int, ...], bool, bool, dict[str, Any]]] = {
    # name: (spatial shape, pbc, masked, options of the oracle's functions of SPEC_SPECTRA)
    "periodic-auto": ((16, 16), True, False, {}),
    "open-auto-rect": ((16, 24), False, False, {}),
    "periodic-mask-auto": ((16, 16), True, True, {}),
    "open-mask-auto": ((32, 32), False, True, {"n_bins": 5}),
    "open-fft": ((16, 16), False, False, {"method": "fft"}),
    "periodic-pbc-mask": ((16, 16), True, False, {"method": "pbc_mask", "n_bins": 3}),
    "open-nan-mask": ((32, 32), False, True, {"method": "nan_mask"}),
    "periodic-pbc-nan-mask-jmin": ((32, 32), True, True, {"method": "pbc_nan_mask", "Jmin": 1}),
    # Some pairs only: the auto spectra, and a pair without the diagonal entry of channel 0.
    "periodic-fft-auto-spectra": ((16, 16), True, False, {"cross_matrix": np.eye(2, dtype=bool)}),
    "open-pbc-mask-pairs": ((16, 24), False, False, {"cross_matrix": WITHOUT_00}),
    "1d-periodic-fft-pairs": ((32,), True, False, {"cross_matrix": WITHOUT_00}),
    "1d-periodic-auto": ((32,), True, False, {}),
    "1d-open-auto": ((32,), False, False, {}),
    "1d-periodic-mask-auto": ((32,), True, True, {}),
    "1d-open-mask-auto": ((32,), False, True, {"n_bins": 5}),
    "1d-open-fft": ((16,), False, False, {"method": "fft"}),
    "1d-periodic-pbc-mask-jmin": ((64,), True, False, {"method": "pbc_mask", "Jmin": 1}),
}


NAMES = {
    "method": "spectrum_method",
    "Jmin": "Jmin",
    "n_bins": "n_bins",
    "cross_matrix": "cross_matrix",
}
"""The options of ``STOperator`` named by those of the oracle."""


@pytest.mark.parametrize("name", list(CASES))
def test_spectrum_equals_the_oracle(name: str, dtype: DType) -> None:
    """``STOperator`` at its default J, with L = 1, without standardisation and with
    ``norm="none"``, equals the oracle (``SPEC_SPECTRA``) at its default J: the estimator chosen and
    the spectrum of every pair c₁ ≤ c₂, NaN below the diagonal."""
    shape, pbc, masked, options = CASES[name]
    field = _field((2, 2, *shape))
    mask = _hole(shape) if masked else None
    data = GEOMETRIES[len(shape)](field, mask=mask, pbc=pbc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-13: tested with the plan
        operator = STOperator(
            data,
            None,
            1,
            standardize=False,  # the oracle of the spectrum takes the field as it is
            **{NAMES[key]: value for key, value in options.items()},
        )
    oracle_field = field if mask is None else np.where(mask, np.nan, field)
    expected = SPEC_SPECTRA[len(shape)](oracle_field, pbc, **options)
    plan = operator.plan
    assert isinstance(plan, STPlanSingleDomain)
    assert plan.spectrum is not None
    assert plan.spectrum.method == expected["method"]
    stats = operator.apply(data, norm="none")
    assert_parity(_numpy(stats.full_grid("PS")), expected["PS"], dtype)


ODD_PAIRS = ((0, 0), (0, 1), (1, 1))
"""The pairs c₁ ≤ c₂ of two channels, in the order of the chunks of ``"PS"``."""


@pytest.mark.parametrize("method", spectra.METHODS_2D)
@pytest.mark.parametrize(
    "shape", [(15, 17), (16, 17), (17,), (33,)], ids=["15x17", "16x17", "17", "33"]
)
def test_spectrum_on_odd_sizes_equals_the_oracle(
    shape: tuple[int, ...], method: str, dtype: DType
) -> None:
    """On odd sizes every estimator equals the oracle (LF61; maths.md §1.9, "Band maps"; §2.7;
    OP-20, closed), and a band map has the shape of its data: the inverse FFT is given the sizes.
    Through the bricks of the spectrum (its plan, its filters, ``spectrum_floats_cartesian``), at J
    = 2, and not through ``STOperator``, whose scattering statistics refuse an odd size when J ≥ 2
    (OP-8, OP-97). Two maps of two channels; the estimators with missing data on maps with a hole,
    the estimators with a border on non-periodic data."""
    backend = _registry.current_backend()
    pbc = method in ("fft", "nan_mask")
    mask = _hole(shape) if method in ("nan_mask", "pbc_nan_mask") else None
    field = _field((2, 2, *shape))
    geometry = GEOMETRIES[len(shape)]
    plan = build_spectrum_plan_cartesian(shape, geometry, 2, None, 0, method, pbc, mask)
    filters = build_spectrum_filters_cartesian(
        plan, mask, ODD_PAIRS, 2, backend, _config.default_dtype(), None
    )
    x = backend.asarray(field, dtype, None)
    floats = spectrum_floats_cartesian(backend, x, plan, filters)
    found = _numpy(floats).reshape(2, 3, plan.n_bins)
    oracle_field = field if mask is None else np.where(mask, np.nan, field)
    oracle = SPEC_SPECTRA[len(shape)](oracle_field, pbc, J=2, method=method)["PS"]
    expected = np.stack([oracle[:, c1, c2].real for c1, c2 in ODD_PAIRS], axis=1)
    assert_parity(found, expected, dtype)
    if method != "fft":
        assert tuple(_bands_cartesian(backend, x, filters).shape) == (2, plan.n_bins, 2, *shape)


@pytest.mark.parametrize("ndim", [2, 1], ids=["2d", "1d"])
def test_statistics_with_the_spectrum_equal_the_oracle(ndim: int, dtype: DType) -> None:
    """``STOperator`` with the spectrum, ``standardize`` and a mask: the spectrum of the field after
    the standardisation, normalised by itself, every family and the vector equal ``spec_apply``
    with ``compute_PS=True`` (maths.md §1.9, "In the scattering operator"; M-NORM; M-FLAT)."""
    spatial = (32,) * ndim if ndim == 2 else (64,)
    n_orientations = 4 if ndim == 2 else 1
    field = _field((1, 2, *spatial), seed=3)
    mask = _hole(spatial)
    data = GEOMETRIES[ndim](field, mask=mask, pbc=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-13: tested with the plan
        stats = STOperator(data, 2, n_orientations, standardize=True).apply(data)
    options: dict[str, Any] = {"norm": "self", "standardize": True, "flatten": True}
    oracle = spec.spec_apply(
        field, ndim, False, mask, 2, n_orientations, compute_PS=True, **options
    )
    for family in ("var", "S1", "S2", "S3", "S4", "PS"):
        assert_parity(_numpy(stats.full_grid(family)), oracle[family], dtype)
    assert_parity(_numpy(stats.to_vector()), oracle["vector"], dtype)
