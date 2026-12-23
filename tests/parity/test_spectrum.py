"""Parity of the 2D power spectrum with STL (tasks T4.1, T4.6, issues #24, #191; maths.md §1.9,
M-NORM, M-FLAT; transfer document, Part II, §12.8, §14.3).

``spectrum_2d`` (T4.3): STL's spectrum operator on each configuration, the automatic choice with
its default pairs (the auto spectra, passed here explicitly: OP-94) and each estimator forced
with every pair c₁ ≤ c₂, and its bins. ESTEL computes them with ``STOperator`` at the J the
configuration gave STL's spectrum (its fixture's J, 2 for ``periodic_J2``, the default
elsewhere), which sets the band of the spectrum, L = 1, on which the spectrum does not depend,
``standardize=False`` and ``norm="none"``, STL's operator standardising and normalising nothing
(decisions on #191, second version; OP-120). The
configuration ``nan_per_map``, whose missing pixels differ per map, is left out: ESTEL's mask is
one map shared by every batch element and channel (OP-98, LF54), and the comment on #24 gives
the numbers.

``statistics_ps_2d`` (T4.3): STL's scattering operator with the spectrum, ``store_ref`` on a
target and ``load_ref`` on a second field. ESTEL computes them with one ``STOperator`` (the
spectrum is on by default for 2D data), at the J of the configuration, with STL's
``standardize=False``, applied with ``norm="self"`` then ``norm="ref"`` (task T2.19). In its open
configurations, S3, S4 and the vectors, whose values LF57 changed on purpose (maths.md M-CROP),
and the families LF33 changed (maths.md M-COV: var and its reference everywhere, S1, S2 and the
s2 reference with a mask or open, S3 and S4 with a mask, the vectors where one of them moves),
are no longer compared (``tests/parity/_compare.py``, ``REMOVED``); the other families, PS
included, and the other references are. STL has no low-pass scale: the grids and vectors are
compared on the wavelet terms, every entry of STL's (LF6).

Every array is compared with ``assert_parity`` (same shape, NaN at the same positions, the
tolerances of transfer document, Part II, §14.3) in the run's dtype: float64, and float32 for the
configurations marked ``dtype``.
"""

from __future__ import annotations

import functools
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data2D, STOperator, _config
from estel.backend import _registry
from estel.backend._protocol import DType
from estel.scattering._plan import STPlanSingleDomain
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

pytestmark = pytest.mark.maths("M-PS-2D", "M-NORM", "M-FLAT")
SPECTRUM, STATISTICS = "spectrum_2d", "statistics_ps_2d"
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4", "PS")
ESTIMATORS = ("fft", "pbc_mask", "nan_mask", "pbc_nan_mask")
PER_MAP = "nan_per_map"
"""Missing pixels that differ per map: out of ESTEL's data model (OP-98; comment on #24)."""
PBC = {
    "periodic": True,
    "open": False,
    "periodic_nan": True,
    "open_nan": False,
    "rect_wide": True,
    "rect_tall": False,
    "periodic_J2": True,
    "open_Jmin1": False,
}
"""``pbc`` of each configuration of ``spectrum_2d`` (its docstring, and PR #154)."""


@pytest.fixture(autouse=True)
def _run_dtype(monkeypatch: pytest.MonkeyPatch, dtype: DType) -> None:
    """Data and operators in the run's dtype."""
    monkeypatch.setattr(_config, "_dtype", dtype)


@functools.cache
def _arrays(case: str) -> dict[str, NDArray[Any]]:
    return load_fixture(case)


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _data(field: NDArray[Any], pbc: bool, mask: NDArray[np.bool_] | None = None) -> Data2D:
    if mask is None and np.isnan(field).any():
        mask = np.isnan(field).any(axis=(0, 1))
    return Data2D(field, mask=mask, pbc=pbc)


# ---------------------------------------------------------------------- spectrum_2d


def _spectrum_configs() -> list[Any]:
    names = sorted({k.split("_bin_scalars")[0] for k in _arrays(SPECTRUM) if "_bin_scalars" in k})
    assert set(names) == {*PBC, PER_MAP}
    marks = {"periodic": (pytest.mark.dtype,)}
    return [pytest.param(name, marks=marks.get(name, ())) for name in sorted(PBC)]


@pytest.mark.parametrize("name", _spectrum_configs())
def test_spectrum_equals_stl(name: str, dtype: DType) -> None:
    """Through ``STOperator`` at the J of STL's spectrum, L = 1: every estimator that accepts the
    field, forced, with every pair c₁ ≤ c₂, and the automatic choice with STL's default pairs
    (the auto spectra, passed explicitly; OP-94); and the bins:
    the estimator chosen, the centres in cycles per pixel (``bin_centers``), the windows, Z_b,
    N_k, the radial index and weight of each mode, and the borders."""
    arrays = _arrays(SPECTRUM)
    field = arrays[f"{name}_field"]
    j_ps, j_min, n_bins = (int(v) for v in arrays[f"{name}_bin_scalars"][:3])
    data = _data(field, PBC[name])
    # STL's spectrum operator normalises and standardises nothing (OP-120).
    options: dict[str, Any] = {"Jmin": j_min, "n_bins": n_bins, "standardize": False}
    n_channels = int(field.shape[1])
    runs = [("auto", np.eye(n_channels, dtype=bool), f"{name}_auto")] + [
        (m, None, f"{name}_method_{m}") for m in ESTIMATORS if f"{name}_method_{m}" in arrays
    ]
    for method, pairs, key in runs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # OP-3, OP-13: tested elsewhere
            operator = STOperator(
                data, j_ps, 1, spectrum_method=method, cross_matrix=pairs, **options
            )
        stats = operator.apply(data, norm="none")
        assert_parity(_numpy(stats.full_grid("PS")), arrays[key], dtype)
        plan = operator.plan
        assert isinstance(plan, STPlanSingleDomain)
        assert plan.spectrum is not None
        if method == "auto":
            chosen = plan.spectrum.method
            assert ESTIMATORS.index(chosen) == int(arrays[f"{name}_auto_method"][0])
            assert_parity(stats.bin_centers, arrays[f"{name}_bin_centers"])
    assert isinstance(plan, STPlanSingleDomain)
    assert plan.spectrum is not None
    bins = plan.spectrum.bins()
    assert_parity(bins.windows, arrays[f"{name}_bin_windows"])
    assert_parity(bins.norm, arrays[f"{name}_bin_norm"])
    np.testing.assert_array_equal(bins.n_modes, arrays[f"{name}_n_modes_radial"])
    np.testing.assert_array_equal(bins.radial, arrays[f"{name}_radial_bin_of_k"])
    np.testing.assert_array_equal(bins.mode_weights, arrays[f"{name}_weight_of_k"])
    np.testing.assert_array_equal(bins.borders, arrays[f"{name}_crop_borders"])
    scalars = arrays[f"{name}_bin_scalars"]
    assert (bins.J, bins.Jmin, bins.n_bins, bins.n_max) == tuple(
        int(scalars[i]) for i in (0, 1, 2, 5)
    )
    assert_parity(np.array([bins.k_min, bins.k_max]) / (2 * bins.n_max), scalars[3:5])


# ---------------------------------------------------------------------- statistics_ps_2d


def _statistics_configs() -> dict[str, dict[str, Any]]:
    configs: dict[str, dict[str, Any]] = read_manifest()[f"{STATISTICS}.npz"]["parameters"][
        "configs"
    ]
    return configs


class _Run:
    """ESTEL on one configuration of ``statistics_ps_2d``: one ``STOperator`` with the spectrum
    and STL's ``standardize=False``, applied with ``norm="self"`` on the target and
    ``norm="ref"`` on the second field, as STL's one operator (task T2.19)."""

    def __init__(self, name: str) -> None:
        config = _statistics_configs()[name]
        arrays = _arrays(STATISTICS)
        mask = arrays[f"{name}_mask"] > 0 if f"{name}_mask" in arrays else None
        matrix = config.get("cross_matrix")
        pairs = None if matrix is None else np.array(matrix, dtype=bool)
        spectrum = {
            "n_bins": config.get("n_bins"),
            "Jmin": config.get("Jmin", 0),
        }
        method = config.get("spectrum_method", "auto")
        target = _data(arrays[f"{name}_field"], config["pbc"], mask)
        other = _data(arrays[f"{name}_ref_field"], config["pbc"], mask)
        batch_mean = config["norm_batch_mean"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # OP-3, OP-13: tested elsewhere
            self.store_op = STOperator(
                target,
                config["J"],
                4,
                standardize=False,
                cross_matrix=pairs,
                spectrum_method=method,
                **spectrum,
            )
            self.store = self.store_op.apply(target, norm="self", ref_batch_mean=batch_mean)
            self.load = self.store_op.apply(other, norm="ref")


@functools.cache
def _run(name: str, dtype: str) -> _Run:
    return _Run(name)


def _marks(name: str) -> Any:
    return pytest.param(name, marks=(pytest.mark.dtype,) if name == "periodic" else ())


def _without_a_diagonal(name: str) -> bool:
    """Whether the ``cross_matrix`` of the configuration leaves a channel without its diagonal
    entry: ESTEL refuses to normalise it (M-CHAN, OP-30), where STL gives NaN."""
    matrix = _statistics_configs()[name].get("cross_matrix")
    return matrix is not None and not np.diag(np.array(matrix, dtype=bool)).all()


@pytest.mark.parametrize(
    "name", [_marks(n) for n in _statistics_configs() if not _without_a_diagonal(n)]
)
def test_statistics_with_the_spectrum_equal_stl(name: str, dtype: DType) -> None:
    """``STOperator`` with the spectrum: the estimator, the positions, ``store`` and ``load`` of
    every family, the three references and the four vectors (maths.md §1.9, M-NORM, M-FLAT), but
    the families and vectors whose values changed on purpose (``compares``)."""
    arrays = _arrays(STATISTICS)
    run = _run(name, dtype)
    spectrum = getattr(run.store_op.plan, "spectrum", None)
    assert spectrum is not None
    assert ESTIMATORS.index(spectrum.method) == int(arrays[f"{name}_ps_method"][0])
    for which, stats in (("store", run.store), ("load", run.load)):
        scale = float(np.sqrt(np.max(arrays[f"{name}_{which}_var"] * arrays[f"{name}_var_ref"])))
        assert_parity(_numpy(stats.full_grid("mean")), arrays[f"{name}_{which}_mean"], dtype, scale)
        for family in (f for f in FAMILIES[1:] if compares(STATISTICS, name, f)):
            actual, expected = _numpy(stats.full_grid(family)), arrays[f"{name}_{which}_{family}"]
            if family in SCALE_AXES:  # STL has no low-pass scale (LF6)
                actual = wavelet_terms(actual, expected, family)
            if family == "S1":  # the cross S1 is no longer STL's (LF28; M-S1-EPS)
                actual, expected = (without_cross_s1(g, dtype) for g in (actual, expected))
            assert_parity(actual, expected, dtype)
    reference = run.store._reference
    assert reference is not None
    # The references carry the names of their families: var_ref var's, s2_ref (sigma) S2's.
    if compares(STATISTICS, name, "var"):
        assert_parity(_numpy(reference.var), arrays[f"{name}_var_ref"], dtype)
    if compares(STATISTICS, name, "S2"):
        s2_ref = arrays[f"{name}_s2_ref"]
        assert_parity(wavelet_terms(_numpy(reference.s2_sqrt), s2_ref, "sigma"), s2_ref, dtype)
    assert_parity(_numpy(reference.ps_sqrt), arrays[f"{name}_ps_ref"], dtype)
    if not compares(STATISTICS, name, "vector"):
        return
    # The vectors without the terms of the low-pass scale, which STL does not compute (LF6).
    grids = {f: _numpy(run.store.full_grid(f)) for f in FAMILIES}
    averaged = {f: grid.mean(axis=0, keepdims=True) for f, grid in grids.items()}
    vectors = {
        "vector": (run.store._to_complex_vector(), grids, False),
        "vector_real": (run.store.to_vector(), grids, True),
        "vector_batch_mean": (
            run.store._to_complex_vector(mean_along_batch=True),
            averaged,
            False,
        ),
        "load_vector": (run.load._to_complex_vector(), grids, False),
    }
    for key, (vector, of_vector, flat) in vectors.items():
        lowpass = lowpass_in_vector(of_vector, FAMILIES, flatten_complex=flat)
        assert_parity(_numpy(vector)[~lowpass], arrays[f"{name}_{key}"], dtype)


@pytest.mark.parametrize("name", [n for n in _statistics_configs() if _without_a_diagonal(n)])
def test_normalisation_without_a_diagonal_raises(name: str, dtype: DType) -> None:
    """A ``cross_matrix`` that leaves channel 0 without its diagonal entry: STL's normalised
    spectrum of the pair (0, 1) is NaN (the fixture), ESTEL raises before computing, with
    ``norm="self"`` and ``norm="ref"`` (a deliberate difference, OP-30); with ``norm="none"`` its
    estimator and raw spectrum are STL's."""
    config = _statistics_configs()[name]
    arrays = _arrays(STATISTICS)
    target = _data(arrays[f"{name}_field"], config["pbc"], None)
    matrix = np.array(config["cross_matrix"], dtype=bool)
    options: dict[str, Any] = {"standardize": False}
    operator = STOperator(target, config["J"], 4, cross_matrix=matrix, **options)
    full = STOperator(
        target, config["J"], 4, cross_matrix=matrix | np.eye(2, dtype=bool), **options
    )
    message = r"needs the S2 and the power spectrum of each channel alone; channel\(s\) \[0\]"
    with pytest.raises(ValueError, match=message):
        operator.apply(target, norm="self")
    with pytest.raises(ValueError, match=message):
        operator.apply(target, ref=full.apply(target), norm="ref")
    spectrum = operator.plan._spectrum_plan
    assert spectrum is not None
    assert ESTIMATORS.index(spectrum.method) == int(arrays[f"{name}_ps_method"][0])
    raw = operator.apply(target, norm="none").full_grid("PS")
    assert_parity(_numpy(raw), arrays[f"{name}_raw_PS"], dtype)
