"""The oracle of 1D and 2D data against STL's parity fixtures (task T8.1; maths.md sections 1 and
2; reference, §4.2 and Appendix B.5; transfer document, Part II, §12.11 and §14.3).

ESTEL is compared with STL's fixtures in ``tests/parity/`` and with the oracle in
``tests/spec/test_statistics.py``. This module compares the oracle with STL directly, as
``test_tensor_prod.py``, ``test_spectra.py`` and ``test_healpix.py`` do for their geometries, so
that the reference values the oracle produces are checked by STL itself (reference, Appendix B.5,
step 2). The fixtures, STL `master` at ``8eaf769`` for 2D and STL `2D+1D` at ``8f51143`` for 1D:

* ``scattering_2d``, ``scattering_l2_2d``, ``scattering_rect_2d`` and ``scattering_1d``: the
  statistics without normalisation (STL's ``vanilla``), against ``spec_apply`` with
  ``norm="none"``, the moments of the standardisation included where a configuration sets it;
* ``statistics_2d`` and ``statistics_1d``: ``norm="self"`` on a target (STL's ``store_ref``) and
  ``norm="ref"`` on a second field (``load_ref``), the reference, the reductions with the
  configuration's harmonics, and the two flat real vectors;
* ``statistics_default_2d``: ESTEL's default call, standardised, with the spectrum and the default
  harmonics, against ``spec_apply`` on its defaults; until a maintainer produces its fixture, its
  test fails on ``load_fixture``'s message. ``statistics_ps_2d`` is compared in
  ``test_spectra.py``.

The oracle runs on the stored inputs, with the parameters the manifest records, ``standardize``
as STL's (False unless the configuration sets it, OP-120). Every array is compared with
``assert_parity``: same full-grid shape, NaN at the same positions, the float64 tolerances of
transfer document, Part II, §14.3 (for ``mean``, atol = 0.1 x rtol x sqrt(max(var)), with the
variance before normalisation). A ``cross_matrix`` that leaves a channel without its diagonal entry
has no normalisation in the oracle, as in ESTEL (M-CHAN, OP-30): ``spec_apply`` refuses it, and its
STL values, NaN for the pairs of that channel, are compared with the oracle's M-NORM functions
applied to its statistics without normalisation (``spec_reference``, whose scale of that channel is
NaN, then ``spec_normalize``). The reductions are derived from the normalised statistics with the
oracle's functions, in the order of M-ORDER; ``test_statistics.py`` compares the chains of
``spec_apply`` itself with ESTEL's.

Every test runs in the fast tier: the oracle takes at most about 0.1 s of CPU on a configuration
of these fixtures, the 64 x 64 ones included.

The families whose values LF57 changed on purpose, the oracle's crop of non-periodic means being
M-CROP since then, are no longer compared with STL: S3, S4, their reductions and the vectors of
the open configurations (``tests/parity/_compare.py``, ``REMOVED``); nor are those LF33 changed,
the oracle's default being the centred covariances of M-COV: var and its reference where the data
mean is not zero, S2 to S4 on open or masked data, with the normalised S1 and the s2 reference,
and the S1 means of masked 2D data that moved. Their other families, S1 means, references and
moments are. The oracle's default has the low-pass scale too since LF6 (M-LOWPASS), which STL does
not compute: the grids and vectors are compared on the wavelet terms, every entry of STL's.

A disagreement is a finding about ``docs/maths.md`` or about the oracle: do not change the
oracle, a fixture or a tolerance to make a test pass; report the M- ID, the configuration and
the coefficients on the issue.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel._spec import cartesian, common, spectra
from tests.parity._compare import (
    assert_parity,
    compares,
    load_fixture,
    lowpass_in_vector,
    read_manifest,
    wavelet_terms,
    without_removed_means,
)

pytestmark = pytest.mark.maths(
    "M-DATA-2D", "M-DATA-1D", "M-MOM", "M-STD", "M-S1", "M-S2", "M-S3", "M-S4", "M-CHAN",
    "M-ORDER", "M-NORM", "M-RED-ISO", "M-RED-ANG", "M-RED-SCALE", "M-FLAT", "M-DEF",
    "M-DEF-1D", "M-PS-2D",
)  # fmt: skip
NDIM = {
    "scattering_2d": 2,
    "scattering_l2_2d": 2,
    "scattering_rect_2d": 2,
    "scattering_1d": 1,
    "statistics_2d": 2,
    "statistics_1d": 1,
}
"""The number of spatial axes of each fixture whose configurations are read at collection."""
SCATTERING = ("scattering_2d", "scattering_l2_2d", "scattering_rect_2d", "scattering_1d")
STATISTICS = ("statistics_2d", "statistics_1d")
DEFAULT = "statistics_default_2d"
DEFAULT_CONFIGS = ("seeded", "turbulence")
"""The configurations of ``statistics_default_2d``, named here rather than read from the manifest
at collection: its fixture does not exist yet."""
GRIDS = ("S1", "S2", "S3", "S4")
FAMILIES = ("mean", "var", *GRIDS)
REDUCED = {
    "iso": ("S1", "S2", "S3", "S4"),
    "angular": ("S3", "S4"),
    "iso_angular": ("S3", "S4"),
    "iso_scale": ("S3", "S4"),
    "iso_angular_scale": ("S3", "S4"),
}


@cache
def _arrays(case: str) -> dict[str, NDArray[Any]]:
    return load_fixture(case)


def _parameters(case: str) -> dict[str, Any]:
    parameters: dict[str, Any] = read_manifest()[f"{case}.npz"]["parameters"]
    return parameters


def _configs(cases: tuple[str, ...]) -> list[tuple[str, str]]:
    return [(case, name) for case in cases for name in _parameters(case)["configs"]]


def _mask(arrays: dict[str, NDArray[Any]], name: str) -> NDArray[np.bool_] | None:
    return arrays[f"{name}_mask"] > 0 if f"{name}_mask" in arrays else None


def _reductions(
    store: dict[str, Any],
    angular_harmonics: int | None,
    scale_harmonics: int | None,
    dj: int | None,
) -> dict[str, dict[str, Any]]:
    """STL's five chains of reductions, derived from normalised statistics with the oracle's
    functions, in the order of M-ORDER (M-RED-ISO, M-RED-ANG, M-RED-SCALE; M-LOWPASS,
    "Reductions")."""
    angular, scale = common.spec_angular_fourier_lowpass, common.spec_scale_cosine_lowpass
    iso = common.spec_iso_lowpass(store)
    iso_angular = angular(iso, angular_harmonics, after_iso=True)
    return {
        "iso": iso,
        "angular": angular(store, angular_harmonics, after_iso=False),
        "iso_angular": iso_angular,
        "iso_scale": scale(iso, scale_harmonics, dj),
        "iso_angular_scale": scale(iso_angular, scale_harmonics, dj),
    }


def _assert_grid_parity(family: str, grid: NDArray[Any], expected: NDArray[Any]) -> None:
    """The oracle's full grid of ``family``, or its reference sigma (``"sigma"``), against STL's,
    which has no low-pass scale: the wavelet terms, every entry of STL's (LF6)."""
    with_scales = family in GRIDS or family == "sigma"
    assert_parity(wavelet_terms(grid, expected, family) if with_scales else grid, expected)


def _wavelet_vector(stats: dict[str, Any], families: tuple[str, ...], **form: Any) -> NDArray[Any]:
    """The flat vector of ``stats`` in the ``form`` of ``spec_flatten``, without the terms of the
    low-pass scale, which STL's vector does not hold (LF6)."""
    grids = {f: np.asarray(stats[f]) for f in families}
    if form.get("mean_along_batch"):
        grids = {f: grid.mean(axis=0, keepdims=True) for f, grid in grids.items()}
    lowpass = lowpass_in_vector(grids, families, form.get("flatten_complex", False))
    return common.spec_flatten(stats, mask_st=~lowpass, **form)


@pytest.mark.parametrize(("case", "name"), _configs(SCATTERING))
def test_scattering_equals_the_fixture(case: str, name: str) -> None:
    """``mean``, ``var`` and S1 to S4 without normalisation, and the moments of the
    standardisation where the configuration sets it (M-MOM, M-STD, M-S1 to M-S4, M-CHAN)."""
    parameters = _parameters(case)
    config = parameters["configs"][name]
    arrays = _arrays(case)
    standardize = config.get("standardize", False)
    out = cartesian.spec_apply(
        arrays[f"{name}_field"],
        NDIM[case],
        config["pbc"],
        _mask(arrays, name),
        config.get("J"),  # None: the default J (M-DEF), for a configuration without one
        config.get("L", parameters["L"]),
        norm="none",
        standardize=standardize,
        cross_matrix=config.get("cross_matrix"),
    )
    scale = float(np.sqrt(np.max(arrays[f"{name}_var"])))
    assert_parity(out["mean"], arrays[f"{name}_mean"], scale=scale)
    for family in (f for f in FAMILIES[1:] if compares(case, name, f)):
        actual, expected = out[family], arrays[f"{name}_{family}"]
        if family in GRIDS:  # STL has no low-pass scale (LF6)
            actual = wavelet_terms(actual, expected, family)
        if family == "S1":
            # The S1 means removed one by one (the keys ("S1", j) of REMOVED), on both sides.
            actual = without_removed_means(actual, case, name)
            expected = without_removed_means(expected, case, name)
        assert_parity(actual, expected)
    assert ("mean_pre_std" in out) == standardize
    if standardize:
        for key in ("mean_pre_std", "std_pre_std"):
            assert_parity(out[key], arrays[f"{name}_{key}"])


@pytest.mark.parametrize(("case", "name"), _configs(STATISTICS))
def test_statistics_equal_the_fixture(case: str, name: str) -> None:
    """``norm="self"`` on the target with the configuration's ``ref_batch_mean`` (STL's
    ``norm_batch_mean``), its reference, ``norm="ref"`` on the second field, the five chains of
    reductions with the configuration's harmonics, and the flat real vectors of the normalised
    and of the fully reduced statistics (M-NORM, M-RED-ISO, M-RED-ANG, M-RED-SCALE, M-FLAT)."""
    parameters = _parameters(case)
    config = parameters["configs"][name]
    arrays = _arrays(case)
    matrix = config.get("cross_matrix")
    batch_mean = config["norm_batch_mean"]

    def oracle(field: NDArray[Any], **more: Any) -> dict[str, Any]:
        return cartesian.spec_apply(
            field,
            NDIM[case],
            config["pbc"],
            _mask(arrays, name),
            config["J"],
            config.get("L", parameters["L"]),
            standardize=False,  # as STL computed the fixture (OP-120)
            cross_matrix=matrix,
            **more,
        )

    target, other = arrays[f"{name}_field"], arrays[f"{name}_ref_field"]
    if matrix is not None and not np.diag(np.array(matrix, dtype=bool)).all():
        # A channel without its diagonal entry: the oracle refuses to normalise (OP-30); its
        # M-NORM functions give STL's NaN for the pairs of that channel.
        message = r'norm="self" needs the S2 of each channel alone; channel\(s\) \[1\]'
        with pytest.raises(ValueError, match=message):
            oracle(target, norm="self", ref_batch_mean=batch_mean)
        raw = oracle(target, norm="none")
        reference = common.spec_reference(raw, batch_mean)
        store = common.spec_normalize(raw, reference)
        load = common.spec_normalize(oracle(other, norm="none"), reference)
    else:
        store = oracle(target, norm="self", ref_batch_mean=batch_mean)
        reference = store["reference"]
        load = oracle(other, norm="ref", ref=reference)

    var_ref = arrays[f"{name}_var_ref"]
    # The references carry the names of their families: var_ref var's, s2_ref (sigma) S2's.
    if compares(case, name, "var"):
        assert_parity(reference["var"], var_ref)
    if compares(case, name, "S2"):
        _assert_grid_parity("sigma", reference["sigma"], arrays[f"{name}_s2_ref"])
    for kind, out in (("store", store), ("load", load)):
        scale = float(np.sqrt(np.max(arrays[f"{name}_{kind}_var"] * var_ref)))
        assert_parity(out["mean"], arrays[f"{name}_{kind}_mean"], scale=scale)
        for family in (f for f in FAMILIES[1:] if compares(case, name, f)):
            _assert_grid_parity(family, out[family], arrays[f"{name}_{kind}_{family}"])
    reduced = _reductions(store, config["harmonics_angle"], config["harmonics_scale"], config["dj"])
    for key, families in REDUCED.items():
        for family in (f for f in families if compares(case, name, f)):
            _assert_grid_parity(family, reduced[key][family], arrays[f"{name}_{key}_{family}"])
    if not compares(case, name, "vector"):
        return
    for key, stats in (("vector", store), ("vector_reduced", reduced["iso_angular_scale"])):
        vector = _wavelet_vector(stats, FAMILIES, flatten_complex=True)
        assert_parity(vector, arrays[f"{name}_{key}"])


@pytest.mark.parametrize("name", DEFAULT_CONFIGS)
def test_default_statistics_equal_the_fixture(name: str) -> None:
    """ESTEL's default call: ``spec_apply`` with its defaults (J, L, ``norm="self"``,
    ``standardize=True``, M-DEF), the spectrum asked for (``compute_PS=True``, ESTEL's default on
    2D data, not the oracle's) and the configuration's ``cross_matrix``; ``norm="ref"`` on the
    second input; the estimator and the bins of the spectrum; the moments of the standardisation;
    the reference; the five chains of reductions with their default harmonics; and the five flat
    vectors (M-STD, M-ORDER, M-PS-2D, M-NORM, M-RED-ISO, M-RED-ANG, M-RED-SCALE, M-FLAT)."""
    arrays = load_fixture(DEFAULT)
    config = read_manifest()[f"{DEFAULT}.npz"]["parameters"]["configs"][name]
    pbc, matrix = config["pbc"], config.get("cross_matrix")
    target, other = arrays[f"{name}_field"], arrays[f"{name}_ref_field"]
    store = cartesian.spec_apply(target, 2, pbc, cross_matrix=matrix, compute_PS=True)
    reference = store["reference"]
    load = cartesian.spec_apply(
        other, 2, pbc, norm="ref", ref=reference, cross_matrix=matrix, compute_PS=True
    )

    j_scattering, j_spectrum, j_min, n_bins = (int(v) for v in arrays[f"{name}_ps_bins"])
    defaults = cartesian.spec_defaults(target.shape[2:])
    assert (defaults["J"], defaults["L"]) == (j_scattering, 4)
    bins = spectra.spec_spectrum_bins_2d(target.shape[2:])  # the default bins (M-DEF)
    assert (bins["J"], bins["Jmin"], bins["n_bins"]) == (j_spectrum, j_min, n_bins)
    method = spectra.spec_spectrum_method_2d(False, pbc)
    assert method == spectra.METHODS_2D[int(arrays[f"{name}_ps_method"][0])]

    for kind, out in (("store", store), ("load", load)):
        scale = float(np.sqrt(np.max(arrays[f"{name}_{kind}_var"] * arrays[f"{name}_var_ref"])))
        assert_parity(out["mean"], arrays[f"{name}_{kind}_mean"], scale=scale)
        for family in (f for f in (*FAMILIES[1:], "PS") if compares(DEFAULT, name, f)):
            _assert_grid_parity(family, out[family], arrays[f"{name}_{kind}_{family}"])
        for key in ("mean_pre_std", "std_pre_std"):
            assert_parity(out[key], arrays[f"{name}_{kind}_{key}"])
    if compares(DEFAULT, name, "var"):
        assert_parity(reference["var"], arrays[f"{name}_var_ref"])
    if compares(DEFAULT, name, "S2"):
        _assert_grid_parity("sigma", reference["sigma"], arrays[f"{name}_s2_ref"])
    assert_parity(reference["sigma_PS"], arrays[f"{name}_ps_ref"])

    reduced = _reductions(store, None, None, None)
    for key, families in REDUCED.items():
        for family in (f for f in families if compares(DEFAULT, name, f)):
            _assert_grid_parity(family, reduced[key][family], arrays[f"{name}_{key}_{family}"])
    if not compares(DEFAULT, name, "vector"):
        return
    every = (*FAMILIES, "PS")
    vectors = {
        "vector": _wavelet_vector(store, every),
        "vector_real": _wavelet_vector(store, every, flatten_complex=True),
        "vector_batch_mean": _wavelet_vector(store, every, mean_along_batch=True),
        "load_vector": _wavelet_vector(load, every),
        "vector_reduced": _wavelet_vector(
            reduced["iso_angular_scale"], every, flatten_complex=True
        ),
    }
    for key, vector in vectors.items():
        assert_parity(vector, arrays[f"{name}_{key}"])
