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
    cross_s1_in_vector,
    load_fixture,
    lowpass_in_vector,
    read_manifest,
    wavelet_terms,
    without_cross_s1,
    without_removed_means,
    without_spectrum,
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


def _grouped(cases: tuple[str, ...]) -> list[Any]:
    """The configurations of ``cases``, each in the xdist group of its configuration, so that its
    two tests share the statistics of its target (``_store``) in one worker."""
    return [
        pytest.param(case, name, marks=pytest.mark.xdist_group(f"cartesian-{case}-{name}"))
        for case, name in _configs(cases)
    ]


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
    which has no low-pass scale: the wavelet terms, every entry of STL's (LF6). The cross-channel
    S1, whose ε is no longer STL's (LF28; M-S1-EPS), is left out on both sides, raw, normalised or
    reduced."""
    with_scales = family in GRIDS or family == "sigma"
    actual = wavelet_terms(grid, expected, family) if with_scales else grid
    if family == "S1":
        actual, expected = without_cross_s1(actual), without_cross_s1(expected)
    assert_parity(actual, expected)


def _assert_vector_parity(
    stats: dict[str, Any], families: tuple[str, ...], expected: NDArray[Any], **form: Any
) -> None:
    """The flat vector of ``stats`` in the ``form`` of ``spec_flatten`` against STL's
    ``expected``: without the terms of the low-pass scale, which STL's vector does not hold (LF6),
    and, on both sides, without the cross-channel S1, whose ε is no longer STL's (LF28), and
    without the spectrum, the end of the vector, whose bins are no longer STL's (LF49)."""
    grids = {f: np.asarray(stats[f]) for f in families}
    if form.get("mean_along_batch"):
        grids = {f: grid.mean(axis=0, keepdims=True) for f, grid in grids.items()}
    real = form.get("flatten_complex", False)
    lowpass = lowpass_in_vector(grids, families, real)
    cross = cross_s1_in_vector(grids, families, real)
    vector = common.spec_flatten(stats, mask_st=~(lowpass | cross), **form)
    expected = expected[..., ~cross[~lowpass]]
    assert vector.shape == expected.shape
    if "PS" in families:
        vector, expected = (without_spectrum(v, grids) for v in (vector, expected))
    assert_parity(vector, expected)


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
            # The cross S1, whose ε is no longer STL's (LF28; M-S1-EPS), on both sides.
            actual, expected = without_cross_s1(actual), without_cross_s1(expected)
        assert_parity(actual, expected)
    assert ("mean_pre_std" in out) == standardize
    if standardize:
        for key in ("mean_pre_std", "std_pre_std"):
            assert_parity(out[key], arrays[f"{name}_{key}"])


def _oracle(case: str, name: str, field: NDArray[Any], **more: Any) -> dict[str, Any]:
    """``spec_apply`` on ``field`` with the parameters of configuration ``name`` of ``case``."""
    parameters = _parameters(case)
    config = parameters["configs"][name]
    return cartesian.spec_apply(
        field,
        NDIM[case],
        config["pbc"],
        _mask(_arrays(case), name),
        config["J"],
        config.get("L", parameters["L"]),
        standardize=False,  # as STL computed the fixture (OP-120)
        cross_matrix=config.get("cross_matrix"),
        **more,
    )


def _without_diagonal(case: str, name: str) -> bool:
    """True when the ``cross_matrix`` of the configuration leaves a channel without its diagonal
    entry: the oracle refuses to normalise (OP-30); its M-NORM functions give STL's NaN for the
    pairs of that channel."""
    matrix = _parameters(case)["configs"][name].get("cross_matrix")
    return matrix is not None and not bool(np.diag(np.array(matrix, dtype=bool)).all())


@cache
def _store(case: str, name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The normalised statistics of the target and their reference (STL's ``store_ref``), shared
    by the two tests of a configuration; no test changes them."""
    target = _arrays(case)[f"{name}_field"]
    batch_mean = _parameters(case)["configs"][name]["norm_batch_mean"]
    if _without_diagonal(case, name):
        raw = _oracle(case, name, target, norm="none")
        reference = common.spec_reference(raw, batch_mean)
        return common.spec_normalize(raw, reference), reference
    store = _oracle(case, name, target, norm="self", ref_batch_mean=batch_mean)
    return store, store["reference"]


def _assert_normalised_parity(case: str, name: str, kind: str, out: dict[str, Any]) -> None:
    """``mean`` and the families ``case`` compares of ``out``, the statistics ``kind``
    (``"store"`` or ``"load"``) of configuration ``name``, against STL's."""
    arrays = _arrays(case)
    scale = float(np.sqrt(np.max(arrays[f"{name}_{kind}_var"] * arrays[f"{name}_var_ref"])))
    assert_parity(out["mean"], arrays[f"{name}_{kind}_mean"], scale=scale)
    for family in (f for f in FAMILIES[1:] if compares(case, name, f)):
        _assert_grid_parity(family, out[family], arrays[f"{name}_{kind}_{family}"])


@pytest.mark.parametrize(("case", "name"), _grouped(STATISTICS))
def test_statistics_equal_the_fixture(case: str, name: str) -> None:
    """``norm="self"`` on the target with the configuration's ``ref_batch_mean`` (STL's
    ``norm_batch_mean``), its reference, the five chains of reductions with the configuration's
    harmonics, and the flat real vectors of the normalised and of the fully reduced statistics
    (M-NORM, M-RED-ISO, M-RED-ANG, M-RED-SCALE, M-FLAT). ``norm="ref"`` on the second field:
    ``test_statistics_with_the_reference_equal_the_fixture``."""
    config = _parameters(case)["configs"][name]
    arrays = _arrays(case)
    if _without_diagonal(case, name):
        message = r'norm="self" needs the S2 of each channel alone; channel\(s\) \[1\]'
        with pytest.raises(ValueError, match=message):
            _oracle(
                case, name, arrays[f"{name}_field"], norm="self",
                ref_batch_mean=config["norm_batch_mean"],
            )  # fmt: skip
    store, reference = _store(case, name)

    # The references carry the names of their families: var_ref var's, s2_ref (sigma) S2's.
    if compares(case, name, "var"):
        assert_parity(reference["var"], arrays[f"{name}_var_ref"])
    if compares(case, name, "S2"):
        _assert_grid_parity("sigma", reference["sigma"], arrays[f"{name}_s2_ref"])
    _assert_normalised_parity(case, name, "store", store)
    reduced = _reductions(store, config["harmonics_angle"], config["harmonics_scale"], config["dj"])
    for key, families in REDUCED.items():
        for family in (f for f in families if compares(case, name, f)):
            _assert_grid_parity(family, reduced[key][family], arrays[f"{name}_{key}_{family}"])
    if not compares(case, name, "vector"):
        return
    for key, stats in (("vector", store), ("vector_reduced", reduced["iso_angular_scale"])):
        _assert_vector_parity(stats, FAMILIES, arrays[f"{name}_{key}"], flatten_complex=True)


@pytest.mark.parametrize(("case", "name"), _grouped(STATISTICS))
def test_statistics_with_the_reference_equal_the_fixture(case: str, name: str) -> None:
    """``norm="ref"`` on the second field with the reference of the target (STL's ``load_ref``);
    the oracle's M-NORM functions on its statistics without normalisation for a channel without
    its diagonal entry (M-NORM)."""
    other = _arrays(case)[f"{name}_ref_field"]
    _, reference = _store(case, name)
    if _without_diagonal(case, name):
        load = common.spec_normalize(_oracle(case, name, other, norm="none"), reference)
    else:
        load = _oracle(case, name, other, norm="ref", ref=reference)
    _assert_normalised_parity(case, name, "load", load)


def _default_config(name: str) -> dict[str, Any]:
    config: dict[str, Any] = read_manifest()[f"{DEFAULT}.npz"]["parameters"]["configs"][name]
    return config


@cache
def _default_store(name: str) -> dict[str, Any]:
    """ESTEL's default call on the target of configuration ``name``, shared by its two tests; no
    test changes it."""
    config = _default_config(name)
    return cartesian.spec_apply(
        _arrays(DEFAULT)[f"{name}_field"], 2, config["pbc"],
        cross_matrix=config.get("cross_matrix"), compute_PS=True,
    )  # fmt: skip


def _assert_default_parity(name: str, kind: str, out: dict[str, Any]) -> None:
    """``mean``, the families compared, the spectrum and the moments of the standardisation of
    ``out``, the statistics ``kind`` (``"store"`` or ``"load"``) of configuration ``name``."""
    arrays = _arrays(DEFAULT)
    scale = float(np.sqrt(np.max(arrays[f"{name}_{kind}_var"] * arrays[f"{name}_var_ref"])))
    assert_parity(out["mean"], arrays[f"{name}_{kind}_mean"], scale=scale)
    for family in (f for f in (*FAMILIES[1:], "PS") if compares(DEFAULT, name, f)):
        _assert_grid_parity(family, out[family], arrays[f"{name}_{kind}_{family}"])
    for key in ("mean_pre_std", "std_pre_std"):
        assert_parity(out[key], arrays[f"{name}_{kind}_{key}"])


DEFAULT_GROUPED = [
    pytest.param(name, marks=pytest.mark.xdist_group(f"cartesian-{DEFAULT}-{name}"))
    for name in DEFAULT_CONFIGS
]
"""The configurations of ``statistics_default_2d``, each in the xdist group of its
configuration, so that its two tests share ``_default_store`` in one worker."""


@pytest.mark.parametrize("name", DEFAULT_GROUPED)
def test_default_statistics_equal_the_fixture(name: str) -> None:
    """ESTEL's default call: ``spec_apply`` with its defaults (J, L, ``norm="self"``,
    ``standardize=True``, M-DEF), the spectrum asked for (``compute_PS=True``, ESTEL's default on
    2D data, not the oracle's) and the configuration's ``cross_matrix``; the estimator and the
    bins of the spectrum; the moments of the standardisation; the reference; the five chains of
    reductions with their default harmonics; and four of the five flat vectors (M-STD, M-ORDER,
    M-PS-2D, M-NORM, M-RED-ISO, M-RED-ANG, M-RED-SCALE, M-FLAT). ``norm="ref"`` on the second
    input and its vector: ``test_default_statistics_with_the_reference_equal_the_fixture``."""
    arrays = _arrays(DEFAULT)
    pbc = _default_config(name)["pbc"]
    target = arrays[f"{name}_field"]
    store = _default_store(name)
    reference = store["reference"]

    j_scattering, j_spectrum, j_min, n_bins = (int(v) for v in arrays[f"{name}_ps_bins"])
    defaults = cartesian.spec_defaults(target.shape[2:])
    assert (defaults["J"], defaults["L"]) == (j_scattering, 4)
    bins = spectra.spec_spectrum_bins_2d(target.shape[2:])  # the default bins (M-DEF)
    assert (bins["J"], bins["Jmin"], bins["n_bins"]) == (j_spectrum, j_min, n_bins)
    method = spectra.spec_spectrum_method_2d(False, pbc)
    assert method == spectra.METHODS_2D[int(arrays[f"{name}_ps_method"][0])]

    _assert_default_parity(name, "store", store)
    if compares(DEFAULT, name, "var"):
        assert_parity(reference["var"], arrays[f"{name}_var_ref"])
    if compares(DEFAULT, name, "S2"):
        _assert_grid_parity("sigma", reference["sigma"], arrays[f"{name}_s2_ref"])
    if compares(DEFAULT, name, "PS"):
        assert_parity(reference["sigma_PS"], arrays[f"{name}_ps_ref"])

    reduced = _reductions(store, None, None, None)
    for key, families in REDUCED.items():
        for family in (f for f in families if compares(DEFAULT, name, f)):
            _assert_grid_parity(family, reduced[key][family], arrays[f"{name}_{key}_{family}"])
    if not compares(DEFAULT, name, "vector"):
        return
    every = (*FAMILIES, "PS")
    vectors: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
        "vector": (store, {}),
        "vector_real": (store, {"flatten_complex": True}),
        "vector_batch_mean": (store, {"mean_along_batch": True}),
        "vector_reduced": (reduced["iso_angular_scale"], {"flatten_complex": True}),
    }
    for key, (stats, form) in vectors.items():
        _assert_vector_parity(stats, every, arrays[f"{name}_{key}"], **form)


@pytest.mark.parametrize("name", DEFAULT_GROUPED)
def test_default_statistics_with_the_reference_equal_the_fixture(name: str) -> None:
    """ESTEL's default call with ``norm="ref"`` on the second input and the reference of the
    target: its statistics, spectrum, moments of the standardisation and flat vector (M-STD,
    M-PS-2D, M-NORM, M-FLAT)."""
    config = _default_config(name)
    load = cartesian.spec_apply(
        _arrays(DEFAULT)[f"{name}_ref_field"], 2, config["pbc"], norm="ref",
        ref=_default_store(name)["reference"], cross_matrix=config.get("cross_matrix"),
        compute_PS=True,
    )  # fmt: skip
    _assert_default_parity(name, "load", load)
    if compares(DEFAULT, name, "vector"):
        _assert_vector_parity(load, (*FAMILIES, "PS"), _arrays(DEFAULT)[f"{name}_load_vector"])
