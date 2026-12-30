"""Parity of ``STOperator`` on HEALPix data with STL ``HealpixUpdate`` (task T5.6, issue #167;
maths.md §4 "Scattering loop", M-DATA-HEALPIX, M-MASK-HEALPIX; section 1 from M-MEAN to M-FLAT).

The fixture ``statistics_healpix`` (T5.3, STL ``HealpixUpdate`` at ``90eb1a9``) holds, for each
configuration: STL's statistics without normalisation (``vanilla``), with ``norm="store_ref"``
on a target field (``store``) and the reference its operator stored (``var_ref``, ``s2_ref``),
the statistics of a second field with ``norm="load_ref"`` and that reference (``load``), the
five chains of reductions of the ``store`` statistics, and the two flat vectors of
``to_flatten(flatten_complex=True)``. ESTEL computes the first three on the stored inputs with one
``STOperator``, built with STL's ``standardize=False`` and applied with ``norm="none"``,
``"self"`` and ``"ref"`` (task T2.19), and the arrays are compared with ``assert_parity``: same
shape, NaN at the same positions, values within the tolerances of transfer document, Part II, §14.3,
in the run's dtype. ``mean`` takes the standard deviation of the data as its scale (transfer
document, Part II, §14.3).

**LF33.** On HEALPix data every S2, S3 and S4 is a covariance and ``var`` the variance (maths.md
M-COV), so that STL no longer gives them, nor what they normalise or hold: the raw S1 and ``mean``
stay compared, but for the cross-channel S1 in float64 (LF28, M-S1-EPS), and nothing is left of
the reductions and of the vectors (``tests/parity/_compare.py``, ``REMOVED``). ESTEL is compared
with the oracle on all of them (``tests/spec/test_scattering_healpix.py``,
``tests/scattering/test_centring_healpix.py``), and the oracle's reductions and flattening with
STL's, on STL's own statistics (``tests/spec/test_healpix.py``).

**LF6.** The low-pass scale J (maths.md M-LOWPASS) adds one entry to every scale axis and
changes no wavelet term, which STL does not compute on HEALPix data: what LF33 left compared stays
compared, at STL's scales (``_compare.wavelet_terms``).

**LF52.** With missing values the masks go down the levels with one threshold (maths.md
M-DOWN-MASK-LINEAR): the S1 of scale 2 of ``nan_16``, whose level is reached by two decimations,
is no longer STL's; those of scales 0 and 1 stay compared.

The configurations compared with STL are the full skies, ``full_8``, ``full_16_cross`` and
``nan_16``. ``nan_16`` runs on the fields with their NaN and its mask given, as STL builds its
operator (OP-102), with ``ref_batch_mean=True``. The partial skies ``disc_16`` and
``disc_nan_16`` are not compared with STL, whose values at the edge of a partial sky are set by
its rounding (OP-110; decision 3 of the maintainer on #26 and #165): they are compared with the
oracle (``tests/spec/test_scattering_healpix.py``).

Tiers (reference, §5.4; decision 7 on #167): ``full_8`` in the fast tier, in float32 too
(``dtype``), the representative parity case of HEALPix. Slow: the two configurations of
``nside`` 16 (``MARKS``), whose three operators build the tables of 3072 pixels and run the
loop at J = 3, over the budget; the fixtures exist at no smaller size.

A disagreement beyond the tolerance is a finding: report the configuration and the coefficients
on the issue, and change no fixture, tolerance or reference to make a test pass.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import DataHealpix, STOperator, _config
from estel.backend._protocol import DType
from estel.statistics._normalization import _NormReference
from tests.parity._compare import (
    SCALE_AXES,
    assert_parity,
    compares,
    load_fixture,
    read_manifest,
    wavelet_terms,
    without_cross_s1,
    without_removed_means,
)

CASE = "statistics_healpix"
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")
COMPARED_WITH_STL = ("full_8", "full_16_cross", "nan_16")
"""The configurations of ``statistics_healpix`` compared with STL: every full sky (OP-110)."""
MARKS = {
    "full_8": (pytest.mark.dtype,),
    "full_16_cross": (pytest.mark.slow,),  # nside 16: three operators over the budget
    "nan_16": (pytest.mark.slow,),  # nside 16, with the masks of the plan
}
pytestmark = pytest.mark.maths(
    "M-DATA-HEALPIX", "M-MASK-HEALPIX", "M-MEAN", "M-MOM", "M-S1", "M-CHAN", "M-NORM"
)


@pytest.fixture(autouse=True)
def _run_dtype(monkeypatch: pytest.MonkeyPatch, dtype: DType) -> None:
    """Data and operators in the run's dtype."""
    monkeypatch.setattr(_config, "_dtype", dtype)


def _configs() -> dict[str, dict[str, Any]]:
    configs: dict[str, dict[str, Any]] = read_manifest()[f"{CASE}.npz"]["parameters"]["configs"]
    return configs


def _params() -> list[Any]:
    return [pytest.param(name, marks=MARKS.get(name, ())) for name in COMPARED_WITH_STL]


class _Run:
    """ESTEL on one configuration: its operator and its statistics with each normalisation."""

    def __init__(self, name: str) -> None:
        self.config = config = _configs()[name]
        self.fixture = fixture = load_fixture(CASE)
        depth = int(config["nside"]).bit_length() - 1
        cell_ids = fixture[f"{name}_cell_ids"].astype(np.int64)
        # The fixture stores every pixel of a full sky; DataHealpix takes no cell_ids there.
        options: dict[str, Any] = (
            {"depth": depth}
            if cell_ids.size == 12 * 4**depth
            else {"depth": depth, "cell_ids": cell_ids}
        )
        mask = fixture[f"{name}_mask"] > 0 if f"{name}_mask" in fixture else None
        target = DataHealpix(fixture[f"{name}_field"], mask=mask, **options)
        other = DataHealpix(fixture[f"{name}_ref_field"], mask=mask, **options)
        J = config["J"]  # noqa: N806 (maths.md notation)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # OP-3: tested with the plan
            # STL's vanilla, store_ref, load_ref and norm_batch_mean are ESTEL's norm="none",
            # norm="self", norm="ref" and ref_batch_mean: one operator applied with each, as in
            # STL, with its standardize=False (task T2.19).
            self.operator = STOperator(target, J, standardize=False)
            self.vanilla = self.operator.apply(target, norm="none")
            self.stored = self.operator.apply(
                target, norm="self", ref_batch_mean=config["norm_batch_mean"]
            )
            self.loaded = self.operator.apply(other, norm="ref")

    def expected(self, name: str, key: str) -> NDArray[Any]:
        return self.fixture[f"{name}_{key}"]


@pytest.mark.parametrize("name", _params())
def test_statistics_equal_stl(name: str, dtype: DType) -> None:
    """The statistics without normalisation, with ``norm="self"`` and its reference, and those of
    a second field with ``norm="ref"``: every family but those whose values changed on purpose
    (``compares``), the normalised S1 apart from the raw one (``"S1_norm"``)."""
    run = _Run(name)
    reference = run.operator._reference
    assert isinstance(reference, _NormReference)
    # The references carry the names of their families: var_ref var's, s2_ref (sigma) S2's.
    var_ref = run.expected(name, "var_ref")
    if compares(CASE, name, "var"):
        assert_parity(np.asarray(reference.var), var_ref, dtype)
    if compares(CASE, name, "S2"):
        assert_parity(np.asarray(reference.s2_sqrt), run.expected(name, "s2_ref"), dtype)
    raw = run.expected(name, "vanilla_var")
    for kind, stats in (("vanilla", run.vanilla), ("store", run.stored), ("load", run.loaded)):
        # The variance before normalisation, for the scale of mean (transfer document, Part II,
        # §14.3).
        raw_var = raw if kind == "vanilla" else run.expected(name, f"{kind}_var") * var_ref
        for family in FAMILIES:
            key = "S1_norm" if family == "S1" and kind != "vanilla" else family
            if not compares(CASE, name, key):
                continue
            scale = float(np.sqrt(np.max(raw_var))) if family == "mean" else None
            expected = run.expected(name, f"{kind}_{family}")
            found = stats.full_grid(family)
            if family in SCALE_AXES:  # at STL's scales, without the low-pass scale J (LF6)
                found = wavelet_terms(found, expected, family)
            if family == "S1":
                # The S1 means removed one by one (the keys ("S1", j) of REMOVED; LF52), and the
                # cross S1, no longer STL's (LF28; M-S1-EPS), on both sides.
                found, expected = (
                    without_cross_s1(without_removed_means(np.asarray(g), CASE, name), dtype)
                    for g in (found, expected)
                )
            assert_parity(np.asarray(found), expected, dtype, scale=scale)


def test_the_configurations_exercise_what_they_are_named_for() -> None:
    """``nan_16`` has its missing pixels as NaN in both fields, its mask given, and a reference
    averaged over a batch; ``full_16_cross`` has two channels; the three are full skies."""
    configs, fixture = _configs(), load_fixture(CASE)
    for name in COMPARED_WITH_STL:
        nside = configs[name]["nside"]
        assert fixture[f"{name}_cell_ids"].size == 12 * nside**2, name
    mask = fixture["nan_16_mask"] > 0
    assert mask.any()
    for key in ("field", "ref_field"):
        assert np.array_equal(np.isnan(fixture[f"nan_16_{key}"]).any(axis=(0, 1)), mask), key
    assert configs["nan_16"]["norm_batch_mean"]
    assert configs["nan_16"]["Nb"] == 2
    assert configs["full_16_cross"]["Nc"] == 2
