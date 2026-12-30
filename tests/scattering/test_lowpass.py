"""The low-pass scale J of the statistics of 1D and 2D data (maths.md M-LOWPASS; LF6): what the
tests of each module do not check.

Elsewhere: ESTEL against the oracle, J included, in ``test_centring.py`` (raw) and
``tests/spec/test_statistics.py`` (the normalisations and the reductions); the windows, in
``test_crop_oracle.py``; the limit on J, in ``test_operator.py``; the gradients, with a mask, in
``tests/differentiation/``; the estimators, in ``tests/consistency/``.
"""

from __future__ import annotations

import itertools
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data, Data1D, Data2D, STOperator, STStatistics, _config
from estel.backend import _registry
from estel.io import _schema
from estel.scattering._plan import STPlanSingleDomain, _check_lowpass_arm_single_domain
from estel.wavelets._banks_cartesian import smoothing_kernel_cartesian
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-LOWPASS")
SCALE_AXES = {"S1": 1, "S2": 1, "S3": 2, "S4": 3}
"""The number of scale axes of each family, then as many orientation axes."""


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _field(shape: tuple[int, ...], seed: int = 0) -> NDArray[np.float64]:
    field: NDArray[np.float64] = np.random.default_rng(seed).standard_normal(shape) + 0.3
    return field


def _statistics(data: Data, J: int, L: int, norm: str = "none") -> STStatistics:  # noqa: N803
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3: tested with the plan
        operator = STOperator(
            data, J, L, standardize=False, compute_PS=False if data.ndim == 2 else None
        )
    return operator.apply(data, norm=norm)


def _at_lowpass(stats: STStatistics, family: str) -> NDArray[Any]:
    """The coefficients of ``family`` whose mean is at the scale J."""
    last = 3 + SCALE_AXES[family] - 1
    grid: NDArray[Any] = np.take(_numpy(stats.full_grid(family)), -1, axis=last)
    return grid


# ---------------------------------------------------------------------- the coefficients


def test_the_count_of_the_card() -> None:
    """LF6: 1,670 coefficients per channel for 2D data with J = 4 and L = 4: mean and var, 1,472 at
    the wavelet scales and 196 at the low-pass scale. LF20: the canonical set stores 1,406 of
    them, without the 264 entries of S4 at j1 = j2 with l1 > l2 (M-CANON, "Counts")."""
    stats = _statistics(Data2D(_field((1, 1, 32, 32)), pbc=True), 4, 4)
    layout = stats._layout
    counts = {
        family: int(np.count_nonzero(~np.isnan(_numpy(stats.full_grid(family))[0])))
        for family in ("mean", "var", *SCALE_AXES)
    }
    wavelets = {"S1": 4 * 4, "S2": 4 * 4, "S3": 10 * 4**2, "S4": 20 * 4**3}
    # S3 at J: the arms of the 4 wavelet scales and of J; S4 at J: the pairs of those arms.
    lowpass = {"S1": 1, "S2": 1, "S3": 4 * 4 + 1, "S4": 10 * 4**2 + 4 * 4 + 1}
    assert counts == {"mean": 1, "var": 1, **{f: wavelets[f] + lowpass[f] for f in SCALE_AXES}}
    assert sum(counts.values()) == 1670
    stored = {family: layout.entries(family).n_entries for family in counts}
    # At j1 = j2, the 6 pairs l1 > l2: with the 4 orientations of each of the 10 wavelet scales
    # j3 ≥ j1, and with the low-pass scale for the 4 wavelet scales j1.
    left_out = 6 * 4 * 10 + 6 * 4
    assert stored == {**counts, "S4": counts["S4"] - left_out}
    assert sum(stored.values()) == 1406


@pytest.mark.parametrize("ndim", [2, 1])
def test_s1_and_s2_are_those_of_the_smoothed_field(ndim: int) -> None:
    """On periodic data, S2[J] is the variance of X = Φ x⁽ᴶ⁻¹⁾ and S1[J] the mean of |X|, with the
    cascade and the smoothing written here with NumPy: Σ_m s[m] x[n - 2 + m] along each axis, one
    pixel in two kept by a downsampling and every one by Φ (M-DOWN; "Realisation")."""
    n, J = 16, 2  # noqa: N806
    field = _field((1, 1, *(n,) * ndim))
    stats = _statistics((Data2D if ndim == 2 else Data1D)(field, pbc=True), J, 1)
    kernel = np.asarray(smoothing_kernel_cartesian(ndim))
    axes = tuple(range(ndim))

    def smooth(x: NDArray[np.float64]) -> NDArray[np.float64]:
        taps = itertools.product(range(6), repeat=ndim)
        out: NDArray[np.float64] = np.zeros(x.shape)
        for m in taps:
            out += kernel[m] * np.roll(x, [2 - i for i in m], axes)
        return out

    x = field[0, 0] - field.mean()
    for _ in range(J - 1):
        x = smooth(x)[(slice(None, None, 2),) * ndim]
    lowpass = smooth(x)
    rtol, _ = ROUNDING["float64"]
    s1, s2 = (_at_lowpass(stats, f)[0, 0, 0, 0] for f in ("S1", "S2"))
    np.testing.assert_allclose(s2, np.mean(lowpass**2), rtol=rtol)
    np.testing.assert_allclose(s1, np.mean(np.abs(lowpass)), rtol=rtol)
    np.testing.assert_allclose(np.mean(lowpass**2), np.var(lowpass), rtol=rtol)


@pytest.mark.parametrize(("ndim", "pbc"), [(2, False), (1, True)], ids=["2d-open", "1d-periodic"])
def test_a_constant_changes_no_low_pass_term(ndim: int, pbc: bool) -> None:
    """x → x + c leaves every term of the low-pass scale unchanged, with a mask: the data mean is
    removed first (M-COV). The low-pass filter reads a constant that the wavelets do not."""
    shape = (16,) * ndim
    mask = np.zeros(shape, dtype=bool)
    mask[(slice(5, 7),) * ndim] = True
    field = _field((1, 2, *shape))
    base, moved = (
        _statistics((Data2D if ndim == 2 else Data1D)(field + c, mask=mask, pbc=pbc), 2, 2)
        for c in (0.0, 5.0)
    )
    rtol, atol = ROUNDING["float64"]
    for family in SCALE_AXES:
        want, got = _at_lowpass(base, family), _at_lowpass(moved, family)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        finite = np.isfinite(want)
        assert finite.any()
        scale = np.abs(want[finite]).max()
        np.testing.assert_allclose(got[finite], want[finite], rtol=rtol, atol=atol * scale)


# ---------------------------------------------------------------------- selection and files


SELECTIONS: dict[str, tuple[str, dict[str, Any]]] = {
    "0-moved-and-repeated": ("S3", {"l2": [2, 0, 0], "l3": slice(None, None, -1)}),
    "0-left-out": ("S4", {"l1": [1, 3]}),
    "0-as-integer": ("S4", {"l3": 0}),
    "other-integer": ("S4", {"l2": 1}),
    "scales": ("S3", {"j2": [2, 0], "j3": [2, 1, 2], "l2": [0]}),
}


@pytest.mark.parametrize("case", SELECTIONS)
def test_a_selection_along_the_orientations_is_that_of_the_full_grid(
    case: str, tmp_path: Path
) -> None:
    """``select`` along the orientations, where a low-pass filter has the index 0 alone, gives the
    full grid indexed the same way: with the index 0 moved, repeated, left out or dropped, and
    with the scale J itself moved. The selection stores every entry selected, those that the
    canonical set leaves out too (M-CANON: l1 > l2 of S4 at j1 = j2), one float for an entry real
    by construction, two for any other. The selection goes through a file and back."""
    stats = _statistics(Data2D(_field((1, 1, 16, 16)), pbc=True), 2, 4)
    family, chosen = SELECTIONS[case]
    selected = stats.select(family, **chosen)
    expected = _numpy(stats.full_grid(family))
    grid = next(g for g in stats._grids if g.name == family)
    # Real by construction: the last filter at the low-pass scale J = 2, and the diagonal of S4.
    at = dict(zip(grid.axes, np.indices(expected.shape)[1:], strict=True))
    real = at["j3"] == 2
    if family == "S4":
        real = real | ((at["j1"] == at["j2"]) & (at["l1"] == at["l2"]))
    # From the last axis to the first, so that an integer does not move the axes left.
    for axis, positions in sorted(chosen.items(), key=lambda item: -grid.axes.index(item[0])):
        where = (slice(None),) * (1 + grid.axes.index(axis)) + (positions,)
        expected, real = expected[where], real[where]
    np.testing.assert_array_equal(_numpy(selected.full_grid(family)), expected)
    vector = _numpy(selected.to_vector())
    held = ~np.isnan(expected)
    assert vector.shape == (np.count_nonzero(held) + np.count_nonzero(held & ~real),)
    selected.save(tmp_path / "selected.npz")
    loaded = STStatistics.load(tmp_path / "selected.npz")
    assert loaded._grids == selected._grids
    np.testing.assert_array_equal(_numpy(loaded.full_grid(family)), expected)
    np.testing.assert_array_equal(_numpy(loaded.to_vector()), vector)


def test_a_file_without_the_low_pass_scale_is_refused(tmp_path: Path) -> None:
    """The statistics of 1D or 2D data saved before LF6 hold fewer coefficients: ``load`` says to
    compute them again, and does not call the file damaged."""
    stats = _statistics(Data1D(_field((1, 1, 32)), pbc=True), 2, 1)
    stats.save(tmp_path / "new.npz")
    arrays, content = _schema.read(tmp_path / "new.npz", _schema.STATISTICS_FORMAT)
    assert content["plan"].pop("lowpass") is True  # the entry LF6 adds
    _schema.write(tmp_path / "old.npz", _schema.STATISTICS_FORMAT, arrays, content)
    with pytest.raises(ValueError, match=r"old\.npz .* without their low-pass scale") as raised:
        STStatistics.load(tmp_path / "old.npz")
    assert "Compute the statistics again" in str(raised.value)
    assert raised.value.__cause__ is None


# ---------------------------------------------------------------------- the plan


def test_an_arm_of_the_low_pass_map_without_it_is_an_inconsistency() -> None:
    """No data give two pixels to Φ U_J where X has at most one, so M-LOWPASS has no rule for them:
    a plan made otherwise is an internal inconsistency, which the plan's check names."""
    data = Data1D(np.zeros((1, 1, 32)), pbc=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plan = STOperator(data, 1, 1).plan
    assert isinstance(plan, STPlanSingleDomain)
    weights: dict[Any, Any] = {("S4", 1, 1, 1): plan.s4[1, 1, 1], ("S1", 1): plan.first_layer[1]}
    _check_lowpass_arm_single_domain(weights, 1)
    del weights["S1", 1]
    with pytest.raises(RuntimeError, match=r"report it as a bug.*S4 \(j1=1, j2=1, j3=1\)"):
        _check_lowpass_arm_single_domain(weights, 1)


# ---------------------------------------------------------------------- single precision


def _red_lognormal(n: int) -> NDArray[np.float64]:
    """A log-normal field of red spectrum, periodic: the structure is in its largest scales, so
    that the mean of a low-pass map over a window dominates its fluctuations there (M-COV,
    "Numerical stability")."""
    k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None, :])
    k[0, 0] = np.inf
    white = np.random.default_rng(3).standard_normal((n, n))
    gaussian = np.fft.irfft2(np.fft.rfft2(white) / k**1.5, s=(n, n))
    field: NDArray[np.float64] = np.exp(gaussian / gaussian.std())
    return field


@pytest.mark.slow
@pytest.mark.maths("M-LOWPASS", "M-COV")
@pytest.mark.parametrize("case", ["red-open", "white-periodic"])
def test_the_low_pass_terms_in_single_precision(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """S2 and every S4 of the low-pass scale in float32 against float64: the gap of each
    coefficient, relative to it for S2 and the diagonal of S4 and to the variances of its two arms
    elsewhere, within ``[rounding.float32]``. On a red log-normal field, open, where the mean of X
    over its window dominates; and on a white noise, periodic, where that of the arms does: about 35
    times their standard deviation at J = 5. The arms are centred first (M-COV, "Numerical
    stability"); their raw moments corrected lose 3e-4 there, beyond the tolerance, against 9e-7.

    Slow: two operators on 256 x 256 pixels with J = 5 and L = 4, in two precisions."""
    n, pbc = 256, case == "white-periodic"
    white = np.random.default_rng(2).standard_normal((1, 1, n, n)) + 0.5
    field = white if pbc else _red_lognormal(n)[None, None]
    found: dict[str, dict[str, NDArray[Any]]] = {}
    for dtype in ("float64", "float32"):
        monkeypatch.setattr(_config, "_dtype", dtype)
        stats = _statistics(Data2D(field, pbc=pbc), 5, 4)
        found[dtype] = {f: _at_lowpass(stats, f)[0, 0, 0] for f in ("S2", "S4")}
    rtol, _ = ROUNDING["float32"]
    want, got = found["float64"], found["float32"]
    assert abs(got["S2"][0] - want["S2"][0]) <= rtol * abs(want["S2"][0])
    s4 = want["S4"][..., 0]  # [j1, j2, l1, l2]
    diagonal = np.einsum("jjll->jl", s4).real  # the variance of each arm
    scale = np.sqrt(diagonal[:, None, :, None] * diagonal[None, :, None, :])
    error = np.abs(got["S4"][..., 0] - s4) / scale
    assert np.nanmax(error) <= rtol
