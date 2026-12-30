"""The figures of ``estel.plot`` (register card LF11; transfer document, Part II, §12.10): what they
draw, read from the matplotlib objects, never from pixels.

matplotlib is imported here, not in the tests: the first import builds the list of the fonts of
the machine, longer than the budget of a test. The list is kept with ESTEL's other caches."""

from __future__ import annotations

import functools
import os
import sys
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

if os.environ.get("ESTEL_CACHE_DIR"):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ["ESTEL_CACHE_DIR"], "matplotlib")))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from estel import (
    Data1D,
    Data2D,
    DataHealpix,
    DataTensorProd,
    STOperator,
    STOperatorTensorProd,
    plot,
)
from estel.backend import _registry
from tests._statistics import present, statistics_of

ELL = "\N{SCRIPT SMALL L}"


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    yield
    plt.close("all")


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _field(n_batch: int, *spatial: int) -> NDArray[np.float64]:
    return np.random.default_rng(n_batch).standard_normal((n_batch, 2, *spatial))


def _pair(data: Callable[[int], Any], operator: Callable[[Any], Any]) -> dict[str, Any]:
    """Statistics of one map and of three, random values in the layout of the operator: a figure
    needs statistics, not their computation, whose compilation is slow on JAX."""
    plan = operator(data(1))._plan

    def of(n_batch: int) -> Any:
        values = np.random.default_rng(n_batch).standard_normal((n_batch, plan._layout().n_floats))
        return statistics_of(_registry.current_backend().asarray(values, "float32", None), plan)

    return {"target": of(1), "synthesis": of(3)}


CASES: dict[str, Callable[[], dict[str, Any]]] = {
    "2d": lambda: _pair(
        lambda n: Data2D(_field(n, 16, 16), pbc=True), lambda d: STOperator(d, 2, 2)
    ),
    "1d": lambda: _pair(lambda n: Data1D(_field(n, 32), pbc=True), lambda d: STOperator(d, 2, 1)),
    "healpix": lambda: _pair(
        lambda n: DataHealpix(_field(n, 12 * 8**2), depth=3), lambda d: STOperator(d, 2, 2)
    ),
    "tensor_prod": lambda: _pair(
        lambda n: DataTensorProd(_field(n, 16, 16, 32), [Data2D, Data1D], pbc=[True, True]),
        lambda d: STOperatorTensorProd(d, [2, 3], [1, 2]),
    ),
}


@functools.cache
def _statistics(case: str) -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # means without pixels, terms 0 (OP-3)
        return CASES[case]()


def _cosine(stats: Any, harmonics: int) -> Any:
    """k = 1 is the low-pass entry with one harmonic, a harmonic with two."""
    reduced = stats.reduce(iso=True, scale_cosine=True, scale_harmonics=harmonics)
    return reduced.select("S3", k=[0, 1])


def _curves(axis: Any) -> list[tuple[str, NDArray[Any], NDArray[Any], Any]]:
    """The label, the x, the y and the half-lengths of the error bars, or ``None``, of each curve
    of ``axis``, without the gaps."""
    found = []
    for container in axis.containers:
        line, _, bars = container
        x, y = (np.asarray(v, dtype=np.float64) for v in line.get_data())
        drawn = ~np.isnan(x)
        half = None
        if bars:
            ends = np.array([s[:, 1] if len(s) else [np.nan] * 2 for s in bars[0].get_segments()])
            half = (ends[:, 1] - ends[:, 0])[drawn] / 2
        found.append((container.get_label(), x[drawn], y[drawn], half))
    return found


class TestCoefficients:
    @pytest.mark.parametrize(
        ("case", "family", "reductions"),
        [
            ("2d", "S1", {}),
            ("2d", "S3", {}),
            ("2d", "S4", {"iso": True}),
            ("2d", "S3", {"iso": True, "angular_fourier": True, "scale_cosine": True}),
            ("1d", "S4", {}),
            ("healpix", "S3", {}),
            ("tensor_prod", "S1", {}),
            ("tensor_prod", "S3", {}),
        ],
        ids=lambda v: "+".join(v) if isinstance(v, dict) else v,
    )
    def test_each_coefficient_is_drawn_once(
        self, case: str, family: str, reductions: dict[str, bool]
    ) -> None:
        """In every geometry and after the reductions: the coefficients of the full grid, in its
        order, and no place for those that do not exist; the mean of the batch and its standard
        deviation; the real and the imaginary parts apart, or no imaginary panel when that part
        is 0."""
        stats = {k: s.select(family) for k, s in _statistics(case).items()}
        if reductions:
            stats = {k: s.reduce(**reductions) for k, s in stats.items()}
        figure = plot.coefficients(stats, family, channel=(0, 0))
        exists = present(stats["target"]._grid(family))[0, 0]
        grids = [_numpy(s.full_grid(family))[:, 0, 0][:, exists] for s in stats.values()]
        parts = ["real", "imag"] if any(np.imag(g).any() for g in grids) else ["real"]
        assert len(figure.axes) == len(parts)
        for axis, part in zip(figure.axes, parts, strict=True):
            target, synthesis = _curves(axis)
            assert (target[0], synthesis[0]) == ("target", "synthesis: mean ± std of 3")
            assert (np.diff(target[1]) > 0).all()
            np.testing.assert_array_equal(target[2], getattr(grids[0][0], part))
            assert target[3] is None
            expected = getattr(grids[1], part).astype(np.float64)
            np.testing.assert_allclose(synthesis[2], expected.mean(axis=0), atol=1e-7)
            np.testing.assert_allclose(synthesis[3], expected.std(axis=0, ddof=1), atol=1e-6)

    def test_the_axes_say_what_they_hold(self) -> None:
        stats = _statistics("2d")
        figure = plot.coefficients(stats, "S3", channel=(0, 1))
        real, imaginary = figure.axes
        assert real.get_ylabel() == "Re S3 [standardised data²]"
        assert imaginary.get_ylabel() == "Im S3 [standardised data²]"
        assert figure.get_suptitle() == "S3, channels (0, 1)"
        below = imaginary.get_xlabel()
        assert "scales j2, j3" in below
        assert f"orientations {ELL}2, {ELL}3" in below
        assert "j = 2: the low-pass filter" in below
        groups = [t.get_text() for t in imaginary.get_xticklabels()]
        assert groups == ["0,0", "0,1", "0,2", "1,1", "1,2", "2,2"]
        reduced = stats["target"].reduce(iso=True, scale_cosine=True)
        below = plot.coefficients(reduced, "S4").axes[-1].get_xlabel()
        assert "harmonic k along the scales, scale differences a, b" in below
        assert f"orientation differences Δ{ELL}2, Δ{ELL}3" in below
        assert "k = 2: the terms whose last filter is the low-pass filter" in below

    def test_the_greys_follow_the_style(self) -> None:
        """On a dark style the bands behind the scales are faint, not white."""
        with plt.style.context("dark_background"):
            axis = plot.coefficients(_statistics("2d"), "S3").axes[0]
        assert axis.patches
        for band in axis.patches:
            assert band.get_facecolor() == (1.0, 1.0, 1.0, 0.045)

    def test_mean_and_var_show_every_channel(self) -> None:
        stats = _statistics("2d")["target"]
        axis = plot.coefficients(stats, "var").axes[0]
        [(_, _, y, _)] = _curves(axis)
        np.testing.assert_array_equal(y, _numpy(stats.full_grid("var"))[0])
        assert axis.get_xlabel() == "channel c"

    def test_one_element_and_a_selection(self) -> None:
        """``batch`` draws one element, without error bars, and a selection keeps the original
        positions of its scales."""
        stats = _statistics("2d")["synthesis"].select(family="S2", channel=(1, 1), j=[1, 2])
        figure = plot.coefficients(stats, "S2", batch=2)
        [(_, _, y, half)] = _curves(figure.axes[0])
        full = _numpy(stats.full_grid("S2")).real[2]
        np.testing.assert_array_equal(y, full[~np.isnan(full)])
        assert half is None
        assert [t.get_text() for t in figure.axes[0].get_xticklabels()] == ["1", "2"]
        turned = plot.coefficients(_statistics("2d")["target"].select("S1", l=[1]), "S1")
        assert turned.get_suptitle() == f"S1, channels (0, 0), {ELL} = 1"

    def test_a_missing_value_is_a_gap_not_zero(self) -> None:
        """A synthesis that diverged beside its target: nothing is drawn, and the legend says it;
        alone, it is an error."""
        stats = _statistics("2d")
        diverged = stats["target"]._replace(
            stats["target"]._buffer * float("nan"), stats["target"]._layout
        )
        axis = plot.coefficients({"a": stats["target"], "b": diverged}, "S1").axes[0]
        first, second = _curves(axis)
        assert np.isfinite(first[2]).all()
        assert np.isnan(second[2]).all()
        assert second[0] == "b (every value is NaN)"
        with pytest.raises(ValueError, match=r"every coefficient of S1.*is NaN"):
            plot.coefficients(diverged, "S1")

    @pytest.mark.parametrize("compared", [False, True], ids=["alone", "compared"])
    def test_one_nan_is_a_gap_that_the_legend_tells(self, compared: bool) -> None:
        """A coefficient that exists keeps its place, whatever its value."""
        stats = _statistics("2d")["target"].select("S1", channel=(0, 0))
        values = _numpy(stats._buffer).copy()
        values[0, 0] = np.nan
        buffer = _registry.current_backend().asarray(values, "float32", None)
        lost = stats._replace(buffer, stats._layout)
        shown = {"whole": stats, "lost": lost} if compared else lost
        axis = plot.coefficients(shown, "S1").axes[0]
        assert [t.get_text() for t in axis.get_xticklabels()] == ["0", "1", "2"]
        label, _, y, _ = _curves(axis)[-1]
        assert np.isnan(y).sum() == 1
        assert label == ("lost (NaN at some points)" if compared else "NaN at some points")

    def test_a_logarithmic_axis_leaves_out_what_is_not_positive(self) -> None:
        stats = _statistics("2d")["target"].select("S1", channel=(0, 0))
        full = _numpy(stats.full_grid("S1")).real[0]
        full = full[~np.isnan(full)]
        assert (full < 0).any()
        [(_, _, y, _)] = _curves(plot.coefficients(stats, "S1", yscale="log").axes[0])
        np.testing.assert_array_equal(y, np.where(full > 0, full, np.nan))

    @pytest.mark.parametrize(
        ("arguments", "options", "error", "message"),
        [
            ((lambda s: [s], "S1"), {}, TypeError, "a dict of them by label"),
            ((lambda s: {}, "S1"), {}, ValueError, "1 to 8 statistics, got 0"),
            ((lambda s: s, "PS"), {}, ValueError, r"plot\.spectrum"),
            ((lambda s: s, "S5"), {}, ValueError, "these statistics hold"),
            ((lambda s: s, "var"), {"channel": (0, 1)}, ValueError, "leave channel out"),
            ((lambda s: s, "S1"), {"batch": 1}, IndexError, "there is 1; pass"),
            ((lambda s: s.select(c1=0), "S1"), {}, ValueError, "dropped by select"),
            ((lambda s: s, "S1"), {"channel": (1, 0)}, ValueError, r"Pass channel=\(0, 1\)"),
            ((lambda s: s, "S1"), {"channel": (0, 0.5)}, TypeError, "pass an integer"),
            ((lambda s: s, "S1"), {"channel": 0}, ValueError, "pass a pair"),
            ((lambda s: {1: s, "1": s}, "S1"), {}, ValueError, "read the same"),
            (
                (lambda s: {str(n): _cosine(s, n) for n in (1, 2)}, "S3"),
                {},
                ValueError,
                "different axes for S3",
            ),
            ((lambda s: s.select("S3", j2=2, j3=0), "S3"), {}, ValueError, "hold no coefficient"),
            ((lambda s: {"_a": s}, "S1"), {}, ValueError, "does not start with '_'"),
            (
                (lambda s: {"a": s.select(l=[0]), "b": s.select(l=[1])}, "S1"),
                {},
                ValueError,
                f"different coefficients .*{ELL} = 0; b: S1",
            ),
            (
                (lambda s: {"a": s, "b": s.select(j=[0, 2])}, "S1"),
                {},
                ValueError,
                r"j 0 2, .*j 0…2",
            ),
            (
                (lambda s: {"a": s, "b": s.reduce(iso=True)}, "S3"),
                {},
                ValueError,
                "different axes for S3",
            ),
        ],
    )
    def test_errors_say_what_to_do(
        self,
        arguments: tuple[Callable[[Any], Any], str],
        options: dict[str, Any],
        error: type[Exception],
        message: str,
    ) -> None:
        make, family = arguments
        with pytest.raises(error, match=message):
            plot.coefficients(make(_statistics("2d")["target"]), family, **options)

    def test_different_units_are_refused(self) -> None:
        data = Data2D(_field(1, 16, 16), pbc=True)
        operator = STOperator(data, 2, 1)
        both = {n: operator.apply(data, norm=n) for n in ("self", "none")}
        with pytest.raises(ValueError, match=r"self: normalised, none: standardised data²"):
            plot.coefficients(both, "S2")
        assert plot.coefficients(both["none"], "S1").axes[0].get_ylabel() == (
            "S1 [standardised data]"
        )
        # The mean is never normalised (M-NORM).
        assert plot.coefficients(both, "mean").axes[0].get_ylabel() == "mean [standardised data]"

    def test_the_same_position_under_another_j_is_refused(self) -> None:
        """j = 1 is a wavelet for J = 2 and the low-pass filter for J = 1."""
        data = Data2D(_field(1, 16, 16), pbc=True)
        both = {
            f"J{J}": STOperator(data, J, 1, compute_PS=False).apply(data).select("S1", j=[1])
            for J in (2, 1)
        }
        with pytest.raises(ValueError, match=r"different axes for S1 \(J = 1, L = 1.*; J = 2"):
            plot.coefficients(both, "S1")

    @pytest.mark.parametrize(
        ("every", "label"),
        [
            (1, "mean ± std of 2 (1 of 3 all NaN)"),
            (2, "mean ± std of 3, fewer at some points"),
        ],
        ids=["everywhere", "at some points"],
    )
    def test_the_legend_counts_the_elements_that_are_nan(self, every: int, label: str) -> None:
        stats = _statistics("2d")["synthesis"]
        values = _numpy(stats._buffer)
        element, column = np.indices(values.shape)
        lost = np.where((element == 1) & (column % every == 0), np.nan, values)
        buffer = _registry.current_backend().asarray(lost, "float32", None)
        figure = plot.coefficients(stats._replace(buffer, stats._layout), "S3")
        assert _curves(figure.axes[0])[0][0] == label


class TestSpectrum:
    @pytest.mark.parametrize("case", ["1d", "2d"])
    def test_the_spectrum_against_the_centres_of_its_bins(self, case: str) -> None:
        stats = _statistics(case)
        figure = plot.spectrum(stats, channel=(0, 1))
        [axis] = figure.axes
        target, synthesis = _curves(axis)
        np.testing.assert_array_equal(target[1], stats["target"].bin_centers)
        np.testing.assert_array_equal(
            target[2], _numpy(stats["target"].full_grid("PS"))[0, 0, 1].real
        )
        expected = _numpy(stats["synthesis"].full_grid("PS"))[:, 0, 1].real.astype(np.float64)
        np.testing.assert_allclose(synthesis[2], expected.mean(axis=0), atol=1e-7)
        assert axis.get_xlabel() == "frequency (cycles per pixel)"
        assert axis.get_ylabel() == "PS [standardised data²]"
        assert axis.get_xscale() == "log"

    def test_the_figure_is_drawn_without_a_warning(self) -> None:
        """Labels, ticks, legend and layout."""
        plot.spectrum(_statistics("2d")).canvas.draw()

    def test_statistics_without_a_spectrum_say_what_to_do(self) -> None:
        with pytest.raises(ValueError, match="hold no power spectrum"):
            plot.spectrum(_statistics("healpix")["target"])


def test_without_matplotlib_says_how_to_install_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match=r"pip install 'estel\[plot\]'"):
        plot.spectrum(_statistics("1d"))
