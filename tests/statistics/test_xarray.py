"""``STStatistics.to_xarray`` (register card LF13): one variable per family, equal to its full grid,
with the axis names of ``select`` and of the reductions (transfer document, Part II, §12.7).

These tests check the export alone: the values of ``full_grid`` have their own tests."""

from __future__ import annotations

import functools
import sys
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import xarray
from numpy.typing import NDArray

import estel
from estel import Data1D, Data2D, DataHealpix, DataTensorProd, STOperator, STOperatorTensorProd
from estel.backend import _registry
from estel.scattering._plan import STPlanTensorProd
from estel.statistics import _layout
from tests._statistics import statistics_of

pytestmark = pytest.mark.maths("M-CHAN")


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _field(*spatial: int) -> NDArray[np.float64]:
    return np.random.default_rng(0).standard_normal((2, 2, *spatial))


def _tensor_prod() -> Any:
    # J = 2 in each block at least, for the spectrum (OP-93), and another J in each, so that
    # their bins differ.
    data = DataTensorProd(_field(16, 16, 32), [Data2D, Data1D], pbc=[True, True])
    return STOperatorTensorProd(data, [2, 3], [1, 2]).apply(data)


def _single_domain(data: Any, L: int) -> Any:  # noqa: N803 (maths.md notation)
    return STOperator(data, 2, L).apply(data)


def _layout_alone() -> Any:
    """Random values in the layout of 1D data: the export needs statistics, not their computation,
    whose compilation is slow on JAX."""
    data = Data1D(_field(16), pbc=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plan = STOperator(data, 2, 1)._plan
    values = np.random.default_rng(1).standard_normal((2, plan._layout().n_floats))
    return statistics_of(_registry.current_backend().asarray(values, "float32", None), plan)


CASES: dict[str, Callable[[], Any]] = {
    "layout": _layout_alone,
    "2d": lambda: _single_domain(Data2D(_field(16, 16), pbc=True), 2),
    "1d": lambda: _single_domain(Data1D(_field(32), pbc=False), 1),
    "tensor_prod": _tensor_prod,
    "healpix": lambda: _single_domain(DataHealpix(_field(12 * 8**2), depth=3), 2),
}


@functools.cache
def _statistics(case: str) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # means without pixels, terms 0 (OP-3)
        return CASES[case]()


def _assert_is_the_full_grids(dataset: xarray.Dataset, stats: Any) -> None:
    for name, variable in dataset.data_vars.items():
        np.testing.assert_array_equal(variable.values, _numpy(stats.full_grid(name)))
        assert variable.dims[0] == "batch"


AXES = {
    "mean": ("c",),
    "var": ("c",),
    "S1": ("c1", "c2", "j", "l"),
    "S2": ("c1", "c2", "j", "l"),
    "S3": ("c1", "c2", "j2", "j3", "l2", "l3"),
    "S4": ("c1", "c2", "j1", "j2", "j3", "l1", "l2", "l3"),
    "PS": ("c1", "c2", "bin"),
}


class TestToXarray:
    @pytest.mark.parametrize(
        "case",
        [pytest.param("layout", marks=pytest.mark.jax_smoke), "2d", "1d", "tensor_prod", "healpix"],
    )
    def test_each_variable_is_the_full_grid_of_its_family(self, case: str) -> None:
        """NaN included, with the axis names of ``select``, one axis per block in a tensor
        product, and the positions along each axis as coordinates."""
        stats = _statistics(case)
        dataset = stats.to_xarray()
        families = [f for f in AXES if f != "PS" or case != "healpix"]
        assert list(dataset.data_vars) == families
        _assert_is_the_full_grids(dataset, stats)
        for family in families:
            names = AXES[family]
            if case == "tensor_prod":
                names = tuple(
                    n for a in names for n in ([a] if a[0] == "c" else [f"{a}[0]", f"{a}[1]"])
                )
            assert dataset[family].dims == ("batch", *names)
            for axis in names:
                np.testing.assert_array_equal(dataset[axis], np.arange(dataset.sizes[axis]))
        assert np.isnan(dataset["S4"]).any()
        assert "batch" not in dataset.coords

    @pytest.mark.parametrize(
        ("reductions", "s3", "s4"),
        [
            ({"iso": True}, ("j2", "j3", "dl"), ("j1", "j2", "j3", "dl2", "dl3")),
            (
                {"angular_fourier": True},
                ("j2", "j3", "hl2", "hl3"),
                ("j1", "j2", "j3", "hl1", "hl2", "hl3"),
            ),
            (
                {"iso": True, "angular_fourier": True, "scale_cosine": True},
                ("k", "a", "hdl"),
                ("k", "a", "b", "hdl2", "hdl3"),
            ),
        ],
        ids=["iso", "angular_fourier", "all"],
    )
    def test_reduced_statistics_have_the_reduced_names(
        self, reductions: dict[str, bool], s3: tuple[str, ...], s4: tuple[str, ...]
    ) -> None:
        stats = _statistics("2d").reduce(**reductions)
        dataset = stats.to_xarray()
        assert dataset["S3"].dims == ("batch", "c1", "c2", *s3)
        assert dataset["S4"].dims == ("batch", "c1", "c2", *s4)
        assert dataset.attrs["reductions"] == "+".join(reductions)
        _assert_is_the_full_grids(dataset, stats)

    def test_a_selection_keeps_its_positions(self) -> None:
        """An axis selected with a list keeps its original positions, one dropped by an integer
        has no coordinate, and ``bin_centers`` follows the axis ``bin``."""
        stats = _statistics("2d")
        chosen = stats.select(family=["S3", "S4"], channel=(0, 1), j3=[1, 2])
        dataset = chosen.to_xarray()
        assert list(dataset.data_vars) == ["S3", "S4"]
        assert dataset["S3"].dims == ("batch", "j2", "j3", "l2", "l3")
        np.testing.assert_array_equal(dataset["j3"], [1, 2])
        _assert_is_the_full_grids(dataset, chosen)
        # The label 2 is the low-pass scale J, not the third position.
        np.testing.assert_array_equal(
            dataset["S3"].sel(j3=2), _numpy(stats.full_grid("S3"))[:, 0, 1, :, 2]
        )
        spectrum = stats.select(bin=[3, 1]).to_xarray()
        np.testing.assert_array_equal(spectrum["bin"], [3, 1])
        np.testing.assert_array_equal(spectrum["bin_centers"], stats.bin_centers[[3, 1]])
        assert spectrum["bin_centers"].attrs == {"units": "cycles per pixel"}
        assert "bin_centers" not in stats.select(bin=0).to_xarray().coords

    def test_the_bins_of_each_block_have_their_centers(self) -> None:
        """A real spectrum of a tensor product: the centres of each block along its own axis, the
        low-pass bin at 0 first; the channels selected keep them."""
        stats = _statistics("tensor_prod")
        for dataset in (stats.to_xarray(), stats.select("PS", channel=(0, 1)).to_xarray()):
            assert "bin_centers" not in dataset.coords
            for a, centers in enumerate(stats.bin_centers):
                found = dataset[f"bin_centers[{a}]"]
                assert found.dims == (f"bin[{a}]",)
                assert found.attrs == {"units": "cycles per pixel"}
                np.testing.assert_array_equal(found, centers)
                assert found[0] == 0.0
        assert len(stats.bin_centers[0]) != len(stats.bin_centers[1])

    def test_the_attributes_say_what_the_statistics_are(self) -> None:
        assert _statistics("2d").to_xarray().attrs == {
            "geometry": "Data2D",
            "J": 2,
            "L": 2,
            "standardize": "True",
            "norm": "self",
            "reductions": "none",
            "statistics_reference": estel.STATISTICS_REFERENCE,
        }
        data = Data1D(_field(16), pbc=True)
        of_batch = STOperator(data, 1, 1, standardize="batch", compute_PS=False).apply(data)
        assert of_batch.to_xarray().attrs["standardize"] == "batch"
        attributes = _statistics("tensor_prod").to_xarray().attrs
        assert attributes["blocks"] == "Data2D, Data1D"
        assert (attributes["J"], attributes["L"]) == ([2, 3], [1, 2])

    def test_without_xarray_says_how_to_install_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "xarray", None)
        with pytest.raises(ImportError, match=r"pip install 'estel\[xarray\]'"):
            _statistics("1d").to_xarray()

    def test_large_statistics_are_refused_before_any_grid_is_built(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The families together: each of them alone is within the limit of ``full_grid``."""
        stats = _statistics("tensor_prod")
        sizes = [
            _layout.full_grid_bytes(stats._layout, grid.name, 2, stats._buffer.dtype.itemsize)
            for grid in stats._grids
        ]
        monkeypatch.setattr(STPlanTensorProd, "_full_grid_limit", sum(sizes) - 1)
        assert max(sizes) < sum(sizes) - 1
        selected = stats.select(family=["S1", "S2"]).to_xarray()
        assert list(selected.data_vars) == ["S1", "S2"]
        monkeypatch.setattr(_layout, "full_grid", None)  # a grid built would fail
        with pytest.raises(ValueError, match=r"S4 alone.*select\(family="):
            stats.to_xarray()
