"""The power spectrum of ``STOperator``, and what ``SpectrumOperator`` was tested on, reached
through ``STOperator`` (tasks T4.1, T4.6, issues #24, #191; transfer document, Part II, §12.6,
§12.7; maths.md §1.9, M-NORM, OP-93).

Values are compared with STL in ``tests/parity/test_spectrum.py`` and with the oracle in
``tests/spec/test_spectra_operator.py``. Here: the references of ``norm="self"`` and
``norm="ref"``, the errors, the statistics of the spectrum alone (``select("PS")``) and
``bin_centers``, the files, and ``STOperator.from_statistics`` with the spectrum. The spectrum
takes the operator's J, given or by default (decisions on #191, second version); the operators
use L = 1, on which the spectrum does not depend.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data1D, Data2D, STOperator, STStatistics, _config
from estel._spec import spectra
from estel.backend import _registry
from estel.io import _schema
from estel.scattering._plan import STPlanSingleDomain
from estel.statistics._normalization import SpectrumParameters

pytestmark = pytest.mark.maths("M-PS-2D", "M-NORM")


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _field(shape: tuple[int, ...], seed: int = 0) -> NDArray[np.float64]:
    values: NDArray[np.float64] = np.random.default_rng(seed).standard_normal(shape) + 0.3
    return values


def _data_2d(seed: int = 0, n_batch: int = 2, pbc: bool = True) -> Data2D:
    return Data2D(_field((n_batch, 2, 32, 32), seed), pbc=pbc)


def _operator(data: Data1D | Data2D, J: int | None = None, **options: Any) -> STOperator:  # noqa: N803
    """``STOperator`` with L = 1: the spectrum does not depend on L."""
    return STOperator(data, J, 1, **options)


def _ps(stats: STStatistics) -> NDArray[Any]:
    return _numpy(stats.full_grid("PS"))


def test_norm_ref_takes_a_reference_with_the_same_spectrum() -> None:
    """``norm="ref"`` divides the spectrum by σᴾˢ of the reference, statistics whose spectrum
    has the same ``n_bins``, J and ``Jmin``, and names what differs otherwise (maths.md M-NORM);
    without a reference, or by one without the spectrum, it raises with what to do."""
    target, other = _data_2d(), _data_2d(seed=1)
    stored = _operator(target).apply(target)
    loading = _operator(other)
    ps_ref = _numpy(stored._reference.ps_sqrt)  # type: ignore[union-attr]
    raw = _ps(_operator(other).apply(other, norm="none"))
    np.testing.assert_allclose(
        _ps(loading.apply(other, ref=stored, norm="ref")),
        raw / (ps_ref[:, :, None, :] * ps_ref[:, None, :, :]),
        rtol=1e-12,
    )
    with pytest.raises(ValueError, match=r"n_bins = 6 \(the operator has 5\)"):
        _operator(other, n_bins=5).apply(other, ref=stored, norm="ref")
    without = _operator(target, compute_PS=False).apply(target)
    with pytest.raises(
        ValueError, match=r"holds no power spectrum.*or build this operator with compute_PS=False"
    ):
        loading.apply(other, ref=without, norm="ref")
    with pytest.raises(ValueError, match=r'norm="ref" needs a reference'):
        loading.apply(other, norm="ref")


def test_norm_self_keeps_the_reference_of_the_spectrum() -> None:
    """With ``norm="self"`` and ``ref_batch_mean`` the operator keeps σᴾˢ of the batch mean,
    replacing it with a warning at each call (M-NORM): the auto spectra average to 1."""
    data = _data_2d()
    operator = _operator(data)
    stats = operator.apply(data, ref_batch_mean=True)
    reference = stats._reference
    assert reference is not None
    assert tuple(_numpy(reference.ps_sqrt).shape) == (1, 2, 6)
    with pytest.warns(UserWarning, match="replaces the reference"):
        operator.apply(data, ref_batch_mean=True)
    auto = _ps(stats)[:, [0, 1], [0, 1]]
    np.testing.assert_allclose(auto.real.mean(axis=0), 1.0, rtol=1e-12)


def _corner() -> NDArray[np.bool_]:
    mask = np.zeros((32, 32), dtype=bool)
    mask[:3, :3] = True
    return mask


def _pixel() -> NDArray[np.bool_]:
    """One missing pixel of an 8 x 8 map."""
    mask = np.zeros((8, 8), dtype=bool)
    mask[3, 4] = True
    return mask


def _frame() -> NDArray[np.bool_]:
    """Only the outermost ring of a 16 x 16 map is observed: inside no border (β_b ≥ 3)."""
    mask = np.ones((16, 16), dtype=bool)
    mask[1:-1, 1:-1] = False
    return ~mask


@pytest.mark.parametrize(
    ("data", "options", "error", "match"),
    [
        # An odd size: the spectrum takes it (LF61), but the scattering statistics take it at
        # J = 1 only (M-DATA-2D, OP-8), where the spectrum has no band (OP-93, OP-97). Both
        # errors say to leave the spectrum out, or to crop or pad.
        pytest.param(
            lambda: Data2D(_field((1, 1, 32, 31)), pbc=True),
            {"J": 1},
            ValueError,
            r"Jmin=0 with J = 1.*OP-93.*odd size, \(32, 31\).*OP-97.*compute_PS=False, or crop "
            r"or pad the data to even sizes, with J ≥ Jmin \+ 2",
            id="odd-J1",
        ),
        pytest.param(
            lambda: Data2D(_field((1, 1, 32, 31)), pbc=True),
            {"J": 2},
            ValueError,
            r"divisible by 2\^\(J-1\).*OP-8.*Use J ≤ 1 with compute_PS=False .*OP-93\), or crop",
            id="odd-J2",
        ),
        # The default call: the default J of 17 x 17 is 2.
        pytest.param(
            lambda: Data2D(_field((1, 1, 17, 17)), pbc=True),
            {},
            ValueError,
            r"the default J = 2 .*Use J ≤ 1 with compute_PS=False .*OP-93\), or crop",
            id="odd-default",
        ),
        # What the two errors advise.
        pytest.param(
            lambda: Data2D(_field((1, 1, 17, 17)), pbc=True),
            {"J": 1, "compute_PS": False},
            None,
            None,
            id="odd-without-the-spectrum",
        ),
        # The default J of 34 x 34, 3, is refused (OP-8): J = 2, the spectrum at J = 2.
        pytest.param(
            lambda: Data2D(_field((1, 1, 34, 34)), pbc=True), {"J": 2}, None, None, id="even"
        ),
        pytest.param(
            lambda: _data_2d(),
            {"J": 3, "Jmin": 2},
            ValueError,
            r"Jmin=2 with J = 3.*OP-93\)\. Use J ≥ 4,.*or a smaller Jmin, or pass compute_PS=False",
            id="J-Jmin",
        ),
        pytest.param(lambda: _data_2d(), {"J": 1}, ValueError, "OP-93", id="J1"),
        pytest.param(
            lambda: _data_2d(),
            {"Jmin": -1},
            ValueError,
            r"OP-93\)\. Use Jmin=0",
            id="Jmin-negative",
        ),
        pytest.param(
            lambda: _data_2d(),
            {"spectrum_method": "anafast"},
            ValueError,
            r"'auto', 'fft'.*compute_PS=False",
            id="method",
        ),
        pytest.param(
            lambda: Data2D(_field((1, 1, 32, 32)), mask=_corner(), pbc=True),
            {"spectrum_method": "fft"},
            ValueError,
            r'spectrum_method="nan_mask".*compute_PS=False',
            id="fft-with-missing-pixels",
        ),
        pytest.param(
            lambda: Data2D(_field((1, 1, 16, 16)), mask=_frame(), pbc=False),
            {},
            ValueError,
            r"bin\(s\) \[0, 1, 2, 3\] have no observed pixel inside their border.*"
            r'spectrum_method="nan_mask", or pass compute_PS=False',
            id="pbc-nan-mask-empty-bin",
        ),
        # 8 x 8, J = 2, 30 bins: the border of bins 24 to 29 is N_max = 4, without a missing
        # pixel (P4-06).
        pytest.param(
            lambda: Data2D(_field((1, 1, 8, 8)), pbc=False),
            {"J": 2, "n_bins": 30},
            ValueError,
            r"'pbc_mask': the border of bin\(s\) \[24, 25, 26, 27, 28, 29\] covers the whole "
            r"field.*fewer bins \(n_bins\), or pass compute_PS=False",
            id="pbc-mask-border-covers-the-image",
        ),
        # The same with one missing pixel: pbc_nan_mask, and nan_mask, which uses no border, named.
        pytest.param(
            lambda: Data2D(_field((1, 1, 8, 8)), mask=_pixel(), pbc=False),
            {"J": 2, "n_bins": 30},
            ValueError,
            r"'pbc_nan_mask': the border of bin\(s\) \[24, 25, 26, 27, 28, 29\] covers the "
            r'whole field.*spectrum_method="nan_mask", or pass compute_PS=False',
            id="pbc-nan-mask-border-covers-the-image",
        ),
        # nan_mask has no border: the spectrum accepts the same data and bins, and the operator is
        # built: the crop (M-CROP) and the mask leave no pixel to the means of the wavelet scales
        # (M-MEAN, OP-3), but some to those of the low-pass scale (M-LOWPASS, "Windows").
        pytest.param(
            lambda: Data2D(_field((1, 1, 8, 8)), mask=_pixel(), pbc=False),
            {"J": 2, "n_bins": 30, "spectrum_method": "nan_mask"},
            None,
            None,
            id="nan-mask-without-border",
        ),
        pytest.param(lambda: _data_2d(), {"J": 3.0}, TypeError, r"J=3\.0", id="J-type"),
        # 1D data of fewer than 16 pixels: J = 1 by default, where the spectrum, on by default, has
        # no band. The message says how to leave it out.
        pytest.param(
            lambda: Data1D(_field((1, 1, 8)), pbc=True),
            {},
            ValueError,
            r"Jmin=0 with J = 1.*OP-93\)\. Use J ≥ 2, on larger data if these do not allow it, or "
            r"pass compute_PS=False",
            id="1d-short",
        ),
        # An odd size of 1D data, as in 2D: the error of OP-8 names compute_PS=False.
        pytest.param(
            lambda: Data1D(_field((1, 1, 17)), pbc=True),
            {},
            ValueError,
            r"the default J = 2 .*Use J ≤ 1 with compute_PS=False .*OP-93\), or crop",
            id="1d-odd-default",
        ),
        pytest.param(
            lambda: Data1D(_field((1, 1, 17)), pbc=True),
            {"J": 1, "compute_PS": False},
            None,
            None,
            id="1d-odd-without-the-spectrum",
        ),
        pytest.param(
            lambda: Data1D(_field((1, 1, 32)), mask=np.arange(32) > 1, pbc=False),
            {"J": 2},
            ValueError,
            r"bin\(s\) \[0, 1, 2, 3\] have no observed pixel inside their border",
            id="1d-pbc-nan-mask-empty-bin",
        ),
    ],
)
def test_construction_errors_say_what_to_do(
    data: Any, options: dict[str, Any], error: type[Exception] | None, match: str | None
) -> None:
    """Every refusal of the spectrum is at construction, with what to do next (golden rule 8).
    The errors of data without a spectrum (HEALPix: LF24), of ``cross_matrix``, ``norm`` and
    ``n_bins`` are in ``tests/scattering/`` and ``tests/statistics/``, those of tensor products
    in ``tests/spec/test_spectra_operator_tensor_prod.py``."""
    example = data()
    with warnings.catch_warnings():
        # The scattering warnings of the 8 x 8 cases, OP-3 and OP-13: tested with the plan.
        warnings.filterwarnings("ignore", r".*\bOP-(3|13)\b", UserWarning)
        if error is None:
            _operator(example, **options)
            return
        with pytest.raises(error, match=match):
            _operator(example, **options)


def test_statistics_of_the_spectrum_alone() -> None:
    """The family ``"PS"`` alone (``select("PS")``): its full grid, ``to_vector`` (its real
    part), every reduction leaving it unchanged, and ``bin_centers`` in cycles per pixel, which
    follow a selection that keeps the axis ``bin`` and raise when an integer dropped it;
    ``bin_centers`` of statistics without the spectrum raises."""
    data = _data_2d()
    stats = _operator(data).apply(data, norm="none").select("PS")
    grid = _ps(stats)
    assert grid.shape == (2, 2, 2, 6)
    assert np.isnan(grid[:, 1, 0]).all()
    present = grid[:, [0, 0, 1], [0, 1, 1]].real
    np.testing.assert_array_equal(_numpy(stats.to_vector()), present.reshape(-1))
    reduced = stats.reduce(iso=True, angular_fourier=True, scale_cosine=True)
    np.testing.assert_array_equal(_ps(reduced), grid)
    centers = stats.bin_centers
    assert isinstance(centers, np.ndarray)
    # c_b / (2 N_max) at J = 3: k_min / (2 N_max) = 1 / (√2 · 2³) cycles per pixel.
    np.testing.assert_allclose(centers[0], np.exp(np.log(1 / (8 * np.sqrt(2))) + np.log(4) / 12))
    assert centers.dtype == np.float64
    assert not centers.flags.writeable
    np.testing.assert_array_equal(stats.select(bin=[4, 1]).bin_centers, centers[[4, 1]])
    np.testing.assert_array_equal(stats.select(bin=[2]).bin_centers, centers[[2]])
    with pytest.raises(ValueError, match=r"dropped by select\(bin=b\); select it with a list"):
        _ = stats.select(bin=2).bin_centers
    with pytest.raises(ValueError, match=r"bin_centers: these statistics hold no power spectrum"):
        _ = _operator(data, compute_PS=False).apply(data).bin_centers
    with pytest.raises(ValueError, match=r"select the family PS as well"):
        _ = _operator(data).apply(data).select("S1").bin_centers


def test_bin_centers_do_not_depend_on_the_size() -> None:
    """At equal J, J_min and number of bins, the centres in cycles per pixel do not depend on
    the size of the map (transfer document, Part II, §12.7)."""
    small = Data2D(_field((1, 1, 32, 32)), pbc=True)
    large = Data2D(_field((1, 1, 64, 48)), pbc=True)
    np.testing.assert_allclose(
        _operator(small, 3).apply(small).bin_centers,
        _operator(large, 3).apply(large).bin_centers,
        rtol=1e-14,
    )


@pytest.mark.maths("M-PS-FREQ")
def test_a_rectangle_and_a_square_have_the_same_spectrum() -> None:
    """Card LF49, "Done when": 64 draws of 32 x 64 fields and 64 of 32 x 32 fields of one spectral
    density have the same binned spectrum within its statistical error, where the rule of 1.0.0
    (``spec_spectra_2d``) puts every bin of the rectangle a factor of about 2 above.

    The density is that of the Gaussian field g of the consistency test (task T2.16), 1 / (k0² + f²)
    with k0 = 1/64 cycle per pixel. The fields are g itself, not its exponential, whose spectrum
    depends on the variance of g, which is not the same on the two grids. The draws of the two
    sizes are independent: z is the difference of the two means over its standard error. With 64
    draws of each, Student's law with about 126 degrees of freedom puts one of the 6 bins beyond
    4.0 with probability 6 x 1.1e-4 = 6e-4."""
    n_draws, threshold = 64, 4.0
    rng = np.random.default_rng(49)

    def fields(shape: tuple[int, int]) -> NDArray[np.float64]:
        f = np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :])
        amplitude = np.sqrt(1.0 / ((1.0 / 64) ** 2 + f**2))
        white = np.fft.fft2(rng.standard_normal((n_draws, 1, *shape)))
        drawn: NDArray[np.float64] = np.fft.ifft2(white * amplitude).real
        return drawn

    def z(first: NDArray[Any], second: NDArray[Any]) -> NDArray[Any]:
        error = np.sqrt((first.var(axis=0, ddof=1) + second.var(axis=0, ddof=1)) / n_draws)
        found: NDArray[Any] = (first.mean(axis=0) - second.mean(axis=0)) / error
        return found

    draws = [fields((32, 64)), fields((32, 32))]
    data = [Data2D(x, pbc=True) for x in draws]
    options: dict[str, Any] = {"standardize": False}
    new = [_ps(_operator(d, 3, **options).apply(d, norm="none"))[:, 0, 0].real for d in data]
    assert np.abs(z(*new)).max() <= threshold
    old = [spectra.spec_spectra_2d(x, True, J=3)["PS"][:, 0, 0].real for x in draws]
    assert np.abs(z(*old)).min() > 2 * threshold
    assert np.all(old[0].mean(axis=0) > 1.5 * old[1].mean(axis=0))


def test_save_and_load_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``estel.io``, the current schema version: statistics with the spectrum of non-periodic
    data with missing pixels, its plan (``n_bins``, J, ``Jmin``, the estimator ``nan_mask``), its
    reference and its parameters, their normalisation, and ``bin_centers`` come back unchanged;
    a file of version 10, the last written before 1.0.0, is refused, with what to do
    (decision 6 on #191; issue #192, decisions, point 4; transfer document, Part IV, §22,
    P2B-08)."""
    mask = np.zeros((32, 32), dtype=bool)
    mask[4:9, 10:12] = True
    data = Data2D(_field((2, 2, 32, 32)), mask=mask, pbc=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-13: tested with the plan
        operator = _operator(data, n_bins=5, Jmin=1, spectrum_method="nan_mask")
    stats = operator.apply(data)
    path = tmp_path / "ps.npz"
    stats.save(path)
    loaded = STStatistics.load(path)
    assert loaded._plan == stats._plan
    plan = loaded._plan
    assert isinstance(plan, STPlanSingleDomain)
    assert isinstance(stats._plan, STPlanSingleDomain)
    assert plan.spectrum == stats._plan.spectrum
    assert plan.spectrum is not None
    assert plan.spectrum.content() == {"n_bins": 5, "J": 3, "Jmin": 1, "method": "nan_mask"}
    assert loaded._layout == stats._layout
    for family in stats._layout.names:
        np.testing.assert_array_equal(
            _numpy(loaded.full_grid(family)), _numpy(stats.full_grid(family))
        )
    assert loaded._reference is not None
    assert stats._reference is not None
    assert loaded._reference.spectrum is not None
    assert stats._reference.spectrum is not None
    expected = SpectrumParameters(n_bins=5, J=3, Jmin=1)
    assert loaded._reference.spectrum.parameters == stats._reference.spectrum.parameters == expected
    np.testing.assert_array_equal(
        _numpy(loaded._reference.ps_sqrt), _numpy(stats._reference.ps_sqrt)
    )
    np.testing.assert_array_equal(loaded.bin_centers, stats.bin_centers)
    assert (loaded._norm, loaded._ref_batch_mean) == (stats._norm, stats._ref_batch_mean)
    old = tmp_path / "version10.npz"
    monkeypatch.setattr(_schema, "SCHEMA_VERSION", 10)
    stats.save(old)
    monkeypatch.undo()
    current = _schema.SCHEMA_VERSION
    with pytest.raises(ValueError, match=rf"schema version 10.*reads version {current}\b"):
        STStatistics.load(old)


@pytest.mark.maths("M-PS-1D")
def test_the_spectrum_of_1d_data_is_saved_and_computed_again(tmp_path: Path) -> None:
    """On 1D data (LF10): the family ``"PS"`` of a file, its plan, its reference and ``bin_centers``
    come back, ``STOperator.from_statistics`` computes the same spectrum, and a file of statistics
    without the spectrum gives an operator without it, though the default now has one."""
    data = Data1D(_field((2, 2, 128)), mask=np.arange(128) == 20, pbc=False)
    stats = _operator(data, 4, n_bins=5, Jmin=1).apply(data)
    stats.save(tmp_path / "ps.npz")
    loaded = STStatistics.load(tmp_path / "ps.npz")
    assert loaded._plan == stats._plan
    np.testing.assert_array_equal(_ps(loaded), _ps(stats))
    np.testing.assert_array_equal(loaded.bin_centers, stats.bin_centers)
    assert _ps(stats).shape == (2, 2, 2, 5)
    # J = 4 and Jmin = 1: the band is ξ₀ / 2³ to ξ₀ / 2 cycles per pixel, ξ₀ = 1 / (2√2).
    edges = np.geomspace(1 / (16 * np.sqrt(2)), 1 / (4 * np.sqrt(2)), 6)
    np.testing.assert_allclose(stats.bin_centers, np.sqrt(edges[1:] * edges[:-1]), rtol=1e-13)
    rebuilt = STOperator.from_statistics(loaded)
    with pytest.warns(UserWarning, match="replaces the reference"):
        np.testing.assert_array_equal(_ps(rebuilt.apply(data)), _ps(stats))
    without = _operator(data, 4, compute_PS=False).apply(data)
    without.save(tmp_path / "without.npz")
    again = STOperator.from_statistics(STStatistics.load(tmp_path / "without.npz"))
    assert again.plan == without._plan
    assert again.plan._spectrum_plan is None
    # Such statistics as a reference: refused by the default operator, taken by one without PS.
    with pytest.raises(ValueError, match=r"or build this operator with compute_PS=False"):
        _operator(data, 4).apply(data, ref=without, norm="ref")
    same = _operator(data, 4, compute_PS=False).apply(data, ref=without, norm="ref")
    np.testing.assert_array_equal(_numpy(same.to_vector()), _numpy(without.to_vector()))


def test_from_statistics_computes_the_spectrum_again() -> None:
    """``STOperator.from_statistics`` rebuilds an operator with the spectrum, its estimator and
    its options: from ``norm="self"`` statistics it computes them again; from ``norm="ref"``
    statistics it holds the reference they were normalised with, and normalises other data by
    it, with no ``ref``, as the original operator did."""
    target, other = _data_2d(), _data_2d(seed=1)
    options: dict[str, Any] = {"n_bins": 4, "Jmin": 1, "spectrum_method": "pbc_mask"}
    stats = _operator(target, **options).apply(target)
    rebuilt = STOperator.from_statistics(stats)
    assert rebuilt.plan == stats._plan
    with pytest.warns(UserWarning, match="replaces the reference"):
        again = rebuilt.apply(target)
    np.testing.assert_array_equal(_numpy(again.to_vector()), _numpy(stats.to_vector()))
    normalised = _operator(other, **options).apply(other, ref=stats, norm="ref")
    by_held = STOperator.from_statistics(normalised).apply(other, norm="ref")
    np.testing.assert_array_equal(_numpy(by_held.to_vector()), _numpy(normalised.to_vector()))
