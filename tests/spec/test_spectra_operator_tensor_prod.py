"""Spec parity of the power spectrum of tensor products (LF10; maths.md §3.13, M-PS-TENSORPROD;
§1.19, M-PS-FREQ): the bricks of ``spectra._tensor_prod`` against the oracle
``spec_spectra_frequency_tensor_prod``, and ``STOperatorTensorProd`` with the spectrum against
``spec_apply_tensor_prod``: the normalisation, the vector, the files, the errors.

Small seeded cases, blocks of 16 or 17 pixels (32 where a border needs it), two channels, every pair
c₁ ≤ c₂ but where a case selects some. The estimators are compared through the bricks, without the
scattering loop, on odd axes too, which the operator does not take (OP-97). Compared with
``assert_parity`` in the run's dtype.

A disagreement is a finding about ``docs/maths.md``, about the oracle or about ESTEL: report the
coefficients on an issue, change nothing to make a test pass.
"""

from __future__ import annotations

import itertools
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data, Data1D, Data2D, DataTensorProd, STOperatorTensorProd, STStatistics, _config
from estel._spec import spectra
from estel._spec import tensor_prod as spec
from estel.backend import _registry
from estel.backend._protocol import DType
from estel.io import _schema
from estel.scattering._plan import STPlanTensorProd
from estel.spectra._tensor_prod import (
    SpectrumEstimatorPlanTensorProd,
    build_spectrum_filters_tensor_prod,
    build_spectrum_plan_tensor_prod,
    spectrum_floats_tensor_prod,
)
from tests.parity._compare import assert_parity

pytestmark = pytest.mark.maths("M-PS-TENSORPROD", "M-PS-FREQ")
GEOMETRIES: dict[int, type[Data]] = {1: Data1D, 2: Data2D}
PAIRS = ((0, 0), (0, 1), (1, 1))
"""The pairs c₁ ≤ c₂ of two channels, in the order of the chunks of ``"PS"``."""


@pytest.fixture(autouse=True)
def _run_dtype(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    dtype = request.getfixturevalue("dtype") if "dtype" in request.fixturenames else "float64"
    monkeypatch.setattr(_config, "_dtype", dtype)


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _field(shape: tuple[int, ...], seed: int = 0) -> NDArray[np.float64]:
    values: NDArray[np.float64] = np.random.default_rng(seed).standard_normal(shape) + 0.3
    return values


def _hole(shape: tuple[int, ...]) -> NDArray[np.bool_]:
    """Missing pixels that vary along every block."""
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(slice(6, 8) for _ in shape)] = True
    mask[(9, *(4 for _ in shape[1:]))] = True
    return mask


def _sizes(shape: tuple[int, ...], blocks: tuple[int, ...]) -> list[tuple[int, ...]]:
    starts = itertools.accumulate(blocks, initial=0)
    return [shape[a:b] for a, b in itertools.pairwise(starts)]


def _plan(
    shape: tuple[int, ...],
    blocks: tuple[int, ...],
    pbc: tuple[bool, ...],
    mask: NDArray[np.bool_] | None = None,
    J: Any = None,  # noqa: N803 (maths.md notation)
    **options: Any,
) -> SpectrumEstimatorPlanTensorProd:
    sizes = _sizes(shape, blocks)
    scales = [int(math.log2(min(n))) - 2 for n in sizes] if J is None else J
    kinds = [GEOMETRIES[n] for n in blocks]
    return build_spectrum_plan_tensor_prod(sizes, kinds, scales, pbc=pbc, mask=mask, **options)


# ---------------------------------------------------------------------- the estimators

CASES: dict[
    str, tuple[tuple[int, ...], tuple[int, ...], tuple[bool, ...], bool, dict[str, Any]]
] = {
    # name: (spatial shape, blocks, pbc, masked, options)
    "2d1d-fft": ((16, 16, 16), (2, 1), (True, True), False, {}),
    "2d1d-rect-odd-fft": ((16, 32, 17), (2, 1), (True, True), False, {}),
    "2d1d-open-space": ((16, 16, 16), (2, 1), (False, True), False, {}),
    "2d1d-open-time-mask": ((16, 17, 16), (2, 1), (True, False), True, {}),
    "2d1d-periodic-mask": ((16, 16, 17), (2, 1), (True, True), True, {}),
    "1d2d-open": ((17, 16, 16), (1, 2), (False, False), False, {}),
    "1d1d-cropped-by-name": ((16, 32), (1, 1), (True, True), False, {"method": "pbc_mask"}),
    "1d1d-open-nan-mask": ((16, 17), (1, 1), (False, True), True, {"method": "nan_mask"}),
    "1d1d-options-per-block": (
        (32, 16),
        (1, 1),
        (True, False),
        True,
        {"J": [4, 2], "Jmin": [1, 0], "n_bins": [None, 3]},
    ),
    "1d1d-options-shared": ((16, 16), (1, 1), (True, True), False, {"n_bins": 5, "Jmin": 0}),
    "1d1d1d-fft": ((16, 16, 16), (1, 1, 1), (True, True, True), False, {"n_bins": 2}),
    "1d1d1d-open-middle": ((16, 16, 16), (1, 1, 1), (True, False, True), False, {"n_bins": 2}),
    "one-2d-block": ((16, 24), (2,), (False,), True, {}),
    "one-1d-block": ((33,), (1,), (True,), False, {}),
}


@pytest.mark.dtype
@pytest.mark.parametrize("name", list(CASES))
def test_estimators_equal_the_oracle(name: str, dtype: DType) -> None:
    """The estimator chosen, the bins of each block (centres, Z_b, borders) and the spectrum of
    every pair in every joint bin equal the oracle, on two maps of two channels."""
    shape, blocks, pbc, masked, options = CASES[name]
    field = _field((2, 2, *shape))
    mask = _hole(shape) if masked else None
    backend = _registry.current_backend()
    plan = _plan(shape, blocks, pbc, mask, **options)
    filters = build_spectrum_filters_tensor_prod(
        plan, mask, PAIRS, 2, backend, _config.default_dtype(), None
    )
    x = backend.asarray(field, dtype, None)
    found = _numpy(spectrum_floats_tensor_prod(backend, x, plan, filters))
    given = field if mask is None else np.where(mask, np.nan, field)
    oracle = spectra.spec_spectra_frequency_tensor_prod(given, blocks, pbc, **options)
    assert plan.method == oracle["method"]
    assert plan.shape == oracle["bins"]["shape"]
    for block, expected in zip(plan.blocks(), oracle["bins"]["blocks"], strict=True):
        np.testing.assert_allclose(block.centers, expected["joint_centers"], rtol=1e-13)
        np.testing.assert_allclose(block.norm, expected["joint_norm"], rtol=1e-12)
        np.testing.assert_array_equal(block.borders, expected["joint_borders"])
    of_pairs = np.stack([oracle["PS"][:, a, b].real for a, b in PAIRS], axis=1)
    assert_parity(found.reshape(of_pairs.shape), of_pairs, dtype)


def test_no_table_holds_every_joint_bin_at_every_mode() -> None:
    """The windows are products over the blocks, and so are the tables: those of 32³ pixels hold
    fewer entries than two joint bins at every mode would, of the 49 there are."""
    plan = _plan((32, 32, 32), (2, 1), (False, True))
    backend = _registry.current_backend()
    filters = build_spectrum_filters_tensor_prod(plan, None, ((0, 0),), 1, backend, "float64", None)
    tables = [*filters.windows, *(c for c in filters.crops if c is not None), filters.not_zero]
    modes = 32 * 32 * 17
    assert plan.shape == (7, 7)
    assert sum(math.prod(t.shape) for t in tables) < 2 * modes


# ---------------------------------------------------------------------- the operator


def _operator(data: DataTensorProd, *args: Any, **options: Any) -> STOperatorTensorProd:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3: the means the crop leaves empty
        return STOperatorTensorProd(data, *args, **options)


def _data(
    field: NDArray[np.float64],
    pbc: tuple[bool, bool] = (True, True),
    mask: NDArray[np.bool_] | None = None,
) -> DataTensorProd:
    """A product of two 1D blocks."""
    return DataTensorProd(field, [Data1D, Data1D], mask=mask, pbc=list(pbc))


@pytest.mark.maths("M-NORM", "M-CANON", "M-STD")
def test_statistics_with_the_spectrum_equal_the_oracle() -> None:
    """By default the statistics hold the spectrum: that of the field after the standardisation,
    normalised by itself, every family, the reference and the vector equal
    ``spec_apply_tensor_prod`` with ``compute_PS=True``, with missing pixels, two maps of two
    channels, the first block open."""
    field, mask = _field((2, 2, 16, 16), 3), _hole((16, 16))
    data = _data(field, (False, True), mask)
    stats = _operator(data).apply(data)
    oracle = spec.spec_apply_tensor_prod(
        field, (1, 1), [False, True], mask=mask, compute_PS=True, flatten=True
    )
    assert stats._layout.names[-1] == "PS"
    for family in ("var", "S1", "S2", "S3", "S4", "PS"):
        assert_parity(_numpy(stats.full_grid(family)), oracle[family])
    assert_parity(_numpy(stats.to_vector()), oracle["vector"])
    assert stats._reference is not None
    assert_parity(_numpy(stats._reference.ps_sqrt), oracle["reference"]["sigma_PS"])


@pytest.mark.maths("M-NORM", "M-CHAN")
def test_reference_of_another_field_and_selected_pairs() -> None:
    """``norm="ref"`` by the reference of another field averaged over its two maps, with the
    options of the spectrum given per block; and the spectrum of the pairs of ``cross_matrix`` only,
    NaN elsewhere, without normalisation."""
    target, other = _field((2, 2, 16, 16), 1), _field((2, 2, 16, 16), 2)
    options: dict[str, Any] = {"n_bins": [3, None], "standardize": False}
    operator = _operator(_data(target), **options)
    operator.apply(_data(target), ref_batch_mean=True)
    found = operator.apply(_data(other), norm="ref")
    stored = spec.spec_apply_tensor_prod(
        target, (1, 1), [True, True], ref_batch_mean=True, compute_PS=True, **options
    )
    expected = spec.spec_apply_tensor_prod(
        other, (1, 1), [True, True], norm="ref", ref=stored["reference"], compute_PS=True, **options
    )
    assert expected["PS"].shape == (2, 2, 2, 4, 5)
    assert_parity(_numpy(found.full_grid("PS")), expected["PS"])

    matrix = np.array([[False, True], [False, True]])
    some = _operator(_data(target), standardize=False, cross_matrix=matrix)
    grid = _numpy(some.apply(_data(target), norm="none").full_grid("PS"))
    full = spectra.spec_spectra_frequency_tensor_prod(
        target, (1, 1), (True, True), cross_matrix=matrix
    )
    assert np.isnan(full["PS"][:, 0, 0]).all()
    assert_parity(grid, full["PS"])


@pytest.mark.maths("M-ORIENT-TENSORPROD", "M-CANON")
def test_the_spectrum_beside_the_orientations_of_two_2d_blocks() -> None:
    """On 2D + 2D, whose second block has 2 L orientations (LF63), the statistics with the spectrum
    equal the oracle, the vector included, and the spectrum is that of its own oracle, which
    knows no orientation."""
    field = _field((1, 2, 8, 8, 8, 8), 4)
    data = DataTensorProd(field, [Data2D, Data2D], pbc=[True, True])
    stats = _operator(data, [2, 2], [1, 1]).apply(data)
    oracle = spec.spec_apply_tensor_prod(
        field, (2, 2), [True, True], [2, 2], [1, 1], compute_PS=True, flatten=True
    )
    assert stats.full_grid("S1").shape[-2:] == (1, 2)
    for family in ("S1", "S2", "PS"):
        assert_parity(_numpy(stats.full_grid(family)), oracle[family])
    assert_parity(_numpy(stats.to_vector()), oracle["vector"])
    raw = _operator(data, [2, 2], [1, 1], standardize=False).apply(data, norm="none")
    alone = spectra.spec_spectra_frequency_tensor_prod(field, (2, 2), (True, True), [2, 2])
    assert_parity(_numpy(raw.full_grid("PS")), alone["PS"])


@pytest.mark.maths("M-STD", "M-NORM")
@pytest.mark.parametrize("batch_mean", [False, True], ids=["per-map", "batch-mean"])
def test_the_spectrum_of_maps_standardised_together(batch_mean: bool) -> None:
    """With ``standardize="batch"`` (LF58) the spectrum is that of the maps standardised by one mean
    and one deviation per channel, not of each map standardised on its own: it, its reference
    sigma_PS and the vector equal the oracle on the batch standardised here by the definition of
    M-STD ("Over the batch"), with missing pixels and one block open, on three maps of different
    means and amplitudes."""
    scale = np.array([1.0, 2.0, 5.0]).reshape(3, 1, 1, 1)
    field, mask = scale * (_field((3, 2, 16, 16), 6) + 1.0), _hole((16, 16))
    seen = field[:, :, ~mask]  # (Nb, Nc, valid pixels)
    mean = seen.mean(axis=2).mean(axis=0)[:, None, None]
    deviation = np.sqrt(((seen - mean[..., 0]) ** 2).mean(axis=2).mean(axis=0))[:, None, None]
    data = _data(field, (False, True), mask)
    stats = _operator(data, standardize="batch").apply(data, ref_batch_mean=batch_mean)
    oracle = spec.spec_apply_tensor_prod(
        (field - mean) / deviation,
        (1, 1),
        [False, True],
        mask=mask,
        standardize=False,
        ref_batch_mean=batch_mean,
        compute_PS=True,
        flatten=True,
    )
    assert_parity(_numpy(stats.full_grid("PS")), oracle["PS"])
    assert_parity(_numpy(stats.to_vector()), oracle["vector"])
    assert stats._reference is not None
    assert_parity(_numpy(stats._reference.ps_sqrt), oracle["reference"]["sigma_PS"])
    per_map = _operator(data).apply(data, ref_batch_mean=batch_mean)
    assert per_map._reference is not None
    far = np.abs(_numpy(per_map._reference.ps_sqrt) - oracle["reference"]["sigma_PS"])
    assert np.nanmax(far) > 0.1  # the maps differ: the two standardisations are not the same


def test_files_centres_and_statistics_without_the_spectrum(tmp_path: Path) -> None:
    """``save`` then ``load`` keep the spectrum, its options and its reference, and
    ``from_statistics`` rebuilds the operator; ``bin_centers`` gives one array per block, the
    low-pass bin at 0; a file written before the spectrum of tensor products, whose plan records
    none, loads as statistics without it."""
    data = _data(_field((1, 2, 16, 16)))
    options: dict[str, Any] = {"n_bins": [3, None], "spectrum_method": "nan_mask"}
    stats = _operator(data, **options).apply(data)
    stats.save(tmp_path / "with.npz")
    loaded = STStatistics.load(tmp_path / "with.npz")
    assert loaded._plan == stats._plan
    np.testing.assert_array_equal(_numpy(loaded.to_vector()), _numpy(stats.to_vector()))
    rebuilt = STOperatorTensorProd.from_statistics(loaded)
    again = rebuilt.apply(data, norm="ref")
    np.testing.assert_array_equal(_numpy(again.to_vector()), _numpy(stats.to_vector()))
    centers = loaded.bin_centers
    assert isinstance(centers, tuple)
    assert [c.shape for c in centers] == [(4,), (5,)]
    assert centers[0][0] == centers[1][0] == 0.0
    assert (np.diff(centers[1]) > 0).all()
    assert not centers[0].flags.writeable
    alone = loaded.select("PS")
    assert alone.to_vector().shape == (3 * 4 * 5,)

    plain = _operator(data, compute_PS=False).apply(data)
    assert "PS" not in plain._layout.names
    arrays, content = plain._payload()
    assert content["plan"].pop("spectrum") is None  # as a file of ESTEL 1.0.0
    _schema.write(tmp_path / "former.npz", _schema.STATISTICS_FORMAT, arrays, content)
    former = STStatistics.load(tmp_path / "former.npz")
    assert former._plan == plain._plan
    with pytest.raises(ValueError, match=r"bin_centers: these statistics hold no power spectrum"):
        _ = former.bin_centers


def test_errors_name_the_block_and_what_to_do() -> None:
    """At construction: a block too short for the spectrum, options that do not fit the blocks, an
    estimator that takes no missing pixel, a border that covers a block, joint bins without an
    observed pixel, options without the spectrum; and a reference without it, or with other
    bins."""
    field = _field((1, 1, 16, 16))
    short = _data(_field((1, 1, 16, 8)))
    with pytest.raises(ValueError, match=r"block 1 \(Data1D, \(8,\)\).*compute_PS=False"):
        STOperatorTensorProd(short)
    plan = _operator(short, compute_PS=False).plan
    assert isinstance(plan, STPlanTensorProd)
    assert plan.spectrum is None
    with pytest.raises(ValueError, match=r"n_bins=\[4\]: pass one entry per block \(2\)"):
        STOperatorTensorProd(_data(field), n_bins=[4])
    with pytest.raises(TypeError, match=r"block 1.*Jmin=None: pass an integer"):
        STOperatorTensorProd(_data(field), Jmin=[0, None])  # type: ignore[list-item]
    with pytest.raises(ValueError, match=r"spectrum_method='best': pass one of"):
        STOperatorTensorProd(_data(field), spectrum_method="best")
    with pytest.raises(ValueError, match=r"'fft' does not accept missing pixels"):
        STOperatorTensorProd(_data(field, mask=_hole((16, 16))), spectrum_method="fft")
    with pytest.raises(ValueError, match=r"Jmin=1: these options act only on the power spectrum"):
        STOperatorTensorProd(_data(field), compute_PS=False, Jmin=1)
    with pytest.raises(ValueError, match=r"n_bins=\[None, 3\]: these options act only"):
        STOperatorTensorProd(_data(field), compute_PS=False, n_bins=[None, 3])
    with pytest.raises(ValueError, match=r"Jmin=\[0\]: pass one entry per block"):
        STOperatorTensorProd(_data(field), compute_PS=False, Jmin=[0])
    zeros: Any = np.array([0, 0])  # the default of every block, as an array
    _operator(_data(field), compute_PS=False, Jmin=zeros, n_bins=[None, None])

    with pytest.raises(ValueError, match=r"bin\(s\) \[.*\] of block 0.*compute_PS=False"):
        _plan((8, 8, 16), (2, 1), (False, True), J=[2, 2], n_bins=[30, None])
    nearly = np.ones((16, 16), dtype=bool)
    nearly[0, :] = False
    with pytest.raises(ValueError, match=r"joint bin\(s\), the first \(0, 0\).*nan_mask"):
        _plan((16, 16), (1, 1), (False, True), nearly)

    data = _data(field)
    with_ps, without = _operator(data), _operator(data, compute_PS=False)
    with pytest.raises(ValueError, match=r"the reference holds no power spectrum"):
        with_ps.apply(data, without.apply(data), norm="ref")
    fewer = _operator(data, n_bins=[3, None]).apply(data)
    with pytest.raises(ValueError, match=r"n_bins = \(3, 4\) \(the operator has \(4, 4\)\)"):
        with_ps.apply(data, fewer, norm="ref")
