"""Spec parity of the wavelet operator of HEALPix data: ``DataHealpix`` and its
``WaveletOperatorSingleDomain`` against the oracle ``estel._spec.healpix`` (task T5.5, issue #166;
maths.md M-CONV-HEALPIX, M-WAV-HEALPIX, M-DOWN-HEALPIX, M-MASK-HEALPIX, M-DEF-HEALPIX; reference,
§4.2).

The oracle has its own geometry, written from maths.md §4 (T5.4); ESTEL applies the tables
ported from ``TorchGeometry`` (T5.1). Both apply the partial-sky rule of M-CONV-HEALPIX with the
threshold of OP-110, so the discs are compared on every row, unlike STL's fixtures. The maps
and the pixels are those of STL's fixtures (T5.3), so the domains are the ones of
``tests/parity/test_operator_healpix.py``. Compared with ``assert_parity`` in the run's dtype.

A disagreement is a finding about ``docs/maths.md``, the oracle or the port: report the
coefficients on an issue, change nothing to make a test pass.
"""

from __future__ import annotations

import functools
import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import DataHealpix, _config
from estel._spec import common
from estel._spec import healpix as spec
from estel.backend import _registry
from estel.backend._protocol import DType
from estel.wavelets._operator import WaveletOperatorSingleDomain, build_wavelet_plan_single_domain
from tests.parity._compare import assert_parity, load_fixture

DOMAINS = [
    "full_8",
    "disc_8",
    pytest.param("full_16", marks=pytest.mark.slow),
    pytest.param("disc_16", marks=pytest.mark.slow),
]
"""The domains of ``operators_healpix``. Slow: ``nside`` 16, the oracle's naive tables and
decimation take about 0.3 s, over the budget with ESTEL's (decision 4 on #165)."""


@pytest.fixture(autouse=True)
def _run_dtype(monkeypatch: pytest.MonkeyPatch, dtype: DType) -> None:
    monkeypatch.setattr(_config, "_dtype", dtype)


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


@functools.cache
def _operators() -> dict[str, NDArray[Any]]:
    return load_fixture("operators_healpix")


@functools.cache
def _statistics() -> dict[str, NDArray[Any]]:
    return load_fixture("statistics_healpix")


def _domain(name: str) -> tuple[int, NDArray[np.int64] | None, NDArray[np.float64]]:
    """``nside``, ``cell_ids`` (``None`` on the full sky) and the 3 maps of a domain."""
    nside = int(name.split("_")[1])
    ids = _operators()[f"{name}_cell_ids"].astype(np.int64)
    return nside, (None if name.startswith("full") else ids), _operators()[f"{name}_maps"]


def _data(nside: int, cell_ids: Any, values: Any, mask: Any = None) -> DataHealpix:
    depth = nside.bit_length() - 1
    return DataHealpix(values, mask, depth=None if cell_ids is None else depth, cell_ids=cell_ids)


@pytest.mark.dtype
@pytest.mark.maths("M-CONV-HEALPIX", "M-WAV-HEALPIX")
@pytest.mark.parametrize("name", DOMAINS)
def test_convolution_equals_the_oracle(name: str, dtype: DType) -> None:
    """Every (gauge, pixel) row, the edge of the discs included: ESTEL and the oracle apply the
    same partial-sky rule (OP-50, OP-110).

    Slow: at ``nside`` 16 only, the oracle's naive tables (decision 4 on #165)."""
    nside, ids, maps = _domain(name)
    operator = WaveletOperatorSingleDomain(_data(nside, ids, maps), 1)
    # The 3 maps are channels: (1, L, 3, Npix) -> (3, L, Npix).
    actual = np.swapaxes(_numpy(operator.apply(operator._data.array, 0))[0], 0, 1)
    tables = spec.spec_conv_tables(nside, ids)
    expected = spec.spec_conv_healpix(maps, tables, spec.spec_wavelet_healpix())
    assert_parity(actual, expected, dtype)


@pytest.mark.dtype
@pytest.mark.maths("M-DOWN-HEALPIX")
@pytest.mark.parametrize("name", DOMAINS)
def test_decimation_equals_the_oracle(name: str, dtype: DType) -> None:
    """Slow: at ``nside`` 16 only, the oracle's naive decimation (decision 4 on #165)."""
    nside, ids, maps = _domain(name)
    operator = WaveletOperatorSingleDomain(_data(nside, ids, maps), 2)
    matrix, _ = spec.spec_decimation_healpix(nside, ids)
    actual = _numpy(operator.downsample(operator._data.array, 0))[0]
    assert_parity(actual, maps @ matrix.T, dtype)


def _check_masks(plan: Any, levels: Any, invalid: NDArray[np.bool_]) -> None:
    """The masks and reweighting maps of the plan equal the oracle's (M-MASK-HEALPIX,
    M-DOWN-MASK-LINEAR): every family, on the pixels of its level, from the missing fractions of its
    chains (``spec_missing_fraction_healpix``); the masks exactly, the maps to the float64
    parity tolerance (they are static, in float64, whatever the run's dtype)."""
    masks = plan.masks
    assert masks is not None
    down = [level["down"] for level in levels[:-1]]

    def support(m: NDArray[np.bool_], d: int) -> Any:
        return spec.spec_support_healpix(m, levels[d]["conv"])

    def check(found: Any, reweight: Any, start: Any, steps: list[Any]) -> NDArray[np.bool_]:
        """One map of a chain; returns its invalid pixels, those of the oracle."""
        fraction = spec.spec_missing_fraction_healpix(start, steps)
        expected: NDArray[np.bool_] = fraction > common.MASK_THRESHOLD
        np.testing.assert_array_equal(found, expected)
        values = np.where(expected, 0.0, 1.0 / np.where(expected, 1.0, 1.0 - fraction))
        assert_parity(reweight, values)
        return expected

    np.testing.assert_array_equal(masks.full_res, invalid)
    field = [invalid]
    for d in range(1, len(levels)):
        found = masks.smooth_invalid[d], masks.smooth_reweight[d]
        field.append(check(*found, invalid, down[:d]))
    assert {(j3, j2) for j3 in range(len(levels)) for j2 in range(j3 + 1)} == set(masks.layer2)
    assert {key for key in masks.layer2 if key[1] < key[0]} == set(masks.wav_invalid)
    for j in range(len(levels)):
        layer1 = support(field[j], j)
        np.testing.assert_array_equal(masks.layer1[j], layer1)
        np.testing.assert_array_equal(masks.layer2[j, j], support(layer1, j))
        for d in range(j + 1, len(levels)):
            found = masks.wav_invalid[d, j], masks.wav_reweight[d, j]
            brought = check(*found, layer1, down[j:d])
            np.testing.assert_array_equal(masks.layer2[d, j], support(brought, d))
    # The low-pass filter, the last step of each chain: the field, the modulus of each scale,
    # then that of X, from its invalid pixels.
    J, last = len(levels), levels[-1]  # noqa: N806
    phi = spec.spec_smoothing_healpix(last["nside"], last["cell_ids"])
    assert set(masks.lowpass_invalid) == {(), *((j,) for j in range(J + 1))}

    def lowpass(history: tuple[int, ...], start: Any, steps: list[Any]) -> NDArray[np.bool_]:
        found = masks.lowpass_invalid[history], masks.lowpass_reweight[history]
        return check(*found, start, [*steps, phi])

    of_x = lowpass((), invalid, down)
    for j in range(J):
        lowpass((j,), support(field[j], j), down[j:])
    lowpass((J,), of_x, [])


@pytest.mark.maths("M-MASK-HEALPIX", "M-MASK", "M-DOWN-MASK-LINEAR")
@pytest.mark.parametrize("dtype", ["float64"])  # the masks are float64 in every dtype
@pytest.mark.parametrize("sky", ["full", "disc"])
def test_masks_equal_the_oracle_at_nside_8(sky: str, dtype: DType) -> None:
    """A hole of 16 pixels and a few scattered ones, J = 3, on the full sky and on the disc of
    ``disc_8``: enough to make every family non-trivial."""
    nside, ids, maps = _domain(f"{sky}_8")
    invalid = np.zeros(maps.shape[-1], dtype=bool)
    invalid[: maps.shape[-1] // 3 : 3] = True
    plan = build_wavelet_plan_single_domain(_data(nside, ids, maps[0], invalid), 3)
    _check_masks(plan, spec.spec_levels_healpix(nside, ids, 3), invalid)


@pytest.mark.slow
@pytest.mark.maths("M-MASK-HEALPIX", "M-MASK", "M-DOWN-MASK-LINEAR")
@pytest.mark.parametrize("dtype", ["float64"])  # the masks are float64 in every dtype
@pytest.mark.parametrize("name", ["nan_16", "disc_nan_16"])
def test_masks_equal_the_oracle_on_the_masked_configurations(name: str, dtype: DType) -> None:
    """The two masked configurations of ``statistics_healpix``, ``nside`` 16, J = 3.

    Slow: ``nside`` 16, the oracle's naive tables (decision 4 on #165)."""
    fixture = _statistics()
    ids = fixture[f"{name}_cell_ids"].astype(np.int64)
    cell_ids = None if ids.size == 3072 else ids
    invalid = fixture[f"{name}_mask"].astype(bool)
    field = fixture[f"{name}_field"]
    plan = build_wavelet_plan_single_domain(_data(16, cell_ids, field, invalid), 3)
    _check_masks(plan, spec.spec_levels_healpix(16, cell_ids, 3), invalid)


@pytest.mark.maths("M-DEF-HEALPIX", "M-MASK-HEALPIX")
@pytest.mark.parametrize("nside", [1, 2, 4, 8, 16, 32])
def test_defaults_and_no_border(nside: int) -> None:
    """J, L and K of M-DEF-HEALPIX; no border (β = 0) on a full sky and on a partial sky, so the
    weights of every mean are its valid pixels (M-MASK-HEALPIX, OP-50)."""
    defaults = spec.spec_defaults_healpix(nside)
    data = DataHealpix(np.zeros(12 * nside * nside))
    plan = build_wavelet_plan_single_domain(data)
    assert (plan.J, plan.L, plan.kernel_size) == (defaults["J"], defaults["L"], defaults["K"])
    assert plan.nan_threshold == defaults["nan_threshold"]
    partial = DataHealpix(np.zeros(5), depth=nside.bit_length() - 1, cell_ids=np.arange(5))
    operator = WaveletOperatorSingleDomain.from_parts(
        partial, build_wavelet_plan_single_domain(partial, 1)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        weights = operator.mean_weights({"s1": (((0,),), 0)})["s1"]
    assert weights is not None
    assert weights.border == defaults["border"] == 0
    np.testing.assert_array_equal(weights.weights, np.ones(5))
    assert weights.kind == "full"
