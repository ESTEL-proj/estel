"""``estel.diagnostics`` (register card LF11; transfer document, Part II, §12.10), each number
against one that does not come from its code: the counts written in maths.md, the response of the
engine to plane waves, an integral in closed form."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import (
    Data1D,
    Data2D,
    DataHealpix,
    DataTensorProd,
    STOperator,
    STOperatorTensorProd,
    diagnostics,
)
from estel.backend import _registry
from estel.wavelets._operator import WaveletOperatorSingleDomain


def _zeros(*shape: int) -> NDArray[np.float64]:
    return np.zeros(shape)


def _operator(data: Any, *args: Any, **options: Any) -> Any:
    build = STOperatorTensorProd if isinstance(data, DataTensorProd) else STOperator
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # means without pixels, terms 0 (OP-3)
        return build(data, *args, **{"compute_PS": False, **options})


def _tensor_prod(*blocks: type) -> Any:
    shape = [n for block in blocks for n in ((16, 16) if block is Data2D else (16,))]
    return DataTensorProd(_zeros(1, 1, *shape), list(blocks), pbc=[True] * len(blocks))


class TestDescribe:
    @pytest.mark.maths("M-CANON")
    @pytest.mark.parametrize(
        ("operator", "coefficients", "reals"),
        [
            (lambda: _operator(Data2D(_zeros(1, 1, 64, 64), pbc=True), 4, 4), 1406, 2446),
            (
                lambda: _operator(Data2D(_zeros(1, 2, 64, 64), pbc=True), 4, 4),
                2 * 1406 + 2597,
                2 * 2446 + 4869,
            ),
            (lambda: _operator(Data1D(_zeros(1, 1, 64), pbc=True), 4, 1), 62, 82),
            (
                lambda: _operator(DataHealpix(_zeros(1, 1, 12 * 8**2), depth=3), 4, 4),
                1406,
                2446,
            ),
            (lambda: _operator(_tensor_prod(Data2D, Data1D), [2, 2], [4, 2]), 12236, 22688),
        ],
        ids=["2d", "2d-two-channels", "1d", "healpix", "tensor_prod"],
    )
    def test_the_counts_are_those_of_the_mathematics(
        self, operator: Callable[[], Any], coefficients: int, reals: int
    ) -> None:
        """The tables of maths.md §1.16 and §3.9, ``mean`` and ``var`` included."""
        found = diagnostics.describe(operator())
        assert sum(found["coefficients"].values()) == coefficients
        assert sum(found["reals"].values()) == reals
        assert found["output_bytes"] == 4 * reals

    def test_what_an_operator_is_built_for(self) -> None:
        data = Data2D(_zeros(1, 1, 32, 16), pbc=False)
        found = diagnostics.describe(_operator(data, 2, 1, standardize=False))
        assert {k: v for k, v in found.items() if k not in ("coefficients", "reals")} == {
            "geometry": "Data2D",
            "spatial_shape": (32, 16),
            "n_channels": 1,
            "pbc": False,
            "missing_pixels": False,
            "J": 2,
            "L": 1,
            "standardize": False,
            "levels": [(32, 16), (16, 8)],
            "output_bytes": 4 * sum(found["reals"].values()),
            "backend": data.backend,
            "dtype": "float32",
            "engine": "python",
        }
        product = diagnostics.describe(_operator(_tensor_prod(Data2D, Data1D), [2, 1], [1, 2]))
        assert product["blocks"] == ["Data2D", "Data1D"]
        assert product["levels"] == [[(16, 16), (8, 8)], [(16,)]]

    def test_statistics_with_a_mask_per_element_have_a_count_per_element(self) -> None:
        """Their sum is the length of ``to_vector``, after a selection too."""
        field = np.random.default_rng(0).standard_normal((2, 1, 32, 32))
        mask = np.zeros((2, 32, 32), dtype=bool)
        mask[0, :20, :26] = True
        data = Data2D(field, mask, pbc=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            stats = _operator(data, 3, 1).apply(data).select(["S1", "S3"])
        found = diagnostics.describe(stats)
        assert list(found["reals"]) == ["S1", "S3"]
        first, second = (sum(n[i] for n in found["reals"].values()) for i in (0, 1))
        assert first < second
        assert first + second == stats.to_vector().shape[0]
        assert (found["n_batch"], found["norm"], found["missing_pixels"]) == (2, "self", True)


class TestFrequencyResponse:
    @pytest.mark.maths("M-CONV", "M-DOWN", "M-LOWPASS")
    @pytest.mark.parametrize("ndim", [1, 2])
    def test_the_engine_multiplies_a_plane_wave_by_it(self, ndim: int) -> None:
        """A wave exp(2πi f·n) goes through the convolutions and the downsamplings of the operator;
        at the pixel 0 it was 1, so its value there is the response, at -f since they are
        correlations (M-CONV)."""
        n, scales = 16, 2
        modes = np.array([[1, 0], [3, 2], [-5, 6], [7, -7]])[:, :ndim]
        pixels = np.meshgrid(*[np.arange(n)] * ndim, indexing="ij")
        phase = 2 * np.pi / n * np.tensordot(modes, np.stack(pixels), axes=1)
        # Real maps: the two parts of each wave are two channels.
        waves = np.stack([np.cos(phase), np.sin(phase)], axis=1)
        data = (Data1D if ndim == 1 else Data2D)(waves, pbc=True)
        engine = WaveletOperatorSingleDomain(data, scales, 4 if ndim == 2 else 1)
        backend = _registry.current_backend()

        def at_pixel_0(maps: Any) -> NDArray[Any]:
            corner: tuple[Any, ...] = (..., *(0,) * ndim)
            values = np.asarray(backend.to_numpy(maps))[corner]
            return np.moveaxis(values[..., 0] + 1j * values[..., 1], 0, -1)

        coarse = engine.downsample(data.array, 0)
        actual = [at_pixel_0(engine.apply(data.array, 0)), at_pixel_0(engine.apply(coarse, 1))]
        operator = _operator(data, scales, 4 if ndim == 2 else 1)
        response = diagnostics.frequency_response(operator, n)
        assert isinstance(response, dict)
        at: tuple[Any, ...] = tuple(-modes[:, a] % n for a in range(ndim))
        np.testing.assert_allclose(actual, response["wavelets"][(..., *at)], atol=1e-6)
        low = at_pixel_0(engine.lowpass(coarse, 1))
        np.testing.assert_allclose(low, response["lowpass"][at], atol=1e-6)
        np.testing.assert_array_equal(response["frequency"], np.fft.fftfreq(n))

    @pytest.mark.maths("M-ORIENT-TENSORPROD")
    def test_the_response_of_each_block_tensor_prod(self) -> None:
        """That of its geometry; the second 2D block has each kernel, then its conjugate, whose
        transform is the conjugate at the opposite frequency."""
        operator = _operator(_tensor_prod(Data2D, Data2D), [1, 2], [2, 2])
        response = diagnostics.frequency_response(operator, 8)
        assert isinstance(response, tuple)
        first, second = response
        for block, scales in ((first, 1), (second, 2)):
            alone = _operator(Data2D(_zeros(1, 1, 16, 16), pbc=True), scales, 2)
            expected = diagnostics.frequency_response(alone, 8)
            assert isinstance(expected, dict)
            np.testing.assert_array_equal(block["wavelets"][:, :2], expected["wavelets"])
            np.testing.assert_array_equal(block["lowpass"], expected["lowpass"])
        opposite = -np.arange(8) % 8
        turned = np.conj(second["wavelets"][:, :2][..., opposite, :][..., opposite])
        np.testing.assert_allclose(second["wavelets"][:, 2:], turned, atol=1e-12)


def _folded_1d(s: NDArray[np.float64]) -> float:
    """The fraction of maths_step2.md M-FB in closed form, from the autocorrelation r of the taps:
    |ŝ|² = Σ_m r[m] cos(2π f m), integrated over |f| > 1/4."""
    r = np.correlate(s, s, mode="full")[s.size - 1 :]
    m = np.arange(1, s.size)
    held = r[0] / 2 + 2 * np.sum(r[1:] * np.sin(np.pi * m / 2) / (np.pi * m))
    return float(1 - held / r[0])


class TestAliasing:
    # The taps of maths.md M-SMOOTH-1D; the 2D kernel is their product, to 2e-8.
    TAPS = np.array([-0.04879268, 0.05638086, 0.49241182, 0.49241182, 0.05638086, -0.04879268])

    @pytest.mark.maths("M-SMOOTH-1D", "M-SMOOTH-2D")
    def test_the_fraction_is_the_integral_in_closed_form(self) -> None:
        in_1d = _folded_1d(self.TAPS)
        in_2d = 1 - (1 - in_1d) ** 2
        operator = _operator(_tensor_prod(Data2D, Data1D), [1, 1], [1, 2])
        actual = diagnostics.aliasing(operator, 256)
        np.testing.assert_allclose(actual, (in_2d, in_1d), atol=1e-4)
        alone = diagnostics.aliasing(_operator(Data1D(_zeros(1, 1, 16), pbc=True), 1, 1), 256)
        assert isinstance(actual, tuple)
        assert alone == actual[1]


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        (lambda op, _: diagnostics.describe(op.plan), TypeError, "pass an STOperator"),
        (lambda op, _: diagnostics.aliasing(op.plan, 8), TypeError, "from_statistics"),
        (lambda op, _: diagnostics.frequency_response(op, 1), ValueError, "2 or more"),
        (lambda op, _: diagnostics.aliasing(op, 65), ValueError, "a multiple of 4"),
        (lambda _, sky: diagnostics.frequency_response(sky, 8), ValueError, "spherical harmonics"),
        (lambda _, sky: diagnostics.aliasing(sky, 64), ValueError, "spherical harmonics"),
    ],
)
def test_errors_say_what_to_do(
    call: Callable[[Any, Any], Any], error: type[Exception], message: str
) -> None:
    operator = _operator(Data1D(_zeros(1, 1, 16), pbc=True), 1, 1)
    sky = _operator(DataHealpix(_zeros(1, 1, 12 * 2**2), depth=1), 1, 1)
    with pytest.raises(error, match=message):
        call(operator, sky)
