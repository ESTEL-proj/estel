"""The reserved MPI hook ``_global_sum`` (reference, §9.2, §10.4.3; task T2.5, issue #17).

In 1.0.0 it is the identity. It sits between the weighted pixel sums of the means and their
division, and the loop of single-domain data calls it once per level that has means, on the
stacked sums of that level, plus twice for the data mean, which is removed twice (maths.md M-COV),
once for the standard deviation of ``standardize``, and, on 1D, 2D and HEALPix data, once per
low-pass map centred first (M-LOWPASS). Both loops call it once more per scale that has a cross
pair of channels, for the ε of its cross S1 (M-S1-EPS; LF28). The loop of tensor products calls
it as often before its layers, then once for the moments of the field, once per scale of the first
layer and once per wavelet scale of the second, and once for the centring of the low-pass scale.
Both loops read it from ``estel.scattering._loop`` at each call. These tests exercise the trivial
implementation through a counting wrapper, on both loops, so that the interface cannot rot
before step 2 makes it an MPI Allreduce.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

from estel import Data, Data1D, Data2D, DataTensorProd, STOperator, STOperatorTensorProd, _config
from estel.backend import _registry
from estel.functional import _scattering
from estel.scattering import _loop
from estel.scattering._plan import STPlanTensorProd
from tests.parity._compare import SCALE_AXES


@pytest.fixture(autouse=True)
def _run_dtype(monkeypatch: pytest.MonkeyPatch, dtype: str) -> None:
    monkeypatch.setattr(_config, "_dtype", dtype)


@pytest.fixture
def replace_global_sum(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[Any], None]]:
    """Replace the hook. On a backend that compiles the loop (JAX; task T2.13), the hook is
    read when the loop is compiled: the compiled loops are dropped when the hook changes, and
    again after the test, so that no other test runs a loop compiled with a replaced hook."""

    def replace(hook: Any) -> None:
        monkeypatch.setattr(_loop, "_global_sum", hook)
        _scattering._loop.cache_clear()

    yield replace
    _scattering._loop.cache_clear()


def _operator(data: Data, J: int, **kwargs: Any) -> STOperator:  # noqa: N803
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        options = {"standardize": False, "compute_PS": False}
        return STOperator(data, J, **{**options, **kwargs})


def _vector(data: Data, operator: STOperator) -> Any:
    return np.asarray(operator.apply(data, norm="none").to_vector())


@pytest.mark.parametrize(("standardize", "extra"), [(False, 1), (True, 2)])
def test_global_sum_is_called_once_per_level(
    replace_global_sum: Callable[[Any], None], standardize: bool, extra: int
) -> None:
    """Once per level, its two bands at the last one (the scale J - 1 and the low-pass scale J)
    together, once per scale for the ε of its cross S1, where the channels have a cross pair
    (maths.md M-S1-EPS), and before the levels once per moment the field needs first: on 1D and
    2D data the data mean is removed first (maths.md M-COV, "The data mean, first"; LF33), one
    call, and the standardisation removes the mean and divides by the standard deviation, two.
    One call more: the mean left by the rounding of the first removal is removed in turn."""
    data = Data2D(np.random.default_rng(0).standard_normal((2, 2, 32, 32)), pbc=False)
    operator = _operator(data, 3, standardize=standardize)
    baseline = _vector(data, operator)
    calls: list[tuple[int, ...]] = []

    def counting(partial_sums: Any) -> Any:
        calls.append(tuple(int(n) for n in partial_sums.shape))
        return partial_sums

    replace_global_sum(counting)
    np.testing.assert_array_equal(_vector(data, operator), baseline)
    n_scales = operator.J
    assert isinstance(n_scales, int)  # Cartesian data
    # One call more per low-pass map centred first (M-COV, "Numerical stability"; LF6): that of the
    # field, on these open data, and the J + 1 arms of the low-pass scale, over their own windows.
    # And one more per scale that has a cross pair of channels, the low-pass scale included, on
    # the sums of its moduli alone, before its sums are formed: the ε of the cross S1 is relative
    # to the global mean modulus of each map (maths.md M-S1-EPS, "Partitioned sums"; LF28).
    # The moduli and the arms have the same shapes, at the J + 1 scales each.
    unstacked = [shape for shape in calls if len(shape) == 3]  # (Nb, L, Nc), or one orientation
    arms = [(2, 4, 2)] * n_scales + [(2, 1, 2)]
    assert sorted(unstacked) == sorted(arms + arms)
    stacked = [shape for shape in calls if len(shape) == 2]  # (Nb, n)
    assert len(stacked) == len(calls) - len(unstacked) == n_scales + extra + 1 + 1
    assert all(shape[0] == 2 for shape in stacked)
    # Without a cross pair no summand depends on a global sum: the arms alone are left.
    alone = _operator(data, 3, standardize=standardize, cross_matrix=np.eye(2, dtype=bool))
    calls.clear()
    _vector(data, alone)
    assert [shape for shape in calls if len(shape) == 3] == arms


@pytest.mark.dtype
@pytest.mark.parametrize(
    ("standardize", "extra", "n_channels"), [(False, 0, 1), (True, 2, 1), (False, 0, 2)]
)
def test_global_sum_is_called_by_the_loop_of_tensor_prod_data(
    replace_global_sum: Callable[[Any], None], standardize: bool, extra: int, n_channels: int
) -> None:
    """The loop of tensor products reaches a replaced hook too: once for the moments of the
    field, once per scale of the first layer, once for the centring of the scale with the
    low-pass filter in every block, where the plan does not prove its mean zero (here a block is
    open), once per arm of that scale, centred first, and once per scale of the second layer;
    with two channels, once more per scale of the first layer, for the ε of its cross S1
    (maths.md M-S1-EPS, "Partitioned sums"; LF28);
    before them, ``extra`` calls for the
    two moments of the standardisation, or one for the data mean removed first without it, and
    one more, since the mean is removed twice (maths.md M-COV, "The data mean, first"; LF33)."""
    field = np.random.default_rng(2).standard_normal((2, n_channels, 8, 8, 8))
    data = DataTensorProd(field, [Data2D, Data1D], pbc=[True, False])
    extra = extra + 1 if standardize else extra + 2
    operator = STOperatorTensorProd(
        data, J=(1, 1), L=(4, 2), standardize=standardize, compute_PS=False
    )
    baseline = _vector(data, operator)
    calls: list[tuple[tuple[int, ...], bool]] = []
    unstacked: list[Any] = []

    def counting(partial_sums: Any) -> Any:
        is_complex = "complex" in str(partial_sums.dtype)
        calls.append((tuple(int(n) for n in partial_sums.shape), is_complex))
        if len(partial_sums.shape) != 2:
            unstacked.append(partial_sums.dtype)
        return partial_sums

    replace_global_sum(counting)
    np.testing.assert_array_equal(_vector(data, operator), baseline)
    plan = operator.plan
    assert isinstance(plan, STPlanTensorProd)
    loop = plan.loop
    centred = sum(scale.centred for scale in loop.first_layer)
    assert centred == 1
    # Since LF6, the arms of the scale with the low-pass filter in every block are centred first
    # too, one sum each (M-LOWPASS; M-COV, "Numerical stability"): 4 arms, j2 ≤ (1, 1).
    arms = sum(len(second.centred) for second in loop.second_layer)
    assert arms == 4
    moduli = len(loop.first_layer) if n_channels == 2 else 0  # the scales of a cross pair
    assert len(calls) == (
        1 + len(loop.first_layer) + moduli + centred + arms + len(loop.second_layer) + extra
    )
    # Every other call takes the sums of a scale (or a moment) stacked as a real (Nb, n) array,
    # as the single-domain loop does for a level. The exceptions are the sums of the maps
    # centred first, X and the arms of its scale, before their centring (M-LP, OP-42;
    # M-LOWPASS): the loop passes them unstacked, X as (Nb, 1, 1, Nc), one orientation per block,
    # each arm as (Nb, 1, its rows); they are real, the loop makes them complex only after.
    stacked = [shape for shape, is_complex in calls if len(shape) == 2]
    assert not any(is_complex for _, is_complex in calls)
    assert all(shape[0] == 2 for shape in stacked)
    # The sums of the moduli are (Nb, L, Nc), the orientations of the blocks flattened into L.
    unstacked_calls = [call for call in calls if len(call[0]) != 2]
    assert len(stacked) == len(calls) - 1 - arms - moduli
    assert [shape for shape, _ in unstacked_calls if len(shape) == 4] == [(2, 1, 1, n_channels)]
    three = [shape for shape, _ in unstacked_calls if len(shape) == 3]
    assert len(three) == arms + moduli
    assert all(shape[0] == 2 for shape in three)
    if n_channels == 1:
        assert unstacked_calls[0] == ((2, 1, 1, 1), False)
        assert all(shape[1] == 1 for shape in three)
        # Those sums are in double precision in float32 too, where the backend has it (maths.md
        # M-COV, "Numerical stability"): no later correction reaches S1.
        xp = _registry.current_backend().xp
        assert unstacked == [xp.result_type(xp.float64)] * (1 + arms)
    else:
        # The moduli of every scale of the first layer; what is left, one per arm, is (Nb, 1, rows).
        left = Counter(three)
        left.subtract((2, math.prod(scale.orientations), 2) for scale in loop.first_layer)
        assert min(left.values()) >= 0
        assert all(shape[1] == 1 for shape in left.elements())


def test_global_sum_sits_between_the_sum_and_the_division(
    replace_global_sum: Callable[[Any], None],
) -> None:
    """Doubling every partial sum, as two identical partitions would, doubles every mean. The
    data mean removed first (maths.md M-COV, "The data mean, first") goes through the hook too:
    it is doubled, 2μ, and so is the mean of x - 2μ removed in turn, -2μ: the field is x again, and
    ``var`` reads 2⟨x²⟩ = 2 (var + μ²); S1 to S4 of these periodic data at the wavelet scales do
    not see a constant, and are doubled. Those of the low-pass scale do, and are not compared."""
    data = Data1D(np.random.default_rng(1).standard_normal((1, 2, 64)) + 0.5, pbc=True)
    operator = _operator(data, 3)
    baseline = operator.apply(data, norm="none")
    replace_global_sum(lambda partial_sums: 2 * partial_sums)
    doubled = operator.apply(data, norm="none")
    mean = np.asarray(baseline.full_grid("mean"))
    expected = {
        "var": 2 * (np.asarray(baseline.full_grid("var")) + mean**2),
        **{f: 2 * np.asarray(baseline.full_grid(f)) for f in ("mean", "S1", "S2", "S3", "S4")},
    }
    for family, value in expected.items():
        # The wavelet scales, 0 … 2, on every scale axis.
        wavelets = (slice(None),) * 3 + (slice(3),) * len(SCALE_AXES.get(family, ()))
        kept = wavelets if family in SCALE_AXES else ...
        np.testing.assert_allclose(
            np.asarray(doubled.full_grid(family))[kept], value[kept], rtol=1e-5, err_msg=family
        )


def test_global_sum_is_the_identity() -> None:
    x = np.arange(6.0).reshape(2, 3)
    assert _loop._global_sum(x) is x
