"""Spec parity of the vector of the synthesis loss: ESTEL against the oracle
``spec_flatten_canonical`` (task T6.1, issue #28, decision 5 and note of 16 November 2026;
maths.md M-CANON, "The vector"; M-FLAT, M-SYN-LOSS; OP-39; LF20).

``STStatistics._to_loss_vector`` is the canonical set as one real vector, with the options
``keep_batch_dim``, ``mean_along_batch`` and the weights of the loss, which ``to_vector`` does not
have; it is compared with ``spec_flatten_canonical`` as ``tests/spec/test_statistics.py`` compares
``to_vector`` and ``mask_st``, on two batch elements and two channels, so that the cross-channel
S1 and S2, whose imaginary parts the vector holds, and the order c1 > c2 of S4, which it leaves
out at j1 = j2, are in the case, and so that averaging over the batch differs from keeping it.
The tolerances are those of transfer document, Part II, §14.3, in float64.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

from estel import Data2D, STOperator, _config
from estel._spec import cartesian as spec
from estel._spec import common
from estel.functional._loss import loss
from tests.parity._compare import assert_parity

pytestmark = pytest.mark.maths("M-CANON", "M-FLAT", "M-SYN-LOSS")


@pytest.fixture(scope="module")
def statistics() -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """ESTEL's and the oracle's statistics without normalisation of one small periodic case,
    16 x 16, two batch elements, two channels, J = 2, L = 4, and its canonical sets."""
    field = np.random.default_rng(7).standard_normal((2, 2, 16, 16))
    field[:, 1] = 0.6 * field[:, 0] + 0.8 * field[:, 1]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_config, "_dtype", "float64")
        data = Data2D(field, pbc=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            stats = STOperator(data, 2, 4, compute_PS=False).apply(data, norm="none")
    expected = spec.spec_apply(field, 2, True, None, 2, 4, norm="none")
    return stats, expected, spec.spec_canonical_sets_cartesian(2, 2, 4, 2)


@pytest.mark.parametrize("mean_along_batch", [False, True], ids=["batch", "batch_mean"])
@pytest.mark.parametrize("keep_batch_dim", [False, True], ids=["flat", "rows"])
def test_loss_vector_equals_the_oracle(
    statistics: tuple[Any, dict[str, Any], dict[str, Any]],
    keep_batch_dim: bool,
    mean_along_batch: bool,
) -> None:
    stats, expected, sets = statistics
    options = {"keep_batch_dim": keep_batch_dim, "mean_along_batch": mean_along_batch}
    actual = np.asarray(stats._to_loss_vector(**options))
    assert actual.dtype == np.float64
    assert_parity(actual, common.spec_flatten_canonical(expected, sets, **options))


def test_weights_scale_their_families(
    statistics: tuple[Any, dict[str, Any], dict[str, Any]],
) -> None:
    """STL's ``reweight`` (M-SYN-LOSS, OP-51): S3 and S4 multiplied by their weights before the
    flattening, the other families unchanged."""
    stats, expected, sets = statistics
    weights = {"S3": 3.5, "S4": 3.5**2}
    weighted = {k: v * weights.get(k, 1.0) for k, v in expected.items() if k in common.FAMILIES}
    actual = np.asarray(stats._to_loss_vector(mean_along_batch=True, weights=weights))
    assert_parity(actual, common.spec_flatten_canonical(weighted, sets, mean_along_batch=True))
    with pytest.raises(ValueError, match="PS"):
        stats._to_loss_vector(weights={"PS": 2.0})


def test_loss_is_the_sum_over_the_canonical_set(
    statistics: tuple[Any, dict[str, Any], dict[str, Any]],
) -> None:
    """The loss of two vectors is the sum of the squared moduli of the differences of the
    canonical coefficients, each group of equal entries once (M-CANON, "The vector"; OP-39): here
    between the two batch elements, from the oracle's full grids."""
    stats, expected, sets = statistics
    rows = stats._to_loss_vector(keep_batch_dim=True)
    total = 0.0
    for family in common.FAMILIES:
        grid = np.asarray(expected[family])
        kept = sets[family]["kept"] if family in sets else np.ones(grid.shape[1:], dtype=bool)
        difference = (grid[0] - grid[1])[kept & ~np.isnan(grid[0])]
        total += float(np.sum(np.abs(difference) ** 2))
    np.testing.assert_allclose(float(loss(rows[0], rows[1])), total, rtol=1e-12)
