"""The low-pass terms that are 0 whatever the data (maths.md M-LOWPASS, "Terms that are 0 whatever
the data"; decided 17 December 2026).

- **Each pattern, with its values**: X - ⟨X⟩ spanning one direction (open 1D data whose level
  J-1 keeps two valid pixels), a periodic 1D axis of 4 pixels at level J-1, with and without a
  mask at full resolution, and 2D data that keep every term. The plan leaves out the pairs, NaN
  in the full grid, the other coefficients equal the oracle's, raw and normalised.
- **Three independent decisions agree**: the plan's check by random maps, which decides, its
  check by the static patterns, temporary, and the oracle's, by covariances; on these cases in
  the fast tier, on random small configurations in the full tier.
- **The warnings**: one names the terms left out; where the plan's two checks disagree, an
  ``InternalInconsistencyWarning``, an error in every test (``tests/conftest.py``).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data, Data1D, Data2D, STOperator, _config
from estel._spec import cartesian
from estel.backend import _registry
from estel.scattering import _plan
from estel.scattering._plan import STPlanSingleDomain
from estel.scattering._zero_terms import (
    InternalInconsistencyWarning,
    zero_lowpass_pairs_single_domain,
    zero_lowpass_pairs_static_single_domain,
)
from estel.wavelets._operator import WaveletOperatorSingleDomain
from tests._tolerances import ROUNDING

pytestmark = pytest.mark.maths("M-LOWPASS", "M-COV")
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _numpy(x: Any) -> NDArray[Any]:
    return np.asarray(_registry.current_backend().to_numpy(x))


def _half_a_period_apart() -> NDArray[np.bool_]:
    """16 pixels, 2 and 10 missing: at J = 3, level 2 has 4 pixels and the same missing fraction
    at every pixel after Φ, so that X is a single frequency as without a mask
    (M-DOWN-MASK-LINEAR)."""
    mask = np.zeros(16, dtype=bool)
    mask[[2, 10]] = True
    return mask


def _gap_at_the_end() -> NDArray[np.bool_]:
    """16 pixels, the last 5 missing: at J = 3 X - ⟨X⟩ spans one direction over the pixels that Φ
    reads on the window of the pair (M-LOWPASS)."""
    return np.arange(16) >= 11


def _first_missing() -> NDArray[np.bool_]:
    """8 pixels, the first missing: at J = 2 the missing fraction differs from pixel to pixel."""
    mask = np.zeros(8, dtype=bool)
    mask[0] = True
    return mask


CASES = [
    pytest.param(
        Data1D,
        (1, 1, 16),
        False,
        _gap_at_the_end,
        3,
        1,
        (("S3", 3, 3), ("S4", 3, 3, 3)),
        id="1d-open-gap",
    ),
    pytest.param(
        Data1D,
        (1, 1, 16),
        True,
        _half_a_period_apart,
        3,
        1,
        (("S3", 3, 3), ("S4", 1, 3, 3), ("S4", 2, 3, 3), ("S4", 3, 3, 3)),
        id="1d-periodic-four-pixels-mask",
    ),
    pytest.param(
        Data1D,
        (1, 1, 8),
        True,
        None,
        2,
        1,
        (("S3", 2, 2), ("S4", 0, 2, 2), ("S4", 1, 2, 2), ("S4", 2, 2, 2)),
        id="1d-periodic-four-pixels",
    ),
    pytest.param(
        Data1D,
        (1, 1, 8),
        True,
        _first_missing,
        2,
        1,
        (),
        id="1d-periodic-four-pixels-mask-none",
    ),
    pytest.param(Data2D, (1, 1, 8, 8), True, None, 2, 2, (), id="2d-every-term"),
]


def _data(geometry: type[Data], shape: tuple[int, ...], pbc: bool, mask: Any) -> Data:
    field = np.random.default_rng(7).standard_normal(shape) + 0.3
    if mask is None:
        return geometry(field, pbc=pbc)
    missing = mask()
    return geometry(np.where(missing, np.nan, field), mask=missing, pbc=pbc)


def _operator(data: Data, J: int, L: int) -> STOperator:  # noqa: N803
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, M-COV and these terms
        return STOperator(
            data, J, L, standardize=False, compute_PS=False if data.ndim == 2 else None
        )


def _plan_of(data: Data, J: int, L: int) -> STPlanSingleDomain:  # noqa: N803
    plan = _operator(data, J, L).plan
    assert isinstance(plan, STPlanSingleDomain)
    return plan


@pytest.mark.parametrize("norm", ["none", "self"])
@pytest.mark.parametrize(("geometry", "shape", "pbc", "mask", "J", "L", "zero"), CASES)
def test_the_terms_left_out_and_the_others_equal_the_oracle(
    geometry: type[Data],
    shape: tuple[int, ...],
    pbc: bool,
    mask: Any,
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    zero: tuple[tuple[Any, ...], ...],
    norm: str,
) -> None:
    """The plan leaves out exactly ``zero``, and the oracle the same terms; they are NaN in the
    full grid, and every other coefficient equals the oracle's, raw and normalised."""
    data = _data(geometry, shape, pbc, mask)
    operator = _operator(data, J, L)
    plan = operator.plan
    assert isinstance(plan, STPlanSingleDomain)
    assert plan.zero_terms == zero
    found = cartesian.spec_zero_lowpass_pairs_cartesian(
        shape[2:], len(shape) - 2, J, L, pbc, data.mask
    )
    assert found - set(plan.one_pixel) == set(zero)
    stats = operator.apply(data, norm=norm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = cartesian.spec_apply(
            _numpy(data.array), len(shape) - 2, pbc, data.mask, J, L, norm=norm, standardize=False
        )
    rtol, atol = ROUNDING["float64"]
    for family in FAMILIES:
        got, want = _numpy(stats.full_grid(family)), np.asarray(expected[family])
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want), family)
        finite = ~np.isnan(want)
        scale = float(np.max(np.abs(want[finite]), initial=0.0))
        np.testing.assert_allclose(
            got[finite], want[finite], rtol=rtol, atol=atol * scale, err_msg=family
        )
    for _, *scales in zero:
        grid = _numpy(stats.full_grid("S3" if len(scales) == 2 else "S4"))
        assert np.isnan(grid[(slice(None),) * 3 + tuple(scales)]).all(), scales


@pytest.mark.parametrize(("geometry", "shape", "pbc", "mask", "J", "L", "zero"), CASES)
def test_the_two_checks_of_the_plan_agree(
    geometry: type[Data],
    shape: tuple[int, ...],
    pbc: bool,
    mask: Any,
    J: int,  # noqa: N803
    L: int,  # noqa: N803
    zero: tuple[tuple[Any, ...], ...],
) -> None:
    """The check by random maps and that by the static patterns find the same pairs, those of
    the plan with the windows of one pixel."""
    data = _data(geometry, shape, pbc, mask)
    plan = _plan_of(data, J, L)
    wavelets = plan.wavelets
    candidates = _candidates(data, plan)
    seeded = set(zero_lowpass_pairs_single_domain(wavelets, candidates)) - set(plan.one_pixel)
    static = set(zero_lowpass_pairs_static_single_domain(wavelets, candidates)) - set(
        plan.one_pixel
    )
    assert seeded == static == set(zero)


def _candidates(data: Data, plan: Any) -> dict[Any, Any]:
    """The weights of the means of the low-pass pairs and of S1[J], as the plan builds them."""
    J = plan.wavelets.J  # noqa: N806
    level = plan.wavelets.lowpass_level
    means: dict[Any, Any] = {
        ("S1", J): (((J,),), level),
        ("S3", J, J): (((J, J), (J,)), level),
        **{
            ("S4", j1, J, J): (tuple(dict.fromkeys(((j1, J), (J, J)))), level)
            for j1 in range(J + 1)
        },
    }
    return WaveletOperatorSingleDomain.from_parts(data, plan.wavelets).mean_weights(means)


def test_the_terms_left_out_have_a_warning_of_their_own() -> None:
    """One warning names the terms 0 whatever the data, and points at the line that builds the
    operator."""
    data = Data1D(np.random.default_rng(0).standard_normal((1, 1, 8)), pbc=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        STOperator(data, 2, 1)
    assert [str(w.message) for w in caught] == [
        "4 covariance(s) at the low-pass scale are 0 whatever the data: S3 (j2=2, j3=2); S4 "
        "(j1=0, j2=2, j3=2); S4 (j1=1, j2=2, j3=2); S4 (j1=2, j2=2, j3=2). They are not computed, "
        'and their coefficients are NaN (maths.md §1.15, "Terms that are 0 whatever the '
        'data"): the arm Φ U_J of their pair is constant over its window for every input. Use a '
        "smaller J or larger data: these terms come from the last level, J-1, when a periodic "
        "axis has only 4 pixels there, or when the missing values, the border crop or the edge of "
        "a partial sky leave it very few valid pixels."
    ]
    assert all(w.filename == __file__ for w in caught)


def test_two_checks_that_disagree_warn_of_an_internal_inconsistency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where the static patterns miss what the random maps find, the plan keeps the latter and
    warns with an ``InternalInconsistencyWarning``, an error in the tests but here."""
    monkeypatch.setattr(_plan, "zero_lowpass_pairs_static_single_domain", lambda *_: ())
    data = Data1D(np.random.default_rng(0).standard_normal((1, 1, 8)), pbc=True)
    with pytest.warns(
        InternalInconsistencyWarning,
        match=r"^an internal inconsistency of ESTEL: report it as a bug, with the shape of",
    ):
        plan = _plan_of(data, 2, 1)
    assert len(plan.zero_terms) == 4


@pytest.mark.slow
def test_the_three_checks_agree_on_random_small_configurations() -> None:
    """On 400 random small configurations, 1D and 2D, periodic and open, with and without
    missing values, J from 1 to 4: the plan's two checks (an inconsistency would be an error)
    and the oracle leave out the same terms, some of them.

    Slow: 400 operators built, and as many calls to the oracle, a few seconds."""
    rng = np.random.default_rng(1000)
    found = 0
    for _ in range(400):
        ndim = int(rng.choice([1, 1, 2]))
        J = int(rng.integers(1, 5 if ndim == 1 else 4))  # noqa: N806
        L = int(rng.integers(1, 3))  # noqa: N806
        shape = tuple(int(n) << (J - 1) for n in rng.integers(3, 9 if ndim == 1 else 6, ndim))
        pbc = bool(rng.integers(2))
        mask = rng.random(shape) < rng.uniform(0.0, 0.8)
        if mask.all():
            continue
        geometry = Data1D if ndim == 1 else Data2D
        data = geometry(np.zeros((1, 1, *shape)), mask=mask if mask.any() else None, pbc=pbc)
        try:
            plan = _plan_of(data, J, L)
        except ValueError:
            continue  # too small, or no coefficient of a whole family
        oracle = cartesian.spec_zero_lowpass_pairs_cartesian(
            shape, ndim, J, L, pbc, mask if mask.any() else None
        )
        assert set(plan.zero_terms) == oracle - set(plan.one_pixel), (shape, J, L, pbc)
        found += len(plan.zero_terms)
    assert found > 0
