"""STL parity fixtures and the comparison helpers of the parity tests (transfer document, Part II,
§14.2, §14.3).

STL's results enter the tests as fixtures: `.npz` files of `tests/parity/fixtures/`, produced in
the parity container by `make parity-fixtures` and recorded in `MANIFEST.json`. A parity test
loads one with `load_fixture`, which checks it against the manifest, and compares ESTEL with it
with `assert_parity`:

    expected = load_fixture("bump_steerable_kernel_2d")["kernel"]
    assert_parity(actual, expected, dtype)

The tensor-product fixtures (``scattering_tensor_prod``, ``statistics_tensor_prod``) store their
grids packed: ``full_grid(arrays, key)`` rebuilds STL's full grid, NaN outside its finite entries.

`tests/parity/fixtures/` is protected: only a maintainer regenerates it. A failing comparison is
reported in an issue, with the coefficients it names; never regenerate the fixture or loosen the
tolerance to make it pass.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

FIXTURES = Path(__file__).resolve().parent / "fixtures"
MANIFEST = "MANIFEST.json"
LF57 = frozenset({"S3", "S4", "vector"})
"""The families whose values LF57 changes on non-periodic 1D and 2D data (maths.md M-CROP): S3
and S4, their reductions, and the vectors, which hold them; mean, var, S1, S2, PS and the
references (var, sigma) are unchanged."""
Removed = frozenset[str | tuple[Any, ...]]
"""What a configuration no longer compares: families by their names, and single means by the
keys of the plan (``("S1", j)`` for the S1 and S2 mean of scale j), or ``("S2", j)`` for the S2 of
scale j alone, its S1 staying compared."""


def _s2(*scales: tuple[int, ...]) -> Removed:
    """The keys of the S2 of ``scales``, multi-indices of a tensor product, without their S1."""
    return frozenset(("S2", j) for j in scales)


def _lowpass(*J: int) -> Removed:  # noqa: N803 (maths.md notation)
    """LF6 on tensor products: the keys of the S1 and S2 means of every scale with the low-pass
    filter of some block, j_a = J_a, whose level changed from J_a to J_a - 1 (maths.md
    M-LOWPASS), for the blocks of J scales ``J``."""
    scales = itertools.product(*(range(n + 1) for n in J))
    return frozenset(("S1", j) for j in scales if any(a == n for a, n in zip(j, J, strict=True)))


def _s1(*scales: int) -> Removed:
    """The keys of the S1 and S2 means of ``scales``."""
    return frozenset(("S1", j) for j in scales)


def _masked_1d(J: int, *equal: tuple[Any, ...]) -> Removed:  # noqa: N803 (maths.md notation)
    """LF52 on masked 1D data, where τ goes from 0.5 to 0.33: the keys of every mean at the
    levels 1 … J - 1 of a plan fixture, but those of ``equal``, whose windows are STL's still."""
    keys: set[tuple[Any, ...]] = set()
    for j3 in range(1, J):
        keys.add(("S1", j3))
        for j2 in range(j3 + 1):
            keys |= {("S3", j2, j3), *(("S4", j1, j2, j3) for j1 in range(j2 + 1))}
    return frozenset(keys - set(equal))


VAR = frozenset({"var"})
"""LF33 on data whose mean is not zero: ``var`` is the variance, its reference ``var_ref`` too."""
COV = frozenset({"S2", "var"})
"""LF33 on open or masked data, raw statistics: var, and S2, a covariance there."""
COV_NORM = frozenset({"S1", "S2", "var"})
"""LF33 on open or masked data, normalised statistics: S1 and S2 are divided by the s2 reference,
the square root of S2 (sigma, ``s2_ref``), which changed."""
PS = frozenset({"PS"})
"""LF49 on 2D data: the spectrum bins each mode at its physical frequency, STL at a rounded one
(maths.md M-PS-FREQ); PS and its reference ``ps_ref`` go."""
COV_HEALPIX = frozenset({"S2", "S3", "S4", "var", "vector", "S1_norm"})
"""LF33 on HEALPix data, where every S2, S3 and S4 is corrected, full skies included. The fixture
holds raw and normalised statistics: ``"S1_norm"`` removes the normalised S1 alone (``store``,
``load`` and their reductions), the raw S1 staying compared."""
SINGLE = "default"
"""The configuration name of a fixture that holds one case (the syntheses)."""
REMOVED: dict[str, dict[str, Removed]] = {
    "scattering_2d": {
        **dict.fromkeys(("periodic", "cross_matrix"), VAR),
        "open": LF57 | COV,
        "masked_open": LF57 | COV | _s1(1, 2),
        "masked_periodic": COV | {"S3", "S4"} | _s1(1, 2),
        "standardized": LF57 | {"S2"} | _s1(2),
        "deep_open": LF57 | COV | _s1(2, 3),
    },
    "scattering_1d": {
        **dict.fromkeys(("periodic", "cross_matrix"), VAR),
        **dict.fromkeys(("open", "conjugate"), LF57 | COV),
        "masked_open": LF57 | COV | _s1(1, 2),
        "deep_open": LF57 | COV | _s1(1, 2, 3),
        "masked_periodic": COV | {"S3", "S4"} | _s1(1, 2, 3),
        "standardized": LF57 | {"S2"} | _s1(1, 2, 3),
    },
    "scattering_l2_2d": {"periodic": VAR, "open": LF57 | COV},
    "scattering_rect_2d": {"periodic": VAR, "masked_open": LF57 | COV | _s1(2)},
    "statistics_2d": {
        **dict.fromkeys(("periodic", "cross_matrix"), VAR),
        **dict.fromkeys(("masked_batch_mean", "deep_open"), LF57 | COV_NORM),
    },
    "statistics_1d": {
        **dict.fromkeys(("periodic", "cross_matrix"), VAR),
        **dict.fromkeys(("conjugate_batch_mean", "masked_open", "deep_open"), LF57 | COV_NORM),
    },
    "statistics_ps_2d": {
        **dict.fromkeys(
            ("periodic", "periodic_J2", "spectrum_options", "cross_matrix"),
            VAR | {"vector"} | PS,
        ),
        **dict.fromkeys(("open", "open_masked"), LF57 | COV_NORM | PS),
        "periodic_masked": COV_NORM | {"S3", "S4", "vector"} | PS,
    },
    "statistics_default_2d": {"seeded": LF57 | {"S1", "S2"} | PS, "turbulence": PS},
    "synthesis_2d": {SINGLE: frozenset({"loss", "field", "counts"})},
    "synthesis_ps_2d": {SINGLE: frozenset({"loss", "field", "counts"}) | PS},
    "statistics_healpix": {
        **dict.fromkeys(("full_8", "full_16_cross"), COV_HEALPIX),
        "nan_16": COV_HEALPIX | _s1(2),
    },
    "synthesis_healpix": {SINGLE: frozenset({"loss", "field", "counts"})},
    # At 32 pixels with J = 4 the level of scale 3 has 4: OP-13 reduced the border of its S1 and
    # S2 mean, M-CROP leaves it no pixel, so that mean alone is empty since LF57 (OP-3).
    "plan_2d": {
        "open": LF57 | {("S1", 3)},
        "masked_open": LF57,
        "deep_open": LF57,
        "masked_periodic": frozenset(
            {("S3", 0, 2), ("S4", 0, 0, 2), ("S4", 0, 1, 2), ("S4", 0, 2, 2)}
        ),
    },
    "plan_1d": {
        "open": LF57 | {("S1", 3)},
        "masked_open": LF57 | _s1(1, 2),
        "deep_open": LF57 | _s1(1, 2, 3),
        "masked_periodic": _masked_1d(3, ("S4", 0, 2, 2)),
        "deep_periodic": _masked_1d(4, ("S3", 0, 3), ("S4", 0, 0, 3), ("S4", 0, 2, 3)),
    },
    "empty_means_1d": {"deep_open": LF57},
    # Tensor products: S3 and S4 of every configuration with an open block; with J = 3 (G), the
    # S1 and S2 means of the 8 x 4 level of the 2D block too (scale 2 of block 0, every scale of
    # block 1, its low-pass scale 3 included), reduced by OP-13 and left empty by M-CROP (OP-3).
    # LF33 removes var everywhere but in A_standardized, and the S2 of the scales it corrects.
    "scattering_tensor_prod": {
        **dict.fromkeys(("A", "A_cross_matrix"), VAR | _lowpass(2, 2)),
        "A_standardized": _lowpass(2, 2),
        "F": VAR | _lowpass(2, 3),
        "single_2d": VAR | _lowpass(2),
        "B": VAR
        | {"S3", "S4"}
        | _s2(*((i, j) for i in range(3) for j in range(3) if i + j < 4))
        | _lowpass(2, 2),
        "C": VAR | _s2((2, 0)) | _lowpass(2, 1),
        "D": VAR
        | {"S3", "S4"}
        | _s2(*((i, 1, j) for i in range(3) for j in range(3) if i + j < 4))
        | _lowpass(2, 1, 2),
        "E": VAR | {"S3", "S4"} | _s2((0, 2), (1, 2)) | _lowpass(2, 2),
        "G": VAR
        | {"S3", "S4"}
        | {("S1", (2, j)) for j in range(4)}
        | _s2(*((i, j) for i in (0, 1, 3) for j in range(4) if i + j < 6))
        | _lowpass(3, 3),
        "one_d_one_d": VAR | {"S3", "S4"} | _s2((2, 0), (2, 1)) | _lowpass(2, 2),
        "single_1d": VAR | {"S3", "S4"} | _s2((0,), (1,)) | _lowpass(2),
    },
    # As C: the one scale LF33 corrects, with the S1 its S2 normalises; and LF6's.
    "statistics_tensor_prod": {SINGLE: VAR | {"vector"} | {("S1", (2, 0))} | _lowpass(2, 1)},
}
"""The comparisons with STL removed, by fixture, configuration and family: ESTEL changed these
values on purpose, so that STL no longer gives them. A pull request that changes values removes
the STL parity tests it breaks (``docs/register/decisions.md``, row "Versions" of 20 November
2026; ``docs/agents/value_changes.md``, §4), and names them.

**The rule** (decision of the maintainer, 14 December 2026): only the comparisons of the families
a change alters go; every family it leaves unchanged stays compared with STL, configuration by
configuration, so that no regression of those families waits for the regeneration of the
references. A test that compares family by family skips the families of its configuration here
(:func:`compares`); a test that compares only quantities mixing the families, a vector or the
denominators of a family that changed, skips what holds them. A family is named as the
statistics name it (``"S3"``, ``"S4"``, ``"vector"`` for the flat vectors); the reductions and the
denominators of a family carry its name. Where one mean of a family changes and its others do
not, the key of that mean in the plan (``("S1", 3)``) removes that mean alone, in the tests that
compare mean by mean.

LF57, the border crop of non-periodic 1D and 2D data: S3, S4 and the vectors (:data:`LF57`) of
the non-periodic configurations above, and the S1 and S2 mean of scale 3 of the open
configurations of the plan fixtures, which the crop leaves empty. LF57 on tensor products: S3 and
S4 of the configurations of ``scattering_tensor_prod`` with an open block, and the S1 and S2
means of G that the crop leaves empty, the multi-indices of their scales (decision of the
maintainer on PR #384); the other S1 and S2 coefficients of G, mean and var stay compared, and
every configuration whose blocks are all periodic (A, F, single_2d and the variants of A) or whose
crop is unchanged (C: one open 1D block of 8 pixels, J = 1) keeps every family.

LF33, the centred covariances of 1D and 2D data (maths.md M-COV): the data mean is removed first,
so ``var`` is the variance, STL's minus the squared mean, in every configuration whose data have
a nonzero mean (:data:`VAR`; the standardised ones keep it), with its reference ``var_ref``, and
the normalised ``var`` of the second field; mean and PS are unchanged. Where the plan cannot
prove a zero mean, open or masked data, S2, S3 and S4 are covariances (:data:`COV`, S3 and S4
beside LF57's), and the s2 reference (sigma, ``s2_ref``), which carries the name S2, changes with
S2, so the normalised S1 changes too (:data:`COV_NORM`). Masked 2D data change their raw S1 by
about 1e-9 relatively at some scales, beyond the float64 tolerance only: the 2D smoothing kernel
sums to 1.00000004 (OP-59), so removing the mean of masked 2D data is not exactly invisible to
S1. The keys ``("S1", j)`` of those scales remove these means alone, the other S1 means staying
compared. The flat vectors hold var: ``"vector"`` goes wherever one of the compared vectors
changes (the spectrum fixture), and stays elsewhere (the normalised vectors of the periodic
fixtures, whose var is 1). The losses of the 2D syntheses (``synthesis_2d``, ``synthesis_ps_2d``,
configuration :data:`SINGLE`) differ from STL's by their var term from the start, so their losses
(``"loss"``) and final fields (``"field"``) are removed, their iteration counts, operators and
references staying compared.

LF6 on 2D and 1D data adds the low-pass scale and changes no wavelet term: the families above stay
compared, at the scales of STL (:func:`wavelet_terms`, :func:`lowpass_in_vector`). The losses of
the 2D syntheses gain its terms: with the spectrum, L-BFGS no longer makes as many iterations and
evaluations as in STL (``"counts"`` of ``synthesis_ps_2d``); without it, it still did, until LF20.

LF33 on tensor products: ``var`` of every configuration of ``scattering_tensor_prod`` but the
standardised one, and the S2 of the scales the plan corrects, alone (the keys ``("S2", j)``):
without a mask, those where no block with a wavelet is periodic, the scale with the low-pass
filter in every block apart, whose S2 was centred already (OP-42). mean and every S1 stay
compared, and so do S3 and S4 where a block is periodic at J = 1 (C) or every block is (A, F,
single_2d). In ``statistics_tensor_prod``, the blocks of C, the normalised S1 and S2 of the one
scale corrected, its reference, var and the two flat vectors, which hold them. The synthesis loss
of ``gradient_tensor_prod`` holds var and that scale, so that its value and its gradient differ
from STL's as a whole: its test is removed.

LF6 on tensor products (maths.md M-LOWPASS, "Tensor products"): the low-pass filter of a block
is at the level J_a - 1, not J_a, so the S1 and S2 of every scale with the low-pass filter of
some block change: their means go, configuration by configuration (the keys of :func:`_lowpass`),
the reference ``s2_ref`` there with them. The wavelet entries of S1 to S4 stay compared, at the
scales of STL (:func:`wavelet_terms_tensor_prod`): S3 and S4 where LF57 and LF33 left them
compared (A and its variants, C, F, single_2d), and the S1 and S2 of the wavelet scales; the
low-pass entries that S3 and S4 gain, and the scale that F's block of 12 pixels gains (OP-34
removed), have no counterpart in STL.

LF33 on HEALPix data, whose plan proves no mean zero: ``var``, S2, S3 and S4 of every configuration
of ``statistics_healpix`` compared with STL, full skies without a mask included, with the references
(``var_ref``, ``s2_ref``), and what they normalise or hold: the normalised S1, the reductions and
the vectors (:data:`COV_HEALPIX`). ``mean`` and the raw S1 stay compared, and so do the operators,
the masks and the tables of ``operators_healpix``, and the raw S1 to S4 of the oracle of 1.0.0
(``tests/spec/test_healpix.py``). The loss and the final field of
``synthesis_healpix`` are removed as those of the 2D syntheses, its iteration counts and settings
staying compared.

LF49 on 2D data (maths.md M-PS-FREQ): the spectrum of every configuration that has one,
``statistics_ps_2d`` and ``statistics_default_2d``, with its reference ``ps_ref`` (:data:`PS`),
and that reference in ``synthesis_ps_2d``. The flat vectors of ``turbulence`` are compared, by the
oracle's tests alone since LF32 (below), without their spectrum, which comes last
(:func:`without_spectrum`). Of ``spectrum_2d``, which holds the spectrum operator alone,
the spectra, the windows, their normalisations and the radial index of each mode go; the estimator
chosen, J, J_min, the number of bins, the band, the centres and the borders stay compared
(``tests/parity/test_spectrum.py``). The oracle of 1.0.0, ``spec_spectra_2d``, stays compared with
all of them (``tests/spec/test_spectra.py``).

LF6 on HEALPix data adds the low-pass scale, which STL does not compute there, and changes no
wavelet term: ``mean`` and the raw S1 stay compared, at the scales of STL (:func:`wavelet_terms`).
The loss of ``synthesis_healpix`` gains the low-pass terms, and L-BFGS no longer makes as many
iterations as in STL (19 against 20, with the same 25 evaluations): its ``"counts"`` go, its
settings staying compared.

LF20, the canonical set of 1D and 2D data (maths.md M-CANON): no coefficient changes, so every
family stays compared with STL through its full grid, which rebuilds the entries left out. The
flat vectors of the statistics that are not reduced are no longer STL's flattening: they hold the
canonical set, and both parts of the cross-channel S1 and S2. Their comparisons are removed in
every configuration of ``statistics_1d``, ``statistics_2d``, ``statistics_default_2d`` and
``statistics_ps_2d``, in the tests themselves and not above, where ``"vector"`` also names the
vectors of reduced statistics (``vector_reduced``), compared until LF32 (below):
``vector`` of ``statistics_1d`` and ``statistics_2d``; ``vector``, ``vector_real``,
``vector_batch_mean`` and ``load_vector`` of ``statistics_default_2d`` and ``statistics_ps_2d``.
The oracle checks these vectors (``tests/spec/test_statistics.py``, ``tests/spec/test_flatten.py``).
The losses of the 2D syntheses, already removed, change again: each group of equal coefficients
counts once. Without the spectrum, L-BFGS then no longer makes as many iterations and evaluations as
in STL (with LF59's loss too: 18 and 25, where STL makes 20 and 25): the ``"counts"`` of
``synthesis_2d`` go, its settings staying compared.

LF20 on tensor products: likewise, no coefficient changes, and the flat vector holds the canonical
set, which keeps one of two conjugate orientations at the scales whose wavelets are all in 1D
blocks with L = 2. The comparison of the vector of the loss with ``vector_complex`` of
``statistics_tensor_prod`` is removed (``tests/statistics/test_tensor_prod.py``); the oracle's
``spec_flatten`` is still compared with it and with ``vector_real``
(``tests/spec/test_tensor_prod.py``).

LF20 on HEALPix data removes no comparison: LF33 had removed those of the vectors and of the
losses.

LF28, the ε of the cross S1 relative to each map (maths.md M-S1-EPS), changes the cross-channel
S1, c1 ≠ c2, of every configuration that has a cross pair, in every geometry, by 10⁻⁸ to 10⁻⁷ of
its value on these fields: beyond the float64 tolerance, below the float32 one. It has no key
here, since it does not depend on the configuration: every float64 test that compares an S1 grid
with STL's, raw, normalised or reduced, leaves the values of its cross-channel entries out on both
sides (:func:`without_cross_s1`), and every float64 test that compares a flat vector drops them
from both vectors (:func:`cross_s1_in_vector`). The float32 comparisons keep them. The auto S1 of
every channel, and every other family, stay compared as before.

LF32, the reductions consistent with the conjugation of the orientations across π (maths.md
M-RED-CONJUGATION), changes the reduced statistics alone, in every configuration and whatever the
family, so it has no key here: :func:`still_reduced_as_stl` says what stays compared, in the tests
of the reductions (``test_statistics.py``, ``test_statistics_default_2d.py``). Removed: on 2D data,
the imaginary parts of ``iso`` and of ``iso`` then ``scale_ft``, and the chains with
``angular_ft`` whole; on 1D data with L = 2 (``statistics_1d``, ``conjugate_batch_mean`` and
``cross_matrix``), every chain; the vectors of the reduced statistics (``vector_reduced``), which
are their canonical set, everywhere. Kept: the real parts of the first two on 2D data, and every
chain on 1D data with L = 1. The oracle of 1.0.0 (``spec_iso``, ``spec_angular_fourier``,
``spec_flatten``) stays compared with STL's reductions and vectors
(``tests/spec/test_cartesian.py``, ``test_healpix.py``).

LF52, the masks through linear downsamplings (maths.md M-DOWN-MASK-LINEAR), on 1D, 2D and HEALPix
data with missing values: the S1 means of the scales whose level is reached by two downsamplings or
more in 2D and on HEALPix data, by one or more in 1D, where τ goes from 0.5 to 0.33 too
(:func:`_s1`), and the windows of the
plan fixtures that change with them (:func:`_masked_1d`); S2 to S4 of these configurations were
removed by LF57 and LF33. Each key was found by comparing scale by scale, so that a mean that
stays STL's stays compared. The masks themselves are compared with STL's where the two rules are
the same, and at every level through the blocks of tensor products, which keep STL's rule
(``tests/parity/test_masks.py``); on HEALPix data, those of one decimation
(``tests/parity/test_operator_healpix.py``)."""


def compares(case: str, config: str, what: str | tuple[Any, ...]) -> bool:
    """Whether the parity tests still compare ``what``, a family or the key of a mean, of
    ``config`` of the fixture ``case`` with STL: not removed in :data:`REMOVED`."""
    return what not in REMOVED.get(case, {}).get(config, frozenset())


def without_removed_means(grid: NDArray[Any], case: str, config: str) -> NDArray[Any]:
    """STL's full grid of S1 or S2 of ``config`` of the fixture ``case``, ``(Nb, Nc, Nc, *scales,
    *orientations)``, or that of its reference ``s2_ref``, with NaN at the means removed in
    :data:`REMOVED` (the keys ``("S1", j)``, j a scale, or a multi-index on a tensor product), so
    that a full-grid comparison checks the other means and that ESTEL's are NaN there. Applied to
    ESTEL's grid too, it leaves out of the comparison the means that changed without becoming
    empty (LF33). A key of a scale outside the grid (the low-pass scale in a grid of STL's
    ``lowpass=None``) is skipped."""
    return _without(grid, case, config, "S1")


def without_changed_s2(grid: NDArray[Any], case: str, config: str) -> NDArray[Any]:
    """The full grid of S2 of ``config`` of the fixture ``case``, ESTEL's or STL's, with NaN at
    the scales whose S2 alone changed (the keys ``("S2", j)`` of :data:`REMOVED`; LF33 on tensor
    products), as :func:`without_removed_means`. Applied to both grids, it leaves these S2 out of
    the comparison, the others, and the S1 of every scale, staying compared."""
    return _without(grid, case, config, "S2")


def _without(grid: NDArray[Any], case: str, config: str, name: str) -> NDArray[Any]:
    """``grid`` with NaN at the scales of the keys ``(name, j)`` of ``config`` in
    :data:`REMOVED`."""
    out = np.array(grid, copy=True)
    for key in REMOVED.get(case, {}).get(config, frozenset()):
        if not (isinstance(key, tuple) and key[0] == name):
            continue
        scale = key[1] if isinstance(key[1], tuple) else (key[1],)
        # The last axes: one scale per block, then one orientation per block.
        first = out.ndim - 2 * len(scale)
        if all(j < n for j, n in zip(scale, out.shape[first:], strict=False)):
            out[(slice(None),) * first + scale] = np.nan
    return out


SCALE_AXES = {"S1": (3,), "S2": (3,), "S3": (3, 4), "S4": (3, 4, 5)}
"""The scale axes of each full grid, ``(Nb, Nc, Nc, *scales, *orientations)``; after
``scale_cosine``, the axes ``k``, ``a`` and ``b``."""


SIGMA_AXES = (2,)
"""The scale axis of the reference ``s2_ref``, ``(Nr, Nc, J, L)``: ``family="sigma"`` of
:func:`wavelet_terms`."""


def wavelet_terms(
    grid: Any, expected: NDArray[Any], family: str, axes: tuple[int, ...] | None = None
) -> NDArray[Any]:
    """ESTEL's full grid ``grid`` of the family ``family`` of 1D or 2D statistics, raw,
    normalised or reduced, or that of its reference ``s2_ref`` (``family="sigma"``), without the
    low-pass scale J that STL does not compute (maths.md M-LOWPASS; LF6), to be compared with
    STL's grid ``expected``. The terms with a filter at J are the last entry of every scale axis
    of the family (:data:`SCALE_AXES`, :data:`SIGMA_AXES`, or ``axes`` for a grid of another
    layout, the oracle's), after the reductions too: each scale axis is that of STL, or holds one
    entry more, which is left out; every other axis is that of STL, so that a grown orientation
    axis fails here. Nothing of STL's grid is left out."""
    found = np.asarray(grid)
    if axes is None:
        axes = SIGMA_AXES if family == "sigma" else SCALE_AXES[family]
    more = np.subtract(found.shape, expected.shape)
    grown = np.flatnonzero(more)
    if grown.size == 0 or set(more[grown]) != {1} or not set(grown.tolist()) <= set(axes):
        raise AssertionError(
            f"{family}: shape {found.shape} is not STL's {expected.shape} with one more entry, "
            f"the low-pass scale, on some of its scale axes {axes} only (maths.md M-LOWPASS)."
        )
    return found[tuple(slice(n) for n in expected.shape)]


def wavelet_terms_tensor_prod(grid: Any, expected: NDArray[Any], first: int = 3) -> NDArray[Any]:
    """ESTEL's full grid ``grid`` of a family of a tensor product, or its reference ``s2_ref``
    (``first=2``), at the scales of STL's grid ``expected`` (maths.md M-LOWPASS; LF6): the axes
    from ``first`` on are the scale axes, then as many orientation axes; each scale axis is
    STL's or one entry longer, the low-pass scale of a block that STL's family does not hold, at
    its end, which is left out; every other axis is STL's. Nothing of STL's grid is left out."""
    found = np.asarray(grid)
    n_scales = (found.ndim - first) // 2
    more = np.subtract(found.shape, np.shape(expected))
    grown = set(np.flatnonzero(more).tolist())
    if not grown <= set(range(first, first + n_scales)) or not set(more.tolist()) <= {0, 1}:
        raise AssertionError(
            f"shape {found.shape} is not STL's {np.shape(expected)} with at most one more "
            f"entry, the low-pass scale of a block, on its scale axes (maths.md M-LOWPASS)."
        )
    return found[tuple(slice(n) for n in np.shape(expected))]


def lowpass_in_vector(
    grids: Mapping[str, Any], families: Sequence[str], flatten_complex: bool = True
) -> NDArray[np.bool_]:
    """Which coefficients of the flat vector of 1D or 2D statistics have a filter at the low-pass
    scale J: those STL's vector does not hold (maths.md M-LOWPASS, M-FLAT; LF6). ``grids`` holds
    the full grid of each of ``families``, in the order of the vector; with ``flatten_complex``,
    the real form, S3 and S4 have two entries per coefficient. The vector without them,
    ``spec_flatten(mask_st=~found)``, is compared with STL's whole."""
    found = []
    for family in families:
        grid = np.asarray(grids[family])
        at_lowpass = np.zeros(grid.shape, dtype=bool)
        for axis in SCALE_AXES.get(family, ()):
            last = np.arange(grid.shape[axis]) == grid.shape[axis] - 1
            at_lowpass |= last.reshape(-1, *(1,) * (grid.ndim - 1 - axis))
        kept = at_lowpass[~np.isnan(grid)]
        found.append(np.repeat(kept, 2) if flatten_complex and family in ("S3", "S4") else kept)
    return np.concatenate(found)


def still_reduced_as_stl(chain: str, ndim: int, L: int) -> str | None:  # noqa: N803
    """What a chain of reductions of the Cartesian fixtures (``iso``, ``angular``, ``iso_angular``,
    ``iso_scale``, ``iso_angular_scale``) still shares with STL since LF32 (maths.md
    M-RED-CONJUGATION): ``"whole"``, the coefficients, on 1D data with L = 1; ``"real"``, their real
    parts, for the chains without ``angular`` on 2D data; ``None``, nothing."""
    if ndim == 1:
        return "whole" if L == 1 else None
    return "real" if chain in ("iso", "iso_scale") else None


def _cross_channels(grid: NDArray[Any]) -> NDArray[np.bool_]:
    """The cross-channel entries, c1 ≠ c2, of a full grid ``(Nb, Nc, Nc, …)``."""
    found = np.zeros(grid.shape, dtype=bool)
    found[:, ~np.eye(grid.shape[1], dtype=bool)] = True
    return found


def without_cross_s1(grid: Any, dtype: str = "float64") -> NDArray[Any]:
    """A full grid of S1, ``(Nb, Nc, Nc, …)``, raw, normalised or reduced, ESTEL's or STL's, with
    0 at every cross-channel entry, c1 ≠ c2, that exists: the cross S1, whose ε is relative to
    each map since LF28 (maths.md M-S1-EPS), no longer STL's constant 10⁻⁸, in every configuration
    and geometry. Applied to both grids, it leaves the values of the cross S1 out of the
    comparison with STL; its NaN stay, so that ESTEL's cross terms are still those of STL, and
    the auto S1 of every channel stays compared. In float32 the grid is returned as it is: the
    change, 2·10⁻⁷ of the largest coefficient at most, is below that tolerance, and the cross S1
    stays compared with STL there."""
    out = np.array(grid, copy=True)
    if dtype == "float64":
        out[_cross_channels(out) & ~np.isnan(out)] = 0.0
    return out


def cross_s1_in_vector(
    grids: Mapping[str, Any], families: Sequence[str], flatten_complex: bool = True
) -> NDArray[np.bool_]:
    """Which coefficients of a flat vector are cross-channel S1, which LF28 changed (maths.md
    M-S1-EPS): as :func:`lowpass_in_vector`, from the full grid of each of ``families``, in the
    order of the vector. A vector of the form of M-FLAT, the oracle's since LF32, is compared with
    STL's without them, on both sides: the oracle's as ``spec_flatten(mask_st=~(lowpass | cross))``,
    STL's, which has no low-pass term, as ``expected[..., ~cross[~lowpass]]``."""
    found = []
    for family in families:
        grid = np.asarray(grids[family])
        cross = _cross_channels(grid) if family == "S1" else np.zeros(grid.shape, dtype=bool)
        kept = cross[~np.isnan(grid)]
        found.append(np.repeat(kept, 2) if flatten_complex and family in ("S3", "S4") else kept)
    return np.concatenate(found)


def without_spectrum(vector: NDArray[Any], grids: Mapping[str, Any]) -> NDArray[Any]:
    """The flat vector ``vector`` of the statistics of one map, ESTEL's or STL's, without its
    spectrum, whose finite entries come last, one number each in the real form as in the complex one
    (maths.md M-FLAT); ``grids["PS"]`` is the full grid of the spectrum, ``(1, Nc, Nc, n_b)``."""
    grid = np.asarray(grids["PS"])
    assert grid.shape[0] == 1, "one map: with several, the spectra are not the end of the array"
    return vector[: -int(np.isfinite(grid).sum())]


def kept(case: str, config: str) -> bool:
    """Whether every family of ``config`` of the fixture ``case`` is still compared with STL: no
    family of it in :data:`REMOVED`."""
    return not REMOVED.get(case, {}).get(config)


# Transfer document, Part II, §14.3: both libraries run in float64 for parity; float32 is a
# secondary check.
PARITY_RTOL = {"float64": 1e-10, "float32": 1e-5}
# Transfer document, Part II, §14.3: an absolute tolerance too, atol = PARITY_ATOL_RATIO x rtol x
# max|expected| over the compared array (1e-11 in float64, 1e-6 in float32 for max|expected| = 1),
# so that values zero in theory (imaginary parts of real quantities, subtracted means) do not fail
# on rounding.
PARITY_ATOL_RATIO = 0.1
# The STL-Dev commit of each branch (reference, Appendix B.1), as the parity container pins them.
STL_COMMITS = {
    "master": "8eaf7691d55f3c3441cde9b95f1f80eb17aa8014",
    "2D+1D": "8f51143c5f8ebc259328830f246894d7031acae5",
    "HealpixUpdate": "90eb1a954e71abb7af621b10e70b0456e8a86b4e",
}
FIXTURE_DTYPES = ("float64", "complex128")
# The layout of a packed grid (tensor-product fixtures, issue #127): ``<key>_shape`` (int64) and
# ``<key>_mask`` (uint8, the finite positions packed with np.packbits). Read with ``full_grid``.
LAYOUT_DTYPES = ("int64", "uint8")
_REPORT = (
    "Do not regenerate the fixture or loosen the tolerance: report the coefficients above in an "
    "issue (transfer document, Part II, §14.3)."
)


def read_manifest(directory: Path = FIXTURES) -> dict[str, dict[str, Any]]:
    """The entries of ``directory/MANIFEST.json``, keyed by fixture file name."""
    path = directory / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist: a maintainer produces the fixtures with make "
            "parity-fixtures (tools/stl_parity/README.md)."
        )
    manifest: dict[str, dict[str, Any]] = json.loads(path.read_text())
    return manifest


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_fixture(case: str, directory: Path = FIXTURES) -> dict[str, NDArray[Any]]:
    """The arrays of fixture ``case``, after checking its file against the manifest."""
    name = f"{case}.npz"
    entry = read_manifest(directory).get(name)
    if entry is None:
        raise KeyError(
            f"no fixture {name} in {directory / MANIFEST}: write the case in "
            "tools/stl_parity/cases/ and ask a maintainer for its fixture in your PR (transfer "
            "document, Part II, §14.2)."
        )
    path = directory / name
    if sha256(path) != entry["sha256"]:
        raise ValueError(
            f"{path} does not match the checksum of {MANIFEST}: the file was changed outside "
            "make parity-fixtures. Restore it from main; only a maintainer regenerates fixtures."
        )
    with np.load(path, allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}


def parity_atol(
    expected: NDArray[Any], dtype: str = "float64", scale: float | None = None
) -> float:
    """The absolute tolerance of transfer document, Part II, §14.3 for ``expected``: 0.1 x rtol x
    its largest finite modulus, or 0.1 x rtol x ``scale`` when a scale is given.

    ``scale`` is the natural scale of a quantity whose theoretical value may be zero, where the
    largest value of the array is itself rounding: for ``mean``, the standard deviation of the
    data, sqrt(max(var)) (transfer document, Part II, §14.3).

    ``rtol`` is the value of transfer document, Part II, §14.3 for ``dtype``. NaN and infinite
    values are left out of the maximum, so that they do not make every difference pass.
    """
    if dtype not in PARITY_RTOL:
        raise ValueError(f"dtype={dtype!r}: pass one of {sorted(PARITY_RTOL)}.")
    if scale is not None:
        if not (np.isfinite(scale) and scale >= 0):
            raise ValueError(f"scale={scale!r}: pass a finite scale >= 0, or None.")
        return PARITY_ATOL_RATIO * PARITY_RTOL[dtype] * float(scale)
    magnitude = np.abs(expected[np.isfinite(expected)])
    if not magnitude.size:
        return 0.0
    return PARITY_ATOL_RATIO * PARITY_RTOL[dtype] * float(magnitude.max())


def assert_parity(
    actual: Any, expected: NDArray[Any], dtype: str = "float64", scale: float | None = None
) -> None:
    """Assert that ``actual`` equals the STL fixture ``expected`` within the parity tolerances.

    Same shape; NaN at exactly the same positions; elsewhere, element by element (complex moduli
    for complex arrays), ``|actual - expected| <= atol + rtol * |expected|``, with ``rtol`` the
    value of transfer document, Part II, §14.3 for the ``dtype`` ESTEL computed in (1e-10 in
    float64, 1e-5 in float32) and ``atol = 0.1 * rtol * max|expected|`` over the finite values of
    ``expected``, or ``0.1 * rtol * scale`` when ``scale`` is given (transfer document, Part II,
    §14.3; ``parity_atol``).
    """
    if dtype not in PARITY_RTOL:
        raise ValueError(f"dtype={dtype!r}: pass one of {sorted(PARITY_RTOL)}.")
    rtol = PARITY_RTOL[dtype]
    actual = np.asarray(actual)
    if actual.shape != expected.shape:
        raise AssertionError(
            f"shape {actual.shape} differs from STL's {expected.shape}: in step 1, ESTEL stores "
            "results in STL's full-grid shapes (transfer document, Part II, §12.7)."
        )
    nan_actual, nan_expected = np.isnan(actual), np.isnan(expected)
    if not np.array_equal(nan_actual, nan_expected):
        positions = np.argwhere(nan_actual != nan_expected)
        raise AssertionError(
            f"NaN positions differ from STL's at {len(positions)} indices, first "
            f"{[tuple(int(i) for i in p) for p in positions[:5]]}: they must match exactly "
            f"(transfer document, Part II, §14.3). {_REPORT}"
        )
    atol = parity_atol(expected, dtype, scale)
    valid = ~nan_expected
    got, want = actual[valid], expected[valid]
    with np.errstate(invalid="ignore"):
        error = np.abs(got.astype(np.complex128) - want)
    allowed = atol + rtol * np.abs(want)
    # An infinite value passes only when it is equal: its error is not finite.
    failing = ~((got == want) | (np.isfinite(error) & (error <= allowed)))
    if failing.any():
        with np.errstate(divide="ignore", invalid="ignore"):
            excess = np.where(allowed > 0, error / allowed, np.inf)[failing]
        worst = int(np.argmax(excess))
        index = tuple(int(i) for i in np.argwhere(valid)[failing][worst])
        raise AssertionError(
            f"{int(failing.sum())} of {int(valid.sum())} coefficients differ from STL beyond "
            f"atol {atol:.3g} + rtol {rtol:g} x |STL| ({dtype}). Worst at {index}: ESTEL "
            f"{actual[index]!r}, STL {expected[index]!r}, difference {error[failing][worst]:.3g}, "
            f"allowed {allowed[failing][worst]:.3g}. {_REPORT}"
        )


def full_grid(arrays: dict[str, NDArray[Any]], key: str) -> NDArray[Any]:
    """The full grid ``key`` of a fixture that stores it packed, NaN outside its finite entries.

    A packed grid is three arrays (issue #127): ``key``, the finite entries in the row-major
    order of the grid; ``key_shape``, the shape of the grid; ``key_mask``, its finite positions,
    flattened in row-major order and packed with ``np.packbits``.
    """
    try:
        values, shape, packed = arrays[key], arrays[f"{key}_shape"], arrays[f"{key}_mask"]
    except KeyError as missing:
        raise KeyError(
            f"{key} is not a packed grid of this fixture: it needs {key}, {key}_shape and "
            f"{key}_mask ({missing} is missing). Read an unpacked array directly."
        ) from None
    grid_shape = tuple(int(n) for n in shape)
    size = int(np.prod(grid_shape, dtype=np.int64))
    if packed.size != (size + 7) // 8 or np.unpackbits(packed)[size:].any():
        raise ValueError(
            f"{key}_mask holds {packed.size} bytes, not the {(size + 7) // 8} of a grid of shape "
            f"{grid_shape} with zero padding bits: the fixture is malformed; regenerate it with "
            "make parity-fixtures."
        )
    finite = np.unpackbits(packed, count=size).astype(bool).reshape(grid_shape)
    if int(finite.sum()) != values.size:
        raise ValueError(
            f"{key} holds {values.size} entries but {key}_mask marks {int(finite.sum())} finite "
            "positions: the fixture is malformed; regenerate it with make parity-fixtures."
        )
    grid = np.full(grid_shape, np.nan, dtype=values.dtype)
    grid[finite] = values
    return grid
