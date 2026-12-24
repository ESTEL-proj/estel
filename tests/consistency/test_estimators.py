"""Consistency of the estimators (reference, §5.1; task T2.16, issue #98, second start; LF57, issue
#158; LF52; maths.md M-CROP, M-MASK, M-DOWN-MASK-LINEAR, M-MEAN, OP-13, OP-61).

The statistics of one stationary process, estimated in three ways on the same periodic fields,
must agree within their statistical error:

- **periodic**: the whole field, ``pbc=True``, no mask: the reference;
- **non-periodic**: the same field read with ``pbc=False``, no mask: the same pixels, the
  borders cropped (M-CROP since LF57);
- **masked**: the same field with holes, ``pbc=True``: a fixed, seeded mask of five square holes
  of different sizes, 10.1 % of the pixels (M-MASK, M-DOWN-MASK-LINEAR); and, at N = 128, with
  the other masks of LF52's study, whose coarse pixels are often partly missing: strips 1 to 3
  pixels wide, and 20 % and 2 % of scattered pixels.

**The process** is drawn by FFT, so it is periodic by construction: y = exp(g / 2), with g a
Gaussian field of unit variance and of spectrum 1 / (k0² + k²), k0 = 1/64 cycle per pixel; the
field is (y - E y) / std(y), with the moments of the log-normal law, so its mean is zero and its
variance one over the draws, not in each draw. The spectrum is a power law above k0, so every
scale has content, and the exponential makes S3 and S4 differ from zero.

**The criterion.** Over K seeded draws and for each coefficient, real and imaginary part apart,
z is the mean over the draws of the difference between an estimate and the periodic one, divided
by the standard error of that difference: the estimates are paired, field by field. The test
asserts |z| ≤ 6.1 for every compared coefficient: none is exempt since LF57 (see *OP-61*). A
part that is zero in every draw of both estimates (the imaginary parts of the auto S1 and S2) is
not compared, nor are ``mean`` and ``var`` of the non-periodic estimate, which have no border
and equal the periodic ones.

**The rule of the compared coefficients**, revisited by LF57 (issue #158, finding 5 of the
study) and by LF33 (the maintainer's decision of 15 December 2026): a coefficient of the masked
estimate is compared when its mean keeps at least a quarter of the pixels of its level; of the
non-periodic estimate, an S1 when its mean keeps a pixel, and a covariance S2, S3 or S4 when it
keeps a quarter. The pixels are those left by the border crop (M-CROP) and by the masks
(M-MASK), counted by the plan, over the (N / 2^j)² pixels of the level of the mean; the means
with no pixel (OP-3) are left out. Until LF57 both estimates took the quarter, which kept the
means whose border OP-13 had reduced out of the comparison but at N = 64, where they made the
positive control. The crop of M-CROP bounds the share of the padding in every pixel it keeps, so
that a non-periodic mean over a few pixels is unbiased; LF57 compared them all. Since LF33 the
non-periodic S2, S3 and S4 are covariances, C = G - m m' (maths.md M-COV), biased by a factor of
order 1 - 1/N_eff over a window of N_eff independent samples, not corrected, while the periodic
estimate takes no correction: over 2 x 2 pixels the gap reached 18 standard errors at N = 64.
They take the quarter again; S1, never corrected, keeps LF57's rule. The masks are not LF57's,
and the masked estimate keeps its rule.

**Sizes and draws** (J = 5, L = 4, raw statistics, ``norm="none"``; sized on the issue before the
test was written): N = 64 with 512 draws, where OP-61's gap was; N = 128 and N = 256 with 64
draws each. The test compares 21 392 real numbers since LF52: 2 826 at N = 64, 10 420 at N = 128,
4 538 of them under the three other masks, and 8 146 at N = 256, the last two with those of the
low-pass scale (1 028 and 480). Before LF52, with the five holes alone, it compared 16 358.

**The low-pass scale** (LF6; LF60, "Done when") is compared where J is at most the default J of
the size, so where the level J - 1 has at least 8 pixels per axis (the maintainer's decision of 17
December 2026): at N = 128 and N = 256, not at N = 64, where J = 5 is one more than the default.
The rule of the quarter and the threshold are those of the wavelet terms. At the two sizes every
term is within it: largest |z| 5.00 non-periodic and 5.12 masked.

**The masks since LF52** (M-DOWN-MASK-LINEAR; seed 0, 24 December 2026): the largest masked |z|, at
the wavelet scales and at the low-pass scale, is 3.30 and 5.78 at N = 128 and 3.75 and 4.55 at
N = 256 with the five holes; at N = 128, 2.99 and 4.28 with the strips, 3.74 and 2.72 with 20 % of
scattered pixels, 5.04 and 2.57 with 2 %. The masked values quoted elsewhere in this docstring were
measured before LF52.

At N = 64 the 4 x 4 level leaves 2 x 2 pixels, the quarter exactly, to most of its covariances.
Measured there, 150 of its 180 terms were beyond the threshold: non-periodic, S1 was 7 % below the
periodic estimate, S2 14 %, S3 and S4 42 to 57 %; masked, S3 and S4 19 to 32 %. The reason is the
bias of a covariance over a few correlated pixels (M-COV, "Bias"), and of S1, whose map is centred
over the same window; LF60 leaves it open ("To decide", "The coarsest arms at the default J").

The two other sizes do not show that this bias is gone there. LF60 measured the S4 of the
coarsest arm, j1 = j2 = J - 1, about 30 % low at N = 128 with J = 5, with 2 048 draws: 64 draws do
not see it at this threshold.

**The threshold** comes from Student's law. With K draws, z follows Student's law with K - 1 degrees
of freedom, not the Gaussian one. The test held 16 358 real numbers to the threshold until LF52, and
the smallest number of draws is 64, so 63 degrees of freedom. For a family-wise risk of 1e-3
(Bonferroni), each comparison may be beyond the threshold with probability 1e-3 / 16 358 = 6.1e-8,
both tails together, which Student's law with 63 degrees of freedom gives at |z| = 6.14; the
threshold was set at 6.1 for the 14 830 comparisons of 1.0.0 (6.12 then), and stays: at 6.1 the
probability is 7.17e-8 for one comparison with 64 draws and 2.10e-9 with the 512 draws of N = 64
(1.1e-9 for a Gaussian value), so the risk of the whole test was 13 532 x 7.17e-8 + 2 826 x 2.10e-9
= 9.76e-4, within 1e-3. Since LF52 it is 18 566 x 7.17e-8 + 2 826 x 2.10e-9 = 1.34e-3, 1.01e-3
without the three other masks: the seed is fixed, so the test is not run at that risk again, and the
threshold is not raised.

**The number of draws** at N = 128 and N = 256 is 64, the smallest of 16, 32 and 64 that keeps
that risk: at 6.1 one comparison is beyond the threshold with probability 2.0e-5 with 16 draws
and 9.2e-7 with 32, so 0.28 and 0.013 false alarms expected on the 13 828 comparisons of these
two sizes in 1.0.0, against 9.9e-4 with 64. Measured on seeds 0 to 5 at these two sizes, with the
crop of 1.0.0, the largest |z| was 7.01 with 16 draws (three runs of 12 beyond 6.1), 4.96 with
32 and 5.06 with 64. The seed, 0, was fixed before its result was seen; with the crop of M-CROP,
seeds 1 to 5 pass as well, with largest |z| 3.95, 4.33, 4.35, 4.05 and 3.71 over the three
sizes.

**OP-61**, the positive control until LF57: at N = 64 with J = 5 the level of scale 4 has 4 x 4
pixels. With the crop of 1.0.0 (M-BORDER) the border of the non-periodic means, too large for
it, was reduced to 1 pixel (OP-13); the non-periodic S2 was 18.8 to 24.7 % below the periodic one
according to the orientation (z from -7.5 to -11.5), S1 10.2 to 13.7 % below (z from -7.4 to
-12.1), and 446 of the 2 064 real numbers of S3 and S4 at that scale were beyond 6.1, as in
STL (``master``, parity container, to 5e-16 of the largest coefficient). With the crop of
M-CROP every pixel of that level takes at least 27.5 % of its value from the padding (issue
#158): these means keep no pixel, and are empty, NaN, not computed (OP-3). The test asserts it,
and that every compared coefficient of N = 64 is within the threshold: the gap is gone. Of the
coarsest means that keep pixels, on the 8 x 8 level of scale 3, the test asserts that S1, over
4 x 4 pixels, is compared, and that the covariances S3 and S4 over 2 x 2 pixels are left out
since LF33 (above).

**Measured** (seed 0, since LF33, at the wavelet scales; for each family the largest |z| and the
mean of z², about 1 if the standard errors are right, with the number of compared real numbers):

=======  ====  ==================  ==================
size     fam.  non-periodic        masked
=======  ====  ==================  ==================
N = 64   mean  equal               0.14, 0.02 (1)
N = 64   var   equal               1.16, 1.35 (1)
N = 64   S1    2.51, 1.28 (16)     1.23, 0.64 (12)
N = 64   S2    2.86, 1.94 (16)     1.06, 0.62 (12)
N = 64   S3    3.87, 1.17 (256)    2.60, 1.25 (160)
N = 64   S4    5.04, 1.39 (1536)   2.92, 1.03 (816)
N = 128  mean  equal               0.49, 0.24 (1)
N = 128  var   equal               0.97, 0.94 (1)
N = 128  S1    1.89, 1.01 (20)     0.72, 0.20 (16)
N = 128  S2    2.08, 1.15 (20)     1.19, 0.40 (16)
N = 128  S3    2.92, 1.08 (416)    2.79, 0.87 (224)
N = 128  S4    3.53, 1.02 (3120)   3.30, 1.03 (1296)
N = 256  mean  equal               1.02, 1.05 (1)
N = 256  var   equal               1.89, 3.57 (1)
N = 256  S1    2.05, 1.61 (20)     2.51, 1.48 (16)
N = 256  S2    2.25, 1.58 (20)     2.46, 2.14 (16)
N = 256  S3    3.88, 1.14 (480)    3.75, 1.34 (320)
N = 256  S4    5.05, 1.17 (4240)   3.57, 1.25 (2400)
=======  ====  ==================  ==================

The coefficients of a family are correlated, so the mean of z² of a small family moves far from
1 from one seed to the next: it is an indication, not asserted. No gap is found. At N = 64 the
non-periodic S1 to S4 of scale 4 are empty; at N = 128 and N = 256 every mean keeps a pixel. The
non-periodic S2, S3 and S4 left out by the quarter are those of 2 x 2 pixels at the coarsest
compared level: 928 real numbers at N = 64 and 1 184 at N = 128.
With the crop of 1.0.0, STL gave the same statistics as ESTEL on the nine configurations of this
test (the three estimates at the three sizes, on these fields), to 2.5e-15 of the largest
coefficient of each family, with NaN at the same positions; since LF57 the non-periodic estimate
is ESTEL's own (M-CROP), and the periodic and masked ones are still STL's.

**What "no gap" means.** The smallest relative gap of S2 that reaches 6.1 standard errors with
64 draws (the largest over seeds 0 to 5, measured with the crop of 1.0.0), from j = 0 to the
coarsest compared scale: non-periodic, 1.3 % to 48 % at N = 128 (15 % at j = 3) and 0.4 % to
13 % at N = 256; masked, 2.8 % to 21 % at N = 128 and 1.6 % to 21 % at N = 256.

The largest |z| of seed 0, 5.06 (non-periodic, S4, N = 256), is chance: measured again with 256
draws (crop of 1.0.0), that coefficient is at 1.95, and at 0.27 on the 192 new draws alone; the
two others above 4 (4.85 and 4.07) fall to 2.51 and 1.70. A systematic gap would have doubled. A
coefficient above the threshold after a change is measured the same way before it is called a
gap.

Slow: 512 draws at 64 x 64 and 64 draws at 128 x 128 and 256 x 256, three estimates of each with
J = 5, since the standard error of a mean falls only as the root of the number of pixels and of
draws: 18 s of CPU time in one process (6 s, 2 s and 10 s) before LF57, which leaves the time
of the computation unchanged (up to 35 s measured on a loaded laptop); full tier only. PyTorch,
float64, one thread (``conftest.py``).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from estel import Data2D, STOperator
from estel.scattering._plan import STPlanSingleDomain

FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")
SEED = 0
"""The seed of every draw, with the side of the field and the number of the draw; fixed before
its result was seen."""
J, L = 5, 4
K0 = 1 / 64
"""The frequency below which the spectrum of the Gaussian field is flat, in cycles per pixel."""
SIGMA = 0.5
"""The field is the exponential of ``SIGMA`` times a Gaussian field of unit variance."""
HOLES_PER_512 = (112, 88, 64, 40, 24)
"""The sides of the square holes of the mask for N = 512, scaled with N: 10.1 % of the pixels,
as in the benchmark case ``planar-masked``."""
MIN_KEPT = 0.25
"""A coefficient of the masked estimate is compared when its mean keeps at least this fraction of
the pixels of its level; so is a covariance S2, S3 or S4 of the non-periodic estimate, since LF33
(maths.md M-COV, "Bias"), while its ``mean``, ``var`` and S1 are compared when their mean keeps a
pixel (``MIN_KEPT_OF``)."""
MIN_KEPT_OF = {
    "non-periodic": {
        "mean": 0.0,
        "var": 0.0,
        "S1": 0.0,
        **dict.fromkeys(("S2", "S3", "S4"), MIN_KEPT),
    },
    "masked": dict.fromkeys(FAMILIES, MIN_KEPT),
}
"""The rule of the compared coefficients of each estimate and family (module docstring, *The
rule of the compared coefficients*): a mean must keep more than none of its pixels, and at least
this fraction of them. The non-periodic covariances S2, S3 and S4 take the quarter since LF33,
for their small-sample bias (maths.md M-COV, "Bias"); S1, never corrected, a pixel."""
MIN_LOWPASS_SIDE = 8
"""The low-pass terms are compared where the level J - 1 has at least this many pixels per axis,
that is where J is at most the default, ⌊log₂ N⌋ - 2 (M-DEF)."""
Z_MAX = 6.1
"""The largest |z| allowed, from Student's law (module docstring, *The threshold*): never raise
it."""
SMALL = (64, 512)
"""The side and the number of draws of the configuration where OP-61's gap was (LF57)."""
SIZES = ((128, 64), (256, 64))
"""The sides where no gap is expected, each with its number of draws."""
SCALE_AXIS = {"S1": 0, "S2": 0, "S3": 1, "S4": 2}
"""The axis of the scale of the mean of each family (j for S1 and S2, j3 for S3 and S4), in its
grid without the draws."""
OP_61_SCALE = J - 1
"""OP-61: at N = 64 the level of scale 4 has 4 x 4 pixels. With the crop of 1.0.0 its border was
reduced to 1 pixel (OP-13) and biased its means; with that of M-CROP it keeps no pixel, and
its means are empty (OP-3)."""

pytestmark = [
    pytest.mark.slow,
    pytest.mark.maths("M-CROP", "M-MASK", "M-DOWN-MASK-LINEAR", "M-MEAN", "M-LOWPASS"),
]


@dataclass(frozen=True)
class Estimate:
    """The statistics of K draws, estimated one way."""

    values: dict[str, NDArray[Any]]
    """Each family in its full grid, ``(K, ...)``, without the channel axes (one channel)."""
    kept: dict[str, NDArray[np.float64]]
    """For each family, the fraction of the pixels of its level that each mean keeps, 0 for a
    mean with no pixel; broadcasts against the family without its draw axis."""


def _draw(n: int, draw: int) -> NDArray[np.float64]:
    """One seeded draw of the process on a periodic grid of side ``n``: zero mean and unit
    variance over the draws."""
    rng = np.random.default_rng((SEED, n, draw))
    frequency = np.fft.fftfreq(n)
    spectrum = 1.0 / (K0**2 + frequency[:, None] ** 2 + frequency[None, :] ** 2)
    amplitude = np.sqrt(spectrum[:, : n // 2 + 1] / spectrum.mean())  # unit variance on the grid
    gaussian = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((n, n))) * amplitude, s=(n, n))
    mean = np.exp(SIGMA**2 / 2)
    std = np.sqrt((np.exp(SIGMA**2) - 1.0) * np.exp(SIGMA**2))
    field: NDArray[np.float64] = (np.exp(SIGMA * gaussian) - mean) / std
    return field


def _holes(n: int) -> NDArray[np.bool_]:
    """The missing pixels (True = missing): square holes of different sizes, each placed by a
    seeded uniform draw, drawn again while it touches a hole already placed."""
    rng = np.random.default_rng((SEED, n))
    missing = np.zeros((n, n), dtype=bool)
    for side in (round(side * n / 512) for side in HOLES_PER_512):
        while True:
            row, col = (int(i) for i in rng.integers(0, n - side + 1, size=2))
            hole = (slice(row, row + side), slice(col, col + side))
            if not missing[hole].any():
                missing[hole] = True
                break
    return missing


def _strips(n: int) -> NDArray[np.bool_]:
    """Strips 1, 2 and 3 pixels wide in turn, along either axis, at seeded distances (LF52)."""
    rng = np.random.default_rng((SEED, n, 1))
    missing = np.zeros((n, n), dtype=bool)
    position, width = 3, 1
    while position < n - 3:
        strip = slice(position, position + width)
        missing[(strip, slice(None)) if (position // 7) % 2 else (slice(None), strip)] = True
        position += 20 * width + int(rng.integers(0, 8))
        width = width % 3 + 1
    return missing


def _scattered(n: int, share: float) -> NDArray[np.bool_]:
    """Each pixel missing with the probability ``share``, seeded (LF52)."""
    return np.random.default_rng((SEED, n, 2)).random((n, n)) < share


STUDY_MASKS: dict[str, Callable[[int], NDArray[np.bool_]]] = {
    "strips": _strips,
    "scattered-20": lambda n: _scattered(n, 0.2),
    "scattered-2": lambda n: _scattered(n, 0.02),
}
"""The masks of LF52's study beside the five holes, by the side of the field."""


def _estimate(fields: NDArray[np.float64], mask: NDArray[np.bool_] | None, pbc: bool) -> Estimate:
    """The raw statistics of ``fields``, ``(K, N, N)``, and the fraction of the pixels each mean
    keeps, read in the plan (M-CROP, M-MASK)."""
    n = fields.shape[-1]
    data = Data2D(fields[:, None], mask=mask, pbc=pbc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3: the means left out below
        operator = STOperator(data, J, L, standardize=False, compute_PS=False)
    statistics = operator.apply(data, norm="none")
    values = {}
    for family in FAMILIES:
        grid = np.asarray(statistics.full_grid(family))
        values[family] = grid[:, 0] if family in ("mean", "var") else grid[:, 0, 0]
    plan = operator.plan
    assert isinstance(plan, STPlanSingleDomain)
    # The wavelet scales and the low-pass scale J (M-LOWPASS), in the order of the full grids.
    n_scales = len(plan.scales)
    first, s3, s4 = (np.zeros((n_scales,) * n_axes) for n_axes in (1, 2, 3))
    for j, weights in plan.first_layer.items():
        first[j] = weights.denominator / (n >> weights.level) ** 2
    for pair, weights in plan.s3.items():
        s3[pair] = weights.denominator / (n >> weights.level) ** 2
    for triple, weights in plan.s4.items():
        s4[triple] = weights.denominator / (n >> weights.level) ** 2
    moments = np.array(plan.moments.denominator / n**2)
    kept = {
        "mean": moments,
        "var": moments,
        "S1": first[:, None],
        "S2": first[:, None],
        "S3": s3[:, :, None, None],
        "S4": s4[:, :, :, None, None, None],
    }
    return Estimate(values, kept)


@dataclass(frozen=True)
class Scores:
    """One estimate of a family against the periodic one: an entry for each real number of the
    family, the real parts then the imaginary parts of a complex family on a new first axis."""

    z: NDArray[np.float64]
    """The mean over the draws of the paired difference over its standard error; NaN where
    not compared."""
    compared: NDArray[np.bool_]
    relative_gap: NDArray[np.float64]
    """The mean difference over the mean of the periodic estimate."""


def _z_scores(
    estimate: Estimate, periodic: Estimate, min_kept: dict[str, float]
) -> dict[str, Scores]:
    """The scores of each family of ``estimate`` against ``periodic``, compared where a mean
    keeps a pixel and at least ``min_kept[family]`` of the pixels of its level. The two
    estimates are of the same draws, so they are paired: the standard error is that of their
    differences."""
    scores = {}
    for family in FAMILIES:
        ours, reference = estimate.values[family], periodic.values[family]
        if np.iscomplexobj(reference):
            ours = np.stack([ours.real, ours.imag], axis=1)
            reference = np.stack([reference.real, reference.imag], axis=1)
        else:
            ours, reference = ours[:, None], reference[:, None]
        draws = reference.shape[0]
        gap = ours.mean(axis=0) - reference.mean(axis=0)
        error = (ours - reference).std(axis=0, ddof=1) / np.sqrt(draws)
        fraction = estimate.kept[family]
        kept = np.broadcast_to((fraction > 0) & (fraction >= min_kept[family]), gap.shape)
        compared = kept & np.isfinite(gap) & (error > 0)
        # Where nothing varies over the draws, the two estimates are equal: a structural zero,
        # or mean and var without border or mask.
        assert not (gap[kept & np.isfinite(gap) & (error == 0)] != 0).any(), family
        z = np.divide(gap, error, out=np.full(gap.shape, np.nan), where=compared)
        with np.errstate(divide="ignore", invalid="ignore"):
            relative = gap / reference.mean(axis=0)
        scores[family] = Scores(z, compared, relative)
    return scores


def _comparisons(n: int, draws: int) -> dict[str, dict[str, Scores]]:
    """The z-scores of the non-periodic and masked estimates against the periodic one, for ``draws``
    draws at side ``n``."""
    fields = np.stack([_draw(n, draw) for draw in range(draws)])
    periodic = _estimate(fields, None, pbc=True)
    estimates = {
        "non-periodic": _estimate(fields, None, pbc=False),
        "masked": _estimate(fields, _holes(n), pbc=True),
    }
    return {
        name: _z_scores(estimate, periodic, MIN_KEPT_OF[name])
        for name, estimate in estimates.items()
    }


def _bands(n: int) -> tuple[str, ...]:
    """The bands compared at side ``n``: the wavelet scales, and the low-pass scale where J is at
    most the default J of that side (module docstring, *The low-pass scale*)."""
    return ("wavelet", "low-pass") if n >> (J - 1) >= MIN_LOWPASS_SIDE else ("wavelet",)


def _of_band(family: str, shape: tuple[int, ...], band: str) -> NDArray[np.bool_]:
    """Which real numbers of ``family``, in the shape of its :class:`Scores`, are of ``band``:
    ``"low-pass"``, those whose mean is at the low-pass scale J; ``"wavelet"``, the others."""
    lowpass = np.zeros(shape, dtype=bool)
    if family in SCALE_AXIS:
        np.moveaxis(lowpass, 1 + SCALE_AXIS[family], 0)[J] = True
    return lowpass if band == "low-pass" else ~lowpass


def _outliers(n: int, comparisons: dict[str, dict[str, Scores]]) -> list[str]:
    """The compared coefficients farther than ``Z_MAX`` from the periodic estimate."""
    outliers = []
    for name, scores, band in ((*item, b) for item in comparisons.items() for b in _bands(n)):
        for family in FAMILIES if band == "wavelet" else SCALE_AXIS:
            z = scores[family].z
            compared = scores[family].compared & _of_band(family, z.shape, band)
            # Without a border, mean and var of the non-periodic estimate equal the periodic ones.
            without_border = name == "non-periodic" and family in ("mean", "var")
            assert compared.any() or without_border, (name, family, band)
            for index in np.argwhere(compared & (np.abs(z) > Z_MAX)):
                where = tuple(int(i) for i in index)
                outliers.append(
                    f"{name} {family}{list(where[1:])} part {where[0]}: z = {z[where]:.2f}"
                )
    return outliers


def _assert_no_outlier(n: int, draws: int, comparisons: dict[str, dict[str, Scores]]) -> None:
    outliers = _outliers(n, comparisons)
    assert not outliers, (
        f"N = {n}, {draws} draws: {len(outliers)} coefficient(s) farther than {Z_MAX} standard "
        "errors from the periodic estimate (index: scales, then orientations; part 0 real, 1 "
        "imaginary):\n  " + "\n  ".join(outliers) + "\nIf src/ changed, an estimator has moved: "
        "compare with the oracle (estel._spec) on this configuration. Otherwise measure the "
        "coefficient again with four times the draws: a systematic gap doubles its z, and is "
        "recorded as an open point of docs/maths.md (issue #98); never raise Z_MAX."
    )


def test_the_mask_has_holes_of_different_sizes() -> None:
    """About 10 % of the pixels are missing, at every size."""
    for n in (SMALL[0], *(n for n, _ in SIZES)):
        assert _holes(n).mean() == pytest.approx(0.101, abs=1e-3)


@pytest.mark.parametrize(("n", "draws"), SIZES, ids=[f"N{n}" for n, _ in SIZES])
def test_the_estimates_agree_within_their_statistical_error(n: int, draws: int) -> None:
    """Every compared coefficient of the non-periodic and masked estimates is within ``Z_MAX``
    standard errors of the periodic estimate: no gap at these sizes."""
    _assert_no_outlier(n, draws, _comparisons(n, draws))


@pytest.mark.parametrize("name", list(STUDY_MASKS))
def test_the_masks_of_the_study_give_consistent_estimates(name: str) -> None:
    """LF52, "Done when": with masks that leave many coarse pixels partly missing, every compared
    coefficient of the masked estimate, the low-pass scale included, is within ``Z_MAX`` standard
    errors of the periodic one (M-DOWN-MASK-LINEAR), at N = 128, where the low-pass scale keeps
    pixels to compare under each mask.

    Slow: 64 draws at 128 x 128, two estimates of each."""
    n, draws = SIZES[0]
    fields = np.stack([_draw(n, draw) for draw in range(draws)])
    periodic = _estimate(fields, None, pbc=True)
    masked = _estimate(fields, STUDY_MASKS[name](n), pbc=True)
    scores = _z_scores(masked, periodic, MIN_KEPT_OF["masked"])
    _assert_no_outlier(n, draws, {"masked": scores})


def test_the_gap_of_op_61_is_gone_at_the_small_size() -> None:
    """OP-61, closed by LF57 (M-CROP): at N = 64 the non-periodic means of scale 4, which the
    crop of 1.0.0 biased by 10 to 25 %, keep no pixel: they are empty, NaN in every draw, and
    compared nowhere. At scale 3, S1 over 4 x 4 pixels is compared, and the covariances S3 and S4
    over 2 x 2 pixels are left out by the quarter of their level (LF33, M-COV "Bias"); every
    compared coefficient of the wavelet scales, of both estimates, is within ``Z_MAX``: none is
    exempt. Those of the low-pass scale are not compared at this size (``_bands``)."""
    n, draws = SMALL
    comparisons = _comparisons(n, draws)
    for family in SCALE_AXIS:
        scores = comparisons["non-periodic"][family]
        # NaN in the mean over the draws: a NaN coefficient, an empty mean, never compared.
        coarsest = np.moveaxis(scores.relative_gap, 1 + SCALE_AXIS[family], 0)[OP_61_SCALE]
        assert np.isnan(coarsest).all(), family
        finer = np.moveaxis(scores.compared, 1 + SCALE_AXIS[family], 0)[:OP_61_SCALE]
        assert finer.any(), family
    # The coarsest means that keep pixels, on the 8 x 8 level of scale 3 (M-CROP): S1, never
    # corrected, over 4 x 4 pixels, compared; the covariances of 2 x 2 pixels, S3 and S4 at
    # j3 = 3 with j2 = 2 or 3, left out since LF33: biased by a factor of order 1 - 1/N_eff
    # (maths.md M-COV, "Bias", not corrected), they keep less than a quarter of their level.
    s1 = comparisons["non-periodic"]["S1"].compared  # [part, j, l]
    assert s1[0, OP_61_SCALE - 1].all()
    s3 = comparisons["non-periodic"]["S3"].compared  # [part, j2, j3, l2, l3]
    assert not s3[0, OP_61_SCALE - 2 : OP_61_SCALE, OP_61_SCALE - 1].any()
    s4 = comparisons["non-periodic"]["S4"].compared  # [part, j1, j2, j3, l1, l2, l3]
    scales = slice(OP_61_SCALE - 2, OP_61_SCALE)
    assert not s4[0, scales, scales, OP_61_SCALE - 1].any()
    _assert_no_outlier(n, draws, comparisons)
