"""The study of LF57, "A less conservative border crop" (docs/register/LF57.md, *Study*): which
crop rule the means of non-periodic data use (maths.md M-BORDER, M-MEAN, OP-13, OP-61, OP-3;
maths_step2.md M-WIN; reference, §10.7.11, rules 4 and 5). A report, not a change: ``src/estel``
is not modified, and nothing here is collected as a test. Run from the repository root::

    .venv/bin/python -m tests.consistency._lf57 [--factor F [--new]] [--sizes 64 128] [--out FILE]

**The criterion** is that of T2.16 (``test_estimators.py``): the same periodic fields of its
log-normal process (``_draw``, seed 0), read with ``pbc=False`` and with ``pbc=True``; for each
real number of S1 to S4, z is the mean over the draws of the paired difference between the two
estimates, over its standard error, and the threshold is 6.1. J = 5, L = 4, raw statistics.

**Maps once, crops on the means.** For each chunk of draws, the maps of the transform are
computed once with the engine, by the calls of the loop (``WaveletOperatorSingleDomain.apply``
and ``downsample``): W_j x at the level of j, and ψ_{l3} ⋆ D_{j2→j3} U_{j2} x at the level of j3.
Every crop rule then only changes the windows of the means, weighted sums of these maps:
**per-pair** windows, the intersection of the windows of the two maps of a mean (1.0.0), or the
**common** window of M-WIN, one per level, the intersection of the windows of every map whose
means are taken at that level. The means reproduce the engine's statistics, periodic and
non-periodic with the crop of 1.0.0, to rounding: :func:`run` checks it on its first chunk.

**The rules.**

* ``w=0`` … ``w=4``: the same width at every level, for every map, so that the per-pair and
  the common windows are one.
* ``a`` (M-BORDER, rule (a) of the card): the border of each map by its convolution history,
  2 pixels after one convolution, 3 or 4 after two; per pair the larger of the two, or the
  largest of the level, 4, for the common window (M-WIN). ``a 1.0.0`` reduces a border too
  large for its level to ⌊(n - 1)/2⌋ (OP-13): it is ESTEL 1.0.0 and STL, the positive control
  of T2.16. The other rules never reduce a crop: a mean with no pixel left has no value (OP-3).
* ``b`` (rule (b) of the card): the fraction of the weight of each pixel that comes from padded
  values (:func:`contamination`), cropped where it exceeds ε. ``pixel`` crops exactly these
  pixels; ``rect`` crops the same width on the four sides, the smallest that leaves no pixel
  above ε (the window stays a slice, reference, §10.7.11, rule 5). The fraction of a map is the
  largest over its orientations (one window per map, as the borders and the masks of 1.0.0),
  or, with ``each``, that of each orientation.

**Compared coefficients**: every coefficient whose mean keeps a pixel, not only those that keep
a quarter of their level (T2.16's rule, also printed: ``q``); the parts zero by construction
(the imaginary parts of the auto S1, S2 and of S4 at j1 = j2, l1 = l2) are not compared.

**Measured** (seed 0; ``--factor 4`` measures again with four times the draws, ``--new`` on the
new draws alone). The 1.0.0 crop gives T2.16's positive control exactly: at 64 x 64, 454 real
numbers beyond 6.1 at j = 4 (the 8 of S1 and S2, and the 446 of S3 and S4 of OP-61), at most
2.8 at the finer scales. Largest |z| (number beyond 6.1), per-pair windows; after the arrow,
with four times the draws, where it changes the verdict:

=========================  ==========================  ==========================
rule                       64 x 64, 512 draws          128 x 128, 256 draws
=========================  ==========================  ==========================
w=1                        19.5 (792)                  18.6 (333)
w=2                        6.0 (0) → 8.7 (20)          6.1 (1) → 7.9 (22)
w=3                        3.6 (0), j = 4 empty        4.0 (0), 4 pixels at j = 4
a 1.0.0                    14.8 (454) → 28.9 (798)     4.0 (0)
a, no reduction            3.6 (0), 1320 empty         4.0 (0), 336 empty
b ε = 0.1 pixel            5.9 (0) → 8.5 (12)          4.9 (0) → 7.7 (13)
b ε = 0.1 rect             3.9 (0), j = 4 empty        3.8 (0), 16 / 4-16 pixels
b ε = 0.04 to 0.07         ≤ 3.9 (0), j = 4 empty      ≤ 4.0 (0), 16 / 4-16 pixels
b ε = 0.03, 0.01           3.6 (0), 1320 empty         4.0 (0), 336 empty
=========================  ==========================  ==========================

At 64 x 64 every pixel of the 4 x 4 level of j = 4 takes at least 27.5 % of its weight from
padded values, so no rule without a gap keeps a pixel there (1048 coefficients). At 128 x 128
the centre of the map ψ ⋆ U_4 at j = 4 takes 3.8 %: ε ≥ 0.04 keeps every coefficient of 1.0.0.
The pixels 2 from the side of ψ ⋆ U_0 at j = 0 (8.4 %) bias S4 there by 0.8 %: ε < 0.084 for
``pixel`` (0.105 for ``rect``, set by the corner of that ring). Per orientation (``each``), ε
must stay ≤ 0.05. The common window of rule (b) is 3 pixels at every level for ε = 0.04 to 0.07
(4 for M-WIN), with the same verdict, and 4 pixels for every mean at j = 4 of 128 x 128.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

import estel
from estel import Data2D, STOperator
from estel.data._moments import modulus
from estel.scattering._filters import STFiltersSingleDomain
from estel.scattering._plan import STPlanSingleDomain
from estel.wavelets._banks_cartesian import (
    KERNEL_SIZE_CARTESIAN,
    bump_steerable_2d,
    smoothing_kernel_cartesian,
)
from estel.wavelets._operator import WaveletOperatorSingleDomain, border_width_cartesian
from tests.consistency.test_estimators import MIN_KEPT, Z_MAX, J, L, _draw

Real = NDArray[np.float64]
Complex = NDArray[np.complex128]
Pair = tuple[int, int]

SCATTERING = ("S1", "S2", "S3", "S4")
GRIDS: dict[str, tuple[int, ...]] = {
    "S1": (J, L),
    "S2": (J, L),
    "S3": (J, J, L, L),
    "S4": (J, J, J, L, L, L),
}
"""The full grid of each family without the draw and channel axes, as ``full_grid``: S3
``[j2, j3, l2, l3]``, S4 ``[j1, j2, j3, l1, l2, l3]``."""
SIZES = ((64, 512), (128, 256))
"""The sides and the numbers of draws of the card."""
WIDTHS = (0, 1, 2, 3, 4)
EPSILONS = (0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.04, 0.03, 0.01, 0.003, 0.001)
"""The ε of rule (b): those of the card, 1e-1, 1e-2 and 1e-3, and the values that bracket the
answer."""
CHUNK = 32
"""Draws per chunk: the maps of a chunk at 128 x 128 take about 300 MB."""


def _defined(family: str) -> NDArray[np.bool_]:
    """The coefficients of 1.0.0 in the full grid of ``family``: j2 ≤ j3, j1 ≤ j2 ≤ j3."""
    j = np.arange(J)
    if family in ("S1", "S2"):
        return np.ones(GRIDS[family], dtype=bool)
    if family == "S3":
        return np.broadcast_to((j[:, None] <= j[None, :])[:, :, None, None], GRIDS[family])
    ordered = (j[:, None, None] <= j[None, :, None]) & (j[None, :, None] <= j[None, None, :])
    return np.broadcast_to(ordered[..., None, None, None], GRIDS[family])


DEFINED = {family: _defined(family) for family in SCATTERING}


# ---------------------------------------------------------------------- maps


@dataclass(frozen=True)
class Maps:
    """The maps whose means are S1 to S4, for a chunk of draws (one channel)."""

    first: dict[int, Complex]
    """W_j x at the level of j, ``(draws, L, n, n)``."""
    second: dict[Pair, Complex]
    """ψ_{l3} ⋆ D_{j2→j3} U_{j2} x at the level of j3, ``(draws, L2, L3, n, n)``."""


def _operator(fields: Real, pbc: bool) -> tuple[Data2D, STOperator]:
    data = Data2D(fields[:, None], pbc=pbc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-13: the reduced borders of 1.0.0
        operator = STOperator(data, J, L, standardize=False, compute_PS=False)
    return data, operator


def maps(fields: Real, pbc: bool) -> Maps:
    """The maps of ``fields``, ``(draws, n, n)``, by the calls of the engine's loop
    (``scattering._loop_single_domain.values_single_domain``): each map once, whatever the crop."""
    data, operator = _operator(fields, pbc)
    plan, filters = operator.plan, operator.filters
    assert isinstance(plan, STPlanSingleDomain)
    assert isinstance(filters, STFiltersSingleDomain)
    assert plan.scale_levels == tuple(range(J))  # scale j at level j (1.0.0)
    wavelets = WaveletOperatorSingleDomain.from_parts(data, plan.wavelets, filters.wavelets)
    x = data.array
    first: dict[int, Complex] = {}
    second: dict[Pair, Complex] = {}
    moduli: dict[int, Any] = {}
    for level in plan.levels:
        w = wavelets.apply(x, level)  # (draws, L, 1, n, n)
        moduli = {**moduli, level: modulus(w)}
        first[level] = np.asarray(w)[:, :, 0]
        for j2, u in moduli.items():
            v = np.asarray(wavelets.apply(u, level))  # (draws, L3, L2, 1, n, n)
            second[(j2, level)] = v[:, :, :, 0].transpose(0, 2, 1, 3, 4)
        if level < plan.levels[-1]:
            x = wavelets.downsample(x, level)
            moduli = {j2: wavelets.downsample(u, level, (j2,)) for j2, u in moduli.items()}
    return Maps(first, second)


def engine_statistics(fields: Real, pbc: bool) -> dict[str, Complex]:
    """The statistics of the engine, ESTEL 1.0.0 (and STL): ``STOperator.apply``."""
    data, operator = _operator(fields, pbc)
    statistics = operator.apply(data, norm="none")
    return {f: np.asarray(statistics.full_grid(f))[:, 0, 0] for f in SCATTERING}


# ---------------------------------------------------------------------- windows and means


@dataclass(frozen=True)
class Windows:
    """The 0/1 windows of the maps of one rule at one size: the pixels each map gives a mean.
    The window of a mean is the product of those of its two maps, their intersection."""

    first: dict[int, Real]
    """The window of W_j x, ``(L, n, n)``."""
    second: dict[Pair, Real]
    """The window of ψ_{l3} ⋆ D U_{j2} x, ``(L2, L3, n, n)``."""


def _divide(total: Any, count: Any) -> Any:
    """``total / count``, NaN where ``count`` is 0: a mean with no pixel (OP-3)."""
    total = np.asarray(total, dtype=np.complex128)
    out = np.full(np.broadcast_shapes(total.shape, np.shape(count)), np.nan + 0j)
    return np.divide(total, count, out=out, where=np.broadcast_to(count > 0, out.shape))


def statistics(m: Maps, windows: Windows) -> tuple[dict[str, Complex], dict[str, Real]]:
    """S1 to S4 of the maps ``m`` with ``windows``, in their full grids with the draws first,
    NaN where not defined or with no pixel; and the number of pixels of each mean, NaN where not
    defined. The second layer of a level is two Gram products, as in the loop (M-GRAM)."""
    draws = m.first[0].shape[0]
    values = {f: np.full((draws, *GRIDS[f]), np.nan + 0j) for f in SCATTERING}
    counts = {f: np.full(GRIDS[f], np.nan) for f in SCATTERING}
    for j3 in range(J):
        w, window = m.first[j3], windows.first[j3]
        n = w.shape[-1]
        count = window.sum(axis=(-2, -1))  # (L,)
        u = np.abs(w)
        counts["S1"][j3] = counts["S2"][j3] = count
        values["S1"][:, j3] = _divide((u * window).sum(axis=(-2, -1)), count)
        values["S2"][:, j3] = _divide((u * u * window).sum(axis=(-2, -1)), count)
        arms = j3 + 1
        rows = arms * L
        a = np.stack([m.second[(j2, j3)] * windows.second[(j2, j3)] for j2 in range(arms)], 1)
        a = a.transpose(0, 3, 1, 2, 4, 5).reshape(draws, L, rows, n * n)  # [k, l3, (j2, l2), p]
        band = (w * window).reshape(draws, L, n * n, 1)
        both = np.stack([windows.second[(j2, j3)] for j2 in range(arms)], 0)
        both = both.transpose(2, 0, 1, 3, 4).reshape(L, rows, n * n)
        cross = (a @ band.conj()).reshape(draws, L, arms, L)  # [k, l3, j2, l2]
        cross_count = (both @ window.reshape(L, n * n, 1)).reshape(L, arms, L)
        values["S3"][:, :arms, j3] = _divide(cross, cross_count).transpose(0, 2, 3, 1)
        counts["S3"][:arms, j3] = cross_count.transpose(1, 2, 0)
        gram = a @ a.conj().transpose(0, 1, 3, 2)  # [k, l3, (j1, l1), (j2, l2)]
        diagonal = np.arange(rows)
        gram[:, :, diagonal, diagonal] = gram[:, :, diagonal, diagonal].real  # |V|², real
        gram_count = both @ both.transpose(0, 2, 1)
        s4 = _divide(gram, gram_count).reshape(draws, L, arms, L, arms, L)
        s4_count = gram_count.reshape(L, arms, L, arms, L)
        values["S4"][:, :arms, :arms, j3] = s4.transpose(0, 2, 4, 3, 5, 1)
        counts["S4"][:arms, :arms, j3] = s4_count.transpose(1, 3, 2, 4, 0)
    for family in ("S3", "S4"):  # only j1 ≤ j2 ≤ j3, as STL
        values[family][:, ~DEFINED[family]] = np.nan
        counts[family][~DEFINED[family]] = np.nan
    return values, counts


def _box(n: int, width: int) -> Real:
    """1 on the pixels at least ``width`` from every side of an n x n level, 0 elsewhere."""
    box = np.zeros((n, n))
    if 2 * width < n:
        box[width : n - width, width : n - width] = 1.0
    return box


def _box_width(fraction: Real, eps: float) -> int:
    """The smallest width whose box holds no pixel of ``fraction``, ``(n, n)``, above ``eps``
    (n / 2 when every box does: no pixel left)."""
    n = int(fraction.shape[-1])
    for width in range(n // 2):
        if (fraction[width : n - width, width : n - width] <= eps).all():
            return width
    return n // 2


# ---------------------------------------------------------------------- rule (b)


@dataclass(frozen=True)
class Contamination:
    """The fraction of the weight of each pixel that comes from padded values, for each map:
    same fields and shapes as :class:`Windows`."""

    first: dict[int, Real]
    second: dict[Pair, Real]


def _spread(fraction: Real, kernel: Real, before: int, after: int, stride: int) -> Real:
    """One operation on the fraction of the last two axes of ``fraction``: padded by
    ``before`` and ``after`` with 1 (the padded values are all padding), then correlated with
    ``kernel``, the absolute values of the operation's kernel normalised to sum 1, at
    ``stride`` (maths.md M-CONV, M-DOWN: the kernel is not flipped)."""
    lead = [(0, 0)] * (fraction.ndim - 2)
    padded = np.pad(fraction, [*lead, (before, after), (before, after)], constant_values=1.0)
    n = fraction.shape[-1]
    k = kernel.shape[0]
    size = (n + before + after - k) // stride + 1
    out = np.zeros((*fraction.shape[:-2], size, size))
    for a in range(k):
        for b in range(k):
            rows, cols = slice(a, a + stride * size, stride), slice(b, b + stride * size, stride)
            out = out + kernel[a, b] * padded[..., rows, cols]
    return out


def contamination(n: int) -> Contamination:
    """Rule (b): the fraction of the weight of each pixel of each map that comes from padded
    values, propagated level by level through the absolute values of the kernels, on a field
    of side ``n``: 0 on the field at level 0; through each downsampling step, |s| with 2 pixels
    before and 3 after, stride 2 (M-DOWN, OP-2); through each wavelet, |ψ_l| with 2 and 2
    (M-CONV); unchanged by the modulus."""
    smoothing = np.abs(smoothing_kernel_cartesian(2))
    smoothing = smoothing / smoothing.sum()
    bank = np.abs(bump_steerable_2d(L, KERNEL_SIZE_CARTESIAN))
    bank = bank / bank.sum(axis=(1, 2), keepdims=True)
    half = KERNEL_SIZE_CARTESIAN // 2

    def down(fraction: Real) -> Real:
        return _spread(fraction, smoothing, 2, 3, 2)

    def wavelet(fraction: Real) -> Real:  # (..., n, n) -> (..., L, n, n)
        return np.stack([_spread(fraction, bank[ell], half, half, 1) for ell in range(L)], -3)

    field = [np.zeros((n, n))]
    for _ in range(1, J):
        field.append(down(field[-1]))
    first = {j: wavelet(field[j]) for j in range(J)}
    second: dict[Pair, Real] = {}
    for j2 in range(J):
        moduli = first[j2]  # (L2, n, n)
        for j3 in range(j2, J):
            if j3 > j2:
                moduli = down(moduli)
            second[(j2, j3)] = wavelet(moduli)  # (L2, L3, n, n)
    return Contamination(first, second)


# ---------------------------------------------------------------------- rules


@dataclass(frozen=True)
class Rule:
    """A crop rule of the study (module docstring, *The rules*)."""

    kind: Literal["width", "a", "b"]
    common: bool = False
    """The common window of M-WIN, one per level, instead of per-pair windows."""
    width: int = 0
    """``width``: the crop of every map, in pixels at its level."""
    reduce: bool = False
    """``a``: reduce a border too large for its level (OP-13), as 1.0.0."""
    eps: float = 0.0
    """``b``: the largest fraction of padded weight a pixel keeps."""
    shape: Literal["pixel", "rect"] = "pixel"
    """``b``: crop each pixel above ε, or the same width on four sides."""
    orient: Literal["max", "each"] = "max"
    """``b``: one window per map, from its largest fraction over the orientations, or one per
    orientation."""

    @property
    def label(self) -> str:
        window = "common" if self.common else "per-pair"
        if self.kind == "width":
            return f"w={self.width} {window}"
        if self.kind == "a":
            return f"a{' 1.0.0' if self.reduce else ''} {window}"
        orient = "" if self.orient == "max" else " each"
        return f"b eps={self.eps:g} {self.shape}{orient} {window}"


def _level(key: int | Pair) -> int:
    """The level of a map: j for W_j x, j3 for the second-layer map of ``(j2, j3)``."""
    return key if isinstance(key, int) else key[1]


def windows(rule: Rule, n: int, fractions: Contamination) -> Windows:
    """The windows of the maps of a field of side ``n`` under ``rule``."""
    if rule.kind != "b":

        def border(history: tuple[int, ...], level: int) -> int:
            if rule.kind == "width":
                return rule.width
            # M-BORDER
            return border_width_cartesian(history, level, KERNEL_SIZE_CARTESIAN, pbc=False)

        widths: dict[int | Pair, int] = {j: border((j,), j) for j in range(J)}
        widths |= {pair: border(pair, pair[1]) for pair in fractions.second}
        if rule.common:  # M-WIN: the largest border of the level
            largest = {
                j3: max(widths[j3], *(widths[(j2, j3)] for j2 in range(j3 + 1))) for j3 in range(J)
            }
            widths = {key: largest[_level(key)] for key in widths}
        if rule.reduce:  # OP-13: a border with 2β ≥ n is reduced to ⌊(n - 1)/2⌋
            sides = {key: n >> _level(key) for key in widths}
            widths = {
                key: width if 2 * width < sides[key] else (sides[key] - 1) // 2
                for key, width in widths.items()
            }

        def box(key: int | Pair, axes: int) -> Real:
            side = n >> _level(key)
            return np.broadcast_to(_box(side, widths[key]), (*(L,) * axes, side, side))

        return Windows(
            first={j: box(j, 1) for j in range(J)},
            second={pair: box(pair, 2) for pair in fractions.second},
        )
    first, second = dict(fractions.first), dict(fractions.second)
    if rule.orient == "max" or rule.common:
        first = {j: np.broadcast_to(f.max(axis=0), f.shape) for j, f in first.items()}
        second = {p: np.broadcast_to(f.max(axis=(0, 1)), f.shape) for p, f in second.items()}
    if rule.common:  # M-WIN: every map of the level shares the intersection of their windows
        level = {
            j3: np.maximum(
                first[j3][0], np.max([second[(j2, j3)][0, 0] for j2 in range(j3 + 1)], 0)
            )
            for j3 in range(J)
        }
        first = {j: np.broadcast_to(level[j], f.shape) for j, f in first.items()}
        second = {p: np.broadcast_to(level[p[1]], f.shape) for p, f in second.items()}

    def window(fraction: Real) -> Real:
        if rule.shape == "pixel":
            return (fraction <= rule.eps).astype(np.float64)
        flat = fraction.reshape(-1, *fraction.shape[-2:])
        boxes = [_box(flat.shape[-1], _box_width(f, rule.eps)) for f in flat]
        return np.stack(boxes).reshape(fraction.shape)

    return Windows(
        first={j: window(f) for j, f in first.items()},
        second={p: window(f) for p, f in second.items()},
    )


def study_rules() -> list[Rule]:
    """Every rule of the study, each with per-pair and common windows."""
    rules: list[Rule] = []
    for common in (False, True):
        rules += [Rule("width", common=common, width=w) for w in WIDTHS]
        rules += [Rule("a", common=common, reduce=reduce) for reduce in (True, False)]
        for eps in EPSILONS:
            rules += [Rule("b", common=common, eps=eps, shape=s) for s in ("pixel", "rect")]
            if not common:  # the common window is the same for one map or for each orientation
                rules.append(Rule("b", eps=eps, orient="each"))
    return rules


# ---------------------------------------------------------------------- scores


@dataclass(frozen=True)
class Index:
    """The real numbers of S1 to S4, flattened: for each family, the real parts of the
    coefficients of 1.0.0, then their imaginary parts."""

    family: NDArray[np.str_]
    part: NDArray[np.int64]
    level: NDArray[np.int64]
    """The level of the mean: j for S1 and S2, j3 for S3 and S4."""
    where: NDArray[np.str_]
    """The indices in the full grid, scales then orientations."""


def _index() -> Index:
    family, part, level, where = [], [], [], []
    for name in SCATTERING:
        found = np.argwhere(DEFINED[name])
        mean_level = found[:, 0] if name in ("S1", "S2") else found[:, 1 if name == "S3" else 2]
        for p in (0, 1):
            family += [name] * len(found)
            part += [p] * len(found)
            level += mean_level.tolist()
            where += [str(tuple(int(i) for i in idx)) for idx in found]
    return Index(np.array(family), np.array(part), np.array(level), np.array(where))


INDEX = _index()


def flatten(values: dict[str, Any]) -> Real:
    """The real numbers of :class:`Index` from full grids with the draws first."""
    parts = []
    for name in SCATTERING:
        defined = values[name][:, DEFINED[name]]
        parts += [defined.real, defined.imag]
    return np.concatenate(parts, axis=1)


def flatten_counts(counts: dict[str, Real]) -> Real:
    """The number of pixels of the mean of each real number of :class:`Index`."""
    return np.concatenate([counts[name][DEFINED[name]] for name in SCATTERING for _ in (0, 1)])


@dataclass
class Accumulator:
    """Sums over the draws of the paired differences, their squares and the periodic values."""

    draws: int = 0
    total: Real | None = None
    squares: Real | None = None
    reference: Real | None = None

    def add(self, ours: Real, periodic: Real) -> None:
        difference = ours - periodic
        sums = (difference.sum(0), (difference**2).sum(0), periodic.sum(0))
        if self.total is None or self.squares is None or self.reference is None:
            self.total, self.squares, self.reference = sums
        else:
            self.total, self.squares, self.reference = (
                self.total + sums[0],
                self.squares + sums[1],
                self.reference + sums[2],
            )
        self.draws += ours.shape[0]


@dataclass(frozen=True)
class Scores:
    """One rule at one size against the periodic estimate."""

    rule: Rule
    n: int
    draws: int
    z: Real
    """NaN where not compared: no pixel, or a part zero in every draw of both estimates."""
    relative_gap: Real
    kept: Real
    """The number of pixels of each mean."""
    level_pixels: Real


def scores(rule: Rule, n: int, accumulator: Accumulator, kept: Real) -> Scores:
    assert accumulator.total is not None
    assert accumulator.squares is not None
    assert accumulator.reference is not None
    k = accumulator.draws
    mean = accumulator.total / k
    variance = np.maximum(accumulator.squares - k * mean**2, 0.0) / (k - 1)
    error = np.sqrt(variance / k)
    compared = np.isfinite(mean) & (error > 0)
    # Where nothing varies over the draws the two estimates are equal (T2.16).
    assert not (mean[np.isfinite(mean) & (error == 0)] != 0).any(), rule.label
    z = np.divide(mean, error, out=np.full(mean.shape, np.nan), where=compared)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = mean / (accumulator.reference / k)
    level_pixels = (n >> INDEX.level).astype(np.float64) ** 2
    return Scores(rule, n, k, z, relative, kept, level_pixels)


# ---------------------------------------------------------------------- the run


def _check(ours: dict[str, Complex], engine: dict[str, Complex], what: str) -> None:
    """The means of the study equal the engine's, to rounding, with NaN at the same places."""
    for family in SCATTERING:
        a, b = ours[family], engine[family]
        assert (np.isnan(a) == np.isnan(b)).all(), (what, family)
        scale = np.nanmax(np.abs(b))
        error = np.nanmax(np.abs(a - b)) / scale
        assert error < 1e-12, (what, family, error)


def run(n: int, draws: int, rules: Sequence[Rule], first_draw: int = 0) -> list[Scores]:
    """The scores of every rule at side ``n``, over the draws ``first_draw`` …
    ``first_draw + draws - 1`` of T2.16's process."""
    fractions = contamination(n)
    every = {rule: windows(rule, n, fractions) for rule in rules}
    full = Windows(
        first={j: np.ones((L, n >> j, n >> j)) for j in range(J)},
        second={p: np.ones((L, L, n >> p[1], n >> p[1])) for p in fractions.second},
    )
    accumulators = {rule: Accumulator() for rule in rules}
    kept: dict[Rule, Real] = {}
    for start in range(first_draw, first_draw + draws, CHUNK):
        stop = min(start + CHUNK, first_draw + draws)
        fields = np.stack([_draw(n, draw) for draw in range(start, stop)])
        periodic_values, _ = statistics(maps(fields, pbc=True), full)
        open_maps = maps(fields, pbc=False)
        if start == first_draw:
            _check(periodic_values, engine_statistics(fields, pbc=True), "periodic")
            values, _ = statistics(open_maps, windows(Rule("a", reduce=True), n, fractions))
            _check(values, engine_statistics(fields, pbc=False), "non-periodic, 1.0.0")
        periodic = flatten(periodic_values)
        for rule in rules:
            values, counts = statistics(open_maps, every[rule])
            accumulators[rule].add(flatten(values), periodic)
            kept[rule] = flatten_counts(counts)
    return [scores(rule, n, accumulators[rule], kept[rule]) for rule in rules]


# ---------------------------------------------------------------------- report


def summary(s: Scores) -> dict[str, Any]:
    """The figures of the report for one rule at one size."""
    compared = np.isfinite(s.z)
    quarter = compared & (s.kept >= MIN_KEPT * s.level_pixels)
    absolute = np.where(compared, np.abs(s.z), 0.0)
    top = int(np.argmax(absolute))
    coarsest = INDEX.level == J - 1
    first = coarsest & np.isin(INDEX.family, ("S1", "S2"))
    second = coarsest & np.isin(INDEX.family, ("S3", "S4"))
    real = INDEX.part == 0
    by_level = {}
    for level in range(J):
        at = compared & (INDEX.level == level)
        by_level[level] = (
            float(np.abs(s.z[at]).max()) if at.any() else None,
            int((np.abs(s.z[at]) > Z_MAX).sum()),
            int(at.sum()),
        )
    return {
        "rule": s.rule.label,
        "n": s.n,
        "draws": s.draws,
        "max_z": float(absolute.max()),
        "max_at": f"{INDEX.family[top]}{INDEX.where[top]} part {INDEX.part[top]}",
        "max_gap": float(s.relative_gap[top]),
        "over": int((absolute > Z_MAX).sum()),
        "compared": int(compared.sum()),
        "max_z_quarter": float(np.where(quarter, absolute, 0.0).max()),
        "over_quarter": int((quarter & (absolute > Z_MAX)).sum()),
        "coarsest_first": (float(s.kept[first].min()), float(s.kept[first].max())),
        "coarsest_second": (float(s.kept[second].min()), float(s.kept[second].max())),
        "empty": int((real & (s.kept == 0)).sum()),
        "coefficients": int(real.sum()),
        "by_level": by_level,
    }


def _line(row: dict[str, Any]) -> str:
    first, second = row["coarsest_first"], row["coarsest_second"]
    levels = " ".join(
        "-" if top is None else f"{top:5.1f}({over})" for top, over, _ in row["by_level"].values()
    )
    return (
        f"{row['rule']:<32} {row['max_z']:7.2f} {row['over']:5d} {row['compared']:5d}  "
        f"{row['max_z_quarter']:6.2f} {row['over_quarter']:4d}   "
        f"{first[0]:3.0f}-{first[1]:<3.0f} {second[0]:3.0f}-{second[1]:<3.0f} "
        f"{row['empty']:5d}   {levels}   [{row['max_at']}, gap {row['max_gap']:+.3f}]"
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The study of LF57 (docs/register/LF57.md).")
    parser.add_argument("--factor", type=int, default=1, help="the draws of the card times this")
    parser.add_argument(
        "--new", action="store_true", help="only the draws beyond those of the card (factor > 1)"
    )
    parser.add_argument("--sizes", type=int, nargs="*", default=[n for n, _ in SIZES])
    parser.add_argument("--match", default="", help="only the rules whose label contains this")
    parser.add_argument("--out", default="", help="a JSON file for the summaries")
    parser.add_argument("--npz", default="", help="an .npz file for every z and relative gap")
    args = parser.parse_args(argv)
    estel.set_backend("torch")
    estel.set_default_dtype("float64")
    rules = [rule for rule in study_rules() if args.match in rule.label]
    rows: list[dict[str, Any]] = []
    arrays: dict[str, Real] = {}
    for n, draws in SIZES:
        if n not in args.sizes:
            continue
        first, count = (draws, draws * (args.factor - 1)) if args.new else (0, draws * args.factor)
        start = time.process_time()
        results = run(n, count, rules, first)
        print(
            f"\nN = {n}, draws {first} to {first + count - 1}, "
            f"{time.process_time() - start:.0f} s of CPU"
        )
        print(
            f"{'rule':<32} {'max|z|':>7} {'>6.1':>5} {'cmp':>5}  {'q max':>6} {'q>':>4}   "
            "S1S2px  S3S4px  empty   max|z|(>6.1) at j = 0 … 4"
        )
        for result in results:
            row = summary(result)
            rows.append(row)
            print(_line(row))
            arrays[f"{n}|{result.rule.label}|z"] = result.z
            arrays[f"{n}|{result.rule.label}|gap"] = result.relative_gap
            arrays[f"{n}|{result.rule.label}|kept"] = result.kept
    if args.out:
        with open(args.out, "w") as file:
            json.dump(rows, file, indent=1)
    if args.npz:
        names, values = np.array(list(arrays)), np.stack(list(arrays.values()))
        np.savez_compressed(args.npz, names=names, values=values)


if __name__ == "__main__":
    main()
