"""The configurations of the differentiation tests, and the function they differentiate
(task T2.7, issue #19; reference, §3.2.2).

Each case is ``estel.functional.scattering``, the pure function behind ``STOperator.apply``,
seen as a real function of the data array: it returns every coefficient that exists, the real
and the imaginary part of each complex one (``complex_to_real_pairs`` of the full grids, at the
positions the static layout marks present), and the moments removed by ``standardize``.
The full grids also hold the entries that they rebuild from the canonical set, which
``to_vector`` leaves out (M-CANON).

The cases are the smallest data that run the whole loop, J = 2. Together they cover 1D, 2D and
HEALPix (task T5.6: the full sky at ``nside`` 4, and a partial sky of 80 pixels at ``nside`` 8
with 2 missing pixels, the fewest whole pixels of ``nside`` 2, counted from pixel 0, where every
mean keeps two valid pixels), ``pbc`` on and off, missing values, two channels with their cross
terms, ``standardize``, a batch, and the three normalisations (M-NORM), passed at the call of
``estel.functional.scattering`` (task T2.19). With ``norm="self"`` the reference is part of the
function, so its derivative is part of what is checked; with ``norm="ref"`` the reference comes
from other data and is fixed. The operators are built with ``standardize=False`` unless the case
standardises.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

import estel
from estel import Data, Data1D, Data2D, DataHealpix, STOperator, STStatistics
from estel.backend._protocol import Backend
from estel.statistics._batch_statistics import BatchStatistics
from tests._statistics import present

Function = Callable[[Any], Any]


NORMALISATION = ("norm", "ref_batch_mean")
"""The options of a case passed to ``apply`` and ``estel.functional.scattering``, not to the
operator (M-NORM; task T2.19)."""


def split(options: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The options of a case: those of the operator, ``standardize=False`` unless they say
    otherwise, and the normalisation of the call, ``norm="self"`` unless they say otherwise."""
    construction = {"standardize": False}
    construction.update({k: v for k, v in options.items() if k not in NORMALISATION})
    call = {"norm": "self", **{k: v for k, v in options.items() if k in NORMALISATION}}
    return construction, call


@dataclass(frozen=True)
class Case:
    """One configuration: the data (batch, channels and spatial shape), and the operator. On
    HEALPix, ``pbc`` follows ``cell_ids`` (True on the full sky), and ``depth`` is that of the
    map."""

    name: str
    cls: type[Data2D] | type[Data1D] | type[DataHealpix]
    shape: tuple[int, ...]
    pbc: bool
    masked: bool | str = False
    """Whether pixels are missing: the same in every batch element, True, or others in each,
    ``"each"`` (maths.md M-MASK-BATCH)."""
    options: dict[str, Any] = field(default_factory=dict)
    depth: int | None = None
    cell_ids: tuple[int, ...] | None = None


SMALLEST = Case("1d-pbc", Data1D, (1, 1, 10), pbc=True, options={"norm": "none"})
"""The case of the fast tier: one channel, 10 pixels, 46 real numbers, 22 of them at the low-pass
scale (M-LOWPASS). The smallest size that keeps every low-pass term, none of them 0 whatever the
data but the imaginary parts that are 0 at every size: at 8 pixels level J-1 has 4 pixels, Φ
leaves X a single frequency, Φ U_J is constant, and the plan leaves out the 4 pairs that share it
("Terms that are 0 whatever the data")."""

CASES = (
    SMALLEST,
    # 24 pixels, the smallest even size that keeps every mean, the pairs j2 < j3 included: with
    # healpix-partial-mask-self, the cases where a gradient flows through the means of a level with
    # several arms over the windows of their pairs, with a mask (maths.md M-COV, "Gradients").
    Case(
        "1d-open-mask-cross-self",
        Data1D,
        (1, 2, 24),
        pbc=False,
        masked=True,
        options={"norm": "self", "L": 2},
    ),
    Case(
        "1d-batch-standardize-ref",
        Data1D,
        (2, 1, 16),
        pbc=True,
        options={"norm": "ref", "standardize": True},
    ),
    Case("2d-pbc-cross-none", Data2D, (1, 2, 8, 8), pbc=True, options={"norm": "none", "L": 2}),
    Case(
        "2d-open-mask-standardize-self",
        Data2D,
        (1, 1, 16, 16),
        pbc=False,
        masked=True,
        options={"norm": "self", "standardize": True, "L": 2},
    ),
    Case(
        "2d-batch-mean-self",
        Data2D,
        (2, 1, 8, 8),
        pbc=True,
        options={"norm": "self", "ref_batch_mean": True},
    ),
    Case("2d-open-cross-ref", Data2D, (1, 2, 8, 8), pbc=False, options={"norm": "ref", "L": 2}),
    Case(
        "healpix-full-none", DataHealpix, (1, 1, 192), pbc=True, depth=2, options={"norm": "none"}
    ),
    Case(
        "healpix-partial-mask-self",
        DataHealpix,
        (1, 1, 80),
        pbc=False,
        masked=True,
        depth=3,
        cell_ids=tuple(range(80)),  # base face 0 and part of face 1, nside 8
        options={"norm": "self"},
    ),
    # One mask per batch element: the second lacks coefficients that the first has.
    Case(
        "1d-masks-cross-self",
        Data1D,
        (2, 2, 24),
        pbc=False,
        masked="each",
        options={"norm": "self"},
    ),
    Case(
        "2d-masks-standardize-batch-mean",
        Data2D,
        (2, 1, 16, 16),
        pbc=True,
        masked="each",
        options={"norm": "self", "ref_batch_mean": True, "standardize": True, "L": 1},
    ),
)
J = 2


def field_of(case: Case, seed: int = 0) -> NDArray[np.float64]:
    values: NDArray[np.float64] = np.random.default_rng(seed).standard_normal(case.shape) + 0.2
    return values


def data_of(case: Case, seed: int = 0) -> Data:
    """Seeded data of the case. The missing pixels, two in a row along each axis, hold finite
    values, which are never read (OP-27): the derivatives with respect to them are zero."""
    mask = None
    if case.masked:
        mask = np.zeros(case.shape[2:], dtype=bool)
        mask[(slice(3, 5),) * case.cls.ndim] = True
    if case.masked == "each":
        # The first element as above; the second misses the start of its first axis too.
        more = np.zeros(case.shape[2:], dtype=bool)
        more[: case.shape[2] // 3] = True
        mask = np.stack([np.asarray(mask), more])
    if issubclass(case.cls, DataHealpix):
        values = field_of(case, seed)
        return DataHealpix(values, mask=mask, depth=case.depth, cell_ids=case.cell_ids)
    return case.cls(field_of(case, seed), mask=mask, pbc=case.pbc)


def operator_of(case: Case, data: Data) -> STOperator:
    """The operator of the case, without its normalisation (:func:`normalisation_of`)."""
    defaults: dict[str, Any] = {"compute_PS": False}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, OP-13: tested with the plan
        return STOperator(data, J, **{**defaults, **split(case.options)[0]})


def normalisation_of(case: Case) -> dict[str, Any]:
    """``norm`` and ``ref_batch_mean`` of the case, for the call."""
    return split(case.options)[1]


def coefficients(backend: Backend, stats: STStatistics) -> Any:
    """Every coefficient that exists, as one real vector: for each family the present
    positions of the full grid, complex values as (real, imaginary) pairs; then the mean and
    the standard deviation removed by ``standardize``, when there are some. With one mask per
    batch element, those of each element in turn."""
    xp = backend.xp
    if isinstance(stats, BatchStatistics):
        return xp.concat([coefficients(backend, element) for element in stats._elements])
    parts = []
    for grid in stats._grids:
        full = stats.full_grid(grid.name)
        exists = present(grid)
        if grid.is_complex:
            full = backend.complex_to_real_pairs(full)
            exists = np.repeat(exists[..., None], 2, axis=-1)
        flat = xp.reshape(full, (full.shape[0], -1))
        kept = xp.take(flat, xp.asarray(np.flatnonzero(exists)), axis=1)
        parts.append(xp.reshape(kept, (-1,)))
    if stats._standardization is not None:
        parts.extend(xp.reshape(moment, (-1,)) for moment in stats._standardization)
    return xp.concat(parts)


def scattering_function(backend: Backend, case: Case) -> tuple[Data, Function]:
    """The data of the case and the function ``array -> coefficients`` to differentiate at
    ``data.array``. With ``norm="ref"``, the reference is that of other data (another seed)."""
    data = data_of(case)
    operator = operator_of(case, data)
    normalisation = normalisation_of(case)
    reference = None
    if normalisation["norm"] == "ref":
        reference = estel.functional.scattering(data_of(case, 1), operator.plan, operator.filters)

    def function(array: Any) -> Any:
        stats = estel.functional.scattering(
            data.with_array(array), operator.plan, operator.filters, reference, **normalisation
        )
        return coefficients(backend, stats)

    return data, function


def direction_like(backend: Backend, array: Any, seed: int) -> Any:
    """A seeded direction with the shape of ``array``, of unit root mean square."""
    values = np.random.default_rng(seed).standard_normal(tuple(array.shape))
    return backend.asarray(values, "float64")


# ---------------------------------------------------------------------- the power spectrum (T4.1)


@dataclass(frozen=True)
class SpectrumCase:
    """One configuration of the power spectrum of 1D or 2D data (maths.md §1.9, §2.7; tasks
    T4.1, T4.6; LF10), through
    ``STOperator`` with the spectrum and ``estel.functional.scattering``: where the case is about
    the spectrum, the smallest J the spectrum allows, 2 + J_min, and L = 1 (decision 5 on #191,
    second version), so that it dominates the cost."""

    name: str
    shape: tuple[int, ...]
    pbc: bool
    masked: bool | str = False
    J: int = 2
    L: int = 1
    options: dict[str, Any] = field(default_factory=dict)


SPECTRUM_SMALLEST = SpectrumCase("ps-fft-self", (1, 1, 16, 16), pbc=True)
"""The spectrum case of the fast tier: one map of 16 x 16 pixels, ``fft``, ``norm="self"``."""

SPECTRUM_CASES = (
    SPECTRUM_SMALLEST,
    SpectrumCase("ps-pbc-mask-cross-none", (1, 2, 16, 16), pbc=False, options={"norm": "none"}),
    SpectrumCase(
        "ps-nan-mask-batch-mean",
        (2, 1, 16, 16),
        pbc=True,
        masked=True,
        options={"ref_batch_mean": True},
    ),
    SpectrumCase(
        "ps-pbc-nan-mask-ref", (1, 1, 16, 16), pbc=False, masked=True, options={"norm": "ref"}
    ),
    SpectrumCase(
        "st-ps-open-mask-standardize-self",
        (1, 1, 16, 16),
        pbc=False,
        masked=True,
        J=J,
        L=2,
        options={"norm": "self", "standardize": True},
    ),
    SpectrumCase("ps-1d-fft-self", (1, 2, 16), pbc=True),
    # One mask per batch element.
    SpectrumCase(
        "ps-1d-pbc-nan-masks-batch-mean",
        (2, 1, 32),
        pbc=False,
        masked="each",
        options={"ref_batch_mean": True},
    ),
    SpectrumCase(
        "ps-1d-pbc-nan-mask-self", (1, 1, 32), pbc=False, masked=True, options={"norm": "self"}
    ),
)


def spectrum_data_of(case: SpectrumCase, seed: int = 0) -> Data1D | Data2D:
    ndim = len(case.shape) - 2
    mask = None
    if case.masked:
        mask = np.zeros(case.shape[2:], dtype=bool)
        mask[(slice(6, 8), slice(5, 7))[:ndim]] = True
        if case.masked == "each":
            mask = np.stack([mask, np.roll(mask, 9, axis=0)])
    values = np.random.default_rng(seed).standard_normal(case.shape) + 0.2
    return (Data1D if ndim == 1 else Data2D)(values, mask=mask, pbc=case.pbc)


def spectrum_function(backend: Backend, case: SpectrumCase) -> tuple[Data, Function]:
    """The data of the case and the function ``array -> coefficients``: every coefficient that
    exists (``coefficients``), the spectrum included, through ``estel.functional.scattering``.
    With ``norm="ref"``, the reference is that of other data."""
    data = spectrum_data_of(case)

    construction, normalisation = split(case.options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # OP-3, OP-13: tested with the plan
        operator = STOperator(data, case.J, case.L, **construction)
    pure = estel.functional.scattering
    reference = None
    if normalisation["norm"] == "ref":
        reference = pure(spectrum_data_of(case, 1), operator.plan, operator.filters)

    def function(array: Any) -> Any:
        stats = pure(
            data.with_array(array), operator.plan, operator.filters, reference, **normalisation
        )
        return coefficients(backend, stats)

    return data, function
