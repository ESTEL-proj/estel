"""The plan of single-domain data with one mask per batch element (maths.md M-MASK-BATCH; LF54).

Each element's statistics are those of that element alone, under its own mask. So the plan of each
element alone is built first, by the builder of data with one mask
(``_plan.build_plan_with_tables_single_domain``): it says which coefficients the element has, h of
M-MASK-BATCH, and with which weights. The plan of the batch is then assembled from them: the means
that one element has at least, each with the window and the number of pixels of every element, the
batch axis first. An element that does not have a mean gets an empty window and the denominator 1:
the loop computes a finite number there, which is never read, so that no NaN enters a value or a
gradient. After the loop, each element takes from its row the coefficients of its own plan
(``statistics._batch_statistics``).

NumPy only, and static: one loop runs over the batch, on the weights of every element.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from ..data._base import Data
from ..spectra._estimators import SpectrumEstimatorPlanCartesian, choose_estimator
from ..wavelets._operator import MeanWeights, batch_wavelet_plan_single_domain
from ._loop import means_over_maps
from ._plan import (
    CentringSingleDomain,
    SecondLayerWindowsSingleDomain,
    STPlanSingleDomain,
    build_plan_with_tables_single_domain,
    resolve_compute_ps,
)
from ._zero_terms import InternalInconsistencyWarning


def build_batch_plan_single_domain(
    data: Data,
    J: int | None,  # noqa: N803 (maths.md notation)
    L: int | None,  # noqa: N803
    options: Mapping[str, Any],
    stacklevel: int,
) -> tuple[STPlanSingleDomain, Any]:
    """The plan of ``data``, whose mask is one map per batch element, and the tables of its
    wavelets, as ``build_plan_with_tables_single_domain``, whose other arguments are ``options``.

    An element that has no coefficient of a whole family raises, named, as it does alone (OP-3).
    The elements that lack some coefficients give one warning, with their number for each, placed
    by ``stacklevel`` as for ``warnings.warn``."""
    if resolve_compute_ps(options["compute_PS"], type(data)) and data._has_spectrum:
        # An estimator that takes no missing pixel: an error of the options, not of an element.
        choose_estimator(options["spectrum_method"], cast(bool, data.pbc), True)
    plans, tables = _plans_of_elements(data, J, L, options, stacklevel + 1)
    _warn_left_out(plans, stacklevel + 1)
    return _batch_plan(plans, cast("NDArray[np.bool_]", data.mask)), tables


def _plans_of_elements(
    data: Data,
    J: int | None,  # noqa: N803
    L: int | None,  # noqa: N803
    options: Mapping[str, Any],
    stacklevel: int,
) -> tuple[tuple[STPlanSingleDomain, ...], Any]:
    """The plan of each batch element alone, elements with equal masks sharing one, and the tables
    of the wavelets, built once. A complete element keeps a mask, with no missing pixel: its
    coefficients are those it has without one (M-MASK-BATCH, "What the plan proves")."""
    masks = cast("NDArray[np.bool_]", data.mask)
    found: dict[bytes, STPlanSingleDomain] = {}
    keys: list[bytes] = []
    tables: Any = None
    for e, mask in enumerate(masks):
        key = mask.tobytes()
        keys.append(key)
        if key in found:
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                plan, tables = build_plan_with_tables_single_domain(
                    _with_mask(data, e, mask), J, L, **options, known=tables
                )
            except ValueError as error:
                _raise_without_mask(data, e, J, L, options)
                raise ValueError(
                    f"batch element {e}: {error} (Its statistics are those of this element alone, "
                    "maths.md M-MASK-BATCH: leave it out of the batch to keep the others.)"
                ) from error
        for item in caught:
            if issubclass(item.category, InternalInconsistencyWarning):
                warnings.warn(item.message, item.category, stacklevel=stacklevel + 1)
        found = {**found, key: plan}
    return tuple(found[key] for key in keys), tables


def _with_mask(data: Data, element: int, mask: NDArray[np.bool_] | None) -> Data:
    """The batch element ``element`` of ``data`` alone, with the mask ``mask`` in place of its
    own."""
    static = None
    if mask is not None:
        static = np.array(mask, dtype=bool, copy=True)
        static.setflags(write=False)
    return type(data)._from_parts(
        data.array[element : element + 1],
        static,
        data.pbc,
        data.backend,
        data._meta(),
        data._leading,
    )


def _raise_without_mask(
    data: Data,
    element: int,
    J: int | None,  # noqa: N803
    L: int | None,  # noqa: N803
    options: Mapping[str, Any],
) -> None:
    """Raise the error of the options or of the shape of the data, which do not depend on the
    element, when that is what the plan of ``element`` raised: the error it gives without a mask."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        build_plan_with_tables_single_domain(_with_mask(data, element, None), J, L, **options)


def _n_left_out(plan: STPlanSingleDomain) -> int:
    """The number of coefficients of S1 to S4 that the element of ``plan`` lacks before the
    normalisation, among the entries of its full grids (maths.md M-MASK-BATCH)."""
    first = len(plan.pairs.auto) + len(plan.pairs.cross)
    second = len(plan.pairs.ordered)
    n = plan.orientations_at
    return (
        sum(2 * first * n(j) for j in plan.scales if j not in plan.first_layer)
        + sum(second * n(j2) * n(j3) for j2, j3 in plan.s3_pairs if (j2, j3) not in plan.s3)
        + sum(
            second * n(j1) * n(j2) * n(j3)
            for j1, j2, j3 in plan.s4_triples
            if (j1, j2, j3) not in plan.s4
        )
    )


def _warn_left_out(plans: Sequence[STPlanSingleDomain], stacklevel: int) -> None:
    """Warn once for the elements that lack coefficients under their masks, with the number of
    coefficients of the full grids that each lacks."""
    lacking = {e: n for e, plan in enumerate(plans) if (n := _n_left_out(plan))}
    if not lacking:
        return
    listed = ", ".join(f"element {e}: {n}" for e, n in lacking.items())
    warnings.warn(
        f"{len(lacking)} of the {len(plans)} batch elements lack coefficients of S1 to S4, whose "
        "means have too few pixels left under their own masks and the border crop, or are 0 "
        f"whatever the data ({listed}). They are NaN for these elements in full_grid, and left out "
        "of to_vector; the other elements keep them (maths.md M-MASK-BATCH, M-MEAN, OP-3). Use a "
        "smaller J or data with fewer missing values, or build the operator of one element, "
        "STOperator(data[b], ...), to list its means.",
        UserWarning,
        stacklevel=stacklevel + 1,
    )


def _batch_plan(
    plans: tuple[STPlanSingleDomain, ...], mask: NDArray[np.bool_]
) -> STPlanSingleDomain:
    """The plan of the batch from that of each element alone, ``plans``, and the masks of the
    elements, ``mask`` ``(Nb, *spatial)``."""
    one = plans[0]
    stacked = _Stacked()

    def union(name: str, order: Sequence[Any]) -> dict[Any, MeanWeights]:
        """The means of the field ``name`` that one element has at least, in ``order``."""
        held = [getattr(plan, name) for plan in plans]
        return {
            key: stacked.mean([found.get(key) for found in held])
            for key in order
            if any(key in found for found in held)
        }

    first_layer = union("first_layer", one.scales)
    s3, s4 = union("s3", one.s3_pairs), union("s4", one.s4_triples)
    second_layer = {
        j3: maps for j3 in one.scales if (maps := _second_layer(j3, plans, stacked)) is not None
    }
    wavelets = batch_wavelet_plan_single_domain([plan.wavelets for plan in plans], mask)
    spectrum = _spectrum(plans, mask)
    centring = CentringSingleDomain(
        # An element has a missing pixel: no mean is proved zero, and the windows are 0/1 maps.
        regime="weights",
        second_layer=MappingProxyType(
            {
                j3: means_over_maps(maps.windows, maps.arm_windows, maps.band_window, True)
                for j3, maps in second_layer.items()
            }
        ),
        lowpass=one.centring.lowpass,
    )
    return replace(
        one,
        wavelets=wavelets,
        moments=stacked.mean([plan.moments for plan in plans]),
        first_layer=MappingProxyType(first_layer),
        s3=MappingProxyType(s3),
        s4=MappingProxyType(s4),
        second_layer=MappingProxyType(second_layer),
        empty_scales=tuple(j for j in one.scales if j not in first_layer),
        empty_s3_pairs=tuple(p for p in one.s3_pairs if p not in s3),
        empty_s4_triples=tuple(t for t in one.s4_triples if t not in s4),
        centring=centring,
        # Every mean that no element has is in the three lists above, whatever left it out.
        one_pixel=(),
        zero_terms=(),
        spectrum=spectrum,
        elements=plans,
        _key=(wavelets, *one._key[1:4], spectrum),
    )


def _second_layer(
    j3: int, plans: Sequence[STPlanSingleDomain], stacked: _Stacked
) -> SecondLayerWindowsSingleDomain | None:
    """The second-layer maps of the scale ``j3`` that one element reads at least, and their windows
    in every element, ``(Nb, *level)``: that of the mean of the map alone, as in the plan of one
    element, empty where the element does not read the map. Two windows are the same when they are
    in every element."""
    held = [plan.second_layer.get(j3) for plan in plans]
    arms = tuple(sorted({j2 for maps in held if maps is not None for j2 in maps.arms}))
    if not arms:
        return None

    def of_arm(j2: int) -> NDArray[np.float64]:
        return stacked.weights(
            [
                plan.s4[(j2, j2, j3)] if maps is not None and j2 in maps.arms else None
                for plan, maps in zip(plans, held, strict=True)
            ]
        )

    with_band = any(key[1] == j3 for plan in plans for key in plan.s3)
    of_arms = [of_arm(j2) for j2 in arms]
    of_band = stacked.weights([p.first_layer.get(j3) for p in plans]) if with_band else None
    used = [*of_arms, *([] if of_band is None else [of_band])]
    distinct = list({id(w): w for w in used}.values())
    position = {id(w): i for i, w in enumerate(distinct)}
    return SecondLayerWindowsSingleDomain(
        arms=arms,
        windows=tuple(distinct),
        arm_windows=tuple(position[id(w)] for w in of_arms),
        band_window=None if of_band is None else position[id(of_band)],
    )


def _spectrum(
    plans: Sequence[STPlanSingleDomain], mask: NDArray[np.bool_]
) -> SpectrumEstimatorPlanCartesian | None:
    """The spectrum of the batch: one estimator, that of an element with missing pixels, which gives
    a complete element the values it has alone (maths.md M-MASK-BATCH, "The spectrum"). The
    numbers of valid pixels are per element, in the filters."""
    missing = mask.reshape(mask.shape[0], -1).any(axis=1)
    return plans[int(np.flatnonzero(missing)[0])].spectrum


class _Stacked:
    """The windows of a mean in every element, stacked once per distinct set of windows: the means
    of one element share theirs (``WaveletOperatorSingleDomain.mean_weights``)."""

    def __init__(self) -> None:
        self._found: dict[tuple[int, ...], NDArray[np.float64]] = {}

    def weights(self, of_elements: Sequence[MeanWeights | None]) -> NDArray[np.float64]:
        """``(Nb, *level)``, read-only: the window of each element, empty for ``None``."""
        key = tuple(0 if w is None else id(w.weights) for w in of_elements)
        if key not in self._found:
            shape = next(w.weights.shape for w in of_elements if w is not None)
            stacked = np.stack([np.zeros(shape) if w is None else w.weights for w in of_elements])
            stacked.flags.writeable = False
            self._found = {**self._found, key: stacked}
        return self._found[key]

    def mean(self, of_elements: Sequence[MeanWeights | None]) -> MeanWeights:
        """The weights of the mean whose weights in each element are ``of_elements``, ``None`` for
        an element that does not have it, which gets an empty window and the denominator 1."""
        one = next(w for w in of_elements if w is not None)
        counts = np.array([1.0 if w is None else w.denominator for w in of_elements])
        counts.flags.writeable = False
        return MeanWeights(
            level=one.level,
            border=one.border,
            border_end=one.border_end,
            weights=self.weights(of_elements),
            denominator=float(counts.max()),
            box=None,
            counts=counts,
        )
