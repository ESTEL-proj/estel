"""The statistics of a batch whose elements do not all have the same coefficients (maths.md
M-MASK-BATCH; LF54): one mask per batch element, or a reference made with one.

Each element's statistics are those of that element alone. :class:`BatchStatistics` holds them as
such: one ``STStatistics`` of one map per element, in the layout of its own coefficients, and every
method of ``STStatistics`` reads or maps them one by one, then assembles the result. The table h
of the entry, which says what element has what coefficient, is these layouts: a coefficient that an
element lacks is nowhere in its buffer, so it is never divided by a missing sigma, and gives no NaN
to a value nor to a gradient; ``full_grid`` alone writes NaN there, as it does for one element.

After the loop, :func:`finish_batch` takes from the buffer of the batch (the coefficients that one
element has at least) those of each element, and normalises them (M-NORM) by the row of the
reference that is the element's.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..backend import _registry
from ..data._base import LEADING_AXES
from ..scattering._plan import STPlan, STPlanSingleDomain
from ._arrays import constant, dtype_name
from ._layout import Chunked, FloatMap, Layout, apply, chunk_index, flat_positions, make_map
from ._layout_cache import LayoutCache, keep_room
from ._normalization import _NormReference, as_constant, normalize
from ._statistics import (
    _NO_REDUCTION,
    STStatistics,
    _applied,
    _family_floats,
    _from_payload,
    _mask_positions,
    _vector_specs,
    _vector_tables,
    finish,
)

# ---------------------------------------------------------------------- the reference


@dataclass(frozen=True, eq=False)
class BatchReference:
    """The reference of ``norm="self"`` of a batch whose elements do not all have the same sigma:
    one reference of one row per element (maths.md M-MASK-BATCH, "Once normalised")."""

    rows: tuple[_NormReference, ...]

    @property
    def n_batch(self) -> int:
        return len(self.rows)


def _row(reference: _NormReference | BatchReference, element: int) -> _NormReference:
    """The reference of one row that normalises the batch element ``element``: its own, or the one
    row of a reference averaged over a batch or made from one map."""
    if isinstance(reference, BatchReference):
        return reference.rows[element if reference.n_batch > 1 else 0]
    if reference.n_batch == 1:
        return reference
    kept = slice(element, element + 1)
    return replace(
        reference,
        var=reference.var[kept],
        sigma=reference.sigma[kept],
        sigma_ps=None if reference.sigma_ps is None else reference.sigma_ps[kept],
    )


def check_batch_reference(
    reference: BatchReference, plan: STPlan, n_batch: int, dtype: Any
) -> None:
    """Raise unless ``reference`` can normalise a batch of ``n_batch`` elements by ``plan``: each
    row by the check of the plan (``STPlan._check_reference``), and one row, or one per element."""
    if reference.n_batch not in (1, n_batch):
        raise ValueError(
            f"the reference was computed for a batch of {reference.n_batch}, with one mask per "
            f"element, and the data have {n_batch} batch element(s): pass a reference of one map, "
            "of the same batch, or averaged over its batch, ref_batch_mean=True (maths.md M-NORM, "
            "M-MASK-BATCH)."
        )
    for row in reference.rows:
        plan._check_reference(row, 1, dtype)


# ---------------------------------------------------------------------- one element


@LayoutCache
def _element_map(whole: Layout, own: Layout) -> FloatMap:
    """The gather, from a buffer of ``whole``, the layout of the batch, of the coefficients that an
    element has, in ``own``, the layout of its statistics alone."""
    specs = []
    for grid in own.grids:
        flat = flat_positions(grid.chunks.astype(np.int64), grid.chunk_shape)
        sources = chunk_index(whole.grid(grid.name)).find(flat)
        if (sources < 0).any():
            raise RuntimeError(
                "an internal inconsistency of ESTEL: report it as a bug, with the masks and the "
                f"shape of the data, J and L. {grid.name}: a batch element has a coefficient that "
                "the statistics of the batch do not hold (maths.md M-MASK-BATCH)."
            )
        specs.append(Chunked(own.chunked(grid.name), sources[:, None], None))
    found = make_map(whole, specs)
    if found.layout != own:
        raise RuntimeError(
            "an internal inconsistency of ESTEL: report it as a bug, with the masks and the shape "
            "of the data, J and L. The coefficients taken from the batch are not in the layout of "
            "the element alone (maths.md M-MASK-BATCH)."
        )
    return found


@functools.lru_cache(maxsize=16)
def _held_floats(whole: Layout, owns: tuple[Layout, ...]) -> NDArray[np.bool_]:
    """``(Nb, n_floats)``, read-only: the floats of the buffer of the batch, in ``whole``, that
    each element has, in ``owns``: the table h of M-MASK-BATCH before the normalisation. Keyed by
    the layouts, never by the plan, which the cache would keep alive."""

    def row(own: Layout) -> NDArray[np.bool_]:
        parts = []
        for of_whole in whole.grids:
            shape = of_whole.chunk_shape
            flat = flat_positions(of_whole.chunks.astype(np.int64), shape)
            chunks = chunk_index(own.grid(of_whole.name)).find(flat) >= 0
            parts.append(np.repeat(chunks, of_whole.floats_per_kind[of_whole.kinds]))
        return np.concatenate(parts)

    rows = {own: row(own) for own in dict.fromkeys(owns)}
    held = np.stack([rows[own] for own in owns])
    held.flags.writeable = False
    return held


def _mean_over_elements(backend: Any, buffer: Any, plan: STPlanSingleDomain) -> Any:
    """``(1, n_floats)``: the mean of each coefficient of the buffer of the batch over the elements
    that have it, with equal weights (maths.md M-MASK-BATCH, "Means over the batch")."""
    xp = backend.xp
    held = _held_floats(plan._layout(), tuple(element._layout() for element in plan.elements))
    where = constant(backend, held, buffer)
    counts = constant(backend, held.sum(axis=0).astype(np.float64), buffer, dtype_name(buffer))
    total = xp.sum(xp.where(where, buffer, xp.zeros_like(buffer)), axis=0, keepdims=True)
    return total / counts


# ---------------------------------------------------------------------- after the loop


def finish_batch(
    buffer: Any,
    plan: STPlan,
    reference: _NormReference | BatchReference | None,
    standardization: tuple[Any, Any] | None,
    norm: str,
    ref_batch_mean: bool,
    leading: tuple[str, ...] = LEADING_AXES,
) -> BatchStatistics:
    """``statistics._statistics.finish`` for a batch whose elements do not all have the same
    coefficients: the raw ``buffer`` of the loop of ``plan``, ``(Nb, n_floats)``, is cut into the
    statistics of each element, in the layout of its own plan (``plan.elements``), and each is
    normalised by its row of the reference. With ``ref_batch_mean`` that row is the mean over the
    elements that have each coefficient (M-MASK-BATCH). Nothing is checked here."""
    backend_name = _registry.backend_of(buffer) or ""
    backend = _registry.backend_named(backend_name)
    n_batch = int(buffer.shape[0])
    keep_room(plan, n_batch)
    whole = plan._layout()
    plans: tuple[STPlan, ...] = plan.elements or (plan,) * n_batch
    batch_mean = None
    if norm == "self" and ref_batch_mean and isinstance(plan, STPlanSingleDomain):
        averaged = _mean_over_elements(backend, buffer, plan)
        batch_mean = plan._self_reference(backend, averaged, whole, True)
    found: list[STStatistics] = []
    for e, own_plan in enumerate(plans):
        own = buffer[e : e + 1]
        layout = own_plan._layout()
        if layout != whole:
            own = apply(backend, own, _element_map(whole, layout))
        removed = None
        if standardization is not None:  # per map, or (1, Nc) for the batch
            removed = tuple(a if int(a.shape[0]) == 1 else a[e : e + 1] for a in standardization)
        if batch_mean is None and norm != "ref":
            found.append(finish(own, own_plan, None, removed, norm, False, leading))
            continue
        row = batch_mean
        if row is None:
            if reference is None:
                raise RuntimeError(
                    "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                    'norm="ref" without a reference.'
                )
            row = as_constant(backend, _row(reference, e))
        values, normalised = normalize(backend, own, layout, row)
        found.append(
            STStatistics._create(
                values,
                normalised,
                own_plan,
                backend_name,
                norm=norm,
                ref_batch_mean=ref_batch_mean,
                reference=row,
                standardization=removed,
                leading=leading,
            )
        )
    return BatchStatistics._of(tuple(found), plan)


# ---------------------------------------------------------------------- the statistics


class BatchStatistics(STStatistics):
    """The ``STStatistics`` of a batch whose elements do not all have the same coefficients
    (maths.md M-MASK-BATCH): the statistics of each element alone, ``_elements``. Internal: its
    public type is ``STStatistics``, whose methods it has."""

    __slots__ = ("_elements",)

    _elements: tuple[STStatistics, ...]

    @classmethod
    def _of(cls, elements: tuple[STStatistics, ...], plan: STPlan) -> BatchStatistics:
        """The statistics of a batch from those of each element, in the order of the batch, and
        the plan of the batch. Reads no array, so that it works inside traced code."""
        new = cls.__new__(cls)
        one = elements[0]
        keep_room(plan, len(elements))
        for name, value in (
            ("_elements", elements),
            ("_plan", plan),
            ("_backend", one._backend),
            ("_norm", one._norm),
            ("_ref_batch_mean", one._ref_batch_mean),
            ("_reductions", one._reductions),
            ("_leading", one._leading),
        ):
            object.__setattr__(new, name, value)
        return new

    # What the methods of STStatistics read of one layout: the names, axes and coordinates of the
    # grids are those of every element, which differ by the coefficients they hold only.

    @property
    def _layout(self) -> Layout:  # type: ignore[override]
        return self._elements[0]._layout

    @property
    def _buffer(self) -> Any:
        """The buffer of the first element: its backend, dtype and device are those of all."""
        return self._elements[0]._buffer

    @property
    def _reference(self) -> _NormReference | BatchReference | None:  # type: ignore[override]
        rows = tuple(e._reference for e in self._elements if e._reference is not None)
        if not rows:
            return None
        return rows[0] if self._ref_batch_mean else BatchReference(rows)

    @property
    def _standardization(self) -> tuple[Any, Any] | None:  # type: ignore[override]
        found = [e._standardization for e in self._elements if e._standardization is not None]
        if not found:
            return None
        if self._plan.standardize == "batch":
            return found[0]
        xp = self._backend_object().xp
        return (
            xp.concat([mean for mean, _ in found], axis=0),
            xp.concat([std for _, std in found], axis=0),
        )

    def _mapped_elements(self, elements: Sequence[STStatistics]) -> BatchStatistics:
        return BatchStatistics._of(tuple(elements), self._plan)

    def full_grid(self, family: str) -> Any:
        xp = self._backend_object().xp
        return xp.concat([e.full_grid(family) for e in self._elements], axis=0)

    def select(self, family: str | Sequence[str] | None = None, **index: Any) -> STStatistics:
        return self._mapped_elements([e.select(family, **index) for e in self._elements])

    def reduce(self, **options: Any) -> STStatistics:
        return self._mapped_elements([e.reduce(**options) for e in self._elements])

    def to_vector(self, mask_st: Any = None) -> Any:
        backend = self._backend_object()
        xp = backend.xp
        specs = [_vector_specs(e._layout) for e in self._elements]
        tables = [
            _vector_tables(backend, spec, e._buffer)
            for spec, e in zip(specs, self._elements, strict=True)
        ]
        parts = [
            xp.reshape(_family_floats(backend, e._buffer, spec[k], table[k]), (-1,))
            for k in range(len(self._grids))
            for e, spec, table in zip(self._elements, specs, tables, strict=True)
        ]
        vector = xp.concat(parts, axis=0)
        if mask_st is None:
            return vector
        keep = _mask_positions(mask_st, int(vector.shape[0]))
        return xp.take(vector, constant(backend, keep, vector, "int32"), axis=0)

    def _to_loss_vector(
        self,
        *,
        keep_batch_dim: bool = False,
        mean_along_batch: bool = False,
        weights: dict[str, float] | None = None,
    ) -> Any:
        raise NotImplementedError(
            "the vector of the synthesis loss is not defined on statistics whose batch elements do "
            "not all have the same coefficients: their vectors are no rows of one array "
            "(maths.md M-MASK-BATCH). Syntheses with missing data come later (LF47); use "
            "to_vector()."
        )

    # ------------------------------------------------------------------ storage and pytree

    def _payload(self) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
        """The plan of the batch, whose mask is that of every element, then the payload of each
        element without its plan, which the plan of the batch gives back."""
        plan_content, plan_arrays = self._plan._content()
        arrays: dict[str, NDArray[Any]] = {
            "plan__cross_matrix": np.asarray(self._plan.cross_matrix),
            **{f"plan__{k}": v for k, v in plan_arrays.items()},
        }
        elements: list[dict[str, Any]] = []
        for e, statistics in enumerate(self._elements):
            own, content = statistics._payload()
            arrays = {
                **arrays,
                **{f"element{e}__{k}": v for k, v in own.items() if not k.startswith("plan__")},
            }
            elements.append({k: v for k, v in content.items() if k != "plan"})
        return arrays, {"plan": plan_content, "elements": elements}

    def _tree_flatten(self) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        return self._elements, (self._plan,)

    @classmethod
    def _tree_unflatten(cls, aux: tuple[Any, ...], children: tuple[Any, ...]) -> STStatistics:
        """Rebuild from :meth:`_tree_flatten`, without looking at the children, which a backend may
        replace by placeholders."""
        if all(isinstance(child, STStatistics) for child in children):
            return cls._of(tuple(children), aux[0])
        new = cls.__new__(cls)
        object.__setattr__(new, "_elements", tuple(children))
        object.__setattr__(new, "_plan", aux[0])
        return new

    def __repr__(self) -> str:
        lengths = [int(e._buffer.shape[1]) for e in self._elements]
        state = self._reductions
        return (
            f"STStatistics({', '.join(self._layout.names)}; norm={self._norm!r}"
            + (f", reductions={_applied(state, self._plan)}" if state != _NO_REDUCTION else "")
            + f", {len(self._elements)} batch elements with {min(lengths)} to {max(lengths)} real "
            f"numbers each, backend={self._backend!r})"
        )


_registry.register_pytree(
    BatchStatistics, BatchStatistics._tree_flatten, BatchStatistics._tree_unflatten
)


def batch_from_payload(
    arrays: dict[str, NDArray[Any]],
    on_backend: dict[str, Any],
    content: dict[str, Any],
    plan: STPlan,
) -> BatchStatistics:
    """The statistics of :meth:`BatchStatistics._payload`: those of each element, with its plan, one
    of ``plan.elements``, ``plan`` being built again from the parameters of the file."""
    n_batch = len(content["elements"])
    plans = plan.elements or (plan,) * n_batch
    found = []
    for e, (own_plan, own) in enumerate(zip(plans, content["elements"], strict=True)):
        prefix = f"element{e}__"
        found.append(
            _from_payload(
                {k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)},
                {k[len(prefix) :]: v for k, v in on_backend.items() if k.startswith(prefix)},
                own,
                own_plan,
            )
        )
    return BatchStatistics._of(tuple(found), plan)
