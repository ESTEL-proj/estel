"""The wavelet operator of a tensor product, composed from those of its blocks (reference, §2.3;
transfer document, Part II, §12.5; maths.md M-NOT-TENSORPROD, M-W1-TENSORPROD, M-DEF-TENSORPROD;
task T3.1).

Internal, a :class:`~estel.wavelets._operator.WaveletOperator`, beside the
:class:`~estel.wavelets._operator.WaveletOperatorSingleDomain` of 1D, 2D and HEALPix data. A tensor
product of B blocks (``DataTensorProd``) has one J and one L per block, and its levels are
multi-indices d = (d₀, …, d_{B-1}): the field downsampled d_a times along block a
(M-NOT-TENSORPROD). Each block has the static part and the arrays of a Cartesian wavelet operator,
built for its geometry, its sizes and its ``pbc``
(:class:`~estel.wavelets._operator.WaveletPlanCartesian`,
:class:`~estel.wavelets._operator.WaveletFiltersCartesian`), a ``WaveletPlan`` and its
``WaveletFilters``; the operator of the tensor product holds them in block order and reads the
arrays of each block through the hooks of its filters (``_conv_tables``, ``_down_tables``), never
through a field of one geometry, and applies them along the axes of each block, through the hooks of
``DataTensorProd``, which dispatch to the geometry of the block:

* :meth:`WaveletOperatorTensorProd.apply`, the block convolution ψ⁽ᵃ⁾ ⋆_a of M-W1-TENSORPROD, at the
  level of the scale j_a in block a and at any level of the other blocks;
* :meth:`WaveletOperatorTensorProd.downsample`, one step along block a;
* :meth:`WaveletOperatorTensorProd.block_crop`, the border crop of block a of M-CROP; the crop of
  a map is the outer product of the crops of its blocks.

* :meth:`WaveletOperatorTensorProd.convolve`, the same convolution with its orientation right
  after the batch axis, as ``WaveletOperatorSingleDomain.apply`` places it, for the scattering loop;
* :meth:`WaveletOperatorTensorProd.lowpass`, the low-pass filter Φ⁽ᵃ⁾ of block a, the
  smoothing of the block without its stride at the level of its last wavelet scale, J_a - 1
  (maths.md M-LOWPASS, ``lowpass_level``).

The wavelet W_j of M-W1-TENSORPROD is the product of the block convolutions, applied block after
block in block order, block 0 first, as STL does; the scattering loop of task T3.2 composes
them (``estel.scattering._loop_tensor_prod``). Every block has its low-pass filter, whatever its
sizes (M-LOWPASS, "Tensor products": OP-34 removed; M-LP), and its plan goes down no further than
its wavelets need.

**Missing values** (LF8; maths.md M-MASK-TENSORPROD): the plan holds the mask m⁽⁰⁾ of the data
on the product grid (:attr:`WaveletPlanTensorProd.mask`), which may vary along any block; the
plans of the blocks hold none. The masks of the maps of the loop, and the reweighting maps of
their downsamplings, depend on the whole history of each map, block after block in block order:
:meth:`WaveletPlanTensorProd.mask_maps` builds them on demand, per history, on the product grid
(``estel.data._masks.MaskMapsTensorProd``: T_a with the τ_a of block a, Δ_a with its box E_a).
:meth:`WaveletOperatorTensorProd.downsample` and :meth:`WaveletOperatorTensorProd.lowpass` take
the maps of their step as an argument, cast by the filters of the loop, and apply them around the
plain step of the block (M-DOWN-MASK): the invalid inputs set to 0, the output reweighted.

**Defaults** (M-DEF-TENSORPROD): J_a = ⌊log₂ min N⁽ᵃ⁾⌋ - 2, the rule of Cartesian data, shared with
``_operator.py``, and L_a = 4 for a 2D block, 2 for a 1D block. **Arguments** (OP-83,
OP-8): J and L are lists with one entry per block, an entry ``None`` giving the default of the
block; they are validated when the operator is built, with the sizes of each block divisible
by 2^(J_a - 1) and, along a periodic block, more than 2^J_a pixels with a low-pass filter, at
least 2^J_a without (M-DATA-2D, "Size"), and the caller's lists are never modified.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .._config import FloatDType, default_device, default_dtype
from ..backend import _registry
from ..data._base import Data, DownsampleWeights
from ..data._masks import (
    BlockMaskRulesCartesianTensorProd,
    MaskMapsTensorProd,
    downsample_step_cartesian,
)
from ..data._static import StaticArray
from ..data._tensor_prod import DataTensorProd
from ._banks_cartesian import (
    KERNEL_SIZE_CARTESIAN,
    _check_size_cartesian,
    smoothing_kernel_cartesian,
)
from ._checks import _is_int
from ._operator import (
    Level,
    WaveletFilters,
    WaveletOperator,
    WaveletPlan,
    WaveletPlanCartesian,
    _check_scales_cartesian,
    _check_wavelet_cartesian,
    _wavelet_plan_cartesian,
)

# ---------------------------------------------------------------------- defaults


def default_block_orientations(geometry: type[Data]) -> int:
    """L_a = 4 for a 2D block, 2 for a 1D block, not 1 as for 1D data alone (maths.md
    M-DATA-TENSORPROD, M-DEF-TENSORPROD, M-W1-TENSORPROD)."""
    return 2 if geometry._geometry == "1d" else 4


# ---------------------------------------------------------------------- the static part


@dataclass(frozen=True, eq=False)
class WaveletPlanTensorProd(WaveletPlan):
    """The static part of the wavelet operator of a tensor product, a
    :class:`~estel.wavelets._operator.WaveletPlan`: the plans of its blocks, in block order, and
    the axes of each block. NumPy only, immutable and hashable; two plans
    are equal when they were built from the same parameters and the same static metadata of
    the data."""

    blocks: tuple[WaveletPlanCartesian, ...]
    """The plan of each block, built for its geometry, its sizes and its ``pbc``, without a
    mask: the mask is one map of the product grid, :attr:`mask`."""
    axes: tuple[tuple[int, ...], ...]
    """The axes of each block in the array ``(Nb, Nc, *spatial)``."""
    mask: NDArray[np.bool_] | None
    """The missing values of the data on the product grid, m⁽⁰⁾ of M-MASK-TENSORPROD, of the
    spatial shape (True = missing), read-only, or ``None``."""
    _key: tuple[Any, ...] = field(repr=False)

    def mask_maps(self) -> MaskMapsTensorProd | None:
        """The masks and the reweighting maps of the product grid per history (maths.md
        M-MASK-TENSORPROD; ``estel.data._masks.MaskMapsTensorProd``), built on demand and kept
        by the object returned, or ``None`` without missing values. NumPy: called when the plan
        of the loop is built."""
        if self.mask is None:
            return None
        rules = []
        first = 0
        for block in self.blocks:
            n_axes = block.ndim
            rules.append(
                BlockMaskRulesCartesianTensorProd(
                    axes=tuple(range(first, first + n_axes)),
                    kernel=smoothing_kernel_cartesian(n_axes),
                    footprint=(block.kernel_size,) * n_axes,
                    threshold=block.nan_threshold,
                    pbc=block.pbc,
                )
            )
            first += n_axes
        return MaskMapsTensorProd(self.mask, rules)

    @property
    def J(self) -> tuple[int, ...]:  # noqa: N802 (maths.md notation)
        """The number of scales of each block."""
        return tuple(b.J for b in self.blocks)

    @property
    def L(self) -> tuple[int, ...]:  # noqa: N802
        """The number of orientations of each block."""
        return tuple(b.L for b in self.blocks)

    @property
    def spatial_shape(self) -> tuple[int, ...]:
        """The spatial shape of the data at full resolution."""
        return tuple(n for b in self.blocks for n in b.spatial_shape)

    def level_shape(self, level: Level) -> tuple[int, ...]:
        """The spatial shape at the multi-index ``level``: each block at its own level."""
        self.check_level(level)
        return tuple(n for b, d in zip(self.blocks, level, strict=True) for n in b.level_shapes[d])

    def check_level(self, level: object) -> None:
        """Raise unless ``level`` is a multi-index level of this operator: one level per block,
        each one of the levels of its block, 0 … J_a - 1."""
        n = len(self.blocks)
        if not isinstance(level, tuple) or len(level) != n or not all(_is_int(d) for d in level):
            raise TypeError(
                f"level={level!r}: a level of a tensor product of {n} block(s) is a tuple of "
                f"{n} ints, one per block (maths.md M-NOT-TENSORPROD)."
            )
        for a, (plan, d) in enumerate(zip(self.blocks, level, strict=True)):
            if d not in plan.levels:
                raise ValueError(
                    f"level={level}: block {a} has the levels {plan.levels[0]} … "
                    f"{plan.levels[-1]} (J_{a} = {plan.J})."
                )

    def steps_static(
        self,
        maps: NDArray[np.float64],
        history: tuple[tuple[str, int], ...],
        steps: tuple[tuple[str, int], ...],
        masks: MaskMapsTensorProd | None,
    ) -> NDArray[np.float64]:
        """``steps`` in NumPy float64, in order, on ``maps`` ``(n, *level_shape)`` of the
        history ``history``, as the loop applies them: ``("down", a)`` a downsampling along
        block a, ``("phi", a)`` its low-pass filter Φ⁽ᵃ⁾, the same step without the stride
        (maths.md M-LOWPASS), each with the maps of :meth:`mask_maps` (``masks``, ``None``
        without missing values): the invalid inputs set to 0, the output reweighted
        (M-DOWN-MASK). For the checks of the plan when the operator is built."""
        found = np.asarray(maps, dtype=np.float64)
        for kind, a in steps:
            block = self.blocks[a]
            if kind not in ("down", "phi") or (kind == "phi" and not block.has_lowpass):
                raise ValueError(
                    "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                    f"steps_static: a step {(kind, a)!r} on a block "
                    f"{'with' if block.has_lowpass else 'without'} a low-pass filter: pass "
                    '("down", a), or ("phi", a) on a block with one (maths.md M-LOWPASS).'
                )
            axes = tuple(axis - 1 for axis in self.axes[a])  # (n, *spatial), not (Nb, Nc, …)
            if masks is None:
                valid, reweight = None, None
            elif kind == "down":
                valid, reweight = masks.step(history, a)
            else:
                valid, reweight = masks.phi_step(history, a)
            inputs = found if valid is None else np.where(valid, found, 0.0)
            out = downsample_step_cartesian(
                inputs,
                smoothing_kernel_cartesian(block.ndim),
                block.pbc,
                axes,
                decimate=kind == "down",
            )
            found = np.asarray(out if reweight is None else out * reweight, dtype=np.float64)
            history = (*history, (kind, a))
        return found

    def block_plan_cartesian(self) -> WaveletPlanCartesian:
        """The plan of 1D or 2D data that a tensor product of one block is: that of its block,
        with the mask of the product (maths.md M-NOT-TENSORPROD, "One block"). For the static
        check of the terms that are 0 whatever the data, which reads no wavelet bank, so the
        only Cartesian wavelet of 1.0.0 is given (M-LOWPASS, "Terms that are 0 whatever the
        data"). A product of two blocks or more raises."""
        if len(self.blocks) != 1:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"block_plan_cartesian: a tensor product of {len(self.blocks)} blocks is no 1D or "
                "2D data; only a product of one block is."
            )
        (block,) = self.blocks
        return _wavelet_plan_cartesian(
            block.geometry,
            block.spatial_shape,
            block.pbc,
            self.mask,
            block.J,
            block.L,
            "bump_steerable",
            block.kernel_size,
            lowpass=block.has_lowpass,
        )


def build_wavelet_plan_tensor_prod(
    data: DataTensorProd,
    J: Sequence[int | None] | None = None,  # noqa: N803 (maths.md notation)
    L: Sequence[int | None] | None = None,  # noqa: N803
    wavelet: str = "bump_steerable",
    *,
    kernel_size: int | None = None,
) -> WaveletPlanTensorProd:
    """The :class:`WaveletPlanTensorProd` of ``data``, with the J and L of each block; the values
    of ``data`` are not read. The defaults are those of M-DEF-TENSORPROD; the arguments are
    validated here, with the sizes of each block divisible by 2^(J_a - 1) (OP-8, OP-83) and long
    enough along a periodic block (M-DATA-2D, "Size"): more than 2^J_a pixels.

    Every block has its low-pass filter Φ⁽ᵃ⁾, at the level of its last wavelet scale, J_a - 1,
    without the stride (maths.md M-LOWPASS, "Tensor products": OP-34 removed; M-LP)."""
    if not isinstance(data, DataTensorProd):
        raise TypeError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            f"WaveletOperatorTensorProd takes a DataTensorProd, got {type(data).__name__}; for "
            "1D and 2D data, use WaveletOperatorSingleDomain."
        )
    _check_wavelet_cartesian(wavelet)
    specs = data._block_specs
    shapes = tuple(tuple(data.shape[a] for a in spec.axes) for spec in specs)
    n_blocks = len(specs)
    scales = _per_block(J, "J", n_blocks, ", ".join("2" for _ in specs))
    orientations = _per_block(
        L, "L", n_blocks, ", ".join(str(default_block_orientations(s.geometry)) for s in specs)
    )
    # The blocks are Cartesian in 1.0.0 (LF9): K of the Cartesian banks by default.
    size = _check_size_cartesian(KERNEL_SIZE_CARTESIAN if kernel_size is None else kernel_size)
    plans = []
    for a, (spec, shape, j_value, l_value) in enumerate(
        zip(specs, shapes, scales, orientations, strict=True)
    ):
        what = f"block {a} ({spec.geometry.__name__} of shape {shape})"
        n_scales = _check_scales_cartesian(
            j_value,
            shape,
            f"J_{a}",
            f"J[{a}]",
            what,
            tensor_prod=True,
            pbc=spec.pbc,
            kernel_size=size,
            pbc_label=f"pbc[{a}]",
        )
        n_orientations = _check_block_orientations(l_value, spec.geometry, what, a)
        # Every block has its low-pass filter, whatever its sizes: Φ⁽ᵃ⁾ at the level of its last
        # wavelet scale, without the stride (maths.md M-LOWPASS, "Tensor products": OP-34
        # removed; M-LP).
        plans.append(
            _wavelet_plan_cartesian(
                spec.geometry,
                shape,
                spec.pbc,
                None,
                n_scales,
                n_orientations,
                wavelet,
                size,
                lowpass=True,
            )
        )
    axes = tuple(spec.axes for spec in specs)
    static = None if data.mask is None else StaticArray(data.mask, bool)
    return WaveletPlanTensorProd(
        blocks=tuple(plans),
        axes=axes,
        mask=None if static is None else static.array,
        _key=(tuple(plans), axes, static),
    )


def _per_block(value: object, name: str, n_blocks: int, example: str) -> tuple[object, ...]:
    """``J`` or ``L`` as a tuple of ``n_blocks`` entries, one per block, ``None`` for a
    default; a copy, so that the caller's list is never modified (OP-83). ``example`` is a
    valid list, for the messages."""
    if value is None:
        return (None,) * n_blocks
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError(
            f"{name}={value!r}: a tensor product takes one {name} per block, as a list of "
            f"{n_blocks}, for example {name}=[{example}]; None, or an entry None, gives the "
            "default of the block (maths.md M-DATA-TENSORPROD, OP-83)."
        )
    if len(value) != n_blocks:
        raise ValueError(
            f"{name}={list(value)!r}: {len(value)} entry(ies) for {n_blocks} block(s); pass one "
            f"per block, for example {name}=[{example}], None for the default of a block "
            "(maths.md M-DATA-TENSORPROD, OP-83)."
        )
    return tuple(value)


def _check_block_orientations(value: object, geometry: type[Data], what: str, a: int) -> int:
    """L_a as an int: the default of the block if ``value`` is None, at least 1, and 1 or 2 for
    a 1D block (maths.md M-DATA-TENSORPROD, M-WAV-1D)."""
    if value is None:
        return default_block_orientations(geometry)
    if not _is_int(value):
        raise TypeError(
            f"L[{a}]={value!r}: the number of orientations of {what} is an integer ≥ 1, or None "
            "for its default (maths.md M-DATA-TENSORPROD)."
        )
    n = int(value)
    if geometry._geometry == "1d" and n not in (1, 2):
        raise ValueError(
            f"L[{a}]={n}: {what} has L = 1 or L = 2 (the default), the analytic wavelet and its "
            "conjugate (maths.md M-DATA-TENSORPROD, M-WAV-1D)."
        )
    if n < 1:
        raise ValueError(f"L[{a}]={n}: the number of orientations of {what} is at least 1.")
    return n


# ---------------------------------------------------------------------- the arrays


def build_wavelet_filters_tensor_prod(
    plan: WaveletPlanTensorProd, backend_name: str, dtype: FloatDType, device: Any
) -> tuple[WaveletFilters, ...]:
    """The arrays of each block of ``plan``: its wavelet bank and its smoothing kernel, on the
    backend ``backend_name``, cast once to ``dtype`` on ``device``."""
    return tuple(b._build_filters(backend_name, dtype, device) for b in plan.blocks)


# ---------------------------------------------------------------------- the operator


class WaveletOperatorTensorProd(WaveletOperator):
    """The wavelets of a tensor product, block by block: internal (transfer document, Part II,
    §12.5), a :class:`~estel.wavelets._operator.WaveletOperator` whose levels are multi-indices.

    ``WaveletOperatorTensorProd(data, J, L)`` builds the static part and, on the backend of
    ``data`` in the default dtype, the arrays.

    Parameters
    ----------
    data:
        A ``DataTensorProd``: its blocks, sizes, ``pbc`` and backend fix the operator; its
        values are not read.
    J:
        One number of scales per block, as a list; an entry ``None``, or ``J=None``, gives the
        default of the block, ⌊log₂ min N⁽ᵃ⁾⌋ - 2 (M-DEF-TENSORPROD).
    L:
        One number of orientations per block, as a list; by default 4 for a 2D block and 2 for
        a 1D block.
    wavelet:
        ``"bump_steerable"``, the only wavelets of 1.0.0.

    Every block has its low-pass filter, whatever its sizes (M-LOWPASS, M-LP).
    """

    __slots__ = ("_data", "_filters", "_plan")

    _data: DataTensorProd
    _plan: WaveletPlanTensorProd
    _filters: tuple[WaveletFilters, ...] | None

    def __init__(
        self,
        data: DataTensorProd,
        J: Sequence[int | None] | None = None,  # noqa: N803 (maths.md notation)
        L: Sequence[int | None] | None = None,  # noqa: N803
        wavelet: str = "bump_steerable",
        *,
        kernel_size: int | None = None,
    ) -> None:
        plan = build_wavelet_plan_tensor_prod(data, J, L, wavelet, kernel_size=kernel_size)
        filters = build_wavelet_filters_tensor_prod(
            plan, data.backend, default_dtype(), default_device()
        )
        self._bind(data, plan, filters)

    @classmethod
    def from_parts(
        cls,
        data: Data,
        plan: WaveletPlanTensorProd,
        filters: tuple[WaveletFilters, ...] | None = None,
    ) -> WaveletOperatorTensorProd:
        """The operator of a static part and its arrays, bound to ``data``, a
        ``DataTensorProd`` with the static metadata ``plan`` was built from: its class checked
        (the loop, in L2, knows the mother class only; reference, §2.4), no other validation and no
        conversion, so that it works inside traced code. Without ``filters``, the static rules
        only."""
        if not isinstance(data, DataTensorProd):
            raise TypeError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"WaveletOperatorTensorProd takes a DataTensorProd, got {type(data).__name__}; "
                "for 1D and 2D data, use WaveletOperatorSingleDomain."
            )
        new = cls.__new__(cls)
        new._bind(data, plan, filters)
        return new

    @property
    def plan(self) -> WaveletPlanTensorProd:
        """The static part."""
        return self._plan

    @property
    def filters(self) -> tuple[WaveletFilters, ...] | None:
        """The arrays of each block, or ``None`` for an operator bound to its static part
        only."""
        return self._filters

    @property
    def levels(self) -> tuple[Level, ...]:
        """The multi-index levels: every level of each block, with every level of the others,
        in lexicographic order (maths.md M-NOT-TENSORPROD)."""
        return tuple(itertools.product(*(b.levels for b in self._plan.blocks)))

    def level_shape(self, level: Level) -> tuple[int, ...]:
        """The spatial shape at the multi-index ``level``: each block at its own level."""
        return self._plan.level_shape(level)

    # ------------------------------------------------------------------ static rules

    def block_crop(
        self, block: int, level: int, border: int, end: int | None = None
    ) -> NDArray[np.float64]:
        """The border crop of block a = ``block`` alone at its level ``level`` (maths.md
        M-CROP), through the hook ``_crop_weights`` of the data: a NumPy float64 array of the
        shape of that block at that level, 0 on ``border`` pixels at the start of each of its
        axes and on ``end`` at its end, ``border`` too by default (two widths after a low-pass
        filter, M-LOWPASS, "Windows"), never reduced to fit the block (OP-13 removed): 0
        everywhere when the border leaves no pixel. The crop of a map is the outer product of
        those of its blocks; the scattering loop multiplies a map by them block by block. NumPy
        only: called when a plan is built."""
        return self._data._crop_weights(level, border, end, block=self._block(block, "block_crop"))

    # ------------------------------------------------------------------ pure functions

    def apply(self, x: Any, j: int, *, block: int, level: Level) -> Any:
        """ψ⁽ᵃ⁾_{j} ⋆_a x, the block convolution of maths.md M-W1-TENSORPROD along block a =
        ``block`` at its scale ``j``: complex, L_a orientations.

        ``x`` is ``(Nb, Nc, *O, *spatial)`` at the multi-index ``level``, whose entry for block
        a is the level of scale j in that block (d_a = j_a in 1.0.0) and whose other entries
        are any levels of their blocks, real or complex, with any axes ``O`` in between (the
        orientations of earlier blocks or of a first layer). The result is
        ``(Nb, Nc, *O, L_a, *spatial)``: the orientation of this convolution after those of
        the earlier blocks, so that the blocks applied in block order give the layout of
        M-W1-TENSORPROD, ``(Nb, Nc, L₀, …, L_{B-1}, *spatial)``. Calls the hook ``_conv`` of the
        block, with the bank of the block; the hook places the orientation right after the
        batch axis, as for single-domain data, and this method moves it in front of the spatial
        axes. Pure: nothing is modified, nothing depends on array values.
        """
        lead, spatial = self._split(x, level, "apply")
        out = self.convolve(x, j, block=block, level=level)  # (Nb, L_a, Nc, *O, *spatial)
        xp = _registry.backend_named(self._data.backend).xp
        # (Nb, L_a, Nc·O, *spatial) -> (Nb, Nc·O, L_a, *spatial) -> (Nb, Nc, *O, L_a, *spatial)
        n_spatial = len(spatial)
        out = xp.reshape(out, (lead[0], int(out.shape[1]), -1, *spatial))
        out = xp.permute_dims(out, (0, 2, 1, *range(3, 3 + n_spatial)))
        return xp.reshape(out, (*lead, self._plan.blocks[block].L, *spatial))

    def convolve(
        self, x: Any, j: int, *, block: int, level: Level, stride: int = 1, strided: bool = False
    ) -> Any:
        """ψ⁽ᵃ⁾_{j} ⋆_a x as :meth:`apply`, with the orientation of this convolution right after
        the batch axis, as ``WaveletOperatorSingleDomain.apply`` places it: ``x`` is
        ``(Nb, *O, *spatial)`` at the multi-index ``level``, with any axes ``O``, and the result is
        ``(Nb, L_a, *O, *spatial)``, without a transposition. The scattering loop of tensor
        products (task T3.2) chains these block after block, so that the orientations of the
        blocks come in reverse block order, ``(Nb, L_{B-1}, …, L₀, *O, *spatial)``; the loop
        orders the means it takes. With ``stride`` 2 the convolution is evaluated at the even
        positions of the axes of block a only (maths_step2.md M-STRIDE, the second layer of
        ``scattering._options``). With a stride, or ``strided`` (``x`` is a chain of a strided
        second layer), the shape of ``x`` is checked along block a alone, since the blocks before
        it are strided already. Pure."""
        plan, filters = self._plan, self._arrays("apply")
        a = self._block(block, "apply")
        block_plan = plan.blocks[a]
        if not _is_int(j) or not 0 <= j < block_plan.J:
            raise ValueError(
                f"apply(j={j!r}, block={a}): block {a} has the scales 0 … {block_plan.J - 1} "
                f"(J_{a} = {block_plan.J})."
            )
        along = a if stride != 1 or strided else None
        lead, spatial = self._split(x, level, "apply", minimum=1, block=along)
        expected = block_plan.scale_levels[j]
        if level[a] != expected:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"apply(j={j}, block={a}, level={level}): scale {j} of block {a} is computed at "
                f"level {expected} of that block, so pass a map whose level has d_{a} = "
                f"{expected}; bring it there with downsample(..., block={a}) first (maths.md "
                "M-W1-TENSORPROD)."
            )
        xp = _registry.backend_named(self._data.backend).xp
        flat = xp.reshape(x, (lead[0], -1, *spatial))
        if stride == 1:
            out = self._data._conv(flat, filters[a]._conv_tables(level[a]), level[a], block=a)
            return xp.reshape(out, (lead[0], block_plan.L, *lead[1:], *spatial))
        out = self._data._conv(
            flat, filters[a]._conv_tables(level[a]), level[a], block=a, stride=stride
        )
        found = tuple(int(n) for n in out.shape[len(out.shape) - len(spatial) :])
        return xp.reshape(out, (lead[0], block_plan.L, *lead[1:], *found))

    def lowpass(
        self,
        x: Any,
        level: Level,
        *,
        block: int,
        maps: tuple[Any, Any] | None = None,
        strided: bool = False,
    ) -> Any:
        """Φ⁽ᵃ⁾ x, the low-pass filter of block a = ``block`` (maths.md M-LOWPASS, "Tensor
        products"): the smoothing of block a at its level ``lowpass_level``, J_a - 1, that of its
        last wavelet scale, without the stride, so that the level is unchanged.

        ``x`` is ``(Nb, *O, *spatial)`` at the multi-index ``level``, whose entry for block a is
        ``lowpass_level``, real or complex (smoothed part by part); the result has its shape. With
        missing values, ``maps`` are those of the step, as for :meth:`downsample`: a step of
        M-DOWN-MASK without its stride (maths.md M-LOWPASS, "With a mask";
        M-MASK-TENSORPROD). ``strided``: ``x`` is a chain of a strided second layer
        (maths_step2.md M-STRIDE), whose shape is checked along block a alone, as for
        :meth:`convolve`. Pure."""
        plan, filters = self._plan, self._arrays("lowpass")
        a = self._block(block, "lowpass")
        block_plan = plan.blocks[a]
        if not block_plan.has_lowpass:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"lowpass(block={a}): block {a} has no low-pass filter, which every block of a "
                "tensor product has (maths.md M-LOWPASS, M-LP)."
            )
        if level[a] != block_plan.lowpass_level:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"lowpass(level={level}, block={a}): the low-pass filter of block {a} is applied "
                f"at its level {block_plan.lowpass_level}, the level of its last wavelet scale "
                f"(maths.md M-LOWPASS); bring the map there with downsample(..., block={a}) first."
            )
        lead, spatial = self._split(x, level, "lowpass", minimum=1, block=a if strided else None)
        return self._step(x, lead, spatial, level, a, filters[a], maps, decimate=False)

    def downsample(
        self,
        x: Any,
        level: Level,
        *,
        block: int,
        maps: tuple[Any, Any] | None = None,
        strided: bool = False,
    ) -> Any:
        """One downsampling step of ``x`` along block a = ``block``, from the multi-index
        ``level`` to the level with d_a + 1 (maths.md M-DOWN along the axes of block a,
        M-NOT-TENSORPROD); the other blocks keep their level.

        ``x`` is ``(Nb, Nc, *O, *spatial)`` at ``level``, real or complex; the result has the
        spatial shape of the new level. With missing values, ``maps`` holds the maps of the step
        of M-DOWN-MASK for the history of ``x`` (maths.md M-MASK-TENSORPROD;
        :meth:`WaveletPlanTensorProd.mask_maps`), backend arrays that broadcast over ``x`` and
        over the result: its valid input pixels, set to 0 elsewhere before the step, and the
        reweighting of its output. Calls the hook ``_downsample`` of the block, with the
        smoothing kernel of the block. ``strided``: ``x`` is a chain of a strided second layer
        (maths_step2.md M-STRIDE), whose shape is checked along block a alone, as for
        :meth:`convolve`. Pure.
        """
        plan, filters = self._plan, self._arrays("downsample")
        a = self._block(block, "downsample")
        lead, spatial = self._split(x, level, "downsample", minimum=1, block=a if strided else None)
        block_plan = plan.blocks[a]
        steps = block_plan.wavelet_levels[:-1]
        if level[a] not in steps:
            last = f"{steps[0]} … {steps[-1]}" if steps else "none"
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"downsample(level={level}, block={a}): block {a} is downsampled from its levels "
                f"{last} (J_{a} = {block_plan.J}); the step to the level of its low-pass filter "
                "is lowpass(..., block=a) (maths.md M-LP)."
            )
        return self._step(x, lead, spatial, level, a, filters[a], maps)

    def _step(
        self,
        x: Any,
        lead: tuple[int, ...],
        spatial: tuple[int, ...],
        level: Level,
        a: int,
        filters: WaveletFilters,
        maps: tuple[Any, Any] | None,
        *,
        decimate: bool = True,
    ) -> Any:
        """One smoothing step of ``x``, ``(*lead, *spatial)`` at ``level``, with its downsampling
        along block a, or without it (``decimate=False``, the low-pass filter): the hook
        ``_downsample`` of the block, with its smoothing kernel (``_down_tables``, or
        ``_lowpass_tables`` for the low-pass filter), on the
        leading axes after the batch axis flattened. With ``maps``, the step of M-DOWN-MASK: the
        invalid inputs selected out (a NaN there is never read, OP-27), the output reweighted,
        each map broadcast over ``x`` as it is, since a map of the product grid may differ from
        one map of ``x`` to another (the arms of the second layer, maths.md M-MASK-TENSORPROD)."""
        if (maps is None) != (self._plan.mask is None):
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback and "
                f"the mask of the data. WaveletOperatorTensorProd, a step along block {a} at level "
                f"{level}: pass the maps of the step (M-DOWN-MASK) exactly when the data have "
                "missing values (maths.md M-MASK-TENSORPROD)."
            )
        xp = _registry.backend_named(self._data.backend).xp
        if maps is not None:
            x = xp.where(maps[0], x, xp.zeros_like(x))
        flat = xp.reshape(x, (lead[0], -1, *spatial))
        tables = filters._down_tables if decimate else filters._lowpass_tables
        weights = DownsampleWeights(tables(level[a]))
        out = self._data._downsample(flat, weights, level[a], block=a, decimate=decimate)
        out = xp.reshape(out, (*lead, *tuple(out.shape[2:])))
        return out if maps is None else out * maps[1]

    def _arrays(self, function: str) -> tuple[WaveletFilters, ...]:
        if self._filters is None:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"WaveletOperatorTensorProd.{function}: this operator holds its static part "
                "only. Bind the arrays too: WaveletOperatorTensorProd.from_parts(data, plan, "
                "filters), with filters = build_wavelet_filters_tensor_prod(plan, backend, "
                "dtype, device)."
            )
        return self._filters

    def _block(self, block: object, function: str) -> int:
        n = len(self._plan.blocks)
        if not _is_int(block) or not 0 <= int(block) < n:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback and "
                "the blocks of the data. "
                f"WaveletOperatorTensorProd.{function}(block={block!r}): pass a block index, "
                f"0 ≤ block < {n}."
            )
        return int(block)

    def _split(
        self, x: Any, level: Level, function: str, minimum: int = 2, block: int | None = None
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The leading and the spatial shape of ``x``, a map ``(Nb, Nc, *O, *spatial)`` at the
        multi-index ``level`` (``(Nb, *O, *spatial)`` with ``minimum=1``); shapes are static, so
        the check works in traced code. With ``block``, the shape is checked along the axes of
        that block only: the other blocks may hold a strided second layer (M-STRIDE)."""
        expected = self._plan.level_shape(level)
        ndim = len(expected)
        shape = tuple(int(n) for n in x.shape)
        if block is None:
            same = shape[-ndim:] == expected
        else:
            # ``plan.axes`` counts from the batch axis of (Nb, Nc, *spatial); here from the spatial.
            checked = tuple(i - 2 for i in self._plan.axes[block])
            same = len(shape) >= ndim and all(shape[-ndim + i] == expected[i] for i in checked)
        if len(shape) < minimum + ndim or not same:
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback, "
                "the blocks and shape of the data, J and L. "
                f"WaveletOperatorTensorProd.{function}: the array has shape {shape}, but a map "
                f"at level {level} is (Nb, Nc, ..., {', '.join(str(n) for n in expected)}). "
                "Bring it to that level first, one downsample step per block and level."
            )
        return shape[:-ndim], shape[-ndim:]

    def __repr__(self) -> str:
        plan = self._plan
        names = ", ".join(b.geometry.__name__ for b in plan.blocks)
        return (
            f"WaveletOperatorTensorProd(J={list(plan.J)}, L={list(plan.L)}, blocks=[{names}], "
            f"spatial_shape={plan.spatial_shape}, pbc={list(self._data.pbc)}, "
            f"missing={0 if plan.mask is None else int(plan.mask.sum())})"
        )
