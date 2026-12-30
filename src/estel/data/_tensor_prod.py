"""Tensor products of Cartesian geometries: ``DataTensorProd`` (transfer document, Part II, §12.4;
maths.md M-NOT-TENSORPROD, M-DATA-TENSORPROD).

A tensor-product field is one array whose spatial axes are those of its blocks, in block order:
``(Nb, Nc, *N⁽⁰⁾, …, *N⁽ᴮ⁻¹⁾)``, for example ``[Data2D, Data1D]`` for space and time. The
object **composes** the geometries of its blocks: a static description per block
(:class:`BlockSpecTensorProd`: its class, its axes, its ``pbc``), never a class created at run
time nor an assignment to ``__class__`` (reference, §2.4).

Its geometry hooks ``_conv``, ``_downsample`` and ``_crop_weights`` act on one block at a time,
named by ``block=a``: they dispatch to the geometry of that block, along that block's own axes
of the array, without moving any axis (no ``swapaxes``, unlike STL's ``_as_data_class_of``).
Like every hook of filtering and downsampling, only the wavelet operator calls them
(``estel.wavelets._operator_tensor_prod``; reference, §2.3, §2.4).

Missing values (LF8, M-MASK-TENSORPROD of ``docs/maths.md``; issue #357): the mask m⁽⁰⁾
is one map on the product grid, given as ``mask`` (a boolean array of the spatial shape, or a
list with one entry per block, read as their union) or read from the NaN of a single map, and
held, as for every geometry, as ``data.mask``, a read-only boolean array of the spatial shape. It
may vary along any block. The wavelet operator of the tensor product propagates it block after
block, in block order (``estel.data._masks.MaskMapsTensorProd``).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, ClassVar, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..backend import _registry
from ._base import (
    LEADING_AXES,
    Data,
    DownsampleWeights,
    _check_stray_nan,
    _frozen_mask,
    _mask_array,
    _promote_spatial,
    _StaticMask,
    _to_backend,
)
from ._cartesian import DataCartesian


class BlockSpecTensorProd(NamedTuple):
    """The static description of one block of a tensor product: hashable, compared by value,
    so that it is pytree metadata (reference, §2.3)."""

    geometry: type[DataCartesian]
    """The geometry of the block, ``Data2D`` or ``Data1D``."""
    axes: tuple[int, ...]
    """The axes of the block in the array ``(Nb, Nc, *spatial)``, contiguous and increasing."""
    pbc: bool
    """Whether the block is periodic."""


class DataTensorProd(Data):
    """A tensor product of Cartesian geometries, one array (maths.md M-DATA-TENSORPROD).

    Parameters
    ----------
    array : array_like
        The data, real-valued, as for :class:`estel.Data`: the spatial axes of the blocks, in
        block order, with no axis between them. An array with the spatial axes only is
        promoted to ``(1, 1, *spatial)``, one with a single leading axis to
        ``(1, Nc, *spatial)``; the result is ``(Nb, Nc, *spatial)``.
    blocks : sequence of type
        The geometries of the blocks, in axis order: a list of ``estel.Data2D`` and
        ``estel.Data1D``, in any order, for example ``[Data2D, Data1D]`` for space and time.
        A single block is accepted (maths.md OP-82).
    mask : array_like, list or None
        The missing values, True where a value is missing, one map shared by every batch
        element and channel (maths.md OP-26): a boolean array of the spatial shape, or a list
        with one entry per block, each a boolean array of the shape of that block or ``None``,
        read as their union, for example ``mask=[land, None]`` for ``[Data2D, Data1D]``. With
        two blocks or more, a bare array of the shape of one block is refused. If it is not
        given, it is read from the NaN of ``array``, for a single map only (``Nb = Nc = 1``).
        The mask may vary along any block (maths.md M-MASK-TENSORPROD). A mask with no missing
        pixel, a list of ``None`` included, is kept as a mask, with a warning: pass
        ``mask=None`` for data without missing values.
    pbc : sequence of bool
        Keyword only, as for ``Data2D``: one boolean per block, written explicitly, ``True``
        (periodic) or ``False`` (maths.md OP-4).
    """

    _geometry: ClassVar[str] = "tensor_prod"

    _has_spectrum: ClassVar[bool] = True
    """Its blocks give the frequencies of its modes, one hook ``_spectrum_grids`` per block
    (maths.md §3.13)."""

    __slots__ = ("_blocks",)

    _blocks: tuple[BlockSpecTensorProd, ...]

    def __init__(
        self,
        array: Any,
        blocks: Sequence[type[Data]],
        mask: Any = None,
        *,
        pbc: Sequence[bool],
    ) -> None:
        cls = type(self)
        geometries = _check_blocks(blocks)
        flags = _check_pbc(pbc, len(geometries))
        ndim = sum(g.ndim for g in geometries)
        backend_name = _registry.get_backend()
        values = _to_backend(array, backend_name, cls)
        values = _promote_spatial(values, ndim, cls.__name__, _accepted_shapes(geometries))
        backend = _registry.current_backend()
        specs = []
        first = 2
        for geometry, flag in zip(geometries, flags, strict=True):
            specs.append(
                BlockSpecTensorProd(geometry, tuple(range(first, first + geometry.ndim)), flag)
            )
            first += geometry.ndim
        nan = np.asarray(backend.to_numpy(backend.xp.isnan(values)), dtype=bool)
        found = _product_mask(mask, nan, tuple(specs), backend, cls)
        if found is not None and not found.any():
            warnings.warn(
                f"{cls.__name__}: the mask has no missing pixel. It is kept as a mask: the "
                "statistics take the path of missing values and equal those without a mask to "
                "rounding only. Pass no mask (mask=None) for data without missing values.",
                UserWarning,
                stacklevel=2,
            )
        self._set_blocks(values, tuple(specs), backend_name, found)

    # ------------------------------------------------------------------ construction

    def _set_blocks(
        self,
        array: Any,
        blocks: tuple[BlockSpecTensorProd, ...],
        backend: str,
        mask: NDArray[np.bool_] | None = None,
    ) -> None:
        # The pbc of the mother class is one boolean; a tensor product has one per block, held
        # by its blocks. The mask is that of the mother class, of the spatial shape.
        object.__setattr__(self, "_array", array)
        object.__setattr__(self, "_mask", mask)
        object.__setattr__(self, "_pbc", tuple(b.pbc for b in blocks))
        object.__setattr__(self, "_backend", backend)
        object.__setattr__(self, "_blocks", blocks)
        # Syntheses, the only use of the axes given, do not take tensor products.
        object.__setattr__(self, "_leading", LEADING_AXES)

    @classmethod
    def _from_blocks(
        cls,
        array: Any,
        blocks: tuple[BlockSpecTensorProd, ...],
        backend: str,
        mask: NDArray[np.bool_] | None = None,
    ) -> Data:
        """A new object from parts already validated: no conversion, no check of values, so
        that it works inside traced code."""
        new = cls.__new__(cls)
        new._set_blocks(array, blocks, backend, mask)
        return new

    def _like(self, array: Any) -> Data:
        return self._from_blocks(array, self._blocks, self._backend, self._mask)

    def _rebuild_advice(self) -> str:
        return "DataTensorProd(array, data.blocks, mask=data.mask, pbc=data.pbc)"

    # ------------------------------------------------------------------ accessors

    @property
    def ndim(self) -> int:
        """The number of spatial axes, those of every block."""
        return sum(len(b.axes) for b in self._blocks)

    @property
    def blocks(self) -> tuple[type[Data], ...]:
        """The geometries of the blocks, in axis order: ``Data2D`` and ``Data1D``."""
        return tuple(b.geometry for b in self._blocks)

    @property
    def pbc(self) -> tuple[bool, ...]:
        """Whether each block is periodic, one boolean per block."""
        return tuple(b.pbc for b in self._blocks)

    @property
    def _block_specs(self) -> tuple[BlockSpecTensorProd, ...]:
        """The static description of each block: its geometry, its axes and its ``pbc``."""
        return self._blocks

    # ------------------------------------------------------------------ pytree

    def _tree_flatten(self) -> tuple[tuple[Any], tuple[Any, ...]]:
        """The array is the only leaf; the blocks, the mask and the backend are static
        (reference, §2.3)."""
        mask = None if self._mask is None else _StaticMask(self._mask)
        return (self._array,), (self._blocks, self._backend, mask)

    @classmethod
    def _tree_unflatten(cls, aux: tuple[Any, ...], children: tuple[Any, ...]) -> Data:
        blocks, backend, mask = aux
        return cls._from_blocks(children[0], blocks, backend, None if mask is None else mask.mask)

    # ------------------------------------------------------------------ geometry hooks

    # Only the wavelet operator of a tensor product (``estel.wavelets._operator_tensor_prod``) calls
    # these hooks (reference, §2.3, §2.4). Each acts on one block, named by ``block``, at the level
    # ``level`` of that block, and dispatches to the geometry of the block, along its axes.

    def _conv(self, x: Any, tables: Any, level: int, *, block: int | None = None) -> Any:
        """The block convolution ⋆_a of maths.md M-NOT-TENSORPROD, a = ``block``: the filtering of
        the geometry of block a (M-CONV, or its 1D form), with the padding of that block, along
        the axes of that block only; ``tables`` are the wavelet bank of block a, and ``level``
        its level, which the Cartesian kernels do not depend on.

        ``x`` is ``(Nb, Nc, *spatial)``, real or complex, at any level of the other blocks; the
        result is complex, ``(Nb, L_a, Nc, *spatial)``, the orientation of this convolution
        right after the batch axis, as for single-domain data.
        """
        spec = self._spec(block, "_conv")
        self._check_array(x, "_conv")
        return spec.geometry._conv_along(
            x,
            tables,
            axes=spec.axes,
            pbc=spec.pbc,
            backend=self.backend,
            owner=f"DataTensorProd._conv (block {block})",
        )

    def _downsample(
        self,
        x: Any,
        weights: DownsampleWeights,
        level: int,
        *,
        decimate: bool = True,
        block: int | None = None,
    ) -> Any:
        """One downsampling step along block a = ``block``, from ``level`` to ``level + 1`` of
        that block (maths.md M-DOWN along the axes of block a, M-NOT-TENSORPROD): the other axes are
        carried through. With ``decimate=False``, the smoothing alone, every pixel kept
        (M-LOWPASS). ``weights`` holds the smoothing kernel of block a; with missing values,
        the wavelet operator of the tensor product applies the maps of M-DOWN-MASK of the step
        around this hook, since they are maps of the product grid, per history of the map
        (maths.md M-MASK-TENSORPROD), and passes the kernel only."""
        spec = self._spec(block, "_downsample")
        self._check_array(x, "_downsample")
        return spec.geometry._downsample_along(
            x,
            weights,
            axes=spec.axes,
            pbc=spec.pbc,
            backend=self.backend,
            owner=f"DataTensorProd._downsample (block {block})",
            decimate=decimate,
        )

    def _crop_weights(
        self, level: int, border: int, end: int | None = None, *, block: int | None = None
    ) -> NDArray[np.float64]:
        """The border crop of block a = ``block`` at its level ``level`` (maths.md M-CROP): a
        NumPy float64 array of the shape of block a at that level, 0 on ``border`` pixels at the
        start of each of its axes and ``end`` at its end, ``border`` too by default, never
        reduced to fit the block (OP-13 removed): a border that
        leaves no pixel gives 0 everywhere. The crop of the field is the outer product of those
        of its blocks."""
        spec = self._spec(block, "_crop_weights")
        return spec.geometry._crop_weights_along(
            tuple(self.shape[a] for a in spec.axes),
            level,
            border,
            end,
            owner=f"DataTensorProd (block {block})",
        )

    def _spec(self, block: object, hook: str) -> BlockSpecTensorProd:
        n = len(self._blocks)
        if block is None:
            raise TypeError(
                f"DataTensorProd.{hook} acts on one block at a time: pass block=a, with "
                f"0 ≤ a < {n} (maths.md M-NOT-TENSORPROD)."
            )
        if isinstance(block, bool) or not isinstance(block, int | np.integer):
            raise TypeError(f"DataTensorProd.{hook}(block={block!r}): pass an int, 0 ≤ a < {n}.")
        if not 0 <= int(block) < n:
            raise ValueError(
                f"DataTensorProd.{hook}(block={block}): this tensor product has {n} block(s), "
                f"0 … {n - 1}."
            )
        return self._blocks[int(block)]

    def _check_array(self, x: Any, hook: str) -> None:
        _registry.check_backend(self.backend, x, owner=f"DataTensorProd.{hook}")
        if len(x.shape) != 2 + self.ndim:
            raise ValueError(
                f"DataTensorProd.{hook}: the array has shape {tuple(x.shape)}; pass "
                f"(Nb, Nc, *spatial), with the {self.ndim} spatial axes of the blocks."
            )

    def __repr__(self) -> str:
        names = ", ".join(g.__name__ for g in self.blocks)
        n_missing = 0 if self._mask is None else int(self._mask.sum())
        return (
            f"DataTensorProd(shape={self.shape}, blocks=[{names}], pbc={list(self.pbc)}, "
            f"missing={n_missing}, backend={self._backend!r})"
        )


# ---------------------------------------------------------------------- validation


def _on_product_grid(
    entry: NDArray[np.bool_], spec: BlockSpecTensorProd, spatial: tuple[int, ...]
) -> NDArray[np.bool_]:
    """The mask ``entry`` of the block ``spec``, of the shape of that block, on the product grid
    of the spatial shape ``spatial``, constant along the other blocks: a read-only view."""
    first, last = spec.axes[0] - 2, spec.axes[-1] - 2
    shaped = np.reshape(entry, (*(1,) * first, *entry.shape, *(1,) * (len(spatial) - 1 - last)))
    return np.broadcast_to(shaped, spatial)


def _product_mask(
    mask: Any,
    nan: NDArray[np.bool_],
    specs: tuple[BlockSpecTensorProd, ...],
    backend: Any,
    cls: type[Data],
) -> NDArray[np.bool_] | None:
    """The mask m⁽⁰⁾ of M-MASK-TENSORPROD ("Data"), from ``mask`` (an array of the spatial
    shape, or a list of one entry per block, read as their union) or from the NaN of the array
    ``nan``, ``(Nb, Nc, *spatial)``, for a single map: a read-only boolean array of the spatial
    shape, or ``None`` without a mask. A bare array of the shape of one block, with two blocks or
    more, and NaN in several maps (LF54) are refused, saying what to pass."""
    spatial = tuple(int(n) for n in nan.shape[2:])
    shapes = tuple(tuple(spatial[i - 2] for i in spec.axes) for spec in specs)
    if mask is None:
        if not nan.any():
            return None
        if nan.shape[0] * nan.shape[1] > 1:
            raise ValueError(
                f"{cls.__name__}: the array has NaN and {nan.shape[0]} batch element(s) x "
                f"{nan.shape[1]} channel(s). The mask of a tensor product is one map shared by "
                "every batch element and channel (maths.md M-MASK-TENSORPROD); only 2D, 1D and "
                "HEALPix data take one mask per batch element. So it is read from the NaN "
                f"only for a single map. Pass it explicitly: mask=<boolean array of shape "
                f"{spatial}>, or a list with one entry per block, {_list_form(specs, shapes)}."
            )
        return _frozen_mask(nan.reshape(spatial), cls)
    if isinstance(mask, list | tuple):
        return _from_entries(mask, nan, specs, shapes, backend, cls)
    found = _mask_array(mask, backend, cls)
    if found.shape[1:] == spatial:
        raise ValueError(
            f"{cls.__name__}: the mask has shape {found.shape}, one map per batch element. 2D, 1D and "
            "HEALPix data take such masks (maths.md M-MASK-BATCH); a tensor product takes one map for "
            f"the batch (M-MASK-TENSORPROD). Pass an array of shape {spatial}, for example the union "
            "of the masks, or compute the elements apart."
        )
    if found.shape != spatial:
        hint = (
            " It has the shape of one block: with two blocks or more, give a mask of one block "
            f"as a list with one entry per block, {_list_form(specs, shapes)}."
            if len(specs) > 1 and found.shape in shapes
            else f" Pass an array of shape {spatial}, or a list with one entry per block, "
            f"{_list_form(specs, shapes)}."
        )
        raise ValueError(
            f"{cls.__name__}: the mask has shape {found.shape}, but the spatial shape of the "
            f"array is {spatial}.{hint}"
        )
    _check_stray_nan(nan, found, cls)
    return _frozen_mask(found, cls)


def _from_entries(
    mask: Sequence[Any],
    nan: NDArray[np.bool_],
    specs: tuple[BlockSpecTensorProd, ...],
    shapes: tuple[tuple[int, ...], ...],
    backend: Any,
    cls: type[Data],
) -> NDArray[np.bool_]:
    """The list form of ``mask``, one entry per block (a boolean array of the shape of that
    block, or ``None``), read as their union on the product grid (M-MASK-TENSORPROD, "Data"),
    as in :func:`_product_mask`."""
    if len(mask) != len(specs):
        raise ValueError(
            f"{cls.__name__}: the mask is a list of length {len(mask)}, read as one entry per "
            f"block, for {len(specs)} block(s). Pass one entry per block, "
            f"{_list_form(specs, shapes)}, or the mask of the spatial shape "
            f"{sum(shapes, ())} as a NumPy boolean array."
        )
    entries: list[NDArray[np.bool_] | None] = []
    for a, (entry, shape) in enumerate(zip(mask, shapes, strict=True)):
        if entry is None:
            entries.append(None)
            continue
        found = _mask_array(entry, backend, cls)
        if found.shape != shape:
            raise ValueError(
                f"{cls.__name__}: mask[{a}] has shape {found.shape}, but block {a} "
                f"({specs[a].geometry.__name__}) has shape {shape}. Pass a boolean array of "
                f"that shape, or None, for each block: {_list_form(specs, shapes)}."
            )
        entries.append(found)
    spatial = tuple(int(n) for n in nan.shape[2:])
    union = np.any(
        [
            _on_product_grid(entry, spec, spatial)
            for entry, spec in zip(entries, specs, strict=True)
            if entry is not None
        ],
        axis=0,
    )
    grid = np.asarray(np.broadcast_to(union, spatial), dtype=bool)
    _check_stray_nan(nan, grid, cls)
    return _frozen_mask(grid, cls)


def _list_form(specs: tuple[BlockSpecTensorProd, ...], shapes: tuple[tuple[int, ...], ...]) -> str:
    """The list form of ``mask``, for the messages: ``mask=[<…>, None]``, the entry of the first
    2D block, else of block 0, a boolean array of its shape."""
    at = next((a for a, spec in enumerate(specs) if spec.geometry.ndim == 2), 0)
    entries = [
        f"<boolean array of shape {shape}>" if a == at else "None" for a, shape in enumerate(shapes)
    ]
    return f"mask=[{', '.join(entries)}]"


def _check_blocks(blocks: object) -> tuple[type[DataCartesian], ...]:
    """The geometries of the blocks: a non-empty list of ``Data2D`` and ``Data1D``, the classes
    that declare the capability of a block, ``_block_tensor_prod``, in their own body."""
    example = "for example blocks=[estel.Data2D, estel.Data1D] for space and time"
    if isinstance(blocks, str) or not isinstance(blocks, Sequence):
        raise TypeError(
            f"DataTensorProd(blocks={blocks!r}): pass the geometries of the blocks as a list, "
            f"{example} (maths.md M-DATA-TENSORPROD)."
        )
    if not blocks:
        raise ValueError(f"DataTensorProd(blocks=[]): pass at least one block, {example}.")
    for index, block in enumerate(blocks):
        # The capability is read in the body of the class itself, never inherited: Data2D and
        # Data1D, and neither DataCartesian nor a subclass of them (reference, §2.3.1). Any class
        # of data may declare it (LF9: DataHealpix).
        accepted = (
            isinstance(block, type)
            and issubclass(block, Data)
            and block.__dict__.get("_block_tensor_prod", False) is True
        )
        if not accepted:
            raise TypeError(
                f"DataTensorProd: block {index} is {block!r}; each block is the class "
                "estel.Data2D or estel.Data1D, not an instance (maths.md M-DATA-TENSORPROD). "
                f"HEALPix blocks come later (LF9). Pass the classes, {example}."
            )
    return tuple(blocks)


def _check_pbc(pbc: object, n_blocks: int) -> tuple[bool, ...]:
    """One explicit boolean per block (maths.md OP-4)."""
    if isinstance(pbc, bool | np.bool_) or not isinstance(pbc, Sequence) or isinstance(pbc, str):
        raise TypeError(
            f"DataTensorProd(pbc={pbc!r}): pass one boolean per block, written explicitly, as "
            f"a list of {n_blocks}: for example pbc=[True, False] (maths.md OP-4)."
        )
    if len(pbc) != n_blocks:
        raise ValueError(
            f"DataTensorProd(pbc={list(pbc)!r}): {len(pbc)} value(s) for {n_blocks} block(s); "
            "pass one boolean per block (maths.md OP-4)."
        )
    for index, flag in enumerate(pbc):
        if not isinstance(flag, bool | np.bool_):
            raise TypeError(
                f"DataTensorProd: pbc[{index}] is {flag!r}; each block's pbc is True (periodic) "
                "or False, written explicitly (maths.md OP-4)."
            )
    return tuple(bool(flag) for flag in pbc)


def _accepted_shapes(geometries: tuple[type[DataCartesian], ...]) -> str:
    """The shapes the constructor accepts, for error messages."""
    names: list[str] = []
    for index, geometry in enumerate(geometries):
        names.extend(
            f"N{index}" if geometry.ndim == 1 else f"N{index}_{i + 1}" for i in range(geometry.ndim)
        )
    spatial = ", ".join(names)
    return f"({spatial}), (Nc, {spatial}) or (Nb, Nc, {spatial})"
