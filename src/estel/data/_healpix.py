"""HEALPix data: ``DataHealpix`` (transfer document, Part II, §12.4; maths.md M-DATA-HEALPIX; task
T5.5, issue #166).

One pixel axis, NESTED ordering, on the full sky or on the partial sky of ``cell_ids``. The
resolution is ``depth`` = log₂ ``nside`` (rule A4): inferred from the number of pixels on a full
sky, required with ``cell_ids`` (maths.md OP-91); ``cell_ids`` strictly increasing (OP-90).
``pbc`` is not an argument: it is True on a full sky and False with ``cell_ids`` (M-DATA-HEALPIX).
The mask of missing values is read or checked as for the Cartesian classes (OP-26).

The geometry hooks apply the static tables of each level that the wavelet operator gives them
(``estel.wavelets._operator_healpix``), built in NumPy with the plan from the tables of
``estel.wavelets._tables_healpix`` (T5.1), whose layout they follow:

* ``_conv``: the stencils with ``gather_weighted``, the kernel of M-WAV-HEALPIX folded into
  them by the wavelet operator (task T5.7), so that ``gather_weighted`` gives the convolution as
  real pairs at once (M-CONV-HEALPIX; reference, §3.1, rule 6);
* ``_downsample``: the decimation with ``gather_weighted`` then ``segment_sum`` (M-DOWN-HEALPIX),
  normalised as M-DOWN-MASK with a mask;
* ``_crop_weights``: no border (M-MASK-HEALPIX), every pixel of the level.

The stencils are gathered by batches of :data:`_STENCIL_BATCH_ROWS` rows inside the L0
primitive (``gather_weighted``, ``batch_rows``; task T5.7), so that the interpolated values of
the stencils are never materialised whole (:func:`_stencil_rows`); the decimation, whose
gathered values are its output, is gathered at once (:func:`_decimation_rows`).

``data`` does not import ``wavelets``: the tables come in as :class:`ConvTablesHealpix` and
:class:`DownTablesHealpix`, named tuples of backend arrays, built by the wavelet operator.
"""

from __future__ import annotations

from numbers import Integral
from typing import Any, ClassVar, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from ..backend import _registry
from ._base import (
    Data,
    DownsampleWeights,
    _promote,
    _to_backend,
    _validate_mask,
)
from ._moments import _is_complex
from ._static import StaticArray

_PARTITION_ADVICE = (
    "partition is reserved for the MPI partition of step 2 (reference, §9.2; LF34): ESTEL 1.0.0 "
    "computes on the whole map, the full sky or the partial sky of cell_ids. Pass partition=None "
    "(the default)."
)


# ---------------------------------------------------------------------- tables of the hooks


class ConvTablesHealpix(NamedTuple):
    """The static tables of ``DataHealpix._conv`` at one level, backend arrays built by the
    wavelet operator from ``stencils_healpix`` and ``kernel_weights_healpix`` (transfer document,
    Part II, §12.5), the kernel of M-WAV-HEALPIX folded into the stencils (task T5.7): the
    convolution is ``gather_weighted`` with ``index`` and ``weight``, as real pairs.
    """

    index: Any
    """The positions of the pixels read, in the pixels of the level, int32, ``(L, Npix, 1, M)``:
    gauge, pixel, then the M distinct pixels a row reads, one row shared by the real and the
    imaginary parts."""
    weight: Any
    """Their weights, real, of the operator's dtype, ``(L, Npix, 2, M)``: the real part, then the
    imaginary part of the kernel, folded into the interpolation weights."""


class DownTablesHealpix(NamedTuple):
    """The static tables of one decimation step, ``DataHealpix._downsample`` from a level to the
    next: a CSR matrix sorted by coarse pixel, from ``decimation_healpix``."""

    index: Any
    """The positions of the fine pixels in the pixels of the level, int32, ``(nnz, 1, 1)``."""
    weight: Any
    """Their weights, real, of the operator's dtype, ``(nnz, 1, 1)``."""
    segment_ids: Any
    """The position of the coarse pixel of each entry, int32, ``(nnz, )``, non-decreasing."""


# ---------------------------------------------------------------------- pytree metadata


class _StaticCellIds(StaticArray):
    """``cell_ids`` as pytree metadata (:class:`StaticArray`): equal to another
    ``_StaticCellIds`` exactly when the pixels are equal (issue #166, decision 7).

    JAX hashes the static part of a pytree; a Python tuple of up to 196 608 integers would be
    slow to hash and compare, so the pixels are a read-only int64 array behind this wrapper. It
    also holds the number of pixels of every level, from 0 to ``depth``: the parents of the
    pixels of the level above, as the decimation gives them (M-DOWN-HEALPIX).
    """

    __slots__ = ("level_sizes",)

    def __init__(self, cell_ids: NDArray[np.int64], depth: int) -> None:
        super().__init__(cell_ids, np.int64)
        ids = self.array
        self.level_sizes = tuple(int(np.unique(ids >> (2 * d)).size) for d in range(depth + 1))

    @property
    def cell_ids(self) -> NDArray[np.int64]:
        """The NESTED pixels, read-only, ascending."""
        return self.array

    def at_level(self, level: int) -> NDArray[np.int64]:
        """The NESTED pixels of ``level``, ascending: the ancestors of :attr:`cell_ids`."""
        return np.unique(self.cell_ids >> (2 * level))

    def __repr__(self) -> str:
        return f"_StaticCellIds(n={self.cell_ids.size})"


# ---------------------------------------------------------------------- the class


class DataHealpix(Data):
    """HEALPix data, shape ``(Nb, Nc, Npix)``, NESTED ordering (maths.md M-DATA-HEALPIX).

    ``DataHealpix(array, mask=None, *, depth=None, cell_ids=None, partition=None)``.

    ``pbc`` is a read-only property, True on a full sky and False with ``cell_ids``.

    ``ndim`` is 1: it counts the spatial axes of the array, and the pixels lie on one axis,
    though the sphere is a 2D surface. Test the geometry with ``isinstance(data, DataHealpix)``,
    never with ``ndim``.

    Parameters
    ----------
    array : array_like
        The data, real: as for :class:`estel.Data`. ``(Npix,)`` is promoted to ``(1, 1, Npix)``
        and ``(Nc, Npix)`` to ``(1, Nc, Npix)``. The pixels are in the NESTED ordering.
    mask : array_like or None
        Optional boolean array ``(Npix,)``, True where a value is missing, shared by every batch
        element and channel. If it is not given, it is read from the NaN of ``array``, which must
        then hold a single map (maths.md M-DATA-HEALPIX, OP-26).
    depth : int or None
        log₂ ``nside`` of the map. On a full sky it is read from Npix = 12 · 4^depth, and may be
        given to check it; with ``cell_ids`` it is required (OP-91).
    cell_ids : array_like or None
        The NESTED indices of the pixels of a partial sky, integers, strictly increasing (OP-90),
        one per pixel; ``None`` (the default) for the full sky. ``cell_ids`` that cover the whole
        sphere, 12 · 4^depth of them, raise: omit them for a full sky (rule A6). With
        ``cell_ids``, ``pbc`` is False. Nothing marks the edge of a partial sky: the pixels near
        it enter every mean, and the low-pass terms of the scale J feel it more than the wavelet
        terms (maths.md M-LOWPASS, "HEALPix"; OP-50).
    partition : None
        Reserved for step 2 (LF34): ``None`` only.
    """

    ndim: ClassVar[int] = 1
    """The number of spatial axes of the array, 1: the pixels lie on one axis, though the sphere
    is a 2D surface."""
    _nan_threshold: ClassVar[float] = 0.33
    _geometry: ClassVar[str] = "healpix"

    __slots__ = ("_cell_ids", "_depth")

    _depth: int
    _cell_ids: _StaticCellIds | None

    def __init__(
        self,
        array: Any,
        mask: Any = None,
        *,
        depth: int | None = None,
        cell_ids: Any = None,
        partition: Any = None,
    ) -> None:
        cls = type(self)
        if partition is not None:
            raise ValueError(f"DataHealpix(partition={partition!r}): {_PARTITION_ADVICE}")
        backend_name = _registry.get_backend()
        values = _promote(_to_backend(array, backend_name, cls), cls)
        n_pix = int(values.shape[-1])
        if cell_ids is None:
            found_depth = _full_sky_depth(n_pix, depth)
            static_ids = None
        else:
            found_depth, ids = _partial_sky(cell_ids, depth, n_pix)
            static_ids = _StaticCellIds(ids, found_depth)
        backend = _registry.current_backend()
        nan = np.asarray(backend.to_numpy(backend.xp.isnan(values)), dtype=bool)
        full_mask = _validate_mask(mask, nan, values.shape, backend, cls)
        self._set(values, full_mask, static_ids is None, backend_name, (found_depth, static_ids))

    @classmethod
    def _accepted_shapes(cls) -> str:
        return "(Npix), (Nc, Npix) or (Nb, Nc, Npix)"

    # ------------------------------------------------------------------ construction

    def _meta(self) -> tuple[Any, ...]:
        """``(depth, cell_ids)``: the static metadata beyond the mask, ``cell_ids`` as its
        hashable wrapper (``None`` on the full sky)."""
        return (self._depth, self._cell_ids)

    def _set_meta(self, meta: tuple[Any, ...]) -> None:
        if len(meta) != 2:
            raise TypeError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"DataHealpix needs its depth and cell_ids to be rebuilt, got meta={meta!r}: "
                "pass the _meta() of a DataHealpix, data._meta(), to _from_parts."
            )
        depth, cell_ids = meta
        object.__setattr__(self, "_depth", depth)
        object.__setattr__(self, "_cell_ids", cell_ids)
        # pbc follows cell_ids, whatever was passed: True on the full sky only (M-DATA-HEALPIX).
        object.__setattr__(self, "_pbc", cell_ids is None)

    def _rebuild_advice(self) -> str:
        return "DataHealpix(array, mask=data.mask, depth=data.depth, cell_ids=data.cell_ids)"

    @classmethod
    def _meta_content(cls, meta: tuple[Any, ...]) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
        """``depth`` as a JSON parameter, and ``cell_ids`` as an int64 array on a partial sky."""
        depth, cell_ids = meta
        arrays = {} if cell_ids is None else {"cell_ids": np.asarray(cell_ids.cell_ids)}
        return {"depth": int(depth)}, arrays

    @classmethod
    def _example_from_content(
        cls,
        n_channels: int,
        spatial_shape: tuple[int, ...],
        pbc: bool,
        content: dict[str, Any],
        arrays: dict[str, NDArray[Any]],
    ) -> Data:
        """The example of the file built by the constructor, from its ``depth`` and its
        ``cell_ids``, which it checks; ``pbc`` must follow them (M-DATA-HEALPIX)."""
        example = cls(
            np.zeros((1, n_channels, *spatial_shape)),
            mask=arrays["mask"].astype(bool) if "mask" in arrays else None,
            depth=content["depth"],
            cell_ids=arrays.get("cell_ids"),
        )
        if example.pbc != pbc:
            raise ValueError(
                f"the file describes HEALPix data with pbc={pbc}, but its cell_ids give "
                f"pbc={example.pbc} (True on the full sky only, M-DATA-HEALPIX): the file is "
                "inconsistent; recompute the statistics and save them again."
            )
        return example

    # ------------------------------------------------------------------ accessors

    @property
    def pbc(self) -> bool:
        """True on a full sky, False on the partial sky of :attr:`cell_ids` (M-DATA-HEALPIX)."""
        return cast(bool, self._pbc)

    @property
    def depth(self) -> int:
        """log₂ ``nside`` of the map at full resolution."""
        return self._depth

    @property
    def cell_ids(self) -> NDArray[np.int64] | None:
        """The NESTED pixels of a partial sky, a read-only int64 array, ascending; ``None`` on
        the full sky."""
        return None if self._cell_ids is None else self._cell_ids.cell_ids

    def _n_pixels(self, level: int) -> int:
        """The number of pixels at ``level``: 12 · 4^(depth - level) on the full sky, the
        ancestors of :attr:`cell_ids` on a partial sky."""
        valid = isinstance(level, Integral) and not isinstance(level, bool)
        if not valid or not 0 <= level <= self._depth:
            raise ValueError(
                f"DataHealpix: level={level!r}; the levels of a map of depth {self._depth} are "
                f"0 … {self._depth}."
            )
        if self._cell_ids is None:
            return int(12 * 4 ** (self._depth - int(level)))
        return self._cell_ids.level_sizes[int(level)]

    # ------------------------------------------------------------------ geometry hooks

    def _conv(self, x: Any, tables: Any, level: int, *, stride: int = 1) -> Any:
        """The convolution of maths.md M-CONV-HEALPIX at ``level``, with the
        :class:`ConvTablesHealpix` of that level: ``(Nb, Nc, Npix)`` real or complex to
        ``(Nb, L, Nc, Npix)`` complex. A complex map is convolved part by part, two real
        applications; a real one, one (reference, §3.1, rule 6). ``stride`` is 1: HEALPix has
        no strided second layer (``scattering._options``)."""
        owner = "DataHealpix._conv"
        self._check_array(x, level, "_conv")
        if stride != 1:
            raise NotImplementedError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"{owner}: stride={stride!r}, but the strided second layer (maths_step2.md "
                "M-STRIDE) is a prototype of Cartesian data, 1D and 2D, which the plan of "
                "HEALPix data refuses when it is built."
            )
        if not isinstance(tables, ConvTablesHealpix):
            raise TypeError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"{owner}: pass the ConvTablesHealpix of the level, built by the wavelet "
                f"operator; got {type(tables).__name__}."
            )
        backend = _registry.backend_named(self._backend)
        xp = backend.xp
        if _is_complex(xp, x):
            re = _stencil_rows(backend, xp.real(x), tables)
            im = _stencil_rows(backend, xp.imag(x), tables)
            pairs = xp.stack(
                [re[..., 0] - im[..., 1], re[..., 1] + im[..., 0]], axis=-1
            )  # (Nb, Nc, L, Npix, 2)
        else:
            pairs = _stencil_rows(backend, x, tables)
        # (Nb, Nc, L, Npix, 2) -> (Nb, L, Nc, Npix, 2): the orientation after the batch axis.
        return backend.real_pairs_to_complex(xp.permute_dims(pairs, (0, 2, 1, 3, 4)))

    def _downsample(
        self, x: Any, weights: DownsampleWeights, level: int, *, decimate: bool = True
    ) -> Any:
        """One step of maths.md M-DOWN-HEALPIX, from ``level`` to ``level + 1``, with the
        :class:`DownTablesHealpix` of the step in ``weights.kernel``; normalised as M-DOWN-MASK
        with missing values: invalid input pixels set to 0 (never read, OP-27), then the
        reweighting 1 / (1 - f) of the output (M-MASK-HEALPIX). A complex map is decimated part by
        part. With ``decimate=False``, the low-pass filter Φ at ``level`` (M-LOWPASS, "HEALPix"):
        the same step with the tables of the smoothing without its decimation, whose output has
        the pixels of ``level``."""
        owner = "DataHealpix._downsample"
        self._check_array(x, level, "_downsample")
        tables, valid, reweight = weights
        if not isinstance(tables, DownTablesHealpix):
            raise TypeError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"{owner}: pass the DownTablesHealpix of the step in DownsampleWeights.kernel, "
                f"built by the wavelet operator; got {type(tables).__name__}."
            )
        if (valid is None) != (reweight is None):
            raise ValueError(
                f"{owner}: pass both the valid input pixels and the reweighting map (data with "
                "missing values), or neither."
            )
        backend = _registry.backend_named(self._backend)
        xp = backend.xp
        if valid is not None:
            x = xp.where(valid, x, xp.zeros_like(x))
        n_out = self._n_pixels(level + 1 if decimate else level)

        def step(a: Any) -> Any:
            return _decimation_rows(backend, a, tables, n_out)

        if _is_complex(xp, x):
            out = backend.real_pairs_to_complex(
                xp.stack([step(xp.real(x)), step(xp.imag(x))], axis=-1)
            )
        else:
            out = step(x)
        return out if reweight is None else out * reweight

    def _crop_weights(self, level: int, border: int, end: int | None = None) -> NDArray[np.float64]:
        """No border on HEALPix (maths.md M-MASK-HEALPIX, OP-50): 1 on every pixel of ``level``,
        whatever ``border`` and ``end``."""
        return np.ones(self._n_pixels(level), dtype=np.float64)

    def _nyquist_filter(self, x: Any) -> Any:
        """``x`` unchanged: ESTEL 1.0.0 synthesises full-sky HEALPix fields without a pre-filter
        (maths.md M-SYN-NYQ, OP-77). STL band-limits them through the spherical-harmonic
        transform of healpix-analyse (``apply_bandlimit``), which comes with LF24; the
        comparison with STL runs it with ``prefilter_Nyquist=False``."""
        return x

    def _check_array(self, x: Any, level: int, hook: str) -> None:
        """``x`` is an array of this backend, ``(Nb, Nc, Npix)`` at ``level``."""
        _registry.check_backend(self._backend, x, owner=f"DataHealpix.{hook}")
        expected = self._n_pixels(level)
        if len(x.shape) != 3 or int(x.shape[-1]) != expected:
            raise ValueError(
                f"DataHealpix.{hook}: the array has shape {tuple(x.shape)}; pass (Nb, Nc, Npix) "
                f"with the {expected} pixels of level {level}."
            )

    def __repr__(self) -> str:
        n_missing = 0 if self._mask is None else int(self._mask.sum())
        sky = "full sky" if self._cell_ids is None else f"{self._cell_ids.cell_ids.size} pixels"
        return (
            f"DataHealpix(shape={self.shape}, depth={self._depth}, {sky}, "
            f"missing={n_missing}, backend={self._backend!r})"
        )


# ---------------------------------------------------------------------- application of tables

_STENCIL_BATCH_ROWS = 1 << 14
"""Rows of the stencil tables (gauge, pixel) that ``gather_weighted`` interpolates at once
(task T5.7, issue #168): the values read, M per row and map (one row of index shared by the
real and imaginary parts), are materialised one batch at a time. An internal constant, not an
option (transfer document, Part IV, §22); STL's ``TorchConv`` works by 16384 pixels too."""


def _stencil_rows(backend: Any, x: Any, tables: ConvTablesHealpix) -> Any:
    """The convolution of the real map ``x``, ``(..., Npix)``, as real pairs
    ``(..., L, Npix, 2)`` (M-CONV-HEALPIX, step 4): ``gather_weighted`` with the stencils, the
    kernel folded into them. The rows are gathered by batches of :data:`_STENCIL_BATCH_ROWS`,
    inside ``gather_weighted`` (task T5.7)."""
    xp = backend.xp
    n_l, n, q, m = (int(s) for s in tables.weight.shape)
    z = backend.gather_weighted(
        x,
        -1,
        xp.reshape(tables.index, (n_l * n, 1, m)),
        xp.reshape(tables.weight, (n_l * n, q, m)),
        batch_rows=_STENCIL_BATCH_ROWS,
    )  # (..., L · Npix, 2)
    return xp.reshape(z, (*tuple(int(s) for s in z.shape[:-2]), n_l, n, q))


def _decimation_rows(backend: Any, x: Any, tables: DownTablesHealpix, num_segments: int) -> Any:
    """The decimation of the real map ``x``, ``(..., Npix)``, to its ``num_segments`` coarse
    pixels (M-DOWN-HEALPIX): ``gather_weighted`` then ``segment_sum``, not batched, since its
    gathered values are its output (task T5.7, issue #168)."""
    z = backend.gather_weighted(x, -1, tables.index, tables.weight)[..., 0]
    return backend.segment_sum(z, -1, tables.segment_ids, num_segments)


# ---------------------------------------------------------------------- validation


def check_depth(depth: object, *, minimum: int = 0, owner: str = "") -> int:
    """``depth``, log₂ ``nside``, as an int ≥ ``minimum``: the one check of a depth, for the
    data and for the tables of ``estel.wavelets._tables_healpix``. ``owner`` prefixes the
    messages (``"DataHealpix: "``)."""
    if isinstance(depth, bool) or not isinstance(depth, Integral):
        raise TypeError(
            f"{owner}depth={depth!r}: the depth is an integer, log2(nside), such as depth=4 for "
            "nside 16."
        )
    value = int(depth)
    if value < minimum:
        raise ValueError(
            f"{owner}depth={value}: the depth must be at least {minimum} here"
            + (" (a decimation goes from depth to depth - 1)." if minimum else " (nside 1).")
        )
    return value


def check_cell_ids(cell_ids: Any, depth: int, *, owner: str = "") -> NDArray[np.int64]:
    """``cell_ids`` as int64: a non-empty 1D array of integers within the 12 · 4^depth pixels of
    ``depth``, strictly increasing (maths.md OP-90). The one check of NESTED pixel indices, for
    the data and for the tables of ``estel.wavelets._tables_healpix``. ``owner`` prefixes the
    messages."""
    ids = np.asarray(cell_ids)
    if ids.ndim != 1 or ids.size == 0:
        raise ValueError(
            f"{owner}cell_ids has shape {ids.shape}: give a non-empty 1D array of NESTED pixel "
            "indices, or None for the full sky."
        )
    if not np.issubdtype(ids.dtype, np.integer):
        raise TypeError(
            f"{owner}cell_ids has dtype {ids.dtype}: give integer NESTED pixel indices, for "
            "example cell_ids.astype(np.int64)."
        )
    ids = ids.astype(np.int64)
    total = 12 * 4**depth
    if ids.min() < 0 or ids.max() >= total:
        raise ValueError(
            f"{owner}cell_ids holds pixels outside [0, {total}), the pixels of depth {depth} "
            f"(nside {1 << depth}): check depth and the NESTED indices."
        )
    if np.any(np.diff(ids) <= 0):
        raise ValueError(
            f"{owner}cell_ids must be strictly increasing (maths.md OP-90). Sort the pixels and "
            "the data together: order = np.argsort(cell_ids); cell_ids, array = "
            "cell_ids[order], array[..., order]; and remove repeated pixels."
        )
    return cast(NDArray[np.int64], ids)


def _partial_sky(cell_ids: Any, depth: object, n_pix: int) -> tuple[int, NDArray[np.int64]]:
    """The depth and the pixels of a partial sky of ``n_pix`` pixels: ``depth`` required
    (OP-91), ``cell_ids`` checked (OP-90), one per pixel, and not the whole sphere, which is a
    full sky given without ``cell_ids`` (rule A6). The whole sphere is tested last, so that
    a wrong depth or an unsorted sphere get their own message."""
    if depth is None:
        raise ValueError(
            "DataHealpix(cell_ids=...) needs depth, log2(nside) of the map: on a partial sky it "
            "cannot be read from the number of pixels (maths.md OP-91). Pass depth=4 for "
            "nside 16, for example."
        )
    owner = "DataHealpix: "
    found = check_depth(depth, owner=owner)
    ids = check_cell_ids(cell_ids, found, owner=owner)
    if ids.size != n_pix:
        raise ValueError(
            f"{owner}cell_ids has {ids.size} entries, but the array has {n_pix} pixels; pass "
            f"one NESTED index per pixel, shape ({n_pix},)."
        )
    total = 12 * 4**found
    if ids.size == total:
        raise ValueError(
            f"{owner}cell_ids has {total} entries, the whole sphere at depth {found} "
            f"(nside {1 << found}). A full sky is given without cell_ids: omit cell_ids (and "
            "depth, which is read from the number of pixels); cell_ids are for a partial sky."
        )
    return found, ids


def _full_sky_depth(n_pix: int, depth: object) -> int:
    """The depth of a full sky of ``n_pix`` pixels, 12 · 4^depth, checked against ``depth``
    when it is given (maths.md M-DATA-HEALPIX, OP-91)."""
    quarter = n_pix // 12
    found = (quarter.bit_length() - 1) // 2
    if n_pix % 12 or quarter != 4**found:
        raise ValueError(
            f"DataHealpix: {n_pix} pixels are not a full sky, 12 · 4^depth pixels (12, 48, 192, "
            "768, …). For a partial sky, pass cell_ids, the NESTED indices of the pixels, and "
            "depth (maths.md M-DATA-HEALPIX, OP-91)."
        )
    if depth is not None and check_depth(depth, owner="DataHealpix: ") != found:
        raise ValueError(
            f"DataHealpix(depth={depth}): the {n_pix} pixels are a full sky of depth {found} "
            f"(nside {1 << found}). Pass depth={found} or None, or cell_ids for a partial sky."
        )
    return found
