"""Cartesian data: ``DataCartesian``, ``Data1D`` and ``Data2D`` (reference, §2.3.1; transfer
document, Part II, §12.4; maths.md M-DATA-1D, M-DATA-2D).

The two classes share everything but the number of spatial axes and the threshold τ of a missing
fraction, 0.33 in 2D and 0.5 in 1D (maths.md M-DOWN-MASK-LINEAR, OP-12), as STL's 1D class, which
inherits from its 2D class (STL `2D+1D`, `STL_1D_Kernel_Torch`). What they share is the internal
class ``DataCartesian``: their geometry hooks ``_conv``, ``_downsample``, ``_crop_weights`` and
``_spectrum_grids``, written for any number of Cartesian axes, the same three along the axes of one
block of a tensor product, and the capability of being such a block. ``Data2D`` alone has the
pre-filter of syntheses, ``nyquist_filter`` (maths.md M-SYN-NYQ).
"""

from __future__ import annotations

import functools
import math
import warnings
from numbers import Integral
from typing import Any, ClassVar, cast

import numpy as np
from numpy.typing import NDArray

from ..backend import _registry
from ..backend._protocol import Backend, PadMode
from ._base import Data, DownsampleWeights, SpectrumGrids, _promote
from ._moments import _is_complex


class DataCartesian(Data):
    """The data of a regular Cartesian grid, the base of ``Data1D`` and ``Data2D`` (reference,
    §2.3.1): internal, never built itself. It holds what the two share, the construction from an
    array of the grid, the geometry hooks of filtering, downsampling and border crop, and their
    forms along the axes of one block of a tensor product (``DataTensorProd``, maths.md
    M-NOT-TENSORPROD); a subclass sets ``ndim``."""

    ndim: ClassVar[int]
    """The number of spatial axes, a class constant that each subclass sets."""

    _block_tensor_prod: ClassVar[bool] = False
    """Whether the class may be a block of a tensor product (maths.md M-DATA-TENSORPROD), a
    capability each class declares in its own body: ``DataTensorProd`` reads it there, never
    inherited, so that ``Data1D`` and ``Data2D`` are the blocks of ESTEL 1.0.0, and neither
    ``DataCartesian`` nor a subclass of them. HEALPix blocks come later (LF9)."""

    _has_spectrum: ClassVar[bool] = True

    # ------------------------------------------------------------------ construction

    @classmethod
    def _accepted_shapes(cls) -> str:
        """The shapes the constructor accepts, for error messages."""
        ndim = cls.ndim  # a class constant of DataCartesian
        spatial = ", ".join(f"N{i + 1}" for i in range(ndim)) if ndim > 1 else "N"
        return f"({spatial}), (Nc, {spatial}) or (Nb, Nc, {spatial})"

    def _meta(self) -> tuple[Any, ...]:
        """The static metadata of the geometry beyond the mask and ``pbc``, hashable: what
        :meth:`_from_parts` needs, with them, to rebuild an object of this class. A geometry
        with more metadata overrides it and :meth:`_set_meta`; Cartesian data have none."""
        return ()

    @classmethod
    def _meta_content(cls, meta: tuple[Any, ...]) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
        """The metadata ``meta`` of :meth:`_meta` for a file (``estel.io``): JSON parameters,
        and arrays by name, which :meth:`_example_from_content` reads back. 1D and 2D data have
        none."""
        return {}, {}

    @classmethod
    def _example_from_content(
        cls,
        n_channels: int,
        spatial_shape: tuple[int, ...],
        pbc: bool,
        content: dict[str, Any],
        arrays: dict[str, NDArray[Any]],
    ) -> Data:
        """An example of the data a file describes (``STStatistics.load``), zeros of one map of
        ``n_channels`` channels, built by the constructor, which checks it: the spatial shape,
        ``pbc``, the metadata of :meth:`_meta_content`, its JSON ``content``, and the plan's
        ``arrays`` by name, the mask (``"mask"``, when values are missing) and the arrays of
        :meth:`_meta_content`."""
        mask = arrays["mask"].astype(bool) if "mask" in arrays else None
        return cls(np.zeros((1, n_channels, *spatial_shape)), mask=mask, pbc=pbc)

    def _set_meta(self, meta: tuple[Any, ...]) -> None:
        """Set the metadata of :meth:`_meta` on a new object (from :meth:`_set`)."""
        if meta:
            raise TypeError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"{type(self).__name__} has no static metadata beyond its mask and pbc; got "
                f"{meta!r}. Pass meta=() or the _meta() of an object of the same class."
            )

    def _rebuild_advice(self) -> str:
        """The constructor call that builds an object like this one from a NumPy ``array``,
        for the messages."""
        return f"{type(self).__name__}(array, mask=data.mask, pbc=data.pbc)"

    # ------------------------------------------------------------------ geometry hooks

    def _spatial_axes(self) -> tuple[int, ...]:
        """The axes the geometry acts on: the last ``ndim`` axes of the array."""
        return tuple(range(2, 2 + self.ndim))

    def _check_array(self, x: Any, hook: str) -> None:
        """``x`` is an array of this object's backend with the axes ``(Nb, Nc, *spatial)``."""
        _registry.check_backend(self.backend, x, owner=f"{type(self).__name__}.{hook}")
        if len(x.shape) != 2 + self.ndim:
            raise ValueError(
                f"{type(self).__name__}.{hook}: the array has shape {tuple(x.shape)}; pass "
                f"(Nb, Nc, *spatial), with {self.ndim} spatial axis(es)."
            )

    @staticmethod
    def _padding_mode(pbc: bool) -> PadMode:
        """Circular if ``pbc``, replicate otherwise (maths.md M-CONV, M-DOWN)."""
        return "circular" if pbc else "replicate"

    def _conv(self, x: Any, tables: Any, level: int) -> Any:
        """Cartesian ``_conv``: pad by ⌊K/2⌋ on each side of every spatial axis, then correlate with
        each kernel (maths.md M-CONV, M-W1, OP-1). The ``tables`` are the kernel bank, and
        ``level`` does not matter: the Cartesian kernels are the same at every level (M-WAV-2D,
        M-WAV-1D). The filtering itself is :meth:`_conv_along`, on the spatial axes.
        """
        self._check_array(x, "_conv")
        return type(self)._conv_along(
            x,
            tables,
            axes=self._spatial_axes(),
            pbc=cast(bool, self.pbc),  # Cartesian data: one boolean
            backend=self.backend,
            owner=f"{type(self).__name__}._conv",
        )

    @classmethod
    def _conv_along(
        cls,
        x: Any,
        tables: Any,
        *,
        axes: tuple[int, ...],
        pbc: bool,
        backend: str,
        owner: str,
    ) -> Any:
        """The Cartesian filtering along ``axes`` of ``x``, contiguous and increasing, the
        ``cls.ndim`` axes of the geometry or of one block of a tensor product (transfer document,
        Part II, §12.4): padded and correlated along these axes only, every other axis carried
        through, none moved (maths.md M-CONV; M-NOT-TENSORPROD, the block convolution ⋆_a).

        A complex kernel on a real array is one real correlation, with the real and imaginary
        kernels stacked; on a complex array, four (reference, §3.1, rule 6; T3.5).
        The orientation axis, which the correlation inserts before ``axes[0]``, is read right after
        the batch axis, ``(Nb, L, Nc, ...)``, when the complex result is assembled: no further copy.
        """
        array_backend = _registry.backend_named(backend)
        xp = array_backend.xp
        kernels = tables
        if not _is_complex(xp, kernels) or len(kernels.shape) != len(axes) + 1:
            raise TypeError(
                f"{owner}: pass the complex wavelet bank of the geometry, shape "
                f"(L, {', '.join(['K'] * len(axes))}); got dtype {kernels.dtype} and shape "
                f"{tuple(kernels.shape)}."
            )
        widths = [(int(k) // 2, int(k) // 2) for k in kernels.shape[1:]]
        padded = array_backend.pad(x, widths, axes, cls._padding_mode(pbc))
        first = axes[0]
        n_l = int(kernels.shape[0])
        if _is_complex(xp, padded):
            # Four real calls on both backends, by the maintainer's decision (T3.5, #128): one call
            # on the real and imaginary parts stacked raises the peak memory on PyTorch by 23 % at
            # 64 x 64 x 32, though it gains on JAX. One call for the complex intermediate maps is
            # deferred to step 2a (LF62).
            k_re, k_im = xp.real(kernels), xp.imag(kernels)
            x_re, x_im = xp.real(padded), xp.imag(padded)

            def correlate(a: Any, k: Any) -> Any:
                return array_backend.conv_axes(a, k, axes)

            real = correlate(x_re, k_re) - correlate(x_im, k_im)
            imag = correlate(x_re, k_im) + correlate(x_im, k_re)
            # (Nb, Nc, ..., L, *block, ...) -> (Nb, L, Nc, ..., *block, ...)
            order = (0, first, *(i for i in range(1, len(real.shape)) if i != first))
            real, imag = xp.permute_dims(real, order), xp.permute_dims(imag, order)
            return array_backend.real_pairs_to_complex(xp.stack([real, imag], axis=-1))
        # A real array: one real call with the real and imaginary kernels stacked, (2L, K...).
        both_k = xp.concat([xp.real(kernels), xp.imag(kernels)], axis=0)
        y = array_backend.conv_axes(padded, both_k, axes)
        # (Nb, Nc, ..., 2L, *block, ...) -> (Nb, Nc, ..., 2, L, *block, ...) -> (Nb, L, Nc, ...,
        # *block, ..., 2): the real and imaginary parts become the pairs, with no copy before them.
        shape = tuple(int(n) for n in y.shape)
        y = xp.reshape(y, (*shape[:first], 2, n_l, *shape[first + 1 :]))
        rest = (i for i in range(1, len(y.shape)) if i not in (first, first + 1))
        return array_backend.real_pairs_to_complex(xp.permute_dims(y, (0, first + 1, *rest, first)))

    def _downsample(
        self, x: Any, weights: DownsampleWeights, level: int, *, decimate: bool = True
    ) -> Any:
        """Cartesian ``_downsample``: one step of maths.md M-DOWN, with the maps of ``weights`` when
        the data have missing values (M-DOWN-MASK-LINEAR); :meth:`_downsample_along`, on the spatial
        axes. ``level`` does not matter: the smoothing kernel is the same at every level. With
        ``decimate=False``, the low-pass filter Φ of M-LOWPASS: the same step without its stride.
        """
        self._check_array(x, "_downsample")
        return type(self)._downsample_along(
            x,
            weights,
            axes=self._spatial_axes(),
            pbc=cast(bool, self.pbc),  # Cartesian data: one boolean
            backend=self.backend,
            owner=f"{type(self).__name__}._downsample",
            decimate=decimate,
        )

    @classmethod
    def _downsample_along(
        cls,
        x: Any,
        weights: DownsampleWeights,
        *,
        axes: tuple[int, ...],
        pbc: bool,
        backend: str,
        owner: str,
        decimate: bool = True,
    ) -> Any:
        """One Cartesian downsampling step along ``axes`` of ``x``, contiguous and increasing, the
        axes of the geometry or of one block of a tensor product (maths.md M-DOWN,
        M-DOWN-MASK-LINEAR; M-NOT-TENSORPROD): every other axis is carried through, none moved. With
        ``decimate=False``, the same step at stride 1, whose output keeps the size of ``x``
        (M-LOWPASS, "Realisation"); it takes axes of any size.

        Invalid input pixels are set to 0 (selected out, so that a NaN there is never read and
        gives no NaN gradient, OP-27); the array is padded by ``(K-1)//2`` before and ``K//2``
        after each of ``axes`` (2 and 3 for the smoothing kernel, OP-2), circular if ``pbc``,
        replicate otherwise; correlated with the smoothing kernel at stride 2; then multiplied by
        the reweighting map. ``valid`` and ``reweight`` are maps of the spatial shape at the
        input and output levels, broadcast over the leading axes, each ``None`` where its part of
        the step is not done: without ``reweight`` the result is the numerator of
        M-DOWN-MASK-LINEAR, and without ``valid`` ``x`` is read as it is, a numerator; a tensor
        product passes none,
        its wavelet operator applies the maps of the product grid around this step. Complex arrays
        are downsampled part by part.
        """
        array_backend = _registry.backend_named(backend)
        xp = array_backend.xp
        kernel, valid, reweight = weights
        if len(kernel.shape) != len(axes):
            raise ValueError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"{owner}: the kernel has shape {tuple(kernel.shape)}; pass the smoothing kernel "
                f"of the geometry, smoothing_kernel_cartesian({len(axes)})."
            )
        sizes = tuple(int(x.shape[a]) for a in axes)
        if decimate and any(n % 2 for n in sizes):
            raise ValueError(
                f"{owner}: cannot downsample spatial shape {sizes}: every axis must be even at "
                "each level, so the sizes must be divisible by 2^(J-1) (maths.md M-DATA-2D, OP-8)."
            )
        if valid is not None:
            x = xp.where(valid, x, xp.zeros_like(x))
        widths = [((int(k) - 1) // 2, int(k) // 2) for k in kernel.shape]
        padded = array_backend.pad(x, widths, axes, cls._padding_mode(pbc))

        def step(a: Any) -> Any:
            return array_backend.conv_axes(a, kernel, axes, stride=2 if decimate else 1)

        if _is_complex(xp, padded):
            pair = xp.stack([step(xp.real(padded)), step(xp.imag(padded))], axis=-1)
            out = array_backend.real_pairs_to_complex(pair)
        else:
            out = step(padded)
        return out if reweight is None else out * reweight

    def _crop_weights(self, level: int, border: int, end: int | None = None) -> NDArray[np.float64]:
        """Cartesian ``_crop_weights``: :meth:`_crop_weights_along` on the spatial shape, the
        rectangle of maths.md M-CROP, never reduced: a width that leaves no pixel gives
        weights of 0 everywhere, an empty window (OP-3)."""
        return type(self)._crop_weights_along(
            self.shape[2:], level, border, end, owner=f"{type(self).__name__}._crop_weights"
        )

    @classmethod
    def _crop_weights_along(
        cls,
        shape: tuple[int, ...],
        level: int,
        border: int,
        end: int | None = None,
        *,
        owner: str,
    ) -> NDArray[np.float64]:
        """0 on ``border`` pixels at the start of every axis of the grid of full-resolution
        ``shape`` taken at ``level`` and on ``end`` pixels at its end, ``border`` too by default,
        1 elsewhere: the rectangle of maths.md M-CROP, on 1D and 2D data and on one block of a
        tensor product (STL ``_crop``), and that of the low-pass maps (M-LOWPASS, "Windows").

        A border is never reduced to fit the grid (the reduction of OP-13 is removed): one that
        leaves no pixel on the shortest axis (border + end ≥ its length) gives weights of 0
        everywhere, an empty window (OP-3).
        """
        if isinstance(level, bool) or not isinstance(level, Integral) or level < 0:
            raise ValueError(f"{owner}: level={level!r}; pass a level ≥ 0.")
        for name, width in (("border", border), ("end", border if end is None else end)):
            if isinstance(width, bool) or not isinstance(width, Integral) or width < 0:
                raise ValueError(
                    f"{owner}: {name}={width!r}; pass a width ≥ 0, in pixels at that level "
                    "(maths.md M-CROP)."
                )
        full = tuple(int(n) for n in shape)
        if any(n % 2 ** int(level) for n in full):
            raise ValueError(
                f"{owner}: the spatial shape {full} cannot be downsampled to level {level}: the "
                "sizes must be divisible by 2^level (maths.md M-DATA-2D, OP-8). Use a smaller "
                "level."
            )
        grid = tuple(n // 2 ** int(level) for n in full)
        before, after = int(border), int(border if end is None else end)
        if min(grid) <= before + after:
            return np.zeros(grid, dtype=np.float64)
        inner = np.ones(tuple(n - before - after for n in grid), dtype=np.float64)
        return np.pad(inner, (before, after))

    @classmethod
    def _spectrum_grids(cls, spatial_shape: tuple[int, ...]) -> SpectrumGrids:
        """Cartesian ``_spectrum_grids``: the modes of the half plane of the real FFT over the
        spatial axes, k_i in the order of the FFT along every axis but the last, 0 … ⌊N/2⌋ along the
        last one; their frequency in cycles per pixel, exact (maths.md §1.19, LF49); whether they
        are kept, 4 (k₁² N₂² + k₂² N₁²) ≤ N₁² N₂², in integers, so that a mode at 1/2 cycle per
        pixel is; and their weight, 2, or 1 where the last frequency is 0 or, for an even last
        size, N/2: a column that is its own mirror. Sizes even or odd (LF61). On 1D data the
        frequency is |k₁| / N, at most 1/2, so every mode is kept."""
        sizes = tuple(int(n) for n in spatial_shape)
        *leading, last = sizes
        half = np.arange(last // 2 + 1)
        ks = [
            np.concatenate([np.arange(0, (n + 1) // 2), np.arange(-(n // 2), 0)]) for n in leading
        ]
        along = np.meshgrid(
            *(k / n for k, n in zip((*ks, half), sizes, strict=True)), indexing="ij"
        )
        frequency = functools.reduce(np.hypot, along)
        # Σ_i (k_i / N_i)² ≤ 1/4, multiplied by 4 Π_i N_i².
        product = math.prod(n**2 for n in sizes)
        terms = (k**2 * (product // n**2) for k, n in zip((*ks, half), sizes, strict=True))
        squares = np.meshgrid(*terms, indexing="ij")
        kept = np.less_equal(4 * sum(squares[1:], squares[0]), product)
        columns = np.where((half == 0) | ((last % 2 == 0) & (half == last // 2)), 1.0, 2.0)
        return SpectrumGrids(frequency, kept, np.broadcast_to(columns, frequency.shape))

    def __repr__(self) -> str:
        n_missing = 0 if self._mask is None else int(self._mask.sum())
        return (
            f"{type(self).__name__}(shape={self.shape}, pbc={self._pbc}, "
            f"missing={n_missing}, backend={self._backend!r})"
        )


# ---------------------------------------------------------------------- the pre-filter of syntheses


def nyquist_mask(shape: tuple[int, int]) -> NDArray[np.bool_]:
    """The modes kept by the pre-filter (M-SYN-NYQ), on the full plane of ``fft2``: those within
    1/2 cycle per pixel, (k₁/N₁)² + (k₂/N₂)² ≤ 1/4, computed in integers, 4 (k₁² N₂² + k₂² N₁²) ≤
    N₁² N₂², so that a mode on the circle is kept; kᵢ are the integer frequencies of the discrete
    Fourier transform, -Nᵢ/2 included for even Nᵢ. They are the modes that the bins of the 2D
    spectrum read, with the mean (``DataCartesian._spectrum_grids``; M-PS-FREQ)."""
    n1, n2 = (int(n) for n in shape)
    k1, k2 = (np.concatenate([np.arange((n + 1) // 2), np.arange(-(n // 2), 0)]) for n in (n1, n2))
    squares = k1[:, None] ** 2 * n2**2 + k2[None, :] ** 2 * n1**2
    kept: NDArray[np.bool_] = 4 * squares <= n1**2 * n2**2
    return kept


def nyquist_filter(backend: Backend, x: Any) -> Any:
    """``x`` with its modes beyond 1/2 cycle per pixel set to 0, on the last two axes (M-SYN-NYQ;
    STL's ``apply_nyquist_filter``, which on a rectangle cuts at the mode number of the shorter
    side, OP-54): the real part of the inverse transform of the masked transform. The mask is
    static, built in NumPy from the spatial shape."""
    xp = backend.xp
    axes = (-2, -1)
    shape = (int(x.shape[-2]), int(x.shape[-1]))
    spectrum = xp.fft.fftn(x, axes=axes)
    kept = backend.asarray(nyquist_mask(shape), "bool", _registry.device_of(spectrum))
    filtered = xp.where(kept, spectrum, xp.zeros_like(spectrum))
    return xp.real(xp.fft.ifftn(filtered, axes=axes))


class Data2D(DataCartesian):
    """2D data, shape ``(Nb, Nc, N1, N2)``.

    ``Data2D(array, mask=None, *, pbc)``.

    Parameters
    ----------
    array : array_like
        As for :class:`estel.Data`. A 2D array is promoted to ``(1, 1, N1, N2)``, a 3D array to
        ``(1, Nc, N1, N2)`` (maths.md M-DATA-2D).
    mask : array_like or None
        As for :class:`estel.Data`.
    pbc : bool
        As for :class:`estel.Data`.
    """

    ndim: ClassVar[int] = 2
    """The number of spatial axes of the array, 2."""
    _geometry: ClassVar[str] = "2d"
    _block_tensor_prod: ClassVar[bool] = True

    def __init__(self, array: Any, mask: Any = None, *, pbc: bool) -> None:
        super().__init__(array, mask, pbc=pbc)

    def _nyquist_filter(self, x: Any) -> Any:
        """The pre-filter of M-SYN-NYQ: :func:`nyquist_filter` on the two spatial axes."""
        return nyquist_filter(_registry.backend_named(self._backend), x)


_LEADING_AXES = ("batch", "channel")
"""The values of ``leading_axis`` (``Data1D``; maths.md M-DATA-1D)."""


class Data1D(DataCartesian):
    """1D data, shape ``(Nb, Nc, N)``.

    ``Data1D(array, mask=None, *, pbc, leading_axis=None)``.

    Parameters
    ----------
    array : array_like
        As for :class:`estel.Data`. A 1D array is promoted to ``(1, 1, N)``; a 2D array is read
        as ``leading_axis`` says (maths.md M-DATA-1D, OP-29).
    mask : array_like or None
        As for :class:`estel.Data`.
    pbc : bool
        As for :class:`estel.Data`.
    leading_axis : {"batch", "channel"} or None
        What the first axis of a 2D array is: ``"batch"`` reads ``(Nb, N)``, Nb maps of one
        channel, promoted to ``(Nb, 1, N)``; ``"channel"`` reads ``(Nc, N)``, the Nc channels of
        one map, promoted to ``(1, Nc, N)``. With ``None``, the default, a 2D array is read as
        ``"channel"``, as in ESTEL 1.0.0, with a ``UserWarning`` that names this keyword. It
        applies to a 2D array only: given with a 1D or a 3D array, whose axes need no name, it
        raises.
    """

    ndim: ClassVar[int] = 1
    """The number of spatial axes of the array, 1."""
    _geometry: ClassVar[str] = "1d"
    _block_tensor_prod: ClassVar[bool] = True
    _nan_threshold: ClassVar[float] = 0.5 + 1e-9
    """τ of 1D data, 0.5, and the margin of its ties (maths.md M-DOWN-MASK-LINEAR, "The margin"):
    with the 1D smoothing kernel a missing fraction is often exactly 0.5, at the edge of a gap for
    example, and from the second step of a chain on its float64 value is 0.5 give or take 1e-16,
    on a side that depends on the order of the additions. The margin makes every such pixel
    valid."""

    def __init__(
        self, array: Any, mask: Any = None, *, pbc: bool, leading_axis: str | None = None
    ) -> None:
        self._build(array, mask, pbc, leading_axis)

    @classmethod
    def _accepted_shapes(cls) -> str:
        """The shapes the constructor accepts, for error messages: a 2D array with the keyword
        that names its first axis."""
        return (
            "(N), (Nb, Nc, N), and a 2D array with the keyword that names its first axis: "
            "(Nb, N) with leading_axis='batch', (Nc, N) with leading_axis='channel'"
        )

    @classmethod
    def _promote_array(cls, values: Any, leading_axis: str | None) -> Any:
        """``values`` promoted to ``(Nb, Nc, N)``, the first axis of a 2D array read as
        ``leading_axis`` says: the batch, ``(Nb, 1, N)``, or the channels, ``(1, Nc, N)``; without
        it, the channels, with a warning (maths.md M-DATA-1D, OP-29). The shape is checked
        first, so that an array ``Data1D`` cannot read raises the error of its shape."""
        promoted = _promote(values, cls)
        if leading_axis is not None and leading_axis not in _LEADING_AXES:
            raise ValueError(
                f"{cls.__name__}(leading_axis={leading_axis!r}): pass leading_axis='batch', for "
                "a 2D array of shape (Nb, N), or leading_axis='channel', for one of shape "
                "(Nc, N)."
            )
        shape = tuple(int(n) for n in values.shape)
        if len(shape) != 2:
            if leading_axis is not None:
                raise ValueError(
                    f"{cls.__name__}(leading_axis={leading_axis!r}): the array has shape "
                    f"{shape}, and leading_axis names the first axis of a 2D array only. A 1D "
                    "array is one map of one channel and a 3D array is (Nb, Nc, N): pass it "
                    "without leading_axis."
                )
            return promoted
        if leading_axis is None:
            n, size = shape
            warnings.warn(
                f"{cls.__name__}: the array has shape {shape}, and its first axis is read as "
                f"the {n} channel(s) of one map, (1, {n}, {size}), as in ESTEL 1.0.0 (maths.md "
                "OP-29). Say how to read it: leading_axis='channel' for the channels of one "
                f"map, or leading_axis='batch' for {n} map(s) of one channel, ({n}, 1, {size}).",
                UserWarning,
                stacklevel=4,  # the caller of Data1D(...): _promote_array, _build, __init__
            )
        if leading_axis != "batch":
            return promoted
        xp = _registry.current_backend().xp
        return xp.reshape(promoted, (shape[0], 1, shape[1]))
