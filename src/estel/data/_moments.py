"""Moments over valid pixels, the safe modulus and STL's regularised division (transfer document,
Part II, §12.4; maths.md M-NOT, M-MEAN, M-MOM, M-S1; task T2.4).

The internal functions of the mother class Data that the scattering loop calls: one
implementation for every geometry, written on the L0 protocol, functional and differentiable to
second order (reference, §3.2.3):

* :func:`modulus`: |z| with the double ``where`` of ``docs/agents/differentiation.md``, so that
  exact zeros (zero-filled missing pixels, constant regions) give no NaN in the gradients;
* :func:`divide`: STL's ``divide(x, y, epsilon, pow)``, ``x / (y + ε)^pow``, made safe where
  ``y + ε`` vanishes, used by the cross S1 terms with ``y = |x|``, ``pow = 1/2`` and an ε
  relative to each map (M-S1, M-S1-EPS);
* :func:`sum_valid` and :func:`cov_sum_valid`: the weighted sums of the means of M-NOT, before
  the division by their denominator, which the loop adds across the partitions of the data
  (``_global_sum``) and then divides. The weights are the windows of the plan
  (``MeanWeights``): missing pixels and border crops are weights, never boolean indexing (reference,
  §3.1.1). ``cov_sum_valid`` sums the raw second moment ``x · conj(y)``, as STL's ``cov`` (M-MOM,
  OP-11, OP-36);
* :func:`gram_sum`: the sums over the pixels of every product of two maps of a set, as one
  matrix product (maths_step2.md M-GRAM): the second-layer sums of a level;
* :func:`gram_sums_in_real` and :func:`gram_sums_by_pixel`: the same sums of complex maps, from one
  real product or pixel by pixel, where the backend is faster so (:func:`gram_way`);
* :func:`remove_mean`: the mean of each map of the data removed, twice (M-COV);
* :func:`standardize`: STL's ``standardize`` with ``mean_field=False`` (M-MOM).

The weights are 0 wherever a pixel does not enter the mean, so the values there must be finite:
the loop fills the missing pixels of the field with 0 before anything else (OP-27).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

from ..backend import _registry


def _is_complex(xp: Any, x: Any) -> bool:
    return bool(xp.isdtype(x.dtype, "complex floating"))


def modulus(x: Any) -> Any:
    """|x|, real, with the safe double ``where`` (reference, §3.2.3, rule 3).

    ``m = |x|² > 0; |x| = where(m, sqrt(where(m, |x|², 1)), 0 · |x|²)``: the values are those
    of ``abs`` up to rounding, and the first and second derivatives are finite at ``x = 0``
    (zero there), where those of ``abs`` are not. The branch ``0 · |x|²`` is 0, with zero first
    and second derivatives, wherever ``x`` is finite, and NaN where ``x`` is NaN, as ``abs``:
    a NaN field (a map of zero variance, standardised) gives NaN statistics, not 0. Works on
    real and complex arrays; the result has the real dtype matching ``x``.
    """
    xp = _registry.backend_object_of(x).xp
    if _is_complex(xp, x):
        re, im = xp.real(x), xp.imag(x)
        square = re * re + im * im
    else:
        square = x * x
    positive = square > 0
    root = xp.sqrt(xp.where(positive, square, xp.ones_like(square)))
    return xp.where(positive, root, 0 * square)


def divide(x: Any, y: Any, eps: Any, pow: float = 1.0) -> Any:
    """``x / (y + eps)^pow`` where ``y + eps > 0``, and ``0 · x`` elsewhere: the safe form of
    STL's regularised division (``divide(epsilon, pow)``), which the cross S1 takes with
    ``y = |x|``, ``pow = 1/2`` and an ``eps`` relative to each map (maths.md M-S1-EPS).

    ``y`` is real and non-negative (a modulus), and ``eps`` real and non-negative, a number or
    an array that broadcasts against ``y``; ``x`` may be complex. ``y + eps`` vanishes only where
    both do: with the ``eps`` of M-S1-EPS, on a map that is null over its whole window. The
    double ``where`` of :func:`modulus` gives 0 there, with zero first and second derivatives
    (reference, §3.2.3, rule 3): ``p = y + eps > 0``, and the result is
    ``where(p, x / where(p, y + eps, 1)^pow, 0 · x)``. The branch ``0 · x`` keeps a NaN of ``x``.
    Derivatives flow through ``eps`` as through ``x`` and ``y``.
    """
    xp = _registry.backend_object_of(x).xp
    if _is_complex(xp, y):
        raise TypeError("divide: the denominator is a modulus, real and non-negative.")
    total = y + eps
    positive = total > 0
    return xp.where(positive, x / xp.where(positive, total, xp.ones_like(total)) ** pow, 0 * x)


def crop(x: Any, window: Any) -> Any:
    """``x`` on the pixels of a window that is a rectangle: ``window`` is a tuple of slices,
    one per trailing (spatial) axis of ``x``. A view, no weights (maths.md M-WIN)."""
    return x[(Ellipsis, *window)]


def sum_valid(x: Any, weights: Any, axes: Sequence[int]) -> Any:
    """The sum of ``x`` over the pixels of a window, along ``axes``, the spatial axes: the
    numerator of a mean of M-NOT, ``sum(w · x) / sum(w)``, before the division by its
    denominator.

    ``weights`` is the window, in one of its three kinds (maths.md M-WIN; transfer document,
    Part III, §19.12, point 1): ``None``, every pixel, a plain sum; a tuple of slices, one per
    spatial axis, a sum over that slice; or the 0/1 array of the plan, ``sum(weights · x)``, for
    data with missing values. The three give the same value up to the order of the sum.

    The scattering loop sums first, adds the partial sums of every partition of the data (the
    identity in 1.0.0; ``estel.scattering._loop._global_sum``), then divides.
    """
    xp = _registry.backend_object_of(x).xp
    if weights is None:
        return xp.sum(x, axis=tuple(axes))
    if isinstance(weights, tuple):
        return xp.sum(crop(x, weights), axis=tuple(axes))
    return xp.sum(weights * x, axis=tuple(axes))


def cov_sum_valid(x: Any, y: Any, weights: Any, axes: Sequence[int]) -> Any:
    """The sum of ``x · conj(y)`` over the pixels of a window (see :func:`sum_valid`): the
    numerator of the raw second moment ``⟨x · conj(y)⟩`` (M-MOM). ``x`` and ``y`` have the same
    spatial shape."""
    xp = _registry.backend_object_of(x).xp
    if isinstance(weights, tuple):
        x, y, weights = crop(x, weights), crop(y, weights), None
    product = x * xp.conj(y) if _is_complex(xp, y) else x * y
    return sum_valid(product, weights, axes)


GRAM_BLOCK = 16384
"""The number of pixels of a block of :func:`gram_sum` in single precision. It must stay below
32,767: from there on, a batched product on PyTorch's MPS can give wrong values, silently, on
Apple's M1 and M2 with macOS 26 (https://github.com/pytorch/pytorch/issues/195163; LF102)."""


def gram_sum(a: Any, b: Any = None) -> Any:
    """The sums over the pixels of the products of the maps of ``a`` with the conjugates of
    those of ``b``, as a matrix product: ``G[..., p, q] = Σ_n a[..., p, n] · conj(b[..., q, n])``,
    that is ``a b^H`` (maths_step2.md M-GRAM). Without ``b``, the Gram matrix ``a a^H``.

    ``a`` is ``(..., P, n)`` and ``b`` ``(..., Q, n)``, both complex or both real (the maps'
    real and imaginary parts with 0/1 windows: M-COV), with their pixels flattened on the last
    axis; the result is ``(..., P, Q)``, in the dtype of ``a``. The maps are already zero outside
    their windows: no weight enters the product, and the sum of a pair runs over the intersection
    of its two windows.

    **Single precision.** One product over all the pixels would accumulate in the precision of
    the data. In single precision the pixels are cut in blocks of :data:`GRAM_BLOCK`, each block
    is one product, and the products are added in double precision, then cast back (on a device
    that has none, PyTorch's MPS, in single precision: ``_registry.sum_dtype``). The blocks
    are cut with ``unstack``, one operation whose derivative fills the gradient once, where a
    slice per block would fill it once per block. In double precision, and on a backend without
    double precision (JAX in its 32-bit mode), it is one product.
    """
    backend = _registry.backend_object_of(a)
    xp = backend.xp
    other = a if b is None else b
    is_complex = _is_complex(xp, a)

    def product(x: Any, y: Any) -> Any:
        transposed = xp.matrix_transpose(y)
        return backend.matmul(x, xp.conj(transposed) if is_complex else transposed)

    # Double precision; single precision on JAX in its 32-bit mode.
    wide = xp.result_type(xp.complex128 if is_complex else xp.float64)
    n = int(a.shape[-1])
    if a.dtype == wide or n <= GRAM_BLOCK:
        return product(a, other)
    count = n // GRAM_BLOCK
    head = count * GRAM_BLOCK

    def blocks(x: Any) -> list[Any]:
        whole = x if head == n else x[..., :head]
        cut = xp.reshape(whole, (*tuple(x.shape[:-1]), count, GRAM_BLOCK))
        tail = [] if head == n else [x[..., head:]]
        return [*xp.unstack(cut, axis=-2), *tail]

    of_a = blocks(a)
    of_b = of_a if b is None else blocks(b)
    accumulated = _registry.sum_dtype(a)  # ``wide``, or single precision on MPS
    parts = [xp.astype(product(x, y), accumulated) for x, y in zip(of_a, of_b, strict=True)]
    return xp.astype(xp.sum(xp.stack(parts, axis=0), axis=0), a.dtype)


COMPLEX_PRODUCT_LIMIT = 2048
"""The number of pixels above which :func:`gram_sums_in_real` is used on PyTorch's MPS: the size
from which PyTorch takes a slow kernel for a complex ``mm``
(https://github.com/pytorch/pytorch/issues/198182), and the fastest limit measured (LF102)."""
PIXEL_TABLE = 4_000_000
"""The most numbers in the table of :func:`gram_sums_by_pixel`, 32 MB in complex64; its gradient
builds two such tables."""


def gram_way(a: Any, n_others: int) -> Callable[[Any, Any, bool], tuple[Any, Any]] | None:
    """How the products of the complex maps ``a``, ``(..., P, n)``, with ``n_others`` maps are taken
    where the backend has a slow complex matrix product (``_registry.prefers_real_products``:
    PyTorch's MPS): :func:`gram_sums_in_real` above :data:`COMPLEX_PRODUCT_LIMIT` pixels; below,
    :func:`gram_sums_by_pixel` when the leading axes hold one entry, one map at one orientation of
    the band, where a product costs 2.5 ms whatever its size on an Apple M1 Pro (LF102), and the
    table of the products is small. ``None``: by :func:`gram_sum`, as on every other device."""
    if not _registry.prefers_real_products(a):
        return None
    *lead, p, n = (int(size) for size in a.shape)
    if n > COMPLEX_PRODUCT_LIMIT:
        return gram_sums_in_real
    small = p * n_others * n <= PIXEL_TABLE
    return gram_sums_by_pixel if small and all(size == 1 for size in lead) else None


def gram_sums_by_pixel(a: Any, b: Any = None, with_gram: bool = True) -> tuple[Any, Any]:
    """The results of :func:`gram_sums_in_real` without any matrix product: the maps multiplied
    pixel by pixel, every pair at once, then summed. For few pixels: the sums are plain ones, in the
    precision of the data, and the table holds ``P x (P + Q) x n`` numbers."""
    xp = _registry.backend_object_of(a).xp
    p = int(a.shape[-2]) if with_gram else 0
    kept = ([a] if with_gram else []) + ([] if b is None else [b])
    others = kept[0] if len(kept) == 1 else xp.concat(kept, axis=-2)
    found = xp.sum(a[..., :, None, :] * xp.conj(others)[..., None, :, :], axis=-1)
    return None if b is None else found[..., p:], found[..., :p] if with_gram else None


def gram_sums_in_real(a: Any, b: Any = None, with_gram: bool = True) -> tuple[Any, Any]:
    """``(a b^H, a a^H)``, the products of :func:`gram_sum` for complex ``a``, ``(..., P, n)``, and
    ``b``, ``(..., Q, n)``, from one real product; ``None`` in place of the first without ``b``,
    and of the second without ``with_gram``.

    The real and the imaginary parts are put side by side along the maps, once, and never
    along the pixels, whose blocks would double (:data:`GRAM_BLOCK`): with
    ``r = [Re a, Im a, Re b, Im b]``, both products are sums of four parts of ``[Re a, Im a] r^T``,
    whose left factor is a part of ``r``, not a copy. Every block of :data:`GRAM_BLOCK` pixels is in
    one batched product, and the pixels left over in a second; they are added as :func:`gram_sum`
    adds its blocks (``_registry.sum_dtype``)."""
    backend = _registry.backend_object_of(a)
    xp = backend.xp
    p, n = 2 * int(a.shape[-2]), int(a.shape[-1])
    parts = [xp.real(a), xp.imag(a)] + ([] if b is None else [xp.real(b), xp.imag(b)])
    rows = xp.concat(parts, axis=-2)
    first = 0 if with_gram else p  # the first row of the right factor
    count = n // GRAM_BLOCK
    head = count * GRAM_BLOCK

    def product(x: Any) -> Any:
        return backend.matmul(x[..., :p, :], xp.matrix_transpose(x[..., first:, :]))

    pieces: list[Any] = []
    accumulated = _registry.sum_dtype(rows)
    if count:
        whole = rows if head == n else rows[..., :head]
        cut = xp.reshape(whole, (*tuple(rows.shape[:-1]), count, GRAM_BLOCK))
        blocks = xp.astype(product(xp.moveaxis(cut, -2, -3)), accumulated)
        pieces.append(xp.sum(blocks, axis=-3))
    if head < n:
        pieces.append(xp.astype(product(rows[..., head:]), accumulated))
    total = xp.astype(pieces[0] if len(pieces) == 1 else pieces[0] + pieces[1], rows.dtype)
    half = p // 2

    def as_complex(start: int, size: int) -> Any:
        """``a c^H`` for the ``size`` maps c whose parts are the rows ``start`` on."""
        of_real = total[..., start : start + size]
        of_imag = total[..., start + size : start + 2 * size]
        real = of_real[..., :half, :] + of_imag[..., half:, :]
        imag = of_real[..., half:, :] - of_imag[..., :half, :]
        return backend.real_pairs_to_complex(xp.stack([real, imag], axis=-1))

    gram = as_complex(0, half) if with_gram else None
    return None if b is None else as_complex(p - first, int(b.shape[-2])), gram


def _identity(x: Any) -> Any:
    return x


class Standardized(NamedTuple):
    """What :func:`standardize` returns, and the standardisation of the target of a synthesis
    (``synthesis._init.standardize_target``)."""

    x: Any
    """The standardised data, ``(x - mean) / std``."""
    mean: Any
    """The mean removed, ``(Nb, Nc)``; ``(1, Nc)`` for a batch mean (a synthesis with
    ``mean_field``)."""
    std: Any
    """The standard deviation divided by, of the shape of ``mean``."""


class Centred(NamedTuple):
    """What :func:`remove_mean` returns."""

    x: Any
    """The data without their mean."""
    mean: Any
    """The mean μ, ``(Nb, Nc)``."""
    summed: Any
    """The sum of the data that gave μ, before ``total`` and the division, ``(Nb, Nc)``."""


def remove_mean(
    x: Any, weights: Any, denominator: float, axes: Sequence[int], total: Callable[[Any], Any]
) -> Centred:
    """Remove the mean μ = ⟨x⟩ of each map over the window ``weights``, twice (maths.md M-COV, "The
    data mean, first"). In single precision μ is rounded at the scale of the data, so x - μ keeps
    a mean r of that rounding, zero in exact arithmetic; r is removed in turn, its own rounding
    being negligible since it is small. The mean returned is μ, without r. ``x`` is
    ``(Nb, Nc, *spatial)``; ``total`` is applied to the two sums before their division
    (:func:`standardize`, ``global_sum``)."""
    expand = (Ellipsis, *([None] * len(axes)))
    summed = sum_valid(x, weights, axes)
    mean = total(summed) / denominator
    centred = x - mean[expand]
    residual = total(sum_valid(centred, weights, axes)) / denominator
    return Centred(x=centred - residual[expand], mean=mean, summed=summed)


def standardize(
    x: Any,
    weights: Any,
    denominator: float,
    axes: Sequence[int],
    global_sum: Callable[[Any], Any] | None = None,
) -> Standardized:
    """Remove the mean of each map and divide by its standard deviation (maths.md M-MOM; STL
    ``standardize`` with ``mean_field=False``).

    ``x`` is ``(Nb, Nc, *spatial)``, real, with the full-resolution weights of the plan
    (``plan.moments``). μ = ⟨x⟩, then sigma² = ⟨(x - μ)²⟩, both over the valid pixels, with
    population normalisation; the result is (x - μ) / sigma. μ and sigma are ``(Nb, Nc)``. The mean
    is removed twice, before sigma is taken (:func:`remove_mean`).
    ``global_sum``, applied to each weighted sum before its division, adds the partial sums of
    the partitions of the data (``estel.scattering._loop._global_sum``); none by default.
    """
    xp = _registry.backend_object_of(x).xp
    total = _identity if global_sum is None else global_sum
    expand = (Ellipsis, *([None] * len(axes)))
    centered, mean, _ = remove_mean(x, weights, denominator, axes, total)
    std = xp.sqrt(total(cov_sum_valid(centered, centered, weights, axes)) / denominator)
    return Standardized(x=centered / std[expand], mean=mean, std=std)
