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
* :func:`remove_mean`: the mean of each map of the data removed, twice (M-COV);
* :func:`standardize`: STL's ``standardize`` with ``mean_field=False`` (M-MOM);
* :func:`standardize_batch`: the same with one mean and one standard deviation per channel for the
  whole batch (M-STD, "Over the batch").

The weights are 0 wherever a pixel does not enter the mean, so the values there must be finite:
the loop fills the missing pixels of the field with 0 before anything else (OP-27).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal, NamedTuple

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
"""The number of pixels of a block of :func:`gram_sum` in single precision."""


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
    is one product, and the products are added in double precision, then cast back. The blocks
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
    parts = [xp.astype(product(x, y), wide) for x, y in zip(of_a, of_b, strict=True)]
    return xp.astype(xp.sum(xp.stack(parts, axis=0), axis=0), a.dtype)


def _identity(x: Any) -> Any:
    return x


Standardization = bool | Literal["batch"]
"""What ``standardize`` says of an operator (maths.md M-STD): each map by its own mean and standard
deviation, no map, or every map of a batch by one mean and one standard deviation per channel."""


class Standardized(NamedTuple):
    """What :func:`standardize` and :func:`standardize_batch` return."""

    x: Any
    """The standardised data, ``(x - mean) / std``."""
    mean: Any
    """The mean removed, ``(Nb, Nc)``; ``(1, Nc)`` with the batch standardisation."""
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


def standardize_batch(
    x: Any,
    weights: Any,
    denominator: float,
    axes: Sequence[int],
    global_sum: Callable[[Any], Any] | None = None,
) -> Standardized:
    """The batch standardisation (maths.md M-STD, "Over the batch"; LF58): one μ and one sigma per
    channel for the whole batch, ``(1, Nc)``. μ is the batch mean of the means of the maps, and
    sigma² the batch mean of their second moments about μ; the result is (x - μ) / sigma. The
    arguments are those of :func:`standardize`. With one map it is :func:`standardize`, and as
    there the mean is removed twice."""
    xp = _registry.backend_object_of(x).xp
    total = _identity if global_sum is None else global_sum
    expand = (Ellipsis, *([None] * len(axes)))

    def batch_mean(y: Any) -> Any:
        return xp.mean(total(sum_valid(y, weights, axes)) / denominator, axis=0, keepdims=True)

    mean = batch_mean(x)
    centered = x - mean[expand]
    centered = centered - batch_mean(centered)[expand]
    var = total(cov_sum_valid(centered, centered, weights, axes)) / denominator
    std = xp.sqrt(xp.mean(var, axis=0, keepdims=True))
    return Standardized(x=centered / std[expand], mean=mean, std=std)
