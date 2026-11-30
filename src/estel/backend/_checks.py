"""The argument checks of the primitives, written once for every backend (finding P1-02).

The contracts are in ``_protocol.py``. Every backend makes these checks in the same order,
with the same messages (which the conformance suite matches), so they live here, once. The
module imports no backend: what differs between backends, the array type and its dtypes, is
passed in. A neutral module, not a backend importing another (``backend/AGENTS.md``).

``ArrayChecks`` checks the arrays and their dtypes. A function named after a primitive
(``pad``, ``conv_axes``, ...) makes that primitive's other checks, on shapes and Python values,
once its arrays are checked; ``same_dtype``, ``normalized_axis``, ``normalized_axes`` and
``flat_index`` serve several of them, and ``already_registered`` writes the message of a
second pytree registration. One computation is neutral too, so it is here:
``gather_in_row_blocks``, the batching of ``gather_weighted`` by rows.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar

import numpy as np


class _Array(Protocol):
    """What these checks read of an array of any backend."""

    @property
    def dtype(self) -> object: ...

    @property
    def ndim(self) -> int: ...

    @property
    def shape(self) -> Sequence[int]: ...


A = TypeVar("A", bound=_Array)

# NumPy dtype kinds, from narrowest to widest: asarray may widen the kind, never narrow it.
KIND_RANK = {"b": 0, "u": 1, "i": 1, "f": 2, "c": 3}
PAD_MODES = ("circular", "replicate", "zeros")


# ------------------------------------------------------------------ arrays and dtypes


@dataclass(frozen=True)
class ArrayChecks(Generic[A]):
    """The checks of a backend's arrays: its array class (``type_name`` in messages) and its
    dtypes of each kind, as its arrays report them."""

    array_type: type[A]
    type_name: str
    real_dtypes: tuple[object, ...]
    complex_dtypes: tuple[object, ...]
    index_dtypes: tuple[object, ...]

    def array(self, x: object, what: str) -> A:
        if not isinstance(x, self.array_type):
            raise TypeError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"{what} must be a {self.type_name}, got {type(x).__name__}. Convert NumPy "
                "arrays with backend.asarray(np_array, dtype) first."
            )
        return x

    def real(self, value: object, what: str) -> A:
        x = self.array(value, what)
        if x.dtype in self.complex_dtypes:
            raise TypeError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"{what} is {x.dtype}, but this primitive takes real floating arrays. Split "
                "complex values into real and imaginary parts in L1 and make one call for each "
                "(Part I, §3.1, rule 6), or convert with complex_to_real_pairs."
            )
        if x.dtype not in self.real_dtypes:
            raise TypeError(f"{what} is {x.dtype}: pass a float32 or float64 array.")
        return x

    def floating(self, value: object, what: str) -> A:
        x = self.array(value, what)
        if x.dtype not in self.real_dtypes + self.complex_dtypes:
            raise TypeError(
                f"{what} is {x.dtype}: pass a floating array (float32, float64, complex64 or "
                "complex128)."
            )
        return x

    def index(self, value: object, what: str) -> A:
        x = self.array(value, what)
        if x.dtype not in self.index_dtypes:
            raise TypeError(f"{what} is {x.dtype}: index arrays must be int32 or int64.")
        return x

    def complex_to_real_pairs(self, value: object) -> A:
        z = self.array(value, "z")
        if z.dtype not in self.complex_dtypes:
            raise TypeError(
                "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
                f"z is {z.dtype}: complex_to_real_pairs takes complex64 or complex128."
            )
        return z

    # ------------------------------------------------------------ differentiation

    def real_primals(self, arrays: Sequence[object], what: str) -> None:
        named = [(f"{what}[{i}]", self.real(a, f"{what}[{i}]")) for i, a in enumerate(arrays)]
        if named:
            same_dtype(*named)

    def real_output(self, fn: Callable[..., Any]) -> Callable[..., A]:
        def checked(*args: Any) -> A:
            return self.real(fn(*args), "the output of fn")

        return checked

    def real_scalar(self, fn: Callable[..., Any]) -> Callable[..., A]:
        def checked(*args: Any) -> A:
            value = self.real(fn(*args), "the value of fn")
            if value.ndim != 0:
                raise ValueError(
                    f"fn returns shape {tuple(value.shape)}; it must return a 0-d real array. "
                    "Sum or reduce the output, or use vjp for a non-scalar function."
                )
            return value

        return checked


def same_dtype(*named: tuple[str, _Array]) -> None:
    dtypes = {x.dtype for _, x in named}
    if len(dtypes) > 1:
        detail = ", ".join(f"{name} is {x.dtype}" for name, x in named)
        raise TypeError(
            f"{detail}: floating inputs of one call must share one dtype, and no primitive "
            "converts them silently. Cast them to the operator's dtype when the plan is built."
        )


# ------------------------------------------------------------------ axes


def normalized_axis(axis: int, ndim: int) -> int:
    if not isinstance(axis, int) or isinstance(axis, bool):
        raise TypeError(f"axis {axis!r} must be a Python int.")
    if not -ndim <= axis < ndim:
        raise ValueError(f"axis {axis} is out of range for an array with {ndim} dimensions.")
    return axis % ndim


def normalized_axes(axes: Sequence[int], ndim: int) -> list[int]:
    normalized = [normalized_axis(a, ndim) for a in axes]
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"axes {list(axes)} repeat an axis: name each axis once.")
    return normalized


# ------------------------------------------------------------------ one primitive each


def asarray(np_array: Any, dtype: str, dtypes: Collection[str]) -> np.dtype[Any]:
    """The checks of ``asarray``; the NumPy dtype to convert to. ``dtypes``: the names the
    backend accepts."""
    if not isinstance(np_array, np.ndarray):
        raise TypeError(
            f"asarray takes a numpy.ndarray, got {type(np_array).__name__}. Arrays of a "
            "backend are converted at the Data boundary, not through asarray."
        )
    if dtype not in dtypes:
        raise ValueError(f"dtype {dtype!r} is not one of {sorted(dtypes)}.")
    target = np.dtype(dtype)
    source_rank = KIND_RANK.get(np_array.dtype.kind)
    if source_rank is None:
        raise TypeError(
            f"asarray cannot convert a NumPy array of dtype {np_array.dtype}: pass a "
            "boolean, integer, floating or complex array."
        )
    if source_rank > KIND_RANK[target.kind]:
        raise TypeError(
            f"asarray would cast {np_array.dtype} to {dtype}, which drops information "
            "silently (complex to real, floating to integer, anything to bool). Convert "
            "explicitly in NumPy first, if that is really intended."
        )
    return target


def pad(
    shape: tuple[int, ...], widths: Sequence[tuple[int, int]], axes: Sequence[int], mode: str
) -> list[int]:
    """The checks of ``pad`` on an array of this shape; the axes, normalized."""
    if mode not in PAD_MODES:
        raise ValueError(f"pad mode {mode!r} is not one of {PAD_MODES}.")
    if len(widths) != len(axes):
        raise ValueError(
            f"pad got {len(widths)} widths for {len(axes)} axes: give one (before, after) "
            "pair per axis."
        )
    norm_axes = normalized_axes(axes, len(shape))
    for axis, (before, after) in zip(norm_axes, widths, strict=True):
        n = shape[axis]
        if before < 0 or after < 0:
            raise ValueError(f"pad widths ({before}, {after}) must be non-negative.")
        if mode != "zeros" and n == 0:
            raise ValueError(f"{mode} padding of axis {axis} needs a non-empty axis.")
        if mode == "circular" and max(before, after) > n:
            raise ValueError(
                f"circular padding by ({before}, {after}) of axis {axis} of length {n} would "
                "wrap more than once. Reject this configuration when the plan is built "
                "(fewer scales, or a larger input)."
            )
    return norm_axes


def conv_axes(
    x_shape: tuple[int, ...],
    k_shape: tuple[int, ...],
    axes: Sequence[int],
    stride: int | Sequence[int],
) -> tuple[list[int], list[int], list[int], list[int]]:
    """The checks of ``conv_axes`` on the shapes of ``x`` and ``k``: the filtered axes,
    normalized, one stride per axis, their lengths and the kernel support."""
    norm_axes = normalized_axes(axes, len(x_shape))
    d = len(norm_axes)
    if d == 0:
        raise ValueError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            "conv_axes needs at least one axis to filter along."
        )
    first = norm_axes[0]
    if norm_axes != list(range(first, first + d)):
        raise ValueError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            f"conv_axes filters along contiguous, increasing axes; got {list(axes)}. Order "
            "the block's axes, or filter each block separately."
        )
    if len(k_shape) < d:
        raise ValueError(
            f"k has {len(k_shape)} dimensions, fewer than the {d} filtered axes: its shape is "
            "(*O, K_1, ..., K_d)."
        )
    strides = [stride] * d if isinstance(stride, int) else list(stride)
    if len(strides) != d:
        raise ValueError(f"give one stride, or one per filtered axis ({d}); got {strides}.")
    if any(s < 1 for s in strides):
        raise ValueError(f"strides must be at least 1; got {strides}.")
    sizes = list(x_shape[first : first + d])
    support = list(k_shape[len(k_shape) - d :])
    if any(n < kk for n, kk in zip(sizes, support, strict=True)):
        raise ValueError(
            f"the filtered axes have lengths {sizes}, smaller than the kernel support "
            f"{support}: pad x first, or use fewer scales."
        )
    return norm_axes, strides, sizes, support


def matmul(a: tuple[int, ...], b: tuple[int, ...]) -> None:
    if len(a) < 2 or len(b) < 2:
        raise ValueError(
            f"matmul takes arrays with at least two axes, (..., P, K) and (..., K, Q); got "
            f"shapes {a} and {b}. Add an axis of length 1 for a vector."
        )
    if a[-1] != b[-2]:
        raise ValueError(
            f"matmul contracts the last axis of a with the second to last of b; got shapes {a} "
            f"and {b}, whose lengths {a[-1]} and {b[-2]} differ."
        )
    try:
        np.broadcast_shapes(a[:-2], b[:-2])
    except ValueError as error:
        raise ValueError(
            f"matmul: the leading axes of shapes {a} and {b} do not broadcast; give them equal "
            "lengths or length 1."
        ) from error


def gather_weighted(
    x_shape: tuple[int, ...],
    axis: int,
    index_shape: tuple[int, ...],
    weight_shape: tuple[int, ...],
    batch_rows: int | None,
) -> int:
    """The checks of ``gather_weighted`` on the shapes of its arrays; the axis, normalized."""
    if (
        len(index_shape) != 3
        or len(weight_shape) != 3
        or index_shape[0] != weight_shape[0]
        or index_shape[2] != weight_shape[2]
        or index_shape[1] not in (1, weight_shape[1])
    ):
        raise ValueError(
            f"index {index_shape} and weight {weight_shape} must have one shape (P, Q, M), or "
            "index (P, 1, M) shared by the Q entries of each row: a padded CSR stencil."
        )
    ax = normalized_axis(axis, len(x_shape))
    if batch_rows is not None and batch_rows < 1:
        raise ValueError(f"batch_rows must be at least 1, or None for every row; got {batch_rows}.")
    return ax


def gather_in_row_blocks(
    gather_rows: Callable[[A, int, A, A], A],
    concatenate: Callable[[list[A], int], A],
    x: A,
    ax: int,
    index: Any,
    weight: Any,
    batch_rows: int | None,
) -> A:
    """``gather_weighted``, checked, by blocks of ``batch_rows`` rows of ``index`` and
    ``weight``, concatenated along ``ax``; at once when ``batch_rows`` is ``None`` or covers
    every row."""
    rows = int(index.shape[0])
    if batch_rows is None or batch_rows >= rows:
        return gather_rows(x, ax, index, weight)
    parts = [
        gather_rows(x, ax, index[begin : begin + batch_rows], weight[begin : begin + batch_rows])
        for begin in range(0, rows, batch_rows)
    ]
    return concatenate(parts, ax)


def segment_sum(
    shape: tuple[int, ...], axis: int, ids_shape: tuple[int, ...], num_segments: int
) -> int:
    """The checks of ``segment_sum`` on the shapes of ``x`` and ``segment_ids``; the axis,
    normalized."""
    if num_segments < 0:
        raise ValueError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            f"num_segments must be non-negative; got {num_segments}."
        )
    ax = normalized_axis(axis, len(shape))
    if ids_shape != (shape[ax],):
        raise ValueError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            f"segment_ids has shape {ids_shape}; it needs one id per entry of axis {ax}, shape "
            f"({shape[ax]},)."
        )
    return ax


def flat_index(coord_shapes: Sequence[tuple[int, ...]], shape: Sequence[int], n: int) -> None:
    """The checks of the coordinate arrays of ``scatter_to_grid``, from their shapes."""
    if len(coord_shapes) != len(shape):
        raise ValueError(
            f"index has {len(coord_shapes)} coordinate arrays for a grid of {len(shape)} axes: "
            "give one per grid axis."
        )
    lengths = set(coord_shapes)
    if len(lengths) > 1 or any(len(c) != 1 for c in coord_shapes):
        raise ValueError(
            f"the coordinate arrays have shapes {sorted(lengths)}; they must all be (n,)."
        )
    if coord_shapes and coord_shapes[0] != (n,):
        raise ValueError(
            f"the coordinate arrays have length {coord_shapes[0][0]}, but values has {n} "
            "entries on its last axis."
        )


def scatter_to_grid(values_ndim: int, shape: Sequence[int]) -> list[int]:
    """The checks of ``scatter_to_grid`` on its shapes; the grid shape, as ints."""
    if values_ndim == 0:
        raise ValueError("values must have shape (*B, n); got a 0-d array.")
    grid = [int(s) for s in shape]
    if len(grid) == 0:
        raise ValueError("shape must name at least one grid axis.")
    return grid


def real_pairs_to_complex(shape: tuple[int, ...]) -> None:
    if len(shape) == 0 or shape[-1] != 2:
        raise ValueError(
            f"r has shape {shape}; its last axis must hold (real, imaginary) pairs, length 2."
        )


def jvp(primals: tuple[Any, ...], tangents: tuple[Any, ...]) -> None:
    if len(primals) != len(tangents):
        raise ValueError(
            f"jvp got {len(primals)} primals and {len(tangents)} tangents: give one tangent "
            "per primal, with its shape."
        )


def make_key(seed: int) -> None:
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**63:
        raise ValueError(f"seed must be an int in [0, 2**63); got {seed!r}.")


def random_normal(key: Any, key_type: type, dtype: str) -> None:
    if not isinstance(key, key_type):
        raise TypeError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            f"key is a {type(key).__name__}: make it with make_key(seed) on this backend."
        )
    if dtype not in ("float32", "float64"):
        raise TypeError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            f"random_normal draws float32 or float64 samples; got {dtype!r}."
        )


# ------------------------------------------------------------------ pytrees


def register_pytree(cls: Any) -> None:
    if not isinstance(cls, type):
        raise TypeError(
            "an internal inconsistency of ESTEL: report it as a bug, with the traceback. "
            f"register_pytree takes a class, got {type(cls).__name__}: pass the class itself, "
            "for example register_pytree(Data2D, ...), not an instance."
        )


def already_registered(cls: type, library: str) -> str:
    return (
        "an internal inconsistency of ESTEL: report it as a bug, with the traceback, unless your "
        "own code registered this class as a pytree. "
        f"register_pytree: {cls.__module__}.{cls.__qualname__} is already registered as a "
        f"pytree with {library}, and a registration cannot be undone. Register each class "
        "once, at set-up: estel.backend._registry.register_pytree does it for every backend."
    )
