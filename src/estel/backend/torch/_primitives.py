"""PyTorch implementation of the L0 primitives (transfer document, Part II, §12.3).

Every method follows the contract written in ``estel.backend._protocol``; read it there. This
module adds only what the contract leaves to the backend: how each primitive is computed with
PyTorch. Every primitive is out of place and differentiable to second order, in reverse mode
(autograd) and in forward mode (``torch.func.jvp``).
"""

from __future__ import annotations

import importlib
import math
import sys
import warnings
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from types import FrameType, ModuleType
from typing import Any, NamedTuple

import array_api_compat
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from .. import _checks
from .._protocol import DType, LbfgsResult, LbfgsState, PadMode, Primals
from . import _optim

_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float64": torch.float64,
    "complex64": torch.complex64,
    "complex128": torch.complex128,
    "int32": torch.int32,
    "int64": torch.int64,
    "bool": torch.bool,
}
_REAL_FLOATING = (torch.float32, torch.float64)
_COMPLEX = (torch.complex64, torch.complex128)
_INDEX = (torch.int32, torch.int64)
_TO_COMPLEX = {torch.float32: torch.complex64, torch.float64: torch.complex128}
_TO_REAL = {torch.complex64: torch.float32, torch.complex128: torch.float64}
_DOUBLE = (np.dtype("float64"), np.dtype("complex128"))
_CONV = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}


_NO_TORCH_PYTREE = (
    "ESTEL could not register its objects as pytrees with PyTorch {version}: it has no "
    "torch.utils._pytree.register_pytree_node (nor the older _register_pytree_node), which "
    "ESTEL uses for that. ESTEL objects then work with the torch backend as before, but not "
    "with torch.utils._pytree or torch.func: install a PyTorch version within the bounds of "
    "ESTEL's pyproject.toml, and report this PyTorch version in an ESTEL issue."
)


@dataclass(frozen=True)
class TorchKey:
    """A random key of the PyTorch backend: the seed itself, immutable."""

    seed: int


# ------------------------------------------------------------------ argument checks


_CHECKS = _checks.ArrayChecks(
    torch.Tensor,
    "torch.Tensor",
    real_dtypes=_REAL_FLOATING,
    complex_dtypes=_COMPLEX,
    index_dtypes=_INDEX,
)
_tensor = _CHECKS.array
_real = _CHECKS.real
_floating = _CHECKS.floating
_index = _CHECKS.index
_real_primals = _CHECKS.real_primals
_real_output = _CHECKS.real_output
_real_scalar = _CHECKS.real_scalar


def _gather_rows(
    x: torch.Tensor, ax: int, index: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``gather_weighted`` on the rows of ``index`` and ``weight``, checked, at once; an index
    shared by the Q entries of a row, ``(P, 1, M)``, is gathered once and broadcast."""
    p, q, m = index.shape
    post = x.shape[ax + 1 :]
    taken = torch.index_select(x, ax, index.reshape(-1))
    taken = taken.reshape(*x.shape[:ax], p, q, m, *post)
    w = weight.reshape(p, weight.shape[1], m, *([1] * len(post)))
    return (taken * w).sum(dim=ax + 2)


_MPS_BLOCK = 16384
"""The longest contraction of a matrix product on MPS, the GPU of a Mac (LF102). A longer one adds
term by term in float32, off by 5e-4 over 1024² terms; and from 32,767 terms on a batched one can
give wrong values, silently, on Apple's M1 and M2 with macOS 26
(https://github.com/pytorch/pytorch/issues/195163)."""


def _matmul_in_blocks(a: torch.Tensor, b: torch.Tensor, block: int) -> torch.Tensor:
    """``a @ b``, the contracted axis cut in blocks whose products are added."""
    pairs = zip(torch.split(a, block, dim=-1), torch.split(b, block, dim=-2), strict=True)
    return torch.stack([torch.matmul(x, y) for x, y in pairs]).sum(dim=0)


def _cat(parts: list[torch.Tensor], ax: int) -> torch.Tensor:
    return torch.cat(parts, dim=ax)


# ------------------------------------------------------------------ global configuration


def enable_float64() -> None:
    """Nothing to do: PyTorch handles float64 without a process-wide switch.

    Called by ``estel.set_default_dtype("float64")`` (``estel.backend._registry``). ESTEL never
    calls ``torch.set_default_dtype``: every primitive takes an explicit dtype.
    """


def available_devices() -> tuple[str, ...]:
    """The device names ``estel.set_default_device`` accepts on PyTorch: ``"cpu"``, then
    ``"cuda:N"`` for each CUDA device, then ``"mps"`` on a Mac whose GPU PyTorch can use."""
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    mps = ("mps",) if torch.backends.mps.is_available() else ()
    return ("cpu", *(f"cuda:{i}" for i in range(count)), *mps)


_NO_FLOAT64_ON_MPS = (
    "an array of dtype {dtype} cannot go on the device 'mps', the GPU of a Mac: PyTorch has no "
    "double precision there. Either compute in float32, estel.set_default_dtype('float32'), or "
    "stay on the CPU, estel.set_default_device('cpu'), where float64 works (and where statistics "
    "saved in float64 load)."
)
_TF32_OFF = (
    "ESTEL switched TF32 off on CUDA for this process, for {changes}, so that float32 means IEEE "
    "float32 on CUDA as on CPU: TF32 keeps about 3 significant digits, and moves ESTEL's float32 "
    "statistics beyond their tolerances. ESTEL does this once, when it builds its first operator "
    "for a CUDA device in float32, and leaves these settings alone afterwards. To use TF32 "
    "anyway, run {undo} after building that operator."
)
_FULL_PRECISION = ("ieee", "none")
"""The values of PyTorch's ``fp32_precision`` that keep IEEE float32 (``"none"``: inherited)."""
_CUDNN: Any = torch.backends.cudnn
_MKLDNN: Any = torch.backends.mkldnn
"""PyTorch's cuDNN and oneDNN settings, typed ``Any``: PyTorch's type stubs do not declare the
operations of its ``fp32_precision`` API (``conv``, ``rnn``, ``matmul``)."""
_tf32_checked = False
""":func:`ensure_full_precision` has switched TF32 off in this process, or found it off."""


class _Switched(NamedTuple):
    """What :func:`_switch_tf32_off` changed for one family of operations."""

    what: str
    """The operations, as the warning names them."""
    how: list[str]
    """The statements ESTEL ran."""
    undo: list[str]
    """The statements that give back the values the user had."""


_MPS_SINCE = (2, 15)
"""The first PyTorch on MPS that gives no warning, the one ESTEL is checked with there (LF102): up to
2.10 at least, the gradients of complex products are wrong, silently
(https://github.com/pytorch/pytorch/issues/177734, fixed in March 2026)."""
_mps_version_checked = False
""":func:`_check_version_on_mps` has looked at the version in this process."""


def _check_version_on_mps() -> None:
    """Warn, once per process, when PyTorch is older than ``_MPS_SINCE``."""
    global _mps_version_checked
    if _mps_version_checked:
        return
    _mps_version_checked = True
    if tuple(int(part) for part in torch.__version__.split(".")[:2]) < _MPS_SINCE:
        warnings.warn(
            "gradients, and so syntheses, can be wrong without any error on the device 'mps', the "
            f"GPU of a Mac, with this PyTorch, {torch.__version__}: seen in PyTorch 2.10, corrected "
            f"in March 2026. ESTEL is checked there with {'.'.join(map(str, _MPS_SINCE))}: upgrade "
            "PyTorch, pip install --upgrade torch, or stay on the CPU, "
            "estel.set_default_device('cpu').",
            UserWarning,
            stacklevel=_stacklevel_outside_estel(),
        )


def ensure_full_precision(device: str, dtype: str) -> None:
    """Switch TF32 off for float32 on CUDA, once per process: float32 is IEEE float32 on CUDA.

    Called by ``estel.backend._registry.ensure_full_precision`` when an operator is built. The
    first call for a CUDA device in float32 switches TF32 off, process-wide, for cuDNN
    convolutions and RNNs and for CUDA float32 matrix products (:func:`_switch_tf32_off`), and
    warns once (``UserWarning``) if either allowed it, naming the statements that give back the
    user's values. The setting is global because autograd runs the backward pass later, after
    ESTEL returns; a hand-written gradient is not allowed in the Python engine. Later calls
    change nothing, so a user who runs those statements after building the first operator gets
    TF32 back, for every operator. On MPS, a PyTorch older than 2.15 gives one warning.
    Other devices and float64 never touch the settings, and
    with PyTorch 2.9 or later, oneDNN's settings for the CPU are never touched (before, see
    :func:`_switch_cuda_matmul_off`).

    Parameters
    ----------
    device : str
        The device of the operator: ``"cpu"``, ``"cuda"`` or ``"cuda:N"``.
    dtype : str
        The floating dtype of the operator, ``"float32"`` or ``"float64"``.
    """
    global _tf32_checked
    if torch.device(device).type == "mps":
        _check_version_on_mps()
    if _tf32_checked or dtype != "float32" or torch.device(device).type != "cuda":
        return
    switched = _switch_tf32_off()
    _tf32_checked = True
    if switched:
        changes = " and ".join(f"{s.what} ({'; '.join(s.how)})" for s in switched)
        undo = "; ".join(statement for s in switched for statement in s.undo)
        message = _TF32_OFF.format(changes=changes, undo=undo)
        warnings.warn(message, UserWarning, stacklevel=_stacklevel_outside_estel())


def _switch_tf32_off() -> list[_Switched]:
    """Set cuDNN convolutions and RNNs and CUDA float32 matrix products to IEEE float32,
    process-wide, where they allow TF32; return what changed.

    LF62's question 3, settled this way for 1.0.0 (decision of Pablo Richard, 2 December 2026):
    a process-wide switch rather than one around each call, since it must also cover a user's
    backward pass on ESTEL's statistics. Only CUDA settings change, through the flags PyTorch's
    own tests use to switch TF32 off, which keep its two APIs consistent.
    """
    return [s for s in (_switch_cudnn_off(), _switch_cuda_matmul_off()) if s is not None]


def _switch_cudnn_off() -> _Switched | None:
    """``torch.backends.cudnn.allow_tf32 = False``, when cuDNN convolutions allow TF32.

    It sets cuDNN's RNNs too: setting only the newer ``torch.backends.cudnn.conv.fp32_precision``
    makes PyTorch 2.15 refuse to read ``allow_tf32`` (``torch.export`` and
    ``torch.backends.cudnn.flags()`` then raise). When a parent level of the newer API
    (``torch.backends.fp32_precision`` or ``torch.backends.cudnn.fp32_precision``) still says
    ``"tf32"``, both operations are also set to ``"ieee"``, for the same reason.
    """
    conv, rnn = _cudnn_precision("conv"), _cudnn_precision("rnn")
    if conv in _FULL_PRECISION:
        return None
    legacy = _readable(lambda: bool(torch.backends.cudnn.allow_tf32))
    torch.backends.cudnn.allow_tf32 = False
    how = ["torch.backends.cudnn.allow_tf32 = False"]
    if _cudnn_precision("conv") not in _FULL_PRECISION:
        _CUDNN.conv.fp32_precision = "ieee"
        _CUDNN.rnn.fp32_precision = "ieee"
        how += [f'torch.backends.cudnn.{op}.fp32_precision = "ieee"' for op in ("conv", "rnn")]
    if legacy:
        undo = ["torch.backends.cudnn.allow_tf32 = True"]
    else:  # the user set the operations with the newer API
        changed = _cudnn_precision("rnn") != rnn  # "ieee" to "none" too
        previous = {"conv": conv, "rnn": rnn} if changed else {"conv": conv}
        undo = [f'torch.backends.cudnn.{op}.fp32_precision = "{v}"' for op, v in previous.items()]
    what = "cuDNN convolutions" if rnn in _FULL_PRECISION else "cuDNN convolutions and RNNs"
    return _Switched(what, how, undo)


def _switch_cuda_matmul_off() -> _Switched | None:
    """``torch.backends.cuda.matmul.allow_tf32 = False``, when CUDA float32 matrix products
    allow TF32.

    It sets CUDA's ``fp32_precision`` of matrix products to ``"ieee"`` and the legacy matmul
    precision of the process to ``"highest"``, and leaves oneDNN's settings for the CPU as they
    are, unlike ``torch.set_float32_matmul_precision``. Setting only the newer
    ``torch.backends.cuda.matmul.fp32_precision`` would make PyTorch refuse to read
    ``torch.backends.cuda.matmul.allow_tf32`` (``torch.compile`` reads it) after a user's
    ``allow_tf32 = True`` or ``torch.set_float32_matmul_precision("high")``.

    What no CUDA-only setting can do on PyTorch 2.15, since the legacy value describes CUDA and
    oneDNN at once:

    1. While oneDNN's matrix products are not in IEEE float32 (after
       ``torch.set_float32_matmul_precision("high")`` or ``("medium")``, for example) and CUDA's
       are, PyTorch refuses to read ``torch.get_float32_matmul_precision()``, until the
       statements of the warning run.
    2. Those statements give back CUDA's ``"tf32"`` and, when the user's ``allow_tf32`` read
       ``True``, that flag, but not always the legacy value: ``"medium"`` with oneDNN's matrix
       products not in ``"bf16"`` comes back as ``"high"``, since ``"medium"`` would set
       oneDNN's. When ``allow_tf32`` could not be read (CUDA's ``"tf32"`` set with the newer
       API while the legacy value said ``"highest"``), it cannot be read again afterwards.

    Before PyTorch 2.9, which has no ``fp32_precision`` API, the legacy value is the only
    matmul setting of the process: a user's ``"medium"`` also loses oneDNN's bf16 on the CPU,
    until the statements of the warning run.
    """
    precision = _cuda_matmul_precision()
    if precision in _FULL_PRECISION:
        return None
    legacy = _readable(torch.get_float32_matmul_precision)
    flag = _readable(lambda: bool(torch.backends.cuda.matmul.allow_tf32))
    torch.backends.cuda.matmul.allow_tf32 = False
    if legacy == "medium" and _onednn_matmul_precision() in ("bf16", None):
        undo = 'torch.set_float32_matmul_precision("medium")'  # sets oneDNN's bf16 again
    elif flag:  # keeps allow_tf32 readable: torch.compile reads it
        undo = "torch.backends.cuda.matmul.allow_tf32 = True"
    else:  # CUDA's alone, set with the newer API
        undo = f'torch.backends.cuda.matmul.fp32_precision = "{precision}"'
    how = ["torch.backends.cuda.matmul.allow_tf32 = False"]
    return _Switched("CUDA float32 matrix products", how, [undo])


def _cudnn_precision(op: str) -> str:
    """The float32 precision of cuDNN's ``op``, ``"conv"`` or ``"rnn"``: ``"tf32"``, or one of
    ``_FULL_PRECISION``."""
    try:
        precision: str = getattr(_CUDNN, op).fp32_precision
    except AttributeError:  # a PyTorch without the fp32_precision API
        return "tf32" if torch.backends.cudnn.allow_tf32 else "ieee"
    return precision


def _cuda_matmul_precision() -> str:
    """The float32 precision of CUDA matrix products: ``"tf32"``, or one of ``_FULL_PRECISION``."""
    try:
        precision: str = torch.backends.cuda.matmul.fp32_precision
    except AttributeError:  # a PyTorch without the fp32_precision API
        return "ieee" if torch.get_float32_matmul_precision() == "highest" else "tf32"
    return precision


def _onednn_matmul_precision() -> str | None:
    """The float32 precision of oneDNN's matrix products on the CPU, or ``None`` on a PyTorch
    without the fp32_precision API."""
    try:
        precision: str = _MKLDNN.matmul.fp32_precision
    except AttributeError:
        return None
    return precision


def _readable(read: Callable[[], Any]) -> Any:
    """``read()``, or ``None`` when PyTorch refuses to read a setting of its older API after a mix
    of its two APIs."""
    try:
        return read()
    except RuntimeError:
        return None


def sum_dtype(x: torch.Tensor) -> torch.dtype:
    """The dtype in which the double-precision sums of ``x`` are accumulated
    (``estel.backend._registry.sum_dtype``): that of ``x`` on MPS, which has no float64."""
    if x.device.type == "mps":
        return x.dtype
    return torch.complex128 if x.is_complex() else torch.float64


def prefers_real_products(x: torch.Tensor) -> bool:
    """Whether long complex products run as real ones (``estel.backend._registry``): on MPS, whose
    complex product, alone, takes 3 to 5 times the time of the same work in real numbers from
    128² to 1024² pixels (Apple M1 Pro, PyTorch 2.15; LF102)."""
    return x.device.type == "mps"


def _stacklevel_outside_estel() -> int:
    """The ``stacklevel`` of ``warnings.warn`` that names the first caller outside ESTEL, for
    the function that calls this one."""
    level = 1
    frame: FrameType | None = sys._getframe(1)  # the function that calls this one
    while frame is not None and frame.f_globals.get("__name__", "").split(".")[0] == "estel":
        level, frame = level + 1, frame.f_back
    return level


# ------------------------------------------------------------------ the backend


class TorchBackend:
    """The L0 primitives on PyTorch. See ``estel.backend._protocol.Backend`` for every contract."""

    @property
    def name(self) -> str:
        return "torch"

    # ------------------------------------------------------------ namespace and conversion

    @property
    def xp(self) -> ModuleType:
        return array_api_compat.array_namespace(torch.empty(0))

    def asarray(self, np_array: Any, dtype: DType, device: Any = None) -> torch.Tensor:
        target = _checks.asarray(np_array, dtype, _DTYPES)
        copy = np.array(np_array, dtype=target, copy=True, order="C")
        target_device = torch.get_default_device() if device is None else torch.device(device)
        if target_device.type == "mps" and target in _DOUBLE:
            raise ValueError(_NO_FLOAT64_ON_MPS.format(dtype=dtype))
        return torch.from_numpy(copy).to(device=target_device)

    def to_numpy(self, x: torch.Tensor) -> Any:
        x = _tensor(x, "x")
        return np.array(x.detach().resolve_conj().resolve_neg().cpu().numpy(), copy=True)

    # ------------------------------------------------------------ filtering

    def pad(
        self, x: torch.Tensor, widths: Sequence[tuple[int, int]], axes: Sequence[int], mode: PadMode
    ) -> torch.Tensor:
        x = _floating(x, "x")
        norm_axes = _checks.pad(tuple(x.shape), widths, axes, mode)
        y = x
        for axis, (before, after) in zip(norm_axes, widths, strict=True):
            n = y.shape[axis]
            if mode == "zeros":
                shape_b = (*y.shape[:axis], before, *y.shape[axis + 1 :])
                shape_a = (*y.shape[:axis], after, *y.shape[axis + 1 :])
                zeros_b = torch.zeros(shape_b, dtype=y.dtype, device=y.device)
                zeros_a = torch.zeros(shape_a, dtype=y.dtype, device=y.device)
                y = torch.cat((zeros_b, y, zeros_a), dim=axis)
            elif mode == "circular":
                # Slices and one concatenation: an index_select with the wrapped positions is
                # slower, and its backward an index_add (T3.5, P2).
                parts = [y.narrow(axis, n - before, before)] if before else []
                parts = [*parts, y, *([y.narrow(axis, 0, after)] if after else [])]
                y = torch.cat(parts, dim=axis)
            else:
                shape_b = (*y.shape[:axis], before, *y.shape[axis + 1 :])
                shape_a = (*y.shape[:axis], after, *y.shape[axis + 1 :])
                parts = [y.narrow(axis, 0, 1).expand(shape_b)] if before else []
                parts = [*parts, y, *([y.narrow(axis, n - 1, 1).expand(shape_a)] if after else [])]
                y = torch.cat(parts, dim=axis)
        return y

    def conv_axes(
        self, x: torch.Tensor, k: torch.Tensor, axes: Sequence[int], stride: int | Sequence[int] = 1
    ) -> torch.Tensor:
        x = _real(x, "x")
        k = _real(k, "k")
        _checks.same_dtype(("x", x), ("k", k))
        norm_axes, strides, sizes, support = _checks.conv_axes(
            tuple(x.shape), tuple(k.shape), axes, stride
        )
        first, d = norm_axes[0], len(norm_axes)
        out_axes = k.shape[: k.ndim - d]
        out = [(n - kk) // s + 1 for n, kk, s in zip(sizes, support, strides, strict=True)]
        pre = x.shape[:first]
        post = x.shape[first + d :]
        if d in _CONV:
            # Batch every other axis: (pre, N, post) -> (pre, post, N), B = pre x post.
            moved = torch.movedim(
                x, tuple(range(first + d, x.ndim)), tuple(range(first, first + len(post)))
            )
            if d == 1 and math.prod(pre) * math.prod(post) > 0:
                # One axis: the batch as a second spatial axis, with a kernel of size 1 along
                # it, (1, 1, B, N) against (O, 1, 1, K): conv1d of (B, 1, N) is a slow path of
                # PyTorch on CPU (T3.5). An empty batch keeps conv1d, which accepts it.
                batched = moved.reshape(1, 1, -1, *sizes)
                kernels = k.reshape(-1, 1, 1, *support)
                y = _CONV[2](batched, kernels, stride=[1, *strides])  # (1, O, B, M)
                n_o = int(kernels.shape[0])
                y = y.reshape(n_o, -1, *out).transpose(0, 1)  # (B, O, M)
            else:
                # (B, 1, *N) against (O, 1, *K).
                batched = moved.reshape(-1, 1, *sizes)
                kernels = k.reshape(-1, 1, *support)
                y = _CONV[d](batched, kernels, stride=strides)
            y = y.reshape(*pre, *post, *out_axes, *out)
            n_lead = len(pre) + len(post)
            return torch.movedim(
                y,
                tuple(range(len(pre), n_lead)),
                tuple(range(y.ndim - len(post), y.ndim)),
            )
        # More than three axes: windows by unfold, then a contraction with the kernels.
        windows = x
        for axis, kk, s in zip(norm_axes, support, strides, strict=True):
            windows = windows.unfold(axis, kk, s)
        y = torch.tensordot(
            windows,
            k,
            dims=(list(range(windows.ndim - d, windows.ndim)), list(range(k.ndim - d, k.ndim))),
        )
        # y is (pre, M, post, O): bring O just before the first filtered axis.
        return torch.movedim(
            y,
            tuple(range(y.ndim - len(out_axes), y.ndim)),
            tuple(range(first, first + len(out_axes))),
        )

    # ------------------------------------------------------------ contraction

    def matmul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a = _floating(a, "a")
        b = _floating(b, "b")
        _checks.same_dtype(("a", a), ("b", b))
        _checks.matmul(tuple(a.shape), tuple(b.shape))
        if a.device.type == "mps" and a.shape[-1] > _MPS_BLOCK:
            return _matmul_in_blocks(a, b, _MPS_BLOCK)
        return torch.matmul(a, b)

    # ------------------------------------------------------------ sparse operations

    def gather_weighted(
        self,
        x: torch.Tensor,
        axis: int,
        index: torch.Tensor,
        weight: torch.Tensor,
        *,
        batch_rows: int | None = None,
    ) -> torch.Tensor:
        x = _real(x, "x")
        weight = _real(weight, "weight")
        index = _index(index, "index")
        _checks.same_dtype(("x", x), ("weight", weight))
        ax = _checks.gather_weighted(
            tuple(x.shape), axis, tuple(index.shape), tuple(weight.shape), batch_rows
        )
        return _checks.gather_in_row_blocks(_gather_rows, _cat, x, ax, index, weight, batch_rows)

    def segment_sum(
        self, x: torch.Tensor, axis: int, segment_ids: torch.Tensor, num_segments: int
    ) -> torch.Tensor:
        x = _floating(x, "x")
        segment_ids = _index(segment_ids, "segment_ids")
        ax = _checks.segment_sum(tuple(x.shape), axis, tuple(segment_ids.shape), num_segments)
        shape = (*x.shape[:ax], num_segments, *x.shape[ax + 1 :])
        zeros = torch.zeros(shape, dtype=x.dtype, device=x.device)
        return zeros.index_add(ax, segment_ids, x)

    def _flat_index(self, index: Sequence[Any], shape: Sequence[int], n: int) -> Any:
        coords = [_index(c, f"index[{i}]") for i, c in enumerate(index)]
        _checks.flat_index([tuple(c.shape) for c in coords], shape, n)
        # Row-major ravel, as numpy.ravel_multi_index.
        flat = coords[0].to(torch.int64)
        for c, size in zip(coords[1:], shape[1:], strict=True):
            flat = flat * size + c.to(torch.int64)
        return flat

    def scatter_to_grid(
        self,
        values: torch.Tensor,
        index: Sequence[Any],
        shape: Sequence[int],
        fill: float = float("nan"),
    ) -> torch.Tensor:
        values = _floating(values, "values")
        shape = _checks.scatter_to_grid(values.ndim, shape)
        n = values.shape[-1]
        flat = self._flat_index(index, shape, n).to(values.device)
        batch = values.shape[:-1]
        grid = torch.full(
            (*batch, math.prod(shape)), fill, dtype=values.dtype, device=values.device
        )
        return grid.index_copy(values.ndim - 1, flat, values).reshape(*batch, *shape)

    # ------------------------------------------------------------ complex values

    def complex_to_real_pairs(self, z: torch.Tensor) -> torch.Tensor:
        z = _CHECKS.complex_to_real_pairs(z)
        return torch.stack((z.real, z.imag), dim=-1)

    def real_pairs_to_complex(self, r: torch.Tensor) -> torch.Tensor:
        r = _real(r, "r")
        _checks.real_pairs_to_complex(tuple(r.shape))
        return torch.complex(r[..., 0], r[..., 1])

    # ------------------------------------------------------------ differentiation

    def stop_gradient(self, x: torch.Tensor) -> torch.Tensor:
        return _tensor(x, "x").detach().clone()

    def value_and_grad(self, fn: Callable[..., Any]) -> Callable[..., tuple[Any, Any]]:
        scalar_fn = _real_scalar(fn)

        def value_and_grad_fn(x: Any, *args: Any) -> tuple[Any, Any]:
            _real(x, "x")
            grad, value = torch.func.grad_and_value(scalar_fn)(x, *args)
            return value, grad

        return value_and_grad_fn

    def vjp(self, fn: Callable[..., Any], *primals: Any) -> tuple[Any, Callable[[Any], Primals]]:
        _real_primals(primals, "primals")
        out, vjp_fn = torch.func.vjp(_real_output(fn), *primals)[:2]
        return out, vjp_fn

    def jvp(self, fn: Callable[..., Any], primals: Primals, tangents: Primals) -> tuple[Any, Any]:
        primals, tangents = tuple(primals), tuple(tangents)
        _checks.jvp(primals, tangents)
        _real_primals(primals, "primals")
        _real_primals(tangents, "tangents")
        out, tangent_out = torch.func.jvp(_real_output(fn), primals, tangents)[:2]
        return out, tangent_out

    def hvp(self, fn: Callable[[Any], Any], x: torch.Tensor, v: Any) -> Any:
        _real(x, "x")
        _real(v, "v")
        vjp_fn = torch.func.vjp(torch.func.grad(_real_scalar(fn)), x)[1]
        return vjp_fn(v)[0]

    def jit(
        self, fn: Callable[..., Any], static_argnames: Sequence[str] = ()
    ) -> Callable[..., Any]:
        return fn

    # ------------------------------------------------------------ randomness

    def make_key(self, seed: int) -> TorchKey:
        _checks.make_key(seed)
        return TorchKey(seed)

    def random_normal(self, key: Any, shape: Sequence[int], dtype: DType) -> torch.Tensor:
        _checks.random_normal(key, TorchKey, dtype)
        device = torch.get_default_device()
        generator = torch.Generator(device=device)
        generator.manual_seed(key.seed)
        return torch.randn(tuple(shape), generator=generator, dtype=_DTYPES[dtype], device=device)

    # ------------------------------------------------------------ optimization

    def lbfgs(
        self,
        fun: Callable[[Any], Any],
        x0: Any,
        *,
        lr: float = 1.0,
        max_iter: int = 100,
        max_eval: int | None = None,
        history_size: int = 50,
        tolerance_grad: float = 1e-12,
        tolerance_change: float = 1e-15,
        state: LbfgsState | None = None,
    ) -> LbfgsResult:
        x0 = _real(x0, "x0")
        run = _optim.lbfgs_on_cpu if x0.device.type == "mps" else _optim.lbfgs
        return run(
            _real_scalar(fun),
            x0,
            lr=lr,
            max_iter=max_iter,
            max_eval=max_eval,
            history_size=history_size,
            tolerance_grad=tolerance_grad,
            tolerance_change=tolerance_change,
            state=state,
        )

    # ------------------------------------------------------------ pytrees

    def register_pytree(
        self,
        cls: type,
        flatten: Callable[[Any], tuple[Sequence[Any], Hashable]],
        unflatten: Callable[[Any, tuple[Any, ...]], Any],
    ) -> None:
        """``torch.utils._pytree.register_pytree_node``, whose ``unflatten`` takes
        ``(children, context)``: the order of the protocol, JAX's, is swapped here."""
        _checks.register_pytree(cls)
        register, public = _pytree_registration()

        def flatten_node(obj: Any) -> tuple[list[Any], Hashable]:
            children, aux = flatten(obj)
            return list(children), aux

        def unflatten_node(children: Any, aux: Any) -> Any:
            return unflatten(aux, tuple(children))

        try:
            if public:
                name = f"{cls.__module__}.{cls.__qualname__}"
                register(cls, flatten_node, unflatten_node, serialized_type_name=name)
            else:
                with warnings.catch_warnings():  # its deprecation, which users cannot act on
                    warnings.simplefilter("ignore", FutureWarning)
                    register(cls, flatten_node, unflatten_node)
        except ValueError as error:
            raise ValueError(_checks.already_registered(cls, "torch.utils._pytree")) from error


def _pytree_registration() -> tuple[Callable[..., None], bool]:
    """The registration function of PyTorch's pytrees, and whether it is the current one.

    ``torch.utils._pytree`` is private, so it is imported here rather than with the module:
    if a PyTorch version drops or renames it, only ``register_pytree`` fails, with an error
    that says what to do, and the rest of the backend still imports. ``register_pytree_node``
    is its current name; ``_register_pytree_node`` the older one, used as a fallback.
    """
    try:
        pytree = importlib.import_module("torch.utils._pytree")
    except ImportError as error:
        raise RuntimeError(_NO_TORCH_PYTREE.format(version=torch.__version__)) from error
    register = getattr(pytree, "register_pytree_node", None)
    if register is not None:
        return register, True
    register = getattr(pytree, "_register_pytree_node", None)
    if register is not None:
        return register, False
    raise RuntimeError(_NO_TORCH_PYTREE.format(version=torch.__version__))
