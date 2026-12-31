"""Global defaults: dtype and device (reference, §3.1, rule 7; transfer document, Part II, §12.2;
issue #39).

The backend choice lives in ``estel.backend._registry`` (``set_backend``, ``get_backend``),
with the parts of these defaults that depend on a backend: the switch to 64-bit and the check
that a device exists. Operators read the defaults when they are built, through
:func:`default_dtype` and :func:`default_device`, which are internal.
"""

from __future__ import annotations

from typing import Literal, TypeAlias

from .backend import _registry
from .backend._registry import default_device as default_device  # read when an operator is built

FloatDType: TypeAlias = Literal["float32", "float64"]

DTYPES: frozenset[FloatDType] = frozenset({"float32", "float64"})
DEFAULT_DTYPE: FloatDType = "float32"

_dtype: FloatDType = DEFAULT_DTYPE


def set_default_dtype(dtype: Literal["float32", "float64"]) -> None:
    """Set the default floating dtype of operators and data.

    ``"float64"`` enables float64 on the current backend and on every backend selected later:
    on JAX it switches ``jax_enable_x64`` on, and raises ``RuntimeError`` if JAX already ran in
    float32 in this process (call it at set-up, or set ``JAX_ENABLE_X64=1``). Going back to
    ``"float32"`` leaves JAX's 64-bit mode on; every computation still runs in float32. On any
    error, nothing changes.

    On CUDA, float32 means IEEE float32, as on CPU. On PyTorch, the first operator built for a
    CUDA device in float32 switches TF32 off for the process, for cuDNN convolutions and RNNs
    (``torch.backends.cudnn.allow_tf32 = False``) and CUDA float32 matrix products
    (``torch.backends.cuda.matmul.allow_tf32 = False``), and says so once with a
    ``UserWarning`` if either was on, naming the statements that give back the previous
    settings; TF32 keeps about 3 significant digits. ESTEL leaves the settings alone
    afterwards, so running those statements after building that operator opts back in. With
    PyTorch 2.9 or later, it never changes a setting of the CPU; before 2.9, the matmul flag is
    also oneDNN's on the CPU, so a user's ``torch.set_float32_matmul_precision("medium")``
    loses its bf16 there too, until those statements run. On JAX, every contraction already
    runs at ``Precision.HIGHEST``.

    Parameters
    ----------
    dtype : {"float32", "float64"}
        ``"float32"`` (the default) or ``"float64"``.
    """
    global _dtype
    if dtype not in DTYPES:
        raise ValueError(
            f"set_default_dtype({dtype!r}): ESTEL computes in 'float32' (the default) or "
            "'float64'; pass one of them."
        )
    if dtype == "float64":
        _registry.enable_float64()
    _dtype = dtype


def set_default_device(device: str) -> None:
    """Set the default device of operators and data, and on PyTorch of the statistics read by
    ``STStatistics.load`` (on the experimental JAX backend, these go on JAX's own default
    device).

    Until it is called, the default is ``"cuda"`` if the current backend has a CUDA device,
    ``"cpu"`` otherwise. ``"mps"``, the GPU of a Mac, is used only when it is set here: PyTorch
    has no float64 on it, so ESTEL runs there in float32 only. The device is checked against the
    current backend now, and again by ``set_backend``; one that does not exist raises
    ``ValueError`` listing the devices available. ESTEL keeps this default itself and never
    changes the backend's own (``torch.set_default_device``, JAX's default device).

    Parameters
    ----------
    device : str
        ``"cpu"``, ``"cuda"``, ``"cuda:N"`` or ``"mps"`` (PyTorch only). On ``"mps"``, a PyTorch
        older than 2.15, the version ESTEL is checked with there, gives one ``UserWarning``.
    """
    _registry.set_device(device)


def default_dtype() -> FloatDType:
    """The default floating dtype, read when an operator is built."""
    return _dtype
