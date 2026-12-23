"""The prototype option of the second layer, off by default: internal, for measurement (register
card LF38; maths_step2.md M-STRIDE).

It changes values, so it is not part of the public API: the operators' signatures are those of
``api/manifest.json``. An operator reads the option when it is built (:func:`current`): that of
the enclosing :func:`use` block, or else the environment, ``ESTEL_SECOND_LAYER_STRIDE`` (1 or 2)
and ``ESTEL_STRIDE_MIN_POINTS`` (the floor), a prototype switch for scripts outside ESTEL, read at
each construction. The plan records it (with the stride on, ``STPlan._key`` holds it: two plans
with different options are different plans), and the statistics of such a plan cannot be saved
(``STPlan._content`` raises). With the stride at 1, every plan, filter and value is what it is
without this module. The option of a :func:`use` block is a process-wide value, not thread-local:
a prototype switch, set in the thread that builds the operators.

**The strided second layer** (``stride = 2``; M-STRIDE, LF38). For each band scale j3 above the
floor, the second-layer maps ψ_{l3} ⋆ U_{j2} and, for S3, the band map W_{j3} x are evaluated on
Γ, one pixel in two along every spatial axis of the level of j3: the even positions (0, 2, 4, …)
of each axis, the positions of the grid of level d + 1 before its half-pixel shift. Γ depends on
the shape of the level alone, never on the mask. What follows is how the stride meets the rest of
the statistics:

* **Windows** (maths.md M-WIN). Every S3 and S4 of a strided band scale runs over Γ ∩ w, w the
  window of its pair: the window of each map is subsampled, and a pair is summed over the
  intersection of the two subsampled windows; the denominators of the plan count the pixels kept.
* **Centring** (maths.md M-COV). Where the full grid corrects a covariance for the means of its
  maps (a mask, an open border, a low-pass arm), the strided band scale does too, and its first
  moments run over the same Γ ∩ w as its second moment. Where the plan of the full grid proves
  a mean zero and takes no correction (a wavelet as last filter on periodic data without mask),
  the strided band scale takes none either: the proof of the full grid is carried to Γ
  (decision of the maintainer, 23 December 2026). On Γ that mean is not exactly zero, since the
  sum of a wavelet map over the even positions of a periodic axis does not vanish, but the
  correction it would bring was measured at 0.3 to 3.9 % of the error of the stride itself, for
  5 to 9 % of the time. One consequence: at a strided band scale, a mask that hides nothing,
  whose statistics are corrected, no longer equals no mask to rounding.
* **The low-pass filter** (maths.md M-LOWPASS). An arm or a band map that ends with a low-pass
  filter follows the same rule: Φ is computed on the level, then read on Γ (the smoothing of a
  level is cheap beside its wavelets); the arms of the scale with the low-pass filter everywhere
  are centred first over their own window on Γ.
* **The layout never changes.** The means left out on the full grid (no pixel, one pixel, 0
  whatever the data) are left out with the stride, and no other: the floor is at least 2 points,
  so a mean that is computed keeps at least 2 points on Γ.
* **The convolution** is computed at stride 2 (``Backend.conv_axes``), which equals the full
  convolution subsampled by slicing, to rounding. The first layer, S1 and S2 are unchanged.
* **Tensor products.** The stride applies along every block, the 1D blocks included (in 1D the
  second layer costs half instead of a quarter). The band scales that share a prefix of their
  scale but not their stride are filtered twice along the blocks they share, once per stride.
  With a mask, the maps of the downsampling steps (M-DOWN-MASK), maps of the product grid, are
  read on Γ along the blocks already strided: a step along block a acts along block a alone.
* Single-domain data must be Cartesian (1D or 2D): HEALPix has no stride.

**The floor** (``min_points``, ``ESTEL_STRIDE_MIN_POINTS``, 256 by default): a band scale is
strided only if the smallest of its S3 and S4 windows that are computed keeps at least that many
points on Γ (in a tensor product without mask the product of the per-block counts; with a mask
the valid pixels of Γ); below it, the band scale is computed on the full grid, bit for bit as
without the option, and the operator warns once at construction, naming the band scales left on
the full grid with their smallest counts (``strided_scales`` of the plans says which are
strided).
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from dataclasses import dataclass

STRIDES = (1, 2)
"""The strides of the second layer: 1, the computation without the option, or 2 (M-STRIDE)."""

MIN_POINTS_LOWEST = 2
"""The lowest floor: a mean over one point is no covariance (maths.md M-COV, "The window"), so
a strided band scale keeps at least two points in each of its windows."""


@dataclass(frozen=True)
class SecondLayerOptions:
    """The option, recorded in the plan of an operator."""

    stride: int = 1
    """The stride of the second layer, 1 or 2 (M-STRIDE)."""
    min_points: int = 256
    """The floor of the stride (decision of the maintainer, 7 December 2026): a band scale j3 is
    strided only if every S3 and S4 mean of j3 that is computed keeps at least this many points
    on Γ ∩ w (in a tensor product, the product of the per-block counts; with a mask, the valid
    pixels of Γ); below it, j3 is computed on the full grid, as without the option, and the
    operator warns once, naming the band scales left on the full grid and their counts. The error
    of a strided mean decreases as 1/√points, so the total count of the window matters, not the
    count per axis."""

    def __post_init__(self) -> None:
        if isinstance(self.stride, bool) or self.stride not in STRIDES:
            raise ValueError(
                f"stride={self.stride!r}: pass 1 (the default) or 2 (maths_step2.md M-STRIDE)."
            )
        if isinstance(self.min_points, bool) or not isinstance(self.min_points, int):
            raise TypeError(
                f"the floor of the stride (ESTEL_STRIDE_MIN_POINTS) takes an integer of points, "
                f"got {self.min_points!r}."
            )
        if self.min_points < MIN_POINTS_LOWEST:
            raise ValueError(
                f"the floor of the stride (ESTEL_STRIDE_MIN_POINTS) takes at least "
                f"{MIN_POINTS_LOWEST} points, got {self.min_points}: a mean over one point is no "
                'covariance (maths.md M-COV, "The window").'
            )

    @property
    def default(self) -> bool:
        """Whether the option is off: the default computation (the floor acts only with the
        stride)."""
        return self.stride == 1

    def _key(self) -> tuple[int, int]:
        """What tells two plans apart: the floor counts only with the stride, since without it
        the floor changes no value."""
        return (self.stride, self.min_points if self.stride != 1 else 0)


DEFAULT = SecondLayerOptions()

STRIDE_VARIABLE = "ESTEL_SECOND_LAYER_STRIDE"
MIN_POINTS_VARIABLE = "ESTEL_STRIDE_MIN_POINTS"

_current: SecondLayerOptions | None = None
"""The option of the enclosing :func:`use` block, or ``None`` outside one."""


def current() -> SecondLayerOptions:
    """The option an operator built now records: that of the enclosing :func:`use` block, or
    else :func:`from_environment`, the default when neither variable is set."""
    return from_environment() if _current is None else _current


def from_environment() -> SecondLayerOptions:
    """The option the environment sets: ``ESTEL_SECOND_LAYER_STRIDE``, 1 (the default) or 2, and
    ``ESTEL_STRIDE_MIN_POINTS``, the floor of the stride, 256 by default; another value raises a
    ``ValueError`` naming the variable. With both unset, :data:`DEFAULT` itself."""
    stride = os.environ.get(STRIDE_VARIABLE)
    floor = os.environ.get(MIN_POINTS_VARIABLE)
    if stride is None and floor is None:
        return DEFAULT
    stride = "1" if stride is None else stride
    floor = str(DEFAULT.min_points) if floor is None else floor
    if stride.strip() not in ("1", "2"):
        raise ValueError(
            f"{STRIDE_VARIABLE}={stride!r}: set it to 1 (the default) or 2 (maths_step2.md "
            "M-STRIDE), or unset it."
        )
    if not floor.strip().isdecimal() or int(floor) < MIN_POINTS_LOWEST:
        raise ValueError(
            f"{MIN_POINTS_VARIABLE}={floor!r}: set it to a number of points, at least "
            f"{MIN_POINTS_LOWEST} ({DEFAULT.min_points} by default), or unset it."
        )
    return SecondLayerOptions(stride=int(stride), min_points=int(floor))


@contextlib.contextmanager
def use(stride: int = 1, min_points: int = DEFAULT.min_points) -> Iterator[SecondLayerOptions]:
    """Build the operators of the block with this option: internal, for measurement.

    >>> with use(stride=2):
    ...     operator = STOperator(data, J, L)  # doctest: +SKIP

    The plan of ``operator`` records the option; the operators built outside the block read the
    environment (:func:`current`). Nested blocks restore the previous option on exit.
    """
    global _current
    previous = _current
    _current = SecondLayerOptions(stride=stride, min_points=min_points)
    try:
        yield _current
    finally:
        _current = previous


def subsample_slices(ndim: int, stride: int) -> tuple[slice, ...]:
    """The slices that keep Γ, one pixel in ``stride`` along each of ``ndim`` trailing axes."""
    return (slice(None, None, stride),) * ndim
