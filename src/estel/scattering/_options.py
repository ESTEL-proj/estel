"""The prototype options of the second layer, off by default: internal, for measurement
(register cards LF38 and LF35; maths_step2.md M-STRIDE and M-STRICT).

Both change values, so neither is part of the public API: the operators' signatures are those of
``api/manifest.json``. An operator reads the options when it is built (:func:`current`): those of
the enclosing :func:`use` block, or else the environment, ``ESTEL_SECOND_LAYER_STRIDE`` (1 or 2)
and ``ESTEL_DROP_S4_DIAGONAL`` (0 or 1), a prototype switch for scripts outside ESTEL, read at each
construction. The plan records them (``STPlan._key`` holds them: two plans with different options
are different plans), and the statistics of such a plan cannot be saved (``STPlan._content``
raises). With both options at their defaults every plan, filter and value is what it is without
this module. The options of a :func:`use` block are a process-wide value, not thread-local: a
prototype switch, set in the thread that builds the operators.

* **The strided second layer** (``stride = 2``; M-STRIDE, LF38). For each band scale
  j3, the second-layer maps ψ_{l3} ⋆ U_{j2} and, for S3, the band map W_{j3} x are evaluated on
  Γ, one pixel in two along every spatial axis of the level of j3: the even positions (0, 2, 4,
  …) of each axis, the positions of the grid of level d + 1 before its half-pixel shift. The S3
  and S4 means run over Γ ∩ w: the windows of the second layer are subsampled alike and the
  denominators of the plan count the kept pixels. The convolution is computed at stride 2
  (``Backend.conv_axes``), which equals the full convolution subsampled by slicing, to rounding.
  The first layer, S1 and S2 are unchanged. What M-STRIDE leaves open, decided here in the
  simplest way: the stride applies to S3 as to S4 (the band map is subsampled too); Γ is the even
  grid; a mask is subsampled with the window (Γ ∩ w); in a tensor product the stride applies
  along every block, the 1D blocks included (in 1D the second layer costs half instead of a
  quarter). Single-domain data must be Cartesian (1D or 2D): HEALPix has no stride.
* **The S4 diagonal dropped** (``drop_s4_diagonal = True``; M-STRICT measured the terms, LF35). The
  S4 coefficients with j1 = j2 = j3, both arms at the band scale (in a tensor product, equal as
  multi-indices), are removed from the index set of the plan, from the layout and from
  ``to_vector``; the full-grid view shows NaN there. A band scale with no S4 coefficient left,
  the finest one at least, computes no S4 Gram product; its S3 is unchanged. 2D: J L³
  coefficients per channel pair are removed.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from dataclasses import dataclass

STRIDES = (1, 2)
"""The strides of the second layer: 1, the computation of 1.0.0, or 2 (M-STRIDE)."""


@dataclass(frozen=True)
class SecondLayerOptions:
    """The two options, recorded in the plan of an operator."""

    stride: int = 1
    """The stride of the second layer, 1 or 2 (M-STRIDE)."""
    drop_s4_diagonal: bool = False
    """Whether the S4 terms with j1 = j2 = j3 are dropped (M-STRICT, the diagonal only)."""

    def __post_init__(self) -> None:
        if isinstance(self.stride, bool) or self.stride not in STRIDES:
            raise ValueError(
                f"stride={self.stride!r}: pass 1 (the default) or 2 (maths_step2.md M-STRIDE)."
            )
        if not isinstance(self.drop_s4_diagonal, bool):
            raise TypeError(
                f"the S4 diagonal option (ESTEL_DROP_S4_DIAGONAL) takes True or False, got "
                f"{self.drop_s4_diagonal!r}."
            )

    @property
    def default(self) -> bool:
        """Whether both options are off: the computation of 1.0.0."""
        return self.stride == 1 and not self.drop_s4_diagonal

    def _key(self) -> tuple[int, bool]:
        return (self.stride, self.drop_s4_diagonal)


DEFAULT = SecondLayerOptions()

STRIDE_VARIABLE = "ESTEL_SECOND_LAYER_STRIDE"
DROP_VARIABLE = "ESTEL_DROP_S4_DIAGONAL"

_current: SecondLayerOptions | None = None
"""The options of the enclosing :func:`use` block, or ``None`` outside one."""


def current() -> SecondLayerOptions:
    """The options an operator built now records: those of the enclosing :func:`use` block, or
    else :func:`from_environment`, the defaults when neither variable is set."""
    return from_environment() if _current is None else _current


def from_environment() -> SecondLayerOptions:
    """The options the environment sets: ``ESTEL_SECOND_LAYER_STRIDE``, 1 (the default) or 2,
    and ``ESTEL_DROP_S4_DIAGONAL``, 0 (the default) or 1; another value raises a ``ValueError``
    naming the variable."""
    stride, drop = os.environ.get(STRIDE_VARIABLE, "1"), os.environ.get(DROP_VARIABLE, "0")
    if stride.strip() not in ("1", "2"):
        raise ValueError(
            f"{STRIDE_VARIABLE}={stride!r}: set it to 1 (the default) or 2 (maths_step2.md "
            "M-STRIDE), or unset it."
        )
    if drop.strip() not in ("0", "1"):
        raise ValueError(f"{DROP_VARIABLE}={drop!r}: set it to 0 (the default) or 1, or unset it.")
    return SecondLayerOptions(stride=int(stride), drop_s4_diagonal=drop.strip() == "1")


@contextlib.contextmanager
def use(stride: int = 1, drop_s4_diagonal: bool = False) -> Iterator[SecondLayerOptions]:
    """Build the operators of the block with these options: internal, for measurement.

    >>> with use(stride=2, drop_s4_diagonal=True):
    ...     operator = STOperator(data, J, L)  # doctest: +SKIP

    The plan of ``operator`` records the options; the operators built outside the block read the
    environment (:func:`current`). Nested blocks restore the previous options on exit.
    """
    global _current
    previous = _current
    _current = SecondLayerOptions(stride=stride, drop_s4_diagonal=drop_s4_diagonal)
    try:
        yield _current
    finally:
        _current = previous


def subsample_slices(ndim: int, stride: int) -> tuple[slice, ...]:
    """The slices that keep Γ, one pixel in ``stride`` along each of ``ndim`` trailing axes."""
    return (slice(None, None, stride),) * ndim
