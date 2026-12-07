"""The prototype switch of level-wise gradients, off by default: internal, for measurement
(register card LF36; maths_step2.md M-GRAD).

Automatic differentiation keeps every intermediate map of the second layer until the backward
pass. With the switch on, the loops wrap the second layer of each level in a checkpoint
(``Backend.checkpoint``): the checkpointed block takes the maps the level keeps anyway, the
first-layer moduli brought to the level and the band map, and returns the Gram products of the
level (M-GRAM); its second-layer maps are released after the forward pass and recomputed during
the backward pass, one level at a time. Two granularities: ``"level"`` wraps the second layer of
one level, every band orientation together; ``"band"`` wraps the second layer of one level and
one band orientation l3, the finer granularity of M-GRAD, which keeps less during the backward
pass at a price in time: the wavelet operators convolve every orientation of a block at once,
so each band orientation convolves the arms over every orientation and keeps one, about L
times the convolutions of ``"level"`` in the forward pass and again in the backward pass. The
time of ``"band"`` is therefore an upper bound of the cost of M-GRAD's finer granularity; a
per-orientation entry of the wavelet operators is a follow-up outside this prototype. The
values of the statistics do not change: the same operations run on the same arrays; the
gradient is the same up to the rounding of a second run of the same operations.

An operator reads the switch when it is built, from the environment variable
``ESTEL_LEVELWISE_GRAD``: unset or ``0`` (the default), ``level`` or ``band``; another value
raises a ``ValueError`` naming the variable. The plan records it (``STPlan._key`` holds it: two
plans with different granularities are different plans, so that a compiled loop is not shared
between them); a saved file records nothing of it, so a plan rebuilt from a file
(``STStatistics.load``) reads the environment of the loading process. The switch is not part of
the public API: the operators' signatures are those of ``api/manifest.json``, and the card's
Task 3 decides whether it becomes an option or goes.
"""

from __future__ import annotations

import os

VARIABLE = "ESTEL_LEVELWISE_GRAD"
"""The environment variable of the switch."""

OFF = "0"
"""The default: the present computation, every intermediate map kept by autodiff."""

GRANULARITIES = (OFF, "level", "band")
"""The values of the switch: off, one checkpoint per level, one per level and band
orientation."""


def from_environment() -> str:
    """The granularity the environment sets, ``"0"`` (the default), ``"level"`` or ``"band"``;
    another value raises a ``ValueError`` naming the variable."""
    value = os.environ.get(VARIABLE, OFF).strip()
    if value == "":
        return OFF
    if value not in GRANULARITIES:
        raise ValueError(
            f"{VARIABLE}={value!r}: set it to 0 (the default, every map kept), level (the "
            "second layer of each level recomputed in the backward pass) or band (each level "
            "and band orientation; maths_step2.md M-GRAD, register card LF36), or unset it."
        )
    return value
