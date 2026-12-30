"""The synthesis API: ``synthesize_from_maps``, ``synthesize_from_stats`` and ``SynthesisResult``
(transfer document, Part II, §12.9; maths.md section 5; task T6.1, issue #28).

A synthesis looks for fields u whose statistics match those of a target, with STL's settings:
the pre-filter of the geometry, the standardisation of the target, the
weighted loss on the vector of the canonical set (maths.md M-CANON), the 2D power spectrum included,
and the L-BFGS of the backend, PyTorch's with STL's settings (M-SYN-TARGET to M-SYN-OPS). The
Gaussian start is ESTEL's since LF59: a power law fitted on the target on 2D data, a white noise
with its variance on HEALPix data (M-SYN-INIT); a start that is given is used as in STL. On 2D
data since LF59, the Nyquist disc is the scale space of the model: the running field has no
power beyond it at any evaluation, ``var``, the only statistic that sees it there, is out of the
loss, and the target is not pre-filtered (M-SYN-LOSS, M-SYN-TARGET). Since LF70 L-BFGS then
optimises a variable of which the running field is a filtered copy, of spectral index 2 when the
field follows the power law of the target; the loss and its statistics are those of the running
field (M-SYN-PRECOND). What ESTEL adds besides is checkpoints (maths.md §5.8).
In 1.0.0 the fields are periodic 2D fields or full HEALPix skies, without missing values (LF47);
HEALPix fields are synthesised without the pre-filter and without the spectrum (OP-77, LF24).
On the JAX backend the L-BFGS is optax's, with the same settings and another line search: its
trajectories differ from PyTorch's (reference, §10.3.3; LF1).

The driver is not traced code: it reads the losses and the counts of the optimizer to write
checkpoints and to stop. The loss itself is pure (``estel.synthesis._loss``).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from .._config import default_dtype
from .._reference import STATISTICS_REFERENCE, SYNTHESIS_REFERENCE
from ..backend import _registry
from ..backend._protocol import Backend, LbfgsState
from ..data._base import Data, geometry_class
from ..functional._scattering import held_reference
from ..scattering._filters import STFiltersSingleDomain
from ..scattering._operator import STOperator
from ..scattering._plan import STPlanSingleDomain, _label_of_mean, resolve_compute_ps
from ..spectra._estimators import (
    SpectrumEstimatorPlanCartesian,
    build_spectrum_plan_cartesian,
)
from ..statistics._arrays import device_of
from ..statistics._grid import FAMILIES
from ..statistics._normalization import _NormReference
from ..statistics._statistics import _NO_REDUCTION, STStatistics
from ..wavelets._checks import _is_int
from ..wavelets._operator import default_scales_cartesian
from . import _checkpoints
from ._init import (
    STANDARD_INDEX_2D,
    PowerLaw,
    coloured_2d,
    fit_power_law_2d,
    fit_power_law_s2_2d,
    gaussian_start,
    inverse_amplitude,
    kept_modes_2d,
    power_law_amplitude_2d,
    scale_gains_2d,
    scaled_to_variance,
    unstandardize,
    variable_amplitude_2d,
)
from ._loss import Objective, flatten, weights_of

# The settings of STL's optimize_lbfgs that the synthesis functions do not take (M-SYN-LBFGS).
TOLERANCE_GRAD = 1e-12
TOLERANCE_CHANGE = 1e-15
# The options of the operators a synthesis takes from st_kwargs: J only, as STL's user level
# (maths.md M-SYN-OPS); L and the rest are the defaults, and the synthesis sets the others.
ST_KWARGS = ("J",)
# The geometries of the syntheses of ESTEL 1.0.0, by their tag (``Data._geometry``): 2D data and
# full HEALPix skies (maths.md section 5); 1D data and tensor products are refused.
_SYNTHESIS_TAGS = ("2d", "healpix")
# The families of the statistics of a synthesis, without the power spectrum (M-SYN-LOSS).
_FAMILIES = tuple(name for name in FAMILIES if name != "PS")
# The settings a resumed run must share with the run that wrote its checkpoint. A checkpoint
# without ``n_terms`` is of a version before LF58, whose loss, from statistics, could be divided by
# the number of target maps, which nothing else in it says.
_SAME_RUN = (
    "entry",
    "backend",
    "dtype",
    "running_shape",
    "mean_field",
    "J",
    "L",
    "lr",
    "history_size",
    "spectrum",
    "weights",
    "n_terms",
    "target_sha256",
)


class SynthesisResult:
    """The result of ``synthesize_from_maps`` or ``synthesize_from_stats``.

    Read :attr:`field`, the synthesised fields; :attr:`losses`, the loss after each iteration,
    and :attr:`intensive_losses`, the same per real term of the loss;
    :attr:`n_iter` and :attr:`n_evals`, the iterations and the evaluations of the loss, which
    differ (maths.md M-SYN-LBFGS, OP-74); :attr:`checkpoints`, the files this call wrote; and
    :attr:`manifest`, the settings of the run.
    """

    __slots__ = ("_checkpoints", "_converged", "_field", "_losses", "_manifest", "_n_evals")

    _field: Any
    _losses: NDArray[Any]
    _n_evals: int
    _converged: bool
    _checkpoints: tuple[str, ...]
    _manifest: dict[str, Any]

    def __init__(self) -> None:
        raise TypeError(
            "A SynthesisResult is returned by estel.synthesize_from_maps or "
            "estel.synthesize_from_stats, not built."
        )

    @classmethod
    def _create(cls, **parts: Any) -> SynthesisResult:
        new = cls.__new__(cls)
        for name, value in parts.items():
            object.__setattr__(new, f"_{name}", value)
        return new

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("A SynthesisResult is immutable.")

    @property
    def field(self) -> Any:
        """The synthesised fields, an array of the backend, de-standardised (M-SYN-OUT).

        Its axes are those of the array of the target, with ``n_batch`` in place of the batch
        axis, from maps as from their statistics, and for an array as for a ``Data`` object built
        from it (LF58): ``(N1, N2)`` gives ``(N1, N2)``, or ``(n_batch, N1, N2)`` for more than
        one field; ``(Nc, N1, N2)`` gives ``(Nc, N1, N2)`` or ``(n_batch, Nc, N1, N2)``;
        ``(Nb, Nc, N1, N2)`` always gives ``(n_batch, Nc, N1, N2)``. HEALPix data are the same with
        one pixel axis.
        """
        return self._field

    @property
    def losses(self) -> NDArray[Any]:
        """The loss after each iteration of the run, a NumPy array of length :attr:`n_iter`,
        those before a checkpoint included when the run was resumed from it."""
        return self._losses.copy()

    @property
    def intensive_losses(self) -> NDArray[Any]:
        """:attr:`losses` divided by the number of real terms the loss sums
        (``manifest["n_terms"]``), so that syntheses with other scales, orientations, channels or
        families compare (M-SYN-LOSS, "The intensive loss", which gives typical values)."""
        found: NDArray[Any] = self._losses / self._manifest["n_terms"]
        return found

    @property
    def n_iter(self) -> int:
        """The iterations of L-BFGS done in the run."""
        return int(self._losses.shape[0])

    @property
    def n_evals(self) -> int:
        """The evaluations of the loss counted by L-BFGS in the run: those of its line
        searches and the first, at the start (OP-74). The cap ⌊5 x ``max_iter`` / 4⌋ is
        checked between iterations only, as in PyTorch (M-SYN-LBFGS), so a run can exceed it by
        the evaluations of its last iteration."""
        return self._n_evals

    @property
    def converged(self) -> bool:
        """Whether the run stopped on a tolerance of L-BFGS (M-SYN-LBFGS) rather than on
        ``max_iter`` or on the evaluation budget."""
        return self._converged

    @property
    def checkpoints(self) -> tuple[str, ...]:
        """The checkpoint files this call wrote, in order; the last one resumes the run."""
        return self._checkpoints

    @property
    def manifest(self) -> dict[str, Any]:
        """The settings of the run: the entry, the backend, dtype and device, the seed, the
        start (``start``: its ``kind``, ``"power_law"`` with the ``index`` β and the
        ``log_amplitude`` ln A, nested lists of shape ``(Nr, Nc)``, one entry per row of the
        target's reference and per channel, ``"white"``, ``"given"``, or ``"unknown"``
        for a run resumed from a checkpoint that does not say; M-SYN-INIT), the variable
        that L-BFGS optimised (``preconditioning``: the kind ``"power_law"`` with the
        ``index``, the ``log_amplitude`` and the ``standard_index`` of its filter, or
        ``"none"`` when it optimised the running field itself; M-SYN-PRECOND), the
        shapes, the number of real terms the loss sums (``n_terms``), the operator's J and L,
        the power spectrum in the loss (``spectrum``: its number of bins, J, J_min and
        estimator, or ``None`` without it), the settings of L-BFGS, the
        weights, the versions of ESTEL and of its references, and the checkpoint the run was
        resumed from."""
        return dict(self._manifest)

    def __repr__(self) -> str:
        shape = tuple(int(n) for n in self._field.shape)
        return (
            f"SynthesisResult(field shape={shape}, n_iter={self.n_iter}, "
            f"n_evals={self._n_evals}, final loss={self._final_loss()}"
            f"{self._final_intensive_loss()}, "
            f"converged={self._converged})"
        )

    def _final_loss(self) -> float | None:
        return float(self._losses[-1]) if self._losses.shape[0] else None

    def _final_intensive_loss(self) -> str:
        if not self._losses.shape[0]:
            return ""
        return f" ({float(self.intensive_losses[-1]):.3g} per real term)"


# ---------------------------------------------------------------------- the two entries


def synthesize_from_maps(
    target: Any,
    *,
    n_batch: int = 1,
    running_shape: tuple[int, int] | None = None,
    init: Any = "gaussian",
    mean_field: bool = True,
    compute_PS: bool | None = None,  # noqa: N803 (STL's name)
    max_iter: int = 100,
    history_size: int = 50,
    lr: float = 1.0,
    seed: int = 0,
    st_kwargs: Mapping[str, Any] | None = None,
    checkpoint_every: int | None = None,
    checkpoint_dir: str | os.PathLike[str] | None = None,
    resume_from: str | os.PathLike[str] | None = None,
) -> SynthesisResult:
    """Synthesise ``n_batch`` fields whose statistics match those of the target maps (maths.md
    section 5).

    On 2D data the fields have no power beyond the Nyquist disc, the scales the loss
    constrains, 1/2 cycle per pixel in every direction whatever the shape (M-SYN-NYQ):
    ``var`` is out of the loss, and stays in the statistics (M-SYN-LOSS). The target is taken
    as given, not pre-filtered. Compare statistics the loss does not hold, the distribution of
    the pixels for instance, with those of the target filtered to the disc (M-SYN-TARGET).
    L-BFGS optimises a variable of which the fields are a filtered copy; the filter is such that
    the variable has the spectral index 2 when the fields follow the power law fitted on the
    target. The loss and its statistics are those of the fields (M-SYN-PRECOND). The manifest
    of the result says so (``manifest["preconditioning"]``).

    Parameters
    ----------
    target : Data or array_like
        The target maps: an ``estel.Data2D``, periodic and without missing values, or an array
        of shape ``(N1, N2)``, ``(Nc, N1, N2)`` or ``(Nb, Nc, N1, N2)``, taken as periodic 2D
        data; or an ``estel.DataHealpix`` of the full sky, without ``cell_ids`` and without
        missing values. Non-periodic, partial-sky and masked targets come later (LF47).
    n_batch : int
        The number of fields synthesised. With ``mean_field=False`` it must be the target's Nb.
    running_shape : tuple of int or None
        On 2D data, the spatial shape ``(N1, N2)`` of the synthesised fields; by default the
        target's. HEALPix fields are synthesised at the target's depth: ``running_shape``
        raises there (OP-101).
    init : str or array_like
        ``"gaussian"`` (the default): a Gaussian field drawn with ``seed``. On 2D data its
        spectrum is a power law of index at most 4, fitted on the binned spectrum of the target
        and lifted above it in every bin, or, without the spectrum in the loss, fitted on its S2
        and lifted above it at every scale; it is then pre-filtered. On HEALPix data it is a
        white noise scaled to the variance of the target (M-SYN-INIT, M-SYN-NYQ). Or an array
        that broadcasts to
        ``(n_batch, Nc, *spatial)``, in the standardised units of the target, used as it is,
        then pre-filtered on 2D data. HEALPix fields have no pre-filter in 1.0.0 (OP-77). The
        manifest of the result says which start was used, and the index and amplitude of the
        power law (``manifest["start"]``).
    mean_field : bool
        Take the target maps as draws of one process (True, the default): they are standardised
        together, by one mean and one standard deviation per channel, and the statistics are
        compared averaged over the batch, so that ``n_batch`` may differ from the target's Nb. Or
        take each map on its own, standardised and compared map by map (M-SYN-TARGET, M-SYN-LOSS).
        The loss is not divided by the number of maps.
    compute_PS : bool or None
        Whether the 2D power spectrum enters the loss, as the last family of its vector
        (M-SYN-OPS, M-SYN-LOSS), by the rule of ``STOperator``: ``None`` (the default) puts it
        in on 2D data, whose fields are periodic, and leaves it out on HEALPix data, which have
        no spectrum (OP-77, LF24); True puts it in, on 2D data only; False leaves it
        out. With the spectrum, both operators take J and the number of bins: the smaller of
        the defaults of the target and of the synthesised fields, each from its own size,
        whatever J; J_min is 0 and the estimator ``fft``.
    max_iter : int
        The iterations of L-BFGS of the whole run, those before ``resume_from`` included; the
        evaluations of the loss are capped at ⌊5 x ``max_iter`` / 4⌋ (M-SYN-LBFGS, OP-74).
    history_size : int
        The correction pairs L-BFGS keeps: 50 by default (M-SYN-LBFGS).
    lr : float
        The step size of L-BFGS: 1.0 by default (M-SYN-LBFGS).
    seed : int
        The seed of the Gaussian start, 0 by default: every random draw of ESTEL takes an
        explicit seed, and ESTEL has no global seed (OP-55).
    st_kwargs : mapping or None
        Options of the scattering operators: ``J`` only, by default the smaller of the default
        J of the target and of the synthesised fields (max(1, depth - 1) on HEALPix data,
        M-DEF-HEALPIX); L and the channel pairs are the defaults (M-SYN-OPS). Any other key
        raises an error.
    checkpoint_every, checkpoint_dir
        Write a checkpoint to ``checkpoint_dir`` every ``checkpoint_every`` iterations, and at
        the end of the run: ``checkpoint_000010.npz`` after 10 iterations (maths.md §5.8).
        Give both or neither. Give each synthesis its own directory: checkpoints are named by
        iteration, so two syntheses writing to one directory overwrite each other's.
    resume_from : str, os.PathLike or None
        A checkpoint file: the run continues from it with the same trajectory, on the same
        device, up to ``max_iter`` iterations in all. The target and the settings must be those
        of the run that wrote it. With ``max_iter`` reached, the checkpoint is the result.

    Returns
    -------
    SynthesisResult
        The fields, de-standardised with the target's mean and standard deviation, the losses,
        the counts, the checkpoints written and the manifest of the run (M-SYN-OUT).
    """
    _refuse_tensor_prod(target, "synthesize_from_maps", "target")
    data = _target_data(target)
    _check_periodic(data, "the target")
    with_ps = resolve_compute_ps(compute_PS, type(data))
    options = _st_options(st_kwargs)
    n_batch = _positive_int("n_batch", n_batch)
    _check_flag("mean_field", mean_field)
    if not mean_field and n_batch != data.n_batch:
        raise ValueError(
            f"mean_field=False compares the statistics map by map, so n_batch ({n_batch}) must "
            f"be the number of target maps ({data.n_batch}) (M-SYN-LOSS). Pass n_batch="
            f"{data.n_batch}, or mean_field=True."
        )
    shape = _running_shape(running_shape, type(data), data.shape[2:])
    setup = _maps_setup(data, n_batch, shape, mean_field, with_ps, options)
    return _synthesize(
        "maps",
        setup,
        init=init,
        max_iter=max_iter,
        history_size=history_size,
        lr=lr,
        seed=seed,
        checkpoint_every=checkpoint_every,
        checkpoint_dir=checkpoint_dir,
        resume_from=resume_from,
    )


class _Setup(NamedTuple):
    """What a synthesis has before L-BFGS (:func:`_setup`): the loss, which holds the running
    data (``objective.template``), the statistics of the target, and the operator of the running
    fields."""

    objective: Objective
    stats: STStatistics
    running_op: STOperator


def _maps_setup(
    data: Data,
    n_batch: int,
    running_shape: tuple[int, ...],
    mean_field: bool,
    with_spectrum: bool,
    options: Mapping[str, Any],
) -> _Setup:
    """A synthesis from maps is a synthesis from the statistics of these maps (LF58; M-SYN-TARGET,
    M-SYN-OPS): the target as given, not pre-filtered (LF59), its statistics with
    ``norm="self"``, standardised over the batch with ``mean_field``, map by map without it, and
    their reference averaged over the batch or not alike; then :func:`_setup`. The spatial
    ``running_shape`` is that of the synthesised fields.

    The operator takes J and, with the spectrum, the number of bins: the smaller of the two
    fields' defaults, each from its own size, whatever J (STL: the smaller
    ``get_CS_op().n_bins``); J_min 0, and the estimator ``fft`` of periodic fields. With the
    target's shape and no J given, it takes the defaults of the geometry itself (M-DEF,
    M-DEF-HEALPIX), which are then the smaller of the two."""
    J = options.get("J")  # noqa: N806 (maths.md notation)
    running = data
    if running_shape != data.shape[2:]:  # 2D only (OP-101)
        zeros = (1, data.n_channels, *running_shape)
        backend = _registry.backend_named(data.backend)
        running = _running_data(
            type(data), data._meta(), zeros, data.array.dtype, data.array.device, backend
        )
        if J is None:
            J = min(default_scales_cartesian(data), default_scales_cartesian(running))  # noqa: N806
    # The number of bins: the smaller of the two fields' defaults, whatever J (M-SYN-OPS); with
    # the target's shape and the default J, the operator's own default.
    spectrum: dict[str, Any] = (
        {
            "compute_PS": True,
            "n_bins": min(_default_n_bins_2d(data), _default_n_bins_2d(running)),
        }
        if with_spectrum and J is not None
        else {"compute_PS": with_spectrum}
    )
    operator = STOperator(data, J, standardize="batch" if mean_field else True, **spectrum)
    stats = operator.apply(data, norm="self", ref_batch_mean=mean_field)
    return _setup(stats, n_batch, running_shape, mean_field, operator)


def _setup(
    stats: STStatistics,
    n_batch: int,
    running_shape: tuple[int, ...],
    mean_field: bool,
    operator: STOperator | None = None,
) -> _Setup:
    """The one path of both entries (LF58): the loss on ``n_batch`` running fields of the spatial
    ``running_shape``, against ``stats``, the statistics of the target with their reference,
    weighted and flattened (M-SYN-LOSS). The running fields have the geometry and the static
    metadata of ``stats``, periodic and without mask, and their operator every option of
    ``stats``, but the standardisation: a running field is never standardised (M-SYN-INIT).

    ``operator``, from maps, is the one that computed ``stats``: when it takes the running
    fields (the same shape, ``pbc`` and mask), its plan and its filters serve both and nothing is
    built again (M-SYN-OPS); otherwise, and from statistics, the running fields have an operator
    of their own."""
    plan = cast(STPlanSingleDomain, stats._plan)
    backend = _registry.backend_named(stats._backend)
    # norm="self" holds one, of one row or Nb, since the batch has one mask or none.
    reference = cast(_NormReference, held_reference(stats))
    template = _running_data(
        plan.geometry,
        plan.meta,
        (n_batch, plan.n_channels, *running_shape),
        getattr(backend.xp, default_dtype()),
        device_of(stats._buffer),
        backend,
    )
    # On a partial HEALPix sky pbc follows cell_ids, and is False.
    _check_periodic(template, "the data of these statistics")
    if operator is not None and _fits(operator, template):
        running_op = operator._not_standardizing()
    else:
        # With the spectrum, its number of bins and J_min are those of the statistics (OP-76); its
        # J is the operator's, and the estimator of the periodic running fields is fft.
        spectrum: dict[str, Any] = {"compute_PS": False}
        if plan.spectrum is not None and "PS" in {g.name for g in stats._grids}:
            bins = plan.spectrum
            spectrum = {"compute_PS": True, "n_bins": bins.n_bins, "Jmin": bins.Jmin}
        running_op = STOperator(
            template,
            plan.J,
            plan.L,
            standardize=False,
            cross_matrix=plan.cross_matrix,
            **spectrum,
        )
    objective = Objective(
        template=template,
        plan=running_op.plan,
        filters=running_op.filters,
        reference=reference,
        target=backend.stop_gradient(flatten(stats, mean_field)),
        mean_field=mean_field,
    )
    return _Setup(objective, stats, running_op)


def _synthesize(
    entry: str,
    setup: _Setup,
    *,
    init: Any,
    max_iter: int,
    history_size: int,
    lr: float,
    seed: int,
    checkpoint_every: int | None,
    checkpoint_dir: str | os.PathLike[str] | None,
    resume_from: str | os.PathLike[str] | None,
) -> SynthesisResult:
    """The run of both entries (LF58): L-BFGS on the loss of ``setup``, the fields
    de-standardised, then given the axes of the target (M-SYN-OUT)."""
    objective, stats = setup.objective, setup.stats
    backend = _registry.backend_named(stats._backend)
    settings = _settings(entry, backend, objective, setup.running_op, max_iter, history_size, lr)
    run = _optimize(
        backend,
        objective,
        init,
        seed,
        settings,
        checkpoint_every,
        checkpoint_dir,
        resume_from,
    )
    field = run.u
    removed = _removed(backend, stats, objective.mean_field)
    if removed is not None:
        field = unstandardize(field, *removed)
    return _result(_target_axes(field, stats._leading), run, settings, resume_from)


def _removed(backend: Backend, stats: STStatistics, mean_field: bool) -> tuple[Any, Any] | None:
    """The μ and sigma that de-standardise the result (M-SYN-OUT), ``(1, Nc)`` or ``(Nb, Nc)``:
    those removed from the target, one pair for the batch with ``standardize="batch"``, one per
    map otherwise; ``None`` when nothing was removed. With ``mean_field`` and one pair per map,
    the batch mean of the μ and the square root of that of the sigma²: the variance of the result
    is then the mean of those of the targets, each about its own mean, as with the batch
    standardisation."""
    if stats._standardization is None:
        return None
    mean, std = stats._standardization
    if mean_field and int(mean.shape[0]) > 1:
        xp = backend.xp
        mean = xp.mean(mean, axis=0, keepdims=True)
        std = xp.sqrt(xp.mean(std * std, axis=0, keepdims=True))
    return mean, std


def synthesize_from_stats(
    stats: STStatistics,
    *,
    n_batch: int,
    running_shape: tuple[int, int] | None = None,
    init: Any = None,
    mean_field: bool = True,
    max_iter: int = 100,
    history_size: int = 50,
    lr: float = 1.0,
    seed: int = 0,
    checkpoint_every: int | None = None,
    checkpoint_dir: str | os.PathLike[str] | None = None,
    resume_from: str | os.PathLike[str] | None = None,
) -> SynthesisResult:
    """Synthesise ``n_batch`` periodic fields whose statistics match ``stats`` (maths.md
    section 5).

    The spectrum enters the loss if and only if ``stats`` hold it (M-SYN-OPS); to synthesise
    without it from statistics that hold it, pass
    ``stats.select(["mean", "var", "S1", "S2", "S3", "S4"])``. The synthesised
    fields are periodic and without missing values; statistics whose mask left a mean without
    valid pixels (OP-3), or with a single one (M-COV), are refused (LF47); the
    statistics of a partial HEALPix sky are refused (LF47). The running fields have the geometry
    and the static metadata of ``stats`` (their depth, on HEALPix data), and every option of the
    running operator, J, L, the channel pairs and, with the spectrum, its number of bins and
    J_min, comes from ``stats`` (OP-76); the estimator of the spectrum is ``fft``.
    ``stats`` are not modified (OP-70).

    From the statistics that :func:`synthesize_from_maps` computes of its target, the synthesis is
    the same (LF58): ``STOperator(data, standardize="batch").apply(data, norm="self",
    ref_batch_mean=True)`` with ``mean_field=True``, and ``STOperator(data).apply(data)`` with
    ``mean_field=False``. The statistics also bring J and the number of bins of the spectrum, which
    :func:`synthesize_from_maps` chooses by a rule of its own (M-SYN-OPS): with ``J`` given or
    another ``running_shape``, pass to ``STOperator`` the ``J`` and the ``n_bins`` that the
    manifest of the synthesis from the maps gives.

    With ``mean_field=True``, statistics of several maps standardised one by one, or normalised by
    a reference of each map (``ref_batch_mean=False``, the default of ``apply``), and statistics
    of maps not standardised, raise a warning, and the synthesis runs on them as they are: it is
    then another one than from the maps. The loss is not divided by the number of target maps
    (M-SYN-LOSS).

    The fields are de-standardised with the mean and the standard deviation removed from the
    target (M-SYN-OUT): those of the batch, or, for maps standardised one by one and
    ``mean_field=True``, the batch mean of the means and the root of the batch mean of the
    variances. With ``standardize=False`` they are left in the units of the statistics. They have
    the axes of the array the statistics were computed from, as :attr:`SynthesisResult.field` says.

    On 2D data the fields have no power beyond the Nyquist disc, ``var`` is out of the loss
    (M-SYN-LOSS), and L-BFGS optimises a variable of which the fields are a filtered copy, as
    for :func:`synthesize_from_maps` (M-SYN-PRECOND).

    Parameters
    ----------
    stats : STStatistics
        The statistics of 2D data or of a full HEALPix sky, computed with ``norm="self"``, not
        reduced, holding exactly the families ``mean``, ``var``, S1 to S4, and, on 2D data, the
        power spectrum ``PS`` or not; their normalisation, ``ref_batch_mean`` and
        standardisation are those the caller chose (M-SYN-TARGET).
    n_batch : int
        The number of fields synthesised.
    running_shape : tuple of int or None
        As for :func:`synthesize_from_maps`; taken on 2D data only (OP-101).
    init : str, array_like or None
        ``None`` or ``"gaussian"`` for the Gaussian start drawn with ``seed``, as for
        :func:`synthesize_from_maps`: a power law fitted on the spectrum that ``stats`` hold,
        or on their S2 when they hold none, and on HEALPix data a white noise with the variance
        of their reference (M-SYN-INIT); or an array that broadcasts to ``(n_batch, Nc, *spatial)``.
    mean_field : bool
        With ``mean_field=True`` (the default) the loss compares the batch means; with
        ``mean_field=False``, ``n_batch`` must be the Nb of ``stats``.
    max_iter, history_size, lr, seed, checkpoint_every, checkpoint_dir, resume_from
        As for :func:`synthesize_from_maps`.
    """
    _refuse_tensor_prod(stats, "synthesize_from_stats", "stats")
    if not isinstance(stats, STStatistics):
        raise TypeError(
            f"synthesize_from_stats takes STStatistics, got {type(stats).__name__}; to start "
            "from maps, use estel.synthesize_from_maps."
        )
    plan = stats._plan
    if not isinstance(plan, STPlanSingleDomain):
        raise _error_tensor_prod(
            "synthesize_from_stats", "these are the statistics of a tensor product"
        )
    if plan.geometry._geometry not in _SYNTHESIS_TAGS:
        raise ValueError(
            f"synthesize_from_stats: these statistics are of {plan.geometry.__name__} data; "
            "syntheses of ESTEL 1.0.0 are of 2D data and full-sky HEALPix fields (maths.md "
            "section 5). Pass the statistics of estel.Data2D or estel.DataHealpix maps."
        )
    if plan.elements:  # before the reference and the options, whose advice would not help
        raise ValueError(
            "synthesize_from_stats: these statistics have one mask per batch element, and the "
            "elements do not all have the same coefficients (maths.md M-MASK-BATCH): syntheses "
            "with missing data come later (LF47). Pass the statistics of complete maps."
        )
    if stats._norm != "self" or stats._reference is None:
        raise ValueError(
            f'synthesize_from_stats: these statistics were computed with norm="{stats._norm}"; '
            'a synthesis needs the reference of norm="self" (M-SYN-TARGET). Compute them '
            'with STOperator(...).apply(data, norm="self").'
        )
    without_auto = [c for c in range(plan.n_channels) if c not in plan.pairs.auto]
    if without_auto:
        raise ValueError(
            f"synthesize_from_stats: these statistics were normalised with channel(s) "
            f"{without_auto} without their diagonal entry in cross_matrix, which ESTEL no longer "
            "normalises (maths.md M-NORM, M-CHAN, OP-30): such statistics come only from a file "
            "written by an earlier version. Compute them again with every diagonal entry of "
            'cross_matrix set, STOperator(data, cross_matrix=...).apply(data, norm="self").'
        )
    families = {g.name for g in stats._grids}
    if stats._reductions != _NO_REDUCTION or families - {"PS"} != set(_FAMILIES):
        raise ValueError(
            "synthesize_from_stats: these statistics are reduced or selected; a synthesis "
            "compares the full statistics of M-SYN-LOSS: mean, var, S1 to S4, and the power "
            "spectrum PS or not. Pass the statistics as STOperator.apply returns them, or, to "
            f"leave the spectrum out of the loss, stats.select({list(_FAMILIES)})."
        )
    _check_no_empty_means_single_domain(plan)
    n_batch = _positive_int("n_batch", n_batch)
    _check_flag("mean_field", mean_field)
    n_target = int(stats.full_grid("mean").shape[0])
    if not mean_field and n_batch != n_target:
        raise ValueError(
            f"mean_field=False compares the statistics map by map, so n_batch ({n_batch}) must "
            f"be the Nb of the statistics ({n_target}) (M-SYN-LOSS). Pass n_batch={n_target}, "
            "or mean_field=True."
        )
    if stats._reference.n_batch not in (1, n_batch):
        raise ValueError(
            f"these statistics were normalised by a reference of each of their {n_target} maps "
            f"(ref_batch_mean=False), which cannot normalise n_batch={n_batch} fields (M-NORM). "
            'Compute the statistics with STOperator(data, standardize="batch").apply(data, '
            'norm="self", ref_batch_mean=True), as synthesize_from_maps does.'
        )
    if mean_field and not _takes_the_maps_together(stats, n_target):
        # The reference of a single map is that of its batch, whatever ref_batch_mean.
        normalised = f" and ref_batch_mean={stats._ref_batch_mean}" if n_target > 1 else ""
        warnings.warn(
            "synthesize_from_stats: these statistics were computed with standardize="
            f"{plan.standardize!r}{normalised}, and mean_field=True takes the target maps as "
            "draws of one process, standardised together and normalised by one reference. "
            "Compute them again with STOperator(data, "
            'standardize="batch").apply(data, norm="self", ref_batch_mean=True), as '
            "synthesize_from_maps does. The synthesis runs on the statistics as they are "
            "(maths.md M-SYN-TARGET).",
            UserWarning,
            stacklevel=2,
        )
    shape = _running_shape(running_shape, plan.geometry, plan.spatial_shape)
    return _synthesize(
        "stats",
        _setup(stats, n_batch, shape, mean_field),
        init="gaussian" if init is None else init,
        max_iter=max_iter,
        history_size=history_size,
        lr=lr,
        seed=seed,
        checkpoint_every=checkpoint_every,
        checkpoint_dir=checkpoint_dir,
        resume_from=resume_from,
    )


def _takes_the_maps_together(stats: STStatistics, n_target: int) -> bool:
    """Whether the ``n_target`` maps of ``stats`` were taken together, as
    ``synthesize_from_maps`` takes them with ``mean_field=True`` (M-SYN-TARGET): standardised by
    one μ and one sigma per channel (``standardize="batch"``) and normalised by one reference
    (``ref_batch_mean=True``). For a single map ``standardize=True`` is the same standardisation
    (M-STD), and its reference is that of its batch."""
    standardized = stats._plan.standardize
    if n_target == 1:
        return standardized is True or standardized == "batch"
    return standardized == "batch" and stats._ref_batch_mean


# ---------------------------------------------------------------------- the driver


class _Run(NamedTuple):
    """What :func:`_optimize` returns: u, the running field as L-BFGS leaves it, before any
    de-standardisation (M-SYN-INIT, M-SYN-OUT); the loss
    after each iteration; the evaluations counted by L-BFGS; whether the run converged; the
    checkpoint files written; the seed of the start (``seed``, or that of the checkpoint
    resumed); what the start was (:func:`_first_field`, or what the checkpoint resumed
    says); and the variable L-BFGS optimised (:func:`_preconditioning`)."""

    u: Any
    losses: NDArray[Any]
    n_evals: int
    converged: bool
    written: tuple[str, ...]
    seed: int
    start: dict[str, Any]
    preconditioning: dict[str, Any]


def _optimize(
    backend: Backend,
    objective: Objective,
    init: Any,
    seed: int,
    settings: dict[str, Any],
    every: int | None,
    directory: str | os.PathLike[str] | None,
    resume_from: str | os.PathLike[str] | None,
) -> _Run:
    """Run L-BFGS (M-SYN-LBFGS) on the running data of ``objective`` in chunks between
    checkpoints, each resuming from the state of the last, with what is left of the
    iterations and of the evaluation budget: the iterates are those of a single call."""
    running = objective.template
    max_iter = _positive_int("max_iter", settings["max_iter"])
    every = _checkpoint_settings(every, directory)
    budget = max_iter * 5 // 4
    losses: list[NDArray[Any]] = []
    if resume_from is not None:
        checkpoint = _checkpoints.load(resume_from)
        _check_same_run(checkpoint.meta, settings, resume_from)
        state: LbfgsState | None = checkpoint.state
        losses.append(np.asarray(checkpoint.losses))
        done, evals = int(checkpoint.meta["n_iter"]), int(checkpoint.meta["n_evals"])
        converged = bool(checkpoint.meta["converged"])
        seed = int(checkpoint.meta["seed"])
        start = dict(checkpoint.meta.get("start", {"kind": "unknown"}))
        # A checkpoint that says nothing of a variable holds none: its optimizer state is that
        # of u, and its run goes on as it was.
        variable = dict(checkpoint.meta.get("preconditioning", {"kind": "none"}))
        amplitude = _variable_amplitude_2d(backend, objective, variable, settings["dtype"])
        if (amplitude is None) != (checkpoint.variable is None):
            raise ValueError(
                f"resume_from={str(resume_from)!r}: its manifest and its arrays disagree on the "
                "variable of L-BFGS (maths.md M-SYN-PRECOND): the file was changed after it was "
                "written. Resume from a checkpoint as a synthesis wrote it."
            )
        stored = checkpoint.field if checkpoint.variable is None else checkpoint.variable
        x = backend.asarray(stored, settings["dtype"], device_of(running.array))
    else:
        u, start = _first_field(backend, init, seed, objective, settings["dtype"])
        variable = _preconditioning(_law_of_start_2d(backend, objective, start))
        amplitude = _variable_amplitude_2d(backend, objective, variable, settings["dtype"])
        x = u if amplitude is None else coloured_2d(backend, u, amplitude.inverse)
        state, done, evals, converged = None, 0, 0, False

    def field_of(v: Any) -> Any:
        """The running field of the variable ``v`` (M-SYN-PRECOND); without it, ``v`` projected
        by the pre-filter of the geometry (M-SYN-LOSS, "The projection"), which leaves HEALPix
        fields as they are: no power beyond the Nyquist disc at any evaluation."""
        if amplitude is None:
            return running._nyquist_filter(v)
        return coloured_2d(backend, v, amplitude.forward)

    def kept(v: Any) -> Any:
        """The running field to store and return: without the variable, the iterate itself, which
        the projection leaves unchanged to rounding, so that a run resumes on the same bits."""
        return v if amplitude is None else field_of(v)

    def loss_of_variable(v: Any) -> Any:
        """The loss as a function of the variable optimised (M-SYN-PRECOND)."""
        return objective(field_of(v))

    written: list[str] = []
    while not converged and done < max_iter and evals < budget:
        chunk = max_iter - done if every is None else min(every - done % every, max_iter - done)
        result = backend.lbfgs(
            loss_of_variable,
            x,
            lr=settings["lr"],
            max_iter=chunk,
            max_eval=budget - evals,
            history_size=settings["history_size"],
            tolerance_grad=TOLERANCE_GRAD,
            tolerance_change=TOLERANCE_CHANGE,
            state=state,
        )
        n = int(result.losses.shape[0])
        x, state = result.x, result.state
        losses.append(np.asarray(backend.to_numpy(result.losses)))
        done, evals = done + n, evals + result.n_evals
        converged = result.converged
        over = converged or done >= max_iter or evals >= budget
        if every is not None and directory is not None and n and (done % every == 0 or over):
            path = _checkpoints.path_for(directory, done)
            meta = {**settings, "n_iter": done, "n_evals": evals, "converged": converged}
            _checkpoints.save(
                path,
                _checkpoints.Checkpoint(
                    field=np.asarray(backend.to_numpy(kept(x))),
                    losses=np.concatenate(losses),
                    state=state,
                    meta={**meta, "seed": seed, "start": start, "preconditioning": variable},
                    variable=None if amplitude is None else np.asarray(backend.to_numpy(x)),
                ),
            )
            written.append(str(path))
    all_losses = np.concatenate(losses) if losses else np.zeros((0,))
    return _Run(kept(x), all_losses, evals, converged, tuple(written), seed, start, variable)


class _Amplitude(NamedTuple):
    """The filter A of the preconditioning and its inverse on the modes that the pre-filter
    keeps (M-SYN-PRECOND), arrays of the backend that broadcast to the running fields."""

    forward: Any
    inverse: Any


def _law_of_start_2d(
    backend: Backend, objective: Objective, start: dict[str, Any]
) -> PowerLaw | None:
    """The power law of the target, for the filter of the preconditioning (M-SYN-PRECOND),
    fitted once per run: the Gaussian start fitted it or found none (``start``, what
    :func:`_first_field` says); with a start that is given, it is fitted here."""
    if start["kind"] == "power_law":
        return PowerLaw(
            np.asarray(start["index"], dtype=np.float64),
            np.asarray(start["log_amplitude"], dtype=np.float64),
        )
    return _power_law_2d(backend, objective) if start["kind"] == "given" else None


def _preconditioning(law: PowerLaw | None) -> dict[str, Any]:
    """What a run says of the variable L-BFGS optimises (``manifest["preconditioning"]``, and
    the checkpoints, which rebuild the filter from it): with the power law of the target, the
    variable of M-SYN-PRECOND, of standard index β₀; without it, the running field itself."""
    if law is None:
        return {"kind": "none"}
    return {
        "kind": "power_law",
        "index": law.beta.tolist(),
        "log_amplitude": law.log_amplitude.tolist(),
        "standard_index": STANDARD_INDEX_2D,
    }


def _variable_amplitude_2d(
    backend: Backend, objective: Objective, variable: dict[str, Any], dtype: Any
) -> _Amplitude | None:
    """The filter of the preconditioning that ``variable`` describes
    (:func:`_preconditioning`), on the grid of the running fields; ``None`` without it."""
    if variable["kind"] == "none":
        return None
    running = objective.template
    law = PowerLaw(
        np.asarray(variable["index"], dtype=np.float64),
        np.asarray(variable["log_amplitude"], dtype=np.float64),
    )
    forward = variable_amplitude_2d(
        law, kept_modes_2d(backend, running), float(variable["standard_index"])
    )
    device = device_of(running.array)
    return _Amplitude(
        backend.asarray(forward, dtype, device),
        backend.asarray(inverse_amplitude(forward), dtype, device),
    )


def _first_field(
    backend: Backend, init: Any, seed: int, objective: Objective, dtype: Any
) -> tuple[Any, dict[str, Any]]:
    """The field a run starts from, pre-filtered by its geometry (M-SYN-INIT, M-SYN-NYQ), and
    what the manifest of the run says of it (``start``).

    ``init`` given: as it is, then the pre-filter. The Gaussian start: the white noise of
    ``seed``, coloured by the power law fitted on the binned spectrum of the target and lifted
    above it in every bin, on 2D data when the loss of ``objective`` holds the spectrum, or on
    its S2, at every scale, when it does not; on HEALPix data, or when what the law is fitted on
    is not positive, the white noise, pre-filtered, then scaled so that the variance of the
    batch is the target's."""
    running = objective.template
    noise = _start(backend, init, seed, running, dtype)
    if not isinstance(init, str):
        return running._nyquist_filter(noise), {"kind": "given"}
    law = _power_law_2d(backend, objective)
    if law is None:
        variance = objective.reference.var
        white = scaled_to_variance(backend, running._nyquist_filter(noise), variance)
        return white, {"kind": "white"}
    spatial = (int(running.shape[-2]), int(running.shape[-1]))
    amplitude = backend.asarray(power_law_amplitude_2d(law, spatial), dtype, device_of(noise))
    start = {
        "kind": "power_law",
        "index": law.beta.tolist(),
        "log_amplitude": law.log_amplitude.tolist(),
    }
    return running._nyquist_filter(coloured_2d(backend, noise, amplitude)), start


def _power_law_2d(backend: Backend, objective: Objective) -> PowerLaw | None:
    """The power law of the Gaussian start (M-SYN-INIT), fitted on what the reference of the
    target holds: its binned auto spectra, the squares of σᴾˢ (M-NORM), with the bins of the
    spectrum of the running fields and the modes their pre-filter keeps; or, when the loss holds
    no spectrum, its auto S2, the squares of sigma, averaged over the orientations, with the
    kernels of the running operator. ``None`` when the data are not 2D, or when a value is not
    positive, where no logarithm exists."""
    spectrum = objective.plan._spectrum_plan
    reference = objective.reference
    # Tested on the tag, as the spectrum and the pre-filter are (``_settings``): the law is
    # drawn with a 2D FFT; LF24 updates this line when it gives HEALPix data a spectrum.
    if objective.template._geometry != "2d":
        return None
    kept = kept_modes_2d(backend, objective.template)
    # Squared in float64, whatever the dtype of the run.
    if isinstance(spectrum, SpectrumEstimatorPlanCartesian) and reference.spectrum is not None:
        sigma = np.asarray(backend.to_numpy(reference.ps_sqrt)).real.astype(np.float64)
        ps = sigma * sigma  # (Nr, Nc, n_b)
        return fit_power_law_2d(ps, spectrum.bins(), kept) if _positive(ps) else None
    sigma = np.asarray(backend.to_numpy(reference.s2_sqrt)).real.astype(np.float64)
    s2 = np.concatenate(  # (Nr, Nc, J + 1): the low-pass scale has one orientation, index 0
        [(sigma[:, :, :-1] ** 2).mean(axis=-1), sigma[:, :, -1:, 0] ** 2], axis=-1
    )
    if not _positive(s2):
        return None
    tables = cast(STFiltersSingleDomain, objective.filters).wavelets  # 2D data: a single domain
    kernels, smoothing = (
        np.asarray(backend.to_numpy(table))
        for table in (tables._conv_tables(0), tables._down_tables(0))
    )
    return fit_power_law_s2_2d(s2, scale_gains_2d(kernels, smoothing, s2.shape[-1] - 1, kept))


def _positive(values: NDArray[np.float64]) -> bool:
    """Whether every value is finite and positive, so that a power law can be fitted on them."""
    return bool(np.isfinite(values).all() and (values > 0).all())


def _start(backend: Backend, init: Any, seed: int, running: Data, dtype: Any) -> Any:
    """The start before its colouring and the pre-filter of the geometry (M-SYN-INIT): a
    Gaussian white noise drawn with ``seed``, or ``init`` broadcast to the running shape, on the
    device of the running data, where the operators compute."""
    shape = running.shape
    device = device_of(running.array)
    if isinstance(init, str):
        if init != "gaussian":
            raise ValueError(
                f'init={init!r}: pass "gaussian" for a Gaussian start, or an array of the '
                f"fields to start from, which broadcasts to {shape}."
            )
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise TypeError(f"seed={seed!r}: pass an int in [0, 2**63).")
        noise = gaussian_start(backend, seed, shape, dtype)
        if device is not None and device_of(noise) != device:
            # random_normal draws on the backend's own default device.
            noise = backend.asarray(backend.to_numpy(noise), dtype, device)
        return noise
    name = _registry.backend_of(init)
    values = np.asarray(init if name is None else _registry.backend_named(name).to_numpy(init))
    if values.dtype.kind not in "biuf":
        raise TypeError(f"init: pass real numbers, got an array of dtype {values.dtype}.")
    try:
        values = np.broadcast_to(values.astype(np.float64), shape)
    except ValueError as error:
        raise ValueError(
            f"init has shape {values.shape}, which does not broadcast to the running fields "
            f"{shape} (n_batch, Nc, *spatial)."
        ) from error
    if not np.isfinite(values).all():
        raise ValueError(
            "init has NaN or infinite values; syntheses with missing values come later "
            "(LF47). Pass finite values."
        )
    return backend.asarray(values, dtype, device)


# ---------------------------------------------------------------------- checks and helpers


def _refuse_tensor_prod(value: object, function: str, name: str) -> None:
    """Syntheses on tensor products are not part of ESTEL 1.0.0: tensor-product data are
    refused before any other check, with their own error. Read from the geometry the class
    declares, as L2 knows the mother class only (reference, §2.4)."""
    if isinstance(value, Data) and value._geometry == "tensor_prod":
        raise _error_tensor_prod(function, f"the {name} is a DataTensorProd")


def _error_tensor_prod(function: str, what: str) -> NotImplementedError:
    """The one error of a synthesis on a tensor product, tensor-product data or their
    statistics: ``what`` says which was given."""
    advice = (
        "Pass estel.Data2D or estel.DataHealpix maps, or a single 2D field as an array."
        if function == "synthesize_from_maps"
        else "Pass the statistics of estel.Data2D or estel.DataHealpix maps, computed with "
        "estel.STOperator."
    )
    return NotImplementedError(
        f"{function}: {what}; syntheses on tensor products are not part of ESTEL 1.0.0, which "
        f"synthesises 2D data and full-sky HEALPix fields (maths.md section 5). {advice}"
    )


def _target_data(target: Any) -> Data:
    """The target as a ``Data`` object: an array is taken as periodic 2D data (M-SYN-TARGET,
    M-DATA-2D), since it does not say its geometry; a HEALPix target is given as a
    ``DataHealpix``. The object holds the leading axes the array was given with."""
    if isinstance(target, Data):
        if target._geometry not in _SYNTHESIS_TAGS:
            raise ValueError(
                f"synthesize_from_maps: the target is {type(target).__name__}; syntheses of "
                "ESTEL 1.0.0 are of 2D data and full-sky HEALPix fields, estel.Data2D and "
                "estel.DataHealpix (maths.md section 5)."
            )
        return target
    if isinstance(target, STStatistics):
        raise TypeError(
            "synthesize_from_maps takes maps; to start from statistics, use "
            "estel.synthesize_from_stats."
        )
    return geometry_class("2d")(target, pbc=True)


def _check_periodic(data: Data, subject: str) -> None:
    """Syntheses of 1.0.0 are periodic and without missing values (LF47): 2D data with
    ``pbc=True``, HEALPix data of the full sky. One message for every geometry and both
    entries; ``subject`` names what is checked: "the target", "the data of these
    statistics"."""
    if data.pbc and data.mask is None:
        return
    problem = "is not periodic (pbc=False)" if not data.pbc else "has missing values"
    raise ValueError(
        f"{subject} {problem}: syntheses of ESTEL 1.0.0 take 2D data with pbc=True or a full "
        "HEALPix sky without cell_ids, without missing values; non-periodic, partial-sky and "
        "masked syntheses come later (LF47). Pass such maps, or the statistics of such maps."
    )


def _check_no_empty_means_single_domain(plan: STPlanSingleDomain) -> None:
    """Statistics whose mask left a mean without a valid pixel, or with a single one, hold fewer
    coefficients than the running operator, periodic and without mask, computes (M-MEAN, OP-3;
    M-COV, "The window"): refused, from the static plan, before the running operator is built;
    syntheses from them are LF47."""
    left_out = (
        *(("S1", j) for j in plan.empty_scales),
        *(("S3", *pair) for pair in plan.empty_s3_pairs),
        *(("S4", *triple) for triple in plan.empty_s4_triples),
        *plan.one_pixel,
    )
    if not left_out:
        return
    left, rule = "no valid pixel", "M-MEAN, OP-3"
    if plan.one_pixel:
        left, rule = "at most one valid pixel", 'M-MEAN, OP-3; M-COV, "The window"'
    raise ValueError(
        f"synthesize_from_stats: {len(left_out)} mean(s) of these statistics have {left}, "
        f"so their coefficients are NaN and not computed (maths.md {rule}): "
        f"{'; '.join(_label_of_mean(key) for key in left_out)}. Such statistics cannot be the "
        "target of a synthesis in ESTEL "
        "1.0.0, whose running fields are periodic and without missing values. Compute the "
        "target statistics without the mask, or on a region where every mean keeps at least two "
        "valid pixels (a smaller J or fewer missing values); syntheses from such statistics are "
        "card LF47."
    )


def _default_n_bins_2d(data: Data) -> int:
    """The number of bins of the spectrum of an operator built on ``data`` with its defaults
    (maths.md §1.9, "Number of bins"): J the default of an operator on these data, ⌊log₂ N_max⌋ - 1,
    and J_min 0. STL's ``get_CS_op().n_bins``, of which a synthesis takes the smaller (M-SYN-OPS),
    whatever the J of the synthesis."""
    return build_spectrum_plan_cartesian(data.shape[2:], type(data), None, None, 0).n_bins


def _check_flag(name: str, value: object) -> None:
    if not isinstance(value, bool | np.bool_):
        raise TypeError(f"{name}={value!r}: pass True or False.")


def _positive_int(name: str, value: object) -> int:
    if not _is_int(value) or value < 1:
        raise ValueError(f"{name}={value!r}: pass an int of at least 1.")
    return int(value)


def _st_options(st_kwargs: Mapping[str, Any] | None) -> dict[str, Any]:
    options = dict(st_kwargs or {})
    unknown = sorted(set(options) - set(ST_KWARGS))
    if unknown:
        raise ValueError(
            f"st_kwargs: {unknown} are not accepted; a synthesis takes {list(ST_KWARGS)} only, "
            "as STL's: L and the channel pairs are the defaults, and the synthesis sets the "
            "normalisation, the standardisation and the spectrum itself (maths.md M-SYN-OPS). "
            "Pass st_kwargs={'J': ...}, or nothing."
        )
    return options


def _running_shape(
    running_shape: Any, geometry: type[Data], default: tuple[int, ...]
) -> tuple[int, ...]:
    """The spatial shape of the running fields: by default ``default``, the target's, of any
    number of axes; ``running_shape`` on 2D data only (OP-101)."""
    if running_shape is None:
        return tuple(int(n) for n in default)
    if geometry._geometry != "2d":
        raise ValueError(
            f"running_shape={running_shape!r}: ESTEL 1.0.0 synthesises {geometry.__name__} "
            "fields at the depth of the target, as STL, whose HEALPix syntheses fail at another "
            "depth (maths.md M-SYN-OPS, OP-101); running_shape is taken on 2D data only. Leave "
            "it to None."
        )
    shape = tuple(running_shape)
    if len(shape) != 2 or not all(_is_int(n) and n > 0 for n in shape):
        raise ValueError(f"running_shape={running_shape!r}: pass (N1, N2), two positive ints.")
    return int(shape[0]), int(shape[1])


def _fits(operator: STOperator, data: Data) -> bool:
    """Whether ``operator`` computes the statistics of ``data``: the check of its plan
    (``STPlan._check_data``: geometry, shape, ``pbc``, mask and static metadata)."""
    try:
        operator.plan._check_data(data, operator.filters)
    except ValueError:
        return False
    return True


def _running_data(
    geometry: type[Data],
    meta: Any,
    shape: tuple[int, ...],
    dtype: Any,
    device: Any,
    backend: Backend,
) -> Data:
    """Periodic data of the running fields' shape, without mask, of ``geometry`` and its static
    metadata ``meta`` (``Data._meta``: the target's from maps, ``plan.meta`` from statistics),
    zeros of ``dtype`` on ``device``."""
    zeros = backend.xp.zeros(shape, dtype=dtype, device=device)
    return geometry._from_parts(zeros, None, True, backend.name, meta)


def _checkpoint_settings(every: object, directory: object) -> int | None:
    if (every is None) != (directory is None):
        raise ValueError(
            "checkpoint_every and checkpoint_dir go together: pass both, to write a checkpoint "
            "every checkpoint_every iterations to checkpoint_dir, or neither."
        )
    return None if every is None else _positive_int("checkpoint_every", every)


def _settings(
    entry: str,
    backend: Backend,
    objective: Objective,
    operator: STOperator,
    max_iter: int,
    history_size: int,
    lr: float,
) -> dict[str, Any]:
    """The settings of a run, shared by both entries: those a resumed run must share with the
    run that wrote its checkpoint (``_SAME_RUN``), the hash of the target's vector last, and the
    rest of the manifest."""
    if not isinstance(lr, int | float) or isinstance(lr, bool) or not lr > 0:
        raise ValueError(f"lr={lr!r}: pass a positive step size (STL's: 1.0).")
    running = objective.template
    spectrum = operator.plan._spectrum_plan
    return {
        "entry": entry,
        "backend": backend.name,
        "dtype": default_dtype(),
        "running_shape": list(running.shape),
        "mean_field": bool(objective.mean_field),
        "n_terms": objective.n_terms,
        "J": operator.J,
        "L": operator.L,
        "spectrum": None if spectrum is None else spectrum.content(),
        "lr": float(lr),
        "max_iter": max_iter,
        "history_size": _positive_int("history_size", history_size),
        "tolerance_grad": TOLERANCE_GRAD,
        "tolerance_change": TOLERANCE_CHANGE,
        "weights": weights_of(type(running)),
        # Whether the running field is limited to the Nyquist disc, at its start and at every
        # evaluation; since LF59 this says nothing of the target, which is not filtered.
        # The pre-filter of M-SYN-NYQ, on 2D data only, tested on the tag as the spectrum: no
        # band-limit on HEALPix in 1.0.0 (OP-77); LF24 updates this line when it brings one.
        "prefilter_nyquist": running._geometry == "2d",
        "target_sha256": _sha256(backend, objective.target),
    }


def _sha256(backend: Backend, vector: Any) -> str:
    return hashlib.sha256(np.ascontiguousarray(backend.to_numpy(vector)).tobytes()).hexdigest()


def _check_same_run(
    meta: dict[str, Any], settings: dict[str, Any], path: str | os.PathLike[str]
) -> None:
    differ = [
        f"{key} {meta.get(key)!r} (now {settings[key]!r})"
        for key in _SAME_RUN
        if meta.get(key) != settings[key]
    ]
    if differ:
        raise ValueError(
            f"resume_from={str(path)!r} was written by another run: {'; '.join(differ)}. "
            "Resume with the target and the settings of that run; only max_iter, "
            "checkpoint_every and checkpoint_dir may change. If the checkpoint gives None for one "
            "of these, or if target_sha256 alone differs and the target is the same, it was "
            "probably written by another version of ESTEL, with another loss, or on another device "
            "or machine: resume there, or start a new run."
        )


def _target_axes(field: Any, leading: tuple[str, ...]) -> Any:
    """``field``, ``(n_batch, Nc, *spatial)``, with the leading axes of the target, ``leading``
    (``Data._leading``; M-SYN-OUT, LF58): the batch axis goes when the target was given without
    one and there is one field, and the channel axis when it was given without one, which only a
    target of one channel can be."""
    if "channel" not in leading and int(field.shape[1]) == 1:
        field = field[:, 0]
    if "batch" not in leading and int(field.shape[0]) == 1:
        field = field[0]
    return field


def _result(
    field: Any, run: _Run, settings: dict[str, Any], resume_from: str | os.PathLike[str] | None
) -> SynthesisResult:
    """The result of a run: ``field``, the fields, de-standardised, with the axes of the target
    (M-SYN-OUT), what L-BFGS returned, and the manifest of the run."""
    manifest = {
        **{k: v for k, v in settings.items() if k != "target_sha256"},
        "seed": run.seed,
        "start": run.start,
        "preconditioning": run.preconditioning,
        "device": str(device_of(field)),
        "resumed_from": None if resume_from is None else str(Path(resume_from)),
        "estel": importlib.metadata.version("estel"),
        "statistics_reference": STATISTICS_REFERENCE,
        "synthesis_reference": SYNTHESIS_REFERENCE,
    }
    return SynthesisResult._create(
        field=field,
        losses=run.losses,
        n_evals=run.n_evals,
        converged=run.converged,
        checkpoints=run.written,
        manifest=manifest,
    )
