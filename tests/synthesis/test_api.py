"""The synthesis API (transfer document, Part II, §12.9; reference, §5.1, "Synthesis"; tasks T6.1,
T4.5 and T5.8, issues #28, #152 and #169; maths.md section 5): a synthesis runs, on 2D data with the
power spectrum in its loss or not and on full HEALPix skies, writes checkpoints and resumes from
them, and refuses what 1.0.0 does not synthesise, with errors that say what to do.

Step 1 tests the API only (reference, §5.1); the comparisons with STL are in
``tests/parity/test_synthesis.py``. The cases are the smallest that run the whole loss: 16 x 16
pixels (32 x 32 where the number of bins of the spectrum needs it), J = 2 or 3, or a full sky at
``nside`` 4 with J = 1 or 2, a few iterations, in float64, and one run of each 2D entry in
float32. They run on both backends, each with its own L-BFGS (PyTorch's, and optax's on JAX since
LF1): what they assert holds whatever the trajectory.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import estel
from estel import Data1D, Data2D, DataHealpix, STOperator, _config
from estel.backend._protocol import Backend
from estel.data._cartesian import nyquist_filter
from estel.statistics._arrays import device_of
from estel.synthesis import _api, _checkpoints
from estel.synthesis._api import _maps_setup, _running_data, _start
from tests._statistics import statistics_of

pytestmark = pytest.mark.maths(
    "M-SYN-TARGET", "M-SYN-INIT", "M-SYN-NYQ", "M-SYN-LOSS", "M-SYN-LBFGS", "M-SYN-OUT", "M-SYN-OPS"
)
N = 16
SMALL: dict[str, Any] = {"compute_PS": False, "st_kwargs": {"J": 2}, "seed": 3}
WITH_PS: dict[str, Any] = {**SMALL, "compute_PS": None}
"""The default of STL's user level: the power spectrum in the loss, 4 bins at 16 x 16 with J = 2
(M-SYN-OPS)."""


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


def _maps(n_batch: int = 1, n_channels: int = 1, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n_batch, n_channels, N, N)) * 2.0 + 1.0


DEPTH = 2
"""``nside`` 4, 192 pixels: the smallest full sky with two scales (J ≤ depth + 1)."""


def _sky(n_batch: int = 1, n_channels: int = 1, seed: int = 0) -> np.ndarray:
    shape = (n_batch, n_channels, 12 * 4**DEPTH)
    return np.random.default_rng(seed).standard_normal(shape) * 2.0 + 1.0


def test_from_maps_runs_and_reports(backend: Backend) -> None:
    """The result: the fields with the axes of the target (M-SYN-OUT), de-standardised with the
    target's mean and standard deviation, the losses, the two counts (OP-74), the manifest."""
    target = _maps()
    result = estel.synthesize_from_maps(target[0, 0], max_iter=4, **SMALL)
    assert tuple(result.field.shape) == (N, N)  # a 2D array: no batch nor channel axis
    losses = result.losses
    assert result.n_iter == losses.shape[0] >= 1
    assert result.n_iter <= 4
    # The cap, 5, is read between iterations: a run may exceed it by the evaluations of its last
    # line search (Backend.lbfgs), at most 20 on JAX. On PyTorch this run stays within it.
    last_search = 0 if backend.name == "torch" else 20 - 1
    assert result.n_evals <= 4 * 5 // 4 + last_search
    assert np.all(np.isfinite(losses))
    assert np.all(np.diff(losses) <= 0)
    assert result.checkpoints == ()
    assert not result.converged
    field = np.asarray(backend.to_numpy(result.field))
    assert abs(field.mean() - target.mean()) < 0.5 * target.std()  # the target's units
    manifest = result.manifest
    assert manifest["entry"] == "maps"
    assert manifest["seed"] == 3
    assert (manifest["J"], manifest["L"], manifest["history_size"], manifest["lr"]) == (
        2,
        4,
        50,
        1.0,
    )
    assert manifest["weights"] == {"S3": 3.5, "S4": 12.25, "var": 0.0}  # var is out (LF59)
    # The target given as (1, 1, N, N): both axes are kept (LF58).
    batch = estel.synthesize_from_maps(Data2D(target, pbc=True), n_batch=2, max_iter=1, **SMALL)
    assert tuple(batch.field.shape) == (2, 1, N, N)
    # The same seed gives the same run.
    again = estel.synthesize_from_maps(target[0, 0], max_iter=4, **SMALL)
    np.testing.assert_array_equal(again.losses, losses)


@pytest.mark.jax_smoke
@pytest.mark.xdist_group("parity_2d_periodic")
def test_synthesis_of_the_smoke_configuration(backend: Backend) -> None:
    """At most three iterations of L-BFGS on the shapes of the parity smoke case of the
    scattering statistics (``scattering_2d``, ``periodic``: two fields of two channels, 32 x 32,
    J = 3, periodic), in float64: the one synthesis of the fast tier on JAX, in the worker of that
    case, which has compiled its operations (decision of 25 November 2026 on LF1, question 2).
    The budget of ``max_iter=3`` is 3 evaluations of the loss (M-SYN-LBFGS): measured, 2
    iterations on JAX and 1 on PyTorch, whose first line search takes 3. The loss falls at each
    iteration and the fields are finite; checkpoints and resumed runs are tested in the full
    tier."""
    target = np.random.default_rng(10).standard_normal((2, 2, 32, 32)) * 2.0 + 1.0
    result = estel.synthesize_from_maps(
        Data2D(target, pbc=True), n_batch=2, max_iter=3, compute_PS=False, st_kwargs={"J": 3}
    )
    assert tuple(result.field.shape) == (2, 2, 32, 32)
    assert np.all(np.isfinite(backend.to_numpy(result.field)))
    losses = result.losses
    assert 1 <= result.n_iter == losses.shape[0] <= 3
    assert result.n_iter < result.n_evals  # the evaluation at the start, then the line searches
    assert np.all(np.isfinite(losses))
    assert np.all(np.diff(losses) < 0)
    assert not result.converged
    assert result.manifest["backend"] == backend.name


def test_checkpoints_are_written_and_resume_the_same_run(backend: Backend, tmp_path: Path) -> None:
    """Checkpoints every 2 iterations and at the end; a run resumed from one continues the
    same trajectory, bit for bit, with the same evaluation budget (maths.md §5.8; the state
    argument of Backend.lbfgs, decision 4 on #28); a checkpoint at max_iter is the result. With
    the spectrum in the loss, the default."""
    target = _maps()[0, 0]
    whole = estel.synthesize_from_maps(target, max_iter=5, **WITH_PS)
    run = estel.synthesize_from_maps(
        target, max_iter=5, checkpoint_every=2, checkpoint_dir=tmp_path, **WITH_PS
    )
    names = [Path(p).name for p in run.checkpoints]
    assert names[0] == "checkpoint_000002.npz"
    assert names[-1] == f"checkpoint_{run.n_iter:06d}.npz"
    np.testing.assert_array_equal(run.losses, whole.losses)
    resumed = estel.synthesize_from_maps(
        target, max_iter=5, resume_from=run.checkpoints[0], **WITH_PS
    )
    np.testing.assert_array_equal(resumed.losses, whole.losses)
    np.testing.assert_array_equal(backend.to_numpy(resumed.field), backend.to_numpy(whole.field))
    assert resumed.n_evals == whole.n_evals
    assert resumed.manifest["resumed_from"] == run.checkpoints[0]
    final = estel.synthesize_from_maps(
        target, max_iter=5, resume_from=run.checkpoints[-1], **WITH_PS
    )
    np.testing.assert_array_equal(final.losses, whole.losses)
    np.testing.assert_array_equal(backend.to_numpy(final.field), backend.to_numpy(whole.field))


def test_from_maps_builds_one_operator_unless_another_shape(
    backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the running data pass the check of the target's plan (the same shape, ``pbc`` and
    mask), one operator is built: its filters compute the target's statistics (``norm="self"``),
    standardised over the batch, and the running ones (``norm="ref"``), not standardised, its
    plan differing by ``standardize`` alone; with another ``running_shape`` (2D only, OP-101), the
    running fields have an operator of their own, a plan being static for one shape (M-SYN-OPS;
    issue #192, decisions, point 5; LF58)."""
    data = Data2D(_maps(), pbc=True)
    built: list[Any] = []

    class Counted(STOperator):
        def __init__(self, *args: Any, **options: Any) -> None:
            super().__init__(*args, **options)
            built.append(self)

    monkeypatch.setattr(_api, "STOperator", Counted)
    same = _maps_setup(data, 1, (N, N), True, False, {"J": 2})
    assert len(built) == 1
    assert same.stats._plan.standardize == "batch"
    assert same.running_op.standardize is False
    alone = STOperator(data, 2, standardize=False, compute_PS=False)
    assert same.running_op.plan == alone.plan
    assert hash(same.running_op.plan) == hash(alone.plan)
    np.testing.assert_array_equal(
        backend.to_numpy(same.running_op.apply(data).to_vector()),
        backend.to_numpy(alone.apply(data).to_vector()),
    )
    other = _maps_setup(data, 1, (2 * N, 2 * N), True, False, {"J": 2})
    assert len(built) == 3
    assert other.stats._plan.standardize == "batch"
    assert other.running_op.standardize is False


def test_from_stats_leaves_them_unchanged(backend: Backend) -> None:
    """From statistics standardised over the batch: de-standardised with the mean and the
    standard deviation removed, and with the axes of the target, (2, 1, N, N) (M-SYN-OUT, LF58);
    the statistics of the caller unchanged (OP-70)."""
    stats = _stats()
    before = {f: np.asarray(backend.to_numpy(stats.full_grid(f))) for f in ("S3", "S4")}
    result = estel.synthesize_from_stats(stats, n_batch=3, max_iter=2)
    assert tuple(result.field.shape) == (3, 1, N, N)
    assert result.manifest["entry"] == "stats"
    assert result.manifest["J"] == 2
    for family, values in before.items():
        np.testing.assert_array_equal(backend.to_numpy(stats.full_grid(family)), values)
    field = np.asarray(backend.to_numpy(result.field))
    assert abs(field.mean() - 1.0) < 1.0  # the units of the data, not the standardised ones


def _stats(
    n_batch: int = 2,
    ref_batch_mean: bool = True,
    standardize: bool | str = "batch",
    compute_ps: bool = False,
) -> Any:
    data = Data2D(_maps(n_batch=n_batch), pbc=True)
    operator = STOperator(data, 2, standardize=standardize, compute_PS=compute_ps)
    return operator.apply(data, norm="self", ref_batch_mean=ref_batch_mean)


def test_float32_from_maps_resumes(
    backend: Backend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From maps in float32, the default dtype: a short run with checkpoints that ends finite,
    in float32, and a resume that continues it bit for bit, with the spectrum in the loss. That a
    run with checkpoints equals the run without is checked in float64 only."""
    monkeypatch.setattr(_config, "_dtype", "float32")
    target = _maps()[0, 0]
    run = estel.synthesize_from_maps(
        target, max_iter=4, checkpoint_every=2, checkpoint_dir=tmp_path, **WITH_PS
    )
    resumed = estel.synthesize_from_maps(
        target, max_iter=4, resume_from=run.checkpoints[0], **WITH_PS
    )
    for result in (run, resumed):
        field = np.asarray(backend.to_numpy(result.field))
        assert field.dtype == np.float32
        assert np.all(np.isfinite(field))
        assert np.all(np.isfinite(result.losses))
    np.testing.assert_array_equal(resumed.losses, run.losses)
    np.testing.assert_array_equal(backend.to_numpy(resumed.field), backend.to_numpy(run.field))


def test_float32_from_stats_runs(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """From statistics in float32 that hold the spectrum: a short run that ends finite, in
    float32, with the spectrum in the loss."""
    monkeypatch.setattr(_config, "_dtype", "float32")
    from_stats = estel.synthesize_from_stats(_stats(compute_ps=True), n_batch=1, max_iter=2)
    assert from_stats.manifest["spectrum"] is not None
    assert np.all(np.isfinite(from_stats.losses))
    field = np.asarray(backend.to_numpy(from_stats.field))
    assert field.dtype == np.float32
    assert np.all(np.isfinite(field))


def test_converged_run_stops_and_stays_stopped(backend: Backend, tmp_path: Path) -> None:
    """A run stopped by a tolerance of L-BFGS reports ``converged`` (M-SYN-LBFGS); resuming
    from its last checkpoint does not iterate, and resuming from an earlier one reaches the same
    end. The start is the standardised target, moved by 5e-8: the loss is near its minimum, and
    the change of loss falls below 1e-15 in a few iterations. The target has no power beyond the
    Nyquist disc, where the running field, which has none, could not follow it (LF59)."""
    filtered = nyquist_filter(backend, backend.asarray(_maps(), "float64"))
    maps = np.asarray(backend.to_numpy(filtered))
    standardized = (maps - maps.mean()) / maps.std()  # one map of one channel
    noise = np.random.default_rng(5).standard_normal(maps.shape)
    init = standardized + 5e-8 * noise
    options: dict[str, Any] = {**SMALL, "init": init, "max_iter": 30}
    run = estel.synthesize_from_maps(maps, checkpoint_every=4, checkpoint_dir=tmp_path, **options)
    assert run.converged
    assert 1 <= run.n_iter < 30
    assert run.checkpoints[-1].endswith(f"checkpoint_{run.n_iter:06d}.npz")
    final = estel.synthesize_from_maps(maps, resume_from=run.checkpoints[-1], **options)
    assert final.converged
    assert final.checkpoints == ()
    np.testing.assert_array_equal(final.losses, run.losses)
    np.testing.assert_array_equal(backend.to_numpy(final.field), backend.to_numpy(run.field))
    earlier = estel.synthesize_from_maps(maps, resume_from=run.checkpoints[0], **options)
    assert earlier.converged
    np.testing.assert_array_equal(earlier.losses, run.losses)


def test_fields_stay_on_the_device_of_the_data(backend: Backend, tmp_path: Path) -> None:
    """The start, a resumed field and the result of both entries are on the device of the
    target or of the statistics (CPU in CI)."""
    data = Data2D(_maps(), pbc=True)
    device = device_of(data.array)
    running = _running_data(
        Data2D, data._meta(), (2, 1, N, N), data.array.dtype, data.array.device, backend
    )
    assert device_of(_start(backend, "gaussian", 0, running, "float64")) == device
    run = estel.synthesize_from_maps(
        data, max_iter=2, checkpoint_every=1, checkpoint_dir=tmp_path, **SMALL
    )
    resumed = estel.synthesize_from_maps(data, max_iter=3, resume_from=run.checkpoints[0], **SMALL)
    assert device_of(run.field) == device
    assert device_of(resumed.field) == device
    stats = _stats()
    from_stats = estel.synthesize_from_stats(stats, n_batch=1, max_iter=1)
    assert device_of(from_stats.field) == device_of(stats.full_grid("mean"))


def _masked() -> np.ndarray:
    masked: np.ndarray = np.array(_maps()[0, 0])
    masked[3, 4] = np.nan
    return masked


def _partial_sky() -> DataHealpix:
    """The first 48 pixels of ``nside`` 4, the base pixels 0 to 2 in the NESTED ordering: a
    partial sky, ``pbc`` False (M-DATA-HEALPIX)."""
    return DataHealpix(_sky()[0, 0, :48], depth=DEPTH, cell_ids=np.arange(48))


def _masked_sky() -> DataHealpix:
    sky: np.ndarray = np.array(_sky()[0, 0])
    sky[5] = np.nan
    return DataHealpix(sky)


MAPS_ERRORS: dict[str, tuple[type[Exception], str, Any, dict[str, Any]]] = {
    "not-periodic": (ValueError, "LF47", lambda: Data2D(_maps(), pbc=False), {}),
    "masked": (ValueError, "LF47", lambda: Data2D(_masked(), pbc=True), {}),
    "healpix-partial-sky": (
        ValueError,
        r"the target is not periodic.*full HEALPix sky without cell_ids.*LF47",
        _partial_sky,
        {},
    ),
    "healpix-masked-sky": (
        ValueError,
        r"the target has missing values.*full HEALPix sky without cell_ids.*LF47",
        _masked_sky,
        {},
    ),
    "healpix-compute-ps": (
        ValueError,
        r"compute_PS=True: the data are a DataHealpix.*LF24",
        lambda: DataHealpix(_sky()),
        {"compute_PS": True},
    ),
    "healpix-running-shape": (
        ValueError,
        r"running_shape=\(768,\).*OP-101.*Leave it to None",
        lambda: DataHealpix(_sky()),
        {"running_shape": (768,)},
    ),
    "data-1d": (
        ValueError,
        "the target is Data1D; syntheses of ESTEL 1.0.0 are of 2D data and full-sky HEALPix",
        lambda: Data1D(_maps()[0, 0, 0], pbc=True),
        {},
    ),
    "compute-ps": (TypeError, "pass True, False or None", _maps, {"compute_PS": 1}),
    "n-batch": (ValueError, "n_batch", _maps, {"mean_field": False, "n_batch": 2}),
    "st-kwargs": (ValueError, r"takes \['J'\] only", _maps, {"st_kwargs": {"J": 2, "L": 4}}),
    "checkpoint-dir": (ValueError, "go together", _maps, {"checkpoint_every": 2}),
    "init-shape": (ValueError, "broadcast", _maps, {"init": np.zeros((3, N, N))}),
    "running-shape": (ValueError, "running_shape", _maps, {"running_shape": (N,)}),
    "no-checkpoint": (FileNotFoundError, "checkpoint", _maps, {"resume_from": "no_such.npz"}),
    "stats": (
        TypeError,
        r"takes maps; to start from statistics, use estel\.synthesize_from_stats",
        _stats,
        {},
    ),
    "n-batch-zero": (ValueError, r"n_batch=0: pass an int of at least 1", _maps, {"n_batch": 0}),
    "mean-field": (TypeError, r"mean_field=1: pass True or False", _maps, {"mean_field": 1}),
    "max-iter": (ValueError, r"max_iter=0: pass an int of at least 1", _maps, {"max_iter": 0}),
    "history-size": (
        ValueError,
        r"history_size=0: pass an int of at least 1",
        _maps,
        {"history_size": 0},
    ),
    "checkpoint-every": (
        ValueError,
        r"checkpoint_every=0: pass an int of at least 1",
        _maps,
        {"checkpoint_every": 0, "checkpoint_dir": "never_written"},
    ),
    "lr": (ValueError, r"lr=0\.0: pass a positive step size", _maps, {"lr": 0.0}),
    "init-name": (ValueError, r"init='uniform': pass \"gaussian\"", _maps, {"init": "uniform"}),
    "seed": (TypeError, r"seed=1\.5: pass an int", _maps, {"seed": 1.5}),
    "init-complex": (
        TypeError,
        "init: pass real numbers",
        _maps,
        {"init": np.zeros((N, N), dtype=np.complex128)},
    ),
    "init-nan": (
        ValueError,
        r"init has NaN or infinite values.*LF47.*Pass finite values",
        _maps,
        {"init": np.full((N, N), np.nan)},
    ),
}


@pytest.mark.parametrize("case", sorted(MAPS_ERRORS))
def test_maps_errors_say_what_to_do(backend: Backend, case: str) -> None:
    """Non-periodic and masked targets (LF47) and settings that do not fit, each with an error
    that says what to do (golden rule 8)."""
    error, match, target, options = MAPS_ERRORS[case]
    with pytest.raises(error, match=match):
        estel.synthesize_from_maps(target(), **{"max_iter": 1, **SMALL, **options})


@pytest.mark.parametrize(
    ("function", "advice"),
    [
        ("synthesize_from_maps", "Pass estel.Data2D or estel.DataHealpix maps"),
        ("synthesize_from_stats", "Pass the statistics of estel.Data2D or estel.DataHealpix maps"),
    ],
)
def test_tensor_prod_data_are_refused_first(function: str, advice: str) -> None:
    """Syntheses on tensor products are not part of ESTEL 1.0.0: refused before any other
    check, on every backend, including a non-periodic product of one 2D block, whose ``ndim``
    is 2 and whose ``pbc``, ``(False,)``, is a non-empty tuple."""
    target = estel.DataTensorProd(_maps(), [Data2D], pbc=[False])
    with pytest.raises(NotImplementedError, match=rf"DataTensorProd; syntheses on .*{advice}"):
        getattr(estel, function)(target, n_batch=1, max_iter=1)


def test_checkpoint_of_another_run_is_refused(backend: Backend, tmp_path: Path) -> None:
    run = estel.synthesize_from_maps(
        _maps(), max_iter=1, checkpoint_every=1, checkpoint_dir=tmp_path, **SMALL
    )
    with pytest.raises(ValueError, match="another run"):
        estel.synthesize_from_maps(
            _maps(seed=1), max_iter=2, resume_from=run.checkpoints[-1], **SMALL
        )


def test_checkpoint_of_another_loss_is_refused(backend: Backend, tmp_path: Path) -> None:
    """A 2D checkpoint of a version whose loss held ``var`` (before LF59) is refused, and the
    error names the weights and says that another version wrote it."""
    run = estel.synthesize_from_maps(
        _maps(), max_iter=1, checkpoint_every=1, checkpoint_dir=tmp_path, **SMALL
    )
    stored = _checkpoints.load(run.checkpoints[-1])
    meta = {**stored.meta, "weights": {"S3": 3.5, "S4": 12.25}, "target_sha256": "0"}
    path = tmp_path / "checkpoint_000002.npz"
    _checkpoints.save(path, dataclasses.replace(stored, meta=meta))
    with pytest.raises(ValueError, match=r"another run: weights .*another version of ESTEL"):
        estel.synthesize_from_maps(_maps(), max_iter=2, resume_from=path, **SMALL)


def _raw_stats() -> Any:
    data = Data2D(_maps(), pbc=True)
    return STOperator(data, 2, compute_PS=False).apply(data, norm="none")


def _spectrum_stats() -> Any:
    """Statistics with the 2D power spectrum, the default of STOperator on 2D data (T4.1)."""
    data = Data2D(_maps(), pbc=True)
    return STOperator(data, 2).apply(data, norm="self")


def _statistics_of(data: Any) -> Any:
    return STOperator(data, 1, compute_PS=False).apply(data, norm="self")


def _hole_stats() -> Any:
    """The statistics of a 32 x 32 field with a 4 x 4 hole, J = 3: the mask leaves the S3 at
    (j2, j3) = (2, 2) and three S4 without a valid pixel (OP-3)."""
    field = np.random.default_rng(0).standard_normal((32, 32))
    field[12:16, 12:16] = np.nan
    data = Data2D(field, pbc=True)
    return STOperator(data, 3, compute_PS=False).apply(data, norm="self")


def _one_pixel_stats() -> Any:
    """The statistics of a periodic 20 x 20 field with four missing pixels, J = 2: the mask
    leaves the window of S4 at (0, 1, 1) a single pixel (M-COV, "The window")."""
    field = np.random.default_rng(0).standard_normal((20, 20))
    for pixel in ((10, 0), (10, 1), (15, 12), (18, 7)):
        field[pixel] = np.nan
    return STOperator(Data2D(field, pbc=True), 2, 1, compute_PS=False).apply(
        Data2D(field, pbc=True), norm="self"
    )


def _stats_tensor_prod() -> Any:
    """The statistics of a tensor product of one periodic 2D block."""
    product = estel.DataTensorProd(_maps(), [Data2D], pbc=[True])
    return estel.STOperatorTensorProd(product, [2]).apply(product, norm="self")


def _cross_only_stats() -> Any:
    """Statistics normalised with channel 1 without its diagonal entry, as a file written before
    ESTEL refused to normalise them (OP-30) may hold: built from the raw buffer."""
    data = Data2D(_maps(n_channels=2), pbc=True)
    operator = STOperator(data, 2, cross_matrix=np.array([[True, True], [False, False]]))
    raw = operator.apply(data, norm="none")._buffer
    return statistics_of(raw, operator.plan, norm="self", ref_batch_mean=True)


STATS_ERRORS: dict[str, tuple[type[Exception], str, Any, dict[str, Any]]] = {
    "not-self": (ValueError, 'norm="self"', _raw_stats, {}),
    "reduced": (ValueError, "reduced", lambda: _stats().reduce(iso=True), {}),
    "reference-batch": (
        ValueError,
        r"n_batch=3.*ref_batch_mean=True",
        lambda: _stats(ref_batch_mean=False),
        {"n_batch": 3},
    ),
    "maps": (TypeError, "synthesize_from_maps", _maps, {}),
    "channel-without-diagonal": (
        ValueError,
        r"channel\(s\) \[1\] without their diagonal entry in cross_matrix.*every diagonal entry",
        _cross_only_stats,
        {},
    ),
    "selected": (
        ValueError,
        r"reduced or selected.*stats\.select\(\['mean', 'var', 'S1', 'S2', 'S3', 'S4'\]\)",
        lambda: _spectrum_stats().select(["mean", "var", "S1", "S2", "S3", "PS"]),
        {},
    ),
    "healpix-partial-sky": (
        ValueError,
        r"the data of these statistics is not periodic.*without cell_ids.*LF47.*statistics",
        lambda: _statistics_of(_partial_sky()),
        {},
    ),
    "healpix-running-shape": (
        ValueError,
        r"running_shape=\(768,\).*OP-101",
        lambda: _statistics_of(DataHealpix(_sky())),
        {"running_shape": (768,)},
    ),
    "data-1d": (
        ValueError,
        "these statistics are of Data1D data; syntheses of ESTEL 1.0.0 are of 2D data and "
        "full-sky HEALPix fields",
        lambda: _statistics_of(Data1D(_maps()[0, 0, 0], pbc=True)),
        {},
    ),
    "tensor-prod": (
        NotImplementedError,
        r"these are the statistics of a tensor product.*Pass the statistics of estel\.Data2D",
        _stats_tensor_prod,
        {},
    ),
    "masked-empty-means": (
        ValueError,
        r"4 mean\(s\) of these statistics have no valid pixel.*S3 \(j2=2, j3=2\); S4 \(j1=0, "
        r"j2=2, j3=2\).*Compute the target statistics without the mask.*LF47",
        _hole_stats,
        {},
    ),
    "masked-one-pixel": (
        ValueError,
        r"1 mean\(s\) of these statistics have at most one valid pixel.*: S4 \(j1=0, j2=1, "
        r"j3=1\)\. .*every mean keeps at least two valid pixels.*LF47",
        _one_pixel_stats,
        {},
    ),
    "map-by-map": (
        ValueError,
        r"mean_field=False compares the statistics map by map, so n_batch \(1\) must be the Nb "
        r"of the statistics \(2\).*Pass n_batch=2, or mean_field=True",
        _stats,
        {"mean_field": False},
    ),
}


@pytest.mark.parametrize("case", sorted(STATS_ERRORS))
def test_stats_errors_say_what_to_do(backend: Backend, case: str) -> None:
    """Statistics a synthesis cannot start from, and an ``n_batch`` that their reference
    cannot normalise (M-NORM), refused up front with the fix."""
    error, match, stats, options = STATS_ERRORS[case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bad = stats()
    with pytest.raises(error, match=match):
        estel.synthesize_from_stats(bad, max_iter=1, **{"n_batch": 1, **options})


def test_from_stats_with_a_mask_that_drops_no_mean(backend: Backend) -> None:
    """From the statistics of a masked field whose every mean keeps valid pixels (OP-3): the
    statistics hold every coefficient, and the synthesis runs."""
    data = Data2D(_masked(), pbc=True)
    stats = STOperator(data, 2, compute_PS=False).apply(data, norm="self")
    result = estel.synthesize_from_stats(stats, n_batch=1, max_iter=1)
    assert np.all(np.isfinite(result.losses))
    assert np.all(np.isfinite(np.asarray(backend.to_numpy(result.field))))


def test_results_are_not_built() -> None:
    with pytest.raises(TypeError, match="returned by"):
        estel.SynthesisResult()


def test_results_are_immutable_and_summarised(backend: Backend) -> None:
    """A result refuses a new attribute value, and its ``repr`` gives the shape of the field,
    the two counts, the final loss, the same per real term, and whether the run converged."""
    result = estel.synthesize_from_maps(_maps()[0, 0], max_iter=1, **SMALL)
    with pytest.raises(AttributeError, match="immutable"):
        result.field = None  # type: ignore[misc]  # the refused assignment is what is tested
    assert repr(result) == (
        f"SynthesisResult(field shape=({N}, {N}), n_iter=1, n_evals={result.n_evals}, "
        f"final loss={float(result.losses[-1])} "
        f"({float(result.intensive_losses[-1]):.3g} per real term), converged=False)"
    )


def _not_npz(path: Path) -> None:
    path.write_text("not a checkpoint")


def _other_format(path: Path) -> None:
    np.savez(path, manifest=np.array('{"format": 99}'))


@pytest.mark.parametrize(
    ("write", "match"),
    [
        pytest.param(
            _not_npz,
            "is not a synthesis checkpoint.*Pass a file written by a synthesis",
            id="not-npz",
        ),
        pytest.param(
            _other_format,
            r"checkpoint format 99; this version of ESTEL reads the formats \[1, 2\]\. Resume "
            "it with the version of ESTEL that wrote it",
            id="other-format",
        ),
    ],
)
def test_checkpoint_files_that_do_not_resume(
    backend: Backend, tmp_path: Path, write: Callable[[Path], None], match: str
) -> None:
    """``resume_from`` refuses a file that is not a checkpoint, and a checkpoint of another
    format, each saying what to do."""
    path = tmp_path / "checkpoint_000001.npz"
    write(path)
    with pytest.raises(ValueError, match=match):
        estel.synthesize_from_maps(_maps()[0, 0], max_iter=2, resume_from=path, **SMALL)


# ---------------------------------------------------------------- the power spectrum (T4.5)

SPECTRUM = {"n_bins": 4, "J": 2, "Jmin": 0, "method": "fft"}
"""The spectrum of a synthesis of 16 x 16 fields with J = 2: the band of J = 2, the default
number of bins of 16 x 16, max(4, round(3 (2 - 1))) = 4, J_min 0 and ``fft`` (maths.md §1.9,
M-SYN-OPS)."""


def test_compute_ps_puts_the_spectrum_in_the_loss(backend: Backend) -> None:
    """``compute_PS`` None (the default) and True put the spectrum in the loss, as STL's
    ``synthesize_from_maps``; False leaves it out, as ``optimize_from_maps`` (M-SYN-OPS). The
    manifest records it, and the spectrum changes the loss."""
    target = _maps()[0, 0]
    runs = {
        flag: estel.synthesize_from_maps(target, max_iter=2, **{**SMALL, "compute_PS": flag})
        for flag in (None, True, False)
    }
    assert runs[None].manifest["spectrum"] == runs[True].manifest["spectrum"] == SPECTRUM
    assert runs[False].manifest["spectrum"] is None
    np.testing.assert_array_equal(runs[None].losses, runs[True].losses)
    assert np.all(np.isfinite(runs[True].losses))
    assert not np.array_equal(runs[True].losses, runs[False].losses)


@pytest.mark.parametrize(
    ("running_shape", "n_bins"),
    [((32, 32), 6), ((16, 32), 4)],
)
def test_number_of_bins_is_the_smaller_default(
    backend: Backend, running_shape: tuple[int, int], n_bins: int
) -> None:
    """The number of bins is the smaller of the defaults of the target and of the synthesised
    fields, each from its own size, whatever J (M-SYN-OPS): a 32 x 32 target with J = 2 takes
    6 bins, the default of 32 x 32 (J = 3), not the 4 of J = 2; with fields of 16 x 32, 4."""
    target = np.random.default_rng(2).standard_normal((32, 32))
    result = estel.synthesize_from_maps(
        target, running_shape=running_shape, max_iter=1, st_kwargs={"J": 2}
    )
    assert result.manifest["spectrum"] == {**SPECTRUM, "n_bins": n_bins}


@pytest.mark.parametrize(
    ("target_side", "running_shape"),
    [
        pytest.param(32, (16, 16), id="smaller-running"),
        pytest.param(16, (32, 32), id="larger-running"),
    ],
)
def test_default_j_is_the_smaller_default(
    backend: Backend, target_side: int, running_shape: tuple[int, int]
) -> None:
    """Without ``st_kwargs``, a synthesis whose running fields have another shape than the
    target takes the smaller of the two default J, each from its own size (M-SYN-OPS; M-DEF:
    ⌊log₂ min(N₁, N₂)⌋ - 2, 3 at 32 x 32 and 2 at 16 x 16): J = 2 for both operators,
    whichever field is the smaller (STL: the ``min`` of the two operators' J; finding P6-02 of
    the final review)."""
    target = np.random.default_rng(4).standard_normal((target_side, target_side))
    data = Data2D(target, pbc=True)
    setup = _maps_setup(data, 1, running_shape, True, False, {})
    assert (setup.stats._plan.J, setup.running_op.J) == (2, 2)
    result = estel.synthesize_from_maps(
        target, running_shape=running_shape, max_iter=1, compute_PS=False
    )
    assert result.manifest["J"] == 2


def test_from_stats_with_the_spectrum_takes_its_settings(backend: Backend) -> None:
    """From statistics that hold the spectrum, computed with J_min = 1, the running operator
    takes J, the number of bins and J_min of the statistics, and the estimator ``fft`` (OP-76);
    from the same statistics without PS (``select``), the spectrum is not in the loss."""
    data = Data2D(_maps(n_batch=2), pbc=True)
    stats = STOperator(data, 3, standardize="batch", n_bins=5, Jmin=1).apply(
        data, norm="self", ref_batch_mean=True
    )
    result = estel.synthesize_from_stats(stats, n_batch=1, max_iter=2)
    assert result.manifest["spectrum"] == {"n_bins": 5, "J": 3, "Jmin": 1, "method": "fft"}
    assert np.all(np.isfinite(result.losses))
    families = ["mean", "var", "S1", "S2", "S3", "S4"]
    without = estel.synthesize_from_stats(stats.select(families), n_batch=1, max_iter=2)
    assert without.manifest["spectrum"] is None
    assert not np.array_equal(without.losses, result.losses)


def test_checkpoint_of_another_compute_ps_is_refused(backend: Backend, tmp_path: Path) -> None:
    """The settings of a run record the spectrum: a checkpoint written with it does not resume
    a run without it, nor the converse; each resumes a run with its own settings."""
    target = _maps()[0, 0]
    options = {**SMALL, "compute_PS": True}
    with_ps = estel.synthesize_from_maps(
        target, max_iter=1, checkpoint_every=1, checkpoint_dir=tmp_path / "with", **options
    )
    without = estel.synthesize_from_maps(
        target, max_iter=1, checkpoint_every=1, checkpoint_dir=tmp_path / "without", **SMALL
    )
    for written, other in ((with_ps, SMALL), (without, options)):
        with pytest.raises(ValueError, match="another run: spectrum"):
            estel.synthesize_from_maps(
                target, max_iter=2, resume_from=written.checkpoints[-1], **other
            )
    resumed = estel.synthesize_from_maps(
        target, max_iter=2, resume_from=with_ps.checkpoints[-1], **options
    )
    assert resumed.manifest["spectrum"] == SPECTRUM
    resumed = estel.synthesize_from_maps(
        target, max_iter=2, resume_from=without.checkpoints[-1], **SMALL
    )
    assert resumed.manifest["spectrum"] is None


# ---------------------------------------------------------------- full HEALPix skies (T5.8)


@pytest.mark.parametrize(
    ("n_channels", "mean_field", "n_batch", "shape"),
    [
        pytest.param(1, True, 1, (1, 1, 192), id="one-field"),
        pytest.param(1, True, 2, (2, 1, 192), id="two-fields"),
        pytest.param(2, False, 2, (2, 2, 192), id="two-channels-map-by-map"),
    ],
)
def test_healpix_from_maps(
    backend: Backend, n_channels: int, mean_field: bool, n_batch: int, shape: tuple[int, ...]
) -> None:
    """A full sky (issue #169, decisions 1 to 8): the default J is max(1, depth - 1) of
    M-DEF-HEALPIX, 1 at ``nside`` 4, where the rule of 2D data would give 5; no spectrum in the loss
    with ``compute_PS=None`` and no pre-filter (OP-77); the result de-standardised, with
    both leading axes, as the target (M-SYN-OUT, LF58)."""
    target = _sky(n_batch=2, n_channels=n_channels)
    result = estel.synthesize_from_maps(
        DataHealpix(target), n_batch=n_batch, mean_field=mean_field, max_iter=2, seed=3
    )
    assert tuple(result.field.shape) == shape
    manifest = result.manifest
    assert (manifest["J"], manifest["L"], manifest["spectrum"]) == (1, 4, None)
    assert manifest["prefilter_nyquist"] is False
    assert np.all(np.isfinite(result.losses))
    field = np.asarray(backend.to_numpy(result.field))
    assert abs(field.mean() - target.mean()) < 0.5 * target.std()  # the target's units


@pytest.mark.parametrize(
    ("n_channels", "mean_field", "standardize", "shape"),
    [
        pytest.param(1, True, True, (1, 1, 192), id="standardized-mean-field"),
        pytest.param(
            1,
            True,
            False,
            (1, 1, 192),
            id="not-standardized-mean-field",
            marks=pytest.mark.filterwarnings("ignore:synthesize_from_stats"),
        ),
        pytest.param(2, False, False, (2, 2, 192), id="not-standardized-two-channels-map-by-map"),
    ],
)
def test_healpix_from_stats(
    backend: Backend,
    tmp_path: Path,
    n_channels: int,
    mean_field: bool,
    standardize: bool,
    shape: tuple[int, ...],
) -> None:
    """From the statistics of a full sky: the running fields have their depth (``plan.meta``)
    and every setting of their operator (OP-76), and the axes of the target, (2, Nc, Npix) (LF58).
    The result is the running field u of the last checkpoint, u sigma + μ with the μ and sigma
    removed from the target, those of the batch with ``mean_field`` (M-SYN-OUT), u itself with
    ``standardize=False``, in the units of the statistics, whatever ``mean_field`` (OP-100)."""
    data = DataHealpix(_sky(n_batch=2, n_channels=n_channels))
    how = "batch" if standardize and mean_field else standardize
    operator = STOperator(data, 2, standardize=how)
    stats = operator.apply(data, norm="self", ref_batch_mean=mean_field)
    n_batch = 1 if mean_field else 2
    result = estel.synthesize_from_stats(
        stats,
        n_batch=n_batch,
        mean_field=mean_field,
        max_iter=2,
        checkpoint_every=2,
        checkpoint_dir=tmp_path,
    )
    assert tuple(result.field.shape) == shape
    assert (result.manifest["J"], result.manifest["spectrum"]) == (2, None)
    assert np.all(np.isfinite(result.losses))
    expected = _checkpoints.load(result.checkpoints[-1]).field  # u, (n_batch, Nc, Npix)
    if standardize:
        assert stats._standardization is not None
        mean, std = (np.asarray(backend.to_numpy(a)) for a in stats._standardization)
        assert mean.shape == std.shape == (1 if mean_field else 2, n_channels)
        expected = expected * std[..., None] + mean[..., None]
    else:
        assert stats._standardization is None
    np.testing.assert_allclose(backend.to_numpy(result.field), expected, rtol=1e-12, atol=0)


def test_healpix_checkpoints_resume_the_same_run(backend: Backend, tmp_path: Path) -> None:
    """A checkpoint written on a full sky resumes the same run, bit for bit (maths.md §5.8)."""
    target = DataHealpix(_sky())
    options: dict[str, Any] = {"max_iter": 4, "st_kwargs": {"J": 2}, "seed": 3}
    run = estel.synthesize_from_maps(target, checkpoint_every=2, checkpoint_dir=tmp_path, **options)
    resumed = estel.synthesize_from_maps(target, resume_from=run.checkpoints[0], **options)
    np.testing.assert_array_equal(resumed.losses, run.losses)
    np.testing.assert_array_equal(backend.to_numpy(resumed.field), backend.to_numpy(run.field))
