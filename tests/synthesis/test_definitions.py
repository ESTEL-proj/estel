"""Definitions of the syntheses, each checked against the text of ``docs/maths.md``, section
5 (issue #363): the loss from statistics (M-SYN-LOSS, OP-71, LF58), the standardisation of several
targets (M-SYN-TARGET) and the settings of L-BFGS (M-SYN-LBFGS).

The syntheses have no oracle (transfer document, Part IV, §22, "No oracle for the syntheses") and
no reference trajectory yet (card W2); without these tests, each definition could change with
every other test green. The expected values are computed here from the text of each entry, not by
the functions under test. The loss and the settings are read where a synthesis hands them to
L-BFGS: ``Backend.lbfgs`` is replaced by a spy that records its arguments and stops the run.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import estel
from estel import Data2D, DataHealpix, STOperator, _config
from estel.backend import _registry
from estel.backend._protocol import Backend
from estel.synthesis._api import _maps_setup
from tests._tolerances import ROUNDING

N = 16
WEIGHTS = {"mean": 1.0, "var": 0.0, "S1": 1.0, "S2": 1.0, "S3": 3.5, "S4": 3.5**2, "PS": 1.0}
"""The weights of M-SYN-LOSS on 2D data: 1, except 3.5 for S3, 3.5² for S4 and 0 for ``var``,
which is out of the loss (LF59)."""


@pytest.fixture(autouse=True)
def _float64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "_dtype", "float64")


class _StopError(Exception):
    """Raised by the spy of ``Backend.lbfgs`` once it has recorded its call."""


def _spy_lbfgs(monkeypatch: pytest.MonkeyPatch, backend: Backend) -> list[dict[str, Any]]:
    """Replace ``lbfgs`` of the backend a synthesis uses by a spy: each call is recorded, with
    the loss as ``fun`` and the start as ``x0``, and stops the synthesis with
    :class:`_StopError`."""
    calls: list[dict[str, Any]] = []

    def spy(fun: Any, x0: Any, **settings: Any) -> Any:
        calls.append({"fun": fun, "x0": x0, **settings})
        raise _StopError

    monkeypatch.setattr(_registry.backend_named(backend.name), "lbfgs", spy)
    return calls


def _targets(n_channels: int) -> np.ndarray:
    """Three targets of different amplitudes and means, (3, Nc, N, N): the sigma of M-SYN-TARGET
    then differs from the mean of their standard deviations."""
    rng = np.random.default_rng(363)
    per_channel = (1.0 + np.arange(n_channels))[None, :, None, None]
    amplitude = np.array([0.5, 1.5, 4.0])[:, None, None, None] * per_channel
    offset = np.array([-1.0, 0.5, 3.0])[:, None, None, None]
    noise = rng.standard_normal((3, n_channels, N, N))
    return np.asarray(noise * amplitude + offset)


def _field_of(v: np.ndarray, said: dict[str, Any]) -> np.ndarray:
    """M-SYN-PRECOND written in NumPy: u = F⁻¹(A F(v)) for the variable v that L-BFGS optimises,
    ``said`` being what the manifest of the run says of it. On the modes the pre-filter keeps,
    A = √A_law s |f|^(-(β - β₀)/2), with f in cycles per pixel and s² the mean over the grid of
    |f|^(-β₀) on those modes; 1 at the zero mode; 0 on the other modes."""
    if said["kind"] == "none":
        return v
    n1, n2 = v.shape[-2:]
    f = np.hypot(np.fft.fftfreq(n1)[:, None], np.fft.fftfreq(n2)[None, :])
    inside = (f > 0) & (f <= 0.5)  # at 16 x 16 the modes on the circle are on the axes, exact
    safe = np.where(inside, f, 1.0)
    beta0 = said["standard_index"]
    scale = np.sqrt(np.where(inside, safe**-beta0, 0.0).sum() / (n1 * n2))
    beta = np.asarray(said["index"])[..., None, None]
    amplitude = np.exp(np.asarray(said["log_amplitude"])[..., None, None] / 2) * scale
    a = np.where(inside, amplitude * safe ** (-(beta - beta0) / 2), np.where(f > 0, 0.0, 1.0))
    return np.asarray(np.fft.ifft2(np.fft.fft2(v) * a).real)


def _standardized(data: Any, stats: Any) -> Any:
    """The array of ``data`` with the μ and sigma that ``stats`` hold removed (M-STD)."""
    mean, std = (a.reshape(*a.shape, *(1,) * data.ndim) for a in stats._standardization)
    return (data.array - mean) / std


def _assert_close(actual: Any, expected: np.ndarray) -> None:
    """Within ``[rounding.float64]`` of ``tests/tolerances.toml``, ``atol`` relative to the
    largest expected value (``tests/_tolerances.py``)."""
    rtol, atol = ROUNDING["float64"]
    actual = np.asarray(actual)
    assert actual.shape == expected.shape
    scale = float(np.abs(expected).max()) or 1.0
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * scale)


def _weighted(
    stats: Any, mean_field: bool, weights: dict[str, float] = WEIGHTS
) -> dict[str, np.ndarray]:
    """The statistics as the loss compares them: each family weighted, without its structural
    NaN, and averaged over the batch with ``mean_field`` (M-SYN-LOSS, "Weights", "Batch"); one
    row per map otherwise. The loss runs over the canonical set (M-CANON, "The vector"): for one
    channel of 2D or HEALPix data, every coefficient but those of S4 at j1 = j2 with l1 > l2, each
    the conjugate of the one with l1 and l2 exchanged."""
    out = {}
    for family, weight in weights.items():
        grid = np.asarray(stats.full_grid(family))
        grid = grid.mean(axis=0, keepdims=True) if mean_field else grid
        kept = np.isfinite(grid[0])  # the structural NaN, the same for every map
        if family == "S4":  # (c1, c2, j1, j2, j3, l1, l2, l3)
            _, _, j1, j2, _, l1, l2, _ = np.indices(kept.shape)
            kept = kept & ~((j1 == j2) & (l1 > l2))
        out[family] = weight * grid[:, kept]
    return out


@pytest.mark.maths("M-SYN-LOSS")
@pytest.mark.parametrize(("mean_field", "n_batch"), [(True, 2), (False, 3)])
def test_loss_from_statistics_is_not_divided_by_the_target_nb(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, mean_field: bool, n_batch: int
) -> None:
    """The loss a synthesis from statistics hands to L-BFGS, at its start, is the formula of
    M-SYN-LOSS computed from the statistics, not divided by the target's Nb (LF58; 1.0.0 divided
    it with ``mean_field=True``, OP-71): 3 targets, the spectrum in the loss. The formula:
    Σᵢ |wᵢ Φᵢ(u) - wᵢ Φᵢ(target)|², Φ(u) computed with ``norm="ref"`` and the target's
    reference, without standardisation. With ``mean_field=True`` and 2 running fields, each family
    averaged over the batch; with ``mean_field=False`` and 3 running fields, the sum also runs over
    the batch. The statistics are normalised with ``ref_batch_mean=True`` in both cases: their
    normalisation is the caller's choice (M-SYN-TARGET), whatever ``mean_field``. The number of
    terms the manifest gives is that of the coefficients compared, two for a complex one, ``var``
    left out (M-SYN-LOSS, "The intensive loss")."""
    data = Data2D(_targets(1), pbc=True)
    operator = STOperator(data, 2, standardize="batch")
    stats = operator.apply(data, norm="self", ref_batch_mean=True)
    options: dict[str, Any] = {"n_batch": n_batch, "mean_field": mean_field, "seed": 4}
    # The variable L-BFGS optimises is v, with u = F⁻¹(A F(v)) (M-SYN-PRECOND): what a run of
    # one iteration says of A gives the field u at which the formula is computed.
    first = estel.synthesize_from_stats(stats, max_iter=1, **options)
    said = first.manifest["preconditioning"]
    assert said["kind"] == "power_law"
    # One channel, J = 2, L = 4: every S3 and S4 has two real parts but where one is null.
    n_terms = first.manifest["n_terms"]
    rows = 1 if mean_field else 3
    vector = stats._to_loss_vector(mean_along_batch=mean_field)
    assert n_terms == int(vector.shape[0]) - rows
    np.testing.assert_allclose(first.intensive_losses, first.losses / n_terms, rtol=1e-15)
    calls = _spy_lbfgs(monkeypatch, backend)
    with pytest.raises(_StopError):
        estel.synthesize_from_stats(stats, **options)
    fun, x0 = calls[0]["fun"], calls[0]["x0"]
    assert tuple(x0.shape) == (n_batch, 1, N, N)
    running = Data2D(_field_of(np.asarray(backend.to_numpy(x0)), said), pbc=True)
    phi_u = STOperator(running, 2, standardize=False).apply(running, stats, norm="ref")
    target, start = _weighted(stats, mean_field), _weighted(phi_u, mean_field)
    # J = 2, L = 4: the wavelet terms, then those of the low-pass scale (M-LOWPASS, "Index").
    wavelet, lowpass = 1 + 1 + 8 + 8 + 48 + 256 + 4, 1 + 1 + 9 + 57
    # Left out of the canonical set: at j1 = j2, the 6 pairs l1 > l2, for the 4 orientations of
    # each wavelet scale j3 ≥ j1 (three such (j1, j3)) and for the low-pass scale (two j1).
    left_out = 6 * (3 * 4 + 2)
    assert sum(v.shape[1] for v in target.values()) == wavelet + lowpass - left_out
    total = sum(float(np.sum(np.abs(start[f] - target[f]) ** 2)) for f in WEIGHTS)
    _assert_close(float(fun(x0)), np.asarray(total))


@pytest.mark.maths("M-SYN-LOSS")
@pytest.mark.parametrize("geometry", ["healpix", "2d"])
def test_var_is_in_the_loss_on_healpix_data_only(backend: Backend, geometry: str) -> None:
    """M-SYN-LOSS, "Families": on HEALPix data, whose running field has no band limit, the loss
    is the formula with ``var`` at the weight 1; on 2D data it is the formula without it. A field
    of three times the target's amplitude, with its mean, so that ``var`` differs."""
    rng = np.random.default_rng(59)
    data: Data2D | DataHealpix
    if geometry == "healpix":
        data, weight = DataHealpix(rng.standard_normal((1, 1, 192)), depth=2), 1.0
    else:
        data, weight = Data2D(rng.standard_normal((1, 1, N, N)), pbc=True), 0.0
    setup = _maps_setup(data, 1, tuple(data.shape[2:]), True, False, {"J": 2})
    x = _standardized(data, setup.stats)
    target, field = data.with_array(x), data.with_array(3.0 * x)
    operator = STOperator(target, 2, standardize=False, compute_PS=False)
    phi = operator.apply(target, norm="self", ref_batch_mean=True)
    phi_u = operator.apply(field, phi, norm="ref")
    families = {name: w for name, w in WEIGHTS.items() if name != "PS"} | {"var": weight}
    a, b = _weighted(phi, True, families), _weighted(phi_u, True, families)
    total = sum(float(np.sum(np.abs(b[family] - a[family]) ** 2)) for family in families)
    _assert_close(float(setup.objective(field.array)), np.asarray(total))


@pytest.mark.maths("M-SYN-TARGET", "M-SYN-NYQ")
@pytest.mark.parametrize("shape", [(N, N), (16, 32)])
def test_the_target_is_not_pre_filtered(backend: Backend, shape: tuple[int, int]) -> None:
    """M-SYN-TARGET, "The target is not pre-filtered": the target is standardised as given,
    square or not (LF59, LF64). A white field has power in the corners that M-SYN-NYQ removes."""
    x = np.random.default_rng(64).standard_normal((1, 1, *shape))
    target = Data2D(x, pbc=True)
    setup = _maps_setup(target, 1, shape, True, False, {"J": 2})
    assert setup.stats._standardization is not None
    mean, std = (np.asarray(backend.to_numpy(a)) for a in setup.stats._standardization)
    _assert_close(mean, np.array([[x.mean()]]))
    _assert_close(std, np.array([[x.std()]]))


@pytest.mark.maths("M-SYN-NYQ")
def test_a_synthesis_of_a_rectangular_target_has_its_variance(backend: Backend) -> None:
    """On 16 x 32 pixels a synthesis of a white target, given as it is, has the variance of the
    target inside the physical disc within 15 % (measured: 1.06), and no power beyond it. With
    the cut of 1.0.0, at the mode number of the shorter side, it had 0.74 of it, and 1.8 times the
    target's inside that cut: the statistics saw on the longer axis scales that the field could
    not have (LF64, OP-54)."""
    x = np.random.default_rng(1).standard_normal((1, 1, 16, 32))
    result = estel.synthesize_from_maps(Data2D(x, pbc=True), max_iter=30, st_kwargs={"J": 2})
    f = np.hypot(np.fft.fftfreq(16)[:, None], np.fft.fftfreq(32)[None, :])
    inside = (f > 0) & (f <= 0.5)
    field = np.asarray(backend.to_numpy(result.field), dtype=np.float64)
    power = [np.abs(np.fft.fft2(a.reshape(16, 32))) ** 2 for a in (field, x)]
    assert power[0][inside].sum() == pytest.approx(power[1][inside].sum(), rel=0.15)
    assert power[0][f > 0.5].max() <= 1e-20 * power[0].max()


@pytest.mark.maths("M-SYN-TARGET")
@pytest.mark.parametrize("mean_field", [True, False])
def test_standardisation_of_several_targets(backend: Backend, mean_field: bool) -> None:
    """The μ and sigma that standardise three targets of different amplitudes, two channels,
    from maps: of the target as given, not pre-filtered (LF59); with ``mean_field=True``, one pair
    per channel, μ the batch mean of the means and sigma² that of the second moments of the
    fields centred by that μ, not the mean of the standard deviations; with
    ``mean_field=False``, those of each map (M-STD). The standardised target is (x - μ) / sigma."""
    maps = _targets(2)
    means = maps.mean(axis=(-2, -1))  # (Nb, Nc)
    if mean_field:
        mu = means.mean(axis=0, keepdims=True)
        sigma = np.sqrt(((maps - mu[..., None, None]) ** 2).mean(axis=(-2, -1)).mean(axis=0))
        sigma = sigma[None]
        # The three targets differ enough for the mean of the standard deviations to be wrong.
        mean_of_stds = maps.std(axis=(-2, -1)).mean(axis=0)
        assert np.all(np.abs(mean_of_stds - sigma[0]) > 1e-2 * sigma[0])
    else:
        mu = means
        sigma = np.sqrt(((maps - mu[..., None, None]) ** 2).mean(axis=(-2, -1)))
    setup = _maps_setup(Data2D(maps, pbc=True), 3, (N, N), mean_field, False, {"J": 2})
    assert setup.stats._standardization is not None
    mean, std = (np.asarray(backend.to_numpy(a)) for a in setup.stats._standardization)
    _assert_close(mean, mu)
    _assert_close(std, sigma)
    # The statistics are those of (x - μ) / sigma: its mean over each map, not normalised (M-NORM).
    expected = ((maps - mu[..., None, None]) / sigma[..., None, None]).mean(axis=(-2, -1))
    actual = np.asarray(setup.stats.full_grid("mean")).reshape(expected.shape)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12 * np.abs(maps).max())


@pytest.mark.maths("M-SYN-LBFGS")
@pytest.mark.parametrize("entry", ["maps", "stats"])
def test_lbfgs_settings_are_those_of_the_table(
    backend: Backend, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    """The settings of M-SYN-LBFGS that a default synthesis, from maps or from statistics, passes
    to L-BFGS: step size 1.0, 100 iterations, a history of 50, the tolerances 10⁻¹² on the
    gradient and 10⁻¹⁵ on the change, and ⌊5 x 100 / 4⌋ = 125 evaluations, PyTorch's default; one
    parameter, the whole running batch, from a new run. The line search is the backend's: the
    strong Wolfe search of PyTorch, checked in ``tests/backend/test_torch.py``, and the zoom
    search of optax on JAX, checked in ``tests/backend/test_jax.py``."""
    data = Data2D(_targets(1), pbc=True)
    synthesize: Callable[..., Any]
    target: Any
    if entry == "maps":
        synthesize, target = estel.synthesize_from_maps, data
    else:
        synthesize = estel.synthesize_from_stats
        target = STOperator(data, 2).apply(data, norm="self", ref_batch_mean=True)
    calls = _spy_lbfgs(monkeypatch, backend)
    with pytest.raises(_StopError):
        synthesize(target, n_batch=2)
    (call,) = calls
    assert tuple(call["x0"].shape) == (2, 1, N, N)
    settings = {k: v for k, v in call.items() if k not in ("fun", "x0")}
    assert settings == {
        "lr": 1.0,
        "max_iter": 100,
        "max_eval": 125,
        "history_size": 50,
        "tolerance_grad": 1e-12,
        "tolerance_change": 1e-15,
        "state": None,
    }
