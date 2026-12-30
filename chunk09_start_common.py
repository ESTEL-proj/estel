"""Common helpers of the study of the start of ESTEL syntheses (outside the repository)."""

from __future__ import annotations

import os
import shutil
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("ESTEL_CACHE_DIR", os.path.join(HERE, "cache"))
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import torch

torch.set_num_threads(2)

import estel
from estel.backend import _registry
from estel.synthesis import _api, _checkpoints, _init
from estel.synthesis._loss import weights_of


def freq(shape):
    n1, n2 = shape
    return np.hypot(np.fft.fftfreq(n1)[:, None], np.fft.fftfreq(n2)[None, :])


def disc(shape):
    n1, n2 = shape
    k1 = np.fft.fftfreq(n1, d=1.0 / n1)[:, None]
    k2 = np.fft.fftfreq(n2, d=1.0 / n2)[None, :]
    return 4 * (k1**2 * n2**2 + k2**2 * n1**2) <= n1**2 * n2**2


def colour(w, power):
    """White noise w with each mode multiplied by sqrt(power)."""
    return np.real(np.fft.ifft2(np.fft.fft2(w) * np.sqrt(power)))


def gaussian_field(rng, shape, power):
    return colour(rng.standard_normal(shape), power)


def law(shape, beta):
    f = freq(shape)
    safe = np.where(f > 0, f, 1.0)
    return np.where(f > 0, safe ** (-float(beta)), 0.0)


def make_target(kind, seed, shape=(64, 64)):
    rng = np.random.default_rng(1000 + seed)
    f = freq(shape)
    safe = np.where(f > 0, f, 1.0)
    n1, n2 = shape
    if kind in ("g0", "g2", "g4"):
        return gaussian_field(rng, shape, law(shape, int(kind[1])))
    if kind == "exp2":
        g = gaussian_field(rng, shape, law(shape, 2))
        return np.exp(g / g.std())
    if kind == "blobs":
        y, x = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
        out = np.zeros(shape)
        for _ in range(6):
            c1, c2 = rng.uniform(0, n1), rng.uniform(0, n2)
            d1 = (y - c1 + n1 / 2) % n1 - n1 / 2
            d2 = (x - c2 + n2 / 2) % n2 - n2 / 2
            out += np.exp(-(d1**2 + d2**2) / (2 * 3.0**2))
        return out + 1e-3 * rng.standard_normal(shape)
    if kind == "peak":
        p = law(shape, 2)
        k = f * n1
        p = p * np.where((k > 3.5) & (k < 4.5), 100.0, 1.0)
        return gaussian_field(rng, shape, p)
    if kind == "break":
        p = np.where(f > 0, np.where(f < 0.1, 1.0, (safe / 0.1) ** -5.0), 0.0)
        return gaussian_field(rng, shape, p)
    if kind == "nosmall":
        p = np.where((f > 0) & (f < 0.1), 1.0, 0.0)
        return gaussian_field(rng, shape, p)
    if kind == "sinus":
        y, x = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
        wave = np.sqrt(2.0) * np.sin(2 * np.pi * (5 * y / n1 + 3 * x / n2) + rng.uniform(0, 6.28))
        return wave + rng.standard_normal(shape) / np.sqrt(70.0)
    raise ValueError(kind)


def standardise(t):
    return (t - t.mean()) / t.std()


def var_in_disc(u):
    """Variance of the field inside the Nyquist disc, the zero mode left out."""
    shape = u.shape[-2:]
    uk = np.fft.fft2(u) / (shape[0] * shape[1])
    m = disc(shape) & (freq(shape) > 0)
    return float((np.abs(uk) ** 2)[..., m].sum(axis=-1).mean())


def setup_of(target):
    """The objective of a default synthesis from maps of this target, and its fitted law."""
    data, _ = _api._target_data(target)
    backend = _registry.backend_named(data.backend)
    shape = data.shape[2:]
    setup = _api._maps_setup(backend, data, (1, 1, *shape), True, True, {})
    obj = setup.objective
    kept = _init.kept_modes_2d(backend, obj.template)
    bins = obj.plan._spectrum_plan.bins()
    sigma = np.asarray(backend.to_numpy(obj.reference.ps_sqrt)).real.astype(np.float64)
    ps = sigma * sigma
    lifted = _init.fit_power_law_2d(ps, bins, kept)
    beta = lifted.beta
    mb = _init.binned_unit_law_2d(bins, beta, kept)
    log_a_fit = (np.log(ps) - np.log(mb)).mean(axis=-1)
    x = bins.log_centers
    dx = x - x.mean()
    raw_slope = -(np.log(ps) * dx).sum(axis=-1) / (dx * dx).sum()
    return {
        "backend": backend,
        "objective": obj,
        "beta": float(beta[0, 0]),
        "raw_slope": float(raw_slope[0, 0]),
        "log_a_lift": float(lifted.log_amplitude[0, 0]),
        "log_a_fit": float(log_a_fit[0, 0]),
        "ps": ps[0, 0],
        "centers": np.exp(bins.log_centers),
    }


def family_losses(info, u):
    """The loss of the field u (standardised units, (N1, N2)), per family, and in total."""
    obj = info["objective"]
    backend = info["backend"]
    from estel.functional._scattering import compute

    arr = backend.asarray(u[None, None], str(obj.template.array.dtype).split(".")[-1], "cpu")
    stats = compute(obj.template.with_array(arr), obj.plan, obj.filters, obj.reference, norm="ref")
    base = weights_of(stats._plan.geometry)
    names = [g.name for g in stats._grids]
    out = {}
    full = stats._to_loss_vector(mean_along_batch=True, weights=base)
    tot = float(((full - obj.target) ** 2).sum())
    # per family: lengths of each part
    offset = 0
    for name in names:
        only = {n: 0.0 for n in names}
        only[name] = 1.0
        mask = stats._to_loss_vector(mean_along_batch=True, weights=only)
        length = None
        sel = np.asarray(backend.to_numpy(mask)) != 0
        diff = np.asarray(backend.to_numpy(full - obj.target))
        # the positions of this family are a contiguous block: find it by its length
        only1 = {n: (1.0 if n == name else 0.0) for n in names}
        del length, sel, only1
        ones = stats._to_loss_vector(mean_along_batch=True, weights=only)
        n_all = int(ones.shape[0])
        out.setdefault("_n", n_all)
        out[name] = None
    # block lengths: flatten each family separately through a one-family weight vector of
    # ones is not possible (values, not positions), so use cumulative differences instead.
    diff = np.asarray(backend.to_numpy(full - obj.target))
    lengths = _family_lengths(stats, names)
    offset = 0
    for name, n in zip(names, lengths):
        out[name] = float((diff[offset : offset + n] ** 2).sum())
        offset += n
    assert offset == diff.shape[0], (offset, diff.shape)
    out.pop("_n", None)
    out["total"] = tot
    return out


def _family_lengths(stats, names):
    from estel.statistics._statistics import _family_floats, _vector_specs, _vector_tables

    backend = stats._backend_object()
    specs = _vector_specs(stats._layout, stats._canonical())
    tables = _vector_tables(backend, specs, stats._buffer)
    lengths = []
    for spec, found in zip(specs, tables):
        floats = _family_floats(backend, stats._buffer, spec, found)
        lengths.append(int(np.prod(floats.shape[1:])))
    return lengths


def make_start(kind, info, shape, seed, target_var):
    """A start in standardised units, (1, 1, N1, N2), or the string "gaussian".

    kind: "lift" (ESTEL's own), "white" (flat, variance of the target inside the disc),
    "fit" (fitted law without the lift), "c<c>b<frac>" (law of index frac * beta, expected
    variance inside the disc c times the target's), with an optional suffix "_band<f>" that
    divides the power of the octave 1/8 <= f < 1/4 by f, or "_hi<f>" for 1/4 <= f <= 1/2.
    """
    if kind == "lift":
        return "gaussian"
    rng = np.random.default_rng(5000 + seed)
    w = rng.standard_normal(shape)
    f = freq(shape)
    keep = disc(shape) & (f > 0)
    n = shape[0] * shape[1]
    if kind == "fit":
        p = np.exp(info["log_a_fit"]) * law(shape, info["beta"])
    else:
        head, *suffix = kind.split("_")
        if head == "white":
            c, frac = 1.0, 0.0
        else:
            c, frac = head[1:].split("b")
            c, frac = float(c), float(frac)
        p = law(shape, frac * info["beta"])
        p = p * c * target_var / (p[keep].sum() / n)
        for s in suffix:
            if s.startswith("band"):
                p = np.where((f >= 0.125) & (f < 0.25), p / float(s[4:]), p)
            elif s.startswith("hi"):
                p = np.where(f >= 0.25, p / float(s[2:]), p)
            elif s.startswith("lo"):
                p = np.where(f < 0.125, p / float(s[2:]), p)
    p = np.where(keep, p, 0.0)
    u = colour(w, p)
    u = u + w.mean()  # the zero mode of the white noise, as ESTEL's start
    return u[None, None]


def run(target, start, seed, max_iter=100, at=(10, 30, 100)):
    """One synthesis; returns the total losses and the standardised fields at the iterations."""
    tmp = tempfile.mkdtemp(dir=os.path.join(HERE, "ckpt"))
    try:
        res = estel.synthesize_from_maps(
            target, init=start, seed=seed, max_iter=max_iter,
            checkpoint_every=10, checkpoint_dir=tmp,
        )
        fields = {}
        files = sorted(os.listdir(tmp))
        for it in at:
            name = f"checkpoint_{it:06d}.npz"
            if name not in files:
                name = files[-1]
            fields[it] = np.asarray(_checkpoints.load(os.path.join(tmp, name)).field)[0, 0]
        return np.asarray(res.losses), fields, res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
