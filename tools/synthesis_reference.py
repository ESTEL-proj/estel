"""The synthesis references of ESTEL: their cases, and the run each one stores (card W2;
reference, §5.1, the row "Synthesis", and §7.1, ``SYNTHESIS_REFERENCE``).

``tools/make_reference.py`` writes them when a case of ``CASES`` is named, one file per case,
``tests/reference/synthesis/<case>.npz``, with their own manifest; a maintainer runs it, never
an agent (``tests/reference/AGENTS.md``)::

    uv run python tools/make_reference.py synthesis_2d synthesis_healpix

**Values.** Syntheses have no oracle (reference, §5.1, the row "maths ↔ spec ↔ tests"), so these
references come from ESTEL itself, one run per backend of ``BACKENDS``, each on CPU in float64,
with the versions of its dependencies the lock file pins (reference, §1.6), which the file
records. One command writes the runs of every backend. A backend is compared with its own run
only: the optimisers of PyTorch and JAX take other paths (reference, §10.3.1), and a seed draws
other numbers on each, so the two runs of a configuration are not close. A change of them needs
a bump of ``SYNTHESIS_REFERENCE``.

**Cases.** One case per geometry with syntheses (maths.md section 5): ``synthesis_2d``, periodic
2D fields of 32 x 32 pixels, J = 3, the default, with the power spectrum in the loss; and
``synthesis_healpix``, full HEALPix skies at depth 3 (``nside`` 8, 768 pixels), J = 2, the default.
Each has the eight configurations of ``CONFIGS``: from maps and from statistics, ``mean_field``
True and False, one and two channels, one and two synthesised fields. They are half of the
sixteen combinations, chosen so that every combination of three of the four settings occurs
once; the other half would double the files and the time of their tests and exercise no other
code. With ``mean_field=True`` the targets are three maps, so that their number differs from
that of the synthesised fields; with ``mean_field=False`` they are as many as those fields
(M-SYN-TARGET, M-SYN-LOSS). From statistics, the targets' statistics are computed with
``standardize=True``, ``norm="self"`` and ``ref_batch_mean`` equal to ``mean_field``, with the
default operator, so that the result is de-standardised (M-SYN-OUT). Every other setting is the
default of the synthesis functions, but the seed of the start (``SEED``, ``SEEDS``) and
``max_iter``, 10: L-BFGS then stops once it has made 12 evaluations of the loss, a cap it reads
between iterations (M-SYN-LBFGS), and a run makes a few iterations, at most 10.

**Targets** (``target``). Seeded fields built with NumPy's generator alone, of unit order:
``a_b exp(0.8 g) + 0.3 c`` for the map b and the channel c, with ``a_b = 1 + b / 2``, so that the
maps have different amplitudes and the channels different means, and g a standardised sum of
white Gaussian noises drawn on coarser and coarser grids, each repeated to the full grid with
twice the weight of the finer one, the channel c > 0 mixed with the previous one (0.6 and 0.8).
A white target, exp(0.8 g) of a white g, was measured first and left out: rounding-level noise
moved its synthesised fields about 40 times further in 2D and about 500 times further on
HEALPix (``docs/policy/TOLERANCES.md``, "The synthesis references").

**Format.** As the reference values (``make_reference.write_npz``, ``read``, ``parameters_of``):
``parameters``, the JSON of the case, of each backend that generated it (its dtype, device,
platform and versions) and, per configuration, what the synthesis is given and the settings its
manifest reports, the same on every backend; ``<config>.input.target``, the target maps
``(Nb, Nc, *spatial)``; and per backend ``<config>.<backend>.losses``, the loss after each
iteration, ``<config>.<backend>.field``, the fields after them, and
``<config>.<backend>.counts``, the iterations and the evaluations of the loss (int64).
``tests/reference/test_synthesis.py`` runs each configuration again, with ``synthesize``, and
compares.

NumPy and the standard library at import; ``estel`` is imported when a synthesis runs.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

SUBDIRECTORY = "synthesis"
"""The directory of the synthesis references in that of the reference values: the files of
``SYNTHESIS_REFERENCE`` (``version_impact.COUNTERS``)."""
FORMAT = 1
BACKENDS: dict[str, tuple[str, ...]] = {
    "torch": ("numpy", "torch", "array-api-compat"),
    "jax": ("numpy", "jax", "jaxlib", "optax", "array-api-compat"),
}
"""The backends whose runs a reference file stores, every backend of ESTEL, and for each the
dependencies whose versions the file records (reference, §1.6)."""
DTYPE: Literal["float64"] = "float64"
DEVICE = "cpu"
MAX_ITER = 10
SEED = 26
"""The seed of the Gaussian start of every configuration but those of ``SEEDS``."""
SEEDS = {("synthesis_2d", "maps_mean_field_nc2_nb2"): 27}
"""The seed of the start, by case and configuration, where ``SEED`` gives a synthesis that
cannot serve as a reference: on PyTorch the rounding of the machine chooses a step of its
line search, and with it the whole run (``docs/policy/TOLERANCES.md``, "A synthesis whose path
rounding chooses", with the noise to run before a regeneration)."""
SETTINGS = (
    "entry",
    "running_shape",
    "mean_field",
    "J",
    "L",
    "spectrum",
    "lr",
    "max_iter",
    "history_size",
    "tolerance_grad",
    "tolerance_change",
    "weights",
    "prefilter_nyquist",
)
"""The settings of a run that a reference file stores, from the manifest of its result: a
default that changes shows there, even one that the first iterations do not feel."""
CONFIGS: dict[str, tuple[str, bool, int, int]] = {
    "maps_mean_field_nc1_nb1": ("maps", True, 1, 1),
    "maps_mean_field_nc2_nb2": ("maps", True, 2, 2),
    "maps_per_map_nc1_nb2": ("maps", False, 1, 2),
    "maps_per_map_nc2_nb1": ("maps", False, 2, 1),
    "stats_mean_field_nc1_nb2": ("stats", True, 1, 2),
    "stats_mean_field_nc2_nb1": ("stats", True, 2, 1),
    "stats_per_map_nc1_nb1": ("stats", False, 1, 1),
    "stats_per_map_nc2_nb2": ("stats", False, 2, 2),
}
"""The configurations of every case: the entry, ``mean_field``, the channels and the synthesised
fields (``n_batch``)."""
N_TARGETS_MEAN_FIELD = 3
Array = NDArray[Any]


@dataclass(frozen=True)
class Case:
    """A case of the synthesis references: its geometry, what says its grid (``N`` in 2D,
    ``depth`` on HEALPix), the number of grids its targets are drawn on, and their seed."""

    geometry: str
    grid: Mapping[str, int]
    levels: int
    target_seed: int
    configs: tuple[str, ...] = tuple(CONFIGS)


CASES: dict[str, Case] = {
    "synthesis_2d": Case("2d", {"N": 32}, levels=4, target_seed=7),
    "synthesis_healpix": Case("healpix", {"depth": 3}, levels=3, target_seed=7),
}
"""The cases of the synthesis references, one per geometry with syntheses (card W2). A new case
is one entry here; ``tests/reference/test_synthesis.py`` reads this table."""


def parameters(name: str, config: str) -> dict[str, Any]:
    """What the synthesis of configuration ``config`` of case ``name`` is given, as the
    reference file stores it."""
    case = CASES[name]
    entry, mean_field, n_channels, n_batch = CONFIGS[config]
    return {
        "geometry": case.geometry,
        **case.grid,
        "entry": entry,
        "mean_field": mean_field,
        "n_channels": n_channels,
        "n_batch": n_batch,
        "n_targets": N_TARGETS_MEAN_FIELD if mean_field else n_batch,
        "levels": case.levels,
        "target_seed": case.target_seed,
        "seed": SEEDS.get((name, config), SEED),
        "max_iter": MAX_ITER,
    }


def _noise(rng: np.random.Generator, p: Mapping[str, Any], level: int) -> Array:
    """A white Gaussian noise drawn on the grid ``level`` times coarser than the full one (half
    the side in 2D, the parent pixels of the NESTED order on HEALPix), repeated to the full
    grid."""
    lead = (p["n_targets"], p["n_channels"])
    if p["geometry"] == "2d":
        side = p["N"] >> level
        coarse = rng.standard_normal((*lead, side, side))
        return np.repeat(np.repeat(coarse, 1 << level, axis=-2), 1 << level, axis=-1)
    n_pix = 12 * 4 ** p["depth"]
    coarse = rng.standard_normal((*lead, n_pix >> (2 * level)))
    return np.repeat(coarse, 4**level, axis=-1)


def target(p: Mapping[str, Any]) -> NDArray[np.float64]:
    """The target maps of a configuration, ``(Nb, Nc, *spatial)``, from its parameters ``p``
    (the module's docstring, "Targets")."""
    rng = np.random.default_rng(p["target_seed"])
    total = _noise(rng, p, 0)
    for level in range(1, p["levels"]):
        total = total + 2.0**level * _noise(rng, p, level)
    axes = tuple(range(2, total.ndim))
    g = (total - total.mean(axis=axes, keepdims=True)) / total.std(axis=axes, keepdims=True)
    channels = [g[:, 0]]
    for c in range(1, p["n_channels"]):
        channels.append(0.6 * channels[-1] + 0.8 * g[:, c])
    g = np.stack(channels, axis=1)
    ones = (1,) * len(axes)
    amplitude = 1.0 + 0.5 * np.arange(p["n_targets"]).reshape(-1, 1, *ones)
    offset = 0.3 * np.arange(p["n_channels"]).reshape(1, -1, *ones)
    field: NDArray[np.float64] = amplitude * np.exp(0.8 * g) + offset
    return field


def synthesize(p: Mapping[str, Any], maps: Array) -> Any:
    """The synthesis of a configuration on its target ``maps``, with the parameters ``p``, in
    the dtype and on the backend and device of the caller: what the reference stores, and what
    its test runs again. Returns the ``SynthesisResult``."""
    import estel

    if p["geometry"] == "2d":
        data: Any = estel.Data2D(maps, pbc=True)
    else:
        data = estel.DataHealpix(maps, depth=p["depth"])
    common = {
        "n_batch": p["n_batch"],
        "mean_field": p["mean_field"],
        "max_iter": p["max_iter"],
        "seed": p["seed"],
    }
    if p["entry"] == "maps":
        return estel.synthesize_from_maps(data, **common)
    operator = estel.STOperator(data, standardize=True)
    stats = operator.apply(data, norm="self", ref_batch_mean=p["mean_field"])
    return estel.synthesize_from_stats(stats, **common)


def values_of(result: Any, field: Array) -> dict[str, Array]:
    """What a reference stores of a run: the loss after each iteration, the fields after them
    (``field``, the result's as a NumPy array) and the two counts."""
    return {
        "losses": np.asarray(result.losses, dtype=np.float64),
        "field": np.asarray(field, dtype=np.float64),
        "counts": np.asarray([result.n_iter, result.n_evals], dtype=np.int64),
    }


def settings_of(result: Any) -> dict[str, Any]:
    """The settings of ``SETTINGS`` of a run, from the manifest of its result, as JSON holds
    them."""
    manifest = result.manifest
    settings: dict[str, Any] = json.loads(json.dumps({key: manifest[key] for key in SETTINGS}))
    return settings


def _generator(backend: str) -> dict[str, Any]:
    """What generates the runs of ``backend``: its dtype, device and platform, and the versions
    of Python, of ESTEL, of its references of statistics and of the backend's dependencies."""
    import estel

    return {
        "dtype": DTYPE,
        "device": DEVICE,
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "python": platform.python_version(),
        "estel": importlib.metadata.version("estel"),
        "statistics_reference": estel.STATISTICS_REFERENCE,
        "versions": {name: importlib.metadata.version(name) for name in BACKENDS[backend]},
    }


def _run(label: str, p: Mapping[str, Any], maps: Array) -> tuple[dict[str, Array], dict[str, Any]]:
    """The run of a configuration on the current backend, as a reference stores it, and its
    settings; ``label`` names it in the error of a run that is not finite."""
    from estel.backend import _registry

    result = synthesize(p, maps)
    found = values_of(result, np.asarray(_registry.current_backend().to_numpy(result.field)))
    if not np.isfinite(found["losses"]).all() or not np.isfinite(found["field"]).all():
        raise ValueError(
            f"{label}: the synthesis is not finite; its file is not written. Report it in an "
            "issue, and restore the files already written."
        )
    return found, settings_of(result)


def arrays_of(name: str) -> dict[str, Array]:
    """The arrays of the reference file of case ``name``: each configuration run on every
    backend of ``BACKENDS``, on CPU, in float64, whatever the backend, the dtype and the device of
    the caller, which are set back afterwards; a backend's own float64 mode, once switched on,
    stays on."""
    import estel
    from estel import _config
    from estel.backend import _registry

    before = (estel.get_backend(), _config._dtype, _registry._device)
    configs: dict[str, Any] = {}
    out: dict[str, Array] = {}
    with warnings.catch_warnings():
        # Selecting the JAX backend warns, at each call, that it is experimental.
        warnings.filterwarnings("ignore", message=re.escape(_registry.JAX_WARNING))
        try:
            for backend_name in BACKENDS:
                estel.set_backend(backend_name)
                estel.set_default_dtype(DTYPE)
                estel.set_default_device(DEVICE)
                for config in CASES[name].configs:
                    p = parameters(name, config)
                    maps = target(p)
                    found, settings = _run(f"{name} {config} {backend_name}", p, maps)
                    stored = configs.setdefault(config, {**p, "settings": settings})
                    if stored["settings"] != settings:
                        raise ValueError(
                            f"{name} {config}: the {backend_name} run has the settings {settings}, "
                            f"another backend {stored['settings']}, and a file stores one set per "
                            "configuration; its file is not written. Give the backends the same "
                            "defaults, and restore the files already written."
                        )
                    out[f"{config}.input.target"] = maps
                    out.update({f"{config}.{backend_name}.{k}": v for k, v in found.items()})
        finally:
            estel.set_backend(before[0])
            _config._dtype = before[1]
            _registry._device = before[2]
    document = {
        "format": FORMAT,
        "case": name,
        "source": "tools/synthesis_reference.py",
        "generated": "ESTEL itself, per backend: syntheses have no oracle (reference, §5.1)",
        "backends": {backend_name: _generator(backend_name) for backend_name in BACKENDS},
        "configs": configs,
    }
    out["parameters"] = np.frombuffer(json.dumps(document, indent=1).encode(), dtype=np.uint8)
    return out


def stored_target(arrays: Mapping[str, Array], config: str) -> Array:
    """The target maps of configuration ``config`` of a synthesis reference file."""
    return arrays[f"{config}.input.target"]


def stored_values(arrays: Mapping[str, Array], config: str, backend: str) -> dict[str, Array]:
    """The run of ``backend`` that a synthesis reference file stores for ``config``:
    ``losses``, ``field`` and ``counts``; empty if the file holds none for this backend."""
    prefix = f"{config}.{backend}."
    return {k.removeprefix(prefix): v for k, v in arrays.items() if k.startswith(prefix)}
