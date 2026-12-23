"""The benchmark cases and their seeded inputs (reference, §6.3; task T2.11, issue #89).

NumPy and the standard library only: the worker that measures STL in the parity container
imports this module, and never ``estel``. The HEALPix cases, measured on ESTEL only, read the
pixel centres from ``estel`` when their inputs are written, natively (:func:`_centres_healpix`).

The inputs of a case are written once, by the process that runs the benchmark, and every
measured process reads the same file (:func:`write_inputs`, :func:`read_inputs`): ESTEL and STL,
natively and in the container, start from the same bytes.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

CASES_FILE = Path(__file__).resolve().parent / "cases.toml"
DTYPES = ("float32", "float64")
# The families of statistics every case compares, the power spectrum aside (added when a case
# computes it): one constant for the runner and both workers, here because the worker of STL
# imports STL and never estel (bench/_stl.py), so not statistics._grid.FAMILIES.
FAMILIES = ("mean", "var", "S1", "S2", "S3", "S4")


@dataclass(frozen=True)
class Settings:
    """What every case shares: the dtype, the device, and how times are measured."""

    dtype: str
    device: str
    threads: int
    warmup: int
    repeats: int


@dataclass(frozen=True)
class Case:
    """One benchmark case: a field of one batch element, and the operator's parameters. A 2D
    field by default; with ``blocks``, a tensor product of those blocks (``"2D"``, ``"1D"``, in
    axis order; task T3.2), with one J, one L and one ``pbc`` per block, measured on ESTEL
    only; with ``geometry = "healpix"``, a full sky of ``shape = [12 · 4^depth]`` pixels in the
    NESTED ordering (task T5.7), measured on ESTEL only, with missing pixels in discs of the
    angular radii ``mask_discs``, in degrees; with ``geometry = "1D"``, a 1D field of
    ``shape = [N]`` (LF62), measured on ESTEL only, whose ``mask_holes`` are the lengths of its
    missing segments. With ``defaults``, a case runs the default path of its operator: the
    standardisation on, applied with ``norm="self"`` and, on 2D data, the power spectrum
    (P2B-04), computed by the estimator ``spectrum_method``, which both libraries must choose
    by themselves; the other cases run without them, with ``norm="none"``.

    With ``source = "turbulence"`` (LF62, question 1) the fields are not seeded: they are the two
    turbulence maps of the reference inputs, 64 x 64 and periodic (:func:`public_fields`), or,
    for a tensor product ``["2D", "1D"]``, those maps advected by one pixel per time step, the
    2D+1D case of the STOC deliverable. With ``synthesis_iterations``, the case also runs a
    synthesis from its field, ``synthesize_from_maps`` with that ``max_iter`` and the start
    drawn with ``seed``, and records its time per iteration."""

    name: str
    shape: tuple[int, ...]
    channels: int
    J: int | tuple[int, ...]
    L: int | tuple[int, ...]
    pbc: bool | tuple[bool, ...]
    seed: int
    target_seed: int
    mask_seed: int | None = None
    mask_holes: tuple[int, ...] = ()
    blocks: tuple[str, ...] = ()
    geometry: str = "2D"
    mask_discs: tuple[float, ...] = ()
    defaults: bool = False
    spectrum_method: str = ""
    source: str = ""
    synthesis_iterations: int = 0

    @property
    def tensor_prod(self) -> bool:
        """Whether the case is a tensor product, which STL does not run here (ESTEL only)."""
        return bool(self.blocks)

    @property
    def healpix(self) -> bool:
        """Whether the case is a HEALPix full sky, which STL does not run here (ESTEL only)."""
        return self.geometry == "healpix"

    @property
    def one_d(self) -> bool:
        """Whether the case is a 1D field, which STL does not run here (ESTEL only)."""
        return self.geometry == "1D"

    @property
    def spectrum(self) -> bool:
        """Whether the case computes the power spectrum: the default path on 2D data, the only
        data with a spectrum (``compute_PS=None``; LF10 for 1D data and tensor products, LF24
        for HEALPix)."""
        return self.defaults and not (self.tensor_prod or self.healpix or self.one_d)

    @property
    def raw_families(self) -> tuple[str, ...]:
        """The families compared without normalisation too on the default path, since with one
        channel their normalised values are 1 whatever the field (maths.md M-NORM): the
        spectrum on 2D data, ``var`` and S2 on the others."""
        if not self.defaults:
            return ()
        return ("PS",) if self.spectrum else ("var", "S2")

    @property
    def estel_only(self) -> bool:
        """Whether STL is not run on the case: tensor products, HEALPix and 1D data (reference,
        §6.3)."""
        return self.tensor_prod or self.healpix or self.one_d

    @property
    def depth(self) -> int:
        """log₂ ``nside`` of a HEALPix case, from its 12 · 4^depth pixels."""
        return (self.shape[0] // 12).bit_length() // 2


def _case(name: str, spec: dict[str, Any]) -> Case:
    """A :class:`Case` from its table, lists as tuples."""
    tupled = {
        key: tuple(value) if isinstance(value, list) else value for key, value in spec.items()
    }
    return Case(name=name, **cast(Any, {"mask_holes": (), "mask_discs": (), **tupled}))


# Fields of :class:`Case` added after the first cases, left out of the description, and so of
# the digest, of the cases that keep their default: their earlier results stay comparable.
_LATER_FIELDS = {
    "blocks": (),
    "geometry": "2D",
    "mask_discs": (),
    "defaults": False,
    "spectrum_method": "",
    "source": "",
    "synthesis_iterations": 0,
}

# The public fields of a case with ``source = "turbulence"`` (LF62, question 1): the two
# turbulence maps of the reference inputs, maps 0 and 1 of STL's test data averaged to 64 x 64,
# periodic (reference, Appendix B.5), stored with the reference values, whose checksum
# ``make check`` verifies (tests/reference/MANIFEST.sha256). Nothing is downloaded.
SOURCES = ("turbulence",)
TURBULENCE_FILE = (
    Path(__file__).resolve().parent.parent / "tests" / "reference" / "statistics_default_2d.npz"
)
TURBULENCE_KEYS = ("turbulence.input.field", "turbulence.input.ref_field")
TURBULENCE_SHAPE = (64, 64)

SPECTRUM_METHODS = ("fft", "pbc_mask", "nan_mask", "pbc_nan_mask")
"""The estimators of the power spectrum (maths.md §1.9), the values of ``spectrum_method``."""


@dataclass(frozen=True)
class Inputs:
    """The inputs of a case, as the measured processes read them: the field and the second
    field, ``(1, Nc, N, M)`` in the dtype of the run, and the missing pixels (True = missing),
    ``(N, M)``, or None."""

    case: Case
    dtype: str
    field: NDArray[Any]
    target_field: NDArray[Any]
    mask: NDArray[np.bool_] | None
    digest: str


def load_cases(path: Path = CASES_FILE) -> tuple[Settings, dict[str, Case]]:
    """The settings and the cases of a cases file, ``bench/cases.toml`` by default."""
    with path.open("rb") as stream:
        content = tomllib.load(stream)
    try:
        settings = Settings(**content["settings"])
        cases = {name: _case(name, spec) for name, spec in content["cases"].items()}
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"{path}: {error}. A cases file has a [settings] table (dtype, device, threads, "
            "warmup, repeats) and one [cases.<name>] table per case (shape, channels, J, L, pbc, "
            "seed, target_seed, and mask_seed with mask_holes for missing pixels): see "
            "bench/cases.toml."
        ) from error
    if settings.dtype not in DTYPES:
        raise ValueError(f"{path}: dtype={settings.dtype!r}; set it to one of {DTYPES}.")
    for case in cases.values():
        _check_geometry(path, case)
        if case.tensor_prod and case.mask_holes:
            raise ValueError(
                f"{path}: case {case.name!r} is a tensor product, whose cases build no mask yet "
                "(the cost of masks in tensor products is measured with the benchmark of step "
                "2, LF62; task 4 of LF8): remove mask_seed and mask_holes."
            )
        named = case.spectrum_method in SPECTRUM_METHODS
        if (not named) if case.spectrum else bool(case.spectrum_method):
            raise ValueError(
                f"{path}: case {case.name!r}: a 2D case with defaults = true names the "
                f"estimator of its power spectrum, spectrum_method, one of {SPECTRUM_METHODS}, "
                "and every other case names none: only the default path on 2D data computes a "
                "spectrum."
            )
        _check_source(path, case)
        _check_synthesis(path, case)
        holes = case.mask_discs if case.healpix else case.mask_holes
        if bool(holes) != (case.mask_seed is not None):
            name = "mask_discs" if case.healpix else "mask_holes"
            raise ValueError(
                f"{path}: case {case.name!r} needs both mask_seed and {name}, or neither."
            )
    return settings, cases


def _check_source(path: Path, case: Case) -> None:
    """A case with ``source`` takes the stored turbulence maps: one channel, 64 x 64 and
    periodic in 2D, without missing pixels; alone, or as the 2D block of a ``["2D", "1D"]``
    tensor product, along whose 1D block they are advected."""
    if not case.source:
        return
    if case.source not in SOURCES:
        raise ValueError(
            f"{path}: case {case.name!r} has source={case.source!r}; leave it out for seeded "
            f"fields, or set it to one of {SOURCES}."
        )
    spatial_2d = case.shape[:2] if case.blocks == ("2D", "1D") else case.shape
    pbc_2d = case.pbc[0] if isinstance(case.pbc, tuple) else case.pbc
    if (
        (case.blocks and case.blocks != ("2D", "1D"))
        or case.healpix
        or case.one_d
        or spatial_2d != TURBULENCE_SHAPE
        or case.channels != 1
        or pbc_2d is not True
        or case.mask_seed is not None
    ):
        raise ValueError(
            f'{path}: case {case.name!r}: source = "turbulence" gives the two turbulence maps '
            f"of the reference inputs, {TURBULENCE_SHAPE[0]} x {TURBULENCE_SHAPE[1]}, periodic, "
            f"one channel, without missing pixels: a 2D case of shape {list(TURBULENCE_SHAPE)} "
            'with pbc = true, or a tensor product with blocks = ["2D", "1D"], shape = '
            f"[{TURBULENCE_SHAPE[0]}, {TURBULENCE_SHAPE[1]}, T] and its 2D block periodic."
        )


def _check_synthesis(path: Path, case: Case) -> None:
    """A case with ``synthesis_iterations`` runs a synthesis from its field: the syntheses of
    ESTEL take periodic 2D data or a full HEALPix sky, without missing values (LF47)."""
    if not case.synthesis_iterations:
        return
    if (
        isinstance(case.synthesis_iterations, bool)
        or not isinstance(case.synthesis_iterations, int)
        or case.synthesis_iterations < 1
        or case.tensor_prod
        or case.one_d
        or case.pbc is not True
        or case.mask_seed is not None
        or case.L != 4
    ):
        raise ValueError(
            f"{path}: case {case.name!r}: synthesis_iterations is the max_iter, an integer of "
            "at least 1, of a synthesis from the field of the case, which ESTEL runs on "
            "periodic 2D data or a full HEALPix sky, without missing pixels (LF47) and with L = 4, "
            "its default (M-SYN-OPS): remove it from a 1D case, a tensor product, a non-periodic "
            "or a masked case, or a case with another L."
        )


def _check_geometry(path: Path, case: Case) -> None:
    """A HEALPix case is a full sky, one channel axis and one pixel axis, with discs and not
    square holes; a 1D case has one pixel axis; the other cases have no discs."""
    if case.geometry not in ("2D", "1D", "healpix"):
        raise ValueError(
            f"{path}: case {case.name!r} has geometry={case.geometry!r}; leave it out for 2D "
            'data, or set it to "1D" or "healpix".'
        )
    if case.one_d and (len(case.shape) != 1 or case.blocks or not isinstance(case.pbc, bool)):
        raise ValueError(
            f"{path}: case {case.name!r} is a 1D field: shape = [N], one pbc, no blocks; got "
            f"shape {list(case.shape)}."
        )
    if not case.healpix:
        if case.mask_discs:
            raise ValueError(
                f"{path}: case {case.name!r}: mask_discs are for HEALPix cases; use mask_holes."
            )
        return
    n_pix = case.shape[0] if len(case.shape) == 1 else 0
    if n_pix < 12 or 12 * 4**case.depth != n_pix:
        raise ValueError(
            f"{path}: case {case.name!r} is a HEALPix full sky: shape = [12 · 4^depth], such as "
            f"[49152] for nside 64; got {list(case.shape)}."
        )
    if case.pbc is not True or case.blocks or case.mask_holes:
        raise ValueError(
            f"{path}: case {case.name!r} is a HEALPix full sky: pbc = true, no blocks, and "
            "missing pixels given by mask_discs (angular radii in degrees), not mask_holes."
        )


def input_mask(case: Case) -> NDArray[np.bool_] | None:
    """The missing pixels of a case (True = missing), or None: square holes of the sides
    ``mask_holes`` (segments of these lengths on a 1D field), each placed by a seeded uniform
    draw, drawn again while it touches a hole already placed. The holes do not overlap, so the
    missing fraction is exact."""
    if case.mask_seed is None:
        return None
    if case.healpix:
        return _mask_healpix(case, case.mask_seed)
    rng = np.random.default_rng(case.mask_seed)
    missing = np.zeros(case.shape, dtype=bool)
    for side in case.mask_holes:
        if side > min(case.shape):
            raise ValueError(
                f"case {case.name!r}: a hole of side {side} does not fit in {case.shape}; "
                "use smaller mask_holes."
            )
        for _ in range(10_000):
            # One draw per axis, in axis order: a 2D case draws its row, then its column, as
            # before 1D cases existed, so that the masks of the earlier cases are unchanged.
            corner = [int(rng.integers(0, n - side + 1)) for n in case.shape]
            hole = tuple(slice(start, start + side) for start in corner)
            if not missing[hole].any():
                missing[hole] = True
                break
        else:
            raise ValueError(
                f"case {case.name!r}: no room left for a hole of side {side} in {case.shape}; "
                "use fewer or smaller mask_holes."
            )
    return missing


def input_field(case: Case, seed: int) -> NDArray[np.float64]:
    """A seeded field, ``(1, Nc, N, M)``, float64: the exponential of a Gaussian field with a
    power-law spectrum, so that it has structure at every scale and S3 and S4 are not noise.
    Each channel is correlated with the previous one, so that the cross statistics are not
    small. A tensor product has the same spectrum over all its axes."""
    if case.tensor_prod or case.one_d:
        return _field_tensor_prod(case, seed)
    if case.healpix:
        return _field_healpix(case, seed)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((case.channels, *case.shape))
    k = np.hypot(np.fft.fftfreq(case.shape[0])[:, None], np.fft.rfftfreq(case.shape[1])[None, :])
    k[0, 0] = 1.0  # the mean is removed below
    red = np.fft.irfft2(np.fft.rfft2(noise) / k, s=case.shape)
    red = red - red.mean(axis=(-2, -1), keepdims=True)
    red = red / red.std(axis=(-2, -1), keepdims=True)
    channels = [red[0]]
    for c in range(1, case.channels):
        channels.append(0.6 * channels[-1] + 0.8 * red[c])
    field: NDArray[np.float64] = np.exp(0.5 * np.stack(channels))[None]
    return field


def public_fields(case: Case) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The field and the second field of a case with ``source = "turbulence"``, float64: the
    two turbulence maps of the reference inputs (:data:`TURBULENCE_FILE`; reference, Appendix
    B.5), ``(1, 1, 64, 64)``. For a tensor product ``["2D", "1D"]`` of shape ``[64, 64, T]``,
    each map advected along its second axis by one pixel per time step, ``X(x, y, t) =
    I(x, y - t)``: the "frozen turbulence" movie of the 2D+1D synthesis of the STOC deliverable
    (its script ``fig_synthesis_2d1d.py``, outside the repository), ``(1, 1, 64, 64, T)``."""
    with np.load(TURBULENCE_FILE, allow_pickle=False) as stored:
        maps = [np.asarray(stored[key], dtype=np.float64) for key in TURBULENCE_KEYS]
    if any(found.shape != (1, 1, *TURBULENCE_SHAPE) for found in maps):
        raise ValueError(
            f"{TURBULENCE_FILE}: the turbulence maps {TURBULENCE_KEYS} are not of shape "
            f"(1, 1, {TURBULENCE_SHAPE[0]}, {TURBULENCE_SHAPE[1]}): the reference inputs "
            'changed, so the cases with source = "turbulence" need a new source; open an issue.'
        )
    if not case.tensor_prod:
        return maps[0], maps[1]
    steps = case.shape[2]
    movies = [
        np.stack([np.roll(found, shift=t, axis=3) for t in range(steps)], axis=-1) for found in maps
    ]
    return movies[0], movies[1]


def _field_tensor_prod(case: Case, seed: int) -> NDArray[np.float64]:
    """:func:`input_field` on every axis of a tensor product, or on the axis of a 1D field:
    ``(1, Nc, *shape)``."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((case.channels, *case.shape))
    axes = tuple(range(1, 1 + len(case.shape)))
    frequencies = [np.fft.fftfreq(n) for n in case.shape[:-1]] + [np.fft.rfftfreq(case.shape[-1])]
    k = np.sqrt(sum(f**2 for f in np.meshgrid(*frequencies, indexing="ij")))
    k.flat[0] = 1.0  # the mean is removed below
    red = np.fft.irfftn(np.fft.rfftn(noise, axes=axes) / k, s=case.shape, axes=axes)
    red = red - red.mean(axis=axes, keepdims=True)
    red = red / red.std(axis=axes, keepdims=True)
    channels = [red[0]]
    for c in range(1, case.channels):
        channels.append(0.6 * channels[-1] + 0.8 * red[c])
    field: NDArray[np.float64] = np.exp(0.5 * np.stack(channels))[None]
    return field


# ---------------------------------------------------------------------- HEALPix (task T5.7)

# The field of a HEALPix case: a white noise averaged this many times over the pixels whose
# centres lie within this many pixel sizes, √(4π / Npix), of each pixel centre.
AVERAGES_HEALPIX = 3
AVERAGE_RADIUS_HEALPIX = 2.0


def _centres_healpix(case: Case) -> NDArray[np.float64]:
    """The unit vectors of the pixel centres of a HEALPix case, NESTED, ``(Npix, 3)``: from
    ``estel``, imported here only, natively, where the inputs are written (the container never
    runs a HEALPix case)."""
    from estel.wavelets._tables_healpix import centres_lonlat

    lon, lat = centres_lonlat(np.arange(case.shape[0], dtype=np.int64), case.depth)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def _mask_healpix(case: Case, seed: int) -> NDArray[np.bool_]:
    """The missing pixels of a HEALPix case: discs of the angular radii ``mask_discs``, in
    degrees, centred on directions drawn uniformly on the sphere by a draw seeded with ``seed``
    (the case's ``mask_seed``), drawn again while a disc overlaps one already placed; a pixel is
    missing when its centre is in a disc."""
    rng = np.random.default_rng(seed)
    centres = _centres_healpix(case)
    placed: list[tuple[NDArray[np.float64], float]] = []
    missing = np.zeros(case.shape[0], dtype=bool)
    for degrees in case.mask_discs:
        radius = np.radians(degrees)
        for _ in range(10_000):
            direction = rng.standard_normal(3)
            direction /= np.linalg.norm(direction)
            apart = all(
                np.arccos(np.clip(direction @ other, -1.0, 1.0)) > radius + other_radius
                for other, other_radius in placed
            )
            if apart:
                placed.append((direction, radius))
                missing |= centres @ direction >= np.cos(radius)
                break
        else:
            raise ValueError(
                f"case {case.name!r}: no room left for a disc of {degrees} degrees on the "
                "sphere; use fewer or smaller mask_discs."
            )
    return missing


def _field_healpix(case: Case, seed: int) -> NDArray[np.float64]:
    """:func:`input_field` on a HEALPix full sky, ``(1, Nc, Npix)``: a Gaussian white noise
    averaged :data:`AVERAGES_HEALPIX` times over the pixels within
    :data:`AVERAGE_RADIUS_HEALPIX` pixel sizes of each pixel, standardised, then exponentiated
    as on 2D data. No spherical-harmonic transform and no healpy (reference, §1.5)."""
    from estel.wavelets._tables_healpix import _cone_pairs, centres_lonlat

    n_pix = case.shape[0]
    lon, lat = centres_lonlat(np.arange(n_pix, dtype=np.int64), case.depth)
    radius = AVERAGE_RADIUS_HEALPIX * np.sqrt(4 * np.pi / n_pix)
    rows, cols, _ = _cone_pairs(lon, lat, lon, lat, radius)
    counts = np.bincount(rows, minlength=n_pix)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((case.channels, n_pix))
    red = []
    for channel in noise:
        for _ in range(AVERAGES_HEALPIX):
            channel = np.bincount(rows, weights=channel[cols], minlength=n_pix) / counts
        red.append((channel - channel.mean()) / channel.std())
    channels = [red[0]]
    for c in range(1, case.channels):
        channels.append(0.6 * channels[-1] + 0.8 * red[c])
    field: NDArray[np.float64] = np.exp(0.5 * np.stack(channels))[None]
    return field


def inputs_digest(description: str, arrays: dict[str, NDArray[Any]]) -> str:
    """The SHA-256 of the inputs of a case: results belong to the inputs with the same digest."""
    digest = hashlib.sha256(description.encode())
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}:{array.dtype}:{array.shape}".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def write_inputs(case: Case, dtype: str, path: Path) -> str:
    """Write the inputs of ``case`` in ``dtype`` to ``path`` (``.npz``), with the case itself,
    and return their digest."""
    if case.source:
        field, target_field = public_fields(case)
    else:
        field, target_field = input_field(case, case.seed), input_field(case, case.target_seed)
    arrays: dict[str, NDArray[Any]] = {
        "field": field.astype(dtype),
        "target_field": target_field.astype(dtype),
    }
    mask = input_mask(case)
    if mask is not None:
        arrays["mask"] = mask
    described = asdict(case)
    for name, default in _LATER_FIELDS.items():
        if described[name] == default:  # the description, and so the digest, of earlier cases
            del described[name]
    description = json.dumps({"case": described, "dtype": dtype}, sort_keys=True)
    members: dict[str, Any] = {"description": np.array(description), **arrays}
    np.savez(path, **members)
    return inputs_digest(description, arrays)


def read_inputs(path: Path) -> Inputs:
    """The inputs written by :func:`write_inputs`."""
    with np.load(path, allow_pickle=False) as stored:
        text = str(stored["description"])
        arrays = {key: stored[key] for key in stored.files if key != "description"}
        description = json.loads(text)
        spec = dict(description["case"])
        case = _case(spec.pop("name"), spec)
        return Inputs(
            case=case,
            dtype=description["dtype"],
            field=arrays["field"],
            target_field=arrays["target_field"],
            mask=arrays.get("mask"),
            digest=inputs_digest(text, arrays),
        )
