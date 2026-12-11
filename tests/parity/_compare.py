"""STL parity fixtures and the comparison helpers of the parity tests (transfer document, Part II,
§14.2, §14.3).

STL's results enter the tests as fixtures: `.npz` files of `tests/parity/fixtures/`, produced in
the parity container by `make parity-fixtures` and recorded in `MANIFEST.json`. A parity test
loads one with `load_fixture`, which checks it against the manifest, and compares ESTEL with it
with `assert_parity`:

    expected = load_fixture("bump_steerable_kernel_2d")["kernel"]
    assert_parity(actual, expected, dtype)

The tensor-product fixtures (``scattering_tensor_prod``, ``statistics_tensor_prod``) store their
grids packed: ``full_grid(arrays, key)`` rebuilds STL's full grid, NaN outside its finite entries.

`tests/parity/fixtures/` is protected: only a maintainer regenerates it. A failing comparison is
reported in an issue, with the coefficients it names; never regenerate the fixture or loosen the
tolerance to make it pass.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

FIXTURES = Path(__file__).resolve().parent / "fixtures"
MANIFEST = "MANIFEST.json"
REMOVED: dict[str, frozenset[str]] = {
    "scattering_2d": frozenset({"open", "masked_open", "standardized", "deep_open"}),
    "scattering_1d": frozenset({"open", "masked_open", "standardized", "conjugate", "deep_open"}),
    "scattering_l2_2d": frozenset({"open"}),
    "scattering_rect_2d": frozenset({"masked_open"}),
    "statistics_2d": frozenset({"masked_batch_mean", "deep_open"}),
    "statistics_1d": frozenset({"conjugate_batch_mean", "masked_open", "deep_open"}),
    "statistics_ps_2d": frozenset({"open", "open_masked"}),
    "statistics_default_2d": frozenset({"seeded"}),
    "plan_2d": frozenset({"open", "masked_open", "deep_open"}),
    "plan_1d": frozenset({"open", "masked_open", "deep_open"}),
    "empty_means_1d": frozenset({"deep_open"}),
}
"""The configurations of the fixtures whose parity tests are removed, by case: ESTEL changed their
values on purpose, so that STL no longer gives them. A pull request that changes values removes
the STL parity tests it breaks (``docs/register/decisions.md``, row "Versions" of 20 November
2026; ``docs/agents/value_changes.md``, §4), and names them. LF57, the border crop of
non-periodic 1D and 2D data (maths.md M-BORDER2): every configuration above."""


def kept(case: str, config: str) -> bool:
    """Whether the parity tests of ``config`` of the fixture ``case`` still run: not in
    :data:`REMOVED`."""
    return config not in REMOVED.get(case, frozenset())


# Transfer document, Part II, §14.3: both libraries run in float64 for parity; float32 is a
# secondary check.
PARITY_RTOL = {"float64": 1e-10, "float32": 1e-5}
# Transfer document, Part II, §14.3: an absolute tolerance too, atol = PARITY_ATOL_RATIO x rtol x
# max|expected| over the compared array (1e-11 in float64, 1e-6 in float32 for max|expected| = 1),
# so that values zero in theory (imaginary parts of real quantities, subtracted means) do not fail
# on rounding.
PARITY_ATOL_RATIO = 0.1
# The STL-Dev commit of each branch (reference, Appendix B.1), as the parity container pins them.
STL_COMMITS = {
    "master": "8eaf7691d55f3c3441cde9b95f1f80eb17aa8014",
    "2D+1D": "8f51143c5f8ebc259328830f246894d7031acae5",
    "HealpixUpdate": "90eb1a954e71abb7af621b10e70b0456e8a86b4e",
}
FIXTURE_DTYPES = ("float64", "complex128")
# The layout of a packed grid (tensor-product fixtures, issue #127): ``<key>_shape`` (int64) and
# ``<key>_mask`` (uint8, the finite positions packed with np.packbits). Read with ``full_grid``.
LAYOUT_DTYPES = ("int64", "uint8")
_REPORT = (
    "Do not regenerate the fixture or loosen the tolerance: report the coefficients above in an "
    "issue (transfer document, Part II, §14.3)."
)


def read_manifest(directory: Path = FIXTURES) -> dict[str, dict[str, Any]]:
    """The entries of ``directory/MANIFEST.json``, keyed by fixture file name."""
    path = directory / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist: a maintainer produces the fixtures with make "
            "parity-fixtures (tools/stl_parity/README.md)."
        )
    manifest: dict[str, dict[str, Any]] = json.loads(path.read_text())
    return manifest


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_fixture(case: str, directory: Path = FIXTURES) -> dict[str, NDArray[Any]]:
    """The arrays of fixture ``case``, after checking its file against the manifest."""
    name = f"{case}.npz"
    entry = read_manifest(directory).get(name)
    if entry is None:
        raise KeyError(
            f"no fixture {name} in {directory / MANIFEST}: write the case in "
            "tools/stl_parity/cases/ and ask a maintainer for its fixture in your PR (transfer "
            "document, Part II, §14.2)."
        )
    path = directory / name
    if sha256(path) != entry["sha256"]:
        raise ValueError(
            f"{path} does not match the checksum of {MANIFEST}: the file was changed outside "
            "make parity-fixtures. Restore it from main; only a maintainer regenerates fixtures."
        )
    with np.load(path, allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}


def parity_atol(
    expected: NDArray[Any], dtype: str = "float64", scale: float | None = None
) -> float:
    """The absolute tolerance of transfer document, Part II, §14.3 for ``expected``: 0.1 x rtol x
    its largest finite modulus, or 0.1 x rtol x ``scale`` when a scale is given.

    ``scale`` is the natural scale of a quantity whose theoretical value may be zero, where the
    largest value of the array is itself rounding: for ``mean``, the standard deviation of the
    data, sqrt(max(var)) (transfer document, Part II, §14.3).

    ``rtol`` is the value of transfer document, Part II, §14.3 for ``dtype``. NaN and infinite
    values are left out of the maximum, so that they do not make every difference pass.
    """
    if dtype not in PARITY_RTOL:
        raise ValueError(f"dtype={dtype!r}: pass one of {sorted(PARITY_RTOL)}.")
    if scale is not None:
        if not (np.isfinite(scale) and scale >= 0):
            raise ValueError(f"scale={scale!r}: pass a finite scale >= 0, or None.")
        return PARITY_ATOL_RATIO * PARITY_RTOL[dtype] * float(scale)
    magnitude = np.abs(expected[np.isfinite(expected)])
    if not magnitude.size:
        return 0.0
    return PARITY_ATOL_RATIO * PARITY_RTOL[dtype] * float(magnitude.max())


def assert_parity(
    actual: Any, expected: NDArray[Any], dtype: str = "float64", scale: float | None = None
) -> None:
    """Assert that ``actual`` equals the STL fixture ``expected`` within the parity tolerances.

    Same shape; NaN at exactly the same positions; elsewhere, element by element (complex moduli
    for complex arrays), ``|actual - expected| <= atol + rtol * |expected|``, with ``rtol`` the
    value of transfer document, Part II, §14.3 for the ``dtype`` ESTEL computed in (1e-10 in
    float64, 1e-5 in float32) and ``atol = 0.1 * rtol * max|expected|`` over the finite values of
    ``expected``, or ``0.1 * rtol * scale`` when ``scale`` is given (transfer document, Part II,
    §14.3; ``parity_atol``).
    """
    if dtype not in PARITY_RTOL:
        raise ValueError(f"dtype={dtype!r}: pass one of {sorted(PARITY_RTOL)}.")
    rtol = PARITY_RTOL[dtype]
    actual = np.asarray(actual)
    if actual.shape != expected.shape:
        raise AssertionError(
            f"shape {actual.shape} differs from STL's {expected.shape}: in step 1, ESTEL stores "
            "results in STL's full-grid shapes (transfer document, Part II, §12.7)."
        )
    nan_actual, nan_expected = np.isnan(actual), np.isnan(expected)
    if not np.array_equal(nan_actual, nan_expected):
        positions = np.argwhere(nan_actual != nan_expected)
        raise AssertionError(
            f"NaN positions differ from STL's at {len(positions)} indices, first "
            f"{[tuple(int(i) for i in p) for p in positions[:5]]}: they must match exactly "
            f"(transfer document, Part II, §14.3). {_REPORT}"
        )
    atol = parity_atol(expected, dtype, scale)
    valid = ~nan_expected
    got, want = actual[valid], expected[valid]
    with np.errstate(invalid="ignore"):
        error = np.abs(got.astype(np.complex128) - want)
    allowed = atol + rtol * np.abs(want)
    # An infinite value passes only when it is equal: its error is not finite.
    failing = ~((got == want) | (np.isfinite(error) & (error <= allowed)))
    if failing.any():
        with np.errstate(divide="ignore", invalid="ignore"):
            excess = np.where(allowed > 0, error / allowed, np.inf)[failing]
        worst = int(np.argmax(excess))
        index = tuple(int(i) for i in np.argwhere(valid)[failing][worst])
        raise AssertionError(
            f"{int(failing.sum())} of {int(valid.sum())} coefficients differ from STL beyond "
            f"atol {atol:.3g} + rtol {rtol:g} x |STL| ({dtype}). Worst at {index}: ESTEL "
            f"{actual[index]!r}, STL {expected[index]!r}, difference {error[failing][worst]:.3g}, "
            f"allowed {allowed[failing][worst]:.3g}. {_REPORT}"
        )


def full_grid(arrays: dict[str, NDArray[Any]], key: str) -> NDArray[Any]:
    """The full grid ``key`` of a fixture that stores it packed, NaN outside its finite entries.

    A packed grid is three arrays (issue #127): ``key``, the finite entries in the row-major
    order of the grid; ``key_shape``, the shape of the grid; ``key_mask``, its finite positions,
    flattened in row-major order and packed with ``np.packbits``.
    """
    try:
        values, shape, packed = arrays[key], arrays[f"{key}_shape"], arrays[f"{key}_mask"]
    except KeyError as missing:
        raise KeyError(
            f"{key} is not a packed grid of this fixture: it needs {key}, {key}_shape and "
            f"{key}_mask ({missing} is missing). Read an unpacked array directly."
        ) from None
    grid_shape = tuple(int(n) for n in shape)
    size = int(np.prod(grid_shape, dtype=np.int64))
    if packed.size != (size + 7) // 8 or np.unpackbits(packed)[size:].any():
        raise ValueError(
            f"{key}_mask holds {packed.size} bytes, not the {(size + 7) // 8} of a grid of shape "
            f"{grid_shape} with zero padding bits: the fixture is malformed; regenerate it with "
            "make parity-fixtures."
        )
    finite = np.unpackbits(packed, count=size).astype(bool).reshape(grid_shape)
    if int(finite.sum()) != values.size:
        raise ValueError(
            f"{key} holds {values.size} entries but {key}_mask marks {int(finite.sum())} finite "
            "positions: the fixture is malformed; regenerate it with make parity-fixtures."
        )
    grid = np.full(grid_shape, np.nan, dtype=values.dtype)
    grid[finite] = values
    return grid
