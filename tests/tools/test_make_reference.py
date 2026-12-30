"""tools/make_reference.py rebuilds the inputs of the STL parity cases bit for bit, and writes
reference files that read back (reference, §5.1 to §5.3; task T8.1); the synthesis references,
to their own directory (card W2)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import make_reference
import synthesis_reference
from check_reference_manifest import DIRECTORY, MANIFEST, check_files
from estel import _config
from estel.backend import _registry
from estel.backend._protocol import Backend
from make_reference import (
    CASES,
    FIXTURES,
    build,
    check_inputs,
    checked_field,
    pack,
    stored_inputs,
    stored_values,
    unpack,
)
from version_impact import COUNTERS


@pytest.mark.parametrize("case", sorted(CASES))
def test_inputs_equal_the_parity_fixtures(case: str) -> None:
    """The inputs rebuilt from the case's definition are those of its parity fixture, bit for
    bit; a case built with an FFT (``spectrum_2d``) up to its platform's rounding, and its
    reference then takes the fixture's (``use_fixture_inputs``)."""
    built = build(case)
    assert built.inputs
    assert check_inputs(case, built) == []
    if not CASES[case].fft_inputs:
        with np.load(FIXTURES / f"{case}.npz", allow_pickle=False) as stored:
            for key, array in built.inputs.items():
                assert stored[key].dtype == array.dtype, key
                assert stored[key].tobytes() == np.ascontiguousarray(array).tobytes(), key


def test_a_configuration_left_out_of_cases_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    entry = CASES["scattering_l2_2d"]
    monkeypatch.setitem(CASES, "scattering_l2_2d", type(entry)(entry.build, "2d", ("periodic",)))
    with pytest.raises(ValueError, match="list each one in CASES, or exclude it"):
        build("scattering_l2_2d")


def test_an_input_read_from_a_fixture_is_checked(tmp_path: Path) -> None:
    """An input whose source file ESTEL does not hold (the turbulence maps of
    ``statistics_default_2d``) is read from the fixture only if its SHA-256 is the case's."""
    field = np.arange(4.0).reshape(1, 1, 2, 2)
    np.savez(tmp_path / "case.npz", map_field=field)
    digest = hashlib.sha256(field.tobytes()).hexdigest()
    np.testing.assert_array_equal(checked_field("case", "map_field", digest, tmp_path), field)
    with pytest.raises(ValueError, match="not the one STL computed"):
        checked_field("case", "map_field", "0" * 64, tmp_path)
    with pytest.raises(FileNotFoundError, match="make parity-fixtures CASES=other"):
        checked_field("other", "map_field", digest, tmp_path)


def test_a_written_file_reads_back(tmp_path: Path) -> None:
    """The file of one case, its manifest, its inputs, its parameters and its values; written
    twice, the same bytes; STL never imported."""
    first, second = tmp_path / "first", tmp_path / "second"
    for out in (first, second):
        assert make_reference.main(["--out", str(out), "scattering_l2_2d"]) == 0
    path = first / "scattering_l2_2d.npz"
    assert path.read_bytes() == (second / path.name).read_bytes()
    assert check_files(first)[1] == []
    assert (first / MANIFEST).read_text().endswith("  scattering_l2_2d.npz\n")
    assert not any(module.startswith("STL_main") for module in sys.modules)

    arrays = make_reference.read(path)
    parameters = make_reference.parameters_of(arrays)
    assert list(parameters["configs"]) == ["periodic", "open"]
    assert parameters["configs"]["open"]["runs"] == ["raw"]
    with np.load(FIXTURES / "scattering_l2_2d.npz", allow_pickle=False) as fixture:
        assert np.array_equal(stored_inputs(arrays, "open")["field"], fixture["open_field"])
    found = stored_values(arrays, "open")
    assert sorted(found) == [f"raw.{f}" for f in ("S1", "S2", "S3", "S4", "mean", "var")]
    # Normalised (M-NORM): the auto S2 divided by its own reference is 1; at the low-pass scale,
    # the last one, it has the orientation 0 alone (M-LOWPASS).
    s2 = found["raw.S2"][0, 0, 0]
    np.testing.assert_allclose(s2[:-1], 1.0, rtol=1e-12)
    np.testing.assert_allclose(s2[-1, 0], 1.0, rtol=1e-12)
    assert np.isnan(s2[-1, 1:]).all()


def test_a_synthesis_reference_is_written_to_its_own_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: Backend
) -> None:
    """A synthesis case (card W2), written when named, goes to ``synthesis/`` with a manifest of
    its own, and reads back: the target, the run of the PyTorch backend and what generated it.
    On a small case, 16 x 16 pixels and two iterations; the caller's defaults are restored. The
    run of JAX, which compiles for seconds, is left to the next test."""
    if backend.name != "torch":
        return  # test_the_synthesis_references_hold_a_run_of_every_backend
    packages = synthesis_reference.BACKENDS["torch"]
    monkeypatch.setattr(synthesis_reference, "BACKENDS", {"torch": packages})
    config = "stats_per_map_nc1_nb1"
    small = synthesis_reference.Case("2d", {"N": 16}, levels=2, target_seed=3, configs=(config,))
    monkeypatch.setitem(synthesis_reference.CASES, "synthesis_2d", small)
    monkeypatch.setattr(synthesis_reference, "MAX_ITER", 2)
    monkeypatch.setattr(_config, "_dtype", "float32")
    assert make_reference.main(["--out", str(tmp_path), "synthesis_2d"]) == 0
    assert _config._dtype == "float32"
    directory = tmp_path / "synthesis"
    assert check_files(directory, "tests/reference/synthesis/")[1] == []
    assert not (tmp_path / MANIFEST).exists()

    arrays = make_reference.read(directory / "synthesis_2d.npz")
    document = make_reference.parameters_of(arrays)
    generator = document["backends"]["torch"]
    assert (generator["dtype"], generator["device"]) == ("float64", "cpu")
    assert sorted(generator["versions"]) == ["array-api-compat", "numpy", "torch"]
    stored = document["configs"][config]
    assert (stored["entry"], stored["mean_field"], stored["max_iter"]) == ("stats", False, 2)
    assert stored["settings"]["weights"] == {"S3": 3.5, "S4": 12.25, "var": 0.0}
    assert synthesis_reference.stored_target(arrays, config).shape == (1, 1, 16, 16)
    values = synthesis_reference.stored_values(arrays, config, "torch")
    n_iter, n_evals = (int(n) for n in values["counts"])
    assert 1 <= n_iter <= 2 <= n_evals
    assert values["losses"].shape == (n_iter,)
    assert values["losses"].dtype == values["field"].dtype == np.float64
    assert values["field"].shape == (16, 16)  # one field of one channel, from statistics (OP-75)
    assert synthesis_reference.stored_values(arrays, config, "jax") == {}


def test_the_synthesis_references_hold_a_run_of_every_backend(
    monkeypatch: pytest.MonkeyPatch, backend: Backend
) -> None:
    """``BACKENDS`` names every backend of ESTEL: one without a stored run would leave
    ``tests/reference/test_synthesis.py`` red on it after every regeneration. On JAX, in the
    full tier, one call of ``arrays_of`` runs each configuration on both backends, in float64 on
    CPU, stores each run under its backend with the versions of its dependencies, and leaves the
    caller's backend; it refuses backends whose settings differ, which a file stores once. The
    syntheses are replaced: ``tests/reference/test_synthesis.py`` runs them."""
    assert tuple(synthesis_reference.BACKENDS) == _registry.BACKENDS
    if backend.name != "jax":
        return  # selecting JAX in float64 sets its 64-bit mode for the whole process
    settings = {"torch": {"lr": 1.0}, "jax": {"lr": 1.0}}

    def run(*_: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        name = _registry.get_backend()
        assert (_config._dtype, _registry.default_device()) == ("float64", "cpu")
        return {"losses": np.full(1, float(_registry.BACKENDS.index(name)))}, settings[name]

    monkeypatch.setattr(synthesis_reference, "_run", run)
    arrays = synthesis_reference.arrays_of("synthesis_healpix")
    assert _registry.get_backend() == "jax"
    document = make_reference.parameters_of(arrays)
    for name, optimizer in (("torch", {"torch"}), ("jax", {"jax", "jaxlib", "optax"})):
        versions = document["backends"][name]["versions"]
        assert set(versions) == {"array-api-compat", "numpy"} | optimizer
        for config in synthesis_reference.CONFIGS:
            values = synthesis_reference.stored_values(arrays, config, name)
            assert values["losses"].tolist() == [_registry.BACKENDS.index(name)]
            assert document["configs"][config]["settings"] == {"lr": 1.0}

    settings["jax"] = {"lr": 0.5}
    with pytest.raises(ValueError, match="Give the backends the same defaults"):
        synthesis_reference.arrays_of("synthesis_healpix")
    assert _registry.get_backend() == "jax"


def test_the_synthesis_targets_follow_their_parameters() -> None:
    """The targets of the synthesis references: three maps with ``mean_field``, as many as the
    synthesised fields without; the same seed gives the same maps, of different amplitudes."""
    p = synthesis_reference.parameters("synthesis_healpix", "maps_mean_field_nc2_nb2")
    maps = synthesis_reference.target(p)
    assert maps.shape == (3, 2, 768)
    np.testing.assert_array_equal(maps, synthesis_reference.target(p))
    spread = maps[:, 0].std(axis=-1)
    assert spread[0] < spread[1] < spread[2]
    per_map = synthesis_reference.parameters("synthesis_2d", "maps_per_map_nc1_nb2")
    assert synthesis_reference.target(per_map).shape == (2, 1, 32, 32)


def test_the_synthesis_directory_is_that_of_its_counter() -> None:
    """The directory ``make_reference`` writes the synthesis references to, and their tests read,
    is the one ``version_impact.COUNTERS`` gives ``SYNTHESIS_REFERENCE``."""
    written = f"{DIRECTORY}{synthesis_reference.SUBDIRECTORY}/"
    assert written == COUNTERS["SYNTHESIS_REFERENCE"] == make_reference.SYNTHESIS_DIRECTORY


def _file(arrays: dict[str, NDArray[Any]], configs: dict[str, Any]) -> dict[str, NDArray[Any]]:
    text = json.dumps({"configs": configs})
    return {**arrays, "parameters": np.frombuffer(text.encode(), dtype=np.uint8)}


def test_a_configuration_reads_what_it_shares() -> None:
    """A configuration that shares the inputs and some values of another, under ``"shares"``,
    reads them from that other configuration, and its own values from its own arrays."""
    s3 = np.array([[1.0 + 2.0j, np.nan], [3.0, 4.0]])
    arrays = {
        **pack("a_st.raw.S3", s3),
        **pack("a_st.raw.S1", np.ones(2)),
        **pack("a_none.raw.S1", np.zeros(2)),
        "a_st.input.field": np.arange(3.0),
    }
    shares = {"config": "a_st", "inputs": True, "values": ["raw.S3"]}
    stored = _file(arrays, {"a_st": {}, "a_none": {"shares": shares}})
    values = stored_values(stored, "a_none")
    assert sorted(values) == ["raw.S1", "raw.S3"]
    np.testing.assert_array_equal(values["raw.S1"], np.zeros(2))
    np.testing.assert_array_equal(values["raw.S3"], s3)
    np.testing.assert_array_equal(stored_inputs(stored, "a_none")["field"], np.arange(3.0))


def test_pack_keeps_the_nan_positions() -> None:
    grid = np.full((2, 3, 4), np.nan, dtype=np.complex128)
    grid[0, 1] = np.arange(4) + 1j
    grid[1, 2, 3] = -2.0
    packed = pack("x", grid)
    assert packed["x"].size == 5
    restored = unpack(packed, "x")
    assert restored.dtype == grid.dtype
    np.testing.assert_array_equal(restored, grid)
