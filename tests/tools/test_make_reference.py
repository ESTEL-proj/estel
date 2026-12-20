"""tools/make_reference.py rebuilds the inputs of the STL parity cases bit for bit, and writes
reference files that read back (reference, §5.1 to §5.3; task T8.1)."""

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
from check_reference_manifest import MANIFEST, check_files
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
