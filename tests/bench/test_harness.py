"""Smoke test of the benchmark harness (task T2.11, issue #89, decision 7; reference, §6.3).

The benchmark itself runs outside CI (``make bench``, ``bench/README.md``). These tests run its
harness on a tiny case, in this process, so that it cannot rot: the seeded inputs, the two
measured calls, the peak memory, the checks against STL, main and the oracle, and the results
file. The real cases, the measured processes and the container never run here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from bench.__main__ import (
    GRADIENT_COMPARED,
    GRADIENT_IMPOSSIBLE,
    BenchError,
    check_against_main,
    check_against_oracle,
    check_against_stl,
    check_synthesis,
    comparison_ratios,
    comparison_verdict,
    export_main,
    format_comparison,
    format_compile,
    format_main_differences,
    format_oracle_differences,
    format_synthesis,
    format_table,
    main,
    main_summary,
    results_path,
    stl_gradient_notes,
    stored_stl,
    unchecked_cases,
)
from bench._cases import (
    FAMILIES,
    TURBULENCE_FILE,
    Case,
    input_mask,
    load_cases,
    read_inputs,
    write_inputs,
)
from bench._oracle import Oracle, oracle_statistics
from bench._thresholds import Significant, load_thresholds
from bench.gpu_timings import QUICK, rows
from bench.worker import first_call_overhead, measure

from estel import _config
from estel.backend._registry import current_backend

# 32 x 32 pixels, J = 2: the smallest data that runs the whole loop, with a mask and borders.
TINY = Case(
    name="tiny", shape=(32, 32), channels=1, J=2, L=4, pbc=False, seed=1, target_seed=2,
    mask_seed=3, mask_holes=(6, 3),
)  # fmt: skip


def test_cases_file_holds_the_cases_of_step_1() -> None:
    settings, cases = load_cases()
    assert (settings.dtype, settings.device) == ("float32", "cpu")
    assert (settings.warmup, settings.repeats) == (1, 5)
    step_1 = [
        "2d-default-256",
        "healpix-masked-64",
        "planar-cross",
        "planar-masked",
        "planar-open",
        "planar-periodic",
        "tensor-prod-2d1d-64",
    ]
    assert set(step_1) <= set(cases)
    # The rows of bench/gpu_timings.py stay those seven cases, then its three larger ones.
    assert sorted(row.key for row in rows(cases, quick=False) if row.covered) == step_1
    assert sorted(QUICK) == step_1
    space_time = cases["tensor-prod-2d1d-64"]  # T3.5: ESTEL only, one J, L and pbc per block
    assert space_time.tensor_prod
    assert space_time.blocks == ("2D", "1D")
    assert (space_time.shape, space_time.J, space_time.L) == ((64, 64, 32), (4, 3), (4, 2))
    assert input_mask(space_time) is None
    masked = cases["planar-masked"]
    assert not masked.pbc
    assert len(set(masked.mask_holes)) >= 3  # a few holes of different sizes
    mask = input_mask(masked)
    assert mask is not None
    assert mask.sum() == sum(side**2 for side in masked.mask_holes)  # no overlap
    assert 0.08 < mask.mean() < 0.12  # about 10 % of missing pixels
    assert input_mask(cases["planar-periodic"]) is None
    # planar-open is planar-masked without its missing pixels (T2.14, issue #92).
    opened = cases["planar-open"]
    assert (opened.shape, opened.J, opened.pbc) == (masked.shape, masked.J, masked.pbc)
    assert (opened.seed, opened.target_seed) == (masked.seed, masked.target_seed)
    assert input_mask(opened) is None
    # T5.7 (issue #168, decision 2): a HEALPix full sky at nside 64, J = 5, ESTEL only, with
    # about 10 % of missing pixels in discs.
    sky = cases["healpix-masked-64"]
    assert sky.healpix
    assert sky.estel_only
    assert not sky.tensor_prod
    assert (sky.shape, sky.depth, sky.J, sky.L, sky.channels) == ((49152,), 6, 5, 4, 1)
    # P2B-04: the default path of STOperator, non-periodic, checked against STL.
    default = cases["2d-default-256"]
    assert (default.shape, default.J, default.L, default.pbc) == ((256, 256), 6, 4, False)
    assert input_mask(default) is None
    assert [name for name in step_1 if cases[name].defaults] == ["2d-default-256"]
    two_d = ("planar-cross", "planar-masked", "planar-open", "planar-periodic", "2d-default-256")
    assert not any(cases[name].estel_only for name in two_d)


def test_cases_file_holds_the_cases_of_step_2() -> None:
    """LF62, task 2: each geometry at a small and a medium size, on the default path, the data of
    the STOC deliverable at reduced sizes, and two syntheses; the J and L of every case are the
    defaults of its geometry (maths.md M-DEF, M-DEF-1D, M-DEF-HEALPIX, M-DEF-TENSORPROD)."""
    cases = load_cases()[1]
    sizes = {
        "1d-default-1024": (1024,),
        "1d-default-4096": (4096,),
        "2d-default-256": (256, 256),
        "2d-default-512": (512, 512),
        "healpix-default-32": (12288,),
        "healpix-default-64": (49152,),
        "tensor-prod-2d1d-default-32": (32, 32, 16),
        "tensor-prod-2d1d-default-64": (64, 64, 32),
        "tensor-prod-2d1d-masked-64": (64, 64, 32),
        "tensor-prod-2d1d1d-default-16": (16, 16, 8, 8),
        "2d-synthesis-64": (64, 64),
        "2d-synthesis-256": (256, 256),
    }
    for name, shape in sizes.items():
        case = cases[name]
        assert (case.shape, case.defaults, case.channels) == (shape, True, 1)
        assert case.spectrum == name.startswith(("1d-", "2d-"))
        if case.healpix:
            assert (case.depth - 1, 4) == (case.J, case.L)
            continue
        spatial = [shape[:2], *((n,) for n in shape[2:])] if case.blocks else [shape]
        scales = case.J if isinstance(case.J, tuple) else (case.J,)
        assert scales == tuple(int(np.log2(min(block))) - 2 for block in spatial)
        # The 1D blocks of a tensor product have two orientations, 1D data one.
        assert ((4, 2, 2)[: len(spatial)] if case.blocks else 1 if case.one_d else 4) == case.L
    assert [name for name, case in cases.items() if case.source] == ["2d-synthesis-64"]
    # LF8, task 4: the same case with and without a mask, whose holes are constant in time.
    masked, whole = cases["tensor-prod-2d1d-masked-64"], cases["tensor-prod-2d1d-default-64"]
    changed = {"name": whole.name, "mask_seed": None, "mask_holes": ()}
    assert Case(**{**asdict(masked), **changed}) == whole
    mask = input_mask(masked)
    assert mask is not None
    assert (mask == mask[:, :, :1]).all()
    assert mask[:, :, 0].sum() == sum(side**2 for side in masked.mask_holes)
    synthesis = {name: case.synthesis_iterations for name, case in cases.items()}
    assert {name for name, n in synthesis.items() if n} == {"2d-synthesis-64", "2d-synthesis-256"}


def test_harness_measures_and_checks_a_tiny_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_config, "_dtype", "float32")  # the dtype of the benchmark cases
    path = tmp_path / "tiny.npz"
    digest = write_inputs(TINY, "float32", path)
    inputs = read_inputs(path)
    assert (inputs.case, inputs.digest) == (TINY, digest)
    assert inputs.field.shape == (1, 1, 32, 32)
    assert inputs.field.dtype == np.float32
    # Seeded: written again, the inputs are the same.
    assert write_inputs(TINY, "float32", tmp_path / "again.npz") == digest

    measurements, arrays = measure("estel", inputs, warmup=1, repeats=2)
    assert len(measurements["forward_runs"]) == len(measurements["gradient_runs"]) == 2
    assert measurements["forward_first_seconds"] > 0 < measurements["gradient_first_seconds"]
    assert measurements["first_apply_seconds"] > 0
    assert measurements["forward_seconds"] > 0 < measurements["gradient_seconds"]
    assert measurements["peak_rss_bytes"] >= measurements["baseline_rss_bytes"] > 2**20
    assert measurements["coefficients"] == arrays["vector"].size > 0
    assert measurements["loss"] > 0
    assert arrays["gradient"].shape == inputs.field.shape
    assert not arrays["gradient"][..., inputs.mask].any()  # missing pixels are not read

    # The check against STL, with these results in the place of STL's.
    check = check_against_stl("tiny", arrays, arrays, "float32")
    assert check["gradient_relative_error"] == 0
    assert check["stl_gradient_not_finite"] == 0
    wrong = {**arrays, "S3": arrays["S3"] * (1 + 1e-3)}
    with pytest.raises(BenchError, match="ESTEL's S3 differs from STL's"):
        check_against_stl("tiny", wrong, arrays, "float32")
    # With BENCH_CHECK=oracle the oracle checks the values: STL's are recorded, not enforced.
    recorded_stl = check_against_stl("tiny", wrong, arrays, "float32", enforce=False)
    assert (recorded_stl["enforced"], recorded_stl["beyond_tolerance"]) == (False, ["S3"])

    # The check against main (transfer document, Part II, §15.2, T2.12), with these results in the
    # place of main's: the statistics within the parity tolerance, the gradient within 1e-4.
    close = {**arrays, "gradient": arrays["gradient"] * (1 + 5e-5)}
    against_main = check_against_main("tiny", close, arrays, "float32")
    assert against_main["statistics_relative_difference"]["S4"] == 0
    assert 4e-5 < against_main["gradient_relative_difference"] < 6e-5
    assert "| tiny | 0.0e+00 |" in format_main_differences(
        [{"case": "tiny", "check_main": against_main}]
    )
    with pytest.raises(BenchError, match="S3 differs from that of main"):
        check_against_main("tiny", wrong, arrays, "float32")
    far = {**arrays, "gradient": arrays["gradient"] * (1 + 1e-3)}
    with pytest.raises(BenchError, match="gradient of the loss differs from that of main"):
        check_against_main("tiny", far, arrays, "float32")
    # With BENCH_CHECK=oracle the oracle checks the values: the differences with main are
    # recorded, and what lies beyond the tolerances is named, without failing.
    recorded = check_against_main("tiny", {**wrong, "gradient": far["gradient"]}, arrays,
                                  "float32", enforce=False)  # fmt: skip
    assert (recorded["enforced"], recorded["beyond_tolerance"]) == (False, ["S3", "gradient"])
    assert "not enforced" in main_summary("Main", [{"case": "tiny", "check_main": recorded}],
                                          "float32", "main")  # fmt: skip

    # The check against the oracle (BENCH_CHECK=oracle), as the reference tests compare: the
    # statistics without normalisation divided by the oracle's reference, within the float32
    # tolerances of tests/tolerances.toml; the vector is not compared without normalisation.
    oracle = oracle_statistics(TINY, inputs)
    against_oracle = check_against_oracle(TINY, arrays, oracle, "float32")
    assert sorted(against_oracle["tolerance_used"]) == sorted(FAMILIES)
    assert 0 < max(against_oracle["tolerance_used"].values()) < 1
    assert against_oracle["oracle_seconds"] > 0
    assert "| tiny | " in format_oracle_differences(
        [{"case": "tiny", "check_oracle": against_oracle}]
    )
    with pytest.raises(BenchError, match="ESTEL's S3 differs from the oracle's"):
        check_against_oracle(TINY, wrong, oracle, "float32")

    # The table and the results file, which is never overwritten.
    run = {"case": "tiny", "environment": "native", "library": "estel", **measurements}
    assert "| tiny | native      | estel   |" in format_table([run])
    assert "| estel (main) |" in format_table([{**run, "tree": "main"}])
    first = results_path(tmp_path, "2026-11-17", "machine")
    first.write_text(json.dumps(run))
    assert first.name == "2026-11-17-machine.json"
    assert results_path(tmp_path, "2026-11-17", "machine").name == "2026-11-17-machine-2.json"


def test_harness_measures_tiny_tensor_prod_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tensor-product case (task T3.2): ``[2D, 1D]``, 8 x 8 x 8, J = (1, 1), measured on
    ESTEL only, its seeded inputs read back with their blocks."""
    monkeypatch.setattr(_config, "_dtype", "float32")
    case = Case(
        name="tiny-tensor-prod", shape=(8, 8, 8), channels=1, J=(1, 1), L=(4, 2), pbc=(True, True),
        seed=1, target_seed=2, blocks=("2D", "1D"),
    )  # fmt: skip
    path = tmp_path / "tiny-tensor-prod.npz"
    digest = write_inputs(case, "float32", path)
    inputs = read_inputs(path)
    assert (inputs.case, inputs.digest) == (case, digest)
    assert inputs.field.shape == (1, 1, 8, 8, 8)
    measurements, arrays = measure("estel", inputs, warmup=1, repeats=1)
    # Both measured; on a field this small their order is noise, so it is not compared.
    assert measurements["forward_seconds"] > 0
    assert measurements["gradient_seconds"] > 0
    assert arrays["gradient"].shape == inputs.field.shape
    # J = (1, 1) and the low-pass filter of each block: two scales per axis (M-LOWPASS).
    assert arrays["S4"].shape[3:] == (2, 2, 2, 2, 2, 2, 4, 2, 4, 2, 4, 2)
    check_against_oracle(case, arrays, oracle_statistics(case, inputs), "float32")


def test_harness_measures_a_tiny_healpix_sky(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A HEALPix case (task T5.7): a full sky at nside 4, J = 2, missing pixels in two discs, small
    enough to leave several pixels to S3 at each scale (maths.md M-COV, "The window"), measured on
    ESTEL only; its seeded inputs read back, the build timed apart."""
    monkeypatch.setattr(_config, "_dtype", "float32")
    case = Case(
        name="tiny-sky", shape=(192,), channels=1, J=2, L=4, pbc=True, seed=1, target_seed=2,
        mask_seed=3, mask_discs=(15.0, 10.0), geometry="healpix",
    )  # fmt: skip
    path = tmp_path / "tiny-sky.npz"
    digest = write_inputs(case, "float32", path)
    inputs = read_inputs(path)
    assert (inputs.case, inputs.digest) == (case, digest)
    assert inputs.field.shape == (1, 1, 192)
    assert inputs.mask is not None
    assert 0 < inputs.mask.sum() < 192 // 4
    measurements, arrays = measure("estel", inputs, warmup=1, repeats=1)
    assert measurements["build_seconds"] > 0
    assert 0 < measurements["build_peak_rss_bytes"] <= measurements["peak_rss_bytes"]
    assert arrays["gradient"].shape == inputs.field.shape
    assert not arrays["gradient"][..., inputs.mask].any()  # missing pixels are not read
    check_against_oracle(case, arrays, oracle_statistics(case, inputs), "float32")


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            Case(name="tiny-1d", shape=(64,), channels=1, J=3, L=2, pbc=False, seed=1,
                 target_seed=2, mask_seed=3, mask_holes=(5, 3), geometry="1D"),
            id="1d-masked",
        ),
        pytest.param(
            Case(name="tiny-1d", shape=(64,), channels=1, J=3, L=1, pbc=False, seed=1,
                 target_seed=2, geometry="1D", defaults=True, spectrum_method="pbc_mask"),
            id="1d",
        ),
        pytest.param(
            Case(name="tiny-sky", shape=(192,), channels=1, J=2, L=4, pbc=True, seed=1,
                 target_seed=2, geometry="healpix", defaults=True),
            id="healpix",
        ),
        pytest.param(
            Case(name="tiny-tensor-prod", shape=(8, 8, 8), channels=1, J=(1, 1), L=(4, 1),
                 pbc=(False, False), seed=1, target_seed=2, blocks=("2D", "1D"), defaults=True),
            id="tensor-prod",
        ),
        pytest.param(
            Case(name="tiny-tensor-prod", shape=(16, 16, 8), channels=1, J=(2, 1), L=(4, 1),
                 pbc=(False, False), seed=1, target_seed=2, blocks=("2D", "1D"), defaults=True,
                 mask_seed=3, mask_holes=(3,)),
            id="tensor-prod-masked",
        ),
    ],
)  # fmt: skip
def test_harness_measures_the_geometries_of_step_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: Case
) -> None:
    """LF62, task 2: 1D data, and the default path of every geometry but 2D: the statistics
    standardised and normalised by ESTEL, and their vector, against the oracle, with ``var`` and
    S2 without normalisation: with one channel, normalised, they are 1 whatever the field."""
    monkeypatch.setattr(_config, "_dtype", "float32")
    arrays = _measured(case, tmp_path)
    assert case.estel_only
    assert ("PS" in arrays) == case.spectrum
    mask = input_mask(case)
    assert mask is None or not arrays["gradient"][..., mask].any()  # not read
    oracle = _oracle(case, tmp_path)
    used = check_against_oracle(case, arrays, oracle, "float32")["tolerance_used"]
    if not case.defaults:
        assert sorted(used) == sorted(FAMILIES)
        return
    spectrum = ("PS", "PS_raw") if case.spectrum else ()  # 1D data (LF10)
    assert sorted(used) == sorted((*FAMILIES, "vector", "S2_raw", "var_raw", *spectrum))
    np.testing.assert_allclose(arrays["var"], 1.0, atol=1e-5)  # whatever the field
    wrong = {**arrays, "S2_raw": arrays["S2_raw"] / 4}  # a field divided by twice its deviation
    with pytest.raises(BenchError, match="ESTEL's S2_raw differs from the oracle's"):
        check_against_oracle(case, wrong, oracle, "float32")
    with pytest.raises(BenchError, match="S2_raw differs from that of main"):
        check_against_main(case.name, wrong, arrays, "float32")


def test_the_public_fields_are_the_turbulence_maps_of_the_references(tmp_path: Path) -> None:
    """``source = "turbulence"``: the stored maps, as they are."""
    plane = Case(
        name="maps", shape=(64, 64), channels=1, J=4, L=4, pbc=True, seed=1, target_seed=2,
        source="turbulence",
    )  # fmt: skip
    write_inputs(plane, "float64", tmp_path / "maps.npz")
    maps = read_inputs(tmp_path / "maps.npz")
    assert maps.field.shape == (1, 1, 64, 64)
    assert not np.array_equal(maps.field, maps.target_field)
    with np.load(TURBULENCE_FILE) as stored:
        np.testing.assert_array_equal(maps.field, stored["turbulence.input.field"])


def test_harness_measures_a_synthesis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A case with ``synthesis_iterations`` (LF62, task 2): its time per iteration and its losses,
    checked to descend and against main's first loss; skipped, with the reason, on a backend
    without L-BFGS."""
    monkeypatch.setattr(_config, "_dtype", "float32")
    case = Case(
        name="tiny-synthesis", shape=(32, 32), channels=1, J=3, L=4, pbc=True, seed=1,
        target_seed=2, defaults=True, spectrum_method="fft", synthesis_iterations=8,
    )  # fmt: skip
    path = tmp_path / "synthesis.npz"
    write_inputs(case, "float32", path)
    measurements, arrays = measure("estel", read_inputs(path), warmup=1, repeats=1)
    if "lbfgs" in getattr(current_backend(), "not_provided", frozenset()):  # JAX, until LF1
        assert "synthesis_losses" not in arrays
        assert "has no L-BFGS yet (LF1)" in format_synthesis(
            [{"case": "tiny", "library": "estel", **measurements}]
        )
        return
    iterations = measurements["synthesis_iterations"]
    assert 1 < iterations <= 8
    assert arrays["synthesis_losses"].shape == (iterations,)
    per_iteration = measurements["synthesis_seconds"] / iterations
    assert measurements["synthesis_seconds_per_iteration"] == pytest.approx(per_iteration)
    assert measurements["synthesis_peak_rss_bytes"] >= measurements["peak_rss_bytes"]
    run = {"case": "tiny", "library": "estel", **measurements}
    assert f"tiny, estel: {iterations} iterations" in format_synthesis([run])
    assert "tiny, estel: forward" in format_compile([run])

    check = check_synthesis("tiny", arrays, arrays)
    assert check["first_loss_relative_difference"] == check["final_loss_relative_difference"] == 0
    assert "main" in check_synthesis("tiny", arrays, None)  # nothing to compare with: said so
    losses = arrays["synthesis_losses"]
    with pytest.raises(BenchError, match="does not descend"):
        check_synthesis("tiny", {"synthesis_losses": losses[::-1]}, None)
    with pytest.raises(BenchError, match="does not descend"):
        check_synthesis("tiny", {"synthesis_losses": losses * np.nan}, None)
    other = {"synthesis_losses": losses * 1.01}
    with pytest.raises(BenchError, match="differs from that of main"):
        check_synthesis("tiny", other, arrays)
    assert check_synthesis("tiny", other, arrays, enforce=False)["enforced"] is False


def test_the_compile_time_is_the_first_call_minus_the_later_ones() -> None:
    assert first_call_overhead(5.0, [1.0, 2.0, 1.5]) == 3.5
    assert first_call_overhead(1.0, [2.0]) == 0.0
    assert first_call_overhead(None, [2.0]) is None


# The default path (P2B-04): non-periodic and without mask, so its spectrum is pbc_mask's.
TINY_DEFAULT = Case(
    name="tiny-default", shape=(32, 32), channels=1, J=2, L=4, pbc=False, seed=1, target_seed=2,
    defaults=True, spectrum_method="pbc_mask",
)  # fmt: skip


def _measured(case: Case, tmp_path: Path) -> dict[str, Any]:
    """The arrays of one ESTEL run of ``case``, in float32."""
    path = tmp_path / f"{case.name}-{case.seed}.npz"
    write_inputs(case, "float32", path)
    measurements, arrays = measure("estel", read_inputs(path), warmup=1, repeats=1)
    assert measurements["loss"] > 0
    return arrays


def _oracle(case: Case, tmp_path: Path) -> Oracle:
    """The oracle's values on the inputs of ``case`` that :func:`_measured` wrote."""
    return oracle_statistics(case, read_inputs(tmp_path / f"{case.name}-{case.seed}.npz"))


@pytest.mark.parametrize("not_finite", [0, 1, 1024], ids=["finite", "one-pixel", "every-pixel"])
def test_a_non_finite_stl_gradient_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, not_finite: int
) -> None:
    """Where STL's gradient has a non-finite value, as on the default path through its
    store_ref reference (P2B-11), the comparison of the gradient is marked impossible and the
    report names the case and the count; with a finite gradient it is compared, unreported.
    ESTEL's own gradient, non-finite, fails the check against the oracle, which has none."""
    monkeypatch.setattr(_config, "_dtype", "float32")
    case = Case(**{**asdict(TINY), "mask_seed": None, "mask_holes": ()})
    arrays = _measured(case, tmp_path)
    gradient = arrays["gradient"].copy()
    gradient.reshape(-1)[:not_finite] = np.nan
    stl = {**arrays, "gradient": gradient}
    oracle = _oracle(case, tmp_path)
    if not_finite:
        with pytest.raises(BenchError, match=f"is not finite at {not_finite} of 1024 pixels"):
            check_against_oracle(case, stl, oracle, "float32")
    else:
        check_against_oracle(case, stl, oracle, "float32")
    check = check_against_stl("tiny", arrays, stl, "float32")
    assert (check["stl_gradient_not_finite"], check["stl_gradient_pixels"]) == (not_finite, 1024)
    assert check["estel_gradient_not_finite"] == 0
    notes = stl_gradient_notes([{"case": "tiny", "check": check}, {"case": "tiny", "check": check}])
    if not_finite:
        assert check["gradient"] == GRADIENT_IMPOSSIBLE
        assert check["gradient_relative_error"] is None
        assert notes == [
            f"tiny: the comparison of the gradient with STL's is {GRADIENT_IMPOSSIBLE}: STL's "
            f"gradient is non-finite at {not_finite} of 1024 pixels, ESTEL's at 0."
        ]
    else:
        assert check["gradient"] == GRADIENT_COMPARED
        assert check["gradient_relative_error"] == 0
        assert notes == []


def test_harness_runs_the_default_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A case with ``defaults``: STOperator's defaults on 2D data, ``norm="self"``. With one
    channel the normalised spectrum is 1 at every bin (maths.md M-NORM), so the run records
    the spectrum without normalisation too, which is not. Against the oracle, the statistics
    normalised by ESTEL itself and their flat vector are compared as they are, ``PS_raw``
    divided by the oracle's reference."""
    monkeypatch.setattr(_config, "_dtype", "float32")
    arrays = _measured(TINY_DEFAULT, tmp_path)
    assert np.allclose(arrays["PS"], 1.0, atol=1e-5)
    assert arrays["PS_raw"].shape == arrays["PS"].shape
    assert not np.allclose(arrays["PS_raw"], 1.0, rtol=0.1)
    check = check_against_stl("tiny-default", arrays, arrays, "float32")
    assert check["gradient_relative_error"] == 0
    oracle = check_against_oracle(TINY_DEFAULT, arrays, _oracle(TINY_DEFAULT, tmp_path), "float32")
    assert sorted(oracle["tolerance_used"]) == sorted((*FAMILIES, "PS", "PS_raw", "vector"))


def test_the_spectrum_is_checked_on_its_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The spectrum of another field, a real output of the harness, fails the three checks,
    while the normalised spectrum of both fields is 1 at every bin: only ``PS_raw`` sees it."""
    monkeypatch.setattr(_config, "_dtype", "float32")
    arrays = _measured(TINY_DEFAULT, tmp_path)
    swapped = Case(**{**asdict(TINY_DEFAULT), "seed": 2, "target_seed": 1})
    other = _measured(swapped, tmp_path)
    np.testing.assert_allclose(other["PS"], arrays["PS"], atol=1e-5)
    wrong = {**arrays, "PS_raw": other["PS_raw"]}
    with pytest.raises(BenchError, match="ESTEL's PS_raw differs from STL's"):
        check_against_stl("tiny-default", wrong, arrays, "float32")
    with pytest.raises(BenchError, match="PS_raw differs from that of main"):
        check_against_main("tiny-default", wrong, arrays, "float32")
    with pytest.raises(BenchError, match="ESTEL's PS_raw differs from the oracle's"):
        check_against_oracle(TINY_DEFAULT, wrong, _oracle(TINY_DEFAULT, tmp_path), "float32")


@pytest.mark.parametrize("check", [check_against_stl, check_against_main], ids=["stl", "main"])
@pytest.mark.parametrize("missing", ["PS", "PS_raw"])
def test_a_run_without_the_spectrum_is_refused(check: Any, missing: str) -> None:
    """Two runs of which only one holds the spectrum did not compute the same case: refused
    before any value is compared."""
    arrays = {"var": np.ones((1, 1)), "PS": np.ones((1, 1, 1, 4)), "PS_raw": np.ones((1, 1, 1, 4))}
    without = {name: value for name, value in arrays.items() if name != missing}
    with pytest.raises(BenchError, match="one run holds the power spectrum"):
        check("tiny-default", without, arrays, "float32")


_SETTINGS = '[settings]\ndtype = "float32"\ndevice = "cpu"\nthreads = 1\nwarmup = 1\nrepeats = 1\n'
_PLANE = "[cases.c]\nshape = [32, 32]\nchannels = 1\nJ = 2\nL = 4\npbc = false\nseed = 1\n"


@pytest.mark.parametrize(
    ("case", "error"),
    [
        pytest.param(
            _PLANE + 'target_seed = 2\ndefaults = true\nspectrum_method = "pbc_mask"\n',
            None,
            id="valid",
        ),
        pytest.param(
            '[cases.c]\ngeometry = "healpix"\nshape = [192]\nchannels = 1\nJ = 2\nL = 4\n'
            'pbc = true\nseed = 1\ntarget_seed = 2\ndefaults = true\nspectrum_method = "fft"\n',
            "every other case names none",
            id="healpix-with-an-estimator",
        ),
        pytest.param(
            _PLANE + "target_seed = 2\ndefaults = true\n",
            "names the estimator of its power spectrum",
            id="no-estimator",
        ),
        pytest.param(
            _PLANE + 'target_seed = 2\ndefaults = true\nspectrum_method = "welch"\n',
            "names the estimator of its power spectrum",
            id="unknown-estimator",
        ),
        pytest.param(
            _PLANE + 'target_seed = 2\nspectrum_method = "pbc_mask"\n',
            "names the estimator of its power spectrum",
            id="estimator-without-defaults",
        ),
        pytest.param(
            _PLANE + 'target_seed = 2\nsource = "turbulence"\n',
            "gives the two turbulence maps",
            id="source-of-another-shape",
        ),
        pytest.param(
            _PLANE + 'target_seed = 2\nsource = "sst"\n', "leave it out for seeded", id="source"
        ),
        pytest.param(
            '[cases.c]\nblocks = ["1D", "2D"]\nshape = [8, 16, 16]\nchannels = 1\nJ = [1, 2]\n'
            "L = [2, 4]\npbc = [true, true]\nseed = 1\ntarget_seed = 2\nmask_seed = 3\n"
            "mask_holes = [3]\n",
            'put the "2D" block first',
            id="holes-of-a-1d-block",
        ),
        pytest.param(
            _PLANE + "target_seed = 2\nsynthesis_iterations = 5\n",
            "synthesis_iterations is the max_iter",
            id="synthesis-not-periodic",
        ),
        pytest.param(
            _PLANE + 'target_seed = 2\ngeometry = "1D"\n', "is a 1D field", id="1d-of-two-axes"
        ),
    ],
)
def test_the_default_path_is_checked_when_the_cases_load(
    tmp_path: Path, case: str, error: str | None
) -> None:
    path = tmp_path / "cases.toml"
    path.write_text(_SETTINGS + case)
    if error is None:
        assert load_cases(path)[1]["c"].spectrum_method == "pbc_mask"
        return
    with pytest.raises(ValueError, match=error):
        load_cases(path)


def test_an_estimator_other_than_the_cases_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A change of the automatic choice of the estimator cannot change silently what the case
    times: the run stops, naming both estimators."""
    monkeypatch.setattr(_config, "_dtype", "float32")
    case = Case(**{**asdict(TINY_DEFAULT), "spectrum_method": "fft"})
    path = tmp_path / "fft.npz"
    write_inputs(case, "float32", path)
    with pytest.raises(ValueError, match=r"chose the estimator 'pbc_mask' .* not 'fft'"):
        measure("estel", read_inputs(path), warmup=1, repeats=1)


def test_earlier_cases_keep_their_digest(tmp_path: Path) -> None:
    """The fields added to the cases with T3.2, T5.7, P2B-04 and LF62 stay out of the description
    of the cases that do not use them, so the inputs of the earlier results keep their digest; and
    the holes of ``planar-masked`` are those drawn before the 1D cases (integers, the same on
    every platform)."""
    holes = input_mask(load_cases()[1]["planar-masked"])
    assert holes is not None
    assert hashlib.sha256(holes.tobytes()).hexdigest().startswith("468ca1ed7f90a7ae")
    digest = write_inputs(TINY, "float32", tmp_path / "tiny.npz")
    description = str(np.load(tmp_path / "tiny.npz")["description"])
    found = set(json.loads(description)["case"])
    later = {"blocks", "geometry", "mask_discs", "defaults", "source", "synthesis_iterations"}
    assert not later & found
    assert read_inputs(tmp_path / "tiny.npz").digest == digest


def test_main_is_exported_without_a_checkout(tmp_path: Path) -> None:
    """The ESTEL the native run is compared with is the ``src`` of a commit, exported once:
    here that of HEAD, in the place of ``origin/main``."""
    source, commit = export_main("HEAD", tmp_path)
    assert source == tmp_path / f"main-{commit[:12]}" / "src"
    assert (source / "estel" / "__init__.py").is_file()
    assert export_main("HEAD", tmp_path) == (source, commit)  # exported once
    with pytest.raises(BenchError, match="git fetch origin"):
        export_main("no-such-ref", tmp_path)


def test_stl_statistics_are_used_when_stored(tmp_path: Path) -> None:
    """STL's statistics of a container run are read for inputs with the same digest only, and
    their absence is no error (decision of the maintainer, 2 December 2026)."""
    digest = write_inputs(TINY, "float32", tmp_path / "tiny.npz")
    assert stored_stl(tmp_path, TINY, digest) is None
    stored = tmp_path / "container-stl-tiny"
    np.savez(stored.with_suffix(".npz"), S1=np.ones(3))
    stored.with_suffix(".json").write_text(json.dumps({"inputs_sha256": digest}))
    found = stored_stl(tmp_path, TINY, digest)
    assert found is not None
    np.testing.assert_array_equal(found["S1"], np.ones(3))
    assert stored_stl(tmp_path, TINY, "another digest") is None


_TENSOR_PROD = (
    '[cases.c]\nblocks = ["2D", "1D"]\nshape = [8, 8, 8]\nchannels = 1\nJ = [1, 1]\n'
    "L = [4, 2]\npbc = [true, true]\nseed = 1\ntarget_seed = 2\n"
)


@pytest.mark.parametrize(
    ("case", "environments"),
    [
        pytest.param(_PLANE + "target_seed = 2\n", ["native"], id="2d-native"),
        pytest.param(_TENSOR_PROD, ["container", "native"], id="estel-only-container-native"),
    ],
)
def test_a_run_that_nothing_checks_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str, environments: list[str]
) -> None:
    """The native run, the default, is checked against main or the oracle: without a commit to
    compare with (``--main ""``) and without BENCH_CHECK=oracle, it is refused before anything
    is measured, and neither Docker nor STL's statistics are asked for. The container checks a
    2D case through STL, never a case measured on ESTEL only (BENCH_ENV="container native")."""
    cases = tmp_path / "cases.toml"
    cases.write_text(_SETTINGS + case)
    arguments = ["--cases-file", str(cases), "--results", str(tmp_path), "--main", ""]
    assert main([*arguments, *(f"--env={env}" for env in environments)]) == 1
    error = capsys.readouterr().err
    assert "Nothing would check the native run of c: --main is empty" in error
    assert "BENCH_CHECK=oracle" in error
    assert 'for a 2D case, add the container (BENCH_ENV="container native")' in error
    assert not (tmp_path / ".work" / "c.npz").exists()
    loaded = load_cases(cases)[1]["c"]
    assert unchecked_cases([loaded], environments, None, "oracle") == []
    on_container = [] if not loaded.estel_only else ["c"]
    assert unchecked_cases([loaded], ["container", "native"], None, "main") == on_container
    # A commit that can run the case (here one with STOperatorTensorProd) checks it.
    source = tmp_path / "src"
    (source / "estel").mkdir(parents=True)
    (source / "estel" / "__init__.py").write_text("STOperatorTensorProd")
    assert unchecked_cases([loaded], ["native"], source, "main") == []


def test_comparison_of_two_commits_gives_the_ratios_of_each_round() -> None:
    """The comparison mode (issue #91, decision 1): per round the ratios B / A, their median
    and range, and what the criterion reads in them."""

    def run(forward: float, gradient: float, peak: int) -> dict[str, float]:
        return {
            "build_seconds": 1.0,
            "build_peak_rss_bytes": 150,
            "forward_seconds": forward,
            "gradient_seconds": gradient,
            "peak_rss_bytes": peak,
            "baseline_rss_bytes": 100,
        }

    rounds = [
        (run(1.0, 2.0, 300), run(0.8, 2.2, 200)),
        (run(1.0, 2.0, 300), run(0.9, 1.9, 250)),
        (run(2.0, 2.0, 300), run(1.0, 2.0, 300)),
    ]
    ratios = comparison_ratios(rounds)
    assert ratios["forward"]["ratios"] == pytest.approx([0.8, 0.9, 0.5])
    assert ratios["forward"]["median"] == pytest.approx(0.8)
    assert (ratios["gradient"]["min"], ratios["gradient"]["max"]) == pytest.approx((0.95, 1.1))
    assert ratios["memory"]["ratios"] == pytest.approx([0.5, 0.75, 1.0])  # peak - baseline
    assert ratios["peak"]["median"] == pytest.approx(250 / 300)
    twice = Significant(time=2.0, memory=2.0)
    verdict = comparison_verdict({"tiny": ratios}, twice)
    assert verdict == {
        "below_1_in_every_round": ["tiny: forward"],
        "above_1.05_in_a_round": ["tiny: gradient"],
        "significant_gain": [],
    }
    # On the median (0.5 of 0.4, 0.5 and 0.9), at the factor included; each measure its factor.
    halved = [(run(1.0, 2.0, 300), run(b, 1.1, 200)) for b in (0.4, 0.9, 0.5)]
    found = comparison_verdict({"tiny": comparison_ratios(halved)}, twice)
    assert found["significant_gain"] == ["tiny: forward", "tiny: memory"]
    found = comparison_verdict({"tiny": comparison_ratios(halved)}, Significant(3.0, 2.0))
    assert found["significant_gain"] == ["tiny: memory"]
    # A case with a synthesis has its ratio too, and the others none.
    timed = {"synthesis": "measured", "synthesis_seconds_per_evaluation": 1.0}
    slower = {**timed, "synthesis_seconds_per_evaluation": 2.0}
    synthesis = comparison_ratios([({**a, **timed}, {**b, **slower}) for a, b in rounds])
    assert synthesis["synthesis"]["median"] == 2.0
    assert "synthesis" not in ratios
    both = {"tiny": ratios, "syn": synthesis}
    assert "syn: synthesis" in comparison_verdict(both, twice)["above_1.05_in_a_round"]
    assert "| 2.000 (2.000 to 2.000) " in format_comparison(both)
    faster = comparison_ratios([({**a, **slower}, {**a, **timed}) for a, _ in rounds])
    found = comparison_verdict({"syn": faster}, Significant(time=2.0, memory=3.0))
    assert found["significant_gain"] == ["syn: synthesis"]
    assert ratios["build"]["median"] == ratios["build_peak"]["median"] == 1
    assert "| 0.800 (0.500 to 0.900) | 1.000 (0.950 to 1.100) |" in format_comparison(
        {"tiny": ratios}
    )


def test_the_thresholds_file_is_well_formed() -> None:
    """``bench/thresholds.toml`` (LF62, question 2) loads; its values are the maintainers'."""
    load_thresholds()


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(None, id="missing"),
        pytest.param("[significant\n", id="not-toml"),
        pytest.param("[significant]\ntime = 2.0\n", id="one-factor"),
        pytest.param("[significant]\ntime = 2.0\nmemory = 0.5\n", id="below-1"),
        pytest.param("[significant]\ntime = inf\nmemory = 2.0\n", id="infinite"),
        pytest.param("[significant]\ntime = 2.0\nmemory = 2.0\nbuild = 2.0\n", id="one-more"),
    ],
)
def test_a_wrong_thresholds_file_is_refused(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "thresholds.toml"
    if content is not None:
        path.write_text(content)
    with pytest.raises(ValueError, match=r"one table, \[significant\], with \['memory', 'time'\]"):
        load_thresholds(path)
