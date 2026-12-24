"""The benchmark of step 1: `make bench` (reference, §6.3; task T2.11, issue #89).

    python -m bench [--case NAME] [--env native|container] [--check main|oracle]
                    [--backend torch|jax]

Runs the cases of ``bench/cases.toml``, each in a process of its own (``bench/worker.py``), in
the environment ``native`` by default: ESTEL on this machine, where the ESTEL of ``main`` is
measured too, just before. ``--env container`` (opt-in) runs the parity container with ESTEL
installed, where STL and ESTEL are measured side by side. The native run is checked against the
statistics and the gradient of ``main``; with ``--check oracle``, for a change that alters
values, every ESTEL run of the working tree is checked instead against the oracle
``estel._spec`` on the same inputs, within ``[rounding.<dtype>]`` of ``tests/tolerances.toml``
(``bench/_oracle.py``), its gradient finite, and its differences with ``main`` (and STL) are
recorded, not enforced. Every ESTEL run is compared with STL's statistics too when they exist
for the same inputs (a container run stores them), with the parity tolerances of transfer document,
Part II, §14.3. The benchmark fails when a check fails, or when nothing would check a run. Prints a
table and writes ``bench/results/<date>-<machine>.json``. Outside CI: see ``bench/README.md``.

    python -m bench --compare A B [--rounds 5] [--case NAME] [--check main|oracle]
                    [--backend torch|jax]

compares two commits natively (task T2.13, issue #91, decision 1): in each round, A then B, or
B then A in the odd rounds, each in a fresh process; per round, the ratios B / A of the times
and of the memory; the median ratio and its range over the rounds. With A = B it gives the
noise floor of the comparison on this machine. The measures whose median ratio reaches a
factor of ``bench/thresholds.toml`` are named as significant gains.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import re
import statistics
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from tests.parity._compare import assert_parity

from bench._cases import (
    CASES_FILE,
    FAMILIES,
    Case,
    Settings,
    load_cases,
    read_inputs,
    write_inputs,
)
from bench._oracle import Oracle, as_compared, compare, oracle_statistics
from bench._thresholds import Significant, load_thresholds
from bench.worker import _cpu_model, _power

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "bench" / "results"
ENVIRONMENTS = ("container", "native")
DEFAULT_ENVIRONMENT = "native"
# What the runs of the working tree are checked against (decision of the maintainer, 2 December
# 2026): main when the change alters no value, the default; otherwise the oracle, and the
# differences with main are recorded, not enforced.
CHECKS = ("main", "oracle")
CONTAINER_PLATFORM = "linux/amd64"
CONTAINER_PYTHON = "/opt/venv/master/bin/python"
# A measured process that runs longer is stopped: the maintainer resizes a case on which STL
# takes more than about 30 minutes (issue #89, decision 8).
TIMEOUT_SECONDS = 45 * 60
# The gradient of the loss against that of ``main``: max |g - g_main| <= this x max |g_main|
# (transfer document, Part II, §15.2, T2.12 to T2.15; issue #90, decision 2). Until the 2D syntheses
# exist (T6.1), this comparison is what validates the gradients of an optimisation.
MAIN_GRADIENT_RTOL = 1e-4
# The loss after the first iteration of a synthesis against that of ``main`` (LF62, task 2):
# |l - l_main| <= this x l_main. One iteration is a few evaluations of the loss, whose rounding
# differences stay small; the later iterations of two builds drift apart, as any two L-BFGS
# trajectories do, so the final loss is recorded, not enforced.
SYNTHESIS_FIRST_LOSS_RTOL = 1e-3
MAIN_REF = "origin/main"
SCHEMA = 6  # 2: the runs of ``main`` (``tree``) and the check against them (``check_main``);
# 3: the time of the first call of each measure; the comparisons of two commits (``comparison``);
# 4: the check against STL says how its gradient was compared (``gradient``) and counts the
# non-finite values of both gradients (P2B-11); the spectrum of the default path (P2B-04);
# 5: native by default; the check against STL only where its statistics exist (``check`` says
# why not otherwise); the check asked (``check_mode``) and that against the oracle
# (``check_oracle``); the checks against STL and main say whether they were ``enforced`` (not
# with ``check_mode`` oracle) and which arrays lay beyond their tolerances (``beyond_tolerance``);
# 6 (LF62): the compile times (``forward_compile_seconds``, ``gradient_compile_seconds``); the
# synthesis of a case with ``synthesis_iterations`` (``synthesis_*``) and its check
# (``check_synthesis``); the cases may hold ``source`` and ``synthesis_iterations``;
# a comparison names its significant gains (``verdict.significant_gain``) and the factors of
# ``bench/thresholds.toml`` it read (``significant``)
NO_STL = (
    "not compared with STL: no STL statistics for these inputs in bench/results/.work/ (make "
    "bench BENCH_ENV=container stores them; it needs Docker and make parity-image)"
)
GRADIENT_COMPARED = (
    "compared with STL's, recorded, not enforced (transfer document, Part II, §14.3)"
)
GRADIENT_IMPOSSIBLE = "impossible (STL's gradient non-finite)"
# How the check against STL compared the gradient (``gradient``): STL's gradient finite at every
# pixel, or not, as through its store_ref reference on the default path (P2B-11).
COMPARE_ROUNDS = 5
# What a comparison measures: the name of its ratio, and the value in a run.
COMPARE_MEASURES = ("build", "forward", "gradient", "memory", "build_peak", "peak")
# The measures the criterion reads (issue #91, decision 1): the times of the forward pass and of
# the gradient, and the memory of the computation. The build is measured and printed, not read
# here: on 2D cases it takes milliseconds, and its ratios are noise (issue #168, decision 3).
# The time per evaluation of a synthesis is read too, on the cases that measure one (LF62).
VERDICT_MEASURES = ("forward", "gradient", "memory")
# A change is kept when a time ratio is below 1 in every round on at least one case and above
# this in no round on any case (issue #91, decision 1).
COMPARE_LOSS = 1.05


class BenchError(RuntimeError):
    """The benchmark cannot run or its results are wrong; the message says what to do."""


# ---------------------------------------------------------------------- correctness


def compared_families(
    case: str, actual: dict[str, NDArray[Any]], expected: dict[str, NDArray[Any]]
) -> tuple[str, ...]:
    """The families the checks compare: those of the scattering and, when the case computes
    the power spectrum (its default path, P2B-04), ``"PS"`` as normalised and ``"PS_raw"``,
    the spectrum without normalisation: with one channel ``"PS"`` is 1 at every bin (maths.md
    M-NORM), so ``"PS_raw"`` is what checks its values; ``"var_raw"`` and ``"S2_raw"`` do the
    same for ``var`` and S2 on the default path of ESTEL-only cases (``Case.raw_families``). Raises
    ``BenchError`` when only one side holds them."""
    spectrum = ("PS", "PS_raw", "var_raw", "S2_raw")
    if any((name in actual) != (name in expected) for name in spectrum):
        raise BenchError(
            f"case {case!r}: one run holds the power spectrum, or the statistics without "
            "normalisation, and the other does not, so they "
            "did not compute the same case: run both with the same bench/ (cases.toml and "
            "the harness)."
        )
    return FAMILIES + tuple(name for name in spectrum if name in expected)


def check_against_stl(
    case: str,
    actual: dict[str, NDArray[Any]],
    expected: dict[str, NDArray[Any]],
    dtype: str,
    enforce: bool = True,
) -> dict[str, Any]:
    """Compare the results of an ESTEL run with STL's on the same inputs (reference, §6.3).

    The statistics must agree with the parity tolerances of transfer document, Part II, §14.3 for
    ``dtype``: every family in STL's full-grid shape and the flat vector, same shape, NaN at the
    same positions; ``mean`` takes the standard deviation of the data as its scale. Raises
    ``BenchError`` otherwise. The gradient of the loss is compared too, and the largest difference
    is returned, relative to the largest gradient of STL: transfer document, Part II, §14.3 sets no
    tolerance for it in float32, so it is recorded, not enforced. STL's operator is built with
    ``replace_nan_value=None``, so its gradient is finite with missing data too (maths.md OP-60).
    Where STL's gradient still has non-finite values (through the reference of ``store_ref`` on
    the default path, P2B-11), the comparison of the gradient is impossible: it is marked so
    (``gradient``, :data:`GRADIENT_IMPOSSIBLE`), with the number of such pixels, and the run
    reports it (:func:`stl_gradient_notes`); nothing is compared on the other pixels.

    Without ``enforce`` (``--check oracle``: a change that alters values differs from STL by
    design, and the oracle checks them) nothing is raised, and the arrays beyond the tolerances
    are recorded (``beyond_tolerance``).
    """
    scale = float(np.sqrt(np.max(expected["var"])))
    beyond: list[str] = []
    for name in (*compared_families(case, actual, expected), "vector"):
        try:
            assert_parity(
                actual[name], expected[name], dtype, scale=scale if name == "mean" else None
            )
        except AssertionError as error:
            if not enforce:
                beyond.append(name)
                continue
            raise BenchError(
                f"case {case!r}: ESTEL's {name} differs from STL's on the same inputs, so the "
                f"times of this run measure a wrong computation (reference, §6.3). {error}"
            ) from None
    stl_gradient = expected["gradient"]
    not_finite = int((~np.isfinite(stl_gradient)).sum())
    gradient_error = None
    if not_finite:
        gradient = GRADIENT_IMPOSSIBLE
    else:
        gradient = GRADIENT_COMPARED
        largest = float(np.abs(stl_gradient).max())
        difference = float(np.abs(actual["gradient"] - stl_gradient).max())
        gradient_error = difference / largest if largest > 0 else None
    return {
        "statistics": (
            f"equal to STL's within the {dtype} parity tolerances (transfer document, Part II, "
            "§14.3)"
            if enforce
            else "compared with STL's, recorded, not enforced: BENCH_CHECK=oracle checks the values"
        ),
        "enforced": enforce,
        "beyond_tolerance": beyond,
        "gradient": gradient,
        "gradient_relative_error": gradient_error,
        "stl_gradient_not_finite": not_finite,
        "stl_gradient_pixels": int(stl_gradient.size),
        "estel_gradient_not_finite": int((~np.isfinite(actual["gradient"])).sum()),
    }


def stl_gradient_notes(runs: list[dict[str, Any]]) -> list[str]:
    """One line per case whose comparison of the gradient with STL's was impossible, naming the
    case, the number of pixels where STL's gradient is not finite, and where ESTEL's is not
    (P2B-11), the most of its runs."""
    found: dict[str, tuple[int, int, int]] = {}
    for run in runs:
        check = run.get("check")
        if isinstance(check, dict) and check.get("gradient") == GRADIENT_IMPOSSIBLE:
            counts = (
                check["stl_gradient_not_finite"],
                check["stl_gradient_pixels"],
                check["estel_gradient_not_finite"],
            )
            known = found.get(run["case"], counts)
            found[run["case"]] = (counts[0], counts[1], max(counts[2], known[2]))
    return [
        f"{case}: the comparison of the gradient with STL's is {GRADIENT_IMPOSSIBLE}: STL's "
        f"gradient is non-finite at {bad} of {pixels} pixels, ESTEL's at {estel}."
        for case, (bad, pixels, estel) in found.items()
    ]


def _relative_difference(actual: NDArray[Any], expected: NDArray[Any]) -> float | None:
    """The largest ``|actual - expected|`` over the finite values of ``expected``, relative to
    its largest modulus; None when the shapes differ, or ``expected`` has no finite value or is
    zero."""
    if actual.shape != expected.shape:
        return None
    finite = np.isfinite(expected)
    if not finite.any():
        return None
    largest = float(np.abs(expected[finite]).max())
    if largest == 0:
        return None
    return float(np.abs(actual[finite] - expected[finite]).max()) / largest


def check_against_main(
    case: str,
    actual: dict[str, NDArray[Any]],
    expected: dict[str, NDArray[Any]],
    dtype: str,
    gradient_rtol: float = MAIN_GRADIENT_RTOL,
    enforce: bool = True,
) -> dict[str, Any]:
    """Compare the results of an ESTEL run with those of the ESTEL of ``main`` on the same
    inputs (transfer document, Part II, §15.2, T2.12; issue #90, decision 2).

    The statistics must agree with the parity tolerances of transfer document, Part II, §14.3 for
    ``dtype``, as in :func:`check_against_stl`, and the gradient of the loss within
    ``gradient_rtol``: ``max |g - g_main| <= gradient_rtol x max |g_main|``, every value finite.
    Raises ``BenchError`` otherwise. Without ``enforce`` (``--check oracle``, where the oracle
    checks the values: a change that alters them differs from ``main`` by design; decision of the
    maintainer, 2 December 2026) nothing is raised, and what lies beyond the tolerances is
    recorded (``beyond_tolerance``). Returns the measured differences: for each family and for
    the gradient, the largest difference relative to the largest value of ``main``.
    """
    scale = float(np.sqrt(np.max(expected["var"])))
    families = compared_families(case, actual, expected)
    beyond: list[str] = []
    for name in (*families, "vector"):
        try:
            assert_parity(
                actual[name], expected[name], dtype, scale=scale if name == "mean" else None
            )
        except AssertionError as error:
            if not enforce:
                beyond.append(name)
                continue
            raise BenchError(
                f"case {case!r}: {name} differs from that of main on the same inputs beyond "
                f"the {dtype} parity tolerance, so this is not an optimisation of step 1 "
                f"(reference, §3.1, rule 8). Stop and comment on the task's issue with the case "
                f"and these numbers; a change that alters values on purpose is checked with "
                f"BENCH_CHECK=oracle. {error}"
            ) from None
    gradient, main_gradient = actual["gradient"], expected["gradient"]
    difference = _relative_difference(gradient, main_gradient)
    if (
        gradient.shape != main_gradient.shape
        or not np.isfinite(gradient).all()
        or not np.isfinite(main_gradient).all()
        or (difference is not None and difference > gradient_rtol)
    ):
        if enforce:
            raise BenchError(
                f"case {case!r}: the gradient of the loss differs from that of main: max |g - "
                f"g_main| = {difference} x max |g_main|, above {gradient_rtol:g}, or a value "
                f"is not finite ({int((~np.isfinite(gradient)).sum())} here, "
                f"{int((~np.isfinite(main_gradient)).sum())} on main). Stop and comment on the "
                "task's issue with the case and these numbers."
            )
        beyond.append("gradient")
    statistics_ = (
        f"equal to main's within the {dtype} parity tolerances (transfer document, Part II, §14.3)"
        if enforce
        else "compared with main's, recorded, not enforced: BENCH_CHECK=oracle checks the values"
    )
    return {
        "statistics": statistics_,
        "enforced": enforce,
        "beyond_tolerance": beyond,
        "statistics_relative_difference": {
            name: _relative_difference(actual[name], expected[name]) for name in families
        },
        "gradient_relative_difference": difference,
        "gradient_rtol": gradient_rtol,
    }


def check_against_oracle(
    case: Case, actual: dict[str, NDArray[Any]], oracle: Oracle, dtype: str
) -> dict[str, Any]:
    """Compare the results of an ESTEL run with the oracle's values on the same inputs
    (``--check oracle``; ``bench/_oracle.py``): normalised by the oracle's reference, same
    shape, NaN at the same positions, within ``[rounding.<dtype>]`` of ``tests/tolerances.toml``
    (:func:`bench._oracle.compare`). The oracle has no gradient: the gradient of the loss must
    be finite at every pixel, which does not depend on ``main``. Raises ``BenchError``
    otherwise. Returns, for each array compared, the largest share of its tolerance used (1 is
    the tolerance), and the time the oracle took."""
    gradient = actual["gradient"]
    not_finite = int((~np.isfinite(gradient)).sum())
    if not_finite:
        raise BenchError(
            f"case {case.name!r}: the gradient of the loss is not finite at {not_finite} of "
            f"{gradient.size} pixels, so the times of this run measure a wrong computation: fix "
            "the change so that the gradient is finite."
        )
    compared = as_compared(case, actual, oracle)
    used: dict[str, float | None] = {}
    for name, expected in oracle.expected.items():
        scale = oracle.mean_scale if name == "mean" else None
        label = (
            f"case {case.name!r}: ESTEL's {name} differs from the oracle's (estel._spec, "
            "float64) on the same inputs"
        )
        try:
            used[name] = compare(compared[name], expected, dtype, label, scale)
        except AssertionError as error:
            # The message ends with what to do next (bench._oracle.WRONG).
            raise BenchError(str(error)) from None
    return {
        "statistics": f"equal to the oracle's within [rounding.{dtype}] of tests/tolerances.toml",
        "gradient": "finite at every pixel",
        "tolerance_used": used,
        "oracle_seconds": oracle.seconds,
    }


def check_synthesis(
    case: str,
    actual: dict[str, NDArray[Any]],
    expected: dict[str, NDArray[Any]] | None,
    enforce: bool = True,
) -> dict[str, Any]:
    """Check the synthesis of a run (LF62, task 2), from the loss after each of its iterations
    (``synthesis_losses``): every loss finite, and the last below the first, so that its time
    per iteration is that of a synthesis that descends. Raises ``BenchError`` otherwise.

    With ``expected``, the run of ``main`` (or of A) on the same inputs and the same start, the
    loss after the first iteration must equal that of ``main`` within
    :data:`SYNTHESIS_FIRST_LOSS_RTOL`; the final losses are compared too, recorded and not
    enforced, since two trajectories of L-BFGS drift apart. Without ``enforce`` (``--check
    oracle``: a change that alters values moves the loss by design, and the oracle has no
    synthesis) the first loss is recorded only.
    """
    losses = actual["synthesis_losses"]
    if losses.size == 0 or not np.isfinite(losses).all() or not losses[-1] < losses[0]:
        raise BenchError(
            f"case {case!r}: the synthesis does not descend: its losses are {losses.tolist()}, "
            "with a non-finite value or a last loss not below the first, so its time per "
            "iteration measures a wrong computation: fix the change, or give the case more "
            "iterations (synthesis_iterations; the first iteration alone cannot descend)."
        )
    found: dict[str, Any] = {
        "losses": "finite, the last below the first",
        "first_loss": float(losses[0]),
        "final_loss": float(losses[-1]),
    }
    reference = None if expected is None else expected.get("synthesis_losses")
    if reference is None or reference.size == 0:
        return {**found, "main": "not compared: no synthesis of main on these inputs"}
    first = abs(float(losses[0]) - float(reference[0])) / abs(float(reference[0]))
    final = abs(float(losses[-1]) - float(reference[-1])) / abs(float(reference[-1]))
    if enforce and not first <= SYNTHESIS_FIRST_LOSS_RTOL:
        raise BenchError(
            f"case {case!r}: the loss after the first iteration of the synthesis, "
            f"{float(losses[0])!r}, differs from that of main, {float(reference[0])!r}, by "
            f"{first:.1e} of it, above {SYNTHESIS_FIRST_LOSS_RTOL:g}: the change alters the "
            "synthesis. Stop and comment on the task's issue with the case and these numbers; a "
            "change that alters values on purpose is checked with BENCH_CHECK=oracle."
        )
    return {
        **found,
        "main": (
            f"first loss within {SYNTHESIS_FIRST_LOSS_RTOL:g} of main's; final loss recorded"
            if enforce
            else "compared with main's, recorded, not enforced (BENCH_CHECK=oracle)"
        ),
        "enforced": enforce,
        "first_loss_relative_difference": first,
        "final_loss_relative_difference": final,
        "iterations": int(losses.size),
        "main_iterations": int(reference.size),
    }


# ---------------------------------------------------------------------- measured processes


def _load(path: Path) -> dict[str, NDArray[Any]]:
    with np.load(path, allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}


def _worker_arguments(
    library: str, inputs: str, out: str, backend: str, settings: Settings
) -> list[str]:
    return [
        "-m", "bench.worker", "--library", library, "--inputs", inputs, "--out", out,
        "--backend", backend, "--device", settings.device, "--threads", str(settings.threads),
        "--warmup", str(settings.warmup), "--repeats", str(settings.repeats),
    ]  # fmt: skip


def _run_process(command: list[str], what: str, env: dict[str, str] | None = None) -> None:
    try:
        completed = subprocess.run(command, cwd=REPO, timeout=TIMEOUT_SECONDS, env=env)
    except subprocess.TimeoutExpired:
        raise BenchError(
            f"{what} ran for more than {TIMEOUT_SECONDS // 60} minutes and was stopped. The "
            "case is too large for this machine: comment on the task's issue with this time, "
            "so that the maintainer resizes it."
        ) from None
    if completed.returncode != 0:
        hint = (
            " Exit code 137 is the container's memory limit: comment on the task's issue with "
            "the memory the container has, so that the maintainer resizes the case."
            if completed.returncode == 137
            else ""
        )
        raise BenchError(
            f"{what} failed with exit code {completed.returncode}: read its error above.{hint}"
        )


def run_native(
    case: Case,
    work: Path,
    backend: str,
    settings: Settings,
    main_source: Path | None = None,
    label: str | None = None,
) -> Path:
    """Measure ESTEL on this machine; returns the path of the results, without suffix.

    With ``main_source``, the ``src`` directory of an export of a commit (:func:`export_main`),
    the process imports that ``estel`` instead of the working tree's: the same worker, the same
    interpreter and libraries, the same inputs. ``label`` names the results (by default
    ``estel``, or ``estel-main`` with ``main_source``).
    """
    tree = label or ("estel" if main_source is None else "estel-main")
    out = work / f"native-{tree}-{case.name}"
    arguments = _worker_arguments(
        "estel", str(work / f"{case.name}.npz"), str(out), backend, settings
    )
    env = None
    what = f"ESTEL on case {case.name!r} (native)"
    if main_source is not None:
        # PYTHONPATH comes before the environment's site-packages, where the working tree is
        # installed: this process imports the estel of that commit.
        env = {**os.environ, "PYTHONPATH": str(main_source)}
        what = f"ESTEL of {label or 'main'} on case {case.name!r} (native)"
    _run_process([sys.executable, *arguments], what, env)
    return out


def export_main(ref: str, work: Path) -> tuple[Path, str]:
    """The ``src`` directory of ``ref`` (``origin/main``), exported once per commit under
    ``work``, and its commit. No checkout and no worktree: sessions never check out ``main``
    (AGENTS.md, rule 14)."""
    commit = _git("rev-parse", "--verify", f"{ref}^{{commit}}")
    if not commit:
        raise BenchError(
            f"No commit {ref!r} to compare with: run git fetch origin first, or pass --main "
            "REF with the commit the optimisation starts from."
        )
    destination = work / f"main-{commit[:12]}"
    if not (destination / "src" / "estel" / "__init__.py").is_file():
        destination.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(
            ["git", "-C", str(REPO), "archive", commit, "src"], capture_output=True
        )
        if (
            archive.returncode != 0
            or subprocess.run(
                ["tar", "-x", "-C", str(destination)], input=archive.stdout
            ).returncode
            != 0
        ):
            raise BenchError(
                f"Exporting src/ of {ref} ({commit[:12]}) to {destination} failed: "
                f"{archive.stderr.decode().strip() or 'read the error above'}."
            )
    return destination / "src", commit


def run_container(
    case: Case, library: str, work: Path, settings: Settings, container: str, image: str
) -> Path:
    """Measure ``library`` in the benchmark image; returns the path of the results."""
    out = work / f"container-{library}-{case.name}"
    arguments = _worker_arguments(
        library, f"/mnt/work/{case.name}.npz", f"/mnt/work/{out.name}", "torch", settings
    )
    command = [
        container, "run", "--rm", "--platform", CONTAINER_PLATFORM,
        "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
        "-v", f"{REPO / 'bench'}:/mnt/bench:ro", "-v", f"{work}:/mnt/work",
        image, CONTAINER_PYTHON, *arguments,
    ]  # fmt: skip
    _run_process(command, f"{library.upper()} on case {case.name!r} (container)")
    return out


def build_image(container: str, parity_image: str, image: str) -> str:
    """Build the benchmark image from the working tree (cached when nothing changed) and return
    its ID."""

    def inspect(name: str) -> subprocess.CompletedProcess[str]:
        command = [container, "image", "inspect", "--format", "{{.Id}}", name]
        return subprocess.run(command, capture_output=True, text=True)

    try:
        missing = inspect(parity_image).returncode != 0
    except FileNotFoundError:
        raise BenchError(
            f"'{container}' not found: install Docker, or run make bench CONTAINER=podman, or "
            "leave out BENCH_ENV=container to measure ESTEL natively, against main."
        ) from None
    if missing:
        raise BenchError(f"No image '{parity_image}': build it first with make parity-image.")
    command = [
        container, "build", "--quiet", "--platform", CONTAINER_PLATFORM,
        "--build-arg", f"PARITY_IMAGE={parity_image}",
        "-f", str(REPO / "bench" / "Dockerfile"), "-t", image, str(REPO),
    ]  # fmt: skip
    if subprocess.run(command, stdout=subprocess.DEVNULL).returncode != 0:
        raise BenchError(f"Building the benchmark image '{image}' failed: read its error above.")
    return inspect(image).stdout.strip()


# ---------------------------------------------------------------------- results


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *arguments], capture_output=True, text=True
    ).stdout.strip()


def machine_name() -> str:
    """A short name of this machine for the results file, from its CPU model: no host name."""
    return re.sub(r"[^a-z0-9]+", "-", _cpu_model().lower()).strip("-") or "unknown"


def results_path(directory: Path, date: str, machine: str) -> Path:
    """``<date>-<machine>.json``, or with ``-2``, ``-3``... when that file exists: a result
    is never overwritten."""
    path = directory / f"{date}-{machine}.json"
    count = 1
    while path.exists():
        count += 1
        path = directory / f"{date}-{machine}-{count}.json"
    return path


def format_table(runs: list[dict[str, Any]]) -> str:
    """The short table of the runs: times in seconds (median; the build of the operator
    once), memory in GiB: the peak of the process once the operator is built and at the end,
    and the peak minus its baseline, the memory of the computation itself."""
    header = ("case", "environment", "library", "build (s)", "forward (s)",
              "forward + gradient (s)", "peak once built (GiB)", "peak memory (GiB)",
              "peak - baseline (GiB)")  # fmt: skip
    rows = [
        (
            run["case"], run["environment"],
            f"{run['library']} (main)" if run.get("tree") == "main" else run["library"],
            f"{run['build_seconds']:.3f}", f"{run['forward_seconds']:.3f}",
            f"{run['gradient_seconds']:.3f}", f"{run['build_peak_rss_bytes'] / 2**30:.2f}",
            f"{run['peak_rss_bytes'] / 2**30:.2f}",
            f"{(run['peak_rss_bytes'] - run['baseline_rss_bytes']) / 2**30:.2f}",
        )
        for run in runs
    ]  # fmt: skip
    widths = [max(len(row[i]) for row in (header, *rows)) for i in range(len(header))]

    def line(row: tuple[str, ...]) -> str:
        cells = [
            cell.ljust(width) if i < 3 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(row, widths, strict=True))
        ]
        return "| " + " | ".join(cells) + " |"

    rule = "|" + "|".join("-" * (width + 2) for width in widths) + "|"
    return "\n".join([line(header), rule, *(line(row) for row in rows)])


def _library(run: dict[str, Any]) -> str:
    return f"{run['library']} (main)" if run.get("tree") == "main" else str(run["library"])


def format_synthesis(runs: list[dict[str, Any]]) -> str:
    """One line per run that measured a synthesis (LF62, task 2): its iterations and
    evaluations of the loss, its time per iteration and per evaluation, its final loss and the
    peak memory of the process after it; and one line per run that could not, saying why. Empty
    without such runs."""
    lines = []
    for run in runs:
        if run.get("synthesis") == "measured":
            lines.append(
                f"{run['case']}, {_library(run)}: {run['synthesis_iterations']} iterations, "
                f"{run['synthesis_evaluations']} evaluations, "
                f"{run['synthesis_seconds_per_iteration']:.3f} s per iteration, "
                f"{run['synthesis_seconds_per_evaluation']:.3f} s per evaluation, final loss "
                f"{run['synthesis_final_loss']:.4g}, peak memory "
                f"{run['synthesis_peak_rss_bytes'] / 2**30:.2f} GiB"
            )
        elif "synthesis" in run:
            lines.append(f"{run['case']}, {_library(run)}: synthesis {run['synthesis']}")
    return "\n".join(lines)


def format_compile(runs: list[dict[str, Any]]) -> str:
    """One line per run with the compile times of JAX (LF62, task 3): the first call of the
    forward pass and of the gradient minus the median of their later calls
    (``forward_compile_seconds``, ``gradient_compile_seconds``). Empty when no run recorded
    them."""
    return "\n".join(
        f"{run['case']}, {_library(run)}: forward {run['forward_compile_seconds']:.3f} s, "
        f"gradient {run['gradient_compile_seconds']:.3f} s"
        for run in runs
        if run.get("forward_compile_seconds") is not None
        and run.get("gradient_compile_seconds") is not None
    )


def format_main_differences(runs: list[dict[str, Any]]) -> str:
    """The differences with ``main`` of the runs checked against it: for each family and for
    the gradient, the largest difference relative to the largest value of ``main``."""
    header = ("case", *FAMILIES, "gradient")

    def cell(value: float | None) -> str:
        return "-" if value is None else f"{value:.1e}"

    rows = [
        (
            run["case"],
            *(cell(run["check_main"]["statistics_relative_difference"][f]) for f in FAMILIES),
            cell(run["check_main"]["gradient_relative_difference"]),
        )
        for run in runs
    ]
    widths = [max(len(row[i]) for row in (header, *rows)) for i in range(len(header))]
    lines = [
        "| " + " | ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) + " |"
        for row in (header, *rows)
    ]
    rule = "|" + "|".join("-" * (width + 2) for width in widths) + "|"
    return "\n".join([lines[0], rule, *lines[1:]])


def main_summary(where: str, runs: list[dict[str, Any]], dtype: str, reference: str) -> str:
    """The line above the differences with ``main`` (or with A) of the runs checked against it
    (``check_main``): the tolerances they are within when the check is enforced; with
    ``--check oracle``, where it is recorded only, what lies beyond them."""
    if all(run["check_main"].get("enforced", True) for run in runs):
        return (
            f"{where}: statistics within the {dtype} parity tolerances, gradient within "
            f"{MAIN_GRADIENT_RTOL:g}. Largest differences, relative to the largest value of "
            f"{reference}:"
        )
    beyond = "; ".join(
        f"{run['case']}: {', '.join(run['check_main']['beyond_tolerance'])}"
        for run in runs
        if run["check_main"]["beyond_tolerance"]
    )
    return (
        f"{where}, recorded, not enforced (BENCH_CHECK=oracle: the oracle checks the values). "
        f"Beyond the {dtype} parity tolerances, or the gradient beyond {MAIN_GRADIENT_RTOL:g}: "
        f"{beyond or 'none'}. Largest differences, relative to the largest value of "
        f"{reference}:"
    )


def format_oracle_differences(runs: list[dict[str, Any]]) -> str:
    """The check against the oracle of the runs checked against it: for each array compared,
    the largest share of its tolerance used (1 is the tolerance), and the time of the oracle."""
    names = list(
        dict.fromkeys(name for run in runs for name in run["check_oracle"]["tolerance_used"])
    )
    header = ("case", *names, "oracle (s)")

    def cell(value: float | None) -> str:
        return "-" if value is None else f"{value:.1e}"

    rows = [
        (
            run["case"],
            *(cell(run["check_oracle"]["tolerance_used"].get(name)) for name in names),
            f"{run['check_oracle']['oracle_seconds']:.1f}",
        )
        for run in runs
    ]
    widths = [max(len(row[i]) for row in (header, *rows)) for i in range(len(header))]
    lines = [
        "| " + " | ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) + " |"
        for row in (header, *rows)
    ]
    rule = "|" + "|".join("-" * (width + 2) for width in widths) + "|"
    return "\n".join([lines[0], rule, *lines[1:]])


def _record(out: Path, environment: str, environments: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The measurements of a finished process; its description of the environment is merged
    into ``environments``."""
    run: dict[str, Any] = json.loads(out.with_suffix(".json").read_text())
    description = run.pop("environment")
    known = environments.setdefault(environment, description)
    known["versions"].update(description["versions"])
    return {"case": run.pop("case"), "environment": environment, **run}


def stored_stl(work: Path, case: Case, digest: str) -> dict[str, NDArray[Any]] | None:
    """STL's results on the inputs of ``case``, from the last container run, or None when no
    container run stored them for inputs with this digest: STL's statistics are compared when
    they exist, and their absence is no error (decision of the maintainer, 2 December 2026)."""
    out = work / f"container-stl-{case.name}"
    if out.with_suffix(".json").is_file() and out.with_suffix(".npz").is_file():
        stored = json.loads(out.with_suffix(".json").read_text())
        if stored.get("inputs_sha256") == digest:
            return _load(out.with_suffix(".npz"))
    return None


# ---------------------------------------------------------------------- comparison of two commits


def estel_only(case: Case) -> str:
    """Why STL is not run on ``case`` (``case.estel_only``): what its results record."""
    if case.healpix:
        return (
            "ESTEL only: STL is not measured on HEALPix here; BENCH_CHECK=oracle checks its "
            "values against the oracle, and STL's HEALPix times come with the benchmark of "
            "step 2 (LF62)"
        )
    if case.one_d:
        return (
            "ESTEL only: STL is not measured on 1D data here; BENCH_CHECK=oracle checks its "
            "values against the oracle (LF62)"
        )
    return (
        "ESTEL only: STL is not measured on tensor products here (transfer document, Part II, "
        "§15.2, T3.2)"
    )


def _check_stl(
    case: Case,
    actual: dict[str, NDArray[Any]],
    expected: dict[str, NDArray[Any]] | None,
    dtype: str,
    enforce: bool = True,
) -> Any:
    """:func:`check_against_stl`, or why it was not made: :func:`estel_only` for a case STL does
    not run, :data:`NO_STL` when no container run stored STL's statistics for these inputs."""
    if case.estel_only:
        return estel_only(case)
    if expected is None:
        return NO_STL
    return check_against_stl(case.name, actual, expected, dtype, enforce)


def _expected(work: Path, case: Case, digest: str) -> dict[str, NDArray[Any]] | None:
    """STL's results for ``case``, or ``None`` for a case measured on ESTEL only or without
    STL's statistics for these inputs."""
    return None if case.estel_only else stored_stl(work, case, digest)


def _oracle_of(case: Case, inputs: Path, check: str) -> Oracle | None:
    """The oracle's values on the inputs of ``case`` with ``--check oracle``, or None."""
    if check != "oracle":
        return None
    print(f"== {case.name}: the oracle (estel._spec, float64)", flush=True)
    oracle = oracle_statistics(case, read_inputs(inputs))
    print(f"   {oracle.seconds:.1f} s", flush=True)
    return oracle


def unchecked_cases(
    cases: list[Case], environments: list[str], main_source: Path | None, check: str
) -> list[str]:
    """The cases whose native run nothing would check: no commit to compare with that can run
    them (``--main``), no oracle (``--check oracle``), and no STL run beside them in the
    container. Stored STL statistics alone do not count: they are compared when they exist."""
    if "native" not in environments or check == "oracle":
        return []
    return [
        case.name
        for case in cases
        if (main_source is None or not _can_run(main_source, case))
        and ("container" not in environments or case.estel_only)
    ]


def _can_run(source: Path, case: Case) -> bool:
    """Whether the ESTEL exported at ``source`` can run ``case``: a tensor product needs
    ``STOperatorTensorProd`` (task T3.2) and, masked, the masks of LF8, a HEALPix case
    ``STOperator`` on HEALPix data (task T5.6), a synthesis ``synthesize_from_maps`` (task T6.1,
    after both), the default path on 1D data its power spectrum (LF10, #442); the earlier
    commits cannot run them."""
    if case.one_d and case.defaults:
        data = source / "estel" / "data" / "_cartesian.py"
        return data.is_file() and "_has_spectrum" in data.read_text()
    if case.synthesis_iterations:
        init = source / "estel" / "__init__.py"
        return init.is_file() and "synthesize_from_maps" in init.read_text()
    if case.tensor_prod and case.mask_holes:  # the masks of tensor products came with LF8
        masks = source / "estel" / "data" / "_masks.py"
        return masks.is_file() and "class MaskMapsTensorProd" in masks.read_text()
    if case.tensor_prod:
        init = source / "estel" / "__init__.py"
        return init.is_file() and "STOperatorTensorProd" in init.read_text()
    if case.healpix:
        # STOperator on HEALPix came with T5.6 (#181), which gave DataHealpix the metadata of
        # its statistics files; the HEALPix wavelets alone (T5.5, #177) cannot run the case.
        data = source / "estel" / "data" / "_healpix.py"
        return data.is_file() and "def _meta_content" in data.read_text()
    return True


def _measure_of(run: dict[str, Any], measure: str) -> float:
    """The value of ``measure`` in a run: the median time of the forward pass or of the forward
    pass with the gradient, the memory of the computation (the peak minus the baseline), or
    the peak resident memory of the process; the time of the build of the operator, or the
    peak once it is built."""
    if measure == "memory":
        return float(run["peak_rss_bytes"] - run["baseline_rss_bytes"])
    if measure in ("peak", "build_peak"):
        return float(run[f"{measure}_rss_bytes"])
    if measure == "synthesis":  # per evaluation: two runs may stop after different numbers
        return float(run["synthesis_seconds_per_evaluation"])
    return float(run[f"{measure}_seconds"])


def comparison_ratios(rounds: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """The ratios B / A of a case over the rounds of a comparison: for each measure of
    ``COMPARE_MEASURES``, and for the time per evaluation of the loss of a synthesis on a case
    that measures one (``"synthesis"``), the ratio of each round, their median and their range.

    ``rounds`` holds, per round, the run of A and the run of B (the measurements of
    ``bench/worker.py``). A ratio below 1 is a gain of B.
    """
    out: dict[str, Any] = {}
    measures: tuple[str, ...] = COMPARE_MEASURES
    if all(run.get("synthesis") == "measured" for of_round in rounds for run in of_round):
        measures += ("synthesis",)
    for measure in measures:
        ratios = [_measure_of(b, measure) / _measure_of(a, measure) for a, b in rounds]
        out[measure] = {
            "ratios": ratios,
            "median": statistics.median(ratios),
            "min": min(ratios),
            "max": max(ratios),
        }
    return out


def comparison_verdict(
    ratios: dict[str, dict[str, Any]], significant: Significant
) -> dict[str, list[str]]:
    """What the criterion of issue #91 (decision 1) reads in the ratios of every case: the
    measures, ``case: measure``, whose ratio is below 1 in every round (a gain), and those whose
    ratio is above ``COMPARE_LOSS`` in at least one round (a loss); for the times of the forward
    pass and of the gradient, for the memory of the computation (:data:`VERDICT_MEASURES`), and
    for the synthesis of a case that measures one. Then the measures whose median ratio is a
    significant gain, at most 1 / the factor of ``bench/thresholds.toml`` (LF62, question 2),
    which earns a minor version (``docs/policy/VERSIONING.md``).
    """
    gains, losses, large = [], [], []
    for case, of_case in ratios.items():
        for measure in (*VERDICT_MEASURES, "synthesis"):
            if measure not in of_case:  # a case without a synthesis
                continue
            found = of_case[measure]
            if found["max"] < 1:
                gains.append(f"{case}: {measure}")
            if measure != "memory" and found["max"] > COMPARE_LOSS:
                losses.append(f"{case}: {measure}")
            factor = significant.memory if measure == "memory" else significant.time
            if found["median"] <= 1 / factor:
                large.append(f"{case}: {measure}")
    return {
        "below_1_in_every_round": gains,
        f"above_{COMPARE_LOSS}_in_a_round": losses,
        "significant_gain": large,
    }


def format_comparison(ratios: dict[str, dict[str, Any]]) -> str:
    """The table of a comparison: per case and measure, the median ratio B / A and its range
    over the rounds."""
    header: tuple[str, ...] = (
        "case", "build", "forward", "forward + gradient", "memory (peak - baseline)",
        "peak once built", "peak memory",
    )  # fmt: skip
    measures: tuple[str, ...] = COMPARE_MEASURES
    if any("synthesis" in of_case for of_case in ratios.values()):
        header += ("synthesis, per evaluation",)
        measures += ("synthesis",)

    def cell(found: dict[str, Any] | None) -> str:
        if found is None:
            return "-"
        return f"{found['median']:.3f} ({found['min']:.3f} to {found['max']:.3f})"

    rows = [
        (case, *(cell(of_case.get(measure)) for measure in measures))
        for case, of_case in ratios.items()
    ]
    widths = [max(len(row[i]) for row in (header, *rows)) for i in range(len(header))]
    lines = [
        "| " + " | ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) + " |"
        for row in (header, *rows)
    ]
    rule = "|" + "|".join("-" * (width + 2) for width in widths) + "|"
    return "\n".join([lines[0], rule, *lines[1:]])


def _first_calls(rounds: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """The median, over the rounds, of the time of the very first call of the operator, and of
    the first call and of the later calls of each time measure, for A and for B: on JAX the
    first calls hold the compilation, of the forward pass and of the gradient."""
    out: dict[str, Any] = {}
    for side, runs in (("a", [a for a, _ in rounds]), ("b", [b for _, b in rounds])):
        applies = [
            float(run["first_apply_seconds"]) for run in runs if run.get("first_apply_seconds")
        ]
        out[f"{side}_first_apply_seconds"] = (
            statistics.median(applies) if len(applies) == len(runs) else None
        )
        for measure in ("forward", "gradient"):
            first = [run.get(f"{measure}_first_seconds") for run in runs]
            known = [float(value) for value in first if value is not None]
            out[f"{side}_{measure}_first_seconds"] = (
                statistics.median(known) if len(known) == len(first) else None
            )
            out[f"{side}_{measure}_seconds"] = statistics.median(
                run[f"{measure}_seconds"] for run in runs
            )
    return out


def run_comparison(args: argparse.Namespace) -> Path:
    """Compare the commits ``args.compare`` (A, B) natively, on the selected cases: R rounds,
    each measuring A then B, or B then A in the odd rounds, every measure in a fresh process
    (warm-up, then the timed runs, their median); per round the ratios B / A. B is checked
    against the statistics and the gradient of A or, with ``--check oracle``, against the
    oracle, its differences with A recorded, not enforced; every run against STL's statistics
    where a container run stored them."""
    settings, cases = load_cases(args.cases_file)
    if args.threads is not None:
        settings = replace(settings, threads=args.threads)
    if args.repeats is not None:
        settings = replace(settings, repeats=args.repeats)
    unknown = sorted(set(args.case or ()) - set(cases))
    if unknown:
        raise BenchError(f"No case {unknown} in {args.cases_file}: choose among {sorted(cases)}.")
    if args.rounds < 1:
        raise BenchError(f"--rounds {args.rounds}: a comparison has at least one round.")
    selected = [cases[name] for name in (args.case or cases)]
    significant = load_thresholds()  # a wrong file stops the run before any measure
    work = args.results / ".work"
    work.mkdir(parents=True, exist_ok=True)
    sides = {}
    for side, ref in zip(("a", "b"), args.compare, strict=True):
        source, commit = export_main(ref, work)
        sides[side] = {"ref": ref, "commit": commit, "source": source}

    described: dict[str, dict[str, Any]] = {}
    ratios: dict[str, dict[str, Any]] = {}
    first_calls: dict[str, dict[str, Any]] = {}
    differences: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    for case in selected:
        inputs = work / f"{case.name}.npz"
        digest = write_inputs(case, settings.dtype, inputs)
        expected = _expected(work, case, digest)
        if not all(_can_run(sides[k]["source"], case) for k in "ab"):
            needed = (
                "the masks of tensor products (LF8)"
                if case.tensor_prod and case.mask_holes
                else "STOperatorTensorProd (task T3.2)"
                if case.tensor_prod
                else "STOperator on HEALPix data (task T5.6)"
                if case.healpix
                else "the power spectrum of 1D data (LF10, #442)"
                if case.one_d
                else "synthesize_from_maps (task T6.1)"
            )
            raise BenchError(
                f"case {case.name!r} needs {needed}, "
                f"which {sides['a']['ref']} or {sides['b']['ref']} does not have: compare "
                "commits that have it, or leave the case out with --case."
            )
        oracle = _oracle_of(case, inputs, args.check)
        rounds: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for index in range(args.rounds):
            found: dict[str, dict[str, Any]] = {}
            arrays: dict[str, dict[str, NDArray[Any]]] = {}
            for side in ("a", "b") if index % 2 == 0 else ("b", "a"):
                ref = sides[side]["ref"]
                print(f"== {case.name}: round {index + 1}, {side.upper()} ({ref})", flush=True)
                out = run_native(
                    case, work, args.backend, settings, sides[side]["source"], f"compare-{side}"
                )
                run = {**_record(out, "native", described), "side": side, "round": index + 1}
                arrays[side] = _load(out.with_suffix(".npz"))
                run["check"] = _check_stl(
                    case, arrays[side], expected, settings.dtype, enforce=args.check == "main"
                )
                found[side] = run
            found["b"]["check_a"] = check_against_main(
                case.name, arrays["b"], arrays["a"], settings.dtype, enforce=args.check == "main"
            )
            if oracle is not None:
                found["b"]["check_oracle"] = check_against_oracle(
                    case, arrays["b"], oracle, settings.dtype
                )
            if "synthesis_losses" in arrays["b"]:
                found["b"]["check_synthesis"] = check_synthesis(
                    case.name, arrays["b"], arrays["a"], enforce=args.check == "main"
                )
            rounds.append((found["a"], found["b"]))
            runs.extend(found[side] for side in ("a", "b"))
        ratios[case.name] = comparison_ratios(rounds)
        first_calls[case.name] = _first_calls(rounds)
        differences.append({"case": case.name, "check_main": rounds[-1][1]["check_a"]})

    date = datetime.date.today().isoformat()
    verdict = comparison_verdict(ratios, significant)
    document = {
        "schema": SCHEMA,
        "date": date,
        "machine": args.machine or machine_name(),
        "comparison": {
            "a": {key: str(sides["a"][key]) for key in ("ref", "commit")},
            "b": {key: str(sides["b"][key]) for key in ("ref", "commit")},
            "rounds": args.rounds,
            "ratios": ratios,
            "first_calls": first_calls,
            "verdict": verdict,
            "significant": asdict(significant),
        },
        "backend": args.backend,
        "check_mode": args.check,
        "settings": asdict(settings),
        "cases": {case.name: asdict(case) for case in selected},
        "environments": described,
        "runs": runs,
    }
    args.results.mkdir(parents=True, exist_ok=True)
    path = results_path(args.results, date, f"{document['machine']}-compare")
    path.write_text(json.dumps(document, indent=2) + "\n")
    a, b = sides["a"], sides["b"]
    print(
        f"\nB = {b['ref']} ({b['commit'][:12]}) against A = {a['ref']} ({a['commit'][:12]}), "
        f"{args.backend}, native: ratios B / A, the median of {args.rounds} rounds and its range "
        "(below 1: B gains)."
    )
    print(format_comparison(ratios))
    for name, measures in verdict.items():
        print(f"{name}: {', '.join(measures) or 'none'}")
    if args.backend == "jax":
        print("\nFirst call and later calls (s), the median of the rounds:")
        for case_name, calls in first_calls.items():
            print(f"  {case_name}: " + ", ".join(
                f"{key.removesuffix('_seconds')} {value:.3f}"
                for key, value in calls.items() if value is not None
            ))  # fmt: skip
    print("\n" + main_summary("B against A, the last round", differences, settings.dtype, "A"))
    print(format_main_differences(differences))
    _print_other_checks(selected, runs, settings.dtype)
    _warn_power(described.get("native", {}).get("power") or _power())
    print(f"Results written to {path.relative_to(REPO) if path.is_relative_to(REPO) else path}")
    return path


def _print_other_checks(selected: list[Case], runs: list[dict[str, Any]], dtype: str) -> None:
    """What the runs were checked against besides main: the oracle, with the largest share of
    each tolerance used, and STL, with the cases it does not check and why."""
    oracle = [run for run in runs if "check_oracle" in run]
    if oracle:
        print(
            f"\nAgainst the oracle (estel._spec, float64), the runs of the working tree: "
            f"statistics within [rounding.{dtype}] of tests/tolerances.toml, gradient finite. "
            "Largest share of the tolerance used (1 is the tolerance), and the time of the "
            "oracle:"
        )
        print(format_oracle_differences(oracle))
    checked = [run for run in runs if isinstance(run.get("check"), dict)]
    against_stl = list(dict.fromkeys(run["case"] for run in checked))
    print()
    if checked and not all(run["check"].get("enforced", True) for run in checked):
        beyond = "; ".join(
            f"{case}: {', '.join(names)}"
            for case, names in {
                run["case"]: run["check"]["beyond_tolerance"]
                for run in checked
                if run["check"]["beyond_tolerance"]
            }.items()
        )
        print(
            f"Against STL, the runs of {', '.join(against_stl)}: recorded, not enforced "
            f"(BENCH_CHECK=oracle: the oracle checks the values). Beyond the {dtype} parity "
            f"tolerances: {beyond or 'none'}."
        )
    elif against_stl:
        print(
            f"Against STL: every ESTEL run of {', '.join(against_stl)} equals STL within the "
            f"{dtype} parity tolerances."
        )
    for note in stl_gradient_notes(runs):
        print(note)
    for case in selected:
        if case.estel_only:
            print(f"{case.name}: {estel_only(case)}.")
        elif case.name not in against_stl:
            print(f"{case.name}: {NO_STL}.")


def _print_synthesis_and_compile(runs: list[dict[str, Any]], backend: str) -> None:
    """The syntheses of the runs and, on JAX, whose first calls compile, the compile times."""
    synthesis = format_synthesis(runs)
    if synthesis:
        print("\nSyntheses (synthesize_from_maps from the field of the case):")
        print(synthesis)
    compiled = format_compile(runs) if backend == "jax" else ""
    if compiled:
        print("\nCompile times on JAX (the first call minus the median of the later calls):")
        print(compiled)


def _warn_power(power: dict[str, Any] | None) -> None:
    if power and (power["low_power_mode"] or power["source"] != "AC Power"):
        print(
            f"WARNING: measured on {power['source']}, Low Power Mode "
            f"{'on' if power['low_power_mode'] else 'off'}: the times are slower than on AC "
            "power and do not compare with other results. Do not commit them as a reference."
        )


def run_benchmark(args: argparse.Namespace) -> Path:
    settings, cases = load_cases(args.cases_file)
    if args.threads is not None:
        settings = replace(settings, threads=args.threads)
    if args.repeats is not None:
        settings = replace(settings, repeats=args.repeats)
    unknown = sorted(set(args.case or ()) - set(cases))
    if unknown:
        raise BenchError(f"No case {unknown} in {args.cases_file}: choose among {sorted(cases)}.")
    selected = [cases[name] for name in (args.case or cases)]
    environments = list(dict.fromkeys(args.env or [DEFAULT_ENVIRONMENT]))
    if "container" in environments and args.backend != "torch":
        raise BenchError(
            f"--backend {args.backend}: the benchmark image has PyTorch only, as STL does. Leave "
            "out BENCH_ENV=container: the native run is the default."
        )
    work = args.results / ".work"
    work.mkdir(parents=True, exist_ok=True)

    described: dict[str, dict[str, Any]] = {}
    main_source, main_commit = None, None
    if "native" in environments and args.main:
        main_source, main_commit = export_main(args.main, work)
    unchecked = unchecked_cases(selected, environments, main_source, args.check)
    if unchecked:
        why = "--main is empty" if main_source is None else f"{args.main} cannot run them"
        raise BenchError(
            f"Nothing would check the native run of {', '.join(unchecked)}: {why}, and "
            "BENCH_CHECK=oracle is not set. Compare with a commit that runs them (--main REF, "
            f"{MAIN_REF} by default), pass BENCH_CHECK=oracle, or, for a 2D case, add the "
            'container (BENCH_ENV="container native"), whose STL run checks it: no gain can '
            "come from a wrong computation."
        )
    if "container" in environments:
        image_id = build_image(args.container, args.parity_image, args.image)
    runs: list[dict[str, Any]] = []
    for case in selected:
        inputs = work / f"{case.name}.npz"
        digest = write_inputs(case, settings.dtype, inputs)
        here = [e for e in environments if not (case.estel_only and e == "container")]
        if "container" in here:
            print(f"== {case.name}: STL, container", flush=True)
            out = run_container(case, "stl", work, settings, args.container, args.image)
            runs.append({**_record(out, "container", described), "check": "the reference"})
        elif case.estel_only:
            print(f"== {case.name}: {estel_only(case)}", flush=True)
        expected = _expected(work, case, digest)
        oracle = _oracle_of(case, inputs, args.check) if here else None
        for environment in here:
            of_main = None
            with_main = main_source is not None and _can_run(main_source, case)
            if environment == "native" and with_main:
                # main first, then the working tree, one after the other on the same inputs.
                print(f"== {case.name}: ESTEL of {args.main}, native", flush=True)
                out = run_native(case, work, args.backend, settings, main_source)
                run = {**_record(out, environment, described), "tree": "main"}
                of_main = _load(out.with_suffix(".npz"))
                run["check"] = _check_stl(
                    case, of_main, expected, settings.dtype, enforce=args.check == "main"
                )
                runs.append(run)
            print(f"== {case.name}: ESTEL, {environment}", flush=True)
            if environment == "container":
                out = run_container(case, "estel", work, settings, args.container, args.image)
            else:
                out = run_native(case, work, args.backend, settings)
            run = _record(out, environment, described)
            actual = _load(out.with_suffix(".npz"))
            run["check"] = _check_stl(
                case, actual, expected, settings.dtype, enforce=args.check == "main"
            )
            if of_main is not None:
                run["check_main"] = check_against_main(
                    case.name, actual, of_main, settings.dtype, enforce=args.check == "main"
                )
            if oracle is not None:
                run["check_oracle"] = check_against_oracle(case, actual, oracle, settings.dtype)
            if "synthesis_losses" in actual:
                run["check_synthesis"] = check_synthesis(
                    case.name, actual, of_main, enforce=args.check == "main"
                )
            runs.append(run)
    if "container" in described and "container" in environments:
        described["container"].update(
            image=args.image,
            image_id=image_id,
            platform=CONTAINER_PLATFORM,
            host_architecture=platform.machine(),
            emulated=platform.machine().lower() not in ("x86_64", "amd64"),
        )

    date = datetime.date.today().isoformat()
    document = {
        "schema": SCHEMA,
        "date": date,
        "machine": args.machine or machine_name(),
        "estel_commit": _git("rev-parse", "HEAD"),
        "main": None if main_commit is None else {"ref": args.main, "commit": main_commit},
        "estel_uncommitted_changes": bool(
            _git("status", "--porcelain", "--", "src", "bench", ":(exclude)bench/results")
        ),
        "backend": args.backend,
        "check_mode": args.check,
        "settings": asdict(settings),
        "cases": {case.name: asdict(case) for case in selected},
        "environments": described,
        "runs": runs,
    }
    args.results.mkdir(parents=True, exist_ok=True)
    path = results_path(args.results, date, document["machine"])
    path.write_text(json.dumps(document, indent=2) + "\n")
    print()
    print(format_table(runs))
    _print_synthesis_and_compile(runs, args.backend)
    compared = [run for run in runs if "check_main" in run]
    if compared and main_commit is not None:
        where = f"Against {args.main} ({main_commit[:12]}), native"
        print("\n" + main_summary(where, compared, settings.dtype, "main"))
        print(format_main_differences(compared))
    _print_other_checks(selected, runs, settings.dtype)
    _warn_power(described.get("native", {}).get("power") or _power())
    print(f"Results written to {path.relative_to(REPO) if path.is_relative_to(REPO) else path}")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench", description=__doc__.split("\n\n")[0])
    parser.add_argument("--case", action="append", help="run this case only; may be repeated")
    parser.add_argument(
        "--env", action="append", choices=ENVIRONMENTS,
        help=f"run this environment; may be repeated (default: {DEFAULT_ENVIRONMENT}; container "
        "runs STL and ESTEL in the parity container, with Docker)",
    )  # fmt: skip
    parser.add_argument(
        "--check", default=CHECKS[0], choices=CHECKS,
        help="main: check the runs of the working tree against the ESTEL of --main, statistics "
        "and gradient (default), for a change that alters no value; oracle: check them against "
        "the oracle estel._spec instead, for a change that alters values, and record the "
        "differences with --main without failing on them",
    )  # fmt: skip
    parser.add_argument("--backend", default="torch", choices=("torch", "jax"),
                        help="the backend of ESTEL (default: torch)")  # fmt: skip
    parser.add_argument("--threads", type=int, help="override the threads of the cases file")
    parser.add_argument("--repeats", type=int, help="override the repeats of the cases file")
    parser.add_argument("--machine", help="name of this machine in the results file")
    parser.add_argument(
        "--main", default=MAIN_REF, metavar="REF",
        help="the commit the native run is compared with, measured just before it "
        f"(default: {MAIN_REF}); an empty string skips it",
    )  # fmt: skip
    parser.add_argument(
        "--compare", nargs=2, metavar=("A", "B"),
        help="compare two commits natively instead: per round, the ratios B / A of the times "
        "and of the memory (A = B gives the noise floor)",
    )  # fmt: skip
    parser.add_argument("--rounds", type=int, default=COMPARE_ROUNDS,
                        help=f"rounds of --compare (default: {COMPARE_ROUNDS})")  # fmt: skip
    parser.add_argument("--cases-file", type=Path, default=CASES_FILE)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--container", default="docker", help="container runtime")
    parser.add_argument("--parity-image", default="estel-stl-parity")
    parser.add_argument("--image", default="estel-bench")
    args = parser.parse_args(argv)
    try:
        if args.compare:
            run_comparison(args)
        else:
            run_benchmark(args)
    except BenchError as error:
        print(f"make bench: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
