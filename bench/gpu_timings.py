"""The benchmark of ESTEL on a GPU: the cases of ``cases.toml`` and three larger 2D rows, timed on
CUDA, each value-checked against the oracle (``bench/README.md``, "On a GPU").

``make bench`` times the CPU. This script, run by hand on a machine with an NVIDIA GPU and the
CUDA build of PyTorch, times the same cases on the GPU, so that the two compare case by case::

    python -m bench.gpu_timings            # the GPU columns, with the checks
    python -m bench.gpu_timings --cpu      # and the CPU columns of this machine, more time
    python -m bench.gpu_timings --quick    # small versions of the rows, to try the script

Run it from the root of a checkout whose environment has ESTEL, PyTorch with CUDA, and the test
dependencies of ``make check`` (the oracle imports ``tests`` and ``tools``). It prints the
environment, one line per measure, the tables, and the summary of the checks, and writes
``bench/results/<date>-<gpu>-gpu.json``. Exit status: 0 when every measure ran and no check
failed (a row may be "not checked"), 1 when CUDA is not available, 2 when a measure or a check
failed.

**The rows**: the seven cases of step 1 in ``cases.toml`` exactly as the file defines them, built as
``bench/_cases.py`` and ``bench/_estel.py`` build them (``2d-default-256`` runs the default path),
then the other rows of the table of ``docs/user/gpu.md``: 2D 1024² (J = 8) and 2048² (J = 9),
derived from ``planar-periodic`` with J = log2(N) - 2 (the page does not state J), and a batch of
16 fields of 512² (``planar-periodic``, seeds of consecutive values).

**What is measured**, per row and precision (``bench/README.md``, "What is measured"): the
construction of the operator, once; the forward pass; the forward pass with the gradient of the
loss, which is what ``bench/_estel.py``'s ``Run`` times. Each is the median of ``repeats`` timed
runs after ``warmup`` runs (``[settings]`` of ``cases.toml``: 5 and 1), with
``torch.cuda.synchronize()`` after every call. The peak GPU memory is read as
``torch.cuda.max_memory_allocated`` and ``max_memory_reserved``, the peaks reset before the forward
runs and before the gradient runs. Every measure runs in a fresh process, as ``make bench`` does,
so that the peak memory is that of one row and one precision.

**The check** (``BENCH_CHECK=oracle`` of ``make bench``, ``bench/README.md``, "Correctness"): after
the timed runs, the statistics and the gradient of the last runs go through
``bench.__main__.check_against_oracle``: the statistics against the oracle ``estel._spec``
(float64, in NumPy on the CPU, on the same inputs) within ``[rounding.<dtype>]`` of
``tests/tolerances.toml``, the gradient finite at every pixel. Each record says ``passed``,
``failed`` or ``not checked`` with the largest share of the tolerance used (1 is the tolerance).
For the rows that are not cases of the file (no harness check covers them) the oracle gets
``ORACLE_LIMIT`` seconds, else the row is ``not checked`` and says why. The check runs on the GPU
measures; ``--check-cpu`` also runs it on the CPU measures.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
import platform
import re
import signal
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import FrameType
from typing import Any

import numpy as np

from bench._cases import Case, Inputs, input_field, input_mask, load_cases
from bench.worker import _cpu_model, peak_rss_bytes, timed

REPO = Path(__file__).resolve().parent.parent
GIB = 1024**3
DTYPES = ("float32", "float64")
ORACLE_LIMIT = 60
"""The seconds the oracle gets on a row that no harness check covers."""

# `--quick`: small versions of the cases, to try the script.
QUICK: dict[str, dict[str, Any]] = {
    "planar-periodic": {"shape": (64, 64), "J": 4},
    "planar-masked": {"shape": (64, 64), "J": 4, "mask_holes": (14, 10, 6, 4, 3)},
    "planar-cross": {"shape": (64, 64), "J": 4},
    "planar-open": {"shape": (64, 64), "J": 4},
    "tensor-prod-2d1d-64": {"shape": (16, 16, 8), "J": (2, 2)},
    "healpix-masked-64": {"shape": (3072,), "J": 3},
    "2d-default-256": {"shape": (64, 64), "J": 4},
}


@dataclasses.dataclass(frozen=True)
class Row:
    """A row: the case of ``cases.toml`` it is, or derives from, and what changes."""

    key: str
    """The case's name for a case of the file, else the row's own."""
    base: str
    """The case of ``cases.toml``."""
    changes: dict[str, Any]
    batch: int = 1
    """The fields of the batch; 1 is the case's own field."""
    page_label: str = ""
    """The label of the table of ``docs/user/gpu.md``, for a row that is not a case."""

    @property
    def covered(self) -> bool:
        """Whether the row is a case of the file, whose check the harness has."""
        return not self.page_label


def rows(cases: dict[str, Case], quick: bool) -> list[Row]:
    """The seven cases of step 1 (the keys of :data:`QUICK`), in the order of the file, then the
    other rows of the page's table. The cases of step 2 are not rows: they come to the GPU with
    the harness (LF62, task 3), so that the results of this script stay comparable."""
    out = [Row(name, name, QUICK[name] if quick else {}) for name in cases if name in QUICK]
    if quick:
        out += [
            Row("2d-128", "planar-periodic", {"shape": (128, 128), "J": 5},
                page_label="2D, 128², periodic"),
            Row("2d-batch-2x64", "planar-periodic", {"shape": (64, 64), "J": 4}, batch=2,
                page_label="2D, a batch of 2 fields of 64²"),
        ]  # fmt: skip
    else:
        out += [
            Row("2d-1024", "planar-periodic", {"shape": (1024, 1024), "J": 8},
                page_label="2D, 1024², periodic"),
            Row("2d-2048", "planar-periodic", {"shape": (2048, 2048), "J": 9},
                page_label="2D, 2048², periodic"),
            Row("2d-batch-16x512", "planar-periodic", {}, batch=16,
                page_label="2D, a batch of 16 fields of 512²"),
        ]  # fmt: skip
    return out


def case_of(row: Row, cases: dict[str, Case]) -> Case:
    """The case of a row: the file's case itself, or its copy with the row's changes."""
    case = cases[row.base]
    if row.key == row.base and not row.changes:
        return case
    return dataclasses.replace(case, name=row.key, **row.changes)


def label_of(row: Row, case: Case) -> str:
    """The label of a row in the tables: the page's for a row that is not a case, else the
    case's name with its geometry and parameters."""
    if row.page_label:
        return row.page_label
    extra = ""
    if case.blocks:
        extra = f", blocks {'x'.join(case.blocks)}"
    elif case.healpix:
        extra = ", HEALPix"
    shape = "x".join(str(n) for n in case.shape)
    kind = f"{case.channels} ch" + (", masked" if case.mask_seed is not None else "")
    kind += ", default path" if case.defaults else ""
    return f"{case.name} ({shape}{extra}, J={case.J}, L={case.L}, {kind})"


def make_inputs(row: Row, case: Case, dtype: str) -> Inputs:
    """The inputs of a row, as ``write_inputs`` would write those of a case (the seeded field and
    second field in ``dtype``, the mask); a batch stacks fields of consecutive seeds,
    ``(B, Nc, ...)``."""
    fields = [input_field(case, case.seed + i) for i in range(row.batch)]
    targets = [input_field(case, case.target_seed + i) for i in range(row.batch)]
    return Inputs(
        case=case,
        dtype=dtype,
        field=np.concatenate(fields).astype(dtype),
        target_field=np.concatenate(targets).astype(dtype),
        mask=input_mask(case),
        digest="",
    )


class OracleTooSlowError(Exception):
    """The oracle took more than ``ORACLE_LIMIT`` seconds on a row that no harness check covers."""


def _alarm(signum: int, frame: FrameType | None) -> None:
    raise OracleTooSlowError


def check(
    row: Row, run: Any, statistics_: Any, loss_and_gradient: Any, inputs: Inputs
) -> dict[str, Any]:
    """The value check of a measure, as ``make bench`` with ``BENCH_CHECK=oracle`` does it."""
    from bench.__main__ import BenchError, check_against_oracle
    from bench._oracle import oracle_statistics

    began = time.perf_counter()
    limited = not row.covered
    try:
        if limited:
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(ORACLE_LIMIT)
        try:
            oracle = oracle_statistics(inputs.case, inputs)
        finally:
            if limited:
                signal.alarm(0)
        actual = run.arrays(statistics_, loss_and_gradient)
        found = check_against_oracle(inputs.case, actual, oracle, inputs.dtype)
    except OracleTooSlowError:
        return {
            "status": "not checked",
            "reason": f"the oracle took more than {ORACLE_LIMIT} s on this CPU; no harness "
            "check covers this row",
        }
    except BenchError as error:
        return {"status": "failed", "error": str(error), "seconds": time.perf_counter() - began}
    used = dict(found["tolerance_used"])
    shares = [v for v in used.values() if v is not None]
    return {
        "status": "passed",
        "largest_share": max(shares) if shares else None,
        "tolerance_used": used,
        "oracle_seconds": found["oracle_seconds"],
        "statistics": found["statistics"],
        "gradient": found["gradient"],
        "seconds": time.perf_counter() - began,
    }


def worker(args: argparse.Namespace) -> None:
    """One measure in this process (a row, a precision, a device): print its record as one JSON
    line, the last line of the output."""
    import torch

    from bench import _estel

    settings, cases = load_cases()
    row = next(r for r in rows(cases, args.quick) if r.key == args.row)
    case = case_of(row, cases)
    warmup = settings.warmup
    repeats = 2 if args.quick else settings.repeats
    cuda = args.device.startswith("cuda")
    versions = _estel.configure("torch", args.dtype, args.device, args.threads)

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    def memory() -> dict[str, float] | None:
        if not cuda:
            return None
        return {
            "max_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
            "max_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
        }

    if cuda:
        torch.zeros(1, device=args.device)  # the CUDA context is not part of any measure
        sync()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    inputs = make_inputs(row, case, args.dtype)

    build_memory: list[dict[str, float] | None] = []
    sync()
    began = time.perf_counter()
    run = _estel.Run(inputs, built=lambda: build_memory.append(memory()))
    sync()
    construct_seconds = time.perf_counter() - began  # build + first call + loss, all waited for
    live_after_build = torch.cuda.memory_allocated() / GIB if cuda else None

    def forward() -> Any:
        result = run.forward()
        sync()
        return result

    def gradient() -> Any:
        result = run.gradient()
        sync()
        return result

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    forward_runs, statistics_, forward_first = timed(forward, warmup, repeats)
    forward_memory = memory()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    gradient_runs, loss_and_gradient, gradient_first = timed(gradient, warmup, repeats)
    gradient_memory = memory()
    record: dict[str, Any] = {
        "row": row.key,
        "label": label_of(row, case),
        "dtype": args.dtype,
        "device": args.device,
        "threads": args.threads,
        "batch": row.batch,
        "is_case_of_file": row.key == row.base and not row.changes,
        "case": dataclasses.asdict(case),  # the parameters as run
        "input_shape": list(inputs.field.shape),
        "missing_pixels": None if inputs.mask is None else int(inputs.mask.sum()),
        "warmup": warmup,
        "repeats": repeats,
        "build_seconds": run.build_seconds,
        "construct_seconds": construct_seconds,
        "first_apply_seconds": run.first_apply_seconds,
        "forward_seconds": statistics.median(forward_runs),
        "forward_runs": forward_runs,
        "forward_first_seconds": forward_first,
        "gradient_seconds": statistics.median(gradient_runs),
        "gradient_runs": gradient_runs,
        "gradient_first_seconds": gradient_first,
        "memory_build": build_memory[0] if build_memory else None,
        "memory_forward": forward_memory,
        "memory_gradient": gradient_memory,
        "live_gib_after_build": live_after_build,
        "peak_rss_bytes": peak_rss_bytes(),
        "versions": versions,
        "tf32": {
            "cudnn": torch.backends.cudnn.allow_tf32,
            "matmul": torch.backends.cuda.matmul.allow_tf32,
        },
    }
    if cuda or args.check_cpu or args.quick:
        try:
            record["check"] = check(row, run, statistics_, loss_and_gradient, inputs)
        except Exception:  # a failure of the check itself is a result, not the end of the run
            record["check"] = {"status": "error", "error": traceback.format_exc()[-1500:]}
    else:
        record["check"] = {"status": "not checked", "reason": "CPU measure, without --check-cpu"}
    print(json.dumps(record))


def run_one(args: argparse.Namespace, row: str, dtype: str, device: str) -> dict[str, Any]:
    """The record of one measure, made by a fresh process of this module."""
    command = [
        sys.executable, "-m", "bench.gpu_timings", "--worker", "--row", row, "--dtype", dtype,
        "--device", device, "--threads", str(args.threads),
    ]  # fmt: skip
    for flag in ("quick", "check_cpu"):
        if getattr(args, flag):
            command.append("--" + flag.replace("_", "-"))
    done = subprocess.run(command, capture_output=True, text=True, cwd=REPO)
    if done.returncode != 0:
        tail = "\n".join((done.stdout + done.stderr).strip().splitlines()[-12:])
        return {"row": row, "dtype": dtype, "device": device, "failed": True, "error": tail}
    record: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    return record


def environment(threads: int) -> dict[str, Any]:
    """The machine: Python and library versions, the GPU, the CPU, the commit."""
    import torch

    import estel

    def run(*command: str) -> str:
        try:
            done = subprocess.run(list(command), capture_output=True, text=True)
        except OSError:
            return ""
        return done.stdout.strip()

    cuda = torch.cuda.is_available()
    properties = torch.cuda.get_device_properties(0) if cuda else None
    return {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),  # type: ignore[no-untyped-call]
        "cuda_available": cuda,
        "gpu": properties.name if properties else None,
        "gpu_memory_gib": round(properties.total_memory / GIB, 1) if properties else None,
        "driver": run("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader") or None,
        "cpu": _cpu_model(),
        "architecture": platform.machine(),
        "cores_os": os.cpu_count(),
        "cpu_threads_used": threads,
        "commit": run("git", "-C", str(REPO), "rev-parse", "HEAD") or "unknown",
        "worktree_changed": bool(run("git", "-C", str(REPO), "status", "--porcelain")),
        "statistics_reference": estel.STATISTICS_REFERENCE,
    }


# ------------------------------------------------------------------------------ the tables


def seconds(value: float | None) -> str:
    """A time with 3 significant digits, in s."""
    if value is None:
        return "-"
    return f"{value:.3g} s" if value < 100 else f"{value:.0f} s"


def gib(value: float | None) -> str:
    """A memory in GiB, 2 digits."""
    return "-" if value is None else f"{value:.2g}" if value >= 1 else f"{value:.2f}"


def find(records: list[dict[str, Any]], row: str, dtype: str, device: str) -> dict[str, Any] | None:
    """The record of a row, a precision and a device (``cuda`` or ``cpu``), or None."""
    for r in records:
        if (r["row"], r["dtype"], r["device"].split(":")[0]) == (row, dtype, device):
            return None if r.get("failed") else r
    return None


def table(records: list[dict[str, Any]], labels: dict[str, str], key: str, cpu: bool) -> str:
    """Case | float32, GPU | float32, CPU | float64, GPU | float64, CPU, the time ``key``."""
    columns = ["Case", "float32, GPU"] + (["float32, CPU"] if cpu else [])
    columns += ["float64, GPU"] + (["float64, CPU"] if cpu else [])
    lines = ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
    for row, label in labels.items():
        cells = [label]
        for dtype in DTYPES:
            for device in ("cuda", "cpu") if cpu else ("cuda",):
                record = find(records, row, dtype, device)
                cells.append(seconds(record[key]) if record else "-")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def memory_table(records: list[dict[str, Any]], labels: dict[str, str], stage: str) -> str:
    """The peak GPU memory, as allocated and as reserved, float32 / float64, in GiB."""
    lines = [
        "| Case | allocated, float32 / float64 | reserved, float32 / float64 |",
        "| --- | --- | --- |",
    ]
    for row, label in labels.items():
        cells = [label]
        for field in ("max_allocated_gib", "max_reserved_gib"):
            parts = []
            for dtype in DTYPES:
                record = find(records, row, dtype, "cuda")
                parts.append(gib(record[stage][field]) if record and record.get(stage) else "-")
            cells.append(" / ".join(parts) + " GiB")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_table(records: list[dict[str, Any]], labels: dict[str, str]) -> str:
    """The build of the operator and the first call of the gradient, on the GPU."""
    lines = [
        "| Case | build, float32 | build, float64 | first call, float32 | first call, float64 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row, label in labels.items():
        cells = [label]
        for key in ("build_seconds", "gradient_first_seconds"):
            for dtype in DTYPES:
                record = find(records, row, dtype, "cuda")
                cells.append(seconds(record[key]) if record else "-")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def check_table(records: list[dict[str, Any]], labels: dict[str, str]) -> str:
    """The checks: for each row and precision, the verdict, the largest share of the tolerance
    used and the time of the oracle."""
    lines = [
        "| Case | device | dtype | check | largest share | oracle (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row, label in labels.items():
        for r in records:
            if r["row"] != row or r.get("failed"):
                continue
            c = r["check"]
            share, oracle = c.get("largest_share"), c.get("oracle_seconds")
            lines.append(
                f"| {label} | {r['device']} | {r['dtype']} | {c['status']} | "
                f"{'-' if share is None else f'{share:.3g}'} | "
                f"{'-' if oracle is None else f'{oracle:.1f}'} |"
            )
    return "\n".join(lines)


def results_file(gpu: str | None, quick: bool) -> Path:
    """``bench/results/<date>-<gpu>-gpu.json``, with ``-2``, ``-3``... when that file exists: a
    result is never overwritten. A ``--quick`` run writes to ``bench/results/.work/``, which git
    ignores."""
    machine = re.sub(r"[^a-z0-9]+", "-", (gpu or "cpu").lower()).strip("-") + "-gpu"
    directory = REPO / "bench" / "results" / (".work" if quick else "")
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.date.today().isoformat()}-{machine}"
    path = directory / f"{stem}.json"
    count = 1
    while path.exists():
        count += 1
        path = directory / f"{stem}-{count}.json"
    return path


def main(argv: list[str] | None = None) -> int:
    """Measure and check every row, print the tables, write the results."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cpu", action="store_true", help="also the CPU columns of this machine")
    parser.add_argument("--quick", action="store_true", help="small versions, 2 timed runs")
    parser.add_argument("--check-cpu", action="store_true", help="also check the CPU measures")
    parser.add_argument("--threads", type=int, default=None,
                        help="CPU threads (default: those of cases.toml)")  # fmt: skip
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="the results file (default: bench/results/<date>-<gpu>-gpu.json)",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--row", help=argparse.SUPPRESS)
    parser.add_argument("--dtype", help=argparse.SUPPRESS)
    parser.add_argument("--device", default="cpu", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    settings, cases = load_cases()
    if args.threads is None:
        args.threads = settings.threads
    if args.worker:
        worker(args)
        return 0

    env = environment(args.threads)
    print("ENVIRONMENT")
    for key, value in env.items():
        print(f"  {key}: {value}")
    all_rows = rows(cases, args.quick)
    labels = {r.key: label_of(r, case_of(r, cases)) for r in all_rows}
    cuda_ok = bool(env["cuda_available"])
    devices = (["cuda"] if cuda_ok else []) + (["cpu"] if args.cpu or args.quick else [])
    plan = [(row, dtype, device) for device in devices for row in all_rows for dtype in DTYPES]
    plan.sort(key=lambda item: item[2] == "cuda")  # the CPU part first: a missing GPU stops last
    print(f"\n{len(plan)} measures, one process each (build, forward, gradient, check).\n")
    records: list[dict[str, Any]] = []
    for row, dtype, device in plan:
        began = time.perf_counter()
        record = run_one(args, row.key, dtype, device)
        records.append(record)
        if record.get("failed"):
            print(f"{row.key:22}{dtype:9}{device:5} FAILED:\n{record['error']}")
            continue
        peak = record["memory_gradient"]
        extra = (
            f"  peak {peak['max_allocated_gib']:.2f} / {peak['max_reserved_gib']:.2f} GiB"
            if peak
            else ""
        )
        c = record["check"]
        share = c.get("largest_share")
        verdict = c["status"] + ("" if share is None else f" (share {share:.3g})")
        print(
            f"{row.key:22}{dtype:9}{device:5} build {record['build_seconds']:7.3f} s  "
            f"forward {record['forward_seconds']:8.4f} s  "
            f"forward+gradient {record['gradient_seconds']:8.4f} s{extra}  "
            f"check: {verdict}   [{time.perf_counter() - began:.0f} s]"
        )

    show_cpu = bool(args.cpu or args.quick)
    print("\nTABLE: the forward pass with the gradient of the loss, median of runs")
    print(table(records, labels, "gradient_seconds", show_cpu))
    print("\nTABLE: the forward pass alone")
    print(table(records, labels, "forward_seconds", show_cpu))
    if cuda_ok:
        print("\nTABLE: peak GPU memory of the forward pass with the gradient")
        print(memory_table(records, labels, "memory_gradient"))
        print("\nTABLE: peak GPU memory of the forward pass alone")
        print(memory_table(records, labels, "memory_forward"))
        print("\nTABLE: building the operator, and the first call of the gradient (GPU)")
        print(build_table(records, labels))
    print("\nTABLE: the checks against the oracle (share 1 = the tolerance of [rounding.<dtype>])")
    print(check_table(records, labels))

    failed = [r for r in records if r.get("failed")]
    ran = [r for r in records if not r.get("failed")]
    wrong = [r for r in ran if r["check"]["status"] in ("failed", "error")]
    unchecked = [r for r in ran if r["check"]["status"] == "not checked" and r["device"] != "cpu"]
    passed = [r for r in ran if r["check"]["status"] == "passed"]
    print("\nSUMMARY OF THE CHECKS")
    print(f"  {len(passed)} of {len(ran)} measures passed their check.")
    for r in wrong:
        error = r["check"].get("error", "")[:600]
        print(f"  FAILED: {r['row']} {r['dtype']} {r['device']}: {error}")
    for r in unchecked:
        print(f"  not checked: {r['row']} {r['dtype']} {r['device']}: {r['check']['reason']}")
    if failed:
        print(f"  {len(failed)} measures did not run (see above).")
    document = {
        "environment": env,
        "quick": args.quick,
        "oracle_limit_seconds_for_rows_without_harness_check": ORACLE_LIMIT,
        "records": records,
    }
    output = args.output or results_file(env["gpu"], args.quick)
    output.write_text(json.dumps(document, indent=2) + "\n")
    print(f"\nWrote {output}")
    if not cuda_ok:
        print(
            "\nERROR: CUDA is not available (torch.cuda.is_available() is False): no GPU column "
            "was measured. Check that the session has a GPU (nvidia-smi) and that the "
            "environment has the CUDA build of PyTorch, then run again."
        )
        return 1
    return 2 if (failed or wrong) else 0


if __name__ == "__main__":
    sys.exit(main())
