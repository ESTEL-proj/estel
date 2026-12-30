"""Shared test configuration: backends, dtypes, the two tiers and their time budget.

**Tiers** (reference, §5.4 and §6.1), chosen with ``--tier``:

- ``full``, the default of a bare ``pytest`` (``make check-full``; CI on ``main``, nightly, and on
  a pull request labelled ``full-ci``): every test, in float32 and float64.
- ``fast`` (``make check``; CI on every other pull request): the tests not marked ``slow`` or
  ``serial``. On PyTorch, all of them in float64, and those marked ``dtype`` in float32 too. On
  the experimental JAX backend, only those marked ``jax_smoke``, in float64. The tests of the
  check tools (``tests/tools/``) run only when the change touches ``tools/``, ``tests/tools/`` or
  ``pyproject.toml`` (``TOOLS_INPUTS``, against ``ESTEL_TEST_BASE``, ``origin/main`` by default):
  every pull request runs the tools themselves on the repository (``make check-tools``).

**Time budget of the fast tier.** A test of the fast tier that takes more than 1 second (set-up
and call; ``FAST_TEST_BUDGET``) fails: make it faster, on smaller data, or mark it ``slow`` with
the reason in its docstring (a sentence starting with ``Slow:``). The time is CPU time, the test's
subprocesses included, so that the other workers' load does not count; a wall-time limit five
times larger catches a test that waits. CI enforces the budget; elsewhere a test fails at twice it
(``LOCAL_BUDGET_FACTOR``) and the summary lists those in between. On JAX the times are only
reported (see ``FAST_TEST_BUDGET``). Every test marked ``slow`` needs that sentence, in its own
docstring or in that of its class or module; collection fails otherwise. ``make check`` and CI
also check the wall time of the whole fast tier.

**Backends and dtypes.** ``ESTEL_TEST_BACKEND`` names the backend of a run
(``tests/_backends.py``): one backend per process, since the backend and JAX's 64-bit mode are
process-wide. Both dtypes run in the same process: the ``dtype`` fixture is parametrised (reference,
§3.1, rule 7), so a test that does not take it runs once. ``ESTEL_TEST_DTYPE=float32`` or
``float64`` restricts a full-tier run to one dtype, as the JAX jobs of CI do.

**Passes** (task T0.7): the tests run in parallel, in ``pytest-xdist`` workers
(``-n auto -m "not serial"``), then, in the full tier, the tests marked ``serial`` alone, in one
process (``-p no:xdist -m serial``). Mark ``serial`` a test that starts fresh processes or switches
a process-wide setting, such as JAX's 64-bit mode, with the reason in its docstring, its class's
or its module's (a sentence starting with ``Serial:``); collection fails otherwise. The fast tier
has no serial pass: a pytest process of its own costs more than its tests.
"""

from __future__ import annotations

import functools
import gc
import importlib.metadata
import importlib.util
import math
import os
import re
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Generator, Iterable
from pathlib import Path
from typing import Any

# One thread for NumPy's linear algebra, set before NumPy is imported, in every process of the
# run. The tests run on small arrays, where threads do not help; and on Linux the idle threads of
# OpenBLAS spin between two calls, which the CPU time of the per-test budget counts: a spec parity
# case, whose oracle is NumPy, measured 1.0 s of CPU for 0.34 s of wall time on CI's four cores,
# over its budget, with PyTorch on one thread or not. A value already set is kept.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pytest

from estel.backend._protocol import Backend
from estel.backend._registry import set_backend
from tests import _xdist_groups
from tests._backends import backend_name, make_backend

DTYPES = ("float32", "float64")
TIERS = ("fast", "full")
# Budget of a fast-tier test, set-up and call (reference, §5.4): seconds of CPU time, its
# subprocesses included, which the other workers do not inflate; and a limit on wall time, for a
# test that waits rather than computes. It is enforced on PyTorch, where every test runs. On the
# experimental JAX backend, which runs eagerly op by op, the first operator of a process compiles
# or loads one executable per operation: a parity case takes 1 to 3 s with JAX's compilation cache
# and 10 to 20 s without it (after a change of uv.lock). There the times are only reported; the
# same tests meet the budget on PyTorch, and the JAX job has its own total budget in CI.
FAST_TEST_BUDGET = 1.0
WALL_LIMIT_FACTOR = 5
# CI is the reference machine of the budget: its runners have equal cores. A laptop with
# efficiency cores measures the same test up to three times longer under load, so outside CI
# (``CI`` unset) a test fails at twice its budget, and the summary lists those between the two.
LOCAL_BUDGET_FACTOR = 2
SLOW_REASON = "Slow:"
SERIAL_REASON = "Serial:"
REPO = Path(__file__).resolve().parents[1]
# Size limit of JAX's compilation cache when the worktrees of a machine share it
# (``_persistent_jax_cache``); the fast tier writes about 5 MB.
JAX_CACHE_MAX_BYTES = 2 * 1024**3

# What the tests of tests/tools/ test: the fast tier runs them only when the change touches it.
TOOLS_INPUTS = ("tools", "tests/tools", "pyproject.toml")
_SETUP_DURATION = pytest.StashKey[float]()
_CPU = pytest.StashKey[float]()
_RUN_DTYPE_TESTS = pytest.StashKey[set[str]]()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--tier",
        choices=TIERS,
        default="full",
        help="fast: the tests of a pull request (make check); full: every test (make check-full).",
    )


def _tier(config: pytest.Config) -> str:
    tier: str = config.getoption("--tier")
    return tier


def _run_dtypes() -> tuple[str, ...]:
    value = os.environ.get("ESTEL_TEST_DTYPE")
    if value is None:
        return DTYPES
    if value not in DTYPES:
        raise pytest.UsageError(
            f"ESTEL_TEST_DTYPE={value!r}: set it to one of {DTYPES}, or unset it to run both."
        )
    return (value,)


def _shard() -> tuple[int, int] | None:
    """``ESTEL_TEST_SHARD=i/n``: this run is part ``i`` of ``n`` of the full tier (task T2.17).
    CI splits the JAX run of the full tier this way, float64 into eleven jobs and float32 into
    seven, each under its time limit. The parts are disjoint and together hold every test, when
    they collect the same tests, as the jobs of one commit do (``shard_of``). The tests marked
    ``serial`` are few and run in every part."""
    value = os.environ.get("ESTEL_TEST_SHARD")
    if not value:
        return None
    index, _, count = value.partition("/")
    if not (index.isdigit() and count.isdigit() and 1 <= int(index) <= int(count)):
        raise pytest.UsageError(
            f"ESTEL_TEST_SHARD={value!r}: write it i/n with 1 <= i <= n, for example 1/2, or "
            "unset it to run every test."
        )
    return int(index), int(count)


def shard_of(nodeids: Iterable[str], count: int) -> dict[str, int]:
    """The part, from 1 to ``count``, of each test of a run: the tests, sorted by ID, are dealt
    to the parts in turn. The expensive tests are cases of a few functions, neighbours in this
    order, so each part gets its share of them, where a checksum of the ID leaves it to chance.
    A new test needs nothing: it takes its place in the order, and may move others to another
    part."""
    return {nodeid: rank % count + 1 for rank, nodeid in enumerate(sorted(set(nodeids)))}


def _is_worker_or_alone(config: pytest.Config) -> bool:
    """True in a process that runs tests: an xdist worker, or a run without workers."""
    return hasattr(config, "workerinput") or not getattr(config.option, "numprocesses", None)


def pytest_configure(config: pytest.Config) -> None:
    """Set up the backend of the run, before any test creates an array."""
    try:
        name = backend_name()
        dtypes = _run_dtypes()
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error
    if _tier(config) == "fast" and dtypes != DTYPES:
        raise pytest.UsageError(
            "The fast tier chooses its dtypes itself (float64, and float32 for the tests marked "
            "dtype): unset ESTEL_TEST_DTYPE, or run --tier full."
        )
    shard = _shard()  # checked here, before the collection
    if _tier(config) == "fast" and shard is not None:
        raise pytest.UsageError(
            "ESTEL_TEST_SHARD splits the full tier only: unset it, or run --tier full."
        )
    if _tier(config) == "fast":
        _tools_changed()  # once, here: xdist workers inherit the answer
    # Two independent computations of ESTEL that disagree fail the test that meets them: the
    # low-pass terms that are 0 whatever the data (maths.md M-LOWPASS; decided 17 December 2026).
    config.addinivalue_line(
        "filterwarnings", "error::estel.scattering._zero_terms.InternalInconsistencyWarning"
    )
    # pytest-xdist 3.8.0 and pytest 9.2.0: without it, --dist loadgroup splits every group.
    config.pluginmanager.register(_xdist_groups, "estel-xdist-groups")
    _one_thread_per_worker(name)
    if name == "jax":
        # JAX keeps float64 only in its process-wide 64-bit mode, which the backend never
        # switches itself (issue #10); the JAX run switches it on at start, for both dtypes.
        # Every primitive takes an explicit dtype, so float32 tests stay in float32.
        import jax

        jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
        _persistent_jax_cache(config)
    # Operators read the default backend when they are built (issue #39): make it the run's.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the experimental-JAX warning
        set_backend(name)
    if _is_worker_or_alone(config):
        _warm_up(make_backend(name))


@pytest.hookimpl(optionalhook=True)  # a hook of pytest-xdist, absent with -p no:xdist
def pytest_xdist_auto_num_workers(config: pytest.Config) -> int | None:
    """The workers of ``-n auto``. On Apple silicon, one per performance core in both tiers, since
    workers on the efficiency cores slow the run down. Elsewhere, in the fast tier, one per
    physical core, not one per logical CPU: two workers on the two hyperthreads of a core share
    it, and the CPU time of each test, which the per-test budget measures, grows; on CI's
    runners, 4 vCPUs, 4 workers took the CPU time of the fast tier from 139 s (one process) to
    169 to 216 s, and tests near 1 s crossed it. On Linux the physical cores come from
    ``/proc/cpuinfo`` (``_physical_cores``); where it cannot tell, the count is pytest-xdist's
    own. The full tier keeps pytest-xdist's own count, one worker per logical CPU: it has no
    per-test budget, and there the hyperthreads add throughput (4 workers each about 88 % busy on
    CI's JAX parts, which come near their limit of 15 minutes; decided 20 December 2026). On
    PyTorch, in both tiers, whether or not the tools changed: since the group LF57, LF33, LF6 and
    LF60 the fast tier's tests take about 140 s of CPU on CI, far more than the start-up of a
    worker (importing PyTorch and its first gradient, about 6 s; reference, §5.4, and the decision
    of 20 December 2026 in ``docs/reference/decisions.md``). The fast tier on JAX gets none: its
    few smoke tests take less than the start-up of a worker, so one process is the fastest. A
    number of workers given explicitly bypasses this hook: CI's job "make check (jax)" runs one
    worker per CPU (``PYTEST_WORKERS``, ``.github/workflows/tier0.yml``), whose workers share the
    compilations of a cold cache."""
    if _tier(config) == "fast" and backend_name() == "jax":
        return 0
    if sys.platform == "darwin":
        cores = subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if cores.isdigit():
            return int(cores)
    if _tier(config) == "fast" and sys.platform.startswith("linux"):
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text()
        except OSError:
            return None
        physical = _physical_cores(cpuinfo)
        if physical is not None and hasattr(os, "sched_getaffinity"):
            physical = min(physical, len(os.sched_getaffinity(0)))  # the CPUs this process may use
        return physical
    return None  # pytest-xdist's own count


def _physical_cores(cpuinfo: str) -> int | None:
    """The number of physical cores in the text of ``/proc/cpuinfo``: its distinct pairs of
    ``physical id`` and ``core id``, which the hyperthreads of one core share. None when it does
    not list them (some ARM kernels, some virtual machines)."""
    cores: set[tuple[str, str]] = set()
    for block in cpuinfo.split("\n\n"):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            key, _, value = line.partition(":")
            fields[key.strip()] = value.strip()
        if "core id" in fields:
            cores.add((fields.get("physical id", "0"), fields["core id"]))
    return len(cores) or None


def _tools_changed() -> bool:
    """Whether the working tree differs from ``ESTEL_TEST_BASE`` (``origin/main`` by default) in
    ``TOOLS_INPUTS``, untracked files included; when git cannot say, it counts as changed. The
    answer is kept in ``ESTEL_TOOLS_CHANGED``, which also forces it (``1`` or ``0``)."""
    known = os.environ.get("ESTEL_TOOLS_CHANGED")
    if known in ("0", "1"):
        return known == "1"
    base = os.environ.get("ESTEL_TEST_BASE", "origin/main")
    try:
        diff = subprocess.run(
            ["git", "diff", "--quiet", base, "--", *TOOLS_INPUTS],
            cwd=REPO,
            capture_output=True,
            check=False,
        )
        new = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "--", *TOOLS_INPUTS],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        changed = True
    else:
        changed = diff.returncode != 0 or new.returncode != 0 or bool(new.stdout.strip())
    os.environ["ESTEL_TOOLS_CHANGED"] = "1" if changed else "0"
    return changed


def _persistent_jax_cache(config: pytest.Config) -> None:
    """Keep what XLA compiles, so that the other workers of the run, and the next runs, load it
    instead of compiling it again: locally the JAX fast tier takes 9 s instead of 40. It changes
    no result: the cache only skips compilations, whose output is the same, and JAX names each
    entry by a hash of the program, of its own version and of XLA's flags, so an entry is never
    read for another program.

    Where: under ``ESTEL_CACHE_DIR`` when it is set and not empty, as ``make`` sets it outside CI
    (``~/.cache/estel`` by default), shared by every worktree of the machine, so that the first
    run of a new worktree compiles nothing the others have compiled (task T2.17); the cache is
    then bounded (``JAX_CACHE_MAX_BYTES``, the least recently used entries leave first), which
    also makes JAX lock it, since several sessions may write it at once. Otherwise in
    ``.pytest_cache``. In CI it starts empty in each job, since XLA compiles for the host's CPU,
    JAX keys each entry on it, and GitHub's runners mix many CPU types; the workers of a job
    still share it."""
    import jax

    shared = os.environ.get("ESTEL_CACHE_DIR")
    if shared:
        directory = Path(shared).expanduser() / "jax-compilation-cache"
        directory.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_max_size", JAX_CACHE_MAX_BYTES)  # type: ignore[no-untyped-call]
    else:
        cache = getattr(config, "cache", None)  # absent with -p no:cacheprovider
        if cache is None:
            return
        directory = cache.mkdir("jax-compilation-cache")
    jax.config.update("jax_compilation_cache_dir", str(directory))  # type: ignore[no-untyped-call]
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)  # type: ignore[no-untyped-call]
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)  # type: ignore[no-untyped-call]


def _one_thread_per_worker(name: str) -> None:
    """Compute on one thread in each xdist worker: with ``-n auto`` each worker would otherwise
    start one compute thread per CPU, and the workers would slow each other down. On JAX, in every
    process of the run, workers or not: XLA's flags are part of the key of JAX's compilation
    cache, so every run, of either tier, with or without workers, uses the same flags, and the
    runs that share a cache (``_persistent_jax_cache``) load what the others compiled. On JAX
    also, with a jaxlib older than 0.12, XLA fuses no operation through YNNPACK, unless
    ``XLA_FLAGS`` already sets ``--xla_cpu_experimental_ynn_fusion_type`` (issue #416)."""
    if name == "torch":
        if "PYTEST_XDIST_WORKER" not in os.environ:
            return
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    else:
        # Read by XLA when JAX starts its CPU client, at the first array (_warm_up).
        flags = os.environ.get("XLA_FLAGS", "")
        if "--xla_cpu_experimental_ynn_fusion_type" not in flags and _jaxlib_before(0, 12):
            # With jaxlib 0.10.2, the newest for Python 3.11, float32 programs crash inside
            # YNNPACK's transpose on CI's AMD EPYC 7763 runners; jaxlib 0.12.0.1 does not (issue
            # #416). The empty list fuses nothing through YNNPACK.
            flags += " --xla_cpu_experimental_ynn_fusion_type="
        # Last: XLA ignores every flag after the first word without "--".
        flags += " --xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
        os.environ["XLA_FLAGS"] = flags.strip()


def _jaxlib_before(major: int, minor: int) -> bool:
    """Whether the installed jaxlib is older than ``major.minor``, read from its metadata without
    importing JAX, whose flags are not set yet. False when jaxlib is not installed."""
    try:
        version = importlib.metadata.version("jaxlib")
    except importlib.metadata.PackageNotFoundError:
        return False
    found = re.match(r"(\d+)\.(\d+)", version)
    if found is None:
        raise RuntimeError(
            f"jaxlib's version {version!r} does not start with MAJOR.MINOR; reinstall jaxlib "
            "(uv sync --locked)."
        )
    return (int(found[1]), int(found[2])) < (major, minor)


def _warm_up(backend: Backend) -> None:
    """Pay once per process, before the first test, what the first call of a backend costs:
    PyTorch imports ``torch.func`` and JAX starts its CPU client on first use. Otherwise the
    first test of each worker would carry it, and the time budget would fail at random. A PyTorch
    run also imports JAX, if installed, which the tests that select it need; it does not start
    JAX, whose 64-bit mode those tests set."""
    x = backend.asarray(np.ones(4), "float64")
    backend.value_and_grad(lambda a: backend.xp.sum(a * a))(x)
    if backend.name != "jax" and importlib.util.find_spec("jax") is not None:
        importlib.import_module("estel.backend.jax._primitives")


def once(function: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
    """``function``, a pure function that returns an array, computed once per process for each
    value of its arguments. Each call returns an array of its own, so that a caller that changes it
    changes no other's; an error is raised again at each call, never kept. A call with an argument
    that cannot be hashed, such as a list, is computed each time."""
    kept = functools.lru_cache(maxsize=None, typed=True)(function)

    @functools.wraps(function)
    def call(*args: Any, **kwargs: Any) -> np.ndarray:
        try:
            hash((args, *kwargs.values()))
        except TypeError:
            return function(*args, **kwargs)
        return kept(*args, **kwargs).copy()

    return call


@pytest.fixture(scope="session", autouse=True)
def _tables_once(pytestconfig: pytest.Config) -> Generator[None, None, None]:
    """In the fast tier, compute once per process two tables that depend on a few integers and
    never on the data, and that its tests asked for thousands of times, about a tenth of its CPU
    time: the 2D wavelet bank that every operator builds, by FFTs of 256 x 256 whatever the
    data, and the padded fraction of the oracle's crop (M-CROP). ESTEL's and the oracle's own
    functions compute them (``once``), so a fault in either is seen as before. The full tier
    computes them at every call. A test that changes what these functions read (none does) must
    replace the function too."""
    if _tier(pytestconfig) != "fast":
        yield
        return
    from estel._spec import cartesian
    from estel.wavelets import _banks_cartesian

    with pytest.MonkeyPatch.context() as patch:
        for module, name in (
            (_banks_cartesian, "bump_steerable_2d"),
            (cartesian, "spec_padded_fraction_cartesian"),
        ):
            patch.setattr(module, name, once(getattr(module, name)))
        yield


def _parametrized_names(metafunc: pytest.Metafunc) -> set[str]:
    names: set[str] = set()
    for mark in metafunc.definition.iter_markers("parametrize"):
        argnames = mark.args[0] if mark.args else mark.kwargs["argnames"]
        if isinstance(argnames, str):
            argnames = [name.strip() for name in argnames.split(",")]
        names.update(argnames)
    return names


@pytest.hookimpl(trylast=True)  # after the parametrize marks: the dtype ends the test ID
def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrise the ``dtype`` fixture with the dtypes of the run. A test that parametrises
    ``dtype`` itself keeps its own values, in every tier."""
    if "dtype" not in metafunc.fixturenames or "dtype" in _parametrized_names(metafunc):
        return
    metafunc.config.stash.setdefault(_RUN_DTYPE_TESTS, set()).add(metafunc.definition.nodeid)
    metafunc.parametrize("dtype", _run_dtypes())


def _is_float32_outside_the_fast_tier(item: pytest.Item, jax: bool) -> bool:
    """A float32 case of the run's dtypes: on JAX, whose smoke subset runs in float64 only; on
    PyTorch, of a test not marked ``dtype`` (on the function, its class or module, or the
    ``pytest.param`` of the case)."""
    callspec = getattr(item, "callspec", None)
    if callspec is None or callspec.params.get("dtype") != "float32":
        return False
    function = item.nodeid.split("[", 1)[0]
    if function not in item.config.stash.get(_RUN_DTYPE_TESTS, set()):
        return False
    return jax or item.get_closest_marker("dtype") is None


def _has_reason(item: pytest.Item, reason: str) -> bool:
    """Whether the docstring of the test, its class or its module holds ``reason``."""
    for node in item.listchain():
        obj = getattr(node, "obj", None)
        if obj is not None and reason in (getattr(obj, "__doc__", None) or ""):
            return True
    return False


# The marks that take a test out of the fast tier, the start of the sentence that says why, and
# what it says (reference, §5.4).
_REASONS = (
    ("slow", SLOW_REASON, "why it cannot run in under a second on smaller data"),
    (
        "serial",
        SERIAL_REASON,
        "why it must run alone, outside the xdist workers: it starts fresh processes or switches "
        "a process-wide setting",
    ),
)


def without_reason(items: list[pytest.Item]) -> str | None:
    """The error for the tests marked ``slow`` or ``serial`` without the sentence that says why
    (``_REASONS``), the first mark that has some; None when every one says why."""
    for marker, reason, what in _REASONS:
        missing = [
            item.nodeid
            for item in items
            if item.get_closest_marker(marker) and not _has_reason(item, reason)
        ]
        if missing:
            return (
                f"Marked {marker} without a reason: {', '.join(sorted(missing))}. Add a sentence "
                f"starting with {reason!r} to the docstring of the test (or of its class or "
                f"module) that says {what} (reference, §5.4)."
            )
    return None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Check that every slow or serial test says why; in the fast tier, keep only the tests of
    the tier; in a part of the full tier (``ESTEL_TEST_SHARD``), only the tests of the part."""
    error = without_reason(items)
    if error is not None:
        raise pytest.UsageError(error)
    if _tier(config) != "fast":
        shard = _shard()
        if shard is not None:
            index, count = shard
            part = shard_of(
                (item.nodeid for item in items if not item.get_closest_marker("serial")), count
            )
            away = [item for item in items if part.get(item.nodeid, index) != index]
            if away:
                config.hook.pytest_deselected(items=away)
                items[:] = [item for item in items if part.get(item.nodeid, index) == index]
        return
    jax = backend_name() == "jax"
    tools = _tools_changed()
    kept: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        out = (
            item.get_closest_marker("slow") is not None
            or item.get_closest_marker("serial") is not None
            or (jax and item.get_closest_marker("jax_smoke") is None)
            or (not tools and item.path.is_relative_to(REPO / "tests" / "tools"))
            or _is_float32_outside_the_fast_tier(item, jax)
        )
        (deselected if out else kept).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept
    if jax:
        # The parity case first: without JAX's compilation cache it takes about 10 s, so xdist
        # workers run the conformance suite beside it rather than after it.
        items.sort(key=lambda item: not item.path.is_relative_to(REPO / "tests" / "parity"))


def _cpu_seconds() -> float:
    """CPU time of this process and of the subprocesses it has waited for."""
    times = os.times()
    return times.user + times.system + times.children_user + times.children_system


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, None, None]:
    """Refuse to run a ``serial`` test in an xdist worker, where other tests run beside it; time
    the set-up for the budget."""
    if item.get_closest_marker("serial") and "PYTEST_XDIST_WORKER" in os.environ:
        pytest.fail(
            f"{item.nodeid} is marked serial and must run alone: run the parallel pass with "
            '-m "not serial" and this test with -p no:xdist -m serial, as `make test` does.',
            pytrace=False,
        )
    start = _cpu_seconds()
    try:
        return (yield)
    finally:
        item.stash[_CPU] = _cpu_seconds() - start


def pytest_runtest_teardown(item: pytest.Item) -> None:
    """In a JAX run, drop the compiled programs JAX keeps in memory, after each test (task
    T2.17). JAX keeps every program it compiles for the life of the process, and a worker runs
    hundreds of tests, each with its own plans and shapes: four workers reached the 16 GB of
    CI's runners, which stopped the full tier. The programs stay in the compilation cache on
    disk (``_persistent_jax_cache``), so the next test loads those it needs instead of compiling
    them again. It changes no result. Clearing every ten tests lowered no peak. Full tier only:
    the fast tier's JAX run is a few small tests, where loading every program again would double
    its time (4 s to 9 s) for no need."""
    if backend_name() == "jax" and _tier(item.config) == "full":
        import jax

        jax.clear_caches()  # type: ignore[no-untyped-call]
        gc.collect()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, None, None]:
    start = _cpu_seconds()
    try:
        return (yield)
    finally:
        item.stash[_CPU] = item.stash.get(_CPU, 0.0) + _cpu_seconds() - start


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """In the fast tier, fail a passing test over its budget: ``FAST_TEST_BUDGET`` seconds of CPU
    time (set-up and call, its subprocesses included), so that the load of the other workers does
    not count, or ``WALL_LIMIT_FACTOR`` times as much wall time, for a test that waits."""
    report = yield
    if report.when == "call":
        # On the call report for the summary line; on the item for --junitxml, which reads it.
        cpu_seconds = ("cpu_seconds", item.stash.get(_CPU, 0.0))
        report.user_properties.append(cpu_seconds)
        item.user_properties.append(cpu_seconds)
    if _tier(item.config) != "fast" or item.get_closest_marker("slow"):
        return report
    if report.when == "setup":
        item.stash[_SETUP_DURATION] = report.duration
    elif report.when == "call" and report.passed:
        cpu = item.stash.get(_CPU, 0.0)
        wall = item.stash.get(_SETUP_DURATION, 0.0) + report.duration
        budget = FAST_TEST_BUDGET
        if backend_name() == "jax":
            limit = math.inf  # reported, not enforced: see FAST_TEST_BUDGET
        else:
            limit = budget if os.environ.get("CI") else LOCAL_BUDGET_FACTOR * budget
        if budget < cpu <= limit:
            report.user_properties.append(("over_budget", cpu))
        if cpu > limit or wall > WALL_LIMIT_FACTOR * limit:
            report.outcome = "failed"
            report.longrepr = (
                f"{item.nodeid} took {cpu:.2f} s of CPU time and {wall:.2f} s of wall time: over "
                f"the budget of a fast-tier test, {budget:.0f} s of CPU time (here {limit:.0f} s) "
                f"and {WALL_LIMIT_FACTOR * limit:.0f} s of wall time (reference, §5.4). Make it "
                "faster, on the smallest data that exercises the behaviour, or mark it slow with "
                f"a sentence starting with {SLOW_REASON!r} in its docstring that says why; it then "
                "runs in the full tier only (make check-full)."
            )
    return report


class _Totals:
    """The time of the run's tests, for its summary line."""

    def __init__(self) -> None:
        self.start = time.perf_counter()
        self.tests = 0
        self.wall = 0.0
        self.cpu = 0.0
        self.slowest: tuple[float, str] = (0.0, "")
        self.over_budget: list[str] = []

    def add(self, report: pytest.TestReport) -> None:
        self.wall += report.duration
        if report.when == "call":
            self.tests += 1
            cpu = 0.0
            for key, value in report.user_properties:
                if key == "cpu_seconds" and isinstance(value, float):
                    cpu += value
                if key == "over_budget" and isinstance(value, float):
                    self.over_budget.append(f"{report.nodeid} ({value:.2f} s)")
            self.cpu += cpu
            self.slowest = max(self.slowest, (cpu, report.nodeid))


_TOTALS = _Totals()


class _ReferenceErrors:
    """The largest errors of the reference tests (``tests/reference/test_reference.py``, and
    ``test_synthesis.py`` for the synthesis references), per backend, row of
    ``tests/tolerances.toml`` (of its table ``reference`` or ``synthesis``) and family, which
    the full tier prints for the calibration of the tolerances (``docs/policy/TOLERANCES.md``):
    a CI run's maxima are read in its log, on the lines starting with ``REFERENCE_ERRORS``."""

    MEASURES = ("used", "max_abs", "max_rel")

    def __init__(self) -> None:
        self.worst: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = {}

    def add(self, report: pytest.TestReport) -> None:
        if report.when != "call":
            return
        for key, value in report.user_properties:
            if key != "reference_errors" or not isinstance(value, list):
                continue
            for found in value:
                table = f"{found.get('table', 'reference')}.{found['dtype']}"
                row = (found["backend"], table, found["device"], found["family"])
                slot = self.worst.setdefault(row, {})
                for measure in self.MEASURES:
                    if measure not in slot or found[measure] > slot[measure][measure]:
                        slot[measure] = found

    def lines(self) -> list[str]:
        """One line per backend, row and family: the largest share of the tolerance used,
        ``|error| / (atol + rtol |reference|)``, and the largest absolute and relative errors,
        each with the comparison and the index where it occurs."""
        out = []
        for (backend, table, device, family), slot in sorted(self.worst.items()):
            used, absolute, relative = (slot[m] for m in self.MEASURES)
            out.append(
                f"REFERENCE_ERRORS {backend} {table}.{device} {family}: "
                f"used {used['used']:.3g} of rtol {used['rtol']:g}, atol {used['atol']:g} "
                f"({used['comparison']} {tuple(used['used_at'])}, |error| "
                f"{used['used_error']:.3g}, |reference| {used['used_reference']:.3g}); "
                f"|error| at most {absolute['max_abs']:.3g} ({absolute['comparison']} "
                f"{tuple(absolute['abs_at'])}); relative at most {relative['max_rel']:.3g} "
                f"({relative['comparison']} {tuple(relative['rel_at'])})"
            )
        return out


_REFERENCE_ERRORS = _ReferenceErrors()


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    _TOTALS.add(report)
    _REFERENCE_ERRORS.add(report)


def _shard_label() -> str:
    shard = _shard()
    return "" if shard is None else f" (part {shard[0]} of {shard[1]})"


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """One line: the tier, the number of tests, their total time and the run's wall time."""
    config = terminalreporter.config
    if hasattr(config, "workerinput") or config.option.collectonly:
        return
    wall = time.perf_counter() - _TOTALS.start
    slowest, nodeid = _TOTALS.slowest
    terminalreporter.write_line(
        f"tier {_tier(config)}{_shard_label()} on {backend_name()}: {_TOTALS.tests} tests, "
        f"{_TOTALS.cpu:.1f} s of CPU time in calls, {_TOTALS.wall:.1f} s of test wall time, "
        f"{wall:.1f} s for the run; slowest {slowest:.2f} s of CPU ({nodeid or 'none'})"
    )
    if _TOTALS.over_budget:
        terminalreporter.write_line(
            f"Over the budget of a fast-tier test ({FAST_TEST_BUDGET:.0f} s of CPU; reference, "
            "§5.4), "
            "which CI enforces on PyTorch; here reported only: "
            f"{', '.join(sorted(_TOTALS.over_budget))}",
            yellow=True,
        )
    if _tier(config) == "full":
        for line in _REFERENCE_ERRORS.lines():
            terminalreporter.write_line(line)


@pytest.fixture
def dtype() -> str:
    """The floating dtype of the test: parametrised by ``pytest_generate_tests``."""
    raise pytest.UsageError("The dtype fixture is parametrised by tests/conftest.py.")


@pytest.fixture
def backend() -> Backend:
    """The backend of this run (``ESTEL_TEST_BACKEND``)."""
    return make_backend(backend_name())
