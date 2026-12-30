"""Figure of chunk 8: the loss of a synthesis on PyTorch and on JAX, for the same targets.

One command, from a checkout of ESTEL that holds the chunk (about 10 minutes, one run at a time):

    uv run --with matplotlib python chunk08_losses.py

It measures each target on each backend in a process of its own, writes `<target>-<backend>.json`
beside itself, then `chunk08_losses.png` and `chunk08_losses.md` (the table). Parts:

    python chunk08_losses.py measure TARGET BACKEND      python chunk08_losses.py plot
    python chunk08_losses.py common TARGET BACKEND

Every run is the default call of a user, `synthesize_from_maps(target, seed=s)`: float32, 100
iterations, 50 pairs of history, the default J and, in 2D, the spectrum in the loss; seeds 0 to 4.
A seed draws other numbers on each backend, and the line searches differ (strong Wolfe in PyTorch,
zoom in optax): seed s on PyTorch and seed s on JAX are two different runs.

Targets: the two turbulence maps of ESTEL's reference inputs (64 x 64 pixels; reference, Appendix
B.5), and a lognormal full sky, nside 16 (3072 pixels): exp(0.8 g), g Gaussian of unit variance with
C_l proportional to l^-2.5 from l = 1 to 32, drawn by healpy with NumPy's seed 0.

Time: CPU time of the process (`time.process_time`), both backends on one thread, so that the load
of the machine matters less than with a wall clock. JAX compiles two functions per run: each is
called twice at its first call, and what the first call takes more than the second is the
compilation. The curves of JAX start after it: every run compiles again, and a user pays it. XLA
compiles on several threads whatever the setting: its CPU time is the sum over them, more than the
wall time.

Common starts: `common TARGET BACKEND` runs 5 starts given to both backends (`init=`), in float64, so
that only the optimiser and the rounding differ; their table ends `chunk08_losses.md`.

Before the chunk, `origin/main` raises NotImplementedError on JAX: there is no curve to draw.
"""

import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGETS = {
    "turbulence-0": "turbulence map 0, 64 × 64",
    "turbulence-1": "turbulence map 1, 64 × 64",
    "lognormal-sky": "lognormal sky, nside 16",
}
BACKENDS = {"torch": "PyTorch", "jax": "JAX"}
SEEDS = range(5)
MAX_ITER = 100


def target_of(name: str):
    import numpy as np

    import estel

    if name.startswith("turbulence"):
        root = Path(estel.__file__).resolve().parents[2]
        with np.load(root / "tests/reference/statistics_default_2d.npz") as stored:
            key = {"0": "field", "1": "ref_field"}[name[-1]]
            return estel.Data2D(stored[f"turbulence.input.{key}"].astype("float32"), pbc=True)
    subprocess.run([sys.executable, __file__, "sky"], check=True)
    return estel.DataHealpix(np.load(HERE / "lognormal-sky.npy")[None, None], depth=4)


def sky() -> None:
    """Draw the lognormal sky, in NESTED order: in a process without PyTorch, since healpy brings an
    OpenMP runtime of its own, and two of them in one process abort it."""
    import healpy
    import numpy as np

    nside = 16
    ell = np.arange(2 * nside + 1)
    power = np.where(ell > 0, np.maximum(ell, 1.0) ** -2.5, 0.0)
    np.random.seed(0)  # healpy draws from NumPy's global generator
    g = healpy.synfast(power, nside, new=True)
    g = healpy.reorder((g - g.mean()) / g.std(), r2n=True)
    np.save(HERE / "lognormal-sky.npy", np.exp(0.8 * g).astype("float32"))


class Clock:
    """CPU time without what is measured apart (`skip`)."""

    def __init__(self) -> None:
        self.start, self.skipped, self.marks, self.compile = time.process_time(), 0.0, [], 0.0

    def mark(self) -> None:
        self.marks.append(time.process_time() - self.start - self.skipped)


def instrument(backend: str) -> list:
    """Make each run append its Clock marks: one at the start of L-BFGS, one per iteration."""
    clocks: list = []
    if backend == "torch":
        import torch

        from estel.backend.torch import _optim

        step, lbfgs = torch.optim.LBFGS.step, _optim.lbfgs

        def timed_step(self, closure):
            clocks[-1].mark()  # the end of the iteration before, or the start
            return step(self, closure)

        def timed_lbfgs(*args, **kwargs):
            clocks.append(Clock())
            result = lbfgs(*args, **kwargs)
            clocks[-1].mark()
            return result

        torch.optim.LBFGS.step, _optim.lbfgs = timed_step, timed_lbfgs
        return clocks
    import jax

    from estel.backend.jax import _optim

    build, lbfgs = _optim._compile, _optim.lbfgs

    def once(function, mark):
        first = [True]

        def call(*args):
            t0 = time.process_time()
            out = jax.block_until_ready(function(*args))
            t1 = time.process_time()
            if first[0]:
                first[0] = False
                out = jax.block_until_ready(function(*args))
                t2 = time.process_time()
                clocks[-1].skipped += t1 - t0
                clocks[-1].compile += max((t1 - t0) - (t2 - t1), 0.0)
            if mark:
                clocks[-1].mark()
            return out

        return call

    def timed_compile(*args):
        c = build(*args)
        return c._replace(evaluate=once(c.evaluate, False), step=once(c.step, True))

    def timed_lbfgs(*args, **kwargs):
        clocks.append(Clock())
        clocks[-1].mark()
        return lbfgs(*args, **kwargs)

    _optim._compile, _optim.lbfgs = timed_compile, timed_lbfgs
    return clocks


def select(backend: str) -> None:
    os.environ["XLA_FLAGS"] = (
        "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    )
    os.environ["OMP_NUM_THREADS"] = "1"
    warnings.simplefilter("ignore")
    import estel

    estel.set_backend(backend)
    if backend == "torch":
        import torch

        torch.set_num_threads(1)


def common(name: str, backend: str) -> None:
    """The same starts on both backends, `init=` a NumPy white noise, 5 of them, in float64: only
    the optimiser and the rounding differ. Writes `common-<target>-<backend>.npz`."""
    select(backend)
    import numpy as np

    import estel
    from estel.backend import _registry

    estel.set_default_dtype("float64")
    data = target_of(name)
    out = {}
    for s in SEEDS:
        start = np.random.default_rng(100 + s).standard_normal(data.shape)
        result = estel.synthesize_from_maps(data, init=start, max_iter=MAX_ITER)
        field = _registry.current_backend().to_numpy(result.field)
        out[f"losses{s}"], out[f"field{s}"] = result.losses, np.asarray(field, dtype="float32")
        print(name, backend, s, result.n_iter, f"{result.losses[-1]:.4g}", flush=True)
    np.savez_compressed(HERE / f"common-{name}-{backend}.npz", **out)


def common_table() -> list[str]:
    """JAX over PyTorch from the same start: the loss after some iterations, and the distance of the
    final fields in standard deviations of the field, beside that between two starts on PyTorch."""
    import numpy as np

    iterations = (1, 10, 30, MAX_ITER)
    rows = ["| Target | " + " | ".join(f"Loss, JAX / PyTorch, iteration {i}" for i in iterations)
            + " | Distance of the fields, two backends | two starts, PyTorch |",
            "| --- " * (len(iterations) + 3) + "|"]
    for name, title in TARGETS.items():
        a, b = (np.load(HERE / f"common-{name}-{x}.npz") for x in BACKENDS)
        assert all(z[f"losses{s}"].shape == (MAX_ITER,) for z in (a, b) for s in SEEDS)
        ratio = np.array([b[f"losses{s}"] / a[f"losses{s}"] for s in SEEDS])

        def distance(x, y):
            return float(np.linalg.norm(x - y) / np.linalg.norm(x - x.mean()))

        backends = [distance(a[f"field{s}"], b[f"field{s}"]) for s in SEEDS]
        starts = [distance(a[f"field{s}"], a[f"field{t}"]) for s in SEEDS for t in SEEDS if s < t]
        cells = [f"{ratio[:, i - 1].min():.2f} to {ratio[:, i - 1].max():.2f}" for i in iterations]
        cells += [f"{min(d):.2f} to {max(d):.2f}" for d in (backends, starts)]
        rows.append(f"| {title} | " + " | ".join(cells) + " |")
    return rows


def measure(name: str, backend: str) -> None:
    select(backend)
    import estel

    data, clocks = target_of(name), instrument(backend)
    runs = []
    for seed in (-1, *SEEDS):  # the first run warms the process up and is not kept
        result = estel.synthesize_from_maps(
            data, max_iter=3 if seed < 0 else MAX_ITER, seed=max(seed, 0)
        )
        if seed < 0:
            continue
        clock = clocks[-1]
        runs.append(
            {
                "seed": seed,
                "losses": [float(v) for v in result.losses],
                "seconds": clock.marks[1 : result.n_iter + 1],
                "compile_seconds": clock.compile,
                "n_iter": result.n_iter,
                "n_evals": result.n_evals,
                "converged": result.converged,
            }
        )
        print(name, backend, seed, result.n_iter, result.n_evals, f"{result.losses[-1]:.4g}",
              f"{runs[-1]['seconds'][-1]:.1f} s, compile {clock.compile:.1f} s", flush=True)
    out = {"target": name, "backend": backend, "J": result.manifest["J"],
           "machine": platform.platform(), "load": os.getloadavg(), "runs": runs}
    (HERE / f"{name}-{backend}.json").write_text(json.dumps(out))


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    ink, muted, grid = "#191919", "#666666", "#e7e7e7"
    colour = {"torch": "#257de0", "jax": "#f47230"}
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": ink,
                         "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": muted})
    fig, axes = plt.subplots(2, len(TARGETS), figsize=(11.5, 7.2), sharey="col")
    rows = ["| Target | Backend | Loss after 100 iterations: median (smallest to largest of 5) "
            "| Iterations | Evaluations | CPU time without compilation, s | Compilation, s | Total, s |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    totals = {}
    for column, (name, title) in enumerate(TARGETS.items()):
        for backend, label in BACKENDS.items():
            found = json.loads((HERE / f"{name}-{backend}.json").read_text())
            runs = found["runs"]
            for ax, key in ((axes[0, column], None), (axes[1, column], "seconds")):
                for i, run in enumerate(runs):
                    x = np.arange(1, run["n_iter"] + 1)
                    if key:  # what a user pays: the compilation, then the iterations
                        x = run["compile_seconds"] + np.array(run[key])
                    ax.plot(x, run["losses"], color=colour[backend], lw=1.4, alpha=0.75,
                            label=label if i == 0 else None)
            last = np.array([r["losses"][-1] for r in runs])
            seconds = np.array([r["seconds"][-1] for r in runs])
            compiled = np.array([r["compile_seconds"] for r in runs])
            totals[backend] = float(np.median(seconds + compiled))
            its, evs = ([r[k] for r in runs] for k in ("n_iter", "n_evals"))
            rows.append(
                f"| {title}, J = {found['J']} | {label} | {np.median(last):.3g} ({last.min():.3g} to "
                f"{last.max():.3g}) | {min(its)} to {max(its)} | {min(evs)} to {max(evs)} "
                f"| {np.median(seconds):.1f} ({seconds.min():.1f} to {seconds.max():.1f}) "
                f"| {'–' if backend == 'torch' else f'{np.median(compiled):.1f}'} | {totals[backend]:.1f} |")
            if backend == "jax":
                axes[1, column].text(
                    0.44, 0.97, f"median total per run\nPyTorch {totals['torch']:.1f} s\n"
                    f"JAX {totals['jax']:.1f} s, of which\n{np.median(compiled):.1f} s compiling",
                    transform=axes[1, column].transAxes, ha="center", va="top", fontsize=9)
        axes[0, column].set_title(title, fontsize=11, loc="left")
        axes[0, column].set_xlabel("iteration of L-BFGS")
        axes[1, column].set_xlabel("CPU time, compilation included (s)")
        axes[1, column].set_xlim(left=0)
    for ax in axes.flat:
        ax.set_yscale("log")
        ax.grid(True, which="major", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
    for ax in axes[:, 0]:
        ax.set_ylabel("loss (dimensionless)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("The same targets synthesised on PyTorch and on JAX, 5 seeds each",
                 fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(HERE / "chunk08_losses.png", dpi=150, facecolor="white")
    rows += ["", "The same starts on both backends (`init=`), float64, 5 starts: smallest to largest.", ""]
    rows += common_table()
    (HERE / "chunk08_losses.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    if sys.argv[1:2] == ["measure"]:
        measure(sys.argv[2], sys.argv[3])
    elif sys.argv[1:2] == ["common"]:
        common(sys.argv[2], sys.argv[3])
    elif sys.argv[1:2] == ["sky"]:
        sky()
    elif sys.argv[1:2] == ["plot"]:
        plot()
    else:
        for target_name in TARGETS:
            for backend_name in BACKENDS:
                subprocess.run([sys.executable, __file__, "measure", target_name, backend_name],
                               check=True)
                subprocess.run([sys.executable, __file__, "common", target_name, backend_name],
                               check=True)
        plot()
