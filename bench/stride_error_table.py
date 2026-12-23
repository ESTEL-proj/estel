"""The error of the strided second layer against the scatter between realisations, on a masked
time x space case (register card LF38; maths_step2.md M-STRIDE; ``bench/reports/LF38.md``).

The strided second layer (``estel.scattering._options``, ``ESTEL_SECOND_LAYER_STRIDE=2``) takes
the S3 and S4 of a band scale above the floor over Γ, one pixel in two along every axis. This
script measures what that costs in accuracy, on the kind of data the STOC syntheses run: a tensor
product of a 1D block (time, periodic) and a 2D block (space, open) with a coast mask on the 2D
block. Run it by hand, from the root of a checkout; it is not part of ``make bench``::

    python -m bench.stride_error_table                       # 16 x 64 x 64, a synthetic coast
    python -m bench.stride_error_table --mask CUBE.npy       # the coast of a cube, NaN on land
    python -m bench.stride_error_table --nt 8 --size 32 --j 2,2 --realisations 4   # to try it

**What it prints.** For each field (Gaussian and lognormal red noise, periodic in time, cut from
a larger periodic field in space) and each band scale j3, over the S3 then the S4 coefficients of
j3 that are computed: the smallest window of j3 on Γ, the median over the coefficients of the
error of the strided statistic, ``|S_strided - S_full|`` averaged over the realisations, the median
of the scatter of the full statistic between realisations, and the ratio of the two medians. The
statistics are normalised by ``norm="self"`` (maths.md M-NORM), S3 and S4 by the √S2 of their
scales, which the stride does not change. A band scale the floor leaves on the full grid has an
error of 0: it is not in the table, and is listed before it with the smallest count its windows
would keep on Γ. Then the error of a gradient: that of the loss of a
synthesis, the squared distance between the normalised statistics of one realisation and those of
another, with the strided operator against the full one, as the relative distance between the two
gradients and their cosine.

The mask of ``--mask`` is ``np.isnan`` of the first map of a ``(time, rows, columns)`` cube, cut
at ``--origin``; without it, a synthetic coast: land on one side of a wavy line, and an island.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from typing import Any

import numpy as np
from numpy.typing import NDArray

import estel
from estel.scattering import _options


def synthetic_coast(size: int) -> NDArray[np.bool_]:
    """A coast mask of ``size`` x ``size`` pixels, True on land: the land left of a wavy line,
    about a fifth of the domain, and a round island."""
    rows, columns = np.mgrid[:size, :size]
    line = size * (0.18 + 0.06 * np.sin(2 * np.pi * rows / size * 1.5))
    island = (rows - 0.3 * size) ** 2 + (columns - 0.7 * size) ** 2 <= (0.06 * size) ** 2
    return np.asarray((columns < line) | island, dtype=bool)


def red_noise(shape: tuple[int, int, int], seed: int, lognormal: bool) -> NDArray[np.float64]:
    """One ``(time, rows, columns)`` field of red noise with unit variance: white noise filtered
    in Fourier by a power law of the spatial and of the temporal frequency, periodic in time,
    and cut from a field twice as large in space, so that it is not periodic there; its
    exponential, standardised, with ``lognormal``."""
    n_t, n_1, n_2 = shape
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((n_t, 2 * n_1, 2 * n_2))
    f_t = np.fft.fftfreq(n_t)[:, None, None]
    f_1 = np.fft.fftfreq(2 * n_1)[None, :, None]
    f_2 = np.fft.fftfreq(2 * n_2)[None, None, :]
    amplitude = (f_1**2 + f_2**2 + (1 / n_1) ** 2) ** -0.75 * (f_t**2 + (1 / n_t) ** 2) ** -0.5
    field = np.fft.ifftn(np.fft.fftn(white) * amplitude).real[:, :n_1, :n_2]
    field = (field - field.mean()) / field.std()
    if lognormal:
        field = np.exp(field)
        field = (field - field.mean()) / field.std()
    return np.asarray(field, dtype=np.float64)


def operators(template: Any, scales: list[int], floor: int) -> tuple[Any, Any, list[Any]]:
    """The full and the strided operator of the data ``template``, and the lines of the floor's
    warning; ``scales`` are J per block, ``floor`` the floor of the stride."""
    orientations = [2, 4]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        full = estel.STOperatorTensorProd(template, scales, orientations, standardize=False)
        with _options.use(stride=2, min_points=floor):
            strided = estel.STOperatorTensorProd(template, scales, orientations, standardize=False)
    lines = [str(w.message) for w in caught if "strided second layer" in str(w.message)]
    return full, strided, lines


def by_band_scale(stats: Any, family: str, j3: tuple[int, ...]) -> NDArray[Any]:
    """The coefficients of ``family`` (S3 or S4) at the band scale ``j3`` of the statistics
    ``stats`` of one field, flattened, NaN where they are not computed."""
    grid = np.asarray(stats.full_grid(family))[0]
    # (c1, c2, then one pair of axes per scale of the family, the band scale last, then the
    # orientations): two scales for S3, three for S4.
    lead = 2 + 2 * (2 if family == "S3" else 3) - 2
    return np.asarray(grid[(slice(None),) * lead + j3]).reshape(-1)


def main(argv: list[str] | None = None) -> int:
    """Print the table of the errors and the error of a gradient; 0 when it ran."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n", maxsplit=1)[0])
    parser.add_argument("--nt", type=int, default=16, help="hours (the 1D block, periodic)")
    parser.add_argument("--size", type=int, default=64, help="pixels per side of the 2D block")
    parser.add_argument("--j", default="2,3", help="J of the 1D and of the 2D block")
    parser.add_argument("--realisations", type=int, default=16)
    parser.add_argument("--floor", type=int, default=_options.DEFAULT.min_points)
    parser.add_argument("--mask", default=None, help="a (time, rows, columns) .npy cube")
    parser.add_argument("--origin", default="0,0", help="row,column of the crop of --mask")
    args = parser.parse_args(argv)
    if args.realisations < 2:
        parser.error("--realisations: pass at least 2, the scatter is taken between them.")
    estel.set_default_dtype("float64")
    scales = [int(v) for v in args.j.split(",")]
    shape = (args.nt, args.size, args.size)
    if args.mask is None:
        coast, source = synthetic_coast(args.size), "a synthetic coast"
    else:
        row, column = (int(v) for v in args.origin.split(","))
        first = np.asarray(np.load(args.mask, mmap_mode="r")[0])
        coast = np.isnan(first[row : row + args.size, column : column + args.size])
        source = f"the coast of {args.mask} at ({row}, {column})"

    def data(field: NDArray[np.float64]) -> Any:
        return estel.DataTensorProd(
            field[None, None], [estel.Data1D, estel.Data2D], [None, coast], pbc=[True, False]
        )

    full, strided, lines = operators(data(np.zeros(shape)), scales, args.floor)
    backend = estel.backend._registry.backend_named(estel.get_backend())
    plan = strided.plan
    print(
        f"{args.nt} x {args.size} x {args.size}, blocks [Data1D, Data2D], pbc [True, False], "
        f"J = {scales}, L = [2, 4], float64, {source}: {int(coast.sum())} missing of {coast.size}; "
        f"{args.realisations} realisations; floor {args.floor}."
    )
    print(f"strided: {list(plan.strided_scales)}")
    print(f"on the full grid: {[(j3, n) for j3, n in plan.loop.unstrided]}")
    for line in lines:
        print(f"warning: {line}")
    smallest = {
        s.j3: int(min([*s.s3_denominators.tolist(), *s.s4_denominators.tolist()]))
        for s in plan.loop.second_layer
        if s.stride != 1
    }
    for name, lognormal in (("Gaussian", False), ("lognormal", True)):
        fields = [red_noise(shape, seed, lognormal) for seed in range(args.realisations)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # norm="self" replaces the reference
            of_full = [full.apply(data(f), norm="self") for f in fields]
            of_strided = [strided.apply(data(f), norm="self") for f in fields]
        print(f"\n| {name} | coefficient | j3 | points on Γ | error | scatter | error / scatter |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
        for family in ("S3", "S4"):
            for j3 in smallest:
                exact = np.stack([by_band_scale(s, family, j3) for s in of_full])
                found = np.stack([by_band_scale(s, family, j3) for s in of_strided])
                kept = np.isfinite(exact).all(axis=0)
                error = np.abs(found[:, kept] - exact[:, kept]).mean(axis=0)
                centre = exact[:, kept].mean(axis=0)
                scatter = np.sqrt((np.abs(exact[:, kept] - centre) ** 2).mean(axis=0))
                e, s = float(np.median(error)), float(np.median(scatter))
                print(
                    f"| {name} | {family} | {j3} | {smallest[j3]} | {e:.2g} | {s:.2g} | "
                    f"{e / s:.2f} |"
                )
        # The gradient of the loss of a synthesis: the running field is realisation 1, the
        # target realisation 0, each operator with the reference of its own target (S2, which
        # the stride does not change); over every family, then over S3 and S4 alone, the only
        # families the stride changes.
        for families in (None, ("S3", "S4")):
            gradients = []
            for operator, target in ((full, of_full[0]), (strided, of_strided[0])):
                wanted = target.select(family=families).to_vector()
                running = data(fields[1])

                def loss(
                    array: Any,
                    operator: Any = operator,
                    running: Any = running,
                    target: Any = target,
                    wanted: Any = wanted,
                    families: Any = families,
                ) -> Any:
                    stats = estel.functional.scattering(
                        running.with_array(array),
                        operator.plan,
                        operator.filters,
                        target,
                        norm="ref",
                    )
                    found = stats.select(family=families).to_vector()
                    return backend.xp.sum((found - wanted) ** 2)

                _, gradient = backend.value_and_grad(loss)(running.array)
                gradients.append(np.where(coast, 0.0, backend.to_numpy(gradient)[0, 0]))
            exact_g, found_g = gradients
            norms = float(np.linalg.norm(found_g) * np.linalg.norm(exact_g))
            distance = float(np.linalg.norm(found_g - exact_g) / np.linalg.norm(exact_g))
            cosine = float((found_g * exact_g).sum() / norms)
            print(
                f"\n{name}: gradient of the loss of a synthesis over "
                f"{'every family' if families is None else 'S3 and S4'}, strided against full: "
                f"relative distance {distance:.3f}, cosine {cosine:.4f}."
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
