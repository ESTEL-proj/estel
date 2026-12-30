"""Two ways to make a mask per map cheaper, tried outside ESTEL (LF94), on the forward pass, CPU,
float32, 100 maps of 64 x 64 pixels (or the number given).

    python cheaper.py [maps]

* today: what follows the loop runs once per map;
* groups: it runs once per distinct set of coefficients, on the maps that share it;
* table: it runs once on the rectangular buffer, a coefficient that a map lacks being kept out of
  every division and root by a ``where``, then one gather keeps what each map has.

Every way gives the same numbers; the largest difference with today's is printed. ``norm="self"``,
standardised, no spectrum: the defaults of a user, but for the spectrum."""

import statistics
import sys
import time
import warnings

import numpy as np
import torch
from worker import Count

import estel
from estel.backend import _registry
from estel.scattering._loop_single_domain import values_single_domain
from estel.statistics._batch_statistics import _element_map, _held_floats
from estel.statistics._layout import apply
from estel.statistics._statistics import finish

warnings.simplefilter("ignore")
torch.set_num_threads(4)
estel.set_default_dtype("float32")
SIDE = 64


def missing(kind, e, share):
    rng = np.random.default_rng(1000 + e)
    if kind == "scattered":
        mask = np.zeros(SIDE * SIDE, dtype=bool)
        mask[rng.choice(SIDE * SIDE, int(share * SIDE * SIDE), replace=False)] = True
        return mask.reshape(SIDE, SIDE)
    k = np.hypot(np.fft.fftfreq(SIDE)[:, None], np.fft.rfftfreq(SIDE)[None])
    k[0, 0] = 1
    amplitude = k**-1.5
    amplitude[0, 0] = 0
    field = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((SIDE, SIDE))) * amplitude)
    return field <= np.quantile(field, share)


def finished(buffer, plan, found, rows):
    moments = None if found.mean_pre_std is None else (found.mean_pre_std[rows], found.std_pre_std[rows])
    return finish(buffer, plan, None, moments, "self", False)


def main():
    maps = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    backend = _registry.backend_named("torch")
    for kind, share, J in (("scattered", 1 / 64, 3), ("clouds", 0.1, 3), ("clouds", 0.1, 5), ("clouds", 0.3, 5)):
        x = np.random.default_rng(5).standard_normal((maps, 1, SIDE, SIDE)).astype(np.float32)
        masks = np.stack([missing(kind, e, share) for e in range(maps)])
        shared = estel.Data2D(x, mask=masks[0], pbc=True)
        one = estel.STOperator(shared, J, compute_PS=False)
        data = estel.Data2D(x, mask=masks, pbc=True)
        op = estel.STOperator(data, J, compute_PS=False)
        plan, whole = op.plan, op.plan._layout()
        groups = {}
        for e, own in enumerate(plan.elements):
            groups.setdefault(own._layout(), []).append(e)
        index = {layout: torch.tensor(rows) for layout, rows in groups.items()}

        def by_groups():
            found = values_single_domain(data, plan, op.filters)
            out = []
            for layout, rows in groups.items():
                own = found.buffer[index[layout]]
                if layout != whole:
                    own = apply(backend, own, _element_map(whole, layout))
                stats = finished(own, plan.elements[rows[0]], found, index[layout])
                out.append(stats.to_vector())
            return torch.cat(out)

        # The table: 1 where the map has the float. Where it lacks an S2, the loop's number is
        # replaced by 1 before the normalisation.
        held = torch.tensor(_held_floats(whole, tuple(p._layout() for p in plan.elements)))
        full = finished(values_single_domain(data, plan, op.filters).buffer, plan, *(
            values_single_domain(data, plan, op.filters), slice(None)))
        same = full._layout == whole
        flat = torch.tensor(np.flatnonzero(np.asarray(held).reshape(-1)))

        def by_table():
            found = values_single_domain(data, plan, op.filters)
            safe = torch.where(held, found.buffer, torch.ones_like(found.buffer))
            stats = finished(safe, plan, found, slice(None))
            return torch.take(stats._buffer, flat)

        def timed(call):
            call()
            times = []
            for _ in range(5):
                began = time.perf_counter()
                call()
                times.append(time.perf_counter() - began)
            with Count() as counted:
                call()
            return statistics.median(times), counted.n

        rows = {"shared": timed(lambda: one.apply(shared).to_vector()),
                "today": timed(lambda: op.apply(data).to_vector()),
                "groups": timed(by_groups)}
        if same:
            rows["table"] = timed(by_table)
        today = op.apply(data)
        reference = torch.cat([today._elements[e].to_vector() for r in groups.values() for e in r])
        # by_groups flattens a group family by family: compared after a sort.
        gap = float((torch.sort(by_groups())[0] - torch.sort(reference)[0]).abs().max())
        if same:
            own = torch.cat([e._buffer.reshape(-1) for e in today._elements])
            table = by_table()
            gap2 = float((table - own).abs().max()) if table.shape == own.shape else float("nan")
        else:
            gap2 = float("nan")
        print(f"{kind} {share:.3f} J={J}: {len(groups)} sets of coefficients among {maps} maps; "
              + "; ".join(f"{k} {t * 1e3:.0f} ms {n} operations" for k, (t, n) in rows.items())
              + f"; differences {gap:.1e} {gap2:.1e}")


main()
