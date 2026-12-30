"""Maps that are not periodic, at each slope: estimated over true spectrum, for the version of ESTEL
found on PYTHONPATH.

    PYTHONPATH=<estel>/src python open_slopes.py <label>

Same maps as the third and fourth rows of rectangles.png (worker.py), for P(f) = f^-1 to f^-4, cut
from periodic maps of 256 x 256 and 512 x 512 pixels, with three sets of 256 draws for each. Prints,
for each slope, parent, grid and set, the mean ratio in each bin.
"""

import sys
import warnings

import numpy as np
from make_figures import true_bins

import estel
from estel import Data2D, STOperator

warnings.simplefilter("ignore")
estel.set_default_dtype("float64")
DRAWS, SETS = 256, 3
GRIDS = [(64, 64), (64, 128), (32, 64)]
label = sys.argv[1]
print(f"{label}: {estel.__file__}", file=sys.stderr)

for beta in (1, 2, 3, 4):
    for parent in (256, 512):
        f = np.hypot(np.fft.fftfreq(parent)[:, None], np.fft.rfftfreq(parent)[None, :])
        root = np.where(f > 0, np.where(f > 0, f, 1.0) ** (-beta / 2), 0.0)
        for number in range(SETS):
            rng = np.random.default_rng([11, parent, beta, number])
            maps = [
                np.fft.irfft2(np.fft.rfft2(rng.standard_normal((parent, parent))) * root)[:64, :128]
                for _ in range(DRAWS)
            ]
            for n1, n2 in GRIDS:
                data = Data2D(np.stack([x[:n1, :n2] for x in maps])[:, None], pbc=False)
                stats = STOperator(data, None, 1, standardize=False).apply(data, norm="none")
                found = np.asarray(stats.full_grid("PS"))[:, 0, 0].real.mean(axis=0)
                j = int(np.log2(min(n1, n2))) - 2
                ratio = found / true_bins(stats.bin_centers, j, beta)
                print(
                    f"open beta={beta} parent={parent} {n1}x{n2} set={number} {label}: "
                    + " ".join(f"{r:.3f}" for r in ratio),
                    flush=True,
                )
