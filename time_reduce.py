"""The time of reduce() then to_vector(), for the ESTEL on PYTHONPATH; run in turn before and after.

    PYTHONPATH=<estel>/src python time_reduce.py <label>

2D data, 128 x 128 pixels, 4 maps of 3 channels, J = 5, L = 4, float32, PyTorch on the CPU. The
smallest of 60 calls, since other programs run on the machine; the first call builds the maps.
"""

import sys
import time
import warnings

import numpy as np

import estel
from estel import Data2D, STOperator

warnings.simplefilter("ignore")
estel.set_default_dtype("float32")
data = Data2D(np.random.default_rng(0).standard_normal((4, 3, 128, 128)), pbc=True)
operator = STOperator(data, 5, 4, compute_PS=False)


def smallest(call, n):
    times = []
    for _ in range(n):
        start = time.perf_counter()
        found = call()
        times.append(1e3 * (time.perf_counter() - start))
    return times[0], min(times[1:]), found


first, best, stats = smallest(lambda: operator.apply(data), 12)
print(f"{sys.argv[1]:7} apply: {best:.0f} ms")
for chain in (("iso",), ("iso", "angular_fourier", "scale_cosine"), ("angular_fourier",)):
    first, best, v = smallest(lambda c=chain: stats.reduce(**dict.fromkeys(c, True)).to_vector(), 60)
    print(f"{sys.argv[1]:7} {' + '.join(chain)}: first {first:.0f} ms, then {best:.1f} ms, {v.shape[0]} reals")
