# Figure of chunk 14: what a mask per map costs (LF54, LF94)

This branch holds figures only. It is never merged.

From the root of a clone of ESTEL on the branch `main-14-mask-per-map`, with this branch's files in `<folder>`:

    uv run --locked --group docs python <folder>/make_figure.py

It measures (about twelve minutes on a laptop), then writes `numbers.json` (every measurement), `numbers.txt` (medians, extremes, memory, operations) and `cost.png`. With `--draw`, it only draws from `numbers.json`.

- **The case** is that of the GPU measurement: white noise, one channel, 64 × 64 pixels of which 64 random ones are missing, J = 3, float32, not standardised, not normalised, no spectrum. "Statistics" is `apply(...).to_vector()`; "gradient" is that of the squared norm of this vector.
- **CPU:** an Apple laptop shared with other work, so the times are processor times on one thread: medians of three processes, the bars being the smallest and the largest. A first run in wall time on several threads was too noisy to be read (up to a factor 4 between two processes) and was discarded.
- **GPU:** V100, 32 GB, 30 December 2026, wall time, measured by the maintainer on the tree `48435604c`, from which this chunk is cut, at 16 and 100 maps only. The script copies these numbers; it cannot make them again.
- **Operations** are those that PyTorch dispatches, counted exactly. **Memory** is the peak of the tensors alive in one call. Neither depends on the load.
- **The step between 10 and 50 masks** in the count of operations is that of a second set of coefficients: the maps that lack some need one more gather each.
- **"One operator per map"** leaves out the building of the operators, 4 to 6 s for 100.

`worker.py alone` compares each map of a batch of six, with six masks, with the same map alone, in float64 on 2D, 1D and HEALPix data (`"alone"` in `numbers.json`): NaN at the same entries, the largest difference being 9·10⁻¹⁶ of the largest value of the family.

`cheaper.py` tries the two ways of LF94 on 100 maps, outside ESTEL; `cheaper.txt` is its output. Its times are wall times on a loaded machine: read the operations.
