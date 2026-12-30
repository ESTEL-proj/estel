# Figures of chunk 10: the orientation reductions and the conjugation across π (LF32)

This branch holds figures only. It is never merged.

From the root of a clone of ESTEL, with this branch's files in `<folder>`:

    uv run --locked --group docs python <folder>/make_figures.py

It takes ESTEL before (`78cc7a4`, whose tree is `main` with chunk 7) and after (`74c77fe`, the first commit of the branch) from git, runs `worker.py` on each with the same seeds, and writes `turned.png`, `scatter.png` and `numbers.txt`. About one minute on a laptop CPU.

Since `74c77fe`, one commit changes values, `bf7a2d6`: the harmonics of `angular_fourier` without `iso` whose last filter is a wavelet are √2 smaller. The figures and `numbers.txt` hold ratios, which do not depend on it: run again on `bf7a2d6`, `numbers.txt` differs by the line that names the commit, `turned.png` is the same file, and 121 of the 1.4 million pixels of `scatter.png` change shade, by rounding.

The fields, periodic, 128 × 128 pixels, J = 5, L = 4, normalised by their own statistics, 64 draws each:

- the exponential of an isotropic Gaussian field, spectral density f⁻³ (f⁻¹ too, in `numbers.txt` only);
- plumes: 200 sources at random places, each with a trail in one direction, 30 degrees from an axis.

A map is turned by π/2 or π with `np.rot90`, about the centre of the grid, between the pixels: its pixels move, nothing is interpolated. A turn about a pixel is the same turn and a shift of one pixel; the numbers after `iso` then move by a tenth to a half of their scatter in the median, before as after. Other angles are not tried, since they need an interpolation.

- `turned.png`: the first draw of each process; every S3 and S4 after `reduce(iso=True)`.
- `scatter.png`: for each number, the rms over the draws of its change when the maps are turned, over its standard deviation over the draws; the share of the numbers below each value. Changes under 10⁻⁶ are drawn at 10⁻⁶; for a turn by π they are under 10⁻¹². Two independent draws differ by √2 (grey line). Numbers that are 0 in every draw are left out. Equal entries of the grids are each counted.
- `time_reduce.py`, `time.txt`: the time of `reduce` then `to_vector`, before and after.
