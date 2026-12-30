# Figures of chunk 7: the 2D power spectrum at the true frequency of each mode (LF49)

This branch holds figures only. It is never merged.

From the root of a clone of ESTEL, with this branch's files in `<folder>`:

    uv run --locked --group docs python <folder>/make_figures.py

It takes ESTEL before (`c78975e`, `main`) and after (`98150bd`, the branch) from git, runs `worker.py` on each with the same seeds, and writes `rectangles.png`, `squares.png` and `numbers.txt` (every number of the figures, with the standard errors of the means). About one minute on a laptop CPU. The numbers of `148d916`, the first commit of the engine, are the same, digit for digit.

The true value of a bin is the average of the true spectral density over the window of the bin, integrated in the continuum up to 1/2 cycle per pixel, by the script and not by ESTEL. It is what the new estimator itself tends to on a map without end: a ratio of 1 says that the grid no longer matters, not that PS at `bin_centers` equals P(`bin_centers`), which it does not (0.923 of it for f⁻³, 0.899 for f⁻², with the default bins).

`open_slopes.txt`: maps that are not periodic, for P ∝ f⁻¹ to f⁻⁴, cut from periodic maps of 256 × 256 and 512 × 512 pixels, three sets of 256 draws for each. It is the output of `open_slopes.py`, run once with `PYTHONPATH` on the sources of `main` (`before`) and once on those of the branch (`after`).
