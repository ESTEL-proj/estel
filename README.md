# Figures of chunk 7: the 2D power spectrum at the true frequency of each mode (LF49)

This branch holds figures only. It is never merged.

From the root of a clone of ESTEL, with this branch's files in `<folder>`:

    uv run --locked --group docs python <folder>/make_figures.py

It takes ESTEL before (`c78975e`, `main`) and after (`148d916`, the branch) from git, runs `worker.py` on each with the same seeds, and writes `rectangles.png`, `squares.png` and `numbers.txt` (every number of the figures, with the standard errors of the means). About one minute on a laptop CPU.

The true value of a bin is the average of the true spectral density over the window of the bin, integrated in the continuum up to 1/2 cycle per pixel, by the script and not by ESTEL.
