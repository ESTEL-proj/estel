# Figures of chunk 11 (LF63): the orientations of tensor products

Never merged. Shown by the pull request of `main-11-orientations-products`.

- `waves.png`: S2 of waves on 2D+2D, 2D+1D and 1D+1D data, before and after.
- `cost.png`: length of the vector, CPU time and peak memory, after over before.
- `numbers.json`: every number behind them (S2 for each draw and orientation; each round of the cost).
- `compute.py`: the numbers of one version of ESTEL; `make_figures.py`: both versions, and the figures.

"Before" is 78cc7a4 (chunk 7, whose tree is `main` at f7517cc); "after" is the branch of chunk 11.
ESTEL is read from two source trees, for example two exports of `git archive`. From a checkout of the
branch, after `uv sync --all-extras`:

    uv run --with matplotlib python make_figures.py --before BEFORE --after AFTER --waves
    uv run --with matplotlib python make_figures.py --before BEFORE --after AFTER --cost
    uv run --with matplotlib python make_figures.py      # draws again from numbers.json

About one minute for the waves, and several for the cost, on a busy laptop.

The fields: Gaussian noise (seeds 0 to 7, the same for both versions) kept at the modes whose
frequency is between 0.28 and 0.42 cycle per pixel in each block, near the peak of the finest wavelets
(0.35); in 2D+2D, the angle between k and q within 15 degrees of the value on the axis. J = 1 in every
block, no standardisation, no normalisation.
