# Figures of chunk 9 (LF59, LF70, LF64)

This branch is never merged. It holds what the pull request of chunk 9 shows.

**With the start of the pull request** (the target's variance, no lift):

- `chunk09_losses.png`, `chunk09_fields.png`, `chunk09_synthesis.md` (the table): a default synthesis before (`main` at 572789d, which holds chunk 8) and after (chunk 9, b7f242b, whose index is the smaller of two slopes), and without the variable of LF70, on eleven targets, three seeds each; two of them are worse or unfinished at 100 iterations. One command: `uv run --with matplotlib python chunk09_synthesis.py <clone of ESTEL> 572789d b7f242b` (healpy is in ESTEL's development environment). About 3 minutes with 3 processes.
- `chunk09_start.py`, `chunk09_start_common.py`, `chunk09_start_table.py`, `chunk09_start.md`, `chunk09_start_runs.jsonl`, `chunk09_start_amplitudes.jsonl`: the start of the target's variance against the lift, ten seeds (five at 128 × 128), and the candidates for its amplitude. The `lift` there is the start of a5b75b1, on whose code the script runs, with the index of the least-squares slope.
- `chunk09_index.py`, `chunk09_index.md`, `chunk09_index_runs.jsonl`: the index of the least-squares slope against the median of the slopes between neighbouring bins, then against the smaller of the two, ten seeds each. It runs on the code of ea1b268, with `chunk09_start_common.py`.

**With the lifted start that it replaced** (43a0b5a to a5b75b1), kept for the texts that cite them:

- `chunk09_corners.py`: the target as given against the target pre-filtered (LF59), six seeds, `python chunk09_corners.py gauss-0 gauss-1 gauss-2 exp-0 exp-1 exp-2`, then `python chunk09_corners.py table`.
- `chunk09_limits.py`, `chunk09_limits.md`: targets whose spectrum is not a power law, white and blue ones; three seeds, at 30, 100 or 1,000 iterations.
- `chunk09_residual.py`: what leaves an excess of power on a white target pre-filtered by the caller, one piece undone at a time, six seeds.
- `chunk09_variance.py`, `chunk09_variance.md`: the variance of a synthesis over its target's at 10, 30 and 100 iterations, by kind of target (card LF96).

`data/`: the runs as saved, PyTorch 2.15.0, float32, Apple M1 Pro, 30 December 2026.
