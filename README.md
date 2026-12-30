# Figures of chunk 9 (LF59, LF70, LF64)

This branch is never merged. It holds what the pull request of chunk 9 shows.

- `chunk09_losses.png`, `chunk09_fields.png`, `chunk09_synthesis.md` (the table): a default synthesis before (chunk 8, 3009d61) and after (chunk 9, 43a0b5a), on eight targets, three seeds each. One command: `uv run --with matplotlib python chunk09_synthesis.py <clone of ESTEL> 3009d61 43a0b5a` (healpy is in ESTEL's development environment). `PROCESSES=2` limits the processes. About 10 minutes with 2 processes on a loaded laptop. The later commits of the chunk change no value of a synthesis.
- `chunk09_corners.py`: the target as given against the target pre-filtered (the question of LF59), six seeds, `python chunk09_corners.py gauss-0 gauss-1 gauss-2 exp-0 exp-1 exp-2`, then `python chunk09_corners.py table`.
- `chunk09_limits.py`, `chunk09_limits.md`: targets whose spectrum is not a power law (a peak, a break, a ring, no small scales, a plane wave), white and blue ones; three seeds, at 30, 100 or 1,000 iterations. Its docstring gives the commands.
- `chunk09_residual.py`: what leaves an excess of power on a white target pre-filtered by the caller, chunk 9 with one piece undone at a time, six seeds.
- `chunk09_variance.py`, `chunk09_variance.md`: the variance of a synthesis over its target's at 10, 30 and 100 iterations, by kind of target, and field by field with several maps.
- `data/`: the runs as saved, PyTorch 2.15.0, float32, Apple M1 Pro, 30 December 2026.
