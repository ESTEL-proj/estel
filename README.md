# Figures of chunk 13 (LF58)

This branch is never merged. It holds what the pull request of chunk 13 shows: a synthesis from maps against the synthesis from the statistics of these maps, before (chunk 9, ab305ea) and after (chunk 13, b33662b).

- `chunk13_entries.png`, `chunk13_fields.png`, `chunk13_entries.md` (the table). One command, about 3 minutes with 3 processes: `uv run --with matplotlib python chunk13_entries.py <clone of ESTEL> ab305ea b33662b`; `python chunk13_entries.py plot` draws them again from `data/`.
- `texture.py`: the spectral index (k = 2 to 24) and the kurtosis of the same fields, mean and standard error over the six fields of a case.
- `data/`: the runs as saved, PyTorch 2.15.0, float32, Apple M1 Pro, 30 December 2026.
