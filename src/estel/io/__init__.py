"""Versioned file formats of ESTEL (reference, §9.2 and §9.3; task T2.5).

``estel.io`` owns the schema of the files ESTEL writes: ``_schema.py`` holds its version and the
writer and reader that ``STStatistics.save`` and ``STStatistics.load`` go through, and
``_files.py`` the one atomic writer of ``.npz`` archives, which the checkpoints of the syntheses
use too. It exposes no public name in 1.0.0. In step 2 it also reads and writes the JSON
formats of STL-Dev-MPI (reference, §10.4.3).
"""
