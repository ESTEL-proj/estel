# AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. Read docs/policy/VERSIONING.md.
"""The two reference counters of ESTEL (reference, §7.1 and §7.2).

* ``STATISTICS_REFERENCE`` is bumped whenever any statistic value changes: within one value,
  statistics and test results are unchanged up to the tolerances of ``tests/tolerances.toml``.
* ``SYNTHESIS_REFERENCE`` is the same for the reference synthesis trajectories.

Both are integers, never reset. ``STATISTICS_REFERENCE`` is 0 at the 1.0.0 freeze, and names the
references frozen with 1.0.0; it becomes 1 with the first change of a value after 1.0.0
(decision of the maintainer, 3 December 2026). ``SYNTHESIS_REFERENCE`` stayed 0 until the
reference synthesis trajectories existed, and became 1 with the first of them (reference, §7.2;
card W2, step 2a): the files of ``tests/reference/synthesis/``. ``tools/version_impact.py`` reads
them as integer literals on the base branch and on the PR: a PR that changes ``tests/reference/``
must increase ``STATISTICS_REFERENCE`` by exactly one, and a PR that changes
``STATISTICS_REFERENCE`` must change ``tests/reference/``; ``SYNTHESIS_REFERENCE`` and
``tests/reference/synthesis/`` likewise, whose files are not references of
``STATISTICS_REFERENCE``. Keep each value a plain integer literal.
"""

STATISTICS_REFERENCE = 1
SYNTHESIS_REFERENCE = 1
