# Versioning

<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

**Within one value of `STATISTICS_REFERENCE`, statistics and test results are unchanged up to the tolerances of `tests/tolerances.toml`.**

## Package version: MAJOR.MINOR.PATCH

| Bump | When | Who decides |
|---|---|---|
| MAJOR | a breaking interface change (removed or renamed function or argument, changed default, except in step 2, whose changes of defaults ship in 1.x releases until 2.0.0: reference, §1.3; a public name of step 2 removed or changed may ship in a minor too, when a maintainer sets the label `minor-api-break` on its pull request and says why in it); a new geometry (whether it stays a major is open: card LF81). Whether a change of statistics values also forces a major is decided case by case with the maintainers | CODEOWNERS |
| MINOR | new features, including step-2 features and new engine configurations; a change of the schema of saved files, whose earlier files are then refused (reference, §7.1, "Saved files"); a significant benchmark gain (reference, §6.3; its threshold, to begin with a factor 2 in speed or in the memory of the computation, is in `bench/thresholds.toml`; card LF62), including making an engine the default for a configuration | automatic; humans set the `bench` label for benchmark-driven minors |
| PATCH | bug fixes that leave reference values unchanged; refactors; docs | automatic |

## Two reference counters

- `estel.STATISTICS_REFERENCE`: an integer, never reset, bumped whenever any statistic value changes. Same number, same statistics, whatever the package version.
- `estel.SYNTHESIS_REFERENCE`: the same for reference synthesis trajectories, qualified by backend and pinned dependencies.

Both are recorded in every saved result (run manifest), shown in the release notes, and checked by CI. The release notes of a version are its entry of `CHANGELOG.md`, also the text of its GitHub Release, with a line `Reference counters: statistics N, synthesis M`: `make check` checks only the form of the entries, and the release workflow checks the line against `src/estel/_reference.py` on the tag. Bumping either needs CODEOWNER approval.

## Computing the required change (`tools/version_impact.py`, tier 0)

- a changed `tests/reference/` → bump a reference counter, with CODEOWNER approval, and at least a minor, since a patch leaves reference values unchanged; reference tests outside tolerance fail CI on their own (reference, §7.2);
- `api/manifest.json`: entry removed or changed → major, or minor with the label `minor-api-break`, which only a maintainer sets; entry added → minor;
- geometry registry changed → major: not enforced in 1.0.0, since the tool watches no path yet (reference, §7.2; card LF81);
- `bench` label → minor.

Each PR adds `changes/<PR>.<major|minor|patch>.md` (towncrier). CI fails if the declared bump is below the required one. Two kinds of PR add none: one that changes only `.github/`, which does not change the package, and the release PR, which changes `project.version`, writes the version's entry of `CHANGELOG.md` by hand and removes every fragment; it leaves none in `changes/`, changes no other file but `uv.lock`, and its version is at least the one the fragments it removes require (reference, §7.1, "Releases"; decisions of 3 and 5 December 2026).

## Before 1.0.0

Versions are 0.x and nothing is gated by reference values. 1.0.0 is the end of step 1: parity with STL, references signed off by the three CODEOWNERS and frozen at `STATISTICS_REFERENCE = 0`, which names them; the counter becomes 1 with the first change of a value after 1.0.0 (decision of 3 December 2026).
