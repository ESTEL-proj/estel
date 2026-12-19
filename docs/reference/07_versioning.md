<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## 7. Versioning and merge policy

### 7.1 Version numbers

| Bump | When | Who decides |
| --- | --- | --- |
| **MAJOR** | a breaking interface change: a removed or renamed function or argument, a changed default, except in step 2, whose changes of defaults ship in 1.x releases until 2.0.0 (§1.3); a public name of step 2 removed or changed may ship in a minor too, when a maintainer sets the label `minor-api-break` on its pull request and says why in it; a new geometry (whether it stays a major is open: card [LF81](../register/LF81.md)). Whether a change of statistics values also forces a major is decided case by case with the maintainers | humans (CODEOWNER approval) |
| **MINOR** | new features, including step-2 features and new engine configurations; a change of the schema of saved files ("Saved files" below); a significant benchmark gain (§6.3), including making an engine the default for a configuration | automatic; humans set the `bench` label for benchmark-driven minors |
| **PATCH** | bug fixes that leave reference values unchanged; refactors; docs | automatic |

**Two reference counters.** Besides the package version, ESTEL publishes two integers, never reset:

- `estel.STATISTICS_REFERENCE`, bumped whenever any statistic value changes. The same number means the same statistics, within the tolerances of §5.2, whatever the package version.
- `estel.SYNTHESIS_REFERENCE`, the same for the reference synthesis trajectories, qualified by backend and pinned dependencies (§1.6).

Both are recorded in every saved result (its run manifest), and checked by CI, which computes when they must be bumped (§7.2). Both are shown in each version's entry of `CHANGELOG.md`, which is also the text of that version's GitHub Release ("Releases" below). Bumping either needs CODEOWNER approval.

**Within one value of `STATISTICS_REFERENCE`, statistics and test results are unchanged up to the tolerances of §5.2.** This sentence opens `VERSIONING.md` and `AGENTS.md`.

The three CODEOWNERS are Erwan Allys (GitHub `Eralys`), Jean-Marc Delouis (`jmdelouis`) and Pablo Richard (`pablo-richard`).

How the steps map onto versions:

- **1.0.0** ends step 1, with references signed off by the three CODEOWNERS ([Appendix B.5](appendix_b_provenance.md#b5-where-the-first-reference-values-come-from)).
- **Step 2.** Every entry of step 2, in step 2a as in step 2b, lands on `main` as the new behaviour when it is done, and ships in the next release, a 1.x minor; step 2b ends with 2.0.0. Each release drops the previous defaults at once. A pull request that changes values regenerates the references and bumps `STATISTICS_REFERENCE`, with CODEOWNER approval as every change of reference (`AGENTS.md`, golden rules 1 and 2). So users may see the statistics change in several 1.x releases; step 2a is done when its last entry has shipped ([§10.2](10_later_developments.md#102-steps-2a-2b-and-3)).

**Saved files.** A change of the schema of the files ESTEL writes (`SCHEMA_VERSION`, `src/estel/io/_schema.py`; [§9.2](09_version_1.md#92-interfaces-reserved-for-later-steps)) is a minor: a release reads the files of its own schema version only and refuses the others, saying to read them with the version of ESTEL that wrote them, and the news fragment of the pull request that changes the schema says which files are refused (decision of 10 December 2026, [decisions.md](decisions.md)).

**Releases.** A release is a tag `v<version>`, for example `v1.0.0`, on a commit of `main`. The workflow `.github/workflows/release.yml` checks that the tag, without its `v`, equals `project.version` in `pyproject.toml` and that the commit is on `main`, checks that `CHANGELOG.md` has an entry for that version whose counters equal those of `src/estel/_reference.py` (`tools/check_changelog.py`), and builds the distributions; `make check` checks only the form of the entries, never their counters, since a later bump of a counter leaves the released entries as they are. It then creates the version's GitHub Release as a draft, with the entry as its text and the distributions attached; publishes them to PyPI by Trusted Publishing, with no token or secret stored; and makes the draft public only once PyPI has the version, so that no public release announces a version PyPI does not hold. A run by hand publishes the chosen branch to TestPyPI instead, as a rehearsal, and creates no GitHub Release; it never publishes to PyPI.

The tagged commit is that of the **release PR**, which changes `project.version` in `pyproject.toml`, writes the version's entry in `CHANGELOG.md` by hand, with its line of counters, and removes every news fragment, whose content the entry takes over. It adds no fragment and leaves none in `changes/`, and changes no other file but `uv.lock`, which records the version: every other change, a patch included, goes in a PR of its own, with its fragment, merged before. Its version is at least the one the fragments it removes require: the next major if one of them is a major, else the next minor if one is a minor, else the next patch; and `project.version` is never below the newest entry of `CHANGELOG.md`. `tools/version_impact.py` recognises it by the new version and its new entry, and checks these rules (decision log, 3 and 5 December 2026).

### 7.2 Computing the required bump

`tools/version_impact.py` runs in tier 0 and determines the **required** bump:

- a changed `tests/reference/` → `STATISTICS_REFERENCE` (or `SYNTHESIS_REFERENCE`) must be bumped, with CODEOWNER approval, and the PR requires at least a minor, since a patch leaves reference values unchanged (§7.1); whether it is a major is decided by the maintainers; reference tests outside tolerance fail CI on their own;
- `api/manifest.json`: an entry removed or changed → major, or minor with the label `minor-api-break`, which only a maintainer sets (step 2, `docs/policy/VERSIONING.md`), an entry added → minor;
- the geometry registry changed → major: not enforced in 1.0.0, since the tool watches no path yet (`GEOMETRY_REGISTRY` is empty) while each geometry registers itself from its own module; whether a new geometry stays a major, and how the tool watches it, is open: card [LF81](../register/LF81.md);
- the `bench` label → minor.
- a PR that changes only `.github/` needs no news fragment: it does not change the package. Such PRs, including Dependabot's, still need CODEOWNER approval, since `.github/` is protected.

**How CI sees a bump of a reference counter.** `STATISTICS_REFERENCE` and `SYNTHESIS_REFERENCE` are integer constants in `src/estel/_reference.py`, a protected file (§5.3), exported by `estel/__init__.py`. `tools/version_impact.py` reads them on the base branch and on the PR:

- a PR that changes `tests/reference/` must increase `STATISTICS_REFERENCE` by exactly one, and a PR that changes `STATISTICS_REFERENCE` must change `tests/reference/`; a mismatch fails CI (`tools/version_impact.py`, and `tools/check_reference_manifest.py` for the reference files), whatever `project.version` the PR declares. Before 1.0.0 it was only reported;
- `SYNTHESIS_REFERENCE` follows the same rule for the synthesis references, once they exist (card [W2](../register/W2.md), [§10.1](10_later_developments.md#101-the-register-of-later-features)). It is 0 until then, and goes to 1 with the first synthesis references. Both are 0 at 1.0.0, where `STATISTICS_REFERENCE` names the reference values frozen with that release; it goes to 1 with the first change of a value after 1.0.0 (decision log, 3 December 2026);
- no label is involved: the bump is in the code, visible in the diff, and approved through CODEOWNERS.

Each PR adds a news fragment `changes/<PR>.<major|minor|patch>.md` (towncrier), except a PR that changes only `.github/` and the release PR (§7.1, "Releases"). CI fails if the declared bump is below the required one.

### 7.3 Merging

| Required change | Merge |
| --- | --- |
| patch | a maintainer's go, once tier 0 passes (and tier 1, once it exists) |
| minor | a maintainer's go, once CI passes; benchmark-driven minors after a human sets the `bench` label |
| major, or a bumped reference counter | CODEOWNER approval — the human in the loop — then merge |
| any change to a protected path (§5.3) | a maintainer sets the label `protected-ok`, without which the check `PR approvals` fails (§5.3), and merges it, whatever its level, until the repository enforces a code owner's approval ([W11](../register/W11.md)) |

No pull request merges automatically for now: a maintainer gives the go for each merge, until the guards of §5.3 are hardened and the AI review in CI ([W10](../register/W10.md)) or the code owner's approval required by the repository ([W11](../register/W11.md)) is in place (decision of 5 December 2026, [decisions.md](decisions.md)). An agent merges, switches on auto-merge, sets a label or pushes a tag only when a maintainer tells it to (`AGENTS.md`, golden rule 2).

Before opening its pull request, every author launches an independent reviewer, which applies the review rules (the GRID4EARTH rubric adapted to ESTEL, §8.3) to the diff and **never blocks**; the description of the pull request lists each finding and what was done (`AGENTS.md`, golden rule 17). An AI review in CI, a safety net for when patches and minors merge automatically, is card [W10](../register/W10.md). Every rule that can be checked mechanically must therefore be a CI check (§2.4, §5.3). Branch protection: `main` protected, required checks: the fast tier of tier 0, `make check` and `make check (jax)`; `PR approvals` and `Test changes`, which read the labels (§5.3); and `PR description`, which fails when the description lacks the section "make check" or "Independent review" of `.github/PULL_REQUEST_TEMPLATE.md`, or leaves it empty, or when its section "Protected paths" does not name the protected paths the pull request touches (§5.3), except on Dependabot's pull requests (and tier 1 once it exists), linear history, one topic per PR (rule E1).
