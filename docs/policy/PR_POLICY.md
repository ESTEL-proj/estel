# Pull-request policy

<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

## Every PR

- One topic, branched from `main`; follow-ups named explicitly.
- A news fragment `changes/<PR>.<major|minor|patch>.md`.
- Exception: a PR that changes only `.github/` needs no news fragment, since it does not change the package (reference, §7.2). It still needs CODEOWNER approval.
- `make check` green locally; its summary in the description.
- No new `skip` or `xfail` without the `test-change` label; the number of tests may not drop.

## Required checks

Tier 0 (GitHub-hosted CPU, ≤ 15 min) on every push and PR. Tier 1 (cluster GPU) is set up after 1.0.0 and then becomes required too. Linear history; `main` protected.

## Merging (from 1.0.0)

| Required change | Merge |
|---|---|
| patch | auto-merge when the required checks pass |
| minor | auto-merge when CI passes; benchmark-driven minors after a human sets the `bench` label |
| major, or a bumped reference counter | CODEOWNER approval, then merge |
| any change to a protected path (listed in `AGENTS.md`) | a maintainer merges it, whatever its level, until the repository enforces a code owner's approval (card W11) |

Until then, auto-merge applies only to a pull request that touches no protected path (decision of 2 December 2026).

## During step 1 (before 1.0.0)

PRs merge when CI passes. CODEOWNERS names the reviewers of the protected paths, and a maintainer merges every pull request that touches one; the rules of the repository do not enforce a code owner's approval until at least the end of step 2a (reference, §5.3; transfer document, Part IV, §22, P0-02). The three CODEOWNERS review step 1 as a whole at its end, from the parity reports and test results of each phase.

## Independent review

Before opening a PR, its author launches an independent reviewer, which applies the adapted GRID4EARTH rubric (`docs/agents/review_rules.md`) and never blocks; the description lists each finding and what was done (`AGENTS.md`, golden rule 17). An AI review in CI is card W10. Every rule that can be checked mechanically is a CI check instead.
