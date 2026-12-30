# Pull-request policy

<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

## Every PR

- One topic, branched from `origin/main` (a pull request per geometry of a card that changes values: from the card's integration branch, `docs/agents/value_changes.md`); follow-ups named explicitly.
- A news fragment `changes/<PR>.<major|minor|patch>.md`.
- Exception: a PR that changes only `.github/` needs no news fragment, since it does not change the package (reference, §7.2). It still needs CODEOWNER approval.
- `make check` green locally, but for the reference tests that a pull request into the integration branch of a card that changes values lists (`docs/agents/value_changes.md`); its summary under the heading "## make check" of the description.
- The decisions it takes or proposes, if any, in the table under the heading "## Decisions" of the description, one row each (the decision, the alternative not taken, why), saying which ones a maintainer has confirmed. The name of its card, if it has one, links to the card, in whose section "Decisions" the decision is written too; "Why" links to the row of the decision log, and to the entry of `docs/maths.md` it changes, if any; each link is a full URL pinned on the SHA of the head, which still works after the merge. No check reads this section; a pull request without a decision leaves it out.
- No new `skip` or `xfail` without the `test-change` label; the number of tests may not drop.
- The protected paths it touches (listed in `AGENTS.md`) named under the heading "## Protected paths" of the description, or "none"; a pull request that touches one stays red until a maintainer sets the label `protected-ok`.

## Required checks

Tier 0 (GitHub-hosted CPU, ≤ 15 min) on every pull request and every push to `main`. On every pull request, `PR description` checks that the description holds the sections "make check" and "Independent review" of `.github/PULL_REQUEST_TEMPLATE.md`, not empty, and that its section "Protected paths" names the protected paths the pull request touches, and no other (`tools/check_protected_paths.py`); Dependabot's pull requests are excepted. `PR approvals` reads the labels `protected-ok` and `bench`, and `Test changes` the label `test-change`: setting or removing a label runs both again, and no test. Tier 1 (cluster GPU) is set up after 1.0.0 and then becomes required too. Linear history; `main` protected.

## Merging (from 1.0.0)

| Required change | Merge |
|---|---|
| patch | a maintainer's go, once the required checks pass |
| minor | a maintainer's go, once CI passes; benchmark-driven minors after a human sets the `bench` label |
| major, or a bumped reference counter | CODEOWNER approval, then merge |
| any change to a protected path (listed in `AGENTS.md`) | a maintainer sets the label `protected-ok`, without which the check `PR approvals` fails, and merges it, whatever its level, until the repository enforces a code owner's approval (card W11) |

No pull request merges automatically for now: a maintainer gives the go for each merge, until the guards are hardened and the AI review in CI (card W10) or the code owner's approval required by the repository (card W11) is in place (decision of 5 December 2026, which replaces that of 2 December 2026). An agent merges, switches on auto-merge, sets a label or pushes a tag only when a maintainer tells it to (`AGENTS.md`, golden rule 2).

## Independent review

Before opening a PR, its author launches an independent reviewer, which applies the adapted GRID4EARTH rubric (`docs/agents/review_rules.md`) and never blocks; the description lists each finding and what was done (`AGENTS.md`, golden rule 17). An AI review in CI is card W10. Every rule that can be checked mechanically is a CI check instead.
