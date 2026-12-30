<!--
The sections of a description (reference, §7.3; docs/policy/PR_POLICY.md). Write each section
under its heading, in place of its comment; the comments do not show once the description is saved.
The check `PR description` (.github/workflows/pr-description.yml) fails while the section
"make check" or "Independent review" is missing or holds nothing but its comment. Editing the
description runs it again, without a new push.
-->

## What it does

<!-- What the pull request does, and its issue: `Closes #<issue>`. -->

## Decisions

<!-- When the pull request takes or proposes decisions: one numbered row each, and above the table which
ones a maintainer has confirmed. Otherwise, remove this section.
"Decision" starts with the name of its card, if it has one, as a link to the card; write the decision in the
card too, in its section "Decisions". "Why" gives the reason in a few words if the row needs it, and links to
the row of the decision log, by its line (`docs/register/decisions.md?plain=1#L<line>`, or
`docs/reference/decisions.md?plain=1#L<line>` for the reference), and to the entry of `docs/maths.md` it
changes, if any. Every link is a full URL pinned on the SHA of the head,
`https://github.com/ESTEL-proj/estel/blob/<full SHA>/...`, so that it still works after the merge: update
the links after the last push. -->

| # | Decision | Alternative not taken | Why |
| --- | --- | --- | --- |

## Version impact

<!-- The news fragment `changes/<PR>.<major|minor|patch>.md` and the level it declares (AGENTS.md, golden rule 5); a pull request that changes only `.github/` needs none (docs/policy/PR_POLICY.md). -->

## Protected paths

<!-- The entries of the list of protected paths (AGENTS.md) that the pull request touches, as `python tools/check_protected_paths.py --base origin/main` prints them, or "none". The check `PR description` compares this section with the diff; a pull request that touches an entry stays red until a maintainer sets the label `protected-ok`. -->

## make check

<!-- The summary that `make check` printed, or `make check-tools` when `python tools/ci_scope.py --base origin/main` prints tests=false, and the commit it ran on (AGENTS.md, golden rule 9). -->

## Independent review

<!-- Each finding of the independent reviewer, and what was done (AGENTS.md, golden rule 17). -->
