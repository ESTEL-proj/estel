<!--
The sections of a description (reference, §7.3; docs/policy/PR_POLICY.md). Write each section
under its heading, in place of its comment; the comments do not show once the description is saved.
The check `PR description` (.github/workflows/pr-description.yml) fails while the section
"make check" or "Independent review" is missing or holds nothing but its comment. Editing the
description runs it again, without a new push.
-->

## What it does

<!-- What the pull request does, in a few lines, and the issue it closes: `Closes #<issue>`. One topic per pull request; name the follow-ups (AGENTS.md, golden rule 6). -->

## Version impact

<!-- The news fragment `changes/<PR>.<major|minor|patch>.md` and the level it declares (AGENTS.md, golden rule 5), or "only .github/ changes: no package change". -->

## Protected paths

<!-- The protected paths of AGENTS.md that the pull request touches, and the maintainer who authorised the change, or "none". -->

## make check

<!-- The summary line that `make check` printed, or `make check-tools` when `python tools/ci_scope.py --base origin/main` prints tests=false, and the SHA of the commit it ran on: the head of the branch, with a clean tree (AGENTS.md, golden rule 9). -->

## Independent review

<!-- Each finding of the independent reviewer, its severity, and what was done: fixed, and how, or answered, and why (AGENTS.md, golden rule 17). A later round of the same reviewer adds its findings here. -->
