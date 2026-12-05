@AGENTS.md

## Notes for Claude Code

- Read `AGENTS.md` above first; it is the canonical context. This file only adds Claude-specific notes.
- Before editing a module, read its nested `AGENTS.md` if there is one (`src/estel/backend/`, `src/estel/engines/`, `src/estel/_spec/`, `tests/reference/`, `rust/`).
- Run `make check` before proposing a PR, or `make check-tools` when every changed file is in the no-test scope (see AGENTS.md), and paste its summary in the PR description.
- Golden rule 17 (independent review): launch the reviewer with the Agent tool, a fresh `general-purpose` subagent whose prompt holds only what the rule lists (the output of `git diff origin/main`, the issue and its decisions, the paths of `docs/agents/review_rules.md` and of the cited sections); send a later round to the same subagent with SendMessage.
- If a reference test fails, do not regenerate references: report the failing coefficients and open an issue, unless your task is a card that changes values, which follows `docs/agents/value_changes.md`.
