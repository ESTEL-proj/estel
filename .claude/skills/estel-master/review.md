# The orchestrator's pass on a pull request

Read before each pass, after the reading of rule 1 or 2 of `SKILL.md` ("Reading on demand"). Note each finding with file:line and a short quote.

## 0. First

- Auto-merge is off (`gh pr view <n> --json autoMergeRequest`); if it is on, switch it off (`gh pr merge <n> --disable-auto`) and tell the user.

## 1. The author's review

- Each finding of the independent reviewer is in the PR's "Independent review" section, with what was done; each fix is in the diff, and each answer holds. Pass the findings on to the user faithfully, summarised but with their substance and severity.
- The corrections made after the review are read as closely as the rest of the diff: no reviewer has seen them. If they change the logic of the code, or if the author or the reviewer thinks a further review matters, say so to the user: nothing merges until the user has decided.

## 2. The diff

- It holds what the issue or card asked, and nothing else (rule E1 of `review_rules.md`: one topic).
- The rules of `docs/agents/review_rules.md` that the diff touches, and the sections they cite.
- Each protected path it touches (the list of `AGENTS.md`) was authorised in the author's brief (golden rule 2).
- Wording the user approved word for word matches the old and new texts of the decisions comment byte for byte; changes that follow from a decision match it.
- `api/manifest.json`, the decision log and the `changes/` fragment follow the change; the fragment's level is the one the change requires (reference §7.1, §7.2).
- No reference value, tolerance or fixture changes in an agent's PR (golden rules 1 and 4, `tests/reference/AGENTS.md`). For a card that changes values (`docs/agents/value_changes.md`): an oracle PR changes no value and carries its independent check; a geometry PR goes into the card's integration branch, and its red reference tests are exactly those its table of changed coefficients lists; only the final PR holds regenerated references and the bump, both written by the user.
- No new `skip` or `xfail`, and no fewer tests, without the label `test-change`, which only a maintainer sets.
- No retired name returns, escaped forms included; new internal names follow the tree of geometries (reference §2.4.1, review rule X11).
- Texts that describe the changed code change in the same PR; `CHANGELOG.md` changes only in the release PR.

## 3. The big picture

- Contradictions with the specification, the decision logs, or another open task.
- Duplicates of something that exists.
- Choices that bind later geometries or later cards (the reserved interfaces of reference §9.2; the dependencies of the register).
- Related objects kept side by side instead of one object: behaviour chosen by `isinstance` at the call sites, twin functions per geometry, `# type: ignore[override]`, a subclass overriding a method that is not a geometry hook (tag G, reference §9.4).
- The open risks of reference §11.1 the diff touches: tests made green the wrong way (F2), a rule that is not mechanised drifting (F3), the benchmark gamed (F4), the two scattering loops diverging (F5), excluded patterns coming back (F14, "Do not copy from STL").

## 4. The state, and the verdict

- The SHA the author reported is the branch head, with a clean tree; `make check` and `make check (jax)` are green on it (`gh pr checks`).
- The verdict says what the user must know before saying "merge it": the protected paths of `AGENTS.md` it touches, its level and reference counters, the label `bench` for a benchmark-driven minor, the points left to decide, and the full tier of `main` if it is red.
