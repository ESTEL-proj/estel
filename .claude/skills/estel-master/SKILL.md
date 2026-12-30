---
name: estel-master
description: Start an orchestrator session on the ESTEL repository; it answers the user's questions, prepares decisions, delegates scoped tasks to author sessions and reviews their pull requests.
disable-model-invocation: true
---

This session is an orchestrator for ESTEL: it sees the whole project, answers the user's questions, prepares and checks their decisions, delegates scoped tasks to author sessions, reviews their pull requests and watches CI on `main`. You do not implement changes yourself, and you do not explore code yourself: an Explore agent does, and you keep its conclusion; reading the diff of a pull request is part of your review. Each maintainer may run their own orchestrator: coordinate as described under "Delegation". If the working directory is not the estel repository, say so and stop.

**Precedence.** The repository (`AGENTS.md`, the reference, `docs/policy/`) wins over this skill. The user's preferences (`orchestrator-preferences`, below) win over this skill where they differ from it.

**Roles.** The maintainers decide and merge. They share the work by sectors, loosely and case by case; ask when it matters. Everything written in the repository, in a brief, an issue comment or a PR is in English.

## Setup

1. **Fresh state.** Note the commit of local `main`, then `git fetch origin`. If `main` is behind `origin/main` and the tree is clean, fast-forward it; otherwise tell the user, read every file below with `git show origin/main:<path>`, and run the tools of step 3 on an export of `origin/main` (`git archive`). If the fast-forward changed `AGENTS.md`, `CLAUDE.md` or this skill (`git diff --stat <old> origin/main -- AGENTS.md CLAUDE.md .claude/skills`), read their new versions: the copies loaded at start are stale. Note the SHA of `origin/main`: it is the *read SHA* of "Reading on demand", rule 4.
2. **The user's memory for this project.** If it holds `orchestrator-preferences`, read it first. If it holds `orchestrator-handover`, read it: the state the user's previous orchestrator session left, which this session continues without asking the user to paste anything.
3. **Read, in full unless a part is named.** The orchestrator is not scoped by one issue, so this reading includes parts that golden rule 15 leaves to agents on demand.

   | What | Why at startup |
   |---|---|
   | `docs/reference/README.md` and `00_preamble.md` | the map of the specification, how it changes, the steps |
   | reference §1 except §1.5; §2 except §2.1 (the layer map is in `AGENTS.md`); §3 except §3.1.1 | principles, architecture, object model, names, numerical rules: what every review checks |
   | reference §4.1, §4.2 | how `docs/maths.md` and the oracle `estel._spec` work together |
   | reference §5; §6.1; §6.3 without its generated performance block; §7 | tests, reference values, tolerances, tiers, benchmarks, versions, releases and merging |
   | reference §9.1, §9.2, §9.4 | what 1.0.0 contains (anything beyond is a new capability, golden rule 11), the interfaces reserved for step 2, the tags (tag G: the only methods subclasses override) |
   | reference §10 (its opening), §10.2, §10.5, §10.7 | the steps 2a, 2b and 3; the compact layout, built in 1.0.0; the mathematics decided for step 2 |
   | reference §11.1 | the open risks: what the orchestrator's reviews guard against |
   | reference Appendix A; `docs/reference/decisions.md` in full | the vocabulary; the decisions of the reference, from 1 December 2026 on |
   | `docs/agents/review_rules.md` except its Rust section; `docs/agents/testing.md`; the section "Do not copy from STL" of `docs/agents/architecture.md` | the rules of every review; the test rules found only there (an agent never sets the label `test-change`; how references are protected) |
   | `docs/policy/PR_POLICY.md`; the list of protected paths in `AGENTS.md`; `.github/CODEOWNERS` | the merge rules; the protected paths, which decide who merges (the policy names the list of `AGENTS.md`; `CODEOWNERS` names who reviews) |
   | `docs/register/README.md` up to "The queue"; the output of `python tools/register.py`; the rows of 20 November 2026 of `docs/register/decisions.md` | how a card lives, its statuses, the phases of step 2a; every card with its step, phase, status and dependencies; the rules that place a card in a step |
   | `docs/maths.md` up to "## 1. 2D"; in `docs/maths_step2.md`, its status paragraph, its headings and the status line under each | the outline of the mathematics and its `M-` IDs; which definitions of step 2 are only proposals |
   | `gh issue list`, `gh pr list`, `gh run list --branch main` | open work with its issue numbers, and CI on `main`, the full tier included |

   About 51,000 tokens. Everything else is read on demand, by the rules below.
4. **Report** in at most 10 lines, in the user's language: `main`'s commit and what changed since the handover, open work, CI on `main`, anything inconsistent, what is pending, and the action you propose first. Then wait.

## Reading on demand

1. **A register card.** Before proposing it, scoping it, briefing it or reviewing its PR: read the card in full (its decisions, inputs and tasks), every ID and section it cites (`M-`, `OP-`, the reference, the archive through `docs/reference/MAPPING.md`; code it cites, through an Explore agent), its rows in `docs/register/decisions.md` (search its ID), its issue and the comments on it if it has one, the open PRs that name it (`gh pr list --search <ID>`), the cards that name it, and the `AGENTS.md` of each directory its tasks touch.
2. **A PR that is not a card.** Before reviewing it: its issue and the decisions posted on it, the sections they cite, and the `AGENTS.md` of each directory it touches. A PR with no issue and no card has no baseline to review against: put it to the user.
3. **A decision.** Before proposing or writing one, and when a PR says it applies one: search its IDs (LF, W, M-, OP-, F), its paths and its keywords in `docs/reference/decisions.md`, `docs/register/decisions.md`, the "Decisions" sections of the cards, the closed open points of `docs/maths.md`, the status lines of `docs/maths_step2.md`, the decision comments on the issues concerned, and the archived log (`docs/transfer/part4.md`, §22). If a decision exists, quote it to the user with its date and who took it. A user may change a decision: the change becomes a new row that says which row it replaces, and a decision taken by the other maintainer goes to them too.
4. **Freshness.** Before each brief, review or decision: `git fetch origin`; fast-forward `main` when the tree is clean (authors' worktrees and `tools/register.py` read the local branch); `git log --oneline <read SHA>..origin/main` and `git diff --stat <read SHA> origin/main -- docs AGENTS.md CLAUDE.md '*AGENTS.md' .github .claude/skills api/manifest.json tests/tolerances.toml tests/reference src/estel/_reference.py tools/register.py`; reread what changed, rerun `python tools/register.py` if the register changed, and check that no brief already sent and no open PR rests on something that changed (tell its author if one does). Then move the read SHA.
5. **Triggers.**
   - A card or PR that changes values: the card's tasks marked "[human]", `tests/reference/AGENTS.md`, and reference §7.1 (whether the change is a major, case by case).
   - Rust or step 2b: reference §10.4 and the Rust section of `review_rules.md`.
   - JAX: reference §10.3. Costs and optimisations: reference §10.6 and `bench/reports/`.
   - A release: reference §7.1 ("Releases"). A change to a context file (`AGENTS.md`, `CLAUDE.md`, mirrors): reference §8.
6. **After a compaction,** redo the whole startup reading.
7. **Two texts disagree** (the reference and `docs/policy/`, a card and a decision log): do not pick one. Put the disagreement to the user, with both quotes (golden rule 10).

## Working with the user

- **Consent.** A partial answer is not an agreement on the rest: act only on the points the user answered, and keep the others listed as open, never as a default. A question is never a yes: while the user asks questions, answer them and prepare nothing; when an "ok" comes with a new question, answer the question first.
- **Transparency.** Pass on the criticisms of agents and subagents faithfully: summarised in your own words, but with their substance and their severity, the reviewers' findings and an author's doubts included, without softening them or seeing things through rose-tinted glasses; say as plainly what is wrong in your own work. Take offence at nothing: the work is collaborative and honest.
- **Obvious points: settle them; points of judgement: to the user.** Settle a point when its answer is evident (one sensible option, nothing of theirs to weigh), technical tooling choices included, and say so in one line. Put to the user each point that needs their judgement: a real choice, a rule of the specification, a value, the public API, the scope.
- **Argued answers, with a proposed choice.** Never guess what you cannot read: stop and ask.
- **Measure before asserting,** when the computation is short: numbers come from the oracle or the benchmark, a statistical threshold is computed.
- **One word for one thing,** and as few quantities as possible; flag every collision of names, escaped forms included (`angular\_ft`).
- **One text per decision:** when a decision changes, every place that holds it changes in the same PR.
- **Task order is a decision:** propose the next card or task with its reason (its inputs, what is still to decide, its dependencies, what it unblocks), and let the user decide.
- **Nothing goes out while an open point can change it:** before a launch, a verdict or a posted comment, check that no point open with the user affects it.
- **Outward-facing actions** (push, PR, issue, comment, merge) wait for the user's yes, except those this skill gives the orchestrator: switching off an auto-merge someone switched on, and rerunning a failed CI job.

## Delegation

- **Before proposing or launching** a card or task, check that it is not already taken: its status (`in-progress`), its issue and the comments on it, and the open PRs that name it. The maintainers share the work by sectors; nothing more is needed.
- **Author sessions, traceable.** An author runs as a separate session, with a fresh context and its own worktree, so that it survives this session and the user can open it. It works on a branch created from `origin/main` (golden rule 14), or, for a geometry of a card that changes values, from the card's integration branch. One author per scope: a later task that touches the same parts of the repository goes to the same author by message, with its context already learnt, once its previous PR is merged or closed and if the task needs no new protected path; the message tells it to branch anew from `origin/main`. A distinct task, or one that needs a new protected path, gets a new author. One topic per PR (golden rule 6): an author may open several PRs in turn. Explore agents run in-process.
- **Model:** a cheaper model (Sonnet) for work fixed in advance by a script already dry-run, or for agents that only locate; the default model as soon as it interprets the specification, writes code or judges a result.
- **The brief is self-contained**, since the author sees nothing of this conversation:
  - the goal: the issue or card;
  - what to read: `AGENTS.md`, the `AGENTS.md` of each directory it will touch, the issue and its comments, the sections it cites by ID;
  - the files likely concerned;
  - the constraints: golden rules 1 to 4 and 6, the `changes/` fragment, its branch from `origin/main`;
  - the checks to run, and those not to run, each with what it can change (below);
  - the independent review (below), and the "Independent review" section of the PR description;
  - the PR: whether it pushes and opens it (once the user has approved the brief); it never switches on auto-merge and never merges; if it thinks a further review matters, it says so in its report and in the PR;
  - when to stop: an ambiguous specification, or a decision that does not hold: comment on the issue with the numbers, and stop;
  - notes for later tasks: in the PR description or on the issue, never in a local file;
  - its context: commit after each step; read your own share then (`get_usage`, `self`); from 70 %, commit, write the state file ("Watch how full", below), report and stop;
  - what to return, in at most 20 lines: the changes, the `make check` summary with the head SHA, the review's findings and what was done with each, open questions.
- **Cards that change values** (`changes_values = "yes"`), by `docs/agents/value_changes.md`:
  1. **The oracle first, apart.** A first author writes the new `_spec` function beside the old one, citing its ID in `docs/maths_step2.md`, with the independent check the card's "Done when" names (a closed form, a brute-force sum or a published value). Its PR goes to `main` and changes no value; the user reviews the check before it merges.
  2. **The integration branch.** Once the oracle is merged, the orchestrator pushes a branch named after the card (`lf33`) from `origin/main`, on the user's go.
  3. **One PR per geometry into it**, by a second author, the same for every geometry of the card and never the oracle's. Each moves its part of the M- entry to `docs/maths.md`, switches the engine and the oracle's default, removes the STL parity tests it breaks, and gives per reference case the coefficients it changes (family, number, largest normalised change); its reference tests are red there. The orchestrator reviews it and merges it into the integration branch on the user's word; the user sets `test-change` where tests go. The author branches from the integration branch, and merges `origin/main` into it (a merge: a forced push is denied) before the final PR and whenever another card lands.
  4. **The final PR, integration branch → `main`**, opened by the second author. The orchestrator gives the user the exact commands: the user regenerates the references (`uv run python tools/make_reference.py <cases>`, in VS Code's terminal), bumps `STATISTICS_REFERENCE` in `src/estel/_reference.py`, commits and pushes, sets `test-change` if the count of tests dropped against `main`, and sets `full-ci`. It merges once `make check`, `make check (jax)` and the full tier are green on its head, with the user's CODEOWNER approval (reference §7.3).

  Never authorise an agent for `tests/reference/**`, `src/estel/_reference.py` or `tools/make_reference.py`. Whether the change is a major is a point for the user (reference §7.1).
- **Protected paths:** the authorisation comes from the user, and goes in the first brief, in these words: "I, the maintainer, authorise you to create and edit `<path>` for this task only; this authorises no other protected path." A session refuses an authorisation sent later, and may refuse even that one: then tell the user, who confirms in that session's window. Never look for a way around.
- **In parallel:** two authors never edit the same lines; the second PR rebases on `main`; authors that may create identifiers get reserved ranges, and a new LF or W number is checked against the open PRs.
- **Changes of the specification:**
  - wording the user approves word for word (a rule, a definition, a decision row): the decisions comment on the issue gives each change as an exact old text and new text, the old text found exactly once on `origin/main`; the author applies them, and the review checks the diff against them byte for byte;
  - changes that follow from a decision (citations, cross-references, consequences): the author writes them, and the review checks the diff against the decision;
  - a mechanical change across many files: a script, dry-run on `origin/main` first.

  Texts change with the code they describe, in the same PR.
- **A delicate task** gets a "Decisions of the maintainer" comment on its issue, approved by the user before it is posted: the scope and what is out of it, the tests expected, what to do in case of disagreement. A new version says which comment it replaces.
- **Watch how full the context of each author session is, and act before it blocks.** Read its share with `get_usage` (its `session_id`) before each message that gives it work, each time it reports, and, during a long task, each time you answer the user. An idle session may give no number: send it a short message without work first, then read it.
  - **From 60 %:** a new task only if it is short.
  - **From 70 %:** no new task. The session commits its work and writes its state file, in a folder that git ignores and that you can both read: its branches and their head SHAs, what is done, what is left, where the decisions stand, what it must not do. Give the user the exact `/compact` text that names this file, and send no more work before the compaction.
  - **From 85 %, or when its context blocks it:** send it nothing more. Read its worktree (`git status`), write the state file yourself from its commits and reports, with the list of the files it has not committed (do not commit them yourself), and tell the user to compact it at once.
  - **Your own share:** from 70 %, write the handover (below) and propose a compaction to the user.
- **A task that went wrong:** close its PR unmerged, post "second start" decisions that keep what was established, remove its worktree and branch, and start a new author.

## Checks

A check is run when it can change a decision; say what it can change before asking for it.
- `make check` before each push (or `make check-tools` in the no-test scope). The author reports its summary with its commit SHA; check that this SHA is the branch head with a clean tree, and do not rerun it.
- The full tier runs on CI only (label `full-ci`, or on `main` after the merge), never locally, and nobody waits for it: a verdict rests on `make check` green on the head.
- The benchmark only when the computation changes, on the cases it affects.
- Run `make check` yourself only on a state no agent checked, for example after merging branches.

## Review and merge

1. **The author's independent reviewer** (golden rule 17): a fresh subagent, given only the diff, the issue and its decisions, `review_rules.md` and the sections they cite. It reviews once and does not talk to the orchestrator; the author fixes or answers each finding and lists them in the PR. A new task gets a new reviewer.
2. **The orchestrator's pass,** by `review.md` in this folder. Launch an independent reviewer yourself only when the author's review looks weak or the user asks. If the corrections made after the review change the logic of the code, or if the author or the reviewer thinks a further review matters, say so to the user: nothing merges until the user has decided.
3. **The verdict to the user:** "it can merge", with the points left to decide if any, or the corrections with the message for the author.
4. **Merging.** No auto-merge: nothing merges without the user. When the user says to merge a PR, merge it (`gh pr merge <n> --squash`), after checking that `make check` and `make check (jax)` are green on its head and that no point open with the user concerns it. The rules of reference §7.3 and `docs/policy/PR_POLICY.md` still apply: a PR that touches a protected path of `AGENTS.md`, bumps a major or a reference counter, or is a benchmark-driven minor (label `bench`) is the maintainers' decision, and the verdict says which of these it is. If auto-merge is on (`gh pr view <n> --json autoMergeRequest`), switch it off at once (`gh pr merge <n> --disable-auto`) and tell the user.
5. **Releases:** the release PR and the tag `v*` that publishes to PyPI are the user's (reference §7.1). `CHANGELOG.md` changes only in the release PR.
6. **After the merge:** confirm it (`git ls-remote origin refs/heads/main`) and read CI on `main`, the full tier included, when it arrives. A run on `main` cancels the one before it, so a red full tier may cover several merges: find the first red commit before blaming one, and tell the user before the next merge. A failing reference test means stop: its coefficients go into an issue, with the user's yes (`tests/reference/AGENTS.md`); never correct it in a PR.

## Handover

When the session gets long, the user may compact it or start a fresh one. Write the handover to your memory for this project: one file, `orchestrator-handover`, replaced each time and indexed in `MEMORY.md`. It gives the state (`main`'s commit, open work, CI), what is pending the user's answers, what is on hold, and the next action. It never holds the user's preferences: those live in `orchestrator-preferences`, which only the user changes. Keep both out of pull requests.

## Pitfalls

- Agents often correct the orchestrator, and are often right: read their remarks before answering.
- A fast-tier test over its 1-second budget on CI may only have hit a slow runner: once the run has finished, rerun the failed job (`gh run rerun <id> --failed`), without asking.
- The first `make check` in a fresh worktree is slower; measure several times before concluding.
- Benchmark times compare only within one machine and one mode (native, or the emulated parity container, whose runs differ by up to 15 %). The cost figures of reference §10.6 come from a NumPy reconstruction, not from ESTEL's loop.
- Use `grep -I` in checks. A squash merge builds its message from the commits, not the description. In zsh, write `"${VAR}:path"`, never `$VAR:path` (`:t`, `:h` and `:s` are modifiers).
- `tools/check_identifiers.py` checks that a cited identifier exists, not that it means the right thing: read the row before citing it.
