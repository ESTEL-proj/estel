<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## 8. Context files for agents

<!-- E: from Part I §8; written in full (T8.2) -->

### 8.1 Mirrored files

<!-- E: from Part I §8.1; edit: the nested context files listed as they are, `rust/` added for step 2b, and how the Copilot mirror is regenerated -->

Every coding agent reads the same rules:

| File | Read by | Content |
| --- | --- | --- |
| `AGENTS.md` (canonical) | Codex, Copilot, Cursor, Gemini CLI and others | ≤ 300 lines: the golden rules, the layer map, the commands to run, links to `docs/agents/*.md` |
| `CLAUDE.md` | Claude Code | first line `@AGENTS.md` — an import, which works whether or not the tool also reads `AGENTS.md` on its own — then Claude-specific notes |
| `.github/copilot-instructions.md` | GitHub Copilot | generated copy of `AGENTS.md` |
| nested `AGENTS.md` and `CLAUDE.md` in `src/estel/backend/`, `src/estel/engines/`, `src/estel/_spec/`, `tests/reference/`, and `rust/` once the Rust engine enters the repository (§10.4.2) | the agent working in that directory | local rules, for example "this is the oracle: …" |

`tools/check_agent_mirrors.py` fails CI when a mirror differs from what it should be generated from: every `CLAUDE.md` starts with `@AGENTS.md` and has an `AGENTS.md` beside it, and the Copilot file is exactly the copy of the root `AGENTS.md`. After a change of `AGENTS.md`, `make mirrors-fix` regenerates that copy.

### 8.2 Golden rules

<!-- U: from Part I §8.2 -->

The golden rules are the top of `AGENTS.md`, their only copy: every session reads them first, and the mirrored files (§8.1) follow them. They are not repeated here.

### 8.3 Review rules

<!-- E: from Part I §8.3; edit: the Rust rules cite §10.4.2 -->

`docs/agents/review_rules.md` adapts the GRID4EARTH review rubric; the independent reviewer of each pull request applies it (§7.3). It states every rule in full, in ESTEL's own words, so that agents need nothing else; the GRID4EARTH repository carries no licence, so its text is credited, not copied. The rules kept:

- **Adopted as is:** A1, A3, A6, A7, A8 (which keeps component separation and inverse problems out of the core), A9, A10, B1, B3–B10, C1–C5, C7–C11, D1–D7, D9–D12, E1–E3, E5.
- **Adapted:** A4 (healpix-geo terminology, for `DataHealpix` only), A11 (one dtype contract, applied to Python).
- **For the Rust engine:** A5, B2, C6, D8 and E4 apply in the `rust/` directory of the repository (§10.4.2). A2 is specific to healpix-geo and dropped.
- **Added, ESTEL section:**
  - X1 reference values;
  - X2 backend purity;
  - X3 functional style;
  - X4 differentiability to second order;
  - X5 storage discipline: no full-grid tensor inside the computation;
  - X6 sync between mathematics, oracle and tests;
  - X7 version impact;
  - X8 errors an agent can act on;
  - X9 step discipline;
  - X10 public or internal;
  - X11 names: what §2.4.1 leaves to review.

### 8.4 Tuning prompts

<!-- U: from Part I §8.4 -->

From W4 (step 2b), the "properly located prompts" of ESTEL's philosophy live in `docs/agents/tuning/` and are linked from the docstring of every function they concern ("Tuning: see …"). There is one file per theme: synthesis, scales and memory, masks and borders, power spectrum. Each file has three parts:

- **Knobs:** the parameters, their effect, and what they cost.
- **Symptoms to knobs:** for example, pixel-scale noise growing during a synthesis, a lost daily cycle, negative spectrum bins, a memory error.
- **The rule:** tune in your own code, through the public API. Library defaults change only through a major version.
