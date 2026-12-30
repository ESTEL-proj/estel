<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

# Changing values: the procedure for a card

Decided by the maintainer on 5 December 2026 (`docs/reference/decisions.md`, row "The procedure for a pull request that changes values"; #348). Golden rules 1, 9 and 14 of `AGENTS.md` point here.

In step 2 the oracle `estel._spec` is the only truth: the parity tests against STL retire as values change, so a misreading of a formula shared by the oracle and the engine would be frozen as a reference with every test green. A card that changes values therefore lands in three stages, by two authors: the oracle first, alone, with an independent check; then the engine, one pull request per geometry, in an integration branch; then one final pull request, where a maintainer regenerates the references once. `main` never holds half a card.

## 1. When it applies

To a task of a register card whose field `changes_values` says yes (`changes_values = "yes"`, or "yes, …"): the 13 cards of §7, and any other such card once it has a section "Tasks". It is the exception that golden rules 1, 9 and 14 name: its pull requests per geometry change reference values, list them and leave their reference tests red (golden rule 1); they pass `make check` but for those tests (golden rule 9); and they branch from the card's integration branch, not from `origin/main` (golden rule 14). Every other rule of `AGENTS.md` holds. Any other change that alters a reference value stops and opens an issue (golden rule 1).

Three roles:

- **the maintainer** gives each go, reviews, sets the labels, regenerates the references and merges;
- **the oracle's author** writes the oracle pull request (§2);
- **the second author** writes the pull requests per geometry (§4), the same author for every geometry of the card and never the oracle's author, and opens the final pull request (§5).

Only the final pull request closes the card's issue; the others cite it.

## 2. The oracle pull request

**Who, when.** The oracle's author, on the card's `_spec` task, once the card's `M-` entry is written in `docs/maths_step2.md` (a task [human] or [human review] of the card).

**Into.** `main`, from a branch cut from `origin/main` (golden rule 14).

**What it holds.**

- The new `_spec` function, beside the old one, which stays as it is. Its docstring cites its ID in `docs/maths_step2.md`: `tools/check_maths_ids.py` accepts it, and counts it apart, "ahead of its engine".
- Its tests, marked with that ID (`@pytest.mark.maths(...)`), which `tools/check_maths_ids.py` requires as for any ID; among them the independent check that the card names in its section "Done when": a closed form, a brute-force NumPy sum or a published value.
- Its news fragment, `changes/<PR>.patch.md` (golden rule 5): it changes no value and no public name.

Nothing in the reference path uses the new function yet: not the engine, not the oracle's defaults, not `tools/make_reference.py`. So it changes no value, `make check` passes in full, and `main` stays green. `src/estel/_spec/` is a protected path (`AGENTS.md`, "Protected paths"; reference, §5.3): the task's issue is the maintainer's request to change it, and names the protected paths the pull request may touch.

**Review and merge.** Its independent review (golden rule 17), as for any pull request. The maintainer reviews the independent check before the pull request merges, and merges it into `main`.

## 3. The integration branch

**Name.** The card's ID in lower case, for example `lf33`.

**Who cuts it.** Once the oracle pull request is merged, the maintainer gives the go; whoever the go names, the maintainer or the second author, cuts it from `main`:

```bash
git fetch origin
git switch -c lf33 --no-track origin/main
git push origin lf33
```

**Branching from it.** The second author starts each pull request per geometry on a branch of its own, cut from the integration branch, never from `origin/main` (golden rule 14):

```bash
git fetch origin
git switch -c lf33-2d --no-track origin/lf33
```

**Merging `main` into it.** The second author merges `origin/main` into the integration branch before opening the final pull request (§5), and whenever another card lands on `main`: a merge, never a rebase, since a forced push is denied. If a local `lf33` exists already, `git switch lf33` and `git merge --ff-only origin/lf33` replace the second command. A conflict in a protected path (`docs/maths.md`, `docs/maths_step2.md`, `src/estel/_spec/`, for example with another card) is resolved only as the maintainer says: the second author stops and asks on the card's issue.

```bash
git fetch origin
git switch -c lf33 --no-track origin/lf33
git merge origin/main
git push origin lf33
```

## 4. The pull requests per geometry

**Who.** The second author, one pull request for each geometry that the card's engine tasks name: 2D and 1D, tensor products, HEALPix.

**Into.** The integration branch (`gh pr create --base lf33 ...`), from a branch cut from it (§3).

**What each holds.**

- Its part of the card's `M-` entry, moved from `docs/maths_step2.md` to `docs/maths.md`.
- The engine switched, and the oracle's default switched to the new function, for its geometry.
- The STL parity tests it breaks, removed, each named in its description (`docs/register/decisions.md`, row "Versions" of 20 November 2026).
- Its news fragment, `changes/<PR>.minor.md` (golden rule 5): it changes values, which no patch does (reference, §7.1). The final pull request takes its text over (§5).

`docs/maths.md`, `docs/maths_step2.md` and `src/estel/_spec/` are protected paths (`AGENTS.md`, "Protected paths"; reference, §5.3): the task's issue is the maintainer's request to change them, and names the protected paths the pull request may touch. It never touches `tests/reference/` (§6).

**The oracle stays the truth.** The second author never changes the new oracle function to agree with the engine. When the oracle and the engine disagree, or the oracle looks wrong, the second author reports the coefficients on the card's issue (`src/estel/_spec/AGENTS.md`), and the maintainer decides.

**Its table of changed coefficients.** Its description gives, in "What it does", per reference case, the coefficients it changes: the family, the number of coefficients, the largest normalised change (normalised as the reference tests compare, reference, §5.2).

| Reference case | Family | Coefficients changed | Largest normalised change |
| --- | --- | --- | --- |

Its author reads them from the output of the failing reference tests, or from a script run outside the repository that compares the switched oracle, on the stored inputs, with the stored outputs. It never writes a file of `tests/reference/`.

**`make check`.** It passes but for the reference tests of the cases its table lists: those are red, and exactly those. `make check` runs only the reference tests of the fast tier: every configuration on PyTorch in float64 but the three slow ones, and three runs in float32 or on JAX; the others are in the full tier (`tests/reference/test_reference.py`), so a case of its table may not run there. The section "make check" of its description gives the summary, its commit, and the red reference tests.

**Its independent review** (golden rule 17), as for any pull request, on its diff against the integration branch (`git diff origin/lf33`).

**Labels and merge.** The maintainer sets `test-change` where tests go, and merges the pull request into the integration branch on the maintainer's word.

## 5. The final pull request

**Who, when.** The second author opens it once every pull request per geometry is merged into the integration branch, after merging `origin/main` into it (§3).

**From, into.** The integration branch into `main` (`gh pr create --base main --head lf33 ...`).

**What it holds.** The whole card, and its own news fragment, `changes/<PR>.minor.md` (#339): a change of reference values requires at least a minor (reference, §7.2). Once the pull request is open, the second author adds that fragment on the integration branch and, in the same commit, removes the fragments of the pull requests per geometry, whose text its own takes over: `tools/version_impact.py` accepts in a pull request only the fragments named after it. Its description gathers the tables of §4, taken again against the references of `main` after the last merge of `main` (§3), and the removed parity tests. Its independent review follows golden rule 17, as for any pull request.

**What the maintainer does, in order.**

1. Regenerates the references with `tools/make_reference.py`.
2. Bumps `STATISTICS_REFERENCE` in `src/estel/_reference.py`.
3. Sets `test-change` if the count of tests dropped against `main`.
4. Sets `full-ci`: the float32 and JAX runs of the reference tests, but three, and their slow configurations are in the full tier only (§4).

For a card of syntheses (LF58, LF59), the references and the counter are those of the syntheses, the synthesis references of W2 and `SYNTHESIS_REFERENCE`, as their tasks say.

**Before the merge.** `make check`, `make check (jax)`, `PR description` and the full tier are green on its head, and the maintainer gives a CODEOWNER approval (reference, §7.3). Whether it is a major is decided by the maintainers (reference, §7.1). Then the maintainer merges it, and `main` receives the whole card at once.

## 6. What no agent does

- Write `tests/reference/**`, `src/estel/_reference.py` or `tools/make_reference.py`, or regenerate a reference by any other means.
- Change an oracle function to make a test pass (`src/estel/_spec/AGENTS.md`).
- Set or remove a label (`test-change`, `full-ci`): it asks the maintainer (golden rule 2).
- Merge a pull request, into `main` or into an integration branch, or switch on auto-merge (golden rule 2).
- Rebase an integration branch, or push to it with force.
- Write a pull request per geometry of a card whose oracle it wrote.

## 7. The cards and their tasks

The 14 cards of step 2a that change values and have a section "Tasks", LF6, LF20, LF26, LF28, LF32, LF33, LF49, LF52, LF53, LF57, LF58, LF59, LF60 and LF92, open that section with one sentence:

> Its tasks run as `docs/agents/value_changes.md` says: its `_spec` task is the oracle PR, its engine tasks are the PRs per geometry into its integration branch, and where a task below says the references are regenerated, that happens once, in the final PR [human].

Their tasks stay as written, and read through this page:

- the task [human] or [human review] that writes or completes the `M-` entry in `docs/maths_step2.md` comes before the oracle;
- the `_spec` task is the oracle pull request (§2);
- each engine task, by geometry, is a pull request per geometry into the integration branch (§4);
- where a task says that the references are regenerated, the reference counter bumped and the broken STL parity tests removed, the parity tests go in the pull request per geometry that breaks them, and the regeneration and the bump happen once, in the final pull request, by the maintainer (§5);
- any other task (a study, a benchmark, a decision) runs as its card says.

A card that changes values and has no section "Tasks" yet follows golden rule 1 and this page when it gets them.

## 8. Cards grouped in one integration branch

Cards whose values change one after the other, each building on the one before, may share one integration branch, so that the references are regenerated and `STATISTICS_REFERENCE` bumped once for all of them. The maintainer decides it, in a row of `docs/register/decisions.md` that names the cards in their order. Everything above holds for each card of the group, except:

- **One oracle's author and one second author** for the whole group, never the same session for both (§1).
- **The oracles** go into `main` one card at a time, in the group's order, each once its entry is written in `docs/maths_step2.md` (§2).
- **The branch** is named after the cards, in their order, joined by hyphens (`lf57-lf33-lf6`). It is cut once the first oracle is merged, and `main` is merged into it after each later oracle (§3).
- **The pull requests per geometry** follow the group's order, card by card. Each table of changed coefficients is taken against the integration branch before it, and its red reference tests are those of its table and of the earlier pull requests of the group (§4).
- **One final pull request** holds the whole group, closes the issue of each of its cards, and carries one news fragment; the maintainer regenerates the references and bumps the counter once (§5).
