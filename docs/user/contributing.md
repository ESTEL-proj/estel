# Contributing

Most changes to ESTEL are written by coding agents, and merged when every check passes; a
maintainer merges those that touch a protected path
([§1.2](reference/01_principles.md#12-a-library-maintained-by-agents) and
[§7.3](reference/07_versioning.md#73-merging) of the reference). The same rules
hold for every contributor. Start with
[`AGENTS.md`](https://github.com/ESTEL-proj/estel/blob/main/AGENTS.md): the golden rules, the
layers of the code, the numerical rules, the protected paths and the commands, `make check` first.
Beside it, the [ESTEL reference document](reference/index.md) (`docs/reference/`) describes how
ESTEL is built and the rules every change follows; with the [mathematics](maths.md)
(`docs/maths.md`), it is the specification of ESTEL.
The guides `AGENTS.md` points to are in
[`docs/agents/`](https://github.com/ESTEL-proj/estel/tree/main/docs/agents): the architecture,
the rules of the backends, differentiation, testing, storage, and the review rules.

`make docs` builds this documentation, with every warning an error, as Read the Docs does.
