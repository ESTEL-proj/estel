# Mapping from the transfer document to the reference

[The reference](README.md)

One row per heading of the transfer document (`docs/transfer/overview.md`, `part1.md` to `part4.md`
and `appendices.md`; the lines of code blocks that start with `#` are not headings), in the order of
the files, with the section of the reference it moves to. A later task rewrites the citations of the
transfer document in `src/`, `tests/`, `tools/`, `docs/` and `bench/` from this table. It is written
to be read by a program:

- **`transfer`**: the citation as the code writes it, without its comma: `Part I §3.1` stands for
  "Part I, §3.1" and "Part I §3.1". `Part I` alone is a citation of the whole part; `Part I, Contents`
  is the contents of the part; `Overview, Preamble`, `Appendix A`; `Part III §19.11, What does not pay`
  is the unnumbered heading inside §19.11.
- **`reference`**: the section of the reference: `§3.1` (Part I keeps its numbering), `§1–§8`,
  `Preamble`, `Appendix B.4`, `contents` (the contents in `README.md`), or `archive`: the section
  stays only in the transfer document, frozen at 1.0.0, and a citation of it keeps pointing there.
- **`file`**: the file that holds it, from the root of the repository: a file of `docs/reference/`,
  or, for `archive`, the file of `docs/transfer/` where the section stays.

A citation of a row of the decision log (Part IV, §22, row of …) stays a citation of the archive; the
decisions from 1.0.0 on are in [decisions.md](decisions.md).

| transfer | reference | file |
| --- | --- | --- |
| Overview | contents | docs/reference/README.md |
| Overview, Contents | contents | docs/reference/README.md |
| Overview, Preamble | Preamble | docs/reference/00_preamble.md |
| Part I | §1–§8 | docs/reference/README.md |
| Part I, Contents | contents | docs/reference/README.md |
| Part I §1 | §1 | docs/reference/01_principles.md |
| Part I §1.1 | §1.1 | docs/reference/01_principles.md |
| Part I §1.2 | §1.2 | docs/reference/01_principles.md |
| Part I §1.3 | §1.3 | docs/reference/01_principles.md |
| Part I §1.4 | §1.4 | docs/reference/01_principles.md |
| Part I §1.5 | §1.5 | docs/reference/01_principles.md |
| Part I §1.6 | §1.6 | docs/reference/01_principles.md |
| Part I §2 | §2 | docs/reference/02_architecture.md |
| Part I §2.1 | §2.1 | docs/reference/02_architecture.md |
| Part I §2.2 | §2.2 | docs/reference/02_architecture.md |
| Part I §2.2.1 | §2.2.1 | docs/reference/02_architecture.md |
| Part I §2.2.2 | §2.2.2 | docs/reference/02_architecture.md |
| Part I §2.2.3 | §2.2.3 | docs/reference/02_architecture.md |
| Part I §2.2.4 | §2.2.4 | docs/reference/02_architecture.md |
| Part I §2.2.5 | §2.2.5 | docs/reference/02_architecture.md |
| Part I §2.3 | §2.3 | docs/reference/02_architecture.md |
| Part I §2.3.1 | §2.3.1 | docs/reference/02_architecture.md |
| Part I §2.4 | §2.4 | docs/reference/02_architecture.md |
| Part I §2.4.1 | §2.4.1 | docs/reference/02_architecture.md |
| Part I §3 | §3 | docs/reference/03_numerical_rules.md |
| Part I §3.1 | §3.1 | docs/reference/03_numerical_rules.md |
| Part I §3.1.1 | §3.1.1 | docs/reference/03_numerical_rules.md |
| Part I §3.2 | §3.2 | docs/reference/03_numerical_rules.md |
| Part I §3.2.1 | §3.2.1 | docs/reference/03_numerical_rules.md |
| Part I §3.2.2 | §3.2.2 | docs/reference/03_numerical_rules.md |
| Part I §3.2.3 | §3.2.3 | docs/reference/03_numerical_rules.md |
| Part I §3.2.4 | §3.2.4 | docs/reference/03_numerical_rules.md |
| Part I §4 | §4 | docs/reference/04_mathematics.md |
| Part I §4.1 | §4.1 | docs/reference/04_mathematics.md |
| Part I §4.2 | §4.2 | docs/reference/04_mathematics.md |
| Part I §4.3 | §4.3 | docs/reference/04_mathematics.md |
| Part I §5 | §5 | docs/reference/05_tests.md |
| Part I §5.1 | §5.1 | docs/reference/05_tests.md |
| Part I §5.2 | §5.2 | docs/reference/05_tests.md |
| Part I §5.3 | §5.3 | docs/reference/05_tests.md |
| Part I §5.4 | §5.4 | docs/reference/05_tests.md |
| Part I §6 | §6 | docs/reference/06_ci.md |
| Part I §6.1 | §6.1 | docs/reference/06_ci.md |
| Part I §6.2 | §6.2 | docs/reference/06_ci.md |
| Part I §6.3 | §6.3 | docs/reference/06_ci.md |
| Part I §7 | §7 | docs/reference/07_versioning.md |
| Part I §7.1 | §7.1 | docs/reference/07_versioning.md |
| Part I §7.2 | §7.2 | docs/reference/07_versioning.md |
| Part I §7.3 | §7.3 | docs/reference/07_versioning.md |
| Part I §8 | §8 | docs/reference/08_context_files.md |
| Part I §8.1 | §8.1 | docs/reference/08_context_files.md |
| Part I §8.2 | §8.2 | docs/reference/08_context_files.md |
| Part I §8.3 | §8.3 | docs/reference/08_context_files.md |
| Part I §8.4 | §8.4 | docs/reference/08_context_files.md |
| Part II | archive | docs/transfer/part2.md |
| Part II, Contents | archive | docs/transfer/part2.md |
| Part II §9 | §9 | docs/reference/09_version_1.md |
| Part II §9.1 | Appendix B.1 | docs/reference/appendix_b_provenance.md |
| Part II §9.2 | archive | docs/transfer/part2.md |
| Part II §9.3 | §9.1 | docs/reference/09_version_1.md |
| Part II §9.4 | §9.2 | docs/reference/09_version_1.md |
| Part II §10 | Appendix B.3 | docs/reference/appendix_b_provenance.md |
| Part II §11 | §9.3 | docs/reference/09_version_1.md |
| Part II §12 | archive | docs/transfer/part2.md |
| Part II §12.1 | §9.4 | docs/reference/09_version_1.md |
| Part II §12.2 | archive | docs/transfer/part2.md |
| Part II §12.3 | archive | docs/transfer/part2.md |
| Part II §12.4 | archive | docs/transfer/part2.md |
| Part II §12.5 | archive | docs/transfer/part2.md |
| Part II §12.6 | archive | docs/transfer/part2.md |
| Part II §12.7 | archive | docs/transfer/part2.md |
| Part II §12.8 | archive | docs/transfer/part2.md |
| Part II §12.9 | archive | docs/transfer/part2.md |
| Part II §12.10 | archive | docs/transfer/part2.md |
| Part II §12.11 | archive | docs/transfer/part2.md |
| Part II §13 | archive | docs/transfer/part2.md |
| Part II §14 | Appendix B.4 | docs/reference/appendix_b_provenance.md |
| Part II §14.1 | archive | docs/transfer/part2.md |
| Part II §14.2 | archive | docs/transfer/part2.md |
| Part II §14.3 | archive | docs/transfer/part2.md |
| Part II §14.4 | archive | docs/transfer/part2.md |
| Part II §14.5 | Appendix B.5 | docs/reference/appendix_b_provenance.md |
| Part II §15 | archive | docs/transfer/part2.md |
| Part II §15.1 | archive | docs/transfer/part2.md |
| Part II §15.2 | archive | docs/transfer/part2.md |
| Part III | §10 | docs/reference/10_later_developments.md |
| Part III, Contents | archive | docs/transfer/part3.md |
| Part III §16 | §10.1 | docs/reference/10_later_developments.md |
| Part III §17 | §10.3 | docs/reference/10_later_developments.md |
| Part III §17.1 | §10.3.1 | docs/reference/10_later_developments.md |
| Part III §17.2 | §10.3.2 | docs/reference/10_later_developments.md |
| Part III §17.3 | §10.3.3 | docs/reference/10_later_developments.md |
| Part III §17.4 | §10.3.4 | docs/reference/10_later_developments.md |
| Part III §17.5 | §10.3.5 | docs/reference/10_later_developments.md |
| Part III §18 | §10.4 | docs/reference/10_later_developments.md |
| Part III §18.1 | §10.4.1 | docs/reference/10_later_developments.md |
| Part III §18.2 | §10.4.2 | docs/reference/10_later_developments.md |
| Part III §18.3 | §10.4.3 | docs/reference/10_later_developments.md |
| Part III §18.4 | §10.4.4 | docs/reference/10_later_developments.md |
| Part III §18.5 | §10.4.5 | docs/reference/10_later_developments.md |
| Part III §18.6 | §10.4.6 | docs/reference/10_later_developments.md |
| Part III §19 | §10.5 | docs/reference/10_later_developments.md |
| Part III §19.1 | §10.5.1 | docs/reference/10_later_developments.md |
| Part III §19.2 | §10.5.2 | docs/reference/10_later_developments.md |
| Part III §19.3 | §10.5.3 | docs/reference/10_later_developments.md |
| Part III §19.4 | §10.5.4 | docs/reference/10_later_developments.md |
| Part III §19.5 | §10.5.5 | docs/reference/10_later_developments.md |
| Part III §19.6 | §10.5.6 | docs/reference/10_later_developments.md |
| Part III §19.7 | §10.5.7 | docs/reference/10_later_developments.md |
| Part III §19.8 | §10.5.8 | docs/reference/10_later_developments.md |
| Part III §19.9 | §10.5.9 | docs/reference/10_later_developments.md |
| Part III §19.10 | §10.6.1 | docs/reference/10_later_developments.md |
| Part III §19.11 | §10.6.2 | docs/reference/10_later_developments.md |
| Part III §19.11, What does not pay | §10.6.3 | docs/reference/10_later_developments.md |
| Part III §19.12 | archive | docs/transfer/part3.md |
| Part III §19.13 | §10.2 | docs/reference/10_later_developments.md |
| Part III §19.14 | archive | docs/transfer/part3.md |
| Part III §20 | §10.7 | docs/reference/10_later_developments.md |
| Part III §20.1 | §10.7.1 | docs/reference/10_later_developments.md |
| Part III §20.2 | §10.7.2 | docs/reference/10_later_developments.md |
| Part III §20.3 | §10.7.3 | docs/reference/10_later_developments.md |
| Part III §20.4 | §10.7.4 | docs/reference/10_later_developments.md |
| Part III §20.5 | §10.7.5 | docs/reference/10_later_developments.md |
| Part III §20.6 | §10.7.6 | docs/reference/10_later_developments.md |
| Part III §20.7 | §10.7.7 | docs/reference/10_later_developments.md |
| Part III §20.8 | §10.7.8 | docs/reference/10_later_developments.md |
| Part III §20.9 | §10.7.9 | docs/reference/10_later_developments.md |
| Part III §20.10 | §10.7.10 | docs/reference/10_later_developments.md |
| Part III §20.11 | §10.7.11 | docs/reference/10_later_developments.md |
| Part IV | archive | docs/transfer/part4.md |
| Part IV, Contents | archive | docs/transfer/part4.md |
| Part IV §21 | §11 | docs/reference/11_risks.md |
| Part IV §22 | archive | docs/transfer/part4.md |
| Appendices | contents | docs/reference/README.md |
| Appendices, Contents | contents | docs/reference/README.md |
| Appendix A | Appendix A | docs/reference/appendix_a_glossary.md |
| Appendix B | Appendix B | docs/reference/appendix_b_provenance.md |
