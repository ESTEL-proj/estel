<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## Appendix B — Provenance and references

<!-- R: from Appendix B (title "References"); rewrite: where ESTEL 1.0.0 comes from, the only place of the reference that names STL, STL-Dev and STL-Dev-MPI; the transfer document (docs/transfer/) is cited as the full record -->

### B.1 Sources and frozen commits

<!-- E: from Part II §9.1 and Appendix B, "Sources of the transfer"; edit: the table of sources with their frozen commits (STL-Dev master 8eaf769, 2D+1D 8f51143, HealpixUpdate 90eb1a9; STL-Dev-MPI 6f0f870; the STOC deliverable; the GRID4EARTH review rules d38b775; healpix-analyse aac5e26), with the links of Appendix B; the integration note of the Rust engines; the exact formulas of the STL-Dev-MPI CLAUDE.md that document maths.md (from Part I §4.1 and §4.3) -->

### B.2 Code ported, and its licence

<!-- new: from Part I §1.5 ("Code ported from STL"), Part I §1.6 (the first case of the porting rule) and Part II §9.3 ("HEALPix in step 1"): what was ported from STL and from healpix-analyse (TorchGeometry's tables), under which licence, with the row of the archived log on the licence (Part IV §22, 30 November 2026); the Rust code, whose licence is settled when it enters ESTEL (§10.4) -->

### B.3 What was not carried over

<!-- E: from Part II §10; edit: the table "STL code / Why / What replaces it" kept, its citations rewritten through MAPPING.md; with it, the contrasts removed from §2.3 and §2.4 (data.get_ST_op(), class names in PEP 8, conv_history, options set in two places, class-name comparisons, reassignment of __class__) (the marker of rule 10 of §2.4.1 and the borrowed terms are in B.7) -->

### B.4 The parity report

<!-- R: from Part II §14 (§14.1 to §14.4 stay in the archive); rewrite: how 1.0.0 was proven equal to STL, in one paragraph: the harness tools/stl_parity/ and its container, the fixtures tests/parity/fixtures/, the tolerances, the coverage; the report docs/validation/stl_parity.md, signed off by the three CODEOWNERS; the parity tests retired at 1.0.0, their fixtures frozen -->

### B.5 Where the first reference values come from

<!-- E: from Part II §14.5; edit: the four steps (the oracle produces the references; STL checks the oracle; the CODEOWNERS sign off the parity report; the references frozen with the 1.0.0 tag, STATISTICS_REFERENCE = 1) in the past tense; the reference inputs taken from STL's test data (Part I §5.1, data/test/Turb_6.npy) -->

### B.6 Tools and standards

<!-- U: from Appendix B, "Tools and standards" -->

### B.7 Borrowed terms

<!-- new: from Part I §2.4.1, rule 10 (decision of 1 December 2026, decisions.md): the literal marker "(STL's word)" that follows a term borrowed from the predecessor, and the list of the terms rule 10 marks today, each written with its marker: "planar" (STL's word), and its synonyms "single geometry" (STL's word) and "plain geometry" (STL's word), with the words ESTEL uses instead ("Cartesian" for 1D and 2D grids, "single-domain" for what is not a tensor product) -->
