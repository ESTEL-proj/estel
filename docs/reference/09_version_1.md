<!-- AGENTS: DO NOT EDIT. Changing this file needs CODEOWNER approval. -->

[The reference](README.md)

## 9. ESTEL 1.0.0

<!-- new: what ESTEL 1.0.0 contains, from Part II §9 (title "Sources and scope of the transfer"); one paragraph: 1.0.0 is the frozen skeleton of §1.2, with STATISTICS_REFERENCE = 1; its sources are in Appendix B.1 -->

### 9.1 Scope

<!-- R: from Part II §9.3; rewrite: the table keeps its columns "Area", "In 1.0.0" and "Later" (the register cards), with "as in STL" dropped from the header and from the cells ("vanilla ScatCov" becomes the name of the families in ESTEL; "STL's conjugate duplicates kept" becomes "the conjugate duplicates kept"; the row "Utilities" without the history of T6.2); the paragraph "HEALPix in step 1" keeps the result (convolution and downsampling on NumPy tables, through `gather_weighted` and `segment_sum`, on every backend; no SHT in 1.0.0, LF24) and moves its provenance (the classes of healpix-analyse, `TorchGeometry`, the pinned test-only dependency) to Appendix B.2 -->

### 9.2 Interfaces reserved for later steps

<!-- E: from Part II §9.4; edit: the column "Used in step 2 by" cites §10.3, §10.4, §10.4.3 and §10.5.8 instead of Part III; the row `_global_sum` unchanged; the closing sentence (a test per reserved interface) unchanged -->

### 9.3 Package tree

<!-- E: from Part II §11; edit: the tree as it is at 1.0.0 (checked against `git ls-files` when written), the markers `(step 2)` and `(reserved)` kept, the citations of Part I and Part IV §22 rewritten through MAPPING.md; `tools/stl_parity/` and `tests/parity/` marked as frozen with the archive (Appendix B.4) -->

### 9.4 Tags

<!-- E: from Part II §12.1; edit: the table of tags kept, as the vocabulary of `docs/agents/architecture.md` and of the comments; the paragraph after it drops the column "Origin" and the function inventory (not carried over: `api/manifest.json`, the docstrings and the API pages serve), keeping the rule that names tagged I or N are private and class names follow PEP 8 (§2.4) -->
