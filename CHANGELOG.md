# Changelog

The release notes of ESTEL: one entry per released version, the newest first. The release
workflow (`.github/workflows/release.yml`) takes the text of the tagged version's entry, word for
word, as the text of its GitHub Release.

An entry is the heading `## ESTEL <version> (<YYYY-MM-DD>)`, the one `towncrier build` writes,
then a line with the two reference counters the version ships, the values of
`STATISTICS_REFERENCE` and `SYNTHESIS_REFERENCE` in `src/estel/_reference.py`, then the notes:

```markdown
## ESTEL 1.0.0 (2026-12-15)

Reference counters: statistics 1, synthesis 0

The notes, in Markdown, with headings of level 3 (`###`) and below.
```

The GitHub Release takes everything below the heading, up to the next entry. `make check` runs
`tools/check_changelog.py`, which checks the form of every entry, its counters line included
(`towncrier build` does not write it), but never compares the counters with
`src/estel/_reference.py`: a later bump of a counter leaves the released entries as they are. On a
tag `v<version>`, the release workflow checks that the entry exists with the counters of
`src/estel/_reference.py`, before anything is published; the release PR can run the same check by
hand, `python tools/check_changelog.py --release <version>`. This header has no level-2 heading; the
entries go below the next line.

<!-- towncrier release notes start -->
