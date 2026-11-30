# Validation report

APP version 1.1.0. Stage: full validation of the staged candidate, before the first public release. Date: 30 November 2026. This report checks the publication package; it is not peer review.

## Result

**Not yet release-ready.** Structure, paths, environment, reproduction and privacy checks passed. Three items must be closed before the tagged public release (see "Open items").

## Checks

| Check | Result | Evidence |
|---|---|---|
| Required files (`AGENTS.md`, `README.md`, `LICENSE`, `paper/`) | passed | present at the repository root |
| `CLAUDE.md`, `.gitignore`, `environment/README.md`, `code/figure-reproduction/README.md` | passed | present |
| `AGENTS.md` frontmatter (protocol, protocol_version, title, authors, paper_format, version, domain) | passed | parsed as YAML; `paper_format: latex` matches `paper/main.tex` |
| `AGENTS.md` required sections (identity, summary, key results, where to look, reader-help mode, citation) | passed | all present; citation identical in `AGENTS.md` and `README.md` |
| Paths in `AGENTS.md`, `README.md`, `environment/README.md`, `code/figure-reproduction/README.md` | passed | every referenced file or directory resolves |
| Every paper figure and table listed in the reproduction map, with an allowed status | passed | Figs. 1-6 and Tables I-IV, plus the text numbers |
| Test suite | passed | `python3 -m pytest -c code/pytest.ini`: 59 passed in 5 min 23 s (Qiskit 2.6.2) |
| Text numbers | passed | `reproduce_all.py` regenerates `numbers.tex` byte-identical to `paper/numbers.tex` |
| Figures 2, 4, 5 | passed | regenerated PDFs render identically to `paper/figures/` |
| Figure 3 | passed | plotted arrays identical (embedded images compared cell by cell); only the embedding resolution differs |
| Table I and qubit count | passed | `tab01_gate_counts.py`: 36 configurations, 0 mismatches |
| Headline numbers | passed | `quick_checks.py`: 19/19 |
| Manuscript compiles, all citations and references resolve | passed with caveat | compiled with a preview stand-in for REVTeX 4.2; the final layout must be checked with real REVTeX |
| Privacy scan (credentials, personal paths, private notes, e-mail addresses) | passed | no matches; internal planning notes from the authors' bundle were not staged |
| Generated artifacts | passed | reproduction outputs are gitignored under `code/figure-reproduction/generated/` |
| License | passed with author confirmation pending | MIT for code, CC BY 4.0 for paper and documentation (draft terms, see open items) |
| Paper-agent smoke test | not performed | see `supplementary/paper-agent-test.md` |

## Findings recorded for the authors

1. App. G states that the Qiskit implementation agreed with the reference model "to $7\times10^{-16}$". With the staged code and Qiskit 2.6.2 the maximum amplitude deviation is $8.6\times10^{-16}$ (the test threshold is $10^{-12}$). The value depends on floating-point details of the Qiskit version; a version-independent wording such as "below $10^{-15}$" would match every run.
2. `paper/figures/fig2_window_error.pdf` was replaced by the figure the staged code generates. The previous copy labeled the dashed line in panel (a) "Bernstein bound"; the regenerated figure says "Bernstein estimate", as the caption does. The data are unchanged.
3. The worked-example input file `code/configs/resource_example.json` was missing from the authors' bundle. It was reconstructed from `paper/numbers.tex` ($\ell=132$, $\epsilon=10^{-3}$, $P_{\min}=10^{-3}$, $T=1$; Fig. 5 at $p=8$, $d=10$, $\ell=10$), and the regenerated `numbers.tex` is byte-identical to the paper's, which confirms the reconstruction.
4. The introduction now gives the repository URL instead of "the accompanying repository".

## Open items before the public release

1. Paper-agent smoke test (`supplementary/paper-agent-test.md`).
2. Author confirmation of the license terms, the author list and affiliations in `AGENTS.md` (in particular Natan Tamari's affiliation and spelling), and of findings 1-4.
3. Add the compiled `paper/main.pdf` (REVTeX build) and the arXiv identifier (`arxiv_id` in `AGENTS.md`, README link), then create the tag `v1.0.0`, the GitHub release, and `APP_PUBLICATION.json` with the hash of this report.
