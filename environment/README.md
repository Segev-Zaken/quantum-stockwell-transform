# Environment

This file is the source of truth for recreating the computational environment of this publication.

## Summary

- Tested platform: Linux x86_64 (glibc 2.39), Python 3.13.18, 30 November 2026.
- Primary toolchain: Python (NumPy, SciPy, Matplotlib, pytest). Qiskit is optional and is used only for the independent cross-check in `code/qiskit_port/` and `code/tests/test_qiskit.py`.
- Environment required: yes, for the code. Reading the paper needs nothing.
- External requirements: none for the code. Compiling the manuscript needs a TeX installation (see below).
- Hardware: any laptop. No GPU. The largest simulation is a 23-qubit dense state vector (about 130 MB of memory).

## Dependency Files

- `environment/requirements.txt` — the canonical Python dependency list (lower bounds; Qiskit pinned below 3).

## Setup From Repository Root

```sh
python3 -m venv .venv
.venv/bin/pip install -r environment/requirements.txt
```

Run every Python command from the repository root with the runner prefix:

```sh
.venv/bin/python <script>
```

Qiskit is listed in `requirements.txt`. To skip it, install the other four packages by hand; `code/tests/test_qiskit.py` then reports its tests as skipped.

## Commands

| Purpose | Command (from the repository root) | Runtime |
|---|---|---|
| Full test suite (closed forms vs. direct evaluation, gate-level circuit, Qiskit cross-check) | `.venv/bin/python -m pytest -c code/pytest.ini` | about 5.5 min (about 1 min without Qiskit) |
| Headline-number checks | `.venv/bin/python code/figure-reproduction/quick_checks.py` | under 1 min |
| All computed figures and the text numbers | `.venv/bin/python code/figure-reproduction/reproduce_all.py` | about 10 s |
| Overwrite the paper's own figures and `paper/numbers.tex` (authors only) | `.venv/bin/python code/scripts/make_figures.py --paper` | about 10 s |

The figure scripts are deterministic, because every random draw uses a fixed seed.

## Compiling the manuscript

`paper/main.tex` uses REVTeX 4.2 (`revtex4-2`, `apsrev4-2.bst`) and the packages `quantikz`, `physics`, `cleveref`, `bbding`, `dsfont`, `esint`, `bigints`, `centernot`, `cancel`, `nicefrac` and `microtype`, all in TeX Live 2023 or newer. From `paper/`:

```sh
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

| Software | Version | Required components | Access/license | Expected command | Tested here? | Notes |
|---|---|---|---|---|---|---|
| TeX Live | 2023 or newer | revtex (REVTeX 4.2), quantikz | free | `pdflatex`, `bibtex` | no | REVTeX was not available in the validation environment; the authors compile the paper with a full TeX Live. |

## Gitignored Local Environment Artifacts

- `.venv/`
- `__pycache__/`, `.pytest_cache/`
- `code/figure-reproduction/generated/`
- LaTeX build products in `paper/` (`*.aux`, `*.log`, `*.bbl`, `*.blg`, `*.out`, `*Notes.bib`)

## Validation Evidence

| Command | Working directory | Result | Notes |
|---|---|---|---|
| `python3 -m pytest -c code/pytest.ini` | repository root | passed | 59 passed in 5 min 23 s (Qiskit 2.6.2 installed); the Qiskit cross-check at $N=4$ takes about 3.7 min of this, the dense 22-qubit simulation about 46 s |
| `python3 code/figure-reproduction/reproduce_all.py` | repository root | passed | generated `numbers.tex` identical to `paper/numbers.tex`; 7.6 s |
| `python3 code/figure-reproduction/quick_checks.py` | repository root | passed | 19/19 checks |
| `python3 code/figure-reproduction/tab01_gate_counts.py` | repository root | passed | 36 configurations, 0 mismatches |

Versions used: NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, pytest 9.1.1, Qiskit 2.6.2. Qiskit 2.x deprecates `DraperQFTAdder` and `Gate.control(annotated=...)`, which `code/qiskit_port/qst_qiskit.py` uses; the tests print deprecation warnings and pass.
