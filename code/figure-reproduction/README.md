# Figure and table reproduction

This file is the authoritative map from every figure and table of the paper (`paper/main.tex`) to the code that reproduces it. Set up the environment first (`environment/README.md`), then run every command from the repository root.

Generated outputs go to `code/figure-reproduction/generated/`, which is gitignored. Nothing in this directory overwrites `paper/`. The authors regenerate the paper's own figures and `paper/numbers.tex` with `.venv/bin/python code/scripts/make_figures.py --paper`.

All per-figure scripts are thin wrappers around the functions in `code/scripts/make_figures.py`. The numbers quoted in the paper text enter `paper/main.tex` through the macros in `paper/numbers.tex`; `reproduce_all.py` regenerates that file and compares it byte for byte. The worked example of Sec. VI reads its inputs from `code/configs/resource_example.json`.

## Figures

| Paper artifact | Paper file | Script | Inputs | Generated output | Status | Notes |
|---|---|---|---|---|---|---|
| Fig. 1, circuit diagram | drawn in `paper/main.tex` (quantikz, `fig:circuit`) | none (LaTeX source) | — | — | manual-only | Schematic, not computed. Reproduced by compiling the paper with REVTeX 4.2 (`environment/README.md`); REVTeX was not available in the validation environment. |
| Fig. 2, window and state error | `paper/figures/fig2_window_error.pdf` | `code/figure-reproduction/fig02_window_error.py` | none (computed) | `code/figure-reproduction/generated/figures/fig2_window_error.pdf` | reproduced | Renders identically to the paper figure. The paper copy was regenerated from this code on 30 November 2026; an earlier copy labeled the dashed line in panel (a) "Bernstein bound", while the caption (correctly) calls it an estimate. Panel (b) uses $N=128$; panel (c) uses the two-tone burst at $N=64$, $d=16$. |
| Fig. 3, time-frequency planes | `paper/figures/fig3_planes.pdf` | `code/figure-reproduction/fig03_planes.py` | none (computed; fixed seed for the white signal) | `code/figure-reproduction/generated/figures/fig3_planes.pdf` | reproduced | The plotted $64\times64$ arrays are identical to the paper figure (checked by extracting the embedded images and comparing every cell). The PDF differs only in the resolution at which Matplotlib embeds the heat maps. |
| Fig. 4, acceptance function and success probability | `paper/figures/fig4_acceptance.pdf` | `code/figure-reproduction/fig04_acceptance.py` | none (computed; 300 fixed-seed white signals per $N$) | `code/figure-reproduction/generated/figures/fig4_acceptance.pdf` | reproduced | Renders identically to the paper figure. |
| Fig. 5, gate counts against $\ell$ | `paper/figures/fig5_resources.pdf` | `code/figure-reproduction/fig05_resources.py` | `code/configs/resource_example.json` (`gate_plot`: $p=8$, $d=10$) | `code/figure-reproduction/generated/figures/fig5_resources.pdf` | reproduced | Renders identically. Symbols count gates in the constructed circuit for $\ell\le8$; lines are the Table I formulas. |
| Fig. 6, arithmetic sub-circuits | drawn in `paper/main.tex` (quantikz, `fig:subcircuits`) | none (LaTeX source) | — | — | manual-only | Schematic, not computed; same as Fig. 1. The gates it shows are those built by `code/qst/circuit.py` and checked by `code/tests/test_circuit.py`. |

## Tables

| Paper artifact | Script | Generated output | Status | Notes |
|---|---|---|---|---|
| Table I, exact gate counts of the $T=1$ circuit | `code/figure-reproduction/tab01_gate_counts.py` | printed to the terminal | reproduced | Builds the gate-level circuit for 36 configurations and compares its gate counts by type with the closed forms in `code/qst/theory.py:gate_counts`; 0 mismatches. Also prints the Sec. VI totals at $\ell=10$, $p=8$, $d=10$ (16 781 gates, 84 qubits). The test `code/tests/test_theory.py::test_table1_gate_counts` covers 45 configurations. |
| Table II, resource conventions | none | — | manual-only | Asymptotic $\mathcal{O}$ entries derived in Sec. VI and App. B; nothing to compute. The concrete counts behind it are in `generated/resource_estimates.json` (from `reproduce_all.py`). |
| Table III, cost of S-transform tasks | none | — | manual-only | Asymptotic costs derived in Sec. VII and App. F; nothing to compute. The classical sampler it cites is checked by `code/tests/test_theory.py::test_thm5_classical_sampler`. |
| Table IV, registers and qubit count | `code/figure-reproduction/tab01_gate_counts.py` | printed to the terminal | reproduced | The total $7\ell+p+6$ is checked against the constructed circuit (`Layout.total`). The register contents after the compute stage are checked on every basis input by `code/tests/test_circuit.py::test_window_block_full_domain`. |

## Numbers quoted in the text

| Paper artifact | Script | Generated output | Status | Notes |
|---|---|---|---|---|
| All macros in `paper/numbers.tex` (Sec. VI worked example, Fig. 5 settings, $C_0$, convergence values, white-signal Monte Carlo) | `code/figure-reproduction/reproduce_all.py` (grouped wrapper) | `code/figure-reproduction/generated/numbers.tex`, `generated/resource_estimates.json` | reproduced | Grouped wrapper: runs all figure functions (writing Figs. 2–5 and the two extra figures below), then writes `numbers.tex` and exits with status 1 if it differs from `paper/numbers.tex`. Byte-identical in validation. |

The grouped wrapper also writes `generated/figures/fig4_psucc.pdf` (panel (b) of Fig. 4 on its own) and `generated/figures/fig7_acceptance_loglog.pdf` (a log-log view of the acceptance function at low frequencies). Neither appears in the paper.

## Quick claim checks

`.venv/bin/python code/figure-reproduction/quick_checks.py` runs in under a minute, prints one line per claim, and exits with status 1 on any failure. In validation, 19 of 19 checks passed.

| Paper anchor | Claim | Expected output |
|---|---|---|
| Sec. V, Eq. (bounds), (wbound) | $1/N\le P_{\rm succ}\le0.1201+6/N$; $\lvert W(k)-W_{\rm c}\rvert/N\le6/N+e^{-4\pi^2}$ | at $N=64,256,1024$: $\min W=1$, $\max W/N=0.12006$, $N\max\lvert W/N-W_{\rm c}/N\rvert=1.00$ |
| Sec. V, App. E | $I(0)=0.12006$, $C_0=0.2936$, $C_0+4e^{-\pi^2}=0.2938$, $c=3.759$ | the same values |
| App. D | $\rho_*=1.7782$ | 1.7782 |
| Sec. IV, Eq. (epsG) | $\max\lvert G_{\rm impl}-G\rvert\le\varepsilon_G$ | worst ratio 0.94, 0.97, 0.98 for $d=8,12,16$ at $N=128$, $p=2,\dots,14$ |
| Sec. VI | 84 qubits and 16 781 gates at $\ell=10$, $p=8$, $d=10$ | 84, 16 781 |
| Sec. VI, worked example | $(p,T,d)=(18,1,37)$; $\varepsilon_G\le1.56961\times10^{-5}<\delta_{\min}=1.58114\times10^{-5}$; 948 qubits; 262 143 rotations; 149 084 200 elementary gates, 56 066 434 CNOTs | the same values |

## Map from the paper's statements to the tests

Run all tests with `.venv/bin/python -m pytest -c code/pytest.ini` (see `environment/README.md` for the runtime). Test names keep the numbering of an earlier draft; the left column gives the current paper numbering.

| Paper statement | Tests |
|---|---|
| Theorem 1 (App. A), block encoding and $P_{\rm succ}$ | `test_theory.py::test_thm1_block_encoding_both_sign_conventions`, `test_circuit.py::test_full_circuit_dense`, `test_qiskit.py::test_qiskit_matches_reference` |
| Lemma 1 (App. B), restoring division | `test_theory.py::test_lemma1_restoring_division` |
| Proposition 1 (App. B), implemented window and clean work registers | `test_circuit.py::test_window_block_full_domain`, `test_theory.py::test_zero_frequency_row_exact`, `test_theory.py::test_boolean_expansion` |
| App. B, variable cutoff $T=2^r$ | `test_cutoffs.py` (all tests), `test_qiskit.py::test_qiskit_cutoff_rejection_superposition`, `test_qiskit.py::test_qiskit_variable_cutoff_transform` |
| Theorem 2 (App. C) and Proposition 2 (App. D), window error and Bernstein bound | `test_theory.py::test_thm2_window_error_and_prop2_bernstein_bound`, `test_theory.py::test_prop2_nearest_singularity`, `test_cutoffs.py::test_general_window_error_bound` |
| Theorem 3 (App. C), output-state error | `test_theory.py::test_thm3_state_error` |
| Proposition 3 (App. E), acceptance function and $P_{\rm succ}$ | `test_theory.py::test_thm4_success_probability`, `test_theory.py::test_thm4_constants`, `test_theory.py::test_thm4_real_signal_variance`, `test_regressions.py::test_continuum_zero_and_direct_integral` |
| Theorem 4 (App. F), exact classical sampler | `test_theory.py::test_thm5_classical_sampler`, `test_regressions.py::test_sampler_probabilities_without_dense_matrices` |
| Table I and Table IV | `test_theory.py::test_table1_gate_counts`, `test_cutoffs.py::test_general_gate_counts` |
| Sec. VI worked example ($p=18$, $d=37$) | `test_regressions.py::test_degree_37_at_paper_precision`, `test_regressions.py::test_degree_37_gate_level_window`, `test_qiskit.py::test_qiskit_degree_37_rotations` |
| App. G, numerical validation | all of the above |
