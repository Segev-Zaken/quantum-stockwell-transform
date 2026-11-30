# Resource-Efficient Quantum Implementation of the Stockwell Transform

Segev Zaken, Nadav Carmel, Evgenii Zheltonozhskii (Helen Diller Quantum Center and Department of Physics, Technion -- Israel Institute of Technology), Natan Tamari and Nir Weinberger (Faculty of Electrical and Computer Engineering, Technion -- Israel Institute of Technology)

We construct a quantum circuit that block-encodes the full discrete Stockwell (S-) transform plane of an amplitude-encoded signal with a single post-selected ancilla, and we derive its error, its post-selection probability, and its gate-level cost analytically. The post-selection probability is the spectral average of a universal, signal-independent acceptance function and lies between $1/N$ and $0.1201+6/N$; a classical sampler with the same output distribution rules out an exponential advantage for signals given as arrays, while quantum-native inputs can be transformed in polylogarithmic time.

Paper: [`paper/main.tex`](paper/main.tex) (the arXiv link will be added on release).

## Talk to this paper

This paper is published with an AI agent ([Agentic Publication Protocol](https://github.com/LionSR/AgenticPublicationProtocol)). Clone this repository and open it in an AI coding agent to ask questions about the construction and the proofs, reproduce figures, and check numbers.

**Claude Code:** clone and open; it reads `AGENTS.md` automatically. Or use `/load-paper https://github.com/Segev-Zaken/quantum-stockwell-transform`.

**Codex or other agents:** clone and open; any agent that reads `AGENTS.md` picks up the paper context.

## Repository

```
paper/          manuscript (LaTeX), bibliography, generated numbers, Figs. 2-5
code/qst/       gate-level simulator, circuit construction, rotation angles, reference model, closed forms
code/qiskit_port/   independent Qiskit implementation of the same circuit
code/tests/     tests of every theorem, proposition and table against direct evaluation
code/scripts/   figure and number generators
code/configs/   inputs of the Sec. VI worked example
code/figure-reproduction/   per-figure scripts, quick claim checks, reproduction map
environment/    dependency list and setup instructions
supplementary/  validation report and paper-agent test record
```

## Figures

Authoritative figure/table reproduction map: [`code/figure-reproduction/README.md`](code/figure-reproduction/README.md). Figures 2–5, Tables I and IV, and every number quoted in the text are reproduced by code; Figures 1 and 6 are circuit diagrams drawn in LaTeX, and Tables II and III are analytic.

## Reproducing results

### Setup

See [`environment/README.md`](environment/README.md) for the tested platform, the dependency file, setup commands and the runner prefix. In short (Python 3.10 or newer):

```sh
python3 -m venv .venv
.venv/bin/pip install -r environment/requirements.txt
```

### Run figures and checks

```sh
.venv/bin/python code/figure-reproduction/quick_checks.py     # headline numbers, under a minute
.venv/bin/python code/figure-reproduction/reproduce_all.py    # all computed figures and numbers.tex, about 10 s
```

Outputs go to `code/figure-reproduction/generated/`. Commands for single figures and tables are in the reproduction map.

### Full test suite

```sh
.venv/bin/python -m pytest -c code/pytest.ini
```

This takes about 5.5 minutes (see `environment/README.md`); the Qiskit cross-checks simulate circuits of up to 23 qubits.

## How the circuit is simulated

The circuit has $7\ell+p+6$ qubits, so a dense state vector of the full circuit is feasible only at $N=4$. The tests use three levels: the arithmetic blocks are checked on every computational basis input; the window block is checked on all $N^2$ inputs for $\ell\le4$ with a sparse simulator; and the full circuit is simulated densely at $N=4$, both with the built-in simulator and in Qiskit. Proposition 1 shows that the circuit realizes exactly the window `implemented_window` in `code/qst/model.py`, so outputs at larger $N$ (Figs. 2 and 3) are computed from that window without further approximation.

## Citation

```bibtex
@misc{zaken2026stockwell,
  title  = {Resource-Efficient Quantum Implementation of the Stockwell Transform},
  author = {Zaken, Segev and Carmel, Nadav and Zheltonozhskii, Evgenii and Tamari, Natan and Weinberger, Nir},
  year   = {2026},
  note   = {Agentic Publication Protocol release v1.0.0},
  url    = {https://github.com/Segev-Zaken/quantum-stockwell-transform}
}
```

## License

Code under `code/` and `environment/`: MIT. Manuscript, figures and documentation: CC BY 4.0. See [`LICENSE`](LICENSE).
