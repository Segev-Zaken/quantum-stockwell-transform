"""Reproduce Table I (exact gate counts of the T=1 circuit) and the qubit count 7*ell+p+6.

Run from the repository root:  .venv/bin/python code/figure-reproduction/tab01_gate_counts.py

For each configuration it builds the gate-level circuit, counts its gates by type,
and compares them with the closed forms of Table I (code/qst/theory.py:gate_counts).
It then prints the totals quoted in Sec. VI for ell=10, p=8, d=10. Runtime: about 30 s.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))

import qst.theory as T  # noqa: E402
from qst.circuit import s_transform_circuit  # noqa: E402

if __name__ == "__main__":
    bad = 0
    for ell in (2, 3, 4, 6):
        for p in (2, 5, 8):
            for d in (2, 4, 9):
                qc, lay = s_transform_circuit(ell, p, d)
                ok = qc.gate_counts() == T.gate_counts(ell, p, d) and lay.total == 7 * ell + p + 6
                bad += not ok
    print(f"36 configurations: gate counts by type and qubits = 7*ell+p+6 match Table I: {bad == 0} (mismatches={bad})")
    g = T.gate_counts(10, 8, 10)
    print("ell=10, p=8, d=10: total gates", sum(g.values()), "(paper: 16 781); phase gates", g["cp"] + g["mcp2"],
          "; qubits", 7 * 10 + 8 + 6, "(paper: 84)")
    for k in sorted(g):
        print(f"  {k:6s} {g[k]}")
    sys.exit(0 if bad == 0 else 1)
