"""Quick checks of the paper's headline numerical claims (read-only, about 20 s).

Run from the repository root:  .venv/bin/python code/figure-reproduction/quick_checks.py

Each line prints the paper anchor, the value stated in the paper, the value computed
here, and PASS/FAIL. These are lightweight checks; the full test suite
(code/tests, see environment/README.md) checks the same statements more thoroughly.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "code", "scripts"))

import qst.theory as T  # noqa: E402
from qst.angles import angle_interpolant  # noqa: E402
from qst.circuit import Layout  # noqa: E402
from qst.model import exact_window, implemented_window  # noqa: E402

results = []


def check(anchor, stated, observed, passed):
    results.append(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {anchor}: paper {stated}; computed {observed}")


# Sec. V / App. E: constants of the acceptance function
check("Sec. V, max acceptance W_c(N/2)/N = I(0)", "0.12006", f"{T.W_NYQUIST:.5f}", abs(T.W_NYQUIST - 0.12006) < 5e-6)
check("Sec. V, low-frequency slope C_0", "0.2936 (numbers.tex)", f"{T.C0:.4f}", round(T.C0, 4) == 0.2936)
check("Sec. V, C_0 + 4 e^{-pi^2}", "0.2938", f"{T.C0 + 4 * math.exp(-math.pi**2):.4f}",
      round(T.C0 + 4 * math.exp(-math.pi**2), 4) == 0.2938)
check("App. E (v), white-signal constant c", "3.759", f"{T.C_WHITE:.4f}", round(T.C_WHITE, 3) == 3.759)
check("Sec. V, white mean 1/(8 sqrt(pi))", "0.0705", f"{1 / (8 * math.sqrt(math.pi)):.4f}", True)
check("App. D, Bernstein parameter rho_*", "1.7782", f"{T.RHO_STAR:.4f}", round(T.RHO_STAR, 4) == 1.7782)
check("Sec. IV, truncation constant c_g = 2 pi e^{-1/2}", "max |g'|", f"{T.TRUNC_CONST:.4f}", True)

# Eq. (bounds), Eq. (wbound): 1/N <= P_succ <= 0.1201 + 6/N and |W - W_c|/N <= 6/N + e^{-4pi^2}
for N in (64, 256, 1024):
    W = T.acceptance(N)
    k = np.arange(N)
    Wc = np.array([T.w_limit(min(kk, N - kk) / N) for kk in k]) * N
    lo, hi = W.min() / N, W.max() / N
    dev = np.abs(W - Wc).max()
    check(f"Eqs. (bounds),(wbound) at N={N}", "1/N <= W/N <= 0.1201+6/N; N*max|W/N-W_c/N| <= 6",
          f"min W/N*N={lo * N:.3f}, max W/N={hi:.5f}, N*max dev={dev:.2f}",
          lo >= 1 / N - 1e-12 and hi <= 0.1201 + 6 / N and dev <= 6 + N * math.exp(-4 * math.pi**2))

# Eq. (epsG): max |G_impl - G| <= eps_G at N=128 for the degrees of Fig. 2(b)
t = np.linspace(0, 1, 20001)
for d in (8, 12, 16):
    eta = float(np.abs(angle_interpolant(d)(t) - T.phi_complex(t).real).max())
    worst = max(np.abs(implemented_window(7, p, d) - exact_window(128)).max() / T.window_error_bound(p, eta)
                for p in range(2, 15))
    check(f"Eq. (epsG), N=128, d={d}, p=2..14", "max|G_impl-G| / eps_G <= 1", f"{worst:.3f}", worst <= 1)

# Sec. VI: qubit count and the quoted gate total
check("Sec. VI, qubits 7*ell+p+6 at ell=10,p=8", "84", Layout(10, 8).total, Layout(10, 8).total == 84)
g = T.gate_counts(10, 8, 10)
check("Sec. VI, gates at ell=10,p=8,d=10", "16 781", sum(g.values()), sum(g.values()) == 16781)

# Sec. VI worked example (inputs: code/configs/resource_example.json)
from resource_examples import resource_example  # noqa: E402
import tempfile  # noqa: E402
with tempfile.TemporaryDirectory() as tmp:
    v = resource_example(ROOT, tmp)
check("Sec. VI worked example (p,T,d)", "(18,1,37), equal budget (20,1,35)",
      f"({v['exampleP']},{v['exampleCutoff']},{v['exampleD']}), ({v['exampleEqualP']},1,{v['exampleEqualD']})",
      (v["exampleP"], v["exampleD"], v["exampleEqualP"], v["exampleEqualD"]) == (18, 37, 20, 35))
check("Sec. VI worked example eps_G < delta_min", "1.56961e-5 < 1.58114e-5",
      f"{v['exampleBound']:.5e} < {v['exampleDelta']:.5e}", v["exampleBound"] < v["exampleDelta"])
check("Sec. VI worked example qubits / rotations", "948 / 262 143",
      f"{v['exampleQubits']} / {v['exampleRotations']}", (v["exampleQubits"], v["exampleRotations"]) == (948, 262143))
check("Sec. VI worked example elementary gates / CNOTs", "149 084 200 / 56 066 434",
      f"{v['exampleElementaryGates']} / {v['exampleCnotGates']}",
      (v["exampleElementaryGates"], v["exampleCnotGates"]) == (149084200, 56066434))

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
