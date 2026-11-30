"""
Qiskit implementation of the quantum Stockwell transform circuit.

Builds the same gate sequence as :mod:`qst.circuit` with Qiskit primitives
(``QFTGate``, ``DraperQFTAdder``, multi-controlled ``RYGate``) and checks it
against the reference model :mod:`qst.model`.  Run

    python qiskit_port/qst_qiskit.py

to execute the N = 4 cross-check (23 qubits).  Derivations: the accompanying paper.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Sequence, Tuple

import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

from qiskit import AncillaRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.library import DraperQFTAdder, QFTGate, RYGate
from qiskit.quantum_info import Statevector

# =====================================================================
# Reversible fixed-point division (paper, Lemma 1)
# =====================================================================


def unsigned_fixed_point_divider(a_bits: int, b_bits: int,
                                 fractional_bits: int):
    r"""Reversible long division.

    |a>|b>|0>_q|0>_r|0..0>_work -> |a>|b>|floor(2^f a/b)>_q|2^f a mod b>_r|0..0>.

    Register order: a, b, quotient, remainder, padded_denominator, flag.
    The quotient has n + f bits with n = max(a_bits, b_bits); the remainder and
    padded denominator have n + 1 bits.  b = 0 is not in the domain.
    """
    if a_bits < 1 or b_bits < 1:
        raise ValueError("a_bits and b_bits must be positive.")
    if fractional_bits < 0:
        raise ValueError("fractional_bits cannot be negative.")

    n = max(a_bits, b_bits)
    quotient_bits = n + fractional_bits
    remainder_bits = n + 1

    a = QuantumRegister(a_bits, "a")
    b = QuantumRegister(b_bits, "b")
    quotient = QuantumRegister(quotient_bits, "quotient")
    remainder = QuantumRegister(remainder_bits, "remainder")
    denominator = AncillaRegister(remainder_bits, "denominator")
    flag = AncillaRegister(1, "borrow")

    qc = QuantumCircuit(a, b, quotient, remainder, denominator, flag,
                        name="fixed_div")

    for i in range(b_bits):
        qc.cx(b[i], denominator[i])

    adder = DraperQFTAdder(remainder_bits, kind="fixed").to_gate(label="add")
    subtractor = adder.inverse()
    controlled_adder = adder.control(1)

    input_sources = []
    for source_index in reversed(range(n)):
        input_sources.append(source_index if source_index < a_bits else None)
    input_sources.extend([None] * fractional_bits)
    total_steps = len(input_sources)

    for step, source_index in enumerate(input_sources):
        quotient_index = total_steps - 1 - step

        for j in range(remainder_bits - 2, -1, -1):
            qc.swap(remainder[j], remainder[j + 1])

        if source_index is not None:
            qc.cx(a[source_index], remainder[0])

        qc.append(subtractor, [*denominator, *remainder])
        qc.cx(remainder[-1], flag[0])
        qc.x(quotient[quotient_index])
        qc.cx(flag[0], quotient[quotient_index])
        qc.append(controlled_adder, [flag[0], *denominator, *remainder])
        qc.x(quotient[quotient_index])
        qc.cx(quotient[quotient_index], flag[0])
        qc.x(quotient[quotient_index])

    for i in reversed(range(b_bits)):
        qc.cx(b[i], denominator[i])

    return qc.to_gate(label="fixed_div")


# =====================================================================
# Saturation predicate (paper, Sec. III)
# =====================================================================


def saturation_or_gate(quotient_bits: int, fractional_bits: int):
    """sat = OR(q[f], ..., q[n-1]); order: quotient, saturation."""
    if quotient_bits <= fractional_bits:
        raise ValueError("The quotient must have at least one integer bit.")

    q = QuantumRegister(quotient_bits, "q")
    saturation = QuantumRegister(1, "saturation")
    qc = QuantumCircuit(q, saturation, name="q>=1")
    high_bits = list(q[fractional_bits:])

    qc.x(saturation[0])
    for qubit in high_bits:
        qc.x(qubit)
    qc.mcx(high_bits, saturation[0])
    for qubit in reversed(high_bits):
        qc.x(qubit)
    return qc.to_gate(label="q>=1")


# =====================================================================
# Polynomial approximation of the composed angle (paper, Sec. III)
# =====================================================================


def target_rotation_angle(t):
    r"""F(t) = 2 acos(exp(-2 pi^2 t^2))."""
    t = np.asarray(t, dtype=float)
    g = np.clip(np.exp(-2.0 * np.pi ** 2 * t ** 2), 0.0, 1.0)
    return 2.0 * np.arccos(g)


def angle_polynomial_coefficients(degree: int) -> np.ndarray:
    """Power-basis coefficients c_k with F(t) ~= sum_k c_k t^k on [0, 1]."""
    if degree < 1:
        raise ValueError("Polynomial degree must be at least one.")

    def divided_function(t):
        t = np.asarray(t, dtype=float)
        result = np.empty_like(t)
        small = np.abs(t) < 1e-10
        result[small] = 4.0 * np.pi
        if np.any(~small):
            result[~small] = target_rotation_angle(t[~small]) / t[~small]
        return result

    chebyshev = Chebyshev.interpolate(divided_function, deg=degree - 1,
                                      domain=[0.0, 1.0])
    power = chebyshev.convert(kind=Polynomial)
    coefficients = np.zeros(degree + 1)
    coefficients[1:] = power.coef
    return coefficients


def polynomial_to_boolean_monomials(coefficients: Sequence[float],
                                    fractional_bits: int,
                                    tolerance: float = 1e-12) -> Dict[int, float]:
    r"""Expand P(t), t = sum_i 2^{i-f} q_i, as sum_S alpha_S prod_{i in S} q_i."""
    if fractional_bits < 1:
        raise ValueError("At least one fractional bit is required.")
    weights = [2.0 ** (i - fractional_bits) for i in range(fractional_bits)]
    total_terms = defaultdict(float)
    current_power = {0: 1.0}

    for degree, coefficient in enumerate(coefficients):
        if abs(coefficient) > tolerance:
            for mask, value in current_power.items():
                total_terms[mask] += coefficient * value
        if degree == len(coefficients) - 1:
            break
        next_power = defaultdict(float)
        for mask, value in current_power.items():
            for i, weight in enumerate(weights):
                next_power[mask | (1 << i)] += value * weight
        current_power = dict(next_power)

    return {mask: angle for mask, angle in total_terms.items()
            if abs(angle) > tolerance}


def apply_polynomial_variable_ry(circuit: QuantumCircuit, fractional_register,
                                 saturation_qubit, target_qubit,
                                 coefficients: Sequence[float],
                                 tolerance: float = 1e-12):
    r"""Apply Ry(P(q / 2^f)) when saturation_qubit = 0."""
    fractional_bits = len(fractional_register)
    monomials = polynomial_to_boolean_monomials(coefficients, fractional_bits,
                                                tolerance=tolerance)
    _apply_monomial_rotations(circuit, fractional_register, saturation_qubit,
                              target_qubit, monomials, tolerance)


def _apply_monomial_rotations(circuit, fractional_register, saturation_qubit,
                              target_qubit, monomials, tolerance=0.0):
    fractional_bits = len(fractional_register)
    circuit.x(saturation_qubit)
    for mask, angle in sorted(monomials.items()):
        if abs(angle) <= tolerance:
            continue
        selected = [fractional_register[i] for i in range(fractional_bits)
                    if (mask >> i) & 1]
        controls = [saturation_qubit, *selected]
        if len(controls) == 1:
            circuit.cry(angle, controls[0], target_qubit)
        else:
            circuit.append(RYGate(angle).control(len(controls)),
                           [*controls, target_qubit])
    circuit.x(saturation_qubit)


# =====================================================================
# Centred absolute value and zero-frequency flag (paper, Sec. III and App. A)
# =====================================================================


def add_constant(circuit: QuantumCircuit, target, constant: int, ctrl=None):
    """(Controlled) modular addition of a classical constant into ``target``."""
    n = len(target)
    circuit.append(QFTGate(n), list(target))
    for i in range(n):
        lam = 2.0 * math.pi * (constant % (1 << n)) / (2 ** (n - i))
        if abs(lam) < 1e-15:
            continue
        if ctrl is None:
            circuit.p(lam, target[i])
        else:
            circuit.cp(lam, ctrl, target[i])
    circuit.append(QFTGate(n).inverse(), list(target))


def centered_abs_gate(ell: int):
    r"""|x>|0> -> |x>| |x~| >, with x~ the signed representative of x mod 2^ell.

    Register order: x (ell qubits), out (ell qubits).  Because 0 <= |x~| <=
    2^{ell-1}, the result fits in ell bits.  The construction copies x, then
    conditionally applies a two's complement when the top bit of x is set.
    """
    x = QuantumRegister(ell, "x")
    out = QuantumRegister(ell, "cabs")
    qc = QuantumCircuit(x, out, name="centered_abs")
    sign = x[ell - 1]
    for i in range(ell):
        qc.cx(x[i], out[i])
    for i in range(ell):
        qc.cx(sign, out[i])
    add_constant(qc, out, 1, ctrl=sign)
    return qc.to_gate(label="|x~|")


# =====================================================================
# Step 2:  block-encoded Gaussian window
# =====================================================================


def _apply_cutoff_rejection(circuit, quotient, offset, isdc, borrow, scratch,
                            rejection, fractional_bits, cutoff):
    """Set the paper's rejection predicate and restore both scratch bits."""
    from qst.angles import cutoff_exponent
    r = cutoff_exponent(cutoff)
    if r == 0:
        circuit.append(saturation_or_gate(len(quotient), fractional_bits),
                       [*quotient, rejection])
        return

    def toggle_nonzero(wires, target):
        if wires:
            circuit.x(wires)
            circuit.mcx(list(wires), target)
            circuit.x(wires)
            circuit.x(target)

    high = quotient[fractional_bits + r:]
    toggle_nonzero(high, borrow)
    toggle_nonzero(offset, scratch)
    circuit.cx(borrow, rejection)
    circuit.x(borrow)
    circuit.mcx([borrow, isdc, scratch], rejection)
    circuit.x(borrow)
    toggle_nonzero(offset, scratch)
    toggle_nonzero(high, borrow)


def build_window_block(ell: int, fractional_bits: int = 8,
                       polynomial_degree: int = 12, *, cutoff=1
                       ) -> Tuple[QuantumCircuit, Dict[str, object]]:
    r"""Block-encode the polynomial window for T=2^r with an exact DC row."""
    from qst.angles import angle_monomials, cutoff_exponent
    r = cutoff_exponent(cutoff)
    f = fractional_bits
    quotient_bits = ell + f
    retained = min(f + r, quotient_bits)
    remainder_bits = ell + 1

    regA = QuantumRegister(ell, "regA")
    regB = QuantumRegister(ell, "regB")
    out = QuantumRegister(1, "out")
    mabs = AncillaRegister(ell, "mabs")
    nden = AncillaRegister(ell, "nden")
    isdc = AncillaRegister(1, "isdc")
    quotient = AncillaRegister(quotient_bits, "quotient")
    remainder = AncillaRegister(remainder_bits, "remainder")
    denomw = AncillaRegister(remainder_bits, "denomw")
    divflag = AncillaRegister(1, "divflag")
    saturation = AncillaRegister(1, "saturation")

    qc = QuantumCircuit(regA, regB, out, mabs, nden, isdc, quotient,
                        remainder, denomw, divflag, saturation, name="window")

    cabs = centered_abs_gate(ell)
    divider = unsigned_fixed_point_divider(ell, ell, f)
    monomials = angle_monomials(polynomial_degree, f, cutoff=cutoff,
                               quotient_bits=quotient_bits)

    div_wires = [*mabs, *nden, *quotient, *remainder, *denomw, divflag[0]]

    def forward(circ: QuantumCircuit):
        # centred absolute values: regB supplies the numerator, regA the denominator
        circ.append(cabs, [*regB, *mabs])
        circ.append(cabs, [*regA, *nden])
        # isdc = 1 iff n = 0, then nu_n <- max(|n~|, 1)
        circ.x(regA)
        circ.mcx(list(regA), isdc[0])
        circ.x(regA)
        circ.cx(isdc[0], nden[0])
        # q = floor(2^f |r~| / nu_n)
        circ.append(divider, div_wires)
        _apply_cutoff_rejection(circ, list(quotient), list(regB), isdc[0],
                                divflag[0], denomw[0], saturation[0], f, cutoff)

    forward(qc)

    # Rejected ratios and nonzero DC offsets rotate fully to |1>.
    qc.cry(math.pi, saturation[0], out[0])
    _apply_monomial_rotations(qc, quotient[:retained], saturation[0], out[0], monomials)

    undo = QuantumCircuit(*qc.qregs, name="undo")
    forward(undo)
    qc.append(undo.inverse().to_gate(label="uncompute"), qc.qubits)

    registers = {"regA": regA, "regB": regB, "out": out, "mabs": mabs,
                 "nden": nden, "isdc": isdc, "quotient": quotient,
                 "remainder": remainder, "denomw": denomw,
                 "divflag": divflag, "saturation": saturation}
    return qc, registers


# =====================================================================
# Full transform
# =====================================================================


def build_s_transform(N: int, signal: np.ndarray, fractional_bits: int = 8,
                      polynomial_degree: int = 12, *, cutoff=1
                      ) -> Tuple[QuantumCircuit, Dict[str, object]]:
    """Assemble Steps 0-3 for a length-N signal, N a power of two."""
    ell = int(round(math.log2(N)))
    if 1 << ell != N:
        raise ValueError("N must be a power of two.")

    window, regs = build_window_block(ell, fractional_bits, polynomial_degree,
                                      cutoff=cutoff)
    qc = QuantumCircuit(*window.qregs, name="s_transform")
    regA, regB = regs["regA"], regs["regB"]

    # ---- Step 0: uniform centre-frequency state and the input transform.
    signal = np.asarray(signal, dtype=complex)
    qc.initialize(Statevector(signal / np.linalg.norm(signal)), list(regB))
    qc.h(regA)
    # H[m] uses exp(-2 pi i m k / N): inverse QFT on register B
    qc.append(QFTGate(ell).inverse(), list(regB))

    # ---- Step 1: coherent modular subtraction |n>|m> -> |n>|m - n>.
    qc.append(DraperQFTAdder(ell, kind="fixed").inverse(),
              [*regA, *regB])

    # ---- Step 2: block-encoded Gaussian window.
    qc.append(window.to_gate(label="window"), qc.qubits)

    # ---- Step 3: forward QFT to the S-transform time index.
    qc.append(QFTGate(ell), list(regB))
    return qc, regs


def postselect_output(qc: QuantumCircuit, regs, ell: int):
    """Keep the block with ancilla C = 0 and all work registers in |0>.

    Returns the normalised amplitude matrix Phi[n, j], the post-selection
    probability, and the population that leaked into the work registers.
    """
    state = Statevector.from_instruction(qc).data
    order = {q: i for i, q in enumerate(qc.qubits)}
    N = 1 << ell

    a_bits = [order[q] for q in regs["regA"]]
    b_bits = [order[q] for q in regs["regB"]]
    out_bit = order[regs["out"][0]]
    work_bits = []
    for key in ("mabs", "nden", "isdc", "quotient", "remainder", "denomw",
                "divflag", "saturation"):
        work_bits.extend(order[q] for q in regs[key])

    idx = np.arange(state.size)
    work_mask = 0
    for wb in work_bits:
        work_mask |= 1 << wb
    work_zero = (idx & work_mask) == 0
    residual = float((np.abs(state[~work_zero]) ** 2).sum())

    keep = work_zero & (((idx >> out_bit) & 1) == 0)
    sel = idx[keep]
    n_vals = np.zeros(sel.size, dtype=np.int64)
    j_vals = np.zeros(sel.size, dtype=np.int64)
    for i, qb in enumerate(a_bits):
        n_vals |= ((sel >> qb) & 1) << i
    for i, qb in enumerate(b_bits):
        j_vals |= ((sel >> qb) & 1) << i

    phi = np.zeros((N, N), dtype=complex)
    phi[n_vals, j_vals] = state[sel]
    p_succ = float((np.abs(phi) ** 2).sum())
    return phi / math.sqrt(p_succ), p_succ, residual


# =====================================================================
# Self-test
# =====================================================================


def _self_test():
    import qst.model as M

    N, f, d = 4, 3, 8
    h = M.signal_two_tone_burst(N, 1, 3)
    qc, regs = build_s_transform(N, h, f, d)
    ell = int(round(math.log2(N)))
    phi, p_succ, residual = postselect_output(qc, regs, ell)

    phi_ref, p_ref = M.quantum_s_transform(h, f, d)
    s_classical = M.classical_s_transform(h)

    print(f"qubits                       : {qc.num_qubits}")
    print(f"work-register residue        : {residual:.3e}")
    print(f"P_succ  qiskit / reference   : {p_succ:.10f} / {p_ref:.10f}")
    print(f"max |Phi_qiskit - Phi_ref|   : {np.abs(phi - phi_ref).max():.3e}")
    print(f"relative error vs. classical : "
          f"{M.relative_error(phi, s_classical):.3e}")


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    _self_test()
