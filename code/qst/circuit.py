"""
Gate-level construction of the quantum Stockwell transform circuit.

Register layout (little-endian throughout; 7*ell + p + 6 qubits):

    regA        ell     centre-frequency index n
    regB        ell     spectral / time index
    out         1       block-encoding ancilla C
    mabs        ell     |r~|, centred absolute shifted frequency
    nden        ell     nu_n = max(|n~|, 1)
    isdc        1       flag, 1 iff n = 0
    quotient    ell+p   q = floor(2^p |r~| / nu_n)
    remainder   ell+1   division work register
    denomw      ell+1   division work register
    divflag     1       borrow flag
    sat         1       rejection flag: t >= T or (n = 0, m != 0)

See Secs. II-III and Appendix A of the paper for the derivation of every stage.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np
from numpy.polynomial import Polynomial

from .gates import Circuit, qft, simulate, simulate_basis
from .angles import angle_interpolant, angle_monomials, target_rotation_angle, cutoff_exponent

# ---------------------------------------------------------------------------
# 1.  Polynomial approximation of the composed rotation angle
# ---------------------------------------------------------------------------


def angle_polynomial_coefficients(degree: int, *, cutoff=1) -> np.ndarray:
    """Power coefficients for low-degree analytical checks.

    High-degree power evaluation is ill-conditioned. Circuit compilation uses
    angle_monomials and the emulator uses evaluate_angle instead.
    """
    power = angle_interpolant(degree, cutoff=cutoff).convert(kind=Polynomial)
    coeffs = np.zeros(degree + 1)
    coeffs[1:] = power.coef
    return coeffs


def polynomial_to_boolean_monomials(coefficients: Sequence[float],
                                    fractional_bits: int,
                                    tolerance: float = 1e-12) -> Dict[int, float]:
    """Expand P(t), t = sum_i 2^{i-f} q_i, as a multilinear Boolean polynomial.

    Returns a dictionary mapping a bit mask (the support set S) to the
    coefficient alpha_S.  For fixed degree d the number of terms is
    O(sum_{k<=d} C(f, k)) = O(f^d), not O(2^f).
    """
    if fractional_bits < 1:
        raise ValueError("at least one fractional bit is required")
    weights = [2.0 ** (i - fractional_bits) for i in range(fractional_bits)]
    total = defaultdict(float)
    current = {0: 1.0}
    for deg, coeff in enumerate(coefficients):
        if abs(coeff) > tolerance:
            for mask, val in current.items():
                total[mask] += coeff * val
        if deg == len(coefficients) - 1:
            break
        nxt = defaultdict(float)
        for mask, val in current.items():
            for i, w in enumerate(weights):
                nxt[mask | (1 << i)] += val * w
        current = dict(nxt)
    return {m: a for m, a in total.items() if abs(a) > tolerance}


# ---------------------------------------------------------------------------
# 2.  Reversible fixed-point division
# ---------------------------------------------------------------------------


def fixed_point_divider(a_bits: int, b_bits: int, fractional_bits: int) -> Circuit:
    """Reversible restoring division.

    On zeroed work registers,
        |a>|b>|0>_q |0>_r |0>_d |0>_flag
          ->  |a>|b>|floor(2^f a / b)>_q |2^f a mod b>_r |0>_d |0>_flag .

    Qubit order: a, b, quotient, remainder, padded denominator, borrow flag.
    The quotient has n + f bits with n = max(a_bits, b_bits); the remainder and
    padded denominator have n + 1 bits.  b = 0 is outside the domain.
    """
    if a_bits < 1 or b_bits < 1:
        raise ValueError("a_bits and b_bits must be positive")
    if fractional_bits < 0:
        raise ValueError("fractional_bits cannot be negative")

    n = max(a_bits, b_bits)
    q_bits = n + fractional_bits
    r_bits = n + 1

    off_a = 0
    off_b = off_a + a_bits
    off_q = off_b + b_bits
    off_r = off_q + q_bits
    off_d = off_r + r_bits
    off_f = off_d + r_bits
    total = off_f + 1

    a = list(range(off_a, off_a + a_bits))
    b = list(range(off_b, off_b + b_bits))
    quo = list(range(off_q, off_q + q_bits))
    rem = list(range(off_r, off_r + r_bits))
    den = list(range(off_d, off_d + r_bits))
    flag = off_f

    qc = Circuit(total, "fixed_div")

    # Copy b into the padded (n+1)-bit denominator register.
    for i in range(b_bits):
        qc.cx(b[i], den[i])

    # Numerator bits are consumed most significant first; the f trailing
    # fractional steps feed in zeros.
    sources: List[int] = []
    for s in reversed(range(n)):
        sources.append(a[s] if s < a_bits else None)
    sources.extend([None] * fractional_bits)
    steps = len(sources)

    for step, src in enumerate(sources):
        qi = steps - 1 - step

        # Reversible left shift: on the valid subspace the old top bit is 0,
        # so the cyclic rotation acts as R <- 2R.
        for j in range(r_bits - 2, -1, -1):
            qc.swap(rem[j], rem[j + 1])

        if src is not None:
            qc.cx(src, rem[0])

        # Trial subtraction  R <- R - D  (mod 2^{n+1}).
        qc.addmod(den, rem, subtract=True)

        # Both operands are below 2^n, so the top bit is the borrow.
        qc.cx(rem[-1], flag)

        # Quotient bit = NOT borrow.
        qc.x(quo[qi])
        qc.cx(flag, quo[qi])

        # Restore if a borrow occurred.
        qc.addmod(den, rem, subtract=False, ctrl=flag)

        # Clear the borrow flag using quotient_bit = NOT borrow.
        qc.x(quo[qi])
        qc.cx(quo[qi], flag)
        qc.x(quo[qi])

    for i in reversed(range(b_bits)):
        qc.cx(b[i], den[i])

    return qc


def divider_reference(a: int, b: int, a_bits: int, b_bits: int,
                      fractional_bits: int) -> Tuple[int, int]:
    """Bit-exact Python mirror of :func:`fixed_point_divider`."""
    n = max(a_bits, b_bits)
    r_bits = n + 1
    mod = 1 << r_bits
    rem = 0
    quo = 0
    sources = [(a >> s) & 1 if s < a_bits else 0 for s in reversed(range(n))]
    sources += [0] * fractional_bits
    steps = len(sources)
    for step, bit in enumerate(sources):
        qi = steps - 1 - step
        rem = ((rem << 1) | ((rem >> (r_bits - 1)) & 1)) % mod
        rem ^= bit  # numerator bit lands in the freshly vacated LSB
        rem = (rem - b) % mod
        borrow = (rem >> (r_bits - 1)) & 1
        if borrow:
            rem = (rem + b) % mod
        quo |= (1 - borrow) << qi
    return quo, rem


def saturation_or(quotient_bits: int, fractional_bits: int) -> Circuit:
    """sat = OR(q[f], ..., q[n-1]); sat = 1 exactly when q / 2^f >= 1.

    Qubit order: quotient, saturation.
    """
    if quotient_bits <= fractional_bits:
        raise ValueError("the quotient needs at least one integer bit")
    qc = Circuit(quotient_bits + 1, "q_ge_one")
    high = list(range(fractional_bits, quotient_bits))
    sat = quotient_bits
    qc.mcx(high, sat, ctrl_state=(0,) * len(high))
    qc.x(sat)
    return qc


def apply_polynomial_variable_ry(qc: Circuit, frac_qubits: Sequence[int],
                                 sat_qubit: int, target: int,
                                 coefficients: Sequence[float],
                                 tolerance: float = 1e-12) -> int:
    """Apply Ry(P(q / 2^f)) to ``target`` conditioned on sat = 0.

    Rotations about a common axis commute and their angles add, so the sequence
    of multi-controlled Ry gates realises a single rotation by P(t_q).  Returns
    the number of rotations emitted.
    """
    f = len(frac_qubits)
    mon = polynomial_to_boolean_monomials(coefficients, f, tolerance)
    return _apply_monomial_rotations(qc, frac_qubits, sat_qubit, target, mon, tolerance)


def _apply_monomial_rotations(qc, frac_qubits, sat_qubit, target, mon, tolerance=0.0):
    f = len(frac_qubits)
    count = 0
    for mask, angle in sorted(mon.items()):
        if abs(angle) <= tolerance:
            continue
        ctrls = [sat_qubit] + [frac_qubits[i] for i in range(f)
                               if (mask >> i) & 1]
        state = [0] + [1] * (len(ctrls) - 1)
        qc.mcry(angle, ctrls, target, ctrl_state=state)
        count += 1
    return count


# ---------------------------------------------------------------------------
# 3.  Centred absolute value and the zero-frequency flag
# ---------------------------------------------------------------------------


def centered_abs(ell: int) -> Circuit:
    """|x>|0>  ->  |x>| |x~| >, where x~ is the signed representative of x mod 2^ell.

    Qubit order: x (ell qubits), out (ell qubits).  The result satisfies
    0 <= |x~| <= 2^{ell-1} and therefore fits in ell bits.
    """
    qc = Circuit(2 * ell, "centered_abs")
    x = list(range(ell))
    out = list(range(ell, 2 * ell))
    sign = x[ell - 1]
    for i in range(ell):
        qc.cx(x[i], out[i])
    # Controlled two's complement: negate the bits, then add one.
    for i in range(ell):
        qc.mcx([sign], out[i])
    _add_constant(qc, out, 1, ctrl=sign)
    return qc


def _add_constant(qc: Circuit, target: Sequence[int], constant: int,
                  ctrl: int = None) -> None:
    """(Controlled) modular addition of a classical constant into ``target``."""
    qc.addconst(target, constant, ctrl=ctrl)


# ---------------------------------------------------------------------------
# 4.  Full circuit
# ---------------------------------------------------------------------------


class Layout:
    """Qubit index bookkeeping for the full transform circuit."""

    def __init__(self, ell: int, fractional_bits: int):
        f = fractional_bits
        self.ell = ell
        self.f = f
        n = ell
        self.q_bits = n + f
        self.r_bits = n + 1
        idx = 0

        def alloc(k):
            nonlocal idx
            r = list(range(idx, idx + k))
            idx += k
            return r

        self.regA = alloc(ell)
        self.regB = alloc(ell)
        self.out = alloc(1)[0]
        self.mabs = alloc(ell)
        self.nden = alloc(ell)
        self.isdc = alloc(1)[0]
        self.quotient = alloc(self.q_bits)
        self.remainder = alloc(self.r_bits)
        self.denomw = alloc(self.r_bits)
        self.divflag = alloc(1)[0]
        self.sat = alloc(1)[0]
        self.total = idx
        self.work = (self.mabs + self.nden + [self.isdc] + self.quotient
                     + self.remainder + self.denomw + [self.divflag, self.sat])


def rejection_flag(lay: Layout, *, cutoff=1) -> Circuit:
    """Toggle f_s=[t>=T or (n=0,m!=0)] using the cleared divider scratch.

    The quotient and DC flag must already have been computed. Both scratch
    bits return to zero. At T=1 the DC condition is implied by the quotient,
    preserving the baseline gate sequence and Table I counts.
    """
    r = cutoff_exponent(cutoff)
    qc = Circuit(lay.total, "rejection")
    if r == 0:
        qc.compose(saturation_or(lay.q_bits, lay.f), lay.quotient + [lay.sat])
        return qc

    def toggle_nonzero(wires, target):
        if wires:
            qc.mcx(wires, target, ctrl_state=(0,) * len(wires))
            qc.x(target)

    high = lay.quotient[lay.f + r:]
    toggle_nonzero(high, lay.divflag)
    toggle_nonzero(lay.regB, lay.denomw[0])
    qc.cx(lay.divflag, lay.sat)
    # The second condition excludes the first, so XOR implements their union.
    qc.mcx([lay.divflag, lay.isdc, lay.denomw[0]], lay.sat,
           ctrl_state=(0, 1, 1))
    toggle_nonzero(lay.regB, lay.denomw[0])
    toggle_nonzero(high, lay.divflag)
    return qc


def window_block(lay: Layout, degree: int, uncompute: bool = True, *, cutoff=1) -> Circuit:
    """Step 2 with T=2^r, r>=0, including exact rejection of the DC row."""
    ell, f = lay.ell, lay.f
    r = cutoff_exponent(cutoff)
    retained = min(f + r, lay.q_bits)
    qc = Circuit(lay.total, "window")

    cabs = centered_abs(ell)
    div = fixed_point_divider(ell, ell, f)
    reject = rejection_flag(lay, cutoff=cutoff)
    monomials = angle_monomials(degree, f, cutoff=cutoff, quotient_bits=lay.q_bits)

    div_wires = (lay.mabs + lay.nden + lay.quotient + lay.remainder
                 + lay.denomw + [lay.divflag])

    def forward(c: Circuit) -> None:
        # |m~| and |n~|
        c.compose(cabs, lay.regB + lay.mabs)
        c.compose(cabs, lay.regA + lay.nden)
        # isdc = 1 iff n = 0
        c.mcx(lay.regA, lay.isdc, ctrl_state=(0,) * ell)
        # nu_n <- max(|n~|, 1): only the n = 0 branch is touched
        c.mcx([lay.isdc], lay.nden[0])
        # q = floor(2^f |m~| / nu_n)
        c.compose(div, div_wires)
        c.compose(reject, list(range(lay.total)))

    forward(qc)

    # Rejected ratios and nonzero offsets in the DC row rotate fully to |1>.
    qc.cry(math.pi, lay.sat, lay.out)
    _apply_monomial_rotations(qc, lay.quotient[:retained], lay.sat, lay.out, monomials)

    if uncompute:
        inv = Circuit(lay.total, "window_undo")
        forward(inv)
        qc.compose(inv.inverse(), list(range(lay.total)))
    return qc


def s_transform_circuit(ell: int, fractional_bits: int, degree: int,
                        approximation_degree: int = 0, *, cutoff=1
                        ) -> Tuple[Circuit, Layout]:
    """Build the full transform U (Steps 0-3), excluding input-state preparation."""
    lay = Layout(ell, fractional_bits)
    qc = Circuit(lay.total, "s_transform")

    # ---- Step 0: centre-frequency superposition and input Fourier transform
    for q in lay.regA:
        qc.h(q)
    qc.compose(qft(ell, inverse=True,
                   approximation_degree=approximation_degree), lay.regB)

    # ---- Step 1: coherent frequency shift
    qc.addmod(lay.regA, lay.regB, subtract=True)

    # ---- Step 2: block-encoded Gaussian window
    qc.compose(window_block(lay, degree, cutoff=cutoff), list(range(lay.total)))

    # ---- Step 3: transform back to the S-transform time index
    qc.compose(qft(ell, inverse=False,
                   approximation_degree=approximation_degree), lay.regB)
    return qc, lay


def prepare_input_state(lay: Layout, h: np.ndarray) -> np.ndarray:
    """Full-register statevector with regB amplitude-encoding ``h``."""
    h = np.asarray(h, dtype=complex)
    N = 1 << lay.ell
    if h.size != N:
        raise ValueError("signal length must equal 2**ell")
    h = h / np.linalg.norm(h)
    state = np.zeros(1 << lay.total, dtype=complex)
    base = lay.regB[0]
    for m in range(N):
        state[m << base] = h[m]
    return state


def postselect(state: np.ndarray, lay: Layout) -> Tuple[np.ndarray, float, float]:
    """Extract the (n, j) amplitude block with ancilla C = 0 and work = 0.

    Returns the unnormalised amplitude matrix ``Phi[n, j]``, the post-selection
    probability, and the residual population left in the work registers (which
    should be zero if the uncomputation is correct).
    """
    ell = lay.ell
    N = 1 << ell
    probs = np.abs(state) ** 2
    idx = np.arange(state.size)
    work_mask = 0
    for q in lay.work:
        work_mask |= 1 << q
    work_zero = (idx & work_mask) == 0
    out_zero = ((idx >> lay.out) & 1) == 0
    residual = float(probs[~work_zero].sum())

    keep = work_zero & out_zero
    a_shift = lay.regA[0]
    b_shift = lay.regB[0]
    phi = np.zeros((N, N), dtype=complex)
    sel = idx[keep]
    n_vals = (sel >> a_shift) & (N - 1)
    j_vals = (sel >> b_shift) & (N - 1)
    phi[n_vals, j_vals] = state[sel]
    p_succ = float((np.abs(phi) ** 2).sum())
    return phi, p_succ, residual
