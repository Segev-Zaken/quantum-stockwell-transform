"""
Gate-level circuit container and simulators.

A minimal, dependency-free gate-level quantum circuit representation and
statevector simulator, written so that its conventions match Qiskit exactly:

  * little-endian qubit ordering (qubit 0 is the least significant bit of the
    statevector index),
  * ``qft`` reproduces ``qiskit.circuit.library.QFTGate`` (positive exponent,
    with the trailing bit-reversal swaps),
  * ``draper_add`` reproduces ``qiskit.circuit.library.DraperQFTAdder(n,
    kind="fixed")`` (modular addition, register order ``[a, b]``, result in
    ``b``).

The simulator is used only to *verify* the circuit; all resource counts
reported in the accompanying note are taken from the gate list, not from the
simulator.

Only gates that a fault-tolerant compiler would recognise are emitted:
X, H, SWAP, CX, multi-controlled X, phase, controlled phase, Ry and
multi-controlled Ry.  Multi-controlled gates are *simulated* directly (their
decomposition into one- and two-qubit gates changes the constant factors of the
resource count but not the unitary).
"""

from __future__ import annotations

import cmath
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Circuit container
# ---------------------------------------------------------------------------

# An operation is a tuple whose first entry is the op name.  Layout:
#   ("x",    q)
#   ("h",    q)
#   ("swap", q0, q1)
#   ("p",    lam, q)
#   ("cp",   lam, c, t)
#   ("ry",   theta, q)
#   ("mcx",  ctrls, ctrl_state, t)      ctrl_state: tuple of 0/1, same length
#   ("mcry", theta, ctrls, ctrl_state, t)


class Circuit:
    """A flat list of gates acting on ``num_qubits`` qubits."""

    def __init__(self, num_qubits: int, name: str = "circuit"):
        if num_qubits < 1:
            raise ValueError("num_qubits must be positive")
        self.num_qubits = int(num_qubits)
        self.name = name
        self.ops: List[tuple] = []

    # -- elementary gates ---------------------------------------------------

    def x(self, q: int) -> "Circuit":
        self.ops.append(("x", int(q)))
        return self

    def h(self, q: int) -> "Circuit":
        self.ops.append(("h", int(q)))
        return self

    def swap(self, q0: int, q1: int) -> "Circuit":
        if q0 != q1:
            self.ops.append(("swap", int(q0), int(q1)))
        return self

    def p(self, lam: float, q: int) -> "Circuit":
        self.ops.append(("p", float(lam), int(q)))
        return self

    def cp(self, lam: float, c: int, t: int) -> "Circuit":
        self.ops.append(("cp", float(lam), int(c), int(t)))
        return self

    def ry(self, theta: float, q: int) -> "Circuit":
        self.ops.append(("ry", float(theta), int(q)))
        return self

    def cx(self, c: int, t: int) -> "Circuit":
        self.ops.append(("mcx", (int(c),), (1,), int(t)))
        return self

    def mcx(self, ctrls: Sequence[int], t: int,
            ctrl_state: Optional[Sequence[int]] = None) -> "Circuit":
        ctrls = tuple(int(c) for c in ctrls)
        if ctrl_state is None:
            ctrl_state = (1,) * len(ctrls)
        ctrl_state = tuple(int(b) for b in ctrl_state)
        if len(ctrls) != len(ctrl_state):
            raise ValueError("ctrl_state length mismatch")
        if not ctrls:
            return self.x(t)
        self.ops.append(("mcx", ctrls, ctrl_state, int(t)))
        return self

    def cry(self, theta: float, c: int, t: int) -> "Circuit":
        return self.mcry(theta, (c,), t)

    def mcry(self, theta: float, ctrls: Sequence[int], t: int,
             ctrl_state: Optional[Sequence[int]] = None) -> "Circuit":
        ctrls = tuple(int(c) for c in ctrls)
        if ctrl_state is None:
            ctrl_state = (1,) * len(ctrls)
        ctrl_state = tuple(int(b) for b in ctrl_state)
        if not ctrls:
            return self.ry(theta, t)
        self.ops.append(("mcry", float(theta), ctrls, ctrl_state, int(t)))
        return self

    def addmod(self, a_qubits: Sequence[int], b_qubits: Sequence[int],
               subtract: bool = False, ctrl: Optional[int] = None) -> "Circuit":
        """Modular Draper addition ``b <- (b +/- a) mod 2**len(b)``.

        Stored as a single high-level op so that purely reversible circuits can
        be simulated over their whole input domain with ``simulate_basis``.
        ``expand()`` rewrites it into H / controlled-phase gates; the statevector
        simulator and the resource counters do that automatically.  When
        ``ctrl`` is given only the phase cascade is controlled, which is
        equivalent to controlling the whole adder because the two arithmetic
        QFTs cancel on the uncontrolled branch.
        """
        a_qubits = tuple(int(q) for q in a_qubits)
        b_qubits = tuple(int(q) for q in b_qubits)
        if len(a_qubits) != len(b_qubits):
            raise ValueError("addmod requires equal register widths")
        self.ops.append(("addmod", a_qubits, b_qubits, bool(subtract),
                         None if ctrl is None else int(ctrl)))
        return self

    def addconst(self, target: Sequence[int], constant: int,
                 subtract: bool = False, ctrl: Optional[int] = None) -> "Circuit":
        """Modular addition of a classical constant, ``t <- (t +/- c) mod 2**len(t)``."""
        target = tuple(int(q) for q in target)
        self.ops.append(("addconst", target, int(constant), bool(subtract),
                         None if ctrl is None else int(ctrl)))
        return self

    def expand(self) -> "Circuit":
        """Rewrite every high-level ``addmod`` into elementary gates."""
        out = Circuit(self.num_qubits, self.name + "_expanded")
        for op in self.ops:
            if op[0] == "addmod":
                out.ops.extend(_expand_addmod(op))
            elif op[0] == "addconst":
                out.ops.extend(_expand_addconst(op))
            else:
                out.ops.append(op)
        return out

    # -- composition --------------------------------------------------------

    def compose(self, other: "Circuit", qubits: Sequence[int]) -> "Circuit":
        """Inline ``other`` acting on the given physical qubits."""
        qubits = [int(q) for q in qubits]
        if len(qubits) != other.num_qubits:
            raise ValueError(
                f"compose: {other.name} needs {other.num_qubits} qubits, "
                f"got {len(qubits)}")
        for op in other.ops:
            self.ops.append(_remap(op, qubits))
        return self

    def inverse(self, name: Optional[str] = None) -> "Circuit":
        inv = Circuit(self.num_qubits, name or (self.name + "_dg"))
        for op in reversed(self.ops):
            inv.ops.append(_invert(op))
        return inv

    # -- bookkeeping --------------------------------------------------------

    def gate_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for op in self.expand().ops:
            key = op[0]
            if key == "mcp":
                key = {1: "cp"}.get(len(op[2]), f"mcp{len(op[2])}")
            elif key == "mcx":
                key = {1: "cx"}.get(len(op[1]), f"mcx{len(op[1])}")
            elif key == "mcry":
                key = {1: "cry"}.get(len(op[2]), f"mcry{len(op[2])}")
            counts[key] = counts.get(key, 0) + 1
        return counts

    def num_gates(self) -> int:
        return len(self.expand().ops)

    def two_qubit_equivalent_count(self) -> int:
        """Gate count after expanding k-controlled gates to O(k) Toffolis.

        A k-controlled X or Ry with k >= 2 is counted as ``2*k - 1`` two-qubit
        equivalent gates, the standard ancilla-assisted V-chain figure.  This
        gives a hardware-agnostic size proxy for the scaling plots.
        """
        total = 0
        for op in self.expand().ops:
            if op[0] in ("x", "h", "p", "ry"):
                total += 1
            elif op[0] in ("swap", "cp"):
                total += 1
            elif op[0] == "mcp":
                k = len(op[2])
                total += 1 if k <= 1 else 2 * k - 1
            elif op[0] == "mcx":
                k = len(op[1])
                total += 1 if k <= 1 else 2 * k - 1
            elif op[0] == "mcry":
                k = len(op[2])
                total += 1 if k <= 1 else 2 * k - 1
        return total

    def __repr__(self) -> str:
        return (f"<Circuit {self.name}: {self.num_qubits} qubits, "
                f"{len(self.ops)} gates>")


def _remap(op: tuple, qubits: Sequence[int]) -> tuple:
    k = op[0]
    if k in ("x", "h"):
        return (k, qubits[op[1]])
    if k == "swap":
        return (k, qubits[op[1]], qubits[op[2]])
    if k == "p":
        return (k, op[1], qubits[op[2]])
    if k == "cp":
        return (k, op[1], qubits[op[2]], qubits[op[3]])
    if k == "mcp":
        return (k, op[1], tuple(qubits[c] for c in op[2]), qubits[op[3]])
    if k == "ry":
        return (k, op[1], qubits[op[2]])
    if k == "mcx":
        return (k, tuple(qubits[c] for c in op[1]), op[2], qubits[op[3]])
    if k == "mcry":
        return (k, op[1], tuple(qubits[c] for c in op[2]), op[3], qubits[op[4]])
    if k == "addmod":
        return (k, tuple(qubits[q] for q in op[1]),
                tuple(qubits[q] for q in op[2]), op[3],
                None if op[4] is None else qubits[op[4]])
    if k == "addconst":
        return (k, tuple(qubits[q] for q in op[1]), op[2], op[3],
                None if op[4] is None else qubits[op[4]])
    raise ValueError(f"unknown op {k}")


def _invert(op: tuple) -> tuple:
    k = op[0]
    if k in ("x", "h", "swap", "mcx"):
        return op
    if k == "p":
        return ("p", -op[1], op[2])
    if k == "cp":
        return ("cp", -op[1], op[2], op[3])
    if k == "mcp":
        return ("mcp", -op[1], op[2], op[3])
    if k == "ry":
        return ("ry", -op[1], op[2])
    if k == "mcry":
        return ("mcry", -op[1], op[2], op[3], op[4])
    if k == "addmod":
        return ("addmod", op[1], op[2], not op[3], op[4])
    if k == "addconst":
        return ("addconst", op[1], op[2], not op[3], op[4])
    raise ValueError(f"unknown op {k}")


def _expand_addmod(op: tuple) -> List[tuple]:
    _, a_q, b_q, subtract, ctrl = op
    n = len(b_q)
    sign = -1.0 if subtract else 1.0
    sub = Circuit(2 * n if ctrl is None else 2 * n + 1, "addmod")
    a_idx = list(range(n))
    b_idx = list(range(n, 2 * n))
    c_idx = 2 * n
    sub.compose(qft(n), b_idx)
    for i in range(n):
        for j in range(n - i):
            lam = sign * 2.0 * math.pi / (2 ** (n - i - j))
            if ctrl is None:
                sub.cp(lam, a_idx[j], b_idx[i])
            else:
                sub.mcry_phase_placeholder = None
                sub.ops.append(("mcp", lam, (a_idx[j], c_idx), b_idx[i]))
    sub.compose(qft(n, inverse=True), b_idx)
    phys = list(a_q) + list(b_q) + ([] if ctrl is None else [ctrl])
    return [_remap_ext(o, phys) for o in sub.ops]


def _expand_addconst(op: tuple) -> List[tuple]:
    _, tgt, const, subtract, ctrl = op
    n = len(tgt)
    sign = -1.0 if subtract else 1.0
    sub = Circuit(n if ctrl is None else n + 1, "addconst")
    t_idx = list(range(n))
    sub.compose(qft(n), t_idx)
    for i in range(n):
        lam = sign * 2.0 * math.pi * (const % (1 << n)) / (2 ** (n - i))
        if abs(lam) < 1e-15:
            continue
        if ctrl is None:
            sub.p(lam, t_idx[i])
        else:
            sub.cp(lam, n, t_idx[i])
    sub.compose(qft(n, inverse=True), t_idx)
    phys = list(tgt) + ([] if ctrl is None else [ctrl])
    return [_remap_ext(o, phys) for o in sub.ops]


def _remap_ext(op: tuple, qubits: Sequence[int]) -> tuple:
    if op[0] == "mcp":
        return ("mcp", op[1], tuple(qubits[c] for c in op[2]), qubits[op[3]])
    return _remap(op, qubits)


# ---------------------------------------------------------------------------
# Statevector simulator
# ---------------------------------------------------------------------------

_H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2.0)
_X = np.array([[0, 1], [1, 0]], dtype=complex)

_ARANGE_CACHE: Dict[int, np.ndarray] = {}


def _arange(n: int) -> np.ndarray:
    a = _ARANGE_CACHE.get(n)
    if a is None:
        a = np.arange(n, dtype=np.int64)
        _ARANGE_CACHE[n] = a
    return a


def _ctrl_mask(num_qubits: int, target: int,
               ctrls: Sequence[int], ctrl_state: Sequence[int]):
    """Boolean mask of shape (high, low) selecting control-satisfying indices."""
    low = 1 << target
    high = 1 << (num_qubits - target - 1)
    mask_h = None
    mask_l = None
    for c, s in zip(ctrls, ctrl_state):
        if c == target:
            raise ValueError("control equals target")
        if c > target:
            bit = ((_arange(high) >> (c - target - 1)) & 1).astype(bool)
            if s == 0:
                bit = ~bit
            mask_h = bit if mask_h is None else (mask_h & bit)
        else:
            bit = ((_arange(low) >> c) & 1).astype(bool)
            if s == 0:
                bit = ~bit
            mask_l = bit if mask_l is None else (mask_l & bit)
    if mask_h is None:
        mask_h = np.ones(high, dtype=bool)
    if mask_l is None:
        mask_l = np.ones(low, dtype=bool)
    return mask_h[:, None] & mask_l[None, :]


def _apply_1q(state: np.ndarray, num_qubits: int, target: int,
              u: np.ndarray, mask=None) -> np.ndarray:
    low = 1 << target
    high = 1 << (num_qubits - target - 1)
    v = state.reshape(high, 2, low)
    a0 = v[:, 0, :]
    a1 = v[:, 1, :]
    n0 = u[0, 0] * a0 + u[0, 1] * a1
    n1 = u[1, 0] * a0 + u[1, 1] * a1
    if mask is not None:
        n0 = np.where(mask, n0, a0)
        n1 = np.where(mask, n1, a1)
    v[:, 0, :] = n0
    v[:, 1, :] = n1
    return state


def _apply_diag_phase(state: np.ndarray, num_qubits: int, target: int,
                      lam: float, ctrls=(), ctrl_state=()) -> np.ndarray:
    low = 1 << target
    high = 1 << (num_qubits - target - 1)
    v = state.reshape(high, 2, low)
    ph = cmath.exp(1j * lam)
    if ctrls:
        mask = _ctrl_mask(num_qubits, target, ctrls, ctrl_state)
        v[:, 1, :] = np.where(mask, v[:, 1, :] * ph, v[:, 1, :])
    else:
        v[:, 1, :] *= ph
    return state


def simulate(circuit: Circuit, state: Optional[np.ndarray] = None) -> np.ndarray:
    """Apply ``circuit`` to ``state`` (default |0...0>) and return the result."""
    n = circuit.num_qubits
    dim = 1 << n
    if state is None:
        state = np.zeros(dim, dtype=complex)
        state[0] = 1.0
    else:
        state = np.array(state, dtype=complex).reshape(dim).copy()

    for op in circuit.expand().ops:
        k = op[0]
        if k == "x":
            _apply_1q(state, n, op[1], _X)
        elif k == "h":
            _apply_1q(state, n, op[1], _H)
        elif k == "ry":
            th = op[1]
            u = np.array([[math.cos(th / 2), -math.sin(th / 2)],
                          [math.sin(th / 2), math.cos(th / 2)]], dtype=complex)
            _apply_1q(state, n, op[2], u)
        elif k == "p":
            _apply_diag_phase(state, n, op[2], op[1])
        elif k == "cp":
            _apply_diag_phase(state, n, op[3], op[1], (op[2],), (1,))
        elif k == "mcp":
            _apply_diag_phase(state, n, op[3], op[1], op[2],
                              (1,) * len(op[2]))
        elif k == "swap":
            q0, q1 = op[1], op[2]
            if q0 != q1:
                _apply_1q(state, n, q1, _X, _ctrl_mask(n, q1, (q0,), (1,)))
                _apply_1q(state, n, q0, _X, _ctrl_mask(n, q0, (q1,), (1,)))
                _apply_1q(state, n, q1, _X, _ctrl_mask(n, q1, (q0,), (1,)))
        elif k == "mcx":
            _apply_1q(state, n, op[3], _X, _ctrl_mask(n, op[3], op[1], op[2]))
        elif k == "mcry":
            th = op[1]
            u = np.array([[math.cos(th / 2), -math.sin(th / 2)],
                          [math.sin(th / 2), math.cos(th / 2)]], dtype=complex)
            _apply_1q(state, n, op[4], u, _ctrl_mask(n, op[4], op[2], op[3]))
        else:
            raise ValueError(f"unknown op {k}")
    return state


# ---------------------------------------------------------------------------
# Classical (basis-state) simulator for purely reversible sub-circuits
# ---------------------------------------------------------------------------

def simulate_basis(circuit: Circuit, bits: int) -> int:
    """Apply a permutation circuit to a computational basis state.

    ``bits`` is an integer whose bit ``q`` is the value of qubit ``q``.  Only
    X / SWAP / multi-controlled-X gates are allowed; this is used to check the
    reversible arithmetic blocks over their whole input domain at a cost that
    is linear rather than exponential in the register width.
    """
    for op in circuit.ops:
        k = op[0]
        if k == "x":
            bits ^= 1 << op[1]
        elif k == "swap":
            b0 = (bits >> op[1]) & 1
            b1 = (bits >> op[2]) & 1
            if b0 != b1:
                bits ^= (1 << op[1]) | (1 << op[2])
        elif k == "mcx":
            ok = all(((bits >> c) & 1) == s for c, s in zip(op[1], op[2]))
            if ok:
                bits ^= 1 << op[3]
        elif k == "addconst":
            _, tgt, const, subtract, ctrl = op
            if ctrl is None or ((bits >> ctrl) & 1) == 1:
                nb = len(tgt)
                bv = sum(((bits >> q) & 1) << i for i, q in enumerate(tgt))
                nv = (bv - const if subtract else bv + const) % (1 << nb)
                for i, q in enumerate(tgt):
                    if ((nv >> i) & 1) != ((bits >> q) & 1):
                        bits ^= 1 << q
        elif k == "addmod":
            _, a_q, b_q, subtract, ctrl = op
            if ctrl is None or ((bits >> ctrl) & 1) == 1:
                nb = len(b_q)
                av = sum(((bits >> q) & 1) << i for i, q in enumerate(a_q))
                bv = sum(((bits >> q) & 1) << i for i, q in enumerate(b_q))
                nv = (bv - av if subtract else bv + av) % (1 << nb)
                for i, q in enumerate(b_q):
                    if ((nv >> i) & 1) != ((bits >> q) & 1):
                        bits ^= 1 << q
        else:
            raise ValueError(
                f"simulate_basis only supports permutation gates, got {k}")
    return bits


# ---------------------------------------------------------------------------
# Fourier primitives (Qiskit-compatible)
# ---------------------------------------------------------------------------

def qft(num_qubits: int, inverse: bool = False, do_swaps: bool = True,
        approximation_degree: int = 0) -> Circuit:
    """Quantum Fourier transform on ``num_qubits`` little-endian qubits.

    Matches ``qiskit.circuit.library.QFTGate``:
        |x> -> N^{-1/2} sum_y exp(+2 pi i x y / N) |y> .

    ``approximation_degree`` drops controlled rotations with angle smaller than
    ``2*pi/2**(num_qubits-approximation_degree)`` (the AQFT of Coppersmith).
    """
    n = num_qubits
    qc = Circuit(n, "qft" + ("_dg" if inverse else ""))
    for j in reversed(range(n)):
        qc.h(j)
        for k in range(j):
            dist = j - k
            if dist > n - approximation_degree:
                continue
            qc.cp(math.pi / (2 ** dist), k, j)
    if do_swaps:
        for i in range(n // 2):
            qc.swap(i, n - i - 1)
    return qc.inverse("iqft") if inverse else qc


def draper_add(num_qubits: int, subtract: bool = False,
               approximation_degree: int = 0) -> Circuit:
    """Modular Draper (QFT) adder on ``2*num_qubits`` qubits.

    Register order ``[a (0..n-1), b (n..2n-1)]``; the action is

        |a>|b>  ->  |a>|(b +/- a) mod 2^n> .

    Matches ``DraperQFTAdder(n, kind="fixed")`` (and its inverse).
    """
    n = num_qubits
    qc = Circuit(2 * n, "draper_sub" if subtract else "draper_add")
    sign = -1.0 if subtract else 1.0
    qc.compose(qft(n, approximation_degree=approximation_degree),
               list(range(n, 2 * n)))
    for i in range(n):
        for j in range(n - i):
            lam = sign * 2.0 * math.pi / (2 ** (n - i - j))
            qc.cp(lam, j, n + i)
    qc.compose(qft(n, inverse=True, approximation_degree=approximation_degree),
               list(range(n, 2 * n)))
    return qc


def draper_add_constant(num_qubits: int, constant: int, subtract: bool = False,
                        ctrls: Sequence[int] = ()) -> Circuit:
    """(Controlled) modular addition of a classical constant.

    Acts on ``num_qubits + len(ctrls)`` qubits: the target register occupies
    indices ``0..num_qubits-1`` and the controls follow.
    """
    n = num_qubits
    nc = len(ctrls)
    qc = Circuit(n + nc, f"add_const_{constant}")
    ctrl_idx = tuple(range(n, n + nc))
    sign = -1.0 if subtract else 1.0
    qc.compose(qft(n), list(range(n)))
    for i in range(n):
        lam = sign * 2.0 * math.pi * (constant % (1 << n)) / (2 ** (n - i))
        if abs(lam) < 1e-15:
            continue
        if nc == 0:
            qc.p(lam, i)
        elif nc == 1:
            qc.cp(lam, ctrl_idx[0], i)
        else:
            raise NotImplementedError("only 0 or 1 control supported")
    qc.compose(qft(n, inverse=True), list(range(n)))
    return qc


def dft_matrix(n: int, sign: int = 1) -> np.ndarray:
    """Unitary DFT matrix, ``exp(sign * 2 pi i j k / n) / sqrt(n)``."""
    j = np.arange(n)
    return np.exp(sign * 2j * np.pi * np.outer(j, j) / n) / math.sqrt(n)


# ---------------------------------------------------------------------------
# Sparse simulator for circuits whose only superposition is on rotation targets
# ---------------------------------------------------------------------------

def simulate_sparse(circuit: Circuit, bits: int,
                    max_terms: int = 4096) -> Dict[int, complex]:
    """Simulate a circuit that is a permutation apart from Ry rotations.

    The state is carried as a dictionary from bitstrings to amplitudes.  This
    is exact and lets the block-encoding stage be checked over its whole input
    domain at register widths far beyond the reach of a dense statevector.
    """
    state: Dict[int, complex] = {int(bits): 1.0 + 0.0j}
    perm = {"x", "swap", "mcx", "addmod", "addconst"}
    for op in circuit.ops:
        k = op[0]
        if k in perm:
            single = Circuit(circuit.num_qubits)
            single.ops = [op]
            state = {simulate_basis(single, b): amp for b, amp in state.items()}
        elif k in ("ry", "mcry"):
            if k == "ry":
                theta, ctrls, cstate, tgt = op[1], (), (), op[2]
            else:
                theta, ctrls, cstate, tgt = op[1], op[2], op[3], op[4]
            c, s_ = math.cos(theta / 2.0), math.sin(theta / 2.0)
            new: Dict[int, complex] = {}
            for b, amp in state.items():
                if ctrls and not all(((b >> cq) & 1) == cs
                                     for cq, cs in zip(ctrls, cstate)):
                    new[b] = new.get(b, 0j) + amp
                    continue
                b0 = b & ~(1 << tgt)
                b1 = b | (1 << tgt)
                if (b >> tgt) & 1:
                    new[b0] = new.get(b0, 0j) - s_ * amp
                    new[b1] = new.get(b1, 0j) + c * amp
                else:
                    new[b0] = new.get(b0, 0j) + c * amp
                    new[b1] = new.get(b1, 0j) + s_ * amp
            state = {b: a for b, a in new.items() if abs(a) > 1e-15}
        else:
            raise ValueError(f"simulate_sparse cannot handle op {k}")
        if len(state) > max_terms:
            raise RuntimeError("state grew beyond max_terms")
    return state
