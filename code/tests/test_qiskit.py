"""Cross-check of the Qiskit implementation against the reference model (skipped without Qiskit)."""
import math, os, sys
import numpy as np
import pytest

pytest.importorskip("qiskit")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "qiskit_port"))
from qst_qiskit import build_s_transform, postselect_output  # noqa: E402
from qst_qiskit import _apply_monomial_rotations, _apply_cutoff_rejection  # noqa: E402
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qst.angles import angle_monomials, evaluate_angle
import qst.model as M  # noqa: E402


def test_qiskit_matches_reference():
    N, p, d = 4, 3, 8
    h = M.signal_two_tone_burst(N, 1, 3)
    qc, regs = build_s_transform(N, h, p, d)
    assert qc.num_qubits == 7 * 2 + p + 6
    phi, P, residual = postselect_output(qc, regs, 2)
    ref, P_ref = M.quantum_s_transform(h, p, d)
    assert residual < 1e-25 and abs(P - P_ref) < 1e-12
    assert np.abs(phi - ref).max() < 1e-12


def test_qiskit_degree_37_rotations():
    """Check the entire high-degree quotient grid in a small rotation circuit."""
    p, d = 8, 37
    monomials = angle_monomials(d, p)
    for rejected in (False, True):
        qc = QuantumCircuit(p + 2)
        qc.h(range(p))
        if rejected:
            qc.x(p)
        _apply_monomial_rotations(qc, list(range(p)), p, p + 1, monomials)
        state = Statevector.from_instruction(qc).data
        q = np.arange(1 << p)
        angles = np.zeros_like(q, dtype=float) if rejected else evaluate_angle(q / 2**p, d)
        expected = np.zeros_like(state)
        base = q | (int(rejected) << p)
        expected[base] = np.cos(angles / 2) / math.sqrt(1 << p)
        expected[base | (1 << (p + 1))] = np.sin(angles / 2) / math.sqrt(1 << p)
        np.testing.assert_allclose(state, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("cutoff", [2, 4, 8, 16])
def test_qiskit_cutoff_rejection_superposition(cutoff):
    """All quotient/offset/DC assignments, including relative phases."""
    quotient, offset = list(range(4)), list(range(4, 7))
    isdc, borrow, scratch, rejection = 7, 8, 9, 10
    qc = QuantumCircuit(11)
    qc.h(range(8))
    _apply_cutoff_rejection(qc, quotient, offset, isdc, borrow, scratch,
                            rejection, 1, cutoff)
    state = Statevector.from_instruction(qc).data
    expected = np.zeros_like(state)
    for bits in range(256):
        q, m, dc = bits & 15, (bits >> 4) & 7, (bits >> 7) & 1
        rejected = q >= 2 * cutoff or (dc and m != 0)
        expected[bits | (int(rejected) << rejection)] = 1 / 16
    np.testing.assert_allclose(state, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("cutoff", [2, 8])
def test_qiskit_variable_cutoff_transform(cutoff):
    N, p, d = 4, 1, 12
    h = M.signal_broadband(N, 43)
    qc, regs = build_s_transform(N, h, p, d, cutoff=cutoff)
    assert qc.num_qubits == 7 * 2 + p + 6
    phi, probability, leakage = postselect_output(qc, regs, 2)
    ref, ref_probability = M.quantum_s_transform(h, p, d, cutoff=cutoff)
    assert leakage < 1e-25
    assert abs(probability - ref_probability) < 1e-12
    np.testing.assert_allclose(phi, ref, atol=1e-12, rtol=1e-12)
