"""Variable-cutoff construction, including DC rejection and finite registers."""
import math

import numpy as np
import pytest

from qst.angles import angle_interpolant, angle_monomials, evaluate_angle, target_rotation_angle
from qst.circuit import (Layout, rejection_flag, window_block, s_transform_circuit,
                         prepare_input_state, postselect)
from qst.gates import simulate_basis, simulate_sparse, simulate
from qst.model import (implemented_window, exact_window, quantum_s_transform,
                       signal_broadband)
from qst.theory import gate_counts, window_error_bound, bernstein_rho, cheb_bound


@pytest.mark.parametrize("cutoff", [2, 4, 8, 16])
def test_rejection_truth_table_and_scratch(cutoff):
    """Cover both predicates, their overlap, and an empty high-bit register."""
    lay = Layout(3, 1)
    circuit = rejection_flag(lay, cutoff=cutoff)
    for q in range(1 << lay.q_bits):
        for m in range(8):
            for dc in (0, 1):
                for initial_flag in (0, 1):
                    bits = ((q << lay.quotient[0]) | (m << lay.regB[0])
                            | (dc << lay.isdc) | (initial_flag << lay.sat))
                    rejected = q >= 2 * cutoff or (dc and m != 0)
                    assert simulate_basis(circuit, bits) == bits ^ (int(rejected) << lay.sat)


@pytest.mark.parametrize("cutoff", [1, 2, 4, 8, 16])
def test_variable_window_every_basis_state(cutoff):
    ell, p, d = 3, 3, 12
    lay = Layout(ell, p)
    circuit = window_block(lay, d, cutoff=cutoff)
    ref = implemented_window(ell, p, d, cutoff=cutoff)
    assert circuit.num_qubits == 7 * ell + p + 6
    assert ref[0, 0] == 1 and np.all(ref[0, 1:] == 0)
    np.testing.assert_array_equal(ref[:, 0], np.ones(1 << ell))
    for n in range(1 << ell):
        for m in range(1 << ell):
            bits = (n << lay.regA[0]) | (m << lay.regB[0])
            state = simulate_sparse(circuit, bits)
            assert abs(state.get(bits, 0) - ref[n, m]) < 1e-12
            assert all(k in (bits, bits | (1 << lay.out)) for k in state)
    if cutoff <= 4:
        assert ref[1, cutoff] == 0  # exactly at t=T
        t = cutoff - 1
        assert ref[1, t] == np.cos(evaluate_angle(t, d, cutoff=cutoff) / 2)


@pytest.mark.parametrize("p,d,cutoff,available", [
    (3, 12, 2, None), (3, 12, 4, None), (3, 12, 16, 5),
    (12, 2, 4, None), (12, 2, 16, 13),
])
def test_integer_bit_weights_and_compilation(p, d, cutoff, available):
    bits = p + int(math.log2(cutoff))
    if available is not None:
        bits = min(bits, available)
    monomials = angle_monomials(d, p, cutoff=cutoff, quotient_bits=available)
    assert all(mask < 1 << bits for mask in monomials)
    q_values = range(1 << bits) if bits <= 8 else [0, (1 << bits) - 1, 1 << p, 1537]
    for q in q_values:
        angle = math.fsum(value for mask, value in monomials.items() if q & mask == mask)
        assert abs(angle - evaluate_angle(q / 2**p, d, cutoff=cutoff)) < 2e-12


@pytest.mark.parametrize("cutoff", [1, 2, 4, 8])
def test_general_window_error_bound(cutoff):
    p, d = 7, 32
    x = np.linspace(0, cutoff, 30001)
    divided = np.divide(target_rotation_angle(x), x,
                        out=np.full_like(x, 4 * np.pi), where=x != 0)
    eta = np.max(np.abs(angle_interpolant(d, cutoff=cutoff)(x) - divided))
    singularity = (2 * np.pi)**-.5 * np.exp(1j * np.pi / 4)
    rho = (1 + float(bernstein_rho(singularity, cutoff=cutoff))) / 2
    assert eta <= cheb_bound(d, rho, cutoff=cutoff)
    bound = window_error_bound(p, eta, cutoff=cutoff)
    exact = exact_window(64)
    actual = implemented_window(6, p, d, cutoff=cutoff)
    assert np.max(np.abs(actual - exact)) <= bound
    expected_bound = (2 * np.pi * np.exp(-.5) * 2**-p
                      + cutoff * eta / 2 + np.exp(-2 * np.pi**2 * cutoff**2))
    assert bound == pytest.approx(expected_bound, rel=1e-14)


@pytest.mark.parametrize("cutoff", [1, 2, 4, 8, 16])
def test_general_gate_counts(cutoff):
    for ell, p, d in ((2, 2, 3), (3, 3, 4), (4, 2, 3)):
        circuit, lay = s_transform_circuit(ell, p, d, cutoff=cutoff)
        assert circuit.gate_counts() == gate_counts(ell, p, d, cutoff=cutoff)
        assert lay.total == 7 * ell + p + 6


@pytest.mark.parametrize("cutoff", [2, 8])
def test_variable_cutoff_full_statevector(cutoff):
    ell, p, d = 2, 1, 12
    h = signal_broadband(1 << ell, 43)
    circuit, lay = s_transform_circuit(ell, p, d, cutoff=cutoff)
    phi, probability, leakage = postselect(simulate(circuit, prepare_input_state(lay, h)), lay)
    ref, ref_probability = quantum_s_transform(h, p, d, cutoff=cutoff)
    assert leakage < 1e-25
    assert abs(probability - ref_probability) < 1e-12
    np.testing.assert_allclose(phi / math.sqrt(probability), ref, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("cutoff", [0, -2, .5, 3, math.inf, math.nan])
def test_invalid_cutoff(cutoff):
    calls = [lambda: angle_interpolant(8, cutoff=cutoff),
             lambda: angle_monomials(8, 3, cutoff=cutoff),
             lambda: implemented_window(2, 3, 8, cutoff=cutoff),
             lambda: s_transform_circuit(2, 3, 8, cutoff=cutoff),
             lambda: gate_counts(2, 3, 8, cutoff=cutoff),
             lambda: window_error_bound(3, .01, cutoff=cutoff)]
    for call in calls:
        with pytest.raises(ValueError, match="cutoff"):
            call()
