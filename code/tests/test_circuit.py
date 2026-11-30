"""Gate-level checks of the circuit against the reference model (Proposition 1 and Theorem 1 of the paper)."""
import math
import numpy as np
from qst.circuit import Layout, window_block, s_transform_circuit, prepare_input_state, postselect
from qst.gates import simulate, simulate_sparse
from qst.model import (implemented_window, quantum_s_transform, classical_s_transform,
                       relative_error, signal_two_tone_burst, signal_broadband)


def test_window_block_full_domain():
    """Prop. 1: on every |n>|r>, the block leaves G_impl on |0>_C and clean work registers."""
    for ell, p, d in ((2, 5, 8), (3, 5, 8), (4, 4, 6)):
        lay = Layout(ell, p)
        wb = window_block(lay, d)
        G = implemented_window(ell, p, d)
        for n in range(1 << ell):
            for r in range(1 << ell):
                bits = (n << lay.regA[0]) | (r << lay.regB[0])
                st = simulate_sparse(wb, bits)
                assert abs(st.get(bits, 0j) - G[n, r]) < 1e-12
                leak = sum(abs(v) ** 2 for k, v in st.items() if k not in (bits, bits | (1 << lay.out)))
                assert leak == 0


def test_full_circuit_dense():
    """Thm 1 with the implemented window: full 22-qubit statevector at N = 4."""
    ell, p, d = 2, 2, 6
    for h in (signal_two_tone_burst(4, 1, 3), signal_broadband(4, 3)):
        qc, lay = s_transform_circuit(ell, p, d)
        assert lay.total == 7 * ell + p + 6
        phi, P, residual = postselect(simulate(qc, prepare_input_state(lay, h)), lay)
        ref, P_ref = quantum_s_transform(h, p, d)
        assert residual < 1e-25
        assert abs(P - P_ref) < 1e-12
        assert np.abs(phi / math.sqrt(P) - ref).max() < 1e-12
