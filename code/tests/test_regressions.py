"""Regressions for mismatches identified in the paper/code audit."""
import math

import numpy as np
from scipy.integrate import quad

from qst.angles import angle_monomials, evaluate_angle, target_rotation_angle
from qst.circuit import Layout, window_block
from qst.gates import simulate_sparse
import qst.model as M
import qst.theory as T


def test_degree_37_at_paper_precision():
    """The p=18,d=37 example must satisfy its stated window-error bound."""
    p, d = 18, 37
    # The audit's failure point, plus the complete quotient grid.
    q = (1817 << p) // 1818
    point = float(np.cos(evaluate_angle(q / 2**p, d) / 2))
    exact = math.exp(-2 * math.pi**2 * (1817 / 1818)**2)
    bound = T.TRUNC_CONST * 2.0**-p + (1600 / 7) * 1.7**-(d - 1) + T.TAIL
    assert abs(point - exact) < bound
    x = np.arange(1 << p) / (1 << p)
    angle = evaluate_angle(x, d)
    assert np.max(np.abs(np.cos(angle / 2) - np.exp(-2 * np.pi**2 * x*x))) < bound

    # Reconstruct the angles the compiled subset rotations actually add.
    reconstructed = np.zeros(1 << p)
    for mask, value in angle_monomials(d, p).items():
        reconstructed[mask] = value
    for bit in range(p):
        blocks = reconstructed.reshape(-1, 2, 1 << bit)
        blocks[:, 1, :] += blocks[:, 0, :]
    assert np.max(np.abs(reconstructed - angle)) < 1e-11


def test_degree_37_gate_level_window():
    """Previously the actual circuit and emulator disagreed by about 1.95."""
    ell, p, d = 6, 8, 37
    lay = Layout(ell, p)
    circuit = window_block(lay, d)
    window = M.implemented_window(ell, p, d)
    for n, m in ((32, 31), (32, 0), (16, 8), (0, 1)):
        bits = (n << lay.regA[0]) | (m << lay.regB[0])
        state = simulate_sparse(circuit, bits)
        assert abs(state.get(bits, 0) - window[n, m]) < 1e-12
        assert all(k in (bits, bits | (1 << lay.out)) for k in state)


def test_sparse_angle_compilation():
    """Low degree with many bits must not require a 2^p truth table."""
    p, d = 24, 2
    monomials = angle_monomials(d, p)
    assert len(monomials) == math.comb(p, 1) + math.comb(p, 2)
    rng = np.random.default_rng(37)
    for q in [0, (1 << p) - 1, *rng.integers(0, 1 << p, size=30)]:
        angle = math.fsum(value for mask, value in monomials.items()
                          if q & mask == mask)
        assert abs(angle - evaluate_angle(q / 2**p, d)) < 1e-12


def test_rotation_angle_near_zero():
    x = np.array([0, 1e-14, 1e-10, 1e-7])
    assert target_rotation_angle(0) == 0
    np.testing.assert_allclose(target_rotation_angle(x[1:]) / x[1:],
                               4 * np.pi, rtol=1e-12)


def test_continuum_zero_and_direct_integral():
    expected_zero = quad(T._g, 1, np.inf)[0] + math.exp(-T.A) / 2
    assert T.w_limit(0) == expected_zero
    for fraction in (.01, .1, .25, .5):
        direct = quad(lambda y: math.exp(-T.A * (fraction/y - 1)**2)
                      + math.exp(-T.A * ((1-fraction)/y - 1)**2), 0, .5)[0]
        assert abs(T.w_limit(fraction) - direct) < 1e-12


def test_sampler_probabilities_without_dense_matrices(monkeypatch):
    """Exercise the real sampler at every (k,n), including its DC branches."""
    N = 8
    h = M.signal_broadband(N, 12)
    W = T.acceptance(N)
    S = M.classical_s_transform(h)
    target = np.abs(S)**2 / np.sum(np.abs(S)**2)

    def forbidden(*args, **kwargs):
        raise AssertionError("per-sample dense matrix construction")

    monkeypatch.setattr(T, "exact_window", forbidden)
    monkeypatch.setattr(M, "dft_matrix", forbidden)

    class RecordedChoices:
        def __init__(self, k, n):
            self.choices = iter((k, n, 0))
            self.probabilities = []

        def choice(self, size, p):
            assert size == N
            self.probabilities.append(np.asarray(p))
            return next(self.choices)

    actual = np.zeros((N, N))
    for k in range(N):
        for n in range(N):
            rng = RecordedChoices(k, n)
            T.classical_sample(h, rng, W=W)
            pk, pn, pj = rng.probabilities
            actual[n] += pk[k] * pn[n] * pj
    np.testing.assert_allclose(actual, target, atol=1e-14, rtol=1e-12)
