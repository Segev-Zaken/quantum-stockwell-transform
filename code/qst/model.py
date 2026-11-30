"""
Reference implementations used to check the circuit of :mod:`qst.circuit`.

Two objects are provided.

``classical_s_transform``
    The textbook discrete Stockwell transform of Stockwell, Mansinha and Lowe
    (1996) in the centred convention of the paper, Eq. (2), evaluated with exact
    Gaussian windows and exact Fourier transforms.

``quantum_s_transform``
    A *faithful emulator* of the quantum circuit.  Because every arithmetic
    register of Step 2 starts and ends in |0>, the whole window stage acts on
    the computational basis of registers A and B as a diagonal single-qubit
    rotation whose angle is a deterministic function of the two register
    values.  That function is evaluated here with the same integer quotient,
    saturation predicate and Chebyshev interpolant that the gate sequence implements, so the emulator
    reproduces the circuit up to floating-point round-off while costing O(N^2 log N) instead of a full statevector.
    tests/test_circuit.py checks this equivalence against gate-level simulation.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from .angles import evaluate_angle, cutoff_exponent
from .gates import dft_matrix


# ---------------------------------------------------------------------------
# Exact classical objects
# ---------------------------------------------------------------------------


def centered(idx: np.ndarray, N: int) -> np.ndarray:
    """Signed representative of ``idx`` modulo ``N``."""
    idx = np.asarray(idx) % N
    return np.where(idx > N // 2, idx - N, idx)


def exact_window(N: int) -> np.ndarray:
    """G[n, m] = exp(-2 pi^2 m~^2 / nu_n^2), with G[0, m] = delta_{m,0}."""
    m = centered(np.arange(N), N).astype(float)
    nu = np.abs(centered(np.arange(N), N)).astype(float)
    G = np.zeros((N, N))
    for n in range(N):
        if n == 0:
            G[0, 0] = 1.0
        else:
            G[n] = np.exp(-2.0 * np.pi ** 2 * (m ** 2) / (nu[n] ** 2))
    return G


def spectrum(h: np.ndarray) -> np.ndarray:
    """H[n] = N^{-1/2} sum_k h[k] exp(-2 pi i n k / N)."""
    h = np.asarray(h, dtype=complex)
    return np.fft.fft(h, norm="ortho")


def classical_s_transform(h: np.ndarray) -> np.ndarray:
    """S[n, j], the exact discrete S-transform (rows indexed by frequency)."""
    h = np.asarray(h, dtype=complex)
    N = h.size
    H = spectrum(h)
    G = exact_window(N)
    m = np.arange(N)
    shifted = np.stack([H[(m + n) % N] for n in range(N)])  # shifted[n, m]
    windowed = shifted * G
    return np.fft.ifft(windowed, axis=1, norm="ortho")


def exact_success_probability(h: np.ndarray) -> float:
    """P_succ of Eq. (38), including the separately handled DC row."""
    H = spectrum(h)
    N = H.size
    G = exact_window(N)
    m = np.arange(N)
    shifted = np.stack([H[(m + n) % N] for n in range(N)])
    return float((np.abs(shifted) ** 2 * G ** 2).sum() / N)


# ---------------------------------------------------------------------------
# Faithful emulation of the implemented window
# ---------------------------------------------------------------------------


def implemented_window(ell: int, fractional_bits: int, degree: int, *, cutoff=1) -> np.ndarray:
    """G_impl[n,m] for T=2^r, with an exactly preserved DC row.

    For n!=0, accept t<T and use cos(P_d(floor(2^p t)/2^p)/2), where
    P_d interpolates the angle on [0,T]. Reject t>=T and all (n=0,m!=0).
    """
    r = cutoff_exponent(cutoff)
    N = 1 << ell
    idx = np.arange(N)
    mag = np.minimum(idx, N - idx)                                   # |x~|
    q = (mag[None, :] << fractional_bits) // np.maximum(mag, 1)[:, None]
    tq = q / 2.0 ** fractional_bits
    accepted = q < (1 << (fractional_bits + r))
    accepted[0, 1:] = False
    G = np.zeros_like(tq)
    G[accepted] = np.cos(evaluate_angle(tq[accepted], degree, cutoff=cutoff) / 2)
    return G


def quantum_s_transform(h: np.ndarray, fractional_bits: int, degree: int, *, cutoff=1
                        ) -> Tuple[np.ndarray, float]:
    """Emulate the circuit and return (normalised Phi[n, j], P_succ)."""
    h = np.asarray(h, dtype=complex)
    N = h.size
    ell = int(round(math.log2(N)))
    if (1 << ell) != N:
        raise ValueError("signal length must be a power of two")

    H = spectrum(h / np.linalg.norm(h))          # Step 0
    r = np.arange(N)
    shifted = np.stack([H[(r + n) % N] for n in range(N)])          # Step 1
    G = implemented_window(ell, fractional_bits, degree, cutoff=cutoff)  # Step 2
    amp = shifted * G / math.sqrt(N)          # uniform f_n = 1 / sqrt(N)
    phi = np.fft.ifft(amp, axis=1, norm="ortho")                            # Step 3
    p_succ = float((np.abs(phi) ** 2).sum())
    return phi / math.sqrt(p_succ), p_succ


# ---------------------------------------------------------------------------
# Test signals
# ---------------------------------------------------------------------------


def signal_tone(N: int, k0: int) -> np.ndarray:
    k = np.arange(N)
    return np.exp(2j * np.pi * k0 * k / N) / math.sqrt(N)


def signal_two_tone_burst(N: int, k1: int, k2: int) -> np.ndarray:
    k = np.arange(N)
    first = np.exp(2j * np.pi * k1 * k / N) * (k < N // 2)
    second = np.exp(2j * np.pi * k2 * k / N) * (k >= N // 2)
    v = first + second
    return v / np.linalg.norm(v)


def signal_chirp(N: int, k_lo: int, k_hi: int) -> np.ndarray:
    k = np.arange(N)
    inst = k_lo + (k_hi - k_lo) * k / N
    phase = 2 * np.pi * np.cumsum(inst) / N
    v = np.exp(1j * phase)
    return v / np.linalg.norm(v)


def signal_impulse(N: int, k0: int = None) -> np.ndarray:
    v = np.zeros(N, dtype=complex)
    v[N // 2 if k0 is None else k0] = 1.0
    return v


def signal_broadband(N: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=N) + 1j * rng.normal(size=N)
    return v / np.linalg.norm(v)


def signal_gaussian_packet(N: int, k0: int, width: float) -> np.ndarray:
    k = np.arange(N)
    env = np.exp(-0.5 * ((k - N / 2) / width) ** 2)
    v = env * np.exp(2j * np.pi * k0 * k / N)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------
# Comparison metrics
# ---------------------------------------------------------------------------


def align_phase(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Remove the irrelevant global phase of ``a`` relative to ``b``."""
    ov = np.vdot(b, a)
    if abs(ov) < 1e-15:
        return a
    return a * np.conj(ov) / abs(ov)


def relative_error(quantum: np.ndarray, classical: np.ndarray) -> float:
    c = classical / np.linalg.norm(classical)
    q = align_phase(quantum / np.linalg.norm(quantum), c)
    return float(np.linalg.norm(q - c))


def fidelity(quantum: np.ndarray, classical: np.ndarray) -> float:
    c = classical / np.linalg.norm(classical)
    q = quantum / np.linalg.norm(quantum)
    return float(abs(np.vdot(c, q)) ** 2)
