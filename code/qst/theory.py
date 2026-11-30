"""Closed-form results for the quantum Stockwell transform paper.

Every function here implements a formula derived in the paper;
tests/test_theory.py compares each one with direct evaluation.
"""
import math

import numpy as np
from scipy.integrate import quad

from .model import centered, exact_window, spectrum
from .angles import cutoff_exponent

A = 4 * math.pi ** 2          # exponent of G^2:  G^2 = exp(-A t^2)


# ---------------------------------------------------------------- Theorem 4
def acceptance(N):
    """W(k) = sum_n G(k-n, n)^2, k = 0..N-1 (exact, O(N^2))."""
    G2 = exact_window(N) ** 2                      # G2[n, m] = G(m, n)^2
    n = np.arange(N)
    return np.array([G2[n, (k - n) % N].sum() for k in range(N)])


def p_succ(h):
    """P_succ = (1/N) sum_k |H[k]|^2 W(k)."""
    H = spectrum(np.asarray(h) / np.linalg.norm(h))
    return float((np.abs(H) ** 2 * acceptance(H.size)).sum() / H.size)


def _g(u):
    return math.exp(-A * u * u) / (1 + u) ** 2


def w_limit(kappa):
    """Continuum approximation W_c(N*kappa)/N = (1-a)/2 int_{-a}^inf g + (1+a)/2 int_a^inf g, a = 1-2|kappa|."""
    if not 0 <= abs(kappa) <= 0.5:
        raise ValueError("frequency fraction must lie in [-1/2, 1/2]")
    if kappa == 0:
        return quad(_g, 1, np.inf)[0] + math.exp(-A) / 2
    a = 1 - 2 * abs(kappa)
    i1 = quad(_g, -a, np.inf, limit=200)[0] if a < 1 else 0.0
    return (1 - a) / 2 * i1 + (1 + a) / 2 * quad(_g, a, np.inf, limit=200)[0]


W_NYQUIST = quad(_g, 0, np.inf)[0]                 # w(1/2) = 0.12006...

C_WHITE = 1 + (2 / math.sqrt(math.pi)) * sum(
    nu * math.exp(-k * k * nu * nu / 4) for k in range(1, 60) for nu in range(1, 600))


def white_mean(N):
    """E[P_succ] for a white spectrum: 1/(8 sqrt(pi)) + c/N^2 (exponentially small terms dropped)."""
    return 1 / (8 * math.sqrt(math.pi)) + C_WHITE / N ** 2


def white_var(N):
    """Var[P_succ] for Haar-random input: Var_k(W) / (N^2 (N+1))."""
    W = acceptance(N)
    return float(W.var() / (N ** 2 * (N + 1)))


C0 = quad(_g, -0.5, np.inf, epsabs=1e-14, limit=500)[0]   # low-frequency slope, 0.293554...


def tone_bounds(k, N):
    """Thm 4(iv): for 1 <= |k~| <= N/8,
    C0|k~| - 1 <= W(k) <= C0|k~| + 1 + 4|k~| e^{-pi^2} + 2N e^{-9 pi^2/4}."""
    kk = abs(centered(k, N))
    return C0 * kk - 1, C0 * kk + 1 + 4 * kk * math.exp(-math.pi ** 2) + 2 * N * math.exp(-9 * math.pi ** 2 / 4)


def p_succ_upper(N):
    """Finite-N bound: P_succ <= 1/(4 sqrt(pi)) + 2/N."""
    return 1 / (4 * math.sqrt(math.pi)) + 2 / N


# ---------------------------------------------------------------- Theorem 2, Proposition 2


def phi_complex(t):
    """Analytic continuation of F(t)/t = 2 arccos(exp(-2 pi^2 t^2))/t.

    phi = 4 pi sqrt(B(s)) * Asin(x/2),  s = 2 pi^2 t^2,  x = 1 - e^{-s},
    B(s) = x/s,  Asin(y) = arcsin(sqrt y)/sqrt y  (even in sqrt y).
    """
    t = np.asarray(t, dtype=complex)
    s = 2 * math.pi ** 2 * t * t
    x = -np.expm1(-s)
    B = np.where(np.abs(s) < 1e-12, 1.0 - s / 2, x / np.where(s == 0, 1, s))
    y = x / 2
    z = np.sqrt(y)
    As = np.where(np.abs(z) < 1e-8, 1.0 + y / 6, np.arcsin(z) / np.where(z == 0, 1, z))
    return 4 * math.pi * np.sqrt(B) * As


def bernstein_rho(t, *, cutoff=1):
    """Bernstein-ellipse parameter of a point t for the interval [0, T]."""
    cutoff_exponent(cutoff)
    x = 2 * np.asarray(t, dtype=complex) / cutoff - 1
    r = np.abs(x + np.sqrt(x * x - 1))
    return np.maximum(r, 1 / r)


RHO_STAR = float(bernstein_rho((2 * math.pi) ** -0.5 * np.exp(1j * math.pi / 4)))


def ellipse(rho, n=4000, *, cutoff=1):
    """Boundary of the Bernstein ellipse E_rho around [0, T]."""
    cutoff_exponent(cutoff)
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return cutoff * (0.5 + 0.25 * (rho * np.exp(1j * th) + np.exp(-1j * th) / rho))


def cheb_bound(d, rho, *, cutoff=1):
    """Bernstein estimate on [0,T]: 4 M rho^{-(d-1)} / (rho - 1).

    M is sampled on the ellipse boundary, as in the baseline figure code.
    The caller must choose an ellipse inside the domain of analyticity.
    """
    M = np.abs(phi_complex(ellipse(rho, cutoff=cutoff))).max()
    return 4 * M * rho ** (-(d - 1)) / (rho - 1)


TRUNC_CONST = 2 * math.pi * math.exp(-0.5)          # max |G'(t)|
TAIL = math.exp(-2 * math.pi ** 2)


def window_error_bound(p, cheb_err, *, cutoff=1):
    """Bound c_g 2^-p + T eta_d(T)/2 + exp(-2 pi^2 T^2).

    cheb_err must bound the interpolation error of F(t)/t on [0,T].
    """
    cutoff_exponent(cutoff)
    return (TRUNC_CONST * 2.0 ** (-p) + cutoff * cheb_err / 2
            + math.exp(-2 * math.pi**2 * float(cutoff) * float(cutoff)))


# ---------------------------------------------------------------- Theorem 5
def classical_sample(h, rng, W=None):
    """Exact sample (n, j) ~ |S[j, n]|^2 in O(N log N), given cached W.

    Without W, computing the acceptance table adds O(N^2) preprocessing.
    Only one vector of conditional weights and one window row are constructed.
    """
    h = np.asarray(h, dtype=complex)
    N = h.size
    Hh = spectrum(h / np.linalg.norm(h)) / math.sqrt(N)          # \hat H
    W = acceptance(N) if W is None else W
    pk = np.abs(Hh) ** 2 * W
    k = rng.choice(N, p=pk / pk.sum())
    n_all = np.arange(N)
    magnitudes = np.abs(centered(n_all, N))
    offsets = centered(k - n_all, N)
    pn = np.exp(-A * (offsets / np.maximum(magnitudes, 1)) ** 2)
    pn[0] = float(k == 0)
    n = rng.choice(N, p=pn / pn.sum())
    if n == 0:
        window = (n_all == 0).astype(float)
    else:
        window = np.exp(-2 * math.pi**2 * (magnitudes / magnitudes[n]) ** 2)
    row = np.fft.ifft(Hh[(n_all + n) % N] * window) * N         # S[., n]
    pj = np.abs(row) ** 2
    return n, rng.choice(N, p=pj / pj.sum())


# ---------------------------------------------------------------- Table I
def gate_counts(ell, p, d, *, cutoff=1):
    """Exact gate counts of the full circuit (Steps 0-3), by gate type, from the
    construction. Assumes generic nonzero monomial coefficients. For T=2^r,
    the rotation uses b=min(p+r,p+ell) controls, and the additional rejection
    logic reuses two cleared scratch bits. T=1 reproduces Table I exactly.
    """
    from collections import Counter
    cutoff_r = cutoff_exponent(cutoff)
    retained = min(p + cutoff_r, p + ell)
    f, r, L = (lambda n: n // 2), ell + 1, ell + p
    c = Counter()
    def add(**kw):
        for k, v in kw.items():
            c[k.replace("_", "")] += v
    def mcx(controls, count=1):
        c["cx" if controls == 1 else f"mcx{controls}"] += count
    qft = lambda n, m=1: add(h=m * n, cp=m * n * (n - 1) // 2, swap=m * f(n))
    # Step 0, Step 1, Step 3
    add(h=ell); qft(ell, 2)                                   # H^{(x)ell}, IQFT, QFT
    qft(ell, 2); add(cp=ell * (ell + 1) // 2)                 # modular subtraction (Draper)
    # forward block F (applied twice: compute and uncompute)
    for _ in range(2):
        for _ in range(2):                                    # two centred absolute values
            add(cx=2 * ell); qft(ell, 2); add(cp=ell)         # copy, conditional NOT, +1
        mcx(ell); add(cx=1)                                  # DC flag, nu <- max(|n~|, 1)
        add(cx=3 * ell + 3 * L, x=3 * L, swap=L * ell)        # divider bookkeeping
        qft(r, 4 * L)                                         # 2 adders per step, 2 QFTs each
        add(cp=L * r * (r + 1) // 2, mcp2=L * r * (r + 1) // 2)  # phase cascades
        if cutoff_r == 0:
            mcx(ell); add(x=1)                               # baseline saturation
        else:
            high = max(ell - cutoff_r, 0)
            if high:
                mcx(high, 2); add(x=2)                       # high-quotient OR and inverse
            mcx(ell, 2); add(x=2)                            # nonzero offset and inverse
            add(cx=1); mcx(3)                                # disjoint union of predicates
    add(cry=1)                                                # R_y(pi) if saturated
    for k in range(1, min(d, retained) + 1):
        c[f"mcry{k + 1}"] += math.comb(retained, k)           # Boolean monomials
    return dict(c)
