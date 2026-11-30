"""Checks of the closed forms derived in the paper against direct evaluation (run: pytest -q)."""
import math
import numpy as np
from qst.gates import dft_matrix, simulate_basis
from qst.circuit import (Layout, centered_abs, divider_reference, fixed_point_divider,
                         angle_polynomial_coefficients, polynomial_to_boolean_monomials)
from qst.model import (centered, classical_s_transform, exact_window, implemented_window,
                       quantum_s_transform, relative_error, signal_broadband, signal_tone,
                       signal_two_tone_burst, signal_chirp, spectrum)
import qst.theory as T
from qst.angles import angle_interpolant

def ok(name, cond, info=""):
    assert cond, f"{name} {info}"


def test_thm1_block_encoding_both_sign_conventions():
    """Theorem 1 and the sign-convention remark of Sec. II."""
    for N in (8, 16):
        h = signal_broadband(N, 1)
        F = dft_matrix(N, +1)
        G = exact_window(N)
        out = {}
        for name, F0, sgn, F3 in (("F^dag, -n, F", F.conj().T, -1, F), ("F, +n, F^dag", F, +1, F.conj().T)):
            X = np.outer(np.ones(N) / math.sqrt(N), F0 @ h)             # amplitude[n, m] after Step 0
            X = np.stack([np.roll(X[n], sgn * n) for n in range(N)])  # |m> -> |m + sgn n>: new[r] = old[r - sgn n]
            X = X * G                                                     # window, C = 0 block
            out[name] = X @ F3.T                                          # Step 3 on register B
        S = classical_s_transform(h)
        e1 = np.abs(out["F^dag, -n, F"] - S / math.sqrt(N)).max()
        e2 = np.abs(out["F, +n, F^dag"] - S / math.sqrt(N)).max()
        ok(f"Thm 1 block encoding N={N}", e1 < 1e-13, f"err={e1:.1e}")
        ok(f"Lemma 1 convention covariance N={N}", e2 < 1e-13, f"err={e2:.1e}")


def test_lemma1_restoring_division():
    """Lemma 1 (App. A): restoring division, bit-exact mirror on all inputs and gate level; centred absolute value."""
    bad = 0
    for ell in range(1, 6):
        for p in range(0, 7):
            for a in range(1 << ell):
                for b in range(1, 1 << ell):
                    q, r = divider_reference(a, b, ell, ell, p)
                    bad += (q != (a << p) // b) or (r != (a << p) % b)
    ok("Lemma 1 quotient and remainder (mirror, ell<=5, p<=6)", bad == 0, f"mismatches={bad}")
    bad = 0
    for ell, p in ((2, 3), (3, 4), (4, 3)):
        dv = fixed_point_divider(ell, ell, p); n = ell
        oq, orr, od = 2 * ell, 2 * ell + n + p, 2 * ell + 2 * n + p + 1
        for a in range(1 << ell):
            for b in range(1, 1 << ell):
                bits = simulate_basis(dv, a | (b << ell))
                q = (bits >> oq) & ((1 << (n + p)) - 1)
                r = (bits >> orr) & ((1 << (n + 1)) - 1)
                bad += (q != (a << p) // b) or (r != (a << p) % b) or (bits >> od) != 0 \
                       or (bits & ((1 << 2 * ell) - 1)) != (a | (b << ell))
    ok("Lemma 1 gate-level divider (quotient, remainder, clean work)", bad == 0, f"mismatches={bad}")
    bad = 0
    for ell in range(1, 7):
        ca = centered_abs(ell); N = 1 << ell
        for x in range(N):
            bits = simulate_basis(ca, x)
            bad += (bits >> ell) != abs(int(centered(x, N))) or (bits & (N - 1)) != x
    ok("App. A centred absolute value (ell<=6)", bad == 0, f"mismatches={bad}")


def test_zero_frequency_row_exact():
    """Sec. III: G_impl(r, 0) = delta_{r,0} exactly."""
    dc = all(np.abs(implemented_window(ell, p, d)[0] - np.eye(1 << ell)[0]).max() < 1e-15
             for ell in (3, 5) for p in (2, 5, 8) for d in (3, 8, 12))
    ok("Lemma 3 G_impl(m,0) = delta (exact up to cos(pi/2) round-off)", dc)


def test_thm2_window_error_and_prop2_bernstein_bound():
    """Theorem 2 (window error) and Proposition 2 (rho*, Bernstein bound)."""
    t = np.linspace(0, 1, 20001)
    phi_real = np.where(t == 0, 4 * math.pi, 4 * np.arcsin(np.sqrt(-np.expm1(-2 * math.pi ** 2 * t ** 2) / 2)) / np.where(t == 0, 1, t))
    ok("phi continuation matches F/t on [0,1]", np.abs(T.phi_complex(t).real - phi_real).max() < 1e-9
       and np.abs(T.phi_complex(t).imag).max() < 1e-12)
    ok("rho* = 1.778", abs(T.RHO_STAR - 1.7782) < 1e-3, f"rho*={T.RHO_STAR:.4f}")
    # continuity of the continuation inside E_rho (no branch-cut jumps): compare to Taylor-free check
    for rho in (1.4, 1.6, 1.75):
        z = T.ellipse(rho, 20000); f = T.phi_complex(z)
        jump = np.abs(np.diff(np.append(f, f[0]))).max() / np.abs(f).max()
        ok(f"continuation continuous on E_{rho}", jump < 1e-2, f"max rel jump={jump:.1e}")
    cheb = {}
    for d in range(4, 21, 2):
        g = angle_interpolant(d)(t)            # g_{d-1}(t) = P_d(t)/t
        cheb[d] = np.abs(g - phi_real).max()
        rig = min(T.cheb_bound(d, r) for r in (1.3, 1.45, 1.6, 1.7))
        ok(f"Chebyshev error d={d} <= rigorous Bernstein bound", cheb[d] <= rig, f"{cheb[d]:.2e} <= {rig:.2e}")
    rates = [cheb[d] * T.RHO_STAR ** (d - 1) * (d - 1) ** 1.5 for d in range(8, 21, 2)]
    ok("Chebyshev error ~ d^{-3/2} rho*^{-d}", max(rates) / min(rates) < 4, f"normalised range {min(rates):.2f}..{max(rates):.2f}")
    worst = 0.0
    for ell in (4, 6, 8):
        Ge = exact_window(1 << ell)
        for p in (4, 6, 8, 10, 12):
            for d in (6, 10, 14):
                err = np.abs(implemented_window(ell, p, d) - Ge).max()
                bound = T.window_error_bound(p, cheb[d])
                worst = max(worst, err / bound)
    ok("Thm 2 eps_G <= bound (ell 4,6,8; p 4..12; d 6,10,14)", worst <= 1, f"max err/bound={worst:.3f}")


def test_thm3_state_error():
    """Theorem 3: exact weighted formula and both bounds."""
    worst, exact_dev = 0.0, 0.0
    N, ell = 64, 6
    Ge = exact_window(N)
    for (p, d) in ((6, 8), (8, 12), (10, 14)):
        Gi = implemented_window(ell, p, d)
        epsG = np.abs(Gi - Ge).max()
        for h in (signal_tone(N, 8), signal_two_tone_burst(N, 3, 13), signal_chirp(N, 2, 20), signal_broadband(N, 7)):
            Sq, Pi = quantum_s_transform(h, p, d)
            Sc = classical_s_transform(h); P = T.p_succ(h)
            err = relative_error(Sq, Sc)
            worst = max(worst, err / (2 * epsG / math.sqrt(P)))
            H = spectrum(h / np.linalg.norm(h)); n = np.arange(N)
            E = np.array([((Gi - Ge)[n, (k - n) % N] ** 2).sum() for k in range(N)])
            diff = math.sqrt((np.abs(H) ** 2 * E).sum() / N)                 # ||a - b||, unnormalised
            Fm = dft_matrix(N, -1)
            a = np.stack([H[(np.arange(N) + m) % N] for m in range(N)]) / N * Ge
            b = np.stack([H[(np.arange(N) + m) % N] for m in range(N)]) / N * Gi
            exact_dev = max(exact_dev, abs(np.linalg.norm(a - b) * math.sqrt(N) - diff))
    ok("Thm 3 state error <= 2 eps_G / sqrt(P)", worst <= 1, f"max err/bound={worst:.3f}")
    ok("Thm 3 exact weighted error formula", exact_dev < 1e-12, f"dev={exact_dev:.1e}")


def test_thm4_success_probability():
    """Theorem 4 (i)-(v)."""
    for N in (8, 64, 512):
        W = T.acceptance(N)
        ok(f"W(k) >= 1, N={N}", W.min() >= 1 - 1e-15, f"min W={W.min():.6f}")
        ok(f"max_k W/N <= 1/(4 sqrt pi) + 2/N, N={N}", W.max() / N <= T.p_succ_upper(N), f"{W.max()/N:.4f} <= {T.p_succ_upper(N):.4f}")
    for N in (64, 256, 1024):
        W = T.acceptance(N)
        dev = max(abs(W[k] / N - T.w_limit(min(k, N - k) / N)) for k in range(0, N, max(1, N // 64)))
        ok(f"Thm 4(ii) |W(k)/N - w(k/N)| <= 6/N + e^-4pi^2, N={N}", dev < 6 / N + math.exp(-4 * math.pi ** 2), f"N*maxdev={dev*N:.2f}")
    kap = np.linspace(0.001, 0.5, 400); wv = np.array([T.w_limit(k) for k in kap])
    ok("w(kappa) strictly increasing on (0,1/2]", np.all(np.diff(wv) > 0))
    ok("w(1/2) = 0.12006", abs(T.W_NYQUIST - 0.12006) < 1e-5, f"{T.W_NYQUIST:.5f}")
    for N in (8, 16, 64, 1024):
        W = T.acceptance(N)
        tol = 1e-12 + math.exp(-N * N / 16) / (math.sqrt(math.pi) * N)   # 2x leading remainder e^{-N^2/16}/(2 sqrt(pi) N)
        ok(f"white mean 1/(8sqrt pi)+c/N^2, N={N}", abs(W.sum() / N ** 2 - T.white_mean(N)) < tol,
           f"dev={abs(W.sum()/N**2 - T.white_mean(N)):.1e}")
    N = 256
    ps = np.array([T.p_succ(signal_broadband(N, s)) for s in range(400)])
    sd = math.sqrt(T.white_var(N))
    ok("white variance (Dirichlet) vs Monte Carlo, N=256", abs(ps.std() / sd - 1) < 0.15 and abs(ps.mean() - T.white_mean(N)) < 4 * sd / 20,
       f"MC sd={ps.std():.5f}, formula={sd:.5f}; MC mean={ps.mean():.5f}, formula={T.white_mean(N):.5f}")
    for N in (8, 64, 1024, 4096):
        W = T.acceptance(N)
        bad = [k for k in range(1, N // 8 + 1) if not T.tone_bounds(k, N)[0] <= W[k] <= T.tone_bounds(k, N)[1]]
        ok(f"Thm 4(iv) low-frequency bound, all 1<=k<=N/8, N={N}", not bad, f"violations={bad[:5]}")


def test_thm5_classical_sampler():
    """Theorem 5: the classical sampler is an exact distributional identity."""
    for N in (16, 64):
        h = signal_two_tone_burst(N, 2, 5)
        S = classical_s_transform(h); target = np.abs(S) ** 2 / (np.abs(S) ** 2).sum()
        Hh = spectrum(h) / math.sqrt(N); W = T.acceptance(N); G = exact_window(N)
        pk = np.abs(Hh) ** 2 * W; pk /= pk.sum()
        n_all = np.arange(N)
        pn = np.array([sum(pk[k] * G[n, (k - n) % N] ** 2 / W[k] for k in range(N)) for n in range(N)])
        pj_n = np.abs(S) ** 2 / np.maximum((np.abs(S) ** 2).sum(1, keepdims=True), 1e-300)
        ok(f"Thm 5 sampler distribution exact, N={N}", np.abs(pn[:, None] * pj_n - target).max() < 1e-14)
    rng = np.random.default_rng(0)
    smp = [T.classical_sample(signal_two_tone_burst(16, 2, 5), rng) for _ in range(3)]
    ok("Thm 5 sampler runs", len(smp) == 3, str(smp))


def test_table1_gate_counts():
    """Table I: exact gate counts by type, and 7 ell + p + 6 qubits."""
    from qst.circuit import s_transform_circuit
    bad = 0
    for ell in (2, 3, 4, 6, 8):
        for p in (2, 5, 8):
            for d in (2, 4, 9):
                qc, lay = s_transform_circuit(ell, p, d)
                bad += qc.gate_counts() != T.gate_counts(ell, p, d) or lay.total != 7 * ell + p + 6
    ok("Table I exact gate counts and qubits = 7 ell + p + 6 (45 configurations)", bad == 0, f"mismatches={bad}")


def test_prop2_nearest_singularity():
    """Proposition 2 (App. B): the nearest singularity over the whole singular set sits at s = +-i pi."""
    s_pts = [2j * math.pi * k for k in range(-6, 7) if k] + \
            [-v + 1j * math.pi * (2 * k + 1) for k in range(-4, 4) for v in np.linspace(0, 40, 801)]
    s_pts = np.array(s_pts)
    t_pts = np.concatenate([np.sqrt(s_pts / (2 * math.pi ** 2)), -np.sqrt(s_pts / (2 * math.pi ** 2))])
    rho_min = T.bernstein_rho(t_pts).min()
    ok("min Bernstein rho over singular set = rho* (at s = +-i pi)", abs(rho_min - T.RHO_STAR) < 1e-12, f"min={rho_min:.6f}")


def test_thm4_constants():
    """Theorem 4 constants: Laplace series of C0, white-noise mean and spread."""
    from scipy.integrate import quad
    # Laplace series of C0 = I(-1/2), summed to j = 40: agrees up to the O(e^{-pi^2}) cut at u = -1/2
    ser = sum((j + 1) * math.prod(range(j - 1, 0, -2)) / (2 * T.A) ** (j // 2) for j in range(0, 41, 2)) / (2 * math.sqrt(math.pi))
    ok("C0 = (1/(2 sqrt pi))(1 + 3/8pi^2 + 15/64pi^4 + ...)", abs(T.C0 - ser) < math.exp(-math.pi ** 2), f"C0={T.C0:.6f}, series={ser:.6f}")
    kk = np.linspace(0, 0.5, 2001); wv = np.array([T.w_limit(k) for k in kk])
    mean_w = 2 * np.trapezoid(wv, kk); var_w = 2 * np.trapezoid(wv ** 2, kk) - mean_w ** 2
    ok("2 int_0^{1/2} w = 1/(8 sqrt pi)", abs(mean_w - 1 / (8 * math.sqrt(math.pi))) < 1e-6, f"{mean_w:.6f}")
    N = 1024; sdN = math.sqrt(T.white_var(N)) * math.sqrt(N + 1)
    ok("std(P) sqrt(N+1) -> sigma_w", abs(sdN / math.sqrt(var_w) - 1) < 0.01, f"sigma_w={math.sqrt(var_w):.5f}, N=1024 value={sdN:.5f}")


def test_boolean_expansion():
    """Sec. III: the multilinear expansion equals P_d(q / 2^p) at every q < 2^p."""
    worst = 0.0
    for p in range(1, 11):
        for d in range(1, 13):
            c = angle_polynomial_coefficients(d)
            mon = polynomial_to_boolean_monomials(c, p)
            for q in range(1 << p):
                lhs = sum(a for m, a in mon.items() if (q & m) == m)
                worst = max(worst, abs(lhs - np.polynomial.polynomial.polyval(q / 2 ** p, c)))
    ok("Boolean expansion", worst < 1e-11, f"max dev={worst:.1e}")


def test_thm4_real_signal_variance():
    """Theorem 4(v), real signals: same mean, N+1 -> N/2+1 in the variance (Monte Carlo check)."""
    N, M = 64, 20000
    W = T.acceptance(N)
    x = np.random.default_rng(3).normal(size=(M, N))
    H2 = np.abs(np.fft.fft(x, axis=1)) ** 2
    P = (H2 / H2.sum(1, keepdims=True) * W).sum(1) / N
    sd = math.sqrt(W.var() / (N ** 2 * (N / 2 + 1)))
    assert abs(P.std() / sd - 1) < 0.03, (P.std(), sd)
    assert abs(P.mean() - W.mean() / N) < 4 * sd / math.sqrt(M)
