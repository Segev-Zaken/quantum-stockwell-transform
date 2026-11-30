"""Generate the paper figures and the numbers quoted in the paper text.

Each figure compares a result derived in the paper with direct evaluation.
Run from the repository root (see environment/README.md for the runner):

    .venv/bin/python code/scripts/make_figures.py            # -> code/figure-reproduction/generated/
    .venv/bin/python code/scripts/make_figures.py --paper    # -> paper/figures/ and paper/numbers.tex

By default nothing under paper/ is touched.
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, CODE)
import qst.theory as T                                                    # noqa: E402
from qst.angles import angle_interpolant
from qst.circuit import s_transform_circuit  # noqa: E402
from qst.model import (align_phase, centered, classical_s_transform, exact_window,  # noqa: E402
                       implemented_window, quantum_s_transform, relative_error,
                       signal_broadband, signal_chirp, signal_two_tone_burst, spectrum)
from resource_examples import load_configuration, resource_example

ROOT = os.path.abspath(os.path.join(CODE, ".."))                  # repository root
if "--paper" in sys.argv[1:]:
    OUT = os.path.join(ROOT, "paper")                              # overwrite the paper's own artifacts
else:
    OUT = os.path.join(ROOT, "code", "figure-reproduction", "generated")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
NUM = {}
COL = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7"]   # validated, always paired with markers
MK = ["o", "s", "^", "D", "v"]
W1, W2 = 3.4, 7.0                                                # PRA column widths (in)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "serif",
                     "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "lines.linewidth": 1.0, "lines.markersize": 3.5, "axes.linewidth": 0.6,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "legend.frameon": False})


def save(fig, name):
    for ax in fig.axes:
        if ax.lines and not ax.images:
            ax.set_axisbelow(True)
            ax.grid(True, which="major", color="0.85", linewidth=0.5)
            ax.grid(True, which="minor", color="0.92", linewidth=0.3)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    plt.close(fig)
    print("wrote", name)


def label(ax, s):
    ax.set_title(s, loc="left", fontsize=8, fontweight="bold", pad=3)


def err_parts(h, p, d):
    """Measured output error and the two bounds of Theorem 3 for signal h."""
    N = h.size
    ell = int(round(math.log2(N)))
    Ge, Gi = exact_window(N), implemented_window(ell, p, d)
    H2 = np.abs(spectrum(h / np.linalg.norm(h))) ** 2
    n = np.arange(N)
    E = np.array([((Gi - Ge)[n, (k - n) % N] ** 2).sum() for k in range(N)])
    W = T.acceptance(N)
    P = float((H2 * W).sum() / N)
    measured = relative_error(quantum_s_transform(h, p, d)[0], classical_s_transform(h))
    return measured, 2 * math.sqrt((H2 * E).sum() / (H2 * W).sum()), 2 * np.abs(Gi - Ge).max() / math.sqrt(P), P


# ---------------------------------------------------------------- Fig. 3
def fig_planes():
    N, p, d = 64, 8, 12
    sigs = [("two-tone burst", signal_two_tone_burst(N, 3, 13)),
            ("linear chirp", signal_chirp(N, 2, 20)),
            ("random (white)", signal_broadband(N, 7))]
    fig, axes = plt.subplots(3, 3, figsize=(W2, 5.4), constrained_layout=True)
    errs = []
    for i, (name, h) in enumerate(sigs):
        Sc = classical_s_transform(h)
        Sc = Sc / np.linalg.norm(Sc)
        Sq = quantum_s_transform(h, p, d)[0]
        Sq = align_phase(Sq, Sc)
        vmax = max(np.abs(Sc).max(), np.abs(Sq).max())
        for k, (M, cmap, vm) in enumerate([(Sc, "magma", vmax), (Sq, "magma", vmax),
                                           (np.abs(Sq - Sc), "cividis", None)]):
            ax = axes[i, k]
            im = ax.imshow(np.abs(M), origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=vm,
                           extent=[-0.5, N - 0.5, -0.5, N - 0.5], interpolation="nearest")
            if k == 1:
                cb = fig.colorbar(im, ax=list(axes[i, :2]), fraction=0.025, pad=0.02)
                cb.ax.tick_params(labelsize=6)
            if k == 2:
                cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
                cb.ax.tick_params(labelsize=6)
                cb.formatter.set_powerlimits((0, 0)); cb.update_ticks()
            if k == 0:
                ax.set_ylabel(f"{name}\nmodular frequency $n$")
            if i == 2:
                ax.set_xlabel("time index $j$")
            if i == 0:
                ax.set_title([r"exact $|\Phi_{n,j}|$", r"circuit $|\Phi_{\rm impl,n,j}|$",
                              r"$|\Phi^{\rm al}_{\rm impl,n,j}-\Phi_{n,j}|$"][k], fontsize=8)
            ax.text(0.03, 0.95, f"({chr(ord('a') + 3 * i + k)})", transform=ax.transAxes,
                    ha="left", va="top", color="white", fontsize=8, fontweight="bold",
                    bbox={"facecolor": "black", "alpha": 0.45, "edgecolor": "none", "pad": 1.5})
        m, b_exact, b_worst, P = err_parts(h, p, d)
        errs.append((name, m, b_exact, b_worst, P))
        mant, ex = f"{m:.1e}".split("e")
        axes[i, 2].text(0.97, 0.95, f"$d_{{\\rm ph}}={mant}\\times10^{{{int(ex)}}}$", transform=axes[i, 2].transAxes,
                        ha="right", va="top", color="white", fontsize=7)
    save(fig, "fig3_planes")
    NUM["planeErrMin"] = min(e[1] for e in errs)
    NUM["planeErrMax"] = max(e[1] for e in errs)
    NUM["planeBoundMin"] = min(e[2] for e in errs)
    NUM["planeBoundMax"] = max(e[2] for e in errs)
    NUM["planePmin"] = min(e[4] for e in errs)
    NUM["planePmax"] = max(e[4] for e in errs)


# ---------------------------------------------------------------- Fig. 2
def fig_window_error():
    t = np.linspace(0, 1, 20001)
    phi = np.where(t == 0, 4 * math.pi,
                   4 * np.arcsin(np.sqrt(-np.expm1(-2 * math.pi ** 2 * t ** 2) / 2)) / np.where(t == 0, 1, t))
    ds = np.arange(2, 21)
    eta = np.array([np.abs(angle_interpolant(d)(t) - phi).max()
                    for d in ds])
    rig = np.array([min(T.cheb_bound(d, r) for r in np.linspace(1.15, 1.77, 32)) for d in ds])
    ref = (ds - 1.0) ** -1.5 * T.RHO_STAR ** -(ds - 1.0)
    ref *= eta[ds == 12][0] / ref[ds == 12][0]

    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.25), constrained_layout=True)
    ax[0].semilogy(ds, eta, MK[0], color=COL[0], label=r"$\eta_d(1)$ (sampled)")
    ax[0].semilogy(ds, rig, "--", color="k", label="Bernstein estimate")
    ax[0].semilogy(ds, ref, ":", color="0.4", label=r"$\propto d^{-3/2}\rho_*^{-d}$")
    ax[0].set_xlabel("polynomial degree $d$"); ax[0].set_ylabel(r"$\eta_d(1)$")
    ax[0].legend(loc="lower left"); label(ax[0], "(a)")

    ell = 7
    Ge = exact_window(1 << ell)
    ps = np.arange(2, 15)
    for i, d in enumerate((8, 12, 16)):
        eG = [np.abs(implemented_window(ell, p, d) - Ge).max() for p in ps]
        bd = [T.window_error_bound(p, eta[ds == d][0]) for p in ps]
        ax[1].semilogy(ps, eG, MK[i], color=COL[i], label=f"$d={d}$")
        ax[1].semilogy(ps, bd, "--", color=COL[i])
        if d == 12:
            NUM["epsGratio"] = max(e / b for e, b in zip(eG, bd))
    ax[1].plot([], [], "--", color="0.3", label="bound estimate")
    ax[1].set_xlabel("fractional bits $p$"); ax[1].set_ylabel(r"$\max|G_{\rm impl}-G|$")
    ax[1].legend(loc="lower left"); label(ax[1], "(b)")

    h = signal_two_tone_burst(64, 3, 13)
    rows = [err_parts(h, p, 16) for p in ps]
    ax[2].semilogy(ps, [r[0] for r in rows], MK[0], color=COL[0], label=r"$d_{\rm ph}$ (measured)")
    ax[2].semilogy(ps, [r[1] for r in rows], "-", color="k", label="weighted bound")
    ax[2].semilogy(ps, [r[2] for r in rows], "--", color="0.4", label="worst-case bound")
    ax[2].set_xlabel("fractional bits $p$"); ax[2].set_ylabel("state distance / bound")
    ax[2].legend(loc="lower left"); label(ax[2], "(c)")
    save(fig, "fig2_window_error")
    NUM["etaTen"] = eta[ds == 10][0]
    NUM["etaTwelve"] = eta[ds == 12][0]
    NUM["etaSixteen"] = eta[ds == 16][0]


# ---------------------------------------------------------------- Fig. 4
def fig_acceptance():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.4), constrained_layout=True)
    kap = np.linspace(0, 0.5, 301)
    wv = np.array([T.w_limit(k) for k in kap])
    for i, N in enumerate((16, 64)):
        W = T.acceptance(N)
        k = np.arange(N // 2 + 1)
        ax[0].plot(k / N, W[k] / N, "o", color=("0.6" if i == 0 else "0.3"),
                   label=f"$W(k)/N$, $N={N}$", mfc=("none" if i == 0 else "0.3"),
                   markersize=(3.5 if i == 0 else 2))
    ax[0].plot(kap, wv, "-", color="k", label=r"$W_{\rm c}(|\tilde{k}|)/N$")
    ax[0].plot(kap, kap * T.C0, "--", color="0.4", label=r"$C_0|\tilde{k}|/N$")
    ax[0].axhline(T.W_NYQUIST, ls=":", color="0.4")
    ax[0].text(0.02, T.W_NYQUIST + 0.004, r"$W_{\rm c}(N/2)/N$", fontsize=6.5)
    ax[0].set_ylim(0, 0.16); ax[0].set_xlim(0, 0.5)
    ax[0].set_xlabel(r"$|\tilde{k}|/N$"); ax[0].set_ylabel("acceptance / $N$")
    ax[0].legend(loc="lower right", frameon=True, facecolor="white", framealpha=1,
                 edgecolor="none"); label(ax[0], "(a)")

    W64 = T.acceptance(64)
    for i, k0 in enumerate((32, 16, 8, 1), start=1):
        ax[0].plot(k0 / 64, W64[k0] / 64, MK[i], color=COL[i],
                   markersize=6, markeredgecolor="k", markeredgewidth=0.5)
    fig_psucc(ax[1])
    ax[1].axvline(64, ls=":", color="0.6", lw=0.8)
    label(ax[1], "(b)")
    save(fig, "fig4_acceptance")
    NUM["Czero"] = T.C0


def fig_acceptance_loglog():
    fig, ax = plt.subplots(figsize=(W1, 2.4), constrained_layout=True)
    N = 1024
    W = T.acceptance(N)
    k = np.arange(1, N // 2 + 1)
    ax.loglog(k, W[k], "-", color=COL[0], label=f"$W(k)$, $N={N}$")
    ax.loglog(k, k * T.C0, "--", color="k", label=r"$k\,C_0$")
    ax.axhline(1, ls=":", color="0.4")
    ax.text(1.2, 1.15, r"$W\geq1$", fontsize=6.5)
    ax.set_xlabel(r"$|\tilde k|$"); ax.set_ylabel(r"$W(k)$")
    ax.legend(loc="upper left")
    save(fig, "fig7_acceptance_loglog")


# ---------------------------------------------------------------- Fig. 4
def fig_psucc(ax=None):
    Ns = [8, 16, 32, 64, 128, 256, 512, 1024]
    rng = np.random.default_rng(1)
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(W1, 2.6), constrained_layout=True)
    mc_m, mc_s, th_m, th_s = [], [], [], []
    for N in Ns:
        W = T.acceptance(N)
        z = rng.normal(size=(300, N)) + 1j * rng.normal(size=(300, N))
        H2 = np.abs(np.fft.fft(z, axis=1)) ** 2
        P = (H2 / H2.sum(1, keepdims=True) * W).sum(1) / N
        mc_m.append(P.mean()); mc_s.append(P.std())
        th_m.append(float(W.mean() / N)); th_s.append(math.sqrt(W.var() / (N ** 2 * (N + 1))))
    Ns_a = np.array(Ns, float)
    ax.errorbar(Ns, mc_m, yerr=mc_s, fmt=MK[0], color=COL[0], capsize=1.5, elinewidth=0.6,
                label="white, 300 draws (mean $\\pm$ sd)")
    ax.plot(Ns, th_m, "-", color=COL[0], lw=0.8)
    ax.fill_between(Ns, np.array(th_m) - th_s, np.array(th_m) + th_s, color=COL[0], alpha=0.15, lw=0)
    tones = [("$k_0=N/2$", lambda N: N // 2, lambda N: T.W_NYQUIST),
             ("$k_0=N/4$", lambda N: N // 4, lambda N: T.w_limit(0.25)),
             ("$k_0=8$", lambda N: 8, lambda N: 8 * T.C0 / N),
             ("$k_0=1$", lambda N: 1, lambda N: 1 / N)]
    Wc = {N: T.acceptance(N) for N in Ns}
    for i, (lab, k0, th) in enumerate(tones, start=1):
        Nv = [N for N in Ns if k0(N) <= N // 2]
        ax.plot(Nv, [Wc[N][k0(N)] / N for N in Nv], MK[i], color=COL[i], label="tone " + lab, mfc="none")
        ax.plot(Nv, [th(N) for N in Nv], "--", color=COL[i], lw=0.8)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("$N$"); ax.set_ylabel(r"$P_{\rm succ}$")
    ax.legend(loc="lower left", fontsize=6, frameon=True, facecolor="white",
              framealpha=1, edgecolor="none")
    if standalone:
        save(fig, "fig4_psucc")
    NUM["whiteMCmean"] = mc_m[Ns.index(256)]
    NUM["whiteMCsd"] = mc_s[Ns.index(256)]
    NUM["whiteThsd"] = th_s[Ns.index(256)]
    NUM["whiteThmean"] = th_m[Ns.index(256)]


# ---------------------------------------------------------------- Fig. 5
def fig_resources():
    config = load_configuration(ROOT)["gate_plot"]
    p, d, ell_example = config["p"], config["d"], config["ell_example"]
    ells = np.arange(2, 13)
    groups = [("phase gates (CP + CCP)", ("cp", "mcp2")), ("Hadamard", ("h",)),
              ("SWAP", ("swap",)), ("CNOT, X, $\\ell$-controlled X", ("cx", "x", "mcx")),
              ("controlled $R_y$", ("cry", "mcry"))]
    tot = lambda dct, keys: sum(v for k, v in dct.items() if k.startswith(keys))
    fig, ax = plt.subplots(figsize=(W1, 2.5), constrained_layout=True)
    for i, (lab, keys) in enumerate(groups):
        ax.semilogy(ells, [tot(T.gate_counts(int(l), p, d), keys) for l in ells], "-", color=COL[i], lw=0.8)
        counted = [tot(s_transform_circuit(int(l), p, d)[0].gate_counts(), keys) for l in ells[:7]]
        ax.semilogy(ells[:7], counted, MK[i], color=COL[i], label=lab, mfc="none")
    ax.set_xlabel(r"$\ell=\log_2(N)$"); ax.set_ylabel("gate count")
    ax.set_ylim(80, 6e4)
    ax.legend(loc="upper left", fontsize=6, frameon=True, facecolor="white",
              framealpha=1, edgecolor="none")
    save(fig, "fig5_resources")
    g = T.gate_counts(ell_example, p, d)
    t = np.linspace(0, 1, 20001)
    eta = float(np.abs(angle_interpolant(d)(t) - T.phi_complex(t).real).max())
    NUM["epsGTen"] = T.window_error_bound(p, eta)
    NUM["gatesTen"] = sum(g.values())
    NUM["phasesTen"] = g["cp"] + g["mcp2"]
    NUM.update(smallEll=ell_example, smallP=p, smallD=d,
               smallQubits=7 * ell_example + p + 6)


def sci(x, digits=1):
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(m, digits) >= 10:
        m, e = m / 10, e + 1
    return f"\\ensuremath{{{m:.{digits}f}\\times10^{{{e}}}}}"


def write_numbers():
    NUM.update(resource_example(ROOT, OUT))
    h = signal_two_tone_burst(64, 3, 13)
    for key, (p, d) in (("A", (8, 12)), ("B", (10, 14)), ("C", (12, 16))):
        NUM["conv" + key] = err_parts(h, p, d)[0]
    lines = ["% Generated by scripts/make_figures.py -- do not edit."]
    fmt = {"Czero": "{:.4f}", "whiteMCmean": "{:.4f}", "whiteMCsd": "{:.5f}", "whiteThsd": "{:.5f}", "whiteThmean": "{:.4f}",
           "planePmin": "{:.3f}", "planePmax": "{:.3f}", "epsGratio": "{:.2f}"}
    for k, v in sorted(NUM.items()):
        if isinstance(v, (int, np.integer)):
            s = f"{int(v):,}".replace(",", "\\,")
        elif k in fmt:
            s = fmt[k].format(v)
        elif k.startswith("example"):
            # Round certified upper bounds upward; prose uses <= these values.
            if k.endswith("Bound"):
                step = 10 ** (math.floor(math.log10(v)) - 5)
                v = math.ceil(v / step) * step
            s = sci(v, digits=5)
        else:
            s = sci(v)
        lines.append(f"\\newcommand{{\\{k}}}{{{s}}}")
    open(os.path.join(OUT, "numbers.tex"), "w").write("\n".join(lines) + "\n")
    print("wrote numbers.tex")


if __name__ == "__main__":
    fig_planes()
    fig_window_error()
    fig_acceptance()
    fig_acceptance_loglog()
    fig_psucc()
    fig_resources()
    write_numbers()
