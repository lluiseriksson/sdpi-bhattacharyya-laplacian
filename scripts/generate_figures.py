"""Generate 2 publication-grade compact vector PDF figures for Track M."""

from __future__ import annotations

import json
import pathlib
import sys
from math import cosh, exp, log, pi, sin, sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sdpi_bhattacharyya import (
    bhattacharyya_coeff,
    binary_eta_chi2_exact,
    bsc_power_one_minus_eta,
    harmonic_risk_and_derivs,
    laplacian_decomposition,
    sech_lattice_sum,
)

FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def make_fig1() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

    # Panel (a): Lazy cycle walk W_m spectral gap (Exact = tilde L_BC vs unnormalized L_BC)
    ms = np.arange(4, 25, 2)
    exact_gaps = []
    tilde_gaps = []
    unnorm_gaps = []
    for m in ms:
        K = np.zeros((m, m))
        for i in range(m):
            K[i, i] = 0.5
            K[i, (i + 1) % m] = 0.5
        dec = laplacian_decomposition(K, np.ones(m) / m)
        exact_gaps.append(sin(pi / m) ** 2)
        tilde_gaps.append(float(np.sort(np.linalg.eigvalsh(dec["L_BC_tilde"]))[1]))
        unnorm_gaps.append(float(np.sort(np.linalg.eigvalsh(dec["L_BC"]))[1]))

    ax1.semilogy(ms, exact_gaps, "k-", lw=2.0, label=r"Exact $1 - \eta_{\chi^2}(u, W_m) = \sin^2(\pi/m)$")
    ax1.semilogy(ms, tilde_gaps, "o", ms=5.5, color="#1f77b4", mfc="none", mew=1.5, label=r"Support-normalized $\lambda_2(\widetilde{\mathcal{L}}_{\mathrm{BC}}(u))$ (exact)")
    ax1.semilogy(ms, unnorm_gaps, "s--", ms=4.5, lw=1.3, color="#d62728", label=r"Unnormalized $\lambda_2(\mathcal{L}_{\mathrm{BC}}(u)) = \frac{1}{m}\sin^2(\pi/m)$")
    ax1.axhline(0.0, color="gray", lw=0.5)
    ax1.set_xlabel(r"Cycle size $m$")
    ax1.set_ylabel(r"Spectral contraction gap $1 - \eta_{\chi^2}(u, W_m)$")
    ax1.set_title(r"(a) Single-Overlap Rigidity on Lazy Cycle $W_m$ ($\eta_{\mathrm{TV}} = 1$)")
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax1.annotate(r"Factor-$m$ gain ($24\times$ at $m=24$)", xy=(20, unnorm_gaps[-3]), xytext=(12.2, 7.2e-3),
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.1), fontsize=8.0, color="#b01818")

    # Panel (b): Three-Phase Harmonic-Risk Trichotomy H_{p,q}(y)
    ys = np.linspace(1e-3, 1.0 - 1e-3, 300)
    curves = [
        ("Flat BEC(0.4)", np.array([0.6, 0.4, 0.0]), np.array([0.0, 0.4, 0.6]), "#7f7f7f", ":"),
        ("Phase I: Z(0.30)", np.array([1.0, 0.0]), np.array([0.70, 0.30]), "#d62728", "-"),
        ("Phase III: BAC(0.85, 0.25)", np.array([0.85, 0.15]), np.array([0.25, 0.75]), "#1f77b4", "-"),
        ("Phase III: 3-Ratio Strict", np.array([0.60, 0.30, 0.10]), np.array([0.15, 0.35, 0.50]), "#2ca02c", "--"),
    ]
    for label, p, q, col, ls in curves:
        hs = [harmonic_risk_and_derivs(p, q, float(y))[0] for y in ys]
        res = binary_eta_chi2_exact(p, q)
        bc2 = bhattacharyya_coeff(p, q) ** 2
        ax2.plot(ys, hs, color=col, ls=ls, lw=1.8, label=label)
        ax2.plot(float(res["y_star"]), float(res["H_min"]), "o", color=col, ms=6, zorder=5)
        if "3-Ratio" in label:
            ax2.hlines(bc2, 0.0, 1.0, colors=col, linestyles="-.", lw=1.0, alpha=0.7)
            ax2.text(0.57, bc2 - 0.042, r"$\mathrm{BC}^2$ (strict gap)", fontsize=7.6, color=col)

    ax2.set_xlabel(r"Prior probability $y = \mathbb{P}(X = 1)$")
    ax2.set_ylabel(r"Harmonic overlap risk $H_{p,q}(y) = 1 - \eta_{\chi^2}(y; p, q)$")
    ax2.set_title(r"(b) Harmonic-Risk Convexity & Three-Phase Trichotomy")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.34, 1.02)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.tight_layout(pad=1.2)
    fig.savefig(FIG_DIR / "fig1_laplacian_and_trichotomy.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

    # Panel (a): Universal Factor-of-2 Sandwich & Z_eps saturation + random channels scatter
    rng = np.random.default_rng(777)
    lcs, etas = [], []
    for _ in range(300):
        p = rng.dirichlet(np.ones(4) * 0.25)
        q = rng.dirichlet(np.ones(4) * 0.25)
        res = binary_eta_chi2_exact(p, q)
        s = p + q
        m = s > 0
        lc = float(0.5 * np.sum(((p[m] - q[m]) ** 2) / s[m]))
        if lc > 1e-4:
            lcs.append(lc)
            etas.append(float(res["eta"]))

    xgrid = np.linspace(0.0, 1.0, 200)
    ax1.fill_between(xgrid, xgrid, np.minimum(1.0, 2.0 * xgrid / (1.0 + xgrid)), color="#dbeafe", alpha=0.55,
                     label=r"Universal region $\mathrm{LC} \leq \eta_{\chi^2} \leq \min\{1, 2\mathrm{LC}\}$")
    ax1.plot(xgrid, xgrid, "k-", lw=1.4, label=r"Lower boundary $\eta_{\chi^2} = \mathrm{LC}$ (all BMS)")
    # Z_eps exact curve: LC = eps / (2 - eps) => eps = 2*LC / (1 + LC)
    ax1.plot(xgrid, 2.0 * xgrid / (1.0 + xgrid), "r-", lw=1.8, label=r"Z-channel envelope $\eta = \frac{2\mathrm{LC}}{1+\mathrm{LC}}$ (slope $2$ at $0$)")
    ax1.scatter(lcs, etas, s=10, alpha=0.55, color="#1f77b4", edgecolors="none", zorder=4, label=r"$300$ random sparse channels")
    ax1.set_xlabel(r"Symmetric Le Cam divergence $\mathrm{LC}(p, q)$")
    ax1.set_ylabel(r"Exact $\chi^2$-contraction $\eta_{\chi^2}(p, q)$")
    ax1.set_title(r"(a) Universal Factor-of-2 Le Cam Sandwich")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.02)
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel (b): BSC(0.10)^d even-odd parity Stirling-sech prefactor convergence
    p = 0.10
    C = -log(2.0 * sqrt(p * (1.0 - p)))
    alpha = abs(log((1.0 - p) / p))
    s_even = sech_lattice_sum(alpha, 0)
    s_odd = sech_lattice_sum(alpha, 1)

    ds_even = np.arange(4, 121, 4)
    ds_odd = np.arange(5, 122, 4)
    y_even = [bsc_power_one_minus_eta(p, int(d)) * exp(int(d) * C) * sqrt(pi * int(d) / 2.0) for d in ds_even]
    y_odd = [bsc_power_one_minus_eta(p, int(d)) * exp(int(d) * C) * sqrt(pi * int(d) / 2.0) for d in ds_odd]

    ax2.plot(ds_even, y_even, "o-", ms=3.5, lw=1.4, color="#1f77b4", label=r"Even $d$: scaled $1 - \eta_{\chi^2}(\mathrm{BSC}(0.1)^{\otimes d})$")
    ax2.plot(ds_odd, y_odd, "s-", ms=3.5, lw=1.4, color="#d62728", label=r"Odd $d$: scaled $1 - \eta_{\chi^2}(\mathrm{BSC}(0.1)^{\otimes d})$")
    ax2.axhline(s_even, color="#1f77b4", ls="--", lw=1.2, label=rf"$S_{{\mathrm{{even}}}}(\alpha) = {s_even:.4f}$")
    ax2.axhline(s_odd, color="#d62728", ls="--", lw=1.2, label=rf"$S_{{\mathrm{{odd}}}}(\alpha) = {s_odd:.4f}$")
    ax2.axhline(pi / alpha, color="#444444", ls=":", lw=1.2, label=rf"Continuum $\pi/\alpha = {pi/alpha:.4f}$")

    ax2.set_xlabel(r"Tensor power $d$")
    ax2.set_ylabel(r"$\sqrt{\pi d / 2}\, e^{d C(p)} (1 - \eta_{\chi^2}(\mathrm{BSC}(p)^{\otimes d}))$")
    ax2.set_title(r"(b) Exact Parity-Resolved $\mathrm{sech}$-Lattice Law ($p = 0.10$)")
    ax2.set_xlim(0, 124)
    ax2.set_ylim(1.12, 1.54)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.tight_layout(pad=1.2)
    fig.savefig(FIG_DIR / "fig2_sandwich_and_chernoff.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("Generated both Track M vector figures in", FIG_DIR)
