"""Automated pytest verification suite for Track M (Theorems 2.1, 3.1, 4.1, and 5.1)."""

import pathlib
import sys
from math import exp, log, pi, sin, sqrt

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sdpi_bhattacharyya import (
    bhattacharyya_coeff,
    binary_eta_chi2_exact,
    bsc_power_one_minus_eta,
    chernoff_information,
    forward_backward_gram,
    global_channel_summary,
    harmonic_risk_and_derivs,
    laplacian_decomposition,
    posterior_covariance_identities,
    sech_lattice_sum,
    total_variation,
)


def test_theorem_2_1_laplacian_decomposition_and_fourier():
    rng = np.random.default_rng(101)
    for m, n in [(2, 3), (3, 4), (5, 6)]:
        for _ in range(15):
            K = rng.dirichlet(np.ones(n) * 0.5, size=m)
            q = rng.dirichlet(np.ones(m) * 1.0)
            dec = laplacian_decomposition(K, q)
            assert np.allclose(dec["L_exact"], dec["L_BC_tilde"] + dec["L_Var_tilde"], atol=1e-12)
            ev_G = np.sort(np.linalg.eigvalsh(dec["G"]))[::-1]
            ev_Lt = np.sort(np.linalg.eigvalsh(dec["L_BC_tilde"]))
            ev_Lb = np.sort(np.linalg.eigvalsh(dec["L_BC"]))
            assert np.all(ev_G[1:] <= 1.0 - ev_Lt[1:] + 1e-11)
            assert np.all(ev_Lt[1:] >= ev_Lb[1:] - 1e-11)
    # Single-overlap lazy cycle walk W_10 has zero volatility and exact spectrum sin^2(pi*t/10)
    m = 10
    K = np.zeros((m, m))
    for i in range(m):
        K[i, i] = 0.5
        K[i, (i + 1) % m] = 0.5
    dec = laplacian_decomposition(K, np.ones(m) / m)
    assert np.max(np.abs(dec["L_Var_tilde"])) < 1e-14
    ev_Lt = np.sort(np.linalg.eigvalsh(dec["L_BC_tilde"]))
    assert abs(ev_Lt[1] - sin(pi / m) ** 2) < 1e-13


def test_theorem_3_1_harmonic_risk_trichotomy_and_saturation():
    rng = np.random.default_rng(202)
    for _ in range(50):
        p = rng.dirichlet(np.ones(5) * 0.6)
        q = rng.dirichlet(np.ones(5) * 0.6)
        y = float(rng.uniform(0.1, 0.9))
        H, Hp, Hpp = harmonic_risk_and_derivs(p, q, y)
        pc = posterior_covariance_identities(p, q, y)
        assert abs(H - pc["H_post"]) < 1e-12
        assert abs(Hp - pc["Hp_post"]) < 1e-11
        assert abs(Hpp - pc["Hpp_post"]) < 1e-10
        assert Hpp >= -1e-12
        bc = bhattacharyya_coeff(p, q)
        assert abs((H - bc * bc) - pc["var_z"]) < 1e-12

    # Check all 4 regimes (Flat BEC, Phase I Left Z, Phase II Right Z, Phase III Interior)
    r_bec = binary_eta_chi2_exact(np.array([0.6, 0.4, 0.0]), np.array([0.0, 0.4, 0.6]))
    assert r_bec["phase"] == "Flat_BEC" and abs(r_bec["eta"] - 0.6) < 1e-13

    r_z = binary_eta_chi2_exact(np.array([0.6, 0.4, 0.0]), np.array([0.42, 0.28, 0.30]))
    assert r_z["phase"] == "Phase_I_LeftZ" and abs(r_z["eta"] - 0.30) < 1e-13
    bc_z = bhattacharyya_coeff(np.array([0.6, 0.4, 0.0]), np.array([0.42, 0.28, 0.30]))
    assert abs(r_z["eta"] - (1.0 - bc_z * bc_z)) < 1e-13

    r_rz = binary_eta_chi2_exact(np.array([0.5, 0.2, 0.3]), np.array([0.75, 0.25, 0.0]))
    assert r_rz["phase"] == "Phase_II_RightZ" and abs(r_rz["eta"] - 0.3) < 1e-13

    # Full-support 2-ratio channel saturates 1 - BC^2 exactly
    p_bac = np.array([0.85, 0.15])
    q_bac = np.array([0.25, 0.75])
    r_bac = binary_eta_chi2_exact(p_bac, q_bac)
    bc_bac = bhattacharyya_coeff(p_bac, q_bac)
    assert r_bac["phase"] == "Phase_III_Interior"
    assert abs(r_bac["eta"] - (1.0 - bc_bac * bc_bac)) < 1e-13

    # Full-support 3-ratio channel is strictly below 1 - BC^2
    p3 = np.array([0.60, 0.30, 0.10])
    q3 = np.array([0.15, 0.35, 0.50])
    r3 = binary_eta_chi2_exact(p3, q3)
    bc3 = bhattacharyya_coeff(p3, q3)
    assert r3["eta"] < 1.0 - bc3 * bc3 - 1e-4


def test_theorem_4_1_universal_factor_2_sandwich():
    rng = np.random.default_rng(303)
    for _ in range(60):
        K = rng.dirichlet(np.ones(4) * 0.4, size=4)
        s = global_channel_summary(K)
        assert s["H2_max"] <= s["LC_max"] + 1e-12
        assert s["LC_max"] <= s["eta_chi2"] + 1e-12
        assert s["eta_chi2"] <= s["upper_min"] + 1e-12
        assert s["one_minus_BC2_max"] <= 2.0 * s["H2_max"] + 1e-12
        assert 1.0 - 1e-11 <= s["ratio_eta_over_LC"] <= 2.0 + 1e-11
    # Z_eps approaches ratio 2 - eps
    eps = 1e-4
    s_z = global_channel_summary(np.array([[1.0, 0.0], [1.0 - eps, eps]]))
    assert abs(s_z["ratio_eta_over_LC"] - (2.0 - eps)) < 1e-10


def test_theorem_5_1_chernoff_and_parity_sech_law():
    # Product-prior dimension-free invariance
    K = np.array([[0.65, 0.25, 0.10], [0.20, 0.55, 0.25], [0.10, 0.30, 0.60]])
    q = np.array([0.2, 0.5, 0.3])
    e1 = float(np.sort(np.linalg.eigvalsh(forward_backward_gram(K, q)))[::-1][1])
    e2 = float(np.sort(np.linalg.eigvalsh(forward_backward_gram(np.kron(K, K), np.kron(q, q))))[::-1][1])
    assert abs(e1 - e2) < 1e-13

    # Exact Chebyshev-tilted finite-d sandwich
    C_max, _ = chernoff_information(K[0], K[2])
    V_max = float(np.max(np.abs(np.log(K[0] / K[2])) ** 2))
    pd, qd = K[0].copy(), K[2].copy()
    for d in range(1, 6):
        if d > 1:
            pd, qd = np.kron(pd, K[0]), np.kron(qd, K[2])
        one_m_eta = 1.0 - float(binary_eta_chi2_exact(pd, qd)["eta"])
        one_m_tv = 1.0 - total_variation(pd, qd)
        assert 0.5 * exp(-d * C_max - sqrt(2.0 * d * V_max)) <= one_m_tv <= one_m_eta <= exp(-d * C_max) + 1e-14

    # BSC(0.2)^d even/odd sech lattice prefactor law at d=500, 501
    p = 0.20
    C = -log(2.0 * sqrt(p * (1.0 - p)))
    alpha = abs(log((1.0 - p) / p))
    for d, parity in [(500, 0), (501, 1)]:
        scaled = bsc_power_one_minus_eta(p, d) * exp(d * C) * sqrt(pi * d / 2.0)
        target = sech_lattice_sum(alpha, parity)
        assert abs(scaled - target) / target < 0.01
