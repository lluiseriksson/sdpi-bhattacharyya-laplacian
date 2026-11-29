"""Exact computational verification library for Track M:
Bhattacharyya-Volatility Laplacian Decompositions, Harmonic-Risk Duality,
Universal Factor-of-2 Le Cam Sandwiches, and Exact Chernoff Tensorization Exponents
for chi^2 Strong Data-Processing Inequalities.
"""

from __future__ import annotations

from math import cosh, exp, lgamma, log, pi, sqrt
from typing import Dict, Tuple

import numpy as np


def bhattacharyya_coeff(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(np.sqrt(np.maximum(p, 0.0) * np.maximum(q, 0.0))))


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.sum(np.abs(p - q)))


def le_cam_distance(p: np.ndarray, q: np.ndarray) -> float:
    s = p + q
    mask = s > 0.0
    return float(0.5 * np.sum(((p[mask] - q[mask]) ** 2) / s[mask]))


def hellinger_sq(p: np.ndarray, q: np.ndarray) -> float:
    return 1.0 - bhattacharyya_coeff(p, q)


def prior_weighted_laplacian(A: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return L_A(q) = diag(A q) - D_q^{1/2} A D_q^{1/2}."""
    sq = np.sqrt(q)
    return np.diag(A @ q) - (sq[:, None] * A * sq[None, :])


def forward_backward_gram(K: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return symmetrized forward-backward Gram matrix G(q, K) = D_q^{1/2} K D_r^{-1} K^T D_q^{1/2}."""
    r = q @ K
    mask = r > 0.0
    Km = K[:, mask]
    rm = r[mask]
    sq = np.sqrt(q)
    A = (sq[:, None] * Km) / (np.sqrt(rm)[None, :])
    return A @ A.T


def laplacian_decomposition(K: np.ndarray, q: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute exact decomposition I - G(q, K) = L_BC_tilde(q) + L_Var_tilde(q) >= L_BC_tilde(q) >= L_BC(q)."""
    m, n = K.shape
    r = q @ K
    G = forward_backward_gram(K, q)
    B = np.zeros((m, m), dtype=float)
    B_tilde = np.zeros((m, m), dtype=float)
    V_tilde = np.zeros((m, m), dtype=float)
    W = np.zeros((m, m), dtype=float)

    for i in range(m):
        for k in range(m):
            S = (K[i] > 0.0) & (K[k] > 0.0) & (r > 0.0)
            if not np.any(S):
                continue
            bc = float(np.sum(np.sqrt(K[i, S] * K[k, S])))
            rS = float(np.sum(r[S]))
            w_ik = float(np.sum((K[i, S] * K[k, S]) / r[S]))
            W[i, k] = w_ik
            B[i, k] = bc * bc
            B_tilde[i, k] = (bc * bc) / rS
            # Conditional variance of Z = sqrt(K_i K_k)/r given Y in S under r(.|S)
            r_cond = r[S] / rS
            z = np.sqrt(K[i, S] * K[k, S]) / r[S]
            ez = float(np.sum(r_cond * z))
            var_z = float(np.sum(r_cond * ((z - ez) ** 2)))
            V_tilde[i, k] = rS * var_z

    L_exact = np.eye(m) - G
    L_BC_tilde = prior_weighted_laplacian(B_tilde, q)
    L_Var_tilde = prior_weighted_laplacian(V_tilde, q)
    L_BC = prior_weighted_laplacian(B, q)

    return {
        "G": G,
        "L_exact": L_exact,
        "L_BC_tilde": L_BC_tilde,
        "L_Var_tilde": L_Var_tilde,
        "L_BC": L_BC,
        "B": B,
        "B_tilde": B_tilde,
        "V_tilde": V_tilde,
        "W": W,
    }


def harmonic_risk_and_derivs(p: np.ndarray, q: np.ndarray, y: float) -> Tuple[float, float, float]:
    """Return exact (H(y), H'(y), H''(y)) for binary-input channel (p, q) at prior y in (0, 1)."""
    S = (p > 0.0) & (q > 0.0)
    if not np.any(S):
        return 0.0, 0.0, 0.0
    ps, qs = p[S], q[S]
    ry = (1.0 - y) * ps + y * qs
    H = float(np.sum(ps * qs / ry))
    Hp = float(np.sum(ps * qs * (ps - qs) / (ry ** 2)))
    Hpp = float(2.0 * np.sum(ps * qs * ((qs - ps) ** 2) / (ry ** 3)))
    return H, Hp, Hpp


def posterior_covariance_identities(p: np.ndarray, q: np.ndarray, y: float) -> Dict[str, float]:
    """Verify exact Bayesian posterior identities for H(y), H'(y), H''(y), and (1-BC^2)-eta(y)."""
    ry = (1.0 - y) * p + y * q
    mask = ry > 0.0
    rm = ry[mask]
    pm, qm = p[mask], q[mask]
    pi_post = (y * qm) / rm
    H_post = float(np.sum(rm * pi_post * (1.0 - pi_post))) / (y * (1.0 - y))
    cov_pi = float(np.sum(rm * (pi_post - y) * (pi_post * (1.0 - pi_post))))
    Hp_post = -cov_pi / ((y * (1.0 - y)) ** 2)
    Hpp_post = (2.0 / ((y * (1.0 - y)) ** 3)) * float(
        np.sum(rm * pi_post * (1.0 - pi_post) * ((pi_post - y) ** 2))
    )
    z = np.sqrt(pm * qm) / rm
    ez = float(np.sum(rm * z))
    var_z = float(np.sum(rm * ((z - ez) ** 2)))
    var_sqrt_pi = float(np.sum(rm * ((np.sqrt(pi_post * (1.0 - pi_post)) - np.sum(rm * np.sqrt(pi_post * (1.0 - pi_post)))) ** 2))) / (y * (1.0 - y))
    return {
        "H_post": H_post,
        "Hp_post": Hp_post,
        "Hpp_post": Hpp_post,
        "var_z": var_z,
        "var_sqrt_pi": var_sqrt_pi,
        "bc_check": ez,
    }


def binary_eta_chi2_exact(p: np.ndarray, q: np.ndarray) -> Dict[str, float | str]:
    """Compute exact eta_chi2(p, q), optimal prior y*, and exact 3-phase trichotomy label."""
    S = (p > 0.0) & (q > 0.0)
    if not np.any(S):
        return {"eta": 1.0, "y_star": 0.5, "H_min": 0.0, "phase": "Disjoint", "delta0": 0.0, "delta1": 0.0}
    ps, qs = p[S], q[S]
    if np.allclose(ps, qs, atol=1e-14, rtol=1e-14):
        h_flat = float(np.sum(ps))
        return {
            "eta": 1.0 - h_flat,
            "y_star": 0.5,
            "H_min": h_flat,
            "phase": "Flat_BEC",
            "delta0": 0.0,
            "delta1": 0.0,
        }

    delta0 = float(np.sum(qs * (qs / ps - 1.0)))
    delta1 = float(np.sum(ps * (ps / qs - 1.0)))
    if delta0 <= 1e-15 and delta1 > 0.0:
        h0 = float(np.sum(qs))
        return {"eta": 1.0 - h0, "y_star": 0.0, "H_min": h0, "phase": "Phase_I_LeftZ", "delta0": delta0, "delta1": delta1}
    if delta1 <= 1e-15 and delta0 > 0.0:
        h1 = float(np.sum(ps))
        return {"eta": 1.0 - h1, "y_star": 1.0, "H_min": h1, "phase": "Phase_II_RightZ", "delta0": delta0, "delta1": delta1}

    # Phase III: strictly convex interior minimizer; solve H'(y) = 0 via safeguarded bisection + Newton
    lo, hi = 1e-15, 1.0 - 1e-15
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        _, hp, _ = harmonic_risk_and_derivs(p, q, mid)
        if hp < 0.0:
            lo = mid
        else:
            hi = mid
    y_star = 0.5 * (lo + hi)
    # Polish with 5 safeguarded Newton steps
    for _ in range(5):
        _, hp, hpp = harmonic_risk_and_derivs(p, q, y_star)
        if hpp > 0.0:
            cand = y_star - hp / hpp
            if 1e-15 < cand < 1.0 - 1e-15:
                y_star = cand
    h_min, _, _ = harmonic_risk_and_derivs(p, q, y_star)
    return {"eta": 1.0 - h_min, "y_star": y_star, "H_min": h_min, "phase": "Phase_III_Interior", "delta0": delta0, "delta1": delta1}


def global_channel_summary(K: np.ndarray) -> Dict[str, float]:
    """Compute exact global eta_chi2(K) via binary reduction alongside H^2, LC, TV, and 1 - BC^2."""
    m = K.shape[0]
    eta_max = 0.0
    lc_max = 0.0
    h2_max = 0.0
    tv_max = 0.0
    one_minus_bc2_max = 0.0
    for i in range(m):
        for k in range(i + 1, m):
            res = binary_eta_chi2_exact(K[i], K[k])
            eta_max = max(eta_max, float(res["eta"]))
            lc_max = max(lc_max, le_cam_distance(K[i], K[k]))
            h2_max = max(h2_max, hellinger_sq(K[i], K[k]))
            tv_max = max(tv_max, total_variation(K[i], K[k]))
            bc = bhattacharyya_coeff(K[i], K[k])
            one_minus_bc2_max = max(one_minus_bc2_max, 1.0 - bc * bc)
    return {
        "H2_max": h2_max,
        "LC_max": lc_max,
        "eta_chi2": eta_max,
        "eta_TV": tv_max,
        "one_minus_BC2_max": one_minus_bc2_max,
        "upper_min": min(tv_max, one_minus_bc2_max),
        "ratio_eta_over_LC": eta_max / lc_max if lc_max > 0.0 else 1.0,
    }


def chernoff_information(p: np.ndarray, q: np.ndarray) -> Tuple[float, float]:
    """Return (C(p, q), t_star) where C(p, q) = -log inf_{t in [0,1]} sum p_j^t q_j^{1-t}."""
    S = (p > 0.0) & (q > 0.0)
    if not np.any(S):
        return float("inf"), 0.5
    ps, qs = p[S], q[S]
    lr = np.log(ps / qs)

    def psi(t: float) -> float:
        return float(np.sum((ps ** t) * (qs ** (1.0 - t))))

    def psip(t: float) -> float:
        return float(np.sum((ps ** t) * (qs ** (1.0 - t)) * lr))

    if psip(0.0) >= 0.0:
        return -log(psi(0.0)), 0.0
    if psip(1.0) <= 0.0:
        return -log(psi(1.0)), 1.0
    lo, hi = 0.0, 1.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if psip(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    t_star = 0.5 * (lo + hi)
    return -log(psi(t_star)), t_star


def bsc_power_one_minus_eta(p: float, d: int) -> float:
    """Exact 1 - eta_chi2(BSC(p)^d) = H_{p_0^d, p_1^d}(1/2) computed stably in log-space."""
    alpha = abs(log((1.0 - p) / p))
    C = -log(2.0 * sqrt(p * (1.0 - p)))
    s = 0.0
    for k in range(d + 1):
        log_binom = lgamma(d + 1) - lgamma(k + 1) - lgamma(d - k + 1) - d * log(2.0)
        x = abs((k - 0.5 * d) * alpha)
        # 2 / (e^x + e^{-x}) = 2 e^{-x} / (1 + e^{-2x})
        s += exp(log_binom - x) * 2.0 / (1.0 + exp(-2.0 * x))
    return s * exp(-d * C)


def sech_lattice_sum(alpha: float, parity: int, terms: int = 300) -> float:
    """Exact S_even(alpha) = sum_{m in Z} sech(m*alpha) or S_odd(alpha) = sum_{m in Z} sech((m+1/2)*alpha)."""
    if parity % 2 == 0:
        return 1.0 + 2.0 * sum(1.0 / cosh(m * alpha) for m in range(1, terms + 1))
    return 2.0 * sum(1.0 / cosh((m + 0.5) * alpha) for m in range(0, terms + 1))
