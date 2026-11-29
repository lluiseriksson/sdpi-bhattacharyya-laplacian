"""End-to-end numerical verification script for Track M (all 4 main theorems)."""

from __future__ import annotations

import json
import pathlib
import sys
from math import exp, log, pi, sin, sqrt

import numpy as np
from scipy.optimize import minimize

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


def verify_theorem_2_1() -> dict:
    rng = np.random.default_rng(20261129)
    max_split_err = 0.0
    max_weyl_viol = 0.0
    max_trace_viol = 0.0
    n_checks = 0
    for m in [2, 3, 4, 6]:
        for n in [2, 3, 5, 7]:
            for _ in range(30):
                K = rng.dirichlet(np.ones(n) * 0.6, size=m)
                q = rng.dirichlet(np.ones(m) * 1.2)
                dec = laplacian_decomposition(K, q)
                split_err = float(np.max(np.abs(dec["L_exact"] - (dec["L_BC_tilde"] + dec["L_Var_tilde"]))))
                max_split_err = max(max_split_err, split_err)

                ev_G = np.sort(np.linalg.eigvalsh(dec["G"]))[::-1]
                ev_Lt = np.sort(np.linalg.eigvalsh(dec["L_BC_tilde"]))
                ev_Lb = np.sort(np.linalg.eigvalsh(dec["L_BC"]))
                for r in range(1, m):
                    max_weyl_viol = max(max_weyl_viol, float(ev_G[r] - (1.0 - ev_Lt[r])))
                    max_weyl_viol = max(max_weyl_viol, float((1.0 - ev_Lt[r]) - (1.0 - ev_Lb[r])))
                tr_G_minus_1 = float(np.sum(ev_G[1:]))
                tr_bound = (m - 1.0) - float(np.trace(dec["L_BC_tilde"]))
                max_trace_viol = max(max_trace_viol, tr_G_minus_1 - tr_bound)
                n_checks += 1

    # Lazy cycle walk W_m on Z_m: exact zero-volatility identity & factor-m improvement
    cycle_rows = []
    for m in [4, 6, 8, 12, 20]:
        K = np.zeros((m, m))
        for i in range(m):
            K[i, i] = 0.5
            K[i, (i + 1) % m] = 0.5
        u = np.ones(m) / m
        dec = laplacian_decomposition(K, u)
        err_zero_vol = float(np.max(np.abs(dec["L_Var_tilde"])))
        exact_gap = sin(pi / m) ** 2
        ev_Lt = np.sort(np.linalg.eigvalsh(dec["L_BC_tilde"]))
        ev_Lb = np.sort(np.linalg.eigvalsh(dec["L_BC"]))
        cycle_rows.append(
            {
                "m": m,
                "exact_gap": exact_gap,
                "tilde_L_gap": float(ev_Lt[1]),
                "unnorm_L_gap": float(ev_Lb[1]),
                "zero_vol_err": err_zero_vol,
                "improvement_factor": float(ev_Lt[1] / ev_Lb[1]),
            }
        )

    # Finite Abelian Group Fourier-Bhattacharyya check on Z_12 (non-single-overlap & single-overlap)
    m_grp = 12
    c = np.zeros(m_grp)
    c[0], c[1], c[2], c[5] = 0.40, 0.30, 0.20, 0.10
    chat = np.fft.fft(c)
    fourier_min_margin = 1e9
    for t in range(1, m_grp):
        lhs = 1.0 - float(np.abs(chat[t]) ** 2)
        rhs = 0.0
        for d in range(m_grp):
            cd = np.roll(c, -d)
            S = (c > 0.0) & (cd > 0.0)
            if np.any(S):
                bc = float(np.sum(np.sqrt(c[S] * cd[S])))
                rhs += (bc * bc / int(np.sum(S))) * (1.0 - float(np.cos(2.0 * pi * t * d / m_grp)))
        fourier_min_margin = min(fourier_min_margin, lhs - rhs)

    return {
        "n_checks": n_checks,
        "max_split_err": max_split_err,
        "max_weyl_viol": max_weyl_viol,
        "max_trace_viol": max_trace_viol,
        "cycle_rows": cycle_rows,
        "fourier_min_margin": fourier_min_margin,
    }


def verify_theorem_3_1() -> dict:
    rng = np.random.default_rng(314159)
    max_post_H_err = 0.0
    max_post_Hp_err = 0.0
    max_post_Hpp_err = 0.0
    max_var_id_err = 0.0
    for _ in range(200):
        n = int(rng.integers(2, 8))
        p = rng.dirichlet(np.ones(n) * 0.7)
        q = rng.dirichlet(np.ones(n) * 0.7)
        y = float(rng.uniform(0.05, 0.95))
        H, Hp, Hpp = harmonic_risk_and_derivs(p, q, y)
        pc = posterior_covariance_identities(p, q, y)
        bc = bhattacharyya_coeff(p, q)
        max_post_H_err = max(max_post_H_err, abs(H - pc["H_post"]))
        max_post_Hp_err = max(max_post_Hp_err, abs(Hp - pc["Hp_post"]))
        max_post_Hpp_err = max(max_post_Hpp_err, abs(Hpp - pc["Hpp_post"]))
        max_var_id_err = max(max_var_id_err, abs((H - bc * bc) - pc["var_z"]), abs(pc["var_z"] - pc["var_sqrt_pi"]))

    # Explicit Phase examples + exact 3-class saturation checks
    cases = [
        ("BEC(0.4)", np.array([0.6, 0.4, 0.0]), np.array([0.0, 0.4, 0.6])),
        ("Z_eps(0.3)", np.array([1.0, 0.0]), np.array([0.7, 0.3])),
        ("GenZ_3out", np.array([0.6, 0.4, 0.0]), np.array([0.42, 0.28, 0.30])),
        ("RevZ_asym", np.array([0.5, 0.2, 0.3]), np.array([0.75, 0.25, 0.0])),
        ("BAC(0.85,0.25)", np.array([0.85, 0.15]), np.array([0.25, 0.75])),
        ("TwoRatio_4out", np.array([0.45, 0.40, 0.10, 0.05]), np.array([0.15, 0.13333333333333333, 0.4777777777777778, 0.2388888888888889])),
        ("ThreeRatio_strict", np.array([0.60, 0.30, 0.10]), np.array([0.15, 0.35, 0.50])),
    ]
    # Normalize TwoRatio_4out cleanly so ratios are exact {3.0, 0.209302...}
    p_tr = np.array([0.45, 0.40, 0.10, 0.05])
    q_tr = np.array([0.15, 0.40 / 3.0, 0.0, 0.0])
    rem = 1.0 - (q_tr[0] + q_tr[1])
    q_tr[2] = rem * (2.0 / 3.0)
    q_tr[3] = rem * (1.0 / 3.0)
    cases[5] = ("TwoRatio_4out", p_tr, q_tr)

    phase_table = []
    for name, p, q in cases:
        res = binary_eta_chi2_exact(p, q)
        bc = bhattacharyya_coeff(p, q)
        one_m_bc2 = 1.0 - bc * bc
        phase_table.append(
            {
                "name": name,
                "phase": res["phase"],
                "y_star": float(res["y_star"]),
                "eta_chi2": float(res["eta"]),
                "one_minus_BC2": one_m_bc2,
                "sat_gap": one_m_bc2 - float(res["eta"]),
                "delta0": float(res["delta0"]),
                "delta1": float(res["delta1"]),
            }
        )

    return {
        "max_post_H_err": max_post_H_err,
        "max_post_Hp_err": max_post_Hp_err,
        "max_post_Hpp_err": max_post_Hpp_err,
        "max_var_id_err": max_var_id_err,
        "phase_table": phase_table,
    }


def verify_theorem_4_1() -> dict:
    rng = np.random.default_rng(271828)
    max_sandwich_viol = 0.0
    max_multi_over_pair = 0.0
    max_ratio_eta_lc = 0.0
    max_ratio_bc2_lc = 0.0
    for _ in range(150):
        m = int(rng.integers(3, 6))
        n = int(rng.integers(2, 6))
        K = rng.dirichlet(np.ones(n) * 0.4, size=m)
        summ = global_channel_summary(K)
        if summ["H2_max"] > summ["LC_max"] + 1e-12:
            max_sandwich_viol = max(max_sandwich_viol, summ["H2_max"] - summ["LC_max"])
        if summ["LC_max"] > summ["eta_chi2"] + 1e-12:
            max_sandwich_viol = max(max_sandwich_viol, summ["LC_max"] - summ["eta_chi2"])
        if summ["eta_chi2"] > summ["upper_min"] + 1e-12:
            max_sandwich_viol = max(max_sandwich_viol, summ["eta_chi2"] - summ["upper_min"])
        if summ["one_minus_BC2_max"] > 2.0 * summ["H2_max"] + 1e-12:
            max_sandwich_viol = max(max_sandwich_viol, summ["one_minus_BC2_max"] - 2.0 * summ["H2_max"])
        max_ratio_eta_lc = max(max_ratio_eta_lc, summ["eta_chi2"] / summ["LC_max"])
        max_ratio_bc2_lc = max(max_ratio_bc2_lc, summ["one_minus_BC2_max"] / summ["LC_max"])

        # Compare against direct multi-input optimization
        best_q = 0.0
        for _ in range(25):
            q = rng.dirichlet(np.ones(m) * 0.8)
            ev = np.sort(np.linalg.eigvalsh(forward_backward_gram(K, q)))[::-1]
            best_q = max(best_q, float(ev[1]))
        max_multi_over_pair = max(max_multi_over_pair, best_q - summ["eta_chi2"])

    # Z-channel factor-of-2 saturation & complementary BSC vs BEC limits
    z_ratios = []
    for eps in [0.5, 0.2, 0.05, 0.01, 1e-4]:
        K = np.array([[1.0, 0.0], [1.0 - eps, eps]])
        s = global_channel_summary(K)
        z_ratios.append({"eps": eps, "ratio": s["ratio_eta_over_LC"], "exact_2_minus_eps": 2.0 - eps})

    # Benchmark comparison table
    benchmarks = []
    for name, K in [
        ("BSC(0.45)", np.array([[0.55, 0.45], [0.45, 0.55]])),
        ("BSC(0.20)", np.array([[0.80, 0.20], [0.20, 0.80]])),
        ("BEC(0.80)", np.array([[0.20, 0.80, 0.0], [0.0, 0.80, 0.20]])),
        ("Z(0.05)", np.array([[1.0, 0.0], [0.95, 0.05]])),
        ("SC_4(0.30)", np.full((4, 4), 0.10) + np.diag([0.60] * 4)),
        ("W_8_cycle", np.array([[0.5 if (j == i or j == (i + 1) % 8) else 0.0 for j in range(8)] for i in range(8)])),
    ]:
        s = global_channel_summary(K)
        u = np.ones(K.shape[0]) / K.shape[0]
        dec = laplacian_decomposition(K, u)
        ev_G = np.sort(np.linalg.eigvalsh(dec["G"]))[::-1]
        ev_Lt = np.sort(np.linalg.eigvalsh(dec["L_BC_tilde"]))
        benchmarks.append(
            {
                "name": name,
                "eta_u": float(ev_G[1]),
                "one_minus_Ltilde_u": float(1.0 - ev_Lt[1]),
                "LC_max": s["LC_max"],
                "eta_global": s["eta_chi2"],
                "one_minus_BC2_max": s["one_minus_BC2_max"],
                "eta_TV": s["eta_TV"],
            }
        )

    return {
        "max_sandwich_viol": max_sandwich_viol,
        "max_multi_over_pair": max_multi_over_pair,
        "max_ratio_eta_lc": max_ratio_eta_lc,
        "max_ratio_bc2_lc": max_ratio_bc2_lc,
        "z_ratios": z_ratios,
        "benchmarks": benchmarks,
    }


def verify_theorem_5_1() -> dict:
    # 1. Exact BSC(p)^d Stirling-sech even & odd parity law
    bsc_rows = []
    for p in [0.10, 0.20, 0.30]:
        C = -log(2.0 * sqrt(p * (1.0 - p)))
        alpha = abs(log((1.0 - p) / p))
        s_even = sech_lattice_sum(alpha, 0)
        s_odd = sech_lattice_sum(alpha, 1)
        for d in [20, 21, 100, 101, 500, 501]:
            val = bsc_power_one_minus_eta(p, d)
            scaled = val * exp(d * C) * sqrt(pi * d / 2.0)
            target = s_even if d % 2 == 0 else s_odd
            rel_err = abs(scaled - target) / target
            bsc_rows.append(
                {
                    "p": p,
                    "d": d,
                    "parity": "even" if d % 2 == 0 else "odd",
                    "one_minus_eta": val,
                    "scaled": scaled,
                    "target_sech": target,
                    "rel_err": rel_err,
                    "eff_rate": -log(val) / d,
                    "C": C,
                }
            )

    # 2. Asymmetric 3x3 channel: exact Chernoff exponent & Chebyshev-tilted finite-d sandwich
    K_asym = np.array(
        [
            [0.65, 0.25, 0.10],
            [0.20, 0.55, 0.25],
            [0.10, 0.30, 0.60],
        ]
    )
    # Pairwise Chernoff & V_max
    C_max = 0.0
    best_pair = (0, 1)
    V_max = 0.0
    for i in range(3):
        for k in range(i + 1, 3):
            c_ik, t_ik = chernoff_information(K_asym[i], K_asym[k])
            if c_ik > C_max:
                C_max = c_ik
                best_pair = (i, k)
            V_max = max(V_max, float(np.max(np.abs(np.log(K_asym[i] / K_asym[k])) ** 2)))

    # Verify finite-d Chebyshev sandwich and convergence to C_max on K_asym^{otimes d} for d = 1..7 (via best pair exact tensor)
    p0, q0 = K_asym[best_pair[0]], K_asym[best_pair[1]]
    asym_rows = []
    pd, qd = p0.copy(), q0.copy()
    for d in range(1, 8):
        if d > 1:
            pd = np.kron(pd, p0)
            qd = np.kron(qd, q0)
        res = binary_eta_chi2_exact(pd, qd)
        one_m_eta = 1.0 - float(res["eta"])
        one_m_tv = 1.0 - total_variation(pd, qd)
        cheb_lb = 0.5 * exp(-d * C_max - sqrt(2.0 * d * V_max))
        chernoff_ub = exp(-d * C_max)
        assert cheb_lb <= one_m_tv + 1e-15
        assert one_m_tv <= one_m_eta + 1e-15
        assert one_m_eta <= chernoff_ub + 1e-15
        asym_rows.append(
            {
                "d": d,
                "cheb_lb": cheb_lb,
                "one_minus_tv": one_m_tv,
                "one_minus_eta": one_m_eta,
                "chernoff_ub": chernoff_ub,
                "rate_eta": -log(one_m_eta) / d,
                "C_max": C_max,
                "y_star": float(res["y_star"]),
            }
        )

    # 3. Verify dimension-free product-prior tensorization eta(q^d, K^d) == eta(q, K) for d=1,2,3
    q_u = np.array([0.2, 0.5, 0.3])
    eta_1 = float(np.sort(np.linalg.eigvalsh(forward_backward_gram(K_asym, q_u)))[::-1][1])
    K2 = np.kron(K_asym, K_asym)
    q2 = np.kron(q_u, q_u)
    eta_2 = float(np.sort(np.linalg.eigvalsh(forward_backward_gram(K2, q2)))[::-1][1])
    K3 = np.kron(K2, K_asym)
    q3 = np.kron(q2, q_u)
    eta_3 = float(np.sort(np.linalg.eigvalsh(forward_backward_gram(K3, q3)))[::-1][1])

    return {
        "bsc_rows": bsc_rows,
        "C_max_asym": C_max,
        "V_max_asym": V_max,
        "asym_rows": asym_rows,
        "prod_prior_err_d2": abs(eta_2 - eta_1),
        "prod_prior_err_d3": abs(eta_3 - eta_1),
    }


def main() -> None:
    results = {
        "theorem_2_1": verify_theorem_2_1(),
        "theorem_3_1": verify_theorem_3_1(),
        "theorem_4_1": verify_theorem_4_1(),
        "theorem_5_1": verify_theorem_5_1(),
    }
    out_path = ROOT / "verification_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    t2 = results["theorem_2_1"]
    t3 = results["theorem_3_1"]
    t4 = results["theorem_4_1"]
    t5 = results["theorem_5_1"]
    print(f"Thm 2.1 ({t2['n_checks']} checks): max_split_err={t2['max_split_err']:.3e}, max_weyl_viol={t2['max_weyl_viol']:.3e}, max_trace_viol={t2['max_trace_viol']:.3e}, fourier_min_margin={t2['fourier_min_margin']:.3e}")
    print(f"Thm 2.1 W_20 cycle: exact_gap={t2['cycle_rows'][-1]['exact_gap']:.8f}, tilde_L_gap={t2['cycle_rows'][-1]['tilde_L_gap']:.8f}, zero_vol_err={t2['cycle_rows'][-1]['zero_vol_err']:.3e}, improvement={t2['cycle_rows'][-1]['improvement_factor']:.1f}x")
    print(f"Thm 3.1 (200 checks): H_err={t3['max_post_H_err']:.3e}, Hp_err={t3['max_post_Hp_err']:.3e}, Hpp_err={t3['max_post_Hpp_err']:.3e}, var_id_err={t3['max_var_id_err']:.3e}")
    for row in t3["phase_table"]:
        print(f"  {row['name']:18s} | {row['phase']:18s} | y*={row['y_star']:.6f} | eta={row['eta_chi2']:.6f} | 1-BC^2={row['one_minus_BC2']:.6f} | gap={row['sat_gap']:.3e}")
    print(f"Thm 4.1 (150 channels): sandwich_viol={t4['max_sandwich_viol']:.3e}, multi_over_pair={t4['max_multi_over_pair']:.3e}, max(eta/LC)={t4['max_ratio_eta_lc']:.6f}, max((1-BC^2)/LC)={t4['max_ratio_bc2_lc']:.6f}")
    print(f"  Z_eps=1e-4 ratio={t4['z_ratios'][-1]['ratio']:.8f} vs 2-eps={t4['z_ratios'][-1]['exact_2_minus_eps']:.8f}")
    print(f"Thm 5.1: prod_prior_err_d2={t5['prod_prior_err_d2']:.3e}, prod_prior_err_d3={t5['prod_prior_err_d3']:.3e}, asym C_max={t5['C_max_asym']:.6f}")
    for row in t5["bsc_rows"]:
        if row["d"] in (500, 501):
            print(f"  BSC({row['p']:.2f}) d={row['d']} ({row['parity']}): scaled={row['scaled']:.6f} vs sech_sum={row['target_sech']:.6f} (rel_err={row['rel_err']:.3e})")
    print("Wrote", out_path)


if __name__ == "__main__":
    main()
