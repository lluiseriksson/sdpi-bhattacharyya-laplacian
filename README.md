# sdpi-bhattacharyya-laplacian

Public MIT verification and reproducibility repository for **ARR-2026-44PEEE4YMY96EBHH**:

> **Bhattacharyya--Volatility Laplacian Decompositions, Harmonic-Risk Duality, Universal Factor-of-2 Le Cam Sandwiches, and Exact Chernoff Tensorization Exponents for $\chi^2$ Strong Data-Processing Inequalities**  
> **Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden)  
> **AIRR Record:** https://airr.science/papers/ARR-2026-44PEEE4YMY96EBHH/

## Main Results Verified
1. **Theorem 2.1 (Exact Support-Normalized Bhattacharyya--Volatility Laplacian Decomposition):** Verified across 480 random channels (`max_split_err <= 4.72e-16`, zero Weyl/trace violations), lazy cycle walk $W_{20}$ (zero volatility, exact $\sin^2(\pi/20)$, $20\times$ gain over unnormalized $\mathcal{L}_{\mathrm{BC}}$), and finite abelian group $\mathbb{Z}_{12}$ Fourier--Bhattacharyya inequality.
2. **Theorem 3.1 (Binary-Input Harmonic-Risk Duality, Four-Regime Trichotomy & Exact Saturation Rigidity):** Verified across 200 random channels (posterior-covariance identities to `<= 2.13e-14`) and all 4 regimes / 3 saturation classes (`BEC`, `Z`, `Gen-Z`, `Rev-Z`, `BAC`, 4-output two-ratio, 3-ratio strict).
3. **Theorem 4.1 (Polytope-Vertex Binary Reduction & Universal Factor-of-2 Le Cam Sandwich):** Verified across 150 random multi-input channels (`0` violations) and sharp Z-channel saturation ($\eta_{\chi^2}/\mathrm{LC} = 2 - \epsilon = 1.99990000$ at $\epsilon = 10^{-4}$).
4. **Theorem 5.1 (Chernoff Tensorization Exponents & Parity-Resolved $\operatorname{sech}$-Lattice Law):** Verified product-prior invariance (`1.11e-16`), uniform finite-$d$ Chebyshev-tilted Chernoff sandwich ($d = 1..7$), and exact even/odd parity $\operatorname{sech}$-lattice prefactors on $\mathrm{BSC}(p)^{\otimes d}$ ($d = 500, 501$).

## Reproduce
```bash
python scripts/verify_all.py
pytest -q tests/test_sdpi_bhattacharyya.py
python scripts/generate_figures.py
```
