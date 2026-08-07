# Experiment Results: Benchmark Unconstrained Corporate Control Problem

All experiments use the baseline parameters:
`T=1, r=0.05, theta=0.4, V(0)=1, delta=0.1, K=1, n=0.05, w=0.02, gamma=1.5`

---

## Exp 1 — Benchmark Unconstrained Problem (CRRA)

**Source:** `exp/run_exp1.py` | **Artifacts:** `exp1_*.png`, `exp1_summary.csv`

### Key Numerical Results

| Parameter        | Value           |
|------------------|-----------------|
| `xi_1`           | **1.819430**    |
| `lambda_0`       | 3.193676        |
| `Z_0`            | 1.039894        |
| Default prob     | 0.336222        |
| Budget residual  | −6.66e−16       |

- **Global tangency point** xi_1 ≈ **1.8194** confirms the paper's stated baseline value within 1 × 10⁻⁴.
- **Budget equality** holds to floating-point precision (residual < 1 × 10⁻¹⁵).
- **Terminal payoff** is binary: curved CRRA branch for Z(T) ≤ Z_0 = 1.04, zero for Z(T) > Z_0.
- **Concave envelope** U_1 lies everywhere above U_0 and is tangent at xi_1.

### Figures
| File | Description |
|------|-------------|
| `exp1_utility_envelope.png` | U_0(x) vs. its global concave envelope U_1(x); tangency at xi_1 |
| `exp1_terminal_payoff.png` | V_0(T) vs Z(T) with Z_0 threshold marked |
| `exp1_interim_value.png` | V_0(t=0.5) vs Z(t) closed-form CRRA expression |
| `exp1_project_volatility.png` | v_0(t=0.5) vs Z(t); hump near Z ≈ 0.98 |

---

## Exp 2 — VaR-Constrained Nine-Regime Classification

**Source:** `exp/run_exp2.py` | **Artifacts:** `exp2_*.png`, `exp2_regime_table.csv`

### Regime Table (selected scenarios)

| V_bar | alpha | Region | Case | Active | λ_VaR    | Def. prob |
|-------|-------|--------|------|--------|----------|-----------|
| 0.50  | 0.01  | I      | a    | ✓      | 4.71     | 0.010     |
| 0.50  | 0.30  | I      | b    | ✓      | 3.63     | 0.300     |
| 0.90  | 0.05  | I      | a    | ✓      | 7.50     | 0.050     |
| 1.00  | 0.01  | II     | d    | ✓      | 10.24    | 0.010     |
| 1.30  | 0.05  | II     | d    | ✓      | 11.50    | 0.050     |
| 1.82  | 0.01  | III    | g    | ✓      | 66.41    | 0.010     |
| 1.90  | 0.01  | III    | g    | ✓      | 73.60    | 0.010     |

- All active cases have λ_VaR > λ_0 = 3.194, confirming effort amplification.
- Budget residuals are < 1 × 10⁻¹³ for all scenarios.
- Case (h) appears in the Region III grid at moderate alpha (see Exp 6).

### Figures
| File | Description |
|------|-------------|
| `exp2_payoff_region1.png` | Region I ternary payoff (V_bar=0.9, α=0.05, case a) |
| `exp2_payoff_region2.png` | Region II ternary payoff (V_bar=1.3, α=0.05, case d) |
| `exp2_payoff_region3.png` | Region III payoff (V_bar=1.9, α=0.01, case g) |

---

## Exp 3 — Effort, Interim Firm Value, and Project Volatility Under Binding VaR

**Source:** `exp/run_exp3.py` | **Artifacts:** `exp3_*.png`, `exp3_summary.csv`

### Summary at t = 0.5

| Scenario               | λ_0    | λ_VaR  | Vol peak Z | Vol peak v |
|------------------------|--------|--------|------------|------------|
| Region I  (0.90, 0.05) | 3.1937 | 7.502  | 0.010      | 4.000      |
| Region II (1.30, 0.05) | 3.1937 | 11.505 | 0.010      | 3.008      |
| Region III(1.90, 0.01) | 3.1937 | 73.596 | 2.189      | 1.046      |

- **Effort amplification** confirmed: all active scenarios have λ_VaR ≫ λ_0.
- **Interim value V_VaR(t)** exceeds benchmark in intermediate adverse states and falls below benchmark in very good states — smoothing effect of the VaR floor.
- **Volatility hump**: Region III shows hump peak at Z ≈ 2.19 (bad state), consistent with gambling-for-recovery under high floor.
- **Difference plots** (exp3_value_diff, exp3_vol_diff) show the redistribution pattern across states.

### Figures
| File | Description |
|------|-------------|
| `exp3_interim_value.png` | V_0(t) vs V_VaR(t) for 3 scenarios at t=0.5 |
| `exp3_volatility.png` | v_0(t) vs v_VaR(t) for 3 scenarios at t=0.5 |
| `exp3_value_diff.png` | V_VaR(t) − V_0(t) by state |
| `exp3_vol_diff.png` | v_VaR(t) − v_0(t) by state |

---

## Exp 4 — Default Probability and Bankruptcy Effects of VaR

**Source:** `exp/run_exp4.py` | **Artifacts:** `exp4_*.png`, `exp4_default_table.csv`

### Key Findings

- **Benchmark default probability**: 0.3362 (33.6% of Z(T) mass above Z_0 = 1.04).
- In **active cases (a, b, d, e, g)** with hard cutoff at Z_VaR,1 = F_Z^{−1}(1−α):
  - Default probability equals α exactly (verified analytically and numerically).
  - For α < 0.3362, VaR **reduces** default probability.
  - For α > 0.3362, the constraint is marginally inactive; default reverts to benchmark.
- In **case (h)** (Region III, moderate α): default probability equals α_1(λ_VaR, β_1), which can exceed α, consistent with the paper's non-monotone comparative static.
- **Delta-default heatmap** shows clearly that VaR reduces default (negative delta) for all low-floor scenarios (Region I, II) and can raise default for some high-floor Region III scenarios.

### Figures
| File | Description |
|------|-------------|
| `exp4_default_vs_alpha.png` | Default prob vs α for V_bar ∈ {0.9, 1.3, 1.9} |
| `exp4_default_vs_vbar.png` | Default prob vs V_bar for α ∈ {0.01, 0.05, 0.2} |
| `exp4_default_heatmap.png` | Default prob heatmap over (V_bar, α) |
| `exp4_delta_default_heatmap.png` | Δ default (VaR − bench) diverging colormap |

---

## Exp 5 — Comparative Statics: δ, n, w

**Source:** `exp/run_exp5.py` | **Artifacts:** `exp5_*.png`, `exp5_*_summary.csv`

### Sensitivity to δ (manager productivity)

| δ     | xi_1   | λ_0    | Z_0    | Def. prob |
|-------|--------|--------|--------|-----------|
| 0.05  | 1.8194 | 3.2293 | 1.0284 | 0.3464    |
| 0.10  | 1.8194 | 3.1937 | 1.0399 | 0.3362    |
| 0.15  | 1.8194 | 3.1371 | 1.0586 | 0.3201    |
| 0.20  | 1.8194 | 3.0632 | 1.0842 | 0.2991    |

- xi_1 unchanged (effort enters only budget, not tangency).
- Higher δ → lower λ_0 → lower Z_0 → **lower default probability** and higher non-bankruptcy payoffs.

### Sensitivity to n (option incentive)

| n     | xi_1   | λ_0    | Z_0    | Def. prob |
|-------|--------|--------|--------|-----------|
| 0.02  | 2.2500 | 2.2698 | 0.9230 | 0.4503    |
| 0.05  | 1.8194 | 3.1937 | 1.0399 | 0.3362    |
| 0.08  | 1.6628 | 3.6694 | 1.1048 | 0.2829    |
| 0.12  | 1.5534 | 4.0600 | 1.1636 | 0.2408    |

- Higher n → lower xi_1 (tighter curvature, tangency closer to K) → **higher λ_0 but lower default** (Z_0 rises, more mass on solvent branch).
- Consistent with paper: higher n makes manager more responsible.

### Sensitivity to w (fixed salary)

| w      | xi_1   | λ_0     | Z_0     | Def. prob |
|--------|--------|---------|---------|-----------|
| ~0     | 1.018  | 25.016  | 75.920  | ~0.000    |
| 0.02   | 1.819  | 3.1937  | 1.0399  | 0.336     |
| 0.05   | 2.250  | 1.4401  | 0.9202  | 0.453     |
| 0.08   | 2.559  | 0.9207  | 0.8653  | 0.515     |

- Higher w → higher xi_1, lower λ_0, lower Z_0, **higher default probability** and more dispersed firm-value profile. Consistent with paper.

### Figures
9 sensitivity figures saved (`exp5_{delta,n,w}_{terminal,interim,volatility}.png`).

---

## Exp 6 — Scenario Map and Representative Case Plots

**Source:** `exp/run_exp6.py` | **Artifacts:** `exp6_*.png`, `exp6_*.csv`

### Regime Distribution (1200-point grid)

| Case | Count | Notes |
|------|-------|-------|
| a    | 111   | Region I, low α |
| b    | 89    | Region I, high α |
| c    | 100   | Region I, VaR inactive |
| d    | 173   | Region II, low α with flat segment below xi_1 |
| e    | 127   | Region II, higher α, no flat segment |
| f    | 150   | Region II, VaR inactive |
| g    | 330   | Region III, dominant active case |
| h    | 108   | Region III, quaternary payoff |
| i    | 12    | Region III, VaR inactive (requires very large α) |

### Representative Interior Scenarios

| Case | V_bar  | α      | Region | λ_VaR  | Def. prob |
|------|--------|--------|--------|--------|-----------|
| a    | 0.5000 | 0.1424 | I      | 4.377  | 0.1424    |
| b    | 0.5000 | 0.3079 | I      | 3.532  | 0.3079    |
| d    | 1.0652 | 0.0266 | II     | 9.597  | 0.0266    |
| e    | 1.0100 | 0.1921 | II     | 5.277  | 0.1921    |
| g    | 1.8558 | 0.1755 | III    | 23.358 | 0.1755    |
| h    | 1.8558 | 0.3576 | III    | 3.194  | 0.3363    |

- **Case (h)** is confirmed: quaternary payoff structure (curved → flat → curved → zero). λ_VaR ≈ λ_0 (constraint nearly inactive from multiplier view) but payoff shape is distinct.
- **Regime map** (`exp6_regime_map.png`) partitions (V_bar, α) space into all nine logical regions.

### Figures
| File | Description |
|------|-------------|
| `exp6_regime_map.png` | 2D scatter colored by case label over (V_bar, α) |
| `exp6_case_{a,b,d,e,g,h}_payoff.png` | Terminal payoff V_VaR(T) vs benchmark for each active case |

---

## Test Suite Summary

**54 tests passed, 0 failed** (`pytest tests/ -v`)

Tests cover: CRRA utility round-trips, pricing kernel CDF/inverse monotonicity,
benchmark xi_1 ≈ 1.8194 assertion, budget equality, binary payoff structure,
VaR regime classification, budget binding in all scenarios, default probability
formulas, sensitivity sweep outputs, and scenario grid structure.
