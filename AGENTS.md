# Repository Knowledge for OpenHands Agents

## Project Summary
Quantitative finance research codebase modelling **corporate control problems**
with CRRA (constant relative risk aversion) utility and Value-at-Risk (VaR)
constraints.  The manager controls a firm whose value depends on the lognormal
pricing kernel Z(T).

## Key Validated Numbers (baseline params)
| Quantity     | Value      | How obtained                        |
|--------------|------------|-------------------------------------|
| xi_1         | 1.819430   | `solve_xi1(ModelParams())`          |
| beta_1       | 66.421681  | U'(w + n*(xi_1-K)) at solution      |
| lambda_0     | 3.193676   | brentq on budget_residual_benchmark |
| Z_0          | 1.039894   | n * beta_1 / lambda_0               |
| default_prob | 33.622 %   | 1 - F_Z(Z_0, 0, T, r, theta)       |
| V_0(0,Z=1)  | 1.000000   | equals V0 = 1 (budget check)        |

## Directory Layout
```
src/utils.py         – CRRA U, U', I, h_func
src/distributions.py – z_mean, z_var, F_Z, F_Z_inv,
                        lognormal_trunc_expect, lognormal_trunc_prob
src/benchmark.py     – ModelParams, BenchmarkSolution, solve_xi1,
                        budget_residual_benchmark, solve_benchmark,
                        benchmark_terminal_payoff, V0_t, v0_t
src/var_solver.py    – VaRScenario, VaRSolution, solve_var_scenario,
                        var_terminal_payoff
src/dynamics.py      – V_VaR_t, v_VaR_t  (interim value / volatility)
src/default_prob.py  – compute_default_table, benchmark_default_prob,
                        var_default_prob
src/sensitivity.py   – sensitivity_delta, sensitivity_n, sensitivity_w,
                        summarize_sensitivity
src/scenario_map.py  – build_scenario_grid, select_representative_cases
data/                – raw inputs (.gitkeep placeholder)
exp/                 – six standalone experiment scripts (see below)
tests/               – pytest suite
results/             – generated outputs (PNGs + CSVs)
```

## Experiment Scripts (exp/)
All scripts use `matplotlib.use('Agg')` as first line and
`sys.path.insert(0, <project_root>)` so they run from any directory.
Entry point: `python exp/run_expN.py` from `/workspace/project`.

| Script        | Topic                        | Key outputs                                   |
|---------------|------------------------------|-----------------------------------------------|
| run_exp1.py   | Benchmark unconstrained      | utility_envelope, terminal_payoff, interim_value, project_volatility, summary.csv |
| run_exp2.py   | VaR nine-regime table        | regime_table.csv, payoff_region{1,2,3}.png    |
| run_exp3.py   | Dynamic policies             | interim_value, volatility, value_diff, vol_diff, summary.csv |
| run_exp4.py   | Default probability analysis | default_table.csv, default_vs_alpha/vbar, heatmaps |
| run_exp5.py   | Comparative statics          | {delta,n,w}_{terminal,interim,volatility}.png + summary CSVs |
| run_exp6.py   | Scenario map                 | regime_map.png, case payoffs, scenario_grid.csv, representative_cases.csv |

### Known edge cases in exp scripts
- **run_exp5.py**: `sensitivity_w` is called with `[1e-6, 0.02, 0.05, 0.08]`
  instead of `[0.0, ...]` because `crra_utility(0, gamma=1.5)` is undefined
  (0^−0.5 raises ZeroDivisionError in Python). `1e-6` is the near-zero approx.
- **run_exp6.py**: uses `matplotlib.colormaps['tab10'].resampled(n)` instead of
  the deprecated `plt.cm.get_cmap` (removed in matplotlib ≥ 3.7).

## Baseline ModelParams (dataclass defaults)
```
T=1.0, r=0.05, theta=0.4, V0=1.0, delta=0.1, K=1.0, n=0.05, w=0.02, gamma=1.5
```

## Mathematical Conventions
- Pricing kernel: dZ/Z = -r dt - θ dW, so ln Z(T) ~ N(-(r+½θ²)T, θ²T).
- CRRA: U(x) = x^(1-γ)/(1-γ),  U'(x) = x^(-γ),  I(y) = y^{-1/γ}.
- h_func: δ²/(θ²-2r) * [exp((θ²-2r)T) - exp((θ²-2r)t)]  (degenerate branch when θ²=2r).
- Z_0 = n*beta_1/lambda_0 is the bankruptcy threshold.
- Budget: E[Z(T)*V_0(T)] = V_0 + lambda_0*h(0).
- Tangency eqn: U(w) + n*U'(w+n*(x-K))*x = U(w+n*(x-K)).

## Truncated Lognormal Moment Formula (used in budget)
For Z ~ LogNormal(mu, sigma²) and k = 1-1/γ:
  E[Z^k * 1_{Z ≤ b}] = exp(k*mu + ½k²σ²) * Φ((ln b - mu - k*σ²)/σ)
The k=1 special case is wrapped in `lognormal_trunc_expect`.

## Interim Value / Volatility Formulas (V0_t, v0_t)
- d2 = [ln(Z_0/Z_t) + (r - ½θ²)τ] / (θ√τ),   d1 = d2 + θ√τ/γ
- Γ(t) = ((1-γ)/γ) * (r + θ²/(2γ)) * τ
- V_0(t) has three terms: bond-like discount, inverse-marginal expectation,
  and an extraction-cost Lagrangian correction.
- v_0(t) = -θ Z_t ∂V_0(t)/∂Z_t (derived analytically; sign: positive).
- Both functions guard τ → 0 with tau_safe = max(τ, 1e-10).

## Running Tests
```bash
cd /workspace/project
python -m pytest tests/ -v
```

## Important Notes
- Always run `sys.path.insert(0, '.')` or set PYTHONPATH when running scripts
  outside pytest so that `from src.xxx import ...` resolves correctly.
- `budget_residual_benchmark` is renamed from the original spec name
  `budget_integrand_benchmark` to be more descriptive; both names exist in docs.
- The brentq bracket for lambda_0 starts at [1e-8, 1.0] and doubles the upper
  bound until a sign change is found.
- scipy, numpy, and scipy.stats.norm are the only heavy dependencies.
