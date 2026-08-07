# Corporate Control Problems with CRRA Utility and VaR Constraints

A quantitative finance research codebase studying optimal portfolio and firm-value
problems in which a manager with **CRRA (constant relative risk aversion) utility**
controls a firm subject to a **Value-at-Risk (VaR) constraint** and continuous
private-benefit extraction.

## Overview

The model is set in continuous time on the horizon `[0, T]` with a complete
financial market driven by a single Brownian motion.  The pricing kernel
(state-price density) is

```
dZ/Z = -r dt - θ dW,    Z(0) = 1
```

so `ln Z(T) ~ N(-(r + ½θ²)T,  θ²T)`.

A manager holds a corporate project worth `V(t)`.  She extracts a continuous
private benefit at rate proportional to volatility, parameterised by `δ`.  At
maturity the firm pays a CRRA-optimal lump sum to outside shareholders (value
`V_0(T)`) if the firm survives (`Z(T) ≤ Z_0`), or defaults otherwise.

### Baseline parameters

| Symbol  | Value | Meaning                         |
|---------|-------|---------------------------------|
| T       | 1.0   | Horizon (years)                 |
| r       | 0.05  | Risk-free rate                  |
| θ       | 0.40  | Market price of risk            |
| V₀      | 1.0   | Initial firm value              |
| δ       | 0.10  | Extraction cost parameter       |
| K       | 1.0   | Outside option / strike         |
| n       | 0.05  | Extraction rate                 |
| w       | 0.02  | Minimum wage                    |
| γ       | 1.50  | Relative risk aversion          |

## Repository layout

```
project/
├── data/            # Raw and processed input data
├── src/
│   ├── __init__.py
│   ├── utils.py         # CRRA utility and auxiliary functions
│   ├── distributions.py # Pricing-kernel distribution helpers
│   └── benchmark.py     # Unconstrained benchmark solver
├── exp/             # Experiment scripts and notebooks
├── tests/           # pytest test suite
├── results/         # Generated figures and tables
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick start

```python
from src.benchmark import ModelParams, solve_benchmark

params = ModelParams()          # baseline parameters
sol    = solve_benchmark(params)

print(f"xi_1         = {sol.xi_1:.4f}")        # ≈ 1.8194
print(f"lambda_0     = {sol.lambda_0:.6f}")
print(f"Z_0          = {sol.Z_0:.6f}")
print(f"default prob = {sol.default_prob:.4%}")
print(f"budget resid = {sol.budget_residual:.2e}")
```

## Module descriptions

### `src/utils.py`
CRRA utility `U(x)`, marginal utility `U′(x)`, inverse marginal `I(y)`, and
the auxiliary function `h(t)` that arises from the quadratic extraction-cost
integral.

### `src/distributions.py`
Closed-form CDF / quantile / truncated-moment helpers for the lognormal
pricing kernel `Z(T)`.

### `src/benchmark.py`
Full solver for the unconstrained benchmark problem:
- `solve_xi1` — finds the global tangency point ξ₁ ≈ 1.8194
- `solve_benchmark` — returns the complete `BenchmarkSolution`
- `benchmark_terminal_payoff` — evaluates `V_0(T)` on a grid of `Z(T)` values
- `V0_t` / `v0_t` — closed-form interim firm value and its volatility
