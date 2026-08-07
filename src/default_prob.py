"""
Default (bankruptcy) probability analysis for benchmark and VaR-constrained problems.

Default occurs when V(T) = 0.  The exact threshold depends on the active case.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.distributions import F_Z
from src.benchmark import ModelParams, BenchmarkSolution, solve_benchmark
from src.var_solver import VaRScenario, VaRSolution, solve_var_scenario


@dataclass
class DefaultResult:
    """Default probability results for one scenario."""
    V_bar: float
    alpha: float
    case: str
    region: str
    var_active: bool
    default_prob_var: float     # under VaR constraint
    default_prob_bench: float   # benchmark reference
    delta_default: float        # VaR - benchmark (negative means lower default)


def benchmark_default_prob(bench_sol: BenchmarkSolution, params: ModelParams) -> float:
    """
    Benchmark default probability P(V_0(T) = 0) = P(Z(T) > Z_0).

    Parameters
    ----------
    bench_sol : BenchmarkSolution
    params : ModelParams

    Returns
    -------
    float
        Default probability in [0, 1].
    """
    return 1.0 - F_Z(bench_sol.Z_0, 0.0, params.T, params.r, params.theta)


def var_default_prob(sol: VaRSolution, params: ModelParams) -> float:
    """
    Default probability under the VaR-constrained solution.

    Case-specific formulas:
    - Inactive (c, f, i)  : benchmark P(Z > Z_0)
    - Active (a, b, d, e, g): P(Z > Z_VaR_1) = alpha  [hard cutoff at Z_1]
    - Case (h)            : P(Z > Z_VaR_beta1) = 1 - F_Z(Z_VaR_beta1)

    Parameters
    ----------
    sol : VaRSolution
        Solved VaR solution.
    params : ModelParams

    Returns
    -------
    float
        Default probability.
    """
    if sol.case in ('c', 'f', 'i'):
        Z0 = params.n * sol.beta_1 / sol.lambda_0
        return 1.0 - F_Z(Z0, 0.0, params.T, params.r, params.theta)
    elif sol.case == 'h':
        Zb1 = sol.Z_VaR_beta1
        return 1.0 - F_Z(Zb1, 0.0, params.T, params.r, params.theta)
    else:
        # Cases a, b, d, e, g: default region starts at Z_1
        return sol.alpha


def compute_default_table(
    V_bar_values: np.ndarray,
    alpha_values: np.ndarray,
    params: ModelParams,
    bench_sol: Optional[BenchmarkSolution] = None,
) -> pd.DataFrame:
    """
    Compute default probabilities for a grid of (V_bar, alpha) scenarios.

    Parameters
    ----------
    V_bar_values : np.ndarray
        Grid of VaR floor values.
    alpha_values : np.ndarray
        Grid of tail probabilities.
    params : ModelParams
    bench_sol : BenchmarkSolution, optional
        Pre-computed benchmark; recomputed if None.

    Returns
    -------
    pd.DataFrame
        One row per scenario with columns:
        V_bar, alpha, case, region, var_active,
        default_prob_var, default_prob_bench, delta_default.
    """
    if bench_sol is None:
        bench_sol = solve_benchmark(params)

    dp_bench = benchmark_default_prob(bench_sol, params)
    records = []
    for V_bar in V_bar_values:
        for alpha in alpha_values:
            scenario = VaRScenario(V_bar=V_bar, alpha=alpha)
            try:
                sol = solve_var_scenario(scenario, params, bench_sol)
                dp_var = var_default_prob(sol, params)
                records.append(DefaultResult(
                    V_bar=V_bar,
                    alpha=alpha,
                    case=sol.case,
                    region=sol.region,
                    var_active=sol.var_active,
                    default_prob_var=dp_var,
                    default_prob_bench=dp_bench,
                    delta_default=dp_var - dp_bench,
                ))
            except Exception:
                records.append(DefaultResult(
                    V_bar=V_bar,
                    alpha=alpha,
                    case='error',
                    region='?',
                    var_active=False,
                    default_prob_var=np.nan,
                    default_prob_bench=dp_bench,
                    delta_default=np.nan,
                ))

    return pd.DataFrame([vars(r) for r in records])
