"""
Comparative statics: sensitivity of the model to delta, n, and w.

Each function varies one parameter at a time, re-solves the full model,
and returns arrays for terminal payoff, interim value, and project volatility.

Baseline parameters: T=1, r=0.05, theta=0.4, V0=1, delta=0.1, K=1, n=0.05,
                    w=0.02, gamma=1.5.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.benchmark import ModelParams, BenchmarkSolution, solve_benchmark
from src.benchmark import benchmark_terminal_payoff, V0_t, v0_t
from src.var_solver import VaRScenario, VaRSolution, solve_var_scenario, var_terminal_payoff
from src.dynamics import V_VaR_t, v_VaR_t


# Default Z-grid for all sensitivity plots
_DEFAULT_Z_GRID = np.linspace(0.01, 3.0, 300)


def _run_single(
    params: ModelParams,
    t_eval: float,
    Z_grid: np.ndarray,
    var_scenario: Optional[VaRScenario] = None,
) -> Dict:
    """
    Solve one parameter configuration and return policy arrays.

    Returns a dict with keys: params, bench_sol, var_sol (or None),
    V_T_bench, V_t_bench, v_t_bench, V_T_var, V_t_var, v_t_var.
    """
    bench_sol = solve_benchmark(params)

    V_T_bench = benchmark_terminal_payoff(Z_grid, bench_sol, params)
    V_t_bench = V0_t(Z_grid, t_eval, bench_sol, params)
    v_t_bench = v0_t(Z_grid, t_eval, bench_sol, params)

    result = {
        'params': params,
        'bench_sol': bench_sol,
        'xi_1': bench_sol.xi_1,
        'lambda_0': bench_sol.lambda_0,
        'Z_0': bench_sol.Z_0,
        'default_prob_bench': bench_sol.default_prob,
        'V_T_bench': V_T_bench,
        'V_t_bench': V_t_bench,
        'v_t_bench': v_t_bench,
        'var_sol': None,
        'V_T_var': None,
        'V_t_var': None,
        'v_t_var': None,
        'case': None,
        'lambda_VaR': None,
    }

    if var_scenario is not None:
        try:
            var_sol = solve_var_scenario(var_scenario, params, bench_sol)
            V_T_var = var_terminal_payoff(Z_grid, var_sol, params)
            V_t_var = V_VaR_t(Z_grid, t_eval, var_sol, params)
            v_t_var = v_VaR_t(Z_grid, t_eval, var_sol, params)
            result.update({
                'var_sol': var_sol,
                'V_T_var': V_T_var,
                'V_t_var': V_t_var,
                'v_t_var': v_t_var,
                'case': var_sol.case,
                'lambda_VaR': var_sol.lambda_VaR,
            })
        except Exception as exc:
            result['var_error'] = str(exc)

    return result


def sensitivity_delta(
    delta_values: List[float],
    params_base: ModelParams,
    t_eval: float = 0.5,
    Z_grid: Optional[np.ndarray] = None,
    var_scenario: Optional[VaRScenario] = None,
) -> List[Dict]:
    """
    Sensitivity analysis for manager productivity delta.

    For each delta, re-solves the complete model (xi_1, lambda_0, and
    optional lambda_VaR), and returns terminal payoff, interim value, and
    project volatility over the Z-grid.

    Parameters
    ----------
    delta_values : list of float
        Values of delta to sweep.
    params_base : ModelParams
        Baseline parameters (delta is overridden per sweep).
    t_eval : float
        Time at which to evaluate interim quantities (default 0.5).
    Z_grid : np.ndarray, optional
        State grid for evaluation.
    var_scenario : VaRScenario, optional
        If provided, also solve the VaR-constrained problem.

    Returns
    -------
    list of dict
        One dict per delta value with all policy arrays and scalar summaries.
    """
    if Z_grid is None:
        Z_grid = _DEFAULT_Z_GRID
    results = []
    for delta in delta_values:
        p = replace(params_base, delta=delta)
        r = _run_single(p, t_eval, Z_grid, var_scenario)
        r['sweep_param'] = 'delta'
        r['sweep_value'] = delta
        results.append(r)
    return results


def sensitivity_n(
    n_values: List[float],
    params_base: ModelParams,
    t_eval: float = 0.5,
    Z_grid: Optional[np.ndarray] = None,
    var_scenario: Optional[VaRScenario] = None,
) -> List[Dict]:
    """
    Sensitivity analysis for option incentive n.

    n enters the manager's payoff curvature, xi_1, the budget equation,
    and the VaR threshold formulas.  The full model is re-solved for each n.

    Parameters
    ----------
    n_values : list of float
    params_base : ModelParams
    t_eval : float
    Z_grid : np.ndarray, optional
    var_scenario : VaRScenario, optional

    Returns
    -------
    list of dict
    """
    if Z_grid is None:
        Z_grid = _DEFAULT_Z_GRID
    results = []
    for n in n_values:
        p = replace(params_base, n=n)
        r = _run_single(p, t_eval, Z_grid, var_scenario)
        r['sweep_param'] = 'n'
        r['sweep_value'] = n
        results.append(r)
    return results


def sensitivity_w(
    w_values: List[float],
    params_base: ModelParams,
    t_eval: float = 0.5,
    Z_grid: Optional[np.ndarray] = None,
    var_scenario: Optional[VaRScenario] = None,
) -> List[Dict]:
    """
    Sensitivity analysis for fixed salary w.

    w enters the manager's outside option level, which shifts xi_1 and the
    budget multiplier.  The full model is re-solved for each w.

    Parameters
    ----------
    w_values : list of float
    params_base : ModelParams
    t_eval : float
    Z_grid : np.ndarray, optional
    var_scenario : VaRScenario, optional

    Returns
    -------
    list of dict
    """
    if Z_grid is None:
        Z_grid = _DEFAULT_Z_GRID
    results = []
    for w in w_values:
        p = replace(params_base, w=w)
        r = _run_single(p, t_eval, Z_grid, var_scenario)
        r['sweep_param'] = 'w'
        r['sweep_value'] = w
        results.append(r)
    return results


def summarize_sensitivity(results: List[Dict]) -> pd.DataFrame:
    """
    Build a summary DataFrame from a sensitivity sweep result list.

    Parameters
    ----------
    results : list of dict
        Output of sensitivity_delta, sensitivity_n, or sensitivity_w.

    Returns
    -------
    pd.DataFrame
        Columns: sweep_param, sweep_value, xi_1, lambda_0, Z_0,
                 default_prob_bench, case, lambda_VaR.
    """
    rows = []
    for r in results:
        row = {
            'sweep_param': r.get('sweep_param'),
            'sweep_value': r.get('sweep_value'),
            'xi_1': r.get('xi_1'),
            'lambda_0': r.get('lambda_0'),
            'Z_0': r.get('Z_0'),
            'default_prob_bench': r.get('default_prob_bench'),
            'case': r.get('case'),
            'lambda_VaR': r.get('lambda_VaR'),
        }
        rows.append(row)
    return pd.DataFrame(rows)
