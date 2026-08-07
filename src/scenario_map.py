"""
Scenario grid builder and regime map for the VaR-constrained problem.

Constructs a 2D grid over (V_bar, alpha) and classifies each scenario into
one of the nine cases from Proposition 3.3.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.benchmark import ModelParams, BenchmarkSolution, solve_benchmark
from src.var_solver import VaRScenario, VaRSolution, solve_var_scenario


# Case to integer mapping for colour-coded plots
CASE_ORDER = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i']
CASE_INT = {c: i for i, c in enumerate(CASE_ORDER)}


def build_scenario_grid(
    params: ModelParams,
    bench_sol: Optional[BenchmarkSolution] = None,
    V_bar_values: Optional[np.ndarray] = None,
    alpha_values: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Build a 2D grid of (V_bar, alpha) scenarios, classify each, and store results.

    For each grid point, solves the VaR problem and records:
    - case label (a-i)
    - region (I, II, III)
    - lambda_VaR
    - default probability
    - var_active bool
    - budget residual

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    bench_sol : BenchmarkSolution, optional
        Pre-computed benchmark; recomputed if None.
    V_bar_values : np.ndarray, optional
        Floor grid (default: linspace(0.5, 2.5, 41)).
    alpha_values : np.ndarray, optional
        Tail-prob grid (default: linspace(0.01, 0.49, 30)).

    Returns
    -------
    pd.DataFrame
        Columns: V_bar, alpha, case, region, var_active, lambda_VaR,
                 lambda_0, xi_1, default_prob, budget_residual, case_int.
    """
    if bench_sol is None:
        bench_sol = solve_benchmark(params)

    if V_bar_values is None:
        # Span below K, between K and xi_1, above xi_1
        xi_1 = bench_sol.xi_1
        V_bar_values = np.unique(np.concatenate([
            np.linspace(0.5, 0.99, 10),
            np.linspace(1.01, xi_1 * 0.98, 15),
            np.linspace(xi_1 * 1.02, 2.5, 15),
        ]))

    if alpha_values is None:
        alpha_values = np.linspace(0.01, 0.49, 30)

    records = []
    for V_bar in V_bar_values:
        for alpha in alpha_values:
            scenario = VaRScenario(V_bar=float(V_bar), alpha=float(alpha))
            try:
                sol = solve_var_scenario(scenario, params, bench_sol)
                records.append({
                    'V_bar': V_bar,
                    'alpha': alpha,
                    'case': sol.case,
                    'region': sol.region,
                    'var_active': sol.var_active,
                    'lambda_VaR': sol.lambda_VaR,
                    'lambda_0': sol.lambda_0,
                    'xi_1': sol.xi_1,
                    'default_prob': sol.default_prob,
                    'budget_residual': sol.budget_residual,
                    'case_int': CASE_INT.get(sol.case, -1),
                })
            except Exception as exc:
                records.append({
                    'V_bar': V_bar,
                    'alpha': alpha,
                    'case': 'error',
                    'region': '?',
                    'var_active': False,
                    'lambda_VaR': np.nan,
                    'lambda_0': bench_sol.lambda_0,
                    'xi_1': bench_sol.xi_1,
                    'default_prob': np.nan,
                    'budget_residual': np.nan,
                    'case_int': -1,
                })

    return pd.DataFrame(records)


def select_representative_cases(
    scenario_df: pd.DataFrame,
    bench_sol: BenchmarkSolution,
    boundary_tol: float = 0.03,
) -> Dict[str, Tuple[float, float]]:
    """
    Select one interior representative point from each active case.

    A point is "interior" if it is at least boundary_tol away from any
    neighbouring point with a different case label (in alpha dimension).

    Parameters
    ----------
    scenario_df : pd.DataFrame
        Output of build_scenario_grid.
    bench_sol : BenchmarkSolution
        Benchmark solution (used for filtering active cases).
    boundary_tol : float
        Minimum alpha distance from case boundary.

    Returns
    -------
    dict {case_label: (V_bar, alpha)}
        One representative interior scenario per active case.
    """
    active_cases = [c for c in CASE_ORDER if c not in ('c', 'f', 'i')]
    representatives: Dict[str, Tuple[float, float]] = {}

    for case in active_cases:
        subset = scenario_df[scenario_df['case'] == case].copy()
        if len(subset) == 0:
            continue

        # For each V_bar, find alpha values belonging to this case
        # and pick the median alpha as a robust interior point
        for V_bar in subset['V_bar'].unique():
            sub_v = subset[subset['V_bar'] == V_bar].sort_values('alpha')
            if len(sub_v) < 2:
                continue
            alphas = sub_v['alpha'].values
            mid_idx = len(alphas) // 2
            mid_alpha = alphas[mid_idx]
            # Check neighbours across all cases for this V_bar
            all_v = scenario_df[scenario_df['V_bar'] == V_bar].sort_values('alpha')
            alpha_all = all_v['alpha'].values
            case_all = all_v['case'].values
            idx = np.searchsorted(alpha_all, mid_alpha)
            idx = min(idx, len(alpha_all) - 1)
            # Check distance to case boundary
            if idx > 0 and case_all[idx - 1] != case:
                if mid_alpha - alpha_all[idx - 1] < boundary_tol:
                    continue
            if idx < len(case_all) - 1 and case_all[idx + 1] != case:
                if alpha_all[idx + 1] - mid_alpha < boundary_tol:
                    continue
            representatives[case] = (float(V_bar), float(mid_alpha))
            break

    return representatives
