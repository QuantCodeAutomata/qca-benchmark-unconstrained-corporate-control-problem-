import numpy as np
import pandas as pd
import pytest
from src.benchmark import ModelParams, solve_benchmark
from src.default_prob import benchmark_default_prob, var_default_prob, compute_default_table
from src.var_solver import VaRScenario, solve_var_scenario

params = ModelParams()
bench_sol = solve_benchmark(params)


def test_benchmark_default_prob_unit_interval():
    dp = benchmark_default_prob(bench_sol, params)
    assert 0.0 < dp < 1.0


def test_benchmark_default_prob_matches_solution():
    dp = benchmark_default_prob(bench_sol, params)
    assert abs(dp - bench_sol.default_prob) < 1e-8


def test_active_hard_cutoff_default_equals_alpha():
    for V_bar, alpha in [(0.9, 0.05), (1.3, 0.05)]:
        scen = VaRScenario(V_bar=V_bar, alpha=alpha)
        sol = solve_var_scenario(scen, params, bench_sol)
        if sol.var_active and sol.case not in ('h', 'c', 'f', 'i'):
            dp = var_default_prob(sol, params)
            assert abs(dp - alpha) < 1e-8


def test_inactive_default_equals_benchmark():
    dp_bench = benchmark_default_prob(bench_sol, params)
    scen = VaRScenario(V_bar=0.9, alpha=0.45)
    sol = solve_var_scenario(scen, params, bench_sol)
    if not sol.var_active:
        dp = var_default_prob(sol, params)
        assert abs(dp - dp_bench) < 1e-8


def test_compute_default_table_shape():
    V_bar_vals = np.array([0.9, 1.3, 1.9])
    alpha_vals = np.array([0.05, 0.2])
    df = compute_default_table(V_bar_vals, alpha_vals, params, bench_sol)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 6
    assert 'default_prob_var' in df.columns
    assert 'delta_default' in df.columns
