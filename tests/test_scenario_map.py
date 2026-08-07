import numpy as np
import pandas as pd
import pytest
from src.benchmark import ModelParams, solve_benchmark
from src.scenario_map import build_scenario_grid, select_representative_cases, CASE_ORDER

params = ModelParams()
bench_sol = solve_benchmark(params)


def test_scenario_grid_dataframe():
    V_bar_vals = np.array([0.9, 1.3, 1.9])
    alpha_vals = np.array([0.05, 0.2])
    df = build_scenario_grid(params, bench_sol, V_bar_vals, alpha_vals)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 6


def test_scenario_grid_columns():
    V_bar_vals = np.array([0.9, 1.3, 1.9])
    alpha_vals = np.array([0.05, 0.2])
    df = build_scenario_grid(params, bench_sol, V_bar_vals, alpha_vals)
    for col in ['case', 'region', 'var_active', 'lambda_VaR', 'default_prob']:
        assert col in df.columns


def test_case_labels_valid():
    V_bar_vals = np.array([0.9, 1.3, 1.9])
    alpha_vals = np.array([0.05, 0.2])
    df = build_scenario_grid(params, bench_sol, V_bar_vals, alpha_vals)
    for case in df['case'].unique():
        assert case in CASE_ORDER or case == 'error'


def test_region_I_below_K():
    V_bar_vals = np.array([0.7, 0.9])
    alpha_vals = np.array([0.05])
    df = build_scenario_grid(params, bench_sol, V_bar_vals, alpha_vals)
    ri = df[df['region'] == 'I']
    assert np.all(ri['V_bar'] < params.K)


def test_region_III_above_xi1():
    V_bar_vals = np.array([2.0, 2.2])
    alpha_vals = np.array([0.01])
    df = build_scenario_grid(params, bench_sol, V_bar_vals, alpha_vals)
    riii = df[df['region'] == 'III']
    if len(riii) > 0:
        assert np.all(riii['V_bar'] >= bench_sol.xi_1 - 0.01)
