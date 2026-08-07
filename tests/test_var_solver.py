import numpy as np
import pytest
from src.benchmark import ModelParams, solve_benchmark
from src.var_solver import VaRScenario, solve_var_scenario, var_terminal_payoff

params = ModelParams()
bench_sol = solve_benchmark(params)


def test_inactive_lambda_equals_benchmark():
    scen = VaRScenario(V_bar=0.9, alpha=0.45)
    sol = solve_var_scenario(scen, params, bench_sol)
    if not sol.var_active:
        assert abs(sol.lambda_VaR - bench_sol.lambda_0) < 1e-6


def test_active_lambda_exceeds_benchmark():
    for V_bar, alpha in [(0.9, 0.05), (1.3, 0.05), (1.9, 0.01)]:
        scen = VaRScenario(V_bar=V_bar, alpha=alpha)
        sol = solve_var_scenario(scen, params, bench_sol)
        if sol.var_active:
            assert sol.lambda_VaR >= bench_sol.lambda_0 - 1e-8, \
                f'V_bar={V_bar}, alpha={alpha}: lambda_VaR={sol.lambda_VaR} < lambda_0={bench_sol.lambda_0}'


def test_budget_residual_near_zero():
    for V_bar, alpha in [(0.9, 0.05), (1.3, 0.05), (1.9, 0.01)]:
        scen = VaRScenario(V_bar=V_bar, alpha=alpha)
        sol = solve_var_scenario(scen, params, bench_sol)
        assert abs(sol.budget_residual) < 1e-6


def test_region_I():
    sol = solve_var_scenario(VaRScenario(V_bar=0.9, alpha=0.05), params, bench_sol)
    assert sol.region == 'I'


def test_region_II():
    sol = solve_var_scenario(VaRScenario(V_bar=1.3, alpha=0.05), params, bench_sol)
    assert sol.region == 'II'


def test_region_III():
    sol = solve_var_scenario(VaRScenario(V_bar=2.0, alpha=0.01), params, bench_sol)
    assert sol.region == 'III'


def test_payoff_non_negative():
    Z_grid = np.linspace(0.01, 5.0, 200)
    for V_bar, alpha in [(0.9, 0.05), (1.3, 0.05), (1.9, 0.01)]:
        scen = VaRScenario(V_bar=V_bar, alpha=alpha)
        sol = solve_var_scenario(scen, params, bench_sol)
        V = var_terminal_payoff(Z_grid, sol, params)
        assert np.all(V >= 0)


def test_case_labels_valid():
    for V_bar, alpha in [(0.9, 0.05), (1.3, 0.05), (1.9, 0.01), (0.9, 0.45)]:
        scen = VaRScenario(V_bar=V_bar, alpha=alpha)
        sol = solve_var_scenario(scen, params, bench_sol)
        assert sol.case in list('abcdefghi'), f'Invalid case: {sol.case}'


def test_flat_segment_meets_Vbar():
    scen = VaRScenario(V_bar=1.3, alpha=0.05)
    sol = solve_var_scenario(scen, params, bench_sol)
    if sol.case == 'd' and sol.Z_VaR_2 is not None:
        Z_grid = np.linspace(0.01, 5.0, 2000)
        V = var_terminal_payoff(Z_grid, sol, params)
        mask = (Z_grid > sol.Z_VaR_2 * 1.01) & (Z_grid < sol.Z_VaR_1 * 0.99)
        flat = V[mask]
        if len(flat) > 0:
            assert np.all(flat >= 1.3 - 1e-8)
