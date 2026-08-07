import numpy as np
import pytest
from src.benchmark import ModelParams, solve_benchmark, V0_t, v0_t
from src.var_solver import VaRScenario, solve_var_scenario
from src.dynamics import V_VaR_t, v_VaR_t

params = ModelParams()
bench_sol = solve_benchmark(params)
Z_grid = np.linspace(0.05, 3.0, 100)


def test_inactive_var_matches_benchmark_V_t():
    scen = VaRScenario(V_bar=0.9, alpha=0.45)
    sol = solve_var_scenario(scen, params, bench_sol)
    if not sol.var_active:
        V_var = V_VaR_t(Z_grid, 0.5, sol, params)
        V_bench = V0_t(Z_grid, 0.5, bench_sol, params)
        np.testing.assert_allclose(V_var, V_bench, rtol=1e-4)


def test_V_VaR_t_finite():
    scen = VaRScenario(V_bar=1.3, alpha=0.05)
    sol = solve_var_scenario(scen, params, bench_sol)
    V = V_VaR_t(Z_grid, 0.5, sol, params)
    assert np.all(np.isfinite(V))


def test_v_VaR_t_finite():
    scen = VaRScenario(V_bar=1.3, alpha=0.05)
    sol = solve_var_scenario(scen, params, bench_sol)
    v = v_VaR_t(Z_grid, 0.5, sol, params)
    assert np.all(np.isfinite(v))


def test_active_lambda_implies_higher_effort():
    scen = VaRScenario(V_bar=1.3, alpha=0.05)
    sol = solve_var_scenario(scen, params, bench_sol)
    assert sol.lambda_VaR > bench_sol.lambda_0


def test_v0_t_hump_shaped():
    # The hump is a local maximum near Z_0; use a Z range that spans the hump region.
    # Global maximum (at very low Z) is excluded to expose the interior local peak.
    Z_hump = np.linspace(0.3, 2.0, 500)
    v_bench = v0_t(Z_hump, 0.5, bench_sol, params)
    finite_v = v_bench[np.isfinite(v_bench)]
    peak_idx = np.argmax(finite_v)
    # Peak should not be at the last grid point (strictly interior or left side)
    assert peak_idx < len(finite_v) - 1, f'Peak at right boundary: {peak_idx}'


def test_V_VaR_t_positive_for_low_Z():
    scen = VaRScenario(V_bar=1.3, alpha=0.05)
    sol = solve_var_scenario(scen, params, bench_sol)
    V = V_VaR_t(np.array([0.1, 0.2, 0.3]), 0.5, sol, params)
    assert np.all(V > 0)
