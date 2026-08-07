import numpy as np
import pytest
from src.benchmark import ModelParams, solve_benchmark, benchmark_terminal_payoff, V0_t, v0_t
from src.utils import crra_utility, crra_marginal

params = ModelParams()


def test_xi1_value():
    sol = solve_benchmark(params)
    assert abs(sol.xi_1 - 1.8194) < 1e-3, f'xi_1={sol.xi_1}'


def test_xi1_above_K():
    sol = solve_benchmark(params)
    assert sol.xi_1 > params.K


def test_budget_residual_near_zero():
    sol = solve_benchmark(params)
    assert abs(sol.budget_residual) < 1e-8


def test_lambda0_positive():
    sol = solve_benchmark(params)
    assert sol.lambda_0 > 0


def test_Z0_positive():
    sol = solve_benchmark(params)
    assert sol.Z_0 > 0


def test_default_prob_unit_interval():
    sol = solve_benchmark(params)
    assert 0.0 < sol.default_prob < 1.0


def test_terminal_payoff_non_negative():
    sol = solve_benchmark(params)
    Z_grid = np.linspace(0.01, 5.0, 500)
    V = benchmark_terminal_payoff(Z_grid, sol, params)
    assert np.all(V >= 0)


def test_terminal_payoff_binary_structure():
    sol = solve_benchmark(params)
    Z_grid = np.linspace(0.01, 5.0, 500)
    V = benchmark_terminal_payoff(Z_grid, sol, params)
    above = V[Z_grid > sol.Z_0 * 1.05]
    below = V[Z_grid < sol.Z_0 * 0.95]
    assert np.all(above == 0.0)
    assert np.all(below > 0.0)


def test_V0_t_finite():
    sol = solve_benchmark(params)
    Z_grid = np.linspace(0.05, 3.0, 100)
    V = V0_t(Z_grid, 0.5, sol, params)
    assert np.all(np.isfinite(V))


def test_v0_t_any_positive():
    sol = solve_benchmark(params)
    Z_grid = np.linspace(0.05, 2.0, 100)
    v = v0_t(Z_grid, 0.5, sol, params)
    assert np.any(v > 0)


def test_beta1_equals_uprime_at_tangency():
    sol = solve_benchmark(params)
    expected = crra_marginal(params.w + params.n * (sol.xi_1 - params.K), params.gamma)
    assert abs(sol.beta_1 - expected) < 1e-8


def test_tangency_equation():
    sol = solve_benchmark(params)
    lhs = crra_utility(params.w, params.gamma) + params.n * sol.beta_1 * sol.xi_1
    rhs = crra_utility(params.w + params.n * (sol.xi_1 - params.K), params.gamma)
    assert abs(lhs - rhs) < 1e-6
