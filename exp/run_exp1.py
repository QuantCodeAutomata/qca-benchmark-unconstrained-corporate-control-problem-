import matplotlib; matplotlib.use('Agg')

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.benchmark import ModelParams, BenchmarkSolution, solve_benchmark, benchmark_terminal_payoff, V0_t, v0_t
from src.utils import crra_utility, crra_inverse_marginal, h_func


def main():
    os.makedirs('results', exist_ok=True)

    params = ModelParams()
    w, n, K, gamma = params.w, params.n, params.K, params.gamma

    print("Solving benchmark problem...")
    bench_sol = solve_benchmark(params)

    print(f"  xi_1            = {bench_sol.xi_1:.6f}")
    print(f"  lambda_0        = {bench_sol.lambda_0:.6f}")
    print(f"  Z_0             = {bench_sol.Z_0:.6f}")
    print(f"  default_prob    = {bench_sol.default_prob:.6f}")
    print(f"  budget_residual = {bench_sol.budget_residual:.3e}")

    xi_1 = bench_sol.xi_1
    beta_1 = bench_sol.beta_1

    # ------------------------------------------------------------------
    # Plot 1: Utility envelope U_0 and U_1 over x in [0, 4]
    # ------------------------------------------------------------------
    print("Plotting utility envelope...")
    x_grid = np.linspace(0.0, 4.0, 400)

    U_0 = np.where(
        x_grid > K,
        crra_utility(w + n * (x_grid - K), gamma),
        crra_utility(w, gamma),
    )

    U_1 = np.where(
        x_grid >= xi_1,
        crra_utility(w + n * (x_grid - K), gamma),
        crra_utility(w, gamma) + n * beta_1 * x_grid,
    )

    fig, ax = plt.subplots()
    ax.plot(x_grid, U_0, label=r'$U_0(x)$')
    ax.plot(x_grid, U_1, label=r'$U_1(x)$', linestyle='--')
    ax.axvline(xi_1, color='gray', linestyle=':', linewidth=0.8, label=r'$\xi_1$')
    ax.axvline(K, color='lightgray', linestyle=':', linewidth=0.8, label='K')
    ax.set_xlabel('x')
    ax.set_ylabel('Utility')
    ax.set_title('Utility Envelope')
    ax.legend()
    plt.tight_layout()
    plt.savefig('results/exp1_utility_envelope.png', dpi=150)
    plt.close('all')
    print("  Saved results/exp1_utility_envelope.png")

    # ------------------------------------------------------------------
    # Plot 2: Terminal payoff V_0(T) vs Z(T)
    # ------------------------------------------------------------------
    print("Plotting terminal payoff...")
    Z_grid = np.linspace(0.01, 3.0, 300)
    V_T = benchmark_terminal_payoff(Z_grid, bench_sol, params)

    fig, ax = plt.subplots()
    ax.plot(Z_grid, V_T, label=r'$V_0(T)$')
    ax.axvline(bench_sol.Z_0, color='red', linestyle='--', linewidth=0.9, label=r'$Z_0$')
    ax.set_xlabel('Z(T)')
    ax.set_ylabel(r'$V_0(T)$')
    ax.set_title('Benchmark Terminal Payoff')
    ax.legend()
    plt.tight_layout()
    plt.savefig('results/exp1_terminal_payoff.png', dpi=150)
    plt.close('all')
    print("  Saved results/exp1_terminal_payoff.png")

    # ------------------------------------------------------------------
    # Plot 3: Interim firm value V_0(t=0.5) vs Z(t)
    # ------------------------------------------------------------------
    print("Plotting interim firm value...")
    V_mid = V0_t(Z_grid, 0.5, bench_sol, params)

    fig, ax = plt.subplots()
    ax.plot(Z_grid, V_mid, label=r'$V_0(t=0.5)$')
    ax.axvline(bench_sol.Z_0, color='red', linestyle='--', linewidth=0.9, label=r'$Z_0$')
    ax.set_xlabel('Z(t)')
    ax.set_ylabel(r'$V_0(t)$')
    ax.set_title('Benchmark Interim Firm Value at t=0.5')
    ax.legend()
    plt.tight_layout()
    plt.savefig('results/exp1_interim_value.png', dpi=150)
    plt.close('all')
    print("  Saved results/exp1_interim_value.png")

    # ------------------------------------------------------------------
    # Plot 4: Project volatility v_0(t=0.5) vs Z(t)
    # ------------------------------------------------------------------
    print("Plotting project volatility...")
    v_mid = v0_t(Z_grid, 0.5, bench_sol, params)

    fig, ax = plt.subplots()
    ax.plot(Z_grid, v_mid, label=r'$v_0(t=0.5)$')
    ax.axvline(bench_sol.Z_0, color='red', linestyle='--', linewidth=0.9, label=r'$Z_0$')
    ax.set_xlabel('Z(t)')
    ax.set_ylabel(r'$v_0(t)$')
    ax.set_title('Benchmark Project Volatility at t=0.5')
    ax.legend()
    plt.tight_layout()
    plt.savefig('results/exp1_project_volatility.png', dpi=150)
    plt.close('all')
    print("  Saved results/exp1_project_volatility.png")

    # ------------------------------------------------------------------
    # Summary CSV
    # ------------------------------------------------------------------
    print("Saving summary CSV...")
    summary = pd.DataFrame({
        'parameter': ['xi_1', 'lambda_0', 'Z_0', 'default_prob', 'budget_residual'],
        'value': [bench_sol.xi_1, bench_sol.lambda_0, bench_sol.Z_0,
                  bench_sol.default_prob, bench_sol.budget_residual],
    })
    summary.to_csv('results/exp1_summary.csv', index=False)
    print("  Saved results/exp1_summary.csv")
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
