import matplotlib; matplotlib.use('Agg')

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.benchmark import ModelParams, BenchmarkSolution, solve_benchmark, benchmark_terminal_payoff
from src.var_solver import VaRScenario, VaRSolution, solve_var_scenario, var_terminal_payoff


def main():
    os.makedirs('results', exist_ok=True)

    params = ModelParams()

    print("Solving benchmark...")
    bench_sol = solve_benchmark(params)
    print(f"  xi_1 = {bench_sol.xi_1:.4f},  Z_0 = {bench_sol.Z_0:.4f}")

    # ------------------------------------------------------------------
    # Build regime table over V_bar x alpha grid
    # ------------------------------------------------------------------
    V_bar_list = [0.5, 0.9, 1.0, 1.3, 1.82, 1.9, 2.1]
    alpha_list  = [0.01, 0.05, 0.2, 0.3]

    print("\nBuilding regime table...")
    records = []
    for V_bar in V_bar_list:
        for alpha in alpha_list:
            scenario = VaRScenario(V_bar=V_bar, alpha=alpha)
            sol = solve_var_scenario(scenario, params, bench_sol)
            records.append({
                'V_bar':           V_bar,
                'alpha':           alpha,
                'region':          sol.region,
                'case':            sol.case,
                'var_active':      sol.var_active,
                'lambda_VaR':      sol.lambda_VaR,
                'default_prob':    sol.default_prob,
                'budget_residual': sol.budget_residual,
            })

    df = pd.DataFrame(records)
    print(df.to_string(index=False))
    df.to_csv('results/exp2_regime_table.csv', index=False)
    print("\nSaved results/exp2_regime_table.csv")

    # ------------------------------------------------------------------
    # Terminal payoff plots for three representative scenarios
    # ------------------------------------------------------------------
    Z_grid = np.linspace(0.01, 3.0, 300)
    V0_T   = benchmark_terminal_payoff(Z_grid, bench_sol, params)

    rep_scenarios = [
        ('I',   0.9,  0.05, 'results/exp2_payoff_region1.png'),
        ('II',  1.3,  0.05, 'results/exp2_payoff_region2.png'),
        ('III', 1.9,  0.01, 'results/exp2_payoff_region3.png'),
    ]

    for region_label, V_bar, alpha, outfile in rep_scenarios:
        print(f"\nPlotting Region {region_label}: V_bar={V_bar}, alpha={alpha}...")
        scenario = VaRScenario(V_bar=V_bar, alpha=alpha)
        sol = solve_var_scenario(scenario, params, bench_sol)

        V_VaR_T = var_terminal_payoff(Z_grid, sol, params)

        fig, ax = plt.subplots()
        ax.plot(Z_grid, V_VaR_T, color='steelblue', label=r'$V_{\mathrm{VaR}}(T)$')
        ax.plot(Z_grid, V0_T,    color='black', linestyle='--', label=r'$V_0(T)$')

        ax.axvline(sol.Z_VaR_1, color='darkorange', linestyle='-.',
                   linewidth=0.9, label=r'$Z_{\mathrm{VaR},1}$')
        ax.axvline(bench_sol.Z_0, color='red', linestyle='--',
                   linewidth=0.9, label=r'$Z_0$')
        if sol.Z_VaR_2 is not None:
            ax.axvline(sol.Z_VaR_2, color='green', linestyle=':',
                       linewidth=0.9, label=r'$Z_{\mathrm{VaR},2}$')

        ax.set_xlabel('Z(T)')
        ax.set_ylabel('Terminal Payoff')
        ax.set_title(
            f'Region {region_label}: $\\bar{{V}}$={V_bar}, '
            f'$\\alpha$={alpha}  [case {sol.case}]'
        )
        ax.legend()
        plt.tight_layout()
        plt.savefig(outfile, dpi=150)
        plt.close('all')
        print(f"  Saved {outfile}")


if __name__ == '__main__':
    main()
