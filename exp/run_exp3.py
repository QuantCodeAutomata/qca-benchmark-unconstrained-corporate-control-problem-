import matplotlib; matplotlib.use('Agg')

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.benchmark import ModelParams, BenchmarkSolution, solve_benchmark
from src.benchmark import V0_t, v0_t
from src.var_solver import VaRScenario, VaRSolution, solve_var_scenario
from src.dynamics import V_VaR_t, v_VaR_t


def main():
    os.makedirs('results', exist_ok=True)

    params = ModelParams()
    t_eval = 0.5
    Z_grid = np.linspace(0.01, 3.0, 200)

    print("Solving benchmark...")
    bench_sol = solve_benchmark(params)
    print(f"  lambda_0 = {bench_sol.lambda_0:.6f}")

    # Three VaR scenarios
    scenario_specs = [
        (0.9,  0.05),
        (1.3,  0.05),
        (1.9,  0.01),
    ]
    scenario_labels = [
        'Region I (V=0.90, α=0.05)',
        'Region II (V=1.30, α=0.05)',
        'Region III (V=1.90, α=0.01)',
    ]
    colors = ['steelblue', 'darkorange', 'green']

    print("\nSolving VaR scenarios...")
    var_sols = []
    for (V_bar, alpha), label in zip(scenario_specs, scenario_labels):
        sol = solve_var_scenario(VaRScenario(V_bar=V_bar, alpha=alpha), params, bench_sol)
        var_sols.append(sol)
        print(f"  {label}: lambda_VaR={sol.lambda_VaR:.6f}  "
              f"(lambda_0={sol.lambda_0:.6f}, case={sol.case})")

    # Compute benchmark dynamics
    V0_vals = V0_t(Z_grid, t_eval, bench_sol, params)
    v0_vals = v0_t(Z_grid, t_eval, bench_sol, params)

    # Compute VaR dynamics
    V_var_list = [V_VaR_t(Z_grid, t_eval, sol, params) for sol in var_sols]
    v_var_list = [v_VaR_t(Z_grid, t_eval, sol, params) for sol in var_sols]

    # ------------------------------------------------------------------
    # Figure (a): Interim firm value
    # ------------------------------------------------------------------
    print("\nPlotting interim firm value...")
    fig, ax = plt.subplots()
    ax.plot(Z_grid, V0_vals, color='black', linestyle='--', linewidth=1.2,
            label='Benchmark $V_0(t)$')
    for sol, V_var, label, color in zip(var_sols, V_var_list, scenario_labels, colors):
        ax.plot(Z_grid, V_var, color=color, label=f'$V_{{\\mathrm{{VaR}}}}(t)$ — {label}')
    ax.set_xlabel('Z(t)')
    ax.set_ylabel('Firm Value')
    ax.set_title('Interim Firm Value at t=0.5')
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig('results/exp3_interim_value.png', dpi=150)
    plt.close('all')
    print("  Saved results/exp3_interim_value.png")

    # ------------------------------------------------------------------
    # Figure (b): Project volatility
    # ------------------------------------------------------------------
    print("Plotting project volatility...")
    fig, ax = plt.subplots()
    ax.plot(Z_grid, v0_vals, color='black', linestyle='--', linewidth=1.2,
            label='Benchmark $v_0(t)$')
    for sol, v_var, label, color in zip(var_sols, v_var_list, scenario_labels, colors):
        ax.plot(Z_grid, v_var, color=color, label=f'$v_{{\\mathrm{{VaR}}}}(t)$ — {label}')
    ax.set_xlabel('Z(t)')
    ax.set_ylabel('Volatility')
    ax.set_title('Project Volatility at t=0.5')
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig('results/exp3_volatility.png', dpi=150)
    plt.close('all')
    print("  Saved results/exp3_volatility.png")

    # ------------------------------------------------------------------
    # Figure (c): Value difference V_VaR(t) - V_0(t)
    # ------------------------------------------------------------------
    print("Plotting value difference...")
    fig, ax = plt.subplots()
    for sol, V_var, label, color in zip(var_sols, V_var_list, scenario_labels, colors):
        ax.plot(Z_grid, V_var - V0_vals, color=color, label=label)
    ax.axhline(0.0, color='black', linestyle='--', linewidth=0.8)
    ax.set_xlabel('Z(t)')
    ax.set_ylabel(r'$V_{\mathrm{VaR}}(t) - V_0(t)$')
    ax.set_title('Value Difference at t=0.5')
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig('results/exp3_value_diff.png', dpi=150)
    plt.close('all')
    print("  Saved results/exp3_value_diff.png")

    # ------------------------------------------------------------------
    # Figure (d): Volatility difference v_VaR(t) - v_0(t)
    # ------------------------------------------------------------------
    print("Plotting volatility difference...")
    fig, ax = plt.subplots()
    for sol, v_var, label, color in zip(var_sols, v_var_list, scenario_labels, colors):
        ax.plot(Z_grid, v_var - v0_vals, color=color, label=label)
    ax.axhline(0.0, color='black', linestyle='--', linewidth=0.8)
    ax.set_xlabel('Z(t)')
    ax.set_ylabel(r'$v_{\mathrm{VaR}}(t) - v_0(t)$')
    ax.set_title('Volatility Difference at t=0.5')
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig('results/exp3_vol_diff.png', dpi=150)
    plt.close('all')
    print("  Saved results/exp3_vol_diff.png")

    # ------------------------------------------------------------------
    # Peak volatility locations and summary CSV
    # ------------------------------------------------------------------
    print("\nPeak volatility analysis:")
    summary_rows = []
    for sol, v_var, (V_bar, alpha), label in zip(
            var_sols, v_var_list, scenario_specs, scenario_labels):
        peak_idx = np.argmax(v_var)
        peak_Z   = float(Z_grid[peak_idx])
        peak_v   = float(v_var[peak_idx])
        print(f"  {label}: peak v_VaR at Z={peak_Z:.4f}, v={peak_v:.4f}")
        summary_rows.append({
            'scenario':   label,
            'lambda_0':   sol.lambda_0,
            'lambda_VaR': sol.lambda_VaR,
            'vol_peak_Z': peak_Z,
            'vol_peak_v': peak_v,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv('results/exp3_summary.csv', index=False)
    print("\nSaved results/exp3_summary.csv")
    print(summary_df.to_string(index=False))


if __name__ == '__main__':
    main()
