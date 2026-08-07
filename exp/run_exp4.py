import matplotlib; matplotlib.use('Agg')

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.benchmark import ModelParams, BenchmarkSolution, solve_benchmark
from src.default_prob import compute_default_table, benchmark_default_prob, var_default_prob


def main():
    os.makedirs('results', exist_ok=True)

    params = ModelParams()

    print("Solving benchmark...")
    bench_sol = solve_benchmark(params)
    dp_bench = benchmark_default_prob(bench_sol, params)
    print(f"  Benchmark default probability: {dp_bench:.6f}")

    V_bar_grid = np.linspace(0.5, 2.5, 25)
    alpha_grid = np.array([0.01, 0.05, 0.1, 0.2, 0.3])

    print(f"\nComputing default table ({len(V_bar_grid)} x {len(alpha_grid)} scenarios)...")
    df = compute_default_table(V_bar_grid, alpha_grid, params, bench_sol)
    print(df.to_string(index=False))
    df.to_csv('results/exp4_default_table.csv', index=False)
    print("\nSaved results/exp4_default_table.csv")

    # ------------------------------------------------------------------
    # Plot 1: default_prob_var vs alpha for selected V_bar values
    # ------------------------------------------------------------------
    print("\nPlotting default prob vs alpha...")
    highlight_vbars = [0.9, 1.3, 1.9]
    fig, ax = plt.subplots()
    for V_bar in highlight_vbars:
        sub = df[np.isclose(df['V_bar'], V_bar, atol=0.06)].sort_values('alpha')
        if sub.empty:
            # pick closest
            idx = np.argmin(np.abs(V_bar_grid - V_bar))
            sub = df[np.isclose(df['V_bar'], V_bar_grid[idx])].sort_values('alpha')
        ax.plot(sub['alpha'], sub['default_prob_var'], marker='o', label=f'$\\bar{{V}}$={V_bar}')
    ax.axhline(dp_bench, color='black', linestyle='--', linewidth=0.9,
               label='Benchmark')
    ax.set_xlabel(r'$\alpha$')
    ax.set_ylabel('Default Probability')
    ax.set_title('Default Probability vs Alpha')
    ax.legend()
    plt.tight_layout()
    plt.savefig('results/exp4_default_vs_alpha.png', dpi=150)
    plt.close('all')
    print("  Saved results/exp4_default_vs_alpha.png")

    # ------------------------------------------------------------------
    # Plot 2: default_prob_var vs V_bar for selected alpha values
    # ------------------------------------------------------------------
    print("Plotting default prob vs V_bar...")
    highlight_alphas = [0.01, 0.05, 0.2]
    fig, ax = plt.subplots()
    for alpha in highlight_alphas:
        sub = df[np.isclose(df['alpha'], alpha)].sort_values('V_bar')
        ax.plot(sub['V_bar'], sub['default_prob_var'], marker='o', label=f'$\\alpha$={alpha}')
    ax.axhline(dp_bench, color='black', linestyle='--', linewidth=0.9,
               label='Benchmark')
    ax.set_xlabel(r'$\bar{V}$')
    ax.set_ylabel('Default Probability')
    ax.set_title('Default Probability vs VaR Floor')
    ax.legend()
    plt.tight_layout()
    plt.savefig('results/exp4_default_vs_vbar.png', dpi=150)
    plt.close('all')
    print("  Saved results/exp4_default_vs_vbar.png")

    # ------------------------------------------------------------------
    # Plot 3: Heatmap of default_prob_var over (V_bar, alpha)
    # ------------------------------------------------------------------
    print("Plotting default probability heatmap...")
    pivot = df.pivot(index='V_bar', columns='alpha', values='default_prob_var')
    Vb = pivot.index.values
    al = pivot.columns.values
    Z_mat = pivot.values

    fig, ax = plt.subplots()
    pcm = ax.pcolormesh(al, Vb, Z_mat, cmap='viridis', shading='auto')
    fig.colorbar(pcm, ax=ax, label='Default Probability')
    ax.set_xlabel(r'$\alpha$')
    ax.set_ylabel(r'$\bar{V}$')
    ax.set_title('Default Probability Heatmap (VaR)')
    plt.tight_layout()
    plt.savefig('results/exp4_default_heatmap.png', dpi=150)
    plt.close('all')
    print("  Saved results/exp4_default_heatmap.png")

    # ------------------------------------------------------------------
    # Plot 4: Heatmap of delta_default over (V_bar, alpha)
    # ------------------------------------------------------------------
    print("Plotting delta default heatmap...")
    pivot_d = df.pivot(index='V_bar', columns='alpha', values='delta_default')
    D_mat = pivot_d.values

    vmax = np.nanmax(np.abs(D_mat))
    fig, ax = plt.subplots()
    pcm = ax.pcolormesh(al, Vb, D_mat, cmap='RdBu_r',
                        vmin=-vmax, vmax=vmax, shading='auto')
    fig.colorbar(pcm, ax=ax, label=r'$\Delta$ Default (VaR $-$ Bench)')
    ax.set_xlabel(r'$\alpha$')
    ax.set_ylabel(r'$\bar{V}$')
    ax.set_title('Default Probability Difference (VaR vs Benchmark)')
    plt.tight_layout()
    plt.savefig('results/exp4_delta_default_heatmap.png', dpi=150)
    plt.close('all')
    print("  Saved results/exp4_delta_default_heatmap.png")


if __name__ == '__main__':
    main()
