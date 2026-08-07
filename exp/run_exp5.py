import matplotlib; matplotlib.use('Agg')

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.benchmark import ModelParams
from src.sensitivity import sensitivity_delta, sensitivity_n, sensitivity_w, summarize_sensitivity


def _run_and_plot(results, Z_grid, sweep_param, prefix):
    """Generate the three standard plots for a sensitivity sweep."""
    # Terminal payoff
    fig, ax = plt.subplots()
    for r in results:
        ax.plot(Z_grid, r['V_T_bench'], label=f'{sweep_param}={r["sweep_value"]}')
    ax.set_xlabel('Z(T)')
    ax.set_ylabel(r'$V_0(T)$')
    ax.set_title(f'Terminal Payoff — sensitivity to {sweep_param}')
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f'results/{prefix}_terminal.png', dpi=150)
    plt.close('all')
    print(f"  Saved results/{prefix}_terminal.png")

    # Interim value
    fig, ax = plt.subplots()
    for r in results:
        ax.plot(Z_grid, r['V_t_bench'], label=f'{sweep_param}={r["sweep_value"]}')
    ax.set_xlabel('Z(t)')
    ax.set_ylabel(r'$V_0(t)$')
    ax.set_title(f'Interim Firm Value — sensitivity to {sweep_param}')
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f'results/{prefix}_interim.png', dpi=150)
    plt.close('all')
    print(f"  Saved results/{prefix}_interim.png")

    # Project volatility
    fig, ax = plt.subplots()
    for r in results:
        ax.plot(Z_grid, r['v_t_bench'], label=f'{sweep_param}={r["sweep_value"]}')
    ax.set_xlabel('Z(t)')
    ax.set_ylabel(r'$v_0(t)$')
    ax.set_title(f'Project Volatility — sensitivity to {sweep_param}')
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f'results/{prefix}_volatility.png', dpi=150)
    plt.close('all')
    print(f"  Saved results/{prefix}_volatility.png")


def main():
    os.makedirs('results', exist_ok=True)

    params = ModelParams()
    Z_grid = np.linspace(0.01, 3.0, 300)

    # ------------------------------------------------------------------
    # Sensitivity: delta
    # ------------------------------------------------------------------
    delta_values = [0.05, 0.1, 0.15, 0.2]
    print(f"Running sensitivity_delta({delta_values})...")
    res_delta = sensitivity_delta(delta_values, params, Z_grid=Z_grid)
    _run_and_plot(res_delta, Z_grid, 'delta', 'exp5_delta')

    df_delta = summarize_sensitivity(res_delta)
    print(df_delta.to_string(index=False))
    df_delta.to_csv('results/exp5_delta_summary.csv', index=False)
    print("  Saved results/exp5_delta_summary.csv")

    # ------------------------------------------------------------------
    # Sensitivity: n
    # ------------------------------------------------------------------
    n_values = [0.02, 0.05, 0.08, 0.12]
    print(f"\nRunning sensitivity_n({n_values})...")
    res_n = sensitivity_n(n_values, params, Z_grid=Z_grid)
    _run_and_plot(res_n, Z_grid, 'n', 'exp5_n')

    df_n = summarize_sensitivity(res_n)
    print(df_n.to_string(index=False))
    df_n.to_csv('results/exp5_n_summary.csv', index=False)
    print("  Saved results/exp5_n_summary.csv")

    # ------------------------------------------------------------------
    # Sensitivity: w
    # w=0.0 makes U(0) undefined for CRRA gamma>1; use 1e-6 as the
    # near-zero approximation so the solver remains well-posed.
    # ------------------------------------------------------------------
    w_values = [1e-6, 0.02, 0.05, 0.08]
    print(f"\nRunning sensitivity_w({w_values})...")
    res_w = sensitivity_w(w_values, params, Z_grid=Z_grid)
    _run_and_plot(res_w, Z_grid, 'w', 'exp5_w')

    df_w = summarize_sensitivity(res_w)
    print(df_w.to_string(index=False))
    df_w.to_csv('results/exp5_w_summary.csv', index=False)
    print("  Saved results/exp5_w_summary.csv")


if __name__ == '__main__':
    main()
