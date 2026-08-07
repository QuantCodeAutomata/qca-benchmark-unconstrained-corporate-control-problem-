import matplotlib; matplotlib.use('Agg')

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.cm import ScalarMappable

from src.benchmark import ModelParams, BenchmarkSolution, solve_benchmark, benchmark_terminal_payoff
from src.var_solver import VaRScenario, VaRSolution, solve_var_scenario, var_terminal_payoff
from src.scenario_map import build_scenario_grid, select_representative_cases, CASE_ORDER


def main():
    os.makedirs('results', exist_ok=True)

    params = ModelParams()

    print("Solving benchmark...")
    bench_sol = solve_benchmark(params)
    print(f"  xi_1 = {bench_sol.xi_1:.4f},  Z_0 = {bench_sol.Z_0:.4f}")

    # ------------------------------------------------------------------
    # Build scenario grid (default resolution)
    # ------------------------------------------------------------------
    print("\nBuilding scenario grid...")
    scenario_df = build_scenario_grid(params, bench_sol)
    print(f"  Grid size: {len(scenario_df)} scenarios")

    print("\nCase distribution:")
    dist = scenario_df['case'].value_counts().sort_index()
    print(dist.to_string())

    # ------------------------------------------------------------------
    # Regime map: scatter over (V_bar, alpha) coloured by case_int
    # ------------------------------------------------------------------
    print("\nPlotting regime map...")
    n_cases = len(CASE_ORDER)
    import matplotlib
    cmap = matplotlib.colormaps['tab10'].resampled(n_cases)
    bounds = np.arange(-0.5, n_cases, 1.0)
    norm  = BoundaryNorm(bounds, ncolors=n_cases)

    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(
        scenario_df['V_bar'],
        scenario_df['alpha'],
        c=scenario_df['case_int'],
        cmap=cmap,
        norm=norm,
        s=18,
        edgecolors='none',
    )
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                        ticks=np.arange(n_cases))
    cbar.ax.set_yticklabels(CASE_ORDER)
    cbar.set_label('Case')
    ax.set_xlabel(r'$\bar{V}$ (VaR Floor)')
    ax.set_ylabel(r'$\alpha$ (Tail Probability)')
    ax.set_title('VaR Regime Map')
    plt.tight_layout()
    plt.savefig('results/exp6_regime_map.png', dpi=150)
    plt.close('all')
    print("  Saved results/exp6_regime_map.png")

    # ------------------------------------------------------------------
    # Select representative cases
    # ------------------------------------------------------------------
    print("\nSelecting representative cases...")
    reps = select_representative_cases(scenario_df, bench_sol)
    print("  Representatives:")
    for case_label, (V_bar, alpha) in sorted(reps.items()):
        print(f"    case={case_label}  V_bar={V_bar:.4f}  alpha={alpha:.4f}")

    # ------------------------------------------------------------------
    # Per-representative payoff plots and solution data
    # ------------------------------------------------------------------
    Z_grid = np.linspace(0.01, 3.0, 300)
    V0_T   = benchmark_terminal_payoff(Z_grid, bench_sol, params)

    reps_records = []
    for case_label, (V_bar, alpha) in sorted(reps.items()):
        print(f"\nPlotting case {case_label}: V_bar={V_bar:.2f}, alpha={alpha:.3f}...")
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
        ax.set_title(f'Case {case_label}: $\\bar{{V}}$={V_bar:.2f}, $\\alpha$={alpha:.3f}')
        ax.legend(fontsize=8)
        plt.tight_layout()
        outfile = f'results/exp6_case_{case_label}_payoff.png'
        plt.savefig(outfile, dpi=150)
        plt.close('all')
        print(f"  Saved {outfile}")

        reps_records.append({
            'case':        case_label,
            'V_bar':       V_bar,
            'alpha':       alpha,
            'region':      sol.region,
            'lambda_VaR':  sol.lambda_VaR,
            'default_prob': sol.default_prob,
        })

    # ------------------------------------------------------------------
    # Save CSVs
    # ------------------------------------------------------------------
    scenario_df.to_csv('results/exp6_scenario_grid.csv', index=False)
    print("\nSaved results/exp6_scenario_grid.csv")

    reps_df = pd.DataFrame(reps_records)
    reps_df.to_csv('results/exp6_representative_cases.csv', index=False)
    print("Saved results/exp6_representative_cases.csv")
    print(reps_df.to_string(index=False))


if __name__ == '__main__':
    main()
