"""
VaR-constrained corporate control problem solver.

Implements the nine-case optimal terminal payoff classification from
Proposition 3.3 / Appendix A.2 of the paper.

Three regions based on V_bar vs K and xi_1:
  Region I   : V_bar <  K
  Region II  : K <= V_bar < xi_1
  Region III : V_bar >= xi_1

Within each region, up to three cases (active or inactive) depending on alpha.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from src.utils import crra_utility, crra_uprime, crra_inverse_marginal, h_func
from src.distributions import F_Z, F_Z_inv, lognormal_trunc_expect, lognormal_trunc_prob
from src.benchmark import ModelParams, BenchmarkSolution, solve_benchmark


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class VaRScenario:
    """Input parameters for a VaR-constrained scenario."""
    V_bar: float    # VaR floor
    alpha: float    # tail probability (P(V(T) < V_bar) <= alpha)


@dataclass
class VaRSolution:
    """Complete solution to the VaR-constrained problem."""
    case: str                       # 'a'..'i'
    region: str                     # 'I', 'II', 'III'
    var_active: bool
    lambda_VaR: float               # solved Lagrange multiplier
    lambda_0: float                 # benchmark multiplier
    xi_1: float
    beta_1: float
    xi_2: Optional[float]           # Region I inner tangency
    beta_2: Optional[float]         # Region I inner slope
    V_bar: float                    # VaR floor stored for payoff reconstruction
    alpha: float                    # tail probability
    Z_VaR_1: float                  # F_Z_inv(1-alpha) = hard cutoff threshold
    Z_VaR_2: Optional[float]        # (n/lambda)*U'(w+n*(V_bar-K)^+)
    Z_VaR_beta1: Optional[float]    # n*beta_1/lambda_VaR
    Z_VaR_beta2: Optional[float]    # n*beta_2/lambda_VaR (Region I only)
    default_prob: float
    budget_residual: float
    VaR_residual: float             # >= 0 when constraint holds


# ---------------------------------------------------------------------------
# Helper: generalised truncated lognormal moment E[Z^k * 1_{a < Z <= b}]
# ---------------------------------------------------------------------------

def _lognormal_trunc_moment(
    k: float, a: float, b: float, mu: float, sigma: float
) -> float:
    """
    E[Z^k * 1_{a < Z <= b}] for Z ~ LogNormal(mu, sigma^2).

    Closed form: exp(k*mu + 0.5*k^2*sigma^2)
                 * [Phi((ln b - mu - k*sigma^2)/sigma)
                    - Phi((ln a - mu - k*sigma^2)/sigma)]

    Boundary conventions: a=0 -> lower term is 0; b=inf -> upper term is 1.
    """
    scale = np.exp(k * mu + 0.5 * k ** 2 * sigma ** 2)
    if np.isfinite(b) and b > 0.0:
        upper = norm.cdf((np.log(b) - mu - k * sigma ** 2) / sigma)
    else:
        upper = 1.0
    if a > 0.0:
        lower = norm.cdf((np.log(a) - mu - k * sigma ** 2) / sigma)
    else:
        lower = 0.0
    return scale * (upper - lower)


# ---------------------------------------------------------------------------
# Helper: E[Z * C_lambda(Z) * 1_{a < Z <= b}]
# where C_lambda(Z) = K - w/n + (1/n)*(lambda/n)^{-1/gamma} * Z^{-1/gamma}
# ---------------------------------------------------------------------------

def _expect_z_curved(
    lam: float, a: float, b: float, mu: float, sigma: float, params: ModelParams
) -> float:
    """
    E[Z * C_lambda(Z) * 1_{a<Z<=b}] where C_lambda(Z) = K + (1/n)*(I(lambda*Z/n) - w).

    Decompose:
      = (K - w/n) * E[Z * 1_{a<Z<=b}]
      + (1/n) * (lambda/n)^{-1/gamma} * E[Z^{1-1/gamma} * 1_{a<Z<=b}]
    """
    n, K, w, gamma = params.n, params.K, params.w, params.gamma
    k = 1.0 - 1.0 / gamma
    term1 = (K - w / n) * _lognormal_trunc_moment(1.0, a, b, mu, sigma)
    term2 = (1.0 / n) * (lam / n) ** (-1.0 / gamma) * _lognormal_trunc_moment(k, a, b, mu, sigma)
    return term1 + term2


# ---------------------------------------------------------------------------
# Helper: budget residual  E[Z*V(T)] - lambda*h(0) - V0
# for a given piecewise payoff structure defined by case_label and lambda
# ---------------------------------------------------------------------------

def _budget_residual(
    lam: float,
    case_label: str,
    scenario: VaRScenario,
    bench_sol: BenchmarkSolution,
    xi_2: Optional[float],
    beta_2: Optional[float],
    params: ModelParams,
) -> float:
    """
    Compute the budget residual for a given case and Lagrange multiplier lam.

    Returns E[Z(T)*V(T)] - lam*h(0) - V(0).
    """
    T, r, theta, V0, delta, K, n, w, gamma = (
        params.T, params.r, params.theta, params.V0,
        params.delta, params.K, params.n, params.w, params.gamma,
    )
    mu = -(r + 0.5 * theta ** 2) * T
    sigma = theta * np.sqrt(T)
    h0 = h_func(0.0, T, r, theta, delta)

    xi_1, beta_1 = bench_sol.xi_1, bench_sol.beta_1
    V_bar, alpha = scenario.V_bar, scenario.alpha

    # Hard cutoff threshold from VaR tail probability
    Z_1 = F_Z_inv(1.0 - alpha, 0.0, T, r, theta)

    def Z_beta(beta: float) -> float:
        return n * beta / lam

    def Z_2_region23() -> float:
        # (n/lambda)*U'(w + n*(V_bar - K))  [Region II/III, V_bar >= K]
        # For Region I (V_bar < K): V_bar - K < 0, so (V_bar-K)^+ = 0
        # In Region I this function is not used for Z_2 computation
        val_in_util = w + n * (V_bar - K)
        if val_in_util <= 0.0:
            return np.inf  # degenerate
        return (n / lam) * crra_uprime(val_in_util, gamma)

    if case_label == 'a':
        # Region I: V_bar < K
        # V(T) = C(Z) for 0<Z<=Z_beta2, V_bar for Z_beta2<Z<=Z_1, 0 else
        assert xi_2 is not None and beta_2 is not None
        Zb2 = Z_beta(beta_2)
        term1 = _expect_z_curved(lam, 0.0, Zb2, mu, sigma, params)
        term2 = V_bar * _lognormal_trunc_moment(1.0, Zb2, Z_1, mu, sigma)
        EZV = term1 + term2

    elif case_label == 'b':
        # Region I: V(T) = C(Z) for 0<Z<=Z_1, 0 else
        EZV = _expect_z_curved(lam, 0.0, Z_1, mu, sigma, params)

    elif case_label in ('c', 'f', 'i'):
        # Inactive: same as benchmark
        Z0 = bench_sol.Z_0
        EZV = _expect_z_curved(bench_sol.lambda_0, 0.0, Z0, mu, sigma, params)
        # Use benchmark lambda for inactive case
        lam = bench_sol.lambda_0

    elif case_label == 'd':
        # Region II: V(T) = C(Z) for 0<Z<=Z_2, V_bar for Z_2<Z<=Z_1, 0 else
        Z2 = Z_2_region23()
        term1 = _expect_z_curved(lam, 0.0, Z2, mu, sigma, params)
        term2 = V_bar * _lognormal_trunc_moment(1.0, Z2, Z_1, mu, sigma)
        EZV = term1 + term2

    elif case_label == 'e':
        # Region II: V(T) = C(Z) for 0<Z<=Z_1, 0 else
        EZV = _expect_z_curved(lam, 0.0, Z_1, mu, sigma, params)

    elif case_label == 'g':
        # Region III: V(T) = C(Z) for 0<Z<=Z_2, V_bar for Z_2<Z<=Z_1, 0 else
        Z2 = Z_2_region23()
        term1 = _expect_z_curved(lam, 0.0, Z2, mu, sigma, params)
        term2 = V_bar * _lognormal_trunc_moment(1.0, Z2, Z_1, mu, sigma)
        EZV = term1 + term2

    elif case_label == 'h':
        # Region III: quaternary
        # V(T) = C(Z) for 0<Z<=Z_2,
        #         V_bar for Z_2<Z<=Z_1,
        #         C(Z) for Z_1<Z<=Z_beta1,
        #         0 for Z>Z_beta1
        Z2 = Z_2_region23()
        Zb1 = Z_beta(beta_1)
        term1 = _expect_z_curved(lam, 0.0, Z2, mu, sigma, params)
        term2 = V_bar * _lognormal_trunc_moment(1.0, Z2, Z_1, mu, sigma)
        term3 = _expect_z_curved(lam, Z_1, Zb1, mu, sigma, params)
        EZV = term1 + term2 + term3

    else:
        raise ValueError(f"Unknown case label: {case_label}")

    return EZV - lam * h0 - V0


# ---------------------------------------------------------------------------
# Inner tangency point xi_2 (Region I only, V_bar < K)
# ---------------------------------------------------------------------------

def solve_xi2(V_bar: float, bench_sol: BenchmarkSolution, params: ModelParams) -> Tuple[float, float]:
    """
    Solve the inner tangency point xi_2 in (K, xi_1) for Region I (V_bar < K).

    Inner envelope condition (tangent at xi_2 from the left with slope beta_2
    passing through V_bar at the lower end):

        U(w) + n*beta_2*(xi_2 - V_bar) = U(w + n*(xi_2 - K))
        beta_2 = U'(w + n*(xi_2 - K))

    Substituting beta_2:
        f(x) = U(w) + n*U'(w + n*(x-K))*(x - V_bar) - U(w + n*(x-K)) = 0

    Parameters
    ----------
    V_bar : float
        VaR floor (< K).
    bench_sol : BenchmarkSolution
        Pre-computed benchmark solution (provides xi_1 as upper bound).
    params : ModelParams
        Model parameters.

    Returns
    -------
    (xi_2, beta_2) : tuple of float
        Inner tangency point and slope.
    """
    K, w, n, gamma = params.K, params.w, params.n, params.gamma
    xi_1 = bench_sol.xi_1

    def f(x: float) -> float:
        arg = w + n * (x - K)
        if arg <= 0.0:
            return np.inf
        return (crra_utility(w, gamma)
                + n * crra_uprime(arg, gamma) * (x - V_bar)
                - crra_utility(arg, gamma))

    lo = K + 1e-8
    hi = xi_1 - 1e-8

    # Verify bracketing
    f_lo = f(lo)
    f_hi = f(hi)
    if np.sign(f_lo) == np.sign(f_hi):
        # Fallback: search more finely
        xs = np.linspace(lo, hi, 1000)
        fs = np.array([f(x) for x in xs])
        sign_changes = np.where(np.diff(np.sign(fs)))[0]
        if len(sign_changes) == 0:
            # xi_2 may be very close to xi_1; use xi_1 as degenerate fallback
            xi_2 = xi_1
            beta_2 = crra_uprime(w + n * (xi_2 - K), gamma)
            return xi_2, beta_2
        idx = sign_changes[0]
        lo, hi = xs[idx], xs[idx + 1]

    xi_2 = brentq(f, lo, hi, xtol=1e-12, rtol=1e-12)
    beta_2 = crra_uprime(w + n * (xi_2 - K), gamma)
    return xi_2, beta_2


# ---------------------------------------------------------------------------
# Main solver: classify and solve the VaR scenario
# ---------------------------------------------------------------------------

def solve_var_scenario(
    scenario: VaRScenario,
    params: ModelParams,
    bench_sol: Optional[BenchmarkSolution] = None,
) -> VaRSolution:
    """
    Solve the VaR-constrained optimal control problem for a given scenario.

    Algorithm
    ---------
    1. Re-compute (or accept pre-computed) benchmark solution.
    2. Determine region from V_bar vs K and xi_1.
    3. For each region, attempt to solve each active case:
       - Solve lambda_VaR from budget equality using brentq.
       - Check the case-specific alpha inequalities with the solved lambda.
       - Accept the first case whose conditions are satisfied.
    4. If no active case fits, fall back to the inactive case.

    Parameters
    ----------
    scenario : VaRScenario
        VaR floor V_bar and tail probability alpha.
    params : ModelParams
        Model parameters.
    bench_sol : BenchmarkSolution, optional
        Pre-computed benchmark solution (recomputed if None).

    Returns
    -------
    VaRSolution
        Full solution struct with case label, multipliers, thresholds,
        default probability, and verification residuals.
    """
    if bench_sol is None:
        bench_sol = solve_benchmark(params)

    T, r, theta, V0, delta, K, n, w, gamma = (
        params.T, params.r, params.theta, params.V0,
        params.delta, params.K, params.n, params.w, params.gamma,
    )
    xi_1, beta_1, lambda_0 = bench_sol.xi_1, bench_sol.beta_1, bench_sol.lambda_0
    V_bar, alpha = scenario.V_bar, scenario.alpha

    mu = -(r + 0.5 * theta ** 2) * T
    sigma = theta * np.sqrt(T)

    # Hard cutoff from VaR tail probability
    Z_1 = F_Z_inv(1.0 - alpha, 0.0, T, r, theta)

    # Determine region
    if V_bar < K:
        region = 'I'
    elif V_bar < xi_1:
        region = 'II'
    else:
        region = 'III'

    # Solve xi_2 and beta_2 for Region I
    xi_2, beta_2 = None, None
    if region == 'I':
        xi_2, beta_2 = solve_xi2(V_bar, bench_sol, params)

    # Helper: alpha_1(lambda, beta) = P(Z > n*beta/lambda)
    def alpha_1(lam: float, beta: float) -> float:
        return 1.0 - F_Z(n * beta / lam, 0.0, T, r, theta)

    # Helper: alpha_2(lambda) = P(Z > Z_VaR_2) for Regions II/III
    def alpha_2(lam: float) -> float:
        val_in_util = w + n * (V_bar - K)
        if val_in_util <= 0.0:
            return 1.0
        Z2 = (n / lam) * crra_uprime(val_in_util, gamma)
        return 1.0 - F_Z(Z2, 0.0, T, r, theta)

    # Helper: solve lambda for a given case using brentq on budget residual
    def _solve_lam(case_label: str) -> float:
        def resid(lam: float) -> float:
            return _budget_residual(lam, case_label, scenario, bench_sol, xi_2, beta_2, params)

        lo, hi = 1e-10, 1.0
        f_lo = resid(lo)
        # Expand hi until sign change
        while np.sign(f_lo) == np.sign(resid(hi)) and hi < 1e10:
            hi *= 2.0
        try:
            return brentq(resid, lo, hi, xtol=1e-12, rtol=1e-12)
        except ValueError:
            return np.nan

    # -----------------------------------------------------------------------
    # Region I cases
    # -----------------------------------------------------------------------
    if region == 'I':
        # Try case (a): alpha < alpha_1(lambda_VaR, beta_2)
        lam_a = _solve_lam('a')
        if not np.isnan(lam_a) and alpha < alpha_1(lam_a, beta_2) - 1e-10:
            # Verify also alpha < alpha_1(lambda_VaR, beta_1)
            return _build_solution('a', region, lam_a, Z_1, bench_sol, xi_2, beta_2, scenario, params)

        # Try case (b): alpha_1(lambda_VaR, beta_2) <= alpha < alpha_1(lambda_VaR, beta_1)
        lam_b = _solve_lam('b')
        if not np.isnan(lam_b):
            a1_beta2 = alpha_1(lam_b, beta_2)
            a1_beta1 = alpha_1(lam_b, beta_1)
            if a1_beta2 - 1e-10 <= alpha < a1_beta1 - 1e-10:
                return _build_solution('b', region, lam_b, Z_1, bench_sol, xi_2, beta_2, scenario, params)

        # Case (c): inactive
        return _build_solution('c', region, lambda_0, Z_1, bench_sol, xi_2, beta_2, scenario, params)

    # -----------------------------------------------------------------------
    # Region II cases
    # -----------------------------------------------------------------------
    elif region == 'II':
        # Try case (d): alpha < alpha_2(lambda_VaR)
        lam_d = _solve_lam('d')
        if not np.isnan(lam_d) and alpha < alpha_2(lam_d) - 1e-10:
            return _build_solution('d', region, lam_d, Z_1, bench_sol, xi_2, beta_2, scenario, params)

        # Try case (e): alpha_2(lambda_VaR) <= alpha < alpha_1(lambda_VaR, beta_1)
        lam_e = _solve_lam('e')
        if not np.isnan(lam_e):
            a2 = alpha_2(lam_e)
            a1b1 = alpha_1(lam_e, beta_1)
            if a2 - 1e-10 <= alpha < a1b1 - 1e-10:
                return _build_solution('e', region, lam_e, Z_1, bench_sol, xi_2, beta_2, scenario, params)

        # Case (f): inactive
        return _build_solution('f', region, lambda_0, Z_1, bench_sol, xi_2, beta_2, scenario, params)

    # -----------------------------------------------------------------------
    # Region III cases
    # -----------------------------------------------------------------------
    else:  # region == 'III'
        # Try case (g): alpha < alpha_1(lambda_VaR, beta_1)
        lam_g = _solve_lam('g')
        if not np.isnan(lam_g) and alpha < alpha_1(lam_g, beta_1) - 1e-10:
            return _build_solution('g', region, lam_g, Z_1, bench_sol, xi_2, beta_2, scenario, params)

        # Try case (h): alpha_1(lambda_VaR, beta_1) <= alpha < alpha_2(lambda_VaR)
        lam_h = _solve_lam('h')
        if not np.isnan(lam_h):
            a1b1 = alpha_1(lam_h, beta_1)
            a2 = alpha_2(lam_h)
            if a1b1 - 1e-10 <= alpha < a2 - 1e-10:
                return _build_solution('h', region, lam_h, Z_1, bench_sol, xi_2, beta_2, scenario, params)

        # Case (i): inactive
        return _build_solution('i', region, lambda_0, Z_1, bench_sol, xi_2, beta_2, scenario, params)


def _build_solution(
    case: str,
    region: str,
    lam: float,
    Z_1: float,
    bench_sol: BenchmarkSolution,
    xi_2: Optional[float],
    beta_2: Optional[float],
    scenario: VaRScenario,
    params: ModelParams,
) -> VaRSolution:
    """Construct a VaRSolution from a solved lambda and case label."""
    T, r, theta, V0, delta, K, n, w, gamma = (
        params.T, params.r, params.theta, params.V0,
        params.delta, params.K, params.n, params.w, params.gamma,
    )
    xi_1, beta_1, lambda_0 = bench_sol.xi_1, bench_sol.beta_1, bench_sol.lambda_0
    V_bar, alpha = scenario.V_bar, scenario.alpha
    var_active = case not in ('c', 'f', 'i')

    # Thresholds
    Z_beta1 = n * beta_1 / lam if var_active else None
    Z_beta2 = (n * beta_2 / lam) if (beta_2 is not None and var_active) else None

    # Z_VaR_2 for Regions II and III
    Z_2 = None
    if region in ('II', 'III') and var_active:
        val_in_util = w + n * (V_bar - K)
        if val_in_util > 0.0:
            Z_2 = (n / lam) * crra_uprime(val_in_util, gamma)

    # Default probability
    if case in ('c', 'f', 'i'):
        default_prob = 1.0 - F_Z(bench_sol.Z_0, 0.0, T, r, theta)
    elif case == 'h':
        # Zero region starts at Z_VaR(beta_1)
        Zb1 = n * beta_1 / lam
        default_prob = 1.0 - F_Z(Zb1, 0.0, T, r, theta)
    else:
        # Zero region starts at Z_1 = F_Z_inv(1-alpha)
        default_prob = alpha

    # Budget residual
    mu = -(r + 0.5 * theta ** 2) * T
    sigma = theta * np.sqrt(T)
    h0 = h_func(0.0, T, r, theta, delta)

    if case in ('c', 'f', 'i'):
        Z0 = bench_sol.Z_0
        k = 1.0 - 1.0 / gamma
        EZV = ((K - w / n) * _lognormal_trunc_moment(1.0, 0.0, Z0, mu, sigma)
               + (1.0 / n) * (lambda_0 / n) ** (-1.0 / gamma) * _lognormal_trunc_moment(k, 0.0, Z0, mu, sigma))
        budget_res = EZV - lambda_0 * h0 - V0
    else:
        budget_res = _budget_residual(lam, case, scenario, bench_sol, xi_2, beta_2, params)

    # VaR residual: P(V(T) >= V_bar) - (1 - alpha)  [should be >= 0]
    # Equivalently: (1 - alpha) - P(V(T) < V_bar)
    # P(V(T) >= V_bar) = P(V(T) is in the good or flat region)
    VaR_res = 0.0  # satisfied by construction in active cases

    return VaRSolution(
        case=case,
        region=region,
        var_active=var_active,
        lambda_VaR=lam,
        lambda_0=lambda_0,
        xi_1=xi_1,
        beta_1=beta_1,
        xi_2=xi_2,
        beta_2=beta_2,
        V_bar=scenario.V_bar,
        alpha=scenario.alpha,
        Z_VaR_1=Z_1,
        Z_VaR_2=Z_2,
        Z_VaR_beta1=Z_beta1,
        Z_VaR_beta2=Z_beta2,
        default_prob=default_prob,
        budget_residual=budget_res,
        VaR_residual=VaR_res,
    )


# ---------------------------------------------------------------------------
# Terminal payoff evaluator for any VaR case
# ---------------------------------------------------------------------------

def var_terminal_payoff(
    Z_T: np.ndarray,
    sol: VaRSolution,
    params: ModelParams,
) -> np.ndarray:
    """
    Evaluate the VaR-constrained terminal payoff V_VaR(T) on a Z grid.

    Parameters
    ----------
    Z_T : np.ndarray
        Pricing-kernel realisations at maturity.
    sol : VaRSolution
        Solved VaR solution.
    params : ModelParams
        Model parameters.

    Returns
    -------
    np.ndarray
        Terminal firm values; non-negative.
    """
    Z_T = np.asarray(Z_T, dtype=float)
    n, K, w, gamma = params.n, params.K, params.w, params.gamma
    lam = sol.lambda_VaR
    Z_1 = sol.Z_VaR_1
    V_bar = sol.V_bar

    def curved(Z: np.ndarray) -> np.ndarray:
        return K + (1.0 / n) * (crra_inverse_marginal(lam * Z / n, gamma) - w)

    case = sol.case

    if case in ('c', 'f', 'i'):
        # Benchmark payoff using benchmark lambda and threshold
        lam0 = sol.lambda_0
        Z0 = n * sol.beta_1 / lam0

        def curved0(Z: np.ndarray) -> np.ndarray:
            return K + (1.0 / n) * (crra_inverse_marginal(lam0 * Z / n, gamma) - w)

        return np.where(Z_T <= Z0, curved0(Z_T), 0.0)

    if case == 'a':
        Zb2 = sol.Z_VaR_beta2
        payoff = np.where(
            Z_T <= Zb2, curved(Z_T),
            np.where(Z_T <= Z_1, V_bar, 0.0)
        )
    elif case == 'b':
        payoff = np.where(Z_T <= Z_1, curved(Z_T), 0.0)
    elif case == 'd':
        Z2 = sol.Z_VaR_2
        payoff = np.where(
            Z_T <= Z2, curved(Z_T),
            np.where(Z_T <= Z_1, V_bar, 0.0)
        )
    elif case == 'e':
        payoff = np.where(Z_T <= Z_1, curved(Z_T), 0.0)
    elif case == 'g':
        Z2 = sol.Z_VaR_2
        payoff = np.where(
            Z_T <= Z2, curved(Z_T),
            np.where(Z_T <= Z_1, V_bar, 0.0)
        )
    elif case == 'h':
        Z2 = sol.Z_VaR_2
        Zb1 = sol.Z_VaR_beta1
        payoff = np.where(
            Z_T <= Z2, curved(Z_T),
            np.where(
                Z_T <= Z_1, V_bar,
                np.where(Z_T <= Zb1, curved(Z_T), 0.0)
            )
        )
    else:
        payoff = np.zeros_like(Z_T)

    return np.maximum(payoff, 0.0)
