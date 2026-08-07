"""
Benchmark (unconstrained) corporate control problem solver.

The manager maximises CRRA utility over the terminal firm value V_0(T).
No VaR constraint is imposed.  The optimal policy is characterised by a
single tangency point xi_1 and a Lagrange multiplier lambda_0 on the budget
constraint.

Key closed-form results
-----------------------
* xi_1 ≈ 1.8194  (baseline params)
* V_0(T) = [K + (1/n)*(I(lambda_0*Z(T)/n) - w)] * 1_{Z(T) <= Z_0}
  where  Z_0 = n*beta_1 / lambda_0.
* Interim value  V_0(t)  and local volatility  v_0(t)  have explicit
  Black-Scholes-type formulas derived by differentiating V_0(t) w.r.t. Z_t.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from src.utils import crra_utility, crra_uprime, crra_inverse_marginal, h_func
from src.distributions import F_Z, F_Z_inv, lognormal_trunc_expect, lognormal_trunc_prob


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class ModelParams:
    """Baseline model parameters for the corporate control problem."""

    T: float = 1.0      # horizon (years)
    r: float = 0.05     # risk-free rate
    theta: float = 0.4  # market price of risk (constant Sharpe ratio)
    V0: float = 1.0     # initial firm value
    delta: float = 0.1  # extraction-cost scaling
    K: float = 1.0      # outside-option / strike level
    n: float = 0.05     # extraction rate
    w: float = 0.02     # minimum wage / floor consumption
    gamma: float = 1.5  # relative risk aversion


@dataclass
class BenchmarkSolution:
    """Complete solution to the benchmark (unconstrained) problem."""

    xi_1: float           # global tangency point; ≈ 1.8194 at baseline
    beta_1: float         # slope of linear piece at tangency = U'(w+n*(xi_1-K))
    lambda_0: float       # Lagrange multiplier on the budget constraint
    Z_0: float            # pricing-kernel default threshold = n*beta_1 / lambda_0
    default_prob: float   # P(Z(T) > Z_0) under the physical measure
    budget_residual: float  # should be ≈ 0 after solving


# ---------------------------------------------------------------------------
# Step 1 – Tangency point
# ---------------------------------------------------------------------------

def solve_xi1(params: ModelParams) -> tuple[float, float]:
    """
    Solve for the global tangency point xi_1 > K.

    The tangency condition equates the utility of the outside option (linear
    payoff with slope beta_1 passing through (xi_1, U(w+n*(xi_1-K)))) to the
    direct utility at xi_1:

        U(w) + n * U'(w + n*(xi_1 - K)) * xi_1  =  U(w + n*(xi_1 - K))

    Define the residual

        f(x) = U(w) + n * U'(w + n*(x-K)) * x  -  U(w + n*(x-K))

    and find the root via :func:`scipy.optimize.brentq`.

    * f(K + eps) ≈ n * U'(w) * K  >  0  (dominated by the marginal-utility term)
    * f → U(w) < 0 as x → ∞  (all terms vanish except U(w))
    * A sign change therefore exists in (K, K+5] for all reasonable params.

    Parameters
    ----------
    params : ModelParams
        Model parameters.

    Returns
    -------
    (xi_1, beta_1) : tuple of float
        Tangency point and corresponding slope.
    """
    w, n, K, gamma = params.w, params.n, params.K, params.gamma

    def f(x: float) -> float:
        arg = w + n * (x - K)
        if arg <= 0.0:
            return np.inf
        return (crra_utility(w, gamma)
                + n * crra_uprime(arg, gamma) * x
                - crra_utility(arg, gamma))

    lo = K + 1e-8
    hi = K + 5.0

    f_lo = f(lo)
    f_hi = f(hi)

    # Widen upper bound if both endpoints share the same sign.
    while np.sign(f_lo) == np.sign(f_hi) and hi < K + 1e4:
        hi *= 2.0
        f_hi = f(hi)

    xi_1 = brentq(f, lo, hi, xtol=1e-12, rtol=1e-12)
    beta_1 = crra_uprime(w + n * (xi_1 - K), gamma)
    return xi_1, beta_1


# ---------------------------------------------------------------------------
# Step 2 – Budget-constraint residual
# ---------------------------------------------------------------------------

def budget_residual_benchmark(
    lam: float,
    xi_1: float,
    beta_1: float,
    params: ModelParams,
) -> float:
    """
    Compute the budget-constraint residual as a function of the Lagrange
    multiplier ``lam``.

    The optimal terminal payoff is

        V_0(T) = [K - w/n  +  (1/n) * (lam * Z(T)/n)^{-1/gamma}]
                 * 1_{Z(T) <= Z_0},    Z_0 = n * beta_1 / lam.

    The budget constraint requires

        E[Z(T) * V_0(T)]  =  V_0  +  lam * h(0),

    so the residual is

        residual(lam) = E[Z(T) * V_0(T)]  -  lam * h(0)  -  V_0.

    **Closed-form evaluation** (Z(T) lognormal with parameters mu, sigma):

    * E[Z * (K - w/n) * 1_{Z<=Z_0}]
      = (K - w/n) * exp(mu + sigma^2/2) * Phi((ln Z_0 - mu - sigma^2) / sigma)

    * E[Z * (lam*Z/n)^{-1/gamma} * 1_{Z<=Z_0}]
      = (lam/n)^{-1/gamma} * exp(k*mu + 0.5*k^2*sigma^2)
        * Phi((ln Z_0 - mu - k*sigma^2) / sigma),   k = 1 - 1/gamma

    Parameters
    ----------
    lam : float
        Trial Lagrange multiplier (must be positive).
    xi_1 : float
        Pre-computed tangency point.
    beta_1 : float
        Pre-computed slope at the tangency point.
    params : ModelParams
        Model parameters.

    Returns
    -------
    float
        Budget residual; zero at the solution lambda_0.
    """
    T, r, theta, V0, delta, K, n, w, gamma = (
        params.T, params.r, params.theta, params.V0,
        params.delta, params.K, params.n, params.w, params.gamma,
    )

    # Lognormal parameters for Z(T) starting from Z(0)=1.
    mu = -(r + 0.5 * theta ** 2) * T
    sigma = theta * np.sqrt(T)

    Z_0 = n * beta_1 / lam

    # E[Z * (K - w/n) * 1_{Z <= Z_0}]
    term1 = (K - w / n) * lognormal_trunc_expect(0.0, Z_0, mu, sigma)

    # E[Z * (1/n) * (lam*Z/n)^{-1/gamma} * 1_{Z <= Z_0}]
    # = (1/n) * (lam/n)^{-1/gamma} * E[Z^k * 1_{Z <= Z_0}],  k = 1 - 1/gamma
    k = 1.0 - 1.0 / gamma
    trunc_k = (np.exp(k * mu + 0.5 * k ** 2 * sigma ** 2)
               * norm.cdf((np.log(Z_0) - mu - k * sigma ** 2) / sigma))
    term2 = (1.0 / n) * (lam / n) ** (-1.0 / gamma) * trunc_k

    expected_ZV = term1 + term2
    h0 = h_func(0.0, T, r, theta, delta)

    return expected_ZV - lam * h0 - V0


# Public alias matching the original specification name.
budget_integrand_benchmark = budget_residual_benchmark


# ---------------------------------------------------------------------------
# Main solver
# ---------------------------------------------------------------------------

def solve_benchmark(params: ModelParams) -> BenchmarkSolution:
    """
    Solve the full benchmark (unconstrained) corporate control problem.

    Algorithm
    ---------
    1. Find xi_1 and beta_1 via :func:`solve_xi1`.
    2. Find lambda_0 so that :func:`budget_residual_benchmark` = 0 (brentq).
    3. Compute Z_0 = n * beta_1 / lambda_0.
    4. Compute default_prob = P(Z(T) > Z_0) = 1 - F_Z(Z_0, 0, T, r, theta).

    Parameters
    ----------
    params : ModelParams
        Model parameters.

    Returns
    -------
    BenchmarkSolution
        Full solution struct.  At baseline params xi_1 ≈ 1.8194.
    """
    xi_1, beta_1 = solve_xi1(params)

    f = lambda lam: budget_residual_benchmark(lam, xi_1, beta_1, params)

    # Build a bracket [lam_lo, lam_hi] with opposite signs.
    lam_lo = 1e-8
    lam_hi = 1.0
    f_lo = f(lam_lo)
    f_hi = f(lam_hi)

    # Expand the upper bound until the residual changes sign.
    while np.sign(f_lo) == np.sign(f_hi) and lam_hi < 1e8:
        lam_hi *= 2.0
        f_hi = f(lam_hi)

    lambda_0 = brentq(f, lam_lo, lam_hi, xtol=1e-12, rtol=1e-12)

    Z_0 = params.n * beta_1 / lambda_0
    default_prob = 1.0 - F_Z(Z_0, 0.0, params.T, params.r, params.theta)
    budget_res = budget_residual_benchmark(lambda_0, xi_1, beta_1, params)

    return BenchmarkSolution(
        xi_1=xi_1,
        beta_1=beta_1,
        lambda_0=lambda_0,
        Z_0=Z_0,
        default_prob=default_prob,
        budget_residual=budget_res,
    )


# ---------------------------------------------------------------------------
# Terminal payoff
# ---------------------------------------------------------------------------

def benchmark_terminal_payoff(
    Z_T: Union[float, np.ndarray],
    sol: BenchmarkSolution,
    params: ModelParams,
) -> np.ndarray:
    """
    Evaluate the benchmark terminal payoff V_0(T) on a grid of Z(T) values.

        V_0(T) = [K + (1/n) * (I(lambda_0 * Z_T / n) - w)] * 1_{Z_T <= Z_0}

    where I(y) = y^{-1/gamma} is the inverse marginal CRRA utility.

    Parameters
    ----------
    Z_T : float or np.ndarray
        Realisation(s) of the pricing kernel at maturity.
    sol : BenchmarkSolution
        Solved benchmark solution.
    params : ModelParams
        Model parameters.

    Returns
    -------
    np.ndarray
        Terminal firm values V_0(T).  Zero in the default region Z_T > Z_0.
    """
    Z_T = np.asarray(Z_T, dtype=float)
    n, K, w, gamma = params.n, params.K, params.w, params.gamma

    payoff = np.where(
        Z_T <= sol.Z_0,
        K + (1.0 / n) * (crra_inverse_marginal(sol.lambda_0 * Z_T / n, gamma) - w),
        0.0,
    )
    return payoff


# ---------------------------------------------------------------------------
# Interim firm value and volatility
# ---------------------------------------------------------------------------

def V0_t(
    Z_t: Union[float, np.ndarray],
    t: float,
    sol: BenchmarkSolution,
    params: ModelParams,
) -> np.ndarray:
    """
    Benchmark interim firm value V_0(t).

    Closed-form expression (Black-Scholes type):

        V_0(t) = (K - w/n) * exp(-r*tau) * N(d2)
                 + n^{(1-gamma)/gamma} * exp(Gamma) / (lambda_0 * Z_t)^{1/gamma}
                   * N(d1)
                 - Z_t * lambda_0 * exp(-(theta^2 - 2r)*t) * h(t)

    where

        tau    = T - t
        d2     = [ln(Z_0/Z_t) + (r - 0.5*theta^2)*tau] / (theta*sqrt(tau))
        d1     = d2 + theta*sqrt(tau) / gamma
        Gamma  = ((1-gamma)/gamma) * (r + theta^2/(2*gamma)) * tau

    The formula is derived by taking the risk-neutral expectation
    E^Q[e^{-r*tau} * V_0(T) | Z_t] using the lognormal distribution of Z(T)
    conditional on Z(t) = Z_t.  The last term accounts for the extraction-cost
    component entering through the Lagrangian.

    Parameters
    ----------
    Z_t : float or np.ndarray
        Current pricing-kernel value(s).
    t : float
        Current time in [0, T].
    sol : BenchmarkSolution
        Solved benchmark solution.
    params : ModelParams
        Model parameters.

    Returns
    -------
    np.ndarray
        Firm value(s) at time t.
    """
    Z_t = np.asarray(Z_t, dtype=float)
    T, r, theta, delta, K, n, w, gamma = (
        params.T, params.r, params.theta, params.delta,
        params.K, params.n, params.w, params.gamma,
    )

    tau = T - t
    tau_safe = max(float(tau), 1e-10)
    sqrt_tau = np.sqrt(tau_safe)

    d2 = (np.log(sol.Z_0 / Z_t) + (r - 0.5 * theta ** 2) * tau_safe) / (theta * sqrt_tau)
    d1 = d2 + theta * sqrt_tau / gamma

    big_gamma = ((1.0 - gamma) / gamma) * (r + theta ** 2 / (2.0 * gamma)) * tau_safe

    term1 = (K - w / n) * np.exp(-r * tau_safe) * norm.cdf(d2)
    term2 = (n ** ((1.0 - gamma) / gamma)
             * np.exp(big_gamma)
             / (sol.lambda_0 * Z_t) ** (1.0 / gamma)
             * norm.cdf(d1))
    term3 = -Z_t * sol.lambda_0 * np.exp(-(theta ** 2 - 2.0 * r) * t) * h_func(t, T, r, theta, delta)

    return term1 + term2 + term3


def v0_t(
    Z_t: Union[float, np.ndarray],
    t: float,
    sol: BenchmarkSolution,
    params: ModelParams,
) -> np.ndarray:
    """
    Benchmark local project volatility v_0(t) = -theta * Z_t * dV_0(t)/dZ_t.

    Closed-form expression (derived by differentiating V_0(t)):

        v_0(t) = (K - w/n) * exp(-r*tau) * phi(d2) / sqrt(tau)
                 + n^{(1-gamma)/gamma} * exp(Gamma) / (lambda_0 * Z_t)^{1/gamma}
                   * [theta/gamma * N(d1) + phi(d1) / sqrt(tau)]
                 + theta * Z_t * lambda_0 * exp(-(theta^2 - 2r)*t) * h(t)

    The derivation uses:

        dN(d2)/dZ_t  = phi(d2) * d(d2)/dZ_t = -phi(d2) / (theta * sqrt(tau) * Z_t)

    so that multiplying by -theta * Z_t extracts phi(d2)/sqrt(tau).

    Parameters
    ----------
    Z_t : float or np.ndarray
        Current pricing-kernel value(s).
    t : float
        Current time in [0, T].
    sol : BenchmarkSolution
        Solved benchmark solution.
    params : ModelParams
        Model parameters.

    Returns
    -------
    np.ndarray
        Local volatility value(s) at time t.
    """
    Z_t = np.asarray(Z_t, dtype=float)
    T, r, theta, delta, K, n, w, gamma = (
        params.T, params.r, params.theta, params.delta,
        params.K, params.n, params.w, params.gamma,
    )

    tau = T - t
    tau_safe = max(float(tau), 1e-10)
    sqrt_tau = np.sqrt(tau_safe)

    d2 = (np.log(sol.Z_0 / Z_t) + (r - 0.5 * theta ** 2) * tau_safe) / (theta * sqrt_tau)
    d1 = d2 + theta * sqrt_tau / gamma

    big_gamma = ((1.0 - gamma) / gamma) * (r + theta ** 2 / (2.0 * gamma)) * tau_safe

    coeff2 = (n ** ((1.0 - gamma) / gamma)
              * np.exp(big_gamma)
              / (sol.lambda_0 * Z_t) ** (1.0 / gamma))

    term1 = (K - w / n) * np.exp(-r * tau_safe) * norm.pdf(d2) / sqrt_tau
    term2 = coeff2 * (theta / gamma * norm.cdf(d1) + norm.pdf(d1) / sqrt_tau)
    term3 = theta * Z_t * sol.lambda_0 * np.exp(-(theta ** 2 - 2.0 * r) * t) * h_func(t, T, r, theta, delta)

    return term1 + term2 + term3



