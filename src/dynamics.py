"""
Dynamic policy functions: interim firm value and project volatility.

Provides V_VaR(t) and v_VaR(t) for VaR-constrained solutions and
re-exports the benchmark equivalents from src.benchmark.

The key identity is:
    V(t) = Z_t^{-1} * E[Z(T)*V(T) | Z(t)] - lambda * h(t)

Given Z(t) = z, Z(T)/z ~ LogNormal(mu_cond, sigma_cond^2) where
    mu_cond    = -(r + 0.5*theta^2)*(T-t)
    sigma_cond = theta*sqrt(T-t)
so ln Z(T) | Z(t)=z ~ N(ln z + mu_cond, sigma_cond^2).
"""
from __future__ import annotations

from typing import Union

import numpy as np
from scipy.stats import norm

from src.utils import crra_inverse_marginal, h_func
from src.benchmark import ModelParams, BenchmarkSolution, V0_t as bench_V0_t, v0_t as bench_v0_t
from src.var_solver import VaRSolution


# ---------------------------------------------------------------------------
# Internal helper: E[Z(T)^k * 1_{a < Z(T) <= b} | Z(t) = z_t]
# ---------------------------------------------------------------------------

def _cond_trunc_moment(
    k: float,
    a: float,
    b: float,
    z_t: np.ndarray,
    t: float,
    T: float,
    r: float,
    theta: float,
) -> np.ndarray:
    """
    Conditional truncated moment E[Z(T)^k * 1_{a<Z(T)<=b} | Z(t)=z_t].

    Given Z(t)=z_t, we have ln Z(T) ~ N(ln z_t + mu_cond, sigma_cond^2) where
        mu_cond    = -(r+0.5*theta^2)*(T-t)
        sigma_cond = theta*sqrt(T-t).

    For Z(T) ~ LogNormal(ln z_t + mu_cond, sigma_cond^2):
        E[Z(T)^k * 1_{a<Z(T)<=b}]
        = exp(k*(ln z_t + mu_cond) + 0.5*k^2*sigma_cond^2)
          * [Phi((ln b - (ln z_t + mu_cond) - k*sigma_cond^2)/sigma_cond)
             - Phi((ln a - (ln z_t + mu_cond) - k*sigma_cond^2)/sigma_cond)]

    Parameters
    ----------
    k : float
        Moment order.
    a : float
        Lower bound (0 means -inf in log-space).
    b : float
        Upper bound (np.inf means +inf).
    z_t : np.ndarray
        Current pricing-kernel value(s).
    t : float
        Current time.
    T : float
        Terminal horizon.
    r : float
        Risk-free rate.
    theta : float
        Market price of risk.

    Returns
    -------
    np.ndarray
        Conditional truncated moment, same shape as z_t.
    """
    tau = T - t
    tau_safe = max(float(tau), 1e-12)
    sigma_c = theta * np.sqrt(tau_safe)
    mu_c = -(r + 0.5 * theta ** 2) * tau_safe
    ln_z = np.log(z_t)
    mean_ln = ln_z + mu_c  # mean of ln Z(T) conditional on Z(t)=z_t

    scale = np.exp(k * mean_ln + 0.5 * k ** 2 * sigma_c ** 2)

    if np.isfinite(b) and b > 0.0:
        upper = norm.cdf((np.log(b) - mean_ln - k * sigma_c ** 2) / sigma_c)
    else:
        upper = np.ones_like(z_t)

    if a > 0.0:
        lower = norm.cdf((np.log(a) - mean_ln - k * sigma_c ** 2) / sigma_c)
    else:
        lower = np.zeros_like(z_t)

    return scale * (upper - lower)


# ---------------------------------------------------------------------------
# Internal helper: E[Z(T)*C_lambda(Z(T))*1_{a<Z(T)<=b} | Z(t)=z_t]
# ---------------------------------------------------------------------------

def _cond_expect_z_curved(
    lam: float,
    a: float,
    b: float,
    z_t: np.ndarray,
    t: float,
    T: float,
    params: ModelParams,
) -> np.ndarray:
    """
    Conditional expectation E[Z(T)*C_lambda(Z(T))*1_{a<Z(T)<=b} | Z(t)=z_t]
    where C_lambda(Z) = (K - w/n) + (1/n)*(lambda/n)^{-1/gamma}*Z^{-1/gamma}.

    Decompose:
        = (K - w/n) * E[Z(T)*1_{...}]
        + (1/n)*(lambda/n)^{-1/gamma} * E[Z(T)^{1-1/gamma}*1_{...}]
    """
    n, K, w, gamma = params.n, params.K, params.w, params.gamma
    r, theta = params.r, params.theta
    k = 1.0 - 1.0 / gamma
    term1 = (K - w / n) * _cond_trunc_moment(1.0, a, b, z_t, t, T, r, theta)
    term2 = (1.0 / n) * (lam / n) ** (-1.0 / gamma) * _cond_trunc_moment(k, a, b, z_t, t, T, r, theta)
    return term1 + term2


# ---------------------------------------------------------------------------
# Public: VaR-constrained interim firm value
# ---------------------------------------------------------------------------

def V_VaR_t(
    Z_t: Union[float, np.ndarray],
    t: float,
    sol: VaRSolution,
    params: ModelParams,
) -> np.ndarray:
    """
    VaR-constrained interim firm value V_VaR(t) at state Z_t and time t.

    Uses the martingale representation:
        V_VaR(t) = (1/Z_t) * E[Z(T)*V_VaR(T) | Z(t)] - lambda_VaR * h(t)

    The expectation is decomposed over the piecewise segments of V_VaR(T)
    according to the active case label stored in sol.

    For inactive cases (c, f, i), delegates to the benchmark formula V0_t.

    Parameters
    ----------
    Z_t : float or np.ndarray
        Current pricing-kernel value(s).
    t : float
        Current time in [0, T].
    sol : VaRSolution
        Solved VaR solution.
    params : ModelParams
        Model parameters.

    Returns
    -------
    np.ndarray
        Firm value(s) at time t.
    """
    Z_t = np.atleast_1d(np.asarray(Z_t, dtype=float))
    T, r, theta, delta = params.T, params.r, params.theta, params.delta
    lam = sol.lambda_VaR
    case = sol.case

    # Inactive cases: delegate to benchmark closed form
    if case in ('c', 'f', 'i'):
        from src.benchmark import BenchmarkSolution
        bench_equiv = BenchmarkSolution(
            xi_1=sol.xi_1, beta_1=sol.beta_1, lambda_0=sol.lambda_0,
            Z_0=params.n * sol.beta_1 / sol.lambda_0,
            default_prob=sol.default_prob, budget_residual=0.0,
        )
        return bench_V0_t(Z_t, t, bench_equiv, params)

    Z_1 = sol.Z_VaR_1
    V_bar = sol.V_bar
    ht = h_func(t, T, r, theta, delta)

    def E_ZV(z_arr: np.ndarray) -> np.ndarray:
        """E[Z(T)*V_VaR(T) | Z(t)=z_arr] summed over all segments."""
        if case == 'a':
            Zb2 = sol.Z_VaR_beta2
            seg1 = _cond_expect_z_curved(lam, 0.0, Zb2, z_arr, t, T, params)
            seg2 = V_bar * _cond_trunc_moment(1.0, Zb2, Z_1, z_arr, t, T, r, theta)
            return seg1 + seg2

        elif case == 'b':
            return _cond_expect_z_curved(lam, 0.0, Z_1, z_arr, t, T, params)

        elif case == 'd':
            Z2 = sol.Z_VaR_2
            seg1 = _cond_expect_z_curved(lam, 0.0, Z2, z_arr, t, T, params)
            seg2 = V_bar * _cond_trunc_moment(1.0, Z2, Z_1, z_arr, t, T, r, theta)
            return seg1 + seg2

        elif case == 'e':
            return _cond_expect_z_curved(lam, 0.0, Z_1, z_arr, t, T, params)

        elif case == 'g':
            Z2 = sol.Z_VaR_2
            seg1 = _cond_expect_z_curved(lam, 0.0, Z2, z_arr, t, T, params)
            seg2 = V_bar * _cond_trunc_moment(1.0, Z2, Z_1, z_arr, t, T, r, theta)
            return seg1 + seg2

        elif case == 'h':
            Z2 = sol.Z_VaR_2
            Zb1 = sol.Z_VaR_beta1
            seg1 = _cond_expect_z_curved(lam, 0.0, Z2, z_arr, t, T, params)
            seg2 = V_bar * _cond_trunc_moment(1.0, Z2, Z_1, z_arr, t, T, r, theta)
            seg3 = _cond_expect_z_curved(lam, Z_1, Zb1, z_arr, t, T, params)
            return seg1 + seg2 + seg3

        else:
            return np.zeros_like(z_arr)

    result = E_ZV(Z_t) / Z_t - lam * ht
    return result


# ---------------------------------------------------------------------------
# Public: VaR-constrained project volatility
# ---------------------------------------------------------------------------

def v_VaR_t(
    Z_t: Union[float, np.ndarray],
    t: float,
    sol: VaRSolution,
    params: ModelParams,
    dZ_rel: float = 1e-5,
) -> np.ndarray:
    """
    VaR-constrained project volatility v_VaR(t).

    Computed via the relation:
        v(t) = -theta * (dV(t)/dZ_t) * Z_t

    using central finite differences on V_VaR_t.

    Parameters
    ----------
    Z_t : float or np.ndarray
        Current pricing-kernel value(s).
    t : float
        Current time in [0, T].
    sol : VaRSolution
        Solved VaR solution.
    params : ModelParams
        Model parameters.
    dZ_rel : float
        Relative step size for finite differences (default 1e-5).

    Returns
    -------
    np.ndarray
        Project volatility at time t, same shape as Z_t.
    """
    Z_t = np.atleast_1d(np.asarray(Z_t, dtype=float))

    if sol.case in ('c', 'f', 'i'):
        # Use benchmark closed-form
        from src.benchmark import BenchmarkSolution
        bench_equiv = BenchmarkSolution(
            xi_1=sol.xi_1, beta_1=sol.beta_1, lambda_0=sol.lambda_0,
            Z_0=params.n * sol.beta_1 / sol.lambda_0,
            default_prob=sol.default_prob, budget_residual=0.0,
        )
        return bench_v0_t(Z_t, t, bench_equiv, params)

    Z_up = Z_t * (1.0 + dZ_rel)
    Z_dn = Z_t * (1.0 - dZ_rel)
    V_up = V_VaR_t(Z_up, t, sol, params)
    V_dn = V_VaR_t(Z_dn, t, sol, params)
    dV_dZ = (V_up - V_dn) / (2.0 * Z_t * dZ_rel)
    return -params.theta * dV_dZ * Z_t
