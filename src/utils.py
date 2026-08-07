"""
CRRA utility functions and auxiliary helpers for the corporate control model.

Baseline parameters
-------------------
T=1, r=0.05, theta=0.4, V0=1, delta=0.1, K=1, n=0.05, w=0.02, gamma=1.5
"""

from typing import Union
import numpy as np


def crra_utility(x: Union[float, np.ndarray], gamma: float) -> Union[float, np.ndarray]:
    """
    CRRA utility  U(x) = x^(1-gamma) / (1-gamma).

    Parameters
    ----------
    x : float or np.ndarray
        Consumption / wealth level.  Must be strictly positive.
    gamma : float
        Coefficient of relative risk aversion.  Must differ from 1.

    Returns
    -------
    float or np.ndarray
        Utility value(s).  Negative for gamma > 1.
    """
    return x ** (1.0 - gamma) / (1.0 - gamma)


def crra_uprime(x: Union[float, np.ndarray], gamma: float) -> Union[float, np.ndarray]:
    """
    Marginal CRRA utility  U'(x) = x^(-gamma).

    Parameters
    ----------
    x : float or np.ndarray
        Consumption / wealth level.  Must be strictly positive.
    gamma : float
        Coefficient of relative risk aversion.

    Returns
    -------
    float or np.ndarray
        Marginal utility value(s).  Strictly positive and decreasing in x.
    """
    return x ** (-gamma)


crra_marginal = crra_uprime


def crra_inverse_marginal(y: Union[float, np.ndarray], gamma: float) -> Union[float, np.ndarray]:
    """
    Inverse marginal utility  I(y) = (U')^{-1}(y) = y^(-1/gamma).

    Solves U'(x) = y, i.e. x^{-gamma} = y, yielding x = y^{-1/gamma}.

    Parameters
    ----------
    y : float or np.ndarray
        Marginal-utility level.  Must be strictly positive.
    gamma : float
        Coefficient of relative risk aversion.

    Returns
    -------
    float or np.ndarray
        Optimal consumption / wealth level corresponding to shadow price y.
    """
    return y ** (-1.0 / gamma)


def h_func(t: float, T: float, r: float, theta: float, delta: float) -> float:
    """
    Auxiliary function h(t) from the continuous extraction-cost integral.

    Defined as:

        h(t) = delta^2 / (theta^2 - 2r)
               * [exp((theta^2-2r)*T) - exp((theta^2-2r)*t)]   if theta^2 != 2r,

        h(t) = delta^2 * (T - t)                                if theta^2 == 2r.

    The function arises when evaluating E[integral_t^T delta^2 Z(s)^2 ds / Z(t)^2]
    under the pricing-kernel dynamics, and enters the budget constraint through
    the Lagrangian multiplier term.

    Parameters
    ----------
    t : float
        Current time in [0, T].
    T : float
        Terminal horizon.
    r : float
        Risk-free interest rate.
    theta : float
        Market price of risk (constant Sharpe ratio).
    delta : float
        Extraction-cost scaling parameter.

    Returns
    -------
    float
        Value of h(t).  Non-negative when t <= T.
    """
    exponent = theta ** 2 - 2.0 * r
    if abs(exponent) < 1e-12:
        return delta ** 2 * (T - t)
    return delta ** 2 / exponent * (np.exp(exponent * T) - np.exp(exponent * t))
