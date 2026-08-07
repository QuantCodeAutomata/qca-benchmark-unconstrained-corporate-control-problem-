"""
Pricing-kernel distribution helpers for the corporate control model.

The pricing kernel satisfies

    dZ / Z = -r dt - theta dW,    Z(0) = 1,

so that

    ln Z(T) | Z(t)=z_t  ~  N(ln z_t + mu(t,T),  sigma(t,T)^2)

with

    mu(t,T)    = -(r + 0.5*theta^2) * (T - t)
    sigma(t,T) =  theta * sqrt(T - t).

Equivalently, starting from Z(t)=1 (the normalised kernel):

    Z(T)  ~  LogNormal(mu, sigma^2),
    mu    = -(r + 0.5*theta^2)*T,
    sigma =  theta*sqrt(T).

All functions operating on the full-horizon kernel use t=0 normalisation.
Functions that accept a current time t compute the conditional distribution
given Z(t) = 1.
"""

from typing import Union
import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Conditional moments of ln Z(T) given Z(t) = 1
# ---------------------------------------------------------------------------

def z_mean(t: float, T: float, r: float, theta: float) -> float:
    """
    Mean of ln Z(T) given Z(t) = 1.

        E[ln Z(T) | Z(t)=1] = -(r + 0.5*theta^2) * (T - t).

    Parameters
    ----------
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
    float
        Conditional mean of ln Z(T).
    """
    return -(r + 0.5 * theta ** 2) * (T - t)


def z_var(t: float, T: float, theta: float) -> float:
    """
    Variance of ln Z(T) given Z(t) = 1.

        Var[ln Z(T) | Z(t)=1] = theta^2 * (T - t).

    Parameters
    ----------
    t : float
        Current time.
    T : float
        Terminal horizon.
    theta : float
        Market price of risk.

    Returns
    -------
    float
        Conditional variance of ln Z(T).
    """
    return theta ** 2 * (T - t)


# ---------------------------------------------------------------------------
# CDF and quantile of Z(T) given Z(t) = 1
# ---------------------------------------------------------------------------

def F_Z(
    z: Union[float, np.ndarray],
    t: float,
    T: float,
    r: float,
    theta: float,
) -> Union[float, np.ndarray]:
    """
    CDF of Z(T) given Z(t) = 1.

        P(Z(T) <= z | Z(t)=1) = Phi((ln z - mu) / sigma)

    where mu = z_mean(t, T, r, theta) and sigma = sqrt(z_var(t, T, theta)).

    Parameters
    ----------
    z : float or np.ndarray
        Threshold value(s).  Must be positive.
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
    float or np.ndarray
        CDF value(s) in [0, 1].
    """
    mu = z_mean(t, T, r, theta)
    sigma = np.sqrt(z_var(t, T, theta))
    return norm.cdf((np.log(z) - mu) / sigma)


def F_Z_inv(
    p: Union[float, np.ndarray],
    t: float,
    T: float,
    r: float,
    theta: float,
) -> Union[float, np.ndarray]:
    """
    Inverse CDF (quantile function) of Z(T) given Z(t) = 1.

        F_Z^{-1}(p) = exp(mu + sigma * Phi^{-1}(p))

    Parameters
    ----------
    p : float or np.ndarray
        Probability level(s) in (0, 1).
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
    float or np.ndarray
        Quantile(s) of Z(T).
    """
    mu = z_mean(t, T, r, theta)
    sigma = np.sqrt(z_var(t, T, theta))
    return np.exp(mu + sigma * norm.ppf(p))


# ---------------------------------------------------------------------------
# Truncated lognormal moments
# ---------------------------------------------------------------------------

def lognormal_trunc_expect(
    a: float,
    b: float,
    mu: float,
    sigma: float,
) -> float:
    """
    Truncated first moment  E[Z * 1_{a <= Z <= b}]  for Z ~ LogNormal(mu, sigma^2).

    Uses the closed-form identity

        E[Z * 1_{a<=Z<=b}] = exp(mu + sigma^2/2)
                             * [Phi((ln b - mu - sigma^2)/sigma)
                                - Phi((ln a - mu - sigma^2)/sigma)]

    with the boundary conventions:
        Phi((ln 0 - ...) / sigma) = 0   (lower limit at 0 or below)
        Phi((ln inf - ...) / sigma) = 1 (upper limit at +inf)

    Parameters
    ----------
    a : float
        Lower truncation bound.  Pass 0.0 (or any non-positive value) to
        indicate no lower bound.
    b : float
        Upper truncation bound.  Pass np.inf for no upper bound.
    mu : float
        Mean of ln Z.
    sigma : float
        Standard deviation of ln Z.  Must be positive.

    Returns
    -------
    float
        E[Z * 1_{a <= Z <= b}].
    """
    scale = np.exp(mu + 0.5 * sigma ** 2)

    if np.isfinite(b) and b > 0.0:
        upper = norm.cdf((np.log(b) - mu - sigma ** 2) / sigma)
    else:
        upper = 1.0

    if a > 0.0:
        lower = norm.cdf((np.log(a) - mu - sigma ** 2) / sigma)
    else:
        lower = 0.0

    return scale * (upper - lower)


def lognormal_trunc_prob(
    a: float,
    b: float,
    mu: float,
    sigma: float,
) -> float:
    """
    Truncated probability  P(a <= Z <= b)  for Z ~ LogNormal(mu, sigma^2).

        P(a <= Z <= b) = Phi((ln b - mu)/sigma) - Phi((ln a - mu)/sigma)

    with boundary conventions analogous to :func:`lognormal_trunc_expect`.

    Parameters
    ----------
    a : float
        Lower truncation bound.  Pass 0.0 for no lower bound.
    b : float
        Upper truncation bound.  Pass np.inf for no upper bound.
    mu : float
        Mean of ln Z.
    sigma : float
        Standard deviation of ln Z.  Must be positive.

    Returns
    -------
    float
        P(a <= Z <= b) in [0, 1].
    """
    if np.isfinite(b) and b > 0.0:
        upper = norm.cdf((np.log(b) - mu) / sigma)
    else:
        upper = 1.0

    if a > 0.0:
        lower = norm.cdf((np.log(a) - mu) / sigma)
    else:
        lower = 0.0

    return upper - lower
