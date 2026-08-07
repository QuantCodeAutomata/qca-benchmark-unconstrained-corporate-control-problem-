import numpy as np
import pytest
from src.distributions import F_Z, F_Z_inv
from src.benchmark import ModelParams

params = ModelParams()


def test_F_Z_monotone():
    z_vals = np.linspace(0.01, 5.0, 100)
    cdf = np.array([F_Z(z, 0.0, params.T, params.r, params.theta) for z in z_vals])
    assert np.all(np.diff(cdf) >= 0)


def test_F_Z_bounds():
    assert F_Z(1e-8, 0.0, params.T, params.r, params.theta) < 0.01
    assert F_Z(100.0, 0.0, params.T, params.r, params.theta) > 0.99


def test_F_Z_inv_roundtrip():
    for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
        z = F_Z_inv(p, 0.0, params.T, params.r, params.theta)
        p_back = F_Z(z, 0.0, params.T, params.r, params.theta)
        assert abs(p_back - p) < 1e-8, f'p={p} -> z={z} -> p_back={p_back}'


def test_F_Z_inv_monotone():
    probs = np.linspace(0.05, 0.95, 50)
    z_vals = np.array([F_Z_inv(p, 0.0, params.T, params.r, params.theta) for p in probs])
    assert np.all(np.diff(z_vals) >= 0)
