import numpy as np
import pytest
from src.utils import crra_utility, crra_marginal, crra_inverse_marginal, h_func


def test_crra_utility_nonzero():
    assert crra_utility(1.0, 1.5) != 0


def test_crra_marginal_positive():
    assert crra_marginal(1.0, 1.5) > 0


def test_crra_inverse_marginal_roundtrip():
    for x in [0.5, 1.0, 2.0, 5.0]:
        y = crra_marginal(x, 1.5)
        x_back = crra_inverse_marginal(y, 1.5)
        assert abs(x_back - x) < 1e-10, f'x={x} y={y} x_back={x_back}'


def test_crra_utility_increasing():
    xs = np.linspace(0.1, 5.0, 100)
    us = np.array([crra_utility(x, 1.5) for x in xs])
    assert np.all(np.diff(us) > 0)


def test_h_func_positive():
    h = h_func(0.0, 1.0, 0.05, 0.4, 0.1)
    assert h > 0


def test_h_func_decreasing_in_t():
    h0 = h_func(0.0, 1.0, 0.05, 0.4, 0.1)
    h05 = h_func(0.5, 1.0, 0.05, 0.4, 0.1)
    assert h0 > h05


def test_h_func_zero_at_T():
    h = h_func(1.0, 1.0, 0.05, 0.4, 0.1)
    assert abs(h) < 1e-12
