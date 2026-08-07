import numpy as np
import pandas as pd
import pytest
from src.benchmark import ModelParams
from src.sensitivity import sensitivity_delta, sensitivity_n, sensitivity_w, summarize_sensitivity

params = ModelParams()


def test_sensitivity_delta_count():
    results = sensitivity_delta([0.05, 0.1, 0.15], params)
    assert len(results) == 3


def test_sensitivity_delta_positive_lambda():
    results = sensitivity_delta([0.05, 0.1, 0.2], params)
    assert all(r['lambda_0'] > 0 for r in results)


def test_sensitivity_n_xi1_varies():
    results = sensitivity_n([0.02, 0.05, 0.08], params)
    xi1s = [r['xi_1'] for r in results]
    assert not all(abs(xi1s[i] - xi1s[0]) < 1e-10 for i in range(1, len(xi1s)))


def test_sensitivity_w_positive_lambda():
    # w=0.0 is undefined for CRRA (0^{-gamma} diverges); use w>0 values only
    results = sensitivity_w([0.005, 0.02, 0.05], params)
    assert all(r['lambda_0'] > 0 for r in results)


def test_summarize_dataframe():
    results = sensitivity_delta([0.05, 0.1], params)
    df = summarize_sensitivity(results)
    assert isinstance(df, pd.DataFrame)
    assert 'sweep_value' in df.columns and 'xi_1' in df.columns


def test_V_T_bench_non_negative():
    results = sensitivity_delta([0.05, 0.1], params)
    for r in results:
        assert np.all(r['V_T_bench'] >= 0)
