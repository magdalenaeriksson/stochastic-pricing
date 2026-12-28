import numpy as np
import pytest
from src.calibration import calibrate_heston, calibrate_merton, fit_variance_to_ou
from src.models import GBMParams, MertonParams
from src.simulation import simulate_gbm, simulate_merton

DT = 1/252

def test_merton_recovers_known_parameters():
    params = MertonParams(mu=0.05, sigma=0.12, S0=100, lambda_j=20, mu_j=-0.01, sigma_j=0.02,
                          T=40, dt=DT, n_paths=1)
    _, S = simulate_merton(params, seed=1)
    _, sigma, lambda_j, mu_j, sigma_j = calibrate_merton(S[:, 0], DT)

    assert sigma    == pytest.approx(0.12,  rel=0.05)
    assert lambda_j == pytest.approx(20,    rel=0.3)
    assert mu_j     == pytest.approx(-0.01, abs=0.004)
    assert sigma_j  == pytest.approx(0.02,  rel=0.2)

def test_vol_of_vol_recovered_when_variance_is_observed():
    """ checks the sqrt(mean variance) factor in the estimate of xi """
    kappa, theta, xi = 5.0, 0.04, 0.3
    rng = np.random.default_rng(1)
    v = np.full(20000, theta)
    for t in range(1, len(v)):
        v[t] = v[t-1] + kappa * (theta - v[t-1]) * DT + xi * np.sqrt(v[t-1] * DT) * rng.standard_normal()

    assert fit_variance_to_ou(v, DT)[2] == pytest.approx(xi, rel=0.05)

def test_heston_window_effect_on_constant_volatility_data():
    """ documents a known limitation: xi is not zero for GBM data, and larger for short windows """
    _, S = simulate_gbm(GBMParams(mu=0.05, sigma=0.17, S0=100, T=7, dt=DT, n_paths=1), seed=1)
    xi_21, xi_5 = (calibrate_heston(S[:, 0], DT, window)[2] for window in (21, 5))
    assert 0.1 < xi_21 < xi_5
