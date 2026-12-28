import numpy as np
import pandas as pd
import pytest
from src.analysis import get_es, get_var
from src.backtest import christoffersen_test, forecast_var_es, kupiec_test, merton_var_es, normal_var_es
from src.models import GBMParams, MertonParams
from src.simulation import simulate_gbm, simulate_merton

DT = 1/252

def make_prices():
    params = MertonParams(mu=0.05, sigma=0.12, S0=100, lambda_j=20, mu_j=-0.01, sigma_j=0.02,
                          T=4, dt=DT, n_paths=1)
    _, S = simulate_merton(params, seed=3)
    return pd.Series(S[:, 0], index=pd.bdate_range("2019-01-01", periods=len(S)))

def test_forecasts_never_use_future_data():
    prices = make_prices()
    before = forecast_var_es(prices, "2021-12-31").drop(columns="return")

    # change all prices from day 50 of the test period onwards
    day = before.index[50]
    changed = prices.copy()
    changed.loc[day:] *= np.linspace(0.5, 2, len(changed.loc[day:]))
    after = forecast_var_es(changed, "2021-12-31").drop(columns="return")

    # the forecast for that day itself must not change, but the next one must
    pd.testing.assert_frame_equal(before.loc[:day], after.loc[:day])
    assert before["Heston_VaR_0.99"].iloc[51] != after["Heston_VaR_0.99"].iloc[51]

@pytest.mark.parametrize("alpha", [0.95, 0.99])
def test_exact_var_es_match_simulation(alpha):
    one_day = dict(S0=1, T=DT, dt=DT, n_paths=1_000_000)
    _, S = simulate_gbm(GBMParams(mu=0.05, sigma=0.2, **one_day), seed=1)
    r = np.log(S[1])
    assert normal_var_es(0.05, 0.2**2, DT, alpha) == pytest.approx((get_var(r, alpha), get_es(r, alpha)), rel=0.01)

    jumps = dict(mu=0.2, sigma=0.1, lambda_j=80, mu_j=-0.002, sigma_j=0.013)
    _, S = simulate_merton(MertonParams(**jumps, **one_day), seed=1)
    r = np.log(S[1])
    assert merton_var_es(**jumps, dt=DT, alpha=alpha) == pytest.approx((get_var(r, alpha), get_es(r, alpha)), rel=0.01)

def test_kupiec_on_known_counts():
    def p_value(k, n=1000):
        return kupiec_test(np.arange(n) < k, 0.01)

    assert p_value(10) == pytest.approx(1)          # exactly the expected number
    assert p_value(16) > 0.05 > p_value(17)         # upper limit of accepted counts
    assert p_value(5) > 0.05 > p_value(4)           # lower limit
    # by hand: 2 * [20 ln(0.02/0.01) + 980 ln(0.98/0.99)] = 7.827, p = 0.00515
    assert p_value(20) == pytest.approx(0.00515, abs=1e-4)

def test_christoffersen_detects_clusters():
    clustered, spread = np.zeros(1000, dtype=bool), np.zeros(1000, dtype=bool)
    clustered[500:510] = True
    spread[50::100] = True
    assert christoffersen_test(clustered) < 0.001
    assert christoffersen_test(spread) > 0.05
