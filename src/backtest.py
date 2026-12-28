"""
Backtest of 1-day VaR and ES forecasts with parameters fixed on the calibration period.

Conventions: VaR and ES are positive numbers (losses), as in src/analysis.py.
A breach is a day on which the log-return is below -VaR.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import xlogy
from scipy.stats import chi2, norm, poisson

from src.calibration import calibrate_gbm, calibrate_heston, calibrate_merton, forecast_variance
from src.models import HestonParams
from src.simulation import simulate_heston
from src.utils import realized_variance

ALPHAS = (0.95, 0.99)

def normal_var_es(mu:float, variance, dt:float, alpha:float):
    """ exact 1-day VaR and ES when the log-return is N((mu - variance/2) * dt, variance * dt) (GBM and Heston) """
    mean, std = (mu - 0.5 * variance) * dt, np.sqrt(variance * dt)
    z = norm.ppf(1 - alpha)
    return -(mean + std * z), -(mean - std * norm.pdf(z) / (1 - alpha))

def merton_var_es(mu:float, sigma:float, lambda_j:float, mu_j:float, sigma_j:float, dt:float, alpha:float,
                  max_jumps:int=20):
    """ exact 1-day VaR and ES under Merton: the log-return is normal given the number of jumps n """
    n = np.arange(max_jumps + 1)
    weight = poisson.pmf(n, lambda_j * dt)
    mean = (mu - 0.5 * sigma**2) * dt + n * mu_j
    std  = np.sqrt(sigma**2 * dt + n * sigma_j**2)

    q = brentq(lambda x: np.sum(weight * norm.cdf(x, mean, std)) - (1 - alpha), -1, 1)
    z = (q - mean) / std
    tail_mean = np.sum(weight * (mean * norm.cdf(z) - std * norm.pdf(z))) / (1 - alpha)
    return -q, -tail_mean

def forecast_var_es(prices:pd.Series, calibration_end:str="2021-12-31", dt:float=1/252, window:int=21) -> pd.DataFrame:
    """ forecast VaR and ES for each day after calibration_end

    All parameters are fitted on prices up to calibration_end. The GBM and Merton forecasts are constant.
    The Heston forecast changes daily, using the realized variance up to the day before.
    Returns a table with the observed log-return and one column per (model, measure, alpha). """
    calibration = prices.loc[:calibration_end].to_numpy()

    mu, sigma = calibrate_gbm(calibration, dt)
    merton_params = calibrate_merton(calibration, dt)
    kappa, theta, *_ = calibrate_heston(calibration, dt, window)

    # variance forecast for each day, made with data up to the day before
    v, log_returns = realized_variance(prices.to_numpy(), dt, window)
    v_forecast = pd.Series(forecast_variance(v[:-1], kappa, theta, dt), index=prices.index[window+1:])

    returns = pd.Series(log_returns, index=prices.index[1:])
    is_test = returns.index > pd.Timestamp(calibration_end)
    out = pd.DataFrame({"return": returns[is_test]})
    v_forecast = v_forecast.reindex(out.index)

    for alpha in ALPHAS:
        for model, (var, es) in (("GBM",    normal_var_es(mu, sigma**2, dt, alpha)),
                                 ("Merton", merton_var_es(*merton_params, dt, alpha)),
                                 ("Heston", normal_var_es(mu, v_forecast, dt, alpha))):
            out[f"{model}_VaR_{alpha}"] = var
            out[f"{model}_ES_{alpha}"]  = es

    return out

def simulate_heston_breaches(kappa:float, xi:float, theta:float=0.0245, rho:float=-0.18, mu:float=0.066,
                             n_series:int=1000, n_calibration:int=1748, n_test:int=1003, n_burn_in:int=252,
                             dt:float=1/252, window:int=21, seed:int=42) -> pd.DataFrame:
    """ run the Heston backtest on simulated Heston markets WITHOUT jumps (xi = 0 gives constant volatility)

    Each series is calibrated and tested in the same way as the SMI, with periods of the same length.
    Returns one row per series: the estimated speed and vol-of-vol, and the number of breaches. """
    n_days = n_burn_in + n_calibration + n_test
    params = HestonParams(mu=mu, kappa=kappa, theta=theta, xi=xi, rho=rho, S0=100, v0=theta,
                          T=(n_days + 0.5) * dt, dt=dt, n_paths=n_series) # + 0.5: avoids rounding down to one day less
    _, S, _ = simulate_heston(params, seed)
    S = S[n_burn_in:] # the first year only serves to get a random starting variance

    rows = []
    for prices in S.T:
        calibration = prices[:n_calibration+1]
        mu_hat, _ = calibrate_gbm(calibration, dt)
        kappa_hat, theta_hat, xi_hat, *_ = calibrate_heston(calibration, dt, window)

        v, log_returns = realized_variance(prices, dt, window)
        v_forecast = forecast_variance(v[:-1], kappa_hat, theta_hat, dt)[-n_test:]
        row = {"speed": kappa_hat, "vol-of-vol": xi_hat}
        for alpha in ALPHAS:
            var, _ = normal_var_es(mu_hat, v_forecast, dt, alpha)
            row[f"breaches_{alpha}"] = int(np.sum(log_returns[-n_test:] < -var))
        rows.append(row)
    return pd.DataFrame(rows)

def kupiec_test(breaches:np.ndarray, p:float):
    """ p-value for the hypothesis that breaches happen with probability p (right number of breaches) """
    n, k = len(breaches), int(np.sum(breaches))
    loglik = lambda q: xlogy(k, q) + xlogy(n - k, 1 - q)
    return float(chi2.sf(2 * (loglik(k / n) - loglik(p)), df=1))

def christoffersen_test(breaches:np.ndarray):
    """ p-value for the hypothesis that a breach is equally likely after a breach day and after a normal day
        (no clustering). Only compares neighbouring days, so it can miss clusters with gaps in between """
    b = np.asarray(breaches, dtype=int)
    before, after = b[:-1], b[1:]
    n = np.array([[np.sum((before == i) & (after == j)) for j in (0, 1)] for i in (0, 1)])

    if n[1].sum() == 0 or n[:, 1].sum() == 0:
        return np.nan # no breaches to compare

    loglik = lambda n0, n1, q: xlogy(n1, q) + xlogy(n0, 1 - q)
    separate = sum(loglik(n[i, 0], n[i, 1], n[i, 1] / n[i].sum()) for i in (0, 1))
    pooled = loglik(n[:, 0].sum(), n[:, 1].sum(), n[:, 1].sum() / n.sum())
    return float(chi2.sf(2 * (separate - pooled), df=1))

def quantile_loss(returns:np.ndarray, var:np.ndarray, alpha:float):
    """ mean quantile loss of a VaR forecast (lower is better) """
    p, error = 1 - alpha, np.asarray(returns) + np.asarray(var)
    return float(np.mean(error * (p - (error < 0))))

def summarize_backtest(forecasts:pd.DataFrame, models=("GBM", "Merton", "Heston")) -> pd.DataFrame:
    """ one row per confidence level and model """
    r = forecasts["return"]
    rows = []
    for alpha in ALPHAS:
        for model in models:
            var, es = (forecasts[f"{model}_{measure}_{alpha}"] for measure in ("VaR", "ES"))
            breach = r < -var
            rows.append({
                "alpha": alpha,
                "model": model,
                "breaches": int(breach.sum()),
                "expected": (1 - alpha) * len(r),
                "Kupiec p": kupiec_test(breach, 1 - alpha),
                "breach pairs": int((breach & breach.shift(fill_value=False)).sum()), # breaches on neighbouring days
                "Christoffersen p": christoffersen_test(breach),
                "quantile loss": quantile_loss(r, var, alpha),
                "mean loss on breach": -r[breach].mean(),
                "mean ES on breach": es[breach].mean(),
            })
    return pd.DataFrame(rows).set_index(["alpha", "model"])
