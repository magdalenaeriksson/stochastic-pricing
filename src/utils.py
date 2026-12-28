"""
Helper functions for data loading & preprocessing, and variance.
"""
import pandas as pd
import numpy as np

def realized_variance(S:np.ndarray, dt:float=1/252, window:int=21):
    """ compute log-returns and realized variance (rolling mean over `window` days)

    Only full windows are used, so v_t has window-1 fewer entries than log_returns
    and v_t[-1] belongs to the same day as log_returns[-1]. """
    S = np.asarray(S)
    log_returns = np.diff(np.log(S))
    v_raw = log_returns**2 / dt # log-returns per year (convention)
    v_t = pd.Series(v_raw).rolling(window).mean().to_numpy()[window-1:]
    return v_t, log_returns


def load_prices(path:str, price_col:str) -> np.ndarray:
    """ load historical price data from CSV file """
    df = pd.read_csv(path, thousands=",")

    if price_col not in df.columns:
        raise ValueError(f"column '{price_col}' not found in {path}"
                         f"available columns: {df.columns.tolist()}")
    
    prices = df[price_col].to_numpy(dtype=float)

    if prices.ndim != 1:
        raise ValueError("prices must be a 1D vector")
    
    return prices