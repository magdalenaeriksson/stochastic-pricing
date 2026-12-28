"""
Download and load daily SMI closing prices (^SSMI, Yahoo Finance).

The prices are not stored in the repository. To recover them, run from the project root:
    python data/data.py
"""
from pathlib import Path
import pandas as pd
import yfinance as yf

DATA_FILE = Path(__file__).resolve().parent / "smi_daily.csv"

# Models are calibrated up to and including this day, and tested on the days after it.
CALIBRATION_END = "2021-12-31"

# Trading days missing from the Yahoo data (weekdays that are not Swiss public holidays, checked December 2026).
# They are not filled in: the return on the next available day then covers more than one trading day.
MISSING_DAYS = ["2021-01-04", "2021-01-22", "2021-02-15", "2021-02-17", "2021-03-03", "2021-05-05",
                "2021-05-11", "2021-05-25", "2021-05-31", "2021-06-10", "2021-07-05", "2024-02-19"]

def load_smi():
    """Return SMI daily closing prices (oldest first), downloading them if needed."""
    if not DATA_FILE.exists():
        smi = yf.download("^SSMI", start="2015-01-01", end="2026-01-01",
                          multi_level_index=False)
        if smi is None or smi.empty:
            raise RuntimeError("Download failed")
        smi["Close"].to_csv(DATA_FILE)
    return pd.read_csv(DATA_FILE, index_col=0, parse_dates=True)["Close"].sort_index()

def print_checks(prices:pd.Series):
    """Print basic checks of the price data."""
    returns = prices.pct_change(fill_method=None)
    gaps = prices.index.to_series().diff().dt.days

    print(f"rows: {len(prices)}, from {prices.index[0].date()} to {prices.index[-1].date()}")
    print(f"missing values: {prices.isna().sum()}, duplicate dates: {prices.index.duplicated().sum()}")
    print(f"rows per year: {prices.groupby(prices.index.year).size().to_dict()}")
    still_missing = [day for day in MISSING_DAYS if pd.Timestamp(day) not in prices.index]
    print(f"known missing trading days, not filled ({len(still_missing)}): {', '.join(still_missing)}")
    print(f"unchanged closes: {(returns == 0).sum()}")
    print("longest gaps between trading days (calendar days):")
    print(gaps.nlargest(5).astype(int).to_string(header=False))
    print("largest daily losses:")
    print(returns.nsmallest(8).map("{:.2%}".format).to_string(header=False))

if __name__ == "__main__":
    print_checks(load_smi())
