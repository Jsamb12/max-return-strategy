# src/data.py
from datetime import datetime

import pandas as pd
import yfinance as yf

TICKERS = ["AAPL", "MSFT", "GOOG", "AMZN"]


def load_price_data(start: str = "2024-01-01", end: str = "2024-12-31") -> pd.DataFrame:
    """
    Download (adjusted) close prices for AAPL, MSFT, GOOG, AMZN.

    Returns a DataFrame:
        index   = trading dates
        columns = ['AAPL', 'MSFT', 'GOOG', 'AMZN']
    """

    # One call for all tickers
    # Prices are adjusted to include splits
    data = yf.download(
        TICKERS,
        start=start,
        end=end,
        auto_adjust=True,   # 'Close' is already adjusted
        progress=False,
    )

    # This checks what columns the data has been sorted into
    # print("RAW COLUMNS:", data.columns)

    # We have a MultiIndex since we have multiple tickers:
    if isinstance(data.columns, pd.MultiIndex):
        # First level = price field (Open/High/Low/Close/Volume)
        first_levels = data.columns.get_level_values(0)
        # Ensuring that we can get the close prices for every stock
        if "Close" not in first_levels:
            raise RuntimeError(
                f"'Close' not found in first-level columns: {list(first_levels)}"
            )

        # This picks the whole 'Close' block -> columns become the tickers
        prices = data["Close"]

    else:
        # This is rare but prob best to include anyway
        if "Close" not in data.columns:
            raise RuntimeError(
                f"'Close' not in columns: {list(data.columns)}"
            )
        prices = data[["Close"]]
        # If we ever hit this branch, we only downloaded one ticker,
        # so just call it the first ticker in TICKERS
        prices.columns = [TICKERS[0]]

    # Removing the rows which do not have prices i.e. weekends and bank holidays.
    prices = prices.dropna(how="any").sort_index()

    return prices
