from dataclasses import dataclass

import pandas as pd

@dataclass
class SingleTrade:
    ticker: str
    buy_date: pd.Timestamp
    sell_date: pd.Timestamp
    growth: float

def best_single_trade(df: pd.DataFrame) -> SingleTrade:
    """
    Find the single best trade:
    - choose one stock
    - one buy date
    - one later sell date
    to maximise the price ratio (P_sell / P_buy).

    df: Dataframe with index = dates, columns = tickers, values = close prices.
    """

    tickers = list(df.columns)
    dates = df.index
    prices = df.values # 2D numpy array [row=date, col=ticker]

    n_dates = len(dates)
    n_tickers = len(tickers)

    # Start with a do nothing trade
    best = SingleTrade(
        ticker=tickers[0],
        buy_date=dates[0],
        sell_date=dates[0],
        growth=1.0,
    )

    for t_idx, ticker in enumerate(tickers):
        for i in range(n_dates):
            buy_price = prices[i, t_idx]
            for j in range(i + 1, n_dates):
                sell_price = prices[j, t_idx]
                g = sell_price / buy_price
                if g > best.growth:
                    best = SingleTrade(
                        ticker=ticker,
                        buy_date=dates[i],
                        sell_date=dates[j],
                        growth=g,
                    )
    return best