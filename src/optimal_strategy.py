# src/optimal_strategy.py
from dataclasses import dataclass
from typing import List, Tuple

import math
import pandas as pd


@dataclass
class IntervalTrade:
    ticker: str
    buy_date: pd.Timestamp
    sell_date: pd.Timestamp
    growth: float  # multiplier P_sell / P_buy


@dataclass
class OptimalPlan:
    starting_capital: float
    ending_capital: float
    log_growth: float
    trades: List[IntervalTrade]


def _precompute_best_logs(df: pd.DataFrame) -> Tuple[List[pd.Timestamp], List[str], List[List[float]], List[List[int]]]:
    """
    For every pair of dates (i,j) with i<j, compute:

      best_log[i][j]   = max over stocks s of log(P_s[j] / P_s[i])
      best_stock[i][j] = index of stock achieving that max

    Returns:
      dates, tickers, best_log, best_stock_idx
    """
    dates = list(df.index)
    tickers = list(df.columns)
    prices = df.values

    n = len(dates)
    m = len(tickers)

    # Initialise 2D arrays with -inf / -1
    best_log = [[float("-inf")] * n for _ in range(n)]
    best_stock_idx = [[-1] * n for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            best_val = float("-inf")
            best_idx = -1
            for s in range(m):
                g = prices[j, s] / prices[i, s]
                val = math.log(g)
                if val > best_val:
                    best_val = val
                    best_idx = s
            best_log[i][j] = best_val
            best_stock_idx[i][j] = best_idx

    return dates, tickers, best_log, best_stock_idx


def find_optimal_plan(
    df: pd.DataFrame,
    max_trades: int = 5,
    starting_capital: float = 1_000_000.0,
) -> OptimalPlan:
    """
    Find up to `max_trades` trades that maximise final wealth,
    assuming you can go all-in into whichever stock has the best
    performance in each interval.

    Returns an OptimalPlan containing the trade list and final capital.
    """
    dates, tickers, best_log, best_stock_idx = _precompute_best_logs(df)
    n = len(dates)

    # dp[k][j] = best log-wealth if we have done exactly k trades and the last trade ends (sells)
    # on day j
    dp = [[float("-inf")] * n for _ in range(max_trades + 1)]
    # back[k][j] = buy index i used for the k-th trade that ends at j
    back_buy = [[-1] * n for _ in range(max_trades + 1)]

    # 0 trades: log-wealth = 0 (starting capital) regardless of day,
    # but we don't store it in dp; we'll handle it via best_prev.
    # So dp[0][:] stays at -inf (no "last trade ends at j") but
    # best_prev for k=1 will just be 0.
    #
    #
    for k in range(1, max_trades + 1):
        # best_prev[i] = best log-wealth we can have up to day i with k-1 trades
        # The best prev when k=1 is 0 as there was no previous trade
        best_prev = [0.0] * n  # for k=1 this is correct (no prior trades => log 1 = 0, since 1 is our multiplier)

        # These are the cases where we have done some trades before.
        # We want to place the k-th trade after some prefix of trades that happened earlier
        if k > 1:
            # prefix max over dp[k-1]
            # dp[k-1][0] is the best log-wealth you can get by doing exactly k-1 trades
            # If we want to do the k-th trade on day i, then prev k-1 trades must finish on or before day i
            # Hence, for a given i, the best log-wealth is max(dp[k-1][0], dp[k-1][1]...dp[k-1][i])
            #
            best_prev[0] = dp[k - 1][0]
            # The best for each day is compared to the value for dp at that index and the max is taken
            # This array contains the best possible log-wealth from doing k-1 trades
            for i in range(1, n):
                best_prev[i] = max(best_prev[i - 1], dp[k - 1][i])

        # Now fill dp[k][j]
        # Fix the sell day j for the k-th trade
        # To decide this, we'll try all possible buy days i with i < j, see what total log-wealth that gives, pick best i
        # best_val stores best log-wealth for (k,j) combo
        # best_i will store the buy day i that produces that best value
        for j in range(n):
            best_val = float("-inf")
            best_i = -1

            # try all possible buy dates i<j
            # Now we loop over possible buy dates, ignoring impossible intervals
            for i in range(j):
                if best_log[i][j] == float("-inf"):
                    continue
                # Compute the total log-wealth if we buy on day i adn sell on j
                # best_prev[i] is best log-wealth from first k-1 trades
                # best_log is from _precompute
                # candidate cand is log wealth after doing k-1 trades up to i then k-th trade from i to j
                # This is computed for every i < j
                cand = best_prev[i] + best_log[i][j]
                if cand > best_val:
                    best_val = cand
                    best_i = i

            # best_val == log-wealth achievable with k trades ending on day j
            # best_i is the buy day that gives the best result

            # Store the results in our tables
            # dp[k][j] holds the numerical value of the best log-wealth using k trades ending on day j
            dp[k][j] = best_val

            # This holds the buy day i for that last trade -- will use later to reconstruct actual list of trades
            back_buy[k][j] = best_i

            # The j loop moves on to the next day. When it ends, we've filled the whole row dp[k][:]

    # Find best over k<=max_trades and all j
    # Baseline is do nothing -- no trades
    best_k = 0
    best_j = 0
    best_val = 0.0  # doing 0 trades (log 1) is always an option

    # Scan every entry in dp where k ≥ 1
    # if dp[k][j] is better than the current best_val, update best_val, k and j
    # At the end, we get the log of the overall best multiplier, how many tradesn and which day trade ends
    # if all trades are bad, best_val stays at 0: don't trade at all
    for k in range(1, max_trades + 1):
        for j in range(n):
            if dp[k][j] > best_val:
                best_val = dp[k][j]
                best_k = k
                best_j = j

    # Reconstruct trades from back_buy
    trades: List[IntervalTrade] = []
    k = best_k # how many trades we actually used
    j = best_j # when the last trade ends

    while k > 0 and j >= 0:
        # look up buy day index for k-th trade, if it ends on day j
        # if i == -1, no valid trade that ends exactly at j with k trades, so move along
        i = back_buy[k][j]
        if i == -1:
            # No valid trade ended here; move left
            j -= 1
            continue

        # best_stock_idx tells us which stock gave the best growth for that interval
        # ticker is the name of the stock
        stock_idx = best_stock_idx[i][j]
        ticker = tickers[stock_idx]
        growth = math.exp(best_log[i][j])

        trades.append(
            IntervalTrade(
                ticker=ticker,
                buy_date=dates[i],
                sell_date=dates[j],
                growth=growth,
            )
        )

        # Move to previous trade: it must end on or before day i
        k -= 1
        j = i

    trades.reverse()

    # Compute final capital
    final_multiplier = math.exp(best_val)
    ending_capital = starting_capital * final_multiplier

    return OptimalPlan(
        starting_capital=starting_capital,
        ending_capital=ending_capital,
        log_growth=best_val,
        trades=trades,
    )