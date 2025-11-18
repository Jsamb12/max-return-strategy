import matplotlib.pyplot as plt
import pandas as pd
from src.data import load_price_data

df = load_price_data()

# Adding returns and cumulative returns to the df
TICKERS = df.columns
for ticker in TICKERS:
    df[f"{ticker} ret"] = df[ticker].pct_change()
    df[f"{ticker} cum_ret"] = (1 + df[f"{ticker} ret"]).cumprod() - 1

# df_returns = pd.DataFrame()
# return_cols = [c for c in df.columns if c.endswith(" ret")]
# for col in return_cols:
#     df_returns[col.replace(" ret", "")] = df[col]

# print(df)

def plot_price(df: pd.DataFrame):
    plt.figure(figsize=(9,4))
    for ticker in TICKERS:
        plt.plot(df.index, df[ticker], label=ticker)

    plt.title("Stock price 2024")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_cum_return(df: pd.DataFrame):
    out = df.copy()
    for ticker in TICKERS:
        out[f"{ticker} ret"] = out[ticker].pct_change()
        out[f"{ticker} cum_ret"] = (1 + out[f"{ticker} ret"]).cumprod() - 1
    cum_returns = [c for c in out.columns if c.endswith(" cum_ret")]

    plt.figure(figsize=(9,4))

    for col in cum_returns:
        plt.plot(out.index, 100 * out[col], label=col.split()[0])
    plt.title("Stock price 2024")
    plt.xlabel("Date")
    plt.ylabel("Return %")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
