from src.data import load_price_data
from src.simple_strategy import best_single_trade
from src.optimal_strategy import find_optimal_plan
from src.plot import plot_price, plot_cum_return

def run():
    df = load_price_data()
    print("\nData Loaded.", df.shape)
    print("Tickers:", list(df.columns))
    plot_price(df)
    plot_cum_return(df)

    starting_capital = 1_000_000.0

    # Best single trade:
    one = best_single_trade(df)
    one_final = starting_capital * one.growth

    print("\n======== Best single trade (one buy, one sell) ========")
    print(f"Stock:      {one.ticker}")
    print(f"Buy date:   {one.buy_date.date()}")
    print(f"Sell date:  {one.sell_date.date()}")
    print(f"Growth:     X{one.growth:.4f}")
    print(f"\nIf you start with $1,000,000 and do ONLY this trade:")
    print(f"Final value: ${one_final:,.2f}")

    # Best plan with up to 5 trades
    plan = find_optimal_plan(df, max_trades=5, starting_capital=starting_capital)

    print("\n========= Optimal plan with up to 5 trades =========")
    print(f"Starting capital: ${plan.starting_capital:,.2f}")
    print(f"Ending capital:   ${plan.ending_capital:,.2f}")
    print(f"Total multiplier: x{plan.ending_capital / plan.starting_capital:.4f}")
    print(f"Trades used:      {len(plan.trades)}\n")

    for idx, t in enumerate(plan.trades, start=1):
        print(
            f"Trade {idx}:"
            f" {t.buy_date.date()} -> {t.sell_date.date()} in {t.ticker}, "
            f"growth x{t.growth:.4f}"
        )

if __name__ == "__main__":
    run()