import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Download SPY data
tickers = ["SPY"]
raw = yf.download(tickers, start="2008-01-01", end="2024-12-31")

# Use Adj Close if available, else Close
if "Adj Close" in raw.columns.get_level_values(0):
    data = raw["Adj Close"]
else:
    data = raw["Close"]

# 2. Martingale strategy function
def martingale_strategy(price_series, 
                        start_bet=100.0, 
                        win_threshold=0.01, 
                        loss_threshold=-0.01,
                        max_steps=10000):
    """
    price_series: pd.Series of daily close prices (index = dates)
    start_bet: initial bet size (in dollars)
    win_threshold: return >= this -> win (e.g. 0.01 = +1%)
    loss_threshold: return <= this -> loss (e.g. -0.01 = -1%)
    max_steps: safety cap for number of trading days
    """
    price = price_series.dropna().copy()

    # Daily returns from close to close, associated with today's bet
    ret = price.pct_change().shift(-1)  # use next day's move for today's bet
    ret = ret.dropna()
    price = price.loc[ret.index]

    bets = []
    pnls = []
    wealth = []
    cum_pnl = 0.0
    current_bet = start_bet
    current_wealth = 0.0

    for i, (date, r) in enumerate(ret.items()):
        if i >= max_steps:
            break

        bet = current_bet
        pnl = bet * r

        cum_pnl += pnl
        current_wealth += pnl

        bets.append(bet)
        pnls.append(pnl)
        wealth.append(current_wealth)

        # Decide next day's bet
        if r >= win_threshold:
            current_bet = start_bet      # win → reset
        elif r <= loss_threshold:
            current_bet = bet * 2        # loss → double
        else:
            current_bet = bet            # neither → keep same

    idx = ret.index[:len(bets)]
    results = pd.DataFrame({
        "price": price.loc[idx],
        "ret_next_day": ret.loc[idx],
        "bet": bets,
        "pnl": pnls,
        "cum_pnl": np.cumsum(pnls),
        "wealth": wealth,
    }, index=idx)

    return results

# 3. Run on SPY
price_spy = data["SPY"].dropna()

results_spy = martingale_strategy(
    price_spy,
    start_bet=100.0,
    win_threshold=0.01,   # +1%
    loss_threshold=-0.01  # -1%
)

print(results_spy.head())
print("Final wealth:", results_spy["wealth"].iloc[-1])
print("Max drawdown (in PnL):",
      results_spy["cum_pnl"].cummax().sub(results_spy["cum_pnl"]).max())
print("Max bet size:", results_spy["bet"].max())

# --- Sharpe ratio calculation ---

daily_pnl = results_spy["pnl"]

# If you want to think in returns with a notional capital:
capital = 10_000
daily_returns = daily_pnl / capital

mean_daily_ret = daily_returns.mean()
std_daily_ret = daily_returns.std()
sharpe = (mean_daily_ret / std_daily_ret) * (252 ** 0.5)

print("Mean daily return:", mean_daily_ret)
print("Daily return std:", std_daily_ret)
print("Annualized Sharpe ratio:", sharpe)

# 4. Plots
plt.figure(figsize=(10, 5))
results_spy["cum_pnl"].plot(label="Cumulative PnL")
plt.title("Martingale Strategy on SPY (Daily)")
plt.xlabel("Date")
plt.ylabel("PnL (USD)")
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
results_spy["bet"].plot(label="Bet size")
plt.title("Bet size over time")
plt.xlabel("Date")
plt.ylabel("Bet (USD)")
plt.legend()
plt.tight_layout()
plt.show()

#export
output_path = r"c:\Users\user\Desktop\py\martingale strategy\martingale_results_spy.xlsx"
results_spy.to_excel(output_path)

print("Saved to:", output_path)