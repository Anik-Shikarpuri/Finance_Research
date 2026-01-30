import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import statsmodels.api as sm

# -----------------------------
# Config
# -----------------------------
start_date = "2004-01-01"
end_date = datetime.today().strftime("%Y-%m-%d")

# -----------------------------
# Download data
# -----------------------------
gold_df = yf.download("GLD", start=start_date, end=end_date, auto_adjust=False)
usd_df  = yf.download("UUP", start=start_date, end=end_date, auto_adjust=False)

def get_price(df):
    if isinstance(df.columns, pd.MultiIndex):
        return df["Adj Close"] if "Adj Close" in df.columns else df["Close"]
    else:
        return df["Adj Close"] if "Adj Close" in df.columns else df["Close"]

gold = get_price(gold_df)
usd  = get_price(usd_df)

# -----------------------------
# Combine & clean
# -----------------------------
df = pd.concat([gold, usd], axis=1)
df.columns = ["Gold", "USD"]
df.dropna(inplace=True)

# -----------------------------
# Plot normalized prices
# -----------------------------
df_norm = df / df.iloc[0] * 100

plt.figure(figsize=(12, 6))
plt.plot(df_norm.index, df_norm["Gold"], label="Gold (GLD)")
plt.plot(df_norm.index, df_norm["USD"], label="USD (UUP)")
plt.title("Gold vs USD (Normalized Prices)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =============================
# EVENT STUDY: Gold before USD stress
# =============================

# 1️⃣ Monthly data (macro horizon)
monthly_prices = df.resample("M").last()
monthly_returns = monthly_prices.pct_change().dropna()
monthly_returns.columns = ["Gold_ret", "USD_ret"]

# 2️⃣ USD stress definition (bottom 10% 3-month returns)
usd_3m_return = monthly_returns["USD_ret"].rolling(3).sum()
stress_threshold = usd_3m_return.quantile(0.10)

stress_events = usd_3m_return[usd_3m_return <= stress_threshold].index
print(f"\nUSD stress events detected: {len(stress_events)}")

# 3️⃣ Event window
pre_event = 6
post_event = 6
event_window = range(-pre_event, post_event + 1)

# 4️⃣ Collect gold returns around stress events
event_gold_returns = []

for event_date in stress_events:
    window = []
    for k in event_window:
        date = event_date + pd.DateOffset(months=k)
        if date in monthly_returns.index:
            window.append(monthly_returns.loc[date, "Gold_ret"])
        else:
            window.append(None)
    event_gold_returns.append(window)

event_gold_df = pd.DataFrame(event_gold_returns, columns=event_window)
avg_gold_response = event_gold_df.mean()

# 5️⃣ Plot event study
plt.figure(figsize=(10, 5))
plt.plot(avg_gold_response.index, avg_gold_response.values, marker="o")
plt.axvline(0, linestyle="--", color="black", label="USD Stress Event")
plt.axhline(0, linestyle="--", color="gray")
plt.title("Event Study: Gold Returns Around USD Stress Events")
plt.xlabel("Months Relative to USD Stress Event")
plt.ylabel("Average Gold Return")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()