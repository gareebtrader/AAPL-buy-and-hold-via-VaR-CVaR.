# ==========================================
# EPAT Mini Project: VaR & CVaR
# Normal vs Student-t Monte Carlo
# Author: Harsh Singh
# ==========================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import norm, t


# ------------------------------------------
# 1. DOWNLOAD & PREPARE DATA
# ------------------------------------------
TICKER = "AAPL"
START_DATE = "2019-01-01"
END_DATE = "2025-01-01"

df = yf.download(TICKER, start=START_DATE, end=END_DATE, progress=False)

# Flatten MultiIndex if present
if isinstance(df.columns, pd.MultiIndex):
    df.columns = [col[0] for col in df.columns]

prices = df["Close"].dropna()

log_returns = np.log(prices / prices.shift(1)).dropna()
returns = np.asarray(log_returns).ravel()


# ------------------------------------------
# 2. DISTRIBUTION STATISTICS
# ------------------------------------------
mu = float(np.mean(returns))
sigma = float(np.std(returns))
skew = float(pd.Series(returns).skew())
kurt = float(pd.Series(returns).kurtosis())  # excess kurtosis

print("\nReturn Statistics")
print("-----------------")
print(f"Mean       : {mu:.6f}")
print(f"Volatility : {sigma:.6f}")
print(f"Skewness   : {skew:.4f}")
print(f"Kurtosis   : {kurt:.4f} (excess)")


# ------------------------------------------
# 3. HISTORICAL VAR & CVAR
# ------------------------------------------
CONF = 0.95

hist_var = np.percentile(returns, (1 - CONF) * 100)
hist_cvar = returns[returns <= hist_var].mean()

print("\nHistorical Risk Measures (95%)")
print("------------------------------")
print(f"Historical VaR  : {hist_var:.4%}")
print(f"Historical CVaR : {hist_cvar:.4%}")


# ------------------------------------------
# 4. NORMAL MONTE CARLO
# ------------------------------------------
N_SIM = 100_000

normal_sim = np.random.normal(mu, sigma, N_SIM)

norm_var = np.percentile(normal_sim, (1 - CONF) * 100)
norm_cvar = normal_sim[normal_sim <= norm_var].mean()

print("\nNormal Monte Carlo (95%)")
print("------------------------")
print(f"MC Normal VaR  : {norm_var:.4%}")
print(f"MC Normal CVaR : {norm_cvar:.4%}")


# ------------------------------------------
# 5. STUDENT-T MONTE CARLO (FAT TAILS)
# ------------------------------------------
# Convert excess kurtosis to degrees of freedom
# kurtosis = 6 / (df - 4)  => df = 6 / kurt + 4
if kurt > 0:
    df_t = int(6 / kurt + 4)
else:
    df_t = 10  # fallback

student_t_sim = t.rvs(
    df=df_t,
    size=N_SIM
) * sigma + mu

t_var = np.percentile(student_t_sim, (1 - CONF) * 100)
t_cvar = student_t_sim[student_t_sim <= t_var].mean()

print("\nStudent-t Monte Carlo (95%)")
print("---------------------------")
print(f"Degrees of Freedom : {df_t}")
print(f"MC Student-t VaR   : {t_var:.4%}")
print(f"MC Student-t CVaR  : {t_cvar:.4%}")


# ------------------------------------------
# 6. COMPARISON TABLE
# ------------------------------------------
comparison = pd.DataFrame({
    "Method": [
        "Historical",
        "Monte Carlo (Normal)",
        "Monte Carlo (Student-t)"
    ],
    "VaR (95%)": [
        hist_var,
        norm_var,
        t_var
    ],
    "CVaR (95%)": [
        hist_cvar,
        norm_cvar,
        t_cvar
    ]
})

print("\n" + "=" * 55)
print("VaR / CVaR COMPARISON")
print("=" * 55)
print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4%}"))


# ------------------------------------------
# 7. DISTRIBUTION PLOTS
# ------------------------------------------
# ------------------------------------------
# 7. DISTRIBUTION PLOTS (CLEAR & READABLE)
# ------------------------------------------
x = np.linspace(
    min(student_t_sim.min(), normal_sim.min()),
    max(student_t_sim.max(), normal_sim.max()),
    1000
)

plt.figure(figsize=(12,5))

# Normal histogram
plt.hist(
    normal_sim,
    bins=60,
    density=True,
    alpha=0.4,
    color="steelblue",
    label="Normal MC"
)

# Student-t PDF (line, not histogram)
plt.plot(
    x,
    t.pdf((x - mu) / sigma, df=df_t) / sigma,
    color="darkred",
    linewidth=2,
    label="Student-t PDF"
)

# VaR lines
plt.axvline(
    norm_var,
    color="blue",
    linestyle="--",
    linewidth=2,
    label=f"Normal VaR (95%) = {norm_var:.2%}"
)

plt.axvline(
    t_var,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Student-t VaR (95%) = {t_var:.2%}"
)

plt.title("Normal vs Student-t Monte Carlo – Tail Risk Comparison")
plt.xlabel("Returns")
plt.ylabel("Density")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()




