import numpy as np

from analytics.returns import (
    load_price_data,
    introduce_missing_values,
    fill_nan_with_mean,
    calculate_daily_returns
)

prices = load_price_data("data/stock_prices.csv")

prices_with_nan = introduce_missing_values(prices)
clean_prices = fill_nan_with_mean(prices_with_nan)

daily_returns = calculate_daily_returns(clean_prices)

print("Daily returns shape:", daily_returns.shape)
print(daily_returns[:5])


from analytics.risk import (
    volatility,
    variance,
    covariance_matrix,
    correlation_matrix,
    sharpe_ratio,
    maximum_drawdown,
    filter_valid_assets
)

stock_names = ["AAPL", "GOOGL", "MSFT"]

# 🔥 Filter invalid assets
filtered_returns, filtered_names = filter_valid_assets(daily_returns, stock_names)

# Volatility
vol = volatility(filtered_returns)
print("\nVolatility:")
for s, v in zip(filtered_names, vol):
    print(f"{s}: {v:.4f}")

# Variance
var = variance(filtered_returns)
print("\nVariance:")
for s, v in zip(filtered_names, var):
    print(f"{s}: {v:.6f}")

# Covariance Matrix
print("\nCovariance Matrix:")
print(covariance_matrix(filtered_returns))

# Correlation Matrix
print("\nCorrelation Matrix:")
print(correlation_matrix(filtered_returns))

# Sharpe Ratio
print("\nSharpe Ratio:")
sr = sharpe_ratio(filtered_returns)
for s, v in zip(filtered_names, sr):
    print(f"{s}: {v:.4f}")

# Maximum Drawdown
cum_returns = np.cumprod(1 + filtered_returns, axis=0)
md = maximum_drawdown(cum_returns)

print("\nMaximum Drawdown:")
for s, v in zip(filtered_names, md):
    print(f"{s}: {v:.2%}")


from analytics.portfolio import (
    generate_random_portfolios,
    max_sharpe_ratio,
    min_volatility
)

# === PORTFOLIO OPTIMIZATION ===
mean_returns = np.mean(filtered_returns, axis=0)
cov_matrix = np.cov(filtered_returns.T)

num_portfolios = 5000
results, weights = generate_random_portfolios(
    num_portfolios,
    mean_returns,
    cov_matrix
)

best_sharpe, best_weights = max_sharpe_ratio(results, weights)
min_risk, min_weights = min_volatility(results, weights)

print("\n=== OPTIMAL PORTFOLIO (MAX SHARPE) ===")
for name, w in zip(filtered_names, best_weights):
    print(f"{name}: {w:.2%}")
print(f"Expected Return: {best_sharpe[0]:.4f}")
print(f"Risk (Volatility): {best_sharpe[1]:.4f}")
print(f"Sharpe Ratio: {best_sharpe[2]:.4f}")

print("\n=== MINIMUM RISK PORTFOLIO ===")
for name, w in zip(filtered_names, min_weights):
    print(f"{name}: {w:.2%}")
print(f"Expected Return: {min_risk[0]:.4f}")
print(f"Risk (Volatility): {min_risk[1]:.4f}")

