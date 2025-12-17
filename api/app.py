from fastapi import FastAPI
import numpy as np

from analytics.returns import (
    load_price_data,
    introduce_missing_values,
    fill_nan_with_mean,
    calculate_daily_returns
)

from analytics.risk import (
    volatility,
    sharpe_ratio,
    filter_valid_assets
)

from analytics.portfolio import (
    generate_random_portfolios,
    max_sharpe_ratio
)

app = FastAPI(
    title="NumPy Financial Analytics API",
    description="Financial risk & portfolio optimization using NumPy",
    version="1.0.0"
)


@app.get("/")
def health_check():
    return {"status": "API is running"}


@app.get("/returns")
def get_daily_returns():
    prices = load_price_data("data/stock_prices.csv")
    prices = fill_nan_with_mean(introduce_missing_values(prices))
    returns = calculate_daily_returns(prices)

    return {
        "shape": returns.shape,
        "sample": returns[:5].tolist()
    }


@app.get("/risk")
def get_risk_metrics():
    stock_names = ["AAPL", "GOOGL", "MSFT"]

    prices = load_price_data("data/stock_prices.csv")
    prices = fill_nan_with_mean(introduce_missing_values(prices))
    returns = calculate_daily_returns(prices)

    returns, names = filter_valid_assets(returns, stock_names)

    vol = volatility(returns)
    sharpe = sharpe_ratio(returns)

    return {
        "assets": names,
        "volatility": vol.tolist(),
        "sharpe_ratio": sharpe.tolist()
    }


@app.get("/optimize")
def optimize_portfolio():
    stock_names = ["AAPL", "GOOGL", "MSFT"]

    prices = load_price_data("data/stock_prices.csv")
    prices = fill_nan_with_mean(introduce_missing_values(prices))
    returns = calculate_daily_returns(prices)

    returns, names = filter_valid_assets(returns, stock_names)

    mean_returns = np.mean(returns, axis=0)
    cov_matrix = np.cov(returns.T)

    results, weights = generate_random_portfolios(
        num_portfolios=3000,
        mean_returns=mean_returns,
        cov_matrix=cov_matrix
    )

    best, best_weights = max_sharpe_ratio(results, weights)

    allocation = {
        name: f"{w:.2%}" for name, w in zip(names, best_weights)
    }

    return {
        "allocation": allocation,
        "expected_return": float(best[0]),
        "risk": float(best[1]),
        "sharpe_ratio": float(best[2])
    }
