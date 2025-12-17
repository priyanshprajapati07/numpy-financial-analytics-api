import numpy as np


def volatility(daily_returns):
    """
    Standard deviation of daily returns (risk)
    """
    return np.std(daily_returns, axis=0)


def variance(daily_returns):
    """
    Variance of daily returns
    """
    return np.var(daily_returns, axis=0)


def covariance_matrix(daily_returns):
    """
    Covariance between stocks
    """
    return np.cov(daily_returns.T)


def correlation_matrix(daily_returns):
    """
    Correlation between stocks
    """
    return np.corrcoef(daily_returns.T)


def sharpe_ratio(daily_returns, risk_free_rate=0.0):
    """
    Risk-adjusted return
    """
    avg_return = np.mean(daily_returns, axis=0)
    vol = volatility(daily_returns)
    return (avg_return - risk_free_rate) / vol


def maximum_drawdown(cumulative_returns):
    """
    Worst peak-to-trough loss
    """
    running_max = np.maximum.accumulate(cumulative_returns)
    drawdown = (cumulative_returns - running_max) / running_max
    return np.min(drawdown, axis=0)

def filter_valid_assets(daily_returns, stock_names):
    """
    Remove assets with zero variance
    """
    vol = np.std(daily_returns, axis=0)
    valid_mask = vol > 0

    filtered_returns = daily_returns[:, valid_mask]
    filtered_names = [name for name, valid in zip(stock_names, valid_mask) if valid]

    return filtered_returns, filtered_names
