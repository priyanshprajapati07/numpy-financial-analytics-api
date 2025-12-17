import numpy as np


def portfolio_performance(weights, mean_returns, cov_matrix):
    """
    Calculate portfolio return and volatility
    """
    portfolio_return = np.dot(weights, mean_returns)
    portfolio_volatility = np.sqrt(
        np.dot(weights.T, np.dot(cov_matrix, weights))
    )
    return portfolio_return, portfolio_volatility


def generate_random_portfolios(num_portfolios, mean_returns, cov_matrix):
    """
    Simulate random portfolios
    """
    results = np.zeros((3, num_portfolios))
    weights_record = []

    for i in range(num_portfolios):
        weights = np.random.random(len(mean_returns))
        weights /= np.sum(weights)

        ret, vol = portfolio_performance(weights, mean_returns, cov_matrix)

        sharpe = ret / vol if vol != 0 else 0

        results[0, i] = ret
        results[1, i] = vol
        results[2, i] = sharpe

        weights_record.append(weights)

    return results, weights_record


def max_sharpe_ratio(results, weights_record):
    """
    Portfolio with highest Sharpe ratio
    """
    idx = np.argmax(results[2])
    return results[:, idx], weights_record[idx]


def min_volatility(results, weights_record):
    """
    Portfolio with lowest risk
    """
    idx = np.argmin(results[1])
    return results[:, idx], weights_record[idx]
