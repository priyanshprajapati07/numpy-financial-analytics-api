import numpy as np


def load_price_data(file_path):
    """
    Load stock price data from CSV, excluding date column
    """
    return np.genfromtxt(
        file_path,
        delimiter=",",
        skip_header=1,
        usecols=(1, 2, 3)
    )


def introduce_missing_values(data, missing_ratio=0.02):
    """
    Randomly introduce NaN values to simulate real-world data
    """
    data = data.copy()
    mask = np.random.rand(*data.shape) < missing_ratio
    data[mask] = np.nan
    return data


def fill_nan_with_mean(data):
    """
    Replace NaN values with column mean
    """
    data = data.copy()
    col_means = np.nanmean(data, axis=0)

    # Handle fully NaN columns safely
    col_means = np.where(np.isnan(col_means), 1e-8, col_means)

    inds = np.where(np.isnan(data))
    data[inds] = np.take(col_means, inds[1])

    return data


def sanitize_prices(prices, epsilon=1e-8):
    """
    Ensure no zero or NaN values exist before math operations
    """
    prices = prices.copy()
    prices = np.nan_to_num(prices, nan=epsilon)
    prices[prices <= 0] = epsilon
    return prices


def calculate_daily_returns(prices):
    """
    Calculate daily returns safely
    """
    prices = sanitize_prices(prices)
    return (prices[1:] - prices[:-1]) / prices[:-1]
