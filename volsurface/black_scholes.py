import numpy as np
from scipy.stats import norm

def bs_price(F, K, T, sigma, df, is_call=True):
    """Black-Scholes price written on the forward.
    F: forward price, K: strike, T: years to expiry,
    sigma: volatility, df: discount factor (e.g. exp(-rT))."""
  
    sqrtT = np.sqrt(T)
    ln = np.log(F / K)
    numerator = (T * (sigma ** 2)) / 2 + ln
    denominator = sigma * sqrtT
    d1 = numerator / denominator
    d2 = d1 - denominator

    if is_call:
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    else:
        return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


print(bs_price(100, 100, 1, 0.2, 1, True))    # expect ≈ 7.9656
print(bs_price(100, 100, 1, 0.2, 1, False))   # expect ≈ 7.9656
print(bs_price(100, 90, 1, 0.2, 1, True) - bs_price(100, 90, 1, 0.2, 1, False))  # expect 10.0
