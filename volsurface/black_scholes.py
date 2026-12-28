import numpy as np
from scipy.stats import norm

def bs_price(F, K, T, sigma, df, is_call=True):
    """Black-Scholes price written on the forward.
    F: forward price, K: strike, T: years to expiry,
    sigma: volatility, df: discount factor (e.g. exp(-rT))."""
  
    sqrtT = np.sqrt(T)
    ln = math.log(F / K)
    numerator = (T * (sigma ** 2)) / 2 + ln
    denominator = sigma * math.sqrt(T)
    d1 = numerator / denominator
    d2 = d1 - denominator
    return 
