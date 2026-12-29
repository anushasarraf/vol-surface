import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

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


# print(bs_price(100, 100, 1, 0.2, 1, True))    # expect ≈ 7.9656
# print(bs_price(100, 100, 1, 0.2, 1, False))   # expect ≈ 7.9656
# print(bs_price(100, 90, 1, 0.2, 1, True) - bs_price(100, 90, 1, 0.2, 1, False))  # expect 10.0

def implied_vol(price, F, K, T, df, is_call=True, lo=1e-4, hi=5.0):
    """Return the sigma that makes bs_price equal the market price,
    or np.nan if no sigma in [lo, hi] fits."""
    def f(sigma):
        return bs_price(F, K, T, sigma, df, is_call) - price

    f_lo = f(lo)
    f_hi = f(hi)

    if f_lo * f_hi > 0:
        return np.nan
    else:
        return brentq(f, lo, hi)


# p = bs_price(100, 110, 0.5, 0.2, 0.97, True)
# print(implied_vol(p, 100, 110, 0.5, 0.97, True))       # expect 0.2
# print(implied_vol(0.0001, 100, 80, 0.5, 0.97, True))   # expect nan