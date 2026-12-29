import numpy as np
from volsurface.black_scholes import bs_price, implied_vol

def test_round_trip():
    for K in [80, 90, 100, 110, 120]:
        for T in [0.1, 0.5, 1, 2]:
            for is_call in [True, False]:
                price = bs_price(100, K, T, 0.2, 0.97, is_call)
                iv = implied_vol(price, 100, K, T, 0.97, is_call)
                assert abs(iv - 0.2) < 1e-6,  f"K={K}, T={T}, is_call = {is_call}, iv={iv}"

def test_put_call_parity():
    for K in [80, 100, 120]:
        for sigma in [0.1, 0.2, 0.5]:
            call = bs_price(100, K, 1, sigma, 0.97, True)
            put = bs_price(100, K, 1, sigma, 0.97, False)
            assert abs((call - put) - 0.97 * (100 - K)) < 1e-10, f"K={K}, sigma={sigma}"

def test_price_increases_with_vol():
    low = bs_price(100, 100, 1, 0.2, 0.97, True)
    high = bs_price(100, 100, 1, 0.3, 0.97, True)
    assert high > low

def test_bad_price_returns_nan():
    assert np.isnan(implied_vol(0.0001, 100, 80, 0.5, 0.97, True))