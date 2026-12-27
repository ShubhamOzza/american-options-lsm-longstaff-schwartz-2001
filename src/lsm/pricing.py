"""Benchmarks: Black-Scholes / Black-76 closed forms and an implicit finite-difference solver for Bermudan and
American puts (the paper's Table 1 benchmark)."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from scipy.stats import norm


def bs_put(S, K, r, sigma, T):
    """Black-Scholes European put, no dividends."""
    d1 = (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def black76(F, K, D, sigma, T, is_call):
    """Discounted Black-76 price of a European option on forward F with discount factor D."""
    F, K, sigma, is_call = np.broadcast_arrays(np.asarray(F, float), np.asarray(K, float),
                                               np.asarray(sigma, float), np.asarray(is_call, bool))
    sw = sigma * np.sqrt(T)
    d1 = np.log(F / K) / sw + sw / 2
    d2 = d1 - sw
    call = F * norm.cdf(d1) - K * norm.cdf(d2)
    put = K * norm.cdf(-d2) - F * norm.cdf(-d1)
    return D * np.where(is_call, call, put)


def black76_iv(price, F, K, D, T, is_call, bounds) -> float:
    """Implied volatility from a discounted European price; NaN outside no-arbitrage bounds."""
    intrinsic = D * max(F - K, 0.0) if is_call else D * max(K - F, 0.0)
    upper = D * F if is_call else D * K
    if not intrinsic < price < upper:
        return np.nan
    f = lambda s: float(black76(F, K, D, s, T, is_call)) - price
    lo, hi = bounds
    if f(lo) > 0 or f(hi) < 0:
        return np.nan
    return brentq(f, lo, hi, xtol=1e-12, maxiter=200)


def fd_put(S0, K, r, sigma, T, steps_per_year, n_space, s_max, exercise_per_year=None):
    """Fully implicit finite differences on the Black-Scholes PDE, stepping back from expiry.

    exercise_per_year=None lets the holder exercise at every time step (American); an integer restricts exercise
    to that many equally spaced dates a year (Bermudan), never at t = 0.
    """
    n_time = int(round(steps_per_year * T))
    dt = T / n_time
    S = np.linspace(0, s_max, n_space + 1)
    i = np.arange(1, n_space)
    lo = 0.5 * dt * (sigma**2 * i**2 - r * i)
    mid = -dt * (sigma**2 * i**2 + r)
    up = 0.5 * dt * (sigma**2 * i**2 + r * i)
    bands = np.zeros((3, n_space - 1))
    bands[0, 1:] = -up[:-1]
    bands[1] = 1 - mid
    bands[2, :-1] = -lo[1:]
    every = None if exercise_per_year is None else round(n_time / (exercise_per_year * T))
    V = np.maximum(K - S, 0)
    for n in range(1, n_time + 1):
        v_low = K * np.exp(-r * n * dt)          # S = 0: the put is worth the discounted strike
        rhs = V[1:-1].copy()
        rhs[0] += lo[0] * v_low
        V[1:-1] = solve_banded((1, 1), bands, rhs)
        V[0], V[-1] = v_low, 0.0
        if every is None or (n % every == 0 and n < n_time):
            V = np.maximum(V, K - S)
    return float(np.interp(S0, S, V))
