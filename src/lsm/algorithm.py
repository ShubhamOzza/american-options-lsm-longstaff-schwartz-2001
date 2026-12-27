"""The least-squares Monte Carlo (LSM) algorithm of Longstaff & Schwartz (2001), path generation and bases."""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- basis functions (Sections 2 and 8.3)
def laguerre(x):
    """Constant + the first three weighted Laguerre polynomials, equations (2)-(4)."""
    w = np.exp(-x / 2)
    return np.column_stack([np.ones_like(x), w, w * (1 - x), w * (1 - 2 * x + x**2 / 2)])


def powers(x):
    return np.column_stack([np.ones_like(x), x, x**2, x**3])


def hermite(x):
    y = x - 1.0  # centred on the strike so the polynomials are well scaled
    return np.column_stack([np.ones_like(y), 2 * y, 4 * y**2 - 2, 8 * y**3 - 12 * y])


def trig(x):
    return np.column_stack([np.ones_like(x), np.sin(x), np.cos(x), np.sin(2 * x)])


BASES = {"laguerre": laguerre, "powers": powers, "hermite": hermite, "trig": trig}


# ---------------------------------------------------------------- paths
def gbm_paths(S0, r, sigma, T, n_half, seed, per_year, euler=False):
    """Risk-neutral GBM on an equally spaced exercise grid (t_1..t_m, excluding today), antithetic pairs.

    Built in place in one array to keep memory down. euler=True uses the Euler scheme S(1 + r dt + sigma dW)
    instead of the exact log-normal step (one of the variants tested in the replication).
    """
    n_steps = int(round(per_year * T))
    dt = T / n_steps
    S = np.empty((2 * n_half, n_steps))
    np.random.default_rng(seed).standard_normal(out=S[:n_half])
    S[n_half:] = -S[:n_half]
    S *= sigma * np.sqrt(dt)
    if euler:
        S += 1 + r * dt
        np.cumprod(S, axis=1, out=S)
    else:
        S += (r - sigma**2 / 2) * dt
        np.cumsum(S, axis=1, out=S)
        np.exp(S, out=S)
    S *= S0
    return S, np.full(n_steps, dt)


def gbm_paths_with_dividends(S0, r, sigma, times, dividends, z):
    """GBM between exercise dates with cash dividends paid at ex-dates.

    times: exercise dates in years (t_1..t_m). dividends: list of (time, amount); the price drops by the amount
    at the first exercise date on or after the ex-date. z: standard normals of shape (n_paths, m), shared across
    options of the same expiry (common random numbers).
    """
    dt = np.diff(np.concatenate([[0.0], times]))
    drop = np.zeros(len(times))
    for t_ex, amount in dividends:
        idx = np.searchsorted(times, t_ex - 1e-12)
        if idx < len(times):
            drop[idx] += amount
    S = np.empty_like(z)
    s = np.full(z.shape[0], float(S0))
    growth = (r - sigma**2 / 2) * dt
    vol = sigma * np.sqrt(dt)
    for j in range(len(times)):
        s = s * np.exp(growth[j] + vol[j] * z[:, j])
        if drop[j]:
            s = np.maximum(s - drop[j], 1e-8)
        S[:, j] = s
    return S, dt


# ---------------------------------------------------------------- the algorithm
def lsm(S, dt, K, r, is_call=False, basis=laguerre, scale=None, betas=None, itm_only=True, n_basis=None):
    """Backward induction with least-squares continuation values.

    S: paths at the exercise dates t_1..t_m (columns), dt: the step lengths (dt[j] = t_j - t_{j-1}).
    scale: divide prices by this before the basis (the paper uses the strike). betas: one coefficient vector per
    date to use instead of fitting (out-of-sample valuation). Returns value, standard error, fitted betas, and
    the date index at which each path exercises (-1 if never).
    """
    scale = K if scale is None else scale
    payoff = (lambda s: np.maximum(s - K, 0.0)) if is_call else (lambda s: np.maximum(K - s, 0.0))
    m = S.shape[1]
    cash = payoff(S[:, -1])
    when = np.where(cash > 0, m - 1, -1)
    fitted = {}
    for t in range(m - 2, -1, -1):
        cash *= np.exp(-r * dt[t + 1])                       # cash flows now valued at date t
        ex = payoff(S[:, t])
        itm = ex > 0
        if not itm.any():
            continue
        rows_fit = itm if itm_only else np.ones_like(itm)
        Xf = basis(S[rows_fit, t] / scale)
        if n_basis:
            Xf = Xf[:, :n_basis]
        if betas is None:
            b = np.linalg.lstsq(Xf, cash[rows_fit], rcond=None)[0]
        else:
            b = betas.get(t)
            if b is None:
                continue
        fitted[t] = b
        Xi = basis(S[itm, t] / scale)
        if n_basis:
            Xi = Xi[:, :n_basis]
        stop = ex[itm] > Xi @ b
        rows = np.where(itm)[0][stop]
        cash[rows] = ex[rows]
        when[rows] = t
    pv = cash * np.exp(-r * dt[0])                           # first exercise date is one step after today
    return float(pv.mean()), float(pv.std(ddof=1) / np.sqrt(len(pv))), fitted, when


def european_mc(S, dt, K, r, is_call=False):
    """European value on the same paths (used as a control variate)."""
    pay = np.maximum(S[:, -1] - K, 0.0) if is_call else np.maximum(K - S[:, -1], 0.0)
    return float(np.mean(pay) * np.exp(-r * dt.sum()))


def worked_example(paths: np.ndarray, strike: float, rate: float) -> dict:
    """Section 1: eight paths, regressions on 1, X, X^2 at t = 2 and t = 1 (one-period discount e^-r)."""
    disc = np.exp(-rate)
    n_t = paths.shape[1] - 1
    cash = np.maximum(strike - paths[:, n_t], 0)
    when = np.where(cash > 0, n_t, 0)
    coefs, decisions = {}, {}
    for t in range(n_t - 1, 0, -1):
        itm = strike - paths[:, t] > 0
        X = paths[itm, t]
        Y = cash[itm] * disc ** (np.where(when[itm] > 0, when[itm], n_t) - t)
        coef = np.polyfit(X, Y, 2)[::-1]
        cont = coef[0] + coef[1] * X + coef[2] * X**2
        stop = strike - X > cont
        rows = np.where(itm)[0][stop]
        cash[rows] = strike - paths[rows, t]
        when[rows] = t
        coefs[t] = coef.tolist()
        decisions[t] = (rows + 1).tolist()
    pv = np.where(when > 0, cash * disc ** when, 0.0)
    european = float(np.mean(np.maximum(strike - paths[:, n_t], 0) * disc**n_t))
    return {"coef_t2": coefs[2], "coef_t1": coefs[1], "exercise_dates": when.tolist(),
            "exercisers_t2": decisions[2], "exercisers_t1": decisions[1],
            "american": float(pv.mean()), "european": european}
