"""Upper bounds for the LSM price from the dual of the optimal stopping problem.

Added in the recheck of December 2026 from Glasserman (2004), Monte Carlo Methods in Financial Engineering,
Section 8.7 (Rogers 2002; Haugh and Kogan 2004; Andersen and Broadie 2004). It is not part of Longstaff and
Schwartz (2001).

LSM's exercise rule is a valid but suboptimal stopping rule, so its value on fresh paths is biased low. The dual
gives a matching high-biased estimate: for any martingale M with M_0 = 0,

    V_0 <= E[ max_k ( h_k(X_k) - M_k ) ],                                  Glasserman (8.58), (8.65)

with discounted payoffs h_k. A martingale close to the optimal one comes from the approximate value function
V_k(x) = max(h_k(x), C_k(x)) built from the LSM regression and the European put, with differences

    Delta_k = V_k(X_k) - (1/n) sum_j V_k(X_k^(j)),                         Glasserman (8.66), (8.67)

where X_k^(1..n) are n one-step successors of X_{k-1}. The average is conditionally unbiased, so the estimator is
high-biased for any finite n. The gap between the two bounds measures how far the LSM rule is from optimal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .algorithm import gbm_paths, laguerre, lsm
from .pricing import bs_put


def _value_fn(x, t, K, r, sigma, tau, betas, basis, last):
    """Approximate value V_t(x) = max(h(x), C_t(x)), undiscounted, at exercise-date index t of an American put.

    The true continuation value is never below the European put with the remaining maturity tau, so C_t is the
    larger of that European value and the LSM regression where the regression was fitted (in-the-money points).
    Out of the money only the European value is used, because the regression was not fitted there. On the last
    date the value is the payoff.
    """
    h = np.maximum(K - x, 0.0)
    if t == last:
        return h
    cont = bs_put(x, K, r, sigma, tau)
    if t in betas:
        itm = h > 0
        cont[itm] = np.maximum(cont[itm], basis(x[itm] / K) @ betas[t])
    return np.maximum(h, cont)


def dual_upper_bound(S0, K, r, sigma, T, per_year, betas, n_outer, n_inner, seed, basis=laguerre):
    """Dual-V estimate of an upper bound on the Bermudan put price (Glasserman Section 8.7).

    betas: LSM coefficients by exercise-date index (0 = first date after today), fitted on independent paths.
    Returns (estimate, standard error, mean of the martingale at expiry, which should be close to zero).
    """
    m = int(round(per_year * T))
    dt = T / m
    drift, vol = (r - sigma**2 / 2) * dt, sigma * np.sqrt(dt)
    rng = np.random.default_rng(seed)
    half = n_inner // 2
    x_prev = np.full(n_outer, float(S0))
    M = np.zeros(n_outer)
    best = np.full(n_outer, -np.inf)
    for t in range(m):
        disc = np.exp(-r * dt * (t + 1))
        z_in = rng.standard_normal((n_outer, half))
        z_in = np.concatenate([z_in, -z_in], axis=1)                     # antithetic successors
        succ = x_prev[:, None] * np.exp(drift + vol * z_in)
        tau = T - dt * (t + 1)                                           # time left after date t
        expected = _value_fn(succ.ravel(), t, K, r, sigma, tau, betas, basis, m - 1).reshape(succ.shape).mean(axis=1)
        x = x_prev * np.exp(drift + vol * rng.standard_normal(n_outer))  # the path's own next step
        M += disc * (_value_fn(x, t, K, r, sigma, tau, betas, basis, m - 1) - expected)
        best = np.maximum(best, disc * np.maximum(K - x, 0.0) - M)
        x_prev = x
    return float(best.mean()), float(best.std(ddof=1) / np.sqrt(n_outer)), float(M.mean())


def bounds(S0, K, r, sigma, T, per_year, n_half_fit, n_half_low, n_outer, n_inner, seed):
    """Lower bound (LSM rule valued on fresh paths) and dual upper bound for one Table 1 option."""
    S_fit, dt = gbm_paths(S0, r, sigma, T, n_half_fit, seed, per_year)
    _, _, betas, _ = lsm(S_fit, dt, K, r)
    del S_fit
    S_low, dt = gbm_paths(S0, r, sigma, T, n_half_low, seed + 1, per_year)
    low, low_se, _, _ = lsm(S_low, dt, K, r, betas=betas)
    del S_low
    up, up_se, m_end = dual_upper_bound(S0, K, r, sigma, T, per_year, betas, n_outer, n_inner, seed + 2)
    return {"low": low, "low_se": low_se, "up": up, "up_se": up_se, "gap": up - low, "martingale_mean": m_end}


def duality_table(t1: pd.DataFrame, cfg: dict, targets: dict) -> pd.DataFrame:
    """Lower and upper bounds for every Table 1 option, next to the Bermudan finite-difference value."""
    d, tt = cfg["recheck"]["duality"], targets["table1"]
    rows = []
    for i, r in enumerate(t1.to_dict("records")):
        b = bounds(r["S"], tt["strike"], tt["rate"], r["sigma"], r["T"], tt["exercise_per_year"], d["n_half_fit"],
                   d["n_half_low"], d["n_outer"], d["n_inner"], d["seed"] + 10 * i)
        rows.append({"S": r["S"], "sigma": r["sigma"], "T": r["T"], "fd_bermudan": r["fd_bermudan"], **b})
    out = pd.DataFrame(rows)
    z = d["z"]
    out["fd_inside"] = (out["fd_bermudan"] >= out["low"] - z * out["low_se"]) & (out["fd_bermudan"] <= out["up"] + z * out["up_se"])
    return out


def summarise(dual: pd.DataFrame, cfg: dict) -> dict:
    d = cfg["recheck"]["duality"]
    neg = dual[dual["gap"] < 0]                       # lower above upper: possible, the bounds use different paths
    return {"n": int(len(dual)), "n_fd_inside": int(dual["fd_inside"].sum()), "z": d["z"],
            "gap_mean_cents": float(100 * dual["gap"].mean()), "gap_max_cents": float(100 * dual["gap"].max()),
            "gap_median_cents": float(100 * dual["gap"].median()),
            "n_gap_negative": int(len(neg)),
            "gap_negative_max_cents": float(-100 * neg["gap"].min()) if len(neg) else 0.0,
            "gap_negative_within_se": bool((neg["gap"].abs() <= np.hypot(neg["low_se"], neg["up_se"])).all()),
            "up_minus_fd_mean_cents": float(100 * (dual["up"] - dual["fd_bermudan"]).mean()),
            "low_minus_fd_mean_cents": float(100 * (dual["low"] - dual["fd_bermudan"]).mean()),
            "up_se_max": float(dual["up_se"].max()), "n_outer": d["n_outer"], "n_inner": d["n_inner"]}
