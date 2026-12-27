"""Extension: price real American options (SPY) with LSM, using volatilities from the European SPX chain.

For each SPX expiry: discount factor from a robust put-call-parity rate curve, forward from parity, Black-76
implied vols of out-of-the-money quotes (the smile, as a function of k = log(K / F)). For each SPY option with
the same expiry: forward from spot minus the present value of projected cash dividends, volatility read off the
SPX smile at the same k, then
  * European value: Black-76 on the SPY forward (no early exercise),
  * American value: LSM on paths with one exercise date per trading day and cash dividends at ex-dates, with the
    European value on the same paths as a control variate.
Both are compared with the SPY bid / mid / ask.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .algorithm import BASES, european_mc, gbm_paths_with_dividends, lsm
from .data import is_third_friday, projected_dividends, root_of, trading_day_times, year_fraction
from .pricing import black76, black76_iv


# ---------------------------------------------------------------- SPX: rates, forwards, smiles
def _mid_table(g: pd.DataFrame) -> pd.DataFrame:
    c = g[g["type"] == "call"].set_index("strike")["mid"]
    p = g[g["type"] == "put"].set_index("strike")["mid"]
    return pd.concat([c, p], axis=1, keys=["c", "p"]).dropna()


def parity_discount(g: pd.DataFrame, n: int) -> float:
    """Discount factor from the slope of C - P on K over the n strikes nearest the money (slope = -D).

    Theil-Sen (median of pairwise slopes) rather than OLS: a few stale quotes among the strikes would otherwise
    move the slope, and with it the implied rate, by several percentage points."""
    from scipy.stats import theilslopes

    both = _mid_table(g)
    if len(both) < 3:
        return np.nan
    k0 = (both["c"] - both["p"]).abs().idxmin()
    near = both.loc[(both.index.to_series() - k0).abs().sort_values().index[:n]]
    return float(-theilslopes((near["c"] - near["p"]).to_numpy(), near.index.to_numpy(float))[0])


def forward_given_discount(g: pd.DataFrame, D: float, n: int) -> float:
    both = _mid_table(g)
    k0 = (both["c"] - both["p"]).abs().idxmin()
    near = both.loc[(both.index.to_series() - k0).abs().sort_values().index[:n]]
    return float(np.median(near.index.to_numpy(float) + (near["c"] - near["p"]).to_numpy() / D))


def rate_curve(points: pd.DataFrame) -> tuple[float, float]:
    """Robust (Huber) line r(T) = r0 + r1 T through the parity-implied rates."""
    import statsmodels.api as sm

    fit = sm.RLM(points["r"].to_numpy(), sm.add_constant(points["T"].to_numpy()), M=sm.robust.norms.HuberT()).fit()
    return float(fit.params[0]), float(fit.params[1])


def spx_smiles(snap: pd.DataFrame, valuation: pd.Timestamp, mk: dict) -> tuple[dict, dict]:
    spx = snap[snap["underlying"] == "SPX"].copy()
    spx["root"] = spx["contractSymbol"].map(root_of)
    keep = []
    for _, g in spx.groupby("expiry"):
        roots = set(g["root"])
        keep.append(g[g["root"] == (mk["preferred_spx_root"] if mk["preferred_spx_root"] in roots else sorted(roots)[0])])
    spx = pd.concat(keep)
    spx = spx[(spx["bid"] >= mk["spx_min_bid"]) & (spx["ask"] > spx["bid"])].copy()
    spx["mid"] = (spx["bid"] + spx["ask"]) / 2
    spx = spx[(spx["ask"] - spx["bid"]) / spx["mid"] <= mk["spx_max_rel_spread"]]
    groups = []
    for exp, g in spx.groupby("expiry"):
        T = year_fraction(exp, g["root"].iloc[0], valuation, mk)
        if T > 0:
            groups.append((exp, T, g))
    pts = []
    for exp, T, g in groups:
        D = parity_discount(g, int(mk["parity_strikes"]))
        if np.isfinite(D) and D > 0 and T >= mk["curve_min_years"]:
            pts.append({"expiry": exp, "T": T, "r": -np.log(D) / T})
    r0, r1 = rate_curve(pd.DataFrame(pts))
    smiles = {}
    for exp, T, g in groups:
        D = float(np.exp(-(r0 + r1 * T) * T))
        F = forward_given_discount(g, D, int(mk["parity_strikes"]))
        otm = g[((g["type"] == "call") & (g["strike"] >= F)) | ((g["type"] == "put") & (g["strike"] < F))]
        iv = np.array([black76_iv(px, F, K, D, T, typ == "call", mk["iv_bounds"])
                       for px, K, typ in zip(otm["mid"], otm["strike"], otm["type"])])
        k = np.log(otm["strike"].to_numpy() / F)
        ok = np.isfinite(iv)
        order = np.argsort(k[ok])
        smiles[exp] = {"T": T, "D": D, "F": F, "k": k[ok][order], "iv": iv[ok][order]}
    return smiles, {"r0": r0, "r1": r1, "n_expiries": len(pts)}


# ---------------------------------------------------------------- SPY selection and pricing
def spy_quotes(snap: pd.DataFrame, valuation: pd.Timestamp, mk: dict) -> pd.DataFrame:
    spy = snap[snap["underlying"] == "SPY"].copy()
    spy = spy[(spy["bid"] >= mk["min_bid"]) & (spy["ask"] > spy["bid"])]
    spy["mid"] = (spy["bid"] + spy["ask"]) / 2
    spy = spy[(spy["ask"] - spy["bid"]) / spy["mid"] <= mk["max_rel_spread"]]
    spy = spy[np.isclose(spy["strike"] % mk["strike_step"], 0)]
    if mk["expiries"] == "monthly":
        spy = spy[spy["expiry"].map(is_third_friday)]
    spy["T"] = [year_fraction(e, "SPY", valuation, mk) for e in spy["expiry"]]
    spy = spy[(spy["T"] * mk["day_count"] >= mk["min_days"]) & (spy["T"] <= mk["max_years"])]
    return spy.sort_values(["T", "type", "strike"]).reset_index(drop=True)


def spy_spot(meta: dict, smiles: dict, spec: dict) -> float:
    """SPY spot for pricing: the closing print, or the close ratio times the SPX spot implied at quote time."""
    if spec["spot"] == "close":
        return float(meta["spy_close"])
    first = min(smiles.values(), key=lambda s: s["T"])
    return float(meta["spy_close"] / meta["spx_close"] * first["F"] * first["D"])


def price_spy(snap, divs, meta, cfg, valuation, spec: dict | None = None) -> tuple[pd.DataFrame, dict, dict]:
    mk = cfg["market"]
    spec = spec or mk["specification"]
    smiles, curve = spx_smiles(snap, valuation, mk)
    quotes = spy_quotes(snap, valuation, mk)
    S0 = spy_spot(meta, smiles, spec)
    basis = BASES[mk["lsm"]["basis"]]
    rows, oos = [], []
    oos_left = int(mk["out_of_sample_check"]["n_options"])
    rng_pick = np.random.default_rng(mk["out_of_sample_check"]["seed_offset"])
    for e_idx, (exp, g) in enumerate(quotes.groupby("expiry", sort=True)):
        if exp not in smiles:
            continue
        sm = smiles[exp]
        T = float(g["T"].iloc[0])
        D = float(np.exp(-(curve["r0"] + curve["r1"] * T) * T))
        r = -np.log(D) / T
        dv = projected_dividends(divs, valuation, T, mk)
        dv = dv[dv["t"] <= T]
        pv_div = float(np.sum(dv["amount"] * np.exp(-r * dv["t"])))
        F = (S0 - pv_div) / D
        times = trading_day_times(valuation, exp, mk)
        z = np.random.default_rng(mk["lsm"]["seed"] + e_idx).standard_normal((mk["lsm"]["n_half"], len(times)))
        z = np.vstack([z, -z])
        k_all = np.log(g["strike"].to_numpy() / F)
        in_range = (np.abs(k_all) <= mk["max_abs_log_moneyness"]) & (k_all >= sm["k"].min()) & (k_all <= sm["k"].max())
        pick_oos = set(rng_pick.choice(np.nonzero(in_range)[0], size=min(2, oos_left, in_range.sum()), replace=False)) \
            if oos_left > 0 and in_range.any() else set()
        for j, q in enumerate(g.itertuples()):
            if not in_range[j]:
                continue
            is_call = q.type == "call"
            sigma = float(np.interp(k_all[j], sm["k"], sm["iv"]))
            S, dt = gbm_paths_with_dividends(S0, r, sigma, times, list(zip(dv["t"], dv["amount"])), z)
            amer, se, betas, when = lsm(S, dt, q.strike, r, is_call=is_call, basis=basis)
            euro_mc = european_mc(S, dt, q.strike, r, is_call=is_call)
            euro = float(black76(F, q.strike, D, sigma, T, is_call))
            amer_cv = amer - euro_mc + euro
            now = max(S0 - q.strike, 0.0) if is_call else max(q.strike - S0, 0.0)
            rows.append({"expiry": exp, "T": T, "type": q.type, "strike": q.strike, "k": k_all[j], "sigma": sigma,
                         "bid": q.bid, "ask": q.ask, "mid": q.mid, "F": F, "D": D, "n_dividends": int(len(dv)),
                         "european": euro, "american_raw": amer, "lsm_se": se, "european_mc": euro_mc,
                         "american_cv": amer_cv, "intrinsic_now": now,
                         "american": max(amer_cv, euro, now) if spec["bounds"] else amer_cv,
                         # share of paths exercised before expiry under the fitted rule
                         "early_exercise_share": float(np.mean((when >= 0) & (when < len(times) - 1)))})
            if j in pick_oos:
                z2 = np.random.default_rng(mk["lsm"]["seed"] + mk["out_of_sample_check"]["seed_offset"] + j)\
                    .standard_normal((mk["lsm"]["n_half"], len(times)))
                S2, _ = gbm_paths_with_dividends(S0, r, sigma, times, list(zip(dv["t"], dv["amount"])), np.vstack([z2, -z2]))
                out, se_out, _, _ = lsm(S2, dt, q.strike, r, is_call=is_call, basis=basis, betas=betas)
                oos.append({"expiry": exp, "type": q.type, "strike": q.strike, "in_sample": amer, "se_in": se,
                            "out_of_sample": out, "se_out": se_out})
                oos_left -= 1
    df = pd.DataFrame(rows)
    df["half_spread"] = (df["ask"] - df["bid"]) / 2
    df["eep"] = df["american"] - df["european"]
    df["err_american"] = df["american"] - df["mid"]
    df["err_european"] = df["european"] - df["mid"]
    df["american_inside"] = (df["american"] >= df["bid"]) & (df["american"] <= df["ask"])
    df["european_inside"] = (df["european"] >= df["bid"]) & (df["european"] <= df["ask"])
    df["moneyness"] = np.where(((df["type"] == "put") & (df["k"] > 0)) | ((df["type"] == "call") & (df["k"] < 0)),
                               "in the money", "out of the money")
    return df, curve, {"oos": pd.DataFrame(oos), "spy_spot": S0}


# ---------------------------------------------------------------- tests
def claims(df: pd.DataFrame, cfg: dict) -> dict:
    mk = cfg["market"]
    c = mk["claims"]
    matters = df[df["eep"] > df["half_spread"]]
    beats = (matters["err_american"].abs() < matters["err_european"].abs())
    share_beats = float(beats.mean()) if len(matters) else float("nan")
    share_inside = float(df["american_inside"].mean())

    rng = np.random.default_rng(mk["bootstrap"]["seed"])
    exps = df["expiry"].unique()
    b1, b2 = [], []
    for _ in range(int(mk["bootstrap"]["n"])):
        pick = rng.choice(exps, size=len(exps), replace=True)
        d = pd.concat([df[df["expiry"] == e] for e in pick])
        m = d[d["eep"] > d["half_spread"]]
        if len(m):
            b1.append((m["err_american"].abs() < m["err_european"].abs()).mean())
        b2.append(d["american_inside"].mean())
    a = (1 - mk["bootstrap"]["ci_level"]) / 2
    ci = lambda b: [float(np.quantile(b, a)), float(np.quantile(b, 1 - a))]
    return {"n_quotes": int(len(df)), "n_expiries": int(df["expiry"].nunique()),
            "n_early_exercise_matters": int(len(matters)),
            "n_matters_puts": int((matters["type"] == "put").sum()), "n_matters_calls": int((matters["type"] == "call").sum()),
            "american_beats_european_share": share_beats, "american_beats_european_ci": ci(b1),
            "american_beats_european_min": c["american_beats_european_share_min"],
            "claim1_holds": bool(share_beats >= c["american_beats_european_share_min"]),
            "inside_spread_share": share_inside, "inside_spread_ci": ci(b2),
            "european_inside_spread_share": float(df["european_inside"].mean()),
            "inside_spread_min": c["inside_spread_share_min"],
            "claim2_holds": bool(share_inside >= c["inside_spread_share_min"])}


def breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Median errors in half-spreads by option type and moneyness."""
    out = []
    for (typ, mon), g in df.groupby(["type", "moneyness"]):
        out.append({"type": typ, "moneyness": mon, "n": int(len(g)),
                    "median_eep": float(g["eep"].median()), "median_half_spread": float(g["half_spread"].median()),
                    "american_err_hs": float((g["err_american"].abs() / g["half_spread"]).median()),
                    "european_err_hs": float((g["err_european"].abs() / g["half_spread"]).median()),
                    "american_inside": float(g["american_inside"].mean()),
                    "european_inside": float(g["european_inside"].mean())})
    return pd.DataFrame(out)
