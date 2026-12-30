"""One command for every number in the report.

    python -m lsm.run_all              replication + market test on the stored snapshot
    python -m lsm.run_all --refresh    download a new SPY / SPX snapshot first (changes every market number)
    python -m lsm.run_all --from-cache redo tables, figures and documents from the last full run

Writes reports/results.json, reports/*.csv, figures/*.png and renders README.md and docs/index.html.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from . import figures
from .config import ROOT, load_config, load_targets, path
from .data import download_snapshot, load_snapshot
from .market import breakdown, claims, price_spy
from .replicate import run_replication
from . import duality


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    return x


def table(df: pd.DataFrame, fmt: dict) -> dict:
    rows = [{c: (fmt[c](v) if c in fmt else v) for c, v in r.items()} for r in df.to_dict("records")]
    return {"columns": list(df.columns), "rows": rows}


def snapshot_profile(snap: pd.DataFrame, divs: pd.DataFrame, meta: dict) -> dict:
    """What the raw chains look like before any filter, for the notebook's data section."""
    day = pd.Timestamp(meta["close_date"]).date()
    last = pd.to_datetime(snap["lastTradeDate"], utc=True, errors="coerce").dt.tz_convert("America/New_York").dt.date
    out = {"n_rows": int(len(snap)), "n_dividends": int(len(divs)),
           "first_dividend": str(divs["ex_date"].min()), "last_dividend": str(divs["ex_date"].max())}
    for u, g in snap.groupby("underlying"):
        key = u.lower().lstrip("^")
        out[key] = {"quotes": int(len(g)), "expiries": int(g["expiry"].nunique()),
                    "share_zero_bid": float((g["bid"] <= 0).mean()),
                    "share_traded_on_day": float((last[g.index] == day).mean())}
    return out


def summarise_replication(rep: dict, targets: dict, cfg: dict) -> tuple[dict, dict]:
    tol = cfg["replication"]["tolerance"]
    we, twe = rep["worked_example"], targets["worked_example"]
    t1, t2 = rep["table1"], rep["table2"]
    one_cent = tol["one_cent"]
    s = {
        "worked": {"american": we["american"], "european": we["european"],
                   "american_match": bool(round(we["american"], 4) == twe["american"]),
                   "european_match": bool(round(we["european"], 4) == twe["european"]),
                   "coefs_match": bool(np.allclose(np.round(we["coef_t1"], 3), twe["coef_t1"])
                                       and np.allclose(np.round(we["coef_t2"], 3), twe["coef_t2"], atol=1.01e-3)),
                   "coef_t2_x2_unrounded": we["coef_t2"][2],
                   "dates_match": bool(we["exercise_dates"] == twe["exercise_dates"])},
        "euro_n_match": int((np.abs(t1["bs_euro"].round(3) - t1["euro"]) <= tol["european_abs"]).sum()),
        "fd_bermudan_mean_gap": float((t1["fd_bermudan"] - t1["fd_american"]).abs().mean()),
        "fd_bermudan_max_gap": float((t1["fd_bermudan"] - t1["fd_american"]).abs().max()),
        "fd_continuous_mean_gap": float((t1["fd_continuous"] - t1["fd_american"]).abs().mean()),
        "fd_continuous_mean_signed": float((t1["fd_continuous"] - t1["fd_american"]).mean()),
        "fd_benchmark_is_bermudan": bool((t1["fd_bermudan"] - t1["fd_american"]).abs().mean()
                                         < (t1["fd_continuous"] - t1["fd_american"]).abs().mean()),
        "fd_within_tolerance": bool((t1["fd_bermudan"] - t1["fd_american"]).abs().mean() <= tol["fd_mean_abs_gap"]),
        "n_z_over_max": int((t1["z_vs_paper"].abs() > tol["lsm_z_max"]).sum()),
        "max_abs_z": float(t1["z_vs_paper"].abs().max()),
        "ours_within_cent": int(((t1["ours_lsm"].round(3) - t1["fd_bermudan"].round(3)).abs() <= one_cent).sum()),
        "paper_within_cent": int(((t1["lsm"] - t1["fd_american"]).abs() <= one_cent).sum()),
        "paper_claim_within_cent": targets["table1"]["claim_within_one_cent"],
        "ours_se_min": float(t1["ours_se"].min()), "ours_se_max": float(t1["ours_se"].max()),
        "ours_mean_gap_cents": float(100 * t1["ours_minus_fd"].mean()),
        "paper_mean_gap_cents": float(100 * t1["paper_minus_paper_fd"].mean()),
        "common_seed_min_cents": float(100 * min(rep["common_seed_gaps"])),
        "common_seed_max_cents": float(100 * max(rep["common_seed_gaps"])),
        "n_common_seeds": len(rep["common_seed_gaps"]),
    }
    comb = np.sqrt(t2["se_in"] ** 2 + t2["se_out"] ** 2)
    s["table2"] = {
        "ours_mean_diff_36_cents": float(100 * t2.loc[t2.S == 36, "diff"].mean()),
        "ours_mean_diff_44_cents": float(100 * t2.loc[t2.S == 44, "diff"].mean()),
        "paper_mean_diff_36_cents": 100 * targets["table2"]["mean_difference"]["36"],
        "paper_mean_diff_44_cents": 100 * targets["table2"]["mean_difference"]["44"],
        "share_beyond_2_combined_se": float((t2["diff"].abs() > 2 * comb).mean()),
        "share_beyond_2_single_se": float((t2["diff"].abs() > 2 * t2["se_in"]).mean()),
        "paper_claim_share": targets["table2"]["claim_share_beyond_two_se"],
        "ours_in_minus_fd_cents": float(100 * (t2["in"] - t2["fd"]).mean()),
        "ours_out_minus_fd_cents": float(100 * (t2["out"] - t2["fd"]).mean()),
        "paper_in_minus_fd_cents": float(100 * (t2["paper_in"] - t2["fd"]).mean()),
        "paper_out_minus_fd_cents": float(100 * (t2["paper_out"] - t2["fd"]).mean()),
        "n": int(len(t2))}
    s["variants"] = {k: {"mean_gap_cents": 100 * v["mean_gap"], "se_cents": 100 * v["se"]} for k, v in rep["variants"].items()}
    b = rep["bases"]
    s["bases"] = {"max_spread_poly_cents": float(100 * b["spread_poly_bases"].max()),
                  "trig_max_shortfall_cents": float(100 * (b[["laguerre", "powers", "hermite"]].mean(axis=1) - b["trig"]).max()),
                  "raw_laguerre_atm_gap_cents": float(100 * (b["laguerre_raw"] - b["fd"]).abs().max())}
    g = rep["exercise_grid"]
    s["exercise_grid"] = {"european": float(g["european"].iloc[0]), "american": float(g["american"].iloc[0]),
                          "bermudan_50": float(g.loc[g.dates_per_year == 50, "fd"].iloc[0]),
                          "max_abs_z": float(((g["lsm"] - g["fd"]) / g["se"]).abs().max())}

    f3 = lambda v: f"{v:.3f}"
    t1_out = t1[["S", "sigma", "T", "euro", "bs_euro", "fd_american", "fd_bermudan", "fd_continuous", "lsm", "lsm_se",
                 "ours_lsm", "ours_se", "z_vs_paper"]].rename(columns={
        "euro": "European (paper)", "bs_euro": "European (ours)", "fd_american": "FD (paper)",
        "fd_bermudan": "FD Bermudan (ours)", "fd_continuous": "FD American (ours)", "lsm": "LSM (paper)",
        "lsm_se": "s.e. (paper)", "ours_lsm": "LSM (ours)", "ours_se": "s.e. (ours)", "z_vs_paper": "z"})
    fmt = {c: f3 for c in t1_out.columns if c not in ("S", "T", "sigma", "z")}
    fmt.update({"S": lambda v: f"{v:.0f}", "T": lambda v: f"{v:.0f}", "sigma": lambda v: f"{v:.2f}",
                "z": lambda v: f"{v:+.2f}"})
    worked = pd.DataFrame([
        {"Quantity": "regression at t = 2", "Paper": " ".join(f"{c:+.3f}" for c in twe["coef_t2"]),
         "Ours": " ".join(f"{c:+.3f}" for c in we["coef_t2"])},
        {"Quantity": "regression at t = 1", "Paper": " ".join(f"{c:+.3f}" for c in twe["coef_t1"]),
         "Ours": " ".join(f"{c:+.3f}" for c in we["coef_t1"])},
        {"Quantity": "exercise date by path (0 = never)", "Paper": str(twe["exercise_dates"]),
         "Ours": str(we["exercise_dates"])},
        {"Quantity": "American put", "Paper": f"{twe['american']:.4f}", "Ours": f"{we['american']:.4f}"},
        {"Quantity": "European put", "Paper": f"{twe['european']:.4f}", "Ours": f"{we['european']:.4f}"}])
    names = {"paper": "paper's method (in-the-money paths, 4 functions)", "all_paths": "regress on all paths",
             "three_functions": "constant + 2 Laguerre terms", "euler": "Euler-discretised paths"}
    var = pd.DataFrame([{"Implementation": names[k], "Mean LSM - FD (cents)": f"{v['mean_gap_cents']:+.2f}",
                         "s.e. (cents)": f"{v['se_cents']:.2f}"} for k, v in s["variants"].items()]
                       + [{"Implementation": "paper, Table 2 in-sample", "Mean LSM - FD (cents)":
                           f"{s['table2']['paper_in_minus_fd_cents']:+.2f}", "s.e. (cents)": "n/a"}])
    bases = b[["S", "sigma", "T", "fd", "laguerre", "powers", "hermite", "trig", "laguerre_raw"]].rename(columns={
        "fd": "FD Bermudan", "laguerre": "Laguerre (S/K)", "powers": "1, S, S^2, S^3", "hermite": "Hermite",
        "trig": "sin / cos", "laguerre_raw": "Laguerre on raw S"})
    grid = g[["dates_per_year", "european", "fd", "lsm", "se", "american"]].rename(columns={
        "dates_per_year": "Exercise dates / yr", "european": "European", "fd": "FD Bermudan", "lsm": "LSM",
        "se": "s.e.", "american": "American"})
    tables = {"worked": table(worked, {}), "table1": table(t1_out, fmt),
              "variants": table(var, {}),
              "bases": table(bases, {c: (f3 if c not in ("S", "T", "sigma") else (lambda v: f"{v:g}")) for c in bases.columns}),
              "grid": table(grid, {c: (lambda v: f"{v:.4f}") for c in grid.columns if c != "Exercise dates / yr"})}
    return s, tables


def summarise_market(df: pd.DataFrame, extra: dict, curve: dict, meta: dict, cfg: dict) -> tuple[dict, dict]:
    cl = claims(df, cfg)
    bd = breakdown(df)
    oos = extra["oos"]
    m = {"claims": cl, "curve": curve, "spy_spot": extra["spy_spot"],
         "n_puts": int((df["type"] == "put").sum()), "n_calls": int((df["type"] == "call").sum()),
         "expiries": sorted(df["expiry"].unique().tolist()), "T_min": float(df["T"].min()), "T_max": float(df["T"].max()),
         "median_half_spread": float(df["half_spread"].median()), "median_lsm_se": float(df["lsm_se"].median()),
         "max_eep": float(df["eep"].max()), "median_eep_itm_puts": float(
             df[(df["type"] == "put") & (df["moneyness"] == "in the money")]["eep"].median()),
         "median_eep_calls": float(df[df["type"] == "call"]["eep"].median()),
         "control_variate_median_abs": float((df["european_mc"] - df["european"]).abs().median()),
         "american_median_abs_err_hs": float((df["err_american"].abs() / df["half_spread"]).median()),
         "european_median_abs_err_hs": float((df["err_european"].abs() / df["half_spread"]).median()),
         "oos_mean_diff": float((oos["in_sample"] - oos["out_of_sample"]).mean()) if len(oos) else None,
         "oos_max_abs_z": float(((oos["in_sample"] - oos["out_of_sample"]) /
                                 np.sqrt(oos["se_in"] ** 2 + oos["se_out"] ** 2)).abs().max()) if len(oos) else None,
         "oos_n": int(len(oos))}
    pct = lambda v: f"{100 * v:.0f}%"
    bd_t = bd.rename(columns={"type": "Type", "moneyness": "Moneyness", "n": "Quotes", "median_eep": "Median EEP ($)",
                              "median_half_spread": "Median half-spread ($)",
                              "american_err_hs": "American |error| (half-spreads)",
                              "european_err_hs": "European |error| (half-spreads)",
                              "american_inside": "American inside bid-ask", "european_inside": "European inside bid-ask"})
    fmt = {"Median EEP ($)": lambda v: f"{v:.3f}", "Median half-spread ($)": lambda v: f"{v:.3f}",
           "American |error| (half-spreads)": lambda v: f"{v:.2f}", "European |error| (half-spreads)": lambda v: f"{v:.2f}",
           "American inside bid-ask": pct, "European inside bid-ask": pct}
    return m, {"market_breakdown": table(bd_t, fmt)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--from-cache", action="store_true")
    args = ap.parse_args(argv)
    cfg, targets = load_config(), load_targets()
    t0 = time.time()
    out_dir, fig_dir = path("reports"), path("figures")
    out_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)
    cache = out_dir / ".cache.pkl"
    if args.from_cache:
        rep, df, extra, curve, meta, df_pre, extra_pre = pickle.loads(cache.read_bytes())
    else:
        print("1/3 replication (worked example, Tables 1-2, variants, bases, exercise grid)", flush=True)
        rep = run_replication(cfg, targets)
        print("2/3 market test", flush=True)
        if args.refresh:
            download_snapshot(cfg)
        snap, divs, meta = load_snapshot(cfg)
        val = pd.Timestamp(meta["last_trade_utc"])
        df, curve, extra = price_spy(snap, divs, meta, cfg, val)
        df_pre, _, extra_pre = price_spy(snap, divs, meta, cfg, val, cfg["market"]["preregistered_specification"])
        cache.write_bytes(pickle.dumps((rep, df, extra, curve, meta, df_pre, extra_pre)))
    # Recheck extension (config.yaml, recheck): duality bounds for Table 1, cached on its own because it is slow.
    dual_cache = out_dir / ".dual.pkl"
    if args.from_cache and dual_cache.exists():
        dual = pickle.loads(dual_cache.read_bytes())
    else:
        print("duality bounds for Table 1", flush=True)
        dual = duality.duality_table(rep["table1"], cfg, targets)
        dual_cache.write_bytes(pickle.dumps(dual))
    print("3/3 outputs", flush=True)
    s_rep, t_rep = summarise_replication(rep, targets, cfg)
    s_mkt, t_mkt = summarise_market(df, extra, curve, meta, cfg)
    s_mkt["preregistered"] = {"claims": claims(df_pre, cfg), "spy_spot": extra_pre["spy_spot"],
                              "n_below_intrinsic": int((df_pre["american"] < df_pre["intrinsic_now"] - 1e-9).sum()),
                              "n_below_european": int((df_pre["american"] < df_pre["european"] - 1e-9).sum())}
    s_mkt["spot_shift"] = extra["spy_spot"] - extra_pre["spy_spot"]
    s_mkt["profile"] = snapshot_profile(*load_snapshot(cfg))
    s_mkt["n_floor_binding_intrinsic"] = int((df["american_cv"] < df["intrinsic_now"]).sum())
    s_mkt["n_floor_binding_european"] = int((df["american_cv"] < df["european"]).sum())
    s_rep["duality"] = duality.summarise(dual, cfg)
    t_dual = table(dual[["S", "sigma", "T", "fd_bermudan", "low", "low_se", "up", "up_se", "gap", "fd_inside"]].rename(
        columns={"sigma": "σ", "fd_bermudan": "Finite differences", "low": "Lower bound", "low_se": "s.e.",
                 "up": "Upper bound (dual)", "up_se": "s.e. (dual)", "gap": "Gap", "fd_inside": "FD inside"}),
        {"S": lambda v: f"{v:.0f}", "σ": lambda v: f"{v:.1f}", "T": lambda v: f"{v:.0f}",
         "Finite differences": lambda v: f"{v:.3f}", "Lower bound": lambda v: f"{v:.3f}", "s.e.": lambda v: f"{v:.3f}",
         "Upper bound (dual)": lambda v: f"{v:.3f}", "s.e. (dual)": lambda v: f"{v:.3f}", "Gap": lambda v: f"{v:.3f}",
         "FD inside": lambda v: "yes" if v else "no"})
    results = {"generated_by": "python -m lsm.run_all", "snapshot": meta, "replication": s_rep, "market": s_mkt,
               "tables": {**t_rep, **t_mkt, "duality": t_dual}}
    (out_dir / "results.json").write_text(json.dumps(_clean(results), indent=2), encoding="utf-8", newline="\n")
    rep["table1"].to_csv(out_dir / "table1.csv", index=False, lineterminator="\n")
    rep["table2"].to_csv(out_dir / "table2.csv", index=False, lineterminator="\n")
    df.to_csv(out_dir / "spy_pricing.csv", index=False, lineterminator="\n", float_format="%.6g")
    df_pre.to_csv(out_dir / "spy_pricing_preregistered.csv", index=False, lineterminator="\n", float_format="%.6g")
    extra["oos"].to_csv(out_dir / "spy_out_of_sample.csv", index=False, lineterminator="\n")
    dual.to_csv(out_dir / "table1_duality.csv", index=False, lineterminator="\n")
    figures.fig_table1(rep["table1"], fig_dir / "fig1_table1_gaps.png")
    figures.fig_exercise_grid(rep["exercise_grid"], cfg, fig_dir / "fig2_exercise_dates.png")
    figures.fig_market_errors(df, fig_dir / "fig3_spy_errors.png")
    figures.fig_market_eep(df, fig_dir / "fig4_spy_early_exercise.png")
    figures.fig_duality(dual, cfg["recheck"]["duality"]["z"], fig_dir / "fig5_duality_bounds.png")
    shutil.copytree(fig_dir, path("docs") / "figures", dirs_exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / "tools" / "render.py")], check=True)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
