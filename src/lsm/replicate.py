"""Everything in Sections 1, 3 and 8.3 of the paper: the worked example, Tables 1 and 2, the basis study,
plus tests of implementation choices and the European-to-American exercise-date extension."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from .algorithm import BASES, gbm_paths, lsm, worked_example
from .pricing import bs_put, fd_put


def table1_frame(targets: dict) -> pd.DataFrame:
    t = targets["table1"]
    return pd.DataFrame(t["rows"], columns=t["columns"])


def _value(row, rc, K, r, seed, per_year, basis="laguerre", euler=False, **kw):
    S, dt = gbm_paths(row.S, r, row.sigma, row.T, rc["n_half"], seed, per_year, euler=euler)
    scale = K if rc["scale_by_strike"] else 1.0
    out = lsm(S, dt, K, r, basis=BASES[basis], scale=kw.pop("scale", scale), **kw)
    del S
    return out


def benchmarks(tab: pd.DataFrame, rc: dict, K: float, r: float, per_year: int) -> pd.DataFrame:
    fd = rc["fd"]
    tab = tab.copy()
    tab["bs_euro"] = [bs_put(x.S, K, r, x.sigma, x.T) for x in tab.itertuples()]
    tab["fd_bermudan"] = [fd_put(x.S, K, r, x.sigma, x.T, fd["steps_per_year"], fd["n_space"], fd["s_max"], per_year)
                          for x in tab.itertuples()]
    tab["fd_continuous"] = [fd_put(x.S, K, r, x.sigma, x.T, fd["steps_per_year"], fd["n_space"], fd["s_max"], None)
                            for x in tab.itertuples()]
    return tab


def table1(tab: pd.DataFrame, rc: dict, K: float, r: float, per_year: int) -> pd.DataFrame:
    vals = [_value(x, rc, K, r, rc["seeds"]["table1"] + i, per_year)[:2] for i, x in enumerate(tab.itertuples())]
    tab = tab.copy()
    tab["ours_lsm"], tab["ours_se"] = zip(*vals)
    tab["z_vs_paper"] = (tab.ours_lsm - tab.lsm) / np.sqrt(tab.ours_se**2 + tab.lsm_se**2)
    tab["ours_minus_fd"] = tab.ours_lsm - tab.fd_bermudan
    tab["paper_minus_paper_fd"] = tab.lsm - tab.fd_american
    return tab


def common_seed_gaps(tab: pd.DataFrame, rc: dict, K: float, r: float, per_year: int) -> list[float]:
    """Table 1 recomputed with ONE seed for all 20 rows, as the paper appears to have done (its Table 2 first-seed
    rows equal Table 1). With common random numbers the mean LSM - FD gap is a single draw."""
    s = rc["seeds"]
    out = []
    for j in range(int(s["n_common"])):
        gaps = [_value(x, rc, K, r, s["common"] + j, per_year)[0] - x.fd_bermudan for x in tab.itertuples()]
        out.append(float(np.mean(gaps)))
    return out


def table2(targets: dict, tab: pd.DataFrame, rc: dict, K: float, r: float, per_year: int) -> pd.DataFrame:
    """In-sample vs out-of-sample: fit the regressions on one path set, freeze them, value on fresh paths."""
    s, t2 = rc["seeds"], targets["table2"]
    fd = tab.set_index(["S", "sigma", "T"]).fd_bermudan
    rows = []
    for j, (S0, sig, T) in enumerate(t2["options"]):
        for rep in range(len(t2["in_sample"][j])):
            seed = s["table2"] + 100 * j + rep
            row = SimpleNamespace(S=S0, sigma=sig, T=T)
            v_in, se_in, betas, _ = _value(row, rc, K, r, seed, per_year)
            v_out, se_out, _, _ = _value(row, rc, K, r, seed + s["table2_out_offset"], per_year, betas=betas)
            rows.append({"S": S0, "sigma": sig, "T": T, "seed": rep + 1, "in": v_in, "se_in": se_in, "out": v_out,
                         "se_out": se_out, "diff": v_in - v_out, "fd": fd.loc[(S0, sig, T)],
                         "paper_in": t2["in_sample"][j][rep], "paper_out": t2["out_of_sample"][j][rep]})
    return pd.DataFrame(rows)


def variants(tab: pd.DataFrame, targets: dict, rc: dict, K: float, r: float, per_year: int) -> dict:
    """Implementation choices that might explain a level difference, each on the Table 2 options x 5 seeds."""
    fd = tab.set_index(["S", "sigma", "T"]).fd_bermudan
    spec = {"paper": {}, "all_paths": {"itm_only": False}, "three_functions": {"n_basis": 3},
            "euler": {"euler": True}}
    out = {}
    for name in rc["variants"]:
        gaps = []
        for j, (S0, sig, T) in enumerate(targets["table2"]["options"]):
            for rep in range(5):
                row = SimpleNamespace(S=S0, sigma=sig, T=T)
                v = _value(row, rc, K, r, rc["seeds"]["variants"] + 100 * j + rep, per_year, **spec[name])[0]
                gaps.append(v - fd.loc[(S0, sig, T)])
        g = np.array(gaps)
        out[name] = {"mean_gap": float(g.mean()), "se": float(g.std(ddof=1) / np.sqrt(len(g))), "n": int(len(g))}
    return out


def basis_study(tab: pd.DataFrame, rc: dict, K: float, r: float, per_year: int) -> pd.DataFrame:
    """Section 8.3: same paths, four bases; plus Laguerre on raw (unscaled) prices."""
    rows = []
    for i, x in enumerate(tab.iloc[rc["basis_study_rows"]].itertuples()):
        S, dt = gbm_paths(x.S, r, x.sigma, x.T, rc["n_half"], rc["seeds"]["bases"] + i, per_year)
        rec = {"S": x.S, "sigma": x.sigma, "T": x.T, "fd": x.fd_bermudan}
        for name, f in BASES.items():
            rec[name] = lsm(S, dt, K, r, basis=f, scale=K)[0]
        rec["laguerre_raw"] = lsm(S, dt, K, r, basis=BASES["laguerre"], scale=1.0)[0]
        rows.append(rec)
        del S
    df = pd.DataFrame(rows)
    df["spread_poly_bases"] = df[["laguerre", "powers", "hermite"]].max(axis=1) - df[["laguerre", "powers", "hermite"]].min(axis=1)
    return df


def exercise_grid(rc: dict, K: float, r: float) -> pd.DataFrame:
    """Beyond the paper: from European (1 date) to American, LSM against finite differences."""
    o, fd = rc["exercise_grid"]["option"], rc["fd"]
    rows = []
    for m in rc["exercise_grid"]["dates_per_year"]:
        S, dt = gbm_paths(o["S"], r, o["sigma"], o["T"], rc["n_half"], rc["seeds"]["exercise_grid"], m)
        v, se, _, _ = lsm(S, dt, K, r, scale=K)
        del S
        rows.append({"dates_per_year": m, "lsm": v, "se": se,
                     "fd": fd_put(o["S"], K, r, o["sigma"], o["T"], fd["steps_per_year"], fd["n_space"], fd["s_max"], m)})
    df = pd.DataFrame(rows)
    df["european"] = bs_put(o["S"], K, r, o["sigma"], o["T"])
    df["american"] = fd_put(o["S"], K, r, o["sigma"], o["T"], fd["steps_per_year"], fd["n_space"], fd["s_max"], None)
    return df


def run_replication(cfg: dict, targets: dict) -> dict:
    rc = cfg["replication"]
    t1 = targets["table1"]
    K, r, m = t1["strike"], t1["rate"], t1["exercise_per_year"]
    we = targets["worked_example"]
    ex = worked_example(np.array(we["paths"]), we["strike"], we["rate"])
    tab = benchmarks(table1_frame(targets), rc, K, r, m)
    tab = table1(tab, rc, K, r, m)
    return {"worked_example": ex, "table1": tab, "common_seed_gaps": common_seed_gaps(tab, rc, K, r, m),
            "table2": table2(targets, tab, rc, K, r, m), "variants": variants(tab, targets, rc, K, r, m),
            "bases": basis_study(tab, rc, K, r, m), "exercise_grid": exercise_grid(rc, K, r)}
