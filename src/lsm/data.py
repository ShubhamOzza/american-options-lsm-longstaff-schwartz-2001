"""Real option quotes for the extension: SPY (American, cash dividends) and SPX (European) from Yahoo Finance.

One snapshot of both chains is downloaded and stored in data/, so every number can be recomputed from the files.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .config import path

COLUMNS = ["expiry", "type", "contractSymbol", "strike", "bid", "ask", "lastPrice", "lastTradeDate", "volume",
           "openInterest"]


def is_third_friday(expiry: str) -> bool:
    d = datetime.fromisoformat(expiry)
    return d.weekday() == 4 and 15 <= d.day <= 21


def download_snapshot(cfg: dict) -> None:
    """SPY chain for every expiry up to max_years, the SPX chain for the same dates, and SPY's dividend history."""
    import yfinance as yf

    mk = cfg["market"]
    today = datetime.now(timezone.utc).date()
    spy, spx = yf.Ticker(mk["american"]), yf.Ticker(mk["european"])
    keep = [e for e in spy.options if (datetime.fromisoformat(e).date() - today).days <= 366 * mk["max_years"] + 7]
    spx_dates = set(spx.options)
    frames = []
    for exp in keep:
        if exp not in spx_dates:
            continue
        for name, tk in (("SPY", spy), ("SPX", spx)):
            ch = tk.option_chain(exp)
            for kind, df in (("call", ch.calls), ("put", ch.puts)):
                df = df.copy()
                df["expiry"], df["type"], df["underlying"] = exp, kind, name
                frames.append(df[COLUMNS + ["underlying"]])
    snap = pd.concat(frames, ignore_index=True)
    snap["lastTradeDate"] = pd.to_datetime(snap["lastTradeDate"], utc=True)
    divs = spy.dividends.rename("amount").reset_index()
    divs.columns = ["ex_date", "amount"]
    divs["ex_date"] = pd.to_datetime(divs["ex_date"]).dt.tz_localize(None).dt.date.astype(str)
    h_spy, h_spx = spy.history(period="10d"), spx.history(period="10d")
    meta = {"source": "Yahoo Finance via yfinance", "american": mk["american"], "european": mk["european"],
            "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "last_trade_utc": snap.loc[snap["underlying"] == "SPX", "lastTradeDate"].max().isoformat(),
            "spy_close": float(h_spy["Close"].iloc[-1]), "spx_close": float(h_spx["Close"].iloc[-1]),
            "close_date": str(h_spy.index[-1].date()), "n_rows": int(len(snap)),
            "n_expiries": int(snap["expiry"].nunique())}
    snap.to_csv(path(mk["snapshot_csv"]), index=False)
    divs.to_csv(path(mk["dividends_csv"]), index=False)
    path(mk["snapshot_meta"]).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_snapshot(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    mk = cfg["market"]
    snap = pd.read_csv(path(mk["snapshot_csv"]))
    snap["lastTradeDate"] = pd.to_datetime(snap["lastTradeDate"], utc=True)
    divs = pd.read_csv(path(mk["dividends_csv"]))
    meta = json.loads(path(mk["snapshot_meta"]).read_text(encoding="utf-8"))
    return snap, divs, meta


def root_of(symbol: str) -> str:
    return re.match(r"[A-Z]+", symbol).group(0)


def year_fraction(expiry: str, root: str, valuation: pd.Timestamp, mk: dict) -> float:
    hh, mm = map(int, mk["settle_time"][root].split(":"))
    settle = datetime.fromisoformat(expiry).replace(hour=hh, minute=mm, tzinfo=ZoneInfo(mk["timezone"]))
    return (settle - valuation.to_pydatetime()).total_seconds() / (86400 * mk["day_count"])


def third_friday(year: int, month: int) -> pd.Timestamp:
    first = pd.Timestamp(year=year, month=month, day=1)
    return first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)


def projected_dividends(divs: pd.DataFrame, valuation: pd.Timestamp, horizon_years: float, mk: dict) -> pd.DataFrame:
    """Future ex-dates and amounts: last year's dividends, one year on, each moved to the third Friday of its month."""
    d = divs.assign(ex=pd.to_datetime(divs["ex_date"]))
    v = valuation.tz_convert(mk["timezone"]).tz_localize(None).normalize()
    last_year = d[(d["ex"] > v - pd.DateOffset(years=mk["dividend_lookback_years"])) & (d["ex"] <= v)]
    out, k = [], 1
    while True:
        shifted = last_year.assign(ex=[third_friday(e.year + k, e.month) for e in last_year["ex"]])
        shifted = shifted[shifted["ex"] > v]
        if shifted.empty or (shifted["ex"].min() - v).days / mk["day_count"] > horizon_years:
            break
        out.append(shifted)
        k += 1
    fut = pd.concat(out) if out else last_year.iloc[:0]
    fut = fut[(fut["ex"] - v).dt.days / mk["day_count"] <= horizon_years]
    return pd.DataFrame({"ex_date": fut["ex"].dt.date.astype(str), "amount": fut["amount"].to_numpy(),
                         "t": ((fut["ex"] - v).dt.days / mk["day_count"]).to_numpy()}).sort_values("t")


def trading_day_times(valuation: pd.Timestamp, expiry: str, mk: dict) -> np.ndarray:
    """Exercise dates: each weekday close after the valuation time up to and including expiry, in years."""
    tz = ZoneInfo(mk["timezone"])
    v = valuation.tz_convert(mk["timezone"])
    days = pd.bdate_range(v.normalize().tz_localize(None) + pd.Timedelta(days=1), expiry)
    hh, mm = map(int, mk["settle_time"]["SPY"].split(":"))
    closes = [datetime(d.year, d.month, d.day, hh, mm, tzinfo=tz) for d in days]
    return np.array([(c - v.to_pydatetime()).total_seconds() / (86400 * mk["day_count"]) for c in closes])
