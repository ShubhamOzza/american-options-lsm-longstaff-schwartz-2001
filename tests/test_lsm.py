"""Unit tests for the pricing code plus checks that published results match the paper and the README."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from lsm.algorithm import european_mc, gbm_paths, gbm_paths_with_dividends, laguerre, lsm, worked_example
from lsm.config import ROOT, load_config, load_targets
from lsm.data import projected_dividends, third_friday
from lsm.market import parity_discount
from lsm.pricing import black76, black76_iv, bs_put, fd_put

CFG, TARGETS = load_config(), load_targets()


def test_worked_example_matches_paper():
    we = TARGETS["worked_example"]
    out = worked_example(np.array(we["paths"]), we["strike"], we["rate"])
    assert round(out["american"], 4) == we["american"]
    assert round(out["european"], 4) == we["european"]
    assert out["exercise_dates"] == we["exercise_dates"]
    assert np.allclose(np.round(out["coef_t1"], 3), we["coef_t1"])
    # the paper truncates the t = 2 quadratic term (-1.81358 printed as -1.813)
    assert np.allclose(out["coef_t2"], we["coef_t2"], atol=1e-3)


def test_black76_matches_black_scholes_and_parity():
    S, K, r, sig, T = 40.0, 42.0, 0.06, 0.25, 0.75
    D, F = np.exp(-r * T), S * np.exp(r * T)
    assert float(black76(F, K, D, sig, T, False)) == pytest.approx(bs_put(S, K, r, sig, T), rel=1e-12)
    c, p = black76(F, K, D, sig, T, True), black76(F, K, D, sig, T, False)
    assert float(c - p) == pytest.approx(D * (F - K), abs=1e-12)
    assert black76_iv(float(p), F, K, D, T, False, (1e-4, 5.0)) == pytest.approx(sig, rel=1e-8)


def test_fd_european_limit_and_ordering():
    fd = CFG["replication"]["fd"]
    args = (36.0, 40.0, 0.06, 0.2, 1.0, fd["steps_per_year"] // 5, fd["n_space"] // 2, fd["s_max"])
    euro = fd_put(*args, exercise_per_year=1)          # one date a year = expiry only
    berm = fd_put(*args, exercise_per_year=50)
    amer = fd_put(*args, exercise_per_year=None)
    assert euro == pytest.approx(bs_put(36.0, 40.0, 0.06, 0.2, 1.0), abs=2e-3)
    assert euro < berm < amer


def test_gbm_paths_are_martingales_after_discounting():
    S, dt = gbm_paths(40.0, 0.06, 0.3, 1.0, 50000, 1, 12)
    assert np.mean(S[:, -1]) * np.exp(-0.06) == pytest.approx(40.0, rel=2e-3)


def test_lsm_with_one_date_is_european():
    S, dt = gbm_paths(40.0, 0.06, 0.2, 1.0, 50000, 3, 1)
    v, se, _, _ = lsm(S, dt, 40.0, 0.06)
    assert abs(v - bs_put(40.0, 40.0, 0.06, 0.2, 1.0)) < 3 * se


def test_call_without_dividends_is_not_exercised_early():
    """With r > 0 and no dividends an American call equals the European one (Merton)."""
    S, dt = gbm_paths(40.0, 0.05, 0.2, 0.5, 50000, 5, 50)
    v, se, _, when = lsm(S, dt, 40.0, 0.05, is_call=True)
    euro = european_mc(S, dt, 40.0, 0.05, is_call=True)
    assert abs(v - euro) < 3 * se


def test_dividend_paths_match_black_on_dividend_adjusted_forward():
    S0, r, sig, T = 100.0, 0.04, 0.2, 1.0
    times = np.linspace(1 / 252, T, 252)
    divs = [(0.3, 1.5), (0.8, 1.5)]
    z = np.random.default_rng(0).standard_normal((40000, len(times)))
    S, dt = gbm_paths_with_dividends(S0, r, sig, times, divs, np.vstack([z, -z]))
    F = (S0 - sum(a * np.exp(-r * t) for t, a in divs)) * np.exp(r * T)
    assert np.mean(S[:, -1]) == pytest.approx(F, rel=2e-3)


def test_laguerre_basis():
    x = np.array([0.0, 1.0])
    B = laguerre(x)
    assert np.allclose(B[0], [1, 1, 1, 1])
    assert np.allclose(B[1], [1, np.exp(-0.5), 0, np.exp(-0.5) * (1 - 2 + 0.5)])


def test_third_friday_and_projection():
    assert str(third_friday(2027, 3).date()) == "2027-03-19"
    divs = pd.DataFrame({"ex_date": ["2026-03-20", "2026-06-18", "2026-09-18", "2026-12-18"],
                         "amount": [1.0, 1.1, 1.2, 1.3]})
    fut = projected_dividends(divs, pd.Timestamp("2026-12-24T18:00:00Z"), 1.0, CFG["market"])
    assert fut["ex_date"].tolist() == ["2027-03-19", "2027-06-18", "2027-09-17", "2027-12-17"]
    assert fut["amount"].tolist() == [1.0, 1.1, 1.2, 1.3]


def test_parity_discount_ignores_a_stale_strike():
    D, F = 0.98, 100.0
    K = np.arange(80.0, 121.0, 1.0)
    c = black76(F, K, D, 0.2, 0.5, True)
    p = black76(F, K, D, 0.2, 0.5, False)
    c[5] += 3.0  # one stale quote
    rows = [{"type": "call", "strike": k, "mid": v} for k, v in zip(K, c)] + \
           [{"type": "put", "strike": k, "mid": v} for k, v in zip(K, p)]
    assert parity_discount(pd.DataFrame(rows), 41) == pytest.approx(D, abs=1e-9)


results_file = ROOT / "reports" / "results.json"


@pytest.mark.skipif(not results_file.exists(), reason="run python -m lsm.run_all first")
def test_results_consistent_with_paper_tolerances():
    res = json.loads(results_file.read_text(encoding="utf-8"))
    rep = res["replication"]
    assert rep["worked"]["american_match"] and rep["worked"]["european_match"]
    assert rep["euro_n_match"] == len(TARGETS["table1"]["rows"])
    t1 = pd.read_csv(ROOT / "reports" / "table1.csv")
    assert rep["max_abs_z"] == pytest.approx(t1["z_vs_paper"].abs().max())
    mk = res["market"]
    assert mk["claims"]["n_quotes"] == mk["n_puts"] + mk["n_calls"]


@pytest.mark.skipif(not results_file.exists(), reason="run python -m lsm.run_all first")
def test_documents_in_sync_with_results():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "render.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.skipif(not results_file.exists(), reason="run python -m lsm.run_all first")
def test_notebook_text_in_sync_with_results():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "make_notebook.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_render_writes_yes_no_values_as_words():
    sys.path.insert(0, str(ROOT / "tools"))
    from render import render_text
    ctx = {"results": {"a": True, "b": False}}
    assert render_text("{{results.a?passes|fails}} {{results.b?passes|fails}}", ctx) == "passes fails"


def test_dual_upper_bound_sits_above_the_lower_bound():
    from lsm.duality import bounds
    b = bounds(40.0, 40.0, 0.06, 0.2, 1.0, 50, n_half_fit=5000, n_half_low=5000, n_outer=400, n_inner=20, seed=11)
    assert b["up"] > b["low"] - 3 * np.hypot(b["up_se"], b["low_se"])


def test_dual_with_no_exercise_rule_is_still_above_the_european_value():
    from lsm.duality import dual_upper_bound
    from lsm.pricing import bs_put
    up, se, _ = dual_upper_bound(40.0, 40.0, 0.06, 0.2, 1.0, 50, betas={}, n_outer=400, n_inner=20, seed=3)
    assert up > bs_put(40.0, 40.0, 0.06, 0.2, 1.0) - 3 * se
