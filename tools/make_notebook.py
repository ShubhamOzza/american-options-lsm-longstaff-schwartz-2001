"""Write notebooks/Longstaff_Schwartz_2001_Replication.ipynb (executed afterwards with nbconvert).

The fast parts (worked example, one Table 1 option, the SPX curve and smile, one SPY option) are computed live in
the notebook. The slow parts are read from reports/, written by `python -m lsm.run_all`. Numbers in the prose are
{{tokens}} filled from reports/results.json, paper/targets.json and config.yaml by tools/render.py, the same way
the README is built, so no result is typed by hand.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "Longstaff_Schwartz_2001_Replication.ipynb"

CELLS = [
("md", """# American options by simulation: a replication of Longstaff & Schwartz (2001)

**Paper:** {{config.paper.citation}}

**The paper's claim.** An option with early exercise can be priced by plain Monte Carlo simulation. The hard part
is deciding, on each simulated path, whether to exercise or wait. Longstaff and Schwartz estimate the value of
waiting with an ordinary least-squares regression across the paths, working backwards from expiry. They show the
method on an eight-path example and on 20 American puts (Table 1), where the simulated prices land within about a
cent of a finite-difference solution.

**What I did.** I rebuilt the method from the paper and checked it against every number it prints for the worked
example, Table 1, the overfitting test in Table 2 and the basis-function test in Section 8.3. Then I took it to real
American options: {{results.market.claims.n_quotes}} SPY puts and calls from one market snapshot, priced with
volatilities taken from the European SPX option chain at the same moment. The two pass marks for that test were
written into `config.yaml` and committed before I priced a single SPY option.

**How to read this notebook.** The fast steps are computed live below. The full tables and the SPY run take about
a quarter of an hour, so those cells read `reports/`, which `python -m lsm.run_all` writes. Every number in the text
is filled in from those files when the notebook is built; none is typed by hand."""),

("code", """import json, sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display

from lsm.config import load_config, load_targets
from lsm.algorithm import BASES, worked_example, gbm_paths, gbm_paths_with_dividends, lsm, european_mc
from lsm.pricing import bs_put, black76, fd_put
from lsm.data import load_snapshot, projected_dividends, trading_day_times
from lsm.market import spx_smiles, spy_quotes, spy_spot
from lsm import vizstyle as vs

cfg, targets = load_config(), load_targets()          # every setting, and the numbers transcribed from the paper
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
tab = lambda name: pd.DataFrame(res["tables"][name]["rows"])
pd.set_option("display.width", 160)
vs.apply()"""),

("md", """## 1. The problem and the idea

An American put lets its holder sell the stock at the strike on any exercise date up to expiry. On each date the
holder compares two numbers: what exercising pays now, K - S, and what keeping the option is worth. The second
number is the expected discounted value of the option's future cash flows given everything known today. That
conditional expectation is the whole difficulty. A binomial tree or a finite-difference grid gets it from the
neighbouring nodes. A simulation cannot, because each path has only one future.

Longstaff and Schwartz estimate it by regression. Start at expiry, where the value is just the payoff, and step
backwards. At each date, take the paths where the option is in the money, and regress the discounted cash flow each
of those paths actually received later on a few functions of today's stock price. The fitted value is the estimated
value of waiting. Where exercising now pays more than that, the path exercises, and its cash flow is replaced.

Two details matter. The regression uses only in-the-money paths, because exercise is only a question when it pays
something, and the fit is better in the region where the decision is made. And the method works because a
conditional expectation is the least-squares projection of the future cash flow onto functions of the current
state, so with enough paths and a flexible enough basis, the regression converges to it."""),

("md", """## 2. Design

| Choice | Setting | Why |
|---|---|---|
| Paths | {{config.replication.n_half}} plus their antithetic mirror images | Section 3 of the paper; antithetic pairs cut the variance for free |
| Exercise dates | {{targets.table1.exercise_per_year}} a year | the paper's contract, strictly a Bermudan put |
| Regression basis | a constant plus three weighted Laguerre polynomials | the paper's choice |
| Price scaling | stock price divided by the strike before the basis | Section 8.3; on raw prices the weighted Laguerre terms are almost zero (tested in sections 5 and 9) |
| Regression sample | in-the-money paths only | the paper's choice; regressing on all paths is tested in section 8 |
| Benchmark | fully implicit finite differences, {{config.replication.fd.steps_per_year}} time steps a year, {{config.replication.fd.n_space}} price steps | a near-exact value for each option |
| Pass marks | Black-Scholes within {{config.replication.tolerance.european_abs}}; each simulated value within {{config.replication.tolerance.lsm_z_max}} combined standard errors of the paper's | the paper prints three decimals and its own standard errors |
| Real-data test | SPY options, SPX volatilities, pass marks fixed in `config.yaml` before pricing | section 11 |"""),

("md", """## 3. The worked example, step by step

Section 1 of the paper prices an American put on eight stock-price paths with three exercise dates, strike
{{targets.worked_example.strike}} and a riskless rate of {{targets.worked_example.rate:.0%}}. Everything is small
enough to check by hand, which makes it the right first test: if the regressions, the exercise decisions or the
final values differ here, nothing later can be trusted.

The paths come from `paper/targets.json`, where I transcribed them from the paper."""),

("code", """we = targets["worked_example"]
paths, K_we, r_we = np.array(we["paths"]), we["strike"], we["rate"]
disc = np.exp(-r_we)          # one period is one year in the example
pd.DataFrame(paths, columns=[f"t = {t}" for t in range(paths.shape[1])], index=pd.Index(range(1, 9), name="path"))"""),

("md", """At t = 3 the put simply pays max(K - S, 0). Then, at t = 2 and t = 1, the code below does the paper's three
moves: pick the in-the-money paths; regress the discounted cash flow each one receives later (Y) on 1, X and X²,
where X is today's price; exercise wherever K - X beats the fitted continuation value. A path that exercises early
gives up its later cash flow, so its row of the cash-flow matrix is overwritten."""),

("code", """n_t = paths.shape[1] - 1
cash = np.maximum(K_we - paths[:, n_t], 0)        # what each path pays if held to expiry
when = np.where(cash > 0, n_t, 0)                # date of that cash flow (0 = the path never pays)
for t in range(n_t - 1, 0, -1):
    itm = K_we - paths[:, t] > 0
    X = paths[itm, t]
    Y = cash[itm] * disc ** (np.where(when[itm] > 0, when[itm], n_t) - t)    # later cash flow, discounted to t
    b = np.polyfit(X, Y, 2)[::-1]                                          # regress Y on 1, X, X^2
    continuation = b[0] + b[1] * X + b[2] * X ** 2
    exercise_now = K_we - X
    stop = exercise_now > continuation
    print(f"t = {t}:  E[Y | X] = {b[0]:.3f} + {b[1]:.3f} X + {b[2]:.3f} X^2")
    display(pd.DataFrame({"path": np.where(itm)[0] + 1, "X": X, "Y": Y.round(4), "exercise now": exercise_now.round(4),
                          "continuation": continuation.round(4), "exercise?": stop}).set_index("path"))
    rows = np.where(itm)[0][stop]
    cash[rows] = K_we - paths[rows, t]
    when[rows] = t

american = np.mean(np.where(when > 0, cash * disc ** when, 0.0))
european = np.mean(np.maximum(K_we - paths[:, n_t], 0) * disc ** n_t)
print("exercise date by path:", when.tolist())
print(f"American put {american:.4f}, European put {european:.4f}")"""),

("md", """The same calculation lives in the package as `lsm.algorithm.worked_example`. Here it is next to the paper's
printed values:"""),

("code", """pkg = worked_example(paths, K_we, r_we)
pd.DataFrame({"paper": [we["coef_t2"], we["coef_t1"], we["exercise_dates"], we["american"], we["european"]],
              "this notebook": [None, None, when.tolist(), round(american, 4), round(european, 4)],
              "package": [np.round(pkg["coef_t2"], 3).tolist(), np.round(pkg["coef_t1"], 3).tolist(),
                          pkg["exercise_dates"], round(pkg["american"], 4), round(pkg["european"], 4)]},
             index=["regression at t = 2", "regression at t = 1", "exercise date by path", "American", "European"])"""),

("md", """Everything matches. Paths 4, 6, 7 and 8 exercise at t = 1, path 3 waits to t = 3, and the American and
European values equal the paper's {{targets.worked_example.american}} and {{targets.worked_example.european}}.
The one visible difference is the X² term at t = 2: the paper prints {{targets.worked_example.coef_t2.2}}, and the
unrounded value is {{results.replication.worked.coef_t2_x2_unrounded:.5f}}. The paper cut the digits where I
rounded them. The difference between the two values, {{targets.worked_example.american}} -
{{targets.worked_example.european}}, is the early-exercise premium: what the right to exercise early is worth."""),

("md", """## 4. The benchmarks: Black-Scholes and finite differences

Table 1 judges the simulation against two reference values. The European put has the Black-Scholes formula. The
American one has no formula, so the paper solves the Black-Scholes partial differential equation on a grid with
finite differences, applying the exercise rule as it steps back from expiry.

The paper does not say on which dates its grid lets the holder exercise. It could be every time step, which is a
true American put, or only the {{targets.table1.exercise_per_year}} dates a year that the simulated option has,
which is a Bermudan put. The two differ by more than a cent, the precision Table 1 is judged at, so I solve both and
let the paper's numbers decide. Here is one option, S = 40, σ = 0.2, T = 1:"""),

("code", """t1, rc = targets["table1"], cfg["replication"]
row = dict(zip(t1["columns"], t1["rows"][8]))           # S = 40, sigma = 0.2, T = 1
K, r, per_year = t1["strike"], t1["rate"], t1["exercise_per_year"]
fd_bermudan = fd_put(row["S"], K, r, row["sigma"], row["T"], **rc["fd"], exercise_per_year=per_year)
fd_american = fd_put(row["S"], K, r, row["sigma"], row["T"], **rc["fd"], exercise_per_year=None)
pd.Series({"Black-Scholes European (ours)": bs_put(row["S"], K, r, row["sigma"], row["T"]),
           "European (paper)": row["euro"],
           f"finite differences, exercise {per_year} times a year": fd_bermudan,
           "finite differences, exercise at every step": fd_american,
           "finite differences (paper)": row["fd_american"]}).round(4)"""),

("md", """For this option the Bermudan grid gives the paper's value and the continuous one comes out higher. Section 6
shows the same pattern on all 20 options."""),

("md", """## 5. One Table 1 option by simulation

Now the method itself on the same option: {{config.replication.n_half}} paths plus antithetic copies,
{{targets.table1.exercise_per_year}} exercise dates a year, the Laguerre basis on S/K. The seed is the one the full
run uses for this row, so the value equals the Table 1 entry in section 6. I also run the same paths with the basis
applied to the raw price, without dividing by the strike, which Section 8.3 of the paper says not to do."""),

("code", """S, dt = gbm_paths(row["S"], r, row["sigma"], row["T"], rc["n_half"], rc["seeds"]["table1"] + 8, per_year)
v, se, betas, when_paths = lsm(S, dt, K, r)
v_raw = lsm(S, dt, K, r, scale=1.0)[0]
pd.Series({"LSM, basis on S/K": v, "standard error": se, "LSM, basis on raw S": v_raw,
           "LSM (paper)": row["lsm"], "s.e. (paper)": row["lsm_se"], "finite differences, Bermudan": fd_bermudan,
           "share of paths exercised early": np.mean((when_paths >= 0) & (when_paths < S.shape[1] - 1))}).round(4)"""),

("md", """The simulated value sits next to the paper's and the finite-difference value, as the standard error says it should.
On raw prices the weighted Laguerre polynomials carry a factor exp(-S/2), which at S = 40 is about 2 × 10⁻⁹, so three of
the four regressors are almost zero and the regression cannot separate them. The exercise rule gets worse and the
value drops: any rule other than the optimal one can only lower the price of the option it defines."""),

("md", """## 6. Table 1: twenty American puts

The full run prices all 20 options in the paper's Table 1 (S from 36 to 44, σ of 0.2 and 0.4, T of 1 and 2 years),
each with its own {{config.replication.n_half}} antithetic pairs. The z column is our LSM value minus the paper's,
divided by the two standard errors combined."""),

("code", """tab("table1")"""),

("code", """display(Image(str(ROOT / "figures" / "fig1_table1_gaps.png")))"""),

("md", """**Reading the table.**

* The Black-Scholes European values: {{results.replication.euro_n_match}} of 20 equal the paper's to three decimals.
* The finite-difference benchmark is the Bermudan option. Against the paper's column, my Bermudan grid has a mean
  absolute gap of {{results.replication.fd_bermudan_mean_gap:.4f}} (largest {{results.replication.fd_bermudan_max_gap:.4f}}),
  while the continuous-exercise grid sits {{results.replication.fd_continuous_mean_signed:+.4f}} higher on average.
  So the paper compares like with like: a 50-date simulation against a 50-date grid.
* The simulated values agree row by row. {{results.replication.n_z_over_max}} of 20 rows differ from the paper's by
  more than two combined standard errors; the largest |z| is {{results.replication.max_abs_z:.2f}}. My standard
  errors run from {{results.replication.ours_se_min:.3f}} to {{results.replication.ours_se_max:.3f}}, the same range
  as the paper's {{targets.table1.claim_se_range.0}} to {{targets.table1.claim_se_range.1}}.
* The paper says {{targets.table1.claim_within_one_cent}} of its 20 values are within one cent of the
  finite-difference value. Its printed table gives {{results.replication.paper_within_cent}}; mine gives
  {{results.replication.ours_within_cent}}.

**One thing that does not match: the average level.** My simulated values sit
{{results.replication.ours_mean_gap_cents:+.2f}} cents from the finite-difference value on average, the paper's
{{results.replication.paper_mean_gap_cents:+.2f}} cents. The paper's Table 2 repeats its Table 1 values as the first
seed of each option, which suggests one random stream was reused for all 20 options. With common random numbers,
the average gap across the table is a single draw rather than an average of 20 independent ones. To see how much that
draw can move, I re-ran Table 1 with {{results.replication.n_common_seeds}} different common seeds: the average gap
ranged from {{results.replication.common_seed_min_cents:+.2f}} to {{results.replication.common_seed_max_cents:+.2f}}
cents. The paper's level sits inside that range, so a single shared seed is enough to explain it."""),

("md", """## 7. Table 2: does the regression overfit?

The same paths are used to fit the exercise rule and to value the option. That raises a fair worry: the rule might
learn the noise in those particular paths, which would push the in-sample value up. The paper's test is simple.
Fit the regression coefficients on one set of paths, freeze them, and value the option on a fresh set. If the
in-sample value is not systematically higher, the rule is not overfitting. Table 2 does this for 8 options with five
seeds each."""),

("code", """pd.Series(res["replication"]["table2"]).round(4)"""),

("md", """The mean in-sample minus out-of-sample difference is {{results.replication.table2.ours_mean_diff_36_cents:+.2f}}
cents at S = 36 and {{results.replication.table2.ours_mean_diff_44_cents:+.2f}} cents at S = 44, against the paper's
{{results.replication.table2.paper_mean_diff_36_cents:+.1f}} and {{results.replication.table2.paper_mean_diff_44_cents:+.1f}}.
None of my {{results.replication.table2.n}} differences is larger than two standard errors
({{results.replication.table2.share_beyond_2_single_se:.0%}}); the paper reports about
{{results.replication.table2.paper_claim_share:.0%}}. Same conclusion as the paper: with 100,000 paths and four basis
functions there is nothing to overfit with."""),

("md", """## 8. Why is the paper's level lower?

Across the Table 2 options the paper's in-sample values sit {{results.replication.table2.paper_in_minus_fd_cents:+.2f}}
cents from the finite-difference value, and mine {{results.replication.table2.ours_in_minus_fd_cents:+.2f}} cents.
Section 6 shows a shared seed can explain a difference of that size. Still, I wanted to rule out that the paper did
something differently. Each implementation choice below is a plausible reading of the text; each runs on the same
eight options with five seeds."""),

("code", """tab("variants")"""),

("md", """None of them lands on the paper's level. Regressing on every path, or dropping one basis function, makes the
rule worse and pushes the values below the paper's; simulating with Euler steps instead of exact lognormal steps
pushes them up. With no variant that fits, I report the gap and do not tune it away."""),

("md", """## 9. Section 8.3: does the choice of basis matter?

The paper says the results are "{{targets.section83.claim}}" with powers of S, with Hermite polynomials or with
trigonometric functions in place of the Laguerre polynomials. I run all of them on the same paths for six Table 1
options, so the only thing that changes between columns is the basis."""),

("code", """tab("bases")"""),

("md", """The three polynomial bases agree within {{results.replication.bases.max_spread_poly_cents:.2f}} cents, which
confirms the paper's claim. The trigonometric basis falls up to {{results.replication.bases.trig_max_shortfall_cents:.2f}}
cents short; the paper does not say which trigonometric functions it used, so I cannot tell whether its choice was
better. The last column is the warning: Laguerre polynomials on raw prices miss by up to
{{results.replication.bases.raw_laguerre_atm_gap_cents:.1f}} cents. Dividing by the strike is needed to reproduce
Table 1."""),

("md", """## 10. From European to American: the exercise-date grid

The paper's option can be exercised {{targets.table1.exercise_per_year}} times a year. To see where that sits
between a European option (one date, at expiry) and a true American one (any time), I price the same put with more
and more exercise dates, by simulation and by finite differences."""),

("code", """display(tab("grid"))
display(Image(str(ROOT / "figures" / "fig2_exercise_dates.png")))"""),

("md", """With one exercise date the put is European ({{results.replication.exercise_grid.european:.4f}}); with exercise
at any time it is worth {{results.replication.exercise_grid.american:.4f}}. Most of the early-exercise premium
arrives with the first dozen dates a year, and the paper's 50-date contract is worth
{{results.replication.exercise_grid.bermudan_50:.4f}}, close to the American value. LSM and finite differences agree
at every grid size (largest |z| {{results.replication.exercise_grid.max_abs_z:.2f}})."""),

("md", """## 11. Real options: SPY

### Why SPY and SPX

A replication on simulated stocks shows the code is right. It does not show the method prices anything real. For
that I need American options where early exercise is worth something, and a way to price them that does not peek at
their own prices.

SPY options fit. They are American, and SPY pays a cash dividend every quarter, so deep in-the-money puts and calls
just before an ex-dividend date can be worth exercising early. SPX options on the same index are European and
trade at the same time. A volatility read off the SPX smile owes nothing to SPY option prices, so I can use it to
price SPY options and then compare with SPY's quotes. If the American model is right, it should beat the European
model exactly where early exercise matters.

### The data

One Yahoo Finance snapshot of both option chains plus SPY's dividend history, saved in `data/` so the run can be
repeated without downloading again."""),

("code", """snap, divs, meta = load_snapshot(cfg)
mk = cfg["market"]
val = pd.Timestamp(meta["last_trade_utc"])            # valuation time = last trade in the snapshot
display(snap.groupby("underlying").agg(quotes=("strike", "size"), expiries=("expiry", "nunique")))
pd.Series(meta)"""),

("md", """### Step 1: rates and forwards from SPX put-call parity

Put-call parity says C - P = D (F - K) for European options with the same strike and expiry, where D is the discount
factor and F the forward. So across strikes, C - P is a straight line in K with slope -D, and once D is known each
strike gives F = K + (C - P) / D. Two choices make this usable on real quotes:

* The slope is a Theil-Sen fit over the {{config.market.parity_strikes}} strikes nearest the money. Theil-Sen takes
  the median of pairwise slopes, so a few stale quotes do not tilt it.
* Rates from short expiries are mostly noise: a five-cent quote error over a few weeks moves the implied rate by
  tens of percent. So the discount curve is a robust (Huber) line r(T) = r0 + r1 T fitted only to expiries of at
  least {{config.market.curve_min_years}} years, and every expiry then takes its discount factor from that line."""),

("code", """smiles, curve = spx_smiles(snap, val, mk)
print(f"r(T) = {curve['r0']:.4f} + {curve['r1']:.4f} T, fitted on {curve['n_expiries']} expiries")
pd.DataFrame([{"expiry": e, "T (years)": s["T"], "rate": -np.log(s["D"]) / s["T"], "discount factor": s["D"],
               "SPX forward": s["F"], "quotes with an implied vol": len(s["k"])}
              for e, s in sorted(smiles.items(), key=lambda kv: kv[1]["T"])]).round(4).head(12)"""),

("md", """### Step 2: the volatility smile

For each SPX expiry I invert Black-76 on the out-of-the-money quotes (calls above the forward, puts below it), which
are the liquid ones. Each SPY option then takes the SPX implied volatility at the same log-moneyness k = log(K / F).
Matching on moneyness is what lets an index option price an ETF option: SPY trades at about a tenth of the index,
so the same strike means different things on the two, and SPY's forward also reflects its own dividends."""),

("code", """exp = res["market"]["expiries"][2]
s = smiles[exp]
lim = mk["max_abs_log_moneyness"]
keep = np.abs(s["k"]) <= 2 * lim
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.axvspan(-lim, lim, color=vs.NEUTRAL, alpha=0.15, lw=0)
ax.plot(s["k"][keep], 100 * s["iv"][keep], color=vs.SERIES[0], lw=2)
ax.text(0, 100 * s["iv"][keep].max(), "SPY strikes priced", ha="center", va="top", color=vs.INK, fontsize=9)
ax.set_xlabel("log-moneyness k = log(K / F)")
ax.set_ylabel("implied volatility (%)")
ax.set_title(f"SPX implied volatility, {exp} expiry")
plt.show()"""),

("md", """The smile slopes down: out-of-the-money puts (k < 0) carry higher volatility than calls, the usual crash
premium in index options. The shaded band is the range of SPY strikes I price, |k| up to {{config.market.max_abs_log_moneyness}}.

### Step 3: SPY's spot and dividends

SPY's forward is its spot minus the present value of the dividends paid before expiry, divided by the discount factor.
Dividends are projected from last year's: same amounts, paid on the third Friday of the same months, one year later.

The spot was the one place where my pre-registered choice turned out wrong. I had planned to use SPY's closing print,
but the snapshot is from a half-day session: SPY's last print was at 13:00 and the option quotes ran to 13:15,
while the index kept moving. The final specification uses SPY's closing ratio to SPX times the SPX spot implied by
put-call parity on the shortest SPX expiry, which is measured at the option-quote time and still uses no SPY option
price. Both versions are run and reported below."""),

("code", """specs = {"pre-registered: closing print": mk["preregistered_specification"], "final: SPX-implied at quote time": mk["specification"]}
spots = {name: spy_spot(meta, smiles, spec) for name, spec in specs.items()}
display(pd.Series(spots, name="SPY spot").round(2))
projected_dividends(divs, val, mk["max_years"], mk)"""),

("md", """### Step 4: price one SPY option, live

Each SPY option is priced the way the paper prices Table 1, with three changes that real SPY options need: one
exercise date per trading day, cash dividends subtracted from the paths on their ex-dates, and a control variate.
The control variate works like this. The same simulated paths also give a Monte Carlo value of the European option,
which has an exact Black-76 value. The simulation error in the European value is mostly shared with the American
value, so subtracting it cuts the noise:

American = LSM value - European Monte Carlo value + European Black-76 value.

Finally, an American option is worth at least its European value and at least what it pays if exercised now, so the
final value is floored at both. The floors were also added after pre-registration; the reason is further down.

Below, one in-the-money put is rebuilt from scratch with the same random numbers the full run used. It comes from the
first expiry with a dividend before it, and it is the put with the largest early-exercise premium among those where
the simulation, not a floor, sets the price. The last line checks it against the stored value."""),

("code", """spy = pd.read_csv(ROOT / "reports" / "spy_pricing.csv")
first = spy[spy["expiry"] == spy.loc[spy["n_dividends"] > 0, "expiry"].min()]
no_floor = (first["american_cv"] >= first["intrinsic_now"]) & (first["american_cv"] >= first["european"])
q = first[(first["type"] == "put") & (first["moneyness"] == "in the money") & no_floor].sort_values("eep").iloc[-1]

quotes = spy_quotes(snap, val, mk)
e_idx = sorted(quotes["expiry"].unique()).index(q["expiry"])        # the run seeds each expiry by its position
S0 = spots["final: SPX-implied at quote time"]
T = float(quotes.loc[quotes["expiry"] == q["expiry"], "T"].iloc[0])   # exact maturity (the CSV keeps 6 digits)
D = np.exp(-(curve["r0"] + curve["r1"] * T) * T)
r_spy = -np.log(D) / T
dv = projected_dividends(divs, val, T, mk)
dv = dv[dv["t"] <= T]
F = (S0 - np.sum(dv["amount"] * np.exp(-r_spy * dv["t"]))) / D
sigma = np.interp(np.log(q["strike"] / F), smiles[q["expiry"]]["k"], smiles[q["expiry"]]["iv"])
times = trading_day_times(val, q["expiry"], mk)
z = np.random.default_rng(mk["lsm"]["seed"] + e_idx).standard_normal((mk["lsm"]["n_half"], len(times)))
S_spy, dt_spy = gbm_paths_with_dividends(S0, r_spy, sigma, times, list(zip(dv["t"], dv["amount"])), np.vstack([z, -z]))
lsm_value, lsm_se, _, _ = lsm(S_spy, dt_spy, q["strike"], r_spy, basis=BASES[mk["lsm"]["basis"]])
euro_mc = european_mc(S_spy, dt_spy, q["strike"], r_spy)
euro = black76(F, q["strike"], D, sigma, T, False)
american_cv = lsm_value - euro_mc + euro
american_final = max(american_cv, euro, max(q["strike"] - S0, 0.0))
pd.Series({"expiry": q["expiry"], "strike": q["strike"], "exercise dates (trading days)": len(times),
           "dividends before expiry": len(dv), "SPX vol at this moneyness": round(sigma, 4),
           "European (Black-76)": round(euro, 4), "European (same paths)": round(euro_mc, 4),
           "LSM": round(lsm_value, 4), "LSM s.e.": round(lsm_se, 4), "American with control variate": round(american_cv, 4),
           "American after floors": round(american_final, 4), "SPY bid": q["bid"], "SPY ask": q["ask"],
           "stored by run_all": round(q["american"], 4)})"""),

("md", """The rebuilt value equals the stored one, so the full run does exactly what is written out here. The control
variate shifts the price by the difference between the two European values above; across all SPY quotes that shift
has a median size of {{results.market.control_variate_median_abs:.3f}} dollars. A small shift also says the
simulated paths have the right distribution, since their European value lands near the exact one. The gap between the American and European values is
the early-exercise premium. Deep in the money, a put holder who exercises gives up little option value and starts
earning interest on the strike, so the premium is large.

For the deepest puts the simulation can come out slightly below what the put pays if exercised right now. The
simulated holder can first exercise on the next trading day, while the real holder can exercise today, and that day
of interest on the strike is worth more than the option to wait. The intrinsic-value floor covers exactly that
case."""),

("md", """### The pre-registered tests

These two tests, and their pass marks, were in `config.yaml` in the design commit, before any SPY option was priced.

1. Where the model's early-exercise premium is larger than the quote's half-spread, so that early exercise should be
   visible in the price, the American value should be closer to the SPY mid than the European value in at least
   {{config.market.claims.american_beats_european_share_min:.0%}} of quotes.
2. The American value should lie inside SPY's bid-ask range for at least
   {{config.market.claims.inside_spread_share_min:.0%}} of all quotes.

Quotes on the same expiry share a volatility slice, a rate and a set of random numbers, so they are not independent.
The 95% intervals therefore resample whole expiries ({{config.market.bootstrap.n}} draws), which is the honest unit
of independence here."""),

("code", """pd.DataFrame({"final specification": res["market"]["claims"],
              "pre-registered specification": res["market"]["preregistered"]["claims"]})"""),

("md", """**Result.** Under the final specification both tests pass on their point estimates: the American value is
closer to the mid in {{results.market.claims.american_beats_european_share:.0%}} of the
{{results.market.claims.n_early_exercise_matters}} quotes where early exercise matters (bar
{{results.market.claims.american_beats_european_min:.0%}}), and inside the bid-ask range for
{{results.market.claims.inside_spread_share:.0%}} of all quotes (bar {{results.market.claims.inside_spread_min:.0%}};
the European value manages {{results.market.claims.european_inside_spread_share:.0%}}). But both intervals reach
below their bars, [{{results.market.claims.american_beats_european_ci.0:.0%}}, {{results.market.claims.american_beats_european_ci.1:.0%}}]
and [{{results.market.claims.inside_spread_ci.0:.0%}}, {{results.market.claims.inside_spread_ci.1:.0%}}], with only
{{results.market.claims.n_expiries}} expiries to resample.

Under the specification I registered, both tests fail: {{results.market.preregistered.claims.american_beats_european_share:.0%}}
and {{results.market.preregistered.claims.inside_spread_share:.0%}}. In that version
{{results.market.preregistered.n_below_intrinsic}} American values fall below what the option pays if exercised
now, and {{results.market.preregistered.n_below_european}} below the European value, both impossible for a real
American option. So my reading is that the evidence supports the model, but weakly, and only after two fixes I made
having seen the first expiry. Both fixes are described below so anyone can judge them."""),

("md", """### Where the model works and where it does not

The table splits the quotes by type and moneyness. Errors are measured in half-spreads, so 1 means the model sits
exactly on the bid or the ask."""),

("code", """display(tab("market_breakdown"))
for f in ("fig3_spy_errors.png", "fig4_spy_early_exercise.png"):
    display(Image(str(ROOT / "figures" / f)))"""),

("md", """In-the-money puts are where early exercise matters (median premium
{{results.tables.market_breakdown.rows.2.Median EEP ($)}} dollars) and where the American model earns its keep: its
median error is {{results.tables.market_breakdown.rows.2.American |error| (half-spreads)}} half-spreads against
{{results.tables.market_breakdown.rows.2.European |error| (half-spreads)}} for the European model, and it sits inside
the bid-ask range for {{results.tables.market_breakdown.rows.2.American inside bid-ask}} of them
({{results.tables.market_breakdown.rows.2.European inside bid-ask}} for the European).

Out-of-the-money options are where both models miss, by more than two half-spreads. Their spreads are the minimum
five-cent tick, so a volatility error of a fraction of a point already shows up, and SPY options do not trade at
exactly SPX volatilities. The cause is the borrowed volatility, which moves the American and European values alike.

Calls need a closer look. The median call premium is small ({{results.market.median_eep_calls:.3f}} dollars), but some
calls carry a premium of a dollar or more. Exercising a call early gives up interest on the strike in exchange for the
dividend, and over a full quarter the interest on a strike near 740 dollars is several times SPY's dividend of about
two dollars. So early exercise should only pay when an ex-dividend date falls very close to expiry. Grouping the
call premium (before the floors) by expiry shows whether the model found that:"""),

("code", """calls = spy[spy["type"] == "call"].assign(premium_before_floors=lambda d: d["american_cv"] - d["european"])
calls.groupby("expiry").agg(quotes=("strike", "size"), dividends_before_expiry=("n_dividends", "max"),
                            mean_premium=("premium_before_floors", "mean"), mean_lsm_se=("lsm_se", "mean"),
                            share_of_paths_exercised_early=("early_exercise_share", "mean")).round(3)"""),

("md", """It did. The premium shows up only on the March, September and December expiries. SPY goes ex-dividend on
the third Friday of those months, which is also the day those options expire, so a deep in-the-money call holder
exercises the day before and collects the dividend; with no time left to earn interest on the strike, that is the
right decision. On the other expiries the last ex-date is a month or more before expiry, the interest outweighs the
dividend, and the premium is zero within its standard error. There the regression still exercises some paths early,
because of noise in the fit, which pulls the value slightly below the European one. That is the case the European
floor corrects."""),

("md", """### Changes after pre-registration

The design commit ("Pre-register the LSM replication and the SPY market test") fixed the replication settings and the
market test. After pricing the first SPY expiry I changed two things, and the pre-registered version is still run and
reported next to the final one:

1. Spot timing, explained in step 3. The spot moves by {{results.market.spot_shift:+.2f}} dollars.
2. No-arbitrage floors. Nothing in the regression forces the American value above the European value or above
   immediate exercise. The paper's grid has no exercise today, and regression noise can trigger early exercise of
   calls that should never be exercised. The floor binds for {{results.market.n_floor_binding_intrinsic}} quotes
   (immediate exercise) and {{results.market.n_floor_binding_european}} (European value).

Before the commit, and before any SPY option was priced, I also restricted the rate curve to expiries of at least
{{config.market.curve_min_years}} years and changed the parity slope from ordinary least squares to Theil-Sen, after
the first curve came out negative.

### Overfitting on real options

The Table 2 test, repeated on {{results.market.oos_n}} SPY options chosen at random: freeze each exercise rule and
value the option on fresh paths."""),

("code", """oos = pd.read_csv(ROOT / "reports" / "spy_out_of_sample.csv")
oos["z"] = (oos["in_sample"] - oos["out_of_sample"]) / np.sqrt(oos["se_in"] ** 2 + oos["se_out"] ** 2)
oos.round(4)"""),

("md", """The mean in-sample minus out-of-sample difference is {{results.market.oos_mean_diff:+.4f}} dollars and the
largest |z| is {{results.market.oos_max_abs_z:.2f}}, so the rule fitted on daily exercise dates with
{{config.market.lsm.n_half}} antithetic pairs does not overfit either."""),

("md", """## 12. What matched and what did not

| Paper | This replication |
|---|---|
| Worked example: regressions, exercise decisions, values | exact |
| Table 1 Black-Scholes values | {{results.replication.euro_n_match}} of 20 exact to the printed precision |
| Table 1 finite-difference column | reproduced, and identified as the Bermudan option |
| Table 1 simulated values | agree row by row, largest \\|z\\| {{results.replication.max_abs_z:.2f}} |
| "{{targets.table1.claim_within_one_cent}} of 20 within one cent" | {{results.replication.ours_within_cent}} of 20 here; the printed table gives {{results.replication.paper_within_cent}} |
| Table 2: no overfitting | same conclusion |
| Average level of the simulated values | the paper's are lower; a shared seed explains a gap of that size, none of the implementation variants does |
| Section 8.3: basis does not matter | holds for polynomial bases; trigonometric is weaker; scaling by the strike is needed |

**Limitations.** The SPY test is one snapshot on one day, a half session, and Yahoo quotes are delayed and not
synchronised across the two chains. Volatility is borrowed from SPX at the same moneyness, and SPY options can trade
at slightly different volatilities. Dividends are projected from last year's, which matters most for calls. My
finite-difference grid is finer in price and coarser in time than the paper's. More detail is in `README.md` and
`MODEL_CARD.md`."""),
]


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(render_text(text, ctx)))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
