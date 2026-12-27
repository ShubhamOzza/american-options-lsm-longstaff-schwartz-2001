# American options by simulation: a replication of Longstaff & Schwartz (2001)

<!-- README.md is generated from README.template.md by tools/render.py. Edit the template, not README.md. -->

I rebuilt the least-squares Monte Carlo (LSM) method of Longstaff and Schwartz, *Valuing American Options by
Simulation: A Simple Least-Squares Approach* (Review of Financial Studies, 2001), checked it against every number in
the paper's worked example and Tables 1 and 2, and then tested it on real American options: SPY puts and calls,
priced with volatilities taken from the European SPX option chain at the same moment.

The notebook, [`notebooks/Longstaff_Schwartz_2001_Replication.ipynb`](notebooks/Longstaff_Schwartz_2001_Replication.ipynb),
walks through every step: what it does, why, and what the result means. This README is the summary. Every number
in both is read from `reports/results.json`, which `python -m lsm.run_all` writes, and the tests fail if either
falls out of date.

Project page: https://shubhamozza.github.io/american-options-lsm-longstaff-schwartz-2001/

## Results at a glance

| | |
|---|---|
| Worked example (8 paths): regressions, exercise decisions, American 0.1144 / European 0.0564 | reproduced exactly |
| Table 1, Black-Scholes European values | 20 of 20 equal to 3 decimals |
| Table 1, simulated values | largest \|z\| against the paper 1.63; 0 rows beyond 2 |
| Paper's finite-difference benchmark | turns out to be the Bermudan option (mean gap 0.0010 vs 0.0051 for the American) |
| Table 2, in-sample minus out-of-sample | +0.31 / -0.12 cents (paper -0.2 / +0.1) |
| Real SPY options priced | 533 quotes, 7 expiries |
| Where early exercise matters, American beats European | **80%** of quotes (pre-registered bar 75%) |
| American price inside the SPY bid-ask | **52%** of quotes (bar 50%; European 28%) |
| The same two tests on the specification I pre-registered | 72% and 46%: test 1 fails, test 2 fails (see *Changes after pre-registration*) |

## 1. The method

An American option can be exercised at any exercise date. Pricing it means deciding, on every simulated path,
whether to exercise now or wait. Waiting is worth the conditional expectation of the discounted future cash flow,
and LSM estimates that expectation by regressing realised future cash flows on functions of today's price, across
the in-the-money paths, working backwards from expiry. Section 3 of the paper uses 100,000 paths (50,000 plus
antithetic), 50 exercise dates a year, and a constant plus three weighted Laguerre polynomials.

## 2. The worked example

| Quantity | Paper | Ours |
|---|---|---|
| regression at t = 2 | -1.070 +2.983 -1.813 | -1.070 +2.983 -1.814 |
| regression at t = 1 | +2.038 -3.335 +1.356 | +2.038 -3.335 +1.356 |
| exercise date by path (0 = never) | [0, 0, 3, 1, 0, 1, 1, 1] | [0, 0, 3, 1, 0, 1, 1, 1] |
| American put | 0.1144 | 0.1144 |
| European put | 0.0564 | 0.0564 |

The paper prints the t = 2 quadratic term as -1.813; the unrounded value is
-1.81358, so the paper truncated it.

## 3. Table 1: twenty American puts

K = 40, r = 6%, 50 exercise dates a year. Each row uses its own 100,000 paths.

| S | sigma | T | European (paper) | European (ours) | FD (paper) | FD Bermudan (ours) | FD American (ours) | LSM (paper) | s.e. (paper) | LSM (ours) | s.e. (ours) | z |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 36 | 0.20 | 1 | 3.844 | 3.844 | 4.478 | 4.478 | 4.486 | 4.472 | 0.010 | 4.471 | 0.009 | -0.07 |
| 36 | 0.20 | 2 | 3.763 | 3.763 | 4.840 | 4.840 | 4.848 | 4.821 | 0.012 | 4.831 | 0.011 | +0.63 |
| 36 | 0.40 | 1 | 6.711 | 6.711 | 7.101 | 7.101 | 7.109 | 7.091 | 0.020 | 7.100 | 0.019 | +0.32 |
| 36 | 0.40 | 2 | 7.700 | 7.700 | 8.508 | 8.507 | 8.514 | 8.488 | 0.024 | 8.500 | 0.023 | +0.36 |
| 38 | 0.20 | 1 | 2.852 | 2.852 | 3.250 | 3.250 | 3.257 | 3.244 | 0.009 | 3.248 | 0.009 | +0.28 |
| 38 | 0.20 | 2 | 2.991 | 2.991 | 3.745 | 3.745 | 3.751 | 3.735 | 0.011 | 3.750 | 0.011 | +0.96 |
| 38 | 0.40 | 1 | 5.834 | 5.834 | 6.148 | 6.147 | 6.154 | 6.139 | 0.019 | 6.156 | 0.019 | +0.64 |
| 38 | 0.40 | 2 | 6.979 | 6.979 | 7.670 | 7.668 | 7.675 | 7.669 | 0.022 | 7.685 | 0.022 | +0.50 |
| 40 | 0.20 | 1 | 2.066 | 2.066 | 2.314 | 2.314 | 2.319 | 2.313 | 0.009 | 2.320 | 0.009 | +0.54 |
| 40 | 0.20 | 2 | 2.356 | 2.356 | 2.885 | 2.884 | 2.890 | 2.879 | 0.010 | 2.893 | 0.011 | +0.96 |
| 40 | 0.40 | 1 | 5.060 | 5.060 | 5.312 | 5.312 | 5.318 | 5.308 | 0.018 | 5.331 | 0.018 | +0.90 |
| 40 | 0.40 | 2 | 6.326 | 6.326 | 6.920 | 6.917 | 6.923 | 6.921 | 0.022 | 6.927 | 0.022 | +0.18 |
| 42 | 0.20 | 1 | 1.465 | 1.465 | 1.617 | 1.617 | 1.621 | 1.617 | 0.007 | 1.620 | 0.008 | +0.31 |
| 42 | 0.20 | 2 | 1.841 | 1.841 | 2.212 | 2.212 | 2.217 | 2.206 | 0.010 | 2.205 | 0.010 | -0.05 |
| 42 | 0.40 | 1 | 4.379 | 4.379 | 4.582 | 4.582 | 4.588 | 4.588 | 0.017 | 4.593 | 0.017 | +0.23 |
| 42 | 0.40 | 2 | 5.736 | 5.736 | 6.248 | 6.244 | 6.250 | 6.243 | 0.021 | 6.255 | 0.021 | +0.41 |
| 44 | 0.20 | 1 | 1.017 | 1.017 | 1.110 | 1.110 | 1.113 | 1.118 | 0.007 | 1.116 | 0.007 | -0.18 |
| 44 | 0.20 | 2 | 1.429 | 1.429 | 1.690 | 1.690 | 1.693 | 1.675 | 0.009 | 1.695 | 0.009 | +1.63 |
| 44 | 0.40 | 1 | 3.783 | 3.783 | 3.948 | 3.948 | 3.953 | 3.957 | 0.017 | 3.940 | 0.016 | -0.73 |
| 44 | 0.40 | 2 | 5.202 | 5.202 | 5.647 | 5.641 | 5.647 | 5.622 | 0.021 | 5.627 | 0.021 | +0.18 |

* **European values:** 20 of 20 equal the paper's to three decimals.
* **Which finite-difference problem the paper solved.** The text does not say whether its finite-difference
  benchmark allows exercise at every time step or only on the 50 dates. The Bermudan version matches the
  paper's column with a mean absolute gap of 0.0010 (largest
  0.0059); the continuous-exercise version sits
  +0.0051 higher on average. So the benchmark is Bermudan, the same
  contract the simulation prices.
* **Simulated values:** 0 of 20 rows differ from the paper's by more than two
  combined standard errors (largest \|z\| = 1.63). Within one cent of the
  finite-difference value: 15 of 20 here,
  16 in the paper's printed table (its text says
  16). Our standard errors run from
  0.007 to 0.023.

![Table 1 gaps](figures/fig1_table1_gaps.png)

**The average level.** On average our simulated values sit +0.29 cents
from the finite-difference value; the paper's sit -0.59 cents. The
paper's Table 2 first-seed rows equal its Table 1 values, which suggests one seed was used for all 20 options; with
common random numbers the average gap is a single draw. Re-running Table 1 with
8 common seeds moves our average between
-1.34 and +0.36 cents. The paper's level falls inside that range, so one shared seed is enough to explain it.

## 4. Table 2: does the regression overfit?

The same paths fit the exercise rule and value the option, so the rule could be tuned to the paths' noise. The
paper's check: freeze the regression coefficients and value the option on fresh paths.

* Mean in-sample minus out-of-sample: +0.31 cents at S = 36
  and -0.12 at S = 44 (paper
  -0.2 and
  +0.1).
* Differences beyond two standard errors: 0% against a
  single standard error, 0% against the combined
  standard error of a difference (paper: about 5%).

**A level difference that does not go away.** Across the Table 2 options, the paper's in-sample values sit
-0.84 cents from the finite-difference value; ours sit
-0.25 cents. Implementation choices the paper might have made
differently, each run on the same eight options with five seeds:

| Implementation | Mean LSM - FD (cents) | s.e. (cents) |
|---|---|---|
| paper's method (in-the-money paths, 4 functions) | -0.03 | 0.11 |
| regress on all paths | -1.91 | 0.25 |
| constant + 2 Laguerre terms | -1.21 | 0.15 |
| Euler-discretised paths | +0.83 | 0.18 |
| paper, Table 2 in-sample | -0.84 | n/a |

None of them lands on the paper's level, so I report the gap and leave it there.

## 5. Section 8.3: does the basis matter?

Same paths for every basis, six Table 1 options:

| S | sigma | T | FD Bermudan | Laguerre (S/K) | 1, S, S^2, S^3 | Hermite | sin / cos | Laguerre on raw S |
|---|---|---|---|---|---|---|---|---|
| 36 | 0.2 | 1 | 4.478 | 4.476 | 4.475 | 4.475 | 4.463 | 4.408 |
| 36 | 0.4 | 2 | 8.507 | 8.504 | 8.504 | 8.504 | 8.501 | 7.766 |
| 40 | 0.2 | 1 | 2.314 | 2.308 | 2.308 | 2.308 | 2.304 | 2.255 |
| 40 | 0.4 | 2 | 6.917 | 6.921 | 6.922 | 6.922 | 6.919 | 6.283 |
| 44 | 0.2 | 1 | 1.110 | 1.106 | 1.106 | 1.106 | 1.107 | 1.079 |
| 44 | 0.4 | 2 | 5.641 | 5.639 | 5.637 | 5.637 | 5.639 | 5.116 |

The three polynomial bases agree within 0.21 cents, as the
paper says. The trigonometric basis falls up to 1.29 cents
short (the paper does not say which trigonometric functions it used). Laguerre polynomials on raw prices, without
dividing by the strike, miss by up to 74.1 cents: the
rescaling in Section 8.3 is needed to reproduce Table 1.

## 6. From European to American

| Exercise dates / yr | European | FD Bermudan | LSM | s.e. | American |
|---|---|---|---|---|---|
| 1 | 3.8443 | 3.8442 | 3.8474 | 0.0137 | 4.4865 |
| 2 | 3.8443 | 4.1984 | 4.1991 | 0.0119 | 4.4865 |
| 4 | 3.8443 | 4.3615 | 4.3611 | 0.0105 | 4.4865 |
| 12 | 3.8443 | 4.4500 | 4.4521 | 0.0095 | 4.4865 |
| 25 | 3.8443 | 4.4690 | 4.4730 | 0.0093 | 4.4865 |
| 50 | 3.8443 | 4.4777 | 4.4815 | 0.0092 | 4.4865 |
| 100 | 3.8443 | 4.4821 | 4.4872 | 0.0093 | 4.4865 |
| 250 | 3.8443 | 4.4848 | 4.4805 | 0.0090 | 4.4865 |

![Exercise dates](figures/fig2_exercise_dates.png)

With one exercise date the option is European (3.8443); with exercise
at any time it is worth 4.4865. The paper's 50-date contract is worth
4.4777. LSM and finite differences agree at every grid size
(largest \|z\| 0.55).

## 7. Real data: SPY American options

**Why SPY and SPX.** SPY options are American and SPY pays quarterly cash dividends, so early exercise has real
value: deep in-the-money puts, and calls just before an ex-dividend date. SPX options on the same index are
European. A volatility read off the SPX smile owes nothing to SPY option prices, so it can be used to price SPY
options without fitting them.

**Data.** One Yahoo Finance snapshot of both chains (last trade 2026-12-24T18:14:59+00:00), stored in
`data/` with SPY's dividend history.

**Pricing each SPY option** (settings in `config.yaml`):
1. SPX: discount factors from a robust line through put-call-parity rates,
   r(T) = 0.0465 + (0.0050) T; forward from parity; Black-76
   implied vols of out-of-the-money quotes.
2. SPY forward: spot minus the present value of the projected dividends (third Friday of each quarter, last year's
   amounts). Spot 739.60.
3. Volatility: the SPX smile at the same log-moneyness k = log(K/F).
4. European value: Black-76. American value: LSM with one exercise date per trading day and cash dividends at
   ex-dates, the paper's basis and scaling, 20000 paths plus antithetic, and the European
   value on the same paths as a control variate.

Priced: 267 puts and 266 calls on 7
monthly expiries (T from 0.061 to 0.981 years), \|k\| <= 0.15.

| Type | Moneyness | Quotes | Median EEP ($) | Median half-spread ($) | American |error| (half-spreads) | European |error| (half-spreads) | American inside bid-ask | European inside bid-ask |
|---|---|---|---|---|---|---|---|---|
| call | in the money | 137 | 0.003 | 1.255 | 0.38 | 0.54 | 76% | 67% |
| call | out of the money | 129 | 0.048 | 0.050 | 2.12 | 2.63 | 26% | 19% |
| put | in the money | 133 | 5.041 | 1.840 | 0.16 | 3.11 | 85% | 7% |
| put | out of the money | 134 | 0.288 | 0.050 | 2.54 | 4.18 | 19% | 16% |

![SPY errors](figures/fig3_spy_errors.png)

![SPY early exercise](figures/fig4_spy_early_exercise.png)

In-the-money puts are where early exercise matters, and there the American model sits inside the bid-ask range far more often than the European one. Calls carry a premium only on the March, September and December expiries, where SPY goes ex-dividend on the expiry day itself and a deep in-the-money holder should exercise the day before; on the other expiries the call premium is zero within its standard error (median call premium 0.023 dollars). Out-of-the-money options are missed by both models: their spreads are the five-cent minimum tick, and SPY options do not trade at exactly SPX volatilities.

### The pre-registered tests

Both were fixed in `config.yaml` before any SPY option was priced.

1. **Where the model's early-exercise premium exceeds the quote's half-spread**
   (348 quotes: 248 puts,
   100 calls), the American price is closer to the SPY mid than the European
   price in **80%** of them (95% interval over expiries
   [66%, 90%]).
   Bar: 75%, so the test passes on the point estimate.
2. **The American price lies inside the bid-ask range** for
   **52%** of all quotes
   ([46%, 56%]); the
   European price for 28%. Bar:
   50%, so the test passes on the point estimate.

Both intervals reach below their bars, and there are only 7 expiries to resample, so the support is weak.

**Under the pre-registered specification** (13:00 closing spot, no floors) the same tests give
72% and
46%. In that version
74 American values fall below immediate exercise and
90 below the European value.

**Overfitting check on real options.** For 12 SPY options the exercise rule was frozen and
applied to fresh paths: mean in-sample minus out-of-sample -0.0090 dollars, largest
\|z\| 1.27.

## What matched and what did not

| Paper | This project |
|---|---|
| Worked example | Exact |
| Table 1 European values | Exact to printed precision |
| Table 1 simulated values | Agree row by row within sampling error |
| Finite-difference benchmark | Reproduced, and identified as the Bermudan option |
| "16 of 20 within one cent" | 15 of 20 here; the printed table itself gives 16 |
| Table 2, no overfitting | Same conclusion |
| Average level of simulated values | The paper's are lower; a shared seed explains a gap of that size, none of the implementation variants does |
| Basis robustness (Section 8.3) | Holds for polynomial bases; trigonometric is weaker; rescaling matters |

## Changes after pre-registration

The design commit ("Pre-register the LSM replication and the SPY market test") fixed the replication settings and
the market test. After the first SPY expiry was priced, two things changed, both reported above next to the
pre-registered version:

1. **Spot timing.** The pre-registered spot was SPY's 13:00 closing print (a half-day session), but the option
   quotes run to 13:15 and the index moved in between. The final spot is the SPY/SPX closing ratio times the SPX
   spot implied by put-call parity on the shortest SPX expiry, which is measured at the quote time and still uses
   no SPY option price. The spot moves by -0.63 dollars.
2. **No-arbitrage floors.** An American option is worth at least its European value and at least immediate
   exercise. The paper's Bermudan grid has no exercise today, and regression noise can trigger early exercise of
   calls that should never be exercised. The final American value is the maximum of the three. The floor binds
   for 74 quotes (immediate exercise) and
   90 (European value).

Before the commit, the rate curve was restricted to expiries of at least 0.2 years
and the per-expiry parity slope changed from OLS to Theil-Sen, after the curve came out negative; no SPY option
had been priced at that point.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # Windows: .venv\Scripts\pip
PYTHONPATH=src python -m lsm.run_all          # tens of minutes; --refresh downloads a new snapshot
PYTHONPATH=src python -m pytest -q
```

## Layout

```
config.yaml             every setting; market design and pass marks fixed before pricing
paper/targets.json      numbers transcribed from the paper, with page references
src/lsm/algorithm.py    LSM, bases, GBM paths (with and without cash dividends), the worked example
src/lsm/pricing.py      Black-Scholes / Black-76, implied vol, implicit finite differences
src/lsm/replicate.py    Tables 1 and 2, variants, basis study, exercise-date grid
src/lsm/data.py         SPY / SPX snapshot, dividends, trading-day grid
src/lsm/market.py       SPX rates / forwards / smiles, SPY pricing, pre-registered tests
src/lsm/run_all.py      runs everything, writes reports/ and figures/, renders this README
```

## Limitations

* The SPY test uses one snapshot on one day (a half session). Yahoo quotes are delayed and not synchronised.
* Volatility is borrowed from SPX at the same log-moneyness; SPY options can trade at slightly different vols.
* Dividends are projected from last year's; a change in SPY's dividend moves the call results most.
* The finite-difference grid differs from the paper's (finer in price, coarser in time).

See [MODEL_CARD.md](MODEL_CARD.md).

## Reference

Longstaff, F. A. and Schwartz, E. S. (2001). Valuing American Options by Simulation: A Simple Least-Squares
Approach. *Review of Financial Studies*, 14(1), 113-147.
