# Can a regression decide when to exercise an American option?

<!-- README.md is generated from README.template.md by tools/render.py. Edit the template, not README.md. -->

A replication of Longstaff and Schwartz (2001), "Valuing American Options by Simulation: A Simple Least-Squares
Approach" (*Review of Financial Studies* 14(1), [doi]({{config.paper.url}})), done for my MS FinTech portfolio at UT
Dallas.

The paper prices options with early exercise by Monte Carlo, using a least-squares regression across the paths to
estimate the value of waiting. I rebuilt the method and checked it against every number in the worked example and
Tables 1 and 2, then tested it on {{results.market.claims.n_quotes}} real SPY puts and calls priced with volatilities
from the European SPX chain at the same moment, with two pass marks fixed before pricing. In a later recheck I added
upper bounds from the dual of the stopping problem (Glasserman, *Monte Carlo Methods in Financial Engineering*,
Section 8.7).

Start with the notebook: [`notebooks/Longstaff_Schwartz_2001_Replication.ipynb`](notebooks/Longstaff_Schwartz_2001_Replication.ipynb).
It explains every step. Every number here and there is read from `reports/results.json`, and the tests fail if either
falls out of date. Project page: {{config.project.pages}}

## Results in one table

| | |
|---|---|
| Worked example (8 paths): regressions, exercise decisions, American {{targets.worked_example.american}} / European {{targets.worked_example.european}} | reproduced exactly |
| Table 1, Black-Scholes European values | {{results.replication.euro_n_match}} of 20 equal to 3 decimals |
| Table 1, simulated values | largest \|z\| against the paper {{results.replication.max_abs_z:.2f}}; {{results.replication.n_z_over_max}} rows beyond 2 |
| Paper's finite-difference benchmark | turns out to be the Bermudan option (mean gap {{results.replication.fd_bermudan_mean_gap:.4f}} vs {{results.replication.fd_continuous_mean_gap:.4f}} for the American) |
| Table 2, in-sample minus out-of-sample | {{results.replication.table2.ours_mean_diff_36_cents:+.2f}} / {{results.replication.table2.ours_mean_diff_44_cents:+.2f}} cents (paper {{results.replication.table2.paper_mean_diff_36_cents:+.1f}} / {{results.replication.table2.paper_mean_diff_44_cents:+.1f}}) |
| Real SPY options priced | {{results.market.claims.n_quotes}} quotes, {{results.market.claims.n_expiries}} expiries |
| Where early exercise matters, American beats European | {{results.market.claims.american_beats_european_share:.0%}} of quotes (pre-registered bar {{results.market.claims.american_beats_european_min:.0%}}) |
| American price inside the SPY bid-ask | {{results.market.claims.inside_spread_share:.0%}} of quotes (bar {{results.market.claims.inside_spread_min:.0%}}; European {{results.market.claims.european_inside_spread_share:.0%}}) |
| Dual upper bound (added in the recheck) | finite-difference value between the bounds for {{results.replication.duality.n_fd_inside}} of {{results.replication.duality.n}} options; median gap {{results.replication.duality.gap_median_cents:.1f}} cents |
| The same two tests on the specification I pre-registered | {{results.market.preregistered.claims.american_beats_european_share:.0%}} and {{results.market.preregistered.claims.inside_spread_share:.0%}}: test 1 {{results.market.preregistered.claims.claim1_holds?passes|fails}}, test 2 {{results.market.preregistered.claims.claim2_holds?passes|fails}} (see *Changes after pre-registration*) |

## 1. The method

An American option can be exercised at any exercise date. Pricing it means deciding, on every simulated path,
whether to exercise now or wait. Waiting is worth the conditional expectation of the discounted future cash flow,
and LSM estimates that expectation by regressing realised future cash flows on functions of today's price, across
the in-the-money paths, working backwards from expiry. Section 3 of the paper uses {{config.replication.n_half}} paths plus
their antithetic mirrors, {{targets.table1.exercise_per_year}} exercise dates a year, and a constant plus three weighted Laguerre polynomials.

## 2. The worked example

{{table:worked}}

The paper prints the t = 2 quadratic term as {{targets.worked_example.coef_t2.2}}; the unrounded value is
{{results.replication.worked.coef_t2_x2_unrounded:.5f}}, so the paper truncated it.

## 3. Table 1: twenty American puts

K = {{targets.table1.strike}}, r = {{targets.table1.rate:.0%}}, {{targets.table1.exercise_per_year}} exercise dates a year. Each row uses its own {{config.replication.n_half}} antithetic pairs.

{{table:table1}}

* European values: {{results.replication.euro_n_match}} of 20 equal the paper's to three decimals.
* The paper does not say whether its finite-difference
  benchmark allows exercise at every time step or only on the {{targets.table1.exercise_per_year}} dates. The Bermudan version matches the
  paper's column with a mean absolute gap of {{results.replication.fd_bermudan_mean_gap:.4f}} (largest
  {{results.replication.fd_bermudan_max_gap:.4f}}); the continuous-exercise version sits
  {{results.replication.fd_continuous_mean_signed:+.4f}} higher on average. So the benchmark is Bermudan, the same
  contract the simulation prices.
* Simulated values: {{results.replication.n_z_over_max}} of 20 rows differ from the paper's by more than two
  combined standard errors (largest \|z\| = {{results.replication.max_abs_z:.2f}}). Within one cent of the
  finite-difference value: {{results.replication.ours_within_cent}} of 20 here,
  {{results.replication.paper_within_cent}} in the paper's printed table (its text says
  {{results.replication.paper_claim_within_cent}}). Our standard errors run from
  {{results.replication.ours_se_min:.3f}} to {{results.replication.ours_se_max:.3f}}.

![Table 1 gaps](figures/fig1_table1_gaps.png)

On average our simulated values sit {{results.replication.ours_mean_gap_cents:+.2f}} cents
from the finite-difference value; the paper's sit {{results.replication.paper_mean_gap_cents:+.2f}} cents. The
paper's Table 2 first-seed rows equal its Table 1 values, which suggests one seed was used for all 20 options; with
common random numbers the average gap is a single draw. Re-running Table 1 with
{{results.replication.n_common_seeds}} common seeds moves our average between
{{results.replication.common_seed_min_cents:+.2f}} and {{results.replication.common_seed_max_cents:+.2f}} cents. The paper's level falls inside that range, so one shared seed is enough to explain it.

## 4. Table 2: does the regression overfit?

The same paths fit the exercise rule and value the option, so the rule could be tuned to the paths' noise. The
paper's check: freeze the regression coefficients and value the option on fresh paths.

* Mean in-sample minus out-of-sample: {{results.replication.table2.ours_mean_diff_36_cents:+.2f}} cents at S = 36
  and {{results.replication.table2.ours_mean_diff_44_cents:+.2f}} at S = 44 (paper
  {{results.replication.table2.paper_mean_diff_36_cents:+.1f}} and
  {{results.replication.table2.paper_mean_diff_44_cents:+.1f}}).
* Differences beyond two standard errors: {{results.replication.table2.share_beyond_2_single_se:.0%}} against a
  single standard error, {{results.replication.table2.share_beyond_2_combined_se:.0%}} against the combined
  standard error of a difference (paper: about {{results.replication.table2.paper_claim_share:.0%}}).

One level difference does not go away. Across the Table 2 options, the paper's in-sample values sit
{{results.replication.table2.paper_in_minus_fd_cents:+.2f}} cents from the finite-difference value; ours sit
{{results.replication.table2.ours_in_minus_fd_cents:+.2f}} cents. Implementation choices the paper might have made
differently, each run on the same eight options with five seeds:

{{table:variants}}

None of them lands on the paper's level, so I report the gap and leave it there.

## 5. Section 8.3: does the basis matter?

Same paths for every basis, six Table 1 options:

{{table:bases}}

The three polynomial bases agree within {{results.replication.bases.max_spread_poly_cents:.2f}} cents, as the
paper says. The trigonometric basis falls up to {{results.replication.bases.trig_max_shortfall_cents:.2f}} cents
short (the paper does not say which trigonometric functions it used). Laguerre polynomials on raw prices, without
dividing by the strike, miss by up to {{results.replication.bases.raw_laguerre_atm_gap_cents:.1f}} cents: the
rescaling in Section 8.3 is needed to reproduce Table 1.

## 6. From European to American

{{table:grid}}

![Exercise dates](figures/fig2_exercise_dates.png)

With one exercise date the option is European ({{results.replication.exercise_grid.european:.4f}}); with exercise
at any time it is worth {{results.replication.exercise_grid.american:.4f}}. The paper's 50-date contract is worth
{{results.replication.exercise_grid.bermudan_50:.4f}}. LSM and finite differences agree at every grid size
(largest \|z\| {{results.replication.exercise_grid.max_abs_z:.2f}}).

## 7. Real data: SPY American options

SPY options are American and SPY pays quarterly cash dividends, so early exercise has real
value: deep in-the-money puts, and calls just before an ex-dividend date. SPX options on the same index are
European. A volatility read off the SPX smile owes nothing to SPY option prices, so it can be used to price SPY
options without fitting them.

The data is one Yahoo Finance snapshot of both chains (last trade {{results.snapshot.last_trade_utc}}), stored in
`data/` with SPY's dividend history.

How I price each SPY option (settings in `config.yaml`):
1. SPX: discount factors from a Huber regression line through put-call-parity rates,
   r(T) = {{results.market.curve.r0:.4f}} + ({{results.market.curve.r1:.4f}}) T; forward from parity; Black-76
   implied vols of out-of-the-money quotes.
2. SPY forward: spot minus the present value of the projected dividends (third Friday of each quarter, last year's
   amounts). Spot {{results.market.spy_spot:.2f}}.
3. Volatility: the SPX smile at the same log-moneyness k = log(K/F).
4. European value: Black-76. American value: LSM with one exercise date per trading day and cash dividends at
   ex-dates, the paper's basis and scaling, {{config.market.lsm.n_half}} paths plus antithetic, and the European
   value on the same paths as a control variate.

Priced: {{results.market.n_puts}} puts and {{results.market.n_calls}} calls on {{results.market.claims.n_expiries}}
monthly expiries (T from {{results.market.T_min:.3f}} to {{results.market.T_max:.3f}} years), \|k\| <= {{config.market.max_abs_log_moneyness}}.

{{table:market_breakdown}}

![SPY errors](figures/fig3_spy_errors.png)

![SPY early exercise](figures/fig4_spy_early_exercise.png)

In-the-money puts are where early exercise matters, and there the American model sits inside the bid-ask range far more often than the European one. Calls carry a premium only on the March, September and December expiries, where SPY goes ex-dividend on the expiry day itself and a deep in-the-money holder should exercise the day before; on the other expiries the call premium is zero within its standard error (median call premium {{results.market.median_eep_calls:.3f}} dollars). Out-of-the-money options are missed by both models: their spreads are the five-cent minimum tick, and SPY options do not trade at exactly SPX volatilities.

### The pre-registered tests

Both were fixed in `config.yaml` before any SPY option was priced.

1. Where the model's early-exercise premium exceeds the quote's half-spread
   ({{results.market.claims.n_early_exercise_matters}} quotes: {{results.market.claims.n_matters_puts}} puts,
   {{results.market.claims.n_matters_calls}} calls), the American price is closer to the SPY mid than the European
   price in {{results.market.claims.american_beats_european_share:.0%}} of them (95% interval over expiries
   [{{results.market.claims.american_beats_european_ci.0:.0%}}, {{results.market.claims.american_beats_european_ci.1:.0%}}]).
   Bar: {{results.market.claims.american_beats_european_min:.0%}}, so the test {{results.market.claims.claim1_holds?passes|fails}} on the point estimate.
2. The American price lies inside the bid-ask range for
   {{results.market.claims.inside_spread_share:.0%}} of all quotes
   ([{{results.market.claims.inside_spread_ci.0:.0%}}, {{results.market.claims.inside_spread_ci.1:.0%}}]); the
   European price for {{results.market.claims.european_inside_spread_share:.0%}}. Bar:
   {{results.market.claims.inside_spread_min:.0%}}, so the test {{results.market.claims.claim2_holds?passes|fails}} on the point estimate.

Both intervals reach below their bars, and there are only {{results.market.claims.n_expiries}} expiries to resample, so the support is weak.

Under the pre-registered specification (13:00 closing spot, no floors) the same tests give
{{results.market.preregistered.claims.american_beats_european_share:.0%}} and
{{results.market.preregistered.claims.inside_spread_share:.0%}}. In that version
{{results.market.preregistered.n_below_intrinsic}} American values fall below immediate exercise and
{{results.market.preregistered.n_below_european}} below the European value.

Overfitting check on real options. For {{results.market.oos_n}} SPY options the exercise rule was frozen and
applied to fresh paths: mean in-sample minus out-of-sample {{results.market.oos_mean_diff:+.4f}} dollars, largest
\|z\| {{results.market.oos_max_abs_z:.2f}}.

## 8. Recheck: an upper bound from the dual

LSM's exercise rule is fitted by regression, so valued on fresh paths it gives a lower bound on the price. Glasserman
(2004, Section 8.7) gives the matching upper bound: for any martingale starting at zero, the price is at most the
average of the largest discounted payoff minus that martingale. I build the martingale from the regression's
approximate value function, with the continuation value floored at the European put and its expectation estimated
from {{config.recheck.duality.n_inner}} one-step successors per date, on {{config.recheck.duality.n_outer}} paths
per option. This was added after the results were known and is marked so in `config.yaml`.

{{table:duality}}

![Bounds](figures/fig5_duality_bounds.png)

The finite-difference value sits inside the two bounds for {{results.replication.duality.n_fd_inside}} of
{{results.replication.duality.n}} options, allowing {{results.replication.duality.z:g}} standard errors. The lower
bound is on average {{results.replication.duality.low_minus_fd_mean_cents:+.2f}} cents from it and the upper bound
{{results.replication.duality.up_minus_fd_mean_cents:+.2f}} cents, so the LSM rule loses almost nothing and most of
the gap ({{results.replication.duality.gap_median_cents:.1f}} cents at the median,
{{results.replication.duality.gap_max_cents:.1f}} at most) comes from the approximate martingale. In
{{results.replication.duality.n_gap_negative}} rows the lower bound comes out above the upper one, by at most
{{results.replication.duality.gap_negative_max_cents:.1f}} cents; the two use different random paths, and those gaps are
{{results.replication.duality.gap_negative_within_se?within one standard error|larger than one standard error}}.

The finite-difference value sits inside the bounds for {{results.replication.duality.n_fd_inside}} of
{{results.replication.duality.n}} options. The lower bound is {{results.replication.duality.low_minus_fd_mean_cents:+.2f}}
cents from it on average and the upper bound {{results.replication.duality.up_minus_fd_mean_cents:+.2f}} cents, so the
LSM rule gives up almost nothing and most of the gap comes from the approximate martingale.

## What matched and what did not

| Paper | This project |
|---|---|
| Worked example | Exact |
| Table 1 European values | Exact to printed precision |
| Table 1 simulated values | Agree row by row within sampling error |
| Finite-difference benchmark | Reproduced, and identified as the Bermudan option |
| "{{targets.table1.claim_within_one_cent}} of 20 within one cent" | {{results.replication.ours_within_cent}} of 20 here; the printed table itself gives {{results.replication.paper_within_cent}} |
| Table 2, no overfitting | Same conclusion |
| Average level of simulated values | The paper's are lower; a shared seed explains a gap of that size, none of the implementation variants does |
| Basis robustness (Section 8.3) | Holds for polynomial bases; trigonometric is weaker; rescaling matters |
| LSM close to the true price (recheck, Glasserman 8.7) | Finite-difference value between the lower and dual upper bounds for all {{results.replication.duality.n}} options |

## Changes after pre-registration

The design commit ("Pre-register the LSM replication and the SPY market test") fixed the replication settings and
the market test. After the first SPY expiry was priced, two things changed, both reported above next to the
pre-registered version:

1. Spot timing. The pre-registered spot was SPY's 13:00 closing print (a half-day session), but the option
   quotes run to 13:15 and the index moved in between. The final spot is the SPY/SPX closing ratio times the SPX
   spot implied by put-call parity on the shortest SPX expiry, which is measured at the quote time and still uses
   no SPY option price. The spot moves by {{results.market.spot_shift:+.2f}} dollars.
2. No-arbitrage floors. An American option is worth at least its European value and at least immediate
   exercise. The paper's Bermudan grid has no exercise today, and regression noise can trigger early exercise of
   calls that should never be exercised. The final American value is the maximum of the three. The floor binds
   for {{results.market.n_floor_binding_intrinsic}} quotes (immediate exercise) and
   {{results.market.n_floor_binding_european}} (European value).

Before the commit, the rate curve was restricted to expiries of at least {{config.market.curve_min_years}} years
and the per-expiry parity slope changed from OLS to Theil-Sen, after the curve came out negative; no SPY option
had been priced at that point.

In the recheck of December 2026 I added the dual bounds of section 8 and a profile of the raw snapshot. They read the
stored results and change no earlier number.

## What is in the repo

| Path | What it is |
|---|---|
| `notebooks/Longstaff_Schwartz_2001_Replication.ipynb` | the write-up: every step, with what it does, why and what came out |
| `config.yaml` | every setting; the market design and pass marks were fixed before pricing |
| `paper/targets.json` | numbers transcribed from the paper, with pages |
| `src/lsm/algorithm.py` | LSM, bases, GBM paths with and without cash dividends, the worked example |
| `src/lsm/pricing.py` | Black-Scholes and Black-76, implied vol, implicit finite differences |
| `src/lsm/replicate.py` | Tables 1 and 2, variants, basis study, exercise-date grid |
| `src/lsm/duality.py` | lower and dual upper bounds (recheck, Glasserman Section 8.7) |
| `src/lsm/data.py`, `src/lsm/market.py` | SPY and SPX snapshot, dividends, SPX rates, forwards and smiles, SPY pricing, the tests |
| `src/lsm/run_all.py` | runs everything and writes `reports/`, `figures/` and this README |
| `tools/render.py`, `tools/make_notebook.py`, `tools/make_card.py` | fill the README, the page, the notebook and the portfolio card from the results |
| `tests/` | pricing tests, and checks that every document matches the results |
| `HISTORY.md`, `docs/proposal.md`, `MODEL_CARD.md` | research log, the plan, intended use |

## How to run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # Windows: .venv\Scripts\pip
PYTHONPATH=src python -m lsm.run_all          # about twenty minutes; --refresh downloads a new snapshot
PYTHONPATH=src python -m pytest -q
```

No login is needed. `--refresh` replaces the stored snapshot and changes every market number.

## Data

* SPY and SPX options and SPY's dividend history via Yahoo Finance, one snapshot stored in `data/` (retrieved
  {{results.snapshot.retrieved_utc}}).
* The replication itself uses no market data: the worked example's paths and the Table 1 inputs are in
  `paper/targets.json`.
* The paper's PDF is not committed.

## Limitations

* The SPY test uses one snapshot on one day (a half session). Yahoo quotes are delayed and not synchronised.
* Volatility is borrowed from SPX at the same log-moneyness; SPY options can trade at slightly different vols.
* Dividends are projected from last year's; a change in SPY's dividend moves the call results most.
* The finite-difference grid differs from the paper's (finer in price, coarser in time).

See [MODEL_CARD.md](MODEL_CARD.md).

## References

* Longstaff, F. A. and Schwartz, E. S. (2001). Valuing American Options by Simulation: A Simple Least-Squares
  Approach. *Review of Financial Studies*, 14(1), 113-147.
* Glasserman, P. (2004). *Monte Carlo Methods in Financial Engineering*. Springer.
