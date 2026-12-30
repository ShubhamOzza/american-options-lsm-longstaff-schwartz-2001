# Proposal: replicating Longstaff and Schwartz (2001) and testing it on real American options

Paper: Francis A. Longstaff and Eduardo S. Schwartz, "Valuing American Options by Simulation: A Simple Least-Squares Approach", Review of Financial Studies 14(1), 113-147, 2001.

This is the plan behind the pre-registration commit of December 2026, made before any SPY option was priced. I wrote it out as a separate file in the recheck of 30 December 2026, from that commit's config.yaml, targets and message, and from the October notebook it built on; it adds nothing that the commit did not already fix.

## What the paper is about

An option with early exercise has no closed-form price, and trees and finite-difference grids struggle once there is more than one state variable. Monte Carlo handles many state variables easily, but on a simulated path the holder cannot see the conditional expectation of the future, which is what the exercise decision needs. Longstaff and Schwartz estimate that expectation by a cross-sectional least-squares regression of later discounted cash flows on functions of today's price, working back from expiry. They show it on an eight-path example (Section 1) and on 20 American puts (Table 1), test for overfitting (Table 2) and test other basis functions (Section 8.3).

## Why I am rebuilding it

The August 2026 version of this repo was a general pricing and Greeks engine on simulated inputs, with no paper behind it. In October I turned it into a single notebook that reproduced the worked example and Tables 1 and 2 and found a small gap in the paper's average level. That notebook had numbers typed into its text, no tests, and no real options at all, so it showed the code was right without showing the method prices anything real.

## What I plan to do

1. Transcribe the worked example's paths, regressions and values, all of Table 1 and Table 2, and the Section 8.3 claim into paper/targets.json with pages.
2. Rebuild LSM as a package: antithetic GBM paths, the weighted Laguerre basis on S/K, regression on in-the-money paths only.
3. Reproduce the worked example exactly, then Table 1 row by row, each within 2 combined standard errors of the paper's value.
4. Rebuild the finite-difference benchmark and find out whether the paper's benchmark is the American or the 50-date Bermudan option.
5. Table 2: fit the rule on one set of paths and value on another, eight options, five seeds.
6. Look for the cause of the paper's lower average level: a shared seed, and implementation variants (all paths, three basis functions, Euler steps).
7. Section 8.3: compare bases on the same paths.
8. Real options: SPY American puts and calls from one snapshot, priced with SPX implied volatilities at the same moneyness, projected cash dividends, daily exercise and a European control variate. Two pass marks fixed now: where the early-exercise premium is larger than the half-spread, the American value is closer to the mid than the European value in at least 75% of quotes; the American value is inside the bid-ask range for at least 50% of all quotes.

Pseudo code for the core:

```
paths  = antithetic GBM, 50 exercise dates a year
cash   = payoff at expiry
for t from the second-last date back to the first:
    discount cash one step
    itm    = paths where exercising now pays
    beta   = least squares of cash[itm] on Laguerre(S[itm] / K)
    exercise where payoff(S[itm]) > Laguerre(S[itm] / K) @ beta, and replace those paths' cash
price  = mean(cash discounted to today), with its standard error
```

## Problems I expect

- The paper's finite-difference grid and its random numbers are not published, so its exact Table 1 values cannot be matched, only within their standard errors.
- SPY options trade at their own volatilities, not exactly at SPX's, so the borrowed volatility will put an error on every SPY price that has nothing to do with early exercise.
- Free option snapshots are delayed and not synchronised across the two chains.

## Out of scope

- Several snapshots or days, and options on more than one asset.
