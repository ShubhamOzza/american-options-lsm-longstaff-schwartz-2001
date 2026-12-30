# Research log

I kept this log while working on the replication. Each entry matches one commit, so the commit history and this file tell the same story.

## 1. Starting point (August 2026)

The first version of this repo was a multi-method pricing and Greeks engine: Black-Scholes, binomial trees, Monte Carlo with variance reduction and an American-versus-European comparison, in one script with a Word report and plain-English notes. Every input was simulated, and nothing in it was tested against a paper. It now sits in _archive_old_version/, which stays local.

## 2. A first replication notebook (October 2026)

I replaced the engine with one notebook that reproduced Longstaff and Schwartz (2001): the eight-path worked example, Table 1 and Table 2, and the Section 8.3 claim about basis functions. Two findings came out of it. The paper's finite-difference column is the 50-date Bermudan option, not the continuously exercisable one. And the paper's simulated prices sit about 0.84 cents below the finite-difference value across Table 2, against 0.03 to 0.16 cents here. Four implementation variants (all paths in the regression, a smaller basis, Euler paths, single precision) did not reproduce that level. The notebook had numbers typed into its text, no tests, and no real data.

## 3. Pre-registration (December 2026)

Before pricing any real option I moved the code into a package (src/lsm), put every setting into config.yaml and the paper's numbers into paper/targets.json, and committed the design on its own. The new part was a test on real American options: SPY puts and calls priced with volatilities from the European SPX chain at the same moneyness, projected cash dividends, daily exercise and a European control variate, with two pass marks (American closer to the mid than European in at least 75% of quotes where early exercise matters; American inside the bid-ask range for at least 50% of all quotes). The plan is in docs/proposal.md.

Two choices changed before the commit and before any SPY option was priced, after the first discount curve came out negative: the curve is fitted only to expiries of at least 0.2 years, and the parity slope uses Theil-Sen instead of ordinary least squares.

## 4. The full run

The replication held up. The worked example matched exactly, all 20 Black-Scholes values matched to three decimals, and every simulated value was within two combined standard errors of the paper's (largest |z| 1.63). Table 2 showed no overfitting. Re-running Table 1 with eight common seeds showed that one shared random stream moves the average gap by enough to explain the paper's lower level.

The SPY test was less clean. On 533 quotes over 7 monthly expiries, the final specification passed both tests on the point estimates (80% and 52%), but both bootstrap intervals reach below their bars. The specification I had registered failed both (72% and 46%). After pricing the first expiry I changed two things, and the registered version is still run and reported next to the final one: the SPY spot is taken at the option-quote time from SPX parity instead of from SPY's 13:00 closing print, and the American value is floored at the European value and at immediate exercise. In the registered version some American values fell below what exercising immediately pays, which no real American option can do.

## 5. Recheck against the portfolio standard (30 December 2026)

I went back over the repo with the checklist I now use for every project. It had no research log (this file), no proposal and no portfolio card, and the notebook lacked the standard parts: a title that asks the question, the paper in one page with pseudo code, a data profile, a full re-evaluation and a wrap up. The proposal is reconstructed from the pre-registration commit and says so.

I also read Chapter 8 of Glasserman's Monte Carlo Methods in Financial Engineering (2004) and added one check from Section 8.7. LSM's exercise rule is suboptimal, so its value on fresh paths is a lower bound. The dual of the stopping problem gives an upper bound: build a martingale from the regression's approximate value function, using one-step nested simulation, and average the largest payoff minus that martingale along each path. My first try took the regression's fitted value outside the in-the-money region, where it was never fitted, and the upper bounds came out from tens of cents to several dollars too high. Using the European put as the floor of the continuation value fixed that, since the true continuation value is never below it.

For all 20 Table 1 options the finite-difference value lies inside the two bounds. The lower bound is on average a quarter of a cent below it, so the LSM rule gives up almost nothing; the upper bound sits about 1.6 cents above on average, so most of the gap between the bounds comes from the approximate martingale, not from the exercise rule. In three rows the lower bound came out slightly above the upper one, by less than half a cent. The two bounds use different random paths, and each of those gaps is within one combined standard error, so I report them as they are. config.yaml marks this check as added after the results, and it does not change any earlier number.

## References

* Longstaff, F. A. and Schwartz, E. S. (2001). Valuing American options by simulation: a simple least-squares approach. *Review of Financial Studies*, 14(1), 113-147.
* Glasserman, P. (2004). *Monte Carlo Methods in Financial Engineering*. Springer.
