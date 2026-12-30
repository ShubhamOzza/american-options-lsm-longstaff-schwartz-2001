# Model card: least-squares Monte Carlo (LSM) for American options

This card describes the pricing model in this repository, what it was tested on, and where it should not be
trusted. The numbers behind each statement are in `README.md` and the notebook.

## What it is

The Longstaff & Schwartz (2001) algorithm. It simulates paths of the underlying, then works backwards through the
exercise dates. On each date it regresses the realised discounted cash flows of the in-the-money paths on basis
functions of the current price, treats the fitted value as the value of waiting, and exercises wherever the
immediate payoff is larger.

The repository uses it in two settings:

* Replication: a non-dividend stock under geometric Brownian motion, 50 exercise dates a year and the Laguerre
  basis, as in Section 3 of the paper.
* Market test: SPY American options with daily exercise and projected cash dividends, volatility taken from the
  SPX smile, a European control variate, and floors at the European value and at immediate exercise.

## Intended use

Teaching and research: seeing how LSM works, where it is accurate, and how much early exercise is worth on a
liquid American option.

## Not intended for

Trading or risk management. The market test uses one delayed snapshot, the volatilities come from another
contract, and the dividends are projected from last year's rather than announced.

## Data

The replication needs no data; it simulates paths with the paper's parameters. The market test uses Yahoo Finance
SPY and SPX option chains and SPY's dividend history, from one snapshot stored in `data/` with its retrieval time.

## Evaluation

The replication is judged against the paper's printed values with tolerances fixed in `config.yaml`. The market
test is judged against SPY bids and asks with two pass marks fixed before pricing. In both settings the exercise
rule is also frozen and applied to fresh paths, to check for overfitting.
A later recheck, marked as added after the results in `config.yaml`, brackets each Table 1 price between the LSM
value on fresh paths (a lower bound) and a dual upper bound (Glasserman 2004, Section 8.7).

## Known limitations

* A fitted exercise rule is never better than the optimal one, so the value it gives on fresh paths is biased low.
  In sample, the rule has also seen the paths it values, which pushes the other way. The overfitting checks found no
  sign of the second effect at these path counts. The floors remove the cases where a low value is plainly
  impossible; they do not remove the bias in general.
* Each option is simulated with one constant volatility, so there are no smile dynamics or stochastic volatility
  during its life.
* Two parts of the market specification changed after the first expiry was priced. Both versions are reported, and
  under the pre-registered one both market tests fail.

## References

* Longstaff, F. A. and Schwartz, E. S. (2001). Valuing American options by simulation: a simple least-squares
  approach. *Review of Financial Studies*, 14(1), 113-147.
* Glasserman, P. (2004). *Monte Carlo Methods in Financial Engineering*. Springer.
