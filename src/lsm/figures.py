"""Figures for the README, notebook and project page. Every input comes from the pipeline's outputs."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import vizstyle as vs

vs.apply()


def fig_table1(t1: pd.DataFrame, out) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(t1))
    ax.errorbar(x - 0.15, 100 * t1["paper_minus_paper_fd"], yerr=200 * t1["lsm_se"], fmt="o", color=vs.SERIES[0],
                ms=5, capsize=2, label="paper: LSM - finite difference (2 s.e.)")
    ax.errorbar(x + 0.15, 100 * t1["ours_minus_fd"], yerr=200 * t1["ours_se"], fmt="s", color=vs.SERIES[1], ms=5,
                capsize=2, label="this replication: LSM - finite difference (2 s.e.)")
    ax.axhline(0, color=vs.INK_2, lw=0.8)
    ax.set_xticks(x, [f"{r.S:.0f} / {r.sigma:.1f} / {r.T:.0f}" for r in t1.itertuples()], rotation=70, fontsize=8)
    ax.set(ylabel="cents", xlabel="S / sigma / T", title="Table 1: simulated minus finite-difference value")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_exercise_grid(g: pd.DataFrame, cfg: dict, out) -> None:
    o = cfg["replication"]["exercise_grid"]["option"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(g["dates_per_year"], g["fd"], "o-", color=vs.SERIES[0], ms=5, label="finite difference, Bermudan")
    ax.errorbar(g["dates_per_year"], g["lsm"], yerr=2 * g["se"], fmt="s", color=vs.SERIES[1], ms=5, capsize=2,
                label="LSM (2 s.e.)")
    ax.axhline(g["american"].iloc[0], color=vs.INK, ls="--", lw=1.2, label="American (exercise at any time)")
    ax.axhline(g["european"].iloc[0], color=vs.NEUTRAL, ls=":", lw=1.4, label="European")
    ax.set(xscale="log", xlabel="exercise dates per year (log)", ylabel="put value",
           title=f"From European to American: S = {o['S']}, sigma = {o['sigma']}, T = {o['T']}")
    ax.legend(loc="lower right")
    fig.savefig(out)
    plt.close(fig)


def fig_market_errors(df: pd.DataFrame, out) -> None:
    """Pricing error in half-spreads against log-moneyness, American vs European model, puts and calls."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, typ in zip(axes, ("put", "call")):
        d = df[df["type"] == typ].sort_values("k")
        ax.scatter(d["k"], d["err_european"] / d["half_spread"], s=12, color=vs.SERIES[1], alpha=0.8,
                   label="European (Black-76)")
        ax.scatter(d["k"], d["err_american"] / d["half_spread"], s=12, color=vs.SERIES[0], alpha=0.8,
                   label="American (LSM)")
        ax.axhspan(-1, 1, color=vs.GRID, alpha=0.6, lw=0)
        ax.axhline(0, color=vs.INK_2, lw=0.8)
        itm = "right" if typ == "put" else "left"
        ax.set(title=f"SPY {typ}s (in the money to the {itm})", xlabel="log-moneyness k = log(K / F)")
    axes[0].set_ylabel("model - mid, in half-spreads")
    axes[0].set_ylim(-12, 12)
    axes[0].legend(loc="lower left")
    axes[1].text(0.98, 0.04, "shaded band: inside the bid-ask range", transform=axes[1].transAxes, ha="right",
                 fontsize=8, color=vs.INK_2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_market_eep(df: pd.DataFrame, out) -> None:
    """Model early-exercise premium of SPY puts by expiry, against the quote's half-spread."""
    d = df[df["type"] == "put"]
    exps = sorted(d["expiry"].unique())
    colors = vs.ramp(len(exps))
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for e, c in zip(exps, colors):
        g = d[d["expiry"] == e].sort_values("k")
        ax.plot(g["k"], g["eep"], "-", color=c, lw=1.5, label=e)
    hs = d.sort_values("k")
    ax.plot(hs["k"], hs["half_spread"], ".", color=vs.NEUTRAL, ms=4, label="quote half-spread")
    ax.set(xlabel="log-moneyness k = log(K / F)", ylabel="$ per share",
           title="SPY puts: early-exercise premium (American - European) by expiry")
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    fig.savefig(out)
    plt.close(fig)


def fig_duality(d: pd.DataFrame, z: float, out) -> None:
    """Recheck: lower bound (LSM rule on fresh paths) and dual upper bound around the finite-difference value."""
    fig, ax = plt.subplots(figsize=(11, 4.9))
    x = np.arange(len(d))
    ax.errorbar(x - 0.15, 100 * (d["low"] - d["fd_bermudan"]), yerr=100 * z * d["low_se"], fmt="o",
                color=vs.SERIES[0], ms=5, capsize=2, label=f"lower bound: LSM rule on fresh paths ({z:g} s.e.)")
    ax.errorbar(x + 0.15, 100 * (d["up"] - d["fd_bermudan"]), yerr=100 * z * d["up_se"], fmt="s",
                color=vs.SERIES[1], ms=5, capsize=2, label=f"upper bound: dual, Glasserman 8.7 ({z:g} s.e.)")
    ax.axhline(0, color=vs.INK_2, lw=0.8, label="finite-difference value")
    ax.set_xticks(x, [f"{r.S:.0f} / {r.sigma:.1f} / {r.T:.0f}" for r in d.itertuples()], rotation=70, fontsize=8)
    ax.set(ylabel="cents from finite differences", xlabel="S / sigma / T",
           title="Table 1 options: lower and upper bounds around the finite-difference value")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
