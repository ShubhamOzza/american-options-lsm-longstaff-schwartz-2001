"""Write reports/card.json, the portfolio card, from results.json.

The text comes from tokens and the thumbnail is drawn from reports/table1_duality.csv: for each Table 1 option the
lower bound and the dual upper bound, in cents from the finite-difference value. The card carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

TITLE = "Can a Regression Decide When to Exercise an American Option? Replicating Longstaff & Schwartz (2001)"
DESC = ("Rebuilt least-squares Monte Carlo from the paper: the worked example matches exactly and all 20 Table 1 "
        "values sit within two standard errors of the paper's (largest |z| {{results.replication.max_abs_z:.2f}}). "
        "A dual upper bound from Glasserman's Section 8.7 brackets the finite-difference price for "
        "{{results.replication.duality.n_fd_inside}} of {{results.replication.duality.n}} options. On "
        "{{results.market.claims.n_quotes}} real SPY options priced with SPX volatilities, the American model beats "
        "the European one in {{results.market.claims.american_beats_european_share:.0%}} of quotes where early "
        "exercise matters, but only after two changes made after pre-registration.")


def thumb() -> str:
    d = pd.read_csv(ROOT / "reports" / "table1_duality.csv")
    lo = 100 * (d["low"] - d["fd_bermudan"])
    up = 100 * (d["up"] - d["fd_bermudan"])
    bottom, top = min(lo.min(), 0.0), max(up.max(), 0.0)
    y = lambda v: 146 - (v - bottom) / (top - bottom) * 116  # noqa: E731
    out = ['<svg viewBox="0 0 320 160" preserveAspectRatio="none">',
           '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
           'text-anchor="middle">LSM LOWER vs DUAL UPPER BOUND, 20 PUTS</text>',
           f'<line x1="14" y1="{y(0):.1f}" x2="306" y2="{y(0):.1f}" stroke="#9aa5b1" stroke-width="0.8"/>']
    for i, (a, b) in enumerate(zip(lo, up)):
        x = 22 + i * 14.5
        out.append(f'<line x1="{x:.1f}" y1="{y(a):.1f}" x2="{x:.1f}" y2="{y(b):.1f}" stroke="#9aa5b1" stroke-width="1"/>')
        out.append(f'<circle cx="{x:.1f}" cy="{y(a):.1f}" r="2.4" fill="#1F5C3E"/>')
        out.append(f'<rect x="{x - 2.4:.1f}" y="{y(b) - 2.4:.1f}" width="4.8" height="4.8" fill="#B5432F"/>')
    out.append("</svg>")
    return "".join(out)


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Replication", "title": TITLE, "desc": render_text(DESC, ctx),
            "stack": ["Python", "NumPy", "SciPy", "Monte Carlo", "SPY options"],
            "page": "projects/american-options-lsm-longstaff-schwartz-2001.html",
            "thumb": thumb()}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
