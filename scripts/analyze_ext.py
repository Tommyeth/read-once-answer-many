#!/usr/bin/env python3
"""Pre-registered analysis for the extended comparisons (docs/KV_HANDOFF_EXT_PREREG.md).

Usage: analyze_ext.py REPORT.json [...] --primary A:B [--primary C:D] [--secondary E:F ...] [--out FILE]
Each primary comparison: two-sided exact McNemar on per-question correctness, Holm correction across the
listed primaries, accuracy difference with a paired bootstrap 95% CI (10,000 resamples, seed 0).
Unparseable answers count as wrong. Reports per-cell and per-position accuracy and median seconds.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from math import comb


def mcnemar(rows, a, b):
    x = sum(r["results"][a]["correct"] and not r["results"][b]["correct"] for r in rows)
    y = sum(not r["results"][a]["correct"] and r["results"][b]["correct"] for r in rows)
    n, k = x + y, min(x, y)
    return x, y, (1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n))


def bootstrap(rows, a, b, reps=10000, seed=0):
    rng = random.Random(seed)
    d = [int(r["results"][a]["correct"]) - int(r["results"][b]["correct"]) for r in rows]
    n = len(d)
    s = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return sum(d) / n, s[int(0.025 * reps)], s[int(0.975 * reps) - 1]


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--primary", action="append", required=True)
    ap.add_argument("--secondary", action="append", default=[])
    ap.add_argument("--out")
    args = ap.parse_args()
    rows = []
    for p in args.reports:
        rows += json.load(open(p))["rows"]
    conds = list(rows[0]["results"])
    out = {"n": len(rows), "accuracy": {c: sum(r["results"][c]["correct"] for r in rows) / len(rows) for c in conds}}
    prim = []
    for spec in args.primary:
        a, b = spec.split(":")
        x, y, p = mcnemar(rows, a, b)
        d, lo, hi = bootstrap(rows, a, b)
        prim.append({"comparison": f"{a} vs {b}", "a_only": x, "b_only": y, "p": p, "diff": d, "ci95": [lo, hi]})
    for item, padj in zip(prim, holm([i["p"] for i in prim])):
        item["p_holm"] = padj
        item["significant_0.05"] = padj < 0.05
    out["primary"] = prim
    sec = {}
    for spec in args.secondary:
        a, b = spec.split(":")
        sec[f"{a} vs {b}"] = dict(zip(("a_only", "b_only", "p"), mcnemar(rows, a, b)))
    for pos in ("early", "late"):
        sub = [r for r in rows if r["position"] == pos]
        if sub:
            sec[pos] = {"n": len(sub), "accuracy": {c: sum(r["results"][c]["correct"] for r in sub) / len(sub) for c in conds},
                        "primary_tests": {s: dict(zip(("a_only", "b_only", "p"), mcnemar(sub, *s.split(":"))))
                                          for s in args.primary}}
    sec["cells"] = {cell: {c: sum(r["results"][c]["correct"] for r in rows if r["cell"] == cell)
                           / sum(1 for r in rows if r["cell"] == cell) for c in conds}
                    for cell in sorted({r["cell"] for r in rows})}
    sec["timing_median_seconds"] = {
        str(L): {c: statistics.median(r["results"][c]["seconds"] for r in rows if r["length"] == L) for c in conds}
        for L in sorted({r["length"] for r in rows})
    }
    out["secondary"] = sec
    text = json.dumps(out, indent=2)
    if args.out:
        open(args.out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
