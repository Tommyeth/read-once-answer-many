#!/usr/bin/env python3
"""Pre-registered analysis for direction B'' (docs/B_DPRIME_PREREG.md).

Copied from analyze_b_prime.py; only the constants changed, plus parse rates, gold / choice distributions
and the per-class validity flag (parse rate < 90% in any mode marks the class "invalid"; it stays in the
primary tests).

Usage: analyze_b_dprime.py REPORT.json [...] [--expect-sessions 480] [--allow-partial] [--out FILE]
Each REPORT is one bdprime_report*.json shard from run_kv_handoff_bdprime.py.

Primary (both must hold for "one read, many receivers + POS is faster and not worse"):
  H-B''1 time      per-session total seconds, POS vs CLASS: Wilcoxon signed-rank, two-sided p from 10,000
                  random sign flips (seed 0); holds if p < 0.05 and the median difference is < 0.
  H-B''2 accuracy  per-question correctness, POS - CLASS: session-cluster bootstrap 95% CI (10,000, seed 0);
                  holds if the lower bound is > -0.02. Exact McNemar is reported alongside.
Secondary: K1 vs CLASS (time, accuracy), POS / K1 vs EACH (time), POS + sender prefill vs CLASS (time),
per-class and per-position accuracy differences, EACH / CLASS agreement, medians by device.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_ext import mcnemar  # noqa: E402

SEED, LENGTH, SPLIT, BUDGET = 20661201, 32768, "test", 4096
MODES = ["EACH", "CLASS", "K1", "POS"]
MARGIN = -0.02
N_BOOT = 10000
MIN_SESSIONS = 120
VALID_PARSE = 0.90
LETTERS = ("A", "B", "C", "D")


def load(paths, expect_sessions, allow_partial=False, seed=SEED):
    rows, devices = [], {}
    for p in paths:
        rep = json.load(open(p))
        for k, v in (("seed", seed), ("length", LENGTH), ("split", SPLIT), ("budget_tokens", BUDGET), ("modes", MODES)):
            if rep.get(k) != v:
                raise SystemExit(f"{p}: {k} = {rep.get(k)!r}, expected {v!r}")
        if rep.get("status") != "complete" and not (allow_partial and str(rep.get("status", "")).startswith("partial")):
            raise SystemExit(f"{p}: status {rep.get('status')!r}, not complete")
        for r in rep["rows"]:
            rows.append({**r, "device": rep.get("device", "?")})
        devices[str(p)] = rep.get("device", "?")
    sessions = [r["session"] for r in rows]
    if len(set(sessions)) != len(sessions):
        raise SystemExit("duplicate sessions across reports")
    complete = expect_sessions is None or sorted(sessions) == list(range(expect_sessions))
    return sorted(rows, key=lambda r: r["session"]), devices, complete


def wilcoxon_signflip(d, n_perm=N_BOOT, seed=0):
    """Wilcoxon signed-rank W+ with average ranks over |d| (zeros dropped); two-sided sign-flip p."""
    d = [x for x in d if x != 0]
    n = len(d)
    if n == 0:
        return {"n": 0, "w_plus": 0.0, "p": 1.0}
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    w = sum(r for r, x in zip(ranks, d) if x > 0)
    centre = n * (n + 1) / 4
    rng = random.Random(seed)
    hits = sum(abs(sum(r for r in ranks if rng.random() < 0.5) - centre) >= abs(w - centre) - 1e-12
               for _ in range(n_perm))
    return {"n": n, "w_plus": w, "expected": centre, "p": (hits + 1) / (n_perm + 1)}


def time_test(rows, a, b, add_sender=False):
    ta = [r["modes"][a]["seconds"] + (r["src_prefill_seconds"] if add_sender else 0.0) for r in rows]
    tb = [r["modes"][b]["seconds"] for r in rows]
    d = [x - y for x, y in zip(ta, tb)]
    ratio = [x / y for x, y in zip(ta, tb)]
    rng = random.Random(0)
    n = len(rows)
    boots = sorted(statistics.median(ratio[rng.randrange(n)] for _ in range(n)) for _ in range(N_BOOT))
    w = wilcoxon_signflip(d)
    return {"comparison": f"{a}{' + sender' if add_sender else ''} vs {b}", "n_sessions": n,
            "median_a": statistics.median(ta), "median_b": statistics.median(tb),
            "median_diff": statistics.median(d), "median_ratio": statistics.median(ratio),
            "median_ratio_ci95": [boots[int(0.025 * N_BOOT)], boots[int(0.975 * N_BOOT) - 1]],
            "wilcoxon": w, "faster": w["p"] < 0.05 and statistics.median(d) < 0}


def questions(rows, keep=lambda rc: True):
    """Per-question pseudo-rows (with a session key) for accuracy comparisons."""
    out = []
    for r in rows:
        for i, rc in enumerate(r["receivers"]):
            if keep(rc):
                out.append({"session": r["session"], "class": rc["class"], "rel_position": rc["rel_position"],
                            "results": {m: {"correct": bool(r["modes"][m]["correct"][i])} for m in MODES}})
    return out


def acc_test(qs, a, b):
    by_s = {}
    for q in qs:
        by_s.setdefault(q["session"], []).append(int(q["results"][a]["correct"]) - int(q["results"][b]["correct"]))
    groups = list(by_s.values())
    point = sum(map(sum, groups)) / sum(map(len, groups))
    rng = random.Random(0)
    boots = []
    for _ in range(N_BOOT):
        pick = [groups[rng.randrange(len(groups))] for _ in groups]
        boots.append(sum(map(sum, pick)) / sum(map(len, pick)))
    boots.sort()
    x, y, p = mcnemar(qs, a, b)
    lo, hi = boots[int(0.025 * N_BOOT)], boots[int(0.975 * N_BOOT) - 1]
    return {"comparison": f"{a} vs {b}", "n_questions": len(qs), "diff": point, "ci95": [lo, hi],
            "a_only": x, "b_only": y, "mcnemar_p": p, "non_inferior": lo > MARGIN}


def accuracy(qs):
    return {m: sum(q["results"][m]["correct"] for q in qs) / len(qs) for m in MODES}


def parse_rates(rows):
    """Share of parseable answers per receiver class and mode."""
    out = {}
    for r in rows:
        for i, rc in enumerate(r["receivers"]):
            for m in MODES:
                d = out.setdefault(rc["class"], {}).setdefault(m, [0, 0])
                d[0] += r["modes"][m]["choices"][i] is not None
                d[1] += 1
    return {c: {m: n / t for m, (n, t) in v.items()} for c, v in out.items()}


def distributions(rows):
    gold, choice = {}, {}
    for r in rows:
        for i, rc in enumerate(r["receivers"]):
            g = gold.setdefault(rc["class"], dict.fromkeys(LETTERS, 0))
            g[rc["gold"]] += 1
            for m in MODES:
                ch = choice.setdefault(rc["class"], {}).setdefault(m, dict.fromkeys((*LETTERS, "none"), 0))
                ch[r["modes"][m]["choices"][i] or "none"] += 1
    return {"gold": gold, "choice": choice}


def analyze(rows, complete):
    qs = questions(rows)
    rates = parse_rates(rows)
    out = {"n_sessions": len(rows), "n_questions": len(qs), "complete": complete,
           "primary_run": len(rows) >= MIN_SESSIONS, "parse_rate": rates,
           "class_valid": {c: min(v.values()) >= VALID_PARSE for c, v in rates.items()},
           "distributions": distributions(rows)}
    if not out["primary_run"]:
        return out
    h1, h2 = time_test(rows, "POS", "CLASS"), acc_test(qs, "POS", "CLASS")
    out["H_B_dprime_1_time"] = h1
    out["H_B_dprime_2_accuracy"] = h2
    out["both_hold"] = h1["faster"] and h2["non_inferior"]
    classes = sorted({q["class"] for q in qs})
    out["secondary"] = {
        "time": {k: time_test(rows, *v[:2], **v[2]) for k, v in {
            "K1_vs_CLASS": ("K1", "CLASS", {}), "POS_vs_EACH": ("POS", "EACH", {}), "K1_vs_EACH": ("K1", "EACH", {}),
            "CLASS_vs_EACH": ("CLASS", "EACH", {}), "POS_plus_sender_vs_CLASS": ("POS", "CLASS", {"add_sender": True}),
        }.items()},
        "accuracy": {"K1_vs_CLASS": acc_test(qs, "K1", "CLASS"), "POS_vs_K1": acc_test(qs, "POS", "K1")},
        "accuracy_by_mode": accuracy(qs),
        "by_class": {c: {"accuracy": accuracy(sub), "POS_vs_CLASS": acc_test(sub, "POS", "CLASS"),
                         "K1_vs_CLASS": acc_test(sub, "K1", "CLASS")}
                     for c in classes for sub in [[q for q in qs if q["class"] == c]]},
        "by_position": {p: {"accuracy": accuracy(sub), "POS_vs_CLASS": acc_test(sub, "POS", "CLASS")}
                        for p, sub in (("early", [q for q in qs if q["rel_position"] < 0.5]),
                                       ("late", [q for q in qs if q["rel_position"] >= 0.5]))},
        "EACH_CLASS_same_choice": sum(c1 == c2 for r in rows for c1, c2 in
                                      zip(r["modes"]["EACH"]["choices"], r["modes"]["CLASS"]["choices"])) / len(qs),
        "median_seconds_by_device": {dev: {m: statistics.median(r["modes"][m]["seconds"] for r in sub) for m in MODES}
                                     | {"sender_prefill": statistics.median(r["src_prefill_seconds"] for r in sub),
                                        "n_sessions": len(sub)}
                                     for dev in sorted({r["device"] for r in rows})
                                     for sub in [[r for r in rows if r["device"] == dev]]},
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--expect-sessions", type=int, default=480)
    ap.add_argument("--allow-partial", action="store_true",
                    help="only when a machine was stopped at the budget cap (B_DPRIME_PREREG.md); marks the run incomplete")
    ap.add_argument("--trial-seed", type=int, help="trial runs on other data only (e.g. B' with 20561201); never for results")
    ap.add_argument("--out")
    args = ap.parse_args()
    rows, devices, complete = load(args.reports, args.expect_sessions, args.allow_partial, args.trial_seed or SEED)
    out = {"seed": args.trial_seed or SEED, "trial": args.trial_seed is not None, "reports": devices,
           **analyze(rows, complete)}
    text = json.dumps(out, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
