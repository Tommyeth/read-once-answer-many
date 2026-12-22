#!/usr/bin/env python3
"""Pre-registered analysis for direction QW (docs/QW_PREREG.md).

Usage: analyze_qw.py REPORT.json [...] [--expect-sessions 600] [--allow-partial] [--out FILE]
Each REPORT is one qw_report*.json shard from run_kv_handoff_qw.py.

Primary (two separate questions, each decided on its own, alpha = 0.05, no multiplicity correction):
  H-QW1  POS - CLASS per question (receiver Qwen3-4B): session-cluster bootstrap 95% CI (10,000, seed 0);
         holds (non-inferior) if the lower bound is > -0.02.
  H-QW2  WIN - POS per question: same bootstrap; holds (WIN better) if the lower bound is > 0.
Exact McNemar is reported with both. Secondary: see analyze().
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_b_dprime import acc_test  # noqa: E402  (session-cluster bootstrap + McNemar, margin -0.02)

SEED, LENGTH, SPLIT, BUDGET = 20761201, 32768, "test", 4096
MODES = ["CLASS", "K1", "POS", "WIN", "WIN_GOLD"]
MIN_SESSIONS = 150
LETTERS = ("A", "B", "C", "D")


def load(paths, expect_sessions, allow_partial=False, seed=SEED):
    rows, devices, est = [], {}, None
    for p in paths:
        rep = json.load(open(p))
        for k, v in (("seed", seed), ("length", LENGTH), ("split", SPLIT), ("budget_tokens", BUDGET), ("modes", MODES)):
            if rep.get(k) != v:
                raise SystemExit(f"{p}: {k} = {rep.get(k)!r}, expected {v!r}")
        if est is not None and rep.get("estimator") != est:
            raise SystemExit(f"{p}: estimator differs between shards")
        est = rep.get("estimator")
        if rep.get("status") != "complete" and not (allow_partial and str(rep.get("status", "")).startswith("partial")):
            raise SystemExit(f"{p}: status {rep.get('status')!r}, not complete")
        for r in rep["rows"]:
            rows.append({**r, "device": rep.get("device", "?")})
        devices[str(p)] = rep.get("device", "?")
    sessions = [r["session"] for r in rows]
    if len(set(sessions)) != len(sessions):
        raise SystemExit("duplicate sessions across reports")
    complete = expect_sessions is None or sorted(sessions) == list(range(expect_sessions))
    return sorted(rows, key=lambda r: r["session"]), devices, complete, est


def questions(rows, keep=lambda rc: True):
    out = []
    for r in rows:
        for i, rc in enumerate(r["receivers"]):
            if keep(rc):
                out.append({"session": r["session"], **rc,
                            "results": {m: {"correct": bool(r["modes"][m]["correct"][i]),
                                            "choice": r["modes"][m]["choices"][i]} for m in MODES}})
    return out


def accuracy(qs):
    return {m: sum(q["results"][m]["correct"] for q in qs) / len(qs) for m in MODES} if qs else {}


def superiority(qs, a, b):
    t = acc_test(qs, a, b)
    t.pop("non_inferior")
    t["better"] = t["ci95"][0] > 0
    return t


def analyze(rows, complete):
    qs = questions(rows)
    out = {"n_sessions": len(rows), "n_questions": len(qs), "complete": complete,
           "primary_run": len(rows) >= MIN_SESSIONS}
    if out["primary_run"]:
        out["H_QW1_pos_vs_class"] = acc_test(qs, "POS", "CLASS")
        out["H_QW2_win_vs_pos"] = superiority(qs, "WIN", "POS")
    sec = {"accuracy_by_mode": accuracy(qs)}
    sec["accuracy_tests"] = {
        "K1_vs_CLASS": acc_test(qs, "K1", "CLASS"),
        "WIN_vs_CLASS": acc_test(qs, "WIN", "CLASS"),
        "WIN_GOLD_vs_POS": superiority(qs, "WIN_GOLD", "POS"),
        "WIN_GOLD_vs_CLASS": acc_test(qs, "WIN_GOLD", "CLASS"),
        "WIN_vs_WIN_GOLD": acc_test(qs, "WIN", "WIN_GOLD"),
    }
    moved = [q for q in qs if not q["win_is_pos"]]
    sec["WIN_vs_POS_where_window_moved"] = superiority(moved, "WIN", "POS") if moved else None
    by_c = {}
    for c in sorted({q["cluster"] for q in qs}):
        sub = [q for q in qs if q["cluster"] == c]
        by_c[str(c)] = {"n": len(sub), "accuracy": accuracy(sub),
                        "win_hit_rate": sum(q["win_hit"] for q in sub) / len(sub),
                        "win_is_pos_rate": sum(q["win_is_pos"] for q in sub) / len(sub),
                        "WIN_vs_POS": acc_test(sub, "WIN", "POS")["diff"],
                        "POS_vs_CLASS": acc_test(sub, "POS", "CLASS")["diff"]}
    sec["by_cluster_index"] = by_c
    sec["estimator"] = {"hit_rate": sum(q["win_hit"] for q in qs) / len(qs),
                        "win_is_pos_rate": sum(q["win_is_pos"] for q in qs) / len(qs),
                        "median_seconds": statistics.median(r["estimator_seconds"] for r in rows)}
    sec["parse_rate"] = {m: sum(q["results"][m]["choice"] is not None for q in qs) / len(qs) for m in MODES}
    gold = dict.fromkeys(LETTERS, 0)
    choice = {m: dict.fromkeys((*LETTERS, "none"), 0) for m in MODES}
    for q in qs:
        gold[q["gold"]] += 1
        for m in MODES:
            choice[m][q["results"][m]["choice"] or "none"] += 1
    sec["gold_distribution"], sec["choice_distribution"] = gold, choice
    sec["accuracy_by_gold_letter"] = {g: accuracy([q for q in qs if q["gold"] == g]) for g in LETTERS}
    devs = {}
    for r in rows:
        devs.setdefault(r["device"], []).append(r)
    sec["median_seconds_by_device"] = {
        d: {**{m: statistics.median(r["modes"][m]["seconds"] for r in rs) for m in MODES},
            "sender_prefill": statistics.median(r["src_prefill_seconds"] for r in rs), "n_sessions": len(rs)}
        for d, rs in devs.items()}
    out["secondary"] = sec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--expect-sessions", type=int, default=600)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--trial-seed", type=int, help="trial runs on other data only; output is flagged")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rows, devices, complete, est = load(a.reports, a.expect_sessions, a.allow_partial,
                                        seed=a.trial_seed if a.trial_seed is not None else SEED)
    res = {"seed": a.trial_seed if a.trial_seed is not None else SEED, "trial": a.trial_seed is not None,
           "reports": devices, "estimator": est, **analyze(rows, complete)}
    txt = json.dumps(res, indent=2)
    if a.out:
        a.out.write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
