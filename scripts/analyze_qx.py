#!/usr/bin/env python3
"""Pre-registered analysis for direction QX (docs/QX_PREREG.md).

Usage: analyze_qx.py REPORT.json [...] [--allow-partial] [--out FILE]
Each REPORT is one qx_report*.json shard from run_kv_handoff_qx.py (any pair / task).

Primary (four tests, Holm-Bonferroni at family-wise alpha = 0.05):
  H-QX1  WIN - POS, QuALITY, both pairs pooled                         (holds if Holm-adjusted p < 0.05, diff > 0)
  H-QX2  WIN - POS, D1, pair q25s7 (second model pair)                 (same)
  H-QX3a WIN - LAYER, all three cells pooled                           (same)
  H-QX3b WIN - DEV, all three cells pooled                             (same)
Per question correct/incorrect; the session is the resampling unit (cluster = pair/task/session); 10,000
bootstrap resamples, seed 0; two-sided bootstrap p = 2 min(P(d* <= 0), P(d* >= 0)), at least 1/10,000.
Exact McNemar is reported alongside. A primary test needs at least MIN_SESSIONS sessions in each cell it uses.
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

MODES = ["CLASS", "K1", "POS", "WIN", "LAYER", "DEV"]
CELLS = [("i2q3", "quality"), ("q25s7", "quality"), ("q25s7", "d1")]
EXPECT = {("i2q3", "quality"): 300, ("q25s7", "quality"): 200, ("q25s7", "d1"): 200}
SEEDS = {"quality": 20811201, "d1": 20821201}
MIN_SESSIONS = 100
N_BOOT = 10_000
MARGIN = -0.02
LETTERS = "ABCD"


def load(paths, allow_partial=False):
    rows = {}
    for p in paths:
        rep = json.load(open(p))
        cell = (rep["pair"], rep["task"])
        if cell not in EXPECT:
            raise SystemExit(f"{p}: unknown cell {cell}")
        if rep.get("modes") != MODES or rep.get("budget_tokens") != 4096 or rep.get("seed") != SEEDS[rep["task"]]:
            raise SystemExit(f"{p}: modes / budget / seed differ from the pre-registration")
        if rep.get("status") != "complete" and not (allow_partial and str(rep.get("status", "")).startswith("partial")):
            raise SystemExit(f"{p}: status {rep.get('status')!r}, not complete")
        for r in rep["rows"]:
            rows.setdefault(cell, []).append({**r, "device": rep.get("device", "?"), "estimator": rep["estimator"]})
    for cell, rs in rows.items():
        ss = [r["session"] for r in rs]
        if len(set(ss)) != len(ss):
            raise SystemExit(f"duplicate sessions in {cell}")
        rs.sort(key=lambda r: r["session"])
    return rows


def questions(rows, cell):
    out = []
    for r in rows:
        for i, rc in enumerate(r["receivers"]):
            out.append({**rc, "boot_unit": f"{cell[0]}/{cell[1]}/{r['session']}", "cell": cell,
                        "results": {m: {"correct": bool(r["modes"][m]["correct"][i]),
                                        "choice": r["modes"][m]["choices"][i]} for m in MODES}})
    return out


def boot(qs, a, b, seed=0):
    by = {}
    for q in qs:
        by.setdefault(q["boot_unit"], []).append(int(q["results"][a]["correct"]) - int(q["results"][b]["correct"]))
    groups = list(by.values())
    point = sum(map(sum, groups)) / sum(map(len, groups))
    rng = random.Random(seed)
    bs = []
    for _ in range(N_BOOT):
        pick = [groups[rng.randrange(len(groups))] for _ in groups]
        bs.append(sum(map(sum, pick)) / sum(map(len, pick)))
    bs.sort()
    p = max(1 / N_BOOT, min(1.0, 2 * min(sum(x <= 0 for x in bs), sum(x >= 0 for x in bs)) / N_BOOT))
    x, y, mp = mcnemar(qs, a, b)
    return {"comparison": f"{a} - {b}", "n_questions": len(qs), "n_sessions": len(groups), "diff": point,
            "ci95": [bs[int(0.025 * N_BOOT)], bs[int(0.975 * N_BOOT) - 1]], "boot_p": p,
            "a_only": x, "b_only": y, "mcnemar_p": mp}


def holm(tests):
    """tests: {name: result with boot_p}; adds holm_p and holds (holm_p < 0.05 and diff > 0)."""
    order = sorted(tests, key=lambda k: tests[k]["boot_p"])
    m, running = len(order), 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * tests[k]["boot_p"]))
        tests[k]["holm_p"] = running
        tests[k]["holds"] = running < 0.05 and tests[k]["diff"] > 0
    return tests


def accuracy(qs):
    return {m: sum(q["results"][m]["correct"] for q in qs) / len(qs) for m in MODES} if qs else {}


def analyze(rows):
    qs = {cell: questions(rows.get(cell, []), cell) for cell in CELLS}
    n_s = {cell: len(rows.get(cell, [])) for cell in CELLS}
    out = {"n_sessions": {f"{c[0]}/{c[1]}": n_s[c] for c in CELLS},
           "n_questions": {f"{c[0]}/{c[1]}": len(qs[c]) for c in CELLS},
           "complete": {f"{c[0]}/{c[1]}": n_s[c] == EXPECT[c] for c in CELLS}}
    ok = {c: n_s[c] >= MIN_SESSIONS for c in CELLS}
    quality = qs[CELLS[0]] + qs[CELLS[1]]
    allq = quality + qs[CELLS[2]]
    prim = {}
    if ok[CELLS[0]] and ok[CELLS[1]]:
        prim["H_QX1_win_vs_pos_quality"] = boot(quality, "WIN", "POS")
    if ok[CELLS[2]]:
        prim["H_QX2_win_vs_pos_q25s7_d1"] = boot(qs[CELLS[2]], "WIN", "POS")
    if all(ok.values()):
        prim["H_QX3a_win_vs_layer_all"] = boot(allq, "WIN", "LAYER")
        prim["H_QX3b_win_vs_dev_all"] = boot(allq, "WIN", "DEV")
    out["primary_run"] = sorted(prim)
    out["primary"] = holm(prim) if prim else {}
    sec = {}
    for c in CELLS:
        q = qs[c]
        if not q:
            continue
        key = f"{c[0]}/{c[1]}"
        s = {"accuracy": accuracy(q),
             "vs_CLASS": {m: {**boot(q, m, "CLASS"), "non_inferior": None} for m in MODES if m != "CLASS"},
             "WIN_vs": {m: boot(q, "WIN", m) for m in ("K1", "POS", "LAYER", "DEV")},
             "parse_rate": {m: sum(x["results"][m]["choice"] is not None for x in q) / len(q) for m in MODES},
             "estimator": {"hit_rate": sum(x["win_hit"] for x in q) / len(q),
                           "win_is_pos_rate": sum(x["win_is_pos"] for x in q) / len(q)}}
        for m, t in s["vs_CLASS"].items():
            t["non_inferior"] = t["ci95"][0] > MARGIN
        moved = [x for x in q if not x["win_is_pos"]]
        s["WIN_vs_POS_where_window_moved"] = boot(moved, "WIN", "POS") if moved else None
        if c[1] == "quality":
            by = {}
            for x in q:
                by.setdefault(str(x["doc"]), []).append(x)
            s["by_document_index"] = {d: {"n": len(v), "accuracy": accuracy(v),
                                          "win_hit_rate": sum(y["win_hit"] for y in v) / len(v)}
                                      for d, v in sorted(by.items())}
            s["hard_vs_easy"] = {h: accuracy([x for x in q if x["hard"] == hv]) for h, hv in (("hard", True),
                                                                                                ("easy", False))}
        else:
            by = {}
            for x in q:
                by.setdefault(str(x["cluster"]), []).append(x)
            s["by_cluster_index"] = {k: {"n": len(v), "accuracy": accuracy(v),
                                         "win_hit_rate": sum(y["win_hit"] for y in v) / len(v)}
                                     for k, v in sorted(by.items(), key=lambda kv: int(kv[0]))}
        gold = dict.fromkeys(LETTERS, 0)
        choice = {m: dict.fromkeys((*LETTERS, "none"), 0) for m in MODES}
        for x in q:
            gold[x["gold"]] += 1
            for m in MODES:
                choice[m][x["results"][m]["choice"] or "none"] += 1
        s["gold_distribution"], s["choice_distribution"] = gold, choice
        rs = rows[c]
        s["median_seconds"] = {**{m: statistics.median(r["modes"][m]["seconds"] for r in rs) for m in MODES},
                               "estimator": statistics.median(r["estimator_seconds"] for r in rs),
                               "sender_prefill": statistics.median(r["src_prefill_seconds"] for r in rs)}
        s["devices"] = sorted({r["device"] for r in rs})
        s["estimator_config"] = rs[0]["estimator"]
        sec[key] = s
    if quality:
        sec["quality_pooled_accuracy"] = accuracy(quality)
    out["secondary"] = sec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = {"reports": a.reports, **analyze(load(a.reports, a.allow_partial))}
    txt = json.dumps(res, indent=2)
    if a.out:
        a.out.write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
