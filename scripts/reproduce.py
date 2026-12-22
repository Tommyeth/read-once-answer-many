"""Recompute all study statistics from the archived report shards using only Python."""
from pathlib import Path
from statistics import median
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def verify(study, directory):
    source = Path("results") / directory
    archive = json.loads((source / f"{study}_analysis.json").read_text())
    # Keep the archived shard order, including the order of tied values.
    files = list(archive["reports"])
    expected = sorted(str(p) for p in source.glob(f"*/{study}_report*.json"))
    if sorted(files) != expected or len(files) != 4:
        raise ValueError(f"{study}: unexpected report list")
    output = Path("build") / f"{study}_analysis.json"
    subprocess.run([sys.executable, f"scripts/analyze_{study}.py", *files, "--out", output],
                   stdout=subprocess.DEVNULL, check=True)
    data = json.loads(output.read_text())
    if data != archive:
        changed = [key for key in data.keys() | archive.keys() if data.get(key) != archive.get(key)]
        raise ValueError(f"{study} differs from the archived analysis in {changed}")
    print(f"{study.upper()} matches the full archived analysis.", flush=True)
    return data


def show(name, count, scores):
    print(f"{name:20s} {count:4d}  " + "  ".join(f"{k} {v*100:.1f}%" for k, v in scores.items()))


def timing():
    b = json.loads(Path("results/oneread-bench-1128/bench.json").read_text())
    if b["smoke"] or len(b["rows"]) != 20:
        raise ValueError("Expected 20 measured timing rows.")
    summary = {}
    for m in (1, 2, 4, 6):
        rows = [r for r in b["rows"] if r["receivers"] == m]
        if sorted(r["session"] for r in rows) != list(range(5)):
            raise ValueError(f"Incomplete timing data for {m} receivers.")
        summary[str(m)] = {
            f"{method}_over_READ_EACH_median":
                median(r[method]["total"] / r["READ_EACH"]["total"] for r in rows)
            for method in ("POS", "WIN")
        }
        print(f"M={m}: WIN / READ_EACH = {summary[str(m)]['WIN_over_READ_EACH_median']:.3f}")
    if summary != b["summary"]:
        raise ValueError("Timing ratios differ from the published summary.")
    Path("build/timing.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    os.chdir(ROOT)
    Path("build").mkdir(exist_ok=True)
    qw = verify("qw", "qw-1127")
    qx = verify("qx", "qx-1129")
    show("i2q3/d1", qw["n_questions"], qw["secondary"]["accuracy_by_mode"])
    for key, n in qx["n_questions"].items():
        show(key, n, qx["secondary"][key]["accuracy"])
    for key, test in [("H_QW2_win_vs_pos", qw["H_QW2_win_vs_pos"]), *qx["primary"].items()]:
        lo, hi = test["ci95"]
        print(f"{key}: {100*test['diff']:+.3f} pp, 95% CI [{100*lo:+.3f}, {100*hi:+.3f}]")
    timing()
    print("All comparisons passed.")
