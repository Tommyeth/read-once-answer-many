import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_qx as aq  # noqa: E402


def fake(pair, task, n, p_win=0.7, p_other=0.5, seed=0):
    rng = random.Random(seed)
    rows = []
    for s in range(n):
        nq = 6 if task == "d1" else rng.choice([4, 5, 6])
        recv = [{"gold": "ABCD"[i % 4], "span": [0, 10], "win_start": 0, "win_is_pos": i == 0, "win_hit": True,
                 "centred_start": 0, "hard": bool(i % 2), "doc": i + 1, "cluster": i} for i in range(nq)]
        modes = {}
        for m in aq.MODES:
            p = p_win if m == "WIN" else p_other
            corr = [rng.random() < p for _ in range(nq)]
            modes[m] = {"seconds": 1.0, "correct": corr, "choices": [rc["gold"] if c else "A" for rc, c in zip(recv, corr)]}
        rows.append({"session": s, "receivers": recv, "modes": modes, "estimator_seconds": 0.1,
                     "src_prefill_seconds": 0.2})
    return {"pair": pair, "task": task, "modes": aq.MODES, "budget_tokens": 4096, "seed": aq.SEEDS[task],
            "status": "complete", "estimator": {"variant": "contrast"}, "rows": rows}


def test_analysis_runs_and_holm(tmp_path):
    paths = []
    for i, (c, n) in enumerate(aq.EXPECT.items()):
        f = tmp_path / f"r{i}.json"
        f.write_text(json.dumps(fake(c[0], c[1], n, seed=i)))
        paths.append(str(f))
    res = aq.analyze(aq.load(paths))
    assert sorted(res["primary"]) == sorted(["H_QX1_win_vs_pos_quality", "H_QX2_win_vs_pos_q25s7_d1",
                                             "H_QX3a_win_vs_layer_all", "H_QX3b_win_vs_dev_all"])
    assert all(t["holds"] for t in res["primary"].values())
    assert res["secondary"]["q25s7/d1"]["by_cluster_index"]["0"]["n"] == 200
    assert set(res["complete"].values()) == {True}


def test_null_effect_does_not_hold_and_holm_is_monotone():
    tests = {"a": {"boot_p": 0.01, "diff": 0.1}, "b": {"boot_p": 0.04, "diff": 0.1}, "c": {"boot_p": 0.03, "diff": -0.1}}
    aq.holm(tests)
    assert tests["a"]["holm_p"] == 0.03 and tests["c"]["holm_p"] == 0.06 and tests["b"]["holm_p"] == 0.06
    assert tests["a"]["holds"] and not tests["b"]["holds"] and not tests["c"]["holds"]
    qs = aq.questions(fake("q25s7", "d1", 150, p_win=0.5, seed=9)["rows"], ("q25s7", "d1"))
    t = aq.boot(qs, "WIN", "POS")
    assert t["ci95"][0] < t["diff"] < t["ci95"][1] and t["n_sessions"] == 150
