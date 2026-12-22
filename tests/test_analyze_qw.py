import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_qw as A  # noqa: E402


def rows(n=160, p=None, seed=0):
    rng = random.Random(seed)
    p = p or {"CLASS": 0.45, "K1": 0.42, "POS": 0.45, "WIN": 0.55, "WIN_GOLD": 0.6}
    out = []
    for s in range(n):
        recv = [{"cluster": c, "class": "Qwen/Qwen3-4B", "rel_position": c / 7, "gold": "ABCD"[(s + i) % 4],
                 "span": [0, 1], "win_start": 0, "gold_start": 0, "win_is_pos": c == 7, "win_hit": c != 3}
                for i, c in enumerate((0, 1, 3, 4, 6, 7))]
        modes = {}
        base = [rng.random() for _ in recv]
        for m, pm in p.items():
            corr = [b < pm for b in base]
            modes[m] = {"seconds": 1.0, "choices": [rc["gold"] if c else None for rc, c in zip(recv, corr)],
                        "correct": corr}
        out.append({"session": s, "receivers": recv, "modes": modes, "estimator_seconds": 0.1,
                    "src_prefill_seconds": 1.0, "device": "x"})
    return out


def test_primary_decisions():
    res = A.analyze(rows(), True)
    assert res["primary_run"]
    assert res["H_QW1_pos_vs_class"]["diff"] == 0 and res["H_QW1_pos_vs_class"]["non_inferior"]
    assert res["H_QW2_win_vs_pos"]["better"] and res["H_QW2_win_vs_pos"]["diff"] > 0.05
    res = A.analyze(rows(p={"CLASS": 0.5, "K1": 0.4, "POS": 0.42, "WIN": 0.42, "WIN_GOLD": 0.5}), True)
    assert not res["H_QW1_pos_vs_class"]["non_inferior"] and not res["H_QW2_win_vs_pos"]["better"]


def test_secondary_and_min_sessions():
    res = A.analyze(rows(n=20), True)
    assert not res["primary_run"] and "H_QW1_pos_vs_class" not in res
    sec = A.analyze(rows(), True)["secondary"]
    assert sec["estimator"]["hit_rate"] == 5 / 6 and abs(sec["estimator"]["win_is_pos_rate"] - 1 / 6) < 1e-12
    assert sec["gold_distribution"] == {g: 240 for g in "ABCD"}
    assert sec["by_cluster_index"]["3"]["win_hit_rate"] == 0
    assert sec["WIN_vs_POS_where_window_moved"]["n_questions"] == 800
