#!/usr/bin/env python3
"""End-to-end wall time of one read, many answers (latentbridge.oneread) against every receiver reading itself.

Timing only (no accuracy; accuracy comes from the pre-registered runs). Scenario: M receiver agents, each a
different model of the same geometry, answer q questions each about one long shared context.
  READ_EACH  every receiver model prefills the context itself once; its q questions share that cache
             (= CLASS in B''/QW, repeated for M distinct models)
  POS / WIN  the sender prefills once; each receiver gets the re-rotated sender cache with r tokens recomputed
             (POS: the last r, shared by the receiver's questions; WIN: the located window, per question)
The sender's read is counted in POS and WIN. Distinct receiver weights cost the same compute as one set of
weights loaded once, so the M receivers reuse one model under M names (each still gets its own re-rotation,
recompute and decode). Contexts use D1 *train* templates (never evaluation items).

Usage: oneread_bench.py --profile-json out_qw_profile/qw_profile.json [--receivers 1,2,4,6] [--sessions 3]
       oneread_bench.py --smoke
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from latentbridge.oneread import (LocatorConfig, OneReadManyAnswer, QueryWindowLocator, Request,  # noqa: E402
                                  receiver_read_baseline)
from run_kv_handoff_bdprime import PREFIX, build_session, member_for  # noqa: E402
from run_kv_handoff_d1 import EOS, free, question  # noqa: E402
from run_kv_handoff_d1r import turn_end, uses_thinking_template  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sender", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--receiver", default="Qwen/Qwen3-4B")
    p.add_argument("--profile-json", type=Path, help="locator from the QW profile (variant, layers)")
    p.add_argument("--receivers", default="1,2,4,6", help="numbers of distinct receiver agents M")
    p.add_argument("--questions", type=int, default=1, help="questions per receiver")
    p.add_argument("--sessions", type=int, default=3)
    p.add_argument("--seed", type=int, default=20791201)
    p.add_argument("--length", type=int, default=32768)
    p.add_argument("--budget-tokens", type=int, default=4096)
    p.add_argument("--answer-tokens", type=int, default=48)
    p.add_argument("--out", type=Path, default=ROOT / "runs/oneread-bench/bench.json")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() and not a.smoke else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tok_s, tok_r = AutoTokenizer.from_pretrained(a.sender), AutoTokenizer.from_pretrained(a.receiver)
    s_think, r_think = uses_thinking_template(tok_s), uses_thinking_template(tok_r)
    r = a.budget_tokens
    if a.smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        def cfg(theta):
            return Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=40960,
                               rope_parameters={"rope_theta": theta, "rope_type": "default"})
        torch.manual_seed(0)
        sender = Qwen3ForCausalLM(cfg(5e6)).eval()
        torch.manual_seed(1)
        recv = Qwen3ForCausalLM(cfg(1e6)).eval()
        a.sessions, a.answer_tokens, a.length, r, a.receivers = 1, 3, 8192, 1024, "1,2"
        loc_cfg = LocatorConfig((2, 3), "contrast")
    else:
        sender = AutoModelForCausalLM.from_pretrained(a.sender, dtype=dtype, attn_implementation="sdpa").to(dev).eval()
        recv = AutoModelForCausalLM.from_pretrained(a.receiver, dtype=dtype, attn_implementation="sdpa").to(dev).eval()
        prof = json.loads(a.profile_json.read_text())
        loc_cfg = LocatorConfig(tuple(prof["layers"]), prof["variant"], prof.get("stride", 256), prof.get("sink", 4))
    ms = [int(x) for x in a.receivers.split(",")]
    locator = QueryWindowLocator(loc_cfg, r)
    # Question-independent reference prompt for contrast when a context has a single question (timing only here).
    reference = [tok_s.encode("\n---\nSummarise the shift logs above." + turn_end(s_think), add_special_tokens=False)]
    rows = []
    for m in (sender, recv):  # warm-up, not recorded
        m(input_ids=torch.tensor([tok_r.encode("warm up " * 64)], device=dev))
    for s in range(a.sessions):
        ctx, clusters = build_session(tok_r, a.length, a.seed + s, "train", member_for(s))
        for M in ms:
            nq = M * a.questions
            if nq > len(clusters):
                raise SystemExit(f"session {s}: {len(clusters)} clusters < {nq} questions")
            picks = [round(i * (len(clusters) - 1) / max(1, nq - 1)) for i in range(nq)]
            reqs = []
            for j, c in enumerate(picks):
                cl = clusters[c]
                text = question(cl["episode"], cl["name"], cl["ticket"])
                reqs.append(Request(f"r{j // a.questions}", tok_r.encode(text + turn_end(r_think) + PREFIX,
                                                                        add_special_tokens=False),
                                    tok_s.encode(text + turn_end(s_think), add_special_tokens=False),
                                    max_new=a.answer_tokens))
            row = {"session": s, "ctx_tokens": len(ctx), "receivers": M, "questions": nq}
            t_each = {"read": 0.0, "decode": 0.0, "total": 0.0}
            for k in range(M):
                _, t = receiver_read_baseline(recv, ctx, [q.suffix_ids for q in reqs if q.receiver == f"r{k}"], dev,
                                              a.answer_tokens, EOS)
                for key in t_each:
                    t_each[key] += t[key]
                free()
            row["READ_EACH"] = t_each
            for mode in ("POS", "WIN"):
                pipe = OneReadManyAnswer(sender, {f"r{k}": recv for k in range(M)}, r=r, locator=locator, device=dev,
                                         eos_ids=EOS)
                shared = pipe.read(ctx)
                _, t = pipe.answer(shared, reqs, mode, reference_ids=reference if nq < 2 else None)
                row[mode] = t
                del shared, pipe
                free()
            for mode in ("POS", "WIN"):
                row[f"{mode}_over_READ_EACH"] = row[mode]["total"] / row["READ_EACH"]["total"]
            rows.append(row)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                              if not isinstance(v, dict)}), flush=True)
    summary = {str(M): {f"{mode}_over_READ_EACH_median": statistics.median(x[f"{mode}_over_READ_EACH"]
                                                                          for x in rows if x["receivers"] == M)
                        for mode in ("POS", "WIN")} for M in ms}
    rep = {"sender": a.sender, "receiver": a.receiver, "budget_tokens": r, "locator": loc_cfg.to_dict(),
           "questions_per_receiver": a.questions, "smoke": a.smoke, "rows": rows, "summary": summary}
    if dev.type == "cuda":
        rep["device"] = torch.cuda.get_device_name(0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
