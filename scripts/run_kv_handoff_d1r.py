#!/usr/bin/env python3
"""Reverse-direction D1: does a receiver inherit the sender's comprehension, without its own CoT?

Default pair: A = Qwen3-4B-Instruct-2507 (stronger reader on D1: 73.8%), B = Qwen3-4B (53.7%).
Same documents and questions as run_kv_handoff_d1.py (same builder, same seed).

Conditions:
  T1           B prefills the full context and answers directly (no CoT)
  T1_cot<N>    B prefills the full context, thinks for up to N tokens, then answers
  K1           A's context cache, RoPE re-rotated A->B, handed to B; B answers directly
  K0           A's cache handed over unchanged
  K4           the counterfactual partner's re-rotated cache (negative control)
  A_self       A answers on its own cache
  T5_trunc     B reads only the last --recent raw tokens
  none         B gets the question only
Time-to-answer is measured from the handoff (A's context prefill is a sunk cost).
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

from latentbridge.benchmarks.narrative_3a import parse_3a_response  # noqa: E402
from latentbridge.kv_handoff import check_compatible, export_cache, handoff, import_cache  # noqa: E402
from run_kv_handoff_d1 import EOS, SYSTEM, build_documents, free, generate, prefill, timed  # noqa: E402


def uses_thinking_template(tokenizer) -> bool:
    """True for hybrid (enable_thinking) and thinking-only templates; both get an empty think block."""
    template = tokenizer.chat_template or ""
    return "enable_thinking" in template or "<think>" in template


def turn_end(thinking_model: bool) -> str:
    return "<|im_end|>\n<|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if thinking_model else "")


def generate_with_cot(model, tokenizer, cache, question_text, budget, device, answer_tokens):
    """Open a think block, decode up to `budget` thought tokens, close it, then decode the answer."""
    think_end = tokenizer.convert_tokens_to_ids("</think>")
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)  # noqa: E731
    cache, logits = prefill(model, enc(question_text + "<|im_end|>\n<|im_start|>assistant\n<think>\n"), device, cache)
    thought = []
    with torch.no_grad():
        for _ in range(budget):
            t = int(logits.argmax())
            if t == think_end or t in EOS:
                break
            thought.append(t)
            out = model(input_ids=torch.tensor([[t]], device=device), past_key_values=cache, use_cache=True)
            cache, logits = out.past_key_values, out.logits[0, -1]
    answer = generate(model, cache, enc("\n</think>\n\n"), device, answer_tokens)
    return thought, answer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--dst", default="Qwen/Qwen3-4B")
    # Same lengths and seed as the forward D1 run, so documents and questions are identical.
    p.add_argument("--lengths", default="12288,20480,32768,40000")
    p.add_argument("--positions", default="early,late")
    p.add_argument("--pairs", type=int, default=10)
    p.add_argument("--cot", default="256,512", help="CoT budgets for the receiver (thinking template only)")
    p.add_argument("--recent", type=int, default=4096)
    p.add_argument("--answer-tokens", type=int, default=48)
    p.add_argument("--seed", type=int, default=20261123)
    p.add_argument("--out", type=Path, default=ROOT / "runs/kv-handoff/d1r")
    p.add_argument("--tag", default="")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok_src, tok_dst = AutoTokenizer.from_pretrained(args.src), AutoTokenizer.from_pretrained(args.dst)
    if tok_src.get_vocab() != tok_dst.get_vocab():
        raise SystemExit("source and destination vocabularies differ")
    src_think, dst_think = uses_thinking_template(tok_src), uses_thinking_template(tok_dst)
    cot_budgets = [int(x) for x in args.cot.split(",") if x] if dst_think else []
    lengths = [int(x) for x in args.lengths.split(",")]

    if args.smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        def cfg(theta):
            return Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                               max_position_embeddings=40960,
                               rope_parameters={"rope_theta": theta, "rope_type": "default"})
        src_cfg, dst_cfg = cfg(5e6), cfg(1e6)
        torch.manual_seed(0)
        model_a = Qwen3ForCausalLM(src_cfg).eval()
        torch.manual_seed(1)
        model_b = Qwen3ForCausalLM(dst_cfg).eval()
        lengths, args.pairs, args.answer_tokens, args.recent = [12288], 1, 4, 512
        cot_budgets = [3] if dst_think else []
    else:
        src_cfg, dst_cfg = AutoConfig.from_pretrained(args.src), AutoConfig.from_pretrained(args.dst)
        model_a = AutoModelForCausalLM.from_pretrained(args.src, dtype=dtype, attn_implementation="sdpa").to(device).eval()
        model_b = AutoModelForCausalLM.from_pretrained(args.dst, dtype=dtype, attn_implementation="sdpa").to(device).eval()
    _, dst_geo = check_compatible(src_cfg, dst_cfg)
    conditions = ["T1", *[f"T1_cot{b}" for b in cot_budgets], "K1", "K0", "K4", "A_self", "T5_trunc", "none"]

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / (f"d1r_report{args.tag}.json" if not args.smoke else "d1r_smoke.json")
    report = {"stage": "H1-D1-reverse", "src": args.src, "dst": args.dst, "src_thinking_template": src_think,
              "dst_thinking_template": dst_think, "cot_budgets": cot_budgets, "pairs": args.pairs,
              "recent": args.recent, "conditions": conditions, "rows": [], "summary": {}}
    if device.type == "cuda":
        report["device"] = torch.cuda.get_device_name(0)

    def dump(status):
        report["status"] = status
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2))
        tmp.replace(path)

    # Resume: keep finished pairs from an earlier partial report in the same output directory.
    done_pairs = set()
    if path.exists():
        prev = json.loads(path.read_text())
        if prev.get("conditions") == conditions and prev.get("src") == args.src and prev.get("dst") == args.dst:
            counts = {}
            for r in prev["rows"]:
                counts[(r["length"], r["position"], r["pair"])] = counts.get((r["length"], r["position"], r["pair"]), 0) + 1
            done_pairs = {k for k, n in counts.items() if n == 2}
            report["rows"] = [r for r in prev["rows"] if (r["length"], r["position"], r["pair"]) in done_pairs]
            report["summary"] = {}
            report["resumed_pairs"] = len(done_pairs)
            print(f"resuming with {len(done_pairs)} finished pairs", flush=True)

    enc = lambda s: tok_dst.encode(s, add_special_tokens=False)  # noqa: E731
    head_plain = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
    reserve = args.answer_tokens + max(cot_budgets or [0]) + 400

    for L in lengths:
        for pos in positions_list(args.positions):
            docs, _ = build_documents(tok_dst, L, args.pairs, args.seed + L + (0 if pos == "early" else 7), pos)
            for pi, members in enumerate(docs):
                if (L, pos, pi) in done_pairs:
                    continue
                for m in members:
                    if len(m["ctx_ids"]) + reserve > dst_geo.max_position_embeddings:
                        raise SystemExit(f"context {len(m['ctx_ids'])} + {reserve} exceeds receiver window")
                layers = []
                for m in members:
                    cache, _ = prefill(model_a, m["ctx_ids"], device)
                    layers.append(export_cache(cache, device=device))
                    del cache
                    free()
                for mi, m in enumerate(members):
                    ep, partner = m["episode"], members[1 - mi]["episode"]
                    q_b = enc(m["question"] + turn_end(dst_think))
                    q_a = tok_src.encode(m["question"] + turn_end(src_think), add_special_tokens=False)
                    res = {}

                    def record(name, toks, seconds, extra=None):
                        text = tok_dst.decode(toks)
                        choice = parse_3a_response(text)
                        res[name] = {"choice": choice, "correct": choice == ep.gold_letter,
                                     "follows_partner": choice == partner.gold_letter,
                                     "seconds": seconds, "text": text, **(extra or {})}

                    toks, t = timed(lambda: generate(model_b, prefill(model_b, m["ctx_ids"], device)[0], q_b, device,
                                                     args.answer_tokens), device)
                    record("T1", toks, t)
                    free()
                    for b in cot_budgets:
                        (thought, toks), t = timed(lambda: generate_with_cot(
                            model_b, tok_dst, prefill(model_b, m["ctx_ids"], device)[0], m["question"], b, device,
                            args.answer_tokens), device)
                        record(f"T1_cot{b}", toks, t, {"thought_tokens": len(thought)})
                        free()
                    for name, src_layers, rerot in (("K1", layers[mi], True), ("K0", layers[mi], False),
                                                    ("K4", layers[1 - mi], True)):
                        def run():
                            c = import_cache(handoff(src_layers, src_cfg, dst_cfg, rerotate=rerot))
                            return generate(model_b, c, q_b, device, args.answer_tokens)
                        toks, t = timed(run, device)
                        record(name, toks, t)
                        free()
                    toks, t = timed(lambda: generate(model_a, import_cache([(k.clone(), v.clone()) for k, v in layers[mi]]),
                                                     q_a, device, args.answer_tokens), device)
                    record("A_self", toks, t)
                    free()
                    recent = m["ctx_ids"][-args.recent:]
                    trunc_head = enc(head_plain + "Most recent raw log excerpt (earlier logs truncated):\n")
                    toks, t = timed(lambda: generate(model_b, None, trunc_head + recent + q_b, device, args.answer_tokens), device)
                    record("T5_trunc", toks, t)
                    toks, t = timed(lambda: generate(model_b, None, enc(head_plain + "(No earlier context is available.)\n") + q_b,
                                                     device, args.answer_tokens), device)
                    record("none", toks, t)
                    free()
                    report["rows"].append({
                        "length": L, "position": pos, "pair": pi, "member": ep.member, "pair_id": ep.pair_id,
                        "ctx_tokens": len(m["ctx_ids"]), "n_logs": m["n_logs"], "target_index": m["target_index"],
                        "gold": ep.gold_letter, "partner_gold": partner.gold_letter, "results": res,
                    })
                del layers
                free()
                dump(f"partial: L={L} {pos} pair={pi}")
            rows = [r for r in report["rows"] if r["length"] == L and r["position"] == pos]
            cell = {}
            for c in conditions:
                pairs_ok = {}
                for r in rows:
                    pairs_ok.setdefault(r["pair"], []).append(r["results"][c]["correct"])
                cell[c] = {
                    "accuracy": sum(r["results"][c]["correct"] for r in rows) / len(rows),
                    "pair_both_correct": sum(all(v) for v in pairs_ok.values()) / len(pairs_ok),
                    "follows_partner": sum(r["results"][c]["follows_partner"] for r in rows) / len(rows),
                    "parse_rate": sum(r["results"][c]["choice"] is not None for r in rows) / len(rows),
                    "median_seconds": statistics.median(r["results"][c]["seconds"] for r in rows),
                }
            cell["ctx_tokens_median"] = statistics.median(r["ctx_tokens"] for r in rows)
            report["summary"][f"{L}/{pos}"] = cell
            dump(f"partial: L={L} {pos} complete")
    dump("complete")
    print(json.dumps(report["summary"], indent=2))
    print(f"wrote {path}")


def positions_list(s):
    return [x for x in s.split(",") if x]


if __name__ == "__main__":
    main()
