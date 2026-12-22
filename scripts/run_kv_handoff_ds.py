#!/usr/bin/env python3
"""Position-based (K3) vs layer-based (DroidSpeak-style) partial recompute for KV handoff on D1.

DroidSpeak-style baseline (an approximation of the idea, not a reproduction of the system):
the receiver B recomputes one contiguous window of k layers [s, s+k) over the whole handed-off
context, starting from the sender's hidden state at layer s ("E cache"); every other layer reuses
the sender's KV (RoPE re-rotated). The window start s is chosen offline on a profiling set built
from the *train* template bank, by the lowest mean NLL of the gold answer string. The evaluation
set is the same 480-question test-template set as the K3 confirmation run.

Conditions at evaluation:
  T1             B prefills the whole context
  K1             full handoff, no recompute
  K3_r4096       handoff of all but the last 4096 tokens, B recomputes those tokens (all layers)
  DS_k<k>        handoff, B recomputes the profiled window of k layers over all context tokens
  K3DS_r4096_k4  both: k=4 window over the older tokens, then B recomputes the last 4096 tokens
  A_self         sender answers itself

Primary comparison (fixed before running): K3_r4096 vs DS at matched compute, where DS_matched
uses k = 12 / 8 / 4 / 4 for lengths 12288 / 20480 / 32768 / 40000 (k ~= 36 * 4096 / context).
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
from run_kv_handoff_d1 import build_documents, free, generate, prefill, timed  # noqa: E402
from run_kv_handoff_d1r import turn_end, uses_thinking_template  # noqa: E402

MATCHED_K = {12288: 12, 20480: 8, 32768: 4, 40000: 4}


def prefill_with_hidden(model, ids, device):
    """A's prefill returning its cache and the residual stream entering every layer."""
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids], device=device), use_cache=True, output_hidden_states=True,
                    logits_to_keep=1)
    return out.past_key_values, out.hidden_states  # hidden_states[i] = input of layer i


def recompute_layers(model_b, hidden_in, start, k, device):
    """Run B's layers [start, start+k) on hidden_in (A's residual at `start`); return their (K, V)."""
    from transformers import DynamicCache

    full = model_b.model.layers
    cache = DynamicCache()
    model_b.model.layers = torch.nn.ModuleList(list(full)[start:start + k])
    try:
        with torch.no_grad():
            model_b.model(inputs_embeds=hidden_in.to(model_b.dtype), past_key_values=cache, use_cache=True)
    finally:
        model_b.model.layers = full
    return [(cache.layers[i].keys, cache.layers[i].values) for i in range(start, start + k)]


def build_cache(a_layers, hidden, src_cfg, dst_cfg, model_b, device, start=None, k=0, n_tokens=None):
    """Re-rotated A cache for the first n_tokens tokens, with layers [start, start+k) recomputed by B."""
    n = n_tokens if n_tokens is not None else a_layers[0][0].shape[2]
    head = [(kk[:, :, :n].contiguous(), vv[:, :, :n].contiguous()) for kk, vv in a_layers]
    moved = handoff(head, src_cfg, dst_cfg, rerotate=True)
    if k:
        new = recompute_layers(model_b, hidden[start][:, :n], start, k, device)
        for j, kv in enumerate(new):
            moved[start + j] = kv
    return import_cache(moved)


def gold_answer(ep):
    return json.dumps({"values": ep.candidate_tuples[ep.gold_letter], "choice": ep.gold_letter}, separators=(",", ":"))


def answer_nll(model_b, cache, q_ids, ans_ids, device):
    ids = torch.tensor([q_ids + ans_ids], device=device)
    with torch.no_grad():
        logits = model_b(input_ids=ids, past_key_values=cache, use_cache=True).logits[0].float()
    lp = torch.log_softmax(logits[len(q_ids) - 1:-1], -1)
    tgt = torch.tensor(ans_ids, device=device)
    return float(-lp.gather(-1, tgt[:, None]).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--dst", default="Qwen/Qwen3-4B")
    p.add_argument("--stage", choices=["profile", "eval"], required=True)
    p.add_argument("--ks", default="4,8,12")
    p.add_argument("--profile-lengths", default="12288,20480")
    p.add_argument("--profile-pairs", type=int, default=6)
    p.add_argument("--profile-seed", type=int, default=20261301)
    p.add_argument("--profile-step", type=int, default=2, help="stride of candidate window starts")
    p.add_argument("--profile-json", type=Path, help="eval: profiled windows from the profile stage")
    p.add_argument("--lengths", default="12288,20480,32768,40000")
    p.add_argument("--pairs", type=int, default=30)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--split", default="test")
    p.add_argument("--recompute", type=int, default=4096)
    p.add_argument("--answer-tokens", type=int, default=48)
    p.add_argument("--out", type=Path, default=ROOT / "runs/kv-handoff/ds")
    p.add_argument("--tag", default="")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok_src, tok_dst = AutoTokenizer.from_pretrained(args.src), AutoTokenizer.from_pretrained(args.dst)
    src_think, dst_think = uses_thinking_template(tok_src), uses_thinking_template(tok_dst)
    ks = [int(x) for x in args.ks.split(",")]
    if args.smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        def cfg(theta):
            return Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                               max_position_embeddings=40960,
                               rope_parameters={"rope_theta": theta, "rope_type": "default"})
        src_cfg, dst_cfg = cfg(5e6), cfg(1e6)
        torch.manual_seed(0)
        model_a = Qwen3ForCausalLM(src_cfg).eval()
        torch.manual_seed(1)
        model_b = Qwen3ForCausalLM(dst_cfg).eval()
        ks, args.profile_pairs, args.pairs, args.recompute, args.answer_tokens = [2], 1, 1, 512, 4
        args.profile_lengths, args.lengths, args.profile_step = "12288", "12288", 1
    else:
        src_cfg, dst_cfg = AutoConfig.from_pretrained(args.src), AutoConfig.from_pretrained(args.dst)
        model_a = AutoModelForCausalLM.from_pretrained(args.src, dtype=dtype, attn_implementation="sdpa").to(device).eval()
        model_b = AutoModelForCausalLM.from_pretrained(args.dst, dtype=dtype, attn_implementation="sdpa").to(device).eval()
    _, dst_geo = check_compatible(src_cfg, dst_cfg)
    n_layers = dst_geo.num_layers
    enc_b = lambda s: tok_dst.encode(s, add_special_tokens=False)  # noqa: E731
    args.out.mkdir(parents=True, exist_ok=True)

    if args.stage == "profile":
        path = args.out / (f"ds_profile{args.tag}.json" if not args.smoke else "ds_profile_smoke.json")
        starts = {k: list(range(0, n_layers - k + 1, args.profile_step)) for k in ks}
        nll = {k: {s: [] for s in starts[k]} for k in ks}
        base = {"K1": [], "T1": []}
        for L in [int(x) for x in args.profile_lengths.split(",")]:
            for pos in ("early", "late"):
                docs, _ = build_documents(tok_dst, L, args.profile_pairs, args.profile_seed + L + (0 if pos == "early" else 7),
                                          pos, split="train")
                for members in docs:
                    for m in members:
                        ctx = m["ctx_ids"]
                        q_b = enc_b(m["question"] + turn_end(dst_think))
                        ans = enc_b(gold_answer(m["episode"]))
                        a_cache, hidden = prefill_with_hidden(model_a, ctx, device)
                        a_layers = export_cache(a_cache, device=device)
                        del a_cache
                        base["T1"].append(answer_nll(model_b, prefill(model_b, ctx, device)[0], q_b, ans, device))
                        base["K1"].append(answer_nll(model_b, build_cache(a_layers, hidden, src_cfg, dst_cfg, model_b, device),
                                                     q_b, ans, device))
                        for k in ks:
                            for s in starts[k]:
                                c = build_cache(a_layers, hidden, src_cfg, dst_cfg, model_b, device, start=s, k=k)
                                nll[k][s].append(answer_nll(model_b, c, q_b, ans, device))
                                del c
                        del a_layers, hidden
                        free()
                print(f"profiled L={L} {pos}", flush=True)
        report = {"stage": "ds-profile", "split": "train", "seed": args.profile_seed, "profile_lengths": args.profile_lengths,
                  "n_questions": len(base["T1"]), "baseline_nll": {c: statistics.mean(v) for c, v in base.items()},
                  "windows": {}}
        for k in ks:
            means = {s: statistics.mean(v) for s, v in nll[k].items()}
            best = min(means, key=means.get)
            report["windows"][str(k)] = {"best_start": best, "best_nll": means[best], "nll_by_start": means}
        path.write_text(json.dumps(report, indent=2))
        print(json.dumps({k: (v["best_start"], round(v["best_nll"], 4)) for k, v in report["windows"].items()}),
              json.dumps(report["baseline_nll"]))
        print(f"wrote {path}")
        return

    # ---------------- evaluation ----------------
    if args.smoke and args.profile_json is None:
        windows = {k: 0 for k in ks}
    else:
        prof = json.loads(Path(args.profile_json).read_text())
        windows = {int(k): v["best_start"] for k, v in prof["windows"].items()}
    lengths = [int(x) for x in args.lengths.split(",")]
    r = args.recompute
    k_combo = min(windows)
    conditions = ["T1", "K1", f"K3_r{r}", *[f"DS_k{k}" for k in sorted(windows)], f"K3DS_r{r}_k{k_combo}", "A_self"]
    path = args.out / (f"ds_eval_report{args.tag}.json" if not args.smoke else "ds_eval_smoke.json")
    report = {"stage": "ds-eval", "src": args.src, "dst": args.dst, "seed": args.seed, "split": args.split,
              "pairs": args.pairs, "windows": {str(k): s for k, s in windows.items()}, "matched_k": MATCHED_K,
              "conditions": conditions, "rows": [], "summary": {}}
    if device.type == "cuda":
        report["device"] = torch.cuda.get_device_name(0)

    def dump(status):
        report["status"] = status
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2))
        tmp.replace(path)

    done_pairs = set()
    if path.exists():
        prev = json.loads(path.read_text())
        if prev.get("conditions") == conditions and prev.get("seed") == args.seed and prev.get("windows") == report["windows"]:
            counts = {}
            for row in prev["rows"]:
                key = (row["length"], row["position"], row["pair"])
                counts[key] = counts.get(key, 0) + 1
            done_pairs = {key for key, n in counts.items() if n == 2}
            report["rows"] = [row for row in prev["rows"] if (row["length"], row["position"], row["pair"]) in done_pairs]
            print(f"resuming with {len(done_pairs)} finished pairs", flush=True)

    for L in lengths:
        for pos in ("early", "late"):
            docs, _ = build_documents(tok_dst, L, args.pairs, args.seed + L + (0 if pos == "early" else 7), pos,
                                      split=args.split)
            for pi, members in enumerate(docs):
                if (L, pos, pi) in done_pairs:
                    continue
                for mi, m in enumerate(members):
                    ep, partner = m["episode"], members[1 - mi]["episode"]
                    ctx = m["ctx_ids"]
                    split_at = max(1, len(ctx) - r)
                    q_b = enc_b(m["question"] + turn_end(dst_think))
                    q_a = tok_src.encode(m["question"] + turn_end(src_think), add_special_tokens=False)
                    a_cache, hidden = prefill_with_hidden(model_a, ctx, device)
                    a_layers = export_cache(a_cache, device=device)
                    del a_cache
                    free()
                    res = {}

                    def record(name, toks, seconds):
                        text = tok_dst.decode(toks)
                        choice = parse_3a_response(text)
                        res[name] = {"choice": choice, "correct": choice == ep.gold_letter,
                                     "follows_partner": choice == partner.gold_letter, "seconds": seconds, "text": text}

                    def run_t1():
                        return generate(model_b, prefill(model_b, ctx, device)[0], q_b, device, args.answer_tokens)

                    def run_k1():
                        return generate(model_b, build_cache(a_layers, hidden, src_cfg, dst_cfg, model_b, device),
                                        q_b, device, args.answer_tokens)

                    def run_k3():
                        c = build_cache(a_layers, hidden, src_cfg, dst_cfg, model_b, device, n_tokens=split_at)
                        c, _ = prefill(model_b, ctx[split_at:], device, c)
                        return generate(model_b, c, q_b, device, args.answer_tokens)

                    def run_ds(k):
                        c = build_cache(a_layers, hidden, src_cfg, dst_cfg, model_b, device, start=windows[k], k=k)
                        return generate(model_b, c, q_b, device, args.answer_tokens)

                    def run_combo():
                        c = build_cache(a_layers, hidden, src_cfg, dst_cfg, model_b, device, start=windows[k_combo],
                                        k=k_combo, n_tokens=split_at)
                        c, _ = prefill(model_b, ctx[split_at:], device, c)
                        return generate(model_b, c, q_b, device, args.answer_tokens)

                    def run_aself():
                        return generate(model_a, import_cache([(kk.clone(), vv.clone()) for kk, vv in a_layers]),
                                        q_a, device, args.answer_tokens)

                    jobs = [("T1", run_t1), ("K1", run_k1), (f"K3_r{r}", run_k3),
                            *[(f"DS_k{k}", (lambda k=k: run_ds(k))) for k in sorted(windows)],
                            (f"K3DS_r{r}_k{k_combo}", run_combo), ("A_self", run_aself)]
                    for name, fn in jobs:
                        toks, t = timed(fn, device)
                        record(name, toks, t)
                        free()
                    del a_layers, hidden
                    free()
                    report["rows"].append({
                        "length": L, "position": pos, "pair": pi, "member": ep.member, "pair_id": ep.pair_id,
                        "ctx_tokens": len(ctx), "gold": ep.gold_letter, "partner_gold": partner.gold_letter,
                        "matched_k": MATCHED_K.get(L), "results": res,
                    })
                dump(f"partial: L={L} {pos} pair={pi}")
            rows = [row for row in report["rows"] if row["length"] == L and row["position"] == pos]
            report["summary"][f"{L}/{pos}"] = {
                c: {"accuracy": sum(row["results"][c]["correct"] for row in rows) / len(rows),
                    "median_seconds": statistics.median(row["results"][c]["seconds"] for row in rows)}
                for c in conditions
            }
            dump(f"partial: L={L} {pos} complete")
    dump("complete")
    print(json.dumps(report["summary"], indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
