#!/usr/bin/env python3
"""Direction A: divergence-aware choice of where to spend the recompute budget (docs/NEXT_DIRECTIONS_PLAN.md).

Budget: recomputing r context tokens through all L layers of the receiver (default r = 4096).
Three strategies spend about that budget:
  POS    K3: hand off all but the last r tokens; the receiver recomputes the last r tokens (all layers)
  LAYER  the receiver recomputes one contiguous window of k(N) = round(L * r / N) layers over all N
         context tokens, starting from the sender's hidden state at the window start
  MIX    half of each: last r/2 tokens through all layers, plus a k(N)/2 layer window over older tokens

Stage `profile` (train templates only, never the evaluation set):
  half 1 of the profiling pairs picks the best window start for every k that evaluation needs;
  half 2 compares POS, LAYER and MIX by the mean NLL of the gold answer and records
    choice2 = better of POS and LAYER, choice3 = best of POS, LAYER and MIX.
Stage `eval` runs T1, K1, POS, LAYER, MIX and A_self on D1 (test templates) or QuALITY (validation);
AdaRe2 / AdaRe3 are read off as the profiled choice.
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
from run_kv_handoff_ds import answer_nll, build_cache, gold_answer, prefill_with_hidden  # noqa: E402

STRATEGIES = ("POS", "LAYER", "MIX")


def matched_k(n_layers, r, n_tokens):
    return max(1, min(n_layers, round(n_layers * r / n_tokens)))


def half_k(n_layers, r, n_tokens):
    return max(1, round(matched_k(n_layers, r, n_tokens) / 2))


def nearest_k(k, windows):
    """Closest profiled window size (ties go to the smaller k); recorded in every row."""
    return min(windows, key=lambda w: (abs(w - k), w))


def strategy_cache(name, a_layers, hidden, ctx, src_cfg, dst_cfg, model_b, device, r, n_layers, windows):
    """Build the receiver cache for one strategy; returns a DynamicCache ready for the question."""
    n = len(ctx)
    if name == "K1":
        return build_cache(a_layers, hidden, src_cfg, dst_cfg, model_b, device)
    if name == "POS":
        split = max(1, n - r)
        c = build_cache(a_layers, hidden, src_cfg, dst_cfg, model_b, device, n_tokens=split)
        c, _ = prefill(model_b, ctx[split:], device, c)
        return c
    if name == "LAYER":
        k = nearest_k(matched_k(n_layers, r, n), windows)
        return build_cache(a_layers, hidden, src_cfg, dst_cfg, model_b, device, start=windows[k], k=k)
    if name == "MIX":
        k = nearest_k(half_k(n_layers, r, n), windows)
        split = max(1, n - r // 2)
        c = build_cache(a_layers, hidden, src_cfg, dst_cfg, model_b, device, start=windows[k], k=k, n_tokens=split)
        c, _ = prefill(model_b, ctx[split:], device, c)
        return c
    raise ValueError(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--stage", choices=["profile", "eval"], required=True)
    p.add_argument("--budget-tokens", type=int, default=4096)
    p.add_argument("--profile-lengths", default="12288,20480")
    p.add_argument("--profile-pairs", type=int, default=8, help="pairs per cell; first half picks windows, second half picks strategy")
    p.add_argument("--profile-seed", type=int, default=20261301)
    p.add_argument("--profile-step", type=int, default=2)
    p.add_argument("--eval-lengths", default="12288,20480,32768", help="all lengths evaluation will use (sets the k values to profile)")
    p.add_argument("--profile-json", type=Path)
    p.add_argument("--lengths", default="12288,20480,32768")
    p.add_argument("--pairs", type=int, default=30)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--split", default="test")
    p.add_argument("--task", choices=["d1", "quality"], default="d1", help="evaluation task (profiling is always D1 train)")
    p.add_argument("--max-tokens", type=int, default=31500, help="QuALITY context cap (fits a 32k window)")
    p.add_argument("--answer-tokens", type=int, default=48)
    p.add_argument("--out", type=Path, default=ROOT / "runs/kv-handoff/ada")
    p.add_argument("--tag", default="")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok_src, tok_dst = AutoTokenizer.from_pretrained(args.src), AutoTokenizer.from_pretrained(args.dst)
    src_think, dst_think = uses_thinking_template(tok_src), uses_thinking_template(tok_dst)
    r = args.budget_tokens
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
        args.profile_pairs, args.pairs, args.answer_tokens, r = 2, 1, 4, 2048
        args.profile_lengths = args.eval_lengths = "12288"
        args.lengths = "12288" if args.task == "d1" else "3"
    else:
        src_cfg, dst_cfg = AutoConfig.from_pretrained(args.src), AutoConfig.from_pretrained(args.dst)
        model_a = AutoModelForCausalLM.from_pretrained(args.src, dtype=dtype, attn_implementation="sdpa").to(device).eval()
        model_b = AutoModelForCausalLM.from_pretrained(args.dst, dtype=dtype, attn_implementation="sdpa").to(device).eval()
    sgeo, dgeo = check_compatible(src_cfg, dst_cfg)
    n_layers = dgeo.num_layers
    enc_b = lambda s: tok_dst.encode(s, add_special_tokens=False)  # noqa: E731
    args.out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- profile
    if args.stage == "profile":
        prof_lengths = [int(x) for x in args.profile_lengths.split(",")]
        eval_lengths = [int(x) for x in args.eval_lengths.split(",")]
        # k values evaluation will need, judged on the approximate context length.
        ks = sorted({matched_k(n_layers, r, L * 0.92) for L in eval_lengths + prof_lengths}
                    | {half_k(n_layers, r, L * 0.92) for L in eval_lengths + prof_lengths})
        half = args.profile_pairs // 2
        items = []
        for L in prof_lengths:
            for pos in ("early", "late"):
                docs, _ = build_documents(tok_dst, L, args.profile_pairs, args.profile_seed + L + (0 if pos == "early" else 7),
                                          pos, split="train")
                for pi, members in enumerate(docs):
                    for m in members:
                        items.append({"L": L, "pos": pos, "pair": pi, "fold": 0 if pi < half else 1, "m": m})
        # pass 1: window search on fold 0
        win_nll = {k: {s: [] for s in range(0, n_layers - k + 1, args.profile_step)} for k in ks}
        for it in [x for x in items if x["fold"] == 0]:
            m = it["m"]
            ctx = m["ctx_ids"]
            q_b, ans = enc_b(m["question"] + turn_end(dst_think)), enc_b(gold_answer(m["episode"]))
            a_cache, hidden = prefill_with_hidden(model_a, ctx, device)
            a_layers = export_cache(a_cache, device=device)
            del a_cache
            for k in ks:
                for s in win_nll[k]:
                    c = build_cache(a_layers, hidden, src_cfg, dst_cfg, model_b, device, start=s, k=k)
                    win_nll[k][s].append(answer_nll(model_b, c, q_b, ans, device))
                    del c
            del a_layers, hidden
            free()
        windows = {k: min(v, key=lambda s: statistics.mean(v[s])) for k, v in win_nll.items()}
        print("windows", windows, flush=True)
        # pass 2: strategy comparison on fold 1
        nll = {c: [] for c in ("T1", "K1", *STRATEGIES)}
        for it in [x for x in items if x["fold"] == 1]:
            m = it["m"]
            ctx = m["ctx_ids"]
            q_b, ans = enc_b(m["question"] + turn_end(dst_think)), enc_b(gold_answer(m["episode"]))
            a_cache, hidden = prefill_with_hidden(model_a, ctx, device)
            a_layers = export_cache(a_cache, device=device)
            del a_cache
            nll["T1"].append(answer_nll(model_b, prefill(model_b, ctx, device)[0], q_b, ans, device))
            for name in ("K1", *STRATEGIES):
                c = strategy_cache(name, a_layers, hidden, ctx, src_cfg, dst_cfg, model_b, device, r, n_layers, windows)
                nll[name].append(answer_nll(model_b, c, q_b, ans, device))
                del c
            del a_layers, hidden
            free()
        means = {c: statistics.mean(v) for c, v in nll.items()}
        report = {"stage": "ada-profile", "src": args.src, "dst": args.dst, "split": "train", "seed": args.profile_seed,
                  "budget_tokens": r, "n_layers": n_layers, "ks": ks, "windows": {str(k): s for k, s in windows.items()},
                  "window_nll": {str(k): {str(s): statistics.mean(v) for s, v in d.items()} for k, d in win_nll.items()},
                  "fold_sizes": [sum(x["fold"] == 0 for x in items), sum(x["fold"] == 1 for x in items)],
                  "strategy_nll": means,
                  "choice2": min(("POS", "LAYER"), key=means.get),
                  "choice3": min(STRATEGIES, key=means.get)}
        path = args.out / ("ada_profile.json" if not args.smoke else "ada_profile_smoke.json")
        path.write_text(json.dumps(report, indent=2))
        print(json.dumps({k: report[k] for k in ("strategy_nll", "choice2", "choice3", "windows")}))
        print(f"wrote {path}")
        return

    # ---------------------------------------------------------------- eval
    from run_kv_handoff_ext import d1_items, quality_items

    prof = json.loads(Path(args.profile_json).read_text())
    if prof["src"] != args.src or prof["dst"] != args.dst or prof["budget_tokens"] != r:
        raise SystemExit("profile does not match this pair / budget")
    windows = {int(k): s for k, s in prof["windows"].items()}
    conditions = ["T1", "K1", "POS", "LAYER", "MIX", "A_self"]
    if args.task == "d1":
        items = d1_items(tok_dst, [int(x) for x in args.lengths.split(",")], args.pairs, args.seed, args.split)
    else:
        items = quality_items(tok_dst, "validation", [int(x) for x in args.lengths.split(",")], ["early", "late"],
                              args.pairs, args.seed, args.max_tokens)
    path = args.out / (f"ada_eval_report{args.tag}.json" if not args.smoke else "ada_eval_smoke.json")
    report = {"stage": "ada-eval", "task": args.task, "src": args.src, "dst": args.dst, "seed": args.seed,
              "split": args.split if args.task == "d1" else "validation", "pairs": args.pairs, "budget_tokens": r,
              "windows": prof["windows"], "choice2": prof["choice2"], "choice3": prof["choice3"],
              "conditions": conditions, "rows": [], "summary": {}}
    if device.type == "cuda":
        report["device"] = torch.cuda.get_device_name(0)

    def dump(status):
        report["status"] = status
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2))
        tmp.replace(path)

    done = set()
    if path.exists():
        prev = json.loads(path.read_text())
        if (prev.get("conditions") == conditions and prev.get("seed") == args.seed and prev.get("task") == args.task
                and prev.get("windows") == report["windows"]):
            report["rows"] = prev["rows"]
            done = {(row["cell"], row["pair"], row["member"]) for row in prev["rows"]}
            print(f"resuming with {len(done)} finished items", flush=True)

    window = min(sgeo.max_position_embeddings, dgeo.max_position_embeddings)
    for it in items:
        key = (it["cell"], it["pair"], it["member"])
        if key in done:
            continue
        ctx = it["ctx_ids"]
        if len(ctx) + 600 > window:
            raise SystemExit(f"context {len(ctx)} too long for this pair")
        q_b = enc_b(it["question"] + turn_end(dst_think))
        q_a = tok_src.encode(it["question"] + turn_end(src_think), add_special_tokens=False)
        a_cache, hidden = prefill_with_hidden(model_a, ctx, device)
        a_layers = export_cache(a_cache, device=device)
        del a_cache
        free()
        res = {}
        for name in conditions:
            def run():
                if name == "T1":
                    return generate(model_b, prefill(model_b, ctx, device)[0], q_b, device, args.answer_tokens)
                if name == "A_self":
                    return generate(model_a, import_cache([(k.clone(), v.clone()) for k, v in a_layers]), q_a,
                                    device, args.answer_tokens)
                c = strategy_cache(name, a_layers, hidden, ctx, src_cfg, dst_cfg, model_b, device, r, n_layers, windows)
                return generate(model_b, c, q_b, device, args.answer_tokens)
            toks, t = timed(run, device)
            text = tok_dst.decode(toks)
            choice = parse_3a_response(text)
            res[name] = {"choice": choice, "correct": choice == it["gold"], "seconds": t, "text": text,
                         "follows_partner": it["partner_gold"] is not None and choice == it["partner_gold"]}
            free()
        del a_layers, hidden
        free()
        row = {k: v for k, v in it.items() if k not in ("ctx_ids", "question")}
        row.update({"ctx_tokens": len(ctx), "k_layer": nearest_k(matched_k(n_layers, r, len(ctx)), windows),
                    "k_mix": nearest_k(half_k(n_layers, r, len(ctx)), windows), "results": res})
        report["rows"].append(row)
        if len(report["rows"]) % 4 == 0:
            dump(f"partial: {len(report['rows'])} items")
    for cell in sorted({row["cell"] for row in report["rows"]}):
        rows = [x for x in report["rows"] if x["cell"] == cell]
        report["summary"][cell] = {c: sum(x["results"][c]["correct"] for x in rows) / len(rows) for c in conditions}
    dump("complete")
    print(json.dumps(report["summary"], indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
