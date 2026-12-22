#!/usr/bin/env python3
"""Direction B'': one read, many receivers, with the B' answer-format fix (docs/B_DPRIME_PREREG.md).

Copied from run_kv_handoff_bprime.py (left unchanged). Differences from B':
  * every receiver's assistant turn is prefilled with the answer prefix {"values":[" (after the empty think
    block where the template has one), identically in all four modes; the prefix is prepended to the decoded
    text before parsing;
  * even sessions use member a of each counterfactual pair, odd sessions member b, so gold letters cover A-D.

A session context holds many D1 shift-log clusters (test templates). The sender (Qwen3-4B-Instruct-2507)
reads it once. N = 6 receivers, 3 of each receiver class (Qwen3-4B, Qwen3-4B-Thinking-2507, both answering
without thinking), each ask about a different cluster, spread from early to late in the context.

Modes (wall time until all 6 receivers have answered; the sender's own prefill is recorded separately):
  EACH   every receiver prefills the full context itself
  CLASS  each receiver class prefills the context once; its 3 receivers reuse that cache (prefix sharing)
  K1     each class re-rotates the sender cache once (no recompute); its receivers reuse it
  POS    each class re-rotates the sender cache for all but the last r tokens and recomputes the last r
         tokens itself (same construction as POS in run_kv_handoff_ada.py); its receivers reuse it
Mode order is shuffled per session (seeded). Greedy decoding, 48 answer tokens, unparseable = wrong.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from latentbridge.benchmarks.narrative_3a import make_narrative_3a_split, parse_3a_response  # noqa: E402
from latentbridge.kv_handoff import check_compatible, export_cache, handoff, import_cache  # noqa: E402
from run_kv_handoff_d1 import CLUSTER_NAMES, SYSTEM, free, generate, log_block, prefill, question, timed  # noqa: E402
from run_kv_handoff_d1r import turn_end, uses_thinking_template  # noqa: E402
from run_kv_handoff_ds import build_cache  # noqa: E402

SENDER = "Qwen/Qwen3-4B-Instruct-2507"
CLASSES = ("Qwen/Qwen3-4B", "Qwen/Qwen3-4B-Thinking-2507")
MODES = ("EACH", "CLASS", "K1", "POS")
N_RECEIVERS = 6
PREFIX = '{"values":["'


def member_for(session):
    return "a" if session % 2 == 0 else "b"


def build_session(tokenizer, length, seed, split, member="a"):
    """Context of as many D1 clusters as fit in `length` tokens; returns (ids, clusters)."""
    rng = random.Random(seed)
    pool = [ep for ep in make_narrative_3a_split(32, seed, split) if ep.member == member]
    names = rng.sample(CLUSTER_NAMES, 24)
    tickets = [f"OPS-{rng.randrange(10000, 99999)}" for _ in names]
    head = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nShift logs collected this session:\n\n"
    ids = tokenizer.encode(head, add_special_tokens=False)
    clusters = []
    for i, ep in enumerate(pool):
        blk = tokenizer.encode(log_block(ep, names[i], tickets[i]), add_special_tokens=False)
        if len(ids) + len(blk) > length:
            break
        ids += blk
        clusters.append({"episode": ep, "name": names[i], "ticket": tickets[i]})
    return ids, clusters


def receivers_for(session, n_clusters):
    """6 clusters spread early to late; classes alternate, and the alternation flips with session parity."""
    picks = [round(i * (n_clusters - 1) / (N_RECEIVERS - 1)) for i in range(N_RECEIVERS)]
    return [{"cluster": c, "class": CLASSES[(i + session) % 2], "rel_position": c / (n_clusters - 1)}
            for i, c in enumerate(picks)]


def pos_layers(a_layers, ctx, src_cfg, dst_cfg, model, device, r):
    split = max(1, len(ctx) - r)
    c = build_cache(a_layers, None, src_cfg, dst_cfg, model, device, n_tokens=split)
    c, _ = prefill(model, ctx[split:], device, c)
    return export_cache(c, device=device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int, default=32768)
    p.add_argument("--session-start", type=int, default=0)
    p.add_argument("--sessions", type=int, default=120)
    p.add_argument("--seed", type=int, default=20661201)
    p.add_argument("--split", default="test")
    p.add_argument("--budget-tokens", type=int, default=4096)
    p.add_argument("--answer-tokens", type=int, default=48)
    p.add_argument("--out", type=Path, default=ROOT / "runs/kv-handoff/bdprime")
    p.add_argument("--tag", default="")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    r = args.budget_tokens
    toks = {m: AutoTokenizer.from_pretrained(m) for m in (SENDER, *CLASSES)}
    think = {m: uses_thinking_template(t) for m, t in toks.items()}
    if args.smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        def cfg(theta):
            return Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                               max_position_embeddings=40960,
                               rope_parameters={"rope_theta": theta, "rope_type": "default"})
        cfgs = {SENDER: cfg(5e6), CLASSES[0]: cfg(1e6), CLASSES[1]: cfg(5e6)}
        models = {}
        for i, m in enumerate(cfgs):
            torch.manual_seed(i)
            models[m] = Qwen3ForCausalLM(cfgs[m]).eval()
        args.sessions, args.answer_tokens, r = 2, 4, 2048
    else:
        cfgs = {m: AutoConfig.from_pretrained(m) for m in (SENDER, *CLASSES)}
        models = {m: AutoModelForCausalLM.from_pretrained(m, dtype=dtype, attn_implementation="sdpa").to(device).eval()
                  for m in (SENDER, *CLASSES)}
    for c in CLASSES:
        check_compatible(cfgs[SENDER], cfgs[c])
    tok = toks[CLASSES[0]]

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / (f"bdprime_report{args.tag}.json" if not args.smoke else "bdprime_smoke.json")
    report = {"stage": "bdprime", "answer_prefix": PREFIX, "sender": SENDER, "classes": list(CLASSES), "modes": list(MODES),
              "length": args.length, "seed": args.seed, "split": args.split, "budget_tokens": r,
              "session_start": args.session_start, "sessions": args.sessions, "rows": []}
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
        if all(prev.get(k) == report[k] for k in ("seed", "length", "split", "budget_tokens", "session_start", "modes")):
            report["rows"] = prev["rows"]
            done = {row["session"] for row in prev["rows"]}
            print(f"resuming with {len(done)} finished sessions", flush=True)

    # Warm-up (not recorded): one short prefill + generate per model.
    for m, model in models.items():
        generate(model, prefill(model, tok.encode("warm up " * 64), device)[0], tok.encode(" ok"), device, 4)
    free()

    for s in range(args.session_start, args.session_start + args.sessions):
        if s in done:
            continue
        ctx, clusters = build_session(tok, args.length, args.seed + s, args.split, member_for(s))
        if len(clusters) < N_RECEIVERS:
            raise SystemExit(f"session {s} has {len(clusters)} clusters, need {N_RECEIVERS}")
        recv = receivers_for(s, len(clusters))
        qs = []
        for rc in recv:
            cl = clusters[rc["cluster"]]
            qs.append(toks[rc["class"]].encode(question(cl["episode"], cl["name"], cl["ticket"]) + turn_end(think[rc["class"]]) + PREFIX,
                                               add_special_tokens=False))
        golds = [clusters[rc["cluster"]]["episode"].gold_letter for rc in recv]
        a_layers, t_a = timed(lambda: export_cache(prefill(models[SENDER], ctx, device)[0], device=device), device)
        free()

        def answer_all(class_layers):
            return [generate(models[rc["class"]], import_cache(class_layers[rc["class"]]), q, device, args.answer_tokens)
                    for rc, q in zip(recv, qs)]

        def run_each():
            out = []
            for rc, q in zip(recv, qs):
                m = models[rc["class"]]
                out.append(generate(m, prefill(m, ctx, device)[0], q, device, args.answer_tokens))
            return out

        builders = {
            "CLASS": lambda c: export_cache(prefill(models[c], ctx, device)[0], device=device),
            "K1": lambda c: handoff(a_layers, cfgs[SENDER], cfgs[c], rerotate=True),
            "POS": lambda c: pos_layers(a_layers, ctx, cfgs[SENDER], cfgs[c], models[c], device, r),
        }
        order = list(MODES)
        random.Random(args.seed + s).shuffle(order)
        row = {"session": s, "member": member_for(s), "ctx_tokens": len(ctx), "n_clusters": len(clusters), "src_prefill_seconds": t_a,
               "order": order, "receivers": [{**rc, "gold": g} for rc, g in zip(recv, golds)], "modes": {}}
        for mode in order:
            if mode == "EACH":
                answers, t = timed(run_each, device)
            else:
                answers, t = timed(lambda: answer_all({c: builders[mode](c) for c in CLASSES}), device)
            free()
            texts = [PREFIX + tok.decode(a) for a in answers]
            choices = [parse_3a_response(x) for x in texts]
            row["modes"][mode] = {"seconds": t, "choices": choices, "correct": [c == g for c, g in zip(choices, golds)],
                                  "texts": texts}
        del a_layers
        free()
        report["rows"].append(row)
        dump(f"partial: {len(report['rows'])} sessions")
        print(json.dumps({"session": s, **{m: round(row["modes"][m]["seconds"], 2) for m in MODES}}), flush=True)
    report["rows"].sort(key=lambda x: x["session"])
    dump("complete")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
