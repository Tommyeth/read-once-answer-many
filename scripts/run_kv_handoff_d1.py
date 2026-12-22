#!/usr/bin/env python3
"""Stage H1 (D1 part) of docs/KV_ADVANTAGE_EXPERIMENT.md: long-range QA after a KV handoff.

A long "session" context is built from several 3A cluster shift logs (validation templates).
After the context, a question asks for the final production values of two coordinates in ONE
named cluster, placed early or late in the session. Counterfactual pairs share every log except
the target cluster's, and the two members have different gold answers.

Conditions (all see the identical question suffix; context token ids are identical where used):
  T1         B prefills the full context itself
  K1         A's context cache, RoPE re-rotated, handed to B
  K0         A's context cache handed to B unchanged
  K4         the counterfactual partner's re-rotated cache (should follow the partner's gold)
  A_self     A answers on its own cache (A's window still fits; reference only)
  T2_sum     A writes a blind handoff summary (<= --summary-tokens), B reads summary + question
  T3_sum_rec summary + the last --recent tokens of raw context
  T5_trunc   B reads only the last --recent tokens of raw context
  none       B gets the question only

Per condition we record the parsed choice, correctness, and time-to-answer measured from the
handoff (A's context prefill is a sunk cost and excluded; A's summary generation is included
for T2/T3).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from latentbridge.benchmarks.narrative_3a import ATTR_NAMES, LABELS_3A, make_narrative_3a_split, parse_3a_response  # noqa: E402
from latentbridge.kv_handoff import check_compatible, export_cache, handoff, import_cache  # noqa: E402

SYSTEM = ("You are an SRE agent. During this session the user pasted production shift logs from several "
          "independent clusters. Service names repeat across clusters, so always use the named cluster's own log.")
CONDITIONS = ("T1", "K1", "K0", "K4", "A_self", "T2_sum", "T3_sum_rec", "T5_trunc", "none")
EOS = {151645, 151643}
CLUSTER_NAMES = [f"{a}-{b}" for a in ("north", "south", "east", "west", "core", "edge", "lab", "prod")
                 for b in ("alpha", "bravo", "cedar", "delta", "ember", "fjord", "garnet", "harbor")]


def log_block(ep, name, ticket):
    roster = ", ".join(f"{s} (managed by {o})" for s, o in zip(ep.services, ep.owners))
    return f"##### Cluster {name} | ticket {ticket} #####\nService Roster: {roster}\n\nShift Log:\n{ep.narrative_text}\n\n"


def question(ep, name, ticket):
    cells = [f"  ({i + 1}) `{ep.services[s]}` -> `{ATTR_NAMES[a]}`" for i, (s, a) in enumerate(ep.queried_cells)]
    cands = [f"  {k}: [{', '.join(ep.candidate_tuples[k])}]" for k in LABELS_3A]
    return (
        f"\n---\nYou are taking over this session. Question about cluster {name} (ticket {ticket}) only.\n"
        "Determine the exact final PRODUCTION values in that cluster's log (Window 2 Live Production Cutovers; "
        "ignore Window 1 boot values and Window 3 sandbox drills) for:\n" + "\n".join(cells)
        + "\n\nCandidate profiles (matching [coord 1, coord 2]):\n" + "\n".join(cands)
        + '\n\nOutput ONLY valid JSON in this exact format: {"values":["v1","v2"],"choice":"X"} where X is A, B, C, or D.'
    )


SUMMARY_REQUEST = (
    "\n---\nYour context window is full and a successor agent will take over. Write a compact handoff summary "
    "of everything the successor may need. You do not know what they will be asked. Prioritize, for every "
    "cluster, the final authoritative production value of each service attribute."
)


def turn_end(for_a):
    # Qwen3-4B (A) is a hybrid thinking model; an empty think block selects non-thinking mode.
    return "<|im_end|>\n<|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if for_a else "")


def build_documents(tokenizer, length, pairs, seed, position, split="validation"):
    """Return counterfactual document pairs whose context is <= length tokens.

    `split` selects the 3A template bank; the default keeps the documents of earlier runs unchanged.
    """
    rng = random.Random(seed)
    targets = make_narrative_3a_split(pairs, seed, split)
    filler_pool = make_narrative_3a_split(64, seed + 99991, split)
    head = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nShift logs collected this session:\n\n"
    head_ids = tokenizer.encode(head, add_special_tokens=False)
    docs = []
    for p in range(pairs):
        a, b = targets[2 * p], targets[2 * p + 1]
        assert a.pair_id == b.pair_id and a.gold_letter != b.gold_letter
        names = rng.sample(CLUSTER_NAMES, 24)
        tickets = [f"OPS-{rng.randrange(10000, 99999)}" for _ in names]
        fillers = rng.sample(filler_pool, 20)
        # Greedily add filler logs while the longer member still fits.
        blocks_a, blocks_b, n_fill = None, None, 0
        target_len = max(len(tokenizer.encode(log_block(x, names[0], tickets[0]), add_special_tokens=False)) for x in (a, b))
        budget = length - len(head_ids) - target_len
        filler_blocks, used = [], 0
        for i, f in enumerate(fillers):
            blk = log_block(f, names[i + 1], tickets[i + 1])
            n = len(tokenizer.encode(blk, add_special_tokens=False))
            if used + n > budget:
                break
            filler_blocks.append(blk)
            used += n
        if len(filler_blocks) < 2:
            raise SystemExit(f"length {length} too short for at least 2 filler logs")
        insert_at = 0 if position == "early" else len(filler_blocks)
        members = []
        for ep in (a, b):
            blocks = list(filler_blocks)
            blocks.insert(insert_at, log_block(ep, names[0], tickets[0]))
            ctx_ids = head_ids + tokenizer.encode("".join(blocks), add_special_tokens=False)
            members.append({
                "episode": ep, "ctx_ids": ctx_ids,
                "question": question(ep, names[0], tickets[0]),
                "target_index": insert_at, "n_logs": len(blocks),
            })
        docs.append(members)
    return docs, head_ids


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def prefill(model, ids, device, cache=None):
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids], device=device), past_key_values=cache, use_cache=True)
    return out.past_key_values, out.logits[0, -1]


def generate(model, cache, suffix_ids, device, max_new):
    cache, logits = prefill(model, suffix_ids, device, cache)
    toks = []
    with torch.no_grad():
        for _ in range(max_new):
            t = int(logits.argmax())
            if t in EOS:
                break
            toks.append(t)
            out = model(input_ids=torch.tensor([[t]], device=device), past_key_values=cache, use_cache=True)
            cache, logits = out.past_key_values, out.logits[0, -1]
    return toks


def timed(fn, device):
    sync(device)
    t0 = time.perf_counter()
    out = fn()
    sync(device)
    return out, time.perf_counter() - t0


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="Qwen/Qwen3-4B")
    p.add_argument("--dst", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--lengths", default="12288,20480,32768,40000")
    p.add_argument("--positions", default="early,late")
    p.add_argument("--pairs", type=int, default=10)
    p.add_argument("--summary-tokens", type=int, default=1024)
    p.add_argument("--recent", type=int, default=4096)
    p.add_argument("--answer-tokens", type=int, default=48)
    p.add_argument("--seed", type=int, default=20261123)
    p.add_argument("--out", type=Path, default=ROOT / "runs/kv-handoff/d1")
    p.add_argument("--tag", default="")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    lengths = [int(x) for x in args.lengths.split(",")]
    positions = args.positions.split(",")
    tokenizer = AutoTokenizer.from_pretrained(args.dst)

    if args.smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        def cfg(theta):
            return Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                               max_position_embeddings=40960,
                               rope_parameters={"rope_theta": theta, "rope_type": "default"})
        src_cfg, dst_cfg = cfg(1e6), cfg(5e6)
        torch.manual_seed(0)
        model_a = Qwen3ForCausalLM(src_cfg).eval()
        torch.manual_seed(1)
        model_b = Qwen3ForCausalLM(dst_cfg).eval()
        lengths, args.pairs, args.summary_tokens, args.answer_tokens, args.recent = [12288], 1, 8, 4, 512
    else:
        src_cfg, dst_cfg = AutoConfig.from_pretrained(args.src), AutoConfig.from_pretrained(args.dst)
        model_a = AutoModelForCausalLM.from_pretrained(args.src, dtype=dtype, attn_implementation="sdpa").to(device).eval()
        model_b = AutoModelForCausalLM.from_pretrained(args.dst, dtype=dtype, attn_implementation="sdpa").to(device).eval()
    src_geo, _ = check_compatible(src_cfg, dst_cfg)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / (f"d1_report{args.tag}.json" if not args.smoke else "d1_smoke.json")
    report = {"stage": "H1-D1", "src": args.src, "dst": args.dst, "pairs": args.pairs,
              "summary_tokens": args.summary_tokens, "recent": args.recent, "rows": [], "summary": {}}
    if device.type == "cuda":
        report["device"] = torch.cuda.get_device_name(0)

    def dump(status):
        report["status"] = status
        path.write_text(json.dumps(report, indent=2))

    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)  # noqa: E731
    head_plain = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"

    for L in lengths:
        for pos in positions:
            docs, head_ids = build_documents(tokenizer, L, args.pairs, args.seed + L + (0 if pos == "early" else 7), pos)
            for pi, members in enumerate(docs):
                # A prefills both members' contexts once; caches kept on GPU as plain layers.
                layers = []
                for m in members:
                    if len(m["ctx_ids"]) + 600 > src_geo.max_position_embeddings:
                        raise SystemExit(f"context {len(m['ctx_ids'])} too long for A_self")
                    cache, _ = prefill(model_a, m["ctx_ids"], device)
                    layers.append(export_cache(cache, device=device))
                    del cache
                    free()
                for mi, m in enumerate(members):
                    ep, partner = m["episode"], members[1 - mi]["episode"]
                    q_b = enc(m["question"] + turn_end(False))
                    q_a = enc(m["question"] + turn_end(True))
                    res = {}

                    def record(name, toks, seconds, extra=None):
                        text = tokenizer.decode(toks)
                        choice = parse_3a_response(text)
                        res[name] = {"choice": choice, "correct": choice == ep.gold_letter,
                                     "follows_partner": choice == partner.gold_letter,
                                     "seconds": seconds, "text": text, **(extra or {})}

                    toks, t = timed(lambda: generate(model_b, prefill(model_b, m["ctx_ids"], device)[0], q_b, device,
                                                     args.answer_tokens), device)
                    record("T1", toks, t)
                    free()
                    for name, src_layers, rerot in (("K1", layers[mi], True), ("K0", layers[mi], False),
                                                    ("K4", layers[1 - mi], True)):
                        def run():
                            c = import_cache(handoff(src_layers, src_cfg, dst_cfg, rerotate=rerot))
                            return generate(model_b, c, q_b, device, args.answer_tokens)
                        toks, t = timed(run, device)
                        record(name, toks, t)
                        free()
                    toks, t = timed(lambda: generate(model_a, import_cache(handoff(layers[mi], src_cfg, src_cfg, rerotate=False)),
                                                     q_a, device, args.answer_tokens), device)
                    record("A_self", toks, t)
                    free()
                    # Blind compaction by A (does not see the question).
                    s_ids = enc(SUMMARY_REQUEST + turn_end(True))
                    summary, t_sum = timed(lambda: generate(model_a, import_cache(handoff(layers[mi], src_cfg, src_cfg, rerotate=False)),
                                                            s_ids, device, args.summary_tokens), device)
                    free()
                    summary_text = tokenizer.decode(summary)
                    sum_ids = enc(head_plain + "Handoff summary from the previous agent:\n\n" + summary_text + "\n")
                    toks, t = timed(lambda: generate(model_b, None, sum_ids + q_b, device, args.answer_tokens), device)
                    record("T2_sum", toks, t_sum + t, {"summary_tokens": len(summary)})
                    recent = m["ctx_ids"][-args.recent:]
                    rec_head = enc(head_plain + "Handoff summary from the previous agent:\n\n" + summary_text
                                   + "\n\nMost recent raw log excerpt (earlier logs truncated):\n")
                    toks, t = timed(lambda: generate(model_b, None, rec_head + recent + q_b, device, args.answer_tokens), device)
                    record("T3_sum_rec", toks, t_sum + t)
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
                        "gold": ep.gold_letter, "partner_gold": partner.gold_letter,
                        "summary_text": summary_text, "results": res,
                    })
                del layers
                free()
                dump(f"partial: L={L} {pos} pair={pi}")
            rows = [r for r in report["rows"] if r["length"] == L and r["position"] == pos]
            cell = {}
            for c in CONDITIONS:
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


if __name__ == "__main__":
    main()
