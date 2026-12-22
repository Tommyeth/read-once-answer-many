#!/usr/bin/env python3
"""Direction QW (docs/QW_PREREG.md): two questions on one set of sessions, receiver Qwen3-4B only.

  QW1  re-check of B'': is POS non-inferior to CLASS for the re-rotated receiver class (Qwen3-4B)?
  QW2  question-located recompute window: instead of recomputing the most recent r tokens (POS), recompute
       the r-token window that the question attends to most in the sender's cache (WIN). Same budget.

Sessions are built exactly as in run_kv_handoff_bdprime.py (D1 test clusters, about 30K tokens, 8 clusters,
even sessions member a, odd sessions member b, receivers ask about clusters 0, 1, 3, 4, 6, 7), but all six
receivers are Qwen3-4B. The sender (Qwen3-4B-Instruct-2507) reads the context once. Every receiver turn is
prefilled with the B'' answer prefix after the empty think block.

Modes (per question; accuracy is the outcome, wall times are recorded):
  CLASS     Qwen3-4B prefills the context itself once; the 6 questions reuse it
  K1        the sender cache re-rotated (no recompute), reused by the 6 questions
  POS       re-rotated sender cache for tokens [0, n - r), Qwen3-4B recomputes [n - r, n); reused
  WIN       per question: window start s from the estimator; re-rotated [0, s), recomputed [s, s + r) by
            Qwen3-4B on top of it, re-rotated [s + r, n). With s = n - r this is exactly POS.
  WIN_GOLD  per question: the window centred on the asked cluster's token span (upper bound for WIN)

Estimator (no answers used): the sender runs the question tokens on top of its own cache; for every layer the
attention probability from the question tokens to each context token is averaged over heads and question
tokens. Tokens 0-3 (attention sink) are zeroed and each layer row renormalised. Variant "raw" uses this
directly; variant "contrast" subtracts the mean over the session's 6 questions (they share the context).
The score of a window is its summed mass; candidate starts are 0, 256, 512, ... and n - r.

Stage `profile` (train templates, never the evaluation items) picks the variant and the 8 layers with the
highest hit rate (window covers at least half of the asked cluster's span); ties go to the lower layer index.
It also checks on its first sessions that WIN with s = n - r reproduces POS (same generated tokens for every
question; identical KV and the largest KV difference are recorded).
Stage `eval` reads that profile and runs the five modes.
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
from run_kv_handoff_bdprime import N_RECEIVERS, PREFIX, build_session, member_for  # noqa: E402
from run_kv_handoff_d1 import CLUSTER_NAMES, SYSTEM, free, generate, log_block, prefill, question, timed  # noqa: E402
from run_kv_handoff_d1r import turn_end, uses_thinking_template  # noqa: E402
from run_kv_handoff_ds import build_cache  # noqa: E402

SENDER = "Qwen/Qwen3-4B-Instruct-2507"
RECV = "Qwen/Qwen3-4B"
MODES = ("CLASS", "K1", "POS", "WIN", "WIN_GOLD")
VARIANTS = ("raw", "contrast")
N_LAYERS_SEL = 8
STRIDE = 256
SINK = 4


# ----------------------------------------------------------------------------- sessions
def session_spans(tokenizer, length, seed, split, member):
    """build_session() plus the token span [start, end) of every cluster block (asserted identical ids)."""
    ids, clusters = build_session(tokenizer, length, seed, split, member)
    rng = random.Random(seed)
    names = rng.sample(CLUSTER_NAMES, 24)
    tickets = [f"OPS-{rng.randrange(10000, 99999)}" for _ in names]
    head = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nShift logs collected this session:\n\n"
    pos = len(tokenizer.encode(head, add_special_tokens=False))
    for i, cl in enumerate(clusters):
        assert cl["name"] == names[i] and cl["ticket"] == tickets[i]
        n = len(tokenizer.encode(log_block(cl["episode"], names[i], tickets[i]), add_special_tokens=False))
        cl["span"] = (pos, pos + n)
        pos += n
    assert pos == len(ids)
    return ids, clusters


def receivers_for(n_clusters):
    picks = [round(i * (n_clusters - 1) / (N_RECEIVERS - 1)) for i in range(N_RECEIVERS)]
    return [{"cluster": c, "rel_position": c / (n_clusters - 1)} for c in picks]


# ----------------------------------------------------------------------------- estimator
def question_attention(model, a_layers, q_ids, device):
    """Run q_ids through `model` on top of the cache a_layers (manual forward, same maths as the HF layer).

    Returns (att, h): att [n_layers, n_ctx] = attention probability from the question tokens to every context
    token, averaged over heads and question tokens; h = final hidden states of the question tokens."""
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    n = a_layers[0][0].shape[2]
    t = len(q_ids)
    pos = torch.arange(n, n + t, device=device)
    causal = torch.ones(t, t, dtype=torch.bool, device=device).tril()
    att = []
    with torch.no_grad():
        h = model.model.embed_tokens(torch.tensor([q_ids], device=device))
        cos, sin = model.model.rotary_emb(h, pos[None])
        for li, layer in enumerate(model.model.layers):
            a = layer.self_attn
            hd = a.head_dim
            x = layer.input_layernorm(h)
            q = a.q_norm(a.q_proj(x).view(1, t, -1, hd)).transpose(1, 2)
            k = a.k_norm(a.k_proj(x).view(1, t, -1, hd)).transpose(1, 2)
            v = a.v_proj(x).view(1, t, -1, hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            K0, V0 = a_layers[li]
            nh, nkv = q.shape[1], K0.shape[1]
            qg = q.float().view(1, nkv, nh // nkv, t, hd)
            s_ctx = torch.einsum("bkgtd,bknd->bkgtn", qg, K0.float()) * a.scaling
            s_q = (torch.einsum("bkgtd,bksd->bkgts", qg, k.float()) * a.scaling).masked_fill(~causal, float("-inf"))
            p = torch.softmax(torch.cat([s_ctx, s_q], -1), -1)
            att.append(p[..., :n].mean((0, 1, 2, 3)))
            o = torch.einsum("bkgts,bksd->bkgtd", p, torch.cat([V0, v], 2).float()).reshape(1, nh, t, hd)
            h = h + a.o_proj(o.transpose(1, 2).reshape(1, t, -1).to(h.dtype))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            del s_ctx, s_q, p, o
    return torch.stack(att), h


def normalise(att):
    att = att.clone()
    att[..., :SINK] = 0
    return att / att.sum(-1, keepdim=True).clamp_min(1e-12)


def variant_scores(atts, variant):
    """atts: [n_q, n_layers, n] normalised; returns per-question per-layer scores."""
    if variant == "raw":
        return atts
    return atts - atts.mean(0, keepdim=True)


def starts_for(n, r):
    if n <= r:
        return [0]
    s = list(range(0, n - r + 1, STRIDE))
    if s[-1] != n - r:
        s.append(n - r)
    return s


def best_start(score, r, starts):
    cs = torch.cat([score.new_zeros(1), score.cumsum(0)])
    n = score.shape[0]
    mass = torch.stack([cs[min(s + r, n)] - cs[s] for s in starts])
    return starts[int(mass.argmax())]


def gold_start(span, n, r):
    mid = (span[0] + span[1]) // 2
    return max(0, min(n - r, mid - r // 2))


def covers(s, r, span):
    lo, hi = max(s, span[0]), min(s + r, span[1])
    return max(0, hi - lo) >= 0.5 * (span[1] - span[0])


# ----------------------------------------------------------------------------- caches
def pos_layers(a_layers, ctx, src_cfg, dst_cfg, model, device, r):
    split = max(1, len(ctx) - r)
    c = build_cache(a_layers, None, src_cfg, dst_cfg, model, device, n_tokens=split)
    c, _ = prefill(model, ctx[split:], device, c)
    return export_cache(c, device=device)


def win_layers(moved, ctx, s, model, device, r):
    """moved = full re-rotated sender cache. Recompute [s, s + r) on top of moved[:s]; keep moved[s + r:]."""
    n = len(ctx)
    e = min(n, s + r)
    c = import_cache([(k[:, :, :s].contiguous(), v[:, :, :s].contiguous()) for k, v in moved]) if s > 0 else None
    c, _ = prefill(model, ctx[s:e], device, c)
    mid = export_cache(c, device=device)
    del c
    if e == n:
        return mid
    return [(torch.cat([mk, k[:, :, e:]], 2), torch.cat([mv, v[:, :, e:]], 2)) for (mk, mv), (k, v) in zip(mid, moved)]


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["profile", "eval"], required=True)
    p.add_argument("--length", type=int, default=32768)
    p.add_argument("--session-start", type=int, default=0)
    p.add_argument("--sessions", type=int, default=150)
    p.add_argument("--seed", type=int, default=20761201)
    p.add_argument("--split", default="test")
    p.add_argument("--profile-sessions", type=int, default=40)
    p.add_argument("--profile-seed", type=int, default=20761901)
    p.add_argument("--profile-check", type=int, default=2, help="profile sessions with the WIN(s=n-r) == POS check")
    p.add_argument("--profile-json", type=Path)
    p.add_argument("--budget-tokens", type=int, default=4096)
    p.add_argument("--answer-tokens", type=int, default=48)
    p.add_argument("--out", type=Path, default=ROOT / "runs/kv-handoff/qw")
    p.add_argument("--tag", default="")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    r = args.budget_tokens
    tok_s, tok = AutoTokenizer.from_pretrained(SENDER), AutoTokenizer.from_pretrained(RECV)
    s_think, r_think = uses_thinking_template(tok_s), uses_thinking_template(tok)
    if args.smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        def cfg(theta):
            return Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=10,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                               max_position_embeddings=40960,
                               rope_parameters={"rope_theta": theta, "rope_type": "default"})
        cfg_s, cfg_r = cfg(5e6), cfg(1e6)
        torch.manual_seed(0)
        model_s = Qwen3ForCausalLM(cfg_s).eval()
        torch.manual_seed(1)
        model_r = Qwen3ForCausalLM(cfg_r).eval()
        args.sessions, args.profile_sessions, args.answer_tokens, r = 2, 2, 4, 2048
    else:
        cfg_s, cfg_r = AutoConfig.from_pretrained(SENDER), AutoConfig.from_pretrained(RECV)
        model_s = AutoModelForCausalLM.from_pretrained(SENDER, dtype=dtype, attn_implementation="sdpa").to(device).eval()
        model_r = AutoModelForCausalLM.from_pretrained(RECV, dtype=dtype, attn_implementation="sdpa").to(device).eval()
    check_compatible(cfg_s, cfg_r)
    n_layers = cfg_s.num_hidden_layers
    args.out.mkdir(parents=True, exist_ok=True)

    def write(path, obj):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, indent=2))
        tmp.replace(path)

    def load_session(seed, split, s):
        ctx, clusters = session_spans(tok, args.length, seed, split, member_for(s))
        if len(clusters) < N_RECEIVERS:
            raise SystemExit(f"session {s} has {len(clusters)} clusters, need {N_RECEIVERS}")
        recv = receivers_for(len(clusters))
        for rc in recv:
            cl = clusters[rc["cluster"]]
            rc["gold"], rc["span"] = cl["episode"].gold_letter, list(cl["span"])
            text = question(cl["episode"], cl["name"], cl["ticket"])
            rc["q_recv"] = tok.encode(text + turn_end(r_think) + PREFIX, add_special_tokens=False)
            rc["q_send"] = tok_s.encode(text + turn_end(s_think), add_special_tokens=False)
        return ctx, recv

    def attentions(a_layers, recv):
        return torch.stack([normalise(question_attention(model_s, a_layers, rc["q_send"], device)[0]) for rc in recv])

    def answer(layers, q):
        return generate(model_r, import_cache(layers), q, device, args.answer_tokens)

    # ------------------------------------------------------------ profile (train templates)
    if args.stage == "profile":
        path = args.out / (f"qw_profile{args.tag}.json" if not args.smoke else "qw_profile_smoke.json")
        hits = {v: [[] for _ in range(n_layers)] for v in VARIANTS}
        store, checks, meta = [], [], []
        for s in range(args.profile_sessions):
            ctx, recv = load_session(args.profile_seed + s, "train", s)
            n = len(ctx)
            a_layers = export_cache(prefill(model_s, ctx, device)[0], device=device)
            atts = attentions(a_layers, recv)
            starts = starts_for(n, r)
            for v in VARIANTS:
                sc = variant_scores(atts, v)
                for qi, rc in enumerate(recv):
                    for li in range(n_layers):
                        hits[v][li].append(covers(best_start(sc[qi, li], r, starts), r, rc["span"]))
            store.append((atts.cpu(), [rc["span"] for rc in recv], n))
            meta.append({"session": s, "ctx_tokens": n, "spans": [rc["span"] for rc in recv]})
            if s < args.profile_check:
                pos_c = pos_layers(a_layers, ctx, cfg_s, cfg_r, model_r, device, r)
                moved = handoff(a_layers, cfg_s, cfg_r, rerotate=True)
                win_c = win_layers(moved, ctx, max(0, n - r), model_r, device, r)
                same_kv = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(pos_c, win_c))
                kv_diff = max(float((a[i].float() - b[i].float()).abs().max()) for a, b in zip(pos_c, win_c) for i in (0, 1))
                for rc in recv:
                    tp, tw = answer(pos_c, rc["q_recv"]), answer(win_c, rc["q_recv"])
                    text = PREFIX + tok.decode(tp)
                    checks.append({"session": s, "same_kv": same_kv, "kv_max_abs_diff": kv_diff, "same_text": tp == tw,
                                   "parsed": parse_3a_response(text) is not None, "text": text})
                del pos_c, moved, win_c
            del a_layers
            free()
            print(json.dumps({"profile_session": s, "ctx": n}), flush=True)
        rates = {v: [sum(h) / len(h) for h in hits[v]] for v in VARIANTS}
        sel = {}
        for v in VARIANTS:
            layers = sorted(range(n_layers), key=lambda li: (-rates[v][li], li))[:N_LAYERS_SEL]
            hit = []
            for atts, spans, n in store:
                sc = variant_scores(atts, v)[:, sorted(layers)].sum(1)
                hit += [covers(best_start(sc[qi], r, starts_for(n, r)), r, spans[qi]) for qi in range(len(spans))]
            sel[v] = {"layers": sorted(layers), "combined_hit_rate": sum(hit) / len(hit)}
        best = max(VARIANTS, key=lambda v: (sel[v]["combined_hit_rate"], v == "raw"))
        report = {"stage": "qw-profile", "sender": SENDER, "receiver": RECV, "split": "train", "seed": args.profile_seed,
                  "sessions": args.profile_sessions, "budget_tokens": r, "stride": STRIDE, "sink": SINK,
                  "layer_hit_rates": rates, "selection": sel, "variant": best, "layers": sel[best]["layers"],
                  "checks": checks, "check_ok": all(c["same_text"] for c in checks),
                  "parse_rate": sum(c["parsed"] for c in checks) / max(1, len(checks)), "sessions_meta": meta,
                  "status": "complete"}
        if device.type == "cuda":
            report["device"] = torch.cuda.get_device_name(0)
        write(path, report)
        print(json.dumps({k: report[k] for k in ("variant", "layers", "selection", "check_ok", "parse_rate")}))
        return

    # ------------------------------------------------------------ eval
    prof = json.loads(Path(args.profile_json).read_text())
    if prof.get("status") != "complete" or not prof.get("check_ok") or prof.get("parse_rate", 0) < 0.95:
        raise SystemExit("profile gate failed: incomplete, WIN(s=n-r) != POS, or parse rate < 0.95")
    variant, sel_layers = prof["variant"], prof["layers"]
    path = args.out / (f"qw_report{args.tag}.json" if not args.smoke else "qw_smoke.json")
    report = {"stage": "qw", "answer_prefix": PREFIX, "sender": SENDER, "receiver": RECV, "modes": list(MODES),
              "length": args.length, "seed": args.seed, "split": args.split, "budget_tokens": r,
              "estimator": {"variant": variant, "layers": sel_layers, "stride": STRIDE, "sink": SINK},
              "session_start": args.session_start, "sessions": args.sessions, "rows": []}
    if device.type == "cuda":
        report["device"] = torch.cuda.get_device_name(0)

    def dump(status):
        report["status"] = status
        write(path, report)

    done = set()
    if path.exists():
        prev = json.loads(path.read_text())
        if all(prev.get(k) == report[k] for k in ("seed", "length", "split", "budget_tokens", "session_start", "modes",
                                                  "estimator")):
            report["rows"] = prev["rows"]
            done = {row["session"] for row in prev["rows"]}
            print(f"resuming with {len(done)} finished sessions", flush=True)

    for m in (model_s, model_r):  # warm-up, not recorded
        generate(m, prefill(m, tok.encode("warm up " * 64), device)[0], tok.encode(" ok"), device, 4)
    free()

    for s in range(args.session_start, args.session_start + args.sessions):
        if s in done:
            continue
        ctx, recv = load_session(args.seed + s, args.split, s)
        n = len(ctx)
        golds = [rc["gold"] for rc in recv]
        a_layers, t_a = timed(lambda: export_cache(prefill(model_s, ctx, device)[0], device=device), device)
        free()

        def estimate():
            sc = variant_scores(attentions(a_layers, recv), variant)[:, sel_layers].sum(1)
            return [best_start(sc[qi], r, starts_for(n, r)) for qi in range(len(recv))]

        win_starts, t_est = timed(estimate, device)
        gold_starts = [gold_start(rc["span"], n, r) for rc in recv]

        def shared(build):
            layers = build()
            return [answer(layers, rc["q_recv"]) for rc in recv]

        def per_question(starts):
            moved = handoff(a_layers, cfg_s, cfg_r, rerotate=True)
            out = []
            for rc, st in zip(recv, starts):
                out.append(answer(win_layers(moved, ctx, st, model_r, device, r), rc["q_recv"]))
                free()
            return out

        runs = {
            "CLASS": lambda: shared(lambda: export_cache(prefill(model_r, ctx, device)[0], device=device)),
            "K1": lambda: shared(lambda: handoff(a_layers, cfg_s, cfg_r, rerotate=True)),
            "POS": lambda: shared(lambda: pos_layers(a_layers, ctx, cfg_s, cfg_r, model_r, device, r)),
            "WIN": lambda: per_question(win_starts),
            "WIN_GOLD": lambda: per_question(gold_starts),
        }
        order = list(MODES)
        random.Random(args.seed + s).shuffle(order)
        row = {"session": s, "member": member_for(s), "ctx_tokens": n, "src_prefill_seconds": t_a,
               "estimator_seconds": t_est, "order": order,
               "receivers": [{"cluster": rc["cluster"], "class": RECV, "rel_position": rc["rel_position"],
                              "gold": rc["gold"], "span": rc["span"], "win_start": ws, "gold_start": gs,
                              "win_is_pos": ws == max(0, n - r), "win_hit": covers(ws, r, rc["span"])}
                             for rc, ws, gs in zip(recv, win_starts, gold_starts)],
               "modes": {}}
        for mode in order:
            answers, t = timed(runs[mode], device)
            free()
            texts = [PREFIX + tok.decode(a) for a in answers]
            choices = [parse_3a_response(x) for x in texts]
            row["modes"][mode] = {"seconds": t, "choices": choices, "correct": [c == g for c, g in zip(choices, golds)],
                                  "texts": texts}
        del a_layers
        free()
        report["rows"].append(row)
        dump(f"partial: {len(report['rows'])} sessions")
        print(json.dumps({"session": s, **{m: round(row["modes"][m]["seconds"], 2) for m in MODES},
                          "hits": sum(x["win_hit"] for x in row["receivers"])}), flush=True)
    report["rows"].sort(key=lambda x: x["session"])
    dump("complete")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
