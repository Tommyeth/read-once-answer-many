#!/usr/bin/env python3
"""Direction QX (docs/QX_PREREG.md): the question-located recompute window (WIN) on real text and on a second
model pair, against same-budget baselines from the literature.

Cells (pair x task):
  i2q3 / quality   sender Qwen3-4B-Instruct-2507 -> receivers Qwen3-4B (RoPE re-rotation); estimator = the QW
                   profile, reused unchanged (results/qw-1127/out_qw_profile/qw_profile.json)
  q25s7 / quality  sender Qwen2.5-7B -> receivers Qwen2.5-7B-Instruct (same RoPE base); estimator from this
                   script's profile stage (D1 train templates, the QW selection rule)
  q25s7 / d1       as above, D1 test templates (the QW session construction, new seeds)

Modes (r = 4096 recomputed-token budget for everything except CLASS/K1):
  CLASS  the receiver prefills the context itself once; the session's questions share it
  K1     re-rotated sender cache, shared
  POS    re-rotated [0, n - r), receiver recomputes [n - r, n); shared
  WIN    per question: receiver recomputes [s, s + r) located by the sender's question attention (oneread.py)
  LAYER  DroidSpeak-style: k = round(L r / n) contiguous layers recomputed over all tokens, window start from the
         pair's existing train-template profile (results/*/ada_profile.json, as in A'); shared
  DEV    CacheBlend-style: receiver's first 2 layers over all tokens, the r tokens with the largest layer-1 KV
         deviation recomputed through every layer (as in the EXT experiment); shared

QuALITY sessions (train split; never used for KV-handoff evaluation): articles packed in a seeded random order into
<= --max-tokens tokens; one question per article in the session, each QuALITY question used at most once.
Answers: empty think block (Qwen3-4B) and the answer prefix {"choice":" ; parse the first letter.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from latentbridge.benchmarks.narrative_3a import parse_3a_response  # noqa: E402
from latentbridge.kv_handoff import check_compatible, export_cache, handoff, import_cache  # noqa: E402
from latentbridge.oneread import (LocatorConfig, QueryWindowLocator, centred_start, covers,  # noqa: E402
                                  deviation_layers, greedy_decode, hybrid_layers, layer_window_layers,
                                  matched_layers, profile_locator, recent_start)
from run_kv_handoff_bdprime import PREFIX as D1_PREFIX  # noqa: E402
from run_kv_handoff_bdprime import member_for  # noqa: E402
from run_kv_handoff_d1 import EOS, free, prefill, question, timed  # noqa: E402
from run_kv_handoff_d1r import turn_end, uses_thinking_template  # noqa: E402
from run_kv_handoff_qw import receivers_for, session_spans  # noqa: E402

PAIRS = {"i2q3": ("Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-4B"),
         "q25s7": ("Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct")}
LAYER_PROFILES = {"i2q3": "results/kv-handoff/ada-1125/out_i2q3_prof/ada_profile.json",
                  "q25s7": "results/sim-1126/out_q25s7_prof/ada_profile.json"}
MODES = ("CLASS", "K1", "POS", "WIN", "LAYER", "DEV")
LETTERS = "ABCD"
Q_SYSTEM = ("You are a careful reader. The user pasted several independent documents. "
            "Answer questions about the named document only.")
Q_PREFIX = '{"choice":"'
Q_FILE = "data/train-00000-of-00001-0bffe0bf790d89eb.parquet"
N_LAYERS_SEL, STRIDE, SINK = 8, 256, 4


# ----------------------------------------------------------------------------- QuALITY sessions
def load_quality():
    import pandas as pd
    from huggingface_hub import hf_hub_download

    df = pd.read_parquet(hf_hub_download("emozilla/quality", Q_FILE, repo_type="dataset"))
    arts = sorted(df["article"].unique())
    qs = {}
    for a in arts:
        sub = df[df["article"] == a].reset_index(drop=True)
        rows = []
        for i in range(len(sub)):
            opts = sub.iloc[i]["options"]
            opts = list(opts) if not isinstance(opts, str) else list(ast.literal_eval(opts.replace("' '", "', '")))
            rows.append({"qi": i, "question": str(sub.iloc[i]["question"]), "options": [str(o) for o in opts],
                         "gold": LETTERS[int(sub.iloc[i]["answer"])], "hard": bool(sub.iloc[i]["hard"])})
        qs[a] = rows
    return arts, qs


def quality_question_text(k, q):
    return (f"\n---\nQuestion about Document {k} only: {q['question']}\n"
            + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(q["options"]))
            + '\n\nOutput ONLY valid JSON in this exact format: {"choice":"X"} where X is A, B, C, or D.')


def quality_sessions(tok, n_sessions, seed, max_tokens, data=None, margin=400):
    """Deterministic list of sessions [0, n_sessions). Each: ids, docs [(article_id, span)], questions.

    Session s shuffles the articles with Random(seed + s) and packs them greedily (skipping articles that do not
    fit or have no unused question) into max_tokens - margin tokens, at most 6 documents. Every article keeps a
    queue of its questions shuffled once with Random(seed); a document takes the next unused question."""
    arts, qs = data or load_quality()
    queues = {}
    rq = random.Random(seed)
    for a in arts:
        order = list(range(len(qs[a])))
        rq.shuffle(order)
        queues[a] = order
    head = f"<|im_start|>system\n{Q_SYSTEM}<|im_end|>\n<|im_start|>user\nDocuments collected this session:\n\n"
    head_ids = tok.encode(head, add_special_tokens=False)
    art_ids = {}
    out = []
    for s in range(n_sessions):
        rng = random.Random(seed + s)
        order = list(range(len(arts)))
        rng.shuffle(order)
        ids, docs, total = list(head_ids), [], len(head_ids)
        for ai in order:
            a = arts[ai]
            if not queues[a]:
                continue
            k = len(docs) + 1
            block = tok.encode(f"##### Document {k} #####\n", add_special_tokens=False)
            if a not in art_ids:
                art_ids[a] = tok.encode(a, add_special_tokens=False)
            tail = tok.encode("\n\n", add_special_tokens=False)
            need = len(block) + len(art_ids[a]) + len(tail)
            if total + need > max_tokens - margin:
                continue
            start = total + len(block)
            ids += block + art_ids[a] + tail
            total += need
            q = qs[a][queues[a].pop(0)]
            docs.append({"article_id": ai, "doc": k, "span": [start, start + len(art_ids[a])], **q})
            if len(docs) == 6:
                break
        out.append({"session": s, "ids": ids, "docs": docs})
    return out


def parse_choice(text):
    t = text.strip()
    return t[0] if t and t[0] in LETTERS else None


# ----------------------------------------------------------------------------- helpers
def hit(s, r, span):
    """Window [s, s + r) overlaps the asked span by at least half of min(span length, r)."""
    lo, hi = max(s, span[0]), min(s + r, span[1])
    return max(0, hi - lo) >= 0.5 * min(span[1] - span[0], r)


def sender_read(model, ids, device, keep_layer):
    """Sender prefill; returns (exported layers, residual entering layer `keep_layer`)."""
    grab = {}

    def hook(_mod, args, kwargs):
        grab["h"] = (args[0] if args else kwargs["hidden_states"]).detach().clone()

    # Only the residual entering layer `keep_layer` is kept (output_hidden_states would hold every layer).
    hd = model.model.layers[keep_layer].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids], device=device), use_cache=True, logits_to_keep=1)
    finally:
        hd.remove()
    layers = export_cache(out.past_key_values, device=device)
    del out
    return layers, grab["h"]


def own_read(model, ids, device):
    """The receiver's own prefill of the context (CLASS). Only the last position's logits are computed (they are
    not used: the question is prefilled on top of the cache); the cache is the same as with full logits, which
    would need about 8.5 GB more for 30K tokens with a 152K vocabulary (bundle v4)."""
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids], device=device), use_cache=True, logits_to_keep=1)
    layers = export_cache(out.past_key_values, device=device)
    del out
    return layers


def nearest_k(k, windows):
    return min(windows, key=lambda w: (abs(w - k), w))


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", choices=sorted(PAIRS), required=True)
    p.add_argument("--task", choices=["quality", "d1"], default="quality")
    p.add_argument("--stage", choices=["profile", "eval"], default="eval")
    p.add_argument("--session-start", type=int, default=0)
    p.add_argument("--sessions", type=int, default=100)
    p.add_argument("--seed", type=int, default=20811201)
    p.add_argument("--max-tokens", type=int, default=31500, help="QuALITY session length cap")
    p.add_argument("--length", type=int, default=32768, help="D1 session length")
    p.add_argument("--profile-sessions", type=int, default=40)
    p.add_argument("--profile-seed", type=int, default=20761901)
    p.add_argument("--profile-check", type=int, default=2)
    p.add_argument("--profile-json", type=Path, help="estimator profile (variant, layers)")
    p.add_argument("--layer-profile", type=Path, help="ada_profile.json with LAYER windows (default per pair)")
    p.add_argument("--budget-tokens", type=int, default=4096)
    p.add_argument("--answer-tokens", type=int, default=0, help="0: 8 for QuALITY, 48 for D1")
    p.add_argument("--out", type=Path, default=ROOT / "runs/kv-handoff/qx")
    p.add_argument("--tag", default="")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="", help="override the device (testing only, e.g. mps for a local GPU smoke)")
    a = p.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    src_name, dst_name = PAIRS[a.pair]
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() and not a.smoke else "cpu"))
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    r = a.budget_tokens
    tok_s, tok = AutoTokenizer.from_pretrained(src_name), AutoTokenizer.from_pretrained(dst_name)
    if a.smoke and len(tok_s) < 1000:  # incomplete local cache of the base tokenizer (smoke only)
        tok_s = tok
    probe = "Shift log, ticket OPS-12345.\n##### Document 2 #####\n<|im_end|>\n<|im_start|>assistant\n"
    if tok_s.encode(probe, add_special_tokens=False) != tok.encode(probe, add_special_tokens=False):
        raise SystemExit("sender and receiver tokenizers encode text differently; the shared context needs one encoding")
    s_think, r_think = uses_thinking_template(tok_s), uses_thinking_template(tok)
    answer_tokens = a.answer_tokens or (8 if a.task == "quality" and a.stage == "eval" else 48)  # profile is D1
    windows = {int(k): v for k, v in json.loads((a.layer_profile or ROOT / LAYER_PROFILES[a.pair]).read_text())
               ["windows"].items()}
    if a.smoke:
        from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

        def cfg(theta):
            kw = dict(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=10,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=40960,
                      rope_parameters={"rope_theta": theta, "rope_type": "default"})
            return Qwen3Config(head_dim=16, **kw) if a.pair == "i2q3" else Qwen2Config(**kw)
        Model = Qwen3ForCausalLM if a.pair == "i2q3" else Qwen2ForCausalLM
        cfg_s, cfg_r = cfg(5e6 if a.pair == "i2q3" else 1e6), cfg(1e6)
        torch.manual_seed(0)
        model_s = Model(cfg_s).eval().to(dev)
        torch.manual_seed(1)
        model_r = Model(cfg_r).eval().to(dev)
        a.sessions, a.profile_sessions, answer_tokens, r = 2, 2, 4, 2048
        a.max_tokens, a.length = 16000, 16384
        windows = {1: 3, 2: 2, 4: 4}
    else:
        cfg_s, cfg_r = AutoConfig.from_pretrained(src_name), AutoConfig.from_pretrained(dst_name)
        model_s = AutoModelForCausalLM.from_pretrained(src_name, dtype=dtype, attn_implementation="sdpa").to(dev).eval()
        model_r = AutoModelForCausalLM.from_pretrained(dst_name, dtype=dtype, attn_implementation="sdpa").to(dev).eval()
    check_compatible(cfg_s, cfg_r)
    n_layers = cfg_r.num_hidden_layers
    a.out.mkdir(parents=True, exist_ok=True)

    def write(path, obj):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, indent=2))
        tmp.replace(path)

    def d1_session(seed, split, s):
        ctx, clusters = session_spans(tok, a.length, seed, split, member_for(s))
        recv = receivers_for(len(clusters))
        for rc in recv:
            cl = clusters[rc["cluster"]]
            rc["gold"], rc["span"] = cl["episode"].gold_letter, list(cl["span"])
            text = question(cl["episode"], cl["name"], cl["ticket"])
            rc["q_recv"] = tok.encode(text + turn_end(r_think) + D1_PREFIX, add_special_tokens=False)
            rc["q_send"] = tok_s.encode(text + turn_end(s_think), add_special_tokens=False)
            rc["episode_id"] = f"{cl['episode'].pair_id}-{cl['episode'].member}"
        return ctx, recv

    def q_session(sess):
        recv = []
        for d in sess["docs"]:
            text = quality_question_text(d["doc"], d)
            recv.append({"article_id": d["article_id"], "doc": d["doc"], "qi": d["qi"], "hard": d["hard"],
                         "gold": d["gold"], "span": d["span"],
                         "q_recv": tok.encode(text + turn_end(r_think) + Q_PREFIX, add_special_tokens=False),
                         "q_send": tok_s.encode(text + turn_end(s_think), add_special_tokens=False)})
        return sess["ids"], recv

    def answer(layers, q):
        return greedy_decode(model_r, layers, q, dev, answer_tokens, EOS)

    def parse(text):
        return parse_choice(text) if a.task == "quality" else parse_3a_response(D1_PREFIX + text)

    # ------------------------------------------------------------ profile (D1 train templates; estimator only)
    if a.stage == "profile":
        path = a.out / (f"qx_profile{a.tag}.json" if not a.smoke else "qx_profile_smoke.json")
        store, checks = [], []
        for s in range(a.profile_sessions):
            ctx, recv = d1_session(a.profile_seed + s, "train", s)
            n = len(ctx)
            layers, _ = sender_read(model_s, ctx, dev, 0)
            loc = QueryWindowLocator(LocatorConfig(tuple(range(n_layers)), "raw", STRIDE, SINK), r)
            atts = loc.attentions(model_s, layers, [rc["q_send"] for rc in recv], dev)
            store.append((atts.cpu(), [rc["span"] for rc in recv], n))
            if s < a.profile_check:
                moved = handoff(layers, cfg_s, cfg_r, rerotate=True)
                pos_c = hybrid_layers(moved, ctx, recent_start(n, r), model_r, dev, r)
                split = max(1, n - r)
                ref = prefill(model_r, ctx[split:], dev, import_cache([(k[:, :, :split].contiguous(),
                                                                         v[:, :, :split].contiguous())
                                                                        for k, v in moved]))[0]
                ref = export_cache(ref, device=dev)
                kv_diff = max(float((x[i].float() - y[i].float()).abs().max()) for x, y in zip(pos_c, ref) for i in (0, 1))
                for rc in recv:
                    tp, tr = answer(pos_c, rc["q_recv"]), answer(ref, rc["q_recv"])
                    text = tok.decode(tp)
                    checks.append({"session": s, "kv_max_abs_diff": kv_diff, "same_text": tp == tr,
                                   "parsed": parse_3a_response(D1_PREFIX + text) is not None,
                                   "text": D1_PREFIX + text})
                del moved, pos_c, ref
            del layers
            free()
            print(json.dumps({"profile_session": s, "ctx": n}), flush=True)
        cfg_loc, rep = profile_locator(store, r, n_layers, N_LAYERS_SEL, STRIDE, SINK)
        report = {"stage": "qx-profile", "pair": a.pair, "sender": src_name, "receiver": dst_name, "split": "train",
                  "seed": a.profile_seed, "sessions": a.profile_sessions, "budget_tokens": r, "stride": STRIDE,
                  "sink": SINK, **rep, "checks": checks, "check_ok": all(c["same_text"] for c in checks),
                  "parse_rate": sum(c["parsed"] for c in checks) / max(1, len(checks)), "status": "complete"}
        if dev.type == "cuda":
            report["device"] = torch.cuda.get_device_name(0)
        write(path, report)
        print(json.dumps({k: report[k] for k in ("variant", "layers", "selection", "check_ok", "parse_rate")}))
        return

    # ------------------------------------------------------------ eval
    if a.smoke and a.profile_json is None:
        prof = {"status": "complete", "check_ok": True, "parse_rate": 1.0, "variant": "contrast", "layers": [3, 5]}
    else:
        prof = json.loads(Path(a.profile_json).read_text())
    if prof.get("status") != "complete" or not prof.get("check_ok") or prof.get("parse_rate", 0) < 0.95:
        raise SystemExit("estimator profile gate failed: incomplete, POS check failed, or parse rate < 0.95")
    loc = QueryWindowLocator(LocatorConfig(tuple(prof["layers"]), prof["variant"], STRIDE, SINK), r)
    path = a.out / (f"qx_report{a.tag}.json" if not a.smoke else f"qx_smoke_{a.pair}_{a.task}.json")
    report = {"stage": "qx", "pair": a.pair, "task": a.task, "sender": src_name, "receiver": dst_name,
              "modes": list(MODES), "seed": a.seed, "split": "train" if a.task == "quality" else "test",
              "max_tokens": a.max_tokens if a.task == "quality" else a.length, "budget_tokens": r,
              "answer_tokens": answer_tokens, "estimator": loc.config.to_dict(), "layer_windows": windows,
              "session_start": a.session_start, "sessions": a.sessions, "rows": []}
    if dev.type == "cuda":
        report["device"] = torch.cuda.get_device_name(0)

    def dump(status):
        report["status"] = status
        write(path, report)

    done = set()
    if path.exists():
        prev = json.loads(path.read_text())
        if all(prev.get(k) == report[k] for k in ("pair", "task", "seed", "max_tokens", "budget_tokens", "session_start",
                                                  "modes", "estimator")):
            report["rows"] = prev["rows"]
            done = {row["session"] for row in prev["rows"]}
            print(f"resuming with {len(done)} finished sessions", flush=True)

    qsess = quality_sessions(tok, a.session_start + a.sessions, a.seed, a.max_tokens) if a.task == "quality" else None
    for m in (model_s, model_r):  # warm-up, not recorded
        greedy_decode(m, export_cache(prefill(m, tok.encode("warm up " * 64), dev)[0], device=dev), tok.encode(" ok"), dev, 4)
    free()

    for s in range(a.session_start, a.session_start + a.sessions):
        if s in done:
            continue
        ctx, recv = q_session(qsess[s]) if a.task == "quality" else d1_session(a.seed + s, "test", s)
        if len(recv) < 2:
            raise SystemExit(f"session {s} has {len(recv)} questions; contrast needs at least 2")
        n = len(ctx)
        golds = [rc["gold"] for rc in recv]
        k = nearest_k(matched_layers(n_layers, r, n), windows)
        lstart = windows[k]
        (layers, hidden), t_read = timed(lambda: sender_read(model_s, ctx, dev, lstart), dev)
        free()

        def estimate():
            atts = loc.attentions(model_s, layers, [rc["q_send"] for rc in recv], dev)
            return loc.locate(atts)

        win_starts, t_est = timed(estimate, dev)

        def shared(build):
            lay = build()
            out = [answer(lay, rc["q_recv"]) for rc in recv]
            del lay
            return out

        def per_question(starts):
            moved = handoff(layers, cfg_s, cfg_r, rerotate=True)
            cache, out = {}, []
            for rc, st in zip(recv, starts):
                if st not in cache:
                    cache.clear()
                    free()
                    cache[st] = hybrid_layers(moved, ctx, st, model_r, dev, r)
                out.append(answer(cache[st], rc["q_recv"]))
            del moved, cache
            return out

        dev_picked = {}

        def run_dev():
            moved = handoff(layers, cfg_s, cfg_r, rerotate=True)
            lay, picked = deviation_layers(model_r, moved, ctx, r, dev)
            dev_picked["n_in_span"] = [sum(rc["span"][0] <= t < rc["span"][1] for t in picked) for rc in recv]
            del moved
            out = [answer(lay, rc["q_recv"]) for rc in recv]
            del lay
            return out

        runs = {
            "CLASS": lambda: shared(lambda: own_read(model_r, ctx, dev)),
            "K1": lambda: shared(lambda: handoff(layers, cfg_s, cfg_r, rerotate=True)),
            "POS": lambda: shared(lambda: hybrid_layers(handoff(layers, cfg_s, cfg_r, rerotate=True), ctx,
                                                        recent_start(n, r), model_r, dev, r)),
            "WIN": lambda: per_question(win_starts),
            "LAYER": lambda: shared(lambda: layer_window_layers(handoff(layers, cfg_s, cfg_r, rerotate=True), hidden,
                                                                lstart, k, model_r)),
            "DEV": run_dev,
        }
        order = list(MODES)
        random.Random(a.seed + s).shuffle(order)
        row = {"session": s, "ctx_tokens": n, "n_questions": len(recv), "src_prefill_seconds": t_read,
               "estimator_seconds": t_est, "layer_k": k, "layer_start": lstart, "order": order,
               "receivers": [{**{kk: v for kk, v in rc.items() if kk not in ("q_recv", "q_send")},
                              "win_start": ws, "win_is_pos": ws == recent_start(n, r), "win_hit": hit(ws, r, rc["span"]),
                              "centred_start": centred_start(rc["span"], n, r)}
                             for rc, ws in zip(recv, win_starts)],
               "modes": {}}
        if a.task == "d1":
            for rc in row["receivers"]:
                rc["win_covers"] = covers(rc["win_start"], r, rc["span"])
        for mode in order:
            answers, t = timed(runs[mode], dev)
            free()
            texts = [tok.decode(x) for x in answers]
            choices = [parse(x) for x in texts]
            row["modes"][mode] = {"seconds": t, "choices": choices, "correct": [c == g for c, g in zip(choices, golds)],
                                  "texts": texts}
        row["dev_tokens_in_span"] = dev_picked.get("n_in_span")
        del layers, hidden
        free()
        report["rows"].append(row)
        dump(f"partial: {len(report['rows'])} sessions")
        print(json.dumps({"session": s, "n": n, "q": len(recv),
                          **{m: round(row["modes"][m]["seconds"], 2) for m in MODES},
                          "hits": sum(x["win_hit"] for x in row["receivers"])}), flush=True)
    report["rows"].sort(key=lambda x: x["session"])
    dump("complete")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
