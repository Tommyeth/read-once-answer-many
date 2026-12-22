#!/usr/bin/env python3
"""Extended KV-handoff comparisons: CacheBlend-style token selection, linear KV translation, QuALITY.

Stages:
  fitlin   fit closed-form per-layer ridge maps A->B for position-free keys and for values, from
           paired activations on train-template D1 documents (sufficient statistics, streamed).
  eval     run the chosen conditions on D1 (test templates) or on QuALITY (validation split).

Conditions (pick with --conditions):
  T1              B prefills the whole context
  K1              full handoff (RoPE re-rotated), no recompute
  K3_r<r>         handoff of all but the last r tokens; B recomputes the last r tokens (native path)
  CBrecent_r<r>   selective recompute of the last r tokens through the custom path (sanity: == K3)
  CBdev_r<r>      CacheBlend-style: B's first two layers over all tokens, the r tokens with the largest
                  layer-1 KV deviation from the handed-off cache are recomputed through all layers
  CBrand_r<r>     same budget, r tokens chosen uniformly at random (seeded per question)
  K1lin           full handoff after the linear map
  K3lin_r<r>      linear map on the old tokens, B recomputes the last r tokens
  A_self          sender answers itself
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from latentbridge.benchmarks.narrative_3a import parse_3a_response  # noqa: E402
from latentbridge.kv_handoff import check_compatible, export_cache, geometry, handoff, import_cache, rotate_keys  # noqa: E402
from run_kv_handoff_d1 import build_documents, free, generate, prefill, timed  # noqa: E402
from run_kv_handoff_d1r import turn_end, uses_thinking_template  # noqa: E402
from run_kv_handoff_ds import recompute_layers  # noqa: E402

LETTERS = "ABCD"
QUALITY_SYSTEM = ("You are a careful reader. The user pasted several independent documents. "
                  "Answer questions about the named document only.")


# ----------------------------------------------------------------------------- QuALITY task
def quality_items(tokenizer, split, n_docs_list, positions, per_cell, seed, max_tokens):
    import pandas as pd
    from huggingface_hub import hf_hub_download

    fname = {"validation": "data/validation-00000-of-00001-77baeb9538209706.parquet",
             "train": "data/train-00000-of-00001-0bffe0bf790d89eb.parquet"}[split]
    df = pd.read_parquet(hf_hub_download("emozilla/quality", fname, repo_type="dataset"))
    articles = sorted(df["article"].unique())
    art_tokens = {a: len(tokenizer.encode(a, add_special_tokens=False)) for a in articles}
    by_article = {a: df[df["article"] == a].reset_index(drop=True) for a in articles}
    head = f"<|im_start|>system\n{QUALITY_SYSTEM}<|im_end|>\n<|im_start|>user\nDocuments collected this session:\n\n"
    head_ids = tokenizer.encode(head, add_special_tokens=False)
    items = []
    for n_docs in n_docs_list:
        for pos in positions:
            rng = random.Random(f"{seed}-{n_docs}-{pos}")
            pool = [(a, i) for a in articles for i in range(len(by_article[a]))]
            rng.shuffle(pool)
            used = 0
            for art, qi in pool:
                if used >= per_cell:
                    break
                others = [a for a in articles if a != art]
                rng.shuffle(others)
                fillers, total = [], art_tokens[art] + len(head_ids) + 400
                for o in others:
                    if len(fillers) == n_docs - 1:
                        break
                    if total + art_tokens[o] + 20 <= max_tokens:
                        fillers.append(o)
                        total += art_tokens[o] + 20
                if len(fillers) < n_docs - 1:
                    continue
                docs = ([art] + fillers) if pos == "early" else (fillers + [art])
                target = docs.index(art) + 1
                body = "".join(f"##### Document {k + 1} #####\n{d}\n\n" for k, d in enumerate(docs))
                row = by_article[art].iloc[qi]
                opts = row["options"]
                opts = list(opts) if not isinstance(opts, str) else list(ast.literal_eval(opts.replace("' '", "', '")))
                gold = LETTERS[int(row["answer"])]
                question = (f"\n---\nQuestion about Document {target} only: {row['question']}\n"
                            + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
                            + '\n\nOutput ONLY valid JSON in this exact format: {"choice":"X"} where X is A, B, C, or D.')
                items.append({"cell": f"{n_docs}docs/{pos}", "length": n_docs, "position": pos, "pair": used,
                              "member": "q", "ctx_ids": head_ids + tokenizer.encode(body, add_special_tokens=False),
                              "question": question, "gold": gold, "partner_gold": None,
                              "hard": bool(row["hard"]) if str(row["hard"]) in ("True", "False", "1", "0") else None,
                              "article_id": articles.index(art)})
                used += 1
    return items


def d1_items(tokenizer, lengths, pairs, seed, split):
    items = []
    for L in lengths:
        for pos in ("early", "late"):
            docs, _ = build_documents(tokenizer, L, pairs, seed + L + (0 if pos == "early" else 7), pos, split=split)
            for pi, members in enumerate(docs):
                for mi, m in enumerate(members):
                    items.append({"cell": f"{L}/{pos}", "length": L, "position": pos, "pair": pi,
                                  "member": m["episode"].member, "ctx_ids": m["ctx_ids"], "question": m["question"],
                                  "gold": m["episode"].gold_letter, "partner_gold": members[1 - mi]["episode"].gold_letter})
    return items


# ----------------------------------------------------------------------------- selective recompute
def selective_recompute(model_b, layers, ctx_ids, selected, device):
    """Recompute KV of `selected` token positions through every layer of B, attending to the mixed cache.

    `layers` holds per-layer (K, V) for all context tokens in B's RoPE frame; it is updated in place
    for the selected positions. Unselected tokens keep the KV they had.
    """
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    sel = torch.tensor(sorted(selected), device=device)
    n = len(ctx_ids)
    with torch.no_grad():
        h = model_b.model.embed_tokens(torch.tensor([ctx_ids], device=device)[:, sel])
        cos, sin = model_b.model.rotary_emb(h, sel[None])
        key_pos = torch.arange(n, device=device)
        mask = (key_pos[None, :] <= sel[:, None])[None, None]
        for li, layer in enumerate(model_b.model.layers):
            attn = layer.self_attn
            hd = attn.head_dim
            x = layer.input_layernorm(h)
            q = attn.q_norm(attn.q_proj(x).view(1, len(sel), -1, hd)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(x).view(1, len(sel), -1, hd)).transpose(1, 2)
            v = attn.v_proj(x).view(1, len(sel), -1, hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            K, V = layers[li]
            K = K.clone()
            V = V.clone()
            K[:, :, sel] = k.to(K.dtype)
            V[:, :, sel] = v.to(V.dtype)
            layers[li] = (K, V)
            o = F.scaled_dot_product_attention(q, K.to(q.dtype), V.to(q.dtype), attn_mask=mask,
                                               scale=attn.scaling, enable_gqa=True)
            h = h + attn.o_proj(o.transpose(1, 2).reshape(1, len(sel), -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
    return layers


def deviation_select(model_b, moved, ctx_ids, r, device):
    """CacheBlend-style: B's first two layers over all tokens; top-r tokens by layer-1 KV deviation."""
    with torch.no_grad():
        emb = model_b.model.embed_tokens(torch.tensor([ctx_ids], device=device))
    early = recompute_layers(model_b, emb, 0, 2, device)
    kb, vb = early[1]
    ka, va = moved[1]
    dev = ((kb.float() - ka.float()) ** 2).sum((0, 1, 3)) + ((vb.float() - va.float()) ** 2).sum((0, 1, 3))
    picked = torch.topk(dev, min(r, len(ctx_ids))).indices.tolist()
    moved[0], moved[1] = early[0], early[1]
    return picked, moved


# ----------------------------------------------------------------------------- linear translation
class LinearKV:
    """Per-layer ridge maps on flattened heads: position-free K (after QK-norm) and V."""

    def __init__(self, maps, src_theta, dst_theta):
        self.maps, self.src_theta, self.dst_theta = maps, src_theta, dst_theta

    def apply(self, a_layers, n_tokens=None):
        out = []
        for li, (k, v) in enumerate(a_layers):
            n = n_tokens if n_tokens is not None else k.shape[2]
            k, v = k[:, :, :n], v[:, :, :n]
            b, h, s, d = k.shape
            kpre = rotate_keys(k, self.src_theta, sign=-1).float().transpose(1, 2).reshape(s, h * d)
            vf = v.float().transpose(1, 2).reshape(s, h * d)
            wk, bk, wv, bv = (t.to(k.device) for t in self.maps[li])
            kmap = (kpre @ wk + bk).reshape(1, s, h, d).transpose(1, 2)
            vmap = (vf @ wv + bv).reshape(1, s, h, d).transpose(1, 2)
            out.append((rotate_keys(kmap.to(k.dtype), self.dst_theta, sign=1).contiguous(), vmap.to(v.dtype).contiguous()))
        return out


def fit_linear(model_a, model_b, src_cfg, dst_cfg, docs, device, lam=1e-3):
    sa, sb = geometry(src_cfg), geometry(dst_cfg)
    stats = None
    for ids in docs:
        la = export_cache(prefill(model_a, ids, device)[0], device=device)
        lb = export_cache(prefill(model_b, ids, device)[0], device=device)
        if stats is None:
            stats = [[None, None] for _ in la]
        for li, ((ka, va), (kb, vb)) in enumerate(zip(la, lb)):
            s = ka.shape[2]
            for j, (xa, ya) in enumerate(((rotate_keys(ka, sa.rope_theta, -1), rotate_keys(kb, sb.rope_theta, -1)), (va, vb))):
                x = xa.double().transpose(1, 2).reshape(s, -1)
                y = ya.double().transpose(1, 2).reshape(s, -1)
                x1 = torch.cat([x, torch.ones(s, 1, dtype=x.dtype, device=x.device)], 1)
                if stats[li][j] is None:
                    stats[li][j] = [x1.T @ x1, x1.T @ y]
                else:
                    stats[li][j][0] += x1.T @ x1
                    stats[li][j][1] += x1.T @ y
        del la, lb
        free()
    maps = []
    for li in range(len(stats)):
        sol = []
        for j in range(2):
            xtx, xty = stats[li][j]
            d = xtx.shape[0] - 1
            reg = lam * xtx.diagonal()[:d].mean() * torch.eye(d + 1, dtype=xtx.dtype, device=xtx.device)
            reg[d, d] = 0
            w = torch.linalg.solve(xtx + reg, xty)
            sol += [w[:d].float().cpu(), w[d].float().cpu()]
        maps.append(tuple(sol))
    return maps


def r2_eval(model_a, model_b, src_cfg, dst_cfg, ids, lin, device):
    la = export_cache(prefill(model_a, ids, device)[0], device=device)
    lb = export_cache(prefill(model_b, ids, device)[0], device=device)
    mapped = lin.apply(la)
    raw = handoff(la, src_cfg, dst_cfg, rerotate=True)
    out = []
    for li in range(len(lb)):
        row = {}
        for name, est in (("lin", mapped[li]), ("raw", raw[li])):
            for j, tag in ((0, "K"), (1, "V")):
                y, p = lb[li][j].float(), est[j].float()
                row[f"{name}_{tag}"] = float(1 - ((p - y) ** 2).sum() / ((y - y.mean((0, 2), keepdim=True)) ** 2).sum())
        out.append(row)
    return out


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--dst", default="Qwen/Qwen3-4B")
    p.add_argument("--stage", choices=["fitlin", "eval"], required=True)
    p.add_argument("--task", choices=["d1", "quality"], default="d1")
    p.add_argument("--conditions", default="T1,K1,K3_r4096,A_self")
    p.add_argument("--lengths", default="12288,20480,32768,40000", help="d1 context lengths, or QuALITY doc counts")
    p.add_argument("--pairs", type=int, default=30, help="d1 pairs per cell, or QuALITY questions per cell")
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--split", default="test")
    p.add_argument("--max-tokens", type=int, default=36000, help="QuALITY context cap")
    p.add_argument("--fit-docs", type=int, default=8)
    p.add_argument("--fit-length", type=int, default=12288)
    p.add_argument("--fit-seed", type=int, default=20261401)
    p.add_argument("--lin-maps", type=Path, default=Path("/content/lin_maps.pt"))
    p.add_argument("--answer-tokens", type=int, default=48)
    p.add_argument("--out", type=Path, default=ROOT / "runs/kv-handoff/ext")
    p.add_argument("--tag", default="")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok_src, tok_dst = AutoTokenizer.from_pretrained(args.src), AutoTokenizer.from_pretrained(args.dst)
    src_think, dst_think = uses_thinking_template(tok_src), uses_thinking_template(tok_dst)
    if args.smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM

        def cfg(theta):
            return Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                               max_position_embeddings=40960,
                               rope_parameters={"rope_theta": theta, "rope_type": "default"})
        src_cfg, dst_cfg = cfg(5e6), cfg(1e6)
        torch.manual_seed(0)
        model_a = Qwen3ForCausalLM(src_cfg).eval()
        torch.manual_seed(1)
        model_b = Qwen3ForCausalLM(dst_cfg).eval()
        args.pairs, args.answer_tokens, args.fit_docs, args.fit_length = 1, 4, 2, 12288
        args.lengths = "12288" if args.task == "d1" else "2"
        args.conditions = args.conditions.replace("4096", "256").replace("8192", "512")
    else:
        src_cfg, dst_cfg = AutoConfig.from_pretrained(args.src), AutoConfig.from_pretrained(args.dst)
        model_a = AutoModelForCausalLM.from_pretrained(args.src, dtype=dtype, attn_implementation="sdpa").to(device).eval()
        model_b = AutoModelForCausalLM.from_pretrained(args.dst, dtype=dtype, attn_implementation="sdpa").to(device).eval()
    sgeo, dgeo = check_compatible(src_cfg, dst_cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    enc_b = lambda s: tok_dst.encode(s, add_special_tokens=False)  # noqa: E731

    if args.stage == "fitlin":
        fit = d1_items(tok_dst, [args.fit_length], max(1, args.fit_docs // 4), args.fit_seed, "train")
        docs = [it["ctx_ids"] for it in fit][: args.fit_docs]
        held = d1_items(tok_dst, [args.fit_length], 1, args.fit_seed + 1, "train")[0]["ctx_ids"]
        maps = fit_linear(model_a, model_b, src_cfg, dst_cfg, docs, device)
        torch.save(maps, args.lin_maps)
        lin = LinearKV(maps, sgeo.rope_theta, dgeo.rope_theta)
        r2 = r2_eval(model_a, model_b, src_cfg, dst_cfg, held, lin, device)
        import hashlib
        report = {"stage": "fitlin", "src": args.src, "dst": args.dst, "fit_docs": len(docs),
                  "fit_tokens": sum(len(d) for d in docs), "fit_seed": args.fit_seed, "split": "train",
                  "maps_sha256": hashlib.sha256(args.lin_maps.read_bytes()).hexdigest(),
                  "heldout_r2": r2,
                  "heldout_r2_mean": {k: statistics.mean(row[k] for row in r2) for k in r2[0]}}
        path = args.out / ("lin_fit.json" if not args.smoke else "lin_fit_smoke.json")
        path.write_text(json.dumps(report, indent=2))
        print(json.dumps(report["heldout_r2_mean"]))
        print(f"wrote {path}")
        return

    conds = [c for c in args.conditions.split(",") if c]
    lin = None
    if any("lin" in c for c in conds):
        lin = LinearKV(torch.load(args.lin_maps), sgeo.rope_theta, dgeo.rope_theta)
    if args.task == "d1":
        items = d1_items(tok_dst, [int(x) for x in args.lengths.split(",")], args.pairs, args.seed, args.split)
    else:
        items = quality_items(tok_dst, "validation", [int(x) for x in args.lengths.split(",")], ["early", "late"],
                              args.pairs, args.seed, args.max_tokens)
    path = args.out / (f"ext_report{args.tag}.json" if not args.smoke else "ext_smoke.json")
    report = {"stage": "ext-eval", "task": args.task, "src": args.src, "dst": args.dst, "seed": args.seed,
              "split": args.split if args.task == "d1" else "validation", "conditions": conds, "rows": [], "summary": {}}
    if lin is not None:
        import hashlib
        report["lin_maps_sha256"] = hashlib.sha256(args.lin_maps.read_bytes()).hexdigest()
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
        if prev.get("conditions") == conds and prev.get("seed") == args.seed and prev.get("task") == args.task:
            report["rows"] = prev["rows"]
            done = {(r["cell"], r["pair"], r["member"]) for r in prev["rows"]}
            print(f"resuming with {len(done)} finished items", flush=True)

    for it in items:
        key = (it["cell"], it["pair"], it["member"])
        if key in done:
            continue
        ctx = it["ctx_ids"]
        q_b = enc_b(it["question"] + turn_end(dst_think))
        q_a = tok_src.encode(it["question"] + turn_end(src_think), add_special_tokens=False)
        a_layers = export_cache(prefill(model_a, ctx, device)[0], device=device)
        free()
        res = {}
        rng = random.Random(f"{args.seed}-{key}")

        def answer(cache):
            return generate(model_b, cache, q_b, device, args.answer_tokens)

        def run(cond):
            if cond == "T1":
                return answer(prefill(model_b, ctx, device)[0])
            if cond == "A_self":
                return generate(model_a, import_cache([(k.clone(), v.clone()) for k, v in a_layers]), q_a, device,
                                args.answer_tokens)
            if cond == "K1":
                return answer(import_cache(handoff(a_layers, src_cfg, dst_cfg, rerotate=True)))
            if cond == "K1lin":
                return answer(import_cache(lin.apply(a_layers)))
            r = int(cond.split("_r")[1])
            split_at = max(1, len(ctx) - r)
            if cond.startswith("K3lin"):
                c = import_cache(lin.apply(a_layers, n_tokens=split_at))
                c, _ = prefill(model_b, ctx[split_at:], device, c)
                return answer(c)
            if cond.startswith("K3"):
                head = [(k[:, :, :split_at].contiguous(), v[:, :, :split_at].contiguous()) for k, v in a_layers]
                c = import_cache(handoff(head, src_cfg, dst_cfg, rerotate=True))
                c, _ = prefill(model_b, ctx[split_at:], device, c)
                return answer(c)
            moved = handoff(a_layers, src_cfg, dst_cfg, rerotate=True)
            if cond.startswith("CBrecent"):
                sel = list(range(split_at, len(ctx)))
            elif cond.startswith("CBrand"):
                sel = rng.sample(range(len(ctx)), min(r, len(ctx)))
            elif cond.startswith("CBdev"):
                sel, moved = deviation_select(model_b, moved, ctx, r, device)
            else:
                raise SystemExit(f"unknown condition {cond}")
            res.setdefault("_selected", {})[cond] = {"n": len(sel), "recent_fraction": sum(s >= split_at for s in sel) / len(sel)}
            moved = selective_recompute(model_b, moved, ctx, sel, device)
            return answer(import_cache(moved))

        for cond in conds:
            toks, t = timed(lambda: run(cond), device)
            text = tok_dst.decode(toks)
            choice = parse_3a_response(text)
            res[cond] = {"choice": choice, "correct": choice == it["gold"], "seconds": t, "text": text,
                         "follows_partner": it["partner_gold"] is not None and choice == it["partner_gold"]}
            free()
        del a_layers
        free()
        row = {k: v for k, v in it.items() if k not in ("ctx_ids", "question")}
        row.update({"ctx_tokens": len(ctx), "results": {k: v for k, v in res.items() if not k.startswith("_")},
                    "selection": res.get("_selected", {})})
        report["rows"].append(row)
        if len(report["rows"]) % 4 == 0:
            dump(f"partial: {len(report['rows'])} items")
    for cell in sorted({r["cell"] for r in report["rows"]}):
        rows = [r for r in report["rows"] if r["cell"] == cell]
        report["summary"][cell] = {c: {"accuracy": sum(r["results"][c]["correct"] for r in rows) / len(rows),
                                       "median_seconds": statistics.median(r["results"][c]["seconds"] for r in rows)}
                                   for c in conds}
    dump("complete")
    print(json.dumps(report["summary"], indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
