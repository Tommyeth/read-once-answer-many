"""One read, many answers: KV handoff to several receiver agents with a query-located recompute window.

A sender agent reads a long shared context once. Several receiver agents (models with the same attention
geometry as the sender, possibly different weights and RoPE base) then each answer their own question from the
sender's KV cache instead of reading the context themselves. For every receiver, a budget of r context tokens is
recomputed by the receiver on top of the re-rotated sender cache; the rest of the cache is reused as is.

Where the r tokens go is the method:
  K1    no recompute (re-rotated sender cache only)
  POS   the most recent r tokens [n - r, n)       (one cache per receiver model, shared by its questions)
  WIN   the window [s, s + r) that the question attends to most in the sender's cache; per question.
        With s = n - r this is exactly POS.

Locating the window uses no answers and no receiver compute: the sender runs only the question tokens on top of
its own cache, and for each layer the attention probability from the question tokens to every context token is
averaged over heads and question tokens. The first `sink` tokens are zeroed and each layer row renormalised.
"contrast" subtracts the mean over the questions asked about the same context (and optional reference
questions), which removes attention that does not depend on the question. The selected layers are summed and the
start with the largest window mass among 0, stride, 2 * stride, ... and n - r is chosen.

This module is the clean implementation used for the paper. It reproduces the experiment code of direction QW
(scripts/run_kv_handoff_qw.py, docs/QW_PREREG.md) exactly; tests/test_oneread.py checks the equivalence.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .kv_handoff import check_compatible, export_cache, handoff, import_cache

VARIANTS = ("raw", "contrast")
MODES = ("K1", "POS", "WIN")


# ----------------------------------------------------------------------------- small utilities
def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


class _Clock:
    """Wall-clock timer that synchronises the device on both ends."""

    def __init__(self, device):
        self.device = device

    def __enter__(self):
        _sync(self.device)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        _sync(self.device)
        self.seconds = time.perf_counter() - self.t0
        return False


def prefill(model, ids, device, cache=None):
    """Run ids through model on top of cache; returns (cache, logits of the last position)."""
    with torch.no_grad():
        out = model(input_ids=torch.tensor([list(ids)], device=device), past_key_values=cache, use_cache=True)
    return out.past_key_values, out.logits[0, -1]


def greedy_decode(model, layers, suffix_ids, device, max_new, eos_ids=()):
    """Greedy answer from a cache given as exported layers. `layers` is not modified (DynamicCache concatenates)."""
    cache, logits = prefill(model, suffix_ids, device, import_cache(layers) if layers is not None else None)
    eos = set(eos_ids)
    toks = []
    with torch.no_grad():
        for _ in range(max_new):
            t = int(logits.argmax())
            if t in eos:
                break
            toks.append(t)
            out = model(input_ids=torch.tensor([[t]], device=device), past_key_values=cache, use_cache=True)
            cache, logits = out.past_key_values, out.logits[0, -1]
    return toks


def slice_layers(layers, start, end=None):
    return [(k[:, :, start:end].contiguous(), v[:, :, start:end].contiguous()) for k, v in layers]


# ----------------------------------------------------------------------------- caches
def hybrid_layers(moved, ctx_ids, s, receiver, device, r):
    """Re-rotated sender cache `moved` with [s, s + r) recomputed by `receiver` on top of moved[:s].

    Tokens after the window keep the re-rotated sender KV. With s = n - r this is the POS cache."""
    n = len(ctx_ids)
    if not 0 <= s <= max(0, n - 1):
        raise ValueError(f"window start {s} outside context of {n} tokens")
    e = min(n, s + r)
    head = import_cache(slice_layers(moved, 0, s)) if s > 0 else None
    c, _ = prefill(receiver, ctx_ids[s:e], device, head)
    mid = export_cache(c, device=device)
    del c, head
    if e == n:
        return mid
    return [(torch.cat([mk, k[:, :, e:]], 2), torch.cat([mv, v[:, :, e:]], 2)) for (mk, mv), (k, v) in zip(mid, moved)]


def recent_start(n, r):
    return max(0, n - r)


# ----------------------------------------------------------------------------- locator
def question_attention(model, layers, q_ids, device):
    """Run q_ids through `model` on top of its own cache `layers` with an explicit attention computation.

    Same maths as the Hugging Face decoder layer for Qwen3 (QK-norm), Qwen2 and Llama-style attention with default
    RoPE. Returns (att, h): att [n_layers, n_ctx] = attention probability from the question tokens to every context
    token, averaged over heads and question tokens; h = final hidden states of the question tokens (before norm)."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    n = layers[0][0].shape[2]
    t = len(q_ids)
    pos = torch.arange(n, n + t, device=device)
    causal = torch.ones(t, t, dtype=torch.bool, device=device).tril()
    att = []
    with torch.no_grad():
        h = model.model.embed_tokens(torch.tensor([list(q_ids)], device=device))
        cos, sin = model.model.rotary_emb(h, pos[None])
        for li, layer in enumerate(model.model.layers):
            a = layer.self_attn
            hd = a.head_dim
            x = layer.input_layernorm(h)
            q = a.q_proj(x).view(1, t, -1, hd)
            k = a.k_proj(x).view(1, t, -1, hd)
            if hasattr(a, "q_norm"):
                q, k = a.q_norm(q), a.k_norm(k)
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            v = a.v_proj(x).view(1, t, -1, hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            K0, V0 = layers[li]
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


def normalise(att, sink=4):
    att = att.clone()
    att[..., :sink] = 0
    return att / att.sum(-1, keepdim=True).clamp_min(1e-12)


def variant_scores(atts, variant, reference=None):
    """atts [n_q, n_layers, n] normalised. contrast subtracts the mean over atts (and reference rows, if given)."""
    if variant == "raw":
        return atts
    if variant != "contrast":
        raise ValueError(f"unknown variant {variant!r}")
    pool = atts if reference is None else torch.cat([atts, reference.to(atts)], 0)
    return atts - pool.mean(0, keepdim=True)


def window_starts(n, r, stride):
    if n <= r:
        return [0]
    s = list(range(0, n - r + 1, stride))
    if s[-1] != n - r:
        s.append(n - r)
    return s


def best_start(score, r, starts):
    cs = torch.cat([score.new_zeros(1), score.cumsum(0)])
    n = score.shape[0]
    mass = torch.stack([cs[min(s + r, n)] - cs[s] for s in starts])
    return starts[int(mass.argmax())]


def covers(s, r, span):
    """True if the window [s, s + r) covers at least half of the token span [span[0], span[1])."""
    lo, hi = max(s, span[0]), min(s + r, span[1])
    return max(0, hi - lo) >= 0.5 * (span[1] - span[0])


def centred_start(span, n, r):
    """Window centred on a known span (oracle upper bound for WIN)."""
    mid = (span[0] + span[1]) // 2
    return max(0, min(n - r, mid - r // 2))


@dataclass(frozen=True)
class LocatorConfig:
    layers: tuple[int, ...]
    variant: str = "contrast"
    stride: int = 256
    sink: int = 4

    def to_dict(self):
        return {"layers": list(self.layers), "variant": self.variant, "stride": self.stride, "sink": self.sink}

    @classmethod
    def from_dict(cls, d):
        return cls(tuple(d["layers"]), d.get("variant", "contrast"), d.get("stride", 256), d.get("sink", 4))


class QueryWindowLocator:
    """Picks the recompute window for each question from the sender's question-to-context attention."""

    def __init__(self, config: LocatorConfig, r: int):
        if config.variant not in VARIANTS:
            raise ValueError(f"unknown variant {config.variant!r}")
        self.config, self.r = config, r

    def attentions(self, sender, sender_layers, q_ids_list, device):
        """[n_q, n_layers, n] normalised attention of each question (sender chat format, no answer prefix)."""
        return torch.stack([normalise(question_attention(sender, sender_layers, q, device)[0], self.config.sink)
                            for q in q_ids_list])

    def scores(self, atts, reference=None):
        return variant_scores(atts, self.config.variant, reference)[:, list(self.config.layers)].sum(1)

    def locate(self, atts, reference=None):
        if self.config.variant == "contrast" and atts.shape[0] + (0 if reference is None else reference.shape[0]) < 2:
            raise ValueError("contrast needs at least two questions about the context (or reference questions)")
        n = atts.shape[-1]
        starts = window_starts(n, self.r, self.config.stride)
        sc = self.scores(atts, reference)
        return [best_start(sc[i], self.r, starts) for i in range(sc.shape[0])]


def profile_locator(store, r, n_layers, n_select=8, stride=256, sink=4, variants=VARIANTS):
    """Choose the variant and layers from labelled sessions (training templates only), the QW profile rule.

    store: list of (atts [n_q, n_layers, n] normalised, spans [(start, end)] of the asked evidence, n).
    For each variant and layer: hit rate = share of questions whose single-layer window covers >= half the span.
    Each variant keeps its n_select best layers (ties: lower layer index); the variant with the higher hit rate
    of the summed layers wins (ties: raw). Returns (LocatorConfig, report dict)."""
    rates, sel = {}, {}
    for v in variants:
        hits = [[] for _ in range(n_layers)]
        for atts, spans, n in store:
            sc = variant_scores(atts, v)
            starts = window_starts(n, r, stride)
            for qi, span in enumerate(spans):
                for li in range(n_layers):
                    hits[li].append(covers(best_start(sc[qi, li], r, starts), r, span))
        rates[v] = [sum(h) / len(h) for h in hits]
        layers = sorted(sorted(range(n_layers), key=lambda li: (-rates[v][li], li))[:n_select])
        hit = []
        for atts, spans, n in store:
            sc = variant_scores(atts, v)[:, layers].sum(1)
            hit += [covers(best_start(sc[qi], r, window_starts(n, r, stride)), r, spans[qi]) for qi in range(len(spans))]
        sel[v] = {"layers": layers, "combined_hit_rate": sum(hit) / len(hit)}
    best = max(variants, key=lambda v: (sel[v]["combined_hit_rate"], v == "raw"))
    cfg = LocatorConfig(tuple(sel[best]["layers"]), best, stride, sink)
    return cfg, {"layer_hit_rates": rates, "selection": sel, "variant": best, "layers": sel[best]["layers"]}


# ----------------------------------------------------------------------------- pipeline
@dataclass
class Request:
    """One receiver question.

    receiver: key into OneReadManyAnswer.receivers. locate_ids: the question in the sender's chat format (used by
    the locator only). suffix_ids: what the receiver reads after the context (question, turn end, answer prefix).
    start: optional fixed window start (e.g. an oracle); overrides the locator in WIN mode."""

    receiver: str
    suffix_ids: list
    locate_ids: list | None = None
    start: int | None = None
    max_new: int = 48


@dataclass
class Answer:
    tokens: list
    mode: str
    window_start: int | None
    recompute_seconds: float
    decode_seconds: float
    shared_with: int = 1  # questions that used the same recomputed cache


@dataclass
class SharedContext:
    """The sender's single read of the context."""

    ctx_ids: list
    layers: list
    read_seconds: float
    moved: dict = field(default_factory=dict)  # receiver key -> re-rotated layers
    rerotate_seconds: dict = field(default_factory=dict)
    reference_atts: object = None  # locator attention of the reference questions, computed once per context


class OneReadManyAnswer:
    """Sender reads once; receivers answer from its cache with K1, POS or WIN.

    receivers: {key: model}. All receivers must share the sender's KV geometry (layers, KV heads, head_dim) and use
    default RoPE; different RoPE bases are re-rotated exactly. Questions with the same receiver and the same
    window start share one recomputed cache (POS: all questions of a receiver share one)."""

    def __init__(self, sender, receivers, r=4096, locator: QueryWindowLocator | None = None, device="cpu",
                 eos_ids=()):
        self.sender, self.receivers, self.r, self.locator = sender, dict(receivers), r, locator
        self.device, self.eos_ids = torch.device(device), tuple(eos_ids)
        for key, m in self.receivers.items():
            check_compatible(sender.config, m.config)
        if locator is not None and locator.r != r:
            raise ValueError(f"locator budget {locator.r} != pipeline budget {r}")

    def read(self, ctx_ids):
        with _Clock(self.device) as clk:
            c, _ = prefill(self.sender, ctx_ids, self.device)
            layers = export_cache(c, device=self.device)
            del c
        return SharedContext(list(ctx_ids), layers, clk.seconds)

    def moved(self, shared: SharedContext, key):
        if key not in shared.moved:
            with _Clock(self.device) as clk:
                shared.moved[key] = handoff(shared.layers, self.sender.config, self.receivers[key].config, rerotate=True)
            shared.rerotate_seconds[key] = clk.seconds
        return shared.moved[key]

    def plan(self, shared: SharedContext, requests, reference_ids=None):
        """Window starts for WIN (one locator pass over all questions; fixed starts are kept). Returns (starts, s).

        reference_ids: optional question-independent prompts (sender chat format) added to the contrast pool, so
        that contrast also works when fewer than two questions are asked about a context. Their attention is
        computed once per SharedContext and reused. (QW validated contrast against sibling questions only.)"""
        starts = [rq.start for rq in requests]
        todo = [i for i, rq in enumerate(requests) if rq.start is None]
        seconds = 0.0
        if todo:
            if self.locator is None:
                raise ValueError("WIN without fixed starts needs a locator")
            if any(requests[i].locate_ids is None for i in todo):
                raise ValueError("WIN needs locate_ids for every request without a fixed start")
            with _Clock(self.device) as clk:
                atts = self.locator.attentions(self.sender, shared.layers, [requests[i].locate_ids for i in todo],
                                               self.device)
                if reference_ids and shared.reference_atts is None:
                    shared.reference_atts = self.locator.attentions(self.sender, shared.layers, reference_ids,
                                                                    self.device)
                ref = shared.reference_atts if reference_ids else None
                found = self.locator.locate(atts, ref)
            seconds = clk.seconds
            for i, s in zip(todo, found):
                starts[i] = s
        return starts, seconds

    def answer(self, shared: SharedContext, requests, mode="WIN", reference_ids=None):
        """Answers in request order and a timing summary {read, rerotate, locate, recompute, decode, total}."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        n, r = len(shared.ctx_ids), self.r
        locate_s = 0.0
        if mode == "WIN":
            starts, locate_s = self.plan(shared, requests, reference_ids)
        elif mode == "POS":
            starts = [recent_start(n, r)] * len(requests)
        else:
            starts = [None] * len(requests)
        groups = {}
        for i, (rq, s) in enumerate(zip(requests, starts)):
            groups.setdefault((rq.receiver, s), []).append(i)
        out = [None] * len(requests)
        for (key, s), idx in groups.items():
            moved = self.moved(shared, key)
            with _Clock(self.device) as clk:
                layers = moved if s is None else hybrid_layers(moved, shared.ctx_ids, s, self.receivers[key],
                                                               self.device, r)
            rec = clk.seconds
            for i in idx:
                rq = requests[i]
                with _Clock(self.device) as dclk:
                    toks = greedy_decode(self.receivers[key], layers, rq.suffix_ids, self.device, rq.max_new,
                                         self.eos_ids)
                out[i] = Answer(toks, mode, s, rec / len(idx), dclk.seconds, len(idx))
            del layers
        rerot = sum(shared.rerotate_seconds.get(k, 0.0) for k in {rq.receiver for rq in requests})
        rec_total = sum(a.recompute_seconds for a in out)
        dec_total = sum(a.decode_seconds for a in out)
        timing = {"read": shared.read_seconds, "rerotate": rerot, "locate": locate_s, "recompute": rec_total,
                  "decode": dec_total}
        timing["total"] = sum(timing.values())
        return out, timing


def receiver_read_baseline(receiver, ctx_ids, suffixes, device, max_new=48, eos_ids=()):
    """CLASS baseline: the receiver reads the context itself once; its questions share that cache."""
    dev = torch.device(device)
    with _Clock(dev) as clk:
        c, _ = prefill(receiver, ctx_ids, dev)
        layers = export_cache(c, device=dev)
        del c
    answers, dec = [], 0.0
    for sfx in suffixes:
        with _Clock(dev) as d:
            answers.append(greedy_decode(receiver, layers, sfx, dev, max_new, eos_ids))
        dec += d.seconds
    return answers, {"read": clk.seconds, "decode": dec, "total": clk.seconds + dec}


# ----------------------------------------------------------------------------- baselines (same budget)
def recompute_layers(receiver, hidden_in, start, k):
    """Run the receiver's layers [start, start + k) on hidden_in (the sender's residual entering layer `start`,
    all context tokens); return their (K, V). Same as scripts/run_kv_handoff_ds.recompute_layers."""
    from transformers import DynamicCache

    full = receiver.model.layers
    cache = DynamicCache()
    receiver.model.layers = torch.nn.ModuleList(list(full)[start:start + k])
    try:
        with torch.no_grad():
            receiver.model(inputs_embeds=hidden_in.to(receiver.dtype), past_key_values=cache, use_cache=True)
    finally:
        receiver.model.layers = full
    return [(cache.layers[i].keys, cache.layers[i].values) for i in range(start, start + k)]


def matched_layers(n_layers, r, n_tokens):
    """Layer budget matching r recomputed tokens through every layer: k = round(L * r / N)."""
    return max(1, min(n_layers, round(n_layers * r / n_tokens)))


def layer_window_layers(moved, hidden_in, start, k, receiver):
    """LAYER (DroidSpeak-style): layers [start, start + k) recomputed by the receiver over all tokens from the
    sender's residual at `start`; every other layer keeps the re-rotated sender KV."""
    out = [(kk, vv) for kk, vv in moved]
    for j, kv in enumerate(recompute_layers(receiver, hidden_in, start, k)):
        out[start + j] = kv
    return out


def selective_recompute(receiver, layers, ctx_ids, selected, device):
    """Recompute the KV of the `selected` positions through every receiver layer, attending to the mixed cache
    (CacheBlend-style). Generalises scripts/run_kv_handoff_ext.selective_recompute to attention without QK-norm.
    Returns new layers; the input list is not modified."""
    import torch.nn.functional as F
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    sel = torch.tensor(sorted(selected), device=device)
    n = len(ctx_ids)
    out = list(layers)
    with torch.no_grad():
        h = receiver.model.embed_tokens(torch.tensor([list(ctx_ids)], device=device)[:, sel])
        cos, sin = receiver.model.rotary_emb(h, sel[None])
        mask = (torch.arange(n, device=device)[None, :] <= sel[:, None])[None, None]
        for li, layer in enumerate(receiver.model.layers):
            a = layer.self_attn
            hd = a.head_dim
            x = layer.input_layernorm(h)
            q = a.q_proj(x).view(1, len(sel), -1, hd)
            k = a.k_proj(x).view(1, len(sel), -1, hd)
            if hasattr(a, "q_norm"):
                q, k = a.q_norm(q), a.k_norm(k)
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            v = a.v_proj(x).view(1, len(sel), -1, hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            K, V = out[li]
            K, V = K.clone(), V.clone()
            K[:, :, sel] = k.to(K.dtype)
            V[:, :, sel] = v.to(V.dtype)
            out[li] = (K, V)
            o = F.scaled_dot_product_attention(q, K.to(q.dtype), V.to(q.dtype), attn_mask=mask, scale=a.scaling,
                                               enable_gqa=True)
            h = h + a.o_proj(o.transpose(1, 2).reshape(1, len(sel), -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
    return out


def deviation_layers(receiver, moved, ctx_ids, r, device):
    """DEV (CacheBlend-style), as scripts/run_kv_handoff_ext: the receiver's first two layers over all tokens;
    the r tokens with the largest layer-1 KV deviation from the re-rotated sender cache are recomputed through
    every layer. Returns (layers, picked positions)."""
    with torch.no_grad():
        emb = receiver.model.embed_tokens(torch.tensor([list(ctx_ids)], device=device))
    early = recompute_layers(receiver, emb, 0, 2)
    kb, vb = early[1]
    ka, va = moved[1]
    dev = ((kb.float() - ka.float()) ** 2).sum((0, 1, 3)) + ((vb.float() - va.float()) ** 2).sum((0, 1, 3))
    picked = torch.topk(dev, min(r, len(ctx_ids))).indices.tolist()
    base = list(moved)
    base[0], base[1] = early[0], early[1]
    return selective_recompute(receiver, base, ctx_ids, picked, device), picked
