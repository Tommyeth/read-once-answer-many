"""latentbridge.oneread reproduces the QW experiment code (scripts/run_kv_handoff_qw.py) exactly."""

import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from latentbridge.kv_handoff import export_cache, handoff, import_cache  # noqa: E402
from latentbridge.oneread import (LocatorConfig, OneReadManyAnswer, QueryWindowLocator, Request,  # noqa: E402
                                  greedy_decode, hybrid_layers, profile_locator, question_attention,
                                  receiver_read_baseline, recent_start, window_starts)
import run_kv_handoff_qw as qw  # noqa: E402
from run_kv_handoff_d1 import generate, prefill  # noqa: E402

DEV = torch.device("cpu")
EOS = (151645, 151643)


def cfg(theta, layers=3):
    return Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=layers,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=4096,
                       rope_parameters={"rope_theta": theta, "rope_type": "default"})


def models(layers=3):
    torch.manual_seed(0)
    a = Qwen3ForCausalLM(cfg(5e6, layers)).eval()
    torch.manual_seed(1)
    b = Qwen3ForCausalLM(cfg(1e6, layers)).eval()
    return a, b


def rand_ids(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 97, (n,), generator=g).tolist()


def same_layers(x, y):
    return all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(x, y))


def test_question_attention_identical_to_qw():
    a, _ = models()
    ctx, q = rand_ids(40, 1), rand_ids(7, 2)
    layers = export_cache(prefill(a, ctx, DEV)[0])
    att, h = question_attention(a, layers, q, DEV)
    att_ref, h_ref = qw.question_attention(a, layers, q, DEV)
    assert torch.equal(att, att_ref) and torch.equal(h, h_ref)


def test_question_attention_qwen2_matches_hf_forward():
    """Qwen2-style attention (no QK-norm, q/k/v bias) is handled too."""
    torch.manual_seed(3)
    c = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, max_position_embeddings=4096,
                    rope_parameters={"rope_theta": 1e6, "rope_type": "default"})
    m = Qwen2ForCausalLM(c).eval()
    ctx, q = rand_ids(30, 4), rand_ids(5, 5)
    layers = export_cache(prefill(m, ctx, DEV)[0])
    att, h = question_attention(m, layers, q, DEV)
    ref = m(input_ids=torch.tensor([q]), past_key_values=import_cache(layers), use_cache=True).logits[0]
    assert torch.allclose(m.lm_head(m.model.norm(h))[0], ref, atol=1e-4)
    m.config._attn_implementation = "eager"
    out = m(input_ids=torch.tensor([q]), past_key_values=import_cache(layers), use_cache=True, output_attentions=True)
    for li, w in enumerate(out.attentions):
        assert torch.allclose(att[li], w[0, :, :, :30].mean((0, 1)), atol=1e-5)


def test_hybrid_layers_identical_to_qw_win_and_pos():
    a, b = models()
    ctx, r = rand_ids(50, 6), 16
    al = export_cache(prefill(a, ctx, DEV)[0])
    moved = handoff(al, a.config, b.config, rerotate=True)
    for s in (0, 10, 30, len(ctx) - r):
        assert same_layers(hybrid_layers(moved, ctx, s, b, DEV, r), qw.win_layers(moved, ctx, s, b, DEV, r))
    pos = qw.pos_layers(al, ctx, a.config, b.config, b, DEV, r)
    assert same_layers(hybrid_layers(moved, ctx, recent_start(len(ctx), r), b, DEV, r), pos)
    with pytest.raises(ValueError):
        hybrid_layers(moved, ctx, len(ctx), b, DEV, r)


def test_locator_matches_qw_estimate():
    a, _ = models()
    ctx, r = rand_ids(120, 7), 32
    al = export_cache(prefill(a, ctx, DEV)[0])
    qs = [rand_ids(6, 10 + i) for i in range(6)]
    sel = [0, 2]
    for variant in ("raw", "contrast"):
        loc = QueryWindowLocator(LocatorConfig(tuple(sel), variant, stride=8, sink=4), r)
        atts = loc.attentions(a, al, qs, DEV)
        ref_atts = torch.stack([qw.normalise(qw.question_attention(a, al, q, DEV)[0]) for q in qs])
        assert torch.equal(atts, ref_atts)
        old = qw.STRIDE
        qw.STRIDE = 8
        try:
            sc = qw.variant_scores(ref_atts, variant)[:, sel].sum(1)
            ref = [qw.best_start(sc[i], r, qw.starts_for(len(ctx), r)) for i in range(len(qs))]
        finally:
            qw.STRIDE = old
        assert loc.locate(atts) == ref
    with pytest.raises(ValueError):
        QueryWindowLocator(LocatorConfig((0,), "contrast"), r).locate(atts[:1])
    # a reference question makes contrast usable for a single question
    assert len(QueryWindowLocator(LocatorConfig((0,), "contrast", 8), r).locate(atts[:1], atts[1:2])) == 1


def test_profile_rule_matches_qw_selection():
    torch.manual_seed(11)
    n_layers, r = 5, 64
    store = []
    for _ in range(4):
        n = 400
        atts = qw.normalise(torch.rand(6, n_layers, n))
        spans = []
        for qi in range(6):
            lo = int(torch.randint(0, n - 80, (1,)))
            atts[qi, 1, lo:lo + 60] += 0.05  # layer 1 points at the evidence, the others are noise
            atts[qi, 3, lo:lo + 60] += 0.02
            spans.append((lo, lo + 60))
        store.append((qw.normalise(atts), spans, n))
    cfg_, rep = profile_locator(store, r, n_layers, n_select=2, stride=256)
    assert set(cfg_.layers) == {1, 3}
    # same rule written out as in run_kv_handoff_qw.main (profile stage)
    for v in ("raw", "contrast"):
        rates = []
        for li in range(n_layers):
            h = [qw.covers(qw.best_start(qw.variant_scores(at, v)[qi, li], r, qw.starts_for(n, r)), r, sp[qi])
                 for at, sp, n in store for qi in range(6)]
            rates.append(sum(h) / len(h))
        assert rates == rep["layer_hit_rates"][v]
    assert LocatorConfig.from_dict(cfg_.to_dict()) == cfg_


def test_pipeline_answers_equal_qw_modes():
    a, b = models()
    ctx, r = rand_ids(90, 20), 24
    qs = [rand_ids(5, 30 + i) for i in range(4)]
    sfx = [q + [7, 8] for q in qs]
    loc = QueryWindowLocator(LocatorConfig((0, 1), "contrast", stride=8), r)
    p = OneReadManyAnswer(a, {"b": b}, r=r, locator=loc, device=DEV, eos_ids=EOS)
    shared = p.read(ctx)
    al = export_cache(prefill(a, ctx, DEV)[0])
    assert same_layers(shared.layers, al)
    reqs = [Request("b", s, locate_ids=q, max_new=5) for s, q in zip(sfx, qs)]
    # K1 and POS: one shared cache per receiver
    k1, _ = p.answer(shared, reqs, "K1")
    moved = handoff(al, a.config, b.config, rerotate=True)
    assert [x.tokens for x in k1] == [generate(b, import_cache(moved), s, DEV, 5) for s in sfx]
    pos, t = p.answer(shared, reqs, "POS")
    pl = qw.pos_layers(al, ctx, a.config, b.config, b, DEV, r)
    assert [x.tokens for x in pos] == [generate(b, import_cache(pl), s, DEV, 5) for s in sfx]
    assert all(x.shared_with == 4 and x.window_start == len(ctx) - r for x in pos)
    assert set(t) == {"read", "rerotate", "locate", "recompute", "decode", "total"} and t["locate"] == 0
    # WIN: per-question windows from the locator, identical to recomputing each window separately
    win, t = p.answer(shared, reqs, "WIN")
    starts = loc.locate(loc.attentions(a, al, qs, DEV))
    assert [x.window_start for x in win] == starts
    assert [x.tokens for x in win] == [generate(b, import_cache(qw.win_layers(moved, ctx, s, b, DEV, r)), q, DEV, 5)
                                       for s, q in zip(starts, sfx)]
    assert t["locate"] > 0
    # fixed (oracle) start overrides the locator; s = n - r reproduces POS
    fixed = [Request("b", s, start=len(ctx) - r, max_new=5) for s in sfx]
    assert [x.tokens for x in p.answer(shared, fixed, "WIN")[0]] == [x.tokens for x in pos]


def test_grouping_and_two_receivers():
    a, b = models()
    torch.manual_seed(2)
    c = Qwen3ForCausalLM(cfg(1e6)).eval()
    ctx, r = rand_ids(70, 40), 20
    p = OneReadManyAnswer(a, {"b": b, "c": c}, r=r, device=DEV, eos_ids=EOS)
    shared = p.read(ctx)
    sfx = [rand_ids(4, 50 + i) for i in range(4)]
    reqs = [Request("b", sfx[0], start=8), Request("c", sfx[1], start=8), Request("b", sfx[2], start=8),
            Request("b", sfx[3], start=16)]
    out, _ = p.answer(shared, reqs, "WIN")
    assert [x.shared_with for x in out] == [2, 1, 2, 1]
    for rq, x in zip(reqs, out):
        m = {"b": b, "c": c}[rq.receiver]
        ref = hybrid_layers(handoff(shared.layers, a.config, m.config), ctx, rq.start, m, DEV, r)
        assert x.tokens == greedy_decode(m, ref, rq.suffix_ids, DEV, rq.max_new, EOS)
    assert set(shared.moved) == {"b", "c"}


def test_receiver_baseline_and_errors():
    a, b = models()
    ctx = rand_ids(30, 60)
    sfx = [rand_ids(3, 61)]
    ans, t = receiver_read_baseline(b, ctx, sfx, DEV, max_new=4, eos_ids=EOS)
    assert ans == [generate(b, prefill(b, ctx, DEV)[0], sfx[0], DEV, 4)] and t["total"] >= t["read"]
    p = OneReadManyAnswer(a, {"b": b}, r=8, device=DEV)
    with pytest.raises(ValueError):
        p.answer(p.read(ctx), [Request("b", sfx[0])], "WIN")  # no locator, no fixed start
    with pytest.raises(ValueError):
        OneReadManyAnswer(a, {"b": b}, r=8, locator=QueryWindowLocator(LocatorConfig((0,)), 16))
    assert window_starts(1000, 256, 256) == [0, 256, 512, 744]


def test_reference_prompt_enables_single_question_contrast_and_is_cached():
    a, b = models()
    ctx, r = rand_ids(80, 70), 16
    loc = QueryWindowLocator(LocatorConfig((0, 1), "contrast", stride=8), r)
    p = OneReadManyAnswer(a, {"b": b}, r=r, locator=loc, device=DEV, eos_ids=EOS)
    shared = p.read(ctx)
    q, ref = rand_ids(5, 71), [rand_ids(6, 72)]
    rq = [Request("b", q + [1], locate_ids=q, max_new=3)]
    with pytest.raises(ValueError):
        p.answer(shared, rq, "WIN")
    out, _ = p.answer(shared, rq, "WIN", reference_ids=ref)
    atts = loc.attentions(a, shared.layers, [q], DEV)
    ref_atts = loc.attentions(a, shared.layers, ref, DEV)
    assert torch.equal(shared.reference_atts, ref_atts)
    assert out[0].window_start == loc.locate(atts, ref_atts)[0]
    cached = shared.reference_atts
    p.answer(shared, rq, "WIN", reference_ids=ref)
    assert shared.reference_atts is cached


def test_layer_and_deviation_baselines_match_experiment_code():
    import run_kv_handoff_ds as ds
    import run_kv_handoff_ext as ext
    from latentbridge.oneread import deviation_layers, layer_window_layers, matched_layers, selective_recompute

    a, b = models(layers=4)
    ctx, r = rand_ids(60, 80), 12
    cache, hidden = ds.prefill_with_hidden(a, ctx, DEV)
    al = export_cache(cache)
    moved = handoff(al, a.config, b.config, rerotate=True)
    k = matched_layers(4, r, len(ctx))
    assert k == 1
    ref = export_cache(ds.build_cache(al, hidden, a.config, b.config, b, DEV, start=2, k=2))
    assert same_layers(layer_window_layers(moved, hidden[2], 2, 2, b), ref)
    sel = [3, 10, 40, 59]
    assert same_layers(selective_recompute(b, moved, ctx, sel, DEV),
                       ext.selective_recompute(b, [(x.clone(), y.clone()) for x, y in moved], ctx, sel, DEV))
    mine, picked = deviation_layers(b, moved, ctx, r, DEV)
    picked_ref, base = ext.deviation_select(b, [(x.clone(), y.clone()) for x, y in moved], ctx, r, DEV)
    assert picked == picked_ref
    assert same_layers(mine, ext.selective_recompute(b, base, ctx, picked_ref, DEV))


def test_selective_recompute_qwen2_all_tokens_equals_prefill():
    """Recomputing every position reproduces the receiver's own prefill (Qwen2-style attention)."""
    torch.manual_seed(5)
    c = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, max_position_embeddings=4096,
                    rope_parameters={"rope_theta": 1e6, "rope_type": "default"})
    m = Qwen2ForCausalLM(c).eval()
    from latentbridge.oneread import selective_recompute
    ctx = rand_ids(20, 81)
    own = export_cache(prefill(m, ctx, DEV)[0])
    junk = [(torch.randn_like(k), torch.randn_like(v)) for k, v in own]
    out = selective_recompute(m, junk, ctx, list(range(20)), DEV)
    for (k, v), (ok, ov) in zip(out, own):
        assert torch.allclose(k, ok, atol=1e-5) and torch.allclose(v, ov, atol=1e-5)


def test_qx_sender_read_hook_equals_hidden_states_and_sessions():
    import run_kv_handoff_ds as ds
    import run_kv_handoff_qx as qx

    a, _ = models(layers=4)
    ctx = rand_ids(30, 90)
    cache, hidden = ds.prefill_with_hidden(a, ctx, DEV)
    for kl in (0, 2, 3):
        layers, h = qx.sender_read(a, ctx, DEV, kl)
        assert torch.equal(h, hidden[kl]) and same_layers(layers, export_cache(cache))
    assert qx.hit(0, 100, (50, 400)) and not qx.hit(0, 100, (60, 400)) and qx.hit(10, 100, (0, 50))
    assert qx.parse_choice(' B"}') == "B" and qx.parse_choice("x") is None


def test_qx_quality_sessions_deterministic_unique_and_spans():
    import run_kv_handoff_qx as qx

    class Tok:  # one token per character keeps the test fast and spans checkable
        def encode(self, s, add_special_tokens=False):
            return [ord(c) % 997 for c in s]

    arts = [f"article {i} " + "x" * (300 + 50 * i) for i in range(8)]
    qs = {a: [{"qi": j, "question": f"q{j}", "options": list("wxyz"), "gold": "ABCD"[j % 4], "hard": False}
              for j in range(3)] for a in arts}
    s1 = qx.quality_sessions(Tok(), 6, 7, 1600, data=(arts, qs), margin=100)
    s2 = qx.quality_sessions(Tok(), 6, 7, 1600, data=(arts, qs), margin=100)
    assert s1 == s2
    used = [(d["article_id"], d["qi"]) for s in s1 for d in s["docs"]]
    assert len(used) == len(set(used))
    for s in s1:
        assert len(s["ids"]) <= 1600 - 100 and len({d["article_id"] for d in s["docs"]}) == len(s["docs"])
        for d in s["docs"]:
            lo, hi = d["span"]
            assert s["ids"][lo:hi] == Tok().encode(arts[d["article_id"]])


def test_qx_profile_answer_length_is_d1_length():
    src = (Path(__file__).resolve().parents[1] / "scripts/run_kv_handoff_qx.py").read_text()
    assert '(8 if a.task == "quality" and a.stage == "eval" else 48)' in src


def test_qx_own_read_equals_full_logits_prefill():
    import run_kv_handoff_qx as qx

    a, b = models()
    ctx = rand_ids(40, 95)
    for m in (a, b):
        assert same_layers(qx.own_read(m, ctx, DEV), export_cache(prefill(m, ctx, DEV)[0]))
