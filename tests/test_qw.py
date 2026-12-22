import sys
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from latentbridge.kv_handoff import export_cache, handoff, import_cache  # noqa: E402
from run_kv_handoff_d1 import prefill  # noqa: E402
from run_kv_handoff_qw import (best_start, covers, gold_start, normalise, pos_layers, question_attention,  # noqa: E402
                               starts_for, variant_scores, win_layers)


def cfg(theta):
    return Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=8, max_position_embeddings=4096,
                       rope_parameters={"rope_theta": theta, "rope_type": "default"})


def models():
    torch.manual_seed(0)
    a = Qwen3ForCausalLM(cfg(5e6)).eval()
    torch.manual_seed(1)
    b = Qwen3ForCausalLM(cfg(1e6)).eval()
    return a, b


def test_question_attention_matches_hf_forward():
    a, _ = models()
    ctx = torch.randint(0, 97, (40,)).tolist()
    q = torch.randint(0, 97, (7,)).tolist()
    layers = export_cache(prefill(a, ctx, torch.device("cpu"))[0])
    att, h = question_attention(a, layers, q, torch.device("cpu"))
    ref = a(input_ids=torch.tensor([q]), past_key_values=import_cache(layers), use_cache=True).logits[0]
    mine = a.lm_head(a.model.norm(h))[0]
    assert torch.allclose(mine, ref, atol=1e-4)
    assert att.shape == (3, 40) and torch.all(att.sum(-1) < 1 + 1e-5) and torch.all(att >= 0)
    # manual attention probabilities equal eager attention weights restricted to the context
    a.config._attn_implementation = "eager"
    out = a(input_ids=torch.tensor([q]), past_key_values=import_cache(layers), use_cache=True, output_attentions=True)
    for li, w in enumerate(out.attentions):
        assert torch.allclose(att[li], w[0, :, :, :40].mean((0, 1)), atol=1e-5)


def test_win_at_end_equals_pos_and_middle_window_layout():
    a, b = models()
    dev = torch.device("cpu")
    ctx = torch.randint(0, 97, (50,)).tolist()
    al = export_cache(prefill(a, ctx, dev)[0])
    r = 16
    pos = pos_layers(al, ctx, a.config, b.config, b, dev, r)
    moved = handoff(al, a.config, b.config, rerotate=True)
    win = win_layers(moved, ctx, len(ctx) - r, b, dev, r)
    assert all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(pos, win))
    s = 10
    mid = win_layers(moved, ctx, s, b, dev, r)
    head = import_cache([(k[:, :, :s].contiguous(), v[:, :, :s].contiguous()) for k, v in moved])
    ref = export_cache(prefill(b, ctx[s:s + r], dev, head)[0])
    for (k, v), (mk, mv), (rk, rv) in zip(mid, moved, ref):
        assert k.shape[2] == 50
        assert torch.equal(k[:, :, :s], mk[:, :, :s]) and torch.equal(k[:, :, s + r:], mk[:, :, s + r:])
        assert torch.allclose(k[:, :, s:s + r], rk[:, :, s:s + r]) and torch.allclose(v[:, :, s:s + r], rv[:, :, s:s + r])
    win0 = win_layers(moved, ctx, 0, b, dev, r)
    assert win0[0][0].shape[2] == 50


def test_window_helpers():
    assert starts_for(1000, 256) == [0, 256, 512, 744]
    assert starts_for(100, 256) == [0]
    sc = torch.zeros(1000)
    sc[600:650] = 1
    assert best_start(sc, 256, starts_for(1000, 256)) == 512
    assert covers(512, 256, (600, 650)) and not covers(0, 256, (600, 650))
    assert covers(500, 100, (550, 650)) and not covers(500, 100, (560, 660))
    assert gold_start((600, 650), 1000, 256) == 497 and gold_start((990, 1000), 1000, 256) == 744
    att = normalise(torch.rand(2, 3, 20))
    assert torch.allclose(att.sum(-1), torch.ones(2, 3)) and torch.all(att[..., :4] == 0)
    c = variant_scores(att, "contrast")
    assert torch.allclose(c.sum(0), torch.zeros(3, 20), atol=1e-6)
