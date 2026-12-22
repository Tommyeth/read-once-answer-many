import copy

import pytest
import torch

from latentbridge.kv_handoff import (
    cache_nbytes,
    check_compatible,
    export_cache,
    geometry,
    handoff,
    import_cache,
    rerotate_keys,
)

transformers = pytest.importorskip("transformers")
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402


def tiny_config(theta=1_000_000.0, **overrides):
    kwargs = dict(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        rope_parameters={"rope_theta": theta, "rope_type": "default"},
        attn_implementation="eager",
    )
    kwargs.update(overrides)
    return Qwen3Config(**kwargs)


def tiny_pair(theta_a, theta_b):
    torch.manual_seed(0)
    model_a = Qwen3ForCausalLM(tiny_config(theta_a)).eval()
    model_b = Qwen3ForCausalLM(tiny_config(theta_b)).eval()
    model_b.load_state_dict(copy.deepcopy(model_a.state_dict()))
    return model_a, model_b


def prefill(model, ids):
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    return out


def test_geometry_reads_rope_parameters():
    g = geometry(tiny_config(5_000_000.0))
    assert (g.num_layers, g.num_kv_heads, g.head_dim) == (3, 2, 16)
    assert g.rope_theta == 5_000_000.0 and g.rope_type == "default"


def test_check_compatible_rejects_geometry_mismatch():
    with pytest.raises(ValueError, match="num_kv_heads"):
        check_compatible(tiny_config(), tiny_config(num_key_value_heads=4))
    with pytest.raises(ValueError, match="num_layers"):
        check_compatible(tiny_config(), tiny_config(num_hidden_layers=2))


def test_check_compatible_rejects_non_default_rope():
    scaled = tiny_config(rope_parameters={"rope_theta": 1e6, "rope_type": "linear", "factor": 2.0})
    with pytest.raises(NotImplementedError):
        check_compatible(tiny_config(), scaled)


def test_rerotate_same_theta_is_identity_and_roundtrip_is_close():
    keys = torch.randn(1, 2, 40, 16, dtype=torch.float32)
    assert torch.equal(rerotate_keys(keys, 1e6, 1e6), keys)
    there = rerotate_keys(keys, 1e6, 5e6)
    back = rerotate_keys(there, 5e6, 1e6)
    assert not torch.allclose(there, keys)
    assert torch.allclose(back, keys, atol=1e-5)
    # Rotation preserves per-pair norms.
    assert torch.allclose(there.norm(dim=-1), keys.norm(dim=-1), atol=1e-4)


def test_rerotate_respects_position_offset():
    keys = torch.randn(1, 2, 10, 16)
    full = rerotate_keys(torch.cat([torch.randn(1, 2, 5, 16), keys], dim=2), 1e6, 5e6)[:, :, 5:]
    offset = rerotate_keys(keys, 1e6, 5e6, position_offset=5)
    # Same keys at positions 5..14 must get the same rotation either way.
    assert torch.allclose(full, rerotate_keys(keys, 1e6, 5e6, position_offset=5))
    assert torch.allclose(offset, full)


def test_layer0_keys_match_destination_exactly_after_rerotation():
    """With identical weights, layer-0 K/V depend only on embeddings and RoPE, so K1 must be exact there."""
    model_a, model_b = tiny_pair(1_000_000.0, 5_000_000.0)
    ids = torch.randint(0, 97, (1, 48))
    cache_a = export_cache(prefill(model_a, ids).past_key_values)
    cache_b = export_cache(prefill(model_b, ids).past_key_values)
    moved = handoff(cache_a, model_a.config, model_b.config, rerotate=True)
    naive = handoff(cache_a, model_a.config, model_b.config, rerotate=False)
    assert torch.allclose(moved[0][0], cache_b[0][0], atol=1e-5)
    assert torch.allclose(moved[0][1], cache_b[0][1], atol=1e-6)
    assert not torch.allclose(naive[0][0], cache_b[0][0], atol=1e-3)


def test_export_import_roundtrip_preserves_next_token_logits():
    model_a, _ = tiny_pair(1_000_000.0, 1_000_000.0)
    ids = torch.randint(0, 97, (1, 32))
    nxt = torch.randint(0, 97, (1, 1))
    out = prefill(model_a, ids)
    layers = export_cache(out.past_key_values)
    with torch.no_grad():
        direct = model_a(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True).logits
        restored = model_a(input_ids=nxt, past_key_values=import_cache(layers), use_cache=True).logits
    assert torch.allclose(direct, restored, atol=1e-6)
    assert cache_nbytes(layers) == 3 * 2 * (1 * 2 * 32 * 16) * 4


def test_handoff_rejects_wrong_layer_count():
    model_a, model_b = tiny_pair(1e6, 5e6)
    layers = export_cache(prefill(model_a, torch.randint(0, 97, (1, 8))).past_key_values)
    with pytest.raises(ValueError, match="layers"):
        handoff(layers[:2], model_a.config, model_b.config)


def _scripts_path():
    import sys
    from pathlib import Path
    p = str(Path(__file__).resolve().parents[1] / "scripts")
    if p not in sys.path:
        sys.path.insert(0, p)


def test_layer_window_recompute_is_exact_for_identical_models():
    """DroidSpeak-style window recompute must reproduce a full prefill when A and B are the same model."""
    _scripts_path()
    from run_kv_handoff_ds import build_cache, prefill_with_hidden

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(tiny_config(1e6, num_hidden_layers=5)).eval()
    ids = torch.randint(0, 97, (60,)).tolist()
    q = torch.randint(0, 97, (5,)).tolist()
    dev = torch.device("cpu")
    with torch.no_grad():
        full = model(input_ids=torch.tensor([ids + q])).logits[0, -1]
    cache, hidden = prefill_with_hidden(model, ids, dev)
    layers = export_cache(cache)
    for start, k in ((0, 2), (2, 2), (3, 2), (1, 4)):
        c = build_cache(layers, hidden, model.config, model.config, model, dev, start=start, k=k)
        with torch.no_grad():
            got = model(input_ids=torch.tensor([q]), past_key_values=c, use_cache=True).logits[0, -1]
        assert torch.allclose(full, got, atol=1e-5), (start, k)


def test_layer_window_plus_recent_recompute_is_exact_for_identical_models():
    _scripts_path()
    from run_kv_handoff_ds import build_cache, prefill_with_hidden

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(tiny_config(1e6, num_hidden_layers=5)).eval()
    ids = torch.randint(0, 97, (60,)).tolist()
    q = torch.randint(0, 97, (5,)).tolist()
    dev = torch.device("cpu")
    with torch.no_grad():
        full = model(input_ids=torch.tensor([ids + q])).logits[0, -1]
    cache, hidden = prefill_with_hidden(model, ids, dev)
    layers = export_cache(cache)
    split = 40
    c = build_cache(layers, hidden, model.config, model.config, model, dev, start=1, k=2, n_tokens=split)
    with torch.no_grad():
        model(input_ids=torch.tensor([ids[split:]]), past_key_values=c, use_cache=True)
        got = model(input_ids=torch.tensor([q]), past_key_values=c, use_cache=True).logits[0, -1]
    assert torch.allclose(full, got, atol=1e-5)


def test_layer_window_recompute_changes_cache_for_different_models():
    _scripts_path()
    from run_kv_handoff_ds import build_cache, prefill_with_hidden

    model_a, model_b = tiny_pair(1e6, 5e6)
    torch.manual_seed(3)
    for p in model_b.parameters():
        p.data += 0.05 * torch.randn_like(p)
    ids = torch.randint(0, 97, (40,)).tolist()
    dev = torch.device("cpu")
    cache, hidden = prefill_with_hidden(model_a, ids, dev)
    layers = export_cache(cache)
    plain = export_cache(build_cache(layers, hidden, model_a.config, model_b.config, model_b, dev))
    mixed = export_cache(build_cache(layers, hidden, model_a.config, model_b.config, model_b, dev, start=1, k=1))
    assert torch.allclose(plain[0][0], mixed[0][0]) and torch.allclose(plain[2][0], mixed[2][0])
    assert not torch.allclose(plain[1][0], mixed[1][0])


def test_rotate_unrotate_roundtrip_and_matches_rerotate():
    from latentbridge.kv_handoff import rotate_keys
    keys = torch.randn(1, 2, 30, 16, dtype=torch.float64)
    pre = rotate_keys(keys, 1e6, sign=-1)
    assert torch.allclose(rotate_keys(pre, 1e6, sign=1), keys, atol=1e-10)
    assert torch.allclose(rotate_keys(pre, 5e6, sign=1), rerotate_keys(keys, 1e6, 5e6), atol=1e-10)


def test_thinking_template_detection():
    _scripts_path()
    from run_kv_handoff_d1r import uses_thinking_template

    class T:
        def __init__(self, t):
            self.chat_template = t
    assert uses_thinking_template(T("{% if enable_thinking %}"))
    assert uses_thinking_template(T("<|im_start|>assistant\n<think>\n"))
    assert not uses_thinking_template(T("<|im_start|>assistant\n"))


def _logits_after(model, cache, q):
    with torch.no_grad():
        return model(input_ids=torch.tensor([q]), past_key_values=cache, use_cache=True).logits[0, -1]


def test_selective_recompute_exact_for_identical_models():
    _scripts_path()
    from run_kv_handoff_ext import selective_recompute
    from run_kv_handoff_d1 import prefill

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(tiny_config(1e6, attn_implementation="sdpa")).eval()
    ids = torch.randint(0, 97, (50,)).tolist()
    q = torch.randint(0, 97, (4,)).tolist()
    dev = torch.device("cpu")
    full = _logits_after(model, prefill(model, ids, dev)[0], q)
    layers = export_cache(prefill(model, ids, dev)[0])
    for sel in ([0, 3, 7, 49], list(range(10, 30)), list(range(50))):
        got = _logits_after(model, import_cache(selective_recompute(model, [(k.clone(), v.clone()) for k, v in layers],
                                                                     ids, sel, dev)), q)
        assert torch.allclose(full, got, atol=1e-4), sel


def test_selective_recompute_of_recent_tokens_equals_k3_path():
    _scripts_path()
    from run_kv_handoff_ext import selective_recompute
    from run_kv_handoff_d1 import prefill

    model_a, model_b = tiny_pair(1e6, 5e6)
    torch.manual_seed(3)
    for p in model_b.parameters():
        p.data += 0.05 * torch.randn_like(p)
    model_b.config._attn_implementation = "sdpa"
    ids = torch.randint(0, 97, (48,)).tolist()
    q = torch.randint(0, 97, (4,)).tolist()
    dev = torch.device("cpu")
    a_layers = export_cache(prefill(model_a, ids, dev)[0])
    split = 30
    head = [(k[:, :, :split], v[:, :, :split]) for k, v in a_layers]
    c = import_cache(handoff(head, model_a.config, model_b.config))
    c, _ = prefill(model_b, ids[split:], dev, c)
    k3 = _logits_after(model_b, c, q)
    moved = handoff(a_layers, model_a.config, model_b.config)
    cb = _logits_after(model_b, import_cache(selective_recompute(model_b, moved, ids, list(range(split, 48)), dev)), q)
    assert torch.allclose(k3, cb, atol=1e-4)


def test_linear_fit_recovers_identity_for_identical_models():
    _scripts_path()
    from run_kv_handoff_ext import LinearKV, fit_linear
    from latentbridge.kv_handoff import geometry

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(tiny_config(1e6)).eval()
    docs = [torch.randint(0, 97, (120,)).tolist() for _ in range(3)]
    dev = torch.device("cpu")
    maps = fit_linear(model, model, model.config, model.config, docs, dev, lam=1e-8)
    g = geometry(model.config)
    lin = LinearKV(maps, g.rope_theta, g.rope_theta)
    from run_kv_handoff_d1 import prefill
    layers = export_cache(prefill(model, docs[0], dev)[0])
    mapped = lin.apply(layers)
    for (k, v), (mk, mv) in zip(layers, mapped):
        assert torch.allclose(k, mk, atol=1e-3) and torch.allclose(v, mv, atol=1e-3)


def test_ada_strategies_exact_for_identical_models():
    _scripts_path()
    from run_kv_handoff_ada import strategy_cache, nearest_k, matched_k, half_k
    from run_kv_handoff_ds import prefill_with_hidden

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(tiny_config(1e6, num_hidden_layers=6)).eval()
    ids = torch.randint(0, 97, (64,)).tolist()
    q = torch.randint(0, 97, (5,)).tolist()
    dev = torch.device("cpu")
    with torch.no_grad():
        full = model(input_ids=torch.tensor([ids + q])).logits[0, -1]
    cache, hidden = prefill_with_hidden(model, ids, dev)
    layers = export_cache(cache)
    r, n_layers = 16, 6
    windows = {k: 1 for k in range(1, 7)}
    for name in ("K1", "POS", "LAYER", "MIX"):
        c = strategy_cache(name, layers, hidden, ids, model.config, model.config, model, dev, r, n_layers,
                           {k: min(s, n_layers - k) for k, s in windows.items()})
        got = _logits_after(model, c, q)
        assert torch.allclose(full, got, atol=1e-5), name
    assert matched_k(36, 4096, 11300) == 13 and half_k(36, 4096, 11300) == 6
    assert nearest_k(9, {4: 0, 8: 0, 12: 0}) == 8 and nearest_k(10, {8: 0, 12: 0}) == 8
