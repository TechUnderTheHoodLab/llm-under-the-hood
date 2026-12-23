"""Part 5 maths: tiled attention, linear attention, routing, config arithmetic and quantization formats."""

import numpy as np

from llm_lab import kernels, quant


def test_flash_attention_matches_standard():
    q, k, v = np.random.default_rng(0).normal(size=(3, 200, 16))
    for tile in (16, 64, 256):
        assert np.abs(kernels.attention(q, k, v) - kernels.flash_attention(q, k, v, tile)).max() < 1e-12


def test_online_softmax_walk():
    w = kernels.online_softmax_walk([2.0, 1.0, 0.5, 4.0, 3.0, 1.5], 3)
    assert w["max_diff"] < 1e-12
    assert w["steps"][1]["max"] == 4.0 and w["steps"][1]["rescale_old"] < 1


def test_linear_attention_forms_agree_and_state_is_fixed():
    q, k, v = np.random.default_rng(1).normal(size=(3, 120, 8))
    out, n = kernels.linear_attention_recurrent(q, k, v)
    assert np.allclose(out, kernels.linear_attention_parallel(q, k, v))
    _, n2 = kernels.linear_attention_recurrent(q[:10], k[:10], v[:10])
    assert n == n2 == 8 * 8 + 8


def test_gated_delta_recalls_a_stored_pair():
    d = 16
    rng = np.random.default_rng(2)
    k = np.eye(d)[:3]
    v = rng.normal(size=(3, d))
    _out, S = kernels.gated_delta(k, k, v, alpha=np.ones(3), beta=np.ones(3))
    assert np.allclose(S @ k[0], v[0]) and S.shape == (d, d)  # orthogonal keys, beta 1: exact recall


def test_route_picks_top_k_and_normalises():
    h = np.array([[1.0, 0.0], [0.0, 1.0]])
    w = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    idx, wt = kernels.route(h, w, 2)
    assert idx[0, 0] == 0 and idx[1, 0] == 1
    assert np.allclose(wt.sum(axis=1), 1)


def test_config_arithmetic():
    gqa = {"num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128}
    assert kernels.kv_bytes_per_token(gqa)["bytes"] == 114688
    mla = {
        "num_hidden_layers": 61,
        "num_attention_heads": 128,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "qk_nope_head_dim": 128,
        "v_head_dim": 128,
    }
    assert kernels.kv_bytes_per_token(mla)["bytes"] == 61 * 576 * 2
    hyb = {
        **gqa,
        "num_key_value_heads": 2,
        "full_attention_interval": 4,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
    }
    assert kernels.kv_bytes_per_token(hyb)["full_layers"] == 7
    assert kernels.linear_state_bytes(hyb) == 21 * 4 * 8 * 8 * 4


def test_quant_bits_and_roundtrip():
    w = np.random.default_rng(3).normal(size=(8, 256)).astype(np.float32)
    f8, f4 = quant.FORMATS[1], quant.FORMATS[5]
    assert quant.bits_per_weight(f8, 256) == 8.5 and quant.bits_per_weight(f4, 256) == 4.5
    e8 = quant.error(w, quant.roundtrip(w, f8))["rel_rmse"]
    e4 = quant.error(w, quant.roundtrip(w, f4))["rel_rmse"]
    assert e8 < 0.01 < e4 < 0.15
    q, s, _ = quant.quantize(w, f4)
    assert q.min() >= -7 and q.max() <= 7 and s.shape == (64, 1)


def test_asymmetric_handles_offset_blocks():
    w = (np.random.default_rng(4).random((4, 32)) + 5).astype(np.float32)  # all weights in [5, 6]
    sym = quant.error(w, quant.roundtrip(w, quant.Format("s", 4, 32, True)))["rel_rmse"]
    asym = quant.error(w, quant.roundtrip(w, quant.Format("a", 4, 32, False)))["rel_rmse"]
    assert asym < sym


def test_awq_alpha_zero_is_plain_quantization():
    rng = np.random.default_rng(5)
    w = rng.normal(size=(16, 128)).astype(np.float32)
    x = rng.normal(size=(10, 128)).astype(np.float32)
    f = quant.Format("g", 4, 128, False)
    plain = quant.error(x @ w.T, x @ quant.roundtrip(w, f).T)["rel_rmse"]
    assert abs(quant.awq_error(w, x, f, 0.0) - plain) < 1e-5
