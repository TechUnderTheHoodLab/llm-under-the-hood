"""Part 6: config arithmetic, budgets, MinHash and the schedule (no download), plus a few real training steps."""

import math

import numpy as np
import pytest

from llm_lab import pretrain

QWEN3_06B = {
    "vocab_size": 151936,
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "tie_word_embeddings": True,
}


def test_param_formula_matches_qwen3_06b():
    assert pretrain.param_formula(QWEN3_06B)["total"] == 596_049_920


def test_rope_wavelength():
    assert round(pretrain.rope_wavelength(10000, 2)) == round(2 * math.pi)
    assert pretrain.rope_wavelength(1e6, 128) > pretrain.rope_wavelength(1e4, 128)


def test_budget_and_memory():
    b = pretrain.compute_budget(
        ({"model": "x", "params": 1e9, "active": 1e9, "tokens": 2e10, "gpu_hours": 1e3, "gpu": "g"},), 1000
    )[0]
    assert b["flops"] == 1.2e20 and b["tokens_per_param"] == 20
    m = pretrain.training_memory(1e9)
    assert m["adamw_bytes"] == 16 and m["muon_bytes"] == 12


def test_minhash_estimates_jaccard():
    a = pretrain._shingles(" ".join(f"w{i}" for i in range(200)))
    b = pretrain._shingles(" ".join(f"w{i}" for i in range(20, 220)))
    est = float(np.mean(pretrain.minhash(a, 256) == pretrain.minhash(b, 256)))
    assert abs(est - pretrain.jaccard(a, b)) < 0.1


def test_dedup_finds_exact_and_near():
    base = "the cat sat on the mat and looked at the dog who ran around the big green tree in the park all day long"
    d = pretrain.dedup([base, base, base.replace("long", "short"), "a completely different story about a red boat"])
    assert d["exact_duplicates"] == 1 and d["near_duplicate_pairs"] == 1


def test_schedule():
    assert pretrain.lr_at(0, 100, 1.0, 10) == pytest.approx(0.1)
    assert pretrain.lr_at(10, 100, 1.0, 10) == pytest.approx(1.0)
    assert pretrain.lr_at(100, 100, 1.0, 10) == pytest.approx(0.1)


def test_a_few_steps_lower_the_loss():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    text = ["Once upon a time there was a little cat. The cat liked to play in the sun."] * 50
    tok = pretrain.train_tokenizer(text, 300)
    ids = pretrain.encode_corpus(tok, text)
    c = pretrain.mini_config(
        tok.get_vocab_size(),
        tok.token_to_id(pretrain.EOS),
        hidden_size=64,
        intermediate_size=192,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=64,
    )
    m = pretrain.build(c)
    r = pretrain.train(m, ids, ids, steps=30, batch=4, seq=32, lr=3e-3, warmup=3, log_every=1)
    assert r["curve"][-1][1] < r["curve"][0][1] - 1


def test_planted_dedup_catches_exact_and_matches_theory():
    """Exact copies are always removed; candidate share follows 1 - (1 - J^r)^b."""
    rng = np.random.default_rng(1)
    vocab = [f"w{i}" for i in range(3000)]
    stories = [" ".join(rng.choice(vocab, 120)) for _ in range(150)]
    r = pretrain.planted_dedup(stories, n_base=150, rates=(0.02, 0.3), per_rate=20, n_exact=10)
    exact, light, heavy = r["by_rate"]
    assert exact["removed_share"] == 1.0
    assert light["candidate_share"] >= 0.9
    assert heavy["removed_share"] == 0.0
    assert r["false_removed"] == 0
