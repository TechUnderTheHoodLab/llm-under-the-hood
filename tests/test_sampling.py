"""Sampling rules, the speculative acceptance rule and the serving maths (no model needed)."""

import numpy as np

from llm_lab import sampling as s

P = np.array([0.5, 0.2, 0.15, 0.1, 0.05])


def test_temperature_zero_is_greedy_and_high_temperature_flattens():
    logits = np.log(P)
    assert s.softmax(logits, 0)[0] == 1.0
    assert np.allclose(s.softmax(logits, 1.0), P)
    assert s.entropy_bits(s.softmax(logits, 2.0)) > s.entropy_bits(P) > s.entropy_bits(s.softmax(logits, 0.5))


def test_truncation_rules():
    assert np.count_nonzero(s.top_k(P, 2)) == 2
    assert np.count_nonzero(s.top_p(P, 0.7)) == 2  # 0.5 + 0.2 reaches 0.7
    assert np.count_nonzero(s.top_p(P, 0.71)) == 3
    assert np.count_nonzero(s.min_p(P, 0.3)) == 3  # keeps p >= 0.15
    for q in (s.top_k(P, 3), s.top_p(P, 0.9), s.min_p(P, 0.1)):
        assert np.isclose(q.sum(), 1.0)


def test_repetition_penalty_lowers_seen_tokens_both_signs():
    out = s.repetition_penalty(np.array([2.0, -1.0, 3.0]), [0, 1], 2.0)
    assert out.tolist() == [1.0, -2.0, 3.0]


def test_speculative_rule_reproduces_the_target_distribution():
    rng = np.random.default_rng(0)
    p = np.array([0.6, 0.3, 0.1])
    q = np.array([0.2, 0.3, 0.5])  # a poor draft on purpose
    counts = np.zeros(3)
    n = 200_000
    for x in rng.choice(3, size=n, p=q):
        counts[s.accept_or_resample(p, q, int(x), rng)[1]] += 1
    assert np.abs(counts / n - p).max() < 0.005


def test_continuous_batching_never_slower_and_paged_wastes_under_one_block():
    lengths = [5, 50, 7, 40, 3, 60, 8, 9]
    static = s.serve_queue(lengths, 4, continuous=False)
    cont = s.serve_queue(lengths, 4, continuous=True)
    assert cont["steps"] <= static["steps"] and cont["slot_use"] >= static["slot_use"]
    kv = s.kv_reservation(lengths, max_len=128, block=16)
    assert kv["paged"] - kv["used"] < 16 * len(lengths)
    assert kv["paged_waste"] < kv["upfront_waste"]
