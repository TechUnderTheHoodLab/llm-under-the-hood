from llm_lab import bpe, texts


def test_pair_counts_are_weighted_by_word_frequency():
    counts = bpe.pair_counts({("l", "o", "w"): 5, ("l", "o"): 2})
    assert counts["l", "o"] == 7
    assert counts["o", "w"] == 5


def test_apply_merge_joins_left_to_right_without_overlap():
    assert bpe.apply_merge(("a", "a", "a"), ("a", "a")) == ("aa", "a")


def test_toy_training_is_stable_and_grows_the_vocabulary():
    merges, vocab = bpe.train(texts.BPE_TOY, 10)
    assert [m.pair for m in merges[:3]] == [("e", "s"), ("es", "t"), ("l", "o")]
    assert merges[0].count == 9  # newest ×6 + widest ×3
    assert [m.vocab_size for m in merges] == list(range(merges[0].vocab_size, merges[0].vocab_size + 10))
    assert "lowest" not in vocab


def test_encode_reuses_learned_pieces_on_unseen_words():
    merges, _ = bpe.train(texts.BPE_TOY, 10)
    assert bpe.encode("lowest", merges) == ["low", "est"]
    assert "".join(bpe.encode("wider", merges)) == "wider"
