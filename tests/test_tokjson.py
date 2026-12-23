"""tokjson: byte-level mapping and merges applied by rank, checked on a tiny hand-made tokenizer file."""

from llm_lab import tokjson

TINY = {
    "normalizer": {"type": "NFC"},
    "pre_tokenizer": {
        "type": "Sequence",
        "pretokenizers": [{"type": "Split", "pattern": {"Regex": r"\s+"}}, {"type": "ByteLevel"}],
    },
    "decoder": {"type": "ByteLevel"},
    "added_tokens": [{"id": 9, "content": "<|end|>", "special": True}],
    "model": {"type": "BPE", "vocab": {"l": 0, "o": 1, "w": 2, "lo": 3, "low": 4}, "merges": ["l o", ["lo", "w"]]},
}


def test_space_is_stored_as_G_with_dot():
    assert tokjson.to_stored(" a") == "Ġa"
    assert len(tokjson.bytes_to_unicode()) == 256


def test_multibyte_character_becomes_several_symbols():
    assert len(tokjson.to_stored("ộ")) == 3  # three UTF-8 bytes


def test_merges_apply_lowest_rank_first():
    steps = tokjson.bpe_trace("low", tokjson.merge_ranks(TINY))
    assert [s["parts"] for s in steps] == [["l", "o", "w"], ["lo", "w"], ["low"]]
    assert [s["rank"] for s in steps] == [None, 0, 1]


def test_summary_reads_the_sections():
    s = tokjson.summary(TINY)
    assert s["normalizer"] == "NFC" and s["split_regex"] == r"\s+"
    assert s["merges"] == 2 and s["added_special"] == 1 and s["first_merges"][1]["result"] == "low"
