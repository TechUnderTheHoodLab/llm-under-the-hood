"""Part 2 (deep version) · From text to vectors, measured on Qwen3-0.6B-Base and its real tokenizer file.

a. letters the model cannot see: 'strawberry' as one token, and what the model answers with and without spelling
b. Unicode first: NFC vs NFD bytes and tokens, with and without the tokenizer's normalizer
c. tokenizer.json by hand: its sections, the split regex, the vocabulary as stored, the first merges
d. the split regex on a real sentence, then the real merges applied step by step to whole words
e. the same word, five spellings, five ids
f. the embedding table: one row, one-hot × table = lookup, row norms, the padding rows
g. what the rows mean: cosine of pairs, nearest neighbours, one analogy, and the same word in three contexts
h. the vocabulary-size knob: table size, output cost and sequence length for five real tokenizers
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

from llm_lab import config, model, texts, thermal, tokjson, tokzoo


def _qwen_file() -> tuple[int, dict[str, Any]]:
    """Size and parsed content of Qwen3's tokenizer.json (pinned revision)."""
    from huggingface_hub import hf_hub_download

    path = Path(
        hf_hub_download(config.MODEL_ID, "tokenizer.json", revision=config.MODEL_REVISION, cache_dir=config.HF_CACHE)
    )
    return path.stat().st_size, json.loads(path.read_text(encoding="utf-8"))


_DEC = tokzoo.byte_decoder()


def _readable(stored: str) -> str:
    """A vocabulary entry (bytes shown as GPT-2 characters) back to readable text."""
    return tokzoo.show_bytes(bytes(_DEC[ch] for ch in stored))


def run() -> dict[str, Any]:
    """Run every measurement and return the results."""
    out: dict[str, Any] = {"env": config.env_info("torch", "transformers", "tokenizers", "tiktoken")}
    toks = {n: tokzoo.load(n) for n in config.TOKENIZERS}
    qwen = toks["Qwen3"]

    # a. letters
    m = model.load()
    out["strawberry"] = {
        "pieces": {n: t.pieces(" strawberry") for n, t in toks.items()},
        "letters": len("strawberry"),
        "spelled_pieces": qwen.pieces(" s t r a w b e r r y"),
        "ask": model.next_token(m, texts.STRAWBERRY_ASK, k=5),
        "ask_spelled": model.next_token(m, texts.STRAWBERRY_SPELLED, k=5),
    }
    s = out["strawberry"]
    print(f"  strawberry: {s['ask']['top'][0]} | spelled: {s['ask_spelled']['top'][0]}")

    # b. Unicode
    w = texts.UNICODE_WORD
    nfc, nfd = unicodedata.normalize("NFC", w), unicodedata.normalize("NFD", w)
    out["unicode"] = {
        "word": w,
        "nfc": {"chars": len(nfc), "bytes": len(nfc.encode()), "codepoints": [f"U+{ord(c):04X}" for c in nfc]},
        "nfd": {"chars": len(nfd), "bytes": len(nfd.encode()), "codepoints": [f"U+{ord(c):04X}" for c in nfd]},
        "char_bytes": {c: c.encode().hex(" ") for c in dict.fromkeys(nfc)},
        "tokens": {n: {"nfc": len(t.encode(nfc)), "nfd": len(t.encode(nfd))} for n, t in toks.items()},
        "normalizer": {"Qwen3": "NFC", "GPT-4o (o200k_base)": None},
    }
    print(f"  unicode: {out['unicode']['tokens']}")

    # c. the file
    size, d = _qwen_file()
    out["file"] = {"bytes": size, **tokjson.summary(d)}
    vocab = d["model"]["vocab"]
    out["stored"] = {
        t: {"stored": tokjson.to_stored(t), "id": vocab.get(tokjson.to_stored(t))}
        for t in [" Paris", " Nội", "\n", "  "]
    }
    print(f"  file: {out['file']['bytes']:,} bytes, vocab {out['file']['vocab']:,}, merges {out['file']['merges']:,}")

    # d. split, then merge
    pre = qwen.backend.tok.pre_tokenizer.pre_tokenize_str(texts.PRETOKENIZE)
    out["pretokenize"] = {
        "text": texts.PRETOKENIZE,
        "chunks": [_readable(p) for p, _ in pre],
        "tokens": qwen.pieces(texts.PRETOKENIZE),
    }
    ranks = tokjson.merge_ranks(d)
    out["merge_trace"] = {}
    for word in texts.MERGE_TRACE:
        steps = tokjson.bpe_trace(tokjson.to_stored(word), ranks)
        final = steps[-1]["parts"]
        out["merge_trace"][word] = {
            "steps": [{"parts": [_readable(p) for p in st["parts"]], "rank": st["rank"]} for st in steps],
            "final_ids": [vocab[p] for p in final],
            "library_ids": qwen.encode(word),
        }
    print("  merges: " + ", ".join(f"{k!r} {len(v['steps']) - 1} steps" for k, v in out["merge_trace"].items()))

    # e. spellings
    out["variants"] = [{"text": v, "ids": qwen.encode(v), "pieces": qwen.pieces(v)} for v in texts.VARIANTS]

    # f. the table
    out["row"] = model.embedding_row(m, texts.EMBED_WORD)
    out["one_hot"] = model.one_hot_check(m, texts.EMBED_WORD)
    out["norms"] = model.row_norms(m, texts.NORM_TOKENS, real_vocab=qwen.vocab_size)
    print(f"  row: id {out['row']['id']}, norm {out['row']['norm']}; one-hot diff {out['one_hot']['max_abs_diff']}")

    # g. meaning
    thermal.cool(5)
    out["cosines"] = model.cosines(m, texts.COSINE_PAIRS)
    out["neighbours"] = {w: model.nearest(m, w, k=8) for w in texts.NEIGHBOUR_WORDS}
    out["analogy"] = model.analogy(m, *texts.ANALOGY)
    out["context"] = model.contextual(m, texts.CONTEXT_SENTENCES, texts.EMBED_WORD, layers=(0, 1, 14, 28))
    print("  cos: " + ", ".join(f"{c['a'].strip()}–{c['b'].strip()} {c['cos']}" for c in out["cosines"]))

    # h. vocabulary size
    hidden = m.model.config.hidden_size
    params = sum(p.numel() for p in m.model.parameters())
    rows = []
    for n, t in toks.items():
        en, vi = len(t.encode(texts.PARALLEL["en"])), len(t.encode(texts.PARALLEL["vi"]))
        rows.append(
            {
                "tokenizer": n,
                "vocab": t.vocab_size,
                "table_params_at_1024": t.vocab_size * hidden,
                "output_macs_per_token": t.vocab_size * hidden,
                "en_tokens": en,
                "vi_tokens": vi,
                "vi_attention_pairs": vi * vi,
            }
        )
    out["vocab_knob"] = {
        "hidden": hidden,
        "model_params": params,
        "config_vocab": m.model.config.vocab_size,
        "rows": rows,
    }
    return out
