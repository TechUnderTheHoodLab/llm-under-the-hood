"""Load the tokenizers compared in Part 2 behind one small interface: ids, pieces and vocabulary size.

tiktoken encodings ship with their own files; Hugging Face tokenizers download only ``tokenizer.json`` (a few MB).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from llm_lab import config


class _Backend(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def token_bytes(self, token_id: int) -> bytes: ...


@dataclass
class Tok:
    """A tokenizer with a display name, its vocabulary size and a backend that turns text into ids."""

    name: str
    vocab_size: int
    backend: _Backend

    def encode(self, text: str) -> list[int]:
        """Return the token ids of ``text`` without adding special tokens."""
        return self.backend.encode(text)

    def pieces(self, text: str) -> list[str]:
        """Return each token of ``text`` as readable text; bytes that are not valid UTF-8 alone show as <xx>."""
        return [show_bytes(self.backend.token_bytes(i)) for i in self.encode(text)]


def show_bytes(b: bytes) -> str:
    """Decode a token's bytes for display; a partial UTF-8 character (common in Vietnamese) becomes hex."""
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return "".join(f"<{x:02x}>" for x in b)


def byte_decoder() -> dict[str, int]:
    """Inverse of GPT-2's byte-to-unicode table: byte-level BPE vocabularies store raw bytes as these characters."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class _Tiktoken:
    def __init__(self, encoding: str) -> None:
        import tiktoken

        self.enc = tiktoken.get_encoding(encoding)

    def encode(self, text: str) -> list[int]:
        return self.enc.encode(text, disallowed_special=())

    def token_bytes(self, token_id: int) -> bytes:
        return self.enc.decode_single_token_bytes(token_id)


class _HF:
    def __init__(self, repo: str, revision: str, filename: str = "tokenizer.json") -> None:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        path = hf_hub_download(repo, filename, revision=revision, cache_dir=config.HF_CACHE)
        self.tok = Tokenizer.from_file(path)
        self.dec = byte_decoder()

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def token_bytes(self, token_id: int) -> bytes:
        s = self.tok.id_to_token(token_id)
        if all(ch in self.dec for ch in s):
            return bytes(self.dec[ch] for ch in s)
        return s.encode("utf-8")  # special or added tokens are stored as plain text


def load(name: str) -> Tok:
    """Load the tokenizer registered as ``name`` in ``config.TOKENIZERS``."""
    kind, *args = config.TOKENIZERS[name]
    if kind == "tiktoken":
        b = _Tiktoken(*args)
        return Tok(name, b.enc.n_vocab, b)
    h = _HF(*args)
    return Tok(name, h.tok.get_vocab_size(with_added_tokens=True), h)
