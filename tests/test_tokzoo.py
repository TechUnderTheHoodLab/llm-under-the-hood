from llm_lab import tokzoo


def test_byte_decoder_covers_every_byte_once():
    dec = tokzoo.byte_decoder()
    assert sorted(dec.values()) == list(range(256))
    assert dec["Ġ"] == ord(" ")


def test_show_bytes_marks_partial_utf8():
    assert tokzoo.show_bytes("ộ".encode()) == "ộ"
    assert tokzoo.show_bytes("ộ".encode()[:2]) == "<e1><bb>"


def test_tiktoken_pieces_rebuild_the_text():
    t = tokzoo.load("GPT-4o (o200k_base)")
    text = " Hà Nội in winter"
    assert "".join(t.pieces(text)) == text
    assert t.vocab_size > 200_000
