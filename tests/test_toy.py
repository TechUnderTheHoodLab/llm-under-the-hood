import itertools
import struct

from llm_lab import toy, weights


def test_umbrella_neuron_matches_hand_maths():
    r = toy.neuron(toy.UMBRELLA_DAYS["grey"])
    assert r["z"] == 0.84  # 0.9·1.2 + 0.7·0.8 + 0.2·(−1.5) − 0.5
    assert round(r["out"], 2) == 0.70


def test_line_fit_reaches_least_squares():
    f = toy.fit_line()
    assert f["snapshots"][0]["loss"] == 23.285
    last = f["snapshots"][-1]
    assert abs(last["w"] - f["least_squares"][0]) < 0.01 and abs(last["b"] - f["least_squares"][1]) < 0.01


def test_bowl_steps_go_downhill():
    steps = toy.descend_bowl()
    assert steps[0] == {"w": 1.0, "loss": 16.0, "slope": -16.0}
    assert steps[1]["w"] == 1.8
    assert all(a["loss"] > b["loss"] for a, b in itertools.pairwise(steps))


def test_backprop_chain_rule():
    r = toy.backprop_chain()
    assert (r["loss"], r["dw2"], r["dw1"]) == (4.0, -4.0, -24.0)


def test_circle_network_learns():
    r = toy.train_circle()
    assert r["weights"] == 33
    acc = [s["accuracy"] for s in r["snapshots"]]
    assert acc[0] < 0.6 < 0.95 < acc[-1]
    assert len(r["snapshots"][0]["grid"]) == 256


def test_bf16_bits_rebuild_the_value():
    value = -0.017822265625  # exactly representable in bfloat16
    raw = struct.pack("<I", struct.unpack("<I", struct.pack("<f", value))[0])[2:]
    b = weights.bf16_bits(raw)
    assert b["value"] == value
    assert b["sign"] == 1 and len(b["bits"]) == 16
    assert (-1) ** b["sign"] * 2 ** b["power"] * b["fraction"] == value
    assert weights.as_float32_bits(value)[:16] == b["bits"]  # bfloat16 = top half of float32


def test_safetensors_header_by_hand(tmp_path):
    import json

    header = {"a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}, "__metadata__": {"format": "pt"}}
    blob = json.dumps(header).encode()
    path = tmp_path / "t.safetensors"
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\x01\x02\x03\x04")
    s = weights.summarize(path)
    assert (s["tensors"], s["values"], s["data_bytes"]) == (1, 2, 4)
    assert weights.read_raw(path, "a", index=1) == b"\x03\x04"
