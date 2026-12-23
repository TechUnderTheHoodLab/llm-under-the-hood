"""Part 7 parts that need no model: task data, scoring, LoRA counts, GRPO, media tokens, long-context cases."""

from __future__ import annotations

import random

import numpy as np

from llm_lab import context, finetune, grpo, media, sft

QWEN3_06B = {
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "num_hidden_layers": 28,
}


class CharTok:
    """A stand-in tokenizer: one id per character, enough to test prompt building and label masks."""

    eos_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) for c in text]}


def test_data_is_deterministic_and_disjoint() -> None:
    a, b = sft.splits(50, 10, 10), sft.splits(50, 10, 10)
    assert a == b
    reqs = [r["request"] for part in a.values() for r in part]
    assert len(reqs) == len(set(reqs))


def test_gold_answers_are_correct() -> None:
    rng = random.Random(3)
    for _ in range(200):
        e = sft.example(rng)
        g = e["gold"]
        assert 1 <= g["people"] <= 12 and g["day"] in sft.DAYS
        hh, mm = map(int, g["time"].split(":"))
        assert 0 <= hh < 24 and mm in (0, 15, 30, 45)
        assert sft.parse(e["answer"]) == g


def test_pm_conversion() -> None:
    rng = random.Random(0)
    seen = 0
    for _ in range(500):
        said, hhmm = sft._time(rng)
        if said.endswith(("pm", "p.m.")):
            hour = int(said.split(":")[0].split()[0].rstrip("pm.").strip())
            assert int(hhmm[:2]) == hour + 12
            seen += 1
    assert seen > 50


def test_score_and_parse() -> None:
    gold = [{"people": 2, "day": "Friday", "time": "19:00"}] * 3
    out = [
        '{"people": 2, "day": "Friday", "time": "19:00"}',
        '{"people": 3, "day": "Friday", "time": "19:00"} more',
        "no json",
    ]
    s = sft.score(out, gold)
    assert s["valid_json"] == 2 / 3 and s["exact"] == 1 / 3 and s["field_day"] == 2 / 3


def test_lora_params_match_hand_count() -> None:
    q = sft.lora_params(QWEN3_06B, 16, ("q_proj",))
    assert q["per_matrix"]["q_proj"]["full"] == 2048 * 1024
    assert q["per_layer"] == 16 * (2048 + 1024)
    full = sft.lora_params(QWEN3_06B, 16, finetune.TARGETS)
    per_layer = 16 * ((2048 + 1024) + 2 * (1024 + 1024) + (1024 + 2048) + 2 * (3072 + 1024) + (1024 + 3072))
    assert full["total"] == 28 * per_layer


def test_encode_masks_the_prompt() -> None:
    rows = sft.splits(2, 0, 0)["train"]
    ids, labels = finetune.encode(CharTok(), rows)[0]
    n_answer = len(rows[0]["answer"] + sft.CHATML_END)
    assert len(ids) == len(labels)
    assert labels[-n_answer:] == ids[-n_answer:]
    assert set(labels[:-n_answer]) == {-100}


def test_lr_schedule() -> None:
    assert finetune.lr_at(0, 100, 1.0, 10) == 0.1
    assert abs(finetune.lr_at(10, 100, 1.0, 10) - 1.0) < 1e-9
    assert abs(finetune.lr_at(100, 100, 1.0, 10) - 0.1) < 1e-9


def test_grpo_advantages() -> None:
    r = np.array([1.0, 0.0, 0.0, 1.0])
    assert np.allclose(grpo.advantages(r), [1, -1, -1, 1])
    assert np.allclose(grpo.advantages(r, "dr"), [0.5, -0.5, -0.5, 0.5])
    assert np.allclose(grpo.advantages(np.ones(4)), 0)


def test_grpo_learns() -> None:
    res, plain = grpo.run("grpo"), grpo.run("none")
    assert res["mean_reward"][-1] > res["mean_reward"][0] + 0.3
    assert res["mean_reward"][-1] > plain["mean_reward"][-1]


def test_media_tokens() -> None:
    assert media.image_tokens(1024, 1024, 16, 2)["tokens"] == 1024
    assert media.video_tokens(10, 2, 448, 448, 16, 2, 2)["tokens"] == 10 * 196
    a = media.audio_tokens(30, 16000, 160, 2)
    assert a["mel_frames"] == 3000 and a["tokens"] == 1500


def test_long_context_case_places_the_needle() -> None:
    tok = CharTok()
    filler = [ord("x")] * 5000
    case = context.build(tok, filler, 1000, 0.5, random.Random(0))
    text = "".join(map(chr, case["ids"]))
    assert text.count("The code for the") == 10 + 1  # ten needles + the question
    assert "".join(map(chr, case["answer"])).strip().isdigit()
