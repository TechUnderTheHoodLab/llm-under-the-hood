"""GRPO on a toy problem, in NumPy: the algorithm step by step, small enough to run as a unit test.

The policy answers ``a + b`` for digits a, b (19 possible answers). It is a table of logits, one row per question,
so every number is visible. Each step samples a GROUP of answers per question, scores them with a checker
(reward 1 if correct), and pushes up the answers that beat their group's mean. No value network: the group is the
baseline. The same loop, with a language model instead of a table, is how reasoning models are trained with RL.
"""

from __future__ import annotations

from typing import Any

import numpy as np

QUESTIONS = [(a, b) for a in range(10) for b in range(10)]
ANSWERS = 19  # 0 … 18


def softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax."""
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def advantages(rewards: np.ndarray, mode: str = "grpo") -> np.ndarray:
    """Advantage of each answer in one group.

    grpo:  (r − mean) / std  · the original GRPO (DeepSeekMath, 2024)
    dr:    r − mean          · "Dr. GRPO" (2025) drops the std division, which over-weights very easy/hard questions
    none:  r                 · plain REINFORCE with no baseline, for comparison
    A group where every answer has the same reward gets advantage 0 in grpo and dr: it teaches nothing.
    """
    if mode == "none":
        return rewards.astype(float)
    d = rewards - rewards.mean()
    if mode == "dr":
        return d
    std = rewards.std()
    return d / std if std > 0 else np.zeros_like(d, dtype=float)


def run(
    mode: str = "grpo", steps: int = 150, group: int = 8, batch: int = 16, lr: float = 0.5, seed: int = 0
) -> dict[str, Any]:
    """Train the table policy with ``mode`` advantages; return greedy accuracy and mean reward per step.

    The update is the policy gradient of Σ A_i · log π(answer_i): for a softmax policy that is A_i · (onehot − π).
    One update per batch (fully on-policy), so the PPO-style ratio is 1 and clipping never triggers here.
    """
    rng = np.random.default_rng(seed)
    logits = np.zeros((len(QUESTIONS), ANSWERS))
    target = np.array([a + b for a, b in QUESTIONS])
    acc, reward, dead, first = [], [], [], None
    for step in range(steps):
        qs = rng.choice(len(QUESTIONS), size=batch, replace=False)
        grad = np.zeros_like(logits)
        rew_sum, dead_groups = 0.0, 0
        for q in qs:
            p = softmax(logits[q])
            picks = rng.choice(ANSWERS, size=group, p=p)
            r = (picks == target[q]).astype(float)
            adv = advantages(r, mode)
            if r.std() == 0:
                dead_groups += 1
            for y, a in zip(picks, adv):
                g = -p.copy()
                g[y] += 1.0
                grad[q] += a * g / group
            rew_sum += r.mean()
            if first is None and 0 < r.sum() < group:
                a_, b_ = QUESTIONS[q]
                first = {
                    "step": step,
                    "question": f"{a_} + {b_}",
                    "answers": picks.tolist(),
                    "rewards": r.tolist(),
                    "mean": float(r.mean()),
                    "std": float(r.std()),
                    "advantages": [round(float(x), 3) for x in adv],
                    "prob_correct_before": float(p[target[q]]),
                }
        logits += lr * grad
        acc.append(float((logits.argmax(1) == target).mean()))
        reward.append(rew_sum / batch)
        dead.append(dead_groups / batch)
    return {
        "mode": mode,
        "steps": steps,
        "group": group,
        "batch": batch,
        "lr": lr,
        "greedy_accuracy": [round(x, 3) for x in acc],
        "mean_reward": [round(x, 3) for x in reward],
        "dead_group_share": [round(x, 3) for x in dead],
        "example_group": first,
    }
