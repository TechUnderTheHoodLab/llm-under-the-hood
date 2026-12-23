"""RoPE helpers of Part 3, checked without the model."""

import pytest

torch = pytest.importorskip("torch")

from llm_lab import block  # noqa: E402


def _rot(x, pos):
    _, cos, sin = block.rope_tables(8, 10000.0, torch.tensor([pos]))
    return x * cos[0] + block._rotate_half(x) * sin[0]


def test_rotate_half_pairs_i_with_i_plus_half():
    x = torch.arange(1.0, 9.0)
    assert block._rotate_half(x).tolist() == [-5.0, -6.0, -7.0, -8.0, 1.0, 2.0, 3.0, 4.0]


def test_rope_keeps_length():
    x = torch.randn(8, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(_rot(x, 37).norm(), x.norm(), atol=1e-5)


def test_rope_score_depends_only_on_distance():
    g = torch.Generator().manual_seed(1)
    q, k = torch.randn(8, generator=g), torch.randn(8, generator=g)
    near = _rot(q, 5) @ _rot(k, 3)
    far = _rot(q, 1005) @ _rot(k, 1003)
    assert torch.allclose(near, far, atol=1e-3)
