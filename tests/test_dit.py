import torch
import pytest
from models.dit import AdaLN, TransformerBlock, DiT

B, N, D = 4, 256, 512
NUM_HEADS = 8


def test_adaln_output_shape():
    model = AdaLN(D)
    x = torch.randn(B, N, D)
    t_emb = torch.randn(B, D)
    out = model(x, t_emb)
    assert out.shape == (B, N, D), f"Expected {(B, N, D)}, got {out.shape}"


def test_adaln_different_t_differ():
    model = AdaLN(D)
    x = torch.randn(B, N, D)
    t1 = torch.zeros(B, D)
    t2 = torch.ones(B, D)
    assert not torch.allclose(model(x, t1), model(x, t2))


def test_transformer_block_output_shape():
    model = TransformerBlock(D, NUM_HEADS)
    x = torch.randn(B, N, D)
    t_emb = torch.randn(B, D)
    out = model(x, t_emb)
    assert out.shape == (B, N, D), f"Expected {(B, N, D)}, got {out.shape}"


def test_transformer_block_residual():
    model = TransformerBlock(D, NUM_HEADS)
    x = torch.randn(B, N, D)
    t_emb = torch.randn(B, D)
    out = model(x, t_emb)
    assert not torch.allclose(out, x), "TransformerBlock output should differ from input"


def test_dit_output_shape():
    model = DiT(in_channels=3, image_size=32, patch_size=2,
                embed_dim=D, depth=2, num_heads=NUM_HEADS)
    x_t = torch.randn(B, 3, 32, 32)
    t = torch.rand(B)
    out = model(x_t, t)
    assert out.shape == (B, 3, 32, 32), f"Expected {(B, 3, 32, 32)}, got {out.shape}"


def test_dit_output_differs_from_input():
    model = DiT(in_channels=3, image_size=32, patch_size=2,
                embed_dim=D, depth=2, num_heads=NUM_HEADS)
    x_t = torch.randn(B, 3, 32, 32)
    t = torch.rand(B)
    out = model(x_t, t)
    assert not torch.allclose(out, x_t)


def test_dit_different_t_differ():
    model = DiT(in_channels=3, image_size=32, patch_size=2,
                embed_dim=D, depth=2, num_heads=NUM_HEADS)
    x_t = torch.randn(B, 3, 32, 32)
    t1 = torch.zeros(B)
    t2 = torch.ones(B)
    assert not torch.allclose(model(x_t, t1), model(x_t, t2))
