import torch
import pytest
from models.embeddings import PatchEmbed, SinusoidalPosEmbed, TimeEmbed, PosEmbed2D

B, C, H, W = 4, 3, 32, 32
PATCH_SIZE = 2
D = 512
N = (H // PATCH_SIZE) * (W // PATCH_SIZE)  # 256


def test_patch_embed_output_shape():
    model = PatchEmbed(C, PATCH_SIZE, D)
    x = torch.randn(B, C, H, W)
    out = model(x)
    assert out.shape == (B, N, D), f"Expected {(B, N, D)}, got {out.shape}"


def test_sinusoidal_pos_embed_output_shape():
    model = SinusoidalPosEmbed(D)
    x = torch.rand(B)
    out = model(x)
    assert out.shape == (B, D), f"Expected {(B, D)}, got {out.shape}"


def test_sinusoidal_pos_embed_2d_input():
    model = SinusoidalPosEmbed(D // 2)
    x = torch.rand(16, 16)
    out = model(x)
    assert out.shape == (16, 16, D // 2)


def test_time_embed_output_shape():
    model = TimeEmbed(D)
    t = torch.rand(B)
    out = model(t)
    assert out.shape == (B, D), f"Expected {(B, D)}, got {out.shape}"


def test_time_embed_different_t_differ():
    model = TimeEmbed(D)
    t1 = torch.zeros(B)
    t2 = torch.ones(B)
    assert not torch.allclose(model(t1), model(t2)), "Different t values should produce different embeddings"


def test_pos_embed_2d_output_shape():
    model = PosEmbed2D(H // PATCH_SIZE, W // PATCH_SIZE, D)
    x = torch.randn(B, N, D)
    out = model(x)
    assert out.shape == (B, N, D), f"Expected {(B, N, D)}, got {out.shape}"


def test_pos_embed_2d_adds_to_input():
    model = PosEmbed2D(H // PATCH_SIZE, W // PATCH_SIZE, D)
    x = torch.zeros(B, N, D)
    out = model(x)
    assert not torch.allclose(out, x), "PosEmbed2D should add position info to tokens"
