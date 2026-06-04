import torch
import pytest
from flow.path import sample_t, interpolate, target_velocity, flow_matching_loss
from models.dit import DiT

B, C, H, W = 4, 3, 32, 32
DEVICE = torch.device("cpu")


def test_sample_t_shape():
    t = sample_t(B, DEVICE)
    assert t.shape == (B,)


def test_sample_t_range():
    t = sample_t(1000, DEVICE)
    assert t.min() >= 0.0
    assert t.max() <= 1.0


def test_sample_t_device():
    t = sample_t(B, DEVICE)
    assert t.device == DEVICE


def test_interpolate_shape():
    x_0 = torch.randn(B, C, H, W)
    x_1 = torch.randn(B, C, H, W)
    t = sample_t(B, DEVICE)
    x_t = interpolate(x_0, x_1, t)
    assert x_t.shape == (B, C, H, W)


def test_interpolate_at_t0_is_noise():
    x_0 = torch.randn(B, C, H, W)
    x_1 = torch.randn(B, C, H, W)
    t = torch.zeros(B)
    x_t = interpolate(x_0, x_1, t)
    assert torch.allclose(x_t, x_0)


def test_interpolate_at_t1_is_data():
    x_0 = torch.randn(B, C, H, W)
    x_1 = torch.randn(B, C, H, W)
    t = torch.ones(B)
    x_t = interpolate(x_0, x_1, t)
    assert torch.allclose(x_t, x_1)


def test_interpolate_at_t05_is_midpoint():
    x_0 = torch.randn(B, C, H, W)
    x_1 = torch.randn(B, C, H, W)
    t = torch.full((B,), 0.5)
    x_t = interpolate(x_0, x_1, t)
    assert torch.allclose(x_t, 0.5 * x_0 + 0.5 * x_1)


def test_target_velocity_shape():
    x_0 = torch.randn(B, C, H, W)
    x_1 = torch.randn(B, C, H, W)
    u_t = target_velocity(x_0, x_1)
    assert u_t.shape == (B, C, H, W)


def test_target_velocity_value():
    x_0 = torch.randn(B, C, H, W)
    x_1 = torch.randn(B, C, H, W)
    u_t = target_velocity(x_0, x_1)
    assert torch.allclose(u_t, x_1 - x_0)


def test_flow_matching_loss_scalar():
    model = DiT(in_channels=3, image_size=32, patch_size=2,
                embed_dim=64, depth=2, num_heads=4)
    x_0 = torch.randn(B, C, H, W)
    x_1 = torch.randn(B, C, H, W)
    t = sample_t(B, DEVICE)
    loss = flow_matching_loss(model, x_0, x_1, t)
    assert loss.shape == ()
    assert loss.item() > 0
