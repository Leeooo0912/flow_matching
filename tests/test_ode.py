import torch
import pytest
from flow.ode import euler, heun
from models.dit import DiT

B, C, H, W = 4, 3, 32, 32
DEVICE = torch.device("cpu")


def make_model():
    return DiT(in_channels=3, image_size=32, patch_size=2,
               embed_dim=64, depth=2, num_heads=4)


def test_euler_output_shape():
    model = make_model()
    x_0 = torch.randn(B, C, H, W)
    out = euler(model, x_0, num_steps=10)
    assert out.shape == (B, C, H, W)


def test_euler_differs_from_input():
    model = make_model()
    x_0 = torch.randn(B, C, H, W)
    out = euler(model, x_0, num_steps=10)
    assert not torch.allclose(out, x_0)


def test_euler_deterministic():
    model = make_model()
    x_0 = torch.randn(B, C, H, W)
    out1 = euler(model, x_0, num_steps=10)
    out2 = euler(model, x_0, num_steps=10)
    assert torch.allclose(out1, out2)


def test_heun_output_shape():
    model = make_model()
    x_0 = torch.randn(B, C, H, W)
    out = heun(model, x_0, num_steps=10)
    assert out.shape == (B, C, H, W)


def test_heun_differs_from_euler():
    model = make_model()
    x_0 = torch.randn(B, C, H, W)
    out_euler = euler(model, x_0, num_steps=10)
    out_heun = heun(model, x_0, num_steps=10)
    assert not torch.allclose(out_euler, out_heun)


def test_more_steps_changes_output():
    model = make_model()
    x_0 = torch.randn(B, C, H, W)
    out_10 = euler(model, x_0, num_steps=10)
    out_50 = euler(model, x_0, num_steps=50)
    assert not torch.allclose(out_10, out_50)
