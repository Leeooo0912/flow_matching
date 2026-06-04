import torch
import pytest
from flow.sde import euler_maruyama, approximate_score
from models.dit import DiT

B, C, H, W = 4, 3, 32, 32


def make_model():
    return DiT(in_channels=3, image_size=32, patch_size=2,
               embed_dim=64, depth=2, num_heads=4)


def test_euler_maruyama_output_shape():
    model = make_model()
    x_0 = torch.randn(B, C, H, W)
    out = euler_maruyama(model, x_0, num_steps=10)
    assert out.shape == (B, C, H, W)


def test_euler_maruyama_differs_from_input():
    model = make_model()
    x_0 = torch.randn(B, C, H, W)
    out = euler_maruyama(model, x_0, num_steps=10)
    assert not torch.allclose(out, x_0)


def test_euler_maruyama_stochastic():
    model = make_model()
    x_0 = torch.randn(B, C, H, W)
    out1 = euler_maruyama(model, x_0, num_steps=10)
    out2 = euler_maruyama(model, x_0, num_steps=10)
    assert not torch.allclose(out1, out2)


def test_sigma_zero_matches_euler():
    from flow.ode import euler
    model = make_model()
    x_0 = torch.randn(B, C, H, W)
    torch.manual_seed(0)
    out_sde = euler_maruyama(model, x_0, num_steps=10, sigma=0.0)
    out_ode = euler(model, x_0, num_steps=10)
    assert torch.allclose(out_sde, out_ode)


def test_approximate_score_shape():
    x = torch.randn(B, C, H, W)
    v = torch.randn(B, C, H, W)
    score = approximate_score(x, v, t=0.5)
    assert score.shape == (B, C, H, W)
