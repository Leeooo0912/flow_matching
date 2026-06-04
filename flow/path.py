import torch
from torch import Tensor


def sample_t(batch_size: int, device: torch.device) -> Tensor:
    # (B,)
    return torch.rand(batch_size, device=device)


def interpolate(x_0: Tensor, x_1: Tensor, t: Tensor) -> Tensor:
    # x_t = (1 - t) * x_0 + t * x_1
    # t: (B,) -> reshape to (B, 1, 1, 1) before multiplying
    B = t.shape[0]
    t_view = t.view(B, 1, 1, 1)
    x_t = (1 - t_view) * x_0 + t_view * x_1

    return x_t


def target_velocity(x_0: Tensor, x_1: Tensor) -> Tensor:
    # u_t = x_1 - x_0
    u_t = x_1 - x_0
    return u_t


def flow_matching_loss(model, x_0: Tensor, x_1: Tensor, t: Tensor, class_label=None) -> Tensor:
    x_t = interpolate(x_0, x_1, t)
    u_t = target_velocity(x_0, x_1)
    if class_label is not None:
        v_pred = model(x_t, t, class_label)
    else:
        v_pred = model(x_t, t)
    return torch.nn.functional.mse_loss(v_pred, u_t)
