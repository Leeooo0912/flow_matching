import torch
from torch import Tensor
from tqdm import tqdm


def euler(model, x_0: Tensor, num_steps: int) -> Tensor:
    # integrate dx/dt = v(x, t) from t=0 to t=1
    dt = 1.0 / num_steps
    x = x_0
    with torch.no_grad():
        for i in tqdm(range(num_steps), desc="euler"):
            t = torch.full((x.shape[0],), i * dt, device=x.device)
            v = model(x, t)
            x = x + v * dt
    return x


def heun(model, x_0: Tensor, num_steps: int) -> Tensor:
    # second-order predictor-corrector
    dt = 1.0 / num_steps
    x = x_0
    with torch.no_grad():
        for i in tqdm(range(num_steps), desc="heun"):
            t = torch.full((x.shape[0],), i * dt, device=x.device)
            t_next = torch.full((x.shape[0],), (i + 1) * dt, device=x.device)
            v1 = model(x, t)
            x_pred = x + v1 * dt
            v2 = model(x_pred, t_next)
            x = x + (v1 + v2) / 2 * dt
    return x
