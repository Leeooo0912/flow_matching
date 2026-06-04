import torch
from torch import Tensor

SIGMA = 0.2


def approximate_score(x: Tensor, v: Tensor, t: float) -> Tensor:
    # For the linear CondOT path: x_t = (1-t)*x_0 + t*x_1
    # x_1_hat = x + (1-t) * v  (predicted clean image)
    # score = (x_1_hat - x) / (1-t)^2 = v / (1-t)
    # clamp t away from 1 to avoid division by zero
    t_clamped = min(t, 0.999)
    return v / (1.0 - t_clamped)


def euler_maruyama(model, x_0: Tensor, num_steps: int, sigma: float = SIGMA) -> Tensor:
    # dx = [v(x,t) + sigma^2/2 * score(x,t)] dt + sigma * sqrt(dt) * dW
    # when sigma=0 this reduces to the ODE (Euler)
    dt = 1.0 / num_steps
    x = x_0
    with torch.no_grad():
        for i in range(num_steps):
            t = i * dt
            t_tensor = torch.full((x.shape[0],), t, device=x.device)

            v = model(x, t_tensor)
            score = approximate_score(x, v, t)

            drift = v + 0.5 * sigma ** 2 * score
            noise = sigma * (dt ** 0.5) * torch.randn_like(x)

            x = x + drift * dt + noise
    return x
