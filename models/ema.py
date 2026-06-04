import copy
import torch


class EMA:
    """Shadow copy of the model whose weights track a slow-moving average of the
    training weights. Sampling from the EMA usually produces noticeably cleaner
    images than sampling from the live model."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.decay = decay
        # deep copy so the shadow has its own parameter storage
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        # shadow = decay * shadow + (1 - decay) * model, in-place
        for shadow_p, p in zip(self.shadow.parameters(), model.parameters()):
            shadow_p.data.mul_(self.decay).add_(p.data, alpha=1.0 - self.decay)
        # buffers (pos embeds, running stats, etc.) are constants — copy, don't average
        for shadow_b, b in zip(self.shadow.buffers(), model.buffers()):
            shadow_b.data.copy_(b.data)

    def state_dict(self):
        return self.shadow.state_dict()

    def load_state_dict(self, sd):
        self.shadow.load_state_dict(sd)
