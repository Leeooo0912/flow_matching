import torch
import torch.nn as nn
from torch import Tensor

from models.embeddings import PatchEmbed, PosEmbed2D, TimeEmbed
from models.dit import AdaLN, TransformerBlock


DROP_PROB = 0.1


def drop_labels(class_label: Tensor, drop_prob: float = DROP_PROB) -> Tensor:
    # randomly replace labels with -1 (null token) during training
    mask = torch.rand(class_label.shape[0], device=class_label.device) < drop_prob
    return class_label.masked_fill(mask, -1)


class DiT(nn.Module):
    # Full velocity network for flow matching.
    # Takes noisy image x_t and time t, outputs predicted velocity of same shape.
    #
    # Forward pass:
    #   x_t (B,C,H,W) -> PatchEmbed -> (B,N,D)
    #                  -> + PosEmbed2D
    #                  -> N x TransformerBlock (each receives t_emb)
    #                  -> Linear(D, C*p*p) + reshape
    #                  -> (B,C,H,W)
    def __init__(
        self,
        in_channels: int,
        image_size: int,
        patch_size: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        num_classes: int
    ):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.patch_embed = PatchEmbed(in_channels, patch_size, embed_dim)
        self.pos_embed = PosEmbed2D(image_size // patch_size, image_size // patch_size, embed_dim)
        self.time_embed = TimeEmbed(embed_dim)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.proj_out = nn.Linear(embed_dim, in_channels * patch_size * patch_size)
        self.condition = nn.Embedding(num_classes + 1, embed_dim)



    def forward(self, x_t: Tensor, t: Tensor, class_label: Tensor) -> Tensor:
        # x_t: (B, C, H, W)  noisy image
        # t:   (B,)           time values in [0, 1]
        # returns (B, C, H, W) predicted velocity
        t_emb = self.time_embed(t)
        class_label_emb = self.condition(class_label+1)
        t_emb = t_emb + class_label_emb
        x = self.patch_embed(x_t)
        x = self.pos_embed(x)  
        for block in self.blocks:
            x = block(x, t_emb)
        x = self.norm(x)
        x = self.proj_out(x)
        # (B, N, C*p*p) -> (B, C, H, W)
        B, N, _ = x.shape
        p = self.patch_size
        C = self.in_channels
        H = W = int(N ** 0.5) * p
        x = x.reshape(B, H // p, W // p, C, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5)
        x = x.reshape(B, C, H, W)
        return x


