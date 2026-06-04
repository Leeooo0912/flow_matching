import math
import torch
import torch.nn as nn
from torch import Tensor


class PatchEmbed(nn.Module):
    def __init__(self, in_channels: int, patch_size: int, embed_dim: int):
        super().__init__()
        self.Patch = nn.Conv2d(in_channels=in_channels, out_channels=embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: Tensor) -> Tensor:
        # (B, C, H, W) -> (B, N, D)
        x=  self.Patch(x)
        x = x.flatten(2)           # (B, D, 256)
        x = x.transpose(1, 2)      # (B, 256, D)
        return x


class SinusoidalPosEmbed(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        assert embed_dim % 2 == 0
        half = embed_dim // 2
        freqs = torch.exp(-torch.arange(half) * (math.log(10000) / (half - 1)))
        self.register_buffer("freqs", freqs)

    def forward(self, x: Tensor) -> Tensor:
        # x: (...) -> (..., embed_dim)
        angles = x.unsqueeze(-1) * self.freqs
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


class TimeEmbed(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.sin_embed = SinusoidalPosEmbed(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.SiLU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def forward(self, t: Tensor) -> Tensor:
        # (B,) -> (B, D)
        return self.mlp(self.sin_embed(t))


class PosEmbed2D(nn.Module):
    def __init__(self, num_patches_h: int, num_patches_w: int, embed_dim: int):
        super().__init__()
        self.sin_embed = SinusoidalPosEmbed(embed_dim//2)

        rows = torch.arange(num_patches_h).float()
        cols = torch.arange(num_patches_w).float()
        grid_rows, grid_cols = torch.meshgrid(rows, cols, indexing="ij")

        row_embed = self.sin_embed(grid_rows)   # (H', W', D/2)
        col_embed = self.sin_embed(grid_cols)   # (H', W', D/2)

        pos = torch.cat([row_embed, col_embed], dim=-1)  # (H', W', D)
        pos = pos.flatten(0, 1)                          # (N, D)
        self.register_buffer("pos", pos)



    def forward(self, x: Tensor) -> Tensor:
        # (B, N, D) -> (B, N, D)
        return x + self.pos
