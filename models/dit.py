import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from models.embeddings import PatchEmbed, PosEmbed2D, TimeEmbed


class Attention(nn.Module):
    # Multi-head self-attention with QK normalization.
    # Q and K are LayerNorm'd before the dot product, which bounds attention scores
    # and prevents softmax saturation under low-precision training.
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        # QK norm: applied to per-head Q and K
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)

    def forward(self, x: Tensor) -> Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]    # (B, H, N, head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        out = F.scaled_dot_product_attention(q, k, v)   # (B, H, N, head_dim)
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class AdaLN(nn.Module):
    # Adaptive Layer Norm: scale and shift are predicted from t_emb instead of being fixed.
    # This is how time conditioning enters every transformer block.
    def __init__(self, embed_dim: int):
        super().__init__()
        self.scale = nn.Linear(embed_dim, embed_dim)
        self.shift = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)

    def forward(self, x: Tensor, t_emb: Tensor) -> Tensor:
        # x: (B, N, D)   token sequence
        # t_emb: (B, D)  time embedding
        # returns (B, N, D) normalized and time-modulated tokens
        return self.norm(x) * self.scale(t_emb).unsqueeze(1) + self.shift(t_emb).unsqueeze(1)
        

def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    # x: (B, N, D), shift/scale: (B, D) → broadcast over token axis.
    # (1 + scale) so when scale=0 we get LayerNorm passthrough.
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TransformerBlock(nn.Module):
    # AdaLN-Zero block: shift, scale, and gate are all predicted from t_emb.
    # The modulation MLP is zero-initialized so each block starts as identity.
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.Attention = Attention(embed_dim=embed_dim, num_heads=num_heads)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embed_dim, 6 * embed_dim),
        )
        # zero-init so shift/scale/gate all start at 0 → block = identity at init
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x: Tensor, t_emb: Tensor) -> Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(t_emb).chunk(6, dim=-1)
        normed = modulate(self.norm1(x), shift1, scale1)
        attn_out = self.Attention(normed)
        x = x + gate1.unsqueeze(1) * attn_out
        x = x + gate2.unsqueeze(1) * self.ffn(modulate(self.norm2(x), shift2, scale2))
        return x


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
        # zero-init final projection so model predicts v = 0 at start
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)


    def forward(self, x_t: Tensor, t: Tensor) -> Tensor:
        # x_t: (B, C, H, W)  noisy image
        # t:   (B,)           time values in [0, 1]
        # returns (B, C, H, W) predicted velocity
        t_emb = self.time_embed(t)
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


