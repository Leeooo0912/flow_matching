"""Load an overfit checkpoint saved with nn.MultiheadAttention attention,
sample N noise vectors, and report which of the 10 targets each lands on."""
import argparse
import torch
import torch.nn as nn
import yaml
from torchvision import datasets
from torchvision.transforms import v2
from torchvision.utils import save_image

from models.dit import DiT, TransformerBlock, modulate
from models.embeddings import PatchEmbed, PosEmbed2D, TimeEmbed
from flow.ode import heun


class OldTransformerBlock(TransformerBlock):
    # Same AdaLN-Zero structure, but Attention is nn.MultiheadAttention so old checkpoints load.
    def __init__(self, embed_dim, num_heads):
        super().__init__(embed_dim, num_heads)
        self.Attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

    def forward(self, x, t_emb):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(t_emb).chunk(6, dim=-1)
        normed = modulate(self.norm1(x), shift1, scale1)
        attn_out, _ = self.Attention(normed, normed, normed, need_weights=False)
        x = x + gate1.unsqueeze(1) * attn_out
        x = x + gate2.unsqueeze(1) * self.ffn(modulate(self.norm2(x), shift2, scale2))
        return x


class OldDiT(DiT):
    def __init__(self, in_channels, image_size, patch_size, embed_dim, depth, num_heads):
        nn.Module.__init__(self)
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.patch_embed = PatchEmbed(in_channels, patch_size, embed_dim)
        self.pos_embed = PosEmbed2D(image_size // patch_size, image_size // patch_size, embed_dim)
        self.time_embed = TimeEmbed(embed_dim)
        self.blocks = nn.ModuleList([OldTransformerBlock(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.proj_out = nn.Linear(embed_dim, in_channels * patch_size * patch_size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cifar10_small.yaml")
    parser.add_argument("--checkpoint", default="overfit_10_v2/checkpoint_epoch10000.pt")
    parser.add_argument("--num_targets", type=int, default=10)
    parser.add_argument("--num_samples", type=int, default=256)
    parser.add_argument("--num_steps", type=int, default=100)
    parser.add_argument("--output", default="overfit_10_v2/samples_256.png")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = torch.device("mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")

    transform = v2.Compose([v2.ToImage(),
                            v2.ToDtype(torch.float32, scale=True),
                            v2.Normalize([0.5]*3, [0.5]*3)])
    ds = datasets.CIFAR10("./data/cifar10", train=True, download=False, transform=transform)
    targets = torch.stack([ds[i][0] for i in range(args.num_targets)]).to(device)

    model = OldDiT(in_channels=3, image_size=32,
                   patch_size=cfg["model"]["patch_size"],
                   embed_dim=cfg["model"]["embed_dim"],
                   depth=cfg["model"]["depth"],
                   num_heads=cfg["model"]["num_heads"]).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded epoch {ckpt['epoch']+1}")

    x_0 = torch.randn(args.num_samples, 3, 32, 32, device=device)
    samples = heun(model, x_0, args.num_steps)

    dists = ((samples.unsqueeze(1) - targets.unsqueeze(0))**2).mean(dim=(2,3,4))   # (N, T)
    nearest_idx = dists.argmin(dim=1)
    nearest_dist = dists.min(dim=1).values

    counts = torch.bincount(nearest_idx, minlength=args.num_targets).tolist()
    covered = sum(c > 0 for c in counts)
    print(f"\nN={args.num_samples} samples, {args.num_targets} targets")
    print(f"coverage: {covered}/{args.num_targets}")
    print(f"avg MSE to nearest target: {nearest_dist.mean().item():.4f}")
    print("\nper-target counts:")
    for i, c in enumerate(counts):
        bar = "#" * c
        print(f"  target {i}: {c:4d}  {bar}")

    # save a small grid of first 64 samples for eyeballing
    save_image((samples[:64].detach().cpu().clamp(-1, 1) + 1) / 2,
               args.output, nrow=8)
    print(f"\nsaved 64 samples to {args.output}")


if __name__ == "__main__":
    main()
