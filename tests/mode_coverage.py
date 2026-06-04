"""Sample many times from fresh noise and report which targets they land on."""
import argparse
import torch
import yaml
from collections import Counter
from torchvision import datasets
from torchvision.transforms import v2

from models.dit import DiT
from flow.ode import heun


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num_targets", type=int, default=10)
    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_steps", type=int, default=100)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = get_device()
    print(f"using device: {device}")

    transform = v2.Compose([
        v2.Resize(cfg["image_size"]),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([0.5] * 3, [0.5] * 3),
    ])
    ds = datasets.CIFAR10("./data/cifar10", train=True, download=False, transform=transform)
    targets = torch.stack([ds[i][0] for i in range(args.num_targets)]).to(device)

    model = DiT(
        in_channels=cfg["in_channels"],
        image_size=cfg["image_size"],
        patch_size=cfg["model"]["patch_size"],
        embed_dim=cfg["model"]["embed_dim"],
        depth=cfg["model"]["depth"],
        num_heads=cfg["model"]["num_heads"],
    ).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded epoch {ckpt['epoch']+1}")

    # sample in batches
    all_idx = []
    all_dist = []
    remaining = args.num_samples
    while remaining > 0:
        b = min(args.batch_size, remaining)
        x_0 = torch.randn(b, cfg["in_channels"], cfg["image_size"], cfg["image_size"], device=device)
        with torch.no_grad():
            samples = heun(model, x_0, args.num_steps)
        dists = ((samples.unsqueeze(1) - targets.unsqueeze(0)) ** 2).mean(dim=(2, 3, 4))
        d, idx = dists.min(dim=1)
        all_idx.extend(idx.cpu().tolist())
        all_dist.extend(d.cpu().tolist())
        remaining -= b
        print(f"  sampled {args.num_samples - remaining}/{args.num_samples}")

    counts = Counter(all_idx)
    expected = args.num_samples / args.num_targets

    print(f"\n=== mode coverage over {args.num_samples} samples ===")
    print(f"expected (uniform): {expected:.1f} samples per target\n")
    bar_unit = max(1, args.num_samples // 50)
    for tgt in range(args.num_targets):
        n = counts.get(tgt, 0)
        pct = 100 * n / args.num_samples
        bar = "█" * (n // bar_unit)
        print(f"  target {tgt:2d}: {n:5d} ({pct:5.1f}%) {bar}")

    avg_d = sum(all_dist) / len(all_dist)
    max_d = max(all_dist)
    print(f"\navg nearest distance: {avg_d:.4f}")
    print(f"max nearest distance: {max_d:.4f}  (any sample far from all targets?)")
    print(f"unique targets hit:   {len(counts)}/{args.num_targets}")


if __name__ == "__main__":
    main()
