"""For each sample, find the nearest target, report distances and best-match diff."""
import argparse
import torch
import yaml
from torchvision import datasets
from torchvision.transforms import v2
from torchvision.utils import save_image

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
    parser.add_argument("--num_images", type=int, default=10)
    parser.add_argument("--num_steps", type=int, default=100)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = get_device()

    transform = v2.Compose([
        v2.Resize(cfg["image_size"]),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([0.5] * 3, [0.5] * 3),
    ])
    ds = datasets.CIFAR10("./data/cifar10", train=True, download=False, transform=transform)
    targets = torch.stack([ds[i][0] for i in range(args.num_images)]).to(device)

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

    # same fixed noise as overfit_test.py used during training
    sample_gen = torch.Generator(device=device).manual_seed(0)
    x_0 = torch.randn(targets.shape, device=device, generator=sample_gen)
    samples = heun(model, x_0, args.num_steps)

    # nearest-target matching (per-sample L2 over normalized pixels)
    dists = ((samples.unsqueeze(1) - targets.unsqueeze(0)) ** 2).mean(dim=(2, 3, 4))  # (N, N)
    nearest_dist, nearest_idx = dists.min(dim=1)

    print("\nper-sample distance to nearest target:")
    for i, (d, idx) in enumerate(zip(nearest_dist.tolist(), nearest_idx.tolist())):
        print(f"  sample {i:2d} → target {idx:2d}  (mse={d:.4f})")

    coverage = len(set(nearest_idx.tolist()))
    print(f"\ntargets covered: {coverage}/{args.num_images}")
    print(f"avg nearest distance: {nearest_dist.mean().item():.4f}")

    # save samples reordered to match target positions
    reordered = torch.zeros_like(targets)
    used = set()
    for tgt_i in range(args.num_images):
        # find the sample that matches tgt_i with smallest distance, that isn't used yet
        candidate_dists = dists[:, tgt_i].clone()
        for u in used:
            candidate_dists[u] = float("inf")
        s = candidate_dists.argmin().item()
        reordered[tgt_i] = samples[s]
        used.add(s)

    save_image((reordered.detach().cpu().clamp(-1, 1) + 1) / 2,
               f"{args.output_dir}/samples_matched.png", nrow=min(args.num_images, 5))
    save_image((targets.detach().cpu().clamp(-1, 1) + 1) / 2,
               f"{args.output_dir}/targets_check.png", nrow=min(args.num_images, 5))
    print(f"\nsaved: {args.output_dir}/samples_matched.png")
    print(f"saved: {args.output_dir}/targets_check.png")
    print(f"\nrun: python tests/diff_pngs.py "
          f"{args.output_dir}/targets_check.png {args.output_dir}/samples_matched.png")


if __name__ == "__main__":
    main()
