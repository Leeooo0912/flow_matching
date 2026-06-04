import os
import argparse
import torch
import yaml
from torchvision import datasets
from torchvision.transforms import v2
from torchvision.utils import save_image
from tqdm import tqdm

from models.dit import DiT
from flow.path import sample_t, flow_matching_loss
from flow.ode import heun


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def overfit(config_path: str, num_images: int, epochs: int, num_steps: int,
            output_dir: str, indices: list[int] | None):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = get_device()
    os.makedirs(output_dir, exist_ok=True)
    print(f"using device: {device}")

    # deterministic fixed indices — same images every run
    if indices is None:
        indices = list(range(num_images))

    transform = v2.Compose([
        v2.Resize(cfg["image_size"]),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([0.5] * 3, [0.5] * 3),
    ])
    dataset = datasets.CIFAR10(root="./data/cifar10", train=True, download=True, transform=transform)
    target_images = torch.stack([dataset[i][0] for i in indices]).to(device)
    print(f"overfitting on {len(indices)} images at indices {indices}")

    # save the targets (CPU before save_image to avoid MPS rounding non-determinism)
    save_image((target_images.detach().cpu().clamp(-1, 1) + 1) / 2,
               f"{output_dir}/target.png", nrow=min(len(indices), 5))
    print(f"target image(s) saved to {output_dir}/target.png")

    model = DiT(
        in_channels=cfg["in_channels"],
        image_size=cfg["image_size"],
        patch_size=cfg["model"]["patch_size"],
        embed_dim=cfg["model"]["embed_dim"],
        depth=cfg["model"]["depth"],
        num_heads=cfg["model"]["num_heads"],
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"model parameters: {num_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # fixed sampling noise so generations are comparable across checkpoints
    sample_gen = torch.Generator(device=device).manual_seed(0)
    fixed_x0 = torch.randn(target_images.shape, device=device, generator=sample_gen)

    pbar = tqdm(range(epochs), desc="overfitting")
    for epoch in pbar:
        model.train()
        x_1 = target_images
        x_0 = torch.randn_like(x_1)
        t = sample_t(x_1.shape[0], device)

        optimizer.zero_grad()
        loss = flow_matching_loss(model, x_0, x_1, t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        pbar.set_postfix(loss=f"{loss.item():.4f}")

        # sample every 100 epochs from fixed noise
        if (epoch + 1) % 100 == 0:
            model.eval()
            samples = heun(model, fixed_x0, num_steps)
            samples = (samples.detach().cpu().clamp(-1, 1) + 1) / 2
            save_image(samples, f"{output_dir}/sample_epoch{epoch+1:04d}.png",
                       nrow=min(len(indices), 5))
            torch.save({"epoch": epoch, "model": model.state_dict()},
                       f"{output_dir}/checkpoint_epoch{epoch+1:04d}.pt")
            print(f"\n  epoch {epoch+1}: sample and checkpoint saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/cifar10.yaml")
    parser.add_argument("--num_images", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--num_steps", type=int, default=100)
    parser.add_argument("--output_dir", type=str, default="overfit_10")
    parser.add_argument("--indices", type=int, nargs="+", default=None,
                        help="explicit CIFAR indices to overfit on. defaults to 0..num_images-1")
    args = parser.parse_args()
    overfit(args.config, args.num_images, args.epochs, args.num_steps,
            args.output_dir, args.indices)
