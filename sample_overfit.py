import argparse
import torch
import yaml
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
    parser.add_argument("--config", type=str, default="configs/cifar10.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=16)
    parser.add_argument("--num_steps", type=int, default=100)
    parser.add_argument("--output", type=str, default="overfit_samples.png")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = get_device()
    print(f"using device: {device}")

    model = DiT(
        in_channels=cfg["in_channels"],
        image_size=cfg["image_size"],
        patch_size=cfg["model"]["patch_size"],
        embed_dim=cfg["model"]["embed_dim"],
        depth=cfg["model"]["depth"],
        num_heads=cfg["model"]["num_heads"],
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded checkpoint (epoch {ckpt['epoch']+1})")

    x_0 = torch.randn(args.num_samples, cfg["in_channels"],
                      cfg["image_size"], cfg["image_size"], device=device)
    samples = heun(model, x_0, args.num_steps)
    samples = (samples.detach().cpu().clamp(-1, 1) + 1) / 2
    save_image(samples, args.output, nrow=4)
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
