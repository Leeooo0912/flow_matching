import argparse
import torch
import yaml
from torchvision.utils import save_image

from models.dit_cfg import DiT
from flow.ode import heun, euler


CIFAR10_CLASSES = ["airplane", "car", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]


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
    parser.add_argument("--per_class", type=int, default=4)
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--sampler", type=str, default="euler", choices=["euler", "heun"])
    parser.add_argument("--guidance_scale", type=float, default=3.0)
    parser.add_argument("--output", type=str, default="samples_per_class.png")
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
        num_classes=cfg["num_classes"],
    ).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("ema", ckpt["model"])
    model.load_state_dict(state)
    model.eval()
    print(f"loaded {'ema' if 'ema' in ckpt else 'model'} weights from epoch {ckpt['epoch']+1}")

    sampler_fn = heun if args.sampler == "heun" else euler
    null_labels = torch.full((args.per_class,), -1, dtype=torch.long, device=device)

    all_images = []
    for class_idx in range(cfg["num_classes"]):
        labels = torch.full((args.per_class,), class_idx, dtype=torch.long, device=device)

        def cfg_fn(x, t):
            v_cond = model(x, t, labels)
            v_uncond = model(x, t, null_labels)
            return v_uncond + args.guidance_scale * (v_cond - v_uncond)

        x_0 = torch.randn(args.per_class, cfg["in_channels"],
                          cfg["image_size"], cfg["image_size"], device=device)
        imgs = sampler_fn(cfg_fn, x_0, args.num_steps)
        all_images.append(imgs)
        print(f"  class {class_idx} ({CIFAR10_CLASSES[class_idx]}) done")

    images = torch.cat(all_images, dim=0)
    images = (images.detach().cpu().clamp(-1, 1) + 1) / 2
    save_image(images, args.output, nrow=args.per_class)
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
