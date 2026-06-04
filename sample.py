import torch
import yaml
from torchvision.utils import save_image


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sample(config_path: str, checkpoint_path: str, sampler: str = "heun",
           num_samples: int = 16, num_steps: int = 100, output_path: str = "samples.png",
           model_type: str = "vanilla", class_label: int = None, guidance_scale: float = 3.0):

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = get_device()
    print(f"using device: {device}")

    # build model
    if model_type == "cfg":
        from models.dit_cfg import DiT
        model = DiT(
            in_channels=cfg["in_channels"],
            image_size=cfg["image_size"],
            patch_size=cfg["model"]["patch_size"],
            embed_dim=cfg["model"]["embed_dim"],
            depth=cfg["model"]["depth"],
            num_heads=cfg["model"]["num_heads"],
            num_classes=cfg["num_classes"],
        ).to(device)
    else:
        from models.dit import DiT
        model = DiT(
            in_channels=cfg["in_channels"],
            image_size=cfg["image_size"],
            patch_size=cfg["model"]["patch_size"],
            embed_dim=cfg["model"]["embed_dim"],
            depth=cfg["model"]["depth"],
            num_heads=cfg["model"]["num_heads"],
        ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint.get("ema", checkpoint["model"])
    model.load_state_dict(state)
    model.eval()
    which = "ema" if "ema" in checkpoint else "model"
    print(f"loaded {which} weights from epoch {checkpoint['epoch'] + 1}")

    x_0 = torch.randn(num_samples, cfg["in_channels"], cfg["image_size"], cfg["image_size"], device=device)

    # build sampler function
    if model_type == "cfg":
        null_labels = torch.full((num_samples,), -1, dtype=torch.long, device=device)
        if class_label is None or class_label < 0:
            # unconditional: just use the null label, no CFG guidance
            def uncond_fn(x, t):
                return model(x, t, null_labels)
            model_fn = uncond_fn
            print("sampling unconditionally (null label, no guidance)")
        else:
            labels = torch.full((num_samples,), class_label, dtype=torch.long, device=device)

            def cfg_model(x, t):
                v_cond   = model(x, t, labels)
                v_uncond = model(x, t, null_labels)
                return v_uncond + guidance_scale * (v_cond - v_uncond)
            model_fn = cfg_model
            print(f"sampling class={class_label} with guidance_scale={guidance_scale}")
    else:
        model_fn = model

    from flow.ode import euler, heun
    from flow.sde import euler_maruyama

    if sampler == "euler":
        images = euler(model_fn, x_0, num_steps)
    elif sampler == "heun":
        images = heun(model_fn, x_0, num_steps)
    else:
        images = euler_maruyama(model_fn, x_0, num_steps)

    images = (images.detach().cpu().clamp(-1, 1) + 1) / 2
    save_image(images, output_path, nrow=4)
    print(f"saved {num_samples} images to {output_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--sampler", type=str, default="heun", choices=["euler", "heun", "sde"])
    parser.add_argument("--num_samples", type=int, default=16)
    parser.add_argument("--num_steps", type=int, default=100)
    parser.add_argument("--output", type=str, default="samples.png")
    parser.add_argument("--model_type", type=str, default="vanilla", choices=["vanilla", "cfg"])
    parser.add_argument("--class_label", type=int, default=None)
    parser.add_argument("--guidance_scale", type=float, default=3.0)
    args = parser.parse_args()
    sample(args.config, args.checkpoint, args.sampler, args.num_samples,
           args.num_steps, args.output, args.model_type, args.class_label, args.guidance_scale)
