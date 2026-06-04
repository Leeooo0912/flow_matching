import torch
import yaml
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torchvision.utils import make_grid

CIFAR10_CLASSES = ["airplane", "car", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]

GUIDANCE_SCALES = [1.0, 1.5, 3.0, 5.0, 7.5]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_vanilla(cfg, checkpoint_path, device):
    from models.dit import DiT
    model = DiT(
        in_channels=cfg["in_channels"],
        image_size=cfg["image_size"],
        patch_size=cfg["model"]["patch_size"],
        embed_dim=cfg["model"]["embed_dim"],
        depth=cfg["model"]["depth"],
        num_heads=cfg["model"]["num_heads"],
    ).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt.get("ema", ckpt["model"])
    model.load_state_dict(state)
    model.eval()
    which = "ema" if "ema" in ckpt else "model"
    print(f"loaded vanilla {which} weights (epoch {ckpt['epoch']+1})")
    return model


def load_cfg(cfg, checkpoint_path, device):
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
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt.get("ema", ckpt["model"])
    model.load_state_dict(state)
    model.eval()
    which = "ema" if "ema" in ckpt else "model"
    print(f"loaded cfg {which} weights (epoch {ckpt['epoch']+1})")
    return model


def make_cfg_fn(model, labels, guidance_scale, device):
    null_labels = torch.full_like(labels, -1)
    def fn(x, t):
        v_cond   = model(x, t, labels)
        v_uncond = model(x, t, null_labels)
        return v_uncond + guidance_scale * (v_cond - v_uncond)
    return fn


def run_sampler(model_fn, n, cfg_dict, device, num_steps=100):
    from flow.ode import heun
    x_0 = torch.randn(n, cfg_dict["in_channels"], cfg_dict["image_size"], cfg_dict["image_size"], device=device)
    return heun(model_fn, x_0, num_steps)


def to_grid(images, nrow):
    images = (images.detach().cpu().clamp(-1, 1) + 1) / 2
    grid = make_grid(images, nrow=nrow, padding=2)
    return grid.permute(1, 2, 0).numpy()


def save_labeled_figure(grid_img, title, output_path):
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(grid_img)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved: {output_path}")


def main():
    device = get_device()
    print(f"using device: {device}")

    with open("configs/cifar10.yaml") as f:
        cfg = yaml.safe_load(f)

    # ── 1. Vanilla ODE — 64 samples ──────────────────────────────────────────
    print("\n[1/4] vanilla ODE sampling (64 samples, epoch 400)...")
    vanilla = load_vanilla(cfg, "checkpoints/epoch_0400.pt", device)
    imgs = run_sampler(vanilla, 64, cfg, device)
    grid = to_grid(imgs, nrow=8)
    save_labeled_figure(grid, "Vanilla Flow Matching — ODE (epoch 400, 64 samples)", "results_vanilla_400.png")
    del vanilla

    # ── 2. CFG — 16 samples per class ────────────────────────────────────────
    print("\n[2/4] CFG per-class sampling (16 per class, guidance=3.0, epoch 500)...")
    cfg_model = load_cfg(cfg, "checkpoints/cfg/epoch_0500.pt", device)

    fig, axes = plt.subplots(10, 1, figsize=(16, 20))
    fig.suptitle("CFG Conditional Sampling — guidance=3.0 (epoch 500)", fontsize=14, fontweight="bold")

    for class_idx in range(10):
        labels = torch.full((16,), class_idx, dtype=torch.long, device=device)
        model_fn = make_cfg_fn(cfg_model, labels, guidance_scale=3.0, device=device)
        imgs = run_sampler(model_fn, 16, cfg, device)
        grid = to_grid(imgs, nrow=16)
        axes[class_idx].imshow(grid)
        axes[class_idx].set_ylabel(CIFAR10_CLASSES[class_idx], fontsize=11, rotation=0,
                                    labelpad=60, va="center", fontweight="bold")
        axes[class_idx].set_xticks([])
        axes[class_idx].set_yticks([])
        print(f"  class {class_idx} ({CIFAR10_CLASSES[class_idx]}) done")

    plt.tight_layout()
    plt.savefig("results_cfg_classes_500.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("saved: results_cfg_classes_500.png")

    # ── 3. CFG — guidance scale variation (class=cat) ────────────────────────
    print("\n[3/4] CFG guidance scale variation (cat, epoch 500)...")
    fig, axes = plt.subplots(len(GUIDANCE_SCALES), 1, figsize=(16, 12))
    fig.suptitle("CFG Guidance Scale Variation — class: car (epoch 500)", fontsize=14, fontweight="bold")

    for i, scale in enumerate(GUIDANCE_SCALES):
        labels = torch.full((16,), 1, dtype=torch.long, device=device)  # car = 1
        model_fn = make_cfg_fn(cfg_model, labels, guidance_scale=scale, device=device)
        imgs = run_sampler(model_fn, 16, cfg, device)
        grid = to_grid(imgs, nrow=16)
        axes[i].imshow(grid)
        axes[i].set_ylabel(f"scale={scale}", fontsize=10, rotation=0,
                            labelpad=60, va="center", fontweight="bold")
        axes[i].set_xticks([])
        axes[i].set_yticks([])
        print(f"  guidance_scale={scale} done")

    plt.tight_layout()
    plt.savefig("results_cfg_guidance_500.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("saved: results_cfg_guidance_500.png")

    # ── 4. CFG — unconditional (null label) ──────────────────────────────────
    print("\n[4/4] CFG unconditional sampling (64 samples, epoch 500)...")
    null_labels = torch.full((64,), -1, dtype=torch.long, device=device)
    def uncond_fn(x, t):
        return cfg_model(x, t, null_labels)
    imgs = run_sampler(uncond_fn, 64, cfg, device)
    grid = to_grid(imgs, nrow=8)
    save_labeled_figure(grid, "CFG Model — Unconditional Sampling (epoch 500, 64 samples)", "results_cfg_uncond_500.png")

    del cfg_model
    print("\nDone. Output files:")
    print("  results_vanilla_400.png")
    print("  results_cfg_classes_500.png")
    print("  results_cfg_guidance_500.png")
    print("  results_cfg_uncond_500.png")


if __name__ == "__main__":
    main()
