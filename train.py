import os
import torch
import yaml
import wandb
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

from data.datasets import get_dataloader
from models.dit import DiT
from models.ema import EMA
from flow.path import sample_t, flow_matching_loss


def train(config_path: str, checkpoint_dir: str = "checkpoints", resume: str = None, epochs: int = None):
    # 1. Load config from yaml file
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if epochs is not None:
        cfg["train"]["epochs"] = epochs

    # 2. Set device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"using device: {device}")

    # 3. Init wandb
    wandb.init(project="flow-matching", config=cfg)

    # 4. Build dataloader
    dataloader = get_dataloader(
        dataset_name=cfg["dataset"],
        batch_size=cfg["train"]["batch_size"],
        image_size=cfg["image_size"],
        train=True,
    )

    # 5. Build model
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
    wandb.summary["num_params"] = num_params

    # 6. Build optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    total_steps = cfg["train"]["epochs"] * len(dataloader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-6
    )
    ema = EMA(model, decay=cfg["train"].get("ema_decay", 0.9999))

    # 7. Training loop
    os.makedirs(checkpoint_dir, exist_ok=True)
    step = 0
    start_epoch = 0
    if resume is not None:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "step" in ckpt:
            step = ckpt["step"]
        start_epoch = ckpt["epoch"] + 1
        print(f"resumed from {resume} (epoch {start_epoch}, step {step})")

    # compile after any state loading so checkpoint keys don't get the _orig_mod. prefix
    if device.type == "cuda":
        model = torch.compile(model)
        print("model compiled with torch.compile")

    for epoch in range(start_epoch, cfg["train"]["epochs"]):
        model.train()
        total_loss = 0.0

        pbar = tqdm(dataloader, desc=f"epoch {epoch+1}/{cfg['train']['epochs']}")
        for batch_idx, (x_1, _) in enumerate(pbar):
            x_1 = x_1.to(device)
            x_0 = torch.randn_like(x_1)
            t = sample_t(x_1.shape[0], device)

            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                loss = flow_matching_loss(model, x_0, x_1, t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ema.update(model)

            total_loss += loss.item()
            step += 1

            pbar.set_postfix(loss=f"{loss.item():.4f}")

            # log every 10 steps
            if step % 10 == 0:
                wandb.log({"train/loss": loss.item(), "step": step})

        avg_loss = total_loss / len(dataloader)
        print(f"epoch {epoch+1}/{cfg['train']['epochs']}  loss={avg_loss:.4f}")
        wandb.log({"train/epoch_loss": avg_loss, "epoch": epoch + 1})

        # 8. Save checkpoint every 50 epochs
        if (epoch + 1) % 50 == 0:
            raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
            torch.save({"epoch": epoch,
                        "step": step,
                        "model": raw_model.state_dict(),
                        "ema": ema.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict()},
                       f"{checkpoint_dir}/epoch_{epoch+1:04d}.pt")

    wandb.finish()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--resume", type=str, default=None,
                        help="path to checkpoint .pt file to resume from")
    parser.add_argument("--epochs", type=int, default=None,
                        help="override epochs from config")
    args = parser.parse_args()
    train(args.config, args.checkpoint_dir, args.resume, args.epochs)
