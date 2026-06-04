import torch
from torchvision import datasets
from torchvision.transforms import v2
from torchvision.utils import save_image
from PIL import Image
import numpy as np


def main():
    image_size = 32

    transform = v2.Compose([
        # For CIFAR-10, resize is unnecessary if image_size == 32
        # v2.Resize((image_size, image_size)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    dataset = datasets.CIFAR10(
        root="./data/cifar10",
        train=True,
        download=True,
        transform=transform,
    )

    # Load same image twice
    x1, y1 = dataset[0]
    x2, y2 = dataset[0]

    print("Label 1:", y1)
    print("Label 2:", y2)

    # Test if transformed tensors are exactly identical
    max_diff = torch.max(torch.abs(x1 - x2)).item()
    mse = torch.mean((x1 - x2) ** 2).item()

    print("\n=== Dataset tensor consistency test ===")
    print("max abs diff:", max_diff)
    print("MSE:", mse)
    print("exactly equal:", torch.equal(x1, x2))

    # Save the training tensor directly
    torch.save(x1, "target_tensor.pt")

    # Reload tensor and compare
    x_loaded = torch.load("target_tensor.pt", weights_only=False)

    print("\n=== torch.save / torch.load test ===")
    print("max abs diff:", torch.max(torch.abs(x1 - x_loaded)).item())
    print("MSE:", torch.mean((x1 - x_loaded) ** 2).item())
    print("exactly equal:", torch.equal(x1, x_loaded))

    # Save as PNG for visualization
    x_vis = (x1 + 1) / 2
    x_vis = x_vis.clamp(0, 1)
    save_image(x_vis, "target_saved.png")

    # Reload PNG and compare to x_vis
    img = Image.open("target_saved.png").convert("RGB")
    arr = np.array(img)

    # Convert back to tensor [0, 1]
    png_tensor = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0

    png_max_diff = torch.max(torch.abs(x_vis - png_tensor)).item()
    png_mse = torch.mean((x_vis - png_tensor) ** 2).item()

    print("\n=== PNG save/reload test ===")
    print("max abs diff:", png_max_diff)
    print("MSE:", png_mse)
    print("exactly equal:", torch.equal(x_vis, png_tensor))

    # Convert PNG tensor back to [-1, 1]
    png_normalized = png_tensor * 2 - 1

    norm_max_diff = torch.max(torch.abs(x1 - png_normalized)).item()
    norm_mse = torch.mean((x1 - png_normalized) ** 2).item()

    print("\n=== PNG reloaded then normalized back to [-1, 1] ===")
    print("max abs diff:", norm_max_diff)
    print("MSE:", norm_mse)
    print("exactly equal:", torch.equal(x1, png_normalized))


if __name__ == "__main__":
    main()
