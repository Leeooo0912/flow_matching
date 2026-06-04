import argparse
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("a")
    parser.add_argument("b")
    args = parser.parse_args()

    a = np.array(Image.open(args.a).convert("RGB"))
    b = np.array(Image.open(args.b).convert("RGB"))

    if a.shape != b.shape:
        print(f"shape mismatch: {a.shape} vs {b.shape}")
        return

    H, W, C = a.shape
    total_pixels = H * W

    # a pixel "changed color" if any of its RGB channels differ
    pixel_diff_mask = np.any(a != b, axis=-1)
    changed_pixels = int(pixel_diff_mask.sum())

    diff = np.abs(a.astype(int) - b.astype(int))
    changed_channels = int((diff != 0).sum())
    max_diff = int(diff.max())
    mean_diff = float(diff.mean())

    print(f"image shape: {a.shape}")
    print(f"total pixels: {total_pixels}")
    print(f"pixels changed (any channel differs): {changed_pixels} "
          f"({100 * changed_pixels / total_pixels:.2f}%)")
    print(f"channel values changed: {changed_channels} / {total_pixels * C}")
    print(f"max abs channel diff: {max_diff}")
    print(f"mean abs channel diff: {mean_diff:.4f}")

    if changed_pixels > 0:
        ys, xs = np.where(pixel_diff_mask)
        print(f"first 5 changed pixel coords (y, x): "
              f"{list(zip(ys[:5].tolist(), xs[:5].tolist()))}")
        for y, x in zip(ys[:3], xs[:3]):
            print(f"  ({y},{x}): {a[y, x].tolist()} -> {b[y, x].tolist()}")


if __name__ == "__main__":
    main()
