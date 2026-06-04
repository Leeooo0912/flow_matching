import torch
import pytest
from data.datasets import get_dataloader


def test_output_shape():
    loader = get_dataloader("cifar10", batch_size=8, image_size=32, train=False)
    images, labels = next(iter(loader))
    assert images.shape == (8, 3, 32, 32), f"Expected (8, 3, 32, 32), got {images.shape}"


def test_pixel_range():
    loader = get_dataloader("cifar10", batch_size=64, image_size=32, train=False)
    images, _ = next(iter(loader))
    assert images.min() >= -1.1, f"Min pixel value {images.min()} is below -1"
    assert images.max() <= 1.1, f"Max pixel value {images.max()} is above 1"


def test_label_shape():
    loader = get_dataloader("cifar10", batch_size=8, image_size=32, train=False)
    images, labels = next(iter(loader))
    assert labels.shape == (8,), f"Expected labels shape (8,), got {labels.shape}"


def test_label_range():
    loader = get_dataloader("cifar10", batch_size=256, image_size=32, train=False)
    _, labels = next(iter(loader))
    assert labels.min() >= 0
    assert labels.max() <= 9


def test_train_and_test_splits():
    train_loader = get_dataloader("cifar10", batch_size=8, image_size=32, train=True)
    test_loader  = get_dataloader("cifar10", batch_size=8, image_size=32, train=False)
    assert len(train_loader) > len(test_loader), "Train split should be larger than test split"


def test_batch_size_respected():
    for bs in [1, 16, 64]:
        loader = get_dataloader("cifar10", batch_size=bs, image_size=32, train=False)
        images, _ = next(iter(loader))
        assert images.shape[0] == bs


def test_dtype_is_float():
    loader = get_dataloader("cifar10", batch_size=8, image_size=32, train=False)
    images, _ = next(iter(loader))
    assert images.dtype == torch.float32, f"Expected float32, got {images.dtype}"


def test_invalid_dataset_raises():
    with pytest.raises(ValueError):
        get_dataloader("imagenet", batch_size=8, image_size=32, train=False)


def test_different_batches_differ():
    loader = get_dataloader("cifar10", batch_size=8, image_size=32, train=True)
    it = iter(loader)
    batch1, _ = next(it)
    batch2, _ = next(it)
    assert not torch.allclose(batch1, batch2), "Two consecutive batches should not be identical"
