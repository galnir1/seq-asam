"""
datasets.py — Dataset loading for any registered MedMNIST dataset.

Usage:
    from code.datasets import get_loaders
    train_loader, val_loader, test_loader, n_tr, n_val, n_te = get_loaders("bloodmnist", 256)
"""

import torch
from torchvision import transforms
import medmnist
from medmnist import INFO as MEDMNIST_INFO

from code.config import DATASET_INFO


def get_loaders(dataset: str, batch_size: int, size: int = 28):
    """
    Return (train_loader, val_loader, test_loader, n_train, n_val, n_test)
    for any dataset key registered in DATASET_INFO.

    Grayscale datasets are converted to 3-channel by repeating the channel,
    so ResNet18 works without architectural modification. Loaders yield raw
    [0,1] tensors — normalisation happens inside the model
    (see models.py::_NormalizeWrapper), not here, so that eps/corruption
    severities applied downstream operate in true raw-pixel space.

    size: MedMNIST+ image size (28 by default, the whole paper; 224 for the
    higher-resolution check, the official BloodMNIST-224 images).
    """
    if dataset not in DATASET_INFO:
        raise ValueError(
            f"Unknown dataset '{dataset}'. "
            f"Available: {list(DATASET_INFO.keys())}"
        )

    cfg        = DATASET_INFO[dataset]
    info       = MEDMNIST_INFO[dataset]
    DataClass  = getattr(medmnist, info["python_class"])

    base_tf = [transforms.ToTensor()]
    if cfg["grayscale"]:
        # Repeat single channel → 3 channels so ResNet18 needs no modification
        base_tf.append(transforms.Lambda(lambda x: x.repeat(3, 1, 1)))

    tf = transforms.Compose(base_tf)

    train_ds = DataClass(split="train", transform=tf, download=True, size=size)
    val_ds   = DataClass(split="val",   transform=tf, download=True, size=size)
    test_ds  = DataClass(split="test",  transform=tf, download=True, size=size)

    kw = dict(num_workers=8, pin_memory=True)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, **kw)
    val_loader   = torch.utils.data.DataLoader(
        val_ds,   batch_size=batch_size, shuffle=False, **kw)
    test_loader  = torch.utils.data.DataLoader(
        test_ds,  batch_size=batch_size, shuffle=False, **kw)

    return train_loader, val_loader, test_loader, len(train_ds), len(val_ds), len(test_ds)
