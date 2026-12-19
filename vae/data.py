# owner: path b
# loads mnist and makes the train / validation split that all three paths use
# the professor's helpers_4a.py has no data loading, so this part is ours

import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision.datasets import MNIST


def get_loaders(batch_size=128, seed=0, root='data'):
    """
    returns train_loader (50,000 images) and val_loader (10,000 images)

    every batch is (x, label)
    x:     float in [0, 1], shape (batch, 1, 28, 28)
    label: the digit 0..9, shape (batch,)   (only used for the latent plots)
    """
    # downloads mnist into data/ the first time
    mnist = MNIST(root=root, train=True, download=True)

    # the whole set fits in memory, this is much faster than loading image by image
    x = mnist.data.float().div(255).unsqueeze(1)   # (60000, 1, 28, 28)
    y = mnist.targets                              # (60000,)
    full = TensorDataset(x, y)

    # fixed seed, so everyone gets the same 10,000 validation images
    gen = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(full, [50_000, 10_000], generator=gen)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def binarize(x):
    # pixels above 0.5 become 1, the rest 0  (a bernoulli models values 0 or 1)
    return (x > 0.5).float()


def to_grey_levels(x):
    # floats in [0, 1] -> integers 0..255  (the categorical model predicts one of 256 values)
    return (x * 255).round().long()


def make_target(x, out='bernoulli'):
    """
    what the decoder has to reconstruct
    bernoulli:   (batch, 1, 28, 28) floats that are 0 or 1
    categorical: (batch, 1, 28, 28) integers 0..255
    """
    if out == 'bernoulli':
        return binarize(x)
    return to_grey_levels(x)
