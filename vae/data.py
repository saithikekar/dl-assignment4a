# owner: path b
# mnist loading for all paths (helpers_4a.py has no data loading)

import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision.datasets import MNIST


def get_loaders(batch_size=128, seed=0, root='data'):
    # returns train_loader (50,000 images) and val_loader (10,000 images)
    # a batch is (x, label), x is float in [0, 1] with shape (batch, 1, 28, 28)
    mnist = MNIST(root=root, train=True, download=True)

    # keep everything in memory, faster than loading image by image
    x = mnist.data.float().div(255).unsqueeze(1)
    y = mnist.targets
    full = TensorDataset(x, y)

    # fixed seed so we all get the same validation images
    gen = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(full, [50_000, 10_000], generator=gen)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def binarize(x):
    # bernoulli needs pixels that are 0 or 1
    return (x > 0.5).float()


def to_grey_levels(x):
    # categorical needs the grey value as an integer from 0 to 255
    return (x * 255).round().long()


def make_target(x, out='bernoulli'):
    # what the decoder has to reconstruct, shape (batch, 1, 28, 28)
    if out == 'bernoulli':
        return binarize(x)
    return to_grey_levels(x)
