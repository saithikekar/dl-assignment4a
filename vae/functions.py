# owner: path b (q4)

import torch


def sample(mean, logvar):
    # reparametrization trick, z = mean + std * noise
    eps = torch.randn_like(mean)
    std = torch.exp(0.5 * logvar)
    return mean + std * eps


def kl(mean, logvar):
    # kl to the standard normal, closed form
    # sum over the latent dims only so we get one value per image
    return 0.5 * torch.sum(logvar.exp() + mean ** 2 - 1 - logvar, dim=1)
